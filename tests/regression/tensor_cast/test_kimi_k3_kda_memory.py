# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""K3/K3.1 persistent KDA memory must scale with local requests."""

from types import SimpleNamespace

import pytest
import torch

from tensor_cast.transformers.builtin_model.kimi_k3 import (
    _k3_kda_request_count,
    _k3_kda_state_bytes_per_layer,
    _collect_kimi_kda_cache_entries,
)
from tensor_cast.core.input_generator import collect_cache_memory
from tensor_cast.memory_accounting import ForwardMemorySummary
from tensor_cast.pipeline_parallel import PipelineStageSpec, build_pipeline_stage_kwargs


def _k3_kda_state_size_gb(value, requests):
    return (
        len(value.text_config.linear_attn_config["kda_layers"])
        * _k3_kda_state_bytes_per_layer(value, requests)
        / 1024**3
    )


def model(tp=8):
    text = SimpleNamespace(
        linear_attn_config={
            'kda_layers': list(range(69)),
            'num_heads': 96,
            'head_dim': 128,
            'short_conv_kernel_size': 4,
        }
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type='kimi_k3', text_config=text),
            parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        ),
        text_config=text,
    )


@pytest.mark.parametrize('requests', [0, 1, 12, 72])
@pytest.mark.parametrize('tp', [8, 16])
def test_persistent_state_is_per_request_and_tp_head_sharded(requests, tp):
    heads = 96 // tp
    expected = 69 * requests * (heads * 128 * 128 * 4 + 3 * 3 * heads * 128 * 2) / 1024**3
    assert _k3_kda_state_size_gb(model(tp), requests) == expected


def test_c288_tp8_dp4_exact_regression():
    assert _k3_kda_state_size_gb(model(), 72) == pytest.approx(3.7665939331054688)
    assert _k3_kda_state_size_gb(model(), 72) - _k3_kda_state_size_gb(model(), 1) == pytest.approx(3.714280128479004)


@pytest.mark.parametrize('query_length', [1, 4, 8, 16384])
def test_request_count_ignores_packed_tokens_and_spec_window(query_length):
    metadata = SimpleNamespace(seq_lens_values=[131584 + query_length] * 72)
    assert _k3_kda_request_count({'attention_meta': metadata}) == 72
    metadata = SimpleNamespace(seq_lens=torch.empty(72, dtype=torch.int64, device='meta'))
    assert _k3_kda_request_count({'attention_meta': metadata}) == 72
    assert _k3_kda_request_count({}) is None


def test_fixed_inventory_counts_each_owned_layer_once():
    value = model()
    inputs = {
        'attention_meta': SimpleNamespace(seq_lens_values=[131588] * 72),
        'kv_cache_by_layers': {i: torch.empty(0, device='meta') for i in range(69)},
    }
    entries = _collect_kimi_kda_cache_entries(value, inputs, {1, 3, 5})
    assert len(entries) == 3
    assert sum(e.size_bytes for e in entries) == 3 * _k3_kda_state_bytes_per_layer(value, 72)
    assert all(e.token_pool_bytes == 0 for e in entries)
    assert [e.layer_index for e in entries] == [1, 3, 5]


def test_non_k3_accounting_is_unchanged():
    assert _k3_kda_state_bytes_per_layer(SimpleNamespace(model_config=SimpleNamespace(hf_config=None)), 72) == 0


def test_layer_override_does_not_charge_unbuilt_kda_layers():
    inputs = {
        'attention_meta': SimpleNamespace(seq_lens_values=[1028] * 4),
        'kv_cache_by_layers': {i: torch.empty(0, device='meta') for i in range(4)},
    }
    entries = _collect_kimi_kda_cache_entries(model(), inputs, {0, 1, 2, 4, 5, 6})
    assert [entry.layer_index for entry in entries] == [0, 1, 2]
    assert sum(entry.size_bytes for entry in entries) == 3 * _k3_kda_state_bytes_per_layer(model(), 4)


@pytest.mark.parametrize('kind', ['kimi_k3', 'kimi_k31'])
def test_family_inventory_and_pp_use_same_fixed_cache_account(kind):
    value = model(tp=16)
    value.model_config.hf_config.model_type = kind
    value.text_config.num_hidden_layers = 4
    value.text_config.linear_attn_config.update(kda_layers=[1, 3], full_attn_layers=[2, 4])
    kv = {i: torch.empty(1 if i % 2 == 0 else 4096, device='meta', dtype=torch.uint8) for i in range(4)}
    inputs = {
        'attention_meta': SimpleNamespace(seq_lens_values=[131588] * 15),
        'position_ids': torch.empty(1, 60, device='meta', dtype=torch.int64),
        'kv_cache_by_layers': kv,
        'kv_cache_excluded_layer_indices': frozenset({0, 2}),
        'kv_cache_per_token': 32,
    }
    inventory = collect_cache_memory(value, inputs)
    per_layer = _k3_kda_state_bytes_per_layer(value, 15)
    assert inventory.fixed_bytes == 2 * per_layer
    assert sum(entry.token_pool_bytes for entry in inventory.entries) == 8192
    for index in range(2):
        stage = PipelineStageSpec(index, 2, 2 * index, 2 * index + 2, index == 0, index == 1)
        stage_inputs = {**inputs, 'input_ids': inputs['position_ids']}
        _, stats = build_pipeline_stage_kwargs(
            stage, stage_inputs, hidden_states=torch.empty(1, 60, 32, device='meta'), cache_inventory=inventory
        )
        assert stats.fixed_cache_bytes == per_layer
        assert stats.kv_cache_bytes == 4096 + per_layer
        assert stats.kv_cache_per_token_bytes == 16
        assert ForwardMemorySummary(10, 20).peak_memory_bytes(100, stats.kv_cache_bytes) == 130 + 4096 + per_layer
