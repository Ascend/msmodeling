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

"""CLI quantization precedence and K3-family resident ownership."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensor_cast.core.quantization.config import create_quant_config
from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
from tensor_cast.layers.quant_linear import TensorCastQuantLinear
from tensor_cast.quantize_utils import quantize_linear_modules
from tensor_cast.transformers.builtin_model.kimi_k3 import (
    configure_kimi_resident_weights,
)


@pytest.mark.parametrize("kind", ["kimi_k3", "kimi_k31"])
def test_resident_ownership_does_not_force_precision_or_private_cache_budgets(kind, monkeypatch):
    from tensor_cast.transformers import transformations

    monkeypatch.setattr(transformations, "_find_dflash_wrapper", lambda _: None)
    model = nn.Module()
    model._inner = nn.Module()
    model.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type=kind))
    model.hf_config = model.model_config.hf_config
    model._inner.shared_experts = nn.Linear(32, 16, dtype=torch.bfloat16, device="meta")
    configure_kimi_resident_weights(model)
    assert type(model._inner.shared_experts) is nn.Linear
    assert not hasattr(model, "_kimi_main_rope_cache")
    assert model.resident_memory_policy.retain_vision


def test_nonexpert_cli_override_is_more_specific_than_broad_cli():
    root = nn.Module()
    root.layers = nn.ModuleList([nn.Module()])
    root.layers[0].self_attn = nn.Module()
    root.layers[0].self_attn.q_proj = nn.Linear(64, 16, bias=False, dtype=torch.bfloat16, device="meta")
    root.layers[0].expert = nn.Linear(64, 16, bias=False, dtype=torch.bfloat16, device="meta")
    quant = create_quant_config(
        QuantizeLinearAction.W4A8_DYNAMIC, quantize_non_expert_linear_action=QuantizeLinearAction.W8A8_DYNAMIC
    )
    quantize_linear_modules(root, TensorCastQuantLinear, quant, None, None)
    assert root.layers[0].self_attn.q_proj.qweight.shape == (16, 64)
    assert root.layers[0].expert.qweight.shape == (16, 32)


@pytest.mark.parametrize(
    "kind, dsa, locked",
    [("kimi_k31", True, True), ("kimi_k3", True, True), ("kimi_k3", False, False), ("other", True, False)],
)
def test_deployment_precision_is_locked_only_for_k31(kind, dsa, locked):
    from tensor_cast.transformers.builtin_model.kimi_k31 import configure_deployment_precision

    model = nn.Module()
    model.hf_config = SimpleNamespace(
        model_type=kind, text_config=SimpleNamespace(dsa_config={} if not dsa else {"index_topk": 2048})
    )
    model._inner = nn.Module()
    model._inner.block_sparse_moe = nn.Module()
    moe = model._inner.block_sparse_moe
    moe.shared_experts = nn.Module()
    moe.shared_experts.up_proj = nn.Linear(64, 16, bias=False, dtype=torch.bfloat16, device="meta")
    moe.routed_expert_down_proj = nn.Linear(64, 16, bias=False, dtype=torch.bfloat16, device="meta")
    moe.experts = nn.ModuleList([nn.Module()])
    moe.experts[0].w1 = nn.Linear(64, 16, bias=False, dtype=torch.bfloat16, device="meta")
    configure_deployment_precision(model)
    if locked:
        assert moe.shared_experts.up_proj.weight_scale.shape == (16,)
        assert moe.routed_expert_down_proj.weight_scale.shape == (16, 2)
        assert moe.experts[0].w1.qweight.shape == (16, 32)
        assert moe.experts[0].w1.weight_scale.dtype == torch.uint8
        layer = moe.experts[0].w1
        configure_deployment_precision(model)
        assert layer is moe.experts[0].w1
    else:
        assert type(moe.experts[0].w1) is nn.Linear


@pytest.mark.parametrize("draft_kind", ["dspark", "dflash"])
def test_generic_draft_head_is_independent_and_survives_resync(monkeypatch, draft_kind):
    from tensor_cast.layers.dspark import DsparkDraftModel
    from tensor_cast.transformers import transformations

    from tensor_cast.layers.dflash import DflashDraftModel

    draft = object.__new__(DsparkDraftModel if draft_kind == "dspark" else DflashDraftModel)
    nn.Module.__init__(draft)
    draft._shared_vocab = True
    draft.markov_head = None
    embed = nn.Embedding(32, 16, device="meta", dtype=torch.bfloat16)
    head = nn.Linear(16, 32, bias=False, device="meta", dtype=torch.bfloat16)
    draft.lm_head = head
    wrapper = SimpleNamespace(draft=draft)
    target = SimpleNamespace(embed_tokens=embed, lm_head=head)
    model = SimpleNamespace(unwrap=lambda: target)
    monkeypatch.setattr(transformations, "_find_dflash_wrapper", lambda _: wrapper)
    transformations._resync_dflash_shared_vocab(model)
    independent = draft.lm_head
    assert independent is not head
    assert independent.weight is not head.weight
    assert independent.weight.shape == head.weight.shape
    assert draft.embed_tokens is embed
    transformations._resync_dflash_shared_vocab(model)
    assert draft.lm_head is independent


@pytest.mark.parametrize("kind, merged", [("kimi_k31", True), ("kimi_k3", False)])
def test_kda_precision_and_f_merge_are_k31_only(kind, merged, monkeypatch):
    from tensor_cast.transformers import transformations

    monkeypatch.setattr(transformations, "_find_dflash_wrapper", lambda _: None)
    model = nn.Module()
    model.hf_config = SimpleNamespace(model_type=kind, text_config=SimpleNamespace())
    model.model_config = SimpleNamespace(hf_config=model.hf_config)
    model._inner = nn.Module()
    kda = nn.Module()
    model._inner.self_attn = kda
    for name in ("q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj", "b_proj", "g_proj", "o_proj"):
        setattr(kda, name, nn.Linear(64, 64, bias=False, dtype=torch.bfloat16, device="meta"))
    for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
        setattr(kda, name, nn.Conv1d(64, 64, 4, dtype=torch.bfloat16, device="meta"))
    kda.o_norm = nn.RMSNorm(64, dtype=torch.bfloat16, device="meta")
    kda.A_log = nn.Parameter(torch.empty(4, dtype=torch.bfloat16, device="meta"))
    kda.dt_bias = nn.Parameter(torch.empty(4, dtype=torch.bfloat16, device="meta"))
    configure_kimi_resident_weights(model)
    assert hasattr(kda, "f_proj") == merged
    if merged:
        assert kda.q_proj.weight_scale.shape == (64, 2)
        assert kda.q_conv1d.weight.dtype == torch.float32
        assert kda.A_log.dtype == torch.float32
        assert kda.f_proj.weight.dtype == torch.bfloat16
        assert type(kda.f_a_proj) is nn.Linear
    else:
        assert type(kda.q_proj) is nn.Linear
        assert kda.q_conv1d.weight.dtype == torch.bfloat16


@pytest.mark.parametrize("storage", ["bf16", "int8"])
@pytest.mark.parametrize("parallel", [False, True])
def test_independent_head_constructs_bf16_without_quant_payload(storage, parallel):
    from tensor_cast.transformers.transformations import _independent_bf16_head
    from tensor_cast.layers.parallel_linear import ColumnParallelLinear
    from tensor_cast.parallel_group import ParallelGroup

    dense = nn.Linear(64, 32, bias=False, device="meta", dtype=torch.bfloat16)
    if storage == "int8":
        from tensor_cast.transformers.builtin_model.kimi_k31 import KimiK31QuantLinear

        head = KimiK31QuantLinear(dense)
    else:
        head = dense
    if parallel:
        group = ParallelGroup(0, [[0, 1]], 2)
        head = ColumnParallelLinear(head, group, group, gather_output=False)
    draft = _independent_bf16_head(head)
    inner = draft._inner if parallel else draft
    assert type(inner) is nn.Linear
    assert inner.weight.dtype == torch.bfloat16
    assert not hasattr(inner, "qweight")
    assert inner.weight.shape == ((16, 64) if parallel else (32, 64))
    assert inner.weight.numel() * inner.weight.element_size() == (2048 if parallel else 4096)
    if parallel:
        assert draft.tp_group is head.tp_group
        assert draft.global_tp_group is head.global_tp_group
        assert draft.gather_output is False
        assert draft._inner is not head._inner
        assert draft.is_quant is False
    out = draft(torch.empty(4, 64, device="meta", dtype=torch.bfloat16))
    assert out.shape == (4, 16 if parallel else 32)


def test_independent_head_is_rebuilt_when_target_tp_layout_changes():
    from tensor_cast.transformers.transformations import _configure_independent_draft_head
    from tensor_cast.layers.parallel_linear import ColumnParallelLinear
    from tensor_cast.parallel_group import ParallelGroup

    draft = nn.Module()
    target = nn.Linear(64, 32, bias=False, device="meta", dtype=torch.bfloat16)
    _configure_independent_draft_head(draft, target)
    original = draft.lm_head
    _configure_independent_draft_head(draft, target)
    assert draft.lm_head is original
    group = ParallelGroup(0, [[0, 1]], 2)
    sharded = ColumnParallelLinear(target, group, group, gather_output=True)
    _configure_independent_draft_head(draft, sharded)
    assert draft.lm_head is not original
    assert draft.lm_head._inner.weight.shape == (16, 64)
    assert draft.lm_head.tp_group is group
    assert draft.lm_head.gather_output
