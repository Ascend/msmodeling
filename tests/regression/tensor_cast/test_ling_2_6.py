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

import json
from collections import Counter
from pathlib import Path

import pytest
import torch

from tensor_cast.core.input_generator import generate_inputs, RequestInfo
from tensor_cast.core.model_runner import ModelRunner
from tensor_cast.core.model_source_security import normalize_model_source
from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo
from tensor_cast.transformers.builtin_model.ling_2_6 import Ling26Config
from tensor_cast.transformers.custom_model_registry import get_model_profile, load_registered_config
from tensor_cast.transformers.utils import AutoModelConfigLoader
from tests.helpers.model_assets import vendored_model_config_path


FLASH = "inclusionAI/Ling-2.6-flash"


@pytest.fixture
def config():
    path = Path(vendored_model_config_path(FLASH)) / "config.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_shared_model_type_does_not_redirect_v3(tmp_path, config):
    loaded = AutoModelConfigLoader().load_config(FLASH)
    assert isinstance(loaded, Ling26Config)
    assert (loaded.num_hidden_layers, loaded.layer_group_size, loaded.first_k_dense_replace) == (32, 8, 1)
    assert not hasattr(loaded, "auto_map")

    config["architectures"] = ["BailingMoeV3ForCausalLM"]
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert load_registered_config(normalize_model_source(str(tmp_path), "huggingface")) is None
    assert get_model_profile("bailing_hybrid").mla_module_name == "BailingMoeV3MultiLatentAttention"


def test_1t_hub_id_loads_only_config(monkeypatch, config):
    config.update(num_hidden_layers=80, first_k_dense_replace=4, group_norm_size=8)
    source = normalize_model_source("inclusionAI/Ling-2.6-1T", "huggingface", warn_remote=False)
    monkeypatch.setattr(Ling26Config, "get_config_dict", lambda model_id: (config.copy(), {}))
    loaded = load_registered_config(source)
    assert (loaded.num_hidden_layers, loaded.first_k_dense_replace, loaded.group_norm_size) == (80, 4, 8)
    assert not hasattr(loaded, "auto_map")


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("layer_group_size", 0, "layer_group_size"),
        ("first_k_dense_replace", 33, "first_k_dense_replace"),
        ("num_kv_heads_for_linear_attn", 8, "KV head"),
        ("group_norm_size", 3, "group_norm_size"),
        ("qk_head_dim", 128, "qk_head_dim"),
        ("partial_rotary_factor", 1.0, "rotary"),
        ("topk_group", 9, "expert grouping"),
        ("moe_shared_expert_intermediate_size", 512, "shared expert"),
    ],
)
def test_reject_inconsistent_config(tmp_path, config, field, value, reason):
    config[field] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        AutoModelConfigLoader().load_config(str(path))


@pytest.fixture
def small_model(tmp_path, config):
    # Two complete groups and one trailing MLA. The first layer alone has a dense MLP.
    config.update(
        num_hidden_layers=5,
        layer_group_size=2,
        group_norm_size=2,
        num_experts=8,
        n_group=2,
        topk_group=1,
        num_experts_per_tok=2,
        hidden_size=512,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_kv_heads_for_linear_attn=4,
        intermediate_size=1024,
        moe_intermediate_size=256,
        moe_shared_expert_intermediate_size=256,
        q_lora_rank=256,
        vocab_size=1024,
        pad_token_id=0,
        eos_token_id=1,
        max_position_embeddings=1024,
    )
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return str(tmp_path)


def test_tp_cannot_split_group_norm(small_model):
    with pytest.raises(ValueError, match="group_norm_size"):
        ModelRunner(UserInputConfig(model_id=small_model, world_size=4, tp_size=4, num_queries=1, query_len=1))


def test_pipeline_split_inside_group_preserves_global_schedule(small_model):
    user = UserInputConfig(model_id=small_model, world_size=2, pp_size=2, num_queries=1, query_len=8)
    runner = ModelRunner(user)
    inputs = generate_inputs(runner.model, runner.request_info_default)
    cache = inputs["kv_cache_by_layers"]
    assert [i for i, tensor in cache.items() if getattr(tensor, "tensor_cast_fixed_cache", False)] == [0, 2]
    assert runner.run_inference(generate_inputs_func=generate_inputs).execution_time_s["analytic"] > 0


def test_mtp_reuses_vocabulary_and_adds_one_mla(small_model):
    user = UserInputConfig(
        model_id=small_model,
        num_queries=2,
        query_len=2,
        context_length=32,
        decode=True,
        num_mtp_tokens=1,
        world_size=4,
        tp_size=2,
        dp_size=2,
        ep_size=4,
        moe_tp_size=1,
        word_embedding_tp="row",
    )
    runner = ModelRunner(user)
    wrapper = runner.model._inner
    assert wrapper.mtp.embed_tokens is runner.model.unwrap().word_embeddings
    assert wrapper.mtp.lm_head is wrapper.lm_head
    assert wrapper.rotary_emb is runner.model.unwrap().rotary_emb
    inputs = generate_inputs(runner.model, runner.request_info_default)
    assert inputs["kv_cache_per_token"] == 4 * (512 + 64) * 2
    assert runner.run_inference(generate_inputs_func=generate_inputs).execution_time_s["analytic"] > 0
    user.num_mtp_tokens = 2
    with pytest.raises(ValueError, match="num_nextn_predict_layers"):
        ModelRunner(user)


def test_pcp_restores_prefill_lengths_before_lightning(small_model):
    user = UserInputConfig(
        model_id=small_model,
        world_size=2,
        pcp_size=2,
        ep_size=2,
        moe_tp_size=1,
        num_queries=2,
        query_len=128,
        do_compile=True,
    )
    runner = ModelRunner(user)
    requests = [
        RequestInfo(query_len=128, seq_len=128, is_decode=False),
        RequestInfo(query_len=65, seq_len=97, is_decode=False, context_length=32),
    ]
    calls = []

    def collect(runtime):
        for event in runtime.event_list:
            info = event.op_invoke_info
            if info.func == torch.ops.tensor_cast.lightning_attention.default:
                calls.append(info.args)

    runner.run_inference(requests=requests, runtime_observer=collect)
    assert len(calls) == 2
    for q, _, _, state, queries, sequences in calls:
        # PCP2 pads 65 to 68. Only the second request reads a cached state.
        assert q.shape[1] == 128 + 68
        assert queries == [128, 68]
        assert sequences == [128, 100]
        assert state.shape == (2, 4, 128, 128)


@pytest.mark.parametrize("decode", [False, True])
def test_hybrid_simulation(small_model, decode):
    tp = 2 if decode else 1
    query = 1 if decode else 65
    user = UserInputConfig(
        model_id=small_model,
        num_queries=3,
        query_len=query,
        context_length=128 if decode else 0,
        decode=decode,
        world_size=tp,
        tp_size=tp,
        ep_size=tp,
        moe_tp_size=1,
        do_compile=decode,
        quantize_linear_action=QuantizeLinearAction.W8A8_DYNAMIC if decode else QuantizeLinearAction.DISABLED,
        disable_repetition=not decode,
    )
    runner = ModelRunner(user)
    inputs = generate_inputs(runner.model, runner.request_info_default)
    assert inputs["input_ids"].shape == inputs["position_ids"].shape == (1, 3 * query)
    backbone = runner.model.unwrap()
    assert backbone.rotary_emb.cos_cache.shape[-1] == 64
    with pytest.raises(ValueError, match="exactly one"):
        backbone(input_ids=inputs["input_ids"], inputs_embeds=inputs["input_ids"])
    assert inputs["attention_meta"].query_lens_values == [query] * 3
    cache = inputs["kv_cache_by_layers"]
    assert [i for i, tensor in cache.items() if getattr(tensor, "tensor_cast_fixed_cache", False)] == [0, 2]
    assert cache[0].shape == (3, 4 // tp, 128, 128)
    assert cache[0].dtype == torch.float32
    assert inputs["kv_cache_per_token"] == 3 * (512 + 64) * 2

    counts = Counter()

    def collect(runtime):
        counts.update(event.op_invoke_info.func for event in runtime.event_list)

    metrics = runner.run_inference(generate_inputs_func=generate_inputs, runtime_observer=collect)
    assert metrics.execution_time_s["analytic"] > 0
    ops = torch.ops.tensor_cast
    assert counts[ops.lightning_attention.default] == 2
    assert counts[ops.multihead_latent_attention.default] == 3
    assert counts[ops.init_routing_v2.default] == 4
    if decode:
        assert counts[ops.grouped_matmul_quant_swiglu.default] == 4
        assert counts[ops.all_to_all.default] == 8


def test_lightning_attention_counts_packed_requests_independently():
    op = torch.ops.tensor_cast.lightning_attention.default
    q = torch.empty((1, 129, 2, 4), device="meta", dtype=torch.bfloat16)
    state = torch.empty((2, 2, 4, 4), device="meta", dtype=torch.float32)
    args = (q, q, q, state, [64, 65], [64, 66])
    output = op(*args)
    props = OpInvokeInfo(op, args, {}, output).get_perf_properties()

    # Only the 65-token request has intra-chunk products and reads a previous state.
    assert props.compute_ops[q.dtype].mma_ops == 4 * 2 * (129 * 4**2 + (64**2 + 1) * 4)
    assert props.compute_ops[torch.float32].gp_ops == 2 * (64 * (16 + 4) + 64**2 + 1 + 3 * 65 * 4 + 4 * 16)
    assert props.memory_read_bytes == 3 * q.nbytes + state[1].nbytes
    assert props.memory_write_bytes == q.nbytes + state.nbytes
    with pytest.raises(ValueError, match="packed tokens"):
        op(q, q, q, state, [64, 64], [64, 66])

    with pytest.raises(ValueError, match="FP32 state"):
        op(q, q, q, state.bfloat16(), [64, 65], [64, 66])
