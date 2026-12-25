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
from pathlib import Path

import pytest
import torch

from tensor_cast.core.config_resolver import ConfigResolver
from tensor_cast.core.model_runner import ModelRunner
from tensor_cast.core.quantization.datatypes import QuantizeAttentionAction, QuantizeLinearAction
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.layers.moe_layer import ExpertWrapper
from tensor_cast.performance_model.op_invoke_info import get_named_args, OpInvokeInfo
from tensor_cast.transformers.builtin_model.mimo_v2 import MiMoV2Config
from tensor_cast.transformers.builtin_model.mimo_v2_flash_hf.modeling_mimo_v2_flash import MiMoV2Attention
from tensor_cast.transformers.utils import AutoModelConfigLoader, strip_module_name


MODEL = str(Path(__file__).resolve().parents[2] / "assets/model_config/mimo_v2_pro")


def test_offline_pro_config_and_partial_rotary():
    loader = AutoModelConfigLoader()
    config = loader.load_config(MODEL)
    assert isinstance(config, MiMoV2Config)
    assert config.num_hidden_layers == 70
    assert sum(config.hybrid_layer_pattern) == 60
    assert sum(config.moe_layer_freq) == 69
    assert (config.n_routed_experts, config.num_experts_per_tok) == (384, 8)
    config.num_hidden_layers = 2
    with torch.device("meta"):
        model = loader.load_model(config, torch.bfloat16, trust_remote_code=False)
    assert model.rotary_emb.inv_freq.numel() == model.swa_rotary_emb.inv_freq.numel() == 32
    assert config.rope_theta == 10_000_000
    assert config.swa_rope_theta == 10_000
    for layer in model.layers:
        attn = layer.self_attn
        assert attn.rope_dim == 64
        assert [proj.out_features for proj in (attn.q_proj, attn.k_proj, attn.v_proj)] == [24576, 1536, 1024]


def test_value_scale_is_applied_before_output_projection():
    config = AutoModelConfigLoader().load_config(MODEL)
    config.hidden_size = 4
    config.head_dim = 4
    config.num_attention_heads = 2
    config.v_head_dim = 2
    config.num_key_value_heads = 1
    config.partial_rotary_factor = 0.5
    config._attn_implementation = "eager"
    attention = MiMoV2Attention(config, False, 0).eval()
    hidden = torch.ones(1, 1, 4)
    positions = (torch.ones(1, 1, 2), torch.zeros(1, 1, 2))
    # With a single key and no sink the softmax probability is exactly one.
    output, _ = attention(hidden, positions, None)
    values = attention.v_proj(hidden).repeat(1, 1, 2)
    torch.testing.assert_close(output, attention.o_proj(values * 0.612))


@pytest.mark.parametrize(
    "do_compile, cache_action, cache_dtype",
    [
        (False, QuantizeAttentionAction.INT8, torch.int8),
        (True, QuantizeAttentionAction.INT8, torch.int8),
        (True, QuantizeAttentionAction.FP8, torch.float8_e4m3fn),
    ],
)
def test_pro_inference_keeps_global_and_windowed_experts_separate(do_compile, cache_action, cache_dtype):
    # Layer eight is the first global layer with MoE. It must not replay layer two's sliding attention.
    runner = ModelRunner(
        UserInputConfig(
            model_id=MODEL,
            num_hidden_layers_override=8,
            do_compile=do_compile,
            world_size=16,
            tp_size=8,
            dp_size=2,
            ep_size=16,
            moe_tp_size=1,
            num_queries=2,
            decode=True,
            query_len=1,
            context_length=256,
            quantize_linear_action=QuantizeLinearAction.W8A8_DYNAMIC,
            quantize_attention_action=cache_action,
        )
    )
    # named_buffers de-duplicates shared tensors. Each representative MoE layer must
    # keep three distinct W8 matrices per local expert (384 experts / EP16).
    groups = [module for module in runner.model.modules() if isinstance(module, ExpertWrapper)]
    assert groups
    for group in groups:
        weights = [w for name, w in group.named_buffers() if name.endswith("qweight")]
        assert len(weights) == 24 * 3
        assert all(w.dtype == torch.int8 and w.numel() == 6144 * 2048 for w in weights)

    ops = []
    metrics = runner.run_inference(
        runtime_observer=lambda rt: ops.extend(event.op_invoke_info for event in rt.event_list)
    )
    attention = [get_named_args(op) for op in ops if op.func == torch.ops.tensor_cast.mimo_v2_attention.default]
    assert [args["sliding_window"] for args in attention] == [0] + [128] * 6 + [0]
    assert [args["sinks"] is not None for args in attention] == [False] + [True] * 6 + [False]
    caches = [op.args[2] for op in ops if op.func == torch.ops.tensor_cast.mimo_v2_reshape_and_cache.default]
    assert len(caches) == 8
    assert all(cache.shape[-2:] == (1, 320) and cache.dtype == cache_dtype for cache in caches)
    # TP8 leaves one 8-bit KV head per rank. Count 256 context tokens and one query without page padding.
    bytes_per_token = 8 * (192 + 128)
    assert metrics.kv_cache_per_token_gb * 1024**3 == bytes_per_token
    assert runner.get_kv_cache_num_bytes(257) == 257 * bytes_per_token
    # Weight accounting must include the layers replayed from the representative graph.
    assert runner.model.weight_size >= 7 * 24 * 3 * 6144 * 2048

    # TP8 leaves 16 query heads and one KV head per rank. Compilation should
    # merge the three projections and fuse expert activation in all seven MoE layers.
    widths = [
        op.out.shape[-1]
        for op in ops
        if op.func == torch.ops.tensor_cast.static_quant_linear.default and op.args[0].shape[-1] == 6144
    ]
    qkv = (16 * 192, 192, 128)
    for width in qkv:
        assert widths.count(width) == (0 if do_compile else 8)
    assert widths.count(sum(qkv)) == (8 if do_compile else 0)
    # Each layer fuses a residual add with RMSNorm. Only the dense first layer
    # keeps a standalone SwiGLU; the expert layers fuse it into the grouped matmul.
    functions = [op.func for op in ops]
    assert functions.count(torch.ops.tensor_cast.add_rms_norm2.default) == (8 if do_compile else 0)
    assert functions.count(torch.ops.tensor_cast.swiglu.default) == (1 if do_compile else 0)
    assert functions.count(torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default) == (7 if do_compile else 0)
    assert functions.count(torch.ops.tensor_cast.all_to_all.default) == 2 * 7


def test_pro_shards_attention_and_experts_across_distinct_parallel_groups():
    # Eight ranks form TP4 x DP2 for attention, EP4 x MoE-TP2 for experts.
    runner = ModelRunner(
        UserInputConfig(
            model_id=MODEL,
            num_hidden_layers_override=2,
            do_compile=False,
            world_size=8,
            tp_size=4,
            dp_size=2,
            ep_size=4,
            moe_tp_size=2,
            num_queries=2,
            decode=True,
            query_len=1,
            context_length=256,
            quantize_linear_action=QuantizeLinearAction.W8A8_DYNAMIC,
            quantize_attention_action=QuantizeAttentionAction.INT8,
        )
    )
    # The second layer holds 384 / 4 experts, each with a 2048 / 2 intermediate shard.
    (experts,) = [module for module in runner.model.modules() if isinstance(module, ExpertWrapper)]
    assert experts.num_experts == 96
    shards = [w.shape for name, w in experts.named_buffers() if name.endswith("qweight")]
    assert shards.count((1024, 6144)) == 2 * 96
    assert shards.count((6144, 1024)) == 96

    ops = []
    runner.run_inference(runtime_observer=lambda rt: ops.extend(event.op_invoke_info for event in rt.event_list))
    attention = [get_named_args(op) for op in ops if op.func == torch.ops.tensor_cast.mimo_v2_attention.default]
    assert len(attention) == 2
    for args in attention:
        assert args["query"].shape == (1, 32 * 192)
        assert args["key"].shape[-2:] == (2, 192)
        assert args["value"].shape[-2:] == (2, 128)

    # Rank zero reduces over the TP and MoE-TP groups and exchanges tokens along the EP axis.
    reductions = {
        tuple(get_named_args(op)["rank_group"]) for op in ops if op.func == torch.ops.tensor_cast.all_reduce.default
    }
    assert reductions == {(0, 1, 2, 3), (0, 1)}
    dispatch, combine = [get_named_args(op) for op in ops if op.func == torch.ops.tensor_cast.all_to_all.default]
    assert dispatch["rank_group"] == combine["rank_group"] == [0, 2, 4, 6]
    assert dispatch["input_split_sizes"] == combine["output_split_sizes"]
    assert dispatch["output_split_sizes"] == combine["input_split_sizes"]


@pytest.mark.parametrize(("depth", "tp", "moe_tp", "compile_model"), [(1, 4, 2, False), (3, 8, 1, True)])
def test_pro_mtp_uses_dense_sliding_blocks_and_shared_vocabulary(depth, tp, moe_tp, compile_model):
    # The two-layer prefix ends before another MoE layer. Draft blocks must
    # never inherit its experts or increase EP dispatch/combine counts.
    runner = ModelRunner(
        UserInputConfig(
            model_id=MODEL,
            num_hidden_layers_override=2,
            num_mtp_tokens=depth,
            do_compile=compile_model,
            world_size=tp * 2,
            tp_size=tp,
            dp_size=2,
            ep_size=tp * 2 // moe_tp,
            moe_tp_size=moe_tp,
            num_queries=2,
            decode=True,
            query_len=depth + 1,
            context_length=256,
            quantize_linear_action=QuantizeLinearAction.W8A8_DYNAMIC,
            quantize_attention_action=QuantizeAttentionAction.DISABLED,
        )
    )
    wrapper = runner.model._inner
    backbone = runner.model.unwrap()
    assert wrapper.mtp.embed_tokens is backbone.embed_tokens
    assert wrapper.mtp.lm_head is wrapper._inner.lm_head
    assert wrapper.rotary_emb is backbone.swa_rotary_emb
    assert len(wrapper.mtp.layers) == depth
    assert not any(isinstance(module, ExpertWrapper) for module in wrapper.mtp.modules())
    # A replicated input projection and TP-sharded gate, up and down weights
    # are present once per physical draft block, independently of expert TP.
    weights = [
        w.shape
        for name, w in wrapper.mtp.named_buffers()
        if name.endswith("qweight") and (".linear_proj." in name or ".mlp." in name)
    ]
    assert weights.count((6144, 12288)) == depth
    assert weights.count((16384 // tp, 6144)) == depth * 2
    assert weights.count((6144, 16384 // tp)) == depth

    ops = []
    runner.run_inference(runtime_observer=lambda rt: ops.extend(event.op_invoke_info for event in rt.event_list))
    functions = [op.func for op in ops]
    assert functions.count(torch.ops.tensor_cast.shift_and_update_input_ids.default) == depth
    assert functions.count(torch.ops.tensor_cast.all_to_all.default) == 2
    attention = [get_named_args(op) for op in ops if op.func == torch.ops.tensor_cast.mimo_v2_attention.default]
    assert [args["sliding_window"] for args in attention] == [0, 128] + [128] * depth
    for args in attention[-depth:]:
        assert args["sinks"].shape == (128 // tp,)
        assert args["query"].shape == (depth + 1, 128 // tp * 192)
        assert args["key"].shape[-2:] == (8 // tp, 192)
        assert args["value"].shape[-2:] == (8 // tp, 128)
    assert runner.get_kv_cache_num_bytes(1) == (2 + depth) * (8 // tp) * (192 + 128) * 2
    if compile_model:
        # One dense main layer, one expert layer, and one final norm per draft.
        assert functions.count(torch.ops.tensor_cast.swiglu.default) == 1 + depth
        assert functions.count(torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default) == 1
        assert functions.count(torch.ops.tensor_cast.add_rms_norm.default) == depth


def test_pro_mtp_allocates_sliding_cache_after_a_shortened_backbone(tmp_path):
    # The official global and sliding rows have the same width. Make them
    # different to expose accidentally indexing the backbone's pattern.
    config = json.loads((Path(MODEL) / "config.json").read_text(encoding="utf-8"))
    config["hybrid_layer_pattern"][1] = 0
    config["swa_v_head_dim"] = 64
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    runner = ModelRunner(
        UserInputConfig(
            model_id=str(tmp_path),
            num_hidden_layers_override=1,
            speculative_method="mtp",
            num_speculative_tokens=2,
            do_compile=False,
            num_queries=1,
            decode=False,
            query_len=16,
            context_length=0,
            quantize_attention_action=QuantizeAttentionAction.INT8,
        )
    )
    ops = []
    runner.run_inference(runtime_observer=lambda rt: ops.extend(event.op_invoke_info for event in rt.event_list))
    caches = [op.args[2] for op in ops if op.func == torch.ops.tensor_cast.mimo_v2_reshape_and_cache.default]
    assert [cache.shape[-1] for cache in caches] == [320, 256, 256]
    assert runner.get_kv_cache_num_bytes(1) == 8 * (320 + 2 * 256)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hybrid_layer_pattern", [1]),
        ("hybrid_layer_pattern", [False] * 70),
        ("moe_layer_freq", [2] * 70),
        ("attention_projection_layout", "unknown"),
        ("sliding_window", 0),
        ("sliding_window", None),
        ("sliding_window_size", 256),
        ("attention_value_scale", None),
        ("attention_value_scale", float("nan")),
        ("partial_rotary_factor", float("inf")),
        ("partial_rotary_factor", 1.1),
        ("partial_rotary_factor", 1 / 192),
        ("num_key_value_heads", 0),
        ("swa_num_key_value_heads", 3),
        ("swa_num_attention_heads", 256),
        ("routed_scaling_factor", -1),
        ("swa_v_head_dim", 0),
        ("swa_head_dim", 0),
        ("swa_rope_theta", -1),
        ("scoring_func", "softmax"),
        ("topk_method", "greedy"),
        ("n_group", 0),
        ("n_group", 5),
        ("n_group", 384),
        ("topk_group", 2),
        ("n_shared_experts", 1),
        ("num_experts_per_tok", 385),
    ],
)
def test_rejects_unsupported_layouts(field, value):
    config = AutoModelConfigLoader().load_config(MODEL)
    setattr(config, field, value)
    with pytest.raises(ValueError, match=field):
        config.validate_pro(UserInputConfig())


def test_router_cannot_select_experts_outside_the_chosen_groups():
    config = AutoModelConfigLoader().load_config(MODEL)
    config.n_group = 96  # Only four of the 384 experts are reachable when selecting one group.
    with pytest.raises(ValueError, match="num_experts_per_tok"):
        config.validate_pro(UserInputConfig())
    config.topk_group = 2
    config.validate_pro(UserInputConfig())


@pytest.mark.parametrize(
    "field",
    [
        "attention_value_scale",
        "swa_num_key_value_heads",
        "sliding_window",
        "attention_bias",
        "add_swa_attention_sink_bias",
        "add_full_attention_sink_bias",
        "norm_topk_prob",
        "routed_scaling_factor",
    ],
)
def test_missing_pro_field_fails_during_resolution(tmp_path, field):
    config = json.loads((Path(MODEL) / "config.json").read_text(encoding="utf-8"))
    del config[field]
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        ConfigResolver(user_input=UserInputConfig(model_id=str(tmp_path))).resolve()


@pytest.mark.parametrize(
    "ignored", [None, [], ["model.decoder.self_attn.o_proj"]], ids=["missing", "empty", "decoder-only"]
)
def test_fp8_config_requires_projection_exclusions(tmp_path, ignored):
    config = json.loads((Path(MODEL) / "config.json").read_text(encoding="utf-8"))
    native = config["quantization_config"]
    if ignored is None:
        del native["ignored_layers"]
    else:
        native["ignored_layers"] = ignored
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="ignored_layers"):
        ConfigResolver(user_input=UserInputConfig(model_id=str(tmp_path))).resolve()


def test_fp8_exclusions_cover_text_layers_without_optional_decoder():
    config = AutoModelConfigLoader().load_config(MODEL)
    config.quantization_config["ignored_layers"].remove("model.decoder.self_attn.o_proj")
    config.validate_pro(UserInputConfig())


@pytest.mark.parametrize("extra", [False, True])
def test_reports_unexpected_or_missing_fp8_exclusions(extra):
    config = AutoModelConfigLoader().load_config(MODEL)
    ignored = config.quantization_config["ignored_layers"]
    if extra:
        name = "model.layers.0.self_attn.q_proj"
        ignored.append(name)
    else:
        name = ignored.pop(0)
    with pytest.raises(ValueError, match=f"ignored_layers.*{name}"):
        config.validate_pro(UserInputConfig())


def test_rejects_malformed_checkpoint_metadata():
    config = AutoModelConfigLoader().load_config(MODEL)
    config.quantization_config["ignored_layers"] = None
    with pytest.raises(ValueError, match="ignored_layers"):
        config.validate_pro(UserInputConfig())
    config.quantization_config = {"quant_method": "unknown"}
    with pytest.raises(ValueError, match="quantization_config"):
        config.validate_pro(UserInputConfig())
    del config.quantization_config
    config.validate_pro(UserInputConfig())


@pytest.mark.parametrize(
    "action, non_expert, dtype",
    [
        ("W4A8_DYNAMIC", "W8A8_DYNAMIC", torch.int8),
        ("FP8", "DISABLED", torch.float8_e5m2),
        ("DISABLED", "DISABLED", torch.bfloat16),
    ],
)
def test_checkpoint_fp8_does_not_override_linear_policy(action, non_expert, dtype, caplog):
    runner = ModelRunner(
        UserInputConfig(
            model_id=MODEL,
            num_hidden_layers_override=1,
            world_size=8,
            tp_size=8,
            quantize_linear_action=QuantizeLinearAction[action],
            quantize_non_expert_linear_action=QuantizeLinearAction[non_expert],
        )
    )
    if action == "FP8":
        assert "weight_block_size=[128, 128]" in caplog.text
    weights = {
        strip_module_name(name).split(".")[-2]: weight
        for name, weight in [*runner.model.named_parameters(), *runner.model.named_buffers()]
        if ".self_attn." in name and weight.ndim == 2
    }
    assert {name: w.dtype for name, w in weights.items()} == dict.fromkeys(
        ("q_proj", "k_proj", "v_proj", "o_proj"), dtype
    )
    assert weights["o_proj"].nbytes == 6144 * (16 * 128) * dtype.itemsize


def test_json_override_only_changes_the_target_projection(tmp_path):
    path = tmp_path / "quant.json"
    path.write_text('{"model.layers.2.self_attn.o_proj.weight": "FLOAT"}', encoding="utf-8")
    # Layers 1 and 2 are otherwise identical sliding-window MoE layers.
    runner = ModelRunner(
        UserInputConfig(
            model_id=MODEL,
            num_hidden_layers_override=3,
            quantize_linear_action=QuantizeLinearAction.W8A8_DYNAMIC,
            quantization_config=str(path),
        )
    )
    layers = runner.model.unwrap().layers
    assert layers[1]._inner.self_attn.o_proj._inner.qweight.dtype == torch.int8
    assert layers[2]._inner.self_attn.o_proj._inner.weight.dtype == torch.bfloat16
    assert layers[2]._inner.self_attn.q_proj._inner.qweight.dtype == torch.int8


@pytest.mark.parametrize("action", list(QuantizeAttentionAction))
def test_pro_packed_cache_quantization(action):
    options = UserInputConfig(model_id=MODEL, quantize_attention_action=action)
    if action in (QuantizeAttentionAction.DISABLED, QuantizeAttentionAction.INT8, QuantizeAttentionAction.FP8):
        ConfigResolver(user_input=options).resolve()
    else:
        with pytest.raises(ValueError, match=f"packed KV cache does not support {action.name}"):
            ConfigResolver(user_input=options).resolve()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"num_mtp_tokens": -1}, "MTP"),
        ({"num_mtp_tokens": 4}, "MTP"),
        ({"speculative_method": "mtp", "num_speculative_tokens": 4}, "MTP"),
        ({"world_size": 2, "tp_size": 2, "dcp_size": 2}, "DCP"),
        ({"world_size": 4, "tp_size": 2, "pcp_size": 2}, "PCP"),
        ({"num_hidden_layers_override": 71}, "prefix"),
    ],
)
def test_unsupported_options_fail_before_model_construction(options, message):
    with pytest.raises(ValueError, match=message):
        ConfigResolver(user_input=UserInputConfig(model_id=MODEL, **options)).resolve()


@pytest.mark.parametrize("length", [127, 128, 129])
@pytest.mark.parametrize("window", [0, 128])
def test_pro_prefill_counts_causal_prefix(length, window):
    query = torch.empty(1, length, 2, 8, device="meta")
    key = torch.empty(1, length, 1, 8, device="meta")
    value = torch.empty(1, length, 1, 4, device="meta")
    args = (query, key, value, None, None, None, None, None, 8, 4, None, query.dtype, window)
    op = torch.ops.tensor_cast.mimo_v2_attention.default
    properties = OpInvokeInfo(op, args, {}, op(*args)).get_perf_properties()
    pairs = sum(min(i, window or length) for i in range(1, length + 1))
    assert properties.compute_ops[query.dtype].mma_ops == 2 * pairs * 2 * (8 + 4)
    assert properties.compute_ops[query.dtype].gp_ops == 4 * pairs * 2


def test_window_counts_visible_pairs_and_distinct_cache_rows():
    # Full history sees 3+4+5+6 and 11 keys. A width of three caps each
    # query at three keys and touches six and three distinct KV rows.
    query = torch.empty(5, 16, device="meta")
    key = torch.empty(2, 16, 1, 8, device="meta")
    value = torch.empty(2, 16, 1, 4, device="meta")
    table = torch.empty(2, 1, dtype=torch.int32, device="meta")
    args = (query, key, value, None, table, None, torch.tensor([6, 11]), torch.tensor([4, 1]), 8, 4, None, query.dtype)
    op = torch.ops.tensor_cast.mimo_v2_attention.default
    full = OpInvokeInfo(op, args, {"sliding_window": 0}, op(*args, sliding_window=0)).get_perf_properties()
    window = OpInvokeInfo(op, args + (3,), {}, op(*args, 3)).get_perf_properties()
    assert full.compute_ops[query.dtype].mma_ops == 2 * 29 * 2 * (8 + 4)
    assert window.compute_ops[query.dtype].mma_ops == 2 * 15 * 2 * (8 + 4)
    assert full.memory_read_bytes - window.memory_read_bytes == (17 - 9) * (8 + 4) * key.element_size()


@pytest.mark.parametrize("paged", [True, False], ids=["paged", "flat"])
def test_pro_window_bounds_work_when_sequence_lengths_are_unavailable(paged):
    # Meta tensors expose the shape of the batch but have no length values.
    query = torch.empty(5, 16, device="meta")
    lengths = torch.empty(2, dtype=torch.int32, device="meta")
    key = torch.empty((2, 16, 1, 8) if paged else (32, 8), device="meta")
    value = torch.empty((2, 16, 1, 4) if paged else (32, 4), device="meta")
    table = torch.empty(2, 1, dtype=torch.int32, device="meta") if paged else None
    args = (query, key, value, None, table, None, lengths, lengths, 8, 4, None, query.dtype)
    op = torch.ops.tensor_cast.mimo_v2_attention.default
    full = OpInvokeInfo(op, args + (0,), {}, op(*args, 0)).get_perf_properties()
    window = OpInvokeInfo(op, args + (3,), {}, op(*args, 3)).get_perf_properties()

    # Each query can address one 16-row page or the entire flat buffer.
    full_pairs = 5 * (16 if paged else 32)
    assert full.compute_ops[query.dtype].mma_ops == 2 * full_pairs * 2 * (8 + 4)
    assert window.compute_ops[query.dtype].mma_ops == 2 * (5 * 3) * 2 * (8 + 4)
    # Two requests can touch at most 5 + 2 * (3 - 1) distinct paged rows.
    # Without a page table, retain the full buffer as the read upper bound.
    saved_rows = 32 - 9 if paged else 0
    assert full.memory_read_bytes - window.memory_read_bytes == saved_rows * (8 + 4) * key.element_size()


def test_mimo_long_prefill_widens_int32_lengths_before_multiplication():
    length = 65536
    query = torch.empty(length, 16, device="meta")
    key = torch.empty(512, 128, 1, 8, device="meta")
    value = torch.empty(512, 128, 1, 4, device="meta")
    table = torch.empty(1, 512, dtype=torch.int32, device="meta")
    lengths = torch.tensor([length], dtype=torch.int32)
    args = (query, key, value, None, table, None, lengths, lengths, 8, 4, None, query.dtype)
    op = torch.ops.tensor_cast.mimo_v2_attention.default
    legacy = OpInvokeInfo(op, args, {}, op(*args)).get_perf_properties()
    full = OpInvokeInfo(op, args + (0,), {}, op(*args, 0)).get_perf_properties()
    assert legacy.compute_ops[query.dtype].mma_ops == 2 * length**2 * 2 * (8 + 4)
    assert full.compute_ops[query.dtype].mma_ops == 2 * (length * (length + 1) // 2) * 2 * (8 + 4)
