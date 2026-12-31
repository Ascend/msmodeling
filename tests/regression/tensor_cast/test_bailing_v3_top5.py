# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# MindStudio is licensed under Mulan PSL v2.
# You may obtain a copy of the License at
# http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
# -------------------------------------------------------------------------

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.fx.experimental.proxy_tensor import make_fx

from tensor_cast import config as tensor_cast_config
from tensor_cast.performance_model import OpInvokeInfo
from tensor_cast.quantize_utils import LinearQuantType
from tensor_cast.transformers.builtin_model.bailing_v3_vl import (
    _route_bailing_v3_vl_gate,
)


def properties(op, *args):
    positional = OpInvokeInfo(op, args, {}, op(*args)).get_perf_properties()
    named = dict(zip((arg.name for arg in op._schema.arguments), args, strict=True))
    assert OpInvokeInfo(op, (), named, op(**named)).get_perf_properties() == positional
    return positional


@pytest.mark.parametrize("bound", [None, -5.0, -1.0])
def test_kda_gate_matches_official_equation(bound):
    g = torch.linspace(-2, 2, 24).reshape(1, 3, 2, 4).to(torch.bfloat16)
    a_log = torch.tensor([0.2, 0.7])
    dt_bias = torch.linspace(-1, 1, 8)
    shifted = g.float() + dt_bias.view(2, 4)
    rate = a_log.exp().view(2, 1)
    expected = -rate * F.softplus(shifted) if bound is None else bound * torch.sigmoid(rate * shifted)
    actual = torch.ops.tensor_cast.bailing_kda_gate(g, a_log, dt_bias, bound)
    torch.testing.assert_close(actual, expected)
    assert actual.dtype == torch.float32
    info = properties(torch.ops.tensor_cast.bailing_kda_gate.default, g, a_log, dt_bias, bound)
    assert info.compute_ops[torch.float32].gp_ops > 0


def grouped_reference(logits, bias, top_k, groups, selected_groups, scale):
    scores = logits.float().sigmoid()
    selection = scores + bias
    group_scores = selection.reshape(logits.shape[0], groups, logits.shape[-1] // groups).topk(2, dim=-1).values.sum(-1)
    group_ids = group_scores.topk(selected_groups, dim=-1, sorted=False).indices
    mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter(1, group_ids, True)
    masked = selection.masked_fill(~mask.repeat_interleave(logits.shape[-1] // groups, dim=-1), -torch.inf)
    indices = masked.topk(top_k, dim=-1).indices
    weights = scores.gather(1, indices)
    if top_k > 1:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return weights * scale, indices


@pytest.mark.parametrize("top_k", [1, 2, 4])
def test_grouped_router_matches_reference_and_bias_does_not_change_weights(top_k):
    logits = torch.tensor([[1.0, -2.0, 3.0, 0.0, -1.0, 2.0, 4.0, -3.0]])
    bias = torch.tensor([0.0, 8.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0])
    args = (logits, top_k, 2, 1, 2.5, bias)
    weights, indices = torch.ops.tensor_cast.moe_gating_top_k_grouped_sigmoid(*args)
    expected_weights, expected_indices = grouped_reference(logits, bias, top_k, 2, 1, 2.5)
    torch.testing.assert_close(indices, expected_indices)
    torch.testing.assert_close(weights, expected_weights)
    info = properties(torch.ops.tensor_cast.moe_gating_top_k_grouped_sigmoid.default, *args)
    assert info.compute_ops[torch.float32].gp_ops > logits.numel()


def fake_gate():
    return SimpleNamespace(
        weight=torch.randn(8, 16, dtype=torch.bfloat16),
        expert_bias=torch.zeros(8),
        routed_scaling_factor=2.5,
        n_group=2,
        topk_group=1,
    )


def test_router_projection_is_fp32_and_tp_padding_contributes_zero():
    gate = fake_gate()
    x = torch.randn(5, 16, dtype=torch.bfloat16)
    indices, weights = _route_bailing_v3_vl_gate(gate, x, 2, None, None, tp_size=2, tp_rank=1)
    assert indices.shape == weights.shape == (3, 2)
    assert torch.count_nonzero(weights[-1]) == 0
    assert weights.dtype == torch.float32
    graph = make_fx(lambda states: _route_bailing_v3_vl_gate(gate, states, 2, None, None))(x).graph
    mm = next(node for node in graph.nodes if node.target == torch.ops.aten.mm.default)
    assert all(arg.meta["val"].dtype == torch.float32 for arg in mm.args)


@pytest.mark.parametrize(
    "num_tokens,tp_size,tp_rank,local_tokens",
    [
        (4096, 8, 0, 512),
        (4097, 8, 0, 513),
        (4097, 8, 7, 513),
        (10234, 16, 0, 640),
        (10234, 16, 15, 640),
        (5, 2, 1, 3),
        (1, 8, 7, 1),
        (0, 8, 7, 0),
        (16, 1, 0, 16),
    ],
)
def test_vl_router_topk_uses_tp_local_rows_after_full_fp32_projection(num_tokens, tp_size, tp_rank, local_tokens):
    gate = fake_gate()
    gate.weight = gate.weight.to("meta")
    gate.expert_bias = gate.expert_bias.to("meta")
    states = torch.empty(num_tokens, 16, dtype=torch.bfloat16, device="meta")
    graph = make_fx(lambda x: _route_bailing_v3_vl_gate(gate, x, 2, None, None, tp_size=tp_size, tp_rank=tp_rank))(
        states
    ).graph
    mm = next(node for node in graph.nodes if node.target == torch.ops.aten.mm.default)
    topk = next(
        node for node in graph.nodes if node.target == torch.ops.tensor_cast.moe_gating_top_k_grouped_sigmoid.default
    )
    assert mm.args[0].meta["val"].shape == (num_tokens, 16)
    assert all(arg.meta["val"].dtype == torch.float32 for arg in mm.args)
    assert topk.args[0].meta["val"].shape == (local_tokens, 8)
    assert topk.args[0].meta["val"].dtype == torch.float32
    for node in graph.nodes:
        if node.target == torch.ops.aten.constant_pad_nd.default:
            assert node.args[0].meta["val"].shape[0] <= local_tokens


@pytest.mark.parametrize(
    "num_tokens,tp_size,tied,top_k",
    [
        (0, 1, False, 1),
        (0, 8, True, 4),
        (1, 1, True, 2),
        (1, 8, False, 4),
        (5, 2, False, 2),
        (9, 4, True, 1),
        (16, 8, False, 4),
        (17, 8, True, 2),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_vl_router_tp_slice_matches_full_routing(num_tokens, tp_size, dtype, tied, top_k):
    generator = torch.Generator().manual_seed(1055)
    gate = fake_gate()
    gate.weight = torch.randn(8, 16, dtype=dtype, generator=generator)
    gate.expert_bias = torch.randn(8, generator=generator)
    if tied:
        gate.weight.zero_()
        gate.expert_bias.zero_()
    states = torch.randn(num_tokens, 16, dtype=dtype, generator=generator)
    logits = F.linear(states.float(), gate.weight.float())
    weights, indices = grouped_reference(logits, gate.expert_bias, top_k, gate.n_group, gate.topk_group, 2.5)
    padding = (-num_tokens) % tp_size
    weights = F.pad(weights, (0, 0, 0, padding))
    indices = F.pad(indices, (0, 0, 0, padding))
    local_tokens = weights.shape[0] // tp_size
    for rank in range(tp_size):
        actual_indices, actual_weights = _route_bailing_v3_vl_gate(
            gate, states, top_k, None, None, tp_size=tp_size, tp_rank=rank
        )
        start = rank * local_tokens
        assert actual_indices.shape == actual_weights.shape == (local_tokens, top_k)
        assert actual_indices.dtype == torch.int64
        assert actual_weights.dtype == torch.float32
        assert torch.equal(actual_indices, indices[start : start + local_tokens])
        torch.testing.assert_close(actual_weights, weights[start : start + local_tokens])
        valid_tokens = max(0, min(local_tokens, num_tokens - start))
        assert torch.count_nonzero(actual_indices[valid_tokens:]) == 0
        assert torch.count_nonzero(actual_weights[valid_tokens:]) == 0


@pytest.mark.parametrize("action", ["DISABLED", "W8A8_DYNAMIC", "W4A8_DYNAMIC"])
@pytest.mark.parametrize("num_queries", [1, 4])
def test_bailing_moe_chain_has_grouped_router_expert_compute_and_combine(
    action, num_queries, isolated_hf_modules_cache
):
    from tensor_cast.core.model_runner import ModelRunner
    from tensor_cast.core.user_config import UserInputConfig
    from tests.helpers.model_assets import vendored_model_config_path

    runner = ModelRunner(
        UserInputConfig(
            device="TEST_DEVICE",
            model_id=vendored_model_config_path("inclusionAI/Ling-3.0-flash-VL"),
            num_queries=num_queries,
            query_len=5,
            world_size=4,
            tp_size=2,
            ep_size=4,
            moe_tp_size=1,
            num_hidden_layers_override=6,
            quantize_linear_action=action,
        )
    )
    result = runner.run_inference()
    assert result.execution_time_s["analytic"] > 0
    assert "moe_gating_top_k_grouped_sigmoid" in result.table_result
    assert "unpermute_tokens" in result.table_result
    assert "all_to_all" in result.table_result
    assert "linear_attn_causal_conv" in result.table_result
    assert "linear_attn_causal_conv_state_io" in result.table_result
    if action != "DISABLED":
        from tensor_cast.layers.quant_linear import TensorCastQuantLinear

        linears = {
            name: module for name, module in runner.model.named_modules() if isinstance(module, TensorCastQuantLinear)
        }
        attention = [module for name, module in linears.items() if ".attention." in name and "q_proj" in name]
        experts = [module for name, module in linears.items() if ".experts." in name and "gate_proj" in name]
        assert attention and experts
        expected = LinearQuantType.W4A8 if action == "W4A8_DYNAMIC" else LinearQuantType.W8A8
        assert all(module.quant_config.quant_type == expected for module in attention)
        assert all(module.quant_config.quant_type == expected for module in experts)


@pytest.mark.parametrize("n_group,selected,top_k", [(0, 1, 1), (3, 1, 1), (2, 3, 1), (2, 1, 5)])
def test_grouped_router_rejects_invalid_configuration(n_group, selected, top_k):
    with pytest.raises(ValueError, match="routing"):
        torch.ops.tensor_cast.moe_gating_top_k_grouped_sigmoid(
            torch.empty(2, 8), top_k, n_group, selected, 2.5, torch.zeros(8)
        )


@pytest.mark.parametrize("rank", [0, 1])
def test_kda_tp_parameter_slices_follow_projection_rank(rank):
    from tensor_cast.transformers.builtin_model.bailing_v3 import BailingV3KimiDeltaAttentionTensorCast

    attention = torch.nn.Module()
    attention.layer_idx = 0
    attention.head_dim = 2
    attention.conv_size = 3
    attention.no_kda_lora = True
    attention.q_proj = torch.nn.Linear(4, 4)
    attention.q_proj.tp_size = 2
    attention.q_proj.tp_rank = rank
    wrapper = BailingV3KimiDeltaAttentionTensorCast(attention)
    parameter = torch.arange(8)
    assert torch.equal(wrapper._local_parameter(parameter, 4), parameter[rank * 4 : (rank + 1) * 4])


def test_new_semantic_ops_support_fullgraph_compilation():
    def forward(g, a_log, dt_bias, logits, bias):
        gate = torch.ops.tensor_cast.bailing_kda_gate(g, a_log, dt_bias, -5.0)
        weights, indices = torch.ops.tensor_cast.moe_gating_top_k_grouped_sigmoid(logits, 2, 2, 1, 2.5, bias)
        return gate, weights, indices

    args = (torch.randn(1, 3, 2, 4), torch.zeros(2), torch.zeros(8), torch.randn(3, 8), torch.zeros(8))
    eager = forward(*args)
    compiled = torch.compile(forward, backend="eager", fullgraph=True)(*args)
    for actual, expected in zip(compiled, eager):
        torch.testing.assert_close(actual, expected)


_BAILING_CLAMP_OPS = {torch.ops.aten.clamp.default, torch.ops.aten.clamp_min.default, torch.ops.aten.clamp_max.default}


def _terminal_bailing_clamps(calls):
    from collections import defaultdict

    from tensor_cast.performance_model.op_invoke_info import get_named_args

    chains, terminals = {}, {}
    for call in calls:
        if call.func not in _BAILING_CLAMP_OPS:
            continue
        named = get_named_args(call)
        value, output = named["self"], call.out
        if not value.is_floating_point() or not isinstance(output, torch.Tensor):
            continue
        lower, upper = chains.get(id(value), (None, None))
        if named.get("min") is not None:
            lower = named["min"] if lower is None else max(lower, named["min"])
        if named.get("max") is not None:
            upper = named["max"] if upper is None else min(upper, named["max"])
        chains[id(output)] = lower, upper
        terminals.pop(id(value), None)
        terminals[id(output)] = (lower, upper), output.shape[-1]
    clamps_by_width = defaultdict(list)
    for bounds, width in terminals.values():
        clamps_by_width[width].append(bounds)
    return dict(clamps_by_width)


def _assert_compiled_bailing_routed_clip_is_packed(calls, step, layer):
    from tensor_cast.performance_model.op_invoke_info import get_named_args

    input_of = {}
    split_pairs = {}
    gmms = []
    for call in calls:
        if call.func == torch.ops.aten.split_with_sizes.default:
            args = get_named_args(call)
            source = args["self"]
            input_of.update((id(output), source) for output in call.out)
            if len(call.out) == 2 and args.get("dim", 0) % source.ndim == source.ndim - 1:
                split_pairs[tuple(map(id, call.out))] = source
        elif call.func == torch.ops.tensor_cast.dynamic_quantize_symmetric.default:
            input_of[id(call.out[0])] = get_named_args(call)["x"]
        elif call.func == torch.ops.tensor_cast.grouped_matmul_quant.default:
            gmms.append(call)

    def activation_source(tensor):
        while id(tensor) in input_of:
            tensor = input_of[id(tensor)]
        return tensor

    assert len(gmms) == 2, f"layer {layer}: expected two routed grouped matmuls"
    first, second = gmms[0], gmms[1]
    args = get_named_args(step)
    assert split_pairs.get((id(args["gate"]), id(args["up"]))) is first.out, (
        f"layer {layer}: routed gate/up not packed from GMM1"
    )
    down_inputs = get_named_args(second)["x"]
    assert down_inputs and all(activation_source(tensor) is step.out for tensor in down_inputs), (
        f"layer {layer}: routed GMM2 does not consume SwigluStep"
    )


def _assert_bailing_full_depth_calls(config, calls, phase, *, compiled, expert_widths):
    from collections import Counter, defaultdict

    from tensor_cast.performance_model.op_invoke_info import get_named_args

    kda_core = (
        torch.ops.tensor_cast.linear_attn_chunk_gated_delta_rule.default
        if phase == "prefill"
        else torch.ops.tensor_cast.linear_attn_recurrent_gated_delta_rule.default
    )
    mla_core = torch.ops.tensor_cast.multihead_latent_attention.default
    io_op = torch.ops.tensor_cast.linear_attn_causal_conv_state_io.packed
    conv_op = torch.ops.tensor_cast.linear_attn_causal_conv.default
    swiglu_step = torch.ops.tensor_cast.swiglu_step.default
    roles_by_width = {width: role for role, width in expert_widths.items()}
    assert len(roles_by_width) == len(expert_widths), "fixture must distinguish routed/shared projection widths"
    boundaries = [index for index, call in enumerate(calls) if call.func in {kda_core, mla_core}]
    assert len(boundaries) == config.num_hidden_layers == 42
    counts = Counter(call.func for call in calls)
    kda_layers = config.num_hidden_layers - config.num_hidden_layers // config.layer_group_size
    assert counts[conv_op] == counts[io_op] == kda_layers, "global convolution/state I/O count"
    other_phase_core = (
        torch.ops.tensor_cast.linear_attn_recurrent_gated_delta_rule.default
        if phase == "prefill"
        else torch.ops.tensor_cast.linear_attn_chunk_gated_delta_rule.default
    )
    assert counts[other_phase_core] == 0, "unexpected other-phase KDA core"
    assert counts[torch.ops.tensor_cast.moe_gating_top_k_grouped_sigmoid.default] == (
        config.num_hidden_layers - config.first_k_dense_replace
    )
    for layer, start in enumerate(boundaries):
        is_mla = (layer + 1) % config.layer_group_size == 0
        assert calls[start].func == (mla_core if is_mla else kda_core), f"layer {layer}: attention kind"
        previous = boundaries[layer - 1] if layer else -1
        end = boundaries[layer + 1] if layer + 1 < len(boundaries) else len(calls)
        pre = Counter(call.func for call in calls[previous + 1 : start])
        assert pre[conv_op] == (0 if is_mla else 1), f"layer {layer}: convolution placement"
        assert pre[io_op] == (0 if is_mla else 1), f"layer {layer}: state I/O placement"
        if not is_mla:
            core_args = get_named_args(calls[start])
            qkv = [core_args[arg.name] for arg in calls[start].func._schema.arguments[:3]]
            channels = sum(tensor.shape[-2] * tensor.shape[-1] for tensor in qkv)
            conv = next(call for call in calls[previous + 1 : start] if call.func == conv_op)
            assert get_named_args(conv)["mixed_qkv"].shape == (qkv[0].shape[0], channels, qkv[0].shape[1])
        post = [call.func for call in calls[start + 1 : end]]
        merge_op = torch.ops.tensor_cast.mla_merge_phase_outputs.default
        gate_op = torch.ops.tensor_cast.bailing_mla_output_gate.default
        assert post.count(merge_op) == int(is_mla), f"layer {layer}: MLA merge placement"
        expected_gates = int(is_mla and config.gated_attention_proj_granularity_type is not None)
        assert post.count(gate_op) == expected_gates, f"layer {layer}: MLA gate placement"
        if expected_gates:
            assert post.index(merge_op) < post.index(gate_op), f"layer {layer}: MLA merge before gate"
        layer_calls = calls[start:end]
        fused_by_role = defaultdict(list)
        for call in layer_calls:
            if call.func == swiglu_step:
                args = get_named_args(call)
                gate, up = args["gate"], args["up"]
                width = gate.shape[-1]
                assert up.shape[-1] == width and width in roles_by_width, f"layer {layer}: unknown expert geometry"
                fused_by_role[roles_by_width[width]].append(call)
        expected_bounds = {}
        for role, limits in (
            ("routed", config.expert_swiglu_limit_list),
            ("shared", config.share_expert_swiglu_limit_list),
        ):
            limit = limits[layer] if config.first_k_dense_replace <= layer < len(limits) else 0
            actual_fused = [get_named_args(call)["limit"] for call in fused_by_role[role]]
            expect_fused = compiled and role == "routed" and limit
            assert actual_fused == ([limit] if expect_fused else []), f"layer {layer}: {role} clamp bounds (fused)"
            if limit and not expect_fused:
                expected_bounds[expert_widths[role]] = {(None, limit), (-limit, limit)}
        clamps_by_width = _terminal_bailing_clamps(layer_calls)
        actual_bounds = {width: set(clamps) for width, clamps in clamps_by_width.items()}
        assert actual_bounds == expected_bounds, f"layer {layer}: native clamp bounds by expert width"
        # Native post-SiLU ordering and multiplication are checked by the focused
        # activation tests; here verify the full-depth role and configured bounds.
        if compiled:
            if routed := fused_by_role["routed"]:
                _assert_compiled_bailing_routed_clip_is_packed(layer_calls, routed[0], layer)
            if shared := clamps_by_width.get(expert_widths["shared"]):
                assert len(shared) == 2, f"layer {layer}: expected one shared native clamp pair"


@pytest.mark.parametrize(("phase", "compiled"), [("prefill", False), ("decode", False), ("decode", True)])
def test_full_depth_bailing_retains_semantic_invocations(phase, compiled, isolated_hf_modules_cache, monkeypatch):
    from tensor_cast.core.model_runner import ModelRunner
    from tensor_cast.core.user_config import UserInputConfig
    from tests.helpers.model_assets import vendored_model_config_path

    # ModelRunner updates this process-global flag; restore the incoming value on teardown.
    monkeypatch.setattr(tensor_cast_config.compilation.fusion_patterns, "enable_mlapo", phase == "decode")
    runner = ModelRunner(
        UserInputConfig(
            device="TEST_DEVICE",
            model_id=vendored_model_config_path("inclusionAI/Ling-3.0-flash-VL"),
            world_size=16,
            tp_size=2,
            ep_size=16,
            moe_tp_size=1,
            num_queries=2,
            query_len=1 if phase == "decode" else 16,
            context_length=128 if phase == "decode" else 0,
            decode=phase == "decode",
            do_compile=compiled,
            quantize_linear_action="W8A8_DYNAMIC" if phase == "decode" else "DISABLED",
            quantize_non_expert_linear_action="W8A8_DYNAMIC" if phase == "decode" else "DISABLED",
            enable_mlapo=phase == "decode",
        )
    )
    observed = []

    def observe(runtime):
        config = runner.model.text_config
        calls = [event.op_invoke_info for event in runtime.event_list]
        parallel = runner.user_input
        # Identify the roles by projection geometry, independently of their clip
        # values: routed uses MoE TP, shared uses the regular MLP TP group here.
        expert_widths = {
            "routed": config.moe_intermediate_size // parallel.moe_tp_size,
            "shared": (
                config.moe_shared_expert_intermediate_size
                * config.num_shared_experts
                // (parallel.mlp_tp_size or parallel.tp_size)
            ),
        }

        _assert_bailing_full_depth_calls(config, calls, phase, compiled=compiled, expert_widths=expert_widths)
        observed.append(True)

    result = runner.run_inference(runtime_observer=observe)
    assert result.execution_time_s["analytic"] > 0
    assert observed
