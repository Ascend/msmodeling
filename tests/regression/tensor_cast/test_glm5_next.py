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

from types import SimpleNamespace

import pytest
import torch

from tensor_cast.layers.glm5_next import glm5_next_nope_position_embeddings
from tensor_cast.transformers.builtin_model.glm5_next import (
    Glm5NextMoeExpertMLP,
)
from tensor_cast.transformers.custom_model_registry import get_model_profile


class _PackedExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_dim = 2
        self.intermediate_dim = 3
        self.swiglu_limit = 10.0
        self.gate_up_proj = torch.nn.Parameter(torch.arange(12.0).reshape(1, 6, 2))
        self.down_proj = torch.nn.Parameter(torch.arange(6.0).reshape(1, 2, 3))


def test_glm5_next_profile_registers_language_components():
    profile = get_model_profile("glm5_next")

    assert profile is not None
    assert profile.moe_module_name == "Glm5NextTextMoE"
    assert profile.mla_module_name == "Glm5NextTextAttention"
    assert profile.language_layers_path_str == "language_model.layers"
    assert profile.visual_mlp_linear_mapping["visual.blocks.*.mlp.gate_proj"] is not None
    assert profile.visual_merger_linear_mapping["visual.merger.down_proj"] is not None
    # ``merger.proj`` feeds a full-width LayerNorm and must remain replicated
    # when vision TP shards the subsequent SwiGLU projections.
    assert "visual.merger.proj" not in profile.visual_merger_linear_mapping


def test_glm5_next_packed_expert_preserves_clamped_swiglu_layout():
    packed = _PackedExperts()
    expert = Glm5NextMoeExpertMLP(packed, 0)
    hidden_states = torch.tensor([[1.0, -1.0]])

    expected_gate, expected_up = torch.nn.functional.linear(hidden_states, packed.gate_up_proj[0]).chunk(2, dim=-1)
    expected = torch.nn.functional.linear(
        torch.nn.functional.silu(expected_gate.clamp(max=10.0)) * expected_up.clamp(min=-10.0, max=10.0),
        packed.down_proj[0],
    )
    torch.testing.assert_close(expert(hidden_states), expected)


def test_glm5_next_nope_embeddings_keep_sequence_and_zero_rotary_dimension():
    hidden_states = torch.empty(2, 7, 4, 16)

    cos, sin = glm5_next_nope_position_embeddings(hidden_states)

    assert cos.shape == sin.shape == (7, 0)
    assert cos.dtype == sin.dtype == hidden_states.dtype


def test_glm5_next_zero_rotary_dimension_has_no_modeled_rope_cost():
    from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo

    q = torch.empty((1, 7, 4, 8), dtype=torch.bfloat16, device="meta")
    cos, sin = glm5_next_nope_position_embeddings(q)
    rope = OpInvokeInfo(torch.ops.tensor_cast.apply_rope_inplace.default, (q, cos, sin, True, False, 0), {}, q)
    properties = rope.get_perf_properties()

    assert not properties.compute_ops
    assert properties.memory_read_bytes == 0
    assert properties.memory_write_bytes == 0
    assert properties.memory_readwrite_bytes == 0
    assert properties.extra_static_cost_count == 0


@pytest.mark.parametrize("tp_size, projection_tp_size", [(1, 1), (2, 1), (1, 2)])
def test_glm5_next_kda_patch_preserves_state_head_layout(tp_size, projection_tp_size):
    modeling_glm5_next = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from tensor_cast.core.input_generator import glm5_next_kda_state_shape
    from tensor_cast.layers.glm5_next import glm5_next_kda_forward
    from tensor_cast.layers.parallel_linear import ColumnParallelLinear, RowParallelLinear
    from tensor_cast.parallel_group import ParallelGroup
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
    from tensor_cast.performance_model.linear_attention import gated_delta_rule_ops
    from tensor_cast.runtime import Runtime

    cfg = Glm5NextTextConfig(hidden_size=32, linear_num_heads=4, linear_head_dim=8)
    group = ParallelGroup(0, [list(range(tp_size))], tp_size)
    with torch.device("meta"):
        module = modeling_glm5_next.Glm5NextTextLinearAttention(cfg, 0).to(torch.bfloat16)
    module.tensor_cast_tp_size = tp_size
    module.tensor_cast_tp_rank = 0
    for parent, name in [(module, n) for n in ("q_proj", "k_proj", "v_proj", "b_proj", "g_b_proj")] + [
        (module.forget_gate, "f_b_proj")
    ]:
        setattr(parent, name, ColumnParallelLinear(getattr(parent, name), group, group, head_num=4))
    module.o_proj = RowParallelLinear(module.o_proj, group, group, head_num=4)
    if projection_tp_size > 1:
        projection_group = ParallelGroup(0, [list(range(projection_tp_size))], projection_tp_size)
        module.tensor_cast_qkv_iproj_group = projection_group
        for name in ("q_proj", "k_proj", "v_proj", "b_proj"):
            projection = ColumnParallelLinear(getattr(module, name)._inner, projection_group, projection_group)
            setattr(module, name, projection)
            assert projection._inner.weight.shape[0] == projection.out_features // projection_tp_size
    metadata = SimpleNamespace(
        query_lens=torch.tensor([1, 1]), seq_lens=torch.tensor([20, 100]), is_decode_values=[True, True]
    )
    state = torch.empty(glm5_next_kda_state_shape(cfg, torch.bfloat16, tp_size, 2), device="meta", dtype=torch.uint8)
    # FP32 recurrent matrix plus kernel-1 (not kernel) convolution rows: the
    # current position is part of the projection output.
    assert state.shape == (2, 1600 // tp_size)
    hidden = torch.empty((1, 2, 32), device="meta", dtype=torch.bfloat16)
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        output = glm5_next_kda_forward(module, hidden, attention_meta=metadata, kv_cache_by_layers={0: state})
    assert output.shape == hidden.shape
    events = [e.op_invoke_info for e in runtime.event_list]
    core = next(info for info in events if info.func == torch.ops.tensor_cast.glm5_next_kda.default)
    conv_event = next(info for info in events if info.func == torch.ops.tensor_cast.glm5_next_kda_conv.default)
    norm = next(info for info in events if info.func == torch.ops.tensor_cast.linear_attn_gated_rmsnorm.default)
    assert events.index(norm) > events.index(core)
    assert norm.args[4] == "sigmoid"
    assert core.args[0].shape == (1, 2, 4 // tp_size, 8)
    assert conv_event.args[0].shape == (1, 2, 4 // tp_size, 8)
    assert conv_event.args[3].shape[:2] == (3, (4 // tp_size) * 8)
    assert core.args[5].shape == (1, 2, 3, 4 // tp_size, 8)
    props = core.get_perf_properties()
    assert props.memory_read_bytes >= state.numel()
    assert props.memory_write_bytes >= state.numel()
    expected_mma, _, expected_fp32_gp = gated_delta_rule_ops(1, 1, 4 // tp_size, 8, 8, use_recurrent=True)
    # Recurrent KDA runs on AIV: its contraction is FP32 vector work, not MMA.
    assert props.compute_ops[torch.float32].mma_ops == 0
    assert props.compute_ops[torch.float32].gp_ops >= 2 * (expected_mma + expected_fp32_gp)
    assert any("all_reduce" in str(info.func) for info in events) == (tp_size > 1)
    for collective in ("all_gather", "all_to_all"):
        assert sum(collective in str(info.func) for info in events) == (projection_tp_size > 1)


@pytest.mark.parametrize("pcp_size", [2, 4])
def test_glm5_next_kda_pcp_gathers_tokens_and_shards_heads(pcp_size):
    """PCP: all-gather the token slice, keep H/PCP heads, all-reduce, take local rows."""
    modeling_glm5_next = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from tensor_cast.core.input_generator import glm5_next_kda_state_shape
    from tensor_cast.core.pcp import build_pcp_batch_metadata
    from tensor_cast.layers.glm5_next import glm5_next_kda_forward
    from tensor_cast.layers.parallel_linear import ColumnParallelLinear, RowParallelLinear
    from tensor_cast.parallel_group import ParallelGroup
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
    from tensor_cast.runtime import Runtime

    local_tokens = 4
    global_tokens = local_tokens * pcp_size
    cfg = Glm5NextTextConfig(hidden_size=32, linear_num_heads=4, linear_head_dim=8)
    pcp_group = ParallelGroup(0, [list(range(pcp_size))], pcp_size)
    with torch.device("meta"):
        module = modeling_glm5_next.Glm5NextTextLinearAttention(cfg, 0).to(torch.bfloat16)
    # TP is disabled, so the PCP group doubles as the head-parallel group.
    module.tensor_cast_tp_size = pcp_size
    module.tensor_cast_tp_rank = 0
    module.tensor_cast_pcp_group = pcp_group
    for parent, name in [(module, n) for n in ("q_proj", "k_proj", "v_proj", "b_proj", "g_b_proj")] + [
        (module.forget_gate, "f_b_proj")
    ]:
        setattr(parent, name, ColumnParallelLinear(getattr(parent, name), pcp_group, pcp_group, head_num=4))
    module.o_proj = RowParallelLinear(module.o_proj, pcp_group, pcp_group, head_num=4, reduce_output=False)
    metadata = SimpleNamespace(
        query_lens=torch.tensor([local_tokens]),
        seq_lens=torch.tensor([global_tokens]),
        is_decode_values=[False],
        **build_pcp_batch_metadata([local_tokens], [global_tokens], pcp_size),
    )
    state = torch.empty(
        glm5_next_kda_state_shape(cfg, torch.bfloat16, 1, 1, pcp_size=pcp_size),
        device="meta",
        dtype=torch.uint8,
    )
    hidden = torch.empty((1, local_tokens, 32), device="meta", dtype=torch.bfloat16)
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        output = glm5_next_kda_forward(module, hidden, attention_meta=metadata, kv_cache_by_layers={0: state})
    # The rank keeps its own token slice; heads are the only sharded dimension.
    assert output.shape == hidden.shape
    events = [e.op_invoke_info for e in runtime.event_list]
    core = next(info for info in events if info.func == torch.ops.tensor_cast.glm5_next_kda.default)
    assert core.args[0].shape == (1, global_tokens, 4 // pcp_size, 8)
    assert core.args[4].shape == (1, global_tokens, 4 // pcp_size)
    assert core.args[9].tolist() == [global_tokens]
    assert core.args[10].tolist() == [global_tokens]
    gather = next(info for info in events if info.func == torch.ops.tensor_cast.all_gather.default)
    assert gather.args[0].shape == (1, local_tokens, 32)
    assert gather.args[1] == 1  # token dimension
    assert gather.args[3] == list(range(pcp_size))
    reduce = next(info for info in events if info.func == torch.ops.tensor_cast.all_reduce.default)
    assert reduce.args[0].shape == (1, global_tokens, 32)
    assert reduce.args[2] == list(range(pcp_size))
    # PCP keeps the gathered rows; the layer selects its own chunk afterwards.
    assert not any(info.func == torch.ops.tensor_cast.reduce_scatter.default for info in events)


def test_glm5_next_patch_declares_kda_projections_for_sharding():
    """The adapter declares the projections and leaves group choice to sharding."""
    modeling_glm5_next = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    from types import SimpleNamespace

    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from tensor_cast.model_config import ParallelConfig
    from tensor_cast.parallel_group import ParallelGroupManager
    from tensor_cast.transformers.builtin_model.glm5_next import patch_method_for_glm5_next

    cfg = Glm5NextTextConfig(hidden_size=32, linear_num_heads=4, linear_head_dim=8)
    with torch.device("meta"):
        linear_attn = modeling_glm5_next.Glm5NextTextLinearAttention(cfg, 0).to(torch.bfloat16)
    manager = ParallelGroupManager(
        ParallelConfig(world_size=4, tensor_parallel_size=2, prefill_context_parallel_size=2)
    )
    inner = torch.nn.Module()
    inner.add_module("attn", linear_attn)
    patch_method_for_glm5_next(SimpleNamespace(_inner=inner, parallel_group_manager=manager))

    assert linear_attn.tensor_cast_tp_size == 2
    assert linear_attn.tensor_cast_tp_rank == manager.tp_group.rank_in_group
    assert "forget_gate.f_b_proj" in linear_attn.tensor_cast_kda_head_projections
    assert linear_attn.tensor_cast_tp_group is manager.tp_group
    assert linear_attn.tensor_cast_pcp_group is manager.pcp_group


def test_glm5_next_kda_pcp_shards_heads_over_tp_pcp():
    """TP x PCP heads: TP partials reduce first, then the PCP scatter keeps the rows."""
    modeling_glm5_next = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from tensor_cast.core.input_generator import glm5_next_kda_state_shape
    from tensor_cast.core.pcp import build_pcp_batch_metadata
    from tensor_cast.layers.glm5_next import glm5_next_kda_forward
    from tensor_cast.layers.parallel_linear import ColumnParallelLinear, RowParallelLinear
    from tensor_cast.parallel_group import ParallelGroup
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
    from tensor_cast.runtime import Runtime

    tp_size, pcp_size, local_tokens = 2, 2, 4
    global_tokens = local_tokens * pcp_size
    cfg = Glm5NextTextConfig(hidden_size=32, linear_num_heads=4, linear_head_dim=8)
    tp_group = ParallelGroup(0, [[0, 1], [2, 3]], tp_size * pcp_size)
    pcp_group = ParallelGroup(0, [[0, 2], [1, 3]], tp_size * pcp_size)
    head_group = ParallelGroup(0, [list(range(tp_size * pcp_size))], tp_size * pcp_size)
    with torch.device("meta"):
        module = modeling_glm5_next.Glm5NextTextLinearAttention(cfg, 0).to(torch.bfloat16)
    from tensor_cast.transformers.transformations import _add_kda_pcp_shard_plan

    module.tensor_cast_kda_head_projections = (
        "q_proj",
        "k_proj",
        "v_proj",
        "b_proj",
        "forget_gate.f_b_proj",
        "g_b_proj",
    )
    plan = {}
    _add_kda_pcp_shard_plan(plan, module, tp_group, pcp_group, head_group)
    for path, (_, kwargs) in plan.items():
        parent_path, _, name = path.rpartition(".")
        parent = module.get_submodule(parent_path)
        wrapper = RowParallelLinear if name == "o_proj" else ColumnParallelLinear
        assert kwargs["tp_group"] is head_group
        setattr(parent, name, wrapper(getattr(parent, name), **kwargs))
    metadata = SimpleNamespace(
        query_lens=torch.tensor([local_tokens]),
        seq_lens=torch.tensor([global_tokens]),
        is_decode_values=[False],
        **build_pcp_batch_metadata([local_tokens], [global_tokens], pcp_size),
    )
    state = torch.empty(
        glm5_next_kda_state_shape(cfg, torch.bfloat16, tp_size, 1, pcp_size=pcp_size),
        device="meta",
        dtype=torch.uint8,
    )
    hidden = torch.empty((1, local_tokens, 32), device="meta", dtype=torch.bfloat16)
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        output = glm5_next_kda_forward(module, hidden, attention_meta=metadata, kv_cache_by_layers={0: state})
    assert output.shape == hidden.shape
    events = [e.op_invoke_info for e in runtime.event_list]
    core = next(info for info in events if info.func == torch.ops.tensor_cast.glm5_next_kda.default)
    # heads = H / (TP x PCP) = 1 for the gathered global token batch.
    assert core.args[0].shape == (1, global_tokens, 1, 8)
    reduces = [info for info in events if info.func == torch.ops.tensor_cast.all_reduce.default]
    # TP partial heads are summed first, then the PCP head partials on the
    # gathered rows; both keep the global token shape.
    assert [info.args[2] for info in reduces] == [[0, 1], [0, 2]]
    assert all(info.args[0].shape == (1, global_tokens, 32) for info in reduces)
    assert not any(info.func == torch.ops.tensor_cast.reduce_scatter.default for info in events)


@pytest.mark.parametrize("decode", [False, True])
def test_kda_single_token_phase_and_state_io(decode):
    """Decode recurrence is AIV vector work; prefill keeps Cube work and pool IO."""
    from tensor_cast.performance_model import OpInvokeInfo
    from tensor_cast.performance_model.linear_attention import gated_delta_rule_ops

    q = torch.empty((1, 1, 4, 8), device="meta", dtype=torch.bfloat16)
    state = torch.empty((1, 1600), device="meta", dtype=torch.uint8)
    args = (
        q,
        q,
        q,
        q,
        q.new_empty((1, 1, 4)),
        # conv output of the three Q/K/V streams (its own kernel now)
        q.new_empty((1, 1, 3, 4, 8)),
        q.new_empty(4),
        q.new_empty(32),
        state,
        torch.tensor([1]),
        torch.tensor([100 if decode else 1]),
        [decode],
        -5.0,
    )
    op = torch.ops.tensor_cast.glm5_next_kda.default
    props = OpInvokeInfo(op, args, {}, op(*args)).get_perf_properties()
    expected_mma, expected_hidden_gp, expected_fp32_gp = gated_delta_rule_ops(1, 1, 4, 8, 8, use_recurrent=decode)
    assert props.compute_ops[torch.float32].mma_ops == 0
    assert props.compute_ops[torch.bfloat16].mma_ops == (0 if decode else expected_mma)
    assert props.compute_ops[torch.bfloat16].gp_ops >= expected_hidden_gp
    assert props.compute_ops[torch.float32].gp_ops >= expected_fp32_gp + (expected_mma if decode else 0)
    # The conv kernel owns the intermediate write; KDA writes state + output.
    assert props.memory_write_bytes == state.numel() + q.numel() * 2
    assert (props.memory_readwrite_bytes == 0) == decode


@pytest.mark.parametrize("decode", [False, True])
def test_kda_multi_token_dispatch_follows_phase(decode):
    """MTP decode uses vector recurrent KDA; prefill keeps Cube chunk work."""
    from tensor_cast.performance_model import OpInvokeInfo
    from tensor_cast.performance_model.linear_attention import CHUNK_EXTRA_STATIC_KERNELS, gated_delta_rule_ops

    q = torch.empty((1, 6, 4, 8), device="meta", dtype=torch.bfloat16)
    # num_spec=5: six recurrent slots (5 draft + anchor) plus 8 conv history rows.
    state = torch.empty((1, 7680), device="meta", dtype=torch.uint8)
    args = (
        q,
        q,
        q,
        q,
        q.new_empty((1, 6, 4)),
        # conv output of the three Q/K/V streams (its own kernel now)
        q.new_empty((1, 6, 3, 4, 8)),
        q.new_empty(4),
        q.new_empty(32),
        state,
        torch.tensor([6]),
        torch.tensor([106 if decode else 6]),
        [decode],
        -5.0,
        5,
    )
    op = torch.ops.tensor_cast.glm5_next_kda.default
    props = OpInvokeInfo(op, args, {}, op(*args)).get_perf_properties()

    expected_mma, _, expected_fp32_gp = gated_delta_rule_ops(1, 6, 4, 8, 8, use_recurrent=decode)
    assert props.compute_ops[torch.float32].mma_ops == 0
    assert props.compute_ops[torch.bfloat16].mma_ops == (0 if decode else expected_mma)
    assert props.compute_ops[torch.float32].gp_ops >= expected_fp32_gp + (expected_mma if decode else 0)
    assert props.extra_static_cost_count == (1 if decode else 2 + CHUNK_EXTRA_STATIC_KERNELS)
    # Decode writes all six verify slots but reads only one initial matrix slot
    # (CopyStateIn) plus the conv history; prefill updates one recurrent slot.
    recurrent_matrix_bytes = 4 * 8 * 8 * 4
    conv_bytes = state.shape[1] - 6 * recurrent_matrix_bytes
    expected_state_write = (
        (6 * recurrent_matrix_bytes + conv_bytes) if decode else (recurrent_matrix_bytes + conv_bytes)
    )
    assert props.memory_write_bytes == expected_state_write + q.numel() * q.element_size()
    generic_read_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in (args[3], args[4], args[5], args[6], args[7])
    )
    expected_state_read = (recurrent_matrix_bytes + conv_bytes) if decode else 0
    assert props.memory_read_bytes == generic_read_bytes + expected_state_read


def test_glm5_next_kda_state_shape_tracks_spec_columns():
    """The state row reserves recurrent slots and conv history for speculation.

    Scenario: a four-head, head_dim-eight GLM5Next layer keeps one recurrent
    matrix slot per verify token plus the anchor (``num_spec + 1``), kernel-1
    conv history rows plus one per draft token, and keeps the legacy positional
    ``pcp_size`` argument meaning.
    """
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from tensor_cast.core.input_generator import glm5_next_kda_state_shape

    cfg = Glm5NextTextConfig(hidden_size=32, linear_num_heads=4, linear_head_dim=8)
    heads, dim = 4, 8
    recurrent = heads * dim * dim * 4
    conv_row = 3 * heads * dim * 2
    assert glm5_next_kda_state_shape(cfg, torch.bfloat16, 1, 2) == (2, recurrent + 3 * conv_row)
    # num_spec=2: three recurrent slots and kernel-1 + 2 conv history rows.
    assert glm5_next_kda_state_shape(cfg, torch.bfloat16, 1, 2, num_spec=2) == (2, 3 * recurrent + 5 * conv_row)
    # MTP 7: eight recurrent slots and ten conv history rows fit the kernel.
    assert glm5_next_kda_state_shape(cfg, torch.bfloat16, 1, 2, num_spec=7) == (2, 8 * recurrent + 10 * conv_row)
    # The trailing positional argument still selects PCP, not speculative depth.
    assert glm5_next_kda_state_shape(cfg, torch.bfloat16, 1, 4, 4) == glm5_next_kda_state_shape(
        cfg, torch.bfloat16, 1, 4, pcp_size=4
    )


def test_kda_state_pool_accepts_preallocated_rows():
    """Decode may use a state pool with more rows than active requests.

    Scenario: a two-row paged pool serves one active request. The KDA cost model
    must accept the larger allocation and charge only the active row's traffic.
    """
    from tensor_cast.performance_model import OpInvokeInfo

    q = torch.empty((1, 1, 4, 8), device="meta", dtype=torch.bfloat16)
    state = torch.empty((2, 1600), device="meta", dtype=torch.uint8)
    args = (
        q,
        q,
        q,
        q,
        q.new_empty((1, 1, 4)),
        q.new_empty((1, 1, 3, 4, 8)),
        q.new_empty(4),
        q.new_empty(32),
        state,
        torch.tensor([1]),
        torch.tensor([100]),
        [True],
        -5.0,
    )
    op = torch.ops.tensor_cast.glm5_next_kda.default
    props = OpInvokeInfo(op, args, {}, op(*args)).get_perf_properties()
    assert props.memory_write_bytes == state.shape[1] + q.numel() * 2
    assert props.memory_read_bytes < state.numel()


def test_kda_conv_emits_separate_kernel_cost():
    """The causal convolution is a separate kernel with its own IO and compute.

    Scenario: a one-token decode batch with four heads and head_dim eight runs
    the KDA convolution for the three Q/K/V streams. The op must return the
    packed [B, S, 3, H, D] layout and charge depthwise convolution plus SiLU
    elementwise work instead of hiding it inside the KDA composite.
    """
    from tensor_cast.performance_model import OpInvokeInfo

    q = torch.empty((1, 1, 4, 8), device="meta", dtype=torch.bfloat16)
    conv_weight = torch.empty((3, 32, 4), device="meta", dtype=torch.bfloat16)
    args = (q, q, q, conv_weight, torch.tensor([1]), torch.tensor([100]))
    op = torch.ops.tensor_cast.glm5_next_kda_conv.default
    out = op(*args)
    assert out.shape == (1, 1, 3, 4, 8)
    props = OpInvokeInfo(op, args, {}, out).get_perf_properties()
    expected_gp = 1 * 3 * 4 * 8 * (2 * 4 + 2)  # kernel taps + SiLU budget
    assert props.compute_ops[torch.bfloat16].gp_ops >= expected_gp
    assert props.memory_read_bytes > 0 and props.memory_write_bytes > 0
    with pytest.raises(ValueError, match="conv weight"):
        op(q, q, q, torch.empty((3, 31, 4), device="meta", dtype=torch.bfloat16), torch.tensor([1]), torch.tensor([1]))
    with pytest.raises(ValueError, match="query/seq"):
        op(q, q, q, conv_weight, torch.tensor([1, 2]), torch.tensor([100]))


def test_kda_op_rejects_bad_conv_out_and_models_softplus_gate():
    """KDA validates the separate conv output and keeps the no-lower-bound path.

    Scenario: the composite consumes the conv output in place of conv weights;
    a malformed conv output must be rejected, and a missing gate lower bound
    must use the softplus gate cost instead of the clamped-sigmoid cost.
    """
    from tensor_cast.performance_model import OpInvokeInfo

    q = torch.empty((1, 1, 4, 8), device="meta", dtype=torch.bfloat16)
    state = torch.empty((1, 1600), device="meta", dtype=torch.uint8)
    args = (
        q,
        q,
        q,
        q,
        q.new_empty((1, 1, 4)),
        q.new_empty((1, 1, 3, 4, 8)),
        q.new_empty(4),
        q.new_empty(32),
        state,
        torch.tensor([1]),
        torch.tensor([100]),
        [True],
        -5.0,
    )
    op = torch.ops.tensor_cast.glm5_next_kda.default
    bad = list(args)
    bad[5] = q.new_empty((1, 1, 4, 8))
    with pytest.raises(ValueError, match="three Q/K/V"):
        op(*bad)
    softplus_args = list(args)
    softplus_args[12] = None
    props = OpInvokeInfo(op, tuple(softplus_args), {}, op(*softplus_args)).get_perf_properties()
    assert props.compute_ops[torch.float32].gp_ops > 0


def test_glm5_next_quantization_scope_keeps_bf16_projections(tiny_glm5_next_path):
    """Measured GLM5Next quantization keeps KDA Q/K/V/O and MLA Q-LoRA BF16.

    Scenario: W8A8 dynamic quantization on the tiny GLM5Next model. The KDA
    layer's q/k/v/o projections and the MLA layer's q_a/q_b projections must
    stay ordinary linear modules, while KDA b_proj and MLA KV-A remain
    quantized per the measured reference scope.
    """
    from tensor_cast.core.model_runner import ModelRunner
    from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
    from tensor_cast.core.user_config import UserInputConfig
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.layers.quant_linear import TensorCastQuantLinear

    user = UserInputConfig(
        model_id=tiny_glm5_next_path,
        device=TEST_DEVICE.name,
        do_compile=False,
        num_queries=1,
        query_len=1,
        context_length=32,
        quantize_linear_action=QuantizeLinearAction.W8A8_DYNAMIC,
    )
    runner = ModelRunner(user)
    layers = runner.model.unwrap().language_model.layers
    kda = layers[0].self_attn
    mla = layers[3].self_attn

    def is_quantized(module):
        return isinstance(getattr(module, "_inner", module), TensorCastQuantLinear)

    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        assert not is_quantized(getattr(kda, name)), name
    for name in ("q_a_proj", "q_b_proj", "q_proj"):
        module = getattr(mla, name, None)
        if module is not None:
            assert not is_quantized(module), name
    assert is_quantized(kda.b_proj)
    assert is_quantized(mla.kv_a_proj_with_mqa)

    from tensor_cast.transformers.builtin_model.glm5_next import _exclude_unquantized_glm5_next_projections

    _exclude_unquantized_glm5_next_projections(SimpleNamespace(model_config=SimpleNamespace(quant_config=None)))


def test_kpool_scores_pools_and_preserves_tail_width():
    from tensor_cast.performance_model import OpInvokeInfo

    q = torch.empty((1, 2, 4, 8), device="meta", dtype=torch.bfloat16)
    args = (
        q,
        q.new_empty((1, 2, 8)),
        q.new_empty((1, 2, 8)),
        q.new_empty((1, 2, 4)),
        q.new_empty((4, 8)),
        q.new_empty((8, 128, 17)),
        torch.tensor([1, 1]),
        torch.tensor([16, 33]),
        4,
        8,
        True,
    )
    op = torch.ops.tensor_cast.glm5_next_kpool_indexer.default
    out = op(*args)
    props = OpInvokeInfo(op, args, {}, out).get_perf_properties()
    assert out.shape == (1, 2, 11)
    assert out.dtype == torch.int32
    assert props.compute_ops[torch.float32].mma_ops == 2 * (4 + 9) * 4 * 8
    without_tail = op(*args[:-1], False)
    assert without_tail.shape[-1] == 8


def test_clamped_swiglu_compiles_as_one_activation():
    from tensor_cast.compilation import get_backend
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
    from tensor_cast.runtime import Runtime

    def activation(gate, up):
        return torch.ops.tensor_cast.clamped_swiglu(gate, up, 7.0)

    compiled = torch.compile(activation, backend=get_backend(), fullgraph=True)
    x = torch.empty((2, 4), dtype=torch.bfloat16, device="meta")
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        compiled(x, x.clone())
    names = [str(e.op_invoke_info.func) for e in runtime.event_list]
    assert names.count("tensor_cast.clamped_swiglu.default") == 1
    assert not any("clamp_" in name for name in names)
    activation_event = next(
        e.op_invoke_info
        for e in runtime.event_list
        if e.op_invoke_info.func == torch.ops.tensor_cast.clamped_swiglu.default
    )
    assert activation_event.get_perf_properties().compute_ops[torch.bfloat16].gp_ops == x.numel() * 11


@pytest.fixture
def tiny_glm5_next_path(tmp_path):
    from transformers.models.glm5_next.configuration_glm5_next import (
        Glm5NextConfig,
        Glm5NextTextConfig,
        Glm5NextVisionConfig,
    )

    text = Glm5NextTextConfig(
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=0,
        v_head_dim=8,
        linear_num_heads=4,
        linear_head_dim=8,
        index_n_heads=4,
        index_head_dim=8,
        index_topk=8,
        index_kpool=4,
        vocab_size=64,
        rms_norm_eps=1e-5,
        pad_token_id=0,
        eos_token_id=1,
        layer_types=["linear_attention"] * 3 + ["deepseek_sparse_attention"],
        mlp_layer_types=["dense"] * 3 + ["sparse"],
        indexer_types=["full"] * 4,
        num_nextn_predict_layers=1,
    )
    vision = Glm5NextVisionConfig(hidden_size=32, out_hidden_size=32, intermediate_size=64, depth=1, num_heads=4)
    cfg = Glm5NextConfig(text_config=text.to_dict(), vision_config=vision.to_dict())
    cfg.architectures = ["Glm5NextForConditionalGeneration"]
    cfg.image_token_id = 2
    cfg.video_token_id = 3
    cfg.save_pretrained(tmp_path)
    return str(tmp_path)


@pytest.mark.parametrize("tp,query_len,context", [(1, 1, 32), (2, 1, 32), (1, 7, 0)])
def test_glm5_next_model_compiled_semantic_coverage(tiny_glm5_next_path, tp, query_len, context):
    from tensor_cast.core.model_runner import ModelRunner
    from tensor_cast.core.input_generator import generate_inputs
    from tensor_cast.core.user_config import UserInputConfig
    from tensor_cast.device import TEST_DEVICE

    user = UserInputConfig(
        model_id=tiny_glm5_next_path,
        device=TEST_DEVICE.name,
        do_compile=True,
        world_size=tp,
        tp_size=tp,
        num_queries=2,
        query_len=query_len,
        context_length=context,
    )
    runner = ModelRunner(user)
    inputs = generate_inputs(runner.model, runner.request_info_default)
    assert inputs["kv_cache_by_layers"][0].dtype == torch.uint8
    assert inputs["kv_cache_by_layers"][0].shape[0] == 2
    assert inputs["indexer_cache_by_layers"][3].shape[-1] == 17
    result = runner.run_inference(generate_inputs_func=generate_inputs)
    event_names = {event["name"] for event in result.runtime_event_list}
    assert {
        "tensor_cast.glm5_next_kda.default",
        "tensor_cast.glm5_next_kpool_indexer.default",
        "tensor_cast.hc_pre_inv_rms.default",
        "tensor_cast.hc_pre_sinkhorn.default",
        "tensor_cast.hc_post.default",
        "tensor_cast.mhc_head.default",
        "tensor_cast.clamped_swiglu.default",
    } <= event_names
    assert "tensor_cast.linear_attention.default" not in event_names
    assert not any(name.startswith("aten.clamp") for name in event_names)
    assert "aten.mean.dim" not in event_names


@pytest.mark.parametrize("num_mtp_tokens,tp,fp8", [(1, 1, False), (3, 2, True)])
def test_glm5_next_mtp_compiled_nope_path(tiny_glm5_next_path, num_mtp_tokens, tp, fp8):
    from tensor_cast.core.model_runner import ModelRunner
    from tensor_cast.core.quantization.datatypes import QuantizeAttentionAction, QuantizeLinearAction
    from tensor_cast.core.user_config import UserInputConfig
    from tensor_cast.device import TEST_DEVICE

    user = UserInputConfig(
        model_id=tiny_glm5_next_path,
        device=TEST_DEVICE.name,
        do_compile=True,
        num_mtp_tokens=num_mtp_tokens,
        world_size=tp,
        tp_size=tp,
        quantize_linear_action=QuantizeLinearAction.FP8 if fp8 else QuantizeLinearAction.W8A8_DYNAMIC,
        quantize_attention_action=QuantizeAttentionAction.FP8 if fp8 else QuantizeAttentionAction.DISABLED,
        num_queries=1,
        query_len=1,
        context_length=32,
    )
    runner = ModelRunner(user)
    assert runner.model._inner.rotary_emb is None
    result = runner.run_inference()
    indexer_event = next(
        event for event in result.runtime_event_list if event["name"] == "tensor_cast.glm5_next_kpool_indexer.default"
    )
    assert indexer_event["call_times"] == num_mtp_tokens + 1


@pytest.mark.parametrize("returns_tuple", [False, True])
def test_glm5_next_hc_mtp_normalizes_decoder_output(returns_tuple):
    from tensor_cast.layers.deepseek_v4 import HyperConnectedMultiTokenPredictorLayer

    class DecoderBlock(torch.nn.Module):
        def forward(self, hidden_states, *, position_ids, position_embeddings, input_ids, **kwargs):
            self.received = (hidden_states.shape, position_ids, position_embeddings, input_ids, kwargs)
            if returns_tuple:
                return hidden_states, torch.tensor([0])
            return hidden_states

    config = SimpleNamespace(hidden_size=4, rms_norm_eps=1e-5, hc_mult=2)
    decoder = DecoderBlock()
    predictor = HyperConnectedMultiTokenPredictorLayer(config, decoder)
    embeds = torch.randn(1, 2, 4)
    previous = torch.randn(1, 2, 4)
    position_ids = torch.arange(2).unsqueeze(0)
    mtp_input_ids = torch.ones(1, 2, dtype=torch.long)

    output = predictor(
        embeds,
        position_ids,
        previous,
        position_embeddings=None,
        mtp_input_ids=mtp_input_ids,
        attention_meta="decode",
    )

    assert predictor.hc_mult == 2
    assert output.shape == embeds.shape
    shape, received_positions, received_embeddings, received_ids, received_kwargs = decoder.received
    assert shape == (1, 2, 2, 4)
    assert received_positions is position_ids
    assert received_embeddings is None
    assert received_ids is mtp_input_ids
    assert received_kwargs == {"attention_meta": "decode"}


def test_glm5_next_visual_tp_compile(tiny_glm5_next_path):
    from tensor_cast.core.input_generator import generate_inputs
    from tensor_cast.core.model_runner import ModelRunner
    from tensor_cast.core.user_config import UserInputConfig
    from tensor_cast.device import TEST_DEVICE

    user = UserInputConfig(
        model_id=tiny_glm5_next_path,
        device=TEST_DEVICE.name,
        do_compile=True,
        world_size=2,
        tp_size=2,
        vision_tp_size=2,
        num_queries=1,
        query_len=1,
        context_length=0,
        image_batch_size=1,
        image_height=28,
        image_width=28,
    )
    runner = ModelRunner(user)
    inputs = generate_inputs(runner.model, runner.request_info_default)
    # GLM5Next's official resize policy has a 16-token minimum.  A 28x28
    # image is therefore resized to 112x112, yielding an 8x8 patch grid.
    assert inputs["pixel_values"].shape[0] == 64
    result = runner.run_inference(generate_inputs_func=generate_inputs)
    event_names = {event["name"] for event in result.runtime_event_list}
    assert "tensor_cast.all_reduce.default" in event_names


@pytest.mark.parametrize(
    "block_type, spec_step_idx",
    [("linear_attention", None), ("deepseek_sparse_attention", 0)],
)
def test_glm5_next_decoder_forwards_pcp_context_to_the_moe(block_type, spec_step_idx):
    """The decoder hands PCP metadata/mode to the MoE and attention wrappers."""
    from types import SimpleNamespace

    from tensor_cast.layers.glm5_next import glm5_next_decoder_forward

    seen = {}

    class _Hc(torch.nn.Module):
        hc_mult = 1

        def forward(self, streams):
            return None, None, streams[..., 0, :]

    class _Norm(torch.nn.Module):
        def forward(self, hidden):
            return hidden

    class _Attn(torch.nn.Module):
        def forward(self, hidden=None, hidden_states=None, **kwargs):
            values = hidden if hidden is not None else hidden_states
            seen["pcp_mode"] = kwargs.get("pcp_mode")
            if block_type == "linear_attention":
                return values
            return values, None, None

    class _Mlp(torch.nn.Module):
        pcp_group = object()

        def forward(self, hidden, attention_meta=None, pcp_mode=None):
            seen["meta"] = attention_meta
            seen["mlp_mode"] = pcp_mode
            return hidden

    layer = SimpleNamespace(
        attn_hc=_Hc(),
        ffn_hc=_Hc(),
        input_layernorm=_Norm(),
        post_attention_layernorm=_Norm(),
        self_attn=_Attn(),
        mlp=_Mlp(),
        block_type=block_type,
        hc_mult=1,
    )
    hidden = torch.zeros(1, 4, 1, 32, device="meta")
    meta = SimpleNamespace(pcp_restore_idx=torch.zeros(8, dtype=torch.long))
    output, topk_indices = glm5_next_decoder_forward(
        layer,
        hidden,
        attention_meta=meta,
        spec_step_idx=spec_step_idx if spec_step_idx is not None else None,
    )
    assert tuple(output.shape) == (1, 4, 1, 32)
    assert topk_indices is None
    assert seen["meta"] is meta
    assert seen["mlp_mode"] == ("global" if spec_step_idx == 0 else None)
    assert seen["pcp_mode"] == ("global" if spec_step_idx == 0 else None)


def test_glm_router_bf16_output_and_grouped_fp32_gating():
    """GLM5Next router: BF16 linear meta shape plus grouped FP32 sigmoid gating.

    Scenario: the router linear consumes BF16 hidden states and weights and
    emits BF16 logits [tokens, experts]; the gating op then consumes FP32
    logits and correction bias, selects top-k experts inside the top-k groups,
    normalizes the chosen sigmoid weights, and applies route_scale. The test
    checks the meta shape/dtype and the exact grouped top-k selection and
    weights against a reference implementation.
    """
    x = torch.empty((3, 16), dtype=torch.bfloat16, device="meta")
    w = torch.empty((8, 16), dtype=torch.bfloat16, device="meta")
    logits_meta = torch.ops.tensor_cast.glm5_next_router_linear(x, w)
    assert logits_meta.shape == (3, 8)
    assert logits_meta.dtype == torch.bfloat16

    logits = torch.tensor([[0.3, -0.4, 0.1, 0.9, -0.7, 0.8, -0.2, 0.5]], dtype=torch.float32)
    bias = torch.tensor([0.1, 0.0, 0.3, -0.2, 0.0, 0.1, 0.0, -0.1], dtype=torch.float32)
    weights, indices = torch.ops.tensor_cast.glm5_next_moe_gating_topk(logits, bias, 2, 2, 1, True, 2.0)
    scores = logits.sigmoid()
    choices = scores + bias
    group = choices.view(1, 2, 4).topk(2, dim=-1)[0].sum(-1).topk(1, dim=-1)[1]
    mask = torch.zeros((1, 2), dtype=torch.bool).scatter_(1, group, True)
    expected_indices = choices.masked_fill(~mask.unsqueeze(-1).expand(1, 2, 4).reshape_as(choices), float("-inf")).topk(
        2, dim=-1
    )[1]
    expected_weights = scores.gather(1, expected_indices)
    expected_weights = 2 * expected_weights / (expected_weights.sum(-1, keepdim=True) + 1e-20)
    assert torch.equal(indices, expected_indices)
    torch.testing.assert_close(weights, expected_weights)


def test_glm_gating_rejects_experts_not_divisible_by_num_groups():
    """Grouped gating must reject an experts-per-group layout that is not exact.

    Scenario: 4 tokens with 5 experts split into 2 groups cannot form equal
    groups; reshape would silently mix experts from different tokens instead
    of returning a valid routing result, so the op must raise before reshaping.
    """
    logits = torch.zeros((4, 5), dtype=torch.float32)
    bias = torch.zeros((5,), dtype=torch.float32)
    with pytest.raises(ValueError, match="num_groups"):
        torch.ops.tensor_cast.glm5_next_moe_gating_topk(logits, bias, 2, 2, 1, True, 2.0)


def test_glm_gating_top_k_bounded_by_selected_group_capacity():
    """top_k may equal, but not exceed, the expert capacity of selected groups.

    Scenario: 2 tokens with 8 experts in 2 groups and topk_groups=1 give a
    selected-group capacity of 4 experts. Requesting top_k=4 is valid and all
    returned experts come from one group; requesting top_k=5 must raise instead
    of filling padding slots with masked experts from the unselected group.
    """
    logits = torch.zeros((2, 8), dtype=torch.float32)
    bias = torch.zeros((8,), dtype=torch.float32)
    bias[:4] = 1.0  # Force group 0 to be selected.

    weights, indices = torch.ops.tensor_cast.glm5_next_moe_gating_topk(logits, bias, 4, 2, 1, True, 2.0)
    assert weights.shape == (2, 4)
    assert indices.shape == (2, 4)
    assert bool((indices < 4).all())
    torch.testing.assert_close(weights.sum(-1), torch.full((2,), 2.0))

    with pytest.raises(ValueError, match="top_k"):
        torch.ops.tensor_cast.glm5_next_moe_gating_topk(logits, bias, 5, 2, 1, True, 2.0)
    with pytest.raises(ValueError, match="topk_groups"):
        torch.ops.tensor_cast.glm5_next_moe_gating_topk(logits, bias, 1, 2, 3, True, 2.0)


def test_glm_gating_rejects_non_2d_logits_and_bad_bias_shape():
    """Gating must reject non-2D logits and bias shapes that broadcast per token.

    Scenario: a 3D logits tensor cannot describe [tokens, experts]; and a
    bias shaped [4, 1] with [4, 8] logits would silently broadcast one value
    across all experts for a token instead of applying an expert-level bias.
    Both must raise ValueError, while bias shapes [experts] and
    [tokens, experts] remain accepted.
    """
    bias_vector = torch.zeros((8,), dtype=torch.float32)
    with pytest.raises(ValueError, match="2D logits"):
        torch.ops.tensor_cast.glm5_next_moe_gating_topk(
            torch.zeros((2, 2, 8), dtype=torch.float32), bias_vector, 2, 2, 1, True, 2.0
        )

    logits = torch.zeros((4, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match="bias"):
        torch.ops.tensor_cast.glm5_next_moe_gating_topk(
            logits, torch.zeros((4, 1), dtype=torch.float32), 2, 2, 1, True, 2.0
        )

    weights, indices = torch.ops.tensor_cast.glm5_next_moe_gating_topk(
        logits, torch.zeros((4, 8), dtype=torch.float32), 2, 2, 1, True, 2.0
    )
    assert weights.shape == (4, 2)
    assert indices.shape == (4, 2)


@pytest.mark.parametrize("decode,query_len", [(False, 3), (True, 2)])
def test_glm5_next_dsa_packed_sparse_prefill_uses_c8_cache(tiny_glm5_next_path, decode, query_len):
    """Quantized GLM5Next prefill/decode uses packed C8 sparse KV and latent V.

    Scenario: FP8 attention quantization with W8A8 projections on the tiny
    GLM5Next model. The sparse DSA layer must allocate a packed C8 cache row
    (latent bytes plus per-128-channel FP32 scale bytes, NoPE), write it via
    ``sfa_c8_local_cache_write``, dispatch quantized sparse attention without
    MLAPO, keep V-up unquantized, and avoid materializing the expanded KV
    projection in both prefill and decode.
    """
    from tensor_cast.core.input_generator import generate_inputs
    from tensor_cast.core.model_runner import ModelRunner
    from tensor_cast.core.quantization.datatypes import QuantizeAttentionAction, QuantizeLinearAction
    from tensor_cast.core.user_config import UserInputConfig
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.layers.glm5_next import Glm5NextSparseAttention

    layout = Glm5NextSparseAttention.cache_layout(
        SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=0), torch.float8_e4m3fn
    )
    assert layout.main_bytes_per_token == 528
    assert layout.indexer_scale_dtype is torch.float32
    assert (
        Glm5NextSparseAttention.cache_layout(SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=0), torch.bfloat16)
        is None
    )

    user = UserInputConfig(
        model_id=tiny_glm5_next_path,
        device=TEST_DEVICE.name,
        do_compile=False,
        num_queries=1,
        decode=decode,
        query_len=query_len,
        context_length=32,
        quantize_linear_action=QuantizeLinearAction.W8A8_DYNAMIC,
        quantize_attention_action=QuantizeAttentionAction.FP8,
    )
    runner = ModelRunner(user)
    inputs = generate_inputs(runner.model, runner.request_info_default)
    sparse_cache = inputs["kv_cache_by_layers"][3]
    assert sparse_cache.dtype == torch.uint8
    assert sparse_cache.shape[-1] == 20
    result = runner.run_inference(generate_inputs_func=generate_inputs)
    names = [event["name"] for event in result.runtime_event_list]
    assert "tensor_cast.sfa_c8_local_cache_write.default" in names
    assert "tensor_cast.mla_sparse_attention_quant.default" in names
    assert not any("mlapo" in name for name in names)
    assert "tensor_cast.mla_kv_projection.default" not in names
    assert "tensor_cast.mla_v_up_projection.default" in names


def test_glm5_next_packed_cache_writer_handles_padding_pcp_and_missing_slots():
    """Packed C8 writer rounds groups to 128, gathers PCP rows, and guards slots.

    Scenario: a 200-channel latent needs two 128-padded groups (208-byte cache
    row); a PCP prefill gathers per-rank components into the global cache write,
    while already-global MTP rows are written directly; a metadata without slot
    mapping must be a no-op.
    """
    from tensor_cast.layers.glm5_next import Glm5NextSparseAttention

    class FakePcp:
        world_size = 2

        def all_gather(self, value, dim=0):
            return torch.cat([value, value], dim=dim)

    layout = Glm5NextSparseAttention.cache_layout(
        SimpleNamespace(kv_lora_rank=200, qk_rope_head_dim=0), torch.float8_e4m3fn
    )
    assert layout.main_bytes_per_token == 208
    layer = SimpleNamespace(
        quant_config=SimpleNamespace(get_quant_dtype=lambda: torch.float8_e4m3fn),
        pcp_group=FakePcp(),
    )
    meta = SimpleNamespace(
        slot_mapping=torch.zeros(2, dtype=torch.long, device="meta"),
        pcp_slot_mapping=torch.zeros(4, dtype=torch.long, device="meta"),
    )
    Glm5NextSparseAttention._write_prefill_mla_cache(
        layer,
        torch.empty(2, 16, device="meta"),
        torch.empty(2, 0, dtype=torch.bfloat16, device="meta"),
        torch.empty(4, 20, dtype=torch.uint8, device="meta"),
        meta,
    )
    Glm5NextSparseAttention._write_prefill_mla_cache(
        layer,
        torch.empty(4, 16, device="meta"),
        torch.empty(4, 0, dtype=torch.bfloat16, device="meta"),
        torch.empty(4, 20, dtype=torch.uint8, device="meta"),
        meta,
        already_global=True,
    )

    no_slots = SimpleNamespace(slot_mapping=None, pcp_slot_mapping=None)
    Glm5NextSparseAttention._write_prefill_mla_cache(
        layer,
        torch.empty(2, 16, device="meta"),
        torch.empty(2, 0, dtype=torch.bfloat16, device="meta"),
        torch.empty(2, 20, dtype=torch.uint8, device="meta"),
        no_slots,
    )

    # Non-128-aligned latent uses two padded groups; the meta cache path skips
    # the byte write while still exercising the padding and layout checks.
    layer_meta = SimpleNamespace(
        quant_config=SimpleNamespace(get_quant_dtype=lambda: torch.float8_e4m3fn),
        pcp_group=SimpleNamespace(world_size=1),
    )
    meta_slots = SimpleNamespace(
        slot_mapping=torch.zeros(2, dtype=torch.long, device="meta"),
        pcp_slot_mapping=None,
    )
    Glm5NextSparseAttention._write_prefill_mla_cache(
        layer_meta,
        torch.empty(2, 200, device="meta"),
        torch.empty(2, 0, dtype=torch.bfloat16, device="meta"),
        torch.empty(2, 208, dtype=torch.uint8, device="meta"),
        meta_slots,
    )


def test_sfa_c8_cache_write_accepts_uint8_byte_cache():
    """Packed C8 cache write must accept the uint8 byte cache from input_generator.

    Scenario: the input generator allocates packed sparse caches as uint8; the
    same packed row bytes (latent + empty RoPE + FP32 scales) must land in the
    selected rows without requiring an int8 cache allocation.
    """
    ops = torch.ops.tensor_cast
    latent = torch.arange(12.0).reshape(3, 4).to(torch.float8_e4m3fn)
    rope = torch.empty(3, 0, dtype=torch.bfloat16)
    scales = torch.arange(3.0).reshape(3, 1) + 1
    cache = torch.zeros(4, 8, dtype=torch.uint8)
    ops.sfa_c8_local_cache_write(latent, rope, scales, cache, torch.tensor([0, 2, 3]))
    expected = torch.cat([part.contiguous().view(torch.uint8) for part in (latent, rope, scales)], dim=-1)
    assert torch.equal(cache[[0, 2, 3]], expected)
    assert not bool(cache[1].any())
    with pytest.raises(TypeError, match="int8 or uint8"):
        ops.sfa_c8_local_cache_write(
            latent, rope, scales, torch.zeros(4, 8, dtype=torch.float8_e4m3fn), torch.tensor([0])
        )


@pytest.mark.parametrize("do_compile", [False, True])
def test_glm5_next_mtp_profile_replays_draft_tokens_and_shares_lm_head(tiny_glm5_next_path, do_compile):
    """GLM5Next MTP uses sparse-attention draft blocks and the target LM head.

    Scenario: a tiny GLM5Next decode batch requests five MTP tokens while the
    checkpoint declares one physical nextn layer. The MTP layer must be
    classified as sparse-attention (own paged KV cache, not KDA state), the
    draft predictor must reuse the target LM head, and the single-token draft
    replay must cycle the one physical block across multiple later draft steps
    without leaking verify-window sampling metadata, in both eager and compiled
    execution.
    """
    from tensor_cast.core.input_generator import generate_inputs
    from tensor_cast.core.model_runner import ModelRunner
    from tensor_cast.core.user_config import UserInputConfig
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.layers.dflash import resolve_target_embed_and_lm_head
    from tensor_cast.layers.mtp import MtpWrapper

    user = UserInputConfig(
        model_id=tiny_glm5_next_path,
        device=TEST_DEVICE.name,
        do_compile=do_compile,
        num_mtp_tokens=5,
        num_queries=2,
        decode=True,
        query_len=6,
        context_length=32,
    )
    runner = ModelRunner(user)
    wrapper = runner.model
    while hasattr(wrapper, "_inner") and not isinstance(wrapper, MtpWrapper):
        wrapper = wrapper._inner
    assert isinstance(wrapper, MtpWrapper)
    assert wrapper.mtp_config.num_mtp_layers == 1
    assert wrapper.mtp_config.num_speculative_tokens == 5
    assert wrapper.mtp_config.speculative_token_count == 5
    assert wrapper.mtp_config.mtp_attention_layer_type == "deepseek_sparse_attention"
    assert wrapper.mtp_config.share_target_lm_head is True
    _, target_head = resolve_target_embed_and_lm_head(runner.model)
    assert wrapper.mtp._shared_lm_head is target_head

    inputs = generate_inputs(runner.model, runner.request_info_default)
    target_layers = wrapper.mtp.mtp_start_layer_idx
    total_layers = len(inputs["kv_cache_by_layers"])
    assert total_layers == target_layers + 1
    for layer_idx in range(target_layers, total_layers):
        assert not getattr(inputs["kv_cache_by_layers"][layer_idx], "tensor_cast_fixed_cache", False)
    result = runner.run_inference(generate_inputs_func=generate_inputs)
    assert result.execution_time_s["analytic"] > 0
