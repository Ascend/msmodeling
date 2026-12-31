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
from torch.fx.experimental.proxy_tensor import make_fx

from tensor_cast.core.quantization.config import create_quant_config
from tensor_cast.device import DeviceProfile, TEST_DEVICE
from tensor_cast.layers import internal
from tensor_cast.layers.dspark import DsparkWrapper
from tensor_cast.layers.kda_projection_tp import (
    FusedKimiQKVProjection,
    PaddedKimiBetaProjection,
    project_owner_inputs,
    restore_owner_projections,
)
from tensor_cast.layers.kimi_k31_local_tp import LocalTokenParallelMLP, local_output_projection
from tensor_cast.layers.moe_layer import ParallelMoELayer
from tensor_cast.layers.parallel_linear import ColumnParallelLinear, RowParallelLinear
from tensor_cast.layers.quant_linear import QuantLinearBase, TensorCastQuantLinear
from tensor_cast.model_config import DsparkConfig, LinearQuantConfig, ModelConfig, ParallelConfig, QuantConfig
from tensor_cast.parallel_group import ParallelGroupManager
from tensor_cast.performance_model import OpInvokeInfo
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.bound_analyzer import BoundAnalyzer
from tensor_cast.performance_model.op_estimator_registry import get_op_estimator
from tensor_cast.quantize_utils import LinearQuantType, QuantGranularity
from tensor_cast.runtime import Runtime
from tensor_cast.transformers.builtin_model.kimi_k31 import configure_deployment_precision
from tensor_cast.transformers.custom_model_registry import get_language_layers
from tensor_cast.transformers.transformations import (
    _get_shared_expert_tp_group,
    _validate_shared_expert_mx_tp_shard,
    shard_model_by_tp,
)


@pytest.mark.parametrize("width", [12, 16, 24])
@pytest.mark.parametrize("bias", [False, True])
def test_k31_beta_pads_resident_gemm_but_returns_only_valid_heads(width, bias):
    layer = torch.nn.Linear(4, width, bias=bias)
    inputs = torch.randn(3, 4)
    expected = layer(inputs)
    projection = PaddedKimiBetaProjection(layer)
    torch.testing.assert_close(projection(inputs), expected)
    assert layer.weight.shape == (((width + 15) // 16) * 16, 4)


def test_k31_fused_norm_preserves_sigmoid_cost_and_shards_heads():
    core = torch.randn(2, 3, 16, 4)
    gate = torch.randn_like(core)
    weight = torch.randn(4)
    expected = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + 1e-6)
    args = (core, gate, weight, 1e-6)
    fused = torch.ops.tensor_cast.kimi_k31_gated_rmsnorm_transpose.default
    regular = torch.ops.tensor_cast.linear_attn_gated_rmsnorm.default
    packed = fused(*args, 8)
    assert packed.shape == (8, 6, 2, 4)
    torch.testing.assert_close(packed.permute(1, 0, 2, 3).reshape_as(core), expected * weight * gate.sigmoid())
    regular_args = (*args, "sigmoid")
    fused_info = OpInvokeInfo(fused, (*args, 8), {}, packed)
    regular_info = OpInvokeInfo(regular, regular_args, {}, regular(*regular_args))
    fused_cost = OpInvokeInfo.get_op_properties_functor(fused)(fused_info)
    regular_cost = OpInvokeInfo.get_op_properties_functor(regular)(regular_info)
    assert fused_cost.compute_ops[torch.float32].gp_ops == regular_cost.compute_ops[torch.float32].gp_ops


def test_k31_post_sfa_gate_fuses_sigmoid_and_multiply():
    attention, gate = torch.randn(4, 16), torch.randn(4, 16)
    torch.testing.assert_close(
        torch.ops.tensor_cast.kimi_k31_post_sfa_gate(attention, gate), attention * torch.sigmoid(gate)
    )


@pytest.mark.parametrize("action", ["W8A8_MXFP", "W8A8_DYNAMIC", "DISABLED"])
def test_k31_local_precision_rebinds_fused_qkv_after_conversion(action):
    groups = ParallelGroupManager(ParallelConfig(world_size=8, rank=0, qkv_iproj_tp_size=8))
    group = groups.qkv_iproj_tp_group
    kda = torch.nn.Module()
    for name in ("q_proj", "k_proj", "v_proj"):
        setattr(kda, name, ColumnParallelLinear(torch.nn.Linear(32, 96, bias=False, device="meta"), group, group))
    for name in ("q_conv1d", "k_conv1d", "v_conv1d", "f_a_proj", "f_b_proj", "b_proj", "g_proj", "o_proj"):
        setattr(kda, name, torch.nn.Linear(32, 32, bias=False, device="meta"))
    kda.o_norm = torch.nn.LayerNorm(32, device="meta")
    kda.A_log = torch.nn.Parameter(torch.empty(32, device="meta"))
    kda.dt_bias = torch.nn.Parameter(torch.empty(32, device="meta"))
    kda.tensor_cast_qkv_iproj_group = group
    stale = FusedKimiQKVProjection.from_projections((kda.q_proj, kda.k_proj, kda.v_proj))
    kda.tensor_cast_fused_qkv_projection = stale
    model = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="kimi_k31"),
        _inner=kda,
        model_config=SimpleNamespace(
            parallel_config=groups.parallel_config,
            quant_config=create_quant_config(quantize_non_expert_linear_action=action),
        ),
    )
    configure_deployment_precision(model)
    fused = kda.tensor_cast_fused_qkv_projection
    assert fused is not stale
    assert fused.layers[0] is kda.q_proj._inner
    if action == "DISABLED":
        assert isinstance(fused.layers[0], torch.nn.Linear)
    else:
        expected = LinearQuantType.MXFP8 if action == "W8A8_MXFP" else LinearQuantType.W8A8
        assert fused.layers[0].quant_config.quant_type == expected
        assert fused.layers[0].qweight.shape == (12, 32)
    assert fused(torch.empty(64, 32, device="meta")).shape == (64, 36)


@pytest.mark.parametrize("head_packed", [False, True])
def test_k31_output_exchanges_head_shards_before_mm_reduce_scatter(head_packed):
    hidden = torch.arange(3 * 16, dtype=torch.float32).reshape(3, 16)
    calls = []

    def all_to_all(packed, output_splits, input_splits):
        torch.testing.assert_close(packed, hidden.reshape(3, 8, 2).transpose(0, 1).reshape(24, 2))
        assert output_splits == input_splits == [3] * 8
        calls.append("exchange")
        return packed

    group = SimpleNamespace(world_size=8, rank=0, rank_group=list(range(8)), all_to_all=all_to_all)
    projection = SimpleNamespace(tp_group=group, _inner=torch.nn.Linear(2, 4, bias=False))
    inputs = hidden.reshape(3, 8, 1, 2).transpose(0, 1) if head_packed else hidden
    out = local_output_projection(inputs, projection, head_packed=head_packed)
    assert out.shape == (3, 4)
    assert calls == ["exchange"]


@pytest.mark.parametrize(
    ("rows", "width", "expected"),
    [(32, 1536, "memory_bound"), (512, 16, "communication_bound")],
)
def test_k31_fused_output_accounting_and_dominant_bound(rows, width, expected):
    device = DeviceProfile.all_device_profiles["ATLAS_800_A2_376T_64G"]
    x = torch.empty(rows, width, dtype=torch.bfloat16, device="meta")
    weight = torch.empty(7168, width, dtype=x.dtype, device=x.device)
    op = torch.ops.tensor_cast.kimi_k31_mm_reduce_scatter.default
    args = (x, weight, 0, list(range(8)))
    info = OpInvokeInfo(op, args, {}, op(*args))
    properties = OpInvokeInfo.get_op_properties_functor(op)(info)
    assert properties.compute_ops[x.dtype].mma_ops == 2 * rows * width * 7168
    assert properties.memory_write_bytes == (rows // 8) * 7168 * x.element_size()
    compute = get_op_estimator(None, device.name)(info, device)
    result = get_op_estimator(op, device.name)(info, device)
    assert result.statistics["mma_ops_time_s"] == compute.statistics["mma_ops_time_s"]
    assert result.statistics["memory_access_time_s"] == compute.statistics["memory_access_time_s"]
    assert result.execution_time_s == compute.execution_time_s + result.statistics["comm_time_s"]
    assert BoundAnalyzer.dominant(result) == expected


class _MLP(torch.nn.Module):
    def forward(self, inputs):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(inputs)) * self.up_proj(inputs))


@pytest.mark.parametrize("global_tp, mlp_tp", [(1, 8), (8, None)])
def test_k31_deployment_installs_mlp_wrapper_only_for_local_tp(global_tp, mlp_tp):
    groups = ParallelGroupManager(
        ParallelConfig(world_size=8, rank=0, tensor_parallel_size=global_tp, mlp_tensor_parallel_size=mlp_tp)
    )
    group = groups.mlp_tp_group
    root = torch.nn.Module()
    root.mlp = _MLP()
    for name in ("gate_proj", "up_proj"):
        setattr(root.mlp, name, ColumnParallelLinear(torch.nn.Linear(4, 16, device="meta"), group, group))
    root.mlp.down_proj = RowParallelLinear(torch.nn.Linear(16, 4, device="meta"), group, group)
    model = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="kimi_k31"),
        _inner=root,
        model_config=SimpleNamespace(parallel_config=groups.parallel_config, quant_config=None),
    )
    configure_deployment_precision(model)
    local_tp = global_tp == 1
    assert isinstance(root.mlp, LocalTokenParallelMLP) == local_tp
    x = torch.empty(1, 3, 4, device="meta")
    mlp = root.mlp._inner if local_tp else root.mlp
    gate_input_rows = []
    mlp.gate_proj._inner.register_forward_pre_hook(lambda _module, args: gate_input_rows.append(args[0].numel() // 4))
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        assert root.mlp(x).shape == x.shape
    gather, reduce, scatter = (
        getattr(torch.ops.tensor_cast, op).default for op in ("all_gather", "all_reduce", "reduce_scatter")
    )
    ops = [event.op_invoke_info.func for event in runtime.event_list]
    collectives = [op for op in ops if op in (gather, reduce, scatter)]
    if local_tp:
        assert gate_input_rows == [24]
        assert collectives == [gather, scatter]
    else:
        assert gate_input_rows == [3]
        assert collectives == [reduce]


def test_k31_dense_mlp_gathers_once_and_restores_owner_tokens():
    inner = _MLP()
    inner.gate_proj = torch.nn.Linear(4, 8)
    inner.up_proj = torch.nn.Linear(4, 8)
    inner.down_proj = torch.nn.Linear(8, 4)
    group = SimpleNamespace(
        all_gather=lambda x, dim: x.repeat(8, 1),
        reduce_scatter=lambda x, dim: x.chunk(8, dim)[0],
    )
    inputs = torch.randn(2, 3, 4)
    expected = inner(inputs)
    module = LocalTokenParallelMLP(inner, group)
    torch.testing.assert_close(module(inputs), expected)
    assert not inner.gate_proj.gather_slice_data
    assert not inner.up_proj.gather_slice_data
    assert not inner.down_proj.reduce_output


def test_shared_local_tp_restores_owner_shape_before_lane_end(monkeypatch):
    monkeypatch.setattr(internal, "lane_marking_enabled", lambda role: True)
    layer = SimpleNamespace(
        has_ep=False,
        _uses_replicated_input=lambda _: False,
        shared_expert_local_tp=True,
        shared_expert_tp_enabled=True,
        shared_expert_tp_group=SimpleNamespace(
            all_gather=lambda x, dim: x.repeat(2, 1),
            reduce_scatter=lambda x, dim: x.chunk(2, dim)[0],
        ),
        _forward_default=lambda x, *args, **kwargs: x * 2,
        _inner=SimpleNamespace(fused_moe=SimpleNamespace(_run_shared_experts=torch.sigmoid)),
    )
    layer._run_shared_experts = lambda x: ParallelMoELayer._run_shared_experts(layer, x)
    graph = make_fx(lambda x: ParallelMoELayer.forward(layer, x))(torch.randn(2, 3, 4))
    lane_end = next(n for n in graph.graph.nodes if n.target == torch.ops.tensor_cast._internal_mark_lane_end.default)
    join = next(n for n in graph.graph.nodes if n.target == torch.ops.aten.add.Tensor)
    assert lane_end.args[0].target == torch.ops.aten.view.default
    assert lane_end in join.args


def test_local_tp_groups_follow_dp_rank_order():
    groups = ParallelGroupManager(
        ParallelConfig(world_size=8, rank=5, shared_expert_tp_size=2, qkv_iproj_tp_size=4, gproj_tp_size=8)
    )
    assert groups.tp_group.rank_group == [5]
    assert groups.shared_expert_tp_group.rank_group == [4, 5]
    assert groups.qkv_iproj_tp_group.rank_group == [4, 5, 6, 7]
    assert groups.gproj_tp_group.rank_group == list(range(8))


def test_local_tp_groups_stay_independent_from_dense_and_projection_tp():
    groups = ParallelGroupManager(
        ParallelConfig(
            world_size=8,
            rank=5,
            shared_expert_tp_size=2,
            qkv_iproj_tp_size=4,
            gproj_tp_size=8,
            o_proj_tensor_parallel_size=2,
            o_proj_data_parallel_size=4,
            mlp_tensor_parallel_size=4,
            mlp_data_parallel_size=2,
            lmhead_tensor_parallel_size=4,
            lmhead_data_parallel_size=2,
        )
    )

    assert groups.shared_expert_tp_group.rank_group == [4, 5]
    assert groups.qkv_iproj_tp_group.rank_group == [4, 5, 6, 7]
    assert groups.gproj_tp_group.rank_group == list(range(8))
    assert groups.tp_group.rank_group == [5]
    assert groups.mlp_tp_group.rank_group != groups.shared_expert_tp_group.rank_group
    assert groups.o_proj_tp_group.rank_group != groups.qkv_iproj_tp_group.rank_group
    assert groups.lmhead_tp_group.rank_group == [4, 5, 6, 7]
    assert groups.lmhead_tp_group.rank_group != groups.shared_expert_tp_group.rank_group


@pytest.mark.parametrize(
    "shared_expert_tp_size, expected_group_name",
    [(1, "tp_group"), (2, "shared_expert_tp_group")],
)
def test_shared_expert_group_defaults_to_global_tp(shared_expert_tp_size, expected_group_name):
    groups = ParallelGroupManager(ParallelConfig(world_size=8, rank=5, shared_expert_tp_size=shared_expert_tp_size))

    selected = _get_shared_expert_tp_group(groups.parallel_config, groups)

    assert selected is getattr(groups, expected_group_name)


def test_fused_kimi_qkv_projection_uses_one_linear_operation():
    projections = [torch.nn.Linear(4, width, bias=False) for width in (8, 8, 4)]
    fused = FusedKimiQKVProjection.from_projections(projections)
    inputs = torch.randn(2, 4)

    with pytest.MonkeyPatch.context() as monkeypatch:
        import tensor_cast.layers.kda_projection_tp as projection_module

        original_linear = projection_module.functional.linear
        calls = []

        def record_linear(*args, **kwargs):
            calls.append(1)
            return original_linear(*args, **kwargs)

        monkeypatch.setattr(projection_module.functional, "linear", record_linear)
        output = fused(inputs)

    torch.testing.assert_close(output, torch.cat([projection(inputs) for projection in projections], dim=-1))
    assert len(calls) == 1


@pytest.mark.parametrize(
    "projections",
    [
        [torch.nn.Linear(4, 8), torch.nn.Linear(4, 8)],
        [torch.nn.Linear(4, 8), torch.nn.Linear(5, 8), torch.nn.Linear(4, 4)],
        [torch.nn.Linear(4, 8, bias=True), torch.nn.Linear(4, 8, bias=False), torch.nn.Linear(4, 4, bias=True)],
        [torch.nn.Linear(4, 8), SimpleNamespace(in_features=4, bias=None), torch.nn.Linear(4, 4)],
    ],
)
def test_fused_kimi_qkv_projection_falls_back_for_incompatible_layers(projections):
    assert FusedKimiQKVProjection.from_projections(projections) is None


def test_fused_kimi_qkv_quantizes_and_projects_local_shards_once():
    layers = []
    for width in (8, 8, 4):
        quant_config = LinearQuantConfig(
            quant_type=LinearQuantType.W8A8,
            weight_scale=torch.ones(width, 1),
            weight_quant_granularity=QuantGranularity.PER_CHANNEL,
            dynamic_quant_granularity=QuantGranularity.PER_TENSOR,
        )
        layers.append(TensorCastQuantLinear(torch.nn.Linear(4, width, bias=False), quant_config))
    for layer in layers:
        local_width = layer.out_features // 2
        layer.qweight = layer.qweight[:local_width]
        layer.weight_scale = layer.weight_scale[:local_width]
    fused = FusedKimiQKVProjection.from_projections(layers)
    captured = {}

    def fake_forward(inputs, **kwargs):
        captured.update(kwargs)
        return torch.empty(*inputs.shape[:-1], 10)

    layers[0].forward = fake_forward
    output = fused(torch.randn(3, 4))

    assert output.shape == (3, 10)
    assert captured["qweight_override"].shape == (10, 4)
    assert captured["weight_scale_override"].shape == (10, 1)


def test_fused_kimi_qkv_projection_rejects_mixed_bias_at_call_time():
    projections = [torch.nn.Linear(4, 8, bias=True), torch.nn.Linear(4, 8, bias=False), torch.nn.Linear(4, 4)]
    fused = FusedKimiQKVProjection(projections)

    with pytest.raises(ValueError, match="either all have bias or all omit bias"):
        fused(torch.randn(2, 4))


def test_fused_kimi_qkv_projection_expands_scalar_quant_parameters():
    layers = []
    for width in (8, 8, 4):
        quant_config = LinearQuantConfig(
            quant_type=LinearQuantType.W8A8,
            weight_scale=torch.tensor(1.0),
            weight_quant_granularity=QuantGranularity.PER_TENSOR,
            dynamic_quant_granularity=QuantGranularity.PER_TENSOR,
        )
        layers.append(TensorCastQuantLinear(torch.nn.Linear(4, width, bias=False), quant_config))

    fused = FusedKimiQKVProjection.from_projections(layers)
    captured = {}

    def fake_forward(inputs, **kwargs):
        captured.update(kwargs)
        return torch.empty(*inputs.shape[:-1], 20)

    layers[0].forward = fake_forward
    assert fused(torch.randn(2, 4)).shape == (2, 20)
    assert captured["weight_scale_override"].shape == (20,)


@pytest.mark.parametrize(
    ("in_features", "tp_size", "group_size", "error"),
    [
        (96, 2, 32, "align with MX weight groups"),
        (65, 2, 32, "must be positive and divisible"),
        (0, 2, 32, "must be positive and divisible"),
        (128, 0, 32, "local TP size must be positive"),
        (128, 2, 0, "align with MX weight groups"),
    ],
)
def test_mx_shared_expert_shard_rejects_invalid_local_k(in_features, tp_size, group_size, error):
    layer = object.__new__(QuantLinearBase)
    torch.nn.Module.__init__(layer)
    layer.quant_config = SimpleNamespace(quant_type=LinearQuantType.MXFP8)
    layer.in_features = in_features
    layer.group_size = group_size

    with pytest.raises(ValueError, match=error):
        _validate_shared_expert_mx_tp_shard(layer, tp_size=tp_size)


def test_mx_shared_expert_shard_accepts_positive_group_aligned_local_k():
    layer = object.__new__(QuantLinearBase)
    torch.nn.Module.__init__(layer)
    layer.quant_config = SimpleNamespace(quant_type=LinearQuantType.MXFP8)
    layer.in_features = 128
    layer.group_size = 32

    _validate_shared_expert_mx_tp_shard(layer, tp_size=2)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"qkv_iproj_tp_size": 3}, "must divide DP size"),
        ({"qkv_iproj_tp_size": 2, "tensor_parallel_size": 2}, "requires global TP"),
        ({"shared_expert_tp_size": 2, "pipeline_parallel_size": 2}, "requires global TP"),
        ({"gproj_tp_size": 2, "ulysses_size": 2}, "requires global TP"),
        ({"gproj_tp_size": 0}, "must be a positive integer"),
    ],
)
def test_local_tp_config_rejects_unsupported_topology(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ParallelConfig(world_size=8, **kwargs)


@pytest.mark.parametrize("qkv_size, gate_size", [(1, 1), (2, 1), (1, 4), (2, 4), (4, 4)])
@pytest.mark.parametrize("tokens", [0, 3])
def test_projection_returns_full_features_for_request_owner(qkv_size, gate_size, tokens):
    hidden_per_rank = torch.arange(4 * tokens * 3, dtype=torch.float32).reshape(4, tokens, 3)
    weights = tuple(torch.arange(width * 3, dtype=torch.float32).reshape(width, 3) for width in (8, 8, 8, 4))
    owner_index = 1

    class ProjectionGroup:
        def __init__(self, world_size, matrices):
            self.world_size = world_size
            self.matrices = matrices
            self.gather_calls = 0
            self.all_gather_inputs = []
            self.all_to_all_inputs = []

        def all_gather(self, local, dim):
            self.all_gather_inputs.append((tuple(local.shape), dim))
            torch.testing.assert_close(local, hidden_per_rank[owner_index])
            assert dim == 0
            self.gather_calls += 1
            return hidden_per_rank[: self.world_size].flatten(0, 1)

        def all_to_all(self, packed, output_splits, input_splits):
            self.all_to_all_inputs.append((tuple(packed.shape), tuple(output_splits), tuple(input_splits)))
            assert input_splits == output_splits == [tokens] * self.world_size
            expected_owner_shards = [
                hidden_per_rank[owner_index] @ weight.chunk(self.world_size)[owner_index].t()
                for weight in self.matrices
            ]
            torch.testing.assert_close(
                packed[owner_index * tokens : (owner_index + 1) * tokens],
                torch.cat(expected_owner_shards, dim=-1),
            )
            return torch.cat(
                [
                    torch.cat(
                        [
                            hidden_per_rank[owner_index] @ weight.chunk(self.world_size)[rank].t()
                            for weight in self.matrices
                        ],
                        dim=-1,
                    )
                    for rank in range(self.world_size)
                ],
                dim=0,
            )

    hidden = hidden_per_rank[owner_index].unsqueeze(0)
    reuse_input = qkv_size == gate_size and qkv_size > 1
    gathered = hidden_per_rank[:qkv_size].flatten(0, 1) if reuse_input else None
    for size, matrices in ((qkv_size, weights), (gate_size, weights[:1])):
        group = ProjectionGroup(size, matrices)
        shard_index = owner_index if size > 1 else 0
        projections = (lambda x, w=w.chunk(size)[shard_index]: x @ w.t() for w in matrices)
        result = project_owner_inputs(hidden, group, *projections, gathered_input=gathered)
        assert group.gather_calls == (size > 1 and not reuse_input)
        if size > 1:
            if not reuse_input:
                assert group.all_gather_inputs == [((tokens, 3), 0)]
            else:
                assert group.all_gather_inputs == []
            assert len(group.all_to_all_inputs) == 1
            assert group.all_to_all_inputs[0][1:] == ((tokens,) * size, (tokens,) * size)
        else:
            assert group.all_gather_inputs == []
            assert group.all_to_all_inputs == []
        for projection, weight in zip(result, matrices):
            torch.testing.assert_close(projection, hidden @ weight.t())


def test_fused_qkv_restores_each_projection_in_rank_order():
    layers = [torch.nn.Linear(1, width) for width in (1, 2, 1)]
    fused = FusedKimiQKVProjection(layers)
    incoming = torch.tensor([[10, 20, 21, 30, 40], [11, 22, 23, 31, 41]])
    group = SimpleNamespace(world_size=2, all_to_all=lambda *_: incoming)
    hidden = torch.zeros(1, 1)
    result = restore_owner_projections(hidden, group, *fused.project_shards(hidden.expand(2, 1)), hidden.expand(2, 1))
    assert [value.tolist() for value in result] == [[[10, 11]], [[20, 21, 22, 23]], [[30, 31]], [[40, 41]]]


def test_draft_row_projection_exchanges_heads_and_reduce_scatters_owner_tokens():
    hidden = torch.arange(48, dtype=torch.float32).reshape(1, 3, 16)
    calls = []

    class Group:
        world_size = 8
        rank_in_group = 0

        def all_to_all(self, packed, output_splits, input_splits):
            torch.testing.assert_close(packed, hidden.reshape(3, 8, 2).transpose(0, 1).reshape(24, 2))
            assert output_splits == input_splits == [3] * 8
            calls.append("exchange")
            return packed

        def reduce_scatter(self, partial, dim):
            assert partial.shape == (24, 4)
            assert dim == 0
            calls.append("reduce_scatter")
            return partial[:3]

    group = Group()
    projection = RowParallelLinear(
        torch.nn.Linear(16, 4, bias=False),
        tp_group=group,
        global_tp_group=SimpleNamespace(world_size=1),
        head_num=8,
        exchange_owner_tokens=True,
    )
    projection._inner.register_forward_hook(lambda *_: calls.append("gemm"))
    assert projection(hidden).shape == (1, 3, 4)
    assert calls == ["exchange", "gemm", "reduce_scatter"]


def test_kimi_gqa_draft_tp_plan_preserves_target_mlp_tp():
    def make_mlp():
        mlp = torch.nn.Module()
        mlp.gate_proj = torch.nn.Linear(16, 32, bias=False)
        mlp.up_proj = torch.nn.Linear(16, 32, bias=False)
        mlp.down_proj = torch.nn.Linear(32, 16, bias=False)
        return mlp

    config = SimpleNamespace(model_type="kimi_k31", num_attention_heads=8, num_key_value_heads=2)
    parallel = ParallelConfig(
        world_size=8,
        rank=0,
        tensor_parallel_size=1,
        mlp_tensor_parallel_size=8,
        o_proj_tensor_parallel_size=8,
    )
    with torch.device("meta"):
        wrapper = object.__new__(DsparkWrapper)
        torch.nn.Module.__init__(wrapper)
        wrapper._inner = torch.nn.Module()
        wrapper.draft_hf_config = config
        wrapper.draft = torch.nn.Module()
        draft_block = torch.nn.Module()
        draft_block.mlp = make_mlp()
        draft_block.self_attn = torch.nn.Module()
        draft_block.self_attn.o_proj = torch.nn.Linear(16, 16, bias=False)
        draft_layer = torch.nn.Module()
        draft_layer.dflash_block = draft_block
        wrapper.draft.layers = torch.nn.ModuleList([draft_layer])
        target_layer = torch.nn.Module()
        target_layer.mlp = make_mlp()
        target_layer.self_attn = torch.nn.Module()
        target_layer.self_attn.o_proj = torch.nn.Linear(16, 16, bias=False)
        parent = wrapper._inner
        *prefixes, layers_attr = get_language_layers(config.model_type).split(".")
        for prefix in prefixes:
            child = torch.nn.Module()
            parent.add_module(prefix, child)
            parent = child
        parent.add_module(layers_attr, torch.nn.ModuleList([target_layer]))

    def replace(name, module):
        parent, _, child = name.rpartition(".")
        setattr(wrapper.get_submodule(parent), child, module)

    host = SimpleNamespace(
        _inner=wrapper,
        hf_config=config,
        is_vl_model=False,
        model_config=ModelConfig(
            hf_config=config,
            parallel_config=parallel,
            quant_config=QuantConfig(),
            dspark_config=DsparkConfig(),
        ),
        parallel_group_manager=ParallelGroupManager(parallel),
        _replace_module=replace,
    )
    shard_model_by_tp(host)

    target_o = target_layer.self_attn.o_proj
    assert target_o.kimi_k31_local_output
    hidden = torch.empty(1, 3, 16, device="meta")
    assert target_o(hidden).shape == hidden.shape
    targets = [node.target for node in make_fx(target_o)(hidden).graph.nodes]
    assert torch.ops.tensor_cast.all_to_all.default in targets
    assert torch.ops.tensor_cast.kimi_k31_mm_reduce_scatter.default in targets

    for name in ("gate_proj", "up_proj", "down_proj"):
        assert getattr(target_layer.mlp, name).tp_size == 8
        assert getattr(draft_block.mlp, name).tp_size == 1
    assert target_layer.mlp.gate_proj._inner.weight.shape == (4, 16)
    assert draft_block.mlp.gate_proj._inner.weight.shape == (32, 16)
    assert draft_block.mlp.down_proj._inner.weight.shape == (16, 32)
    projection = draft_block.self_attn.o_proj
    assert projection.tp_size == 8
    assert projection._inner.weight.shape == (16, 2)
    assert projection.exchange_owner_tokens
