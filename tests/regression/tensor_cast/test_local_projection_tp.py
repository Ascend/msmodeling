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

from tensor_cast.layers.kda_projection_tp import FusedKimiQKVProjection, project_owner_inputs
from tensor_cast.layers.quant_linear import QuantLinearBase, TensorCastQuantLinear
from tensor_cast.model_config import LinearQuantConfig, ParallelConfig
from tensor_cast.parallel_group import ParallelGroupManager
from tensor_cast.quantize_utils import LinearQuantType, QuantGranularity
from tensor_cast.transformers.transformations import _get_shared_expert_tp_group, _validate_shared_expert_mx_tp_shard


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
