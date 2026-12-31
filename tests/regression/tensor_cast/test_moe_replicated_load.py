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

"""Finite-sample automatic load for one complete copied token batch."""

from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from tensor_cast.layers import moe_layer
from tensor_cast.layers.moe_layer import FusedMoETensorCast, _expected_max_z, _soft_critical_load, assign_experts

from .test_moe_replicated_path import _layer


def _split_layer(experts=512, parts=8, rank=0, shared=0):
    start, local = assign_experts(experts, parts, rank) if parts > 0 else (0, 0)
    return SimpleNamespace(
        ep_group=SimpleNamespace(world_size=parts + shared, rank_in_group=rank),
        num_external_shared_experts=shared,
        num_global_experts=experts,
        expert_idx_start=start,
        num_local_experts=local,
        _expected_max_z=_expected_max_z(max(1, min(experts, parts))),
    )


@pytest.mark.parametrize(("tokens", "critical", "legacy"), [(1, 3, 7), (2, 4, 12), (4, 7, 24)])
def test_hint_changes_only_complete_source_estimate(tokens, critical, legacy):
    layer = _split_layer()
    legacy_splits = FusedMoETensorCast.get_split_sizes(layer, tokens * 8, 8)
    copied_splits = FusedMoETensorCast.get_split_sizes(layer, tokens * 8, 8, full_token_count=tokens)
    kwargs = dict(num_routed_pairs=tokens * 8, top_k=8, num_global_experts=512, world_size=8)
    assert legacy_splits[0][0] == legacy
    assert copied_splits[0][0] == critical
    assert moe_layer.moe_routing_splits(**kwargs) == (legacy_splits[0], legacy_splits[2])
    assert moe_layer.moe_routing_splits(**kwargs, full_token_count=tokens) == (copied_splits[0], copied_splits[2])


@pytest.mark.parametrize(("capacity_weight", "legacy"), [(0, 7), (2, 24)])
def test_capacity_weight_reaches_legacy_but_not_complete_source(monkeypatch, capacity_weight, legacy):
    monkeypatch.setattr(moe_layer.config.moe_comm, "critical_rank_load", 0)
    layer = _split_layer()
    layer.moe_config = SimpleNamespace(_expert_capacity_weight=capacity_weight)
    assert FusedMoETensorCast.get_split_sizes(layer, 32, 8)[0][0] == legacy
    assert FusedMoETensorCast.get_split_sizes(layer, 32, 8, full_token_count=4)[0][0] == 7


@pytest.mark.parametrize(("tokens", "automatic"), [(1, 3), (2, 4), (4, 7)])
@pytest.mark.parametrize("override", [0, 4])
def test_complete_batch_preserves_mainline_override(monkeypatch, tokens, automatic, override):
    layer = _layer(monkeypatch, threshold=4, experts=512)
    monkeypatch.setattr(moe_layer.config.moe_comm, "critical_rank_load", override, raising=False)
    graph = make_fx(layer)(torch.empty(tokens, 16, dtype=torch.bfloat16, device="meta"))
    dispatches = [node for node in graph.graph.nodes if node.target == torch.ops.tensor_cast.moe_local_dispatch.default]
    assert len(dispatches) == 1
    assert sum(dispatches[0].args[3]) == (override or automatic)


@pytest.mark.parametrize(
    ("tokens", "experts", "override", "bounds"),
    [(4, 512, 3, r"\[4, 32\]"), (1, 8, 2, r"\[1, 1\]"), (1, 512, 9, r"\[1, 8\]")],
)
def test_complete_source_rejects_invalid_mainline_override(monkeypatch, tokens, experts, override, bounds):
    monkeypatch.setattr(moe_layer.config.moe_comm, "critical_rank_load", override, raising=False)
    with pytest.raises(ValueError, match=bounds):
        FusedMoETensorCast.get_split_sizes(_split_layer(experts), tokens * 8, 8, full_token_count=tokens)


def test_complete_empty_source_preserves_mainline_override_zero_work(monkeypatch):
    monkeypatch.setattr(moe_layer.config.moe_comm, "critical_rank_load", 4, raising=False)
    by_rank, _, by_expert, _ = FusedMoETensorCast.get_split_sizes(_split_layer(), 0, 8, full_token_count=0)
    assert by_rank == [0] * 8
    assert by_expert == [0] * 512


_GEOMETRIES = [
    (experts, parts, top_k, tokens)
    for experts, parts, top_k in (
        (8, 1, 1),
        (8, 8, 8),
        (16, 2, 2),
        (16, 4, 1),
        (64, 16, 8),
        (512, 8, 8),
        (512, 16, 512),
    )
    for tokens in (0, 1, 2, 4, 8, 16, 32)
]


@pytest.mark.parametrize(("experts", "parts", "top_k", "tokens"), _GEOMETRIES)
def test_complete_source_conserves_budget_and_ownership(experts, parts, top_k, tokens):
    all_local_rows = []
    for rank in range(parts):
        layer = _split_layer(experts, parts, rank)
        by_rank, received, by_expert, received_experts = FusedMoETensorCast.get_split_sizes(
            layer, tokens * top_k, top_k, full_token_count=tokens
        )
        local = by_expert[layer.expert_idx_start : layer.expert_idx_start + layer.num_local_experts]
        assert sum(by_rank) == sum(by_expert) == tokens * top_k
        assert max(by_rank) == by_rank[0]
        assert all(0 <= count <= tokens for count in by_expert)
        assert by_rank[rank] == sum(local)
        assert received == [sum(local)] * parts
        assert received_experts == [local] * parts
        if top_k == experts:
            assert by_expert == [tokens] * experts
        all_local_rows.extend(local)
    assert sum(all_local_rows) == tokens * top_k
    assert len(all_local_rows) == experts


@pytest.mark.parametrize(("tokens", "top_k", "pairs"), [(-1, 8, -8), (2, 8, 15), (2, 0, 0), (2, 513, 1026)])
def test_complete_source_rejects_invalid_pair_budget(tokens, top_k, pairs):
    with pytest.raises(ValueError, match="pair budget"):
        FusedMoETensorCast.get_split_sizes(_split_layer(), pairs, top_k, full_token_count=tokens)


@pytest.mark.parametrize(("experts", "parts", "shared"), [(511, 8, 0), (512, 0, 0), (512, 8, 1)])
def test_complete_source_rejects_unsupported_ownership(experts, parts, shared):
    with pytest.raises(ValueError, match="equal expert ownership"):
        FusedMoETensorCast.get_split_sizes(_split_layer(experts, parts, shared=shared), 8, 8, full_token_count=1)


@pytest.mark.parametrize(("pairs", "tokens"), [(0, -1), (1, -1), (9, 1)])
def test_complete_source_capacity_validation_also_covers_zero(pairs, tokens):
    with pytest.raises(ValueError, match="full token capacity"):
        _soft_critical_load(pairs, 2, 8, 4, full_token_count=tokens)


def test_compiled_complete_source_uses_constructor_quantile(monkeypatch):
    torch.compiler.reset()
    try:
        layer = _layer(monkeypatch, threshold=4, experts=512)

        def unexpected_quantile(_parts):
            raise AssertionError("Normal quantiles must not be calculated in forward")

        monkeypatch.setattr(moe_layer, "_expected_max_z", unexpected_quantile)
        x = torch.empty(4, 16, dtype=torch.bfloat16, device="meta")
        compiled = torch.compile(layer, backend="eager", fullgraph=True, dynamic=False)
        assert compiled(x).shape == x.shape
        assert compiled(x).shape == x.shape
    finally:
        torch.compiler.reset()
