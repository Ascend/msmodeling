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


"""Automatic copied-input MoE semantics and complete-source load integration."""

import copy
from types import MethodType

import pytest
import torch
from torch import nn
from torch.fx.experimental.proxy_tensor import make_fx

from tensor_cast import config
from tensor_cast.layers import moe_layer
from tensor_cast.compilation import get_backend
from tensor_cast.compilation.passes.shared_expert_lane_pass import SharedExpertLanePass
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.device import TEST_DEVICE
from tensor_cast.layers.moe_layer import MoELayer, ParallelMoELayer
from tensor_cast.layers.parallel_linear import ColumnParallelLinear, RowParallelLinear
from tensor_cast.layers.utils import ModelWrapperBase
from tensor_cast.model_config import MoEConfig
from tensor_cast.parallel_group import ParallelGroup
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo
from tensor_cast.runtime import Runtime
from tensor_cast.transformers.builtin_model.bailing_v3_vl import _route_bailing_v3_vl_gate
from .test_shared_expert_lane_pass import _routed_deps, _stage_pairs
from .test_parallel_moe import _w8a8_dispatch_fixture


class _Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(16, 32, bias=False)
        self.up_proj = nn.Linear(16, 32, bias=False)
        self.down_proj = nn.Linear(32, 16, bias=False)
        # These fixture forwards contain only their declared local projections;
        # real modules get their call contract from the profile adapter.
        self._replicated_moe_forward = type(self).forward

    def forward(self, x):
        y = torch.ops.tensor_cast.swiglu_step(self.gate_proj(x), self.up_proj(x), 4.0)
        return self.down_proj(y)


class _Shared(_Expert):
    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


def _layer(
    monkeypatch,
    threshold=4,
    rank=0,
    shared=True,
    router=_route_bailing_v3_vl_gate,
    dp=1,
    tp=8,
    experts=32,
    expert_cls=_Expert,
    dtype=torch.bfloat16,
    shared_tp=True,
    shared_local_tp=False,
):
    monkeypatch.setattr(config.moe_comm, "allgather_token_threshold", threshold)
    group = ParallelGroup(rank, [list(range(8))], 8)
    tp_group = ParallelGroup(rank, [list(range(i, i + tp)) for i in range(0, 8, tp)], 8)
    dp_group = ParallelGroup(rank, [list(range(i, i + dp)) for i in range(0, 8, dp)], 8)
    shared_group = group if shared_tp else ParallelGroup(rank, [[i] for i in range(8)], 8)
    moe = _unsharded_moe(shared_group, experts=experts, router=router, shared=shared, expert_cls=expert_cls).to(dtype)
    return ParallelMoELayer(moe, dp_group, tp_group, shared_group, group, 0, 0, shared_expert_local_tp=shared_local_tp)


def _unsharded_moe(group, *, experts=32, router=_route_bailing_v3_vl_gate, shared=False, expert_cls=_Expert):
    with torch.device("meta"):
        block = nn.Module()
        block.gate = nn.Linear(16, experts, bias=False)
        block.gate.expert_bias = nn.Parameter(torch.zeros(experts))
        block.top_k = min(8, experts)
        block.experts = nn.ModuleList([expert_cls() for _ in range(experts)])
        if shared:
            block.shared_experts = _Shared()
            for name in ("gate_proj", "up_proj"):
                setattr(
                    block.shared_experts, name, ColumnParallelLinear(getattr(block.shared_experts, name), group, group)
                )
            block.shared_experts.down_proj = RowParallelLinear(
                block.shared_experts.down_proj, group, group, reduce_output=False
            )
        config_ = MoEConfig("test", gate_router=router)
        return MoELayer(config_, block)


def _run_analytic_moe(model, x):
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        assert model(x).shape == x.shape
    return [event.op_invoke_info for event in runtime.event_list]


def test_replicated_path_does_not_swallow_bf16_router_opt_in(monkeypatch):
    layer = _layer(monkeypatch)
    x = torch.empty(1, 16, dtype=torch.bfloat16, device="meta")
    assert layer._uses_replicated_input(x)
    with pytest.raises(ValueError, match="raw logits without a custom router"):
        layer(x, use_bf16_router=True)


@pytest.mark.parametrize("tokens", [1, 2, 4])
def test_default_replicated_path_uses_one_global_pair_budget(monkeypatch, tokens):
    all_rows = []
    for rank in range(8):
        layer = _layer(monkeypatch, threshold=4, rank=rank)
        fused = layer._inner.fused_moe
        x = torch.empty(tokens, 16, dtype=torch.bfloat16, device="meta")
        gm = make_fx(layer)(x)
        tc = torch.ops.tensor_cast
        nodes = list(gm.graph.nodes)
        dispatches = [n for n in nodes if n.target == tc.moe_local_dispatch.default]
        assert len(dispatches) == 1
        expected = fused.get_split_sizes(tokens * fused.top_k, fused.top_k, full_token_count=tokens)[2]
        start = fused.expert_idx_start
        rows = list(dispatches[0].args[3])
        assert rows == expected[start : start + fused.num_local_experts]
        assert all(0 <= n <= tokens for n in rows)
        traced_weights = {id(parameter) for parameter in gm.parameters()}
        for count, expert in zip(rows, fused.experts.experts):
            assert (id(expert.down_proj.weight) in traced_weights) == (count > 0)
        all_rows.extend(rows)
        targets = [n.target for n in nodes]
        assert targets.count(tc.moe_local_combine.default) == 1
        assert targets.count(tc.all_reduce.default) == 1
        assert tc.moe_allgather_comm.default not in targets
        assert tc.all_to_all.default not in targets
    assert sum(all_rows) == tokens * fused.top_k


@pytest.mark.parametrize("tokens", [1, 2])
@pytest.mark.parametrize("threshold", [0, 4])
def test_local_shared_tp_keeps_owner_tokens_outside_replicated_path(monkeypatch, tokens, threshold):
    layer = _layer(monkeypatch, threshold=threshold, dp=8, tp=1, shared_local_tp=True)
    x = torch.empty(tokens, 16, dtype=torch.bfloat16, device="meta")
    graph = make_fx(layer)(x)
    tc = torch.ops.tensor_cast
    nodes = list(graph.graph.nodes)
    targets = [node.target for node in nodes]
    assert not layer._replicated_layout_supported
    assert tc.moe_local_dispatch.default not in targets
    assert tc.moe_local_combine.default not in targets
    assert tc.all_reduce.default not in targets
    (gather,) = [node for node in nodes if node.target == tc.all_gather.default]
    (scatter,) = [node for node in nodes if node.target == tc.reduce_scatter.default]
    assert gather.meta["val"].shape == (8 * tokens, 16)
    assert scatter.meta["val"].shape == x.shape
    assert graph(x).shape == x.shape


@pytest.mark.parametrize("rows", [[1, 2, 0], [0, 0], []])
def test_local_routing_meta_io_and_weighted_combine(rows):
    x = torch.empty(4, 16, device="meta", dtype=torch.bfloat16)
    ids = torch.empty(4, 8, device="meta", dtype=torch.int64)
    weights = torch.empty_like(ids, dtype=torch.float32)
    tc = torch.ops.tensor_cast
    dispatch = tc.moe_local_dispatch.default
    combine = tc.moe_local_combine.default
    args = (x, ids, 4, rows)
    local = dispatch(*args)
    assert local.shape == (sum(rows), 16) and local.dtype == x.dtype
    props = OpInvokeInfo(dispatch, args, {}, local).get_perf_properties()
    assert (props.memory_read_bytes, props.memory_write_bytes) == (384, local.numel() * 2)
    args = (local, ids, weights, 4, rows)
    out = combine(*args)
    assert out.shape == x.shape and out.dtype == x.dtype
    props = OpInvokeInfo(combine, args, {}, out).get_perf_properties()
    assert (props.memory_read_bytes, props.memory_write_bytes) == (local.numel() * 2 + 384, 128)
    assert props.compute_ops == {torch.float32: OpInvokeInfo.ComputeOps(gp_ops=2 * local.numel())}


@pytest.mark.parametrize(
    "issue",
    [
        "rank",
        "index_dtype",
        "start",
        "negative_rows",
        "pair_budget",
        "dispatch_tokens",
        "combine_rows",
        "weights",
        "weight_dtype",
    ],
)
def test_local_routing_rejects_invalid_metadata(issue):
    x = torch.empty(3, 16, device="meta")
    ids = torch.empty(3, 2, device="meta", dtype=torch.float32 if issue == "index_dtype" else torch.long)
    weights = torch.empty_like(ids, dtype=torch.long if issue == "weight_dtype" else torch.float32)
    rows = [-1, 4] if issue == "negative_rows" else [7] if issue == "pair_budget" else [1, 2]
    start = -1 if issue == "start" else 0
    if issue == "rank":
        ids = ids.unsqueeze(0)
    if issue not in ("combine_rows", "weights", "weight_dtype"):
        with pytest.raises(ValueError):
            torch.ops.tensor_cast.moe_local_dispatch(x[:1] if issue == "dispatch_tokens" else x, ids, start, rows)
    if issue != "dispatch_tokens":
        with pytest.raises(ValueError):
            torch.ops.tensor_cast.moe_local_combine(
                x[:1] if issue == "combine_rows" else x,
                ids,
                weights[:1] if issue == "weights" else weights,
                start,
                rows,
            )


@pytest.mark.parametrize(
    ("tokens", "threshold", "replicated"), [(4, 4, True), (5, 4, False), (32, 32, True), (33, 32, False), (4, 0, False)]
)
@pytest.mark.parametrize("rank3", [True, False])
def test_full_batch_selects_one_domain_before_tp_slice(monkeypatch, tokens, threshold, replicated, rank3):
    layer = _layer(monkeypatch, threshold)
    x = torch.empty((1, tokens, 16) if rank3 else (tokens, 16), device="meta", dtype=torch.bfloat16)
    forwarded = []
    if threshold and not replicated:
        fused = layer._inner.fused_moe
        original = fused.forward

        def capture(local, *args, **kwargs):
            forwarded.append((local.shape[0], kwargs.get("full_token_count")))
            return original(local, *args, **kwargs)

        monkeypatch.setattr(fused, "forward", capture)
    gm = make_fx(layer)(x)
    tc = torch.ops.tensor_cast

    def calls(op):
        return [n for n in gm.graph.nodes if n.target == op]

    if replicated:
        assert not calls(tc.moe_allgather_comm.default)
        assert not calls(tc.all_to_all.default)
        assert not calls(tc.all_gather.default)
        (dispatch,) = calls(tc.moe_local_dispatch.default)
        (combine,) = calls(tc.moe_local_combine.default)
        (reduction,) = calls(tc.all_reduce.default)
        assert reduction.args[0].target == torch.ops.aten.add.Tensor
        assert combine in reduction.args[0].all_input_nodes
        assert dispatch.args[1] is combine.args[1]
        assert dispatch.args[1].meta["val"].shape == (tokens, 8)
        assert combine.args[2].meta["val"].dtype == torch.float32
    else:
        assert not calls(tc.moe_local_dispatch.default)
        assert not calls(tc.moe_local_combine.default)
        assert len(calls(tc.moe_allgather_comm.default)) == 0
        assert len(calls(tc.all_to_all.default)) == 2
        assert len(calls(tc.all_gather.default)) == 1
        if threshold:
            assert forwarded == [((tokens + 7) // 8, tokens)]
        # Ordinary Bailing must not advertise the GLM5 MTP-only empirical family.
        if not threshold:
            (start,) = calls(tc.init_routing_v2.default)
            assert len(start.args) == 2 or start.args[2] is True
            assert start.kwargs.get("allow_dispatch_ffn_combine", True)
        assert not any(node.kwargs.get("is_mtp_unfused", False) for node in gm.graph.nodes)
    assert gm(x).shape == x.shape


@pytest.mark.parametrize("role", ["shared", "routed"])
@pytest.mark.parametrize("override", ["forward", "hook", "projection_hook", "undeclared"])
def test_custom_expert_cannot_hide_a_second_reduction(monkeypatch, role, override):
    layer = _layer(monkeypatch)
    fused = layer._inner.fused_moe
    expert = fused.shared_experts if role == "shared" else fused.experts.experts[0]
    original = expert.forward
    if override == "forward":

        def malicious(self, x):
            return layer.global_tp_group.all_reduce(original(x))

        expert.forward = MethodType(malicious, expert)
    elif override == "hook":
        expert.register_forward_hook(lambda module, args, out: layer.global_tp_group.all_reduce(out))
    elif override == "projection_hook":
        expert.down_proj.register_forward_hook(lambda module, args, out: layer.global_tp_group.all_reduce(out))
    else:
        expert._replicated_moe_forward = None
    with pytest.raises(ValueError, match="forward"):
        layer(torch.empty(4, 16, device="meta", dtype=torch.bfloat16))


@pytest.mark.parametrize("positional_pcp", [False, True])
def test_fused_pcp_accepts_complete_batch_metadata(monkeypatch, positional_pcp):
    fused = _layer(monkeypatch)._inner.fused_moe
    x = torch.empty(2, 16, device="meta", dtype=torch.bfloat16)
    indices = torch.zeros(2, fused.top_k, device="meta", dtype=torch.int64)
    weights = torch.ones(2, fused.top_k, device="meta", dtype=torch.float32)
    output = torch.empty_like(x)

    def pcp_forward(hidden, routed_indices, routed_weights):
        assert hidden is x and routed_indices is indices and routed_weights is weights
        return output

    def reject_ordinary_dispatch(*args, **kwargs):
        pytest.fail("PCP must return before ordinary dispatch uses complete-batch metadata")

    monkeypatch.setattr(fused, "_forward_pcp_replicated", pcp_forward)
    monkeypatch.setattr(fused, "get_split_sizes", reject_ordinary_dispatch)
    if positional_pcp:
        actual = fused(x, indices, weights, True, True, full_token_count=5)
    else:
        actual = fused(x, indices, weights, skip_shared_experts=True, pcp_replicated=True, full_token_count=5)
    assert actual is output


@pytest.mark.parametrize("variant", ["weight_dtype", "shared_reduce", "forward_override", "projection_hook"])
def test_replicated_rechecks_projection_mutation_after_valid_forward(monkeypatch, variant):
    layer = _layer(monkeypatch)
    x = torch.empty(4, 16, device="meta", dtype=torch.bfloat16)
    assert layer(x).shape == x.shape
    fused = layer._inner.fused_moe
    projection = fused.experts.experts[0].down_proj
    original_identity = id(projection)
    if variant == "weight_dtype":
        projection.to(torch.float32)
    elif variant == "shared_reduce":
        fused.shared_experts.down_proj.reduce_output = True
    elif variant == "forward_override":
        projection.forward = MethodType(lambda self, value: value, projection)
    else:
        projection.register_forward_hook(lambda module, args, out: out)
    assert id(projection) == original_identity
    with pytest.raises(ValueError, match="Replicated MoE"):
        layer(x)


def test_actual_biased_shared_tp_partials_sum_to_dense():
    dense = nn.Linear(4, 2)
    with torch.no_grad():
        dense.weight.copy_(torch.tensor([[1.0, 3.0, 2.0, 4.0], [2.0, 4.0, 1.0, 3.0]]))
        dense.bias.copy_(torch.tensor([11.0, -7.0]))
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    groups = [ParallelGroup(rank, [[0, 1]], 2) for rank in range(2)]
    shards = [RowParallelLinear(copy.deepcopy(dense), g, g, reduce_output=False) for g in groups]
    assert [s.unwrap().bias is not None for s in shards] == [True, False]
    torch.testing.assert_close(sum(shard(chunk) for shard, chunk in zip(shards, x.chunk(2, dim=-1))), dense(x))


def test_shared_projection_cannot_hide_an_intermediate_reducing_wrapper(monkeypatch):
    layer = _layer(monkeypatch)
    projection = layer._inner.fused_moe.shared_experts.down_proj

    class HiddenReduction(ModelWrapperBase):
        def forward(self, x):
            return layer.global_tp_group.all_reduce(self._inner(x))

    projection._inner = HiddenReduction(projection.unwrap())
    with pytest.raises(ValueError, match="shared TP projections"):
        layer(torch.empty(4, 16, device="meta", dtype=torch.bfloat16))


@pytest.mark.usefixtures("isolated_compiler_cache")
def test_compiled_replay_rechecks_replaced_shared_forward(monkeypatch):
    layer = _layer(monkeypatch)
    x = torch.empty(4, 16, device="meta", dtype=torch.bfloat16)
    compiled = torch.compile(layer, backend="eager", fullgraph=True, dynamic=False)
    assert compiled(x).shape == x.shape
    shared = layer._inner.fused_moe.shared_experts
    original = shared.forward
    shared.forward = lambda value: layer.global_tp_group.all_reduce(original(value))
    with pytest.raises(ValueError, match="forward"):
        layer(x)
    # Dynamo represents a deliberate ValueError inside fullgraph as an
    # observed exception instead of allowing the previously captured graph.
    with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="forward|Observed exception"):
        compiled(x)


def test_local_lane_waits_match_routed_milestones(monkeypatch):
    cfg = config.compilation.multistream_overlap_shared_expert
    monkeypatch.setattr(cfg, "enable", True)
    layer = _layer(monkeypatch)
    x = torch.empty(4, 16, device="meta", dtype=torch.bfloat16)
    gm = make_fx(layer)(x)
    tc = torch.ops.tensor_cast
    SharedExpertLanePass()(gm)
    (combine,) = [node for node in gm.graph.nodes if node.target == tc.moe_local_combine.default]
    # The activation-overflow spill feeds combine with the original expert outputs.
    spill = combine.args[0]
    assert spill.target == tc._internal_spill.default
    producer = spill.args[0]
    pairs = _stage_pairs(gm, cfg.stream_id)
    assert _routed_deps(pairs["down"][0])[0].args[0] is producer
    router_gemm = _routed_deps(pairs["gate_up"][0])[0].args[0]
    assert router_gemm.target == torch.ops.aten.mm.default
    assert _routed_deps(pairs["act"][0])[0].args[0].target == tc.swiglu_step.default
    windows = {
        n.args[2].split(":")[1]: n.args[0]
        for n in gm.graph.nodes
        if n.target == tc._internal_record.default and len(n.args) == 3 and ":window:" in n.args[2]
    }
    assert windows["gate_up"].target == tc.moe_local_dispatch.default
    assert windows["down"] is combine
    (reduction,) = [node for node in gm.graph.nodes if node.target == tc.all_reduce.default]
    pending = list(reduction.all_input_nodes)
    ancestors = set()
    while pending:
        parent = pending.pop()
        if parent not in ancestors:
            ancestors.add(parent)
            pending.extend(parent.all_input_nodes)
    assert combine in ancestors
    assert pairs["down"][1] in ancestors
    assert gm(x).shape == x.shape


@pytest.mark.parametrize("experts", [32, 512])
def test_empty_rank_has_zero_length_activation_window_at_dispatch(monkeypatch, experts):
    cfg = config.compilation.multistream_overlap_shared_expert
    monkeypatch.setattr(cfg, "enable", True)
    layer = _layer(monkeypatch, rank=7, experts=experts)
    x = torch.empty(1, 16, device="meta", dtype=torch.bfloat16)
    gm = SharedExpertLanePass()(make_fx(layer)(x))
    tc = torch.ops.tensor_cast
    calls = [info.func for info in _run_analytic_moe(gm, x)]
    assert calls.count(tc.all_reduce.default) == 1
    assert tc.grouped_matmul.default not in calls
    start = _routed_deps(_stage_pairs(gm, cfg.stream_id)["act"][0])[0].args[0]
    (end,) = [
        n.args[0]
        for n in gm.graph.nodes
        if n.target == tc._internal_record.default and len(n.args) == 3 and ":act:window:" in n.args[2]
    ]
    assert start.target == tc.moe_local_dispatch.default
    assert end is start


@pytest.mark.usefixtures("isolated_compiler_cache")
def test_compiled_runtime_keeps_routing_grouped_step_and_final_reduction(monkeypatch):
    monkeypatch.setattr(config.compilation.multistream_overlap_shared_expert, "enable", True)
    model = _layer(monkeypatch).eval()
    compiled = torch.compile(model, backend=get_backend(), fullgraph=True, dynamic=False)
    x = torch.empty(4, 16, device="meta", dtype=torch.bfloat16)
    ops = [info.func for info in _run_analytic_moe(compiled, x)]
    tc = torch.ops.tensor_cast
    kept = [
        tc.moe_gating_top_k_grouped_sigmoid.default,
        tc.moe_local_dispatch.default,
        tc.grouped_matmul.default,
        tc.swiglu_step.default,
        tc.grouped_matmul.default,
        tc.moe_local_combine.default,
        tc.all_reduce.default,
    ]
    assert [op for op in ops if op in kept] == kept


@pytest.mark.usefixtures("isolated_compiler_cache")
def test_existing_load_provider_preserves_distinct_active_gmm_geometry(monkeypatch):
    tc = torch.ops.tensor_cast
    x = torch.empty(4, 16, device="meta", dtype=torch.bfloat16)
    # Keep even the local pair count fixed while changing which local weights participate.
    tail = (4,) * 7 + (0,) * 21
    observed = []
    for local_rows in ((2, 2, 0, 0), (1, 1, 1, 1)):
        counts = local_rows + tail
        assert sum(counts) == 4 * 8
        model = _layer(monkeypatch).eval()
        fused = model._inner.fused_moe

        def estimate_rows(num_pairs, top_k, *, full_token_count):
            # Supply the existing provider's global-vector contract. The new
            # consumer must not reconstruct rows from the receive matrix.
            assert (num_pairs, top_k, full_token_count) == (32, 8, 4)
            return [], [], list(counts), []

        monkeypatch.setattr(fused, "get_split_sizes", estimate_rows)
        graph = make_fx(model)(x)
        (dispatch,) = [n for n in graph.graph.nodes if n.target == tc.moe_local_dispatch.default]
        (combine,) = [n for n in graph.graph.nodes if n.target == tc.moe_local_combine.default]
        (reduce,) = [n for n in graph.graph.nodes if n.target == tc.all_reduce.default]
        assert tuple(dispatch.args[3]) == tuple(combine.args[4]) == local_rows
        assert dispatch.meta["val"].shape == (4, 16)
        assert combine.meta["val"].shape == x.shape
        assert reduce.args[0].target == torch.ops.aten.add.Tensor
        assert combine in reduce.args[0].all_input_nodes
        assert graph(x).shape == x.shape

        compiled = torch.compile(model, backend=get_backend(), fullgraph=True, dynamic=False)
        events = _run_analytic_moe(compiled, x)
        (gmm1, gmm2) = [info for info in events if info.func == tc.grouped_matmul.default]
        expected_rows = [rows for rows in local_rows if rows]
        for invocation, in_features, out_features in ((gmm1, 16, 64), (gmm2, 32, 16)):
            inputs, weights = invocation.args[:2]
            assert [tuple(a.shape) for a in inputs] == [(rows, in_features) for rows in expected_rows]
            assert [tuple(w.shape) for w in weights] == [(in_features, out_features)] * len(expected_rows)
        observed.append((gmm1.get_perf_properties(), gmm2.get_perf_properties()))
    for concentrated, spread in zip(*observed):
        assert spread.compute_ops == concentrated.compute_ops
        assert spread.memory_read_bytes > concentrated.memory_read_bytes
        assert spread.memory_write_bytes == concentrated.memory_write_bytes


def _unmarked_router(*args, **kwargs):
    return _route_bailing_v3_vl_gate(*args, **kwargs)


@pytest.mark.parametrize(
    "options,tokens,check_proxy",
    [
        pytest.param({"dp": 2, "tp": 8}, 5, True, id="dp2"),
        pytest.param({"dp": 1, "tp": 4}, 5, True, id="different-tp-ep"),
        pytest.param({"router": _unmarked_router}, 1, True, id="unmarked-router"),
        pytest.param({"dtype": torch.float16}, 1, False, id="fp16"),
        pytest.param({"dtype": torch.float32}, 1, False, id="fp32"),
        pytest.param({"shared": False, "shared_tp": False}, 1, False, id="no-shared-tp"),
        pytest.param({"shared": False}, 1, False, id="no-shared-expert"),
        pytest.param({"shared_local_tp": True}, 1, False, id="local-shared-tp-at-build"),
    ],
)
def test_nonreplicated_domains_keep_existing_backend(monkeypatch, options, tokens, check_proxy):
    layer = _layer(monkeypatch, **options)
    x = torch.empty(tokens, 16, device="meta", dtype=options.get("dtype", torch.bfloat16))
    targets = [node.target for node in make_fx(layer)(x).graph.nodes]
    assert not layer._replicated_layout_supported
    assert torch.ops.tensor_cast.moe_local_dispatch.default not in targets
    if check_proxy:
        assert targets.count(torch.ops.tensor_cast.moe_allgather_comm.default) == 2


@pytest.mark.parametrize(
    "variant",
    ["expert_tp", "gather", "custom_projection", "shared_group", "shared_local_tp", "shared_disabled"],
)
def test_replicated_rejects_unverified_projection_layout(monkeypatch, variant):
    layer = _layer(monkeypatch)
    fused = layer._inner.fused_moe
    expert = fused.experts.experts[0]
    group = layer.global_tp_group
    if variant == "expert_tp":
        expert.gate_proj = ColumnParallelLinear(expert.gate_proj, group, group)
    elif variant == "gather":
        single = ParallelGroup(0, [[i] for i in range(8)], 8)
        expert.down_proj = RowParallelLinear(expert.down_proj, single, group, gather_slice_data=True)
    elif variant == "custom_projection":
        expert.up_proj = nn.Identity()
    elif variant == "shared_group":
        layer.shared_expert_tp_group = ParallelGroup(0, [[0, 1]], 8)
    elif variant == "shared_local_tp":
        layer.shared_expert_local_tp = True
    elif variant == "shared_disabled":
        layer.shared_expert_tp_enabled = False
    with pytest.raises(ValueError, match="Replicated MoE"):
        layer(torch.empty(4, 16, device="meta", dtype=torch.bfloat16))


@pytest.mark.parametrize(
    ("threshold", "dp", "tokens", "at_build"),
    [(0, 1, 5, True), (4, 1, 5, True), (4, 2, 5, True), (4, 1, 4, True), (4, 1, 4, False)],
)
@pytest.mark.usefixtures("isolated_compiler_cache")
def test_legacy_thresholds_keep_opaque_dfc(monkeypatch, threshold, dp, tokens, at_build):
    flags = config.compilation.fusion_patterns
    monkeypatch.setattr(flags, "enable_dispatch_ffn_combine", at_build)
    # Unclipped experts allow legacy DFC fusion. Five original tokens become
    # one TP-local token; generic DFC would price this as a small AllGather.
    layer = _layer(monkeypatch, threshold=threshold, dp=dp, expert_cls=_Shared, shared=False)
    monkeypatch.setattr(flags, "enable_dispatch_ffn_combine", True)
    x = torch.empty(tokens, 16, device="meta", dtype=torch.bfloat16)
    compiled = torch.compile(layer, backend=get_backend(), fullgraph=True, dynamic=False)
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        compiled(x)
    ops = [e.op_invoke_info.func for e in runtime.event_list]
    assert torch.ops.tensor_cast.dispatch_ffn_combine.default in ops
    assert torch.ops.tensor_cast.moe_local_dispatch.default not in ops


def test_replicated_topology_preserves_w8a8_dispatch_noop(monkeypatch, caplog):
    monkeypatch.setattr(config.moe_comm, "allgather_token_threshold", 4)
    monkeypatch.setattr(moe_layer, "_quantized_allgather_threshold_warned", False)
    block = nn.Module()
    block.experts = _w8a8_dispatch_fixture(ep_size=1).experts.experts
    block.top_k = 2
    block.gate = nn.Linear(16, 4, bias=False, dtype=torch.bfloat16, device="meta")
    group = ParallelGroup(0, [[0, 1]], 2)
    single = ParallelGroup(0, [[0], [1]], 2)
    cfg = MoEConfig("test", dispatch_with_quant=True, gate_returns_raw_logits=True)
    layer = ParallelMoELayer(MoELayer(cfg, block), single, group, group, group, 0, 0)
    gm = make_fx(layer)(torch.empty(4, 16, device="meta", dtype=torch.bfloat16))
    targets = [n.target for n in gm.graph.nodes]
    assert "dispatch_with_quant" in caplog.text
    assert targets.count(torch.ops.tensor_cast.all_to_all.default) == 3
    assert torch.ops.tensor_cast.moe_local_dispatch.default not in targets


@pytest.mark.usefixtures("isolated_compiler_cache")
@pytest.mark.parametrize("dynamic", [False, True])
def test_compiled_default_aba_uses_current_batch_without_bound_rows(monkeypatch, dynamic):
    layer = _layer(monkeypatch).eval()
    compiled = torch.compile(layer, backend=get_backend(), fullgraph=True, dynamic=dynamic)
    rows_seen = []
    fused = layer._inner.fused_moe
    # Different complete batch sizes must not reuse accidentally pinned work.
    for tokens in (1, 4, 1):
        x = torch.empty(tokens, 16, device="meta", dtype=torch.bfloat16)
        infos = _run_analytic_moe(compiled, x)
        (dispatch,) = [info for info in infos if info.func == torch.ops.tensor_cast.moe_local_dispatch.default]
        rows = list(dispatch.args[3])
        expected = fused.get_split_sizes(tokens * fused.top_k, fused.top_k, full_token_count=tokens)[2][
            : fused.num_local_experts
        ]
        assert rows == expected
        rows_seen.append(rows)
    assert rows_seen[0] == rows_seen[2]
    assert rows_seen[0] != rows_seen[1]


@pytest.mark.parametrize("disable_repetition", [False, True])
def test_real_bailing_profile_admits_without_file_or_full_depth_requirement(monkeypatch, disable_repetition):
    from tests.helpers.model_assets import vendored_model_config_path
    from tests.regression.tensor_cast.conftest import get_session_model

    monkeypatch.setattr(config.moe_comm, "allgather_token_threshold", 4)
    monkeypatch.setattr(config.compilation.fusion_patterns, "enable_dispatch_ffn_combine", False)
    user = UserInputConfig(
        model_id=vendored_model_config_path("inclusionAI/Ling-3.0-flash-VL"),
        world_size=8,
        tp_size=8,
        ep_size=8,
        moe_tp_size=1,
        num_queries=4,
        query_len=1,
        context_length=128,
        decode=True,
        disable_repetition=disable_repetition,
        language_model_only=True,
        moe_allgather_token_threshold=4,
        quantize_linear_action="DISABLED",
        quantize_non_expert_linear_action="DISABLED",
    )
    model = get_session_model(user)
    layers = [layer for layer in model._inner.modules() if isinstance(layer, ParallelMoELayer)]
    assert model.text_config.num_hidden_layers == 42
    assert len(layers) == 40 if disable_repetition else bool(layers)
    assert all(layer._replicated_layout_supported for layer in layers)
    layer = layers[-1]
    x = torch.empty(4, model.text_config.hidden_size, device="meta", dtype=torch.bfloat16)
    gm = make_fx(layer)(x)
    targets = [node.target for node in gm.graph.nodes]
    assert targets.count(torch.ops.tensor_cast.moe_local_dispatch.default) == 1
    assert targets.count(torch.ops.tensor_cast.moe_local_combine.default) == 1
    assert targets.count(torch.ops.tensor_cast.all_reduce.default) == 1
    assert torch.ops.tensor_cast.moe_allgather_comm.default not in targets
