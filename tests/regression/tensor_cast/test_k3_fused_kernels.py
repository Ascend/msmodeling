# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/PSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY
# KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Tests for the K3 fused MoE kernel (issue #700): mega_moe.

The AttnRes residual points are fused by the master ``attn_res_fused`` op
(Kimi-K3.1-Pro adaptation) and are not covered here.
"""

from types import SimpleNamespace

import pytest
import torch

from tensor_cast.core.quantization.datatypes import LinearQuantType
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.device import TEST_DEVICE, ATLAS_800, A5
from tensor_cast.performance_model import OpInvokeInfo
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.op_efficiency import OpEfficiencyProfile
from tensor_cast.performance_model.op_estimator_registry import get_op_estimator
from tensor_cast.performance_model.utils import bytes_of_tensor
from tensor_cast.runtime import Runtime
from tensor_cast.transformers.builtin_model.kimi_k3_fused_kernels import (
    _mega_moe_ep_split_sizes,
    fused_moe_forward_fused,
    install_k3_fused_kernel_ops,
    pin_k3_fused_moe_mode,
)
from tensor_cast.utils import DTYPE_FP4, performance_dtype

_K_LATENT, _N_FFN, _K_GROUPS = 3584, 3072, 112
# mega_moe only exists after install_k3_fused_kernel_ops() (autouse fixture);
# resolve it lazily inside helpers/tests, never at module import time.


@pytest.mark.parametrize("rank, expected_rows", [(0, 2), (1, 0)])
def test_kimi_general_mega_moe_routes_and_calibrates(rank, expected_rows):
    from tensor_cast.layers.moe_layer import _expected_max_z

    device = A5.A950_486T_128G
    hidden = torch.empty((1, 64), dtype=torch.bfloat16, device="meta")
    ids = torch.empty((1, 1), dtype=torch.int64, device="meta")
    scores = torch.empty((1, 1), dtype=torch.float32, device="meta")
    weight = torch.empty((64, 64), dtype=DTYPE_FP4, device="meta")
    scale = torch.empty((64, 2), dtype=torch.float8_e8m0fnu, device="meta")
    down = torch.empty((64, 32), dtype=DTYPE_FP4, device="meta")
    down_scale = torch.empty((64, 1), dtype=torch.float8_e8m0fnu, device="meta")
    moe = SimpleNamespace(
        experts=SimpleNamespace(experts=[object()], _is_module_list=True),
        ep_group=SimpleNamespace(rank=rank, rank_group=[0, 1]),
        num_global_experts=2,
        _expected_max_z=_expected_max_z(2),
        _global_tp_size=3,
        _k3_mega_moe_act_dtype=torch.float8_e4m3fn,
        _k3_mega_moe_weights=([weight], [scale], [down], [down_scale]),
    )
    op = torch.ops.tensor_cast.mega_moe.general
    profile = OpEfficiencyProfile(
        device.name, {str(op): (0.001, None, 0.02)}, {}, match="operator", includes_static_cost=False
    )

    def run(efficiency_profile):
        model = AnalyticPerformanceModel(device, op_efficiency_profile=efficiency_profile)
        with Runtime(model, device) as runtime:
            assert fused_moe_forward_fused(moe, hidden, ids, scores).shape == hidden.shape
        return next(event.perf_results["analytic"] for event in runtime.event_list if event.op_invoke_info.func == op)

    baseline, calibrated = run(None), run(profile)
    stats = baseline.statistics
    assert stats["routed_tokens"] == expected_rows
    assert stats["compute_rows"] == (3 if expected_rows else 0)
    assert calibrated.execution_time_s > baseline.execution_time_s > 0
    assert calibrated.statistics["comm_time_s"] > stats["comm_time_s"] > 0
    if expected_rows == 0:
        assert stats["dispatch_sent_bytes"] == 66
        assert stats["combine_sent_bytes"] == 0
        assert stats["combine_received_bytes"] == 128


def _mega_moe_estimator():
    # Resolve through the registry API: the table stores
    # (estimator, supports_op_efficiency) tuples since the Roofline
    # op-efficiency export support landed (issue #773), so a raw table
    # subscript hands back the tuple, not a callable.
    return get_op_estimator(torch.ops.tensor_cast.mega_moe.default, None)


@pytest.fixture(autouse=True)
def _register_ops():
    install_k3_fused_kernel_ops()
    yield


def _mega_moe_case(num_tokens=960, top_k=16, num_experts=2, rank=0, rank_group=(0,), act_dtype=torch.float8_e4m3fn):
    """Meta-tensor setup for the mega_moe estimator tests (MXFP4-weight experts).

    ``act_dtype`` is the activation dtype the fused kernel consumes:
    E4M3 (W4A8_MXFP, the production A5 package) by default, DTYPE_FP4 for
    W4A4_MXFP, torch.int8 for W4A8. Passing ``act_dtype=None`` exercises the
    weight-carrier fallback heuristic.
    """
    hidden = torch.empty((num_tokens, _K_LATENT), dtype=torch.bfloat16, device="meta")
    topk_ids = torch.empty((num_tokens, top_k), dtype=torch.int64, device="meta")
    topk_weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device="meta")
    w1 = [torch.empty((_K_LATENT, 2 * _N_FFN), dtype=torch.int4, device="meta") for _ in range(num_experts)]
    w1_scale = [
        torch.empty((2 * _N_FFN, _K_GROUPS), dtype=torch.float8_e8m0fnu, device="meta") for _ in range(num_experts)
    ]
    w2 = [torch.empty((_K_LATENT, _N_FFN), dtype=torch.int4, device="meta") for _ in range(num_experts)]
    w2_scale = [
        torch.empty((_K_LATENT, _K_GROUPS), dtype=torch.float8_e8m0fnu, device="meta") for _ in range(num_experts)
    ]
    out = torch.empty(hidden.shape, dtype=torch.bfloat16, device="meta")
    info = OpInvokeInfo(
        torch.ops.tensor_cast.mega_moe.default,
        (hidden, topk_ids, topk_weights, w1, w1_scale, w2, w2_scale, rank, list(rank_group), torch.bfloat16, act_dtype),
        {},
        out,
    )
    return SimpleNamespace(
        info=info,
        hidden=hidden,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1=w1,
        w1_scale=w1_scale,
        w2=w2,
        w2_scale=w2_scale,
        out=out,
    )


def test_attn_res_fused_op_is_master_owned():
    """AttnRes is fused by the master attn_res_fused; this PR must not re-register."""
    assert hasattr(torch.ops.tensor_cast, "attn_res_fused")
    assert not hasattr(torch.ops.tensor_cast, "attn_res_fwd")


def test_mega_moe_estimator_bills_single_fused_kernel():
    """EP=1 asserts the full formula: effective (efficiency-scaled) MMA/GP
    envelopes, real payload bytes, one fused-kernel launch, bound compare.
    """
    case = _mega_moe_case()
    device = A5.A950_486T_128G
    result = _mega_moe_estimator()(case.info, device)

    expected_mma = 960 * 16 * (3584 * 6144 + 3072 * 3584) * 2
    assert result.statistics["mma_ops"] == expected_mma
    assert result.statistics["routed_tokens"] == 960 * 16
    assert result.statistics["comm_time_s"] == 0.0  # single rank: EP folds to zero

    eff = device.compute_efficiency
    expected_compute = expected_mma / (device.mma_ops[performance_dtype(torch.float8_e4m3fn)] * eff) + (
        960 * 16
    ) * _N_FFN * 18 / (device.gp_ops[torch.float32] * eff)
    expected_bytes = bytes_of_tensor(case.hidden) + bytes_of_tensor(case.out)
    for tensors in (case.w1, case.w1_scale, case.w2, case.w2_scale):
        for t in tensors:
            expected_bytes += bytes_of_tensor(t)
    expected_memory = expected_bytes / (device.memory_bandwidth_bytes_ps * device.memory_efficiency)
    expected_launch = device.static_cost.mma_op_cost_s
    assert result.statistics["compute_time_s"] == pytest.approx(expected_compute)
    assert result.statistics["memory_access_time_s"] == pytest.approx(expected_memory)
    assert result.statistics["static_cost_time_s"] == expected_launch
    assert result.execution_time_s == pytest.approx(max(expected_compute, expected_memory) + expected_launch)
    assert result.statistics["is_compute_bound"] is (expected_compute > expected_memory)
    assert "single fused kernel" in result.statistics["overlap_model"]


def test_mega_moe_estimator_scales_compute_by_efficiency():
    """Halving compute_efficiency doubles the compute envelope and leaves
    memory/launch untouched; is_compute_bound compares effective envelopes.
    """
    from dataclasses import replace

    case = _mega_moe_case()
    base = A5.A950_486T_128G  # compute_efficiency 0.9
    eff_half = replace(base, name="EFF_HALF", compute_efficiency=0.45)

    r_base = _mega_moe_estimator()(case.info, base)
    r_half = _mega_moe_estimator()(case.info, eff_half)
    assert r_base.statistics["compute_time_s"] > 0
    assert r_half.statistics["compute_time_s"] == pytest.approx(2 * r_base.statistics["compute_time_s"])
    assert r_half.statistics["memory_access_time_s"] == pytest.approx(r_base.statistics["memory_access_time_s"])
    assert r_half.statistics["static_cost_time_s"] == r_base.statistics["static_cost_time_s"]
    for r in (r_base, r_half):
        assert r.statistics["is_compute_bound"] is (
            r.statistics["compute_time_s"] > r.statistics["memory_access_time_s"]
        )
    assert r_base.statistics["is_compute_bound"] is True


def test_mega_moe_estimator_prices_w4a4_mxfp_with_native_fp4_mma():
    """W4A4_MXFP (DTYPE_FP4 activations) bills NATIVE FP4 MMA — the same
    activation-dtype keying as _LINEAR_QUANT_MMA_FORMATS and the non-fused
    _mx_linear_properties_helper (review: W4A4_MXFP and W4A8_MXFP share the
    DTYPE_FP4 weight carrier and must not collapse into one FP8 branch).
    """
    device = A5.A950_486T_128G
    fp8_case = _mega_moe_case(act_dtype=torch.float8_e4m3fn)  # W4A8_MXFP (production)
    fp4_case = _mega_moe_case(act_dtype=DTYPE_FP4)  # W4A4_MXFP

    r_fp8 = _mega_moe_estimator()(fp8_case.info, device)
    r_fp4 = _mega_moe_estimator()(fp4_case.info, device)

    expected_mma = 960 * 16 * (3584 * 6144 + 3584 * 3072) * 2
    assert r_fp4.statistics["mma_ops"] == expected_mma
    # A5: the int4 MMA peak is 2x the FP8 peak, so only the MMA part of the
    # compute envelope halves; memory and launch envelopes are unchanged.
    fp4_peak = device.mma_ops[DTYPE_FP4]
    fp8_peak = device.mma_ops[performance_dtype(torch.float8_e4m3fn)]
    assert fp4_peak == 2 * fp8_peak
    gp_peak = device.gp_ops[torch.float32]
    situ = (960 * 16) * _N_FFN * 18 / (gp_peak * device.compute_efficiency)
    assert r_fp4.statistics["compute_time_s"] == pytest.approx(
        expected_mma / (fp4_peak * device.compute_efficiency) + situ
    )
    assert r_fp4.statistics["memory_access_time_s"] == pytest.approx(r_fp8.statistics["memory_access_time_s"])
    assert r_fp4.statistics["static_cost_time_s"] == r_fp8.statistics["static_cost_time_s"]
    assert r_fp4.statistics["compute_time_s"] < r_fp8.statistics["compute_time_s"]


def test_mega_moe_estimator_legacy_fallback_keeps_fp8_billing():
    """Direct calls WITHOUT act_dtype keep the pre-act_dtype billing: an
    int4 weight carrier must bill FP8 MMA (not native FP4), so legacy call
    sites see unchanged estimates (review: the fallback must not silently
    re-key DTYPE_FP4 carriers onto the FP4 branch).
    """
    device = A5.A950_486T_128G
    explicit = _mega_moe_case(act_dtype=torch.float8_e4m3fn)
    legacy = _mega_moe_case(act_dtype=None)  # int4 weight carrier, no act_dtype
    fp4 = _mega_moe_case(act_dtype=DTYPE_FP4)

    r_explicit = _mega_moe_estimator()(explicit.info, device)
    r_legacy = _mega_moe_estimator()(legacy.info, device)
    r_fp4 = _mega_moe_estimator()(fp4.info, device)

    assert r_legacy.statistics["compute_time_s"] == pytest.approx(r_explicit.statistics["compute_time_s"])
    # ... and it is NOT the native-FP4 envelope (whose MMA part halves).
    assert r_fp4.statistics["compute_time_s"] < r_legacy.statistics["compute_time_s"]
    assert r_legacy.statistics["memory_access_time_s"] == pytest.approx(r_fp4.statistics["memory_access_time_s"])


def test_mega_moe_meta_shape_and_validation():
    hidden = torch.empty((960, 3584), dtype=torch.bfloat16, device="meta")
    ids = torch.empty((960, 16), dtype=torch.int64, device="meta")
    weights = torch.empty((960, 16), dtype=torch.float32, device="meta")
    w1 = [torch.empty((3584, 6144), dtype=torch.int4, device="meta")]
    w1s = [torch.empty((6144, 112), dtype=torch.float8_e8m0fnu, device="meta")]
    w2 = [torch.empty((3072, 3584), dtype=torch.int4, device="meta")]
    w2s = [torch.empty((3584, 112), dtype=torch.float8_e8m0fnu, device="meta")]

    out = torch.ops.tensor_cast.mega_moe(hidden, ids, weights, w1, w1s, w2, w2s, 0, [0], torch.bfloat16)
    assert out.shape == (960, 3584)
    assert out.dtype == torch.bfloat16

    with pytest.raises(ValueError, match="equally sized expert weight lists"):
        torch.ops.tensor_cast.mega_moe(hidden, ids, weights, w1, w1s, [], [], 0, [0], torch.bfloat16)

    with pytest.raises(ValueError, match="member of rank_group"):
        torch.ops.tensor_cast.mega_moe(hidden, ids, weights, w1, w1s, w2, w2s, 3, [0, 1], torch.bfloat16)


def test_model_runner_derives_fused_mode_from_dispatch_ffn_combine():
    """The mode derives from the shared enable_dispatch_ffn_combine flag and
    stays runner-scoped: the performance-model factory pins nothing.
    """
    from tensor_cast.core.model_runner import ModelRunner

    class _FakeMoE:
        routed_expert_down_proj = object()

    class _FakeModel:
        def __init__(self):
            self.moe = _FakeMoE()

        def modules(self):
            yield self
            yield self.moe

    # Factory side-effect free: enabling the flag in a performance-model
    # build must not pin anything (only ModelRunner pins after a real build).
    user_input = UserInputConfig(
        model_id="offline/model",
        device=TEST_DEVICE.name,
        enable_dispatch_ffn_combine=True,
    )
    assert ModelRunner.create_performance_models(user_input, TEST_DEVICE)

    model = _FakeModel()
    pin_k3_fused_moe_mode(model, "fused")
    assert getattr(model.moe, "k3_fused_kernel_mode") == "fused"

    model2 = _FakeModel()
    pin_k3_fused_moe_mode(model2, "aten")
    assert not hasattr(model2.moe, "k3_fused_kernel_mode")


def test_fused_moe_instance_carries_pinned_mode():
    """pin_k3_fused_moe_mode marks only the latent-MoE instances (duck-typed
    by routed_expert_down_proj); ``aten`` leaves instances untouched.
    """

    class _FakeMoE:
        routed_expert_down_proj = object()

    class _FakeOther:
        pass

    class _FakeModel:
        def __init__(self, children):
            self._children = children

        def modules(self):
            yield self
            yield from self._children

    model = _FakeModel([_FakeMoE(), _FakeOther()])
    pin_k3_fused_moe_mode(model, "fused")
    assert model._children[0].k3_fused_kernel_mode == "fused"
    assert not hasattr(model._children[1], "k3_fused_kernel_mode")

    model2 = _FakeModel([_FakeMoE(), _FakeOther()])
    pin_k3_fused_moe_mode(model2, "aten")
    assert not hasattr(model2._children[0], "k3_fused_kernel_mode")


def test_pin_prebuilds_mega_moe_weight_placeholders():
    """A fused pin pre-builds the shape-only expert weight placeholders at
    build time, so the forward (and any compiled replay of it) reuses the
    cache and emits no placeholder aten.empty allocations into the traced
    graph (issue #780: with 28 local experts per layer those allocations
    were traced and billed as real memory writes — ~28% of a decode step).
    """
    from types import SimpleNamespace

    from tensor_cast.transformers.builtin_model.kimi_k3_fused_kernels import (
        fused_moe_forward_fused,
    )

    def _make_proj(out_f, in_f):
        return SimpleNamespace(
            qweight=torch.empty((out_f, in_f), dtype=torch.int4, device="meta"),
            weight_scale=torch.empty((out_f, in_f // 32), dtype=torch.float8_e8m0fnu, device="meta"),
            quant_config=SimpleNamespace(quant_type=LinearQuantType.MXFP4),
        )

    experts = [
        SimpleNamespace(
            gate_proj=_make_proj(3072, 3584),
            up_proj=_make_proj(3072, 3584),
            down_proj=_make_proj(3584, 3072),
        )
        for _ in range(2)
    ]
    moe = SimpleNamespace(
        routed_expert_down_proj=object(),
        experts=SimpleNamespace(experts=experts, _is_module_list=True),
        ep_group=SimpleNamespace(rank=0, rank_group=[0], world_size=1),
    )
    pin_k3_fused_moe_mode(SimpleNamespace(modules=lambda: iter([moe])), "fused")

    weights = moe._k3_mega_moe_weights
    assert weights is not None
    # gate_up (2N, K) placeholder covering both halves, w2 passthrough.
    assert weights[0][0].shape == (2 * 3072, 3584)
    assert weights[2][0].shape == (3584, 3072)

    hidden = torch.empty((6, 3584), dtype=torch.bfloat16, device="meta")
    ids = torch.empty((6, 16), dtype=torch.int64, device="meta")
    w = torch.empty((6, 16), dtype=torch.float32, device="meta")
    out = fused_moe_forward_fused(moe, hidden, ids, w)
    assert out.shape == (6, 3584)
    # The forward reused the pre-built cache: no re-collection happened.
    assert moe._k3_mega_moe_weights is weights

    # An aten pin leaves the placeholders untouched (lazy fallback only).
    moe2 = SimpleNamespace(
        routed_expert_down_proj=object(),
        experts=SimpleNamespace(experts=experts, _is_module_list=True),
        ep_group=SimpleNamespace(rank=0, rank_group=[0], world_size=1),
    )
    pin_k3_fused_moe_mode(SimpleNamespace(modules=lambda: iter([moe2])), "aten")
    assert not hasattr(moe2, "k3_fused_kernel_mode")
    assert not hasattr(moe2, "_k3_mega_moe_weights")


def test_mega_moe_ep_split_sizes_sum_to_routed_tokens():
    """all_to_all splits must sum to m_total; empty ranks stay 0 (no max(1,))."""
    assert _mega_moe_ep_split_sizes(10, 4) == [3, 3, 2, 2]
    assert sum(_mega_moe_ep_split_sizes(10, 4)) == 10
    # m_total < ep_size: empty ranks stay 0 instead of being inflated to 1.
    assert _mega_moe_ep_split_sizes(2, 4) == [1, 1, 0, 0]
    assert sum(_mega_moe_ep_split_sizes(2, 4)) == 2
    assert _mega_moe_ep_split_sizes(12, 4) == [3, 3, 3, 3]
    assert _mega_moe_ep_split_sizes(0, 4) == [0, 0, 0, 0]


def test_mega_moe_estimator_bills_real_ep_group_comm():
    """Cross-node EP groups (strided ranks, e.g. [1, 5, 9, 13] on a 2-node
    topology) reach the comm model instead of being billed as intra-node.
    """
    case = _mega_moe_case(num_tokens=10, top_k=1, rank=1, rank_group=(1, 5, 9, 13))
    result = _mega_moe_estimator()(case.info, A5.A950_486T_128G)
    assert result.statistics["comm_time_s"] > 0
    assert result.statistics["routed_tokens"] == 10


def test_mega_moe_estimator_raises_without_fp8_peak():
    """Profiles without an FP8 MMA rate refuse MXFP4 experts instead of
    borrowing an unrelated peak; W4A8 (INT8 MMA) is still billed fine.
    """
    from dataclasses import replace

    case = _mega_moe_case()
    no_fp8_profile = replace(
        TEST_DEVICE,
        name="TEST_DEVICE_NO_FP8",
        mma_ops={torch.float32: 99.5 * 1e12, torch.int8: 199 * 1e12},
    )
    with pytest.raises(ValueError, match="float8_e5m2 MMA rate"):
        _mega_moe_estimator()(case.info, no_fp8_profile)

    w4a8_w1 = [torch.empty((3584, 6144), dtype=torch.int8, device="meta") for _ in range(2)]
    w4a8_w2 = [torch.empty((3072, 3584), dtype=torch.int8, device="meta") for _ in range(2)]
    w4a8_info = OpInvokeInfo(
        torch.ops.tensor_cast.mega_moe.default,
        (
            case.hidden,
            case.topk_ids,
            case.topk_weights,
            w4a8_w1,
            case.w1_scale,
            w4a8_w2,
            case.w2_scale,
            0,
            [0],
            torch.bfloat16,
        ),
        {},
        case.out,
    )
    assert _mega_moe_estimator()(w4a8_info, no_fp8_profile).execution_time_s > 0


def test_mega_moe_estimator_prices_w4a8_with_int8_logical_mma():
    """W4A8: INT8 MMA on the logical (unpacked) weight dims, packed bytes."""
    device = ATLAS_800.A3_560T_128G_DIE  # no FP8 hardware; INT8 MMA only

    def _packed(shape2d):
        # Real W4A8 qweight: (out, in) int8 carrier, in-dim halved by packing.
        out_f, in_f = shape2d
        return torch.empty((out_f, in_f // 2), dtype=torch.int8, device="meta")

    hidden = torch.empty((960, 3584), dtype=torch.bfloat16, device="meta")
    topk_ids = torch.empty((960, 16), dtype=torch.int64, device="meta")
    topk_weights = torch.empty((960, 16), dtype=torch.float32, device="meta")
    # gate/up: (N, K) packed -> views keep the (K, 2N) contract shape.
    w1 = [_packed((3072, 3584)) for _ in range(2)]
    w1_scale = [torch.empty((2,), dtype=torch.float32, device="meta")]
    w2 = [_packed((3584, 3072)) for _ in range(2)]
    w2_scale = [torch.empty((2,), dtype=torch.float32, device="meta")]
    out = torch.empty((960, 3584), dtype=torch.bfloat16, device="meta")

    info = OpInvokeInfo(
        torch.ops.tensor_cast.mega_moe.default,
        (hidden, topk_ids, topk_weights, w1, w1_scale, w2, w2_scale, 0, [0], torch.bfloat16),
        {},
        out,
    )
    result = _mega_moe_estimator()(info, device)

    # Logical MMA: packed storage numels doubled back before counting.
    routed = 960 * 16
    expected_mma = routed * ((3584 * 3072 // 2) * 2 + (3072 * 3584 // 2) * 2) * 2
    assert result.statistics["mma_ops"] == expected_mma
    assert result.execution_time_s > 0
    int8_peak = device.mma_ops[torch.int8]
    assert result.statistics["is_compute_bound"] is (
        expected_mma / (int8_peak * device.compute_efficiency)
        > result.statistics["memory_bytes"] / (device.memory_bandwidth_bytes_ps * device.memory_efficiency)
    )


def test_mega_moe_estimator_bills_only_active_expert_weights():
    """Weight reads scale with min(num_local_experts, routed_tokens), not all."""
    # 16 local experts but only 8 routed tokens: at most 8 distinct experts
    # can be hit, so only the first 8 experts' weights may be billed.
    case = _mega_moe_case(num_tokens=4, top_k=2, num_experts=16)
    result = _mega_moe_estimator()(case.info, A5.A950_486T_128G)
    assert result.statistics["active_experts"] == 8

    expected_weight_bytes = 0
    for tensors in (case.w1[:8], case.w1_scale[:8], case.w2[:8], case.w2_scale[:8]):
        for t in tensors:
            expected_weight_bytes += bytes_of_tensor(t)
    expected_bytes = bytes_of_tensor(case.hidden) + expected_weight_bytes + bytes_of_tensor(case.out)
    assert result.statistics["memory_bytes"] == expected_bytes


def test_fused_moe_forward_fused_covers_gate_and_up_weights():
    """w1/w1_scale must cover BOTH the gate and up halves, cached per instance."""
    k_latent, n_ffn, k_groups = _K_LATENT, _N_FFN, _K_GROUPS

    def _make_proj(out_features, in_features, quant_type=LinearQuantType.MXFP4):
        # TensorCastQuantLinear layout: qweight (out, in), scale (out, K_group).
        return SimpleNamespace(
            qweight=torch.empty((out_features, in_features), dtype=torch.int4, device="meta"),
            weight_scale=torch.empty((out_features, in_features // 32), dtype=torch.float8_e8m0fnu, device="meta"),
            quant_config=SimpleNamespace(quant_type=quant_type),
        )

    def _moe_of(projs, quant_type=LinearQuantType.MXFP4):
        expert = SimpleNamespace(**{name: _make_proj(shape[0], shape[1], quant_type) for name, shape in projs.items()})
        return SimpleNamespace(
            experts=SimpleNamespace(experts=[expert], _is_module_list=True),
            ep_group=SimpleNamespace(rank=5, rank_group=[0, 4, 5, 9], world_size=4),
        )

    experts = [
        SimpleNamespace(
            gate_proj=_make_proj(n_ffn, k_latent),
            up_proj=_make_proj(n_ffn, k_latent),
            down_proj=_make_proj(k_latent, n_ffn),
        )
        for _ in range(2)
    ]
    fused_moe = SimpleNamespace(
        experts=SimpleNamespace(experts=experts, _is_module_list=True),
        ep_group=SimpleNamespace(rank=5, rank_group=[0, 4, 5, 9], world_size=4),
    )
    hidden = torch.empty((6, k_latent), dtype=torch.bfloat16, device="meta")
    ids = torch.empty((6, 16), dtype=torch.int64, device="meta")
    weights = torch.empty((6, 16), dtype=torch.float32, device="meta")

    out = fused_moe_forward_fused(fused_moe, hidden, ids, weights)
    assert out.shape == (6, k_latent)

    w1, w1_scale, w2, w2_scale = fused_moe._k3_mega_moe_weights
    # gate_up contract: (2N, K) per expert, numel == gate + up.
    assert w1[0].shape == (2 * n_ffn, k_latent)
    assert w1[0].numel() == 2 * n_ffn * k_latent
    # scale covers both halves: (2N, K_group).
    assert w1_scale[0].shape == (2 * n_ffn, k_groups)
    assert w1_scale[0].numel() == 2 * n_ffn * k_groups
    assert w2[0].shape == (k_latent, n_ffn)
    assert w2_scale[0].shape == (k_latent, n_ffn // 32)
    # The fused weight views are cached: a second forward must reuse them.
    cached = (w1, w1_scale, w2, w2_scale)
    fused_moe_forward_fused(fused_moe, hidden, ids, weights)
    assert fused_moe._k3_mega_moe_weights == cached

    # gate/up shape mismatch must fail loudly instead of dropping the up half.
    bad_expert = SimpleNamespace(
        gate_proj=_make_proj(n_ffn, k_latent),
        up_proj=_make_proj(n_ffn + 8, k_latent),
        down_proj=_make_proj(k_latent, n_ffn),
    )
    bad_moe = SimpleNamespace(
        experts=SimpleNamespace(experts=[bad_expert], _is_module_list=True),
        ep_group=fused_moe.ep_group,
    )
    with pytest.raises(RuntimeError, match="shape mismatch"):
        fused_moe_forward_fused(bad_moe, hidden, ids, weights)

    # W4A8 experts are admitted too (A3-class deployments).
    w4a8_moe = _moe_of(
        {"gate_proj": (n_ffn, k_latent), "up_proj": (n_ffn, k_latent), "down_proj": (k_latent, n_ffn)},
        quant_type=LinearQuantType.W4A8,
    )
    out = fused_moe_forward_fused(w4a8_moe, hidden, ids, weights)
    assert out.shape == (6, k_latent)
    assert len(w4a8_moe._k3_mega_moe_weights[0]) == 1  # one local expert, views cached

    # W4A8_MXFP (the production A5 package: MXFP4 weights + MXFP8 E4M3
    # activations) is admitted — the guard must accept it alongside MXFP4.
    w4a8_mxfp_moe = _moe_of(
        {"gate_proj": (n_ffn, k_latent), "up_proj": (n_ffn, k_latent), "down_proj": (k_latent, n_ffn)},
        quant_type=LinearQuantType.W4A8_MXFP,
    )
    out = fused_moe_forward_fused(w4a8_mxfp_moe, hidden, ids, weights)
    assert out.shape == (6, k_latent)

    # Mixed quant actions must be rejected instead of billing the whole op
    # on the first expert's format (review): MXFP4 and W4A8_MXFP share the
    # int4 weight carrier and MX scale layout, so only the act-dtype check
    # can catch the mix — across experts AND within one expert's
    # gate/up/down.
    mixed_experts_moe = SimpleNamespace(
        experts=SimpleNamespace(
            experts=[
                SimpleNamespace(
                    gate_proj=_make_proj(n_ffn, k_latent),
                    up_proj=_make_proj(n_ffn, k_latent),
                    down_proj=_make_proj(k_latent, n_ffn),
                ),
                SimpleNamespace(
                    gate_proj=_make_proj(n_ffn, k_latent, LinearQuantType.W4A8_MXFP),
                    up_proj=_make_proj(n_ffn, k_latent, LinearQuantType.W4A8_MXFP),
                    down_proj=_make_proj(k_latent, n_ffn, LinearQuantType.W4A8_MXFP),
                ),
            ],
            _is_module_list=True,
        ),
        ep_group=fused_moe.ep_group,
    )
    with pytest.raises(ValueError, match="uniform.*across all local experts"):
        fused_moe_forward_fused(mixed_experts_moe, hidden, ids, weights)

    mixed_proj_moe = _moe_of(
        {"gate_proj": (n_ffn, k_latent), "up_proj": (n_ffn, k_latent), "down_proj": (k_latent, n_ffn)}
    )
    mixed_proj_moe.experts.experts[0].up_proj = _make_proj(n_ffn, k_latent, LinearQuantType.W4A8_MXFP)
    with pytest.raises(ValueError, match="uniform quant action per expert"):
        fused_moe_forward_fused(mixed_proj_moe, hidden, ids, weights)

    # MXFP8 (FP8 payload weights) is still rejected: its weight/MMA shape
    # matches neither the MXFP4 nor the W4A8 kernel this estimator prices.
    bad_moe = _moe_of(
        {"gate_proj": (n_ffn, k_latent), "up_proj": (n_ffn, k_latent), "down_proj": (k_latent, n_ffn)},
        quant_type=LinearQuantType.MXFP8,
    )
    with pytest.raises(ValueError, match="MXFP4, W4A8_MXFP or W4A8"):
        fused_moe_forward_fused(bad_moe, hidden, ids, weights)
