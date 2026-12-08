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
from tensor_cast.performance_model.op_estimator_registry import get_op_estimator
from tensor_cast.performance_model.utils import bytes_of_tensor
from tensor_cast.transformers.builtin_model.kimi_k3_fused_kernels import (
    _mega_moe_ep_split_sizes,
    fused_moe_forward_fused,
    install_k3_fused_kernel_ops,
    pin_k3_fused_moe_mode,
)
from tensor_cast.utils import performance_dtype

_K_LATENT, _N_FFN, _K_GROUPS = 3584, 3072, 112
# mega_moe only exists after install_k3_fused_kernel_ops() (autouse fixture);
# resolve it lazily inside helpers/tests, never at module import time.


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


def _mega_moe_case(num_tokens=960, top_k=16, num_experts=2, rank=0, rank_group=(0,)):
    """Meta-tensor setup for the mega_moe estimator tests (MXFP4 experts)."""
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
        (hidden, topk_ids, topk_weights, w1, w1_scale, w2, w2_scale, rank, list(rank_group), torch.bfloat16),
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
            weight_scale=torch.empty((out_features, k_groups), dtype=torch.float8_e8m0fnu, device="meta"),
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
    # gate_up contract: (K, 2N) per expert, numel == gate + up.
    assert w1[0].shape == (k_latent, 2 * n_ffn)
    assert w1[0].numel() == 2 * n_ffn * k_latent
    # scale covers both halves: (2N, K_group).
    assert w1_scale[0].shape == (2 * n_ffn, k_groups)
    assert w1_scale[0].numel() == 2 * n_ffn * k_groups
    assert w2[0].shape == (k_latent, n_ffn)
    assert w2_scale[0].shape == (k_latent, k_groups)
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

    # MXFP8 (FP8 payload weights) is still rejected: its weight/MMA shape
    # matches neither the MXFP4 nor the W4A8 kernel this estimator prices.
    bad_moe = _moe_of(
        {"gate_proj": (n_ffn, k_latent), "up_proj": (n_ffn, k_latent), "down_proj": (k_latent, n_ffn)},
        quant_type=LinearQuantType.MXFP8,
    )
    with pytest.raises(ValueError, match="MXFP4 or W4A8 expert projections"):
        fused_moe_forward_fused(bad_moe, hidden, ids, weights)
