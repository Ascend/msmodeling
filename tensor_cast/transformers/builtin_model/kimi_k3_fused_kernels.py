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

"""Fused-kernel ops for Kimi-K3 (issue #700).

Production A5 runs the ``MegaMoe`` super-fused kernel (EP dispatch +
expert FFN + SiTU + routing merge + combine, one launch); the aten
decomposition charges per-op static costs (2-5 us x ~1.4k-3.4k
ops/layer = 59-66% of the simulated MoE time) and over-counts HBM
traffic.  The AttnRes residual domain is fused unconditionally by the
master ``attn_res_fused`` op and is not owned by this module.

This module registers ``mega_moe`` and its estimator.  The fused mode
is driven by the shared ``enable_dispatch_ffn_combine`` compilation
flag: ``ModelRunner`` pins the mode on the latent-MoE instances right
after the build (see :func:`pin_k3_fused_moe_mode`).
"""

from __future__ import annotations

from typing import List, Optional

import torch

from ...utils import DTYPE_FP4, performance_dtype, register_tensor_cast_op


_FUSED_KERNEL_OPS_REGISTERED = False


def _mega_moe_ep_split_sizes(m_total: int, ep_size: int) -> List[int]:
    """Distribute routed tokens over the EP group: splits sum to m_total,
    empty ranks stay 0 (a max(1, ...) split would overclaim or drop the
    remainder and skew the EP comm time).
    """
    base, rem = divmod(m_total, ep_size)
    return [base + (1 if idx < rem else 0) for idx in range(ep_size)]


def install_k3_fused_kernel_ops() -> None:
    """Idempotently register the ``mega_moe`` fused op."""
    global _FUSED_KERNEL_OPS_REGISTERED
    if _FUSED_KERNEL_OPS_REGISTERED:
        return

    from ...performance_model import (
        OpInvokeInfo,
        PerformanceModel,
        register_op_estimator,
    )
    from ...performance_model.utils import bytes_of_tensor

    # mega_moe: EP dispatch + expert FFN + SiTU + combine (single kernel).
    # Estimator follows the DFC model (``max(compute, memory) + 2*all_to_all``)
    # plus ONE launch static cost; weights are MXFP4 payloads with E8M0
    # scales, activations are quantized to MXFP8 E4M3.
    @register_tensor_cast_op("mega_moe")
    def _mega_moe_op(
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w1: List[torch.Tensor],
        w1_scale: List[torch.Tensor],
        w2: List[torch.Tensor],
        w2_scale: List[torch.Tensor],
        rank: int,
        rank_group: List[int],
        out_dtype: Optional[torch.dtype] = None,
        act_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        if not w1 or len(w1) != len(w2):
            raise ValueError("mega_moe requires equally sized expert weight lists")
        ep_size = len(rank_group) if rank_group else 1
        if ep_size < 1 or rank not in (rank_group or [rank]):
            raise ValueError(f"mega_moe rank {rank} must be a member of rank_group {rank_group}")
        dtype = out_dtype if out_dtype is not None else hidden_states.dtype
        return torch.empty(hidden_states.shape, dtype=dtype, device=hidden_states.device)

    def _mega_moe_mma_ops(hidden_states, topk_ids, w1, w2, pack_factor: int = 1) -> int:
        num_tokens = hidden_states.size(0)
        top_k = topk_ids.size(-1) if topk_ids.dim() > 1 else 1
        routed_tokens = num_tokens * top_k
        # w1: (K, 2N) gate_up, w2: (N, K) down — one local expert each.
        # pack_factor converts packed storage elements (W4A8 int4-in-int8)
        # back to logical weight elements for the MMA count.
        w1_numel = w1[0].numel() * pack_factor if w1 else 0
        w2_numel = w2[0].numel() * pack_factor if w2 else 0
        return routed_tokens * (w1_numel + w2_numel) * 2

    @register_op_estimator(torch.ops.tensor_cast.mega_moe.default, None)
    def _mega_moe_estimator(op_invoke_info, device_profile):
        hidden_states = op_invoke_info.args[0]
        topk_ids = op_invoke_info.args[1]
        w1 = op_invoke_info.args[3]
        w1_scale = op_invoke_info.args[4]
        w2 = op_invoke_info.args[5]
        w2_scale = op_invoke_info.args[6]
        rank = op_invoke_info.args[7] if len(op_invoke_info.args) > 7 else 0
        rank_group = op_invoke_info.args[8] if len(op_invoke_info.args) > 8 else None
        act_dtype = op_invoke_info.args[10] if len(op_invoke_info.args) > 10 else None

        num_tokens = hidden_states.size(0)
        hidden = hidden_states.size(1) if hidden_states.dim() > 1 else 0
        top_k = topk_ids.size(-1) if topk_ids.dim() > 1 else 1
        m_total = num_tokens * top_k

        # Three priced expert formats, keyed by the ACTIVATION dtype the
        # kernel consumes (mirroring _LINEAR_QUANT_MMA_FORMATS and
        # _mx_linear_properties_helper, which bill on the activation dtype —
        # the W4A4_MXFP and W4A8_MXFP weight carriers are both DTYPE_FP4 and
        # cannot be told apart from w1 alone):
        #   - W4A8_MXFP (A5 production): E4M3 activations -> FP8 MMA via
        #     performance_dtype.
        #   - W4A4_MXFP: DTYPE_FP4 activations -> native FP4 MMA.
        #   - W4A8 (A3-class): two int4 payloads packed per int8 element,
        #     INT8 activations -> INT8 MMA on the LOGICAL (unpacked) dims;
        #     HBM bytes keep using the packed storage elements.
        # act_dtype is absent for direct/legacy callers: keep the
        # PRE-act_dtype billing exactly (int8/uint8 weight carrier -> W4A8,
        # everything else — including DTYPE_FP4 carriers — -> FP8), so old
        # call sites see unchanged estimates. Native FP4 pricing requires
        # the explicit act_dtype.
        if act_dtype is not None:
            dispatch_key = act_dtype
        else:
            w1_dtype = w1[0].dtype if w1 else None
            dispatch_key = torch.int8 if w1_dtype in (torch.int8, torch.uint8) else torch.float8_e4m3fn
        if dispatch_key in (torch.int8, torch.uint8):
            peak_dtype = torch.int8
            dispatch_dtype = torch.int8
            pack_factor = 2
        elif dispatch_key == DTYPE_FP4:
            peak_dtype = DTYPE_FP4
            dispatch_dtype = DTYPE_FP4
            pack_factor = 1
        else:
            peak_dtype = performance_dtype(torch.float8_e4m3fn)
            dispatch_dtype = torch.float8_e4m3fn
            pack_factor = 1
        mma_ops = _mega_moe_mma_ops(hidden_states, topk_ids, w1, w2, pack_factor=pack_factor)
        mma_peak = device_profile.mma_ops.get(peak_dtype, 0)
        # Effective throughput like the aten/DFC estimators: peaks scale by
        # compute_efficiency, else the compute envelope is understated and the
        # bound classification can flip.
        compute_efficiency = device_profile.compute_efficiency
        if mma_ops:
            if mma_peak <= 0:
                raise ValueError(
                    f"mega_moe fused estimate needs a positive {peak_dtype} MMA rate on {device_profile.name}"
                )
            compute_s = mma_ops / (mma_peak * compute_efficiency)
        else:
            compute_s = 0.0

        # SiTU activation on the routed tokens (gate/up output width of w1's
        # N half).
        ffn_out = (w1[0].size(-1) // 2) if w1 else 0
        situ_gp = m_total * ffn_out * 18
        gp_peak = device_profile.gp_ops.get(torch.float32, 0)
        compute_s += situ_gp / (gp_peak * compute_efficiency) if gp_peak else 0.0

        # HBM traffic: input + weights/scales of the experts actually hit
        # (min(num_local, m_total)) + output write at its true dtype.
        active_experts = min(len(w1), m_total) if m_total > 0 else 0
        memory_bytes = bytes_of_tensor(hidden_states)
        for tensors in (
            w1[:active_experts],
            w1_scale[:active_experts],
            w2[:active_experts],
            w2_scale[:active_experts],
        ):
            for t in tensors:
                if isinstance(t, torch.Tensor):
                    memory_bytes += bytes_of_tensor(t)
        if op_invoke_info.out is not None:
            memory_bytes += bytes_of_tensor(op_invoke_info.out)
        else:
            out_dtype = op_invoke_info.args[9] if len(op_invoke_info.args) > 9 else hidden_states.dtype
            memory_bytes += hidden_states.numel() * torch.empty((), dtype=out_dtype).element_size()
        memory_bw = device_profile.memory_bandwidth_bytes_ps * device_profile.memory_efficiency
        memory_s = memory_bytes / memory_bw if memory_bw else 0.0

        # EP comm folded inside the kernel: 2 x all_to_all on the routed
        # (quantized) tokens; the EP group is the real one, so cross-node
        # groups pick cross-node links.
        comm_s = 0.0
        ep_size = len(rank_group) if isinstance(rank_group, (list, tuple)) else 1
        if ep_size > 1 and m_total > 0:
            from ...performance_model import _estimate_collective_comm

            split = _mega_moe_ep_split_sizes(m_total, ep_size)
            routed_x = torch.empty((m_total, hidden), dtype=dispatch_dtype, device="meta")
            comm_info = OpInvokeInfo(
                torch.ops.tensor_cast.all_to_all.default,
                (routed_x, split, split, rank, list(rank_group)),
                None,
                routed_x,
            )
            comm_s = 2 * _estimate_collective_comm(comm_info, device_profile).execution_time_s

        # One fused-kernel launch: same rule as _estimate_static_cost — an
        # MMA-bearing kernel bills mma_op_cost_s (even at EP=1).
        launch_cost_s = device_profile.static_cost.mma_op_cost_s if mma_ops else 0.0
        total_s = max(compute_s, memory_s) + comm_s + launch_cost_s
        return PerformanceModel.Result(
            execution_time_s=total_s,
            statistics={
                "overlap_model": "max(expert_compute, memory) + 2*all_to_all + 1 launch (single fused kernel)",
                "routed_tokens": m_total,
                "mma_ops": mma_ops,
                "memory_bytes": memory_bytes,
                "active_experts": active_experts,
                "comm_time_s": comm_s,
                "static_cost_time_s": launch_cost_s,
                "compute_time_s": compute_s,
                "memory_access_time_s": memory_s,
                "is_compute_bound": compute_s > memory_s,
            },
        )

    _FUSED_KERNEL_OPS_REGISTERED = True


def pin_k3_fused_moe_mode(model, mode: str) -> None:
    """Pin the K3 fused-kernel mode on the model's latent-MoE instances.

    Called by ``ModelRunner`` right after ``build_model`` (issue #700): a
    per-instance string keeps concurrent runners isolated and is Dynamo-
    traceable (specialized with a guard).  The mode derives from the shared
    ``enable_dispatch_ffn_combine`` flag — each model family maps it to its
    own fused operator (DFC for DeepSeek-style graphs, MegaMoe for K3).
    Latent-MoE instances are identified by the ``routed_expert_down_proj``
    attribute the K3 patch attaches; ``aten`` leaves them untouched.

    For ``fused``, the shape-only expert weight placeholders are also
    pre-built here so the per-layer first forward (and any compiled
    replay of it) carries no placeholder ``aten.empty`` allocations
    (issue #780: those used to be traced and billed as real memory
    writes — with 28 local experts/layer they dominated ~28% of a
    decode step).
    """
    if mode == "fused":
        for module in model.modules():
            if getattr(module, "routed_expert_down_proj", None) is not None:
                module.k3_fused_kernel_mode = mode
                experts_wrapper = getattr(module, "experts", None)
                experts = experts_wrapper.experts if getattr(experts_wrapper, "_is_module_list", False) else None
                if experts and getattr(module, "_k3_mega_moe_weights", None) is None:
                    module._k3_mega_moe_weights = _collect_mega_moe_weights(module, experts)


def _collect_mega_moe_weights(fused_moe, experts):
    """Collect the per-local-expert fused weight entries once.

    The gate/up halves are covered by shape-only placeholders (the
    estimator just consumes numel/shape and int4 carriers cannot go
    through aten transpose/cat); w2/w2_scale are passed through as-is.
    Called at build time by :func:`pin_k3_fused_moe_mode` (issue #780:
    building these inside the forward emitted one aten.empty per expert
    half into the traced graph — billed as real memory writes, up to
    ~28% of a decode step) and kept as a lazy fallback for direct
    callers that never went through the pin.
    """
    from ...core.quantization.datatypes import LinearQuantType
    from ...quantize_utils import quant_type_to_dynamic_quant_dtype

    w1, w1_scale, w2, w2_scale = [], [], [], []
    seen_acts = set()
    for expert in experts:
        # KimiBlockSparseMLP names its projections w1/w3/w2; generic
        # MoE experts use gate_proj/up_proj/down_proj. Accept both.
        gate = getattr(expert, "gate_proj", None)
        if gate is None:
            gate = getattr(expert, "w1", None)
        up = getattr(expert, "up_proj", None)
        if up is None:
            up = getattr(expert, "w3", None)
        down = getattr(expert, "down_proj", None)
        if down is None:
            down = getattr(expert, "w2", None)
        if gate is None or up is None or down is None:
            raise RuntimeError("mega_moe fused mode requires gate/up/down projections per expert")
        if not hasattr(gate, "qweight"):
            raise RuntimeError("mega_moe fused mode requires quantized (MXFP4) expert weights")
        # Expert weight formats priced by the estimator, keyed by the
        # activation dtype the kernel consumes (W4A4_MXFP -> DTYPE_FP4
        # activations -> native FP4 MMA; W4A8_MXFP, the production A5
        # package -> E4M3 activations -> FP8 MMA; packed-int8 W4A8
        # (A3-class) -> INT8 MMA). MXFP8 (FP8 payload weights) matches
        # neither kernel's shape and is rejected rather than served
        # mismatched timings.
        allowed_quant_types = (
            LinearQuantType.MXFP4,
            LinearQuantType.W4A8_MXFP,
            LinearQuantType.W4A8,
        )
        if any(
            getattr(getattr(proj, "quant_config", None), "quant_type", None) not in allowed_quant_types
            for proj in (gate, up, down)
        ):
            raise ValueError(
                "mega_moe fused mode requires MXFP4, W4A8_MXFP or W4A8 "
                "expert projections; quantize the experts accordingly or run "
                "without --compilation-config enable_dispatch_ffn_combine"
            )
        if gate.qweight.shape != up.qweight.shape:
            raise RuntimeError(
                f"mega_moe gate/up qweight shape mismatch: {tuple(gate.qweight.shape)} vs {tuple(up.qweight.shape)}"
            )
        # The fused kernel consumes ONE activation format: all local
        # experts and all of gate/up/down must share the same quant
        # action. Mixing e.g. MXFP4 (FP4 MMA) with W4A8_MXFP (FP8 MMA)
        # passes the shape checks above (identical int4 carriers/scale
        # layouts) but would bill the whole op on the first expert's
        # format — reject it explicitly (review).
        proj_acts = {
            quant_type_to_dynamic_quant_dtype(getattr(proj, "quant_config", None).quant_type)
            for proj in (gate, up, down)
        }
        if len(proj_acts) != 1:
            raise ValueError(
                "mega_moe fused mode requires a uniform quant action per "
                f"expert (gate/up/down); found mixed: {sorted(str(a) for a in proj_acts)}"
            )
        seen_acts.add(proj_acts.pop())
        # qweight is (..., out, in); legacy MegaMoE takes gate_up as (..., K, 2N).
        # Build a shape-only placeholder covering BOTH halves; a
        # gate-only half would halve w1 and mis-align the SiTU halves.
        gate_shape = gate.qweight.shape  # (..., N, K)
        act_dtype = quant_type_to_dynamic_quant_dtype(gate.quant_config.quant_type)
        # The general operator takes weights in (out, in) order.
        dims = (gate_shape[-1], 2 * gate_shape[-2]) if act_dtype == torch.int8 else (2 * gate_shape[-2], gate_shape[-1])
        w1_shape = gate_shape[:-2] + dims
        w1.append(torch.empty(w1_shape, dtype=gate.qweight.dtype, device=gate.qweight.device))
        if gate.weight_scale.shape != up.weight_scale.shape:
            raise RuntimeError(
                f"mega_moe gate/up weight_scale shape mismatch: "
                f"{tuple(gate.weight_scale.shape)} vs {tuple(up.weight_scale.shape)}"
            )
        # Scale placeholder covering both halves: the out dim doubles
        # for every layout (MX (N, K_group), W4A8 (N,) or scalar); real
        # cat would trip dynamo fake-tensor handling for the scalar case.
        scale_shape = tuple(gate.weight_scale.shape)
        if len(scale_shape) >= 2:
            w1s_shape = scale_shape[:-2] + (2 * scale_shape[-2], scale_shape[-1])
        elif len(scale_shape) == 1:
            w1s_shape = (2 * scale_shape[0],)
        else:  # scalar per-tensor dynamic scale
            w1s_shape = (2,)
        w1_scale.append(torch.empty(w1s_shape, dtype=gate.weight_scale.dtype, device=gate.weight_scale.device))
        w2.append(down.qweight)
        w2_scale.append(down.weight_scale)
        if getattr(fused_moe, "_k3_mega_moe_act_dtype", None) is None:
            fused_moe._k3_mega_moe_act_dtype = act_dtype
    if len(seen_acts) != 1:
        raise ValueError(
            "mega_moe fused mode requires one uniform expert quant action "
            f"across all local experts; found mixed: {sorted(str(a) for a in seen_acts)}"
        )
    return (w1, w1_scale, w2, w2_scale)


def fused_moe_forward_fused(
    fused_moe,
    expert_hidden: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Fused (mega_moe) replacement for the expert dispatch/combine core.

    Invokes the single ``mega_moe`` op with the per-local-expert weight
    entries. ``ModelRunner`` pre-builds those entries at build time via
    :func:`pin_k3_fused_moe_mode`, so the forward (and any compiled
    replay of it) contains no placeholder allocations; direct callers
    that skipped the pin fall back to a lazy one-time collection.
    """
    experts_wrapper = getattr(fused_moe, "experts", None)
    experts = experts_wrapper.experts if getattr(experts_wrapper, "_is_module_list", False) else None
    if experts is None:
        raise RuntimeError("mega_moe fused mode requires module-list experts")

    weights = getattr(fused_moe, "_k3_mega_moe_weights", None)
    if weights is None:
        weights = fused_moe._k3_mega_moe_weights = _collect_mega_moe_weights(fused_moe, experts)
    w1, w1_scale, w2, w2_scale = weights

    ep_group = getattr(fused_moe, "ep_group", None)
    rank = getattr(ep_group, "rank", 0)
    rank_group = list(getattr(ep_group, "rank_group", None) or [rank])
    act_dtype = getattr(fused_moe, "_k3_mega_moe_act_dtype", None)
    if act_dtype in (DTYPE_FP4, torch.float8_e4m3fn) and expert_hidden.dtype == torch.bfloat16:
        from ...layers.moe_layer import assign_experts, moe_routing_splits
        from ...model_config import MoEConfig

        ep_size = len(rank_group)
        rank_index = rank_group.index(rank)
        num_experts = getattr(fused_moe, "num_global_experts", len(w1) * ep_size)
        send, expert_splits = moe_routing_splits(
            num_routed_pairs=topk_indices.numel(),
            top_k=topk_indices.shape[-1],
            num_global_experts=num_experts,
            world_size=ep_size,
            expected_max_z=getattr(fused_moe, "_expected_max_z", None),
            capacity_weight=getattr(
                getattr(fused_moe, "moe_config", None), "_expert_capacity_weight", MoEConfig._expert_capacity_weight
            ),
        )
        start, count = assign_experts(num_experts, ep_size, rank_index)
        recv = [send[rank_index]] * ep_size
        rows = [load * ep_size for load in expert_splits[start : start + count]]
        gemm1 = ("mxfp4" if act_dtype == DTYPE_FP4 else "mxfp8_e4m3", "mxfp4", "mx_e8m0", "mx_e8m0")
        gemm2 = ("mxfp8_e4m3", "mxfp4", "mx_e8m0", "mx_e8m0")
        return torch.ops.tensor_cast.mega_moe.general(
            expert_hidden,
            topk_indices,
            topk_weights,
            w1,
            w1_scale,
            w2,
            w2_scale,
            rank,
            rank_group,
            send,
            recv,
            rows,
            expert_hidden.shape[-1],
            w1[0].shape[0] // 2,
            "ascend",
            gemm1,
            gemm2,
            "internal",
            expert_tp=getattr(fused_moe, "_global_tp_size", 1),
        )
    if act_dtype in (DTYPE_FP4, torch.float8_e4m3fn):
        w1 = [weight.transpose(-1, -2) for weight in w1]
    return torch.ops.tensor_cast.mega_moe(
        expert_hidden,
        topk_indices,
        topk_weights,
        w1,
        w1_scale,
        w2,
        w2_scale,
        rank,
        rank_group,
        expert_hidden.dtype,
        act_dtype,
    )
