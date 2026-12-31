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

"""Analytic GLM5Next costs built on shared gated-delta KDA formulas.

These semantic blocks have no measured NPU mapping yet. Composite launch and
scratch estimates are explicit so a whole attention block is not charged as a
single kernel with only hidden-state IO.
"""

import math

import torch

from .. import (
    _accumulate_compute_ops,
    _elementwise_sigmoid_ops,
    _elementwise_silu_ops,
    _elementwise_softplus_ops,
    _estimate_default,
    _get_device_ops_for_dtype,
)
from ..base import PerformanceModel
from ..bound_analyzer import StatsKey
from ..chunk_kda import KDAStage, chunk_kda_stages
from ..linear_attention import (
    CHUNK_EXTRA_STATIC_KERNELS,
    chunk_gated_delta_rule_scratch_bytes,
    gated_delta_rule_ops,
)
from ..op_estimator_registry import register_op_estimator
from ..op_invoke_info import OpInvokeInfo


def _requests(query_lens, seq_lens, num_tokens):
    queries = query_lens.tolist()
    lengths = seq_lens.tolist()
    if len(queries) != len(lengths) or sum(queries) != num_tokens:
        raise ValueError("GLM5Next request lengths must match the projected token count")
    if any(q < 0 or s < q for q, s in zip(queries, lengths)):
        raise ValueError("GLM5Next requires 0 <= query length <= sequence length")
    return list(zip(queries, lengths))


def _kda_requests(qlens, slens, phases, state, num_tokens):
    """Validate KDA request/phase metadata and the allocated state pool rows."""
    requests = _requests(qlens, slens, num_tokens)
    if len(phases) != len(requests) or state.shape[0] < len(requests):
        raise ValueError("KDA phases must match requests and the state pool must cover every request")
    return requests


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.glm5_next_router_linear.default)
def router_linear_properties(info):
    x, weight = info.args
    props = info.get_memory_access_properties()
    _accumulate_compute_ops(props, torch.bfloat16, mma_ops=2 * x.shape[0] * x.shape[1] * weight.shape[0])
    return props


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.glm5_next_moe_gating_topk.default)
def router_gating_properties(info):
    logits, _bias, top_k, num_groups, _topk_groups, normalize, _scale = info.args
    tokens, experts = logits.shape
    props = info.get_memory_access_properties()
    # Sigmoid, bias and masks plus grouped and expert selection; comparisons
    # use a linear approximation and should be calibrated against profiling.
    ops = _elementwise_sigmoid_ops(logits.numel()) + 3 * logits.numel()
    ops += tokens * (num_groups * 3 + experts + top_k * (3 if normalize else 1))
    _accumulate_compute_ops(props, torch.float32, gp_ops=ops)
    return props


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.glm5_next_kda_conv.default)
def kda_conv_properties(info):
    """Model the depthwise causal convolution of the concatenated Q|K|V streams."""
    q, _k, _v, conv_weight, _qlens, _slens = info.args
    heads, dim = q.shape[-2:]
    tokens = q.numel() // (heads * dim)
    props = info.get_memory_access_properties()
    # Three streams, H*D channels per stream, and T output positions per channel.
    conv_elements = tokens * 3 * heads * dim
    # Reuse the common SiLU budget used by other analytic operators. GLM5Next
    # configures hidden_act="silu" for this causal depthwise convolution.
    conv_gp = conv_elements * 2 * conv_weight.shape[-1] + _elementwise_silu_ops(conv_elements)
    _accumulate_compute_ops(props, q.dtype, gp_ops=conv_gp)
    return props


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.glm5_next_kda.default)
def kda_properties(info):
    q, _k, _v, forget, beta, _conv_out, a_log, _dt, state, qlens, slens, phases, lower = info.args[:13]
    num_spec = max(int(info.args[13]), 0) if len(info.args) > 13 else 0
    heads, dim = q.shape[-2:]
    tokens = q.numel() // (heads * dim)
    # The cache tensor is the paged state pool: it holds at least one row per
    # request, so an allocated pool may be larger than the active batch.
    requests = _kda_requests(qlens, slens, phases, state, tokens)
    if not any(phases):
        stages, launches = _prefill_kda_stages(info)
        props = OpInvokeInfo.PerformanceProperties()
        props.extra_static_cost_count = launches - 1
        for stage in stages.values():
            props.memory_read_bytes += stage.read_bytes
            props.memory_write_bytes += stage.write_bytes
            _accumulate_compute_ops(props, q.dtype, mma_ops=stage.mma_ops)
            _accumulate_compute_ops(props, torch.float32, mma_ops=stage.fp32_mma_ops, gp_ops=stage.fp32_gp_ops)
        return props
    # q/k/v (0/1/2) are consumed by the separate conv kernel, and state (8) is
    # a preallocated mutation buffer while qlens/slens (9/10) are host metadata.
    # Gated RMSNorm consumes the KDA output in its own op after this one.
    props = info.get_memory_access_properties(exclude_input_ids={0, 1, 2, 8, 9, 10})
    # The base op plus speculative output writeback are two logical boundaries.
    props.extra_static_cost_count = 1

    # Forget gate always adds dt_bias per channel.  exp(A_log) is once per head,
    # not once per token/channel.  Reuse the shared sigmoid/softplus budgets;
    # compare/select are the two remaining operations in torch.where.
    if lower is not None:
        forget_gate_gp_per_element = 1 + 1 + _elementwise_sigmoid_ops(1) + 1
    else:
        forget_gate_gp_per_element = 1 + 2 + _elementwise_softplus_ops(1) + 1 + 1
    gate_ops = forget.numel() * forget_gate_gp_per_element + a_log.numel()
    # beta is sigmoid(b_proj), using the same sigmoid accounting as other ops.
    beta_ops = _elementwise_sigmoid_ops(beta.numel())
    _accumulate_compute_ops(props, torch.float32, gp_ops=gate_ops + beta_ops)

    recurrent_matrix_bytes = heads * dim * dim * torch.empty((), dtype=torch.float32).element_size()
    capacity_slots = num_spec + 1
    conv_bytes = state.shape[1] - capacity_slots * recurrent_matrix_bytes
    if conv_bytes < 0:
        raise ValueError(
            "KDA state row is smaller than the recurrent slot capacity: "
            f"row={state.shape[1]} bytes, capacity={capacity_slots} x {recurrent_matrix_bytes} bytes"
        )
    chunk_rule_mma = 0
    hidden_rule_gp = 0
    fp32_rule_gp = 0
    for (query_len, seq_len), decode in zip(requests, phases):
        if query_len == 0:
            continue
        # vLLM-Ascend dispatches every decode group, including an MTP verify
        # window with multiple tokens, to recurrent_kda. Only prefill uses
        # chunk_kda; query length alone cannot select the kernel.
        use_recurrent = bool(decode)
        # The allocated state row holds num_spec + 1 recurrent slots, but a
        # single step touches only the verify columns it writes; prefill updates
        # one recurrent slot. recurrent_kda loads one initial matrix slot before
        # the token loop (CopyStateIn) and writes one snapshot per verify token
        # (CopyStateOut); conv history is read/written once per request.
        state_slots = min(query_len, capacity_slots) if use_recurrent else 1
        props.memory_write_bytes += state_slots * recurrent_matrix_bytes + conv_bytes
        if seq_len > query_len:
            props.memory_read_bytes += recurrent_matrix_bytes + conv_bytes
        contraction_ops, hidden_gp_ops, fp32_gp_ops = gated_delta_rule_ops(
            1,
            query_len,
            heads,
            dim,
            dim,
            use_recurrent=use_recurrent,
        )
        hidden_rule_gp += hidden_gp_ops
        if use_recurrent:
            # AscendC recurrent_kda is AIV-only: its matrix-vector and outer
            # product arithmetic is FP32 vector work, not Cube MMA, and both
            # forget and beta are prepared inline inside the kernel, so there is
            # no separate FP32 materialization before launch. Each verify token
            # writes its own recurrent slot, already charged in the write bytes
            # above; only one initial slot is read.
            fp32_rule_gp += contraction_ops + fp32_gp_ops
        else:
            # AscendC chunk_kda uses activation-dtype Cube operands with FP32
            # accumulation, followed by FP32 vector preparation and updates.
            chunk_rule_mma += contraction_ops
            fp32_rule_gp += fp32_gp_ops
            # Chunk prefill runs Cube operands, so raw beta is cast and
            # sigmoid'd by the wrapper before launch (write + later read);
            # forget is prepared inside the kernel and has no separate
            # materialization.
            props.memory_readwrite_bytes += 2 * query_len * heads * 4
            # The prefill wrapper gathers selected state rows and scatters the
            # updated rows back through the paged state pool.
            props.memory_readwrite_bytes += 4 * recurrent_matrix_bytes
            # Keep GLM's packed state accounting above, but share the chunk
            # workspace and launch-boundary model with other KDA families.
            props.memory_readwrite_bytes += chunk_gated_delta_rule_scratch_bytes(
                1,
                query_len,
                heads,
                dim,
                dim,
                64,
                q.dtype,
            )
            props.extra_static_cost_count = max(props.extra_static_cost_count, 2 + CHUNK_EXTRA_STATIC_KERNELS)
    _accumulate_compute_ops(props, q.dtype, mma_ops=chunk_rule_mma, gp_ops=hidden_rule_gp)
    _accumulate_compute_ops(props, torch.float32, gp_ops=fp32_rule_gp)
    return props


def _prefill_kda_stages(info):
    """Return the chunk-KDA work stages plus wrapper launch count."""
    q, k, v, forget, beta, conv_out, a_log, dt, state, qlens, slens, phases, lower = info.args[:13]
    num_spec = max(int(info.args[13]), 0) if len(info.args) > 13 else 0
    heads, dim = q.shape[-2:]
    tokens = q.numel() // (heads * dim)
    requests = _kda_requests(qlens, slens, phases, state, tokens)
    lengths = [query_len for query_len, _ in requests]
    stages = chunk_kda_stages(lengths, heads, dim, dim, q.dtype, safe_gate=lower is not None)
    wrapper = KDAStage()
    wrapper.fp32_gp_ops = _elementwise_sigmoid_ops(beta.numel())
    gate_ops = (3 + _elementwise_sigmoid_ops(1)) if lower is not None else (5 + _elementwise_softplus_ops(1))
    wrapper.fp32_gp_ops += forget.numel() * gate_ops + a_log.numel()
    wrapper.read_bytes += forget.numel() * forget.element_size() + beta.numel() * beta.element_size()
    wrapper.read_bytes += a_log.numel() * a_log.element_size() + dt.numel() * dt.element_size()
    # The sigmoid output is always FP32; only a non-FP32 beta needs the
    # raw_beta.float() cast buffer and its extra Vector launch.
    beta_fp32_bytes = beta.numel() * 4
    wrapper.write_bytes += beta_fp32_bytes
    launches = 2 + 5
    if beta.dtype != torch.float32:
        wrapper.read_bytes += beta_fp32_bytes
        wrapper.write_bytes += beta_fp32_bytes
        launches += 1
    for tensor in (conv_out, forget, beta):
        if not tensor.is_contiguous():
            size = tensor.numel() * tensor.element_size()
            wrapper.read_bytes += size
            wrapper.write_bytes += size
            launches += 1
    active = sum(length > 0 for length in lengths)
    matrix_per_request = heads * dim * dim * torch.empty((), dtype=torch.float32).element_size()
    existing_states = sum(seq_len > query_len and query_len > 0 for query_len, seq_len in requests)
    wrapper.read_bytes += (existing_states + active) * matrix_per_request
    wrapper.write_bytes += 2 * active * matrix_per_request
    capacity_slots = num_spec + 1
    conv_bytes = state.shape[1] - capacity_slots * matrix_per_request
    if conv_bytes < 0:
        raise ValueError(
            "KDA state row is smaller than the recurrent slot capacity: "
            f"row={state.shape[1]} bytes, capacity={capacity_slots} x {matrix_per_request} bytes"
        )
    wrapper.write_bytes += active * conv_bytes
    wrapper.read_bytes += existing_states * conv_bytes
    prepare = stages["prepare"]
    prepare.add_work(wrapper)
    prepare.components = {"wrapper": wrapper, **prepare.components}
    return stages, launches


_KDA_STAGE_NAMES = {
    torch.ops.tensor_cast.glm5_next_chunk_kda_fwd_prepare.default: "prepare",
    torch.ops.tensor_cast.glm5_next_chunk_kda_recurrence.default: "recurrence",
}


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.glm5_next_chunk_kda_fwd_prepare.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.glm5_next_chunk_kda_recurrence.default)
def chunk_kda_stage_properties(info):
    stages, launches = _prefill_kda_stages(info)
    name = _KDA_STAGE_NAMES[info.func]
    selected = (stages["fwd_h"], stages["finalize"]) if name == "recurrence" else (stages[name],)
    props = OpInvokeInfo.PerformanceProperties()
    props.memory_read_bytes = sum(stage.read_bytes for stage in selected)
    props.memory_write_bytes = sum(stage.write_bytes for stage in selected)
    props.extra_static_cost_count = max(0, launches - 2) if name == "prepare" else 0
    _accumulate_compute_ops(props, info.args[0].dtype, mma_ops=sum(stage.mma_ops for stage in selected))
    _accumulate_compute_ops(
        props,
        torch.float32,
        mma_ops=sum(stage.fp32_mma_ops for stage in selected),
        gp_ops=sum(stage.fp32_gp_ops for stage in selected),
    )
    return props


@register_op_estimator(torch.ops.tensor_cast.glm5_next_chunk_kda_fwd_prepare.default, None)
@register_op_estimator(torch.ops.tensor_cast.glm5_next_chunk_kda_recurrence.default, None)
@register_op_estimator(torch.ops.tensor_cast.glm5_next_kda.default, None)
def _estimate_glm5_next_kda(info, device_profile):
    """Estimate chunk-KDA prefill at full-device rates; apply HBM bandwidth lower bounds."""
    if any(info.args[11]):
        return _estimate_default(info, device_profile)
    stages, launches = _prefill_kda_stages(info)
    selected_stage = _KDA_STAGE_NAMES.get(info.func)
    if selected_stage == "recurrence":
        stages = {name: stages[name] for name in ("fwd_h", "finalize")}
    elif selected_stage is not None:
        stages = {selected_stage: stages[selected_stage]}
    dtype = info.args[0].dtype
    mma_peak = _get_device_ops_for_dtype(device_profile.mma_ops, dtype)
    fp32_mma_peak = _get_device_ops_for_dtype(device_profile.mma_ops, torch.float32)
    gp_peak = _get_device_ops_for_dtype(device_profile.gp_ops, torch.float32)
    if any(not peak for peak in (mma_peak, fp32_mma_peak, gp_peak)):
        return _estimate_default(info, device_profile)
    efficiency = device_profile.compute_efficiency
    mma_rate = mma_peak * efficiency
    fp32_mma_rate = fp32_mma_peak * efficiency
    gp_rate = gp_peak * efficiency
    bandwidth = device_profile.memory_bandwidth_bytes_ps * device_profile.memory_efficiency
    details = {}
    for name, stage in stages.items():
        components = stage.components or {name: stage}
        component_details = {}
        for component_name, component in components.items():
            cube_time = component.mma_ops / mma_rate + component.fp32_mma_ops / fp32_mma_rate
            vector_time = component.fp32_gp_ops / gp_rate
            memory_time = component.traffic_bytes / bandwidth
            component_details[component_name] = dict(
                cube_time_s=cube_time,
                vector_time_s=vector_time,
                memory_time_s=memory_time,
                execution_time_s=max(cube_time, vector_time, memory_time),
                read_bytes=component.read_bytes,
                write_bytes=component.write_bytes,
            )
        memory_time = stage.traffic_bytes / bandwidth
        if name == "prepare" and "wrapper" in component_details:
            wrapper = component_details["wrapper"]
            kernel_components = [
                item for component_name, item in component_details.items() if component_name != "wrapper"
            ]
            kernel_cube_time = sum(item["cube_time_s"] for item in kernel_components)
            kernel_vector_time = sum(item["vector_time_s"] for item in kernel_components)
            kernel_memory_time = sum(item["memory_time_s"] for item in kernel_components)
            kernel_compute_time = max(kernel_cube_time, kernel_vector_time)
            kernel_memory_bound = kernel_memory_time > kernel_compute_time
            wrapper_memory_bound = wrapper["memory_time_s"] > wrapper["vector_time_s"]
            cube_time = kernel_cube_time
            vector_time = kernel_vector_time + wrapper["vector_time_s"]
            compute_time = (0.0 if wrapper_memory_bound else wrapper["vector_time_s"]) + (
                0.0 if kernel_memory_bound else kernel_compute_time
            )
            memory_attributed = (wrapper["memory_time_s"] if wrapper_memory_bound else 0.0) + (
                kernel_memory_time if kernel_memory_bound else 0.0
            )
            execution_time = compute_time + memory_attributed
            mma_time = 0.0 if kernel_memory_bound else kernel_cube_time
            gp_time = (0.0 if wrapper_memory_bound else wrapper["vector_time_s"]) + (
                0.0 if kernel_memory_bound else kernel_vector_time
            )
            wrapper_bound = "memory" if wrapper_memory_bound else "vector"
        else:
            cube_time = sum(item["cube_time_s"] for item in component_details.values())
            vector_time = sum(item["vector_time_s"] for item in component_details.values())
            compute_time = max(cube_time, vector_time)
            memory_bound = memory_time > compute_time
            memory_attributed = memory_time if memory_bound else 0.0
            compute_time = 0.0 if memory_bound else compute_time
            execution_time = compute_time + memory_attributed
            mma_time = 0.0 if memory_bound else cube_time
            gp_time = 0.0 if memory_bound else vector_time
            wrapper_bound = None
        stage_detail = dict(
            cube_time_s=cube_time,
            vector_time_s=vector_time,
            memory_time_s=memory_time,
            compute_time_s=compute_time,
            memory_attributed_time_s=memory_attributed,
            mma_time_s=mma_time,
            gp_time_s=gp_time,
            execution_time_s=execution_time,
            components=component_details,
        )
        if wrapper_bound is not None:
            stage_detail["wrapper_bound"] = wrapper_bound
        details[name] = stage_detail
    compute = sum(stage["compute_time_s"] for stage in details.values())
    memory_access = sum(stage["memory_attributed_time_s"] for stage in details.values())
    total_cube_time = sum(stage["mma_time_s"] for stage in details.values())
    total_vector_time = sum(stage["gp_time_s"] for stage in details.values())
    memory = sum(stage["memory_time_s"] for stage in details.values())
    cube_launches = 2 if selected_stage is None else 1
    vector_launches = max(0, launches - 2) if selected_stage in (None, "prepare") else 0
    static = (
        cube_launches * device_profile.static_cost.mma_op_cost_s
        + vector_launches * device_profile.static_cost.gp_op_cost_s
    )
    statistics = {
        StatsKey.COMPUTE: compute,
        StatsKey.MMA_OPS: total_cube_time,
        StatsKey.GP_OPS: total_vector_time,
        StatsKey.MEMORY_ACCESS: memory_access,
        "memory_bandwidth_diagnostic_time_s": memory,
        "static_cost_time_s": static,
        "is_compute_bound": compute > memory_access,
        "kda_compute_bound": "cube" if total_cube_time >= total_vector_time else "vector",
        "kda_stages": details,
        "kda_cube_launches": cube_launches,
        "kda_vector_wrapper_launches": vector_launches,
    }
    if "prepare" in details:
        statistics["kda_wrapper_bound"] = details["prepare"]["wrapper_bound"]
    return PerformanceModel.Result(
        execution_time_s=sum(stage["execution_time_s"] for stage in details.values()) + static,
        statistics=statistics,
    )


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.glm5_next_kpool_indexer.default)
def kpool_properties(info):
    q, _k, _gates, weights, _ape, cache, qlens, slens, pool, topk, tail = info.args
    heads, dim = q.shape[-2:]
    tokens = q.numel() // (heads * dim)
    # cache (5) is a preallocated mutation buffer; qlens/slens (6/7) are host
    # metadata.  Cache traffic is accounted below from active token/sequence
    # lengths, rather than charging every allocated cache slot.
    props = info.get_memory_access_properties(exclude_input_ids={5, 6, 7})
    # Pooling, query-to-pool scoring, and selection/expansion are three logical
    # stages, so add two static costs to the base semantic op.
    props.extra_static_cost_count = 2
    # Reference packed cache layout is [key:D, compression logits:D, valid:1].
    # Each current token appends one such 2D+1-wide entry.
    props.memory_write_bytes += tokens * (2 * dim + 1) * cache.element_size()
    for query_len, seq_len in _requests(qlens, slens, tokens):
        if query_len == 0:
            continue
        pools = math.ceil(seq_len / pool)
        candidates = query_len * pools
        # Each active request scans its packed key/logit/valid cache once; the
        # resulting pooled candidates are then shared by that request's queries.
        props.memory_read_bytes += seq_len * (2 * dim + 1) * cache.element_size()
        # q@[pooled_key]^T computes one D-wide dot product per [query, pool,
        # head].  An FMA counts as two FLOP-equivalent MMA operations.
        _accumulate_compute_ops(props, torch.float32, mma_ops=2 * candidates * heads * dim)
        # Pool construction combines gate+APE, softmax, and a weighted key
        # reduction.  Eight is the fused FP32 vector-work budget per cached
        # key channel; the gate projection itself remains a separate Linear op.
        pool_build_gp = seq_len * dim * 8
        # Per [query, pool, head], score scaling/ReLU and the small head-weight
        # reduction are modeled as five FP32 GP operations.
        score_postprocess_gp = candidates * heads * 5
        # topk selects pools, not raw tokens: its fan-in is topk/pool.  Clamp
        # the logarithm to at least one comparison stage for small selections.
        selection_stages = max(1, math.ceil(math.log2(max(2, topk // pool))))
        topk_select_gp = candidates * selection_stages
        # Expanding selected pools produces topk raw indices; when tail is
        # enabled, at most pool-1 additional raw indices are appended.  The
        # factor two covers index expansion and validity/mask handling.
        output_width = topk + (pool - 1 if tail else 0)
        index_expand_gp = query_len * output_width * 2
        gp = pool_build_gp + score_postprocess_gp + topk_select_gp + index_expand_gp
        _accumulate_compute_ops(props, torch.float32, gp_ops=gp)
        # FP32 workspace contains pooled D-vectors and one score per candidate.
        # Factor 4 is bytes/FP32; factor 2 is materialization then consumption.
        props.memory_readwrite_bytes += 2 * 4 * (pools * dim + candidates)
    # weights_proj is a separate Linear.  This is only its output activation's
    # per-element scale/use in the indexer, kept in the activation dtype.
    _accumulate_compute_ops(props, weights.dtype, gp_ops=weights.numel())
    return props
