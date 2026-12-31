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

"""Shared analytic cost formulas for linear attention.

The semantic operators stay close to their model wrappers, while this module
owns the algorithmic KDA costs shared by Qwen, Kimi, Bailing, and GLM.  Model
specific estimators supply their gate semantics and persistent-state layout.
"""

from math import prod

import torch

from .cost_utils import (
    accumulate_compute_ops,
    byte_count,
    elementwise_sigmoid_ops,
    elementwise_silu_ops,
    elementwise_softplus_ops,
    l2norm_ops,
    rmsnorm_ops,
)
from .op_invoke_info import OpInvokeInfo, get_named_args


_SCRATCH_ROUND_TRIP_TRAFFIC_FACTOR = 2
_CHUNK_ACTIVATION_TOKEN_SCRATCH_ROUND_TRIPS = 2
_CHUNK_FP32_VECTOR_SCRATCH_ROUND_TRIPS = 2
_CHUNK_FP32_MATRIX_SCRATCH_BUFFERS = 4
_CHUNK_FP32_SCALAR_VECTOR_WIDTH = 3
CHUNK_EXTRA_STATIC_KERNELS = 8


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.linear_attn_state_gather.default)
def _state_gather_properties(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    named = get_named_args(op_invoke_info)
    state = named["state"]
    output = op_invoke_info.out
    assert isinstance(state, torch.Tensor)
    assert isinstance(output, torch.Tensor)

    # Read only selected rows, not the complete persistent state cache.  Index
    # and flag metadata are accounted by the default input walk.
    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={0})
    initial = named.get("num_initial_states", -1)
    rows = output.shape[0] if initial == -1 else initial
    properties.memory_read_bytes += byte_count(rows * prod(state.shape[1:]), state.dtype)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.bailing_kda_gate.default)
def _bailing_gate_properties(info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    named = get_named_args(info)
    g, a_log = named["g"], named["a_log"]
    bound = named.get("lower_bound")
    properties = info.get_memory_access_properties()
    gate_ops = elementwise_softplus_ops(g.numel()) if bound is None else elementwise_sigmoid_ops(g.numel())
    # Bias, rate scaling, then bounded scaling (or rate negation in the unbounded path).
    gp_ops = a_log.numel() + g.numel() + gate_ops + g.numel()
    gp_ops += a_log.numel() if bound is None else g.numel()
    accumulate_compute_ops(properties, torch.float32, gp_ops=gp_ops)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.linear_attn_causal_conv_state_io.packed)
def _packed_conv_state_io_properties(info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    named = get_named_args(info)
    output, indices = named["output"], named["state_indices"]
    # The root is the mutation owner, not a whole-pool read/write. The output
    # anchors this marker after its convolution without copying the activation.
    properties = info.get_memory_access_properties(exclude_input_ids={0, 1})
    row_bytes = byte_count(output.shape[1] * named["conv_history"], output.dtype)
    properties.memory_read_bytes += named["num_initial_states"] * row_bytes
    properties.memory_write_bytes += indices.numel() * row_bytes
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.linear_attn_state_scatter.default)
def _state_scatter_properties(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    state = op_invoke_info.args[0]
    final_state = op_invoke_info.args[1]
    assert isinstance(state, torch.Tensor)
    assert isinstance(final_state, torch.Tensor)

    # The source and indices are normal reads; charge only the selected cache
    # rows as writes instead of the full persistent cache allocation.
    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={0})
    properties.memory_write_bytes += byte_count(final_state.numel(), state.dtype)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.linear_attn_recurrent_state_io.default)
def _recurrent_state_io_properties(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    named = get_named_args(op_invoke_info)
    state = named["state"]
    state_indices = named["state_indices"]
    assert isinstance(state, torch.Tensor)
    assert isinstance(state_indices, torch.Tensor)

    # Recurrent KDA accesses selected cache rows in place.  The dependency
    # output is only a graph anchor, not a materialized copy, and this semantic
    # marker does not represent an additional kernel launch.
    properties = op_invoke_info.get_memory_access_properties(
        exclude_input_ids={0, 1},
        exclude_output_ids={0},
    )
    selected_state_bytes = byte_count(state_indices.numel() * prod(state.shape[1:]), state.dtype)
    initial = named.get("num_initial_states", -1)
    rows = state_indices.numel() if initial == -1 else initial
    properties.memory_read_bytes += byte_count(rows * prod(state.shape[1:]), state.dtype)
    properties.memory_write_bytes += selected_state_bytes
    properties.extra_static_cost_count = -1
    return properties


def chunk_gated_delta_rule_ops(
    batch_size: int,
    seq_len: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int = 64,
    qk_norm_heads: int | None = None,
) -> tuple[int, int, int]:
    """Return MMA, activation-dtype GP, and FP32 GP costs for chunk KDA."""
    padded_seq_len = ((seq_len + chunk_size - 1) // chunk_size) * chunk_size
    num_chunks = padded_seq_len // chunk_size
    batch_heads = batch_size * num_v_heads
    norm_heads = num_v_heads if qk_norm_heads is None else qk_norm_heads
    total_positions = batch_heads * padded_seq_len
    total_chunk_pairs = batch_heads * num_chunks * chunk_size * chunk_size

    intra_chunk_mma_ops = total_chunk_pairs * (head_k_dim * 4 + head_v_dim * 2)
    inter_chunk_mma_ops = (
        total_chunk_pairs * (head_k_dim + head_v_dim) * 2 + total_positions * head_k_dim * head_v_dim * 6
    )
    qk_l2norm_gp_ops = l2norm_ops(batch_size * seq_len * norm_heads, head_k_dim) * 2
    prefix_correction_gp_ops = batch_heads * num_chunks * (chunk_size - 1) * chunk_size * (2 * chunk_size - 1) // 3

    # After the explicit FP32 cast, KDA recurrence, exponentials, cumsums,
    # masking, and gated updates execute in FP32.
    chunk_rule_fp32_gp_ops = (
        total_positions * head_k_dim
        + total_positions * (head_k_dim + head_v_dim)
        + total_positions * 3
        + total_chunk_pairs * 6
        + prefix_correction_gp_ops
        + total_positions * head_k_dim
        + total_positions * head_v_dim * 2
        + batch_heads * num_chunks * (2 * head_k_dim * head_v_dim + 1)
    )
    return intra_chunk_mma_ops + inter_chunk_mma_ops, qk_l2norm_gp_ops, chunk_rule_fp32_gp_ops


def recurrent_gated_delta_rule_ops(
    batch_size: int,
    seq_len: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    qk_norm_heads: int | None = None,
) -> tuple[int, int, int]:
    """Return MMA, activation-dtype GP, and FP32 GP costs for recurrent KDA."""
    num_tokens = batch_size * seq_len
    total_positions = num_tokens * num_v_heads
    recurrent_mma_ops = num_tokens * num_v_heads * head_k_dim * head_v_dim * 4
    norm_heads = num_v_heads if qk_norm_heads is None else qk_norm_heads
    qk_l2norm_gp_ops = l2norm_ops(num_tokens * norm_heads, head_k_dim) * 2
    recurrent_fp32_gp_ops = (
        total_positions * head_k_dim
        + total_positions * (head_v_dim * 2 + 2)
        + total_positions * head_k_dim * head_v_dim * 2
    )
    return recurrent_mma_ops, qk_l2norm_gp_ops, recurrent_fp32_gp_ops


def gated_delta_rule_ops(
    batch_size: int,
    seq_len: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    use_recurrent: bool,
    chunk_size: int = 64,
) -> tuple[int, int, int]:
    """Select the KDA algorithm while preserving its compute-dtype buckets."""
    if use_recurrent:
        return recurrent_gated_delta_rule_ops(batch_size, seq_len, num_v_heads, head_k_dim, head_v_dim)
    return chunk_gated_delta_rule_ops(batch_size, seq_len, num_v_heads, head_k_dim, head_v_dim, chunk_size)


def chunk_gated_delta_rule_scratch_bytes(
    batch_size: int,
    seq_len: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int,
    activation_dtype: torch.dtype,
) -> int:
    """Return HBM round-trip traffic for the shared chunk-KDA workspace."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    padded_seq_len = ((seq_len + chunk_size - 1) // chunk_size) * chunk_size
    num_chunks = padded_seq_len // chunk_size
    batch_heads = batch_size * num_v_heads
    padded_positions = batch_heads * padded_seq_len
    activation_token_scratch = byte_count(padded_positions * (head_k_dim + head_v_dim), activation_dtype)
    fp32_vector_scratch = byte_count(
        padded_positions * (2 * head_k_dim + head_v_dim + _CHUNK_FP32_SCALAR_VECTOR_WIDTH), torch.float32
    )
    fp32_matrix_scratch = byte_count(
        batch_heads * num_chunks * chunk_size * chunk_size * _CHUNK_FP32_MATRIX_SCRATCH_BUFFERS, torch.float32
    )
    return (
        _CHUNK_ACTIVATION_TOKEN_SCRATCH_ROUND_TRIPS * activation_token_scratch
        + _CHUNK_FP32_VECTOR_SCRATCH_ROUND_TRIPS * fp32_vector_scratch
        + _SCRATCH_ROUND_TRIP_TRAFFIC_FACTOR * fp32_matrix_scratch
    )


def _state_bytes(
    batch_size: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    state_dtype: torch.dtype = torch.float32,
) -> int:
    return byte_count(batch_size * num_v_heads * head_k_dim * head_v_dim, state_dtype)


def _add_chunk_scratch_memory(
    properties: OpInvokeInfo.PerformanceProperties,
    batch_size: int,
    seq_len: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int,
    activation_dtype: torch.dtype,
) -> None:
    properties.memory_readwrite_bytes += chunk_gated_delta_rule_scratch_bytes(
        batch_size,
        seq_len,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        chunk_size,
        activation_dtype,
    )
    properties.extra_static_cost_count += CHUNK_EXTRA_STATIC_KERNELS


def _add_state_memory(
    properties: OpInvokeInfo.PerformanceProperties,
    batch_size: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    state_read_passes: int,
    state_write_passes: int,
) -> None:
    if state_read_passes < 0 or state_write_passes < 0:
        raise ValueError(
            "Linear attention state pass counts must be non-negative, "
            f"got read={state_read_passes}, write={state_write_passes}."
        )
    state_bytes = _state_bytes(batch_size, num_v_heads, head_k_dim, head_v_dim)
    properties.memory_read_bytes += state_read_passes * state_bytes
    properties.memory_write_bytes += state_write_passes * state_bytes


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.lightning_attention.default)
def _lightning_attention_properties(info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    """Estimate Ling's simple GLA with fixed per-head decay and no delta correction."""
    args = get_named_args(info)
    q = args["q"]
    heads, dim = q.shape[-2:]
    properties = info.get_memory_access_properties(exclude_input_ids={"state"})
    chunk_size = 64
    for n, seq_len in zip(args["query_lens"], args["seq_lens"]):
        _add_state_memory(properties, 1, heads, dim, dim, int(seq_len > n), 1)
        # S = decay * S + K^T V, O = scaled_Q S. Each product costs 2 D^2 per token.
        mma = 4 * n * dim * dim
        if n <= chunk_size:
            gp = n * (dim * dim + dim)  # decay state and scale query
        else:
            # Dense intra-chunk QK^T and scores @ V. Count the actual tail and
            # restart chunks at each request boundary, even in a packed batch.
            full, tail = divmod(n, chunk_size)
            pairs = full * chunk_size**2 + tail**2
            mma += 4 * pairs * dim
            # Weight scores, scale Q/K, sum outputs, decay and add chunk states.
            gp = pairs + 3 * n * dim + 2 * (full + int(tail > 0)) * dim * dim
        accumulate_compute_ops(properties, q.dtype, mma_ops=heads * mma)
        accumulate_compute_ops(properties, torch.float32, gp_ops=heads * gp)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.linear_attn_apply_padding_mask.default)
def _padding_mask_properties(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    return op_invoke_info.get_memory_access_properties()


def _causal_conv_properties(op_invoke_info: OpInvokeInfo, include_state: bool) -> OpInvokeInfo.PerformanceProperties:
    named = get_named_args(op_invoke_info)
    mixed_qkv = named["mixed_qkv"]
    conv_kernel_size = named["conv_kernel_size"]
    batch_size = mixed_qkv.size(0)
    conv_dim = mixed_qkv.size(1)
    seq_len = mixed_qkv.size(2)
    properties = op_invoke_info.get_memory_access_properties()

    conv_gp_ops = batch_size * seq_len * conv_dim * conv_kernel_size * 2 + elementwise_silu_ops(
        batch_size * seq_len * conv_dim
    )
    accumulate_compute_ops(properties, mixed_qkv.dtype, gp_ops=conv_gp_ops)
    properties.memory_read_bytes += byte_count(conv_dim * conv_kernel_size, mixed_qkv.dtype)
    if include_state:
        query_lens = op_invoke_info.args[2] if len(op_invoke_info.args) > 2 else op_invoke_info.kwargs.get("query_lens")
        requests = len(query_lens) if query_lens is not None else batch_size
        history = max(0, conv_kernel_size - 1)
        if query_lens is None:
            # Preserve the existing generic decode contract.
            properties.memory_readwrite_bytes += byte_count(requests * conv_dim * conv_kernel_size, mixed_qkv.dtype)
        else:
            properties.memory_read_bytes += byte_count(requests * conv_dim * history, mixed_qkv.dtype)
            # Retain history and every speculative token for acceptance rollback.
            save_intermediate = get_named_args(op_invoke_info).get("save_intermediate_states", False)
            written = sum(history + n - 1 if save_intermediate else history for n in query_lens)
            properties.memory_write_bytes += byte_count(written * conv_dim, mixed_qkv.dtype)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.linear_attn_causal_conv.default)
def _causal_conv_prefill_properties(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    return _causal_conv_properties(op_invoke_info, include_state=False)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.linear_attn_causal_conv_update.default)
def _causal_conv_decode_properties(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    return _causal_conv_properties(op_invoke_info, include_state=True)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.linear_attn_fused_gdn_gating.default)
def _gdn_gating_properties(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    query = op_invoke_info.args[0]
    b = op_invoke_info.args[2]
    a_log = op_invoke_info.args[4]
    dt_bias = op_invoke_info.args[5]
    num_v_heads = op_invoke_info.args[6]

    batch_size = query.size(0)
    seq_len = query.size(1)
    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={4, 5})
    properties.memory_read_bytes += byte_count(num_v_heads, a_log.dtype)
    properties.memory_read_bytes += byte_count(num_v_heads, dt_bias.dtype)

    num_gate_elements = batch_size * seq_len * num_v_heads
    beta_gp_ops = elementwise_sigmoid_ops(num_gate_elements)
    g_gp_ops = num_v_heads + num_gate_elements * (1 + elementwise_softplus_ops(1) + 1 + 1)
    accumulate_compute_ops(properties, b.dtype, gp_ops=beta_gp_ops)
    accumulate_compute_ops(properties, torch.float32, gp_ops=g_gp_ops)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.linear_attn_chunk_gated_delta_rule.default)
def _chunk_gated_delta_rule_properties(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    named = get_named_args(op_invoke_info)
    query, value = named["query"], named["value"]
    chunk_size = named["chunk_size"]
    state_read_passes, state_write_passes = named["state_read_passes"], named["state_write_passes"]

    batch_size = query.size(0)
    seq_len = query.size(1)
    num_v_heads = value.size(2)
    head_k_dim = query.size(3)
    head_v_dim = value.size(3)

    properties = op_invoke_info.get_memory_access_properties()
    _add_state_memory(
        properties,
        batch_size,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        state_read_passes,
        state_write_passes,
    )
    _add_chunk_scratch_memory(
        properties, batch_size, seq_len, num_v_heads, head_k_dim, head_v_dim, chunk_size, query.dtype
    )
    attn_mma_ops, hidden_gp_ops, fp32_gp_ops = chunk_gated_delta_rule_ops(
        batch_size,
        seq_len,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        chunk_size,
        qk_norm_heads=query.size(2) if get_named_args(op_invoke_info).get("separate_qk_norm") else None,
    )
    accumulate_compute_ops(properties, query.dtype, gp_ops=hidden_gp_ops)
    accumulate_compute_ops(properties, torch.float32, mma_ops=attn_mma_ops, gp_ops=fp32_gp_ops)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.linear_attn_recurrent_gated_delta_rule.default)
def _recurrent_gated_delta_rule_properties(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    query = op_invoke_info.args[0]
    value = op_invoke_info.args[2]
    state_read_passes = op_invoke_info.args[5]
    state_write_passes = op_invoke_info.args[6]

    batch_size = query.size(0)
    seq_len = query.size(1)
    num_v_heads = value.size(2)
    head_k_dim = query.size(3)
    head_v_dim = value.size(3)

    options = get_named_args(op_invoke_info, min_args=7)
    query_lens = options.get("query_lens")
    properties = op_invoke_info.get_memory_access_properties()
    _add_state_memory(
        properties,
        len(query_lens) if query_lens is not None else batch_size,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        state_read_passes,
        state_write_passes,
    )
    if query_lens is not None and options.get("save_intermediate_states", False):
        # Speculation keeps a checkpoint for each verification token; the
        # initial history is loaded only once for each independent request.
        extra_states = sum(query_lens) - len(query_lens)
        properties.memory_write_bytes += (
            state_write_passes * extra_states * _state_bytes(1, num_v_heads, head_k_dim, head_v_dim)
        )
    recurrent_mma_ops, hidden_gp_ops, fp32_gp_ops = recurrent_gated_delta_rule_ops(
        batch_size,
        seq_len,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        qk_norm_heads=query.size(2) if options.get("separate_qk_norm") else None,
    )
    accumulate_compute_ops(properties, query.dtype, gp_ops=hidden_gp_ops)
    accumulate_compute_ops(properties, torch.float32, mma_ops=recurrent_mma_ops, gp_ops=fp32_gp_ops)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.linear_attn_gated_rmsnorm.default)
def _gated_rmsnorm_properties(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    core_attn_out = op_invoke_info.args[0]
    activation = (
        op_invoke_info.args[4] if len(op_invoke_info.args) > 4 else op_invoke_info.kwargs.get("activation", "silu")
    )
    batch_size = core_attn_out.size(0)
    seq_len = core_attn_out.size(1)
    num_v_heads = core_attn_out.size(2)
    head_v_dim = core_attn_out.size(3)
    num_rows = batch_size * seq_len * num_v_heads
    num_elements = num_rows * head_v_dim

    properties = op_invoke_info.get_memory_access_properties()
    if activation == "silu":
        activation_ops = elementwise_silu_ops(num_elements)
    elif activation == "sigmoid":
        activation_ops = elementwise_sigmoid_ops(num_elements)
    else:
        raise ValueError(f"Unsupported gated RMSNorm activation: {activation!r}")
    gated_rmsnorm_gp_ops = rmsnorm_ops(num_rows, head_v_dim) + num_elements + activation_ops + num_elements
    accumulate_compute_ops(properties, torch.float32, gp_ops=gated_rmsnorm_gp_ops)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.linear_attn_varlen_causal_conv.default)
def _varlen_causal_conv_properties(info):
    a = get_named_args(info)
    x = a["x"]
    # Only this TP rank's convolution channels participate. Weights remain
    # registered in their runtime-owned layout; avoid charging all TP copies.
    p = info.get_memory_access_properties(exclude_input_ids={"qweight", "kweight", "vweight"})
    channels = x.shape[1]
    p.memory_read_bytes += byte_count(channels * a["kernel"], a["qweight"].dtype)
    tail_bytes = byte_count(channels * (a["kernel"] - 1), x.dtype)
    p.memory_read_bytes += sum(c > 0 for c in a["contexts"]) * tail_bytes
    p.memory_write_bytes += len(a["queries"]) * tail_bytes
    accumulate_compute_ops(p, x.dtype, gp_ops=x.numel() * a["kernel"] * 2 + elementwise_silu_ops(x.numel()))
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.linear_attn_varlen_chunk_gated_delta_rule.default)
def _varlen_chunk_properties(info):
    a = get_named_args(info)
    p = info.get_memory_access_properties()
    q, v = a["q"], a["v"]
    heads, kd, vd = q.shape[2], q.shape[3], v.shape[3]
    for n, context in zip(a["queries"], a["contexts"]):
        _add_state_memory(p, 1, heads, kd, vd, int(context > 0), 1)
        p.memory_readwrite_bytes += chunk_gated_delta_rule_scratch_bytes(1, n, heads, kd, vd, a["chunk"], q.dtype)
        mma, hidden_gp, fp32_gp = chunk_gated_delta_rule_ops(1, n, heads, kd, vd, a["chunk"])
        accumulate_compute_ops(p, q.dtype, gp_ops=hidden_gp)
        accumulate_compute_ops(p, torch.float32, mma_ops=mma, gp_ops=fp32_gp)
    # Kernel launches are shared by all requests, not multiplied by batch.
    p.extra_static_cost_count += CHUNK_EXTRA_STATIC_KERNELS
    return p
