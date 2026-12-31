from typing import List, Optional, Tuple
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


import torch

from ..utils import register_tensor_cast_op


@register_tensor_cast_op("lightning_attention")
def lightning_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    query_lens: List[int],
    seq_lens: List[int],
) -> torch.Tensor:
    """Ling simple GLA with fused state I/O accounted by the performance model."""
    if q.ndim != 4 or q.shape[0] != 1 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("Lightning attention requires matching [1, tokens, heads, dim] Q, K and V")
    if not query_lens or sum(query_lens) != q.shape[1] or any(n < 1 for n in query_lens):
        raise ValueError("Lightning attention query lengths must cover packed tokens")
    if len(seq_lens) != len(query_lens) or any(s < n for s, n in zip(seq_lens, query_lens)):
        raise ValueError("Lightning attention requires one sequence length >= each query length")
    heads, dim = q.shape[-2:]
    if state.dtype != torch.float32 or state.shape != (len(query_lens), heads, dim, dim):
        raise ValueError("Lightning attention requires FP32 state [requests, heads, dim, dim]")
    return torch.empty_like(v, memory_format=torch.contiguous_format)


@register_tensor_cast_op("linear_attn_apply_padding_mask")
def _(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(hidden_states).contiguous()


@register_tensor_cast_op("linear_attn_causal_conv")
def _(
    mixed_qkv: torch.Tensor,
    conv_kernel_size: int,
) -> torch.Tensor:
    return torch.empty_like(mixed_qkv).contiguous()


@register_tensor_cast_op("linear_attn_causal_conv_update")
def _(
    mixed_qkv: torch.Tensor,
    conv_kernel_size: int,
    query_lens: Optional[List[int]] = None,
    save_intermediate_states: bool = False,
) -> torch.Tensor:
    """Request boundaries do not imply speculative checkpoint retention.

    save_intermediate_states explicitly requests acceptance/rollback states;
    ordinary multi-token requests retain only the final state.
    """
    if query_lens is not None and (
        not query_lens or any(n < 1 for n in query_lens) or sum(query_lens) != mixed_qkv.shape[0] * mixed_qkv.shape[2]
    ):
        raise ValueError("Causal convolution request lengths do not cover packed tokens")
    return torch.empty_like(mixed_qkv).contiguous()


@register_tensor_cast_op("linear_attn_causal_conv_state_io.packed", mutates_args=("packed_state",))
def _(
    output: torch.Tensor,
    packed_state: torch.Tensor,
    state_indices: torch.Tensor,
    num_initial_states: int,
    state_capacity: int,
    conv_history: int,
) -> None:
    """Record selected-row traffic on a packed root, not a mutated cache subview."""
    if output.ndim != 3 or not output.is_floating_point() or state_indices.ndim != 1:
        raise ValueError("Packed convolution state I/O expects 3D floating output and 1D indices")
    if state_capacity < 0 or conv_history <= 0:
        raise ValueError("Packed convolution state capacity must be non-negative and history positive")
    if state_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Convolution state I/O indices must have integer dtype")
    if not 0 <= num_initial_states <= state_indices.numel():
        raise ValueError("Convolution state initial-state count is invalid")
    if state_indices.numel() > state_capacity:
        raise ValueError("Convolution state capacity is smaller than the active request count")
    state_bytes = state_capacity * output.shape[1] * conv_history * output.element_size()
    if not packed_state.is_contiguous() or packed_state.numel() * packed_state.element_size() < state_bytes:
        raise ValueError("Packed convolution state storage must be contiguous and contain the declared state rows")


@register_tensor_cast_op("linear_attn_fused_gdn_gating")
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_v_heads: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size, seq_len = query.shape[:2]
    query_out = torch.empty_like(query, memory_format=torch.contiguous_format)
    key_out = torch.empty_like(key, memory_format=torch.contiguous_format)
    beta = torch.empty((batch_size, seq_len, num_v_heads), dtype=b.dtype, device=b.device)
    g = torch.empty((batch_size, seq_len, num_v_heads), dtype=torch.float32, device=a.device)
    return query_out, key_out, beta, g


@register_tensor_cast_op("linear_attn_state_gather")
def _(
    state: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    num_initial_states: int = -1,
) -> torch.Tensor:
    """Select recurrent-state rows without materializing cache contents."""
    if state.ndim != 4 or state_indices.ndim != 1 or has_initial_state.ndim != 1:
        raise ValueError("Linear-attention state gather expects a 4D cache and 1D metadata")
    if state_indices.numel() != has_initial_state.numel():
        raise ValueError("State indices and initial-state flags must have the same length")
    if not -1 <= num_initial_states <= state_indices.numel():
        raise ValueError("State gather initial-state count is invalid")
    return torch.empty(
        (state_indices.numel(), *state.shape[1:]),
        dtype=state.dtype,
        device=state.device,
    )


@register_tensor_cast_op("linear_attn_state_scatter", mutates_args=("state",))
def _(
    state: torch.Tensor,
    final_state: torch.Tensor,
    state_indices: torch.Tensor,
) -> None:
    """Record indexed recurrent-state cache writes on meta tensors."""
    if state.ndim != 4 or final_state.ndim != 4 or state_indices.ndim != 1:
        raise ValueError("Linear-attention state scatter expects 4D states and 1D indices")
    if final_state.shape != (state_indices.numel(), *state.shape[1:]):
        raise ValueError("Final-state rows must match the selected cache rows")


@register_tensor_cast_op("linear_attn_recurrent_state_io")
def _(
    output: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    num_initial_states: int = -1,
) -> torch.Tensor:
    """Keep fused recurrent-state traffic dependent on the recurrent output."""
    if state.ndim < 1 or state_indices.ndim != 1:
        raise ValueError("Linear-attention recurrent state I/O expects a row-based cache and 1D indices")
    if not -1 <= num_initial_states <= state_indices.numel():
        raise ValueError("Recurrent state initial-state count is invalid")
    return torch.empty_like(output)


def _validate_delta_rule_heads(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, beta: torch.Tensor, g: torch.Tensor
) -> None:
    num_q_heads = query.size(2)
    num_v_heads = value.size(2)
    if query.size(3) != key.size(3):
        raise ValueError("Gated delta rule requires equal Q/K head dimensions")
    if num_q_heads == 0 or key.size(2) != num_q_heads or num_v_heads == 0 or num_v_heads % num_q_heads:
        raise ValueError("Gated delta rule requires equal Q/K head counts and a positive multiple of them for V")
    if beta.size(2) != num_v_heads or g.size(2) != num_v_heads:
        raise ValueError("Gated delta rule beta and g head counts must match value")


@register_tensor_cast_op("linear_attn_chunk_gated_delta_rule")
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    chunk_size: int,
    state_read_passes: int,
    state_write_passes: int,
    initial_state: Optional[torch.Tensor] = None,
    separate_qk_norm: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The cost model reads separate_qk_norm from the op schema to count Q/K heads.

    This shape-only implementation returns the same metadata for both modes.
    """
    del separate_qk_norm
    del chunk_size, state_read_passes, state_write_passes
    _validate_delta_rule_heads(query, key, value, beta, g)
    output = torch.empty(value.shape, dtype=query.dtype, device=query.device)
    final_state = (
        torch.empty_like(initial_state)
        if initial_state is not None
        else torch.empty((0,), dtype=torch.float32, device=query.device)
    )
    return output, final_state


@register_tensor_cast_op("linear_attn_recurrent_gated_delta_rule")
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    state_read_passes: int,
    state_write_passes: int,
    query_lens: Optional[List[int]] = None,
    save_intermediate_states: bool = False,
    separate_qk_norm: bool = False,
) -> torch.Tensor:
    """Request boundaries do not imply speculative checkpoint retention.

    save_intermediate_states explicitly requests acceptance/rollback states;
    ordinary multi-token requests retain only the final state.
    The cost model reads separate_qk_norm from the recorded invocation to
    count Q/K heads. It does not change the output shape or dtype.
    """
    del separate_qk_norm
    if query_lens is not None and (
        not query_lens or any(n < 1 for n in query_lens) or sum(query_lens) != query.shape[0] * query.shape[1]
    ):
        raise ValueError("Recurrent request lengths do not cover packed tokens")
    del state_read_passes, state_write_passes
    _validate_delta_rule_heads(query, key, value, beta, g)
    return torch.empty(value.shape, dtype=query.dtype, device=query.device)


@register_tensor_cast_op("linear_attn_gated_rmsnorm")
def _(
    core_attn_out: torch.Tensor,
    z: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    activation: str = "silu",
) -> torch.Tensor:
    del z, weight, eps, activation
    return torch.empty_like(core_attn_out).contiguous()


@register_tensor_cast_op("linear_attn_varlen_causal_conv")
def kda_prefill_conv(
    x: torch.Tensor,
    qweight: torch.Tensor,
    kweight: torch.Tensor,
    vweight: torch.Tensor,
    queries: List[int],
    contexts: List[int],
    kernel: int,
) -> torch.Tensor:
    """Packed varlen causal conv: reset at each request, carry history per chunk."""
    if sum(queries) != x.shape[-1] or len(queries) != len(contexts) or any(n < 1 for n in queries):
        raise ValueError("K3.1 KDA conv request boundaries do not match packed tokens")
    if kernel < 1 or any(n < 0 for n in contexts):
        raise ValueError("K3.1 KDA conv requires a positive kernel and nonnegative contexts")
    return torch.empty_like(x)


@register_tensor_cast_op("linear_attn_varlen_chunk_gated_delta_rule")
def kda_prefill_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gate: torch.Tensor,
    queries: List[int],
    contexts: List[int],
    chunk: int,
) -> torch.Tensor:
    """One varlen KDA kernel invocation; each request owns independent state."""
    if sum(queries) != q.shape[0] * q.shape[1] or len(queries) != len(contexts):
        raise ValueError("K3.1 KDA request boundaries do not match packed tokens")
    if any(n < 1 for n in queries) or any(n < 0 for n in contexts):
        raise ValueError("K3.1 KDA requires positive queries and nonnegative contexts")
    return torch.empty_like(v)
