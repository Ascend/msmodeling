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

from math import prod

import torch

from ..quantize_utils import validate_hif8_kv_payload
from ..utils import register_tensor_cast_op


@register_tensor_cast_op("hif8_kv_cache_write", mutates_args=("kv_cache",))
def hif8_kv_cache_write(
    key: torch.Tensor,
    value: Optional[torch.Tensor],
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_scale: torch.Tensor,
) -> None:
    """Encode new rows and scatter into cache; never rewrite allocated capacity.

    ``value=None`` is a single latent MLA stream. Otherwise cache[0]/cache[1]
    store K/V with equal row widths.
    """
    validate_hif8_kv_payload(kv_cache, kv_scale)
    for x in (key, value):
        if x is not None:
            if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise ValueError("HIF8 KV cache writes require floating-point rows")
            if x.shape[0] != slot_mapping.numel():
                raise ValueError("HIF8 KV cache writes require one slot per input token")
    if value is None:
        valid = key.shape[-1] == kv_cache.shape[-1]
    else:
        key_width = prod(key.shape[1:])
        value_width = prod(value.shape[1:])
        valid = kv_cache.shape[0] == 2 and key_width == value_width == kv_cache.shape[-2] * kv_cache.shape[-1]
    if not valid:
        raise ValueError("HIF8 KV cache layout does not match input row widths")


@register_tensor_cast_op("reshape_and_cache", mutates_args=("kv_cache",))
def _(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_scale: Optional[torch.Tensor] = None,
) -> None:
    """Write new K/V rows and optional K descales into the cache."""
    pass


@register_tensor_cast_op("mimo_v2_reshape_and_cache", mutates_args=("kv_cache",))
def _(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    qk_head_dim: int,
    v_head_dim: int,
) -> None:
    """Write asymmetric MiMo V2 K/V rows into one packed cache.

    The physical cache stores ``[K | V]`` in its last dimension because K and V
    use different head dimensions.  This meta operator only records the semantic
    cache write; the performance model accounts for the valid K and V payloads.
    """
    pass


@register_tensor_cast_op("siso_reshape_and_cache", mutates_args=("kv_cache",))
def _(
    key: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Single-input (K-only) counterpart of ``reshape_and_cache``.

    Writes ``key`` into ``kv_cache`` according to ``slot_mapping`` without a paired
    value tensor. Used for single-stream caches such as the MiniMax-M3 index K
    cache.

    The sequence-parallel pass shards ``slot_mapping`` after FakeTensor propagation,
    so its row count may temporarily remain global while ``key`` is already local.
    """
    invalid_key_shape = key.ndim != 2 and (key.ndim != 3 or key.shape[1] != 1)
    if invalid_key_shape or kv_cache.ndim < 2 or kv_cache.shape[-1] != key.shape[-1]:
        raise ValueError("siso_reshape_and_cache requires a supported value shape and matching cache width")


@register_tensor_cast_op("attention")
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    query_start_loc: Optional[torch.Tensor],
    seq_lens: Optional[torch.Tensor],
    query_lens: Optional[torch.Tensor],
) -> torch.Tensor:
    """
    Normal attention: MHA/GQA/MQA

    Args:
        query: (num_tokens, hidden_size)
        key:
            (total_num_blocks, block_size, kv_head_num, head_size) if block_table exists,
            otherwise (*, kv_head_num, head_size)
        value:
            (total_num_blocks, block_size, kv_head_num, head_size) if block_table exists,
            otherwise (*, kv_head_num, head_size)
        attention_mask: (batch_size, num_heads, max_q_len, max_seq_len)
        block_table: (batch_size, max_blocks_per_seq)
        query_start_loc: (batch_size + 1,), the start location of each request in query Tensor
        seq_len: (batch_size,), the length of each request including both computed tokens and newly scheduled tokens
    """
    return torch.empty_like(query).contiguous()


@register_tensor_cast_op("mimo_v2_attention")
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    query_start_loc: Optional[torch.Tensor],
    seq_lens: Optional[torch.Tensor],
    query_lens: Optional[torch.Tensor],
    qk_head_dim: int,
    v_head_dim: int,
    sinks: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    sliding_window: Optional[int] = None,
) -> torch.Tensor:
    """MiMo attention cost mode. None keeps the legacy dense estimate.

    Pro uses causal attention with zero for full history or a positive
    window width including the current token.
    """
    if sliding_window is not None and sliding_window < 0:
        raise ValueError("MiMo V2 sliding_window must be non-negative")
    if qk_head_dim <= 0 or v_head_dim <= 0:
        raise ValueError("MiMo V2 attention head dimensions must be positive")
    if query.shape[-1] % qk_head_dim != 0:
        raise ValueError("MiMo V2 query width must be divisible by qk_head_dim")
    num_query_heads = query.shape[-2] if query.ndim == 4 else query.shape[-1] // qk_head_dim
    if sinks is not None and (sinks.ndim != 1 or sinks.shape[0] != num_query_heads):
        raise ValueError(
            "MiMo V2 attention sink count must match local query heads, "
            f"got {tuple(sinks.shape)} for {num_query_heads} heads"
        )
    output_shape = (*query.shape[:-1], num_query_heads * v_head_dim)
    if query.ndim == 4:
        output_shape = (*query.shape[:-1], v_head_dim)
    return torch.empty(output_shape, dtype=out_dtype, device=query.device).contiguous()


@register_tensor_cast_op("attention_hif8_kv")
def attention_hif8_kv(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    query_start_loc: Optional[torch.Tensor],
    seq_lens: Optional[torch.Tensor],
    query_lens: Optional[torch.Tensor],
    kv_scale: torch.Tensor,
    qk_head_dim: int,
    v_head_dim: int,
    sinks: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Read HIF8 KV tiles, decode to BF16, run BF16 attention.

    Dequantized tiles are internal working data, not a persistent full-capacity
    BF16 cache. This is an analytic semantic boundary, not a verified NPU fusion.
    Q, probabilities and output are never quantized to HIF8.
    """
    validate_hif8_kv_payload(key, kv_scale)
    validate_hif8_kv_payload(value, kv_scale)
    if query.dtype != torch.bfloat16:
        raise ValueError("HIF8 KV attention requires BF16 query/compute")
    if query.ndim not in (2, 4) or key.ndim < 3 or value.ndim != key.ndim:
        raise ValueError("HIF8 KV attention requires packed/4D query and head-shaped KV payloads")
    if qk_head_dim <= 0 or v_head_dim <= 0 or query.shape[-1] % qk_head_dim:
        raise ValueError("HIF8 KV attention requires compatible positive head dimensions")
    if key.shape[-1] != qk_head_dim or value.shape[-1] != v_head_dim:
        raise ValueError("HIF8 KV attention payload head dimensions do not match")
    heads = query.shape[-2] if query.ndim == 4 else query.shape[-1] // qk_head_dim
    if key.shape[-2] != value.shape[-2] or key.shape[-2] <= 0 or heads % key.shape[-2]:
        raise ValueError("HIF8 KV attention requires compatible query and KV head counts")
    if sinks is not None and tuple(sinks.shape) != (heads,):
        raise ValueError("HIF8 KV attention sink count must match query heads")
    shape = (*query.shape[:-1], v_head_dim if query.ndim == 4 else heads * v_head_dim)
    return torch.empty(shape, dtype=torch.bfloat16, device=query.device)


@register_tensor_cast_op("attention_quant")
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    query_start_loc: Optional[torch.Tensor],
    seq_lens: Optional[torch.Tensor],
    query_lens: Optional[torch.Tensor],
    query_scale: torch.Tensor,
    query_offset: Optional[torch.Tensor],
    kv_scale: torch.Tensor,
    kv_offset: Optional[torch.Tensor],
    attention_prob_scale: Optional[torch.Tensor],
    attention_prob_offset: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
    value_scale: Optional[torch.Tensor] = None,
    seq_lens_values: Optional[list[int]] = None,
    query_lens_values: Optional[list[int]] = None,
    schedule: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Quantized version of normal attention: MHA/GQA/MQA

    Args:
        query: (num_tokens, hidden_size)
        key:
            (total_num_blocks, block_size, kv_head_num, head_size) if block_table exists,
            otherwise (*, kv_head_num, head_size)
        value:
            (total_num_blocks, block_size, kv_head_num, head_size) if block_table exists,
            otherwise (*, kv_head_num, head_size)
        attention_mask: (batch_size, num_heads, max_q_len, max_seq_len)
        block_table: (batch_size, max_blocks_per_seq)
        query_start_loc: (batch_size + 1,), the start location of each request in query Tensor
        seq_len: (batch_size,), the length of each request including both computed tokens and newly scheduled tokens
        query_scale/query_offset: quant param for query, per-tensor or per-token
        kv_scale/kv_offset: quant param for KV cache, per-tensor or per channel (along head_size)
        attention_prob_scale/attention_prob_offset: quant param for input of the second BMM

    With value_scale, Q is TND, K/V are PA_NZ, kv_scale is the paged K descale,
    and the host length values describe the requests even during graph capture.
    """
    if out_dtype is None:
        out_dtype = query.dtype
    return torch.empty_like(query, dtype=out_dtype).contiguous()


@register_tensor_cast_op("attention_route_generate")
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    block_size: int,
    sparsity: float,
) -> torch.Tensor:
    """
    TensorCast semantic op for block-level attention route generation.

    The returned int32 tensor carries shape metadata for tracing and performance
    modeling. Its values are unspecified and are not consumed by TensorCast.
    Sparsity affects analytic BSA cost, not route metadata shape.

    Args:
        query: (batch_size, query_seq_len, num_heads, head_size)
        key: (batch_size, key_seq_len, num_kv_heads, head_size)
        block_size: query/key-value block size used by the route plan
        sparsity: skipped KV-block ratio in [0.0, 1.0)
    """
    if query.ndim == 4:
        batch_size, query_seq_len, num_heads, _ = query.shape
        key_seq_len = key.shape[1]
    else:
        batch_size = 1
        query_seq_len = query.shape[0]
        num_heads = 1
        key_seq_len = key.shape[0]
    q_blocks = (query_seq_len + block_size - 1) // block_size
    kv_blocks = (key_seq_len + block_size - 1) // block_size
    return torch.empty((batch_size, num_heads, q_blocks, kv_blocks), device=query.device, dtype=torch.int32)


@register_tensor_cast_op("block_sparse_attention")
def _(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    route_metadata: torch.Tensor,
    block_size: int,
    sparsity: float,
) -> torch.Tensor:
    """
    TensorCast semantic op for block sparse attention.

    This op models output shape and performance properties. It does not execute
    numerical sparse attention or read route metadata values.

    Args:
        query: (batch_size, query_seq_len, num_heads, head_size)
        key: (batch_size, key_seq_len, num_kv_heads, head_size)
        value: (batch_size, key_seq_len, num_kv_heads, head_size)
        attention_mask: optional dense attention mask
        route_metadata: shape-only metadata from attention_route_generate
        block_size: query/key-value block size used by the route plan
        sparsity: skipped KV-block ratio in [0.0, 1.0)
    """
    return torch.empty_like(query).contiguous()


@register_tensor_cast_op("index_cache_write", mutates_args=("cache", "scales"))
def index_write(
    k: torch.Tensor,
    scale: torch.Tensor,
    cache: torch.Tensor,
    scales: torch.Tensor,
    slots: torch.Tensor,
    local_tokens: int,
) -> None:
    """Write only owner-local K and scale rows; never read the full cache."""


@register_tensor_cast_op("context_parallel_owner_slots")
def owner_slots(slots: torch.Tensor, owners: int, rank: int) -> torch.Tensor:
    """Interleave=1 slot mapping, non-owner slots are invalid (-1)."""
    return torch.empty_like(slots)


@register_tensor_cast_op("quant_lightning_indexer_local")
def qli(
    q: torch.Tensor,
    weights: torch.Tensor,
    q_scale: torch.Tensor,
    cache: torch.Tensor,
    scales: torch.Tensor,
    lengths: List[int],
    queries: List[int],
    phases: List[bool],
    owners: int,
    rank: int,
    topk: int,
    metadata: Optional[torch.Tensor] = None,
    *,
    visible_lengths: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Score every causal owner-local key, return padded local candidates."""
    shape = (q.shape[0], 1, topk)
    return (
        torch.empty(shape, dtype=torch.int32, device=q.device),
        torch.empty(shape, dtype=torch.float32, device=q.device),
    )


@register_tensor_cast_op("indexer_candidate_pack")
def candidate_pack(ids: torch.Tensor, scores: torch.Tensor, owners: int, rank: int) -> torch.Tensor:
    """Pack global INT32 ID and FP32 score bits, including local sort."""
    return torch.empty((ids.shape[0], ids.shape[-1], 2), dtype=torch.int32, device=ids.device)


@register_tensor_cast_op("indexer_candidate_merge")
def candidate_merge(packed: torch.Tensor, tokens: int, topk: int, owners: int, rank: int) -> torch.Tensor:
    """Exact global Top-K followed by owner compaction, padded to topk."""
    return torch.empty((tokens, 1, topk), dtype=torch.int32, device=packed.device)


@register_tensor_cast_op("latent_sparse_attention")
def sparse_attention(
    q: torch.Tensor,
    cache: torch.Tensor,
    ids: torch.Tensor,
    lengths: List[int],
    queries: List[int],
    owners: int,
    rank: int,
    latent: int,
    extra: int,
    topk: int,
    quantization: int,
    *,
    visible_lengths: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packed C8 SFA with the actual TP-local or DCP-gathered query heads.

    Returns latent output, max and sum for the genuine DCP softmax merge.
    ``quantization`` is 0=unquantized, 1=FP8 and 2=INT8.
    """
    t, h = q.shape[:2]
    out = torch.empty((t, h, latent), dtype=q.dtype, device=q.device)
    stats = torch.empty((t, h, 1), dtype=torch.float32, device=q.device)
    return out, stats, torch.empty_like(stats)


@register_tensor_cast_op("attention_cp_pack")
def dcp_pack(out: torch.Tensor, maximum: torch.Tensor, total: torch.Tensor, owners: int) -> torch.Tensor:
    """BF16 payload preserves FP32 LSE with four encoded BF16 elements."""
    t, h, d = out.shape
    return torch.empty((owners, h // owners, t, d + 4), dtype=out.dtype, device=out.device)


@register_tensor_cast_op("attention_cp_combine")
def dcp_combine(packed: torch.Tensor) -> torch.Tensor:
    """Decode LSE and softmax-weight partial results across source ranks."""
    return torch.empty(
        (packed.shape[2], packed.shape[1], packed.shape[-1] - 4), dtype=packed.dtype, device=packed.device
    )


def dcp_lse_width(dtype: torch.dtype) -> int:
    """Native FP32 payload stores one LSE; 16-bit payloads encode it in four lanes."""
    if dtype == torch.float32:
        return 1
    if dtype in (torch.bfloat16, torch.float16):
        return 4
    raise ValueError("DCP output must be FP32, BF16 or FP16")


@register_tensor_cast_op("pack_dcp_output_lse")
def pack_dcp_output_lse(out: torch.Tensor, lse: torch.Tensor, owners: int) -> torch.Tensor:
    if out.ndim != 3 or lse.shape != (*out.shape[:2], 1):
        raise ValueError("DCP expects output [T,H,D] and LSE [T,H,1]")
    if lse.dtype != torch.float32 or lse.device != out.device:
        raise ValueError("DCP LSE must be FP32 on the output device")
    if owners < 1 or out.shape[1] % owners:
        raise ValueError("DCP heads must be divisible by owner count")
    t, h, d = out.shape
    return torch.empty((owners, h // owners, t, d + dcp_lse_width(out.dtype)), dtype=out.dtype, device=out.device)


@register_tensor_cast_op("dcp_lse_combine")
def dcp_lse_combine(packed: torch.Tensor) -> torch.Tensor:
    lanes = dcp_lse_width(packed.dtype)
    if packed.ndim != 4 or packed.shape[-1] <= lanes or any(n < 1 for n in packed.shape[:3]):
        raise ValueError("DCP combine expects [owners,heads,tokens,D+LSE]")
    return torch.empty(
        (packed.shape[2], packed.shape[1], packed.shape[-1] - lanes), dtype=packed.dtype, device=packed.device
    )


@register_tensor_cast_op("attn_res_fused")
def attn_res_fused(
    prefix: torch.Tensor,
    addend: Optional[torch.Tensor],
    blocks: torch.Tensor,
    score_norm: torch.Tensor,
    score_proj: torch.Tensor,
    output_norm: torch.Tensor,
    eps: float,
    mix: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """BF16 residual add, block mixture and output RMSNorm in one kernel.

    The raw prefix is returned for subsequent residual points; the normalized
    output feeds Attention/MLP. No history means an identity mixture.
    """
    if prefix.ndim != 2 or blocks.ndim != 3 or blocks.shape[0] != prefix.shape[0]:
        raise ValueError("AttnRes expects [tokens, hidden] and [tokens, blocks, hidden]")
    if addend is not None and addend.shape != prefix.shape:
        raise ValueError("AttnRes addend must match the prefix")
    return torch.empty_like(prefix), torch.empty_like(prefix)


@register_tensor_cast_op("quant_lightning_indexer_metadata")
def indexer_metadata(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    heads: int,
    head_dim: int,
    topk: int,
    owners: int,
    rank: int,
) -> torch.Tensor:
    """QLI scheduling metadata: 1024 INT32 entries in the native C8 ABI.

    Built once per forward/cache group and consumed by each compatible layer.
    Does not read the KV cache or perform QK scoring.
    """
    if heads < 1 or head_dim < 1 or topk < 1 or owners < 1 or not 0 <= rank < owners:
        raise ValueError("Invalid QLI metadata geometry")
    return torch.empty(1024, dtype=torch.int32, device=query_start_loc.device)


@register_tensor_cast_op("query_gather_prep_head_major")
def query_gather_prep_head_major(q_nope: torch.Tensor, q_rope: torch.Tensor) -> torch.Tensor:
    """Fuse query concatenation and T/H transpose into one contiguous write."""
    if q_nope.ndim != 3 or q_rope.ndim != 3 or q_nope.shape[:2] != q_rope.shape[:2]:
        raise ValueError("Query gather preparation requires matching [tokens, heads, dim] inputs")
    if q_nope.dtype != q_rope.dtype or q_nope.device != q_rope.device:
        raise ValueError("Query fragments must share dtype and device")
    tokens, heads, width = q_nope.shape
    return torch.empty((heads, tokens, width + q_rope.shape[-1]), dtype=q_nope.dtype, device=q_nope.device)
