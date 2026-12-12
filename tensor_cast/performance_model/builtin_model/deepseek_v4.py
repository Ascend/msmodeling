# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import math
from typing import List, Optional, Tuple

import torch
from torch._subclasses.fake_tensor import is_fake

from .. import _accumulate_compute_ops, _estimate_default, _estimate_hif8_kv, _hif8_quantization_ops, _rmsnorm_ops
from ..memory_tracker import MemoryTracker
from ..op_estimator_registry import register_op_estimator
from ..op_invoke_info import is_hif8_op_from_info, OpInvokeInfo
from ..utils import bytes_of_elements


def _safe_max_int(tensor: Optional[torch.Tensor]) -> Optional[int]:
    """Return ``int(tensor.max())`` or ``None`` if not safely materializable.

    During analytic / multistream tracing the tensor may be a fake / functional
    / symbolic tensor where ``.item()`` raises. We treat any failure (including
    ``is_fake``-detected fake tensors and meta tensors) as "value unknown" so
    callers can fall back to a shape-based estimate.
    """
    if tensor is None:
        return None
    try:
        if is_fake(tensor):
            return None
    except Exception:
        return None
    if getattr(tensor, "device", None) is not None and tensor.device.type == "meta":
        return None
    try:
        return int(tensor.max().item())
    except Exception:
        return None


MemoryTracker.register_default_zero_storage_input(torch.ops.tensor_cast.sparse_attn_sharedkv.default, "topk_indices")


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.scatter_nd_update_mla.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) >= 3
    kv = op_invoke_info.args[0]

    # Cost model mirrors the physical ScatterNdUpdateV2 path:
    #   - read the source `kv` rows
    #   - read two block/offset indices per row
    #   - write exactly the updated cache rows
    #   - do NOT charge the full cache tensor / returned cache handle.
    #
    # Per call, rows written are all valid Prefill tokens, or one row per
    # request for Decode (including packed multi-decode).
    kwargs = op_invoke_info.kwargs if isinstance(op_invoke_info.kwargs, dict) else {}
    layout = op_invoke_info.args[5] if len(op_invoke_info.args) > 5 else kwargs.get("cache_layout", "BND")
    properties = op_invoke_info.get_memory_access_properties(
        exclude_input_ids={1, 2, 4} if layout == "PA_BSND" else {1, 4},
        exclude_output_ids={0},
    )
    batch, rows_written = kv.shape[0], kv.shape[1]
    per_row_bytes = kv.shape[-1] * kv.element_size()
    properties.memory_write_bytes += batch * rows_written * per_row_bytes
    if layout == "PA_BSND":
        # Bill the projected block/offset pair instead of the logical slot.
        properties.memory_read_bytes += batch * rows_written * 8
    return properties


def _compressor_cache_layout(op_invoke_info: OpInvokeInfo) -> str:
    if len(op_invoke_info.args) > 10:
        return op_invoke_info.args[10]
    kwargs = op_invoke_info.kwargs if isinstance(op_invoke_info.kwargs, dict) else {}
    return kwargs.get("cache_layout", "BND")


def _compressor_cache_scatter_specs(
    kv_cache: torch.Tensor, head_dim: int, rotate: bool
) -> tuple[tuple[int, torch.dtype], ...]:
    """Return (width, dtype) for each physical write of a non-paged Compressor row."""
    if rotate and kv_cache.dtype == torch.int8:
        return (head_dim, torch.int8), (1, torch.float16)
    return ((kv_cache.shape[-1], kv_cache.dtype),)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.compressor.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    """V4 Flash Compressor cost aligned to model.py:316-377."""
    # args: (hidden_states, kv_cache, compress_ratio, head_dim, rope_head_dim, rotate, seq_lens?, query_lens?)
    hidden_states = op_invoke_info.args[0]
    kv_cache = op_invoke_info.args[1]
    compress_ratio = max(int(op_invoke_info.args[2]), 1)
    head_dim = int(op_invoke_info.args[3])
    rope_head_dim = max(int(op_invoke_info.args[4]), 0)
    nope_head_dim = max(head_dim - rope_head_dim, 0)
    rotate = bool(op_invoke_info.args[5])
    hif8_kv = is_hif8_op_from_info(op_invoke_info)
    seq_lens = op_invoke_info.args[6] if len(op_invoke_info.args) > 6 else None
    query_lens = op_invoke_info.args[7] if len(op_invoke_info.args) > 7 else None
    batch, seq_len, hidden_size = hidden_states.shape
    # ratio==4 layers run with overlap=True (coff=2 in reference Compressor).
    coff = 2 if compress_ratio == 4 else 1
    overlap = coff == 2
    proj_out_dim = coff * head_dim

    if _compressor_cache_layout(op_invoke_info) == "PA_BSND":
        # Paged Compressor(cache_mode=1) consumes BF16 x and two
        # BF16 weights, updates FP32 state and returns a BF16 scratch stream.
        # Hadamard/quantization and all paged K/scale writes are caller ops.
        properties = op_invoke_info.get_memory_access_properties(
            exclude_input_ids={"kv_cache", "seq_lens", "query_lens"}, exclude_output_ids={1}
        )
        properties.memory_read_bytes += 2 * hidden_size * proj_out_dim * hidden_states.element_size()
        requests = int(query_lens.numel()) if query_lens is not None else batch
        # State retains the overlap/tail window, not the entire allocated pool.
        state_rows = requests * coff * compress_ratio
        properties.memory_readwrite_bytes += state_rows * proj_out_dim * 2 * 4
        produced = op_invoke_info.out[0].numel() // head_dim
        mma_ops = 4 * batch * seq_len * hidden_size * proj_out_dim
        _accumulate_compute_ops(properties, torch.bfloat16, mma_ops=mma_ops)
        pool_elements = batch * seq_len * proj_out_dim
        _accumulate_compute_ops(
            properties,
            torch.float32,
            gp_ops=pool_elements * 7 + produced * (_rmsnorm_ops(1, head_dim) + rope_head_dim * 5),
        )
        return properties

    # Per-request (seq_len_i, query_len_i) pairs. Falls back to one synthetic
    # request whose start_pos comes from `max(seq_lens) - seq_len` when only
    # seq_lens is available (legacy path), or pure prefill when neither is.
    per_req: List[Tuple[int, int]] = []
    seq_lens_list: Optional[List[int]] = None
    query_lens_list: Optional[List[int]] = None
    if (
        seq_lens is not None
        and not is_fake(seq_lens)
        and getattr(seq_lens, "device", None) is not None
        and seq_lens.device.type != "meta"
    ):
        try:
            seq_lens_list = [int(v) for v in seq_lens.tolist()]
        except Exception:
            seq_lens_list = None
    if (
        query_lens is not None
        and not is_fake(query_lens)
        and getattr(query_lens, "device", None) is not None
        and query_lens.device.type != "meta"
    ):
        try:
            query_lens_list = [int(v) for v in query_lens.tolist()]
        except Exception:
            query_lens_list = None
    if seq_lens_list is not None and query_lens_list is not None and len(seq_lens_list) == len(query_lens_list):
        per_req = [(s, q) for s, q in zip(seq_lens_list, query_lens_list) if q > 0]
    elif seq_lens_list is not None and len(seq_lens_list) > 0:
        # Legacy: derive a single combined request from max(seq_lens).
        per_req = [(max(seq_lens_list), seq_len)]
    else:
        per_req = [(seq_len, seq_len)]

    properties = op_invoke_info.get_memory_access_properties(
        exclude_input_ids={1, 4, "seq_lens", "query_lens"},
        exclude_output_ids={0, 1},
    )
    # The production Compressor kernel consumes BF16/FP16 activations and
    # weights directly.  Keep the projection dtype aligned with the runtime
    # tensor instead of billing the two projections as FP32 GEMMs.
    projection_dtype = hidden_states.dtype
    # wkv + wgate: two Linears x -> coff*d (model.py:323-324).
    proj_mma = batch * seq_len * hidden_size * proj_out_dim * 2
    mma_ops = 2 * proj_mma
    # Projection weight reads (input x is auto-counted).
    properties.memory_read_bytes += 2 * hidden_size * proj_out_dim * projection_dtype.itemsize

    gp_ops = 0

    # Accumulate per-request costs. Each prefill request contributes full
    # prefill cost on its own `query_len_i` rows; each decode-token contributes
    # one decode-step cost with its own `start_pos`.
    total_post_compress_rows = 0  # sum over requests of compressed rows produced
    for total_seq_i, q_len_i in per_req:
        start_pos_i = max(total_seq_i - q_len_i, 0)
        is_prefill_i = start_pos_i == 0
        if is_prefill_i:
            eff_seq = q_len_i
            remainder = eff_seq % compress_ratio
            cutoff = eff_seq - remainder
            post_compress_run_i = eff_seq >= compress_ratio
            compressed_seq_i = (eff_seq // compress_ratio) if post_compress_run_i else 0
            state_rows = 0
            if overlap and cutoff >= compress_ratio:
                state_rows += compress_ratio
                gp_ops += batch * compress_ratio * proj_out_dim  # score+ape add
            if remainder > 0:
                state_rows += remainder
                gp_ops += batch * remainder * proj_out_dim  # score+ape add
            if state_rows > 0:
                properties.memory_write_bytes += 2 * batch * state_rows * proj_out_dim * 4
            if post_compress_run_i:
                # score.unflatten + ape (model.py:338).
                gp_ops += batch * cutoff * proj_out_dim
                window = 2 * compress_ratio if overlap else compress_ratio
                num_groups = compressed_seq_i
                if overlap:
                    gp_ops += 2 * batch * num_groups * window * proj_out_dim
                elems = batch * num_groups * window * proj_out_dim
                gp_ops += elems * 4  # softmax(dim=2) ~4 ops/elem
                gp_ops += elems * 2  # mul + sum-reduce over window dim
                # FIXED: softmax output [num_groups, window, d] is fused into the
                # weighted-sum kernel; only the final compressed [num_groups, d]
                # result round-trips HBM. Remove the 2 * 8 * elems intermediate charge.
                total_post_compress_rows += compressed_seq_i
        else:
            # Decode: for each of the q_len_i tokens packed in this request,
            # bill the single-token decode path with the token's own start_pos.
            for tok in range(q_len_i):
                tok_start_pos = start_pos_i + tok
                # score += ape (model.py:345).
                gp_ops += batch * proj_out_dim
                # Single-row state write (model.py:347-348/356-357), kv+score fp32.
                properties.memory_write_bytes += 2 * batch * proj_out_dim * 4
                if (tok_start_pos + 1) % compress_ratio == 0:
                    window = 2 * compress_ratio if overlap else compress_ratio
                    row_dim = head_dim if overlap else proj_out_dim
                    if overlap:
                        gp_ops += 2 * batch * window * head_dim
                        properties.memory_write_bytes += 2 * batch * compress_ratio * proj_out_dim * 4
                    elems = batch * window * row_dim
                    gp_ops += elems * 4  # softmax(dim=1)
                    gp_ops += elems * 2  # mul + sum-reduce
                    # FIXED: same as prefill — softmax output is fused into the
                    # weighted-sum kernel; only the compressed kv write round-trips.
                    total_post_compress_rows += 1

    if total_post_compress_rows > 0:
        # norm + RoPE on last rd dims + (rotate=True: Hadamard+fp4 over full d;
        #                                rotate=False: act_quant over nope d-rd)
        # + cache write (model.py:362-376). Aggregated across all requests.
        rows = batch * total_post_compress_rows
        # FIXED: kv.to(dtype) converts fp32 kv to bf16 (write bf16, read bf16 for
        # norm), and norm outputs bf16 kv that is read by RoPE (already counted
        # there via exclude_input_ids). Only charge the fp32->bf16 write+read
        # (4B/elem) and the norm output write (2B/elem). Remove the redundant
        # +kv_cache.element_size() term which double-counts the bf16 read.
        properties.memory_readwrite_bytes += rows * head_dim * 6
        gp_ops += _rmsnorm_ops(rows, head_dim)
        # RoPE only on kv[..., -rd:] (model.py:367).
        gp_ops += rows * rope_head_dim * 5
        if rotate:
            log2_d = max(int(math.log2(max(head_dim, 1))), 1)
            if kv_cache.dtype == torch.int8:
                # Ascend uses a dense Hadamard linear before INT8 quantization.
                _accumulate_compute_ops(properties, torch.bfloat16, mma_ops=2 * rows * head_dim * head_dim)
                gp_ops += rows * head_dim
            else:
                gp_ops += rows * head_dim * (log2_d + 1)
            # FIXED: fp4_act_quant (kernel.py:129-183) does: reduce_absmax +
            # fast_round_scale (bit ops: log2_ceil + pow2) + clamp + cast + mul.
            # ~5-6 ops/elem (was 3, undercounted).
            gp_ops += rows * head_dim * 5
            if kv_cache.dtype == torch.int8:
                # Only the INT8 indexer reduces and quantizes each token for
                # the separate value and scale cache writes.
                gp_ops += rows * head_dim * 7 + rows
                properties.memory_read_bytes += rows * head_dim * hidden_states.element_size()
        elif hif8_kv:
            # The normalized/RoPE result is BF16 before HIF8 encoding. Replace
            # native non-RoPE FP8 act_quant; encode the complete shared-KV row.
            source = torch.empty((rows, head_dim), dtype=torch.bfloat16, device="meta")
            gp_ops += _hif8_quantization_ops(source, kv_cache.dtype)
        else:
            gp_ops += rows * nope_head_dim * 3
        scatter_specs = _compressor_cache_scatter_specs(kv_cache, head_dim, rotate)
        properties.memory_write_bytes += rows * sum(width * dtype.itemsize for width, dtype in scatter_specs)

    _accumulate_compute_ops(properties, projection_dtype, mma_ops=mma_ops)
    _accumulate_compute_ops(properties, torch.float32, gp_ops=gp_ops)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.apply_rope_inplace.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    """In-place RoPE on x (model.py:232 apply_rotary_emb).

    Reference: cast x to fp32 -> view as complex pairs -> multiply by freqs_cis
    (conj if inverse) -> view back to real -> copy_ back into x.
    For V4 Flash we often rotate only the trailing `rope_head_dim` channels of a
    wider tensor (e.g. last 64 of head_dim 512). The op still mutates the full
    destination tensor/view in-place, but the math and fp32 intermediates scale
    with the rotated suffix width, not the full hidden width.
    """
    # args: (x, cos, sin, is_neox, inverse, rope_head_dim)
    x = op_invoke_info.args[0]
    sin = op_invoke_info.args[2]
    inverse = bool(op_invoke_info.args[4]) if len(op_invoke_info.args) > 4 else False
    rope_head_dim = int(op_invoke_info.args[5]) if len(op_invoke_info.args) > 5 else int(x.shape[-1])
    rope_head_dim = int(x.shape[-1]) if rope_head_dim < 0 else min(rope_head_dim, int(x.shape[-1]))
    # The semantic op is attached to the full-width tensor so downstream shape
    # propagation stays at head_dim=512, but the reference `apply_rotary_emb`
    # only touches the sliced suffix `x[..., -rope_head_dim:]`. Exclude the
    # auto-counted tensor accesses and bill the rotated slice explicitly.
    properties = op_invoke_info.get_memory_access_properties(
        exclude_input_ids={0, 1, 2},
        exclude_output_ids={0},
    )
    rotated_numel = x.numel() * rope_head_dim // int(x.shape[-1])
    # cos/sin are read once each (bf16 complex-pair buffer).
    # The x in-place read is already auto-counted (x is input 0). Only bill
    # the x in-place write explicitly here (output 0 write was excluded).
    # cos/sin reads: sin.numel() == rotated_numel (complex pairs).
    # FIXED: removed the redundant manual x read that was double-counted
    # against get_memory_access_properties.
    properties.memory_read_bytes += 2 * sin.numel() * sin.element_size()
    properties.memory_write_bytes += rotated_numel * x.element_size()
    # 6 fp32 ops per paired-rotation element (complex mul: 4 muls + 2 adds)
    # over rotated_numel/2 pairs, plus two cast passes over the rotated slice:
    # bf16->fp32 on the way in (`x.float()`) and fp32->orig dtype on the way out.
    rope_gp_ops = (rotated_numel // 2) * 6
    cast_gp_ops = rotated_numel * 2
    # inverse path: freqs_cis.conj() flips sign of imag (sin), one op per rotated element.
    conj_gp_ops = sin.numel() if inverse else 0
    # FIXED: The tilelang fused kernel (model.py:232) performs bf16->fp32 cast,
    # complex-mul, and view_as_real in a single fused pass. Only the fp32
    # intermediate (the cast result before complex-mul) materializes to HBM.
    # Reduce from 2 round-trips (16*B) to 1 (8*B).
    properties.memory_readwrite_bytes += 8 * rotated_numel
    _accumulate_compute_ops(
        properties,
        torch.float32,
        gp_ops=rope_gp_ops + cast_gp_ops + conj_gp_ops,
    )
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.v4_indexer_query_quant.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    """Charge the Ascend Hadamard matmul and INT8 query quantization once."""
    q = op_invoke_info.args[0]
    elements, dim = q.numel(), q.shape[-1]
    properties = op_invoke_info.get_memory_access_properties()
    properties.memory_read_bytes += dim * dim * q.element_size()
    # rotate_activation is MatMul then Muls, followed by DynamicQuant and
    # FP32->FP16 scale Cast. Both BF16 intermediates are materialized.
    properties.memory_readwrite_bytes += elements * q.element_size() * 4
    properties.memory_readwrite_bytes += (elements // dim) * 8
    _accumulate_compute_ops(properties, q.dtype, mma_ops=2 * elements * dim)
    _accumulate_compute_ops(properties, torch.float32, gp_ops=6 * elements)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.quant_lightning_indexer.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    """Cost of the V4 Flash lightning indexer score/topk core.

    By the time this op is emitted, the wrapper has already made these stages
    explicit in `DeepseekV4SparseAttentionIndexer.forward(...)`:
        q = wq_b(qa_normed) -> unflatten -> rope on q[..., -rd:]
        weights = weights_proj(x) * (head_dim**-0.5 * n_heads**-0.5)
        compressor(x, ...)  -> writes indexer_cache (separate trace event)

    The reference (ds-model-v4-flash inference/model.py:402-433) also performs
    `rotate_activation(q)` and `fp4_act_quant(q, fp4_block_size, True)` between
    the q-RoPE and the compressor write. These remain absorbed for reference
    BF16 inputs. Ascend INT8 inputs have a separate preparation producer, so
    this handler counts only the score/top-k core for that contract.

    This op therefore models, in reference order:
        rotate_activation(q)                            # gp over q
        fp4_act_quant(q)                                # gp over q
        local_score = einsum("bshd,btd->bsht", q, indexer_cache[:end_pos // ratio])
        local_score = (local_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
        score = all_reduce_sum(local_score)             # when TP world_size > 1
        if prefill:
            score += where(causal_mask, -inf, 0)        # gp over score
        topk_idxs = topk(score, k=min(topk_limit, end_pos // ratio))
        if prefill:
            topk_idxs = where(validity_mask, -1, topk_idxs + offset)
        else:
            topk_idxs += offset
    The dominant FLOPs are the qK indexing einsum plus the weighted reduction.
    """
    # args: (q_states, weights, indexer_cache, topk_limit, tp_world_size, seq_lens, query_lens?)
    q_states = op_invoke_info.args[0]
    indexer_cache = op_invoke_info.args[2]
    topk_limit = int(op_invoke_info.args[3])
    tp_world_size = max(int(op_invoke_info.args[4]), 1)
    batch, seq_len, num_heads, head_dim = q_states.shape
    seq_lens = op_invoke_info.args[5]
    query_lens = op_invoke_info.args[6] if len(op_invoke_info.args) > 6 else None

    # Per-request prefill/decode split: each request contributes `query_lens_i`
    # rows of mma + reduction. Prefill rows additionally pay mask-add and
    # validity-mask topk postprocess. Without query_lens metadata we
    # conservatively assume the whole packed seq is prefill.
    seq_lens_list: Optional[List[int]] = None
    query_lens_list: Optional[List[int]] = None
    if (
        seq_lens is not None
        and not is_fake(seq_lens)
        and getattr(seq_lens, "device", None) is not None
        and seq_lens.device.type != "meta"
    ):
        try:
            seq_lens_list = [int(v) for v in seq_lens.tolist()]
        except Exception:
            seq_lens_list = None
    if (
        query_lens is not None
        and not is_fake(query_lens)
        and getattr(query_lens, "device", None) is not None
        and query_lens.device.type != "meta"
    ):
        try:
            query_lens_list = [int(v) for v in query_lens.tolist()]
        except Exception:
            query_lens_list = None

    kwargs = op_invoke_info.kwargs if isinstance(op_invoke_info.kwargs, dict) else {}
    cache_layout = op_invoke_info.args[7] if len(op_invoke_info.args) > 7 else kwargs.get("cache_layout", "BND")
    cache_capacity = int(indexer_cache.shape[-2])
    if cache_layout == "PA_BSND":
        if indexer_cache.ndim != 3:
            raise ValueError("V4 paged indexer cache must have shape [pages, block_size, dim]")
        cache_capacity = int(indexer_cache.shape[0] * indexer_cache.shape[1])
    elif cache_layout != "BND":
        raise ValueError(f"Unsupported V4 indexer cache layout: {cache_layout}")
    if seq_lens_list is not None and query_lens_list is not None and len(seq_lens_list) == len(query_lens_list):
        request_cache_work = []
        for total_seq_len, query_len in zip(seq_lens_list, query_lens_list):
            if query_len <= 0:
                continue
            active_len = max(1, min(cache_capacity, total_seq_len // 4))
            topk_w = max(1, min(topk_limit, active_len))
            request_cache_work.append((total_seq_len, query_len, active_len, topk_w))
        if not request_cache_work:
            active_len = max(1, min(cache_capacity, seq_len))
            topk_w = max(1, min(topk_limit, active_len))
            request_cache_work = [(batch * seq_len, batch * seq_len, active_len, topk_w)]
    else:
        max_seq_len = _safe_max_int(seq_lens)
        unknown_length_bound = cache_capacity if cache_layout == "PA_BSND" else seq_len
        active_cache_len_guess = max(max_seq_len // 4, 1) if max_seq_len is not None else unknown_length_bound
        active_len = max(1, min(cache_capacity, active_cache_len_guess))
        topk_w = max(1, min(topk_limit, active_len))
        request_cache_work = [(batch * seq_len, batch * seq_len, active_len, topk_w)]

    score_pair_count = sum(q * active_len for _, q, active_len, _ in request_cache_work)
    prefill_score_pair_count = sum(q * active_len for s, q, active_len, _ in request_cache_work if s == q)
    topk_work = sum(q * topk_w for _, q, _, topk_w in request_cache_work)
    # FIXED: prefill `where(validity_mask, -1, topk_idxs + offset)` is:
    #   1) topk_idxs + offset (1 add)
    #   2) compare(mask, ...) (1 compare)
    #   3) select(-1 or result) (1 select)
    #   ~3 ops per element (was 3, close enough). decode is still 1 add.
    topk_postprocess_gp = sum(q * topk_w * (3 if s == q else 1) for s, q, _, topk_w in request_cache_work)

    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={2})

    # Reference q-side stages between RoPE and the compressor write:
    #   q = rotate_activation(q)            -- elementwise Hadamard-style rotation
    #   fp4_act_quant(q, fp4_block_size, True) -- elementwise blockwise FP4 quant
    # Both are pointwise over the full (batch, seq_len, num_heads, head_dim) q tensor.
    q_elements = batch * seq_len * num_heads * head_dim
    log2_head_dim = max(int(math.log2(max(head_dim, 1))), 1)
    rotate_activation_gp = q_elements * (log2_head_dim + 1)
    # FIXED: fp4_act_quant (kernel.py:129-183) does: reduce_absmax +
    # fast_round_scale (bit ops: log2_ceil + pow2) + clamp + cast + mul.
    # ~5-6 ops/elem (was 1, severely undercounted).
    fp4_act_quant_gp = q_elements * 5
    if q_states.dtype == torch.int8:
        # Query preparation is an explicit producer for the Ascend core.
        rotate_activation_gp = 0
        fp4_act_quant_gp = 0

    # qK score einsum across the active compressed-cache prefix.
    # Request query lengths already sum across the batch (the fallback also
    # uses batch*seq_len). Multiplying by batch again double-counts requests.
    qk_score_mma = num_heads * head_dim * score_pair_count * 2
    score_reduce_gp = num_heads * score_pair_count * 3
    score_elements_total = score_pair_count
    properties.memory_read_bytes += sum(
        active * head_dim * indexer_cache.element_size() for _, _, active, _ in request_cache_work
    )
    if q_states.dtype == torch.int8:
        properties.memory_read_bytes += sum(active * 2 for _, _, active, _ in request_cache_work)
    if tp_world_size > 1 and num_heads > 0:
        all_reduce_score_bytes = score_elements_total * q_states.element_size()
        properties.memory_readwrite_bytes += all_reduce_score_bytes * 2
    # Prefill-only mask-add: applied per-request to its own `query_len_i` rows.
    score_mask_gp = prefill_score_pair_count * 3
    topk_gp = topk_work
    # Postprocess on topk indices: prefill performs `where(mask, -1, topk_idxs + offset)`,
    # decode performs `topk_idxs += offset`.
    _accumulate_compute_ops(
        properties,
        q_states.dtype,
        mma_ops=qk_score_mma,
    )
    _accumulate_compute_ops(
        properties,
        torch.float32 if q_states.dtype == torch.int8 else q_states.dtype,
        gp_ops=(
            rotate_activation_gp + fp4_act_quant_gp + score_reduce_gp + score_mask_gp + topk_gp + topk_postprocess_gp
        ),
    )
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.moe_gating_top_k_hash.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    """Cost of the post-score hash-routing tail.

    The gate matmul and score function are now standalone ops billed by
    their own handlers. This op only covers hash-table expert lookup,
    weight gather from the pre-bias scores, optional normalize and
    route-scale.
    """
    scores = op_invoke_info.args[0]
    top_k = int(op_invoke_info.args[1])
    normalize_weights = bool(op_invoke_info.args[2]) if len(op_invoke_info.args) > 2 else True
    num_experts = int(scores.shape[-1])
    num_tokens = scores.numel() // max(num_experts, 1)
    properties = op_invoke_info.get_memory_access_properties()
    hash_lookup_gp = num_tokens * top_k  # gather from tid2eid table
    weight_gather_gp = num_tokens * top_k  # gather from scores
    normalize_gp = num_tokens * top_k * 2 if normalize_weights else 0  # sum + div
    scale_gp = num_tokens * top_k  # route_scale multiply
    _accumulate_compute_ops(
        properties,
        scores.dtype,
        gp_ops=hash_lookup_gp + weight_gather_gp + normalize_gp + scale_gp,
    )
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.moe_gating_top_k.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    """Cost of the post-score topk routing tail (V4 non-hash MoE).

    Mirrors the hash variant but replaces the hash-table lookup with the
    topk cost (and an optional bias-add prior to topk). Reference path:
    Gate.forward (model.py:572-583) for non-hash layers.
    """
    scores = op_invoke_info.args[0]
    top_k = int(op_invoke_info.args[1])
    normalize_weights = bool(op_invoke_info.args[2]) if len(op_invoke_info.args) > 2 else True
    bias = op_invoke_info.args[4] if len(op_invoke_info.args) > 4 else None
    num_experts = int(scores.shape[-1])
    num_tokens = scores.numel() // max(num_experts, 1)
    properties = op_invoke_info.get_memory_access_properties()
    bias_add_gp = num_tokens * num_experts if bias is not None else 0
    # topk over num_experts: model as O(num_experts) per token (selection net /
    # bitonic sort tail); k is small relative to num_experts.
    topk_gp = num_tokens * num_experts
    weight_gather_gp = num_tokens * top_k  # gather from pre-bias scores
    normalize_gp = num_tokens * top_k * 2 if normalize_weights else 0
    scale_gp = num_tokens * top_k
    _accumulate_compute_ops(
        properties,
        scores.dtype,
        gp_ops=bias_add_gp + topk_gp + weight_gather_gp + normalize_gp + scale_gp,
    )
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.sparse_attn_sharedkv.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    """sparse_attn cost aligned to kernel.py:277-368 (block=64 online softmax)."""

    # args: (q, kv, attn_sink, topk_indices, softmax_scale, head_dim, kv_dependency?)
    def get_arg(index: int, name: str):
        if index < len(op_invoke_info.args):
            return op_invoke_info.args[index]
        value = op_invoke_info.kwargs.get(name)
        if value is None:
            raise ValueError(f"sparse_attn_sharedkv missing required argument {name!r}")
        return value

    q = get_arg(0, "q")
    kv = get_arg(1, "kv")
    attn_sink = get_arg(2, "attn_sink")
    topk_indices = get_arg(3, "topk_indices")
    v_head_dim = int(get_arg(5, "head_dim"))

    # `sparse_attn` pads h<16 to 16 (kernel.py:359-362).
    raw_num_heads = int(q.size(2))
    num_heads = max(raw_num_heads, 16)
    padded_head_delta = num_heads - raw_num_heads
    q_head_dim = int(q.size(3))
    query_tokens = int(q.size(0) * q.size(1))
    sparse_topk = int(topk_indices.shape[-1])
    block = 64
    num_iters = (sparse_topk + block - 1) // block
    padded_topk = num_iters * block
    # Total active context = sum over iters; padded iters still pay full block.
    pipelined_ctx = padded_topk
    context_sum = query_tokens * pipelined_ctx

    # KV payload and topk index traffic are modeled below with sparse-attention
    # gather semantics; exclude them from generic full-tensor input reads.
    exclude_input_ids = {"kv", "topk_indices", "seq_lens", "query_lens"}
    if len(op_invoke_info.args) > 6 or "kv_dependency" in op_invoke_info.kwargs:
        exclude_input_ids.add("kv_dependency")
    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids=exclude_input_ids)
    # Two GEMMs per iter (Q*K^T and S*V), both [h, block]x[block, d].
    mma_ops = context_sum * num_heads * q_head_dim * 2 + context_sum * num_heads * v_head_dim * 2
    # Per-iter scalar work (kernel.py:321-343):
    #   acc_s init + scale + reduce_max + exp(score-max) + reduce_sum +
    #   sum_exp update + acc_o scale + final q/sink tail.
    #   Reduction ops are charged as (block - 1) comparisons/adds per head.
    per_iter_gp = (
        num_heads * block * 2  # acc_s init + acc_s *= scale
        + num_heads * (block - 1) * 2  # reduce_max
        + num_heads  # exp(prev-cur)
        + num_heads * block  # exp(score-max)
        + num_heads * (block - 1) * 2  # reduce_sum
        + num_heads * 2  # sum_exp = sum_exp*scale + scores_sum
        + num_heads * v_head_dim  # acc_o *= scores_scale
    )
    # Final per (batch, query) (kernel.py:345-350): sink exp + divide.
    per_query_gp = num_heads + num_heads * v_head_dim
    gp_ops = query_tokens * (num_iters * per_iter_gp + per_query_gp)

    hif8_kv = is_hif8_op_from_info(op_invoke_info)
    kv_quant_dtype = (
        torch.uint8
        if hif8_kv
        else (op_invoke_info.args[7] if len(op_invoke_info.args) > 7 else op_invoke_info.kwargs.get("kv_quant_dtype"))
    )
    rope_head_dim = (
        op_invoke_info.args[8] if len(op_invoke_info.args) > 8 else op_invoke_info.kwargs.get("rope_head_dim", 0)
    )
    # A5 KV-quantized attention dequantizes KV, then uses BF16 operands
    # with FP32 accumulation. KV storage precision is not Cube precision.
    compute_dtype = torch.bfloat16 if kv_quant_dtype is not None else q.dtype
    _accumulate_compute_ops(properties, compute_dtype, mma_ops=mma_ops)
    _accumulate_compute_ops(properties, torch.float32, gp_ops=gp_ops)
    if kv_quant_dtype is not None:
        quant_width = q_head_dim - rope_head_dim if kv_quant_dtype == torch.float8_e4m3fn else q_head_dim
        # Per gathered shared-KV value: convert to FP32, multiply scale,
        # convert to BF16. Count once for shared K/V, not once per query head.
        # Scale storage/padding are omitted; dequantization arithmetic is not.
        dequant_ops = query_tokens * sparse_topk * quant_width * 3
        _accumulate_compute_ops(properties, torch.float32, gp_ops=dequant_ops)

    # Q/attn_sink padding traffic when the kernel internally pads h<16.
    if padded_head_delta > 0:
        properties.memory_read_bytes += query_tokens * padded_head_delta * q_head_dim * q.element_size()
        properties.memory_read_bytes += padded_head_delta * attn_sink.element_size()
        properties.memory_write_bytes += query_tokens * padded_head_delta * q_head_dim * q.element_size()
    # KV gather: each active idx reads one `d`-wide row; masked slots still
    # consume topk index bandwidth up to the padded block count.
    kv_row_bytes = bytes_of_elements(kv.size(-1), kv.dtype)
    properties.memory_read_bytes += query_tokens * sparse_topk * kv_row_bytes
    properties.memory_read_bytes += query_tokens * padded_topk * 4
    return properties


@register_op_estimator(torch.ops.tensor_cast.compressor.default, None, supports_op_efficiency=True)
@register_op_estimator(torch.ops.tensor_cast.sparse_attn_sharedkv.default, None, supports_op_efficiency=True)
def _estimate_v4_kv(info, device_profile, *, op_efficiency=None):
    if not is_hif8_op_from_info(info):
        return _estimate_default(info, device_profile, op_efficiency=op_efficiency)
    result = _estimate_hif8_kv(info, device_profile, op_efficiency=op_efficiency)
    result.statistics["kv_layout"] = "deepseek_v4_shared"
    if info.func == torch.ops.tensor_cast.compressor.default:
        result.statistics.update(compute_dtype="float32", hif8_mma_source="not_used_fp32_compute")
    return result
