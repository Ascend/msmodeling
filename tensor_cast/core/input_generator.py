# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2025-2026 Huawei Technologies Co.,Ltd.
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

"""
input_generation
"""

import json
import math
import inspect
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module
from numbers import Integral
from pathlib import Path
from typing import Any, Optional

import torch

from ..device import DeviceProfile

from ..layers.attention import AttentionMetadataTensorCast
from ..layers.deepseek_v41 import DeepseekV41SharedAttentionState, EngramHashState, resolve_csa2_layer_role
from ..layers.glm5 import (
    extend_glm5_indexer_types_for_mtp,
    get_glm5_indexer_types,
    glm5_uses_indexshare,
    resolve_glm5_indexer_source_layer,
)
from ..layers.sampler import SamplingMetadata, SpecDecodeMetadata
from ..memory_accounting import CacheMemoryEntry, CacheMemoryInventory, collect_model_cache_memory_entries
from ..model_config import config_has_draft_spec
from ..performance_model import bytes_of_tensor
from ..transformers.utils import get_attention_quant_config, logger
from ..utils import exact_division
from .cache_layout import MXFP8_KV_PAGE_SIZE, mxfp_cache_shapes, owner_local_page_count
from .pcp import (
    PCPBatchLayout,
    UnsupportedPCPConfigurationError,
    build_pcp_batch_metadata,
    project_pcp_prefill_lengths,
)
from .vision_geometry import VISION_IMAGE_BOUNDARY_TOKEN_COUNT


def _configure_pcp_sampling(sampling, attention, model):
    layout = getattr(attention, "pcp_layout", None)
    if layout is None:
        return
    if sampling.spec_decode_metadata is not None:
        raise UnsupportedPCPConfigurationError("PCP speculative verification layout is not implemented")
    output_model = model.stages[-1].model if hasattr(model, "stages") else model
    manager = getattr(output_model, "parallel_group_manager", None)
    pcp_group = getattr(manager, "pcp_group", None)
    if pcp_group is None or pcp_group.world_size != layout.size:
        raise UnsupportedPCPConfigurationError("Output model PCP group does not match the request PCP layout")
    sampling.pcp_attention_metadata = attention
    sampling.pcp_group = pcp_group
    indices = []
    offset = 0
    for length, decode in zip(layout.query_lens, layout.is_decode):
        indices.extend(range(offset, offset + length) if decode else [offset + length - 1])
        offset += length
    sampling.selected_token_indices = torch.tensor(indices, dtype=torch.long, device="meta")


# Qwen2-VL / Qwen3-VL preprocessor_config.json defaults when no local config is available.
_QWEN_VL_DEFAULT_MIN_PIXELS = 65536
_QWEN_VL_DEFAULT_MAX_PIXELS = 16777216
# BailingMM2ImageProcessor pixel budget contract (Ling-3.0-flash-VL). A local
# preprocessor_config.json is authoritative when present; these constants are
# the fail-closed fallback and must never be replaced by the Qwen defaults.
_BAILING_MM2_DEFAULT_MIN_PIXELS = 4096
_BAILING_MM2_DEFAULT_MAX_PIXELS = 4194304
# Bailing V3 VL (Ling-3.0-flash-VL) processor token contract, measured from
# the real BailingMM2 processor tokenizer (not the Qwen vocabulary).
_BAILING_MM2_IMAGE_TOKEN_ID = 157157
_BAILING_MM2_VISION_START_TOKEN_ID = 157158
_BAILING_MM2_VISION_END_TOKEN_ID = 157159
_BAILING_V3_KDA_CONV_STATE_COUNT = 3
_DEFAULT_DRAFT_SLIDING_WINDOW = 2048
# Review (stormchasingg 2026-10-22): a VL model running text-only varlen
# batches fires the missing-geometry warning on every forward. ServingCast
# profiling loops run hundreds to thousands of forwards (e.g. Kimi-K3
# text-only throughput searches), so the warning is rate-limited to once
# per model_id instead of flooding the log.
_VARLEN_TEXT_ONLY_WARNED_MODELS: set[str] = set()


def _is_deepseek_v41_config(config) -> bool:
    """Recognize both the multimodal wrapper and its nested text config."""
    return getattr(config, "model_type", None) in {"deepseek_v41", "deepseek_v41_text"}


def _validate_deepseek_v41_image_chunk(
    model_type: str,
    has_image_input: bool,
    is_decode: bool,
    context_length: int,
) -> None:
    if model_type == "deepseek_v41" and has_image_input and not is_decode and int(context_length) != 0:
        raise ValueError("DeepSeek V4.1 image spans must be fully contained in the first prefill chunk")


@dataclass
class RequestInfo:
    query_len: int
    seq_len: int
    is_decode: bool = True
    context_length: int = 0
    num_input_tokens: int = None
    num_output_tokens: int = None
    concurrency: int = 1
    image_batch_size: int = None
    image_height: int = None
    image_width: int = None
    # Length contract between the serving-side chunk planner and the input
    # generators. ``False`` (default): ``query_len``/``seq_len`` are text-only
    # lengths and the generator adds ``num_image_tokens`` itself. ``True``:
    # the caller (the chunk planner) already folded the image token budget
    # into both lengths, so the generator must NOT add it a second time; the
    # image inputs are still generated so the vision tower runs exactly once
    # on the chunk that carries the image placeholders.
    image_tokens_included: bool = False
    # Per-image geometry for a request that carries heterogeneous images
    # (P1-02). When set it takes precedence over the scalar
    # image_batch_size/image_height/image_width trio, which can only express
    # N identical images.
    images: Optional[tuple] = None
    # CSA2 state belongs to the request/workload lifecycle, not the model
    # object.  Keeping it here prevents concurrent ModelRunner invocations from
    # sharing mutable compressor tails and top-k streams.
    csa2_state: Optional[DeepseekV41SharedAttentionState] = field(default=None, repr=False)
    engram_hash_state: Optional[EngramHashState] = field(default=None, repr=False)


def _build_spec_decode_metadata(
    query_start_loc: torch.Tensor,
    query_lens: torch.Tensor | list[int],
    num_speculative_tokens: int,
) -> SpecDecodeMetadata:
    """Build verify-window metadata for MTP / Dflash speculative decode.

    ``num_speculative_tokens`` is the number of draft/spec positions (excludes bonus).
    Window length is ``num_speculative_tokens + 1`` (specs + one bonus/anchor slot).
    """
    if num_speculative_tokens <= 0:
        raise ValueError("num_speculative_tokens must be positive for spec decode metadata")

    if isinstance(query_lens, torch.Tensor):
        if query_lens.device.type == "meta":
            raise ValueError("query_lens must be a Python list or a materialized tensor for spec decode metadata")
        query_lens_list = query_lens.tolist()
    else:
        query_lens_list = query_lens
    spec_window = num_speculative_tokens + 1
    # Spec decode metadata covers the per-request tail target+bonus verification window.
    # Longer decode query windows may carry earlier rows, but only the tail window participates
    # in lm-head verification/proposal selection.
    logits_indices = []
    query_start = 0

    for query_len in query_lens_list:
        query_len = int(query_len)
        if query_len < spec_window:
            raise ValueError(
                f"Spec decode query length must be at least num_speculative_tokens + 1 ({spec_window}), got {query_len}"
            )
        tail_start = query_start + query_len - spec_window
        tail_rows = list(range(tail_start, tail_start + spec_window))

        logits_indices.extend(tail_rows)
        query_start += query_len

    metadata_device = query_start_loc.device
    return SpecDecodeMetadata(
        logits_indices=torch.tensor(logits_indices, dtype=torch.long, device=metadata_device),
        num_active_requests=len(query_lens_list),
        num_speculative_tokens=num_speculative_tokens,
    )


def _mtp_token_count(model_config):
    mtp = getattr(model_config, "mtp_config", None)
    return getattr(mtp, "speculative_token_count", mtp.num_mtp_layers) if mtp else 0


def generate_inputs(model, requests: list[RequestInfo], block_size: int = 128):
    # TODO merge generate_inputs and generate_inputs_varlen
    # for now, unify the function signatures, Firstly.
    request = requests[0]
    concurrency = request.concurrency
    seq_len = request.seq_len
    query_len = request.query_len
    is_decode = request.is_decode
    image_kwargs = {}
    num_image_tokens = 0
    # Match the varlen entry so cached-prefix tokens count as previous context.
    context_length = request.context_length or max(seq_len - query_len, 0)
    if model.is_vl_model:
        has_image_input = (
            bool(request.images)
            if request.images is not None
            else all(
                value is not None for value in (request.image_batch_size, request.image_height, request.image_width)
            )
        )
        _validate_deepseek_v41_image_chunk(
            model.model_config.hf_config.model_type,
            has_image_input,
            is_decode,
            context_length,
        )
        if request.images is not None:
            if any(
                value is not None for value in (request.image_batch_size, request.image_height, request.image_width)
            ):
                raise ValueError(
                    "request carries both per-image 'images' and the scalar "
                    "image_batch_size/image_height/image_width; use one representation"
                )
            # ``groups`` is per request, so the template must be listed once per
            # request of this forward: the scalar path replicates the image block
            # ``batch_size`` times and the language sequence expands for every
            # request, so a single group would under-generate the visual input
            # (review: zhenyu_zhang F2).
            # The language batch of this rank holds ceil(concurrency / DP)
            # requests, so the image groups must use the same per-rank count:
            # replicating by the global concurrency over-generates images under
            # DP>1 (review: zhenyu_zhang).
            parallel_config = getattr(model.model_config, "parallel_config", None)
            dp_size = max(1, int(getattr(parallel_config, "data_parallel_size", 1) or 1))
            per_rank_requests = max(1, (int(concurrency) + dp_size - 1) // dp_size)
            image_kwargs = generate_image_inputs_for_specs(
                model,
                [tuple(request.images)] * per_rank_requests,
                per_rank_requests,
            )
        else:
            image_kwargs = generate_image_inputs(
                model,
                request.image_batch_size,
                request.image_height,
                request.image_width,
                concurrency,
            )
        # Length contract: the scalar generator returns the per-request token
        # count while ``pixel_values`` covers the whole batch. The per-spec
        # generator is told about every request, so its ``num_image_tokens`` is
        # the batch total -- feeding that into seq/query would inflate the
        # request length by ``concurrency`` (review: stormchasingg). Use the
        # per-request share, exactly like the varlen path does.
        per_request_tokens = image_kwargs.pop("per_request_image_tokens", None) or []
        if per_request_tokens:
            num_image_tokens = int(per_request_tokens[0])
            if any(int(value) != num_image_tokens for value in per_request_tokens):
                raise ValueError(
                    "uniform multimodal forward received requests with different image "
                    f"token budgets: {per_request_tokens}"
                )
            image_kwargs.pop("num_image_tokens", None)
        else:
            num_image_tokens = image_kwargs.pop("num_image_tokens", 0)
        # per-image geometry and provenance are input-generation
        # metadata, not model forward inputs.
        image_kwargs.pop("per_image", None)
        image_kwargs.pop("image_resize_source", None)
        if not request.image_tokens_included:
            # Length contract: only add the image token budget when the caller
            # passed text-only lengths (see RequestInfo.image_tokens_included).
            # The chunk planner passes lengths that already include the budget.
            seq_len += num_image_tokens
        if is_decode:
            # In the decode phase, the image input is removed, but the image token needs to be added to content_length
            image_kwargs = {}
            if not request.image_tokens_included:
                context_length += num_image_tokens
        elif not request.image_tokens_included:
            query_len += num_image_tokens
    else:
        if request.image_batch_size is not None or request.image_height is not None or request.image_width is not None:
            logger.warning("For non-VL models, the parameter input of the image is ignored")
    model_config = model.model_config
    num_mtp_tokens = _mtp_token_count(model_config)
    draft_block = int(model_config.draft_block_size()) if config_has_draft_spec(model_config) else 0
    # SpecDecodeMetadata uses specs+bonus window aligned with existing Sampler.
    # DSpark sample_from_anchor=True semantically proposes B tokens, but verify window
    # remains query_len=B; keep B-1 speculative slots as the DFlash-compatible engineering
    # approximation (RFC 3.4.5). Fold still clamps acceptance to B for DSpark.
    dflash_spec_tokens = max(draft_block - 1, 0)
    parallel_config = model_config.parallel_config
    batch_size = (concurrency + parallel_config.data_parallel_size - 1) // parallel_config.data_parallel_size

    pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
    pcp_metadata = {}
    if pcp_size > 1 and model_config.hf_config.model_type in ("kimi_k3", "kimi_k31"):
        if is_decode:
            raise UnsupportedPCPConfigurationError("Kimi K3/K3.1 PCP > 1 supports pure Prefill only")
        layout = PCPBatchLayout((query_len,) * batch_size, (seq_len,) * batch_size, (is_decode,) * batch_size, pcp_size)
        query_len = layout.local_lens[0]
        seq_len = max(seq_len, context_length + query_len)
        pcp_metadata = layout.metadata()
    elif pcp_size > 1 and not is_decode:
        # The cached prefix is history, not new tokens: it stays unsharded and
        # ``start_pos`` keeps pointing at the end of the prefix, while only the
        # new token block is DualChunkSwap-projected.
        query_len, seq_len, context_length = project_pcp_prefill_lengths(
            query_len,
            seq_len,
            context_length,
            pcp_size,
        )
        pcp_metadata = build_pcp_batch_metadata(
            [query_len] * batch_size,
            [seq_len] * batch_size,
            pcp_size,
            [context_length] * batch_size,
        )

    speculative_tail = max(num_mtp_tokens, dflash_spec_tokens) + 1
    max_context_length = seq_len + speculative_tail

    # Paged attention parameters (can be adjusted)
    num_blocks = (
        max_context_length * batch_size + block_size - 1
    ) // block_size  # Total number of blocks available in the KV cache

    # Prepare Attention Metadata for Paged Attention
    # `query_start_loc` indicates the start of each query in the concatenated input tensor.
    # Shape: [num_queries + 1] -> e.g., [0, 50, 100, 150] for 3 queries of length 50.
    query_start_loc = torch.arange(0, (batch_size + 1) * query_len, query_len, dtype=torch.long)

    # `seq_lens` is the total length (context + new tokens) for each sequence in the batch.
    seq_lens = torch.empty(batch_size, dtype=torch.long)
    seq_lens.fill_(seq_len)

    query_lens = torch.empty(batch_size, dtype=torch.long)
    query_lens.fill_(query_len)

    # `block_tables` map logical sequence blocks to physical blocks in the KV cache.
    max_num_blocks_per_seq = (seq_len + block_size - 1) // block_size

    block_table_tensor = torch.empty((batch_size, max_num_blocks_per_seq), dtype=torch.long, device="meta")

    slot_mapping = torch.empty((batch_size * query_len,), dtype=torch.long, device="meta")
    compressed_slot_mapping = torch.empty((batch_size * query_len,), dtype=torch.long, device="meta")

    attn_meta = AttentionMetadataTensorCast(
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        query_lens=query_lens,
        seq_lens_values=[seq_len] * batch_size,
        query_lens_values=[query_len] * batch_size,
        is_decode_values=[is_decode] * batch_size,
        num_spec=max(speculative_tail - 1, 0),
        block_table_tensor=block_table_tensor,
        slot_mapping=slot_mapping,
        max_total_seq_len=int(seq_len),
        start_pos=int(context_length),
        compressed_slot_mapping=compressed_slot_mapping,
        **pcp_metadata,
    )

    # The total number of new tokens to be processed in this batch, concatenated.
    # Note: Padding for TP/EP alignment has been moved to MoE layers
    # (see FusedMoETensorCast.forward() and ParallelMoELayer.forward())
    # to avoid inflating token counts for non-MoE operations.
    # This matches vLLM's behavior where scheduler handles global alignment
    # and grouped_matmul handles per-expert alignment internally.
    num_tokens = batch_size * query_len
    input_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
    position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
    if model.model_config.hf_config.model_type == "deepseek_v41" and "pixel_values" in image_kwargs:
        image_kwargs["image_token_types"] = torch.empty_like(input_ids, dtype=torch.int8)
        image_kwargs["image_token_mask"] = torch.empty_like(input_ids, dtype=torch.bool)
    # total_kv_tokens mirrors the numerator behind num_blocks (max_context_length
    # per request, summed over the batch); V4 sizing compresses this footprint.
    total_kv_tokens = max_context_length * batch_size
    # Decode Context Parallel stores only ``1 / dcp`` of each sequence's tokens on
    # a card, so where that shard is a real per-card saving the KV footprint (the
    # ``num_blocks`` sizing the physical cache tensors) shrinks accordingly. Per-token
    # cost is unaffected (both the tensor bytes and the ``num_blocks`` denominator
    # scale together inside ``_get_kv_cache_info``). The factor is layout-dependent
    # (``dcp`` for MLA, TP-replication-capped for GQA, 1 for SFA); see
    # ``dcp_kv_token_capacity_factor``.
    kv_num_blocks = dcp_sharded_num_blocks(model, num_blocks)
    kv_cache_by_layers, kv_cache_per_token = _get_kv_cache_info(
        model,
        kv_num_blocks,
        block_size,
        batch_size,
        total_kv_tokens,
        [seq_len] * batch_size,
        speculative_tail,
        num_blocks,
    )
    _set_mxfp_qfa_inputs(model, attn_meta, kv_cache_by_layers)
    compressed_cache_by_source, compressed_scale_cache_by_source, compressed_cache_per_token = (
        _get_deepseek_v41_compressed_cache_info(model, block_size, batch_size, total_kv_tokens)
    )
    sampling_metadata = SamplingMetadata(
        query_start_loc=attn_meta.query_start_loc,
    )
    # Short decode windows cannot form the target+bonus verification window; omit spec metadata
    # so downstream lm-head and sampler logic uses ordinary decode selection for that step.
    # Fixed-shape generation uses one request template expanded by concurrency, so query_len is uniform.
    # MTP and Dflash both use SpecDecodeMetadata so Sampler emits verify ArgMax as
    # [1,V]→[1] (bonus) + [S,V]→[S] (speculative), matching NPU DFlash / MTP traces.
    if is_decode and num_mtp_tokens > 0 and query_len >= num_mtp_tokens + 1:
        sampling_metadata.spec_decode_metadata = _build_spec_decode_metadata(
            attn_meta.query_start_loc,
            [query_len] * batch_size,
            num_mtp_tokens,
        )
    elif is_decode and dflash_spec_tokens > 0 and query_len >= draft_block:
        sampling_metadata.spec_decode_metadata = _build_spec_decode_metadata(
            attn_meta.query_start_loc,
            [query_len] * batch_size,
            dflash_spec_tokens,
        )
    if is_decode:
        # do not prune logits
        sampling_metadata.selected_token_indices = None
    else:
        sampling_metadata.selected_token_indices = torch.arange(
            query_len - 1, batch_size * query_len, query_len, device="meta"
        )

    _configure_pcp_sampling(sampling_metadata, attn_meta, model)
    kwargs = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "attention_meta": attn_meta,
        "kv_cache_by_layers": kv_cache_by_layers,
        "kv_cache_per_token": kv_cache_per_token,
        "kv_cache_excluded_layer_indices": kv_cache_excluded_layer_indices(model),
        "sampling_metadata": sampling_metadata,
    }
    if _is_deepseek_v41_config(model.model_config.hf_config):
        kwargs["csa2_state"] = _get_deepseek_v41_state(model, requests)
        if is_decode:
            _seed_deepseek_v41_draft_windows(model, kwargs["csa2_state"], batch_size)
        kwargs["engram_hash_state"] = _get_deepseek_v41_engram_state(model, requests)
        kwargs["engram_token_ids"] = torch.empty_like(input_ids)
        if "image_token_mask" in image_kwargs:
            kwargs["engram_token_mask"] = torch.empty_like(input_ids, dtype=torch.bool)
        kwargs["csa2_cache_ownership"] = _get_deepseek_v41_cache_ownership(model)
        kwargs["compressed_kv_cache_by_source"] = compressed_cache_by_source
        kwargs["compressed_kv_scale_cache_by_source"] = compressed_scale_cache_by_source
        kwargs["compressed_kv_cache_per_token"] = compressed_cache_per_token

    sparse_attention_indexer_cache = get_sparse_attention_indexer_cache_info(
        model, num_blocks, block_size, batch_size, total_kv_tokens, [seq_len + speculative_tail] * batch_size
    )
    kwargs.update(sparse_attention_indexer_cache)

    if model.model_config.hf_config.model_type in (
        "qwen3_next",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen4_exp",
    ):
        cache_position = torch.arange(context_length, context_length + num_tokens, dtype=torch.long, device="cpu")
        cache_position.tensor_cast_query_lens = tuple(query_len for _ in range(batch_size))
        cache_position.tensor_cast_is_decode = tuple(is_decode for _ in range(batch_size))
        cache_position.tensor_cast_has_previous_state = context_length > 0
        cache_position.tensor_cast_base_decode_query_len = 1 if is_decode and num_mtp_tokens > 0 else query_len
        cache_position.tensor_cast_num_mtp_tokens = num_mtp_tokens
        cache_position.tensor_cast_effective_decode_steps = query_len if is_decode else 0
        kwargs["cache_position"] = cache_position
    kwargs.update(image_kwargs)
    return kwargs


def resize_image(
    model_id,
    model_type,
    image_height,
    image_width,
    patch_size,
    merge_size,
    temporal_patch_size,
):
    factor = patch_size * merge_size

    def build_qwen_resize_params():
        min_pixels, max_pixels = _load_qwen_vl_pixel_limits(model_id)
        return {
            "height": image_height,
            "width": image_width,
            "factor": factor,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
        }

    def build_bailing_resize_params():
        # Bailing MM2 never falls back to the Qwen pixel budget; see
        # _load_bailing_vl_pixel_limits for the fail-closed contract.
        min_pixels, max_pixels, _source = _load_bailing_vl_pixel_limits(model_id)
        return {
            "height": image_height,
            "width": image_width,
            "factor": factor,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
        }

    def build_minimax_resize_params():
        # Official MiniMax image_processor.py: 28-aligned, at most 672**2 pixels.
        return {
            "height": image_height,
            "width": image_width,
            "factor": factor,
            "min_pixels": 4 * 28 * 28,
            "max_pixels": 672 * 672,
        }

    def build_glm_resize_params():
        return {
            "height": image_height,
            "width": image_width,
            "factor": factor,
            "num_frames": temporal_patch_size,
            "temporal_factor": temporal_patch_size,
        }

    resize_specs = {
        "minimax_m3_vl": (
            "transformers.models.minimax_m3_vl.image_processing_minimax_m3_vl",
            build_minimax_resize_params,
        ),
        "glm4v": (
            "transformers.models.glm4v.image_processing_glm4v",
            build_glm_resize_params,
        ),
        "glm4v_moe": (
            "transformers.models.glm4v.image_processing_glm4v",
            build_glm_resize_params,
        ),
        "glm5_next": (
            "transformers.models.glm5_next.image_processing_glm5_next",
            build_glm_resize_params,
        ),
        "qwen3_vl": (
            "transformers.models.qwen2_vl.image_processing_qwen2_vl",
            build_qwen_resize_params,
        ),
        "qwen3_vl_moe": (
            "transformers.models.qwen2_vl.image_processing_qwen2_vl",
            build_qwen_resize_params,
        ),
        "bailing_moe_v3_vl": (
            "transformers.models.qwen2_vl.image_processing_qwen2_vl",
            build_bailing_resize_params,
        ),
    }

    module_path, params_builder = resize_specs.get(model_type, resize_specs["qwen3_vl"])
    smart_resize = import_module(module_path).smart_resize
    return smart_resize(**params_builder())


def _read_preprocessor_config(path: Path):
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        logger.debug("Failed to read preprocessor config from %s.", path, exc_info=True)
        return None


def _resolve_local_preprocessor_config(model_id: str) -> Path | None:
    model_path = Path(model_id)
    if model_path.is_dir():
        config_path = model_path / "preprocessor_config.json"
        if config_path.is_file():
            return config_path

    try:
        from transformers.utils import cached_file

        cached_path = cached_file(model_id, "preprocessor_config.json", local_files_only=True)
        if cached_path:
            return Path(cached_path)
    except Exception:
        logger.debug(
            "No local cached preprocessor_config.json for model_id=%s.",
            model_id,
            exc_info=True,
        )
    return None


def _extract_pixel_limits(config: dict | None):
    if not config:
        return None, None
    size = config.get("size")
    if isinstance(size, Mapping):
        min_pixels = size.get("shortest_edge") or size.get("min_pixels")
        max_pixels = size.get("longest_edge") or size.get("max_pixels")
        if min_pixels is not None and max_pixels is not None:
            return min_pixels, max_pixels
    min_pixels = config.get("min_pixels") or config.get("shortest_edge")
    max_pixels = config.get("max_pixels") or config.get("longest_edge")
    return min_pixels, max_pixels


def _load_qwen_vl_pixel_limits(model_id: str) -> tuple[int, int]:
    min_pixels, max_pixels = _load_preprocessor_pixel_limits(model_id)
    if min_pixels is not None and max_pixels is not None:
        return min_pixels, max_pixels
    logger.info(
        "Using Qwen VL default pixel limits for model_id=%s (no local preprocessor_config.json).",
        model_id,
    )
    return _QWEN_VL_DEFAULT_MIN_PIXELS, _QWEN_VL_DEFAULT_MAX_PIXELS


@lru_cache(maxsize=128)
def _load_bailing_vl_pixel_limits(model_id: str) -> tuple[int, int, str]:
    """Return ``(min_pixels, max_pixels, source)`` for the Bailing MM2 budget.

    The BailingMM2ImageProcessor budget is the authoritative geometry
    contract for ``bailing_moe_v3_vl``.  Unlike the Qwen path this never
    falls back to Qwen defaults: when no local preprocessor_config.json
    carries the budget, the Bailing contract constants are kept and the
    miss is logged as a warning so simulation results can record which
    budget was used.
    """
    min_pixels, max_pixels = _load_preprocessor_pixel_limits(model_id)
    if min_pixels is not None and max_pixels is not None:
        return min_pixels, max_pixels, "processor"
    logger.warning(
        "No preprocessor_config.json for model_id=%s; using the Bailing MM2 "
        "default pixel budget (min=%d, max=%d) instead of the processor values.",
        model_id,
        _BAILING_MM2_DEFAULT_MIN_PIXELS,
        _BAILING_MM2_DEFAULT_MAX_PIXELS,
    )
    return (
        _BAILING_MM2_DEFAULT_MIN_PIXELS,
        _BAILING_MM2_DEFAULT_MAX_PIXELS,
        "default",
    )


@lru_cache(maxsize=128)
def _load_preprocessor_pixel_limits(model_id: str):
    """
    Load image pixel limits from a local HF processor config.
    """
    if not model_id:
        logger.warning("model_id is empty; Qwen VL resize will use built-in default pixel limits.")
        return None, None

    local_config = _resolve_local_preprocessor_config(model_id)
    if local_config is not None:
        min_pixels, max_pixels = _extract_pixel_limits(_read_preprocessor_config(local_config))
        if min_pixels is not None and max_pixels is not None:
            return min_pixels, max_pixels

    try:
        from transformers import AutoImageProcessor  # pylint: disable=no-name-in-module

        image_processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
        size = getattr(image_processor, "size", None)
        if size is None or not isinstance(size, Mapping):
            return None, None
        min_pixels = size.get("shortest_edge")
        max_pixels = size.get("longest_edge")
        return min_pixels, max_pixels
    except Exception:
        logger.debug(
            "No local image processor for model_id=%s; Qwen VL resize may use built-in defaults.",
            model_id,
            exc_info=True,
        )
        return None, None


def resolve_multimodal_token_budget(model, image_batch_size, image_height, image_width) -> int:
    """Return the per-request language-side token budget of the image inputs.

    This is the pure-geometry half of ``generate_image_inputs`` (resize +
    patch grid + placeholder contract) so callers that only need the token
    count (for example the serving-side chunk planner) do not have to build
    the meta tensors first. Any missing geometry returns 0 (no image input).
    """
    if image_batch_size is None or image_height is None or image_width is None:
        return 0
    hf_config = model.model_config.hf_config
    vision_config = hf_config.vision_config
    model_type = hf_config.model_type
    if model_type == "deepseek_v41":
        # Model-specific budget: DeepSeek V4.1's vision config has no
        # spatial_merge_size/temporal_patch_size (it uses downsample_ratio
        # and its own resize rules), so the generic Qwen-style formula below
        # cannot resolve it. Reuse the same grid/span formula as the
        # dedicated generator so the planner budget and the generator stay
        # consistent (review: zhangzhenyu round 6).
        vit_h, vit_w, llm_h, llm_w = _deepseek_v41_image_grid(image_height, image_width, vision_config)
        image_span_tokens = llm_h * (llm_w + 1) + VISION_IMAGE_BOUNDARY_TOKEN_COUNT
        return image_batch_size * image_span_tokens
    if model_type == "step5_vl":
        # Model-specific budget: Step5's dedicated generator has no
        # spatial_merge_size/temporal_patch_size fields — it divides the
        # patch grid by two stride-2 downsamplers ((grid + 3) // 4 per axis)
        # instead of a 2x2 merge, so the generic Qwen-style formula below
        # would differ by up to 4x and silently skew the chunk-plan budget
        # (review: zhenghaojie). Reuse the generator's exact formula so the
        # planner budget and the generator stay consistent.
        patch = vision_config.patch_size
        if not isinstance(patch, int) or patch <= 0:
            raise ValueError(f"Step5 vision_config.patch_size must be a positive integer, got {patch!r}")
        if image_height % patch or image_width % patch:
            # Same pre-check as _generate_step5_image_inputs: the budget and
            # the generator must both accept or both reject a geometry — a
            # silent floor division here would still diverge from the
            # generator's hard raise on the last row/column (review:
            # AvadaKedavrua).
            raise ValueError("Step5 image dimensions must be multiples of the vision patch size")
        grid_h, grid_w = image_height // patch, image_width // patch
        image_span_tokens = ((grid_h + 3) // 4) * ((grid_w + 3) // 4) + VISION_IMAGE_BOUNDARY_TOKEN_COUNT
        return image_batch_size * image_span_tokens
    patch_size = vision_config.patch_size
    merge_size = vision_config.spatial_merge_size or 2
    temporal_patch_size = vision_config.temporal_patch_size or 2
    model_id = getattr(model, "model_id", "")
    # No explicit _load_bailing_vl_pixel_limits call here: resize_image ->
    # build_bailing_resize_params already resolves the Bailing pixel budget
    # (lru_cache keeps the missing-config warning to one log), so calling it
    # here would only duplicate the lookup.
    resized_height, resized_width = resize_image(
        model_id,
        model_type,
        image_height,
        image_width,
        patch_size=patch_size,
        merge_size=merge_size,
        temporal_patch_size=temporal_patch_size,
    )
    # For images grid_t is 1. Keep the formula aligned with
    # generate_image_inputs (grid_t * grid_h * grid_w) so a future video
    # path (grid_t > 1) cannot silently diverge between the planner budget
    # and the generator.
    grid_t = 1
    grid_h, grid_w = resized_height // patch_size, resized_width // patch_size
    patch_rows = grid_t * grid_h * grid_w
    merge_length = merge_size**2
    return image_batch_size * (patch_rows // merge_length + VISION_IMAGE_BOUNDARY_TOKEN_COUNT)


_IMAGE_TEMPLATE_CACHE: dict[tuple[int, int, str], dict] = {}


def _single_image_template(model, height: int, width: int) -> dict:
    """Geometry/forward inputs for exactly one image of ``height x width``.

    Reuses ``generate_image_inputs`` with ``image_batch_size=1`` so the token
    formula (``patch_tokens // merge_length + VISION_IMAGE_BOUNDARY_TOKEN_COUNT``)
    and the pixel-budget fail-closed behaviour keep a single implementation.
    ``pixel_values`` is built on the meta device, so caching is cheap.
    """
    # Same key scope as ``serving_cast.service.multimodal.resolve_image_geometry``:
    # the model instance identity matters because two processes can load two
    # configs with the same model_id (review: stormchasingg).
    key = (
        height,
        width,
        getattr(model, "model_id", "") or "",
        id(getattr(model, "model_config", None)),
    )
    template = _IMAGE_TEMPLATE_CACHE.get(key)
    if template is None:
        template = generate_image_inputs(model, 1, height, width, 1, concurrency_is_per_rank=True)
        if not template:
            raise ValueError(f"model reports no image input support but a {height}x{width} image was requested")
        _IMAGE_TEMPLATE_CACHE[key] = template
    return template


def reset_image_template_cache() -> None:
    """Drop the per-size template cache (tests and multi-model processes)."""
    _IMAGE_TEMPLATE_CACHE.clear()


def generate_image_inputs_for_specs(model, groups, concurrency: int) -> dict:
    """Build multimodal inputs for a batch whose images may differ per request.

    ``groups`` is a per-request sequence of ``ImageSpec`` (``vision_geometry``);
    an empty group means a text-only request. Images are flattened in request
    order, matching the layout ``generate_image_inputs`` produces for N identical
    images: ``pixel_values`` concatenates every image's patches and
    ``image_grid_thw`` carries one row per image.
    """
    from tensor_cast.core.vision_geometry import flatten_image_specs

    if not groups:
        return {}
    if not flatten_image_specs(groups):
        return {}
    hf_config = model.model_config.hf_config
    if hf_config.model_type == "deepseek_v41":
        raise ValueError(
            "per-request heterogeneous images are not supported for deepseek_v41; "
            "keep the scalar image_batch_size/image_height/image_width inputs uniform"
        )

    pixel_values = []
    image_grid_thw = []
    per_image = []
    per_request_tokens = []
    span_offset = 0
    for group in groups:
        row_tokens = 0
        for spec in group:
            template = _single_image_template(model, spec.height, spec.width)
            entry = (template.get("per_image") or [{}])[0]
            pixel_values.append(template["pixel_values"])
            image_grid_thw.append(template["image_grid_thw"])
            token_count = int(template.get("num_image_tokens", 0))
            per_image.append(
                {
                    "height": spec.height,
                    "width": spec.width,
                    "image_id": spec.image_id,
                    "grid_thw": list(entry.get("grid_thw", (1, 0, 0))),
                    "patch_rows": int(entry.get("patch_rows", 0)),
                    "merged_rows": int(entry.get("merged_rows", 0)),
                    "placeholder_len": int(entry.get("placeholder_len", token_count)),
                    "num_image_tokens": token_count,
                    "text_offset": span_offset,
                }
            )
            span_offset += int(entry.get("placeholder_len", token_count))
            row_tokens += token_count
        per_request_tokens.append(row_tokens)

    packed_grid = torch.cat(image_grid_thw, dim=0)
    if hf_config.model_type == "minimax_m3_vl":
        packed_grid._minimax_patch_lengths = tuple(item["patch_rows"] for item in per_image)
    return {
        "pixel_values": torch.cat(pixel_values, dim=0),
        "image_grid_thw": packed_grid,
        # Total across the batch; per-request totals travel in
        # ``per_request_image_tokens`` so each row can grow by its own amount.
        "num_image_tokens": sum(per_request_tokens),
        "per_request_image_tokens": per_request_tokens,
        "per_image": per_image,
    }


def generate_image_inputs(
    model,
    image_batch_size,
    image_height,
    image_width,
    concurrency,
    concurrency_is_per_rank=False,
):
    """Generate the multimodal forward inputs.

    Args:
        concurrency: the request count the image inputs are generated for.
            The uniform path passes the *global* concurrency and this helper
            shrinks it to the per-DP-rank share (the only place the DP
            division happens). Callers that already hold the per-rank
            request list (the varlen path) must pass
            ``concurrency_is_per_rank=True`` to avoid dividing twice.
        concurrency_is_per_rank: ``concurrency`` is already the per-rank
            request count; skip the DP division.
    """
    if image_batch_size is None or image_height is None or image_width is None:
        logger.info("Vision-language model is running without image input; skip the visual encoder.")
        return {}
    hf_config = model.model_config.hf_config
    vision_config = hf_config.vision_config
    if hf_config.model_type == "deepseek_v41":
        return _generate_deepseek_v41_image_inputs(
            model,
            image_batch_size,
            image_height,
            image_width,
            concurrency,
            concurrency_is_per_rank=concurrency_is_per_rank,
        )
    if hf_config.model_type == "step5_vl":
        return _generate_step5_image_inputs(
            model,
            image_batch_size,
            image_height,
            image_width,
            concurrency,
        )
    patch_size = vision_config.patch_size
    merge_size = vision_config.spatial_merge_size or 2
    # Rescales the image
    temporal_patch_size = vision_config.temporal_patch_size or 2
    model_type = hf_config.model_type
    model_id = getattr(model, "model_id", "")
    resize_source = None
    if model_type == "bailing_moe_v3_vl":
        # P0-01 provenance: resolve the budget before resize_image so the
        # missing-config warning fires once (lru_cache) and the source is
        # recorded even when the resized geometry is reused. The debug line
        # makes the provenance visible in actual run logs, not only in the
        # returned metadata (review: Hudingyi).
        _source = _load_bailing_vl_pixel_limits(model_id)
        resize_source = _source[2]
        logger.debug(
            "Bailing VL pixel budget source=%s (model_id=%s).",
            resize_source,
            model_id,
        )
    resized_height, resized_width = resize_image(
        model_id,
        model_type,
        image_height,
        image_width,
        patch_size=patch_size,
        merge_size=merge_size,
        temporal_patch_size=temporal_patch_size,
    )

    # For images, the value of grid_t is 1.
    grid_t = 1
    grid_h, grid_w = resized_height // patch_size, resized_width // patch_size
    patch_rows = grid_t * grid_h * grid_w
    merge_length = merge_size**2
    image_grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long).expand(image_batch_size, 3)
    channel = getattr(vision_config, "in_channels", None) or getattr(vision_config, "num_channels", 3)
    hidden_dim = channel * temporal_patch_size * patch_size * patch_size
    tokens = patch_rows
    pixel_values = torch.empty(
        image_batch_size * tokens,
        hidden_dim,
        dtype=model.model_config.dtype,
        device="meta",
    )
    # Calculate the token embedded in the text.
    num_image_tokens = image_batch_size * (tokens // merge_length + VISION_IMAGE_BOUNDARY_TOKEN_COUNT)
    # Per-image span with a running text_offset (review: Hudingyi): the i-th
    # image's placeholder span starts after the spans of images 0..i-1, so
    # multi-image placeholder localization uses cumulative offsets instead
    # of a constant 0 that would misplace every image but the first.
    per_image = []
    span_offset = 0
    for _ in range(image_batch_size):
        placeholder_len = tokens // merge_length + VISION_IMAGE_BOUNDARY_TOKEN_COUNT
        per_image.append(
            {
                "grid_thw": [grid_t, grid_h, grid_w],
                "patch_rows": patch_rows,
                "merged_rows": tokens // merge_length,
                "placeholder_len": placeholder_len,
                "text_offset": span_offset,
            }
        )
        span_offset += placeholder_len
    # P0-02 build-time invariant: cross-field consistency of the per-image
    # span against the projector-facing merged rows, the total
    # ``num_image_tokens`` budget, and the placeholder layout. The three
    # quantities are computed on independent paths, so this catches drift
    # between them (the historical sum-form invariant was near-tautological
    # because smart_resize aligns the grid; review: Hudingyi).
    for index, item in enumerate(per_image):
        if item["placeholder_len"] != item["merged_rows"] + VISION_IMAGE_BOUNDARY_TOKEN_COUNT:
            raise ValueError(
                "Bailing VL per-image placeholder invariant violated: placeholder_len="
                f"{item['placeholder_len']} != merged_rows+{VISION_IMAGE_BOUNDARY_TOKEN_COUNT}="
                f"{item['merged_rows'] + VISION_IMAGE_BOUNDARY_TOKEN_COUNT} at image {index}"
            )
        if item["merged_rows"] != item["patch_rows"] // merge_length:
            raise ValueError(
                "Bailing VL per-image geometry invariant violated: merged_rows="
                f"{item['merged_rows']} != patch_rows//merge_size**2="
                f"{item['patch_rows'] // merge_length} at image {index}"
            )
    if sum(item["placeholder_len"] for item in per_image) != num_image_tokens:
        raise ValueError(
            "Bailing VL total placeholder invariant violated: "
            f"sum(placeholder_len)={sum(item['placeholder_len'] for item in per_image)} "
            f"!= num_image_tokens={num_image_tokens} "
            f"(grid={image_grid_thw.tolist()}, merge_size={merge_size}, "
            f"image_batch_size={image_batch_size})"
        )
    parallel_config = model.model_config.parallel_config
    if concurrency_is_per_rank:
        # The caller already shrank the global concurrency to this rank's
        # request list; dividing again would under-generate the images.
        batch_size = concurrency
    else:
        batch_size = (concurrency + parallel_config.data_parallel_size - 1) // parallel_config.data_parallel_size
    pixel_values = pixel_values.repeat(batch_size, 1)
    image_grid_thw = image_grid_thw.repeat(batch_size, 1)
    if hf_config.model_type == "minimax_m3_vl":
        image_grid_thw._minimax_patch_lengths = (patch_rows,) * image_grid_thw.shape[0]
    return {
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "num_image_tokens": num_image_tokens,
        "per_image": per_image,
        "image_resize_source": resize_source,
    }


def _resolve_sparse_attention_kv_cache_width(model, attention_layer=None) -> int:
    """Resolve the per-token KV cache width for sparse-attention wrappers.

    This path covers standard MLA-like wrappers as well as V4's custom shared-KV
    sparse attention wrapper. Prefer runtime layer attributes when available,
    then fall back to the legacy DeepSeek MLA width formula.

    Args:
        model: The model wrapper.
        attention_layer: The attention layer instance, or None if decoder layers
            cannot be resolved. When None, falls back to
            ``model.text_config.kv_lora_rank + model.text_config.qk_rope_head_dim``.

    Returns:
        The per-token KV cache width in bytes.
    """
    if attention_layer is not None:
        for attr in ("_head_dim", "head_dim"):
            width = getattr(attention_layer, attr, None)
            if width is not None:
                return int(width)
    return int(model.text_config.kv_lora_rank + model.text_config.qk_rope_head_dim)


def _is_integral_non_bool(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _resolve_sparse_attention_indexer_cache_width(model, attention_layer) -> int | None:
    """Resolve the auxiliary indexer cache width for sparse-attention wrappers.

    For V4 ratio=4 layers this picks up the dedicated indexer-local head width
    (`index_head_dim`), which is intentionally different from the main KV cache
    width (`head_dim`).
    """
    for attr in ("indexer_cache_width", "_index_head_dim", "indexer_head_dim"):
        width = getattr(attention_layer, attr, None)
        if _is_integral_non_bool(width):
            return int(width)

    indexer = getattr(attention_layer, "indexer", None)
    if indexer is not None:
        width = getattr(indexer, "head_dim", None)
        if _is_integral_non_bool(width):
            return int(width)

    width = getattr(model.text_config, "index_head_dim", None)
    if _is_integral_non_bool(width):
        return int(width)
    return None


def _layer_uses_sparse_attention_indexer(attention_layer) -> bool:
    is_sparse_layer = getattr(attention_layer, "is_sparse_layer", None)
    if isinstance(is_sparse_layer, bool):
        return is_sparse_layer
    use_indexer = getattr(attention_layer, "use_indexer", None)
    if isinstance(use_indexer, bool):
        return use_indexer
    return getattr(attention_layer, "indexer", None) is not None


def _resolve_decoder_attention_layer(layer, preserve_attention_wrapper: bool = False):
    """Resolve a decoder layer's attention module through lightweight wrappers."""
    from ..layers.utils import ModelWrapperBase

    current = layer
    visited = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))

        attention_layer = getattr(current, "self_attn", None)
        if attention_layer is None:
            attention_layer = getattr(current, "attention", None)
        if attention_layer is not None:
            if preserve_attention_wrapper:
                return attention_layer
            while isinstance(attention_layer, ModelWrapperBase) and attention_layer._inner is not None:
                attention_layer = attention_layer._inner
            if isinstance(attention_layer, torch.nn.Module):
                nested_attention = attention_layer._modules.get("self_attn")
                if nested_attention is not None:
                    attention_layer = nested_attention
            return attention_layer

        representative = getattr(current, "representative", None)
        if representative is not None:
            current = representative
            continue

        current = current._inner if isinstance(current, ModelWrapperBase) else None

    return None


def _is_v4_model(model) -> bool:
    """Return True when the loaded model uses a V4 shared-KV layout."""
    for config in (
        getattr(getattr(model, "model_config", None), "hf_config", None),
        getattr(model, "text_config", None),
    ):
        if config is not None and getattr(config, "model_type", None) in (
            "deepseek_v4",
            "deepseek_v41",
            "deepseek_v41_text",
        ):
            return True
    return False


def _is_mimo_v2_model(model) -> bool:
    """Return True when the model uses MiMo V2's asymmetric K/V cache rows."""
    for config in (
        getattr(getattr(model, "model_config", None), "hf_config", None),
        getattr(model, "text_config", None),
    ):
        if config is not None and getattr(config, "model_type", None) in ("mimo_v2_flash", "mimo_v2"):
            return True
    return False


def _get_glm5_indexshare_config(model):
    orig_mod = getattr(model, "_orig_mod", None)
    for candidate in (model, orig_mod):
        if candidate is None:
            continue
        inner = getattr(candidate, "_inner", None)
        for config in (
            getattr(inner, "hf_config", None),
            getattr(getattr(candidate, "model_config", None), "hf_config", None),
            getattr(candidate, "text_config", None),
        ):
            if config is not None and getattr(config, "model_type", None) == "glm_moe_dsa":
                return config
    return None


def _get_glm5_indexshare_indexer_types(model) -> list[str] | None:
    glm5_config = _get_glm5_indexshare_config(model)
    if glm5_config is None or not glm5_uses_indexshare(glm5_config):
        return None
    indexer_types = get_glm5_indexer_types(glm5_config)
    mtp_config = getattr(getattr(model, "model_config", None), "mtp_config", None)
    mtp_layers = int(getattr(mtp_config, "num_mtp_layers", 0) or 0)
    # PipelineModel exposes the global target config (without the last stage's
    # MtpWrapper metadata), while num_hidden_layers includes its MTP tail.
    if mtp_layers and len(indexer_types) + mtp_layers == model.num_hidden_layers:
        indexer_types = list(indexer_types)
        extend_glm5_indexer_types_for_mtp(indexer_types, mtp_layers)
    elif mtp_layers:
        logger.debug(
            "GLM5 indexer_types MTP extension skipped: len=%d, mtp_layers=%d, num_hidden_layers=%d",
            len(indexer_types),
            mtp_layers,
            model.num_hidden_layers,
        )
    return indexer_types


def _glm5_indexshare_layer_owns_indexer_cache(indexer_types: list[str] | None, layer_idx: int) -> bool:
    # GLM-5.2 shared layers reuse prev_topk_indices and must not alias source caches here.
    return indexer_types is None or resolve_glm5_indexer_source_layer(indexer_types, layer_idx) == layer_idx


def _draft_layer_count(model_config) -> int:
    """Return DFlash/DSpark draft depth; 0 for mocks / configs without a real count.

    ``MagicMock`` implements ``__int__`` (returns 1) and a callable
    ``has_draft_spec``, so only accept a real ``Integral`` from ``draft_num_layers()``.
    """
    if not config_has_draft_spec(model_config):
        return 0
    getter = getattr(model_config, "draft_num_layers", None)
    if not callable(getter):
        return 0
    value = getter()
    if isinstance(value, bool) or not isinstance(value, Integral):
        return 0
    return max(int(value), 0)


def _resolve_sparse_attention_indexer_num_blocks(
    is_v4_model: bool,
    attention_layer,
    num_blocks: int,
    block_size: int,
    batch_size: Optional[int] = None,
    total_kv_tokens: Optional[int] = None,
) -> int:
    # DeepSeek V4 compresses indexer-cache slots; other sparse-attention models keep the full paged pool.
    compress_ratio = (
        int(getattr(attention_layer, "compress_ratio", 0) or 0) if (is_v4_model and attention_layer is not None) else 0
    )
    if batch_size is None or total_kv_tokens is None or compress_ratio <= 0:
        return num_blocks

    compressed_slots = total_kv_tokens // compress_ratio
    return max(1, (compressed_slots + block_size - 1) // block_size)


def _resolve_draft_kv_cache_num_blocks(
    model,
    draft_layer_idx: int,
    num_blocks: int,
    block_size: int,
    batch_size: Optional[int] = None,
    total_kv_tokens: Optional[int] = None,
    request_seq_lens: Optional[list[int]] = None,
    draft_tail_tokens: int = 0,
    unsharded_num_blocks: Optional[int] = None,
) -> int:
    """Return draft-cache blocks according to the draft layer's attention type.

    ``request_seq_lens`` contains raw context lengths. ``draft_tail_tokens`` is
    separately retained after any sliding-window cap because the draft block is
    written after the context ring-buffer slots.
    """
    model_config = getattr(model, "model_config", None)
    dspark_config = getattr(model_config, "dspark_config", None)
    dflash_config = getattr(model_config, "dflash_config", None)
    if dspark_config is not None:
        draft_config = dspark_config
        force_sliding_window = True
    elif dflash_config is not None:
        draft_config = dflash_config
        force_sliding_window = False
    else:
        return num_blocks
    if batch_size is None or total_kv_tokens is None or batch_size <= 0 or total_kv_tokens <= 0:
        return num_blocks

    layer_types = getattr(draft_config, "layer_types", None)
    if not isinstance(layer_types, (list, tuple)):
        inner = getattr(model, "_inner", None)
        draft_hf = getattr(inner, "draft_hf_config", None)
        layer_types = getattr(draft_hf, "layer_types", None)
    layer_type = "sliding_attention" if force_sliding_window else "full_attention"
    if isinstance(layer_types, (list, tuple)) and 0 <= int(draft_layer_idx) < len(layer_types):
        layer_type = str(layer_types[int(draft_layer_idx)])

    try:
        draft_tail_tokens = max(int(draft_tail_tokens), 0)
    except (TypeError, ValueError):
        draft_tail_tokens = 0

    sliding_window = getattr(draft_config, "sliding_window", None)
    try:
        sliding_window = int(sliding_window)
    except (TypeError, ValueError):
        sliding_window = _DEFAULT_DRAFT_SLIDING_WINDOW
    if sliding_window <= 0:
        sliding_window = _DEFAULT_DRAFT_SLIDING_WINDOW

    if request_seq_lens is not None and len(request_seq_lens) == int(batch_size):
        return sum(
            max(
                1,
                (
                    (
                        min(max(int(seq_len), 0), sliding_window)
                        if layer_type == "sliding_attention"
                        else max(int(seq_len), 0)
                    )
                    + draft_tail_tokens
                    + block_size
                    - 1
                )
                // block_size,
            )
            for seq_len in request_seq_lens
        )

    if layer_type != "sliding_attention":
        # Draft attention never participates in target DCP. When individual request
        # lengths are unavailable, retain the target's unsharded capacity rather than
        # reusing the DCP-sharded block count passed to the main KV allocator.
        return max(int(unsharded_num_blocks or num_blocks), 1)

    # Paged block tables are per-request. Without individual sequence lengths,
    # reserve one window-sized allocation per active request rather than packing
    # partially used pages from distinct requests into the same physical block.
    per_request_slots = min(int(total_kv_tokens), sliding_window) + draft_tail_tokens
    return int(batch_size) * max(1, (per_request_slots + block_size - 1) // block_size)


# Backward-compatible wrapper for callers/tests that used the DSpark-specific name.
def _resolve_dspark_kv_cache_num_blocks(
    model,
    num_blocks: int,
    block_size: int,
    batch_size: Optional[int] = None,
    total_kv_tokens: Optional[int] = None,
    request_seq_lens: Optional[list[int]] = None,
    draft_tail_tokens: int = 0,
    unsharded_num_blocks: Optional[int] = None,
) -> int:
    return _resolve_draft_kv_cache_num_blocks(
        model,
        0,
        num_blocks,
        block_size,
        batch_size,
        total_kv_tokens,
        request_seq_lens,
        draft_tail_tokens,
        unsharded_num_blocks,
    )


def _is_mla_model(model) -> bool:
    """Return True when the model stores latent (MLA-style) KV instead of GQA heads."""
    return getattr(getattr(model, "model_config", None), "mla_config", None) is not None


def _model_uses_sparse_attention_indexer(model) -> bool:
    """Return True when this model allocates the auxiliary SFA indexer cache.

    Mirrors the gate in ``get_sparse_attention_indexer_cache_info``, so any model
    that gets an indexer cache (DeepSeek V3.2 ``deepseek_v32``, GLM-5 ``glm_moe_dsa``
    via ``Glm5SparseAttention``, DeepSeek V4) is recognised here by its KV layout
    rather than by model name.
    """
    mla_config = getattr(getattr(model, "model_config", None), "mla_config", None)
    requires_indexer_cache = getattr(getattr(mla_config, "mla_cls", None), "requires_indexer_cache", None)
    return bool(requires_indexer_cache()) if callable(requires_indexer_cache) else False


def _gqa_kv_replication_factor(model) -> int:
    """How many cards of a TP group redundantly hold the same GQA KV head.

    The paged cache in ``_get_kv_cache_info`` gives a card ``h_kv / tp`` KV heads,
    or 1 replicated head when ``h_kv < tp``. So a TP group stores each KV head
    ``max(1, tp / h_kv)`` times, and that replication is the only KV redundancy DCP
    can convert into capacity. Returns 1 when ``num_key_value_heads`` is unavailable
    (layout unverifiable -> claim no gain).
    """
    num_key_value_heads = getattr(getattr(model, "text_config", None), "num_key_value_heads", None)
    if not isinstance(num_key_value_heads, int) or num_key_value_heads <= 0:
        return 1
    tp_size = model.model_config.parallel_config.tensor_parallel_size
    return max(1, tp_size // num_key_value_heads)


def dcp_kv_token_capacity_factor(model) -> int:
    """Per-card KV token capacity multiplier under Decode Context Parallel.

    DCP shards the KV cache along the token dimension, so a card holds only
    ``1 / dcp_size`` of every sequence's tokens. Whether that buys extra token
    capacity depends on the KV layout, so this is gated on layout -- not model name:

    * **MLA (latent KV)**: the latent cache is not partitioned across TP heads, so
      per-card bytes per sequence really do fall by ``dcp_size``. Factor ``dcp_size``.
    * **GQA**: DCP re-partitions KV heads across the same TP domain, moving a rank
      from ``h_kv/tp`` heads over ``S`` to ``h_kv*dcp/tp`` heads over ``S/dcp``
      (see ``AttentionTensorCast.forward``). Per-card KV bytes are
      ``(h_kv*dcp/tp) * D * (S/dcp) == (h_kv/tp) * D * S`` -- invariant. The only
      real gain is de-duplicating KV heads that TP replicated when ``h_kv < tp``,
      capped by that replication: ``min(dcp_size, max(1, tp/h_kv))``. For
      ``h_kv >= tp`` (e.g. Qwen3-32B, ``h_kv=8``/``tp=8``) the factor is 1;
      returning ``dcp_size`` there would fabricate ``dcp`` times the real token
      capacity and make the optimizer over-estimate servable concurrency/context.

    Callers multiply the warmup ``num_blocks`` by the factor; per-token cost stays
    the true physical per-card cost. Returns 1 when DCP is off.

    Gated off for sparse-attention (SFA) models -- V4 plus every model that
    allocates an indexer cache: their main cache is sized by a sliding window +
    ``seq_len // compress_ratio`` rather than a plain ``S``, and the indexer cache
    is not sequence-sharded at all yet its per-token cost is folded into
    ``kv_cache_per_token_gb``, so a blanket multiplier would also inflate the
    un-sharded indexer part. Modeling SFA + DCP memory is an explicit RFC non-goal
    (rfc_context_parallel_dcp §1.3 #4).
    """
    dcp_size = model.model_config.parallel_config.decode_context_parallel_size
    if dcp_size <= 1:
        return 1
    if _is_v4_model(model) or _model_uses_sparse_attention_indexer(model):
        return 1
    if _is_mla_model(model):
        return dcp_size
    return min(dcp_size, _gqa_kv_replication_factor(model))


def dcp_sharded_num_blocks(model, num_blocks: int) -> int:
    """Per-card paged-block count after the DCP token shard.

    Rounds UP: blocks are the allocation unit, so a card holding the remainder of a
    ``dcp``-way split still needs a whole block for it. Flooring would model a
    slightly smaller per-card KV footprint than any real deployment can have (e.g.
    ``num_blocks=17``, factor 8 -> 2 blocks instead of 3). Always >= 1.
    """
    # Auxiliary indexer and draft allocation policies are handled separately.
    from .cache_layout import attention_cache_layout

    layout = attention_cache_layout(model)
    if layout is not None and layout.shard_main_tokens:
        factor = model.model_config.parallel_config.decode_context_parallel_size
    else:
        factor = dcp_kv_token_capacity_factor(model)
    return max(1, -(-num_blocks // factor))


def _resolve_main_kv_cache_format(model, layer_idx: int) -> tuple[torch.dtype, bool]:
    """Return the primary KV dtype and whether it uses the MXFP layout."""
    if _is_deepseek_v41_config(getattr(model, "text_config", None)):
        return torch.float8_e4m3fn, False
    if (attention_config := get_attention_quant_config(model, layer_idx)) is not None:
        return attention_config.get_quant_dtype(), attention_config.is_mxfp_kv
    return (torch.bfloat16 if _is_v4_model(model) else model.model_config.dtype), False


def _owner_local_page_count(model, num_blocks, block_size, batch_size, total_kv_tokens, lengths=None):
    """Reserve whole owner-local pages per request, never pool fractional pages."""
    owners = model.model_config.parallel_config.decode_context_parallel_size
    if lengths is None:
        if not batch_size or total_kv_tokens is None:
            return max(1, (num_blocks + owners - 1) // owners)
        lengths = [(total_kv_tokens + batch_size - 1) // batch_size] * batch_size
    return owner_local_page_count(lengths, owners, block_size)


def _v4_main_cache_storage(shape, dtype, rope_head_dim):
    """Physical V4 payload; scale metadata and backend padding are not modeled."""
    if dtype == torch.float8_e4m3fn:
        # One byte per non-RoPE value, two bytes per BF16 RoPE value.
        return [*shape[:-1], shape[-1] + rope_head_dim], torch.uint8
    return shape, dtype


def _resolve_indexer_cache_dtype(model, layer_idx: int, attention_layer=None) -> torch.dtype:
    """Resolve storage dtype for sparse-attention indexer auxiliary cache."""
    if _is_deepseek_v41_config(getattr(model, "text_config", None)):
        return torch.int4
    model_config = model.model_config
    if attention_layer is not None:
        dtype = getattr(attention_layer, "indexer_cache_dtype", None)
        if isinstance(dtype, torch.dtype):
            return dtype
    cache_dtype = model_config.dtype
    if (attention_config := get_attention_quant_config(model, layer_idx)) is not None:
        if not attention_config.is_hif8_kv:
            cache_dtype = attention_config.get_quant_dtype()
    return cache_dtype


_DTYPE_BYTE_WIDTHS = {
    torch.bool: 1,
    torch.uint8: 1,
    torch.int8: 1,
    torch.int16: 2,
    torch.int32: 4,
    torch.int64: 8,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float64: 8,
    torch.complex64: 8,
    torch.complex128: 16,
}


def glm5_next_kda_state_shape(
    text_config, dtype, tp_size, batch_size, pcp_size=1, *, num_spec: int = 0
) -> tuple[int, int]:
    """Packed per-request state; capacity is independent of context length.

    KDA head partitioning follows vllm-ascend's ``get_kda_parallel_size`` =
    ``TP x PCP``: each rank holds ``H / (TP * PCP)`` heads, so the recurrent and
    short-convolution state scale with the same partition as the projections.
    The recurrent state keeps ``num_spec + 1`` matrix slots per speculative
    request, while the short convolution retains ``kernel_size - 1`` history
    rows (the current position is part of the projection output) plus one column
    per speculative lookahead token.
    """
    heads = exact_division(text_config.linear_num_heads, tp_size * pcp_size)
    dim = text_config.linear_head_dim
    spec_tokens = max(0, int(num_spec))
    recurrent_bytes = (spec_tokens + 1) * heads * dim * dim * 4
    dtype_bytes = _DTYPE_BYTE_WIDTHS.get(dtype)
    if dtype_bytes is None:
        raise ValueError(f"Unsupported GLM5Next KDA state dtype: {dtype}")
    conv_rows = max(1, int(text_config.linear_conv_kernel_dim) - 1) + spec_tokens
    conv_bytes = 3 * heads * dim * conv_rows * dtype_bytes
    return int(batch_size or 1), recurrent_bytes + conv_bytes


def _resolve_bailing_v3_kda_cache_bytes(attention_layer, model_config, parallel_config, batch_size) -> int:
    local_heads = exact_division(
        int(attention_layer.num_heads),
        parallel_config.tensor_parallel_size,
    )
    head_dim = int(attention_layer.head_dim)
    conv_kernel_size = int(attention_layer.conv_size)
    request_batch_size = int(batch_size or 1)

    # FLA KDA keeps its final recurrent state in FP32 regardless of the
    # activation dtype. Its Q/K/V short-convolution states retain kernel_size
    # entries in the model working dtype, including the current position.
    recurrent_state_element_size = torch.empty((), dtype=torch.float32).element_size()
    recurrent_state_bytes = request_batch_size * local_heads * head_dim * head_dim * recurrent_state_element_size
    conv_state_bytes = (
        _BAILING_V3_KDA_CONV_STATE_COUNT
        * request_batch_size
        * local_heads
        * head_dim
        * conv_kernel_size
        * torch.empty((), dtype=model_config.dtype).element_size()
    )
    return recurrent_state_bytes + conv_state_bytes


def kv_cache_excluded_layer_indices(model) -> set[int]:
    """Return layer indices whose kv_cache placeholder must be excluded from
    KV-cache byte/per-token accounting.

    Qwen3.5 hybrid attention keeps ``linear_attention`` layers in
    ``kv_cache_by_layers`` (the placeholders are still required by pipeline
    parallel stage validation and layer-indexed forward), but these layers do
    not own a real paged KV cache. Counting their placeholders inflates both
    ``kv_cache_bytes`` and ``kv_cache_per_token`` and is the root cause of
    ``device_memory_available_gb == 0``. Centralising the judgement here keeps
    every consumer (``_get_kv_cache_info`` and ``ModelRunner``) on a single,
    consistent accounting scope.

    Kimi K3 hybrid attention follows the same principle: KDA layers
    (``KimiDeltaAttention``, ~69/93 layers) use a recurrent state, not a paged
    KV cache. They are identified by ``is_linear_attn`` (bool) on each decoder
    layer (set by ``KimiDecoderLayer``, propagated through ``CopyLayerWrapper``
    by P1.8). Without this exclusion, KDA layers' KV cache is counted in the
    memory budget, inflating it by ~74% (69/93 layers are false positives).
    """
    model_type = getattr(
        getattr(getattr(model, "model_config", None), "hf_config", None),
        "model_type",
        None,
    )
    if model_type in ("qwen3_5", "qwen3_5_moe", "qwen3_5_moe_text", "qwen4_exp"):
        layer_types = getattr(getattr(model, "text_config", None), "layer_types", None)
        if not isinstance(layer_types, list):
            return set()
        return {idx for idx, layer_type in enumerate(layer_types) if layer_type == "linear_attention"}

    # Kimi K3: KDA layers (KimiDeltaAttention, ~69/93 layers) use a recurrent
    # state, not a paged KV cache. Their indices are listed in
    # ``text_config.linear_attn_config['kda_layers']`` (1-based, matching the
    # config's ``full_attn_layers`` which includes ``num_hidden_layers`` as the
    # last entry). Convert to 0-based to match the ``range(num_hidden_layers)``
    # convention used by ``_get_kv_cache_info`` and ``ModelRunner``.
    if model_type not in ("kimi_k3", "kimi_k31"):
        return set()
    linear_attn_cfg = getattr(
        getattr(model, "text_config", None),
        "linear_attn_config",
        None,
    )
    if not isinstance(linear_attn_cfg, dict):
        return set()
    kda_layers = linear_attn_cfg.get("kda_layers")
    if not isinstance(kda_layers, (list, tuple)) or not kda_layers:
        return set()
    n_layers = getattr(
        getattr(model, "text_config", None),
        "num_hidden_layers",
        0,
    )
    # Detect 1-based vs 0-based indexing. K3's config lists layers starting from
    # 1 (e.g. kda_layers=[1,2,3,5,...,91], full_attn_layers=[4,8,...,92,93]).
    # The max-based check (max >= n_layers) is unreliable here because
    # kda_layers tops out at 91 while n_layers=93 (only full_attn_layers
    # reaches 93). Instead, probe whether index 0 appears in EITHER list: if
    # it does not, the indexing is 1-based and we subtract 1 to convert to the
    # 0-based convention used by range(num_hidden_layers).
    full_attn_layers = linear_attn_cfg.get("full_attn_layers")
    union_indices = set(kda_layers)
    if isinstance(full_attn_layers, (list, tuple)):
        union_indices.update(full_attn_layers)
    offset = 0 if 0 in union_indices else -1
    excluded = {idx + offset for idx in kda_layers if isinstance(idx, int) and idx + offset >= 0}
    logger.info(
        "kv_cache_excluded_layer_indices: kimi_k3 excluded %d KDA layers "
        "from KV cache accounting (out of %d total layers, offset=%d).",
        len(excluded),
        n_layers,
        offset,
    )
    return excluded


def _shard_kv_heads(total_kv_heads: int, tensor_parallel_size: int) -> int:
    """Return the number of KV heads owned by one tensor-parallel rank."""
    if total_kv_heads >= tensor_parallel_size:
        if total_kv_heads % tensor_parallel_size != 0:
            raise ValueError(
                f"total_kv_heads {total_kv_heads} is not divisible by tensor_parallel_size {tensor_parallel_size}"
            )
        return total_kv_heads // tensor_parallel_size

    if tensor_parallel_size % total_kv_heads != 0:
        raise ValueError(
            f"tensor_parallel_size {tensor_parallel_size} is not divisible by total_kv_heads {total_kv_heads}"
        )
    return 1


def _set_mxfp_qfa_inputs(model, metadata, caches):
    page_sizes = {cache.size(1) for cache in caches.values() if getattr(cache, "tensor_cast_mxfp_cache", False)}
    if not page_sizes:
        return
    # Like the standard block table, QFA's per-step device inputs are shape-only.
    cu_q = torch.empty_like(metadata.query_start_loc, dtype=torch.int32, device="meta")
    used_kv = torch.empty_like(metadata.seq_lens, dtype=torch.int32, device="meta")
    causal_mask = (
        torch.empty((2048, 2048), dtype=torch.int8, device="meta") if max(metadata.query_lens_values) > 1 else None
    )
    config = model.model_config
    q_heads = exact_division(model.text_config.num_attention_heads, config.parallel_config.tensor_parallel_size)
    profile = DeviceProfile.all_device_profiles.get(config.device_name)
    core_counts = profile.cube_and_vector_core_counts if profile else DeviceProfile.cube_and_vector_core_counts
    size = 16 * (1 + sum(core_counts) * used_kv.numel() * q_heads)
    schedule = used_kv.new_empty((2, ((size + 4095) // 4096) * 4096))
    metadata.mxfp_qfa_inputs = {}
    for page_size in sorted(page_sizes):
        # QFA indexes its physical pages independently of the generic block table.
        width = (metadata.max_total_seq_len + page_size - 1) // page_size
        table = torch.empty((used_kv.numel(), width), dtype=torch.int32, device="meta")
        metadata.mxfp_qfa_inputs[page_size] = (table, cu_q, used_kv, causal_mask, schedule)


def _get_kv_cache_info(
    model,
    num_blocks: int,
    block_size: int,
    batch_size: Optional[int] = None,
    total_kv_tokens: Optional[int] = None,
    request_seq_lens: Optional[list[int]] = None,
    draft_tail_tokens: int = 0,
    unsharded_num_blocks: Optional[int] = None,
) -> tuple[dict[Any, Any], int]:
    model_config = model.model_config
    parallel_config = model.model_config.parallel_config
    decoder_layers = None
    if model_config.mla_config is not None:
        try:
            decoder_layers = _resolve_decoder_layers(model)
        except AttributeError:
            decoder_layers = None
    # Initialize the KV cache structure (also on 'meta' device).
    is_v4_model = _is_v4_model(model)
    excluded_layers = kv_cache_excluded_layer_indices(model)
    kv_cache_per_token = 0
    kv_cache_by_layers = {}
    draft_enabled = config_has_draft_spec(model_config)
    num_draft_layers = int(model_config.draft_num_layers()) if draft_enabled else 0
    num_target_layers = max(int(model.num_hidden_layers) - num_draft_layers, 0)
    draft_hf = None
    if draft_enabled:
        inner = getattr(model, "_inner", None)
        draft_hf = getattr(inner, "draft_hf_config", None)
        if draft_hf is None:
            # PipelineModel has no _inner; the speculative wrapper lives on the
            # last stage and exposes the draft HF config from there.
            draft_hf = getattr(model, "draft_hf_config", None)
    native_draft = getattr(getattr(model, "_inner", None), "draft", None)
    if native_draft is None:
        native_draft = getattr(model, "draft", None)
    native_dspark = bool(getattr(native_draft, "native_dspark", False))
    if draft_enabled and draft_hf is None and not native_dspark:
        # UnsupportedPPConfigurationError instead of a bare AttributeError:
        # the serving layer skips candidates raising it, while PP>1 re-raises
        # other exceptions loud and would abort the whole multi-candidate
        # search. Deferred import avoids a circular import.
        from ..pipeline_parallel import UnsupportedPPConfigurationError

        raise UnsupportedPPConfigurationError(
            "DFlash/DSpark is enabled but the draft HF config is not reachable "
            f"from {type(model).__name__}; refusing to allocate draft KV cache "
            "with the target model layout."
        )

    for i in range(model.num_hidden_layers):
        kvcache_dtype, mxfp_kv = _resolve_main_kv_cache_format(model, i)
        is_draft_layer = draft_enabled and i >= num_target_layers
        layer_num_blocks = num_blocks

        text_layer_count = int(getattr(model.text_config, "num_hidden_layers", 0) or 0)
        pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
        if not isinstance(pcp_size, int):
            pcp_size = 1
        # GLM5Next MTP layers are appended after the target decoder stack and
        # use sparse MLA (see mtp_attention_layer_type in the model profile).
        # layer_types only describes target layers, so clamping an MTP index to
        # its last entry can misclassify an MLA draft layer as KDA.
        glm5_next_layer_types = getattr(model.text_config, "layer_types", ())
        if (
            not is_draft_layer
            and getattr(model.text_config, "model_type", None) == "glm5_next_text"
            and i < len(glm5_next_layer_types)
            and glm5_next_layer_types[i] == "linear_attention"
        ):
            kv_cache_by_layers[i] = torch.empty(
                glm5_next_kda_state_shape(
                    model.text_config,
                    model_config.dtype,
                    parallel_config.tensor_parallel_size,
                    batch_size,
                    # ``draft_tail_tokens`` is the verification window length
                    # (speculative lookahead + one anchor column).
                    num_spec=max(draft_tail_tokens - 1, 0),
                    pcp_size=getattr(parallel_config, "prefill_context_parallel_size", 1),
                ),
                dtype=torch.uint8,
                device="meta",
            )
            kv_cache_by_layers[i].tensor_cast_fixed_cache = True
            # Count persistent state in total memory, but not in per-token KV
            # cache or KV transfer. This follows the Bailing KDA convention.
            continue

        if is_draft_layer:
            # Generic DFlash/DSpark uses Qwen3 GQA and owns separate K/V tensors.
            # DeepSeek V4.1 native DSpark instead owns one FP8 latent window per
            # draft layer, matching DSparkAttention's [B, window, head_dim] cache.
            layer_num_blocks = _resolve_draft_kv_cache_num_blocks(
                model,
                i - num_target_layers,
                num_blocks,
                block_size,
                batch_size,
                total_kv_tokens,
                request_seq_lens,
                draft_tail_tokens,
                unsharded_num_blocks,
            )
            if native_dspark:
                kv_cache_by_layers[i] = torch.empty(
                    [layer_num_blocks, block_size, int(model.head_dim)],
                    dtype=torch.float8_e4m3fn,
                    device="meta",
                )
            elif getattr(draft_hf, "tensor_cast_latent_cache_width", None) is not None:
                # Latent width is TP-replicated; a declared DCP backend shards tokens.
                if getattr(draft_hf, "tensor_cast_draft_dcp", False):
                    layer_num_blocks = _owner_local_page_count(
                        model,
                        layer_num_blocks,
                        block_size,
                        batch_size,
                        total_kv_tokens,
                        [s + draft_tail_tokens for s in request_seq_lens] if request_seq_lens is not None else None,
                    )
                kv_cache_by_layers[i] = torch.empty(
                    [layer_num_blocks, block_size, draft_hf.tensor_cast_latent_cache_width],
                    dtype=torch.bfloat16,
                    device="meta",
                )
            else:
                # Generic DFlash/DSpark requires its own draft config. The
                # validation above deliberately prevents falling back to the
                # target model's KV layout.
                draft_kv_heads = int(draft_hf.num_key_value_heads)
                draft_head_dim = int(
                    getattr(draft_hf, "head_dim", draft_hf.hidden_size // draft_hf.num_attention_heads)
                )
                kv_heads = _shard_kv_heads(draft_kv_heads, parallel_config.tensor_parallel_size)
                kv_cache_by_layers[i] = torch.empty(
                    [2, layer_num_blocks, block_size, kv_heads, draft_head_dim],
                    # Generic draft attention is excluded from target attention
                    # quantization. PipelineModel has no _inner to expose that
                    # exclusion to the target-quantization lookup above.
                    dtype=model_config.dtype,
                    device="meta",
                )
        elif model_config.mla_config is not None:
            # decoder_layers may be None if _resolve_decoder_layers raises
            # AttributeError (e.g., model not fully wrapped). In that case
            # attention_layer stays None and the fallback formula below is used.
            attention_layer = None
            if decoder_layers is not None and i < len(decoder_layers):
                attention_layer = _resolve_decoder_attention_layer(decoder_layers[i])
            if type(attention_layer).__name__ == "Ling26LinearAttention":
                # Lightning Attention keeps a fixed recurrent matrix per request and local head.
                local_heads = exact_division(attention_layer.num_heads, parallel_config.tensor_parallel_size)
                dim = attention_layer.head_dim
                kv_cache_by_layers[i] = torch.empty(
                    (batch_size or 1, local_heads, dim, dim), dtype=torch.float32, device="meta"
                )
                kv_cache_by_layers[i].tensor_cast_fixed_cache = True
                continue
            if attention_layer is not None and type(attention_layer).__name__ == "BailingMoeV3KimiDeltaAttention":
                kv_cache_by_layers[i] = torch.empty(
                    _resolve_bailing_v3_kda_cache_bytes(
                        attention_layer,
                        model_config,
                        parallel_config,
                        batch_size,
                    ),
                    dtype=torch.uint8,
                    device="meta",
                )
                kv_cache_by_layers[i].tensor_cast_fixed_cache = True
                # KDA state scales per request, not per token.
                continue
            if is_v4_model:
                kv_cache_shape = _resolve_v4_kv_cache_size(
                    model,
                    attention_layer,
                    num_blocks,
                    block_size,
                    batch_size,
                    total_kv_tokens,
                )
                rope_head_dim = int(getattr(model.text_config, "qk_rope_head_dim", 0))
                kv_cache_shape, kvcache_dtype = _v4_main_cache_storage(kv_cache_shape, kvcache_dtype, rope_head_dim)
                kv_cache_by_layers[i] = torch.empty(
                    kv_cache_shape,
                    dtype=kvcache_dtype,
                    device="meta",
                )
            else:
                kv_cache_width = _resolve_sparse_attention_kv_cache_width(
                    model,
                    attention_layer,
                )
                from .cache_layout import attention_cache_layout

                layout = attention_cache_layout(model, attention_layer, kvcache_dtype)
                if layout is not None:
                    # Backend-declared packed payload includes its scale metadata.
                    # Byte layout is independent of the activation compute dtype.
                    kv_cache_width = layout.main_bytes_per_token
                    kvcache_dtype = torch.uint8
                    if layout.shard_main_tokens:
                        layer_num_blocks = _owner_local_page_count(
                            model,
                            # This function receives an already-sharded block pool.
                            # Reconstruct its global capacity for the metadata-free
                            # fallback instead of applying DCP a second time.
                            unsharded_num_blocks
                            if unsharded_num_blocks is not None
                            else num_blocks * parallel_config.decode_context_parallel_size,
                            block_size,
                            batch_size,
                            total_kv_tokens,
                            [s + draft_tail_tokens for s in request_seq_lens] if request_seq_lens is not None else None,
                        )
                kv_cache_by_layers[i] = torch.empty(
                    [
                        layer_num_blocks,
                        block_size,
                        kv_cache_width,
                    ],
                    dtype=kvcache_dtype,
                    device="meta",
                )
        elif _is_mimo_v2_model(model):
            pattern = model.text_config.hybrid_layer_pattern
            if not pattern:
                raise ValueError("MiMo V2 hybrid_layer_pattern must not be empty")
            # Pro prediction layers have their own SWA cache, independent of the backbone pattern.
            is_pro_mtp = getattr(model.text_config, "model_type", None) == "mimo_v2" and i >= text_layer_count
            is_swa = is_pro_mtp or bool(pattern[i % len(pattern)])
            if is_swa:
                total_kv_heads = int(model.text_config.swa_num_key_value_heads)
                qk_head_dim = int(model.text_config.swa_head_dim)
                v_head_dim = int(model.text_config.swa_v_head_dim)
            else:
                total_kv_heads = int(model.text_config.num_key_value_heads)
                qk_head_dim = int(model.text_config.head_dim)
                v_head_dim = int(model.text_config.v_head_dim)

            kv_heads = _shard_kv_heads(total_kv_heads, parallel_config.tensor_parallel_size)

            # MiMo uses D_qk != D_v. Store one exact-size packed [K | V]
            # row instead of padding V to D_qk in a conventional [2, ...] cache.
            kv_cache_by_layers[i] = torch.empty(
                [
                    1,
                    num_blocks,
                    block_size,
                    kv_heads,
                    qk_head_dim + v_head_dim,
                ],
                dtype=kvcache_dtype,
                device="meta",
            )
        else:
            # Shape: [2 (K/V), num_blocks, block_size, num_heads, head_dim]
            kv_heads = _shard_kv_heads(
                int(model.text_config.num_key_value_heads),
                parallel_config.tensor_parallel_size,
            )

            if mxfp_kv and i not in excluded_layers:
                packed = kvcache_dtype == torch.int4
                layer_page_size = block_size if packed else MXFP8_KV_PAGE_SIZE
                if packed and layer_page_size not in (64, 128, 256, 512, 1024):
                    raise ValueError("MXFP4 attention block size must be 64, 128, 256, 512 or 1024")
                shapes = mxfp_cache_shapes(kv_heads, model.head_dim, layer_page_size, packed)
                row_bytes = sum(math.prod(shape) for shape in shapes) // layer_page_size
                if request_seq_lens is None:
                    layer_num_blocks = (num_blocks * block_size + layer_page_size - 1) // layer_page_size
                else:
                    layer_num_blocks = owner_local_page_count(
                        [length + draft_tail_tokens for length in request_seq_lens], 1, layer_page_size
                    )
                cache = torch.empty((layer_num_blocks, layer_page_size, row_bytes), dtype=torch.uint8, device="meta")
                cache.tensor_cast_mxfp_cache = True
                kv_cache_by_layers[i] = cache
                kv_cache_per_token += row_bytes
                continue

            kv_cache_by_layers[i] = torch.empty(
                [
                    2,
                    num_blocks,
                    block_size,
                    kv_heads,
                    model.head_dim,
                ],
                dtype=kvcache_dtype,
                device="meta",
            )
        # linear_attention layers keep a placeholder for PP/forward indexing but
        # do not own a real paged KV cache, so they must not inflate per-token cost.
        if i not in excluded_layers:
            kv_cache_per_token += bytes_of_tensor(kv_cache_by_layers[i]) / (layer_num_blocks * block_size)

    # Decode Context Parallel slices the KV cache along the token (sequence)
    # dimension: each device stores only ``1 / dcp_size`` of every sequence's
    # tokens, while the per-token byte cost on a device is UNCHANGED (the physical
    # slot ``[2, N_blk, block_size, h_kv/tp, D]`` stores the same bytes per token).
    # The saving is therefore "more tokens fit per device" (token capacity grows
    # by ``dcp_size``), NOT "each token costs less". So ``kv_cache_per_token`` is
    # left as the true physical per-card cost here; the DCP capacity multiplier is
    # applied where ``num_blocks`` is derived (serving warmup), via
    # ``dcp_kv_token_capacity_factor``. This keeps the reported per-token metric
    # and the KV-transfer byte accounting (get_kv_cache_num_bytes) physically
    # correct, instead of dividing the per-token cost as a prior version did.
    return kv_cache_by_layers, kv_cache_per_token


def _get_deepseek_v41_cache_ownership(model) -> dict[str, dict[int, Optional[int]]]:
    """Expose CSA2 logical-to-physical owner mappings to model invocations."""
    if not _is_deepseek_v41_config(model.text_config):
        return {}
    compressed = {}
    index = {}
    for layer_id in range(int(model.text_config.num_hidden_layers)):
        role = resolve_csa2_layer_role(model.text_config, layer_id)
        compressed[layer_id] = role.compressed_kv_owner
        index[layer_id] = role.index_k_owner
    return {"compressed_kv_owner_by_layer": compressed, "index_k_owner_by_layer": index}


def _get_deepseek_v41_state(model, requests: list[RequestInfo]) -> DeepseekV41SharedAttentionState:
    """Return workload-bound CSA2 state for one request lifecycle.

    The first request owns the batch state object; callers that reuse the same
    RequestInfo instances for subsequent decode calls therefore retain tails,
    while a different request list gets an isolated state without mutating the
    model object.
    """
    if not requests:
        return DeepseekV41SharedAttentionState()
    state = requests[0].csa2_state
    if state is None:
        if any(request.csa2_state is not None for request in requests):
            raise ValueError("All requests in a CSA2 batch must share one workload state")
        state = DeepseekV41SharedAttentionState()
        for request in requests:
            request.csa2_state = state
    elif any(request.csa2_state is not state for request in requests):
        raise ValueError("All requests in a CSA2 batch must share one workload state")
    return state


def _get_deepseek_v41_engram_state(model, requests: list[RequestInfo]) -> EngramHashState:
    """Return request-owned Engram history shared by packed requests."""
    if not _is_deepseek_v41_config(model.text_config):
        return EngramHashState()
    if not requests:
        return EngramHashState()
    state = requests[0].engram_hash_state
    if state is None:
        state = EngramHashState()
        for request in requests:
            request.engram_hash_state = state
    elif any(request.engram_hash_state is not state for request in requests):
        raise ValueError("Packed DeepSeek V4.1 requests must share one Engram hash state")
    return state


def _seed_deepseek_v41_draft_windows(model, state, batch_size: int) -> None:
    """Represent historical draft KV for standalone meta decode simulations.

    A real prefill publishes its windows to this same request state. Allocate
    only missing planes so subsequent invocations consume previous updates.
    """
    draft = getattr(getattr(model, "_inner", None), "draft", None)
    if not bool(getattr(draft, "native_dspark", False)):
        return
    for layer_id, layer in enumerate(draft.layers):
        if layer_id not in state.draft_kv_by_layer:
            state.draft_kv_by_layer[layer_id] = torch.empty(
                batch_size,
                layer.attn.window_size,
                layer.attn.head_dim,
                dtype=torch.float8_e4m3fn,
                device="meta",
            )


def reset_deepseek_v41_state(model=None, requests: Optional[list[RequestInfo]] = None) -> None:
    """Reset request-owned CSA2 state while retaining the legacy call shape."""
    del model
    if requests:
        seen = set()
        for request in requests:
            state = request.csa2_state
            if state is not None and id(state) not in seen:
                state.reset()
                seen.add(id(state))
            request.csa2_state = None


def _get_deepseek_v41_compressed_cache_info(
    model, block_size: int, batch_size: Optional[int], total_kv_tokens: Optional[int]
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], int]:
    """Allocate one compressed-KV cache per configured CSA2 source layer."""
    config = getattr(model, "text_config", None)
    if not _is_deepseek_v41_config(config):
        return {}, {}, 0
    total_tokens = max(int(total_kv_tokens or 0), 1)
    head_dim = int(getattr(config, "head_dim", getattr(model, "head_dim", 1)))
    dtype = torch.int4
    scale_dtype = torch.float8_e4m3fn
    caches: dict[int, torch.Tensor] = {}
    scale_caches: dict[int, torch.Tensor] = {}
    per_token = 0
    for source in tuple(getattr(config, "kv_source_layer_ids", ())):
        ratio = max(int(config.compress_ratios[int(source)]), 1)
        slots = max(1, (total_tokens + ratio - 1) // ratio)
        # ``total_kv_tokens`` already covers the whole packed batch. Do not
        # multiply by batch again, or memory grows quadratically with batch size.
        blocks = max(1, (slots + block_size - 1) // block_size)
        cache = torch.empty((blocks, block_size, head_dim), dtype=dtype, device="meta")
        scale_cache = torch.empty((blocks, block_size, (head_dim + 16 - 1) // 16), dtype=scale_dtype, device="meta")
        caches[int(source)] = cache
        scale_caches[int(source)] = scale_cache
        per_token += (bytes_of_tensor(cache) + bytes_of_tensor(scale_cache)) / max(blocks * block_size, 1)
    return caches, scale_caches, per_token


def _resolve_v4_kv_cache_size(
    model,
    attention_layer=None,
    num_blocks: int = 1,
    block_size: int = 1,
    batch_size: Optional[int] = None,
    total_kv_tokens: Optional[int] = None,
) -> list[int]:
    """
    Resolve V4 KV cache shape based on compress_ratio.

    Per the reference implementation (ds-model-v4-pro/inference/model.py:473-474):
        kv_cache_size = window_size + (max_seq_len // compress_ratio if compress_ratio else 0)
        kv_cache = zeros(max_batch_size, kv_cache_size, head_dim)

    The reference allocates the cache PER request (``max_batch_size`` rows) and,
    along the sequence axis, only keeps a *compressed* footprint:

      Layer type | per-request sequence slots
      -----------|------------------------------------------------
      ratio=0    | window_size                  (pure sliding window)
      ratio=4    | window_size + seq_len // 4    (window + compressed KV)
      ratio=128  | window_size + seq_len // 128  (window + heavily compressed KV)

    msmodeling stores caches in a paged ``[num_blocks, block_size, head_dim]``
    layout, so we translate the compressed per-request footprint into a block
    count over the whole batch:

        total_slots = batch_size * window_size + total_kv_tokens // compress_ratio
        num_blocks  = ceil(total_slots / block_size)

    where ``total_kv_tokens`` is the sum of per-request sequence lengths in the
    batch (the number of real token positions that flow through the KV cache).

    NOTE: the previous implementation divided ``max_position_embeddings`` by the
    compress ratio and compared the single-request result against the whole
    batch-wide pool (``num_blocks * block_size``). Those two quantities are not
    dimensionally comparable, so the branch never triggered and every V4 layer
    fell back to the full (uncompressed) pool size, over-counting KV memory.

    Args:
        model: The model wrapper.
        attention_layer: The attention layer instance.
        num_blocks: Paged-pool block count, used for the non-V4 / fallback path.
        block_size: Size of each cache block.
        batch_size: Number of sequences in the batch. Required together with
            ``total_kv_tokens`` to apply V4 compressed sizing.
        total_kv_tokens: Sum of per-request sequence lengths across the batch.

    Returns:
        List representing the tensor shape: ``[num_blocks, block_size, head_dim]``.
    """
    head_dim = _resolve_sparse_attention_kv_cache_width(model, attention_layer)

    # window_size from config (sliding_window). Non-V4 MLA models (e.g. V3.2)
    # have no sliding window, so this stays 0 and we keep the full pool below.
    window_size = int(getattr(model.text_config, "sliding_window", 0) or 0)

    if _is_deepseek_v41_config(model.model_config.hf_config):
        # V4.1 owns compressed KV in a separate source cache.  This tensor is
        # therefore the window-only ring buffer; compressed source caches are
        # allocated by _get_deepseek_v41_compressed_cache_info().
        if batch_size is not None:
            window_slots = max(int(batch_size), 1) * max(window_size, 1)
            window_blocks = max(1, (window_slots + block_size - 1) // block_size)
            return [window_blocks, block_size, head_dim]
        return [num_blocks, block_size, head_dim]

    compress_ratio = 0
    if attention_layer is not None:
        compress_ratio = int(getattr(attention_layer, "compress_ratio", 0) or 0)

    # A V4 sparse layer either keeps a sliding window (ratio==0) or a
    # window + compressed cache (ratio>0). Standard MLA layers have neither.
    is_v4_sparse_layer = window_size > 0 or compress_ratio > 0
    if is_v4_sparse_layer and batch_size is not None and total_kv_tokens is not None:
        # Ascend prefill stages every new row before windowed attention reads
        # the pages. Reference backends only retain the tail ring buffer.
        window_slots = (
            total_kv_tokens
            if getattr(attention_layer, "use_paged_kv_cache", False) is True
            else batch_size * window_size
        )
        # Compressed KV: the reference Compressor pools every `compress_ratio`
        # consecutive tokens into a single cache row, so the compressed segment
        # holds total_kv_tokens // compress_ratio slots across the batch.
        compressed_slots = (total_kv_tokens // compress_ratio) if compress_ratio > 0 else 0
        total_slots = window_slots + compressed_slots
        adjusted_num_blocks = max(1, (total_slots + block_size - 1) // block_size)
        return [adjusted_num_blocks, block_size, head_dim]

    # Non-V4 MLA or missing batch info: keep the full paged pool.
    return [num_blocks, block_size, head_dim]


def get_kv_cache_info(
    model,
    num_blocks,
    block_size,
    batch_size=None,
    total_kv_tokens=None,
    request_seq_lens=None,
    draft_tail_tokens=0,
    unsharded_num_blocks=None,
):
    return _get_kv_cache_info(
        model,
        num_blocks,
        block_size,
        batch_size,
        total_kv_tokens,
        request_seq_lens,
        draft_tail_tokens,
        unsharded_num_blocks,
    )


def _resolve_decoder_layers(model):
    """Resolve the decoder layers ``ModuleList`` regardless of how the model
    is wrapped.

    msmodeling can wrap the underlying HF model in several layouts:
        * ``TransformerModel(_inner=CausalLmWrapper(_inner=HFModel))``
        * ``TransformerModel(_inner=ModelWrapper(_inner=HFModel))``
        * ``TransformerModel(_inner=ConditionalGeneration(language_model=...))``
        * ``OptimizedModule(_orig_mod=TransformerModel(...))`` when --compile is on
        * ``MtpWrapper(_inner=...)`` when MTP is enabled

    Using ``model.model.layers`` works only when the deepest module follows the
    ``*ForCausalLM``-with-inner-``*Model`` layout. For modules registered via
    ``AutoModel.register(Cfg, *Model)`` (e.g. DeepseekV4Model), the deepest
    module IS the ``*Model`` itself and exposes ``.layers`` directly, so
    ``model.model`` raises AttributeError under torch.compile / dynamo.

    This helper peels off all known wrappers via ``model.unwrap()`` (when
    available) and then probes both layout variants.

    Returns:
        The decoder layers ModuleList.

    Raises:
        AttributeError: If neither ``unwrap().layers`` nor ``unwrap().model.layers``
            is available. Callers should catch this and fall back to the
            legacy formula (kv_lora_rank + qk_rope_head_dim).
    """
    inner = model.unwrap() if hasattr(model, "unwrap") else model
    if hasattr(inner, "layers"):
        return inner.layers
    nested = getattr(inner, "model", None)
    if nested is not None and hasattr(nested, "layers"):
        return nested.layers
    if hasattr(inner, "stages") and hasattr(inner, "num_hidden_layers"):
        layers = [None] * int(inner.num_hidden_layers)
        for stage in inner.stages:
            stage_layers = _resolve_decoder_layers(stage.model)
            layer_start = int(stage.stage_spec.layer_start)
            for offset, layer in enumerate(stage_layers):
                layer_idx = layer_start + offset
                if 0 <= layer_idx < len(layers):
                    layers[layer_idx] = layer
        # Only raise for missing decoder layers; MTP proposal layers live in
        # MtpWrapper.mtp (not in any stage's decoder ModuleList) so their
        # indices legitimately remain None. Downstream _get_kv_cache_info
        # handles None entries with the generic KV formula, which is correct
        # for MTP blocks (they use standard MLA attention).
        plan = getattr(inner, "plan", None)
        decoder_count = int(plan.num_hidden_layers) if plan is not None else len(layers)
        missing_decoder = [idx for idx in range(decoder_count) if layers[idx] is None]
        if missing_decoder:
            raise AttributeError(f"Unable to locate pipeline decoder layer(s): {missing_decoder}")
        return layers
    language_model = getattr(inner, "language_model", None)
    if language_model is not None and hasattr(language_model, "layers"):
        return language_model.layers
    language_decoder = getattr(language_model, "model", None)
    if language_decoder is not None and hasattr(language_decoder, "layers"):
        return language_decoder.layers
    raise AttributeError(
        "Unable to locate decoder layers in `unwrap().layers`, "
        "`unwrap().model.layers`, or `unwrap().language_model.layers`"
    )


def get_sparse_attention_indexer_cache_info(
    model,
    num_blocks,
    block_size,
    batch_size=None,
    total_kv_tokens=None,
    request_seq_lens=None,
):
    """Allocate per-layer auxiliary indexer caches for sparse-attention wrappers.

    Despite the older DSA-oriented naming in surrounding code, this helper is
    also used by DeepSeek V4's custom sparse attention path, whose ratio=4
    layers carry a distinct learned indexer.

    GLM-5.2 IndexShare decides whether a layer owns cache; V4 compression
    decides how many blocks each allocated cache needs. DFlash/DSpark draft
    layers are Qwen3 GQA and are skipped: they are not part of the target
    sparse-indexer stack.

    For V4 the indexer cache is purely compressed (no sliding window): the
    reference allocates ``[max_batch_size, max_seq_len // compress_ratio,
    index_head_dim]`` (model.py:399). When ``batch_size`` and
    ``total_kv_tokens`` are provided we size the paged cache to
    ``total_kv_tokens // compress_ratio`` slots instead of the full pool.
    """
    model_config = model.model_config
    mla_config = model_config.mla_config
    try:
        decoder_layers = _resolve_decoder_layers(model)
    except AttributeError:
        decoder_layers = None

    has_sparse_indexer = False
    if decoder_layers is not None:
        has_sparse_indexer = any(
            _layer_uses_sparse_attention_indexer(
                _resolve_decoder_attention_layer(layer, preserve_attention_wrapper=True)
            )
            for layer in decoder_layers
        )

    mla_requires_indexer = (
        mla_config is not None and mla_config.mla_cls is not None and mla_config.mla_cls.requires_indexer_cache()
    )
    if not has_sparse_indexer and not mla_requires_indexer:
        return {}

    is_v4_model = _is_v4_model(model)
    # GLM-5.2 IndexShare is a layer-selection rule: shared layers reuse top-k and own no cache.
    glm5_indexer_types = _get_glm5_indexshare_indexer_types(model)
    num_draft_layers = _draft_layer_count(model_config)
    num_target_layers = max(int(model.num_hidden_layers) - num_draft_layers, 0)
    indexer_cache_by_layers = {}
    indexer_scale_cache_by_layers = {}
    indexer_cache_per_token = 0
    for i in range(model.num_hidden_layers):
        # Qwen3 GQA draft is not part of the target GLM5/DSA indexer stack.
        if num_draft_layers and i >= num_target_layers:
            continue
        try:
            owns_indexer_cache = _glm5_indexshare_layer_owns_indexer_cache(glm5_indexer_types, i)
        except ValueError as err:
            raise ValueError(
                f"Invalid GLM5 indexer_types for layer {i}/{model.num_hidden_layers}: {glm5_indexer_types}"
            ) from err
        if not owns_indexer_cache:
            continue

        attention_layer = (
            _resolve_decoder_attention_layer(
                decoder_layers[i],
                preserve_attention_wrapper=True,
            )
            if decoder_layers is not None and i < len(decoder_layers)
            else None
        )
        if attention_layer is not None and not _layer_uses_sparse_attention_indexer(attention_layer):
            continue

        # Instance lookup keeps working through compile wrappers (OptimizedModule
        # forwards attribute access to _orig_mod) and picks up bound methods; the
        # ismethod guard keeps spec-less mocks on the legacy resolution path.
        allocator = getattr(attention_layer, "allocate_indexer_cache", None)
        if inspect.ismethod(allocator):
            result = allocator(num_blocks, block_size, batch_size, total_kv_tokens)
            if not (isinstance(result, tuple) and len(result) == 3):
                raise TypeError(
                    "allocate_indexer_cache must return a 3-tuple (cache, num_blocks, block_size), "
                    f"got {type(result).__name__}"
                )
            cache, eff_num_blocks, eff_block_size = result
            if not isinstance(cache, torch.Tensor) or cache.device.type != "meta":
                raise TypeError(f"allocate_indexer_cache must return a meta-device tensor, got {type(cache).__name__}")
            # Failing fast on invalid spans beats a max(..., 1) guard: a protocol
            # violation should surface here, not skew per-token accounting.
            if (
                not isinstance(eff_num_blocks, int)
                or not isinstance(eff_block_size, int)
                or eff_num_blocks <= 0
                or eff_block_size <= 0
            ):
                raise ValueError(
                    "allocate_indexer_cache must return positive block spans, got "
                    f"(num_blocks={eff_num_blocks!r}, block_size={eff_block_size!r})"
                )
            indexer_cache_by_layers[i] = cache
            indexer_cache_per_token += bytes_of_tensor(cache) / (eff_num_blocks * eff_block_size)
            continue

        cache_width = _resolve_sparse_attention_indexer_cache_width(model, attention_layer)
        if cache_width is None:
            continue

        cache_dtype = _resolve_indexer_cache_dtype(model, i, attention_layer)

        indexer_num_blocks = _resolve_sparse_attention_indexer_num_blocks(
            is_v4_model,
            attention_layer,
            num_blocks,
            block_size,
            batch_size,
            total_kv_tokens,
        )

        from .cache_layout import attention_cache_layout

        layout = attention_cache_layout(model, attention_layer, cache_dtype)
        if layout is not None and layout.shard_indexer_tokens:
            indexer_num_blocks = _owner_local_page_count(
                model, indexer_num_blocks, block_size, batch_size, total_kv_tokens, request_seq_lens
            )

        indexer_cache_by_layers[i] = torch.empty(
            [
                indexer_num_blocks,
                block_size,
                cache_width,
            ],
            dtype=cache_dtype,
            device="meta",
        )
        is_v41 = _is_deepseek_v41_config(model.model_config.hf_config) or _is_deepseek_v41_config(
            getattr(model, "text_config", None)
        )
        if layout is not None:
            indexer_scale_cache_by_layers[i] = torch.empty(
                [indexer_num_blocks, block_size, layout.indexer_scale_width],
                dtype=layout.indexer_scale_dtype,
                device="meta",
            )
        if is_v41:
            indexer_scale_cache_by_layers[i] = torch.empty(
                [indexer_num_blocks, block_size, (cache_width + 32 - 1) // 32],
                dtype=torch.float8_e8m0fnu,
                device="meta",
            )
            role = resolve_csa2_layer_role(model.text_config, i)
            owner = role.index_k_owner
            if owner is not None and owner != i and owner in indexer_cache_by_layers:
                indexer_cache_by_layers[i] = indexer_cache_by_layers[owner]
                if owner in indexer_scale_cache_by_layers:
                    indexer_scale_cache_by_layers[i] = indexer_scale_cache_by_layers[owner]
                continue
        cache_bytes = bytes_of_tensor(indexer_cache_by_layers[i])
        if is_v41 or layout is not None:
            cache_bytes += bytes_of_tensor(indexer_scale_cache_by_layers[i])
        indexer_cache_per_token += cache_bytes / max(num_blocks * block_size, 1)

    return {
        "indexer_cache_by_layers": indexer_cache_by_layers,
        "indexer_scale_cache_by_layers": indexer_scale_cache_by_layers,
        "indexer_cache_per_token": indexer_cache_per_token,
    }


def generate_inputs_varlen(model, requests: list[RequestInfo], block_size):
    """
    requests: List[RequestInfo], each dict represents a request, containing keys: query_len, seq_len, is_decode
    """
    model_config = model.model_config
    num_mtp_tokens = _mtp_token_count(model_config)
    draft_block = int(model_config.draft_block_size()) if config_has_draft_spec(model_config) else 0
    dflash_spec_tokens = max(draft_block - 1, 0)

    batch_size = len(requests)
    if batch_size == 0:
        return {}

    query_lens = [r.query_len for r in requests]
    seq_lens = [r.seq_len for r in requests]
    is_decode_list = [r.is_decode for r in requests]
    image_kwargs = {}
    if model.is_vl_model:
        # P0-14: varlen requests used to drop the image inputs
        # silently. Generate the same multimodal inputs as the
        # uniform path, mirroring its per-request semantics: every
        # sequence grows by the image tokens, only prefill queries
        # consume them, and decode-only batches remove the image
        # input from forward while still accounting for the tokens.
        #
        # Chunks of the same request carry the image geometry only on the
        # chunk that consumes the image placeholders (the serving-side
        # chunk planner attaches it to the request's first chunk); the
        # text-only chunks pass ``image_*=None`` and are legal alongside
        # image-bearing rows.
        for idx, request in enumerate(requests):
            # Review (ChenHuiwen round 5): a request carrying partial image
            # geometry (e.g. image_batch_size set while height/width are
            # missing) used to slip into the image-bearing list, generate no
            # image inputs, and silently simulate a text-only request. Fail
            # fast on any partial configuration instead.
            geometry = (request.image_batch_size, request.image_height, request.image_width)
            if any(v is not None for v in geometry) and not all(v is not None for v in geometry):
                raise ValueError(
                    "varlen request carries partial image geometry; set all of "
                    "image_batch_size/image_height/image_width or none of them "
                    f"(image_batch_size={request.image_batch_size}, "
                    f"image_height={request.image_height}, "
                    f"image_width={request.image_width}) at index {idx}"
                )
        per_request_images = [request.images for request in requests]
        if any(images is not None for images in per_request_images):
            # P1-02: per-request heterogeneous images. Each request carries its
            # own ordered spec list, so the batch may mix counts and sizes; the
            # scalar uniformity requirement below only applies to the legacy
            # representation.
            for idx, request in enumerate(requests):
                if request.images is not None and any(
                    value is not None for value in (request.image_batch_size, request.image_height, request.image_width)
                ):
                    raise ValueError(
                        "varlen request carries both per-image 'images' and the scalar "
                        f"image_batch_size/image_height/image_width at index {idx}; use one representation"
                    )
            if any(is_decode_list) and not all(is_decode_list):
                raise ValueError(
                    "varlen multimodal batch with mixed prefill/decode requests "
                    f"is not supported: is_decode_list={is_decode_list}"
                )
            groups = [tuple(images or ()) for images in per_request_images]
            image_kwargs = generate_image_inputs_for_specs(
                model,
                groups,
                sum(1 for group in groups if group),
            )
            per_request_tokens = image_kwargs.pop("per_request_image_tokens", [0] * len(groups))
            image_kwargs.pop("per_image", None)
            image_kwargs.pop("num_image_tokens", None)
            included_flags = {requests[idx].image_tokens_included for idx, group in enumerate(groups) if group}
            if len(included_flags) > 1:
                raise ValueError(
                    "varlen multimodal batch must use a uniform image_tokens_included "
                    f"contract across image-bearing requests, got {sorted(included_flags)}"
                )
            if included_flags and not included_flags.pop():
                seq_lens = [sl + tokens for sl, tokens in zip(seq_lens, per_request_tokens)]
                if not all(is_decode_list):
                    query_lens = [ql + tokens for ql, tokens in zip(query_lens, per_request_tokens)]
            if all(is_decode_list):
                image_kwargs = {}
            image_requests = []
        else:
            image_requests = [
                (idx, request) for idx, request in enumerate(requests) if request.image_batch_size is not None
            ]
        if image_requests:
            first_image = image_requests[0][1]
            for idx, request in image_requests[1:]:
                if (
                    request.image_batch_size != first_image.image_batch_size
                    or request.image_height != first_image.image_height
                    or request.image_width != first_image.image_width
                ):
                    raise ValueError(
                        "varlen multimodal batch requires uniform image parameters "
                        "across image-bearing requests, got "
                        f"(image_batch_size={first_image.image_batch_size}, image_height={first_image.image_height}, "
                        f"image_width={first_image.image_width}) and "
                        f"(image_batch_size={request.image_batch_size}, image_height={request.image_height}, "
                        f"image_width={request.image_width}) at index {idx}"
                    )
            if any(is_decode_list) and not all(is_decode_list):
                # The packed forward consumes the image kwargs once for
                # the whole batch; a mixed prefill/decode batch has no
                # defined placeholder semantics for the decode rows.
                raise ValueError(
                    "varlen multimodal batch with mixed prefill/decode requests "
                    f"is not supported: is_decode_list={is_decode_list}"
                )
            image_kwargs = generate_image_inputs(
                model,
                first_image.image_batch_size,
                first_image.image_height,
                first_image.image_width,
                len(image_requests),
                concurrency_is_per_rank=True,
            )
            num_image_tokens = image_kwargs.pop("num_image_tokens", 0)
            # per-image geometry and provenance are input-generation
            # metadata, not model forward inputs.
            image_kwargs.pop("per_image", None)
            image_kwargs.pop("image_resize_source", None)
            if num_image_tokens:
                # Only the image-bearing rows grow by their image tokens
                # (each such row carries the per-request image batch) — unless
                # the caller already folded the image token budget into the
                # per-row lengths (chunk-plan rows; see
                # RequestInfo.image_tokens_included). The flag must be uniform
                # across the image-bearing rows so one packed forward has a
                # single length contract.
                image_row_set = {idx for idx, _ in image_requests}
                included_flags = {requests[idx].image_tokens_included for idx, _ in image_requests}
                if len(included_flags) > 1:
                    raise ValueError(
                        "varlen multimodal batch must use a uniform image_tokens_included "
                        "contract across image-bearing requests, got "
                        f"{sorted(included_flags)}"
                    )
                image_tokens_included = included_flags.pop()
                if not image_tokens_included:
                    seq_lens = [
                        sl + (num_image_tokens if idx in image_row_set else 0) for idx, sl in enumerate(seq_lens)
                    ]
                if all(is_decode_list):
                    # In the decode phase the image input is removed, but
                    # the image tokens still count toward content_length.
                    image_kwargs = {}
                elif not image_tokens_included:
                    query_lens = [
                        ql + (num_image_tokens if idx in image_row_set else 0) for idx, ql in enumerate(query_lens)
                    ]
        else:
            # Whole batch declares no image geometry (the R3 gate: a VL
            # model running a text-only varlen batch must not be silent).
            # Partial configurations never reach here — they are rejected
            # by the completeness check above — so this branch is either a
            # genuinely text-only batch or chunked-prefill text-only chunks
            # (image_*=None by design, they mix with image-bearing rows).
            # The warning is emitted once per model_id (profiling loops run
            # many text-only forwards; see _VARLEN_TEXT_ONLY_WARNED_MODELS).
            model_id = getattr(model, "model_id", "")
            if model_id not in _VARLEN_TEXT_ONLY_WARNED_MODELS:
                logger.warning(
                    "varlen requests missing image geometry; image inputs skipped "
                    "(text-only batch on a vision-language model, model_id=%s)",
                    model_id,
                )
                _VARLEN_TEXT_ONLY_WARNED_MODELS.add(model_id)
    num_tokens = sum(query_lens)

    parallel_config = model_config.parallel_config
    pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
    pcp_metadata = {}
    pcp_start_pos = None
    if pcp_size > 1 and model_config.hf_config.model_type in ("kimi_k3", "kimi_k31"):
        if any(is_decode_list):
            raise UnsupportedPCPConfigurationError("Kimi K3/K3.1 PCP > 1 supports pure Prefill only")
        layout = PCPBatchLayout(tuple(query_lens), tuple(seq_lens), tuple(is_decode_list), pcp_size)
        contexts = {seq - query for query, seq in zip(query_lens, seq_lens)}
        if len(contexts) == 1:
            pcp_start_pos = next(iter(contexts))
        query_lens = list(layout.local_lens)
        seq_lens = [
            max(seq, seq - query + local) for seq, query, local in zip(layout.seq_lens, layout.query_lens, query_lens)
        ]
        num_tokens = sum(query_lens)
        pcp_metadata = layout.metadata()
    elif pcp_size > 1:
        projected = [
            (ql, sl, max(sl - ql, 0)) if is_decode else project_pcp_prefill_lengths(ql, sl, max(sl - ql, 0), pcp_size)
            for ql, sl, is_decode in zip(query_lens, seq_lens, is_decode_list)
        ]
        query_lens = [ql for ql, _, _ in projected]
        seq_lens = [sl for _, sl, _ in projected]
        context_lens = [cl for _, _, cl in projected]
        # ``query_lens`` is the rank-local slice now, so ``seq_len - query_len``
        # no longer lands on the cached prefix. The prefix is carried verbatim in
        # ``context_lens``; use it for the absolute start position exactly like
        # the uniform entry does with ``context_length``.
        if len(set(context_lens)) == 1:
            pcp_start_pos = context_lens[0]
        num_tokens = sum(query_lens)
        if not any(is_decode_list):
            # Restored-batch layers (KDA, Indexer/KV cache writes) gather the rank
            # slices back into causal order, so they need the row permutations and
            # the padded global lengths for their per-request cost split. Decode
            # rows are never token-sharded, so mixed batches keep the local path.
            pcp_metadata = build_pcp_batch_metadata(query_lens, seq_lens, pcp_size, context_lens)

    query_start_loc = [0]
    for ql in query_lens:
        query_start_loc.append(query_start_loc[-1] + ql)
    query_start_loc = torch.tensor(query_start_loc, dtype=torch.long)

    seq_lens_t = torch.tensor(seq_lens, dtype=torch.long)
    query_len_t = torch.tensor(query_lens, dtype=torch.long)

    max_total_seq_len = int(max(seq_lens))
    speculative_tail = max(num_mtp_tokens, dflash_spec_tokens) + 1
    total_kv_tokens = sum(seq_lens) + batch_size * speculative_tail
    num_blocks = (total_kv_tokens + block_size - 1) // block_size
    # Decode Context Parallel stores only ``1 / dcp`` of each sequence's tokens on
    # a card, so where that shard is a real per-card saving the physical KV footprint
    # shrinks accordingly (per-token cost is invariant; bytes and the num_blocks
    # denominator scale together in ``_get_kv_cache_info``). The factor is layout-
    # dependent -- ``dcp`` for MLA, capped by TP KV replication for GQA, 1 for SFA;
    # see ``dcp_kv_token_capacity_factor``.
    kv_num_blocks = dcp_sharded_num_blocks(model, num_blocks)
    max_num_blocks_per_seq = (max_total_seq_len + block_size - 1) // block_size
    block_table_tensor = torch.empty((batch_size, max_num_blocks_per_seq), dtype=torch.long, device="meta")
    slot_mapping = torch.empty((num_tokens,), dtype=torch.long, device="meta")
    compressed_slot_mapping = torch.empty((num_tokens,), dtype=torch.long, device="meta")

    attn_meta = AttentionMetadataTensorCast(
        query_start_loc=query_start_loc,
        query_lens=query_len_t,
        seq_lens=seq_lens_t,
        query_lens_values=list(query_lens),
        seq_lens_values=list(seq_lens),
        is_decode_values=list(is_decode_list),
        num_spec=max(speculative_tail - 1, 0),
        block_table_tensor=block_table_tensor,
        slot_mapping=slot_mapping,
        max_total_seq_len=max_total_seq_len,
        start_pos=(
            pcp_start_pos
            if pcp_size > 1
            else (seq_lens[0] - query_lens[0] if len(set(s - q for s, q in zip(seq_lens, query_lens))) == 1 else None)
        ),
        compressed_slot_mapping=compressed_slot_mapping,
        **pcp_metadata,
    )

    input_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
    position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
    if model.model_config.hf_config.model_type == "deepseek_v41" and "pixel_values" in image_kwargs:
        # Same contract as the uniform path (prepare_multimodal_embeddings
        # requires these metadata when pixel_values are present); the varlen
        # path used to omit them and fail the model's input contract (review:
        # zhangzhenyu round 6).
        image_kwargs["image_token_types"] = torch.empty_like(input_ids, dtype=torch.int8)
        image_kwargs["image_token_mask"] = torch.empty_like(input_ids, dtype=torch.bool)

    kv_cache_by_layers, kv_cache_per_token = get_kv_cache_info(
        model,
        kv_num_blocks,
        block_size,
        batch_size,
        total_kv_tokens,
        seq_lens,
        speculative_tail,
        num_blocks,
    )
    _set_mxfp_qfa_inputs(model, attn_meta, kv_cache_by_layers)
    compressed_cache_by_source, compressed_scale_cache_by_source, compressed_cache_per_token = (
        _get_deepseek_v41_compressed_cache_info(model, block_size, batch_size, total_kv_tokens)
    )

    sampling_meta = SamplingMetadata(query_start_loc=query_start_loc)
    # Pure decode batches use the common verification window. Mixed MTP batches
    # instead record one selection row for prefill and a window for each decode.
    # Short decode windows use ordinary per-request selection.
    # When enabled, pass the per-request query_lens list so packed offsets honor varlen batches.
    use_mtp_spec_decode = (
        num_mtp_tokens > 0 and all(is_decode_list) and all(query_len >= num_mtp_tokens + 1 for query_len in query_lens)
    )
    use_dflash_spec_decode = (
        dflash_spec_tokens > 0 and all(is_decode_list) and all(query_len >= draft_block for query_len in query_lens)
    )
    dspark_cfg = getattr(model_config, "dspark_config", None)
    adaptive = dspark_cfg is not None and dspark_cfg.adaptive_verification
    # Full verification reuses the fixed path exactly, including aux and sampler layout.
    if adaptive and all(is_decode_list) and any(q != draft_block for q in query_lens):
        sampling_meta.spec_decode_metadata = SpecDecodeMetadata(
            torch.arange(sum(query_lens), device=query_start_loc.device, dtype=torch.long),
            batch_size,
            dflash_spec_tokens,
            tuple(query_lens),
            adaptive_verification=True,
        )
        sampling_meta.selected_token_indices = None
    elif num_mtp_tokens > 0 and any(is_decode_list) and not all(is_decode_list):
        indices = []
        lengths = []
        offset = 0
        for ql, decode in zip(query_lens, is_decode_list):
            length = num_mtp_tokens + 1 if decode else 1
            if ql < length:
                raise ValueError("Mixed MTP decode requires a full verification window")
            indices.extend(range(offset + ql - length, offset + ql))
            lengths.append(length)
            offset += ql
        sampling_meta.spec_decode_metadata = SpecDecodeMetadata(
            torch.tensor(indices, device=query_start_loc.device, dtype=torch.long),
            len(lengths),
            num_mtp_tokens,
            tuple(lengths),
        )
        sampling_meta.selected_token_indices = None
    elif use_mtp_spec_decode:
        sampling_meta.spec_decode_metadata = _build_spec_decode_metadata(
            query_start_loc,
            query_lens,
            num_mtp_tokens,
        )
        sampling_meta.selected_token_indices = None
    elif use_dflash_spec_decode:
        sampling_meta.spec_decode_metadata = _build_spec_decode_metadata(
            query_start_loc,
            query_lens,
            dflash_spec_tokens,
        )
        sampling_meta.selected_token_indices = None
    elif num_mtp_tokens > 0 and all(is_decode_list):
        sampling_meta.selected_token_indices = None
    elif (
        num_mtp_tokens == 0
        and any(is_decode_list)
        and getattr(getattr(model_config, "mtp_config", None), "num_speculative_tokens", None) is not None
    ):
        # An explicit zero-step rollout still samples one target token per request.
        sampling_meta.selected_token_indices = query_start_loc[1:] - 1
    else:
        selected_token_indices = []

        pos = 0
        for ql, decode in zip(query_lens, is_decode_list):
            if decode:
                selected_token_indices.extend(range(pos, pos + ql))
            else:
                selected_token_indices.append(pos + ql - 1)
            pos += ql
        sampling_meta.selected_token_indices = torch.tensor(selected_token_indices, dtype=torch.long, device="meta")

    _configure_pcp_sampling(sampling_meta, attn_meta, model)

    kwargs = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "attention_meta": attn_meta,
        "kv_cache_by_layers": kv_cache_by_layers,
        "kv_cache_excluded_layer_indices": kv_cache_excluded_layer_indices(model),
        "sampling_metadata": sampling_meta,
        "kv_cache_per_token": kv_cache_per_token,
    }
    if _is_deepseek_v41_config(model.model_config.hf_config):
        kwargs["csa2_state"] = _get_deepseek_v41_state(model, requests)
        if all(request.is_decode for request in requests):
            _seed_deepseek_v41_draft_windows(model, kwargs["csa2_state"], batch_size)
        kwargs["engram_hash_state"] = _get_deepseek_v41_engram_state(model, requests)
        kwargs["engram_token_ids"] = torch.empty_like(input_ids)
        if "image_token_mask" in image_kwargs:
            # Mirrors the uniform path: the engram routing needs the image
            # mask whenever image tokens are present (review: zhangzhenyu
            # round 6).
            kwargs["engram_token_mask"] = torch.empty_like(input_ids, dtype=torch.bool)
        kwargs["csa2_cache_ownership"] = _get_deepseek_v41_cache_ownership(model)
        kwargs["compressed_kv_cache_by_source"] = compressed_cache_by_source
        kwargs["compressed_kv_scale_cache_by_source"] = compressed_scale_cache_by_source
        kwargs["compressed_kv_cache_per_token"] = compressed_cache_per_token

    sparse_attention_indexer_cache = get_sparse_attention_indexer_cache_info(
        model, num_blocks, block_size, batch_size, total_kv_tokens, [s + speculative_tail for s in seq_lens]
    )
    kwargs.update(sparse_attention_indexer_cache)

    if model.model_config.hf_config.model_type in (
        "qwen3_next",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "qwen4_exp",
    ):
        cache_positions = []
        first_context_length = 0
        for request in requests:
            context_length = request.context_length or max(request.seq_len - request.query_len, 0)
            if not cache_positions:
                first_context_length = context_length
            cache_positions.append(
                torch.arange(
                    context_length,
                    context_length + request.query_len,
                    dtype=torch.long,
                    device="cpu",
                )
            )
        cache_position = torch.cat(cache_positions)
        cache_position.tensor_cast_query_lens = tuple(query_lens)
        cache_position.tensor_cast_is_decode = tuple(is_decode_list)
        cache_position.tensor_cast_has_previous_state = first_context_length > 0
        cache_position.tensor_cast_base_decode_query_lens = tuple(
            1 if is_decode and num_mtp_tokens > 0 else query_len
            for query_len, is_decode in zip(query_lens, is_decode_list)
        )
        cache_position.tensor_cast_num_mtp_tokens = num_mtp_tokens
        cache_position.tensor_cast_effective_decode_steps = tuple(
            query_len if is_decode else 0 for query_len, is_decode in zip(query_lens, is_decode_list)
        )
        kwargs["cache_position"] = cache_position

    kwargs.update(image_kwargs)
    return kwargs


def _deepseek_v41_image_grid(image_height: int, image_width: int, vision_config) -> tuple[int, int, int, int]:
    """Return ViT and LLM grid sizes using the reference V4.1 resize rules."""
    patch = int(vision_config.patch_size)
    ratio = int(vision_config.downsample_ratio)
    width = int(image_width)
    height = int(image_height)
    max_wh_ratio = getattr(vision_config, "max_wh_ratio", None)
    if max_wh_ratio is not None and width > height * float(max_wh_ratio):
        width = int(height * float(max_wh_ratio))
    min_pixels = int(getattr(vision_config, "min_pixels", 0) or 0)
    if 0 < width * height < min_pixels:
        scale = math.sqrt(min_pixels / (width * height))
        width = int(width * scale)
        height = int(height * scale)

    best_width = math.ceil(width / patch) * patch
    best_height = math.ceil(height / patch) * patch

    def grids(pixel_height: int, pixel_width: int) -> tuple[int, int, int, int]:
        vit_h, vit_w = pixel_height // patch, pixel_width // patch
        llm_h = math.ceil(vit_h / ratio)
        llm_w = math.ceil(vit_w / ratio)
        return vit_h, vit_w, llm_h, llm_w

    vit_h, vit_w, llm_h, llm_w = grids(best_height, best_width)
    max_tokens = int(getattr(vision_config, "max_image_tokens", 1024))
    if llm_h * (llm_w + 1) + VISION_IMAGE_BOUNDARY_TOKEN_COUNT > max_tokens:
        aspect = height / width
        max_w_float = math.sqrt((max_tokens - 2) / aspect + 0.25) - 0.5
        max_h_float = max_w_float * aspect
        cell = patch * ratio
        if max_w_float < 1.0:
            best_height, best_width = ((max_tokens - 2) // 2 * cell, cell)
        elif max_h_float < 1.0:
            best_height, best_width = (cell, (max_tokens - 3) * cell)
        else:
            scale = min(
                math.floor(max_w_float) * cell / width,
                math.floor(max_h_float) * cell / height,
            )
            best_height = math.floor(height * scale / patch) * patch
            best_width = math.floor(width * scale / patch) * patch
        vit_h, vit_w, llm_h, llm_w = grids(best_height, best_width)
    return vit_h, vit_w, llm_h, llm_w


def _generate_deepseek_v41_image_inputs(
    model,
    image_batch_size: int,
    image_height: int,
    image_width: int,
    concurrency: int,
    concurrency_is_per_rank: bool = False,
) -> dict[str, Any]:
    """Generate DeepSeek V4.1 image inputs (model-specific layout).

    ``concurrency_is_per_rank`` follows the shared ``generate_image_inputs``
    contract: when the caller already holds the per-rank request list (the
    varlen path), the DP division must not run a second time (review:
    zhangzhenyu round 6 — the varlen path passes per-rank concurrency, so
    dividing again under-produced the images under DP>1).
    """
    vision_config = model.model_config.hf_config.vision_config
    vit_h, vit_w, llm_h, llm_w = _deepseek_v41_image_grid(image_height, image_width, vision_config)
    patch = int(vision_config.patch_size)
    channels = int(getattr(vision_config, "in_channels", 3))
    parallel_config = model.model_config.parallel_config
    if concurrency_is_per_rank:
        batch_size = concurrency
    else:
        batch_size = (concurrency + parallel_config.data_parallel_size - 1) // parallel_config.data_parallel_size
    num_images = batch_size * int(image_batch_size)
    pixel_values = torch.empty(
        num_images,
        vit_h * vit_w,
        channels,
        patch,
        patch,
        dtype=model.model_config.dtype,
        device="meta",
    )
    image_span_tokens = llm_h * (llm_w + 1) + VISION_IMAGE_BOUNDARY_TOKEN_COUNT
    return {
        "pixel_values": pixel_values,
        "vision_grid_height": vit_h,
        "vision_grid_width": vit_w,
        "num_image_tokens": int(image_batch_size) * image_span_tokens,
    }


def _generate_step5_image_inputs(
    model,
    image_batch_size: int,
    image_height: int,
    image_width: int,
    concurrency: int,
) -> dict[str, Any]:
    """Return Step5 image tensors using the patch-aligned vision geometry."""
    vision_config = model.model_config.hf_config.vision_config
    patch = vision_config.patch_size
    # Guard the modulo before it can fail as ZeroDivisionError/NoneType ops.
    if not isinstance(patch, int) or patch <= 0:
        raise ValueError(f"Step5 vision_config.patch_size must be a positive integer, got {patch!r}")
    if image_height % patch or image_width % patch:
        raise ValueError("Step5 image dimensions must be multiples of the vision patch size")
    parallel_config = model.model_config.parallel_config
    batch_size = (concurrency + parallel_config.data_parallel_size - 1) // parallel_config.data_parallel_size
    # Two stride-2 downsamplers reduce each patch grid axis by 4 before the projector.
    grid_h, grid_w = image_height // patch, image_width // patch
    pixel_values = torch.empty(
        batch_size * int(image_batch_size),
        3,
        image_height,
        image_width,
        dtype=model.model_config.dtype,
        device="meta",
    )
    return {
        "pixel_values": pixel_values,
        "num_image_tokens": int(image_batch_size)
        * (((grid_h + 3) // 4) * ((grid_w + 3) // 4) + VISION_IMAGE_BOUNDARY_TOKEN_COUNT),
    }


def get_multimodal_h2d_num_bytes(input_kwargs: Mapping[str, Any]) -> int:
    """Return bytes for multimodal payloads that vLLM copies to the device."""
    num_bytes = 0
    for key in ("pixel_values", "image_embeds"):
        value = input_kwargs.get(key)
        if value is not None:
            num_bytes += math.ceil(bytes_of_tensor(value))
    return num_bytes


def get_inputs_num_bytes(model, requests: list[RequestInfo], block_size: int) -> int:
    """
    Get the number of bytes of the input tensors.
    """
    input_kwargs = generate_inputs_varlen(model, requests, block_size)
    inputs_num_bytes = 0
    inputs_num_bytes += bytes_of_tensor(input_kwargs["input_ids"])
    inputs_num_bytes += bytes_of_tensor(input_kwargs["position_ids"])
    inputs_num_bytes += bytes_of_tensor(input_kwargs["attention_meta"].query_start_loc)
    inputs_num_bytes += bytes_of_tensor(input_kwargs["attention_meta"].seq_lens)
    inputs_num_bytes += bytes_of_tensor(input_kwargs["attention_meta"].query_lens)
    inputs_num_bytes += bytes_of_tensor(input_kwargs["attention_meta"].block_table_tensor)
    inputs_num_bytes += bytes_of_tensor(input_kwargs["attention_meta"].slot_mapping)
    # vLLM transfers multimodal payloads to the device, while keeping
    # image_grid_thw on the host as encoder metadata.
    inputs_num_bytes += get_multimodal_h2d_num_bytes(input_kwargs)
    return inputs_num_bytes


def collect_cache_memory(model, input_kwargs) -> CacheMemoryInventory:
    """Collect cache capacities and identities, including model-specific fixed state."""
    excluded = kv_cache_excluded_layer_indices(model)
    inventory = collect_cache_inventory(input_kwargs, excluded)
    extra_entries = collect_model_cache_memory_entries(model, input_kwargs, excluded)
    return CacheMemoryInventory(inventory.entries + extra_entries)


def collect_cache_inventory(input_kwargs, excluded):
    entries = []
    seen = set()
    for cache_field in (
        "kv_cache_by_layers",
        "indexer_cache_by_layers",
        "indexer_scale_cache_by_layers",
        "compressed_kv_cache_by_source",
        "compressed_kv_scale_cache_by_source",
    ):
        for key, tensor in input_kwargs.get(cache_field, {}).items():
            if cache_field == "kv_cache_by_layers" and key in excluded:
                continue
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            size = bytes_of_tensor(tensor)
            fixed = getattr(tensor, "tensor_cast_fixed_cache", False)
            layer_index = key if cache_field.endswith("_by_layers") and isinstance(key, int) else None
            entries.append(CacheMemoryEntry(f"{cache_field}:{key}", (tensor,), size, 0 if fixed else size, layer_index))
    return CacheMemoryInventory(tuple(entries))


def explicit_layout_capacity_bytes_per_token(model, input_kwargs):
    """Per-global-token device bytes for explicitly declared packed cache layouts.

    Physical transfer costs remain separate. Page rounding is an allocation
    overhead, not part of the marginal token cost used to size the serving pool.
    Return None for legacy layouts, which keep their existing capacity factor.
    """
    from .cache_layout import attention_cache_layout

    layout = attention_cache_layout(model)
    if layout is None:
        return None
    owners = model.model_config.parallel_config.decode_context_parallel_size
    excluded = kv_cache_excluded_layer_indices(model)
    target_layers = model.num_hidden_layers - _draft_layer_count(model.model_config)
    inner = getattr(model, "_inner", None)
    draft_hf = getattr(inner, "draft_hf_config", None)
    total = 0.0
    seen = set()
    for cache_field in ("kv_cache_by_layers", "indexer_cache_by_layers", "indexer_scale_cache_by_layers"):
        for layer, tensor in input_kwargs.get(cache_field, {}).items():
            if (cache_field == "kv_cache_by_layers" and layer in excluded) or id(tensor) in seen:
                continue
            if getattr(tensor, "tensor_cast_fixed_cache", False):
                continue
            seen.add(id(tensor))
            if cache_field == "kv_cache_by_layers":
                sharded = (
                    bool(getattr(draft_hf, "tensor_cast_draft_dcp", False))
                    if layer >= target_layers
                    else layout.shard_main_tokens
                )
            else:
                sharded = layout.shard_indexer_tokens
            # Conventional GQA draft caches have a leading K/V axis;
            # packed latent/indexer caches start directly with pages and rows.
            page_axis = 1 if tensor.ndim == 5 else 0
            row_bytes = bytes_of_tensor(tensor) / (tensor.shape[page_axis] * tensor.shape[page_axis + 1])
            total += row_bytes / (owners if sharded else 1)
    return total
