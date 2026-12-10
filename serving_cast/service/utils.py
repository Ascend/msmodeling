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

import argparse
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, TypedDict

import yaml

from tensor_cast.core.vision_geometry import ImageSpec
from tensor_cast.model_config import ParallelConfig

from .multimodal import BinImages, parse_bin_images
from tensor_cast.pipeline_parallel import UnsupportedPPConfigurationError as UnsupportedPPConfigurationError

logger = logging.getLogger(__name__)


LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "fatal": logging.FATAL,
    "critical": logging.CRITICAL,
}
LIMIT_COUNT = 1e8
DEFAULT_MAX_SEARCH_COMBINATIONS = 100
BYTES_TO_GB = 1024**3
MAX_ITER_NUMS = 10
HISTORICAL_DEFAULT_MAX_BATCHED_TOKENS = 8192
AUTO_MAX_BATCHED_TOKENS_FACTORS = (4, 2, 1)

COMMON_COLUMNS = [
    "device_name",
    "num_devices",
    "model_id",
    "quantize_linear_action",
    "quantize_attention_action",
    "input_length",
    "output_length",
    "effective_input_length",
    "max_batched_tokens",
    "prefill_num_chunks",
    "concurrency",
    "ttft",
    "tpot",
    "token/s",
    "token/s/device",
    "parallel",
    "batch_size",
]


class MemoryInfo(TypedDict, total=False):
    total_device_memory_gb: float
    model_weight_size_gb: float
    kv_cache_size_gb: float
    forward_kv_cache_size_gb: float
    model_activation_size_gb: float
    reserved_memory_gb: float
    device_memory_available_gb: float


MEMORY_KEY_TO_COLUMN = {
    "model_weight_size_gb": "weight_GB",
    "kv_cache_size_gb": "kv_cache_GB",
    "model_activation_size_gb": "activation_GB",
    "device_memory_available_gb": "avail_GB",
}
MEMORY_COLUMNS = list(MEMORY_KEY_TO_COLUMN.values())
# Note: total_device_memory_gb and reserved_memory_gb are constant across
# configurations within the same device, so they are displayed only in the
# text header (OptimizerSummary._memory_info) rather than as table columns.

AGG_COLUMNS = COMMON_COLUMNS + ["percentage_breakdowns(p)", "percentage_breakdowns(d)"] + MEMORY_COLUMNS
# Vision-encoder accounting of a candidate (P1-05). Only appended to the result
# table when the workload actually carries images, so text-only runs keep the
# historical schema (review: stormchasingg).
IMAGE_COLUMNS = ["encoder_waves", "vision_time_ms"]
# Multimodal cache statistics of a candidate (P1-03/P1-04). Appended next to
# IMAGE_COLUMNS so an image-bearing run also reports the Encoder/Prefix cache
# behaviour; text-only runs keep the historical schema.
IMAGE_CACHE_COLUMNS = [
    "encoder_cache_hits",
    "encoder_cache_misses",
    "encoder_cache_GB",
    "prefix_cache_GB",
    # Images whose vision forward was actually removed by the cache. A partial
    # per-request hit stays in ``encoder_cache_hits`` but not here, so the
    # saving column never over-claims a visual-compute reduction.
    "encoder_vision_saved",
]
# Internal phase timing retained for diagnostics and PP>1 fallback paths. PP=1
# disaggregated Prefill throughput and QPS use request-average TTFT.
PREFILL_PHASE_MAKESPAN_COLUMN = "prefill_phase_makespan_ms"
DISAGG_COLUMNS = COMMON_COLUMNS.copy()
DISAGG_COLUMNS.insert(DISAGG_COLUMNS.index("concurrency"), PREFILL_PHASE_MAKESPAN_COLUMN)
DISAGG_COLUMNS += [
    "percentage_breakdowns",
    "profiling_sources",
    "profiling_source_scope",
    "profiling_result",
    "profiling_misses",
] + MEMORY_COLUMNS


# UnsupportedPPConfigurationError is imported from tensor_cast.pipeline_parallel
# and re-exported here for backward compatibility with existing callers.


@dataclass
class PrefillChunk:
    index: int
    query_len: int
    seq_len: int
    is_last_chunk: bool = False
    # True on the chunk that carries the request's image placeholders (the
    # request's first chunk: the chunk planner puts
    # the whole multimodal token budget into the request length and the
    # image-bearing chunk is the first one). Only this chunk receives image
    # forward inputs; later chunks of the same request are text-only.
    is_first_chunk: bool = False
    # Per-request image template (P1-02/P1-39). Set on the request's first
    # chunk so the forward can attribute images to the request that actually
    # declared them, instead of falling back to the distribution-wide template
    # (review: zhenyu_zhang -- a text-only bin inside a mixed distribution must
    # not be charged another bin's images).
    images: tuple = ()


@dataclass
class OptimizerData:
    input_length: Optional[int] = None
    length_distribution: Optional["LengthDistribution"] = None
    output_length: Optional[int] = None
    batch_size: Optional[int] = None
    image_batch_size: Optional[int] = None
    image_height: Optional[int] = None
    image_width: Optional[int] = None
    ttft_limits: Optional[float] = None
    tpot_limits: Optional[float] = None
    max_batched_tokens: Optional[int] = None
    max_concurrency: Optional[int] = None
    num_devices: Optional[int] = None
    serving_cost: Optional[float] = None
    num_mtp_tokens: Optional[int] = None
    mtp_acceptance_rate: Optional[list] = None
    dflash_block_size: Optional[int] = None
    dflash_acceptance_length: Optional[float] = None
    dspark_block_size: Optional[int] = None
    dspark_acceptance_length: Optional[float] = None
    dspark_adaptive_verification: bool = False
    dspark_adaptive_max_evaluations: int = 32
    dspark_markov_rank: Optional[int] = None
    speculative_method: Optional[str] = None
    """Set to 'mtp' for the new MTP entry (fold uses accept+1). None for legacy MTP / baseline."""
    acceptance_length: Optional[float] = None
    """Generic acceptance_length for the new MTP entry fold (clamp to n, then accept+1)."""
    prefill_devices_per_instance: Optional[int] = None
    decode_devices_per_instance: Optional[int] = None
    prefix_cache_hit_rate: float = 0.0
    concurrency_search_strategy: str = "exponential"
    # Ordered per-request image template resolved from a multimodal
    # length distribution (P1-02). Set by __post_init__; ``None`` means the
    # run carries images through the scalar image_* triple, or no images.
    distribution_images: Optional[tuple] = None
    # Maximum image patch tokens the vision encoder processes in one wave
    # (P1-05). ``None`` keeps the historical single-wave assumption.
    encoder_budget: Optional[int] = None
    # Processor (Host-side) cache hit rate — P1-01 conclusion: the framework has
    # no Host latency model (P1-31 is not implemented) and
    # ``enable_preprocessing_modeling`` only models the H2D copy, so a
    # processor-cache hit has **no device-side effect**: pixel_values shape,
    # image_grid_thw, H2D bytes and KV footprint are identical either way.
    # The field is therefore accepted and ignored; revisit when P1-31 lands.
    # Do not wire it into ttft/tpot without a Host-time model.
    processor_cache_hit_rate: Optional[float] = None
    # Multimodal Encoder/Prefix cache: one static reservation, two
    # measures: Encoder entries by projected visual tokens, Prefix by KV tokens.
    image_cache_capacity_mib: Optional[int] = None
    media_version: str = ""
    adapter_version: str = ""

    def __post_init__(self) -> None:
        """Fold a multimodal distribution's image config into the scalar fields.

        ``--input-length <file.yaml>`` is the only multimodal entry (P1-39 adds
        no CLI flag), so the bin-declared geometry has to become the
        ``image_batch_size/image_height/image_width`` trio the rest of the
        pipeline already understands. Bins must currently agree on one config;
        explicit CLI image parameters that disagree are rejected instead of
        being silently overwritten.
        """
        if self.dspark_adaptive_verification is True and self.length_distribution is not None:
            raise ValueError("Adaptive DSpark verification requires scalar input lengths")
        if self.length_distribution is None or not self.length_distribution.is_multimodal:
            return
        template = tuple(self.length_distribution.image_config() or ())
        if not template:
            return
        self.distribution_images = template
        distinct_sizes = {(spec.height, spec.width) for spec in template}
        explicit = (self.image_batch_size, self.image_height, self.image_width)
        if any(value is not None for value in explicit):
            # The scalar triple can only describe N identical images, so it can
            # represent the distribution only when every image shares one size.
            if len(distinct_sizes) != 1:
                raise ValueError(
                    "length distribution declares heterogeneous image sizes per request "
                    f"({len(distinct_sizes)} distinct sizes), which the scalar "
                    "image_batch_size/image_height/image_width cannot express; "
                    "remove the CLI image parameters and let the distribution drive it"
                )
            height, width = distinct_sizes.pop()
            declared = (len(template), height, width)
            if explicit != declared:
                raise ValueError(
                    "length distribution declares images "
                    f"(count={declared[0]}, height={height}, width={width}) but the CLI sets "
                    f"(image_batch_size={self.image_batch_size}, image_height={self.image_height}, "
                    f"image_width={self.image_width}); keep the image geometry in one place"
                )
            return
        if len(distinct_sizes) == 1:
            # Keep the historical scalar representation for the common
            # single-size case so every existing consumer keeps working.
            height, width = distinct_sizes.pop()
            self.image_batch_size, self.image_height, self.image_width = len(template), height, width

    def get_representative_rows(self, strategy: str = "mid") -> list[dict]:
        """
        Get representative rows for the length distribution based on the specified strategy.

        Args:
            strategy (str): The strategy to use for determining the representative point.
                Options are "mid", "min", or "max". Default is "mid".

        Returns:
            list[dict]: A list of dictionaries representing the representative rows. Each dictionary contains:
                - "num_input_tokens": The representative input token count for the bin.
                - "query_len": The effective input token count after applying prefix cache hit rate.
                - "request_ratio": The weight of the bin in the total weight of the distribution.
        """
        representative_rows = []
        total_weight = sum(bin_.weight for bin_ in self.length_distribution.bins)
        cache_hits = getattr(self, "_cache_prefix_tokens", None)
        cache_images = getattr(self, "_cache_image_hits", None)
        for index, bin_ in enumerate(self.length_distribution.bins):
            if strategy == "mid":
                representative_point = math.floor((bin_.min_tokens + bin_.max_tokens) / 2)
            elif strategy == "min":
                representative_point = bin_.min_tokens
            elif strategy == "max":
                representative_point = bin_.max_tokens
            else:
                raise ValueError(f"Unknown strategy: {strategy}")
            if cache_hits is not None:
                cached_prefix_tokens = int(cache_hits.get(index, 0))
            else:
                # prefix_cache_hit_rate is a fixed float number for now
                cached_prefix_tokens = math.floor(representative_point * self.prefix_cache_hit_rate)
            row = {
                "num_input_tokens": representative_point,
                "query_len": max(1, representative_point - cached_prefix_tokens),
                "request_ratio": bin_.weight / total_weight,
                # Declared per-image specs for this bin's representative
                # request. Token counts are resolved later, against a live
                # model, because they depend on the pixel budget. The key
                # is absent for text-only bins so the historical row shape
                # stays byte-identical.
                **({"images": bin_.images.specs(strategy=strategy)} if bin_.images is not None else {}),
            }
            if cache_hits is not None:
                # The stored prefix is measured on the full prompt (text +
                # image placeholders); expose it so the timeline does not add
                # the cached image span back to the query. ``cached_images``
                # lets the first chunk skip the vision tower when every image
                # of the request is an Encoder hit.
                row["cached_prefix_tokens"] = cached_prefix_tokens
                row["cached_images"] = int(cache_images.get(index, 0)) if cache_images is not None else 0
            representative_rows.append(row)
        return representative_rows

    def get_effective_input_length(self, is_decode: bool = False):
        if self.length_distribution is not None:
            if is_decode:
                return None
            return self._weighted_representative_length("query_len")

        if self.input_length is None:
            return None
        effective_hit_rate = 0.0 if is_decode else self.prefix_cache_hit_rate
        cached_prefix_tokens = math.floor(self.input_length * effective_hit_rate)
        effective_input_length = self.input_length - cached_prefix_tokens
        if effective_input_length < 1:
            raise ValueError(
                "Effective input length must be at least 1 after applying prefix cache hit rate. "
                f"Got input_length={self.input_length}, prefix_cache_hit_rate={self.prefix_cache_hit_rate}."
            )
        return effective_input_length

    def _weighted_representative_length(self, field: str) -> int:
        """Return a weighted, positive representative length from distribution rows."""
        weighted_average = sum(row[field] * row["request_ratio"] for row in self.get_representative_rows())
        return max(1, math.floor(weighted_average))

    def get_decode_context_length(self) -> Optional[int]:
        """Return the representative full prompt length used by decode.

        Decode attends to the complete KV-cache context, so prefix-cache hits
        reduce prefill work but must not shorten this length.  Distribution mode
        has no single request length; use its weighted representative raw prompt
        length, matching the representative strategy used for prefill.
        """
        if self.length_distribution is not None:
            return self._weighted_representative_length("num_input_tokens")
        return self.input_length

    def get_prefill_cached_prefix_length(self) -> Optional[int]:
        """Return the cached prefix represented as existing Prefill KV context."""
        if self.length_distribution is not None:
            raw_length = self._weighted_representative_length("num_input_tokens")
            effective_length = self._weighted_representative_length("query_len")
            return max(0, raw_length - effective_length)
        if self.input_length is None:
            return None
        effective_length = self.get_effective_input_length()
        return max(0, self.input_length - effective_length)

    def get_prefill_chunk_plan(
        self,
        concurrency: Optional[int] = None,
        image_tokens_per_request: int | list[int] | None = 0,
    ) -> list[PrefillChunk]:
        """Split the effective prefill prompt into chunks bounded by max_batched_tokens.

        ``image_tokens_per_request`` adds the language-side image token
        budget to every request's prefill length, so the chunk boundaries
        honor ``max_batched_tokens`` for the multimodal request as a whole
        (the budget models placeholders + boundary tokens; their in-prompt
        position is a Phase-1 contract that attributes the whole budget to
        the request's first chunk).

        Length contract (single source of truth for the chunk rows feeding
        ``RequestInfo.image_tokens_included=True``): ``row["query_len"]`` and
        ``row["num_input_tokens"]`` from the request distribution are
        text-only lengths (dataset prompts never contain image
        placeholders), so the image budget is added exactly once — here, to
        the query segment. The image tokens belong to the request's query
        (they are prefilled and enter the KV cache with it), never to the
        cached prefix: ``cached_prefix_tokens = num_input_tokens -
        query_len`` stays text-only, and the final chunk's ``seq_len``
        therefore equals ``num_input_tokens + image_tokens_per_request``.
        Downstream generators must not add the budget again.
        """
        if self.length_distribution is not None:
            if concurrency is None:
                raise ValueError("concurrency is required for variable-length prefill chunk planning.")
            if self.max_batched_tokens is None or self.max_batched_tokens <= 0:
                raise ValueError(f"max_batched_tokens must be a positive integer, got {self.max_batched_tokens!r}.")

            chunks = []
            chunk_index = 0
            remaining_token_budget = self.max_batched_tokens
            # ``image_tokens_per_request`` may be a per-bin list (P1-02): a
            # text-only bin inside a multimodal distribution must not be charged
            # another bin's image budget (review: zhenyu_zhang F1).
            per_row_budgets = image_tokens_per_request if isinstance(image_tokens_per_request, list) else None
            scalar_budget = 0 if per_row_budgets is not None else int(image_tokens_per_request or 0)
            samples = self.build_concurrency_samples(concurrency, image_token_budgets=per_row_budgets)
            for row in samples:
                row_budget = (
                    int(row.get("image_tokens", scalar_budget)) if per_row_budgets is not None else scalar_budget
                )
                for _ in range(row["samples"]):
                    request_query_len = row["query_len"] + row_budget
                    cached_prefix_tokens = row["num_input_tokens"] - row["query_len"]
                    consumed_query_len = 0
                    is_first_chunk = True
                    while consumed_query_len < request_query_len:
                        if remaining_token_budget == 0:
                            chunk_index += 1
                            remaining_token_budget = self.max_batched_tokens

                        if is_first_chunk and row_budget and remaining_token_budget < row_budget:
                            # The image-bearing first chunk must hold the full
                            # placeholder span. When earlier requests of the
                            # same wave consumed too much budget, move this
                            # request's first chunk to a fresh wave instead of
                            # straddling the image budget across chunks
                            # (review: lutean).
                            if self.max_batched_tokens < row_budget:
                                # Same structural-impossibility class as the
                                # encoder-budget guard, for every VL model, so the
                                # runner's "skip and count" contract applies
                                # regardless of requires_image_span_in_chunk
                                # (review: hanxinlong1999).
                                from .multimodal import UndeployableCandidateError

                                raise UndeployableCandidateError(
                                    f"max_batched_tokens ({self.max_batched_tokens}) cannot hold "
                                    f"the per-request image token budget ({row_budget}); "
                                    "raise instead of straddling the image placeholders across chunks"
                                )
                            chunk_index += 1
                            remaining_token_budget = self.max_batched_tokens

                        query_len = min(
                            request_query_len - consumed_query_len,
                            remaining_token_budget,
                        )
                        consumed_query_len += query_len
                        remaining_token_budget -= query_len
                        chunks.append(
                            PrefillChunk(
                                index=chunk_index,
                                query_len=query_len,
                                seq_len=cached_prefix_tokens + consumed_query_len,
                                is_last_chunk=consumed_query_len == request_query_len,
                                is_first_chunk=is_first_chunk,
                                images=tuple(row.get("images") or ()) if is_first_chunk else (),
                            )
                        )
                        is_first_chunk = False
            return chunks

        effective_input_length = self.get_effective_input_length(is_decode=False)
        if effective_input_length is None:
            return []
        if self.max_batched_tokens is None or self.max_batched_tokens <= 0:
            raise ValueError(f"max_batched_tokens must be a positive integer, got {self.max_batched_tokens!r}.")

        effective_input_length += image_tokens_per_request
        chunks = []
        consumed = 0
        index = 0
        cached_prefix_tokens = self.get_prefill_cached_prefix_length() or 0
        while consumed < effective_input_length:
            query_len = min(self.max_batched_tokens, effective_input_length - consumed)
            if image_tokens_per_request and index == 0 and query_len < image_tokens_per_request:
                # The image-bearing first chunk must hold the full placeholder
                # span (review: lutean); see the variable-length branch above.
                raise ValueError(
                    f"max_batched_tokens ({self.max_batched_tokens}) cannot hold "
                    f"the per-request image token budget ({image_tokens_per_request}); "
                    "raise instead of straddling the image placeholders across chunks"
                )
            seq_len = cached_prefix_tokens + consumed + query_len
            chunks.append(
                PrefillChunk(
                    index=index,
                    query_len=query_len,
                    seq_len=seq_len,
                    is_last_chunk=consumed + query_len == effective_input_length,
                    is_first_chunk=index == 0,
                )
            )
            consumed += query_len
            index += 1

        return chunks

    def get_auto_max_batched_tokens_candidates(self) -> list[int]:
        """Return max_batched_tokens candidates for automatic Prefill OOM fallback.

        Prefer raw input_length when available so prefix-cache hit rate does not
        shrink the serving-engine token budget. Distribution mode has no single
        raw input length, so it falls back to the representative effective length.
        """
        base_length = self.input_length
        if base_length is None:
            base_length = self.get_effective_input_length(is_decode=False)
        if base_length is None:
            return []

        candidates = []
        for factor in AUTO_MAX_BATCHED_TOKENS_FACTORS:
            candidate = base_length * factor
            if candidate > 0 and candidate not in candidates:
                candidates.append(candidate)
        return candidates

    def get_prefill_num_chunks(self, chunk_plan: list[PrefillChunk]) -> int:
        """Return the number of chunks represented by a prefill chunk plan."""
        return max(chunk.index for chunk in chunk_plan) + 1 if chunk_plan else 0

    def build_concurrency_samples(self, concurrency: int, image_token_budgets: Optional[list[int]] = None):
        rows = self.get_representative_rows()
        if image_token_budgets is not None and len(image_token_budgets) != len(rows):
            raise ValueError(
                "image_token_budgets must align with the representative rows: "
                f"got {len(image_token_budgets)} budgets for {len(rows)} bins"
            )
        ideal_samples = [concurrency * row["request_ratio"] for row in rows]
        base_samples = [math.floor(sample) for sample in ideal_samples]
        remaining = concurrency - sum(base_samples)

        ranked_indices = sorted(
            range(len(rows)),
            key=lambda idx: (
                ideal_samples[idx] - base_samples[idx],
                rows[idx]["query_len"],
            ),
            reverse=True,
        )

        for idx in ranked_indices[:remaining]:
            base_samples[idx] += 1

        composition_rows = []
        for idx, (row, sample) in enumerate(zip(rows, base_samples)):
            if sample <= 0:
                continue
            row_image_tokens = image_token_budgets[idx] if image_token_budgets is not None else 0
            composition_rows.append({**row, "samples": sample, "image_tokens": row_image_tokens})

        return composition_rows


@dataclass(frozen=True)
class LengthBin:
    min_tokens: int
    max_tokens: int
    weight: float
    # Declared image configuration (P1-39). ``None`` keeps the bin text-only,
    # which is also the shape every existing distribution file has.
    images: Optional["BinImages"] = None


@dataclass(frozen=True)
class LengthDistribution:
    bins: list[LengthBin]

    @property
    def is_multimodal(self) -> bool:
        return any(bin_.images is not None for bin_ in self.bins)

    def image_config(self) -> Optional[tuple["ImageSpec", ...]]:
        """Distribution-wide per-request image template (ordered ImageSpec tuple).

        Returns ``None`` for a text-only distribution; image-bearing bins must
        already agree on one template (see ``uniform_image_config``).
        """
        from .multimodal import uniform_image_config

        return uniform_image_config(self.bins)


_LENGTH_BIN_KEYS = frozenset({"min_tokens", "max_tokens", "weight", "images"})


def validate_length_distribution(bins: list[LengthBin]) -> None:
    if not bins:
        raise ValueError("length distribution must contain at least one bin")

    previous_max_tokens = None
    for index, bin_ in enumerate(sorted(bins, key=lambda item: item.min_tokens)):
        if bin_.min_tokens < 0:
            raise ValueError(f"bin {index} min_tokens must be >= 0")
        if bin_.max_tokens <= bin_.min_tokens:
            raise ValueError(f"bin {index} max_tokens must be > min_tokens")
        if not math.isfinite(bin_.weight):
            raise ValueError(f"bin {index} weight must be finite, got {bin_.weight!r}")
        if bin_.weight <= 0:
            raise ValueError(f"bin {index} weight must be > 0")
        if previous_max_tokens is not None and bin_.min_tokens < previous_max_tokens:
            raise ValueError(f"bin {index} ranges overlap")
        previous_max_tokens = bin_.max_tokens

    # A distribution that mixes text-only and image-bearing bins is allowed:
    # the image config is resolved distribution-wide, and a bin without
    # ``images`` simply carries no image tokens.
    for index, bin_ in enumerate(bins):
        if bin_.images is not None and bin_.images.max_count > 0 and not bin_.images.sizes:
            raise ValueError(f"bin {index} declares images but no sizes")


def load_length_distribution(
    path: str | Path = None,
) -> LengthDistribution:
    if path is None:
        path = Path(__file__).resolve().parent.parent / "example" / "length_distribution.yaml"
    distribution_path = Path(path)
    try:
        with distribution_path.open(encoding="utf-8") as file:
            raw_distribution = yaml.safe_load(file) or {}
    except Exception as e:
        raise ValueError(f"failed to load length distribution from {path}") from e

    if not isinstance(raw_distribution, dict):
        raise ValueError("length distribution must be a mapping with a 'bins' list")
    raw_bins = raw_distribution.get("bins", [])
    if not isinstance(raw_bins, list):
        raise ValueError("length distribution 'bins' must be a list")

    bins = []
    for index, item in enumerate(raw_bins):
        if not isinstance(item, dict):
            raise ValueError(f"bin {index} must be a mapping")
        missing_keys = [key for key in ("min_tokens", "max_tokens", "weight") if key not in item]
        if missing_keys:
            raise ValueError(f"bin {index} missing required key(s): {', '.join(missing_keys)}")
        unknown_keys = sorted(set(item) - _LENGTH_BIN_KEYS)
        if unknown_keys:
            raise ValueError(
                f"bin {index} has unknown key(s): {', '.join(unknown_keys)} "
                f"(allowed: {', '.join(sorted(_LENGTH_BIN_KEYS))}); "
                "a typo would otherwise be ignored and silently drop the intended field"
            )
        try:
            min_tokens = int(item["min_tokens"])
            max_tokens = int(item["max_tokens"])
            weight = float(item["weight"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bin {index} has a non-numeric min_tokens/max_tokens/weight: {exc}") from None
        bins.append(
            LengthBin(
                min_tokens=min_tokens,
                max_tokens=max_tokens,
                weight=weight,
                images=parse_bin_images(item.get("images"), index),
            )
        )
    validate_length_distribution(bins)
    return LengthDistribution(bins=bins)


def check_string_valid(string: str, max_len=256):
    if len(string) > max_len:
        raise argparse.ArgumentTypeError(f"String length exceeds {max_len} characters: {string!r}")
    if not re.match(r"^[a-zA-Z0-9_/.-]+$", string):
        raise argparse.ArgumentTypeError(f"String contains invalid characters: {string!r}")
    return string


def check_positive_integer(value):
    try:
        value = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid integer value: {value!r}") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{value!r} is not a positive integer")
    if value > LIMIT_COUNT:
        raise argparse.ArgumentTypeError(f"{value!r} is too large")
    return value


def check_positive_integer_and_string(value):
    try:
        return check_positive_integer(value)
    except argparse.ArgumentTypeError:
        input_length_path = Path(value)
        if input_length_path.is_file():
            return value
        raise argparse.ArgumentTypeError(
            f"{value!r} must be a positive integer or an existing length distribution YAML file"
        ) from None


def check_positive_float(value):
    if value is None:
        return None
    if value.lower() == "inf":
        return float("inf")
    try:
        value = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid float value: {value!r}") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{value!r} is not a positive number")
    return value


class BatchRangeAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if len(values) not in (1, 2):
            raise argparse.ArgumentTypeError(f"{option_string} expects [min max] or [max], got {values}")
        if len(values) == 2 and values[0] > values[1]:
            raise argparse.ArgumentTypeError(f"{option_string} min must be <= max, got {values}")
        if any(v <= 0 for v in values):
            raise argparse.ArgumentTypeError(f"{option_string} values must be > 0, got {values}")
        setattr(namespace, self.dest, values)


def format_breakdowns(breakdowns: Dict[str, Dict[str, float]]):
    # format the breakdowns to a string
    expected_keys = ["Mem", "Comm", "Cube", "Vec"]
    all_values = []
    pp_values = []
    for sub_dict_name, sub_dict in breakdowns.items():
        total = sum(sub_dict.values())
        if total == 0:
            continue
        if sub_dict_name.endswith("_pipeline_parallel"):
            for value in sub_dict.values():
                if isinstance(value, float):
                    pp_values.append(value / total * 100)
            continue
        for value in sub_dict.values():
            if isinstance(value, float):
                all_values.append(value / total * 100)

    formatted_parts = []
    for i, key in enumerate(expected_keys):
        if i < len(all_values):
            formatted_parts.append(f"{key} {all_values[i]:.2f}")
        else:
            formatted_parts.append(f"{key} 0.00")

    if pp_values:
        pp_keys = ["PP Compute", "PP Comm", "PP Bubble"]
        for i, key in enumerate(pp_keys):
            if i < len(pp_values):
                formatted_parts.append(f"{key} {pp_values[i]:.2f}")

    return " | ".join(formatted_parts)


def select_tightest_memory_info(
    memory_infos: Iterable[MemoryInfo | None],
) -> MemoryInfo | None:
    """Select the memory info with the smallest available device memory."""
    candidates = [memory_info for memory_info in memory_infos if memory_info]
    if not candidates:
        return None

    def memory_available(memory_info: MemoryInfo) -> float:
        try:
            return float(memory_info.get("device_memory_available_gb", float("inf")))
        except (TypeError, ValueError):
            return float("inf")

    return min(candidates, key=memory_available)


def build_memory_info(batch_result) -> MemoryInfo:
    """Build memory info dict from ModelRunnerMetrics.

    Only per-row (per-configuration) fields are included in the DataFrame columns
    (see MEMORY_COLUMNS). Constant fields (total_device_memory_gb, reserved_memory_gb)
    are stored only in OptimizerSummary._memory_info for text display.
    """
    return {
        "total_device_memory_gb": getattr(batch_result, "total_device_memory_gb", float("nan")),
        "model_weight_size_gb": getattr(batch_result, "model_weight_size_gb", float("nan")),
        "kv_cache_size_gb": getattr(batch_result, "kv_cache_size_gb", float("nan")),
        "model_activation_size_gb": getattr(batch_result, "model_activation_size_gb", float("nan")),
        "reserved_memory_gb": getattr(batch_result, "reserved_memory_gb", float("nan")),
        "device_memory_available_gb": getattr(batch_result, "device_memory_available_gb", float("nan")),
    }


def resolve_search_sizes(values: list[int] | None, target_devices: int, default_size: int) -> list[int]:
    """Resolve final candidate sizes for a search dimension.

    Args:
        values:
            - None: dimension is not searched, use fixed default_size
            - []: dimension is searched with default range (powers of 2)
            - [v1, v2, ...]: user-provided explicit candidate values
        target_devices: device count used for default range generation.
        default_size: fixed value used when values is None.

    Returns:
        A de-duplicated positive integer list preserving input order.
    """
    if values is None:
        size_list = [default_size]
    elif len(values) == 0:
        size_list = [1 << i for i in range(target_devices.bit_length())]
    else:
        size_list = values

    normalized = []
    for size in size_list:
        if size <= 0 or size in normalized:
            continue
        normalized.append(size)
    return normalized


def is_valid_ep_domain(ep: int, moe_dp: int, tp: int, dp: int, token_domain: int | None = None) -> bool:
    """Check EP token-domain consistency (issue #456).

    With expert parallelism enabled, vLLM derives ``EP = TP x DP`` (plus the
    PCP token slice when prefill context parallelism is on): the EP group must
    span the whole attention token world so every token slice is visible to
    exactly one expert-partition member. This simulator generalizes that to
    token-domain conservation ``EP x MOE-DP == TP x DP x PCP`` (MOE-DP > 1
    replicates experts across DP sub-groups, each still covering its replicas'
    tokens completely, which forces ``moe_tp == 1``). Combinations such as
    ``TP=2 x DP=4 x EP=4`` leave half of the token slices outside every EP
    group, so the MoE DP-domain transform in ``tensor_cast/layers/moe_layer.py``
    becomes inconsistent and SP prefill fails with a residual broadcast error
    in ``torch.compile``. ``tensor_cast.core.config_resolver`` enforces the
    same invariant when the model is built.

    Args:
        ep: Expert parallel size; ``ep <= 1`` disables expert parallelism and
            skips the constraint.
        moe_dp: MoE data parallel size.
        tp: Attention tensor parallel size.
        dp: Stage-local attention data-parallel domain (``DP x PCP``), i.e. the
            token world that is not TP or PP.
        token_domain: Optional precomputed ``tp * dp`` so candidate loops can
            hoist the invariant product out of inner iterations (review note
            on PR #894); computed from ``tp * dp`` when omitted.

    Returns:
        True when the candidate satisfies EP token-domain conservation.
    """
    if ep <= 1:
        return True
    if token_domain is None:
        token_domain = tp * dp
    return ep * moe_dp == token_domain


def resolve_parallel_search_candidates(
    tp_sizes: list[int] | None,
    ep_sizes: list[int] | None,
    moe_dp_sizes: list[int] | None,
    num_mtp_token_sizes: list[int] | None,
    num_mtp_tokens: int,
    target_devices: int,
    local_tp_sizes: tuple[int, ...] = (),
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Resolve throughput optimizer TP/EP/MOE-DP/MTP candidate lists."""
    active_local_tp_sizes = tuple(size for size in local_tp_sizes if size > 1)
    if active_local_tp_sizes and not tp_sizes:
        tp_candidates = [1]
    else:
        tp_candidates = resolve_search_sizes(tp_sizes, target_devices, target_devices)
        if active_local_tp_sizes:
            tp_candidates = [tp for tp in tp_candidates if tp == 1]
    if active_local_tp_sizes and (not tp_candidates or any(target_devices % size for size in active_local_tp_sizes)):
        raise ValueError("Local TP requires TP=1 and every local TP size to divide DP size")
    ep_candidates = resolve_search_sizes(ep_sizes, target_devices, target_devices)
    moe_dp_candidates = resolve_search_sizes(moe_dp_sizes, target_devices, 1)
    mtp_candidates = num_mtp_token_sizes or [num_mtp_tokens]
    return tp_candidates, ep_candidates, moe_dp_candidates, mtp_candidates


def count_search_combinations(
    tp_candidates: list[int],
    ep_candidates: list[int],
    moe_dp_candidates: list[int],
    mtp_candidates: list[int],
) -> int:
    """Return Cartesian product size for parallel and MTP search dimensions."""
    return len(tp_candidates) * len(ep_candidates) * len(moe_dp_candidates) * len(mtp_candidates)


def _clamp_accept_label(accept: Optional[float], block: int) -> float:
    """Clamp acceptance to ``n = block - 1`` for display (matches fold / CLI clamp)."""
    accept = 5.0 if accept is None else float(accept)
    if accept < 0:
        accept = 0.0
    if block >= 2:
        max_accept = float(block - 1)
        if accept > max_accept:
            accept = max_accept
    return accept


def format_parallel_label(
    parallel_config: ParallelConfig,
    is_moe_model: bool,
    num_mtp_tokens: Optional[int] = None,
    dflash_block_size: Optional[int] = None,
    dflash_acceptance_length: Optional[float] = None,
    dspark_block_size: Optional[int] = None,
    dspark_acceptance_length: Optional[float] = None,
    dspark_markov_rank: Optional[int] = None,
    mtp_acceptance_length: Optional[float] = None,
    dspark_adaptive_verification: bool = False,
) -> str:
    parts = [
        f"TP={parallel_config.tensor_parallel_size}",
        f"PP={parallel_config.pipeline_parallel_size}",
        f"DP={parallel_config.data_parallel_size}",
    ]
    if is_moe_model:
        parts.extend(
            [
                f"EP={parallel_config.expert_parallel_size}",
                f"MOE-TP={parallel_config.moe_tensor_parallel_size}",
                f"MOE-DP={parallel_config.moe_data_parallel_size}",
            ]
        )
    if num_mtp_tokens is not None and num_mtp_tokens > 0:
        # Unified MTP entry may carry a scalar acceptance; legacy keeps bare MTP=N.
        if mtp_acceptance_length is not None:
            accept = _clamp_accept_label(mtp_acceptance_length, int(num_mtp_tokens) + 1)
            accept_label = int(accept) if accept == int(accept) else accept
            parts.append(f"MTP={num_mtp_tokens}/acc={accept_label}")
        else:
            parts.append(f"MTP={num_mtp_tokens}")
    # Only surface DCP when it is actually enabled, so non-DCP runs keep their label.
    if getattr(parallel_config, "decode_context_parallel_size", 1) > 1:
        parts.append(f"DCP={parallel_config.decode_context_parallel_size}")
    pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
    if isinstance(pcp_size, int) and pcp_size > 1:
        parts.append(f"PCP={pcp_size}")
    dspark_block = dspark_block_size or 0
    if dspark_block >= 2:
        accept = _clamp_accept_label(dspark_acceptance_length, dspark_block)
        accept_label = int(accept) if accept == int(accept) else accept
        markov = 256 if dspark_markov_rank is None else int(dspark_markov_rank)
        verification = "verify=adaptive" if dspark_adaptive_verification is True else f"acc={accept_label}"
        parts.append(f"DSpark={dspark_block}/{verification}/markov={markov}")
    else:
        dflash_block = dflash_block_size or 0
        if dflash_block >= 2:
            accept = _clamp_accept_label(dflash_acceptance_length, dflash_block)
            accept_label = int(accept) if accept == int(accept) else accept
            parts.append(f"DFlash={dflash_block}/acc={accept_label}")
    return " | ".join(parts)


@dataclass(frozen=True)
class ParallelSearchCandidate:
    """A fixed parallel-structure candidate for throughput optimization.

    Carries all resolved parallel dimensions plus the PP partition.
    ``dp_size`` and ``moe_tp_size`` are derived from the
    stage-local arithmetic (``dp = num_devices/(tp*pp)``,
    ``moe_tp = (num_devices/pp)/(ep*moe_dp)``).
    """

    tp_size: int
    pp_size: int
    ep_size: int
    moe_dp_size: int
    moe_tp_size: int
    dp_size: int
    num_mtp_tokens: int
    layer_partition: Optional[tuple[int, ...]]
    dcp_size: int = 1
    pcp_size: int = 1
    schedule: str = "forward"


def _parse_partition_list(partition_values: list[int] | tuple[int, ...] | str) -> tuple[int, ...]:
    """Validate a list of positive ints and return as tuple.

    Accepts either a list of ints (e.g. ``[40, 40]``) or a comma-separated
    string (e.g. ``"40,40"``) for flexibility across CLI and direct call sites.
    """
    if isinstance(partition_values, str):
        try:
            partition_values = [int(value.strip()) for value in partition_values.split(",")]
        except ValueError as error:
            raise ValueError(f"partition {partition_values!r} contains a non-integer entry") from error
    if not isinstance(partition_values, (list, tuple)) or not partition_values:
        raise ValueError("partition has no entries")
    if any(isinstance(count, bool) or not isinstance(count, int) for count in partition_values):
        raise ValueError(f"partition {partition_values!r} contains a non-integer entry")
    counts = tuple(partition_values)
    if any(c <= 0 for c in counts):
        raise ValueError(f"partition {partition_values!r} has non-positive entries")
    return counts


def resolve_pp_sizes(pp_sizes: list[int] | None, num_devices: int) -> list[int]:
    """Resolve ``--pp-sizes`` once for CLI and workload-spec callers."""
    if pp_sizes is None:
        return [1]
    if not isinstance(pp_sizes, list):
        raise ValueError("pp_sizes must be a list of positive integers")
    if not pp_sizes:
        return [1 << index for index in range(num_devices.bit_length())]

    resolved: list[int] = []
    for size in pp_sizes:
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"pp_sizes contains non-positive integer value {size!r}")
        if size > num_devices:
            raise ValueError(f"pp_sizes contains value {size}, which is larger than 'num_devices' ({num_devices})")
        if size not in resolved:
            resolved.append(size)
    return resolved


def resolve_pp_layer_partitions(
    pp_layer_partitions: list[list[int] | str] | None,
    pp_sizes: list[int],
    num_hidden_layers: int,
) -> dict[int, list[tuple[int, ...]]]:
    """Validate and group PP layer partitions for all PP entry points."""
    if pp_layer_partitions is None:
        return {}
    if not isinstance(pp_layer_partitions, list) or not pp_layer_partitions:
        raise ValueError("pp_layer_partitions must be a non-empty list of layer-count lists")

    requested_pp = {pp for pp in pp_sizes if pp > 1}
    partitions_by_length: dict[int, list[tuple[int, ...]]] = {}
    for partition_values in pp_layer_partitions:
        partition = _parse_partition_list(partition_values)
        pp_size = len(partition)
        if pp_size not in requested_pp:
            raise ValueError(
                f"partition length {pp_size} does not match any requested pp_sizes > 1 ({sorted(requested_pp)})"
            )
        if sum(partition) != num_hidden_layers:
            raise ValueError(
                f"partition {list(partition)} sums to {sum(partition)}, expected num_hidden_layers {num_hidden_layers}"
            )
        partitions_by_length.setdefault(pp_size, []).append(partition)

    missing = sorted(requested_pp - set(partitions_by_length))
    if missing:
        raise ValueError(
            f"no partition of length {missing} for requested pp_sizes {sorted(requested_pp)}; "
            "PP>1 requires an explicit matching-length partition when pp_layer_partitions is provided"
        )
    return partitions_by_length


def build_pp_search_candidates(
    num_devices: int,
    tp_sizes: list[int] | None,
    pp_sizes: list[int] | None,
    num_hidden_layers: int,
    ep_sizes: list[int] | None = None,
    moe_dp_sizes: list[int] | None = None,
    num_mtp_token_sizes: list[int] | None = None,
    num_mtp_tokens: int = 0,
    pp_layer_partitions: list[list[int] | str] | None = None,
    dcp_sizes: list[int] | None = None,
    pcp_sizes: list[int] | None = None,
    enforce_ep_domain: bool = False,
    collapse_dcp_to_largest: bool = False,
    local_tp_sizes: tuple[int, ...] = (),
) -> list[ParallelSearchCandidate]:
    """Enumerate PP-aware parallel search candidates with stage-local arithmetic.

    Uses ``dp = num_devices // (tp * pp * pcp)`` and
    ``moe_tp = (num_devices // pp) // (ep * moe_dp)`` so EP stays in the
    stage-local MoE sub-world (DP × PCP × TP). Returns candidates that satisfy all divisibility
    and partition constraints. Combinations that violate stage-local
    divisibility or exceed ``num_hidden_layers`` are filtered; malformed PP
    sizes and partitions raise ``ValueError``.

    ``collapse_dcp_to_largest`` (PR !984 review rounds 2-3): when
    True, collapse the dcp dimension per **tp** to the largest dcp
    that this tp can carry (``tp % dcp == 0``; dcp=1 fallback keeps
    every tp alive) at zero candidate blow-up, without silently
    dropping tp values that cannot divide a global ``max(dcp)``.
    The capacity factor (``dcp_kv_token_capacity_factor``)
    MULTIPLIES per-card KV tokens (MLA: factor == dcp), so the
    largest dcp is the LOOSEST (most optimistic) capacity: it
    mirrors a P instance that enables its largest searched DCP
    (the conservative dcp=1 bound stays visible on the decode
    side). Callers pass the **full** searched dcp list together
    with this flag (Prefill: DCP only affects KV-capacity
    accounting, see ``is_dcp_decode_batch``).

    ``enforce_ep_domain`` (issue #456): when True, EP-enabled candidates must
    additionally satisfy EP token-domain conservation
    (``ep * moe_dp == tp * dp * pcp``, see :func:`is_valid_ep_domain`), so the
    vLLM-style ``EP = TP x DP x PCP`` invariant is enforced
    and domain-broken combos such as ``TP=2 x DP=4 x EP=4`` never reach
    evaluation. Keep it False for callers that do not run the SP /
    dispatch_ffn_combine model path: ``moe_tp > 1`` with EP remains a formal
    contract there (cli/registry/validators.py ``moe_product_eq_num_devices``),
    and domain-broken EP shapes only fail under sequence parallel /
    dispatch_ffn_combine.

    PP=1 compatibility: when ``pp_sizes`` is None, only PP=1 is searched and
    the TP/EP/MOE-DP defaults match the legacy ``resolve_parallel_search_candidates``
    (TP/EP default to ``num_devices``, MOE-DP to 1). PP=1 forces
    ``layer_partition=None``. For PP>1, TP/EP defaults
    resolve to ``stage_devices = num_devices // pp`` so that adding
    ``--pp-sizes`` alone produces valid candidates.
    """
    active_local_tp_sizes = tuple(size for size in local_tp_sizes if size > 1)
    pp_list = resolve_pp_sizes(pp_sizes, num_devices)
    moe_dp_list = resolve_search_sizes(moe_dp_sizes, num_devices, 1)
    mtp_list = num_mtp_token_sizes or [num_mtp_tokens]

    # Parse partition strings eagerly so format errors raise immediately. Group
    # partitions by length so each partition is paired only with matching pp_size,
    # not cartesian-producted across all PP sizes.
    if pp_layer_partitions is not None and pp_sizes is None:
        raise ValueError("pp_layer_partitions requires pp_sizes to be provided")
    partitions_by_length = resolve_pp_layer_partitions(
        pp_layer_partitions,
        pp_list,
        num_hidden_layers,
    )

    candidates: list[ParallelSearchCandidate] = []
    base_failed_pp_sizes: list[int] = []
    for pp in pp_list:
        # Filter pp_size that can't divide num_devices before computing
        # stage_devices, so stage_devices is always > 0 and resolve_search_sizes
        # never gets a zero default. ``resolve_pp_sizes`` already rejects
        # pp > num_devices.
        # Record such pp as base-failed so the final empty-candidate warning
        # can distinguish divisibility failures from user-requested combinations.
        if pp > num_hidden_layers:
            base_failed_pp_sizes.append(pp)
            continue
        if num_devices % pp != 0:
            base_failed_pp_sizes.append(pp)
            continue
        stage_devices = num_devices // pp

        # Resolve TP/EP defaults per-pp using stage_devices, so PP>1 with no
        # explicit --tp-sizes/--ep-sizes still produces valid candidates.
        # PP=1: stage_devices == num_devices, matching legacy defaults.
        if active_local_tp_sizes and not tp_sizes:
            tp_list_pp = [1]
        else:
            tp_list_pp = resolve_search_sizes(tp_sizes, stage_devices, stage_devices)
            if active_local_tp_sizes:
                tp_list_pp = [tp for tp in tp_list_pp if tp == 1]
        ep_list_pp = resolve_search_sizes(ep_sizes, stage_devices, stage_devices)
        # DCP reuses TP devices (constraint: tp % dcp == 0), decoded later in
        # the inner loop.  Prefill callers pass dcp_sizes=None so this resolves
        # to [1] (DCP is decode-only).
        dcp_list_pp = resolve_search_sizes(dcp_sizes, stage_devices, 1)
        if active_local_tp_sizes:
            dcp_list_pp = [dcp for dcp in dcp_list_pp if dcp == 1]
        # PCP expands world_size (world = PCP × TP × DP × PP), decoded later in
        # the inner loop.  Default is [1] (PCP disabled).
        pcp_list_pp = resolve_search_sizes(pcp_sizes, stage_devices, 1)

        # MTP is compatible with PP>1: the model builder places MTP proposal
        # layers on the last pipeline stage (pipeline_parallel.py:348), and the
        # serving-layer decode fold (_fold_decode_latency_ms) applies the
        # acceptance-rate divisor to the scheduler's steady-state TPOT.
        effective_mtp_list = mtp_list

        # Partitions for this pp_size. PP=1 always uses default (None), even
        # when explicit partitions are provided for other PP sizes. PP>1
        # requires a matching-length partition when explicit partitions were
        # requested (no silent fallback to default balanced).
        if pp == 1:
            partition_options: list[tuple[int, ...] | None] = [None]
        elif pp_layer_partitions is not None:
            partition_options = list(partitions_by_length.get(pp, []))
            if not partition_options:
                raise ValueError(
                    f"no partition of length {pp} found for pp_size={pp}; "
                    f"provided partitions have lengths {sorted(partitions_by_length)}"
                )
        else:
            partition_options = [None]

        pp_had_valid_base = False
        candidates_added_this_pp = False
        if active_local_tp_sizes and pp != 1:
            continue
        for tp in tp_list_pp:
            for pcp in pcp_list_pp:
                if num_devices % (tp * pp * pcp) != 0:
                    continue
                dp = num_devices // (tp * pp * pcp)
                if any(dp % size for size in active_local_tp_sizes):
                    continue
                # Invariant product for the EP-domain check, hoisted out of the
                # ep/moe_dp inner loops (review note on PR #894).
                token_domain = tp * dp * pcp
                # Tightest-capacity DCP collapse, per tp (PR !984 review
                # round 2): a tp that cannot divide the global max(dcp) must
                # keep its candidates (fall back to 1) instead of being
                # silently dropped by the ``tp % dcp`` filter below.
                if collapse_dcp_to_largest:
                    valid_dcps = [d for d in dcp_list_pp if tp % d == 0]
                    dcp_iter = [max(valid_dcps)] if valid_dcps else [1]
                else:
                    dcp_iter = dcp_list_pp
                for dcp in dcp_iter:
                    if tp % dcp != 0:
                        continue
                    for ep in ep_list_pp:
                        for moe_dp in moe_dp_list:
                            if stage_devices % (ep * moe_dp) != 0:
                                continue
                            # EP token-domain conservation (issue #456): with EP
                            # enabled the expert-parallel group must span the whole
                            # attention token world (tp * dp * pcp == stage_devices), so
                            # EP * MOE-DP != TP * DP * PCP combos are rejected here before
                            # they can reach torch.compile and fail with a residual
                            # broadcast error (e.g. TP=2 x DP=4 x EP=4). Only
                            # enforced for the SP / dispatch_ffn_combine model path
                            # (enforce_ep_domain=True); moe_tp > 1 with EP remains a
                            # formal contract elsewhere.
                            if enforce_ep_domain and not is_valid_ep_domain(ep, moe_dp, tp, dp * pcp, token_domain):
                                continue
                            moe_tp = stage_devices // (ep * moe_dp)
                            # Base combination (TP/EP/MoE-DP) is valid for this pp_size.
                            pp_had_valid_base = True
                            for num_mtp in effective_mtp_list:
                                for partition in partition_options:
                                    candidates.append(
                                        ParallelSearchCandidate(
                                            tp_size=tp,
                                            pp_size=pp,
                                            ep_size=ep,
                                            moe_dp_size=moe_dp,
                                            moe_tp_size=moe_tp,
                                            dp_size=dp,
                                            num_mtp_tokens=num_mtp,
                                            layer_partition=partition,
                                            dcp_size=dcp,
                                            pcp_size=pcp,
                                        )
                                    )
                                    candidates_added_this_pp = True
        # Classify this pp_size's emptiness cause for the final warning.
        if not candidates_added_this_pp:
            if not pp_had_valid_base:
                base_failed_pp_sizes.append(pp)

    if not candidates and active_local_tp_sizes:
        raise ValueError("Local TP requires TP=PP=DCP=1 and every local TP size to divide the resulting DP size")
    if not candidates and pp_sizes is not None and len(pp_sizes) > 0:
        logger.warning(
            "No valid PP parallel combination found for the given "
            "--tp-sizes/--pp-sizes/--ep-sizes/--moe-dp-sizes under "
            "--num-devices=%d. Check stage-local divisibility "
            "(dp = num_devices / (tp * pp * pcp), "
            "moe_tp = (num_devices / pp) / (ep * moe_dp)) and EP token-domain "
            "consistency (EP * MOE-DP == TP * DP * PCP when EP > 1, i.e. vLLM-style "
            "EP = TP * DP * PCP).",
            num_devices,
        )
    return candidates
