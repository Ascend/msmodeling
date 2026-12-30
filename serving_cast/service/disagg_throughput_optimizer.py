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

from dataclasses import replace
import logging
from collections.abc import Mapping

import pandas as pd

from tensor_cast.core.kv_offload import fold_offload_transfer_time_ms
from tensor_cast.performance_model.empirical import PROFILING_SOURCE_SCOPE
from .base_throughput_optimizer import BaseThroughputOptimizer
from .latency_table import ForwardLatencyTable
from .optimizer_summary import (
    EARLY_STOP_DECODE_OOM,
    EARLY_STOP_PREFILL_OOM,
    OptimizerSummary,
)
from .utils import (
    DISAGG_COLUMNS,
    IMAGE_COLUMNS,
    build_memory_info,
    format_breakdowns,
    format_parallel_label,
    OptimizerData,
    select_tightest_memory_info,
    UnsupportedPPConfigurationError,
)


logger = logging.getLogger(__name__)

_PROFILING_SOURCE_LABELS = (
    ("measured", "Measured"),
    ("interpolated", "Interpolated"),
    ("analytic", "Analytic"),
    ("hybrid", "Hybrid"),
)


def _record_values(record: object, attribute: str) -> dict:
    values = getattr(record, attribute, None)
    return dict(values) if isinstance(values, Mapping) else {}


def _accumulate_values(target: dict, values: object) -> None:
    if not isinstance(values, Mapping):
        return
    for key, value in values.items():
        target[key] = target.get(key, 0) + value


def _format_profiling_sources(source_times_s: dict[str, float]) -> str:
    total = sum(source_times_s.values())
    if total <= 0:
        return ""
    return " | ".join(
        f"{label} {source_times_s[key] * 100 / total:.2f}"
        for key, label in _PROFILING_SOURCE_LABELS
        if key in source_times_s
    )


def _profiling_result_kind(source_times_s: dict[str, float]) -> str:
    total = sum(source_times_s.values())
    if total <= 0:
        return "analytic"
    empirical_total = sum(source_times_s.get(key, 0.0) for key in ("measured", "interpolated", "hybrid"))
    if empirical_total <= 0:
        return "analytic"
    if source_times_s.get("analytic", 0.0) > 0 or source_times_s.get("hybrid", 0.0) > 0:
        return "hybrid"
    if source_times_s.get("interpolated", 0.0) > 0:
        return "interpolated"
    return "empirical"


def _format_profiling_misses(miss_reasons: dict[str, int]) -> str:
    ordered = sorted(miss_reasons.items(), key=lambda item: (-item[1], item[0]))
    return " | ".join(f"{reason} x{count}" for reason, count in ordered[:3])


class DisaggThroughputOptimizer(BaseThroughputOptimizer):
    name = "disaggregation"

    @staticmethod
    def is_decode_phase(optimizer_data: OptimizerData) -> bool:
        return optimizer_data.ttft_limits is None

    @staticmethod
    def _is_unbounded_prefill(optimizer_data: OptimizerData) -> bool:
        """Whether Prefill should model one full-concurrency forward."""
        return (
            optimizer_data.ttft_limits is not None
            and optimizer_data.length_distribution is None
            and optimizer_data.max_batched_tokens is None
        )

    def run(self, optimizer_data: OptimizerData, batch_range: list[int]) -> OptimizerSummary | None:
        """Run an unbounded Prefill when no serving token budget was requested.

        Disaggregated Prefill results, including the Prefill side of PD ratio,
        are convertible to one ``text_generate`` forward. An omitted
        ``max_batched_tokens`` therefore must not acquire the base optimizer's
        automatic serving budget: that budget would turn one reported
        concurrency into several Prefill waves and understate the corresponding
        single-forward peak memory. Explicit budgets group requests into
        budget-sized microbatches for PP scheduling. Length-distribution
        Prefill also retains the base path because it needs an effective token
        budget to construct its representative chunk plan.

        An unbounded run can still search for a smaller valid concurrency after
        an OOM, but it never retries the same concurrency with a smaller token
        budget: each reported row continues to represent one full forward.
        """
        if self._is_unbounded_prefill(optimizer_data):
            return self._run_once(optimizer_data, batch_range)
        return super().run(optimizer_data, batch_range)

    def get_inference_info(self, optimizer_data: OptimizerData) -> OptimizerSummary:
        decode_flag = self.is_decode_phase(optimizer_data)
        adaptive = self._uses_adaptive_verification(optimizer_data)
        variable_input_mode = optimizer_data.length_distribution is not None
        composition_rows = []
        profiling_source_times_s = {}
        profiling_miss_reasons = {}

        batch_size = optimizer_data.batch_size
        input_length = optimizer_data.input_length
        effective_input_length = optimizer_data.get_effective_input_length()
        # Pipeline parallel only splits a single request's model execution
        # across stages — it does not create request replicas.  Global request
        # concurrency is batch_size * dp, matching the aggregation optimizer.
        concurrency = batch_size * self.dp
        unbounded_prefill = self._is_unbounded_prefill(optimizer_data)
        if decode_flag or unbounded_prefill:
            chunk_plan = []
            global_batched_token_limit = None
        else:
            # Same per-bin contract as the aggregation path: a text-only bin
            # must not inherit another bin's image budget (review:
            # zhenyu_zhang).
            per_row_budgets = self._image_tokens_per_row(optimizer_data)
            chunk_plan = optimizer_data.get_prefill_chunk_plan(
                (concurrency + self.dp - 1) // self.dp if variable_input_mode else None,
                image_tokens_per_request=(
                    per_row_budgets if per_row_budgets is not None else self._image_tokens_per_request(optimizer_data)
                ),
            )
            global_batched_token_limit = self._get_global_batched_token_limit(optimizer_data)

        prefill_num_chunks = 1 if unbounded_prefill else optimizer_data.get_prefill_num_chunks(chunk_plan)
        output_length = optimizer_data.output_length
        prefill_ttft_sum_ms = None
        prefill_ttft_request_count = 0
        single_prefill_fits_budget = (
            not decode_flag
            and not variable_input_mode
            and len(chunk_plan) == 1
            and concurrency * chunk_plan[0].query_len <= global_batched_token_limit
        )

        if self.pp > 1:
            return self._get_pp_inference_info(
                optimizer_data,
                concurrency=concurrency,
                decode_flag=decode_flag,
                chunk_plan=chunk_plan,
            )

        if decode_flag or variable_input_mode or unbounded_prefill or single_prefill_fits_budget:
            # A decode step with a length distribution must not go through the
            # chunked-prefill loop: it has no prefill chunks to replay, so the
            # loop contributes nothing and TPOT collapses to serving_cost (0 for
            # PD ratio), which then empties the D frame and the whole PD join.
            # The scalar path below resolves the decode shape from the
            # distribution's weighted context length instead.
            if variable_input_mode and not decode_flag:
                chunk_results, composition_rows = self._get_batched_forward_info(
                    concurrency,
                    optimizer_data,
                    chunk_plan,
                )
                # Encoder budget (P1-05): the batched forward runs the vision
                # tower once, so the waves beyond the first are charged here as a
                # phase overhead. Without this the disaggregated prefill path
                # ignored --encoder-budget while the aggregation path honoured it
                # (review: zhenyu_zhang F4).
                latency_ms = optimizer_data.serving_cost + self._extra_vision_wave_ms(
                    optimizer_data, concurrency, chunk_plan=chunk_plan
                )
                device_memory_available_gb = float("inf")
                memory_info = None
                breakdown_sums = {}
                breakdown_counts = {}
                prefill_ttft_sum_ms = 0.0
                for batch_result, completed_requests in chunk_results:
                    chunk_latency_ms = self._select_latency_s(batch_result.execution_time_s) * 1000
                    # KV offload (Wiki RFC ``rfc_kv_cache_offloading_en.md``): fold the
                    # transfer cost into chunked prefill via the shared phase-aware
                    # helper (same semantics as _build_forward_latency_record).
                    chunk_latency_ms = fold_offload_transfer_time_ms(
                        chunk_latency_ms,
                        getattr(batch_result, "offload_mode", "none"),
                        getattr(batch_result, "offload_transfer_time_ms", 0.0),
                    )
                    latency_ms += chunk_latency_ms
                    _accumulate_values(
                        profiling_source_times_s,
                        _record_values(batch_result, "profiling_source_times_s"),
                    )
                    _accumulate_values(
                        profiling_miss_reasons,
                        _record_values(batch_result, "profiling_miss_reasons"),
                    )
                    device_memory_available_gb = min(
                        device_memory_available_gb,
                        batch_result.device_memory_available_gb,
                    )
                    memory_info = select_tightest_memory_info((memory_info, build_memory_info(batch_result)))
                    if batch_result.device_memory_available_gb < 0:
                        break

                    # Chunks execute sequentially, so requests completed by this chunk
                    # observe the cumulative latency of this and all preceding chunks.
                    prefill_ttft_sum_ms += completed_requests * latency_ms
                    prefill_ttft_request_count += completed_requests

                    for breakdown_name, breakdown in batch_result.breakdowns.items():
                        total = sum(breakdown.values())
                        if total == 0:
                            continue
                        normalized_breakdown = {}
                        for category, value in breakdown.items():
                            if isinstance(value, float):
                                normalized_breakdown[category] = value / total
                        if normalized_breakdown:
                            accumulated = breakdown_sums.setdefault(breakdown_name, {})
                            for category, value in normalized_breakdown.items():
                                accumulated[category] = accumulated.get(category, 0.0) + value
                            breakdown_counts[breakdown_name] = breakdown_counts.get(breakdown_name, 0) + 1

                breakdowns = ""
                if breakdown_sums:
                    average_breakdowns = {
                        breakdown_name: {
                            category: value / breakdown_counts[breakdown_name] for category, value in breakdown.items()
                        }
                        for breakdown_name, breakdown in breakdown_sums.items()
                    }
                    breakdowns = format_breakdowns(average_breakdowns)
            elif adaptive:
                from .aggregation_timeline import RequestShape

                query, seq = self._resolve_forward_shape(optimizer_data, True)
                shapes = (RequestShape(True, query, seq),) * batch_size

                def evaluate(actual):
                    record = self.adaptive_verification.forward_record(actual, optimizer_data)
                    return replace(record, latency_ms=record.latency_ms + optimizer_data.serving_cost)

                selection, _, record = self.adaptive_verification.select_step(shapes, optimizer_data, evaluate)
                latency_ms = record.latency_ms
                device_memory_available_gb = record.memory_left_gb
                breakdowns = record.breakdowns
                memory_info = record.memory_info
                profiling_source_times_s = record.profiling_source_times_s
                profiling_miss_reasons = record.profiling_miss_reasons
            else:
                batch_result = self._get_forward_info(concurrency, optimizer_data, decode_flag)
                latency_ms = self._select_latency_s(batch_result.execution_time_s) * 1000 + optimizer_data.serving_cost
                # KV offload (Wiki RFC ``rfc_kv_cache_offloading_en.md``): this branch reads raw
                # execution time instead of the offload-aware ForwardLatencyRecord, so the
                # offload transfer cost must be folded here with the shared phase-aware
                # helper (decode miss-row H2D is serial -> "+"; prefill layerwise round
                # trip overlaps compute -> "max").
                latency_ms = fold_offload_transfer_time_ms(
                    latency_ms,
                    getattr(batch_result, "offload_mode", "none"),
                    getattr(batch_result, "offload_transfer_time_ms", 0.0),
                )
                device_memory_available_gb = batch_result.device_memory_available_gb
                breakdowns = format_breakdowns(batch_result.breakdowns)
                memory_info = build_memory_info(batch_result)
                profiling_source_times_s = _record_values(batch_result, "profiling_source_times_s")
                profiling_miss_reasons = _record_values(batch_result, "profiling_miss_reasons")
        else:
            latency_ms = optimizer_data.serving_cost
            device_memory_available_gb = float("inf")
            breakdowns = ""
            memory_info = None
            breakdown_sums = {}
            breakdown_counts = {}
            wave_keys = []
            wave_specs = []
            # Keep disaggregated prefill modeling simple and deterministic: each wave contains
            # only one chunk shape and is capped by max_batched_tokens. We do not aggregate
            # different chunk positions across queries into one wave, so this may be conservative
            # compared with engines that do cross-query chunk packing.
            # serving_cost is treated as one fixed phase overhead, while breakdowns are averaged
            # across all modeled waves to include every chunk shape. latency_ms is the phase
            # makespan; TTFT is the request-weighted drain average (see the wave loop below).
            for chunk in chunk_plan:
                wave_size = max(global_batched_token_limit // chunk.query_len, 1)
                remaining = concurrency
                while remaining > 0:
                    wave_concurrency = min(wave_size, remaining)
                    wave_key = self._make_forward_shape_key(
                        wave_concurrency,
                        optimizer_data,
                        decode_flag,
                        query_len=chunk.query_len,
                        seq_len=chunk.seq_len,
                        # Chunk lengths already include the image token
                        # budget; every request in this wave is on its first
                        # chunk position, so each wave's forward carries its
                        # own requests' image inputs exactly once.
                        image_tokens_included=True,
                        carry_image_input=chunk.is_first_chunk,
                    )
                    wave_keys.append(wave_key)
                    wave_specs.append(
                        (
                            wave_key,
                            wave_concurrency,
                            chunk.is_last_chunk,
                        )
                    )
                    remaining -= wave_concurrency

            latency_table = ForwardLatencyTable(
                self,
                optimizer_data,
            )
            latency_table.prefetch(wave_keys)

            # TTFT: request-weighted drain average. The whole candidate batch is
            # modeled as arriving together, so requests completed by later waves
            # queue behind earlier ones and observe the cumulative latency of
            # this and all preceding waves (issue #561: TTFT must grow with
            # concurrency so --ttft-limit can bound the concurrency search).
            prefill_ttft_sum_ms = 0.0
            for key, wave_concurrency, chunk_is_last in wave_specs:
                record = latency_table.get(key)
                latency_ms += record.latency_ms
                _accumulate_values(profiling_source_times_s, record.profiling_source_times_s)
                _accumulate_values(profiling_miss_reasons, record.profiling_miss_reasons)
                device_memory_available_gb = min(
                    device_memory_available_gb,
                    record.memory_left_gb,
                )
                memory_info = select_tightest_memory_info((memory_info, record.memory_info))
                if record.memory_left_gb < 0:
                    # OOM/partial replay leaves an incomplete request-level TTFT
                    # average; the reporting cascade falls back to the phase
                    # makespan and the memory-based early stop takes precedence.
                    break
                if chunk_is_last:
                    # Chunks and waves execute sequentially, so requests completed
                    # by this wave observe the cumulative latency of this and all
                    # preceding chunks and waves (serving_cost included).
                    prefill_ttft_sum_ms += wave_concurrency * latency_ms
                    prefill_ttft_request_count += wave_concurrency
                # Preserve the historical per-wave weighting: each wave contributes one normalized
                # breakdown distribution, even when multiple waves reuse the same latency table record.
                for breakdown_name, breakdown in record.raw_breakdowns.items():
                    total = sum(breakdown.values())
                    if total == 0:
                        continue
                    normalized_breakdown = {}
                    for category, value in breakdown.items():
                        if isinstance(value, float):
                            normalized_breakdown[category] = value / total
                    if normalized_breakdown:
                        accumulated = breakdown_sums.setdefault(breakdown_name, {})
                        for category, value in normalized_breakdown.items():
                            accumulated[category] = accumulated.get(category, 0.0) + value
                        breakdown_counts[breakdown_name] = breakdown_counts.get(breakdown_name, 0) + 1

            if breakdown_sums:
                average_breakdowns = {
                    breakdown_name: {
                        category: value / breakdown_counts[breakdown_name] for category, value in breakdown.items()
                    }
                    for breakdown_name, breakdown in breakdown_sums.items()
                }
                breakdowns = format_breakdowns(average_breakdowns)

        ttft = tpot = slo_tpot = None
        if decode_flag:
            if adaptive:
                outputs = selection.plan.expected_outputs
                total_out = sum(outputs)
                if latency_ms <= 0 or total_out <= 0 or any(e <= 0 for e in outputs):
                    tpot = 0.0
                    output_throughput = 0.0
                    slo_tpot = float("inf")
                else:
                    tpot = latency_ms * batch_size / total_out
                    output_throughput = 1000 * self.dp * total_out / latency_ms
                    slo_tpot = max(latency_ms / e for e in outputs)
            else:
                latency_ms = self._fold_decode_latency_ms(latency_ms, optimizer_data)
                tpot = latency_ms
                slo_tpot = tpot
                output_throughput = concurrency / tpot * 1000 if tpot > 0 else 0
        else:
            # The final sequence includes cached text and image placeholders exactly once.
            if variable_input_mode:
                total_input_tokens = self.dp * sum(chunk.seq_len for chunk in chunk_plan if chunk.is_last_chunk)
            elif unbounded_prefill:
                total_input_tokens = concurrency * (input_length + self._image_tokens_per_request(optimizer_data))
            else:
                total_input_tokens = concurrency * chunk_plan[-1].seq_len
            expected_request_count = batch_size if variable_input_mode else concurrency
            incomplete = prefill_ttft_sum_ms is not None and prefill_ttft_request_count != expected_request_count
            if prefill_ttft_sum_ms is not None and not incomplete:
                ttft = prefill_ttft_sum_ms / expected_request_count
            else:
                # OOM/partial replay has no complete request-level TTFT estimate. Keep the
                # phase latency for diagnostics; memory-based early stop takes precedence.
                ttft = latency_ms
            # All input tokens complete over the full phase, including the last wave.
            output_throughput = total_input_tokens / latency_ms * 1000 if latency_ms > 0 and not incomplete else 0

        if device_memory_available_gb < 0:
            output_throughput = 0.0
        token_s_device = output_throughput / self.dp / self.pp / self.tp / self.pcp
        parallel = format_parallel_label(
            self.model_runner.model.model_config.parallel_config,
            self.is_moe_model,
            optimizer_data.num_mtp_tokens,
            dflash_block_size=optimizer_data.dflash_block_size,
            dflash_acceptance_length=optimizer_data.dflash_acceptance_length,
            dspark_block_size=optimizer_data.dspark_block_size,
            dspark_acceptance_length=optimizer_data.dspark_acceptance_length,
            dspark_markov_rank=optimizer_data.dspark_markov_rank,
            dspark_adaptive_verification=adaptive,
            mtp_acceptance_length=(
                optimizer_data.acceptance_length
                if getattr(optimizer_data, "speculative_method", None) == "mtp"
                else None
            ),
        )

        logger.info(
            "TTFT: %r ms, TPOT: %r ms, "
            "Output Throughput: %.2f token/s, "
            "Concurrency: %d, "
            "parallel: %s, "
            "Memory Left: %.2f GB",
            ttft,
            tpot,
            output_throughput,
            concurrency,
            parallel,
            device_memory_available_gb,
        )

        summary = OptimizerSummary(optimizer_data)
        if memory_info:
            summary.set_memory_info(memory_info)
        # P1-42/P1-05: expose the vision-encoder accounting per phase so the
        # PD cross join can derive vision_time_ms_p / _d (vision runs on P only).
        # Both frames decide from the workload, not from the phase, so a text-only
        # PD run keeps the historical schema (same rule as aggregation;
        # review: stormchasingg).
        image_columns = list(IMAGE_COLUMNS) if self._has_image_workload(optimizer_data) else []
        if image_columns:
            encoder_waves, vision_time_ms = (
                self._encoder_row_accounting(optimizer_data, max(1, concurrency)) if not decode_flag else (1, 0.0)
            )
        else:
            encoder_waves, vision_time_ms = 1, 0.0
        columns = DISAGG_COLUMNS.copy() + image_columns
        data = [
            self.model_runner.user_input.device,
            optimizer_data.num_devices,
            self.model_runner.user_input.model_id,
            self.model_runner.user_input.quantize_linear_action,
            self.model_runner.user_input.quantize_attention_action,
            input_length,
            output_length,
            effective_input_length,
            optimizer_data.max_batched_tokens,
            prefill_num_chunks,
            latency_ms if not decode_flag and device_memory_available_gb >= 0 else None,
            concurrency,
            ttft,
            tpot,
            output_throughput,
            token_s_device,
            parallel,
            batch_size,
            breakdowns,
            _format_profiling_sources(profiling_source_times_s),
            PROFILING_SOURCE_SCOPE,
            _profiling_result_kind(profiling_source_times_s),
            _format_profiling_misses(profiling_miss_reasons),
            memory_info["model_weight_size_gb"] if memory_info else float("nan"),
            memory_info["kv_cache_size_gb"] if memory_info else float("nan"),
            memory_info["model_activation_size_gb"] if memory_info else float("nan"),
            memory_info["device_memory_available_gb"] if memory_info else float("nan"),
            *([encoder_waves, vision_time_ms] if image_columns else []),
        ]
        rows = [data]
        if variable_input_mode and not decode_flag:
            columns.insert(columns.index("output_length"), "num_input_tokens")
            data.insert(columns.index("output_length") - 1, "all")
            columns.insert(columns.index("concurrency"), "request_ratio")
            data.insert(columns.index("concurrency") - 1, 1.0)
            columns.insert(columns.index("concurrency"), "samples")
            data.insert(columns.index("concurrency") - 1, concurrency)
            #
            for composition_row in composition_rows:
                detail_row = data.copy()
                detail_row[columns.index("num_input_tokens")] = composition_row["num_input_tokens"]
                detail_row[columns.index("request_ratio")] = composition_row["request_ratio"]
                detail_row[columns.index("samples")] = composition_row["samples"]
                detail_row[columns.index("ttft")] = None
                detail_row[columns.index("tpot")] = None
                detail_row[columns.index("token/s")] = None
                detail_row[columns.index("token/s/device")] = None
                detail_row[columns.index("percentage_breakdowns")] = None
                detail_row[columns.index("profiling_sources")] = None
                detail_row[columns.index("profiling_source_scope")] = None
                detail_row[columns.index("profiling_result")] = None
                detail_row[columns.index("profiling_misses")] = None
                rows.append(detail_row)

        result_df = pd.DataFrame(columns=columns, data=rows).round(3)
        if not decode_flag and (variable_input_mode or total_input_tokens != concurrency * input_length):
            result_df["mean_input_tokens"] = total_input_tokens / concurrency
        if not decode_flag:
            slo_tpot = tpot
        if adaptive:
            result_df["max_request_tpot_ms"] = slo_tpot
        summary.set_summary_df(result_df)
        early_stop_reason = None
        if device_memory_available_gb < 0:
            early_stop_reason = EARLY_STOP_DECODE_OOM if decode_flag else EARLY_STOP_PREFILL_OOM
        summary.set_early_stop_flag(device_memory_available_gb, slo_tpot, ttft, reason=early_stop_reason)

        self._maybe_set_search_info(
            optimizer_data,
            device_memory_available_gb,
            batch_size,
            ttft,
            slo_tpot,
            summary,
        )

        return summary

    def _uses_adaptive_verification(self, optimizer_data: OptimizerData) -> bool:
        return super()._uses_adaptive_verification(optimizer_data) and self.is_decode_phase(optimizer_data)

    def _get_pp_inference_info(
        self,
        optimizer_data: OptimizerData,
        *,
        concurrency: int,
        decode_flag: bool,
        chunk_plan: list,
    ) -> OptimizerSummary:
        """Evaluate one disaggregated PP phase with phase-specific formulas."""
        batch_size = optimizer_data.batch_size
        input_length = optimizer_data.input_length
        effective_input_length = optimizer_data.get_effective_input_length()
        max_batched_tokens = optimizer_data.max_batched_tokens
        output_length = optimizer_data.output_length
        serving_cost_ms = optimizer_data.serving_cost or 0.0

        if decode_flag:
            if optimizer_data.length_distribution is not None:
                raise UnsupportedPPConfigurationError(
                    "PP>1 decode does not support variable-length input distribution; "
                    "use a fixed input_length or disable PP."
                )
            wave = self._evaluate_pp_wave(
                batch_size,
                optimizer_data,
                is_decode=True,
                repeat=True,
                resident_policy="full",
            )
            repeated = wave.repeated
            assert repeated is not None
            # Keep the request-level SLO separate from the measured wave period.
            tpot = self._fold_decode_latency_ms(repeated.worst_tpot_s * 1000.0, optimizer_data) + serving_cost_ms
            ttft = None
            completed_tokens = batch_size / self._fold_decode_latency_ms(1.0, optimizer_data)
        else:
            early_stop_reason = self._validate_pp_prefill_wave(optimizer_data, chunk_plan)
            if early_stop_reason is not None:
                summary = OptimizerSummary(optimizer_data)
                summary.set_early_stop_flag(-1.0, None, None, reason=early_stop_reason)
                return summary
            # Cached prefix is not recomputed here: query_len is the effective
            # (cache-miss) length, and seq_len is left to the downstream resolver to
            # infer cached_prefix + query_len (== full input_length). The throughput
            # numerator below still counts the full input_length.
            wave = self._evaluate_pp_wave(
                batch_size,
                optimizer_data,
                is_decode=False,
                repeat=True,
                query_len=effective_input_length,
                seq_len=None,
                resident_policy="inflight",
                chunk_shapes=chunk_plan if len(chunk_plan) > 1 else None,
                prefill_token_budget=max_batched_tokens,
            )
            # Explicit guards instead of assert: these are runtime
            # preconditions of the steady-state prefill path and must survive
            # `python -O`, failing with a diagnosable message rather than a
            # late TypeError on None.
            if wave.repeated is None or wave.prefill_request_ttft_s is None:
                raise RuntimeError(
                    "PP>1 prefill requires the steady-state evaluation (repeat=True) "
                    "to produce a repeated estimate and a request-level TTFT; got "
                    f"repeated={wave.repeated!r}, ttft={wave.prefill_request_ttft_s!r}."
                )
            # Request-level TTFT anchored on wave 1 (the no-queue anchor; see
            # _evaluate_pp_wave) plus the fixed serving cost. Steady-state
            # prefill throughput pairs one wave's tokens with the steady wave
            # period (measured_interval_s), matching the decode branch above.
            ttft = wave.prefill_request_ttft_s * 1000.0 + serving_cost_ms
            tpot = None
            prompt_length = (
                chunk_plan[-1].seq_len if chunk_plan else input_length + self._image_tokens_per_request(optimizer_data)
            )
            completed_tokens = batch_size * prompt_length

        # One service overhead per wave, including when a step emits multiple tokens.
        throughput_interval_s = wave.repeated.measured_interval_s + serving_cost_ms / 1000.0
        device_memory_available_gb = wave.memory_left_gb
        output_throughput = (
            completed_tokens * self.dp / throughput_interval_s
            if throughput_interval_s > 0 and not wave.memory_exceeded
            else 0.0
        )
        token_s_device = output_throughput / self.dp / self.pp / self.tp / self.pcp
        parallel = format_parallel_label(
            self.model_runner.model.model_config.parallel_config,
            self.is_moe_model,
            optimizer_data.num_mtp_tokens,
            dflash_block_size=optimizer_data.dflash_block_size,
            dflash_acceptance_length=optimizer_data.dflash_acceptance_length,
            dspark_block_size=optimizer_data.dspark_block_size,
            dspark_acceptance_length=optimizer_data.dspark_acceptance_length,
            dspark_markov_rank=optimizer_data.dspark_markov_rank,
            mtp_acceptance_length=(
                optimizer_data.acceptance_length
                if getattr(optimizer_data, "speculative_method", None) == "mtp"
                else None
            ),
        )
        logger.info(
            "PP>1 %s: TTFT=%r ms, TPOT=%r ms, Throughput=%.2f token/s, "
            "Concurrency=%d, makespan=%.4f s, bottleneck_stage=%d, Memory Left=%.2f GB",
            "decode" if decode_flag else "prefill",
            ttft,
            tpot,
            output_throughput,
            concurrency,
            wave.schedule.makespan_s,
            wave.bottleneck_stage_id,
            device_memory_available_gb,
        )

        memory_info = {
            "total_device_memory_gb": self.model_runner.total_device_memory_gb,
            "model_weight_size_gb": float("nan"),
            "kv_cache_size_gb": float("nan"),
            "model_activation_size_gb": float("nan"),
            "reserved_memory_gb": float(self.model_runner.user_input.reserved_memory_gb or 0.0),
            "device_memory_available_gb": device_memory_available_gb,
        }
        summary = OptimizerSummary(optimizer_data)
        summary.set_memory_info(memory_info)
        profiling_source_times_s = wave.profiling_source_times_s
        profiling_miss_reasons = wave.profiling_miss_reasons
        data = [
            self.model_runner.user_input.device,
            optimizer_data.num_devices,
            self.model_runner.user_input.model_id,
            self.model_runner.user_input.quantize_linear_action,
            self.model_runner.user_input.quantize_attention_action,
            input_length,
            output_length,
            effective_input_length,
            max_batched_tokens,
            len(chunk_plan),
            (wave.schedule.makespan_s * 1000.0 + serving_cost_ms)
            if not decode_flag and not wave.memory_exceeded
            else None,
            concurrency,
            ttft,
            tpot,
            output_throughput,
            token_s_device,
            parallel,
            batch_size,
            format_breakdowns(wave.raw_breakdowns) if wave.raw_breakdowns else "",
            _format_profiling_sources(profiling_source_times_s),
            PROFILING_SOURCE_SCOPE,
            _profiling_result_kind(profiling_source_times_s),
            _format_profiling_misses(profiling_miss_reasons),
            memory_info["model_weight_size_gb"],
            memory_info["kv_cache_size_gb"],
            memory_info["model_activation_size_gb"],
            memory_info["device_memory_available_gb"],
        ]
        result_df = pd.DataFrame(columns=DISAGG_COLUMNS, data=[data]).round(3)
        if not decode_flag and prompt_length != input_length:
            result_df["mean_input_tokens"] = prompt_length
        summary.set_summary_df(result_df)

        early_stop_reason = None
        if wave.memory_exceeded:
            early_stop_reason = EARLY_STOP_DECODE_OOM if decode_flag else EARLY_STOP_PREFILL_OOM
        summary.set_early_stop_flag(device_memory_available_gb, tpot, ttft, reason=early_stop_reason)
        self._maybe_set_search_info(
            optimizer_data,
            device_memory_available_gb,
            batch_size,
            ttft,
            tpot,
            summary,
        )
        return summary
