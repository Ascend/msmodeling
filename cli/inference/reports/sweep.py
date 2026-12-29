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

"""Sweep batch size on one loaded model and collect network and operator latency."""

from __future__ import annotations

import copy
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from cli.inference.reports.latency import BoundShare, LatencyReport, SweepPoint, aggregate_operators
from cli.registry.shared import QUANTIZE_LINEAR_ACTION
from tensor_cast.model_config import ParallelConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StrategySpec:
    """One explicitly requested parallel strategy; no search or enumeration."""

    name: str
    num_devices: int = 1
    tp_size: int = 1
    pp_size: int = 1
    dp_size: int = 1
    ep_size: int = 1
    dcp_size: int = 1
    num_mtp_tokens: int = 0
    acceptance_length: Optional[float] = None

    def __post_init__(self) -> None:
        values = (self.num_devices, self.tp_size, self.pp_size, self.dp_size, self.ep_size, self.dcp_size)
        if not self.name.strip():
            raise ValueError("strategy name must not be empty")
        if any(value < 1 for value in values):
            raise ValueError("strategy sizes must be positive integers")
        ParallelConfig(
            world_size=self.num_devices,
            tensor_parallel_size=self.tp_size,
            data_parallel_size=self.dp_size,
            pipeline_parallel_size=self.pp_size,
            expert_parallel_size=self.ep_size,
            decode_context_parallel_size=self.dcp_size,
        )
        if self.num_mtp_tokens < 0:
            raise ValueError("num_mtp_tokens must be non-negative")
        if self.acceptance_length is not None and self.acceptance_length < 0:
            raise ValueError("acceptance_length must be non-negative")
        if self.num_mtp_tokens == 0 and self.acceptance_length is not None:
            raise ValueError("acceptance_length requires num_mtp_tokens")


@dataclass
class StrategyLatencyPoint:
    strategy_name: str
    batch_size: int
    batch_per_dp_rank: Optional[int]
    ttft_s: Optional[float] = None
    itl_s: Optional[float] = None
    decode_step_s: Optional[float] = None
    average_tokens_per_step: float = 1.0
    prefill_memory_available_gb: Optional[float] = None
    decode_memory_available_gb: Optional[float] = None
    prefill_oom: bool = False
    decode_oom: bool = False
    error: Optional[str] = None


@dataclass
class StrategyLatencyReport:
    model_id: str
    device: str
    input_length: int
    batch_sizes: Sequence[int]
    strategies: Sequence[StrategySpec]
    points: Sequence[StrategyLatencyPoint]
    performance_model: str = "analytic"
    quantize_linear: str = QUANTIZE_LINEAR_ACTION.default.value
    ttft_sla_ms: Optional[float] = None
    itl_sla_ms: Optional[float] = None
    command: str = ""
    metrics: Sequence[str] = ("ttft", "itl")
    context_length: Optional[int] = None
    num_hidden_layers: Optional[int] = None


def _classified_share(breakdowns: dict[str, dict[str, float]], model_name: str) -> BoundShare:
    key = f"{model_name}_OpBound"
    values = breakdowns.get(key)
    if values is None:
        for name, candidate in breakdowns.items():
            if name.endswith("_OpBound"):
                values = candidate
                break
    return BoundShare.from_mapping(values or {})


def _component_share(events: Sequence[Any], model_name: str) -> BoundShare:
    total = BoundShare()
    for event in events:
        if getattr(event, "is_spill", False):
            continue
        result = event.perf_results.get(model_name)
        if result is None:
            continue
        total = total.add(BoundShare.from_result(result))
    return total


def point_from_runtime(
    batch_size: int,
    execution_time_s: float,
    breakdowns: dict[str, dict[str, float]],
    events: Sequence[Any],
    model_name: str,
) -> SweepPoint:
    """Build one sweep point from a finished runtime."""
    return SweepPoint(
        batch_size=batch_size,
        latency_s=execution_time_s,
        classified=_classified_share(breakdowns, model_name),
        components=_component_share(events, model_name),
        operators=aggregate_operators(events, model_name, batch_size),
    )


@contextmanager
def _batch_requests(runner, user_input, *, per_rank):
    """Bind batch-dependent metrics and requests only for this inference."""
    config = getattr(runner, "user_input", user_input)
    original_size = config.num_queries
    requests = [user_input.get_request_info()]
    # A template wrapper delegates reads but an assignment would shadow its inner runner.
    owns_default = "request_info_default" in vars(runner)
    original_requests = getattr(runner, "request_info_default", None)
    try:
        # Strategy points and their legacy defaults are per rank. ModelRunner
        # splits global concurrency itself, both for input shapes and for metrics.
        config.num_queries = user_input.num_queries * (user_input.dp_size if per_rank else 1)
        runner.request_info_default = requests
        yield [config.get_request_info()] if per_rank else requests
    finally:
        config.num_queries = original_size
        if owns_default:
            runner.request_info_default = original_requests
        else:
            vars(runner).pop("request_info_default", None)


def sweep_loaded_runner(
    runner,
    user_input,
    batch_sizes: Sequence[int],
    *,
    top_k: int = 10,
    show_metrics: bool = False,
    before_batch=None,
    after_batch=None,
    run_batch=None,
    batches_are_per_rank: bool = False,
) -> LatencyReport:
    """Resimulate ``batch_sizes`` on a runner already built by text-generate."""
    from tensor_cast.core.input_generator import generate_inputs

    original_user_input = user_input
    user_input = copy.copy(user_input)
    sizes = [int(size) for size in batch_sizes]
    if not sizes or any(size < 1 for size in sizes):
        raise ValueError("batch_sizes must be positive integers")

    points: list[SweepPoint] = []
    model_name = "analytic"
    for batch_size in sizes:
        user_input.num_queries = batch_size
        if before_batch is not None:
            before_batch(batch_size)
            user_input.chrome_trace = getattr(original_user_input, "chrome_trace", None)
        captured: dict[str, Any] = {}

        def _observe(runtime, captured=captured):
            captured.setdefault("events", []).extend(runtime.event_list)

        logger.info("Simulating batch_size=%s", batch_size)
        with _batch_requests(runner, user_input, per_rank=batches_are_per_rank) as requests:
            if run_batch is None:
                metrics = runner.run_inference(
                    requests=requests, generate_inputs_func=generate_inputs, runtime_observer=_observe
                )
            else:
                runner.request_info_default = requests
                metrics = run_batch(batch_size, _observe)
            if show_metrics:
                metrics.print_info()
            if after_batch is not None:
                after_batch(batch_size, metrics)
        events = captured.get("events")
        if events is None:
            raise RuntimeError(f"batch {batch_size} finished without a runtime")
        model_name = metrics.perf_model_name or model_name
        latency = metrics.execution_time_s.get(model_name)
        if latency is None:
            raise ValueError(f"batch {batch_size} missing execution time for {model_name}")
        if getattr(metrics, "device_memory_available_gb", None) is None:
            raise ValueError(f"batch {batch_size} missing device_memory_available_gb")
        latency_s = float(latency)
        available = float(metrics.device_memory_available_gb)
        point = point_from_runtime(
            batch_size,
            latency_s,
            metrics.breakdowns,
            events,
            model_name,
        )
        point.memory_available_gb = available
        point.oom = available < 0
        logger.info(
            "batch %s latency %.4f ms bound %s available %.3f GB oom %s",
            batch_size,
            latency_s * 1e3,
            point.bound,
            available,
            point.oom,
        )
        points.append(point)

    quantize = getattr(user_input, "quantize_linear_action", "DISABLED")
    quantize_name = getattr(quantize, "name", None) or str(quantize)
    speculative = getattr(user_input, "speculative", None)
    tokens_per_step = None
    if getattr(user_input, "decode", False) and speculative is not None and speculative.enabled():
        tokens_per_step = speculative.fold_divisor()
    return LatencyReport(
        model_id=str(user_input.model_id),
        num_devices=getattr(user_input, "world_size", None),
        average_tokens_per_step=tokens_per_step,
        device=str(user_input.device),
        phase="decode" if getattr(user_input, "decode", False) else "prefill",
        query_length=int(user_input.query_len),
        context_length=int(user_input.context_length),
        tp_size=int(getattr(user_input, "tp_size", 1) or 1),
        quantize_linear=quantize_name,
        performance_model=model_name,
        points=points,
        top_k=top_k,
    )


def _strategy_phase_report(
    *,
    model_id: str,
    device: str,
    input_length: int,
    context_length: Optional[int],
    batches_per_rank: Sequence[int],
    strategy: StrategySpec,
    phase: str,
    quantize_linear: str,
    performance_model: str,
    num_hidden_layers: Optional[int],
) -> LatencyReport:
    """Run one fixed strategy for one phase across the supplied per-rank batches."""
    import tensor_cast.device_profiles  # noqa: F401
    from tensor_cast.core.model_runner import ModelRunner
    from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
    from tensor_cast.core.user_config import UserInputConfig

    # Legacy paired reports use the prompt as Decode context. The CLI supplies both lengths explicitly.
    decode = phase == "decode"
    query = 1 if decode and context_length is None else input_length
    user_input = UserInputConfig(
        device=device,
        model_id=model_id,
        num_queries=int(batches_per_rank[0]) * strategy.dp_size,
        query_len=strategy.num_mtp_tokens + 1 if decode and strategy.num_mtp_tokens else query,
        context_length=context_length if context_length is not None else (input_length if decode else 0),
        decode=decode,
        num_mtp_tokens=strategy.num_mtp_tokens if phase == "decode" else 0,
        speculative_method="mtp" if phase == "decode" and strategy.num_mtp_tokens else None,
        num_speculative_tokens=strategy.num_mtp_tokens if phase == "decode" else 0,
        num_speculative_tokens_explicit=bool(phase == "decode" and strategy.num_mtp_tokens),
        acceptance_length=(5.0 if strategy.acceptance_length is None else strategy.acceptance_length),
        world_size=strategy.num_devices,
        tp_size=strategy.tp_size,
        pp_size=strategy.pp_size,
        dp_size=strategy.dp_size,
        ep_size=strategy.ep_size,
        dcp_size=strategy.dcp_size,
        quantize_linear_action=QuantizeLinearAction(quantize_linear),
        performance_model=performance_model,
        do_compile=False,
        **({"num_hidden_layers_override": num_hidden_layers} if num_hidden_layers is not None else {}),
    )
    logger.info("Building strategy=%s phase=%s", strategy.name, phase)
    return sweep_loaded_runner(ModelRunner(user_input), user_input, batches_per_rank, batches_are_per_rank=True)


def run_strategy_comparison(
    *,
    model_id: str,
    batch_sizes: Sequence[int],
    input_length: int,
    strategies: Sequence[StrategySpec],
    device: str = "TEST_DEVICE",
    quantize_linear: str = QUANTIZE_LINEAR_ACTION.default.value,
    performance_model: str = "analytic",
    num_hidden_layers: Optional[int] = None,
    ttft_sla_ms: Optional[float] = None,
    itl_sla_ms: Optional[float] = None,
    command: str = "",
    metrics: Sequence[str] = ("ttft", "itl"),
    context_length: Optional[int] = None,
) -> StrategyLatencyReport:
    """Collect model-side TTFT and one-step ITL for explicitly supplied strategies."""
    batches = [int(value) for value in batch_sizes]
    if not batches or any(value < 1 for value in batches):
        raise ValueError("batch_sizes must be positive integers")
    if input_length < 1:
        raise ValueError("input_length must be a positive integer")
    if not strategies:
        raise ValueError("at least one strategy is required")
    requested_metrics = tuple(dict.fromkeys(str(value).lower() for value in metrics))
    if not requested_metrics or any(value not in {"ttft", "itl"} for value in requested_metrics):
        raise ValueError("metrics must contain ttft and/or itl")
    if ttft_sla_ms is not None and ttft_sla_ms <= 0:
        raise ValueError("ttft_sla_ms must be positive")
    if itl_sla_ms is not None and itl_sla_ms <= 0:
        raise ValueError("itl_sla_ms must be positive")

    points: list[StrategyLatencyPoint] = []
    for strategy in strategies:
        valid = [(batch, batch // strategy.dp_size) for batch in batches if batch % strategy.dp_size == 0]
        by_batch = {
            batch: StrategyLatencyPoint(strategy.name, batch, batch // strategy.dp_size)
            if batch % strategy.dp_size == 0
            else StrategyLatencyPoint(
                strategy.name,
                batch,
                None,
                error=f"global batch {batch} is not divisible by DP={strategy.dp_size}",
            )
            for batch in batches
        }
        if valid:
            per_rank = [item[1] for item in valid]
            phase_metrics = []
            if "ttft" in requested_metrics:
                phase_metrics.append(("prefill", "ttft_s"))
            if "itl" in requested_metrics:
                phase_metrics.append(("decode", "itl_s"))
            for phase, metric in phase_metrics:
                try:
                    phase_report = _strategy_phase_report(
                        model_id=model_id,
                        device=device,
                        input_length=input_length,
                        context_length=context_length,
                        batches_per_rank=per_rank,
                        strategy=strategy,
                        phase=phase,
                        quantize_linear=quantize_linear,
                        performance_model=performance_model,
                        num_hidden_layers=num_hidden_layers,
                    )
                    phase_points = {point.batch_size: point for point in phase_report.points}
                    for global_batch, rank_batch in valid:
                        source = phase_points.get(rank_batch)
                        if source is None:
                            continue
                        target = by_batch[global_batch]
                        if phase == "decode" and source.latency_s is not None:
                            requested_accept = 5.0 if strategy.acceptance_length is None else strategy.acceptance_length
                            accepted = min(max(requested_accept, 0.0), float(strategy.num_mtp_tokens))
                            divisor = accepted + 1.0 if strategy.num_mtp_tokens else 1.0
                            target.decode_step_s = source.latency_s
                            target.average_tokens_per_step = divisor
                            target.itl_s = source.latency_s / divisor
                        else:
                            setattr(target, metric, source.latency_s)
                        if phase == "prefill":
                            target.prefill_memory_available_gb = source.memory_available_gb
                            target.prefill_oom = source.oom
                        else:
                            target.decode_memory_available_gb = source.memory_available_gb
                            target.decode_oom = source.oom
                except Exception as exc:
                    logger.warning("strategy %s %s failed: %s", strategy.name, phase, exc)
                    for global_batch, _rank_batch in valid:
                        target = by_batch[global_batch]
                        message = f"{phase}: {exc}"
                        target.error = f"{target.error}; {message}" if target.error else message
        points.extend(by_batch[batch] for batch in batches)

    return StrategyLatencyReport(
        model_id=model_id,
        device=device,
        input_length=input_length,
        batch_sizes=batches,
        strategies=list(strategies),
        points=points,
        performance_model=performance_model,
        quantize_linear=quantize_linear,
        ttft_sla_ms=ttft_sla_ms,
        itl_sla_ms=itl_sla_ms,
        command=command,
        metrics=requested_metrics,
        num_hidden_layers=num_hidden_layers,
        context_length=context_length,
    )
