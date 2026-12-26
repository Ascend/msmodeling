# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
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
import os
from collections.abc import MutableMapping
from contextlib import contextmanager
from math import isclose
import time
from pathlib import Path
from typing import Optional, TypedDict
from uuid import uuid4

import numpy as np
from loguru import logger

from ..common import get_train_sub_path, is_mindie, is_vllm
from ..config.base_config import (
    CONCURRENCYS,
    FOLDER_LIMIT_SIZE,
    REAL_EVALUATION,
    REQUESTRATES,
)
from ..config.config import (
    DecodeContext,
    ErrorSeverity,
    OptimizerConfigField,
    PerformanceIndex,
    get_settings,
    map_param_with_value,
)
from ..config.constant import MULTIHOST_INFER_ENGINE, Stage
from ..logging import (
    MATCHED_SNIPPET_PREFIX,
    LogStage,
    format_evaluation_failure,
    format_failure_report,
    format_subprocess_ready,
)
from ..failure import (
    EvaluationTimeout,
    ProcessError,
    ProcessRole,
    capture_process_failure,
    with_failure,
)
from ..optimizer.errors import ConcurrencySweepError, OptimizerError
from ..optimizer.health_check import (
    BenchmarkHealthCheckHook,
    BenchmarkHookPoint,
    ErrorContext,
    FatalError,
    HealthCheckContext,
    RetryableError,
    ServiceHealthCheckHook,
    ServiceHookPoint,
    benchmark_health_checks_hooks,
    service_health_checks_hooks,
)
from ..optimizer.early_exit import (
    EarlyExitController,
    EarlyExitPhase,
    EarlyExitTriggered,
    MetricsUnavailableError,
    VllmMetricsClient,
)
from ..optimizer.outcome import RunOutcome, RunStatus
from ..optimizer.observability import ObservationManager
from .early_exit_context import SUPPORTED_ENGINES, metrics_endpoint, reference_scope, safe_metrics_url
from ..optimizer.evaluation_timing import (
    RUNTIME_BASELINE_WARN_RATIO,
    EvaluationKind,
    EvaluationTiming,
)
from ..optimizer.multihost_adapter import run_multihost_trial
from ..optimizer.performance_tunner import PerformanceTuner
from ..optimizer.plugins.simulate import Simulator
from ..optimizer.protocols import (
    SupportsCheckSuccess,
    SupportsDataField,
    SupportsHealth,
    SupportsPrepare,
)
from ..optimizer.store import DataStorage
from ..optimizer.utils import backup, get_folder_size


class SweepLevelResult(TypedDict, total=False):
    concurrency: int
    performance: PerformanceIndex | None
    measured_concurrency: float | None
    error: str
    skipped: str


SWEEP_SLO_CLIFF_MARGIN = 1.2


class Scheduler:
    def __init__(
        self,
        simulator,
        benchmark,
        data_storage: DataStorage,
        bak_path: Optional[Path] = None,
        retry_number: int = 3,
        wait_start_time: Optional[int] = None,
        engine: Optional[str] = None,
        benchmark_run_count: int = 1,
        early_exit_stage: str = "standard",
    ):
        if benchmark_run_count < 1:
            raise ValueError("benchmark_run_count must be greater than or equal to 1")
        self.simulator = simulator
        self.benchmark = benchmark
        self.data_storage = data_storage
        self.engine = engine
        self.early_exit_stage = early_exit_stage
        self._early_exit_metadata = {}
        self._service_drain_failed = False
        self._early_exit_decisions_allowed = True
        self.benchmark_run_count = benchmark_run_count
        self.bak_path = bak_path
        self.retry_number = retry_number
        self.wait_time = wait_start_time or get_settings().wait_start_time
        self.current_back_path = None
        self._sweep_fallback_back_path = None
        # Backup phase marker: "pso" / "refine" / "default"; None means no optimization phase (falls back to the old plain-number dirs)
        self.backup_phase = None
        # Iteration index of the current phase; together with backup_phase forms a top-level dir under back_up, e.g. pso_001, refine_002
        self.backup_iter = 0
        self.simulate_run_info = None
        self.simulate_launch_plan = {}
        self.pd_agent_context = None
        self.pd_archive_root = Path(".")
        self.pd_trial_purpose = "search"
        self._pd_budget_deadline = None
        self.performance_index = None
        self._error_info = None
        self.last_outcome: Optional[RunOutcome] = None
        # Runtime bookkeeping of the evaluation in flight: start time, first-duration
        # baseline and the once-per-evaluation warning flag live together here.
        self.timing = EvaluationTiming()
        self.del_log = None
        self.current_phase = EarlyExitPhase.EVALUATION
        self.early_exit_controller = None
        self.early_exit_fitness_evaluator: Optional[PerformanceTuner] = None
        self._auto_early_exit_controller = False
        self._early_exit_disabled_depth = 0
        self._metrics_unavailable_warned = False
        self.early_exit_info = None
        self.current_case_id: Optional[str] = None
        self.benchmark_pass = 1
        self._case_sequence = 0
        self.observability_root: Optional[Path] = None
        self.observability_round_index = 1
        self.observability_run_id: Optional[str] = None
        self._observation: Optional[ObservationManager] = None
        self._observation_disabled = False
        self.service_checks = ServiceHealthCheckHook()
        self.benchmark_checks = BenchmarkHealthCheckHook()
        self._register_default_checks()

    @property
    def first_duration(self) -> Optional[float]:
        """Duration of the first completed full evaluation, the baseline for later ones."""
        return self.timing.first_duration

    def _observe_timing(self) -> Optional[float]:
        """Record the finished evaluation; only a complete run may become a baseline.

        An evaluation cut short by an early exit measures a shorter workload than the
        next one will, so it must not define the baseline the polling loops warn
        against.  Every finish site goes through here so the rule cannot drift apart.
        """
        completed = not self.error_info and not getattr(self.performance_index, "early_exit", False)
        return self.timing.observe(succeeded=completed)

    @property
    def error_info(self):
        if self.last_outcome is not None and self.last_outcome.error_context is not None:
            return self.last_outcome.error_context
        return self._error_info

    @error_info.setter
    def error_info(self, value):
        self._error_info = value

    def _register_default_checks(self):
        """Register default health checks (can be overridden by subclasses)"""
        for name, func, priority in service_health_checks_hooks:
            self.service_checks.register(name, func, priority=priority)
        for name, func, priority in benchmark_health_checks_hooks:
            self.benchmark_checks.register(name, func, priority=priority)

    def _ensure_observation(self) -> Optional[ObservationManager]:
        if self._observation is not None or self._observation_disabled:
            return self._observation
        if self.engine not in {"vllm", "vllm_pd"}:
            self._observation_disabled = True
            logger.info("[observability] benchmark metrics are skipped for engine={}", self.engine)
            return None
        env = getattr(self.simulator, "env", None)
        if not isinstance(env, MutableMapping):
            self._observation_disabled = True
            logger.warning("[observability] benchmark metrics are skipped because simulator.env is unavailable")
            return None
        metrics_url = self._metrics_url()
        if not metrics_url:
            self._observation_disabled = True
            logger.warning("[observability] benchmark metrics are skipped because the metrics URL is unknown")
            return None
        root = self.observability_root
        if root is None:
            root = Path(get_settings().output) / "observability"
            self.observability_root = root
        self._observation = ObservationManager(
            root=root,
            env=env,
            run_id=self._resolve_observation_run_id(),
            round_index=self.observability_round_index,
        )
        logger.info("[observability] benchmark metrics enabled: root={}", root)
        return self._observation

    def _resolve_observation_run_id(self) -> str:
        storage_run_id = getattr(self.data_storage, "optimization_run_id", None)
        if isinstance(storage_run_id, str) and storage_run_id.strip():
            return storage_run_id.strip()
        if self.observability_run_id is None:
            self.observability_run_id = uuid4().hex[:8]
        return self.observability_run_id

    def _remote_observation_targets(self):
        provider = getattr(self.simulator, "observation_targets", None)
        if not callable(provider):
            return []
        try:
            return list(provider())
        except (AttributeError, TypeError, ValueError) as error:
            logger.warning("[observability] failed to discover remote targets: {}", error)
            return []

    def _metrics_url(self) -> Optional[str]:
        benchmark_url = getattr(self.benchmark, "metrics_url", None)
        if isinstance(benchmark_url, str) and benchmark_url.strip():
            return benchmark_url
        command = getattr(getattr(get_settings(), "vllm", None), "command", None)
        if command is None:
            return None
        host = getattr(command, "host", None)
        port = getattr(command, "port", None)
        if not isinstance(port, str):
            return None
        host = host.strip() if isinstance(host, str) and host.strip() else "127.0.0.1"
        port = port.strip()
        if not port.isdigit():
            return None
        if host in {"0.0.0.0", "::"}:
            host = "127.0.0.1"
        return f"http://{host}:{port}/metrics"

    def _prepare_observation_for_trial(self, *, new_service: bool = True) -> None:
        manager = self._ensure_observation()
        if manager is None:
            return
        manager.round_index = self.observability_round_index
        try:
            manager.prepare_trial(self.current_case_id or "trial", new_service=new_service)
            if new_service:
                apply_environment = getattr(self.simulator, "set_observation_environment", None)
                if callable(apply_environment):
                    apply_environment(manager.service_environment())
        except (OSError, TypeError, ValueError) as error:
            self._observation_disabled = True
            self._observation = None
            logger.warning("[observability] failed to prepare benchmark metrics: {}", error)

    @contextmanager
    def _observe_benchmark(self):
        manager = self._observation
        session = None
        if manager is not None:
            manager.set_remote_targets(self._remote_observation_targets())
            session = manager.begin_bench(
                metrics_url=self._metrics_url() or "",
                phase=self.current_phase.value,
                command=getattr(self.benchmark, "command", None),
            )
        error = None
        try:
            yield
        except Exception as exc:
            error = exc
            raise
        finally:
            if session is not None and manager is not None:
                process = getattr(self.benchmark, "process", None)
                return_code = process.poll() if process is not None else None
                if error is not None:
                    status = "failed"
                elif return_code is None:
                    status = "unknown"
                else:
                    status = "completed" if return_code == 0 else "failed"
                manager.finish_bench(session, return_code=return_code, status=status)

    def _run_benchmark_pass(self, monitor_service: bool = True, sleep_before_monitor: float = 1.0) -> None:
        with self._observe_benchmark():
            self.benchmark.run(tuple(self.simulate_run_info))
            if sleep_before_monitor > 0:
                time.sleep(sleep_before_monitor)
            self.monitoring_status(monitor_service=monitor_service)

    def _create_check_context(self, elapsed: float) -> HealthCheckContext:
        """Create check context"""
        return HealthCheckContext(
            simulator=self.simulator,
            benchmark=self.benchmark,
            scheduler=self,
            current_time=time.time(),
            elapsed_time=elapsed,
        )

    def _handle_error(self, error_context: ErrorContext, role: ProcessRole) -> None:
        """Raise different exceptions based on error type, carrying the failing role."""
        failure = capture_process_failure(getattr(self, role.target_attr, None), role)
        message = error_context.message
        snippet = (error_context.details or {}).get("log_snippet")
        if snippet:
            snippet_text = str(snippet).strip()
            if snippet_text:
                message = f"{message}\n  {MATCHED_SNIPPET_PREFIX}:\n    {snippet_text}"
        if error_context.severity == ErrorSeverity.FATAL:
            raise with_failure(FatalError(message), failure)
        raise with_failure(RetryableError(message), failure)

    @contextmanager
    def disable_early_exit(self):
        self._early_exit_disabled_depth += 1
        try:
            yield
        finally:
            self._early_exit_disabled_depth -= 1

    @property
    def early_exit_disabled(self) -> bool:
        return self._early_exit_disabled_depth > 0

    @staticmethod
    def _has_fixed_request_rate(params_field: tuple[OptimizerConfigField, ...]) -> bool:
        request_rate_fields = [field for field in params_field or () if field.name in REQUESTRATES]
        if not request_rate_fields:
            return False
        for field in request_rate_fields:
            if field.constant is not None:
                continue
            try:
                if isclose(float(field.min), float(field.max)):
                    continue
            except (TypeError, ValueError):
                return False
            return False
        return True

    def _configure_early_exit_controller(self, *, fine_tune=False):
        self._early_exit_metadata = {}
        config = get_settings().benchmark_early_exit
        self._early_exit_decisions_allowed = config.apply_to_fine_tune if fine_tune else config.apply_to_pso
        if self.early_exit_controller is not None and not self._auto_early_exit_controller:
            return
        settings = get_settings()
        config = settings.benchmark_early_exit
        if (
            not config.enabled
            or self.early_exit_stage in {"prefill", "decode", "pd_search"}
            or not (config.apply_to_fine_tune or config.apply_to_pso)
        ):
            if self._auto_early_exit_controller:
                self.early_exit_controller = None
                self._auto_early_exit_controller = False
            return
        if self.engine not in SUPPORTED_ENGINES:
            if self._auto_early_exit_controller:
                self.early_exit_controller = None
                self._auto_early_exit_controller = False
            logger.warning(
                "Benchmark early exit is enabled but unsupported for engine '{}'; "
                "supported engines are vllm, multihost_infer and vllm_pd.",
                self.engine,
            )
            return
        try:
            url, source = metrics_endpoint(self.engine, config.metrics_url, self.simulator, self.benchmark)
            self._metrics_url = url
        except (ValueError, TypeError):
            url, source = None, None
        if url is None:
            self.early_exit_controller = None
            self._auto_early_exit_controller = False
            self._early_exit_metadata = {"fail_open_reason": "metrics_endpoint_unavailable"}
            return
        token = None
        if self.engine == "vllm_pd":
            from urllib.parse import urlsplit

            proxy_url = getattr(self.simulator, "base_url", None)
            if source == "derived_pd_proxy" or (
                isinstance(proxy_url, str)
                and urlsplit(url).netloc == urlsplit(proxy_url).netloc
                and urlsplit(url).scheme == urlsplit(proxy_url).scheme
            ):
                token = getattr(self.simulator, "_early_exit_control_token", None) or os.environ.get(
                    "OPTIX_PROXY_CONTROL_TOKEN"
                )
        fitness_evaluator = self.early_exit_fitness_evaluator
        if fitness_evaluator is None:
            fitness_evaluator = PerformanceTuner(
                ttft_penalty=settings.ttft_penalty,
                tpot_penalty=settings.tpot_penalty,
                success_rate_penalty=settings.success_rate_penalty,
                ttft_slo=settings.ttft_slo,
                tpot_slo=settings.tpot_slo,
                success_rate_slo=settings.success_rate_slo,
                generate_speed_target=settings.generate_speed_target,
            )
        schema = "pd_proxy_v1" if self.engine == "vllm_pd" else "vllm_v1"
        scope = reference_scope(
            self.engine, self.simulator, self.benchmark, self.simulate_run_info, fitness_evaluator, schema
        )
        self.data_storage.reference_scope_id = scope
        self._early_exit_metadata = {
            "optimization_run_id": self.data_storage.optimization_run_id,
            "reference_scope_id": scope,
            "metrics_url": safe_metrics_url(url),
            "metrics_url_source": source,
            "metrics_schema_id": schema,
        }
        self._early_exit_metadata = {k: v for k, v in self._early_exit_metadata.items() if isinstance(v, str)}
        reference = self.data_storage.get_reference_performance_index()
        if isinstance(reference, PerformanceIndex):
            self._early_exit_metadata["reference_case_id"] = reference.case_id
        elif reference is None:
            self._early_exit_metadata["fail_open_reason"] = "reference_unavailable"
        max_num_seqs = self._run_parameter_value("MAX_NUM_SEQS")
        max_concurrency = self._run_parameter_value(*CONCURRENCYS)
        sample_sink = self._record_metrics_sample if config.action == "report" else None
        if self.early_exit_controller is not None:
            self.early_exit_controller.metrics_client.metrics_url = url
            self.early_exit_controller.metrics_client.bearer_token = token
            self.early_exit_controller.reference = reference
            self.early_exit_controller.fitness_evaluator = fitness_evaluator
            update_context = getattr(self.early_exit_controller, "update_runtime_context", None)
            if callable(update_context):
                update_context(max_num_seqs, max_concurrency, sample_sink)
            return
        self.early_exit_controller = EarlyExitController(
            config=config,
            metrics_client=VllmMetricsClient(
                metrics_url=url,
                bearer_token=token,
                timeout_seconds=config.timeout_seconds,
            ),
            reference=reference,
            fitness_evaluator=fitness_evaluator,
            max_num_seqs=max_num_seqs,
            max_concurrency=max_concurrency,
            sample_sink=sample_sink,
        )
        self._auto_early_exit_controller = True
        logger.info(
            "Benchmark early exit enabled for engine {}; action={}, metrics_url={}, source={}, metrics_trace={}",
            self.engine,
            config.action,
            safe_metrics_url(url),
            source,
            "enabled" if sample_sink is not None else "disabled",
        )

    def _run_parameter_value(self, *names: str):
        for field in self.simulate_run_info or ():
            if field.name in names:
                return field.value
        return None

    def _new_case_id(self) -> str:
        self._pd_budget_deadline = None
        if getattr(self, "engine", None) == "vllm_pd":
            self.simulate_launch_plan = {}
            self.simulator._optix_pd_launch_plan = {}
            self._pd_launch_sequence = 0
        allocator = getattr(self.data_storage, "next_case_id", None)
        if callable(allocator):
            case_id = allocator()
            if isinstance(case_id, str):
                return case_id
        self._case_sequence += 1
        return f"case_{self._case_sequence:06d}"

    def _record_metrics_sample(self, sample) -> None:
        saver = getattr(self.data_storage, "save_metrics_sample", None)
        if not callable(saver):
            return
        saver(
            sample,
            case_id=self.current_case_id,
            optimization_phase=self.backup_phase or "default",
            optimization_iteration=self.backup_iter,
            benchmark_phase=self.current_phase.value,
            benchmark_pass=self.benchmark_pass,
        )

    def _reset_early_exit_window(self):
        self._metrics_unavailable_warned = False
        if self.early_exit_controller is not None:
            self.early_exit_controller.reset()

    def _stop_early_exit_benchmark(self, decision):
        """Stop the benchmark and confirm request drain without stopping the service."""
        self.performance_index = decision.performance
        self.performance_index.usable_as_best = False
        self.performance_index.cancelled_by_early_exit = False
        self.performance_index.fine_tune_disposition = "early_exit"
        self.del_log = False
        try:
            notifier = getattr(self.simulator, "notify_benchmark_early_exit", None)
            if callable(notifier):
                try:
                    self.performance_index.cancelled_by_early_exit = notifier() is True
                except Exception as error:
                    logger.warning("Cannot attribute Proxy cancellations to early exit: {}", type(error).__name__)
            self.benchmark.stop(False)
            process = getattr(self.benchmark, "process", None)
            if process is not None and process.poll() is None:
                raise RuntimeError("Benchmark process is still running after stop")
            self.performance_index.benchmark_stop_status = "exited"
            deadline = time.monotonic() + get_settings().benchmark_early_exit.request_drain_timeout_seconds
            zeros = 0
            while time.monotonic() < deadline:
                try:
                    snapshot = self.early_exit_controller.metrics_client.snapshot()
                    empty = snapshot.running_requests == 0 and snapshot.waiting_requests == 0
                except (MetricsUnavailableError, ValueError, TypeError):
                    empty = False
                zeros = zeros + 1 if empty else 0
                if zeros >= 2:
                    self.performance_index.request_drain_status = "drained"
                    self._reset_early_exit_window()
                    return
                time.sleep(1)
            raise TimeoutError("Service requests did not drain after benchmark early exit")
        except Exception as error:
            self._error_info = error
            self._service_drain_failed = True
            self.performance_index.request_drain_status = "unconfirmed"
            self.performance_index.fine_tune_disposition = "failed"

    def _assert_service_reusable(self):
        if self._service_drain_failed:
            raise RuntimeError("Previous benchmark cleanup was not confirmed; do not reuse this service")

    def _apply_early_exit_decision(self, decision):
        if self.early_exit_info is not None:
            return
        performance_index = decision.performance
        decision_elapsed = self.timing.elapsed()
        performance_index.would_early_exit = decision.would_early_exit
        performance_index.early_exit = decision.early_exit
        performance_index.early_exit_reason = decision.reason
        performance_index.early_exit_decision_elapsed_seconds = decision_elapsed
        performance_index.result_source = performance_index.result_source or "early_exit_metrics"
        performance_index.usable_as_best = False
        performance_index.reference_generate_speed = decision.reference_generate_speed
        performance_index.observed_generate_speed = decision.observed_generate_speed
        performance_index.reference_score = decision.reference_score
        performance_index.observed_score = decision.observed_score
        performance_index.slo_violations = dict(decision.slo_violations)
        self._attach_warmup_summary(performance_index, finalize=False)
        self.early_exit_info = decision
        self.performance_index = performance_index
        logger.info(
            "Benchmark early exit condition first met at {:.2f}s; action={}",
            decision_elapsed or 0.0,
            "terminate" if decision.early_exit else "report",
        )

    def _check_early_exit(self):
        if self.early_exit_controller is None:
            return
        try:
            if self.early_exit_disabled or not self._early_exit_decisions_allowed:
                observer = getattr(self.early_exit_controller, "observe", None)
                if callable(observer):
                    observer(self.current_phase)
                decision = None
            else:
                decision = self.early_exit_controller.check(self.current_phase)
        except MetricsUnavailableError as error:
            self._early_exit_metadata["fail_open_reason"] = "metrics_unavailable"
            if not self._metrics_unavailable_warned:
                logger.warning(
                    "Benchmark early exit is temporarily disabled because metrics are unavailable: {}",
                    error,
                )
                self._metrics_unavailable_warned = True
            else:
                logger.debug(
                    "Skip benchmark early exit check because metrics are unavailable: {}",
                    error,
                )
            return
        self._metrics_unavailable_warned = False
        if decision is None:
            return
        self._apply_early_exit_decision(decision)
        if decision.early_exit:
            raise EarlyExitTriggered(decision)

    def _attach_warmup_summary(
        self,
        performance_index: PerformanceIndex,
        *,
        finalize: bool = True,
    ) -> PerformanceIndex:
        performance_index.case_id = self.current_case_id
        for name, value in self._early_exit_metadata.items():
            setattr(performance_index, name, value)
        if self.early_exit_controller is None or self.current_phase != EarlyExitPhase.EVALUATION:
            return performance_index
        if finalize:
            finalizer = getattr(self.early_exit_controller, "finalize_warmup_on_case_end", None)
            if callable(finalizer):
                finalizer()
        result = getattr(self.early_exit_controller, "warmup_result", None)
        if result is None:
            return performance_index
        performance_index.warmup_end_elapsed_seconds = result.elapsed_seconds
        performance_index.warmup_end_reason = result.reason
        performance_index.warmup_sample_count = result.sample_count
        performance_index.warmup_effective_target = result.effective_target
        performance_index.warmup_load_threshold = result.load_threshold
        performance_index.warmup_running_requests = result.running_requests
        performance_index.warmup_waiting_requests = result.waiting_requests
        performance_index.warmup_load_ratio = result.load_ratio
        performance_index.warmup_forced = result.forced
        return performance_index

    def _attach_metrics_window_reference(self, performance_index: PerformanceIndex) -> PerformanceIndex:
        self._attach_warmup_summary(performance_index)
        if self.early_exit_controller is None:
            return performance_index
        reference_provider = getattr(self.early_exit_controller, "representative_window", None)
        if not callable(reference_provider):
            return performance_index
        reference_window, sample_count = reference_provider()
        if reference_window is None:
            return performance_index
        performance_index.metrics_window_generate_speed = reference_window.generate_speed
        performance_index.metrics_window_time_to_first_token = reference_window.time_to_first_token
        performance_index.metrics_window_time_per_output_token = reference_window.time_per_output_token
        performance_index.metrics_window_success_rate = reference_window.success_rate
        performance_index.metrics_window_sample_count = sample_count
        return performance_index

    def _merge_report_only_early_exit(self, performance_index: PerformanceIndex) -> PerformanceIndex:
        if self.early_exit_info is None or self.early_exit_info.early_exit:
            return performance_index
        performance_index.would_early_exit = self.early_exit_info.would_early_exit
        performance_index.early_exit_reason = self.early_exit_info.reason
        performance_index.early_exit_decision_elapsed_seconds = (
            self.early_exit_info.performance.early_exit_decision_elapsed_seconds
        )
        performance_index.reference_generate_speed = self.early_exit_info.reference_generate_speed
        performance_index.observed_generate_speed = self.early_exit_info.observed_generate_speed
        performance_index.reference_score = self.early_exit_info.reference_score
        performance_index.observed_score = self.early_exit_info.observed_score
        performance_index.slo_violations = dict(self.early_exit_info.slo_violations)
        return performance_index

    @staticmethod
    def _finalize_report_only_time_saving(performance_index: PerformanceIndex, duration: Optional[float]) -> None:
        if not performance_index.would_early_exit or performance_index.early_exit:
            return
        decision_elapsed = performance_index.early_exit_decision_elapsed_seconds
        if duration is None or duration <= 0 or decision_elapsed is None:
            return
        estimated_saved = max(0.0, duration - decision_elapsed)
        performance_index.estimated_time_saved_seconds = estimated_saved
        performance_index.estimated_time_saved_ratio = estimated_saved / duration

    def _log_evaluation_paths(self):
        """Log service and benchmark log paths for debugging."""
        service_log = getattr(self.simulator, "run_log", None)
        bench_log = getattr(self.benchmark, "run_log", None)
        logger.info(
            "Evaluation paths:\n  service_log: {}\n  benchmark_log: {}",
            service_log if service_log not in (None, "", "-") else "N/A",
            bench_log if bench_log not in (None, "", "-") else "N/A",
        )

    def set_backup_phase(self, phase: Optional[str], iter_num: int):
        """Set the current backup phase and iteration index, used to create pso_N / refine_N / default_N top-level dirs under back_up.

        phase: "pso" / "refine" / "default"; None means no phase prefix (falls back to the old plain-number dirs).
        iter_num: iteration index of the current phase (starting from 1).
        """
        self.backup_phase = phase
        self.backup_iter = iter_num

    def _get_phase_bak_path(self) -> Optional[Path]:
        """Create/return the top-level phase dir under bak_path based on the current phase, e.g. back_up/pso_001.

        Returns bak_path itself when no phase is set, preserving the original behavior.
        """
        if not self.backup_phase:
            return self.bak_path
        phase_dir = self.bak_path.joinpath(f"{self.backup_phase}_{self.backup_iter:03d}")
        if not phase_dir.exists():
            phase_dir.mkdir(parents=True, exist_ok=True, mode=0o750)
        return phase_dir

    def set_back_up_path(self):
        if self.bak_path:
            if get_folder_size(self.bak_path) > FOLDER_LIMIT_SIZE:
                self.simulator.bak_path = None
                self.benchmark.bak_path = None
            else:
                self.current_back_path = get_train_sub_path(self._get_phase_bak_path())
                self.simulator.bak_path = self.current_back_path
                self.benchmark.bak_path = self.current_back_path

    def _check_workflow_time(self):
        root = getattr(self, "pd_workflow_root", None)
        if root is None and self.engine == "vllm_pd" and self.pd_agent_context is not None:
            root = self.pd_archive_root.parent
        if root is not None:
            from .agentic.pd_state import (
                workflow_seconds_remaining,
                WorkflowBudgetExceeded,
            )

            key = (str(root), self.pd_trial_purpose)
            cached = self._pd_budget_deadline
            if cached is not None and cached[0] == key:
                seconds = cached[1] - time.monotonic()
            else:
                seconds, safe = workflow_seconds_remaining(root, self.pd_trial_purpose, cacheable=True)
                if seconds is not None and safe:
                    self._pd_budget_deadline = (key, time.monotonic() + seconds)
            if seconds is not None and seconds <= 0:
                raise WorkflowBudgetExceeded("PD workflow time budget exhausted")

    def wait_simulate(self):
        """Poll until service is healthy, or raise with a descriptive timeout/error message.

        On success logs INFO ``Successfully started the service process (pid=N)`` when pid is known.
        Startup timeout raises ``TimeoutError`` with the startup polling duration and simulator failure detail.
        """
        start_time = time.time()
        for _ in range(self.wait_time):
            time.sleep(1)
            self._check_workflow_time()
            elapsed = time.time() - start_time
            context = self._create_check_context(elapsed)
            result = self.service_checks.run(ServiceHookPoint.STARTUP_POLLING, context)
            if result.is_healthy:
                started = False
                if isinstance(self.simulator, SupportsCheckSuccess) and self.simulator.check_success():
                    started = True
                elif isinstance(self.simulator, SupportsHealth):
                    res = self.simulator.health()
                    if res.stage == Stage.running:
                        started = True
                    elif res.stage == Stage.start:
                        if int(elapsed) % 60 == 0:
                            logger.warning(
                                f"Check the service status at {elapsed} seconds. status: {res.stage}. info: {res.info}"
                            )
                        continue
                    elif res.stage in (Stage.stop, Stage.error):
                        logger.debug(
                            "Simulator subprocess exited during startup stage={}",
                            res.stage,
                        )
                        raise ProcessError(capture_process_failure(self.simulator, ProcessRole.SERVICE))
                    else:
                        logger.warning(f" Unknown Status. status: {res.stage}. info: {res.info}")
                else:
                    raise RuntimeError(
                        f"No actionable method found. the expected is check_success or health. "
                        f"simulator: {type(self.simulator)}"
                    )
                if started:
                    process = getattr(self.simulator, "process", None)
                    pid = getattr(process, "pid", None) if process is not None else None
                    if not isinstance(pid, int):
                        pid = None
                    # INFO (not SUCCESS): service healthy; no Popen / full command.
                    logger.info("{}", format_subprocess_ready(role="service", pid=pid))
                    return
            else:
                self._handle_error(result.error_context, ProcessRole.SERVICE)
        # Timeout must carry evidence: a bare number (e.g. "1800") gives the
        # failure classifier and the agent nothing to act on — the real root
        # cause (e.g. Mamba cache blocks exceeded) stayed invisible until
        # someone read the service log manually.
        raise EvaluationTimeout(
            f"service not ready within {self.wait_time}s of startup polling — "
            f"last known state below; full log at the path listed",
            (ProcessRole.SERVICE, self.simulator),
        )

    def run_simulate(self, params: np.ndarray, params_field: tuple[OptimizerConfigField]):
        self._pd_budget_deadline = None
        self.simulate_launch_plan = {}
        if self.engine == "vllm":
            from ..serve_plan import validate_service_positions

            simulator = getattr(self, "simulator", None)
            config = getattr(simulator, "config", None)
            command = getattr(config, "command", None)
            validate_service_positions(self.simulate_run_info or (), others=getattr(command, "others", None))
        if isinstance(self.benchmark, SupportsPrepare):
            self.benchmark.prepare()
        logger.debug("starting simulator subprocess")
        if self.engine == MULTIHOST_INFER_ENGINE:
            self.simulate_launch_plan = run_multihost_trial(self.simulator, tuple(self.simulate_run_info))
        elif self.engine == "vllm_pd" and getattr(self, "pd_agent_context", None) is not None:
            from .pd_adapter import run_pd_trial
            from .agentic.pd_execution import trial_identity

            self._pd_launch_sequence = getattr(self, "_pd_launch_sequence", 0) + 1
            identity = trial_identity(
                self.pd_agent_context,
                self.pd_trial_purpose,
                self.current_case_id,
                getattr(self, "pd_candidate_identity", None),
                launch_attempt=self._pd_launch_sequence,
            )

            self.simulate_launch_plan = {}
            try:
                self.simulate_launch_plan = run_pd_trial(
                    self.simulator,
                    tuple(self.simulate_run_info),
                    self.pd_archive_root / identity["archive_id"],
                    self.pd_agent_context,
                    purpose=getattr(self, "pd_trial_purpose", "search"),
                    identity=identity,
                )
            finally:
                self.simulate_launch_plan = getattr(self.simulator, "_optix_pd_launch_plan", {})
        else:
            self.simulator.run(tuple(self.simulate_run_info))
        logger.debug("waiting for simulator startup")
        self.wait_simulate()
        logger.debug("simulator startup complete")

    def backup(self):
        self.simulator.backup()
        self.benchmark.backup()

    def _benchmark_finished(self) -> bool:
        if isinstance(self.benchmark, SupportsCheckSuccess):
            return self.benchmark.check_success()
        if isinstance(self.benchmark, SupportsHealth):
            res = self.benchmark.health()
            if res.stage == Stage.error:
                raise ProcessError(
                    capture_process_failure(self.benchmark, ProcessRole.BENCHMARK),
                    note=getattr(res, "info", None),
                )
            return res.stage != Stage.running
        raise RuntimeError(
            f"No actionable method found. the expected is check_success or health. benchmark: {type(self.benchmark)}"
        )

    def _warn_if_slow(self) -> None:
        """Warn at most once per evaluation, and only against a comparable baseline.

        The polling loops call this every second, so an unthrottled warning repeats for
        the whole ``particles_time_out`` window.  Benchmark-only evaluations reuse an
        already started service, so the first full-evaluation duration is not a
        meaningful reference for them; they compare against their own mode's samples.
        """
        duration = self.timing.check_runtime()
        if duration is None:
            return
        logger.warning(
            "Evaluation runtime exceeds {}x the baseline: case_id={} duration={:.2f}s baseline={:.2f}s",
            RUNTIME_BASELINE_WARN_RATIO,
            self.current_case_id,
            duration,
            self.timing.baseline,
        )

    def _monitor_benchmark_only(self) -> None:
        timeout = get_settings().particles_time_out
        start_time = time.time()
        for _ in range(timeout):
            self._check_workflow_time()
            elapsed = time.time() - start_time
            context = self._create_check_context(elapsed)
            benchmark_result = self.benchmark_checks.run(BenchmarkHookPoint.RUNTIME_MONITOR, context)
            if not benchmark_result.is_healthy:
                self._handle_error(benchmark_result.error_context, ProcessRole.BENCHMARK)
            self._check_early_exit()
            if self._benchmark_finished():
                return
            self._warn_if_slow()
            time.sleep(1)

        raise EvaluationTimeout(
            f"benchmark did not finish within {timeout}s",
            (ProcessRole.BENCHMARK, self.benchmark),
        )

    def monitoring_status(self, monitor_service: bool = True):
        """Monitor the benchmark and optionally the service until completion.

        Service monitoring reports runtime timeouts with service/benchmark log paths.
        """
        if not monitor_service:
            self._monitor_benchmark_only()
            return

        timeout = get_settings().particles_time_out
        start_time = time.time()
        for _ in range(timeout):
            self._check_workflow_time()
            elapsed = time.time() - start_time
            context = self._create_check_context(elapsed)
            service_result = self.service_checks.run(ServiceHookPoint.RUNTIME_MONITOR, context)
            if not service_result.is_healthy:
                self._handle_error(service_result.error_context, ProcessRole.SERVICE)
            benchmark_result = self.benchmark_checks.run(BenchmarkHookPoint.RUNTIME_MONITOR, context)
            if not benchmark_result.is_healthy:
                self._handle_error(benchmark_result.error_context, ProcessRole.BENCHMARK)
            self._check_early_exit()
            if isinstance(self.simulator, SupportsCheckSuccess):
                if is_mindie() or is_vllm():
                    if self.simulator.process.poll() is not None:
                        logger.debug(
                            "Simulator subprocess exited during runtime monitor return_code={}",
                            self.simulator.process.returncode,
                        )
                        raise ProcessError(capture_process_failure(self.simulator, ProcessRole.SERVICE))
                if self._benchmark_finished():
                    return
            if isinstance(self.simulator, SupportsHealth):
                if not isinstance(self.simulator, Simulator):
                    res = self.simulator.health()
                    if res.stage != Stage.running:
                        logger.debug(
                            "Simulator health non-running during runtime monitor stage={}",
                            res.stage,
                        )
                        raise ProcessError(capture_process_failure(self.simulator, ProcessRole.SERVICE))
                if self._benchmark_finished():
                    return
            self._warn_if_slow()
            time.sleep(1)

        raise EvaluationTimeout(
            f"Benchmark/service runtime timed out after {timeout}s",
            (ProcessRole.SERVICE, self.simulator),
            (ProcessRole.BENCHMARK, self.benchmark),
        )

    def run_target_server(self, params: np.ndarray, params_field: tuple[OptimizerConfigField]):
        """Start service and benchmark, then monitor both until done.

        Steps: start simulation, start benchmark, poll status.
        Retryable errors are retried; after exhaustion, raise ValueError including
        the last error and its process evidence. Fatal errors raise immediately.
        """
        last_error: Exception | None = None
        for attempt in range(self.retry_number):
            try:
                self._prepare_observation_for_trial()
                self.run_simulate(params, params_field)
                # Deployment can resolve topology/endpoints and create the PD
                # Proxy control token. Refresh before collecting benchmark data.
                self._configure_early_exit_controller()
                time.sleep(1)
                self._check_workflow_time()
                logger.debug("starting benchmark subprocess")
                self._reset_early_exit_window()
                self._run_benchmark_pass()
                return
            except EarlyExitTriggered as e:
                logger.warning(f"Early exit in run_target_server: {e}")
                raise
            except FatalError as e:
                logger.debug(
                    "Fatal error in run_target_server (attempt {}/{}): {}, simulator log: {}, tail: {}",
                    attempt + 1,
                    self.retry_number,
                    e,
                    self.simulator.run_log,
                    self.simulator.get_last_log(),
                )
                self.stop_target_server(False)
                raise
            except RetryableError as e:
                last_error = e
                logger.debug(
                    "Retryable error in run_target_server (attempt {}/{}): {}, simulator log: {}, tail: {}",
                    attempt + 1,
                    self.retry_number,
                    e,
                    self.simulator.run_log,
                    self.simulator.get_last_log(),
                )
                self.stop_target_server(False)
                continue
        last_summary = f"{type(last_error).__name__}: {last_error}" if last_error else "unknown"
        raise with_failure(
            ValueError(f"run_target_server failed after {self.retry_number} attempts; last_error={last_summary}"),
            getattr(last_error, "failure", None),
        ) from last_error

    def stop_target_server(self, del_log: bool = False):
        cleanup_error = None
        try:
            self.simulator.stop(del_log)
            self._service_drain_failed = False
        except Exception as error:
            cleanup_error = error
        try:
            self.benchmark.stop(del_log)
        except Exception as error:
            if cleanup_error is None:
                cleanup_error = error
            else:
                logger.error("Benchmark cleanup also failed: {}", error)
        if cleanup_error is not None:
            raise cleanup_error
        if self.engine == "vllm_pd" and getattr(self, "pd_agent_context", None) is not None:
            import json
            from .pd_adapter import verify_saved_shutdown

            plan = getattr(self.simulator, "_optix_pd_launch_plan", {})
            if plan.get("nodes"):
                verify_saved_shutdown(plan)
                archive = self.simulator._optix_pd_archive
                (archive / "deployment.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
                (self.pd_archive_root / "latest.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    def _persist_trial_log(self, candidate_id: str, run_dir):
        """Copy per-trial service/benchmark logs before del_log cleanup (issue 2.8)."""
        try:
            import shutil

            log_paths = []
            for holder in (self.simulator, self.benchmark):
                run_log = getattr(holder, "run_log", None)
                if run_log and Path(run_log).exists():
                    log_paths.append(Path(run_log))
            if not log_paths:
                return
            target_dir = Path(run_dir) / "trial_logs"
            target_dir.mkdir(parents=True, exist_ok=True)
            for i, src in enumerate(log_paths):
                suffix = "" if i == 0 else f".{i}"
                shutil.copy2(src, target_dir / f"{candidate_id}{suffix}.log")
        except OSError as exc:
            logger.debug("trial log persist failed for {}: {}", candidate_id, exc)

    def save_result(
        self,
        stop_simulator: bool = True,
        stop_service: Optional[bool] = None,
        **kwargs,
    ):
        """Save the result of this run and clean up processes.

        ``stop_service`` is the fine-tuning lifecycle switch introduced by the
        standalone fine-tune flow.  When it is explicitly false, neither the
        simulator nor benchmark is stopped.  ``stop_simulator`` retains the
        existing master behavior for legacy callers.

        stop_simulator: when True, stop both simulator and benchmark (default behavior).
        When False, stop only the benchmark and keep the simulator running
        """
        candidate_id = kwargs.pop("candidate_id", None)
        run_dir = kwargs.pop("run_dir", None)
        if candidate_id and run_dir:
            self._persist_trial_log(candidate_id, run_dir)
        duration = None
        if self.timing.started_at is not None:
            duration = self._observe_timing()
        self._finalize_report_only_time_saving(self.performance_index, duration)
        if self.engine == "vllm_pd" and getattr(self, "pd_agent_context", None) is not None:
            import json
            from .agentic.pd_state import search_summary
            from math import isfinite

            plan = getattr(self.simulator, "_optix_pd_launch_plan", {})
            if plan:
                from .agentic.pd_execution import validate_result_identity

                validate_result_identity(plan, self.current_case_id, candidate_id, self.simulator._optix_pd_archive)
                plan.update(
                    finished_at=time.time(),
                    outcome="failed"
                    if self.error_info
                    or (plan.get("purpose") == "search" and not isfinite(float(kwargs.get("fitness", float("inf")))))
                    else "measured",
                    error=str(self.error_info) if self.error_info else None,
                    fitness=kwargs.get("fitness"),
                    candidate_id=candidate_id if candidate_id is not None else plan.get("candidate_id"),
                    duration=duration,
                )
                archive = self.simulator._optix_pd_archive
                (archive / "deployment.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
                (self.pd_archive_root.parent / "pd_search_summary.json").write_text(
                    json.dumps(search_summary(self.pd_archive_root.parent), indent=2),
                    encoding="utf-8",
                )
        real_evaluation = True
        if REAL_EVALUATION in kwargs:
            real_evaluation = kwargs.pop(REAL_EVALUATION)
        self.data_storage.save(
            self.performance_index,
            tuple(self.simulate_run_info),
            error=self.error_info,
            backup=self.current_back_path,
            duration=duration,
            real_evaluation=real_evaluation,
            **kwargs,
        )
        if self.bak_path:
            self.backup()
        del_log = self.del_log if self.del_log is not None else False
        if stop_service is not None:
            if stop_service:
                self.stop_target_server(del_log)
            return
        if stop_simulator:
            self.stop_target_server(del_log)
        else:
            # Stop only the benchmark, keep the simulator running
            self.benchmark.stop(del_log=del_log)

    def update_data_field(self, params_field: tuple[OptimizerConfigField]):
        if isinstance(self.simulator, SupportsDataField):
            self.simulator.data_field = params_field
            # Only run-type fields are rendered as vLLM serve flags.
            run_fields = tuple(f for f in params_field if getattr(f, "config_position", "") == "run")
            set_resolved_field = getattr(self.simulator, "set_resolved_field", None)
            if callable(set_resolved_field):
                set_resolved_field(run_fields)
            else:
                self.simulator._resolved_field = run_fields
            set_env_fields = getattr(self.simulator, "set_env_fields", None)
            if callable(set_env_fields):
                set_env_fields(f for f in params_field if getattr(f, "config_position", "") == "env")
            self.simulator.update_command()
        if isinstance(self.benchmark, SupportsDataField):
            self.benchmark.data_field = params_field
            self.benchmark.update_command()

    def _apply_request_rate_second_run(
        self,
        params_field: tuple[OptimizerConfigField],
        *,
        monitor_service: bool = True,
    ) -> None:
        self.benchmark.stop()
        need_second_run = False
        for _field in self.simulate_run_info:
            if _field.name in REQUESTRATES:
                if not isclose(_field.min, _field.max):
                    _field.value = _field.find_available_value(self.performance_index.throughput * 1.05)
                    need_second_run = True
        if not need_second_run:
            logger.info("REQUESTRATE is fixed (min == max), skipping second run.")
            return
        logger.info(
            "second run param info {}",
            {v.name: v.value for v in self.simulate_run_info},
        )
        self.benchmark_pass += 1
        self.current_phase = EarlyExitPhase.EVALUATION
        self._reset_early_exit_window()
        if isinstance(self.benchmark, SupportsDataField):
            self.benchmark.data_field = params_field
        self.benchmark.update_command()
        if isinstance(self.benchmark, SupportsPrepare):
            self.benchmark.prepare()
        self._run_benchmark_pass(monitor_service=monitor_service, sleep_before_monitor=0.0)
        time.sleep(1)
        performance_index = self._attach_metrics_window_reference(self.benchmark.get_performance_index())
        self.performance_index = self._merge_report_only_early_exit(performance_index)

    def _apply_repeated_benchmark_runs(
        self,
        *,
        monitor_service: bool = True,
    ) -> None:
        """Run the remaining identical benchmark passes against the live service.

        The first pass has already completed when this method is called.  All
        intermediate passes are warm-up passes; only the final pass is parsed
        and exposed as the evaluation result.
        """
        for pass_number in range(2, self.benchmark_run_count + 1):
            self._check_workflow_time()
            self.benchmark.stop()
            self.benchmark_pass = pass_number
            is_final_pass = pass_number == self.benchmark_run_count
            self.current_phase = EarlyExitPhase.EVALUATION if is_final_pass else EarlyExitPhase.CALIBRATION
            self._reset_early_exit_window()
            if isinstance(self.benchmark, SupportsDataField):
                self.benchmark.data_field = tuple(self.simulate_run_info)
            self.benchmark.update_command()
            if isinstance(self.benchmark, SupportsPrepare):
                self.benchmark.prepare()
            logger.info(
                "benchmark pass {}/{} role={}",
                pass_number,
                self.benchmark_run_count,
                "measured" if is_final_pass else "warmup",
            )
            self._run_benchmark_pass(monitor_service=monitor_service, sleep_before_monitor=0.0)
            time.sleep(1)
            if is_final_pass:
                performance_index = self._attach_metrics_window_reference(self.benchmark.get_performance_index())
                self.performance_index = self._merge_report_only_early_exit(performance_index)

    def _run_evaluation(
        self,
        params: np.ndarray,
        params_field: tuple[OptimizerConfigField],
        decode_context: Optional[DecodeContext],
        *,
        with_request_rate: bool = False,
    ) -> PerformanceIndex:
        with logger.contextualize(stage=LogStage.EVALUATE.value):
            self.timing.begin(EvaluationKind.FULL)
            logger.debug(
                "evaluation start param_count={} values={}",
                len(params),
                params.tolist(),
            )
            self.set_back_up_path()
            self.simulate_run_info = map_param_with_value(params, params_field, decode_context)
            self.current_case_id = self._new_case_id()
            self.benchmark_pass = 1
            logger.opt(lazy=True).trace(
                "run param info {}",
                lambda: {v.name: v.value for v in self.simulate_run_info},
            )
            self._error_info = None
            self.last_outcome = None
            self.del_log = True
            self.performance_index = PerformanceIndex(case_id=self.current_case_id)
            self.early_exit_info = None
            self._configure_early_exit_controller()
            try:
                self.update_data_field(self.simulate_run_info)
                fixed_request_rate = with_request_rate and self._has_fixed_request_rate(tuple(self.simulate_run_info))
                if with_request_rate and not fixed_request_rate:
                    self.current_phase = EarlyExitPhase.CALIBRATION
                elif not with_request_rate and self.benchmark_run_count > 1:
                    self.current_phase = EarlyExitPhase.CALIBRATION
                    logger.info(
                        "benchmark pass 1/{} role=warmup",
                        self.benchmark_run_count,
                    )
                else:
                    self.current_phase = EarlyExitPhase.EVALUATION
                self.run_target_server(params, params_field)
                self._log_evaluation_paths()
                time.sleep(1)
                if with_request_rate:
                    performance_index = self._attach_metrics_window_reference(self.benchmark.get_performance_index())
                    self.performance_index = self._merge_report_only_early_exit(performance_index)
                    self._apply_request_rate_second_run(params_field)
                elif self.benchmark_run_count > 1:
                    self._apply_repeated_benchmark_runs()
                else:
                    performance_index = self._attach_metrics_window_reference(self.benchmark.get_performance_index())
                    self.performance_index = self._merge_report_only_early_exit(performance_index)
            except EarlyExitTriggered as e:
                self._error_info = None
                self.del_log = False
                self.performance_index = e.decision.performance
                self.stop_target_server(False)
            except OptimizerError as error:
                # The trial lifecycle owner cleans up: an optimizer error escaping mid-trial would leave
                # the simulator (and its ASCEND HBM) behind, polluting later trials. Cleanup failures
                # must not replace the original error (mirrors the FatalError/RetryableError handling).
                try:
                    self.stop_target_server(False)
                except Exception as cleanup_error:
                    logger.error(
                        "Cleanup after optimizer error failed; preserving {}: {}",
                        type(error).__name__,
                        cleanup_error,
                    )
                raise
            except Exception as e:
                self._error_info = e
                self.del_log = False
                # Still surface log paths for failed evaluations when processes were started.
                self._log_evaluation_paths()
            self._attach_warmup_summary(self.performance_index)
            status = RunStatus.FAILED if self._error_info else RunStatus.SUCCESS
            duration = self.timing.elapsed()
            error_type = type(self._error_info).__name__ if self._error_info else "-"
            logger.debug(
                "evaluation finished status={} duration={:.2f}s error_type={}",
                status.value,
                duration or 0.0,
                error_type,
            )
            self.last_outcome = RunOutcome(
                status=status,
                performance_index=self.performance_index,
                error_context=self._error_info,
            )
            return self.performance_index

    def run(
        self,
        params: np.ndarray,
        params_field: tuple[OptimizerConfigField],
        decode_context: Optional[DecodeContext] = None,
    ) -> PerformanceIndex:
        """
        1. Start mindie simulation
        2. Start benchmark test
        3. Get benchmark test results
        4. Stop mindie simulation
        5. Return benchmark test results
        params: 1D array whose values correspond to mindie related configurations.
        """
        return self._run_evaluation(params, params_field, decode_context, with_request_rate=False)

    def run_with_request_rate(
        self,
        params: np.ndarray,
        params_field: tuple[OptimizerConfigField],
        decode_context: Optional[DecodeContext] = None,
    ) -> PerformanceIndex:
        """
        Run the service: first run at max concurrency to get request rate,
        then run based on concurrency and request rate, using the last run as the evaluation result.
        params: 1D array whose values correspond to mindie related configurations.
        """
        return self._run_evaluation(params, params_field, decode_context, with_request_rate=True)

    def _set_sweep_concurrency(self, level: int) -> None:
        for field in self.simulate_run_info or ():
            if field.name in CONCURRENCYS:
                field.value = level

    def _saturate_sweep_request_rate(self) -> None:
        for field in self.simulate_run_info or ():
            if field.name not in REQUESTRATES:
                continue
            try:
                minimum, maximum = float(field.min), float(field.max)
            except (TypeError, ValueError):
                logger.debug("sweep request_rate skip {}: invalid range {!r}/{!r}", field.name, field.min, field.max)
                continue
            field.value = 0 if minimum <= 0 <= maximum else maximum

    def backfill_sweep_best(self, performance, concurrency: int) -> None:
        """Backfill scheduler state with the best sweep level so save_result
        persists performance/params consistent with the fitness reported by
        the strategy layer.
        """
        self.performance_index = performance
        self._set_sweep_concurrency(concurrency)

    def _service_crashed(self) -> bool:
        process = getattr(self.simulator, "process", None)
        if process is not None and process.poll() is not None:
            return True
        if isinstance(self.simulator, SupportsHealth) and not isinstance(self.simulator, Simulator):
            try:
                return self.simulator.health().stage != Stage.running
            except Exception:
                return True
        return False

    @staticmethod
    def _sweep_hit_slo_cliff(perf, tpot_slo, ttft_slo, margin) -> bool:
        """True when latency exceeds margin x SLO (higher levels only get worse)."""
        if perf is None:
            return False
        for slo, attr in ((tpot_slo, "time_per_output_token"), (ttft_slo, "time_to_first_token")):
            if not slo:
                continue
            val = getattr(perf, attr, None)
            try:
                if val is not None and float(val) > float(slo) * margin:
                    return True
            except (TypeError, ValueError):
                pass
        return False

    def _measured_concurrency(self):
        getter = getattr(self.benchmark, "get_measured_concurrency", None)
        if not callable(getter):
            return None
        try:
            return getter()
        except Exception as exc:
            logger.debug("measured concurrency unavailable: {}", exc)
            return None

    def _sweep_archive_base(self) -> Path:
        """Sweep archives are always written: trial back_up dir if --backup, else a fallback dir."""
        if self.current_back_path:
            return self.current_back_path
        if self._sweep_fallback_back_path is None:
            base = Path(get_settings().output) / "back_up"
            if self.backup_phase:
                base = base.joinpath(f"{self.backup_phase}_{self.backup_iter:03d}")
            self._sweep_fallback_back_path = get_train_sub_path(base)
        return self._sweep_fallback_back_path

    def _archive_sweep_level(self, candidate_id: Optional[str], level: int) -> None:
        config = getattr(self.benchmark, "config", None)
        output_path = getattr(config, "output_path", None)
        if output_path is None:
            output_path = getattr(getattr(config, "command", None), "result_dir", None)
        if not output_path or not Path(output_path).exists():
            return
        target_dir = self._sweep_archive_base() / "sweep" / (candidate_id or "unknown") / f"c{level}"
        target_dir.mkdir(parents=True, exist_ok=True, mode=0o750)
        backup(Path(output_path), target_dir)

    def run_concurrency_sweep(
        self,
        params: np.ndarray,
        params_field: tuple[OptimizerConfigField],
        levels: list,
        *,
        candidate_id: Optional[str] = None,
        monitor_service: bool = True,
        early_stop_tpot: float | None = None,
        early_stop_ttft: float | None = None,
        early_stop_margin: float = SWEEP_SLO_CLIFF_MARGIN,
    ) -> list[SweepLevelResult]:
        """Deploy once and benchmark at each concurrency level, returning one entry
        per level: ``{"concurrency", "performance", "measured_concurrency"}`` on
        success, ``{"concurrency", "error"}`` on level-local failure. A crashed
        service raises ConcurrencySweepError carrying the levels measured so far.
        Once a level's TPOT/TTFT exceeds ``early_stop_margin`` x SLO, higher
        levels are recorded as ``{"concurrency", "skipped": "slo_cliff"}``.
        """
        if not levels:
            logger.warning("concurrency sweep called with empty levels; returning empty result")
            return []
        with logger.contextualize(stage=LogStage.EVALUATE.value):
            self.timing.begin(EvaluationKind.FULL)
            self.set_back_up_path()
            self._sweep_fallback_back_path = None
            self.simulate_run_info = map_param_with_value(params, params_field)
            self._set_sweep_concurrency(levels[0])
            self._saturate_sweep_request_rate()
            self.current_case_id = self._new_case_id()
            self.benchmark_pass = 1
            logger.debug("sweep start levels={} values={}", levels, {v.name: v.value for v in self.simulate_run_info})
            self._error_info = None
            self.last_outcome = None
            self.del_log = True
            self.performance_index = PerformanceIndex(case_id=self.current_case_id)
            self.early_exit_info = None
            self._configure_early_exit_controller()
            if self.benchmark_run_count > 1:
                self.current_phase = EarlyExitPhase.CALIBRATION
                logger.info("benchmark pass 1/{} role=warmup", self.benchmark_run_count)
            else:
                self.current_phase = EarlyExitPhase.EVALUATION
            try:
                self.update_data_field(self.simulate_run_info)
                self.run_target_server(params, params_field)
            except OptimizerError:
                raise
            except Exception as e:
                self._error_info = e
                self.del_log = False
                self.last_outcome = RunOutcome(
                    status=RunStatus.FAILED, performance_index=self.performance_index, error_context=e
                )
                raise
            time.sleep(1)
            sweep_results = []
            for index, level in enumerate(levels):
                try:
                    if index > 0:
                        self._set_sweep_concurrency(level)
                        self.benchmark.stop()
                        self.benchmark_pass = 1
                        self.current_phase = (
                            EarlyExitPhase.CALIBRATION if self.benchmark_run_count > 1 else EarlyExitPhase.EVALUATION
                        )
                        self._reset_early_exit_window()
                        if isinstance(self.benchmark, SupportsDataField):
                            self.benchmark.data_field = tuple(self.simulate_run_info)
                        self.benchmark.update_command()
                        if isinstance(self.benchmark, SupportsPrepare):
                            self.benchmark.prepare()
                        logger.info("concurrency sweep level {}/{} concurrency={}", index + 1, len(levels), level)
                        self._run_benchmark_pass(monitor_service=monitor_service)
                        time.sleep(1)
                    if self.benchmark_run_count > 1:
                        self._apply_repeated_benchmark_runs(monitor_service=monitor_service)
                        performance_index = self.performance_index
                    else:
                        performance_index = self._attach_metrics_window_reference(
                            self.benchmark.get_performance_index()
                        )
                        performance_index = self._merge_report_only_early_exit(performance_index)
                    measured_concurrency = self._measured_concurrency()
                    self._archive_sweep_level(candidate_id, level)
                    sweep_results.append(
                        {
                            "concurrency": level,
                            "performance": performance_index,
                            "measured_concurrency": measured_concurrency,
                        }
                    )
                    self.performance_index = performance_index
                    if self._sweep_hit_slo_cliff(
                        performance_index, early_stop_tpot, early_stop_ttft, early_stop_margin
                    ):
                        remaining = levels[index + 1 :]
                        logger.info("SLO cliff at {} (>{}x SLO), skipping {}", level, early_stop_margin, remaining)
                        for skipped_level in remaining:
                            sweep_results.append({"concurrency": skipped_level, "skipped": "slo_cliff"})
                        break
                except OptimizerError:
                    raise
                except Exception as e:
                    if self._service_crashed():
                        self._error_info = e
                        self.del_log = False
                        self.last_outcome = RunOutcome(
                            status=RunStatus.FAILED, performance_index=self.performance_index, error_context=e
                        )
                        raise ConcurrencySweepError(str(e), sweep_results) from e
                    logger.warning("concurrency sweep level {} failed, continuing: {}", level, e)
                    sweep_results.append({"concurrency": level, "error": str(e)})
            if self.performance_index is not None:
                self._attach_warmup_summary(self.performance_index)
            levels_ok = sum(1 for r in sweep_results if r.get("performance") is not None)
            status = RunStatus.SUCCESS if levels_ok else RunStatus.FAILED
            duration = self.timing.elapsed() or 0.0
            logger.debug(
                "sweep done status={} duration={:.2f}s levels_ok={}/{}",
                status.value,
                duration,
                levels_ok,
                len(sweep_results),
            )
            self.last_outcome = RunOutcome(
                status=status, performance_index=self.performance_index, error_context=self._error_info
            )
            return sweep_results

    def run_benchmark_only(
        self,
        params: np.ndarray,
        params_field: tuple[OptimizerConfigField],
        decode_context: Optional[DecodeContext] = None,
        monitor_service: bool = True,
    ) -> PerformanceIndex:
        """
        Run benchmark with updated benchmark-side parameters against the existing service.

        This is used by fine-tuning flows whose service-side parameters stay unchanged.
        """
        with logger.contextualize(stage=LogStage.EVALUATE.value):
            self.timing.begin(EvaluationKind.BENCHMARK_ONLY)
            logger.debug(
                "benchmark-only evaluation start param_count={} values={}",
                len(params),
                params.tolist(),
            )
            self.simulate_run_info = map_param_with_value(params, params_field, decode_context)
            self.current_case_id = self._new_case_id()
            self.benchmark_pass = 1
            logger.opt(lazy=True).trace(
                "benchmark-only param info {}",
                lambda: {v.name: v.value for v in self.simulate_run_info},
            )
            self._error_info = None
            self.last_outcome = None
            self.del_log = True
            self.performance_index = PerformanceIndex(case_id=self.current_case_id)
            self.early_exit_info = None
            self._prepare_observation_for_trial(new_service=False)
            self._configure_early_exit_controller(fine_tune=True)
            try:
                self._assert_service_reusable()
                self.benchmark.stop()
                if isinstance(self.benchmark, SupportsDataField):
                    self.benchmark.data_field = tuple(self.simulate_run_info)
                    self.benchmark.update_command()
                if isinstance(self.benchmark, SupportsPrepare):
                    self.benchmark.prepare()
                if self.benchmark_run_count > 1:
                    self.current_phase = EarlyExitPhase.CALIBRATION
                    logger.info(
                        "benchmark pass 1/{} role=warmup",
                        self.benchmark_run_count,
                    )
                else:
                    self.current_phase = EarlyExitPhase.EVALUATION
                self._reset_early_exit_window()
                self._run_benchmark_pass(monitor_service=monitor_service)
                time.sleep(1)
                if self.benchmark_run_count > 1:
                    self._apply_repeated_benchmark_runs(monitor_service=monitor_service)
                else:
                    performance_index = self._attach_metrics_window_reference(self.benchmark.get_performance_index())
                    self.performance_index = self._merge_report_only_early_exit(performance_index)
            except EarlyExitTriggered as error:
                self._stop_early_exit_benchmark(error.decision)
            except OptimizerError:
                raise
            except Exception as e:
                self._error_info = e
                self.del_log = False
            self._attach_warmup_summary(self.performance_index)
            status = RunStatus.FAILED if self._error_info else RunStatus.SUCCESS
            duration = self._observe_timing()
            error_type = type(self._error_info).__name__ if self._error_info else "-"
            logger.debug(
                "benchmark-only evaluation finished status={} duration={:.2f}s error_type={}",
                status.value,
                duration or 0.0,
                error_type,
            )
            self.last_outcome = RunOutcome(
                status=status,
                performance_index=self.performance_index,
                error_context=self._error_info,
            )
            return self.performance_index

    def rerun_benchmark_only(
        self,
        params: np.ndarray,
        params_field: tuple[OptimizerConfigField],
        decode_context: Optional[DecodeContext] = None,
        *,
        with_request_rate: bool = False,
        monitor_service: bool = True,
    ) -> PerformanceIndex:
        """
        Reuse the currently running simulator and rerun only the benchmark.
        """
        with logger.contextualize(stage=LogStage.BENCH_RUN.value):
            self.timing.begin(
                EvaluationKind.BENCHMARK_ONLY_CALIBRATED if with_request_rate else EvaluationKind.BENCHMARK_ONLY
            )
            self.set_back_up_path()
            self.simulate_run_info = map_param_with_value(params, params_field, decode_context)
            self.current_case_id = self._new_case_id()
            self.benchmark_pass = 1
            logger.debug(
                "rerun benchmark start (reuse running simulator) param info {}",
                {v.name: v.value for v in self.simulate_run_info},
            )
            self._error_info = None
            self.last_outcome = None
            self.del_log = True
            self.performance_index = PerformanceIndex(case_id=self.current_case_id)
            self.early_exit_info = None
            self._prepare_observation_for_trial(new_service=False)
            self._configure_early_exit_controller()
            try:
                # Stop any lingering benchmark process, then re-run it against the live simulator.
                self._assert_service_reusable()
                self.benchmark.stop()
                # Update only the benchmark-side data field and command; the simulator is untouched.
                if isinstance(self.benchmark, SupportsDataField):
                    self.benchmark.data_field = self.simulate_run_info
                    self.benchmark.update_command()
                if isinstance(self.benchmark, SupportsPrepare):
                    self.benchmark.prepare()
                if not with_request_rate and self.benchmark_run_count > 1:
                    self.current_phase = EarlyExitPhase.CALIBRATION
                    logger.info(
                        "benchmark pass 1/{} role=warmup",
                        self.benchmark_run_count,
                    )
                else:
                    self.current_phase = EarlyExitPhase.EVALUATION
                self._reset_early_exit_window()
                self._log_evaluation_paths()
                self._run_benchmark_pass(monitor_service=monitor_service)
                time.sleep(1)
                if with_request_rate:
                    performance_index = self._attach_metrics_window_reference(self.benchmark.get_performance_index())
                    self.performance_index = self._merge_report_only_early_exit(performance_index)
                    self._apply_request_rate_second_run(params_field, monitor_service=monitor_service)
                elif self.benchmark_run_count > 1:
                    self._apply_repeated_benchmark_runs(monitor_service=monitor_service)
                else:
                    performance_index = self._attach_metrics_window_reference(self.benchmark.get_performance_index())
                    self.performance_index = self._merge_report_only_early_exit(performance_index)
            except EarlyExitTriggered as error:
                self._stop_early_exit_benchmark(error.decision)
            except OptimizerError:
                raise
            except Exception as e:
                logger.error(
                    format_failure_report(
                        format_evaluation_failure(
                            self,
                            e,
                            fallback_role=ProcessRole.BENCHMARK,
                        ),
                        stage="benchmark-only rerun",
                        params={field.name: field.value for field in self.simulate_run_info},
                        artifacts=(
                            ("simulator log", getattr(self.simulator, "run_log", None)),
                            ("benchmark log", getattr(self.benchmark, "run_log", None)),
                            ("bak path", self.current_back_path),
                        ),
                        reason=str(e) or type(e).__name__,
                    )
                )
                self._error_info = e
                self.del_log = False
                if not with_request_rate and self.benchmark_run_count > 1:
                    # A warm-up or measured-pass failure must not fall back to
                    # an earlier cache-warmup result.
                    self.performance_index = PerformanceIndex(case_id=self.current_case_id)
                else:
                    # The benchmark may have produced results before the server errored; try to fetch
                    # the performance index to avoid losing valid data.
                    try:
                        self.performance_index = self._attach_metrics_window_reference(
                            self.benchmark.get_performance_index()
                        )
                        logger.info("Successfully retrieved performance index despite server error.")
                    except Exception as perf_err:
                        logger.warning(
                            "Failed to get performance index after server error: {}",
                            perf_err,
                        )
            self._attach_warmup_summary(self.performance_index)
            status = RunStatus.FAILED if self._error_info else RunStatus.SUCCESS
            duration = self._observe_timing()
            error_type = type(self._error_info).__name__ if self._error_info else "-"
            logger.debug(
                "rerun benchmark finished status={} duration={:.2f}s error_type={}",
                status.value,
                duration or 0.0,
                error_type,
            )
            self.last_outcome = RunOutcome(
                status=status,
                performance_index=self.performance_index,
                error_context=self._error_info,
            )
            return self.performance_index
