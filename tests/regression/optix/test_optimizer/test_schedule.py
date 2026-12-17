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
import unittest
from math import inf
from unittest.mock import MagicMock, call, patch

import numpy as np

from optix.config.base_config import FOLDER_LIMIT_SIZE
from optix.config.config import (
    BenchmarkEarlyExitConfig,
    ErrorSeverity,
    ErrorType,
    OptimizerConfigField,
    PerformanceIndex,
)
from optix.config.constant import ProcessState, Stage
from optix.failure import EvaluationTimeout, ProcessFailure, ProcessRole
from optix.optimizer.health_check import (
    BenchmarkHookPoint,
    ErrorContext,
    FatalError,
    RetryableError,
    ServiceHookPoint,
)
from optix.optimizer.early_exit import (
    EarlyExitDecision,
    EarlyExitPhase,
    EarlyExitTriggered,
    MetricsUnavailableError,
    WarmupResult,
)
from optix.optimizer.evaluation_timing import RUNTIME_BASELINE_WARN_RATIO, EvaluationKind
from optix.optimizer.scheduler import Scheduler

# health()-path simulator mock. Omitting check_success avoids Python <3.12
# isinstance(..., SupportsCheckSuccess) becoming True via MagicMock.__getattr__.
_HEALTH_SIMULATOR_SPEC = (
    "health",
    "process",
    "run",
    "backup",
    "bak_path",
    "command",
    "run_log",
    "get_last_log",
)


def _make_health_simulator() -> MagicMock:
    # Assign health explicitly so Python 3.12+ static Protocol checks can see it.
    return MagicMock(spec=list(_HEALTH_SIMULATOR_SPEC))


def _begin_full_evaluation(scheduler: Scheduler, started_at: float) -> None:
    """Start a full evaluation at a fixed instant without consuming a patched clock."""
    scheduler.timing.kind = EvaluationKind.FULL
    scheduler.timing.started_at = started_at
    scheduler.timing.warned = False


def _seed_benchmark_baseline(scheduler: Scheduler, clock: list[float], duration: float) -> None:
    """Record one successful benchmark-only sample, then start a new evaluation."""
    started = clock[0]
    scheduler.timing.begin(EvaluationKind.BENCHMARK_ONLY)
    clock[0] = started + duration
    scheduler.timing.observe()
    clock[0] = started
    scheduler.timing.begin(EvaluationKind.BENCHMARK_ONLY)


class TestScheduler(unittest.TestCase):
    def setUp(self):
        self.simulator = MagicMock()
        self.simulator.base_url = "http://127.0.0.1:8000/health"
        self.benchmark = MagicMock()
        self.data_storage = MagicMock()
        self.bak_path = MagicMock()
        self.scheduler = Scheduler(self.simulator, self.benchmark, self.data_storage, self.bak_path)
        # Initialize simulate_run_info to avoid repeated setup in each test method
        self.scheduler.simulate_run_info = ()

    @patch("optix.optimizer.utils.get_folder_size")
    def test_set_back_up_path_folder_size_exceeds_limit(self, mock_get_folder_size):
        mock_get_folder_size.return_value = FOLDER_LIMIT_SIZE + 1
        self.scheduler.set_back_up_path()

    @patch("optix.optimizer.utils.get_folder_size")
    @patch("optix.common.get_train_sub_path")
    def test_set_back_up_path_folder_size_within_limit(self, mock_get_train_sub_path, mock_get_folder_size):
        mock_get_folder_size.return_value = FOLDER_LIMIT_SIZE - 1
        mock_get_train_sub_path.return_value = "sub_path"
        self.scheduler.set_back_up_path()

    def test_backup_phase_defaults_to_none(self):
        """Default state: no phase set, _get_phase_bak_path returns bak_path unchanged"""
        self.assertIsNone(self.scheduler.backup_phase)
        self.assertEqual(self.scheduler.backup_iter, 0)
        self.assertIs(self.scheduler._get_phase_bak_path(), self.bak_path)

    def test_set_backup_phase_updates_state(self):
        """set_backup_phase records phase and iteration for later path building"""
        self.scheduler.set_backup_phase("pso", 3)
        self.assertEqual(self.scheduler.backup_phase, "pso")
        self.assertEqual(self.scheduler.backup_iter, 3)

    def test_get_phase_bak_path_builds_phase_dir(self):
        """_get_phase_bak_path creates a <phase>_<iter> subdir under bak_path"""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            self.scheduler.bak_path = Path(tmp)
            self.scheduler.set_backup_phase("refine", 2)
            phase_dir = self.scheduler._get_phase_bak_path()
            self.assertEqual(phase_dir, Path(tmp) / "refine_002")
            self.assertTrue(phase_dir.is_dir())

    @patch("optix.optimizer.scheduler.get_train_sub_path")
    @patch("optix.optimizer.scheduler.get_folder_size")
    def test_set_back_up_path_uses_phase_dir(self, mock_get_folder_size, mock_get_train_sub_path):
        """set_back_up_path routes through the phase dir when a phase is active"""
        import tempfile
        from pathlib import Path

        mock_get_folder_size.return_value = FOLDER_LIMIT_SIZE - 1
        mock_get_train_sub_path.side_effect = lambda p: p
        with tempfile.TemporaryDirectory() as tmp:
            self.scheduler.bak_path = Path(tmp)
            self.scheduler.set_backup_phase("pso", 1)
            self.scheduler.set_back_up_path()
            mock_get_train_sub_path.assert_called_once_with(Path(tmp) / "pso_001")

    @patch("time.sleep", return_value=None)
    def test_wait_simulate_success(self, mock_sleep):
        simulator = _make_health_simulator()
        simulator.health = MagicMock(return_value=ProcessState(stage=Stage.running))
        self.scheduler.simulator = simulator
        self.scheduler.wait_simulate()

    @patch("time.sleep", return_value=None)
    def test_wait_simulate_timeout(self, mock_sleep):
        # Prefer health() path via _make_health_simulator (avoids MagicMock Protocol trap).
        simulator = _make_health_simulator()
        simulator.health = MagicMock(return_value=ProcessState(stage=Stage.error))
        simulator.process = MagicMock()
        simulator.process.returncode = 1
        simulator.command = ["vllm", "serve", "m"]
        simulator.run_log = "/tmp/sim.log"
        simulator.get_last_log = MagicMock(return_value="engine failed")
        self.scheduler.simulator = simulator
        with self.assertRaises(Exception) as ctx:
            self.scheduler.wait_simulate()
        self.assertIn("exit=1", str(ctx.exception))

    @patch("time.sleep", return_value=None)
    def test_wait_simulate_startup_timeout_message(self, mock_sleep):
        """Timeout after wait_time should raise a descriptive TimeoutError string."""
        simulator = _make_health_simulator()
        simulator.health = MagicMock(return_value=ProcessState(stage=Stage.start))
        simulator.run_log = "/tmp/startup.log"
        self.scheduler.simulator = simulator
        self.scheduler.wait_time = 2
        with self.assertRaises(TimeoutError) as ctx:
            self.scheduler.wait_simulate()
        text = str(ctx.exception)
        self.assertIn("service not ready within 2s of startup polling", text)
        self.assertIn("/tmp/startup.log", text)

    @patch("time.sleep", return_value=None)
    def test_run_target_server_benchmark_error(self, _):
        self.benchmark.run.side_effect = Exception("Benchmark error")
        with self.assertRaises(Exception):
            self.scheduler.run_target_server(np.array([1, 2, 3]), ("field1", "field2"))

    @patch("time.sleep", return_value=None)
    def test_run_target_server_monitoring_error(self, _):
        self.scheduler.monitoring_status = MagicMock(side_effect=Exception("Monitoring error"))
        with self.assertRaises(Exception):
            self.scheduler.run_target_server(np.array([1, 2, 3]), ("field1", "field2"))

    def test_health_check_initialization(self):
        """Test health check hook initialization"""
        self.assertIsNotNone(self.scheduler.service_checks)
        self.assertIsNotNone(self.scheduler.benchmark_checks)
        self.assertIsInstance(self.scheduler.service_checks._hooks, dict)
        self.assertIsInstance(self.scheduler.benchmark_checks._hooks, dict)

    def test_register_default_checks(self):
        """Test default health check registration"""
        self.assertIn(ServiceHookPoint.STARTUP_POLLING, self.scheduler.service_checks._hooks)
        self.assertIn(ServiceHookPoint.RUNTIME_MONITOR, self.scheduler.service_checks._hooks)
        self.assertIn(BenchmarkHookPoint.RUNTIME_MONITOR, self.scheduler.benchmark_checks._hooks)

    def test_create_check_context(self):
        """Test health check context creation"""
        elapsed = 10.0
        context = self.scheduler._create_check_context(elapsed)
        self.assertEqual(context.simulator, self.simulator)
        self.assertEqual(context.benchmark, self.benchmark)
        self.assertEqual(context.scheduler, self.scheduler)
        self.assertEqual(context.elapsed_time, elapsed)
        self.assertFalse(context.startup)

    def test_handle_fatal_error(self):
        """Test fatal error handling (raises FatalError)"""
        error_context = ErrorContext(
            error_type=ErrorType.OUT_OF_MEMORY,
            severity=ErrorSeverity.FATAL,
            message="OOM detected",
        )
        with self.assertRaises(FatalError) as cm:
            self.scheduler._handle_error(error_context, ProcessRole.SERVICE)
        self.assertEqual(str(cm.exception), "OOM detected")

    def test_handle_retryable_error(self):
        """Test retryable error handling (raises RetryableError)"""
        error_context = ErrorContext(
            error_type=ErrorType.NETWORK_ERROR,
            severity=ErrorSeverity.RETRYABLE,
            message="Network error",
        )
        with self.assertRaises(RetryableError) as cm:
            self.scheduler._handle_error(error_context, ProcessRole.SERVICE)
        self.assertEqual(str(cm.exception), "Network error")

    @patch("time.sleep")
    @patch("optix.optimizer.scheduler.Scheduler.wait_simulate")
    def test_run_target_server_fatal_no_retry(self, mock_wait, _):
        """Test fatal error is raised immediately without retry"""
        mock_wait.side_effect = FatalError("OOM error")
        with self.assertRaises(FatalError):
            self.scheduler.run_target_server(np.array([1, 2, 3]), ("field1", "field2", "field3"))
        self.assertEqual(mock_wait.call_count, 1)

    @patch("time.sleep")
    @patch("optix.optimizer.scheduler.Scheduler.monitoring_status")
    @patch("optix.optimizer.scheduler.Scheduler.wait_simulate")
    def test_run_target_server_retryable_with_retry(self, mock_wait, _, mock_sleep):
        """Test retryable error triggers retry"""
        mock_wait.side_effect = [
            RetryableError("Network error"),
            RetryableError("IO error"),
            None,
        ]
        self.simulator.health.return_value = MagicMock(stage=Stage.running)
        self.scheduler.wait_time = 1

        self.scheduler.run_target_server(np.array([1, 2, 3]), ("field1", "field2", "field3"))
        self.assertEqual(mock_wait.call_count, 3)

    @patch("time.sleep", return_value=None)
    def test_run_target_server_early_exit_propagates_without_retry(self, _):
        performance = PerformanceIndex(
            generate_speed=80,
            time_to_first_token=1.0,
            time_per_output_token=0.1,
            success_rate=1,
        )
        decision = EarlyExitDecision(
            would_early_exit=True,
            early_exit=True,
            reason="score exceeded threshold",
            performance=performance,
        )
        controller = MagicMock()
        controller.check.return_value = decision
        self.scheduler.early_exit_controller = controller
        self.scheduler.run_simulate = MagicMock()
        self.scheduler.benchmark.run = MagicMock()
        self.scheduler.benchmark.check_success = MagicMock(return_value=False)
        self.scheduler.simulator.process.poll.return_value = None
        self.scheduler.stop_target_server = MagicMock()

        with self.assertRaises(EarlyExitTriggered):
            self.scheduler.run_target_server(np.array([1, 2, 3]), ("field1", "field2", "field3"))

        self.scheduler.run_simulate.assert_called_once()
        self.scheduler.stop_target_server.assert_not_called()
        self.assertEqual(controller.check.call_count, 1)
        self.assertTrue(self.scheduler.performance_index.early_exit)
        self.assertEqual(self.scheduler.early_exit_info.reason, "score exceeded threshold")

    @patch("time.sleep", return_value=None)
    def test_disable_early_exit_collects_metrics_without_deciding_and_restores_after_nested_scope(self, _):
        performance = PerformanceIndex(
            generate_speed=80,
            time_to_first_token=1.0,
            time_per_output_token=0.1,
            success_rate=1,
        )
        decision = EarlyExitDecision(
            would_early_exit=True,
            early_exit=True,
            reason="score exceeded threshold",
            performance=performance,
        )
        controller = MagicMock()
        controller.check.return_value = decision
        self.scheduler.early_exit_controller = controller
        self.scheduler.run_simulate = MagicMock()
        self.scheduler.benchmark.run = MagicMock()
        self.scheduler.benchmark.check_success = MagicMock(return_value=True)
        self.scheduler.simulator.check_success = MagicMock()
        self.scheduler.simulator.process.poll.return_value = None
        self.scheduler.stop_target_server = MagicMock()

        with self.scheduler.disable_early_exit():
            with self.scheduler.disable_early_exit():
                self.scheduler.run_target_server(np.array([1, 2, 3]), ("field1", "field2", "field3"))

        controller.check.assert_not_called()
        controller.observe.assert_called_once()
        self.scheduler.stop_target_server.assert_not_called()
        self.scheduler.benchmark.check_success = MagicMock(return_value=False)

        with self.assertRaises(EarlyExitTriggered):
            self.scheduler.run_target_server(np.array([1, 2, 3]), ("field1", "field2", "field3"))

        self.assertEqual(controller.check.call_count, 1)

    def test_attach_metrics_window_reference_uses_one_coherent_window(self):
        reference_window = PerformanceIndex(
            generate_speed=48.0,
            time_to_first_token=1.2,
            time_per_output_token=0.03,
            success_rate=0.99,
        )
        controller = MagicMock()
        controller.representative_window.return_value = (reference_window, 5)
        self.scheduler.early_exit_controller = controller
        benchmark_result = PerformanceIndex(
            generate_speed=50.0,
            time_to_first_token=1.0,
            time_per_output_token=0.02,
            success_rate=1.0,
        )

        result = self.scheduler._attach_metrics_window_reference(benchmark_result)

        self.assertIs(result, benchmark_result)
        self.assertEqual(result.metrics_window_generate_speed, 48.0)
        self.assertEqual(result.metrics_window_time_to_first_token, 1.2)
        self.assertEqual(result.metrics_window_time_per_output_token, 0.03)
        self.assertEqual(result.metrics_window_success_rate, 0.99)
        self.assertEqual(result.metrics_window_sample_count, 5)

    @patch("optix.optimizer.scheduler.time.time", side_effect=[130.0, 180.0])
    def test_report_only_early_exit_records_first_decision_elapsed(self, _):
        _begin_full_evaluation(self.scheduler, 100.0)
        first_decision = EarlyExitDecision(
            would_early_exit=True,
            early_exit=False,
            reason="first bad window",
            performance=PerformanceIndex(generate_speed=10),
        )
        later_decision = EarlyExitDecision(
            would_early_exit=True,
            early_exit=False,
            reason="later bad window",
            performance=PerformanceIndex(generate_speed=5),
        )

        self.scheduler._apply_early_exit_decision(first_decision)
        self.scheduler._apply_early_exit_decision(later_decision)

        self.assertEqual(self.scheduler.early_exit_info.reason, "first bad window")
        self.assertEqual(
            self.scheduler.performance_index.early_exit_decision_elapsed_seconds,
            30.0,
        )

    @patch("time.sleep", return_value=None)
    def test_early_exit_metrics_error_is_skipped(self, _):
        controller = MagicMock()
        controller.check.side_effect = MetricsUnavailableError("metrics unavailable")
        self.scheduler.early_exit_controller = controller
        self.scheduler.run_simulate = MagicMock()
        self.scheduler.benchmark.run = MagicMock()
        self.scheduler.benchmark.check_success = MagicMock(return_value=True)
        self.scheduler.simulator.check_success = MagicMock()
        self.scheduler.simulator.process.poll.return_value = None

        self.scheduler.run_target_server(np.array([1, 2, 3]), ("field1", "field2", "field3"))

        controller.check.assert_called_once()

    @patch("optix.optimizer.scheduler.logger")
    def test_early_exit_metrics_error_warns_once_until_recovery(self, mock_logger):
        controller = MagicMock()
        controller.check.side_effect = [
            MetricsUnavailableError("metrics unavailable"),
            MetricsUnavailableError("metrics unavailable"),
            None,
            MetricsUnavailableError("metrics unavailable again"),
        ]
        self.scheduler.early_exit_controller = controller

        for _ in range(4):
            self.scheduler._check_early_exit()

        self.assertEqual(mock_logger.warning.call_count, 2)
        mock_logger.debug.assert_called_once()

    def test_reset_early_exit_window_resets_metrics_warning(self):
        controller = MagicMock()
        self.scheduler.early_exit_controller = controller
        self.scheduler._metrics_unavailable_warned = True

        self.scheduler._reset_early_exit_window()

        self.assertFalse(self.scheduler._metrics_unavailable_warned)
        controller.reset.assert_called_once()

    def test_early_exit_programming_error_is_not_skipped(self):
        controller = MagicMock()
        controller.check.side_effect = TypeError("invalid controller state")
        self.scheduler.early_exit_controller = controller

        with self.assertRaises(TypeError):
            self.scheduler._check_early_exit()

    @patch("optix.optimizer.scheduler.is_vllm", return_value=False)
    @patch("optix.optimizer.scheduler.get_settings")
    def test_configure_early_exit_controller_uses_selected_engine_not_importable_package(
        self, mock_get_settings, mock_is_vllm
    ):
        mock_get_settings.return_value.benchmark_early_exit = BenchmarkEarlyExitConfig(enabled=True)
        fitness_evaluator = MagicMock()
        self.scheduler.early_exit_fitness_evaluator = fitness_evaluator
        self.scheduler.engine = "vllm"

        self.scheduler._configure_early_exit_controller()

        mock_is_vllm.assert_not_called()
        self.assertIs(self.scheduler.early_exit_controller.fitness_evaluator, fitness_evaluator)
        self.assertIsNone(self.scheduler.early_exit_controller.sample_sink)

    @patch("optix.optimizer.scheduler.get_settings")
    def test_configure_early_exit_controller_records_metrics_trace_only_in_report_mode(self, mock_get_settings):
        mock_get_settings.return_value.benchmark_early_exit = BenchmarkEarlyExitConfig(
            enabled=True,
            action="report",
        )
        self.scheduler.early_exit_fitness_evaluator = MagicMock()
        self.scheduler.engine = "vllm"

        self.scheduler._configure_early_exit_controller()

        sample = MagicMock()
        self.scheduler.early_exit_controller.sample_sink(sample)
        self.data_storage.save_metrics_sample.assert_called_once_with(
            sample,
            case_id=None,
            optimization_phase="default",
            optimization_iteration=0,
            benchmark_phase="evaluation",
            benchmark_pass=1,
        )

    @patch("optix.optimizer.scheduler.get_settings")
    def test_configure_early_exit_controller_skips_non_vllm_engine(self, mock_get_settings):
        mock_get_settings.return_value.benchmark_early_exit = BenchmarkEarlyExitConfig(enabled=True)
        self.scheduler.engine = "mindie"

        self.scheduler._configure_early_exit_controller()

        self.assertIsNone(self.scheduler.early_exit_controller)


class TestSchedulerRunMethods(unittest.TestCase):
    def setUp(self):
        self.simulator = MagicMock()
        self.benchmark = MagicMock()
        self.data_storage = MagicMock()
        self.scheduler = Scheduler(
            simulator=self.simulator,
            benchmark=self.benchmark,
            data_storage=self.data_storage,
        )

        self.params = np.array([1.0, 2.0, 3.0])
        self.field1 = OptimizerConfigField(name="param1", value=1.0, min=0.0, max=5.0)
        self.field2 = OptimizerConfigField(name="param2", value=2.0, min=0.0, max=5.0)
        self.field3 = OptimizerConfigField(name="param3", value=3.0, min=0.0, max=5.0)
        self.params_field = (self.field1, self.field2, self.field3)

        self.performance_index = PerformanceIndex()
        self.performance_index.throughput = 100.0
        self.benchmark.get_performance_index.return_value = self.performance_index
        # Keep the mock simulator "alive" so monitoring_status does not treat it as
        # an exited subprocess when vllm/mindie happens to be installed (is_vllm()).
        self.simulator.process.poll.return_value = None

    def test_benchmark_run_count_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "benchmark_run_count"):
            Scheduler(
                simulator=self.simulator,
                benchmark=self.benchmark,
                data_storage=self.data_storage,
                benchmark_run_count=0,
            )

    @patch("time.sleep", return_value=None)
    def test_run_repeats_benchmark_on_same_service_and_uses_last_result(self, _):
        scheduler = Scheduler(
            simulator=self.simulator,
            benchmark=self.benchmark,
            data_storage=self.data_storage,
            benchmark_run_count=2,
        )
        measured = PerformanceIndex(throughput=20.0)
        phases = []
        scheduler.run_simulate = MagicMock()
        scheduler.monitoring_status = MagicMock(
            side_effect=lambda *args, **kwargs: phases.append(scheduler.current_phase)
        )
        self.benchmark.get_performance_index.side_effect = lambda: (
            PerformanceIndex(throughput=999.0) if self.benchmark.run.call_count == 1 else measured
        )

        result = scheduler.run(self.params, self.params_field)
        scheduler.save_result(fitness=0.0)

        scheduler.run_simulate.assert_called_once_with(self.params, self.params_field)
        self.assertEqual(self.benchmark.run.call_count, 2)
        self.assertEqual(self.benchmark.run.call_args_list[0], self.benchmark.run.call_args_list[1])
        self.benchmark.get_performance_index.assert_called_once_with()
        self.assertIs(result, measured)
        self.assertEqual(result.throughput, 20.0)
        self.assertEqual(phases, [EarlyExitPhase.CALIBRATION, EarlyExitPhase.EVALUATION])
        self.data_storage.save.assert_called_once()
        self.assertIs(self.data_storage.save.call_args.args[0], measured)
        self.simulator.stop.assert_called_once()
        self.assertEqual(self.benchmark.stop.call_count, 2)

    @patch("time.sleep", return_value=None)
    def test_three_passes_keep_service_running_and_discard_all_warmup_metrics(self, _):
        self.scheduler.benchmark_run_count = 3
        measured = PerformanceIndex(throughput=20.0)
        phases = []
        self.scheduler.run_simulate = MagicMock()
        self.scheduler.monitoring_status = MagicMock(
            side_effect=lambda *args, **kwargs: phases.append(self.scheduler.current_phase)
        )
        self.benchmark.get_performance_index.side_effect = lambda: (
            measured if self.benchmark.run.call_count == 3 else PerformanceIndex(throughput=999.0)
        )

        result = self.scheduler.run(self.params, self.params_field)

        self.scheduler.run_simulate.assert_called_once_with(self.params, self.params_field)
        self.simulator.stop.assert_not_called()
        self.assertEqual(self.benchmark.run.call_count, 3)
        self.assertTrue(all(call == self.benchmark.run.call_args for call in self.benchmark.run.call_args_list))
        self.benchmark.get_performance_index.assert_called_once_with()
        self.assertIs(result, measured)
        self.assertEqual(phases, [EarlyExitPhase.CALIBRATION, EarlyExitPhase.CALIBRATION, EarlyExitPhase.EVALUATION])

    @patch("time.sleep", return_value=None)
    def test_default_run_count_runs_single_measured_benchmark(self, _):
        phases = []
        self.scheduler.run_simulate = MagicMock()
        self.scheduler.monitoring_status = MagicMock(
            side_effect=lambda *args, **kwargs: phases.append(self.scheduler.current_phase)
        )

        result = self.scheduler.run(self.params, self.params_field)

        self.scheduler.run_simulate.assert_called_once_with(self.params, self.params_field)
        self.benchmark.run.assert_called_once()
        self.benchmark.get_performance_index.assert_called_once_with()
        self.assertIs(result, self.performance_index)
        self.assertEqual(phases, [EarlyExitPhase.EVALUATION])

    @patch("time.sleep", return_value=None)
    def test_warmup_failure_does_not_run_or_return_measured_pass(self, _):
        scheduler = Scheduler(
            simulator=self.simulator,
            benchmark=self.benchmark,
            data_storage=self.data_storage,
            benchmark_run_count=2,
        )
        scheduler.run_simulate = MagicMock()
        scheduler.monitoring_status = MagicMock(side_effect=RuntimeError("warmup failed"))

        result = scheduler.run(self.params, self.params_field)

        self.assertEqual(self.benchmark.run.call_count, 1)
        self.benchmark.get_performance_index.assert_not_called()
        self.assertIsNone(result.throughput)
        self.assertEqual(scheduler.last_outcome.status.value, "failed")

    @patch("time.sleep", return_value=None)
    def test_benchmark_only_repeat_does_not_start_simulator(self, _):
        scheduler = Scheduler(
            simulator=self.simulator,
            benchmark=self.benchmark,
            data_storage=self.data_storage,
            benchmark_run_count=2,
        )
        measured = PerformanceIndex(throughput=20.0)
        phases = []
        scheduler.monitoring_status = MagicMock(
            side_effect=lambda *args, **kwargs: phases.append(scheduler.current_phase)
        )
        self.benchmark.get_performance_index.return_value = measured

        result = scheduler.run_benchmark_only(self.params, self.params_field, monitor_service=False)

        self.simulator.run.assert_not_called()
        self.assertEqual(self.benchmark.run.call_count, 2)
        self.benchmark.get_performance_index.assert_called_once_with()
        self.assertIs(result, measured)
        self.assertEqual(phases, [EarlyExitPhase.CALIBRATION, EarlyExitPhase.EVALUATION])
        self.assertEqual(
            scheduler.monitoring_status.call_args_list[0].kwargs,
            {"monitor_service": False},
        )
        self.assertEqual(
            scheduler.monitoring_status.call_args_list[1].kwargs,
            {"monitor_service": False},
        )

    @patch("time.sleep", return_value=None)
    def test_benchmark_only_attaches_warmup_summary_when_measured_pass_fails(self, _):
        from optix.optimizer.outcome import RunStatus

        scheduler = Scheduler(
            simulator=self.simulator,
            benchmark=self.benchmark,
            data_storage=self.data_storage,
            benchmark_run_count=2,
        )
        scheduler.early_exit_controller = MagicMock(
            warmup_result=WarmupResult(
                end_timestamp=12.0,
                elapsed_seconds=2.0,
                reason="load_ready",
                sample_count=3,
                effective_target=8,
                load_threshold=6,
                running_requests=7,
                waiting_requests=1,
                load_ratio=0.875,
                forced=False,
            )
        )
        scheduler.monitoring_status = MagicMock(side_effect=[None, RuntimeError("measured pass failed")])

        result = scheduler.run_benchmark_only(self.params, self.params_field, monitor_service=False)

        self.assertEqual(scheduler.last_outcome.status, RunStatus.FAILED)
        self.assertEqual(result.warmup_end_elapsed_seconds, 2.0)
        self.assertEqual(result.warmup_end_reason, "load_ready")
        self.assertEqual(result.warmup_sample_count, 3)
        self.assertEqual(result.warmup_load_ratio, 0.875)
        self.assertIs(scheduler.last_outcome.performance_index, result)

    @patch("time.time")
    def test_run_with_fixed_request_rate(self, mock_time):
        """Test run_with_request_rate behavior with fixed request rate"""
        mock_time.return_value = 1000.0

        req_rate_field = OptimizerConfigField(name="REQUESTRATE", value=50.0, min=50.0, max=50.0)
        params_field_with_fixed_req_rate = self.params_field + (req_rate_field,)

        self.scheduler.run_with_request_rate(self.params, params_field_with_fixed_req_rate)

        self.assertEqual(req_rate_field.value, 50.0)
        self.assertEqual(req_rate_field.min, 50.0)
        self.assertEqual(req_rate_field.max, 50.0)

    @patch("time.sleep", return_value=None)
    @patch("time.time", return_value=1000.0)
    def test_run_with_fixed_request_rate_uses_evaluation_phase_for_early_exit(self, *_):
        phases = []
        decision = EarlyExitDecision(
            would_early_exit=True,
            early_exit=True,
            reason="fixed request rate evaluation",
            performance=PerformanceIndex(
                generate_speed=80,
                time_to_first_token=1.0,
                time_per_output_token=0.1,
                success_rate=1,
            ),
        )

        class PhaseController:
            def reset(self):
                pass

            def check(self, phase):
                phases.append(phase)
                if phase == EarlyExitPhase.EVALUATION:
                    return decision
                return None

        req_rate_field = OptimizerConfigField(name="REQUESTRATE", value=50.0, min=50.0, max=50.0)
        params_field_with_fixed_req_rate = self.params_field + (req_rate_field,)
        self.scheduler.early_exit_controller = PhaseController()
        self.scheduler.run_simulate = MagicMock()
        self.scheduler.benchmark.run = MagicMock()
        self.scheduler.benchmark.check_success = MagicMock(return_value=False)
        self.scheduler.simulator.process.poll.return_value = None
        self.scheduler.stop_target_server = MagicMock()

        result = self.scheduler.run_with_request_rate(self.params, params_field_with_fixed_req_rate)

        self.assertEqual(phases, [EarlyExitPhase.EVALUATION])
        self.assertTrue(result.early_exit)
        self.assertEqual(result.early_exit_reason, "fixed request rate evaluation")
        self.scheduler.stop_target_server.assert_called_once_with(False)

    @patch("time.sleep", return_value=None)
    @patch("time.time", return_value=1000.0)
    def test_run_with_request_rate_uses_calibration_then_evaluation_for_early_exit(self, *_):
        phases = []
        decision = EarlyExitDecision(
            would_early_exit=True,
            early_exit=True,
            reason="score exceeded threshold",
            performance=PerformanceIndex(
                generate_speed=80,
                time_to_first_token=1.0,
                time_per_output_token=0.1,
                success_rate=1,
            ),
        )

        class PhaseController:
            def reset(self):
                pass

            def check(self, phase):
                phases.append(phase)
                if phase == EarlyExitPhase.EVALUATION:
                    return decision
                return None

        req_rate_field = OptimizerConfigField(name="REQUESTRATE", value=50.0, min=1.0, max=1000.0)
        params_field_with_variable_req_rate = self.params_field + (req_rate_field,)
        params = np.array([1.0, 2.0, 3.0, 50.0])
        self.scheduler.benchmark_run_count = 3
        self.scheduler.early_exit_controller = PhaseController()
        self.scheduler.run_simulate = MagicMock()
        self.scheduler.benchmark.run = MagicMock()
        self.scheduler.benchmark.stop = MagicMock()
        self.scheduler.benchmark.update_command = MagicMock()
        self.scheduler.benchmark.check_success = MagicMock(side_effect=[True, False])
        self.scheduler.simulator.check_success = MagicMock()
        self.scheduler.simulator.process.poll.return_value = None
        self.scheduler.stop_target_server = MagicMock()
        self.benchmark.get_performance_index.return_value = PerformanceIndex(
            generate_speed=100,
            time_to_first_token=0.4,
            time_per_output_token=0.04,
            success_rate=1,
            throughput=10,
        )

        result = self.scheduler.run_with_request_rate(params, params_field_with_variable_req_rate)

        self.assertEqual(phases, [EarlyExitPhase.CALIBRATION, EarlyExitPhase.EVALUATION])
        self.assertEqual(self.scheduler.benchmark.run.call_count, 2)
        self.assertTrue(result.early_exit)
        self.assertEqual(result.early_exit_reason, "score exceeded threshold")
        self.scheduler.stop_target_server.assert_called_once_with(False)

    @patch("time.time")
    @patch("optix.optimizer.scheduler.logger")
    def test_run_logging(self, mock_logger, mock_time):
        """Test logging in run method"""
        mock_time.return_value = 1000.0

        self.scheduler.run(self.params, self.params_field)

    @patch("time.time")
    def test_run_returns_performance_index(self, mock_time):
        """Test run method returns PerformanceIndex"""
        mock_time.return_value = 1000.0
        result = self.scheduler.run(self.params, self.params_field)
        assert isinstance(result, PerformanceIndex)

    @patch("time.time")
    def test_run_handles_exception(self, mock_time):
        """Test run method handles exception gracefully"""
        mock_time.return_value = 1000.0
        self.scheduler.run_target_server = MagicMock(side_effect=RuntimeError("fail"))
        result = self.scheduler.run(self.params, self.params_field)
        assert self.scheduler.error_info is not None
        assert isinstance(result, PerformanceIndex)

    @patch("time.time")
    def test_save_result(self, mock_time):
        """Test save_result method"""
        mock_time.return_value = 1000.0
        _begin_full_evaluation(self.scheduler, 999.0)
        self.scheduler.performance_index = PerformanceIndex()
        self.scheduler.simulate_run_info = self.params_field
        self.scheduler.error_info = None
        self.scheduler.current_back_path = None
        self.scheduler.save_result()
        self.data_storage.save.assert_called_once()

    @patch("time.time")
    def test_save_result_can_keep_service_running(self, mock_time):
        """Test save_result can persist metrics without stopping service."""
        mock_time.return_value = 1000.0
        _begin_full_evaluation(self.scheduler, 999.0)
        self.scheduler.performance_index = PerformanceIndex()
        self.scheduler.simulate_run_info = self.params_field
        self.scheduler.error_info = None
        self.scheduler.current_back_path = None

        self.scheduler.save_result(stop_service=False)

        self.data_storage.save.assert_called_once()
        self.simulator.stop.assert_not_called()
        self.benchmark.stop.assert_not_called()

    @patch("time.time")
    def test_save_result_persists_trial_logs_while_keeping_service_running(self, mock_time):
        """Agent trial logs and externally managed service lifecycle can be used together."""
        import tempfile
        from pathlib import Path

        mock_time.return_value = 1000.0
        _begin_full_evaluation(self.scheduler, 999.0)
        self.scheduler.performance_index = PerformanceIndex()
        self.scheduler.simulate_run_info = self.params_field
        self.scheduler.error_info = None
        self.scheduler.current_back_path = None

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "agent_run"
            simulator_log = Path(tmp) / "simulator.log"
            benchmark_log = Path(tmp) / "benchmark.log"
            simulator_log.write_text("simulator", encoding="utf-8")
            benchmark_log.write_text("benchmark", encoding="utf-8")
            self.simulator.run_log = simulator_log
            self.benchmark.run_log = benchmark_log

            self.scheduler.save_result(
                stop_service=False,
                candidate_id="candidate-1",
                run_dir=run_dir,
            )

            self.assertEqual((run_dir / "trial_logs" / "candidate-1.log").read_text(), "simulator")
            self.assertEqual((run_dir / "trial_logs" / "candidate-1.1.log").read_text(), "benchmark")

        self.data_storage.save.assert_called_once()
        self.assertNotIn("candidate_id", self.data_storage.save.call_args.kwargs)
        self.assertNotIn("run_dir", self.data_storage.save.call_args.kwargs)
        self.simulator.stop.assert_not_called()
        self.benchmark.stop.assert_not_called()

    @patch("time.time")
    @patch("time.sleep")
    def test_run_benchmark_only_does_not_start_simulator(self, mock_sleep, mock_time):
        """Test benchmark-only run updates benchmark and keeps the simulator running."""
        mock_time.return_value = 1000.0
        self.simulator.check_success = MagicMock(return_value=True)
        self.benchmark.check_success = MagicMock(return_value=True)

        result = self.scheduler.run_benchmark_only(self.params, self.params_field)

        assert result == self.performance_index
        self.simulator.run.assert_not_called()
        self.benchmark.stop.assert_called_once()
        self.benchmark.run.assert_called_once()
        self.benchmark.get_performance_index.assert_called_once()

    @patch("time.time")
    @patch("time.sleep")
    def test_run_benchmark_only_can_skip_service_monitoring(self, mock_sleep, mock_time):
        """Test benchmark-only run can skip service monitoring for externally managed services."""
        mock_time.return_value = 1000.0
        self.benchmark.check_success = MagicMock(return_value=True)
        self.scheduler.service_checks = MagicMock()

        self.scheduler.run_benchmark_only(self.params, self.params_field, monitor_service=False)

        self.scheduler.service_checks.run.assert_not_called()

    @patch("time.time")
    @patch("time.sleep")
    def test_run_benchmark_only_supports_health_only_benchmark(self, mock_sleep, mock_time):
        """Test benchmark-only run supports benchmarks without check_success."""

        class HealthOnlyBenchmark:
            def __init__(self, performance_index):
                self.data_field = None
                self.run_log = None
                self.bak_path = None
                self.performance_index = performance_index
                self.stop = MagicMock()
                self.run = MagicMock()
                self.update_command = MagicMock()

            def health(self):
                return ProcessState(stage=Stage.stop)

            def get_performance_index(self):
                return self.performance_index

        mock_time.return_value = 1000.0
        benchmark = HealthOnlyBenchmark(self.performance_index)
        scheduler = Scheduler(self.simulator, benchmark, self.data_storage)
        scheduler.service_checks = MagicMock()

        result = scheduler.run_benchmark_only(self.params, self.params_field, monitor_service=False)

        assert result == self.performance_index
        scheduler.service_checks.run.assert_not_called()
        benchmark.run.assert_called_once()

    @patch("time.time")
    def test_save_result_passes_del_log_flag(self, mock_time):
        mock_time.return_value = 1000.0
        _begin_full_evaluation(self.scheduler, 999.0)
        self.scheduler.performance_index = PerformanceIndex()
        self.scheduler.simulate_run_info = self.params_field
        self.scheduler.del_log = True
        self.scheduler.save_result()
        self.simulator.stop.assert_called_with(True)
        self.benchmark.stop.assert_called_with(True)

    @patch("time.time")
    def test_save_result_with_first_duration(self, mock_time):
        """Test save_result sets first_duration on first call"""
        mock_time.return_value = 1010.0
        _begin_full_evaluation(self.scheduler, 1000.0)
        self.scheduler.performance_index = PerformanceIndex()
        self.scheduler.simulate_run_info = self.params_field
        self.scheduler.error_info = None
        self.scheduler.current_back_path = None
        self.scheduler.save_result()
        assert self.scheduler.first_duration is not None

    @patch("time.time")
    def test_save_result_calculates_report_only_time_saving(self, mock_time):
        mock_time.return_value = 1000.0
        _begin_full_evaluation(self.scheduler, 100.0)
        self.scheduler.performance_index = PerformanceIndex(
            would_early_exit=True,
            early_exit=False,
            early_exit_decision_elapsed_seconds=300.0,
        )
        self.scheduler.simulate_run_info = self.params_field

        self.scheduler.save_result()

        self.assertEqual(self.scheduler.performance_index.estimated_time_saved_seconds, 600.0)
        self.assertAlmostEqual(
            self.scheduler.performance_index.estimated_time_saved_ratio,
            2 / 3,
        )

    @patch("time.time")
    def test_save_result_does_not_estimate_saving_for_terminated_case(self, mock_time):
        mock_time.return_value = 1000.0
        _begin_full_evaluation(self.scheduler, 100.0)
        self.scheduler.performance_index = PerformanceIndex(
            would_early_exit=True,
            early_exit=True,
            early_exit_decision_elapsed_seconds=300.0,
        )
        self.scheduler.simulate_run_info = self.params_field

        self.scheduler.save_result()

        self.assertIsNone(self.scheduler.performance_index.estimated_time_saved_seconds)
        self.assertIsNone(self.scheduler.performance_index.estimated_time_saved_ratio)

    def test_stop_target_server(self):
        """Test stop_target_server delegates to simulator and benchmark"""
        self.scheduler.stop_target_server(del_log=True)
        self.simulator.stop.assert_called_once_with(True)
        self.benchmark.stop.assert_called_once_with(True)

    def test_update_data_field(self):
        """Test update_data_field updates simulator and benchmark"""
        self.simulator.data_field = None
        self.simulator.update_command = MagicMock()
        self.benchmark.data_field = None
        self.benchmark.update_command = MagicMock()
        self.scheduler.update_data_field(self.params_field)
        assert self.simulator.data_field == self.params_field
        assert self.benchmark.data_field == self.params_field

    def test_update_data_field_filters_cli_fields_only(self):
        """Test only run fields are passed to the vLLM command renderer."""

        class FakeSimulator:
            def __init__(self):
                self.data_field = None
                self.set_resolved_field = MagicMock()
                self.update_command = MagicMock()

        env_field = OptimizerConfigField(
            name="CONCURRENCY",
            config_position="env",
            value=10,
            min=1,
            max=100,
            dtype="int",
        )
        cli_field = OptimizerConfigField(
            name="MAX_NUM_BATCHED_TOKENS",
            config_position="run",
            value=8192,
            min=8192,
            max=65536,
            dtype="int",
        )
        backend_field = OptimizerConfigField(
            name="max_batch_size",
            config_position="BackendConfig.ScheduleConfig.maxBatchSize",
            value=128,
            min=10,
            max=1000,
            dtype="int",
        )
        params_field = (env_field, cli_field, backend_field)

        simulator = FakeSimulator()
        scheduler = Scheduler(simulator, self.benchmark, self.data_storage)
        scheduler.update_data_field(params_field)

        simulator.set_resolved_field.assert_called_once_with((cli_field,))
        simulator.update_command.assert_called_once()
        self.assertEqual(simulator.data_field, params_field)

    def test_backup(self):
        """Test backup delegates to simulator and benchmark"""
        self.scheduler.backup()
        # pylint: disable=no-member
        self.simulator.backup.assert_called_once()
        self.benchmark.backup.assert_called_once()
        # pylint: enable=no-member


class TestSchedulerRunWithRequestRate(unittest.TestCase):
    def setUp(self):
        self.simulator = _make_health_simulator()
        # Keep the mock simulator "alive" so monitoring_status does not treat it as
        # an exited subprocess when vllm/mindie happens to be installed (is_vllm()).
        self.simulator.process.poll.return_value = None
        self.benchmark = MagicMock()
        self.data_storage = MagicMock()
        self.scheduler = Scheduler(
            simulator=self.simulator,
            benchmark=self.benchmark,
            data_storage=self.data_storage,
        )
        self.params = np.array([1.0, 2.0])
        self.params_field = (
            OptimizerConfigField(name="max_batch_size", value=50.0, min=10, max=100, dtype="int"),
            OptimizerConfigField(name="REQUESTRATE", value=5.0, min=1.0, max=100.0, dtype="float"),
        )

    @patch("time.time")
    @patch("time.sleep")
    def test_run_with_request_rate_second_run(self, mock_sleep, mock_time):
        """Test run_with_request_rate triggers second run when REQUESTRATE not fixed"""
        mock_time.return_value = 1000.0
        perf = PerformanceIndex(throughput=4.0, generate_speed=100)
        self.benchmark.get_performance_index.return_value = perf
        self.benchmark.check_success = MagicMock(return_value=True)
        self.simulator.check_success = MagicMock(return_value=True)

        result = self.scheduler.run_with_request_rate(self.params, self.params_field)
        assert isinstance(result, PerformanceIndex)
        # benchmark.run should be called twice (first run + second run)
        assert self.benchmark.run.call_count == 2, f"Expected 2 calls but got {self.benchmark.run.call_count}"

    @patch("time.time")
    @patch("time.sleep")
    def test_run_with_request_rate_fixed_rate_no_second_run(self, mock_sleep, mock_time):
        """Test run_with_request_rate skips second run when REQUESTRATE is fixed"""
        mock_time.return_value = 1000.0
        params_field_fixed = (
            OptimizerConfigField(name="max_batch_size", value=50.0, min=10, max=100, dtype="int"),
            OptimizerConfigField(
                name="REQUESTRATE",
                value=5.0,
                min=5.0,
                max=5.0,
                dtype="float",
                constant=5.0,
            ),
        )
        perf = PerformanceIndex(throughput=4.0, generate_speed=100)
        self.benchmark.get_performance_index.return_value = perf
        self.benchmark.check_success = MagicMock(return_value=True)
        self.simulator.check_success = MagicMock(return_value=True)

        result = self.scheduler.run_with_request_rate(self.params, params_field_fixed)
        assert isinstance(result, PerformanceIndex)

    @patch("time.time")
    @patch("time.sleep")
    def test_run_with_request_rate_exception_sets_error(self, mock_sleep, mock_time):
        """Test run_with_request_rate handles exception"""
        mock_time.return_value = 1000.0
        self.scheduler.run_target_server = MagicMock(side_effect=RuntimeError("fail"))

        result = self.scheduler.run_with_request_rate(self.params, self.params_field)
        assert self.scheduler.error_info is not None
        assert isinstance(result, PerformanceIndex)


class TestSchedulerMonitoringStatus(unittest.TestCase):
    def setUp(self):
        self.simulator = MagicMock()
        self.benchmark = MagicMock()
        self.data_storage = MagicMock()
        self.scheduler = Scheduler(
            simulator=self.simulator,
            benchmark=self.benchmark,
            data_storage=self.data_storage,
        )
        # Mock health check hooks to always return healthy
        self.scheduler.service_checks = MagicMock()
        self.scheduler.benchmark_checks = MagicMock()
        svc_result = MagicMock()
        svc_result.is_healthy = True
        self.scheduler.service_checks.run.return_value = svc_result
        bench_result = MagicMock()
        bench_result.is_healthy = True
        self.scheduler.benchmark_checks.run.return_value = bench_result

    @patch("time.time")
    @patch("time.sleep")
    @patch("optix.optimizer.scheduler.get_settings")
    def test_monitoring_benchmark_stopped(self, mock_settings, mock_sleep, mock_time):
        """Test monitoring_status returns when benchmark.health stage != running"""
        mock_settings.return_value.particles_time_out = 5
        # start_time=0, iter1: elapsed+context
        mock_time.side_effect = [0, 1, 1]
        self.scheduler.simulator = _make_health_simulator()
        self.scheduler.simulator.health = MagicMock(return_value=ProcessState(stage=Stage.running))
        self.scheduler.benchmark = MagicMock(spec=["health"])
        self.scheduler.benchmark.health = MagicMock(return_value=ProcessState(stage=Stage.stop))

        self.scheduler.monitoring_status()
        self.scheduler.benchmark.health.assert_called_once_with()
        mock_sleep.assert_not_called()

    @patch("time.time", return_value=1.0)
    @patch("time.sleep")
    @patch("optix.optimizer.scheduler.get_settings")
    def test_benchmark_only_monitor_uses_only_benchmark_checks(self, mock_settings, mock_sleep, mock_time):
        mock_settings.return_value.particles_time_out = 5
        self.scheduler._benchmark_finished = MagicMock(return_value=True)

        self.scheduler.monitoring_status(monitor_service=False)

        self.scheduler.service_checks.run.assert_not_called()
        self.scheduler.benchmark_checks.run.assert_called_once()
        self.scheduler._benchmark_finished.assert_called_once()
        mock_sleep.assert_not_called()

    @patch("time.time", return_value=1.0)
    @patch("time.sleep")
    @patch("optix.optimizer.scheduler.get_settings")
    def test_benchmark_only_monitor_preserves_timeout(self, mock_settings, mock_sleep, mock_time):
        mock_settings.return_value.particles_time_out = 2
        self.scheduler._benchmark_finished = MagicMock(return_value=False)

        with self.assertRaisesRegex(TimeoutError, "2"):
            self.scheduler.monitoring_status(monitor_service=False)

        self.scheduler.service_checks.run.assert_not_called()
        self.assertEqual(self.scheduler.benchmark_checks.run.call_count, 2)
        self.assertEqual(mock_sleep.call_count, 2)

    @patch("time.sleep")
    @patch("optix.optimizer.scheduler.get_settings")
    @patch("optix.optimizer.scheduler.logger")
    def test_benchmark_only_monitor_warns_once_with_payload(
        self,
        mock_logger,
        mock_settings,
        mock_sleep,
    ):
        """One warning per evaluation, carrying case_id, measured and baseline duration."""
        mock_settings.return_value.particles_time_out = 12
        self.scheduler._benchmark_finished = MagicMock(side_effect=[False] * 10 + [True])
        self.scheduler.current_case_id = "case-slow"
        clock = [0.0]

        with patch("optix.optimizer.scheduler.time.time", side_effect=lambda: clock[0]):
            _seed_benchmark_baseline(self.scheduler, clock, 1.0)
            mock_sleep.side_effect = lambda _seconds: clock.__setitem__(0, clock[0] + 1.0)
            self.scheduler.monitoring_status(monitor_service=False)

        self.assertEqual(mock_sleep.call_count, 10)
        mock_logger.warning.assert_called_once()
        message, ratio, case_id, duration, baseline = mock_logger.warning.call_args.args
        self.assertIn("exceeds {}x the baseline", message)
        self.assertEqual(ratio, RUNTIME_BASELINE_WARN_RATIO)
        self.assertEqual(case_id, "case-slow")
        self.assertGreater(duration, 2.0)
        self.assertEqual(baseline, 1.0)

    @patch("time.sleep")
    @patch("optix.optimizer.scheduler.get_settings")
    @patch("optix.optimizer.scheduler.logger")
    def test_benchmark_only_ignores_first_duration_baseline(self, mock_logger, mock_settings, mock_sleep):
        """Reusing a live service makes the first full-evaluation duration irrelevant."""
        mock_settings.return_value.particles_time_out = 12
        self.scheduler.timing.first_duration = 2.0
        clock = [0.0]

        with patch("optix.optimizer.scheduler.time.time", side_effect=lambda: clock[0]):
            _seed_benchmark_baseline(self.scheduler, clock, 50.0)
            mock_sleep.side_effect = lambda _seconds: clock.__setitem__(0, clock[0] + 5.0)
            self.scheduler._benchmark_finished = MagicMock(side_effect=[False] * 10 + [True])
            self.scheduler.monitoring_status(monitor_service=False)

            self.scheduler._benchmark_finished = MagicMock(side_effect=[False] * 10 + [True])
            self.scheduler.monitoring_status(monitor_service=False)

        # 50s of polling against a 50s benchmark baseline is not a regression, and the
        # 2s full-evaluation duration must not turn both runs into warnings.
        mock_logger.warning.assert_not_called()

    @patch("optix.optimizer.scheduler.logger")
    def test_full_evaluation_warning_warns_once_against_first_duration(self, mock_logger):
        self.scheduler.timing.first_duration = 10.0
        clock = [0.0]

        with patch("optix.optimizer.scheduler.time.time", side_effect=lambda: clock[0]):
            self.scheduler.timing.begin(EvaluationKind.FULL)
            clock[0] = 21.0
            for _ in range(10):
                self.scheduler._warn_if_slow()

        mock_logger.warning.assert_called_once()
        self.assertEqual(mock_logger.warning.call_args.args[4], 10.0)

    def test_benchmark_only_baseline_recording_rules(self):
        scheduler = self.scheduler
        clock = [0.0]

        with patch("optix.optimizer.scheduler.time.time", side_effect=lambda: clock[0]):
            scheduler.timing.begin(EvaluationKind.BENCHMARK_ONLY)
            clock[0] = 3.0
            self.assertEqual(scheduler.timing.observe(succeeded=False), 3.0)
            # A failed trial is not a lower bound for the next one.
            self.assertIsNone(scheduler.timing.baseline)

            # The first successful sample of a mode becomes that mode's baseline.
            scheduler.timing.begin(EvaluationKind.BENCHMARK_ONLY)
            clock[0] = 13.0
            scheduler.timing.observe()
            scheduler.timing.begin(EvaluationKind.BENCHMARK_ONLY)
            clock[0] = 43.0
            scheduler.timing.observe()
            self.assertEqual(scheduler.timing.baseline, 10.0)

            scheduler.timing.begin(EvaluationKind.BENCHMARK_ONLY_CALIBRATED)
            clock[0] = 73.0
            scheduler.timing.observe()
            self.assertEqual(scheduler.timing.baseline, 30.0)

            scheduler.timing.begin(EvaluationKind.BENCHMARK_ONLY)
            self.assertEqual(scheduler.timing.baseline, 10.0)

            # A new candidate invalidates the baselines measured against the old service.
            scheduler.timing.begin(EvaluationKind.FULL)
            self.assertIsNone(scheduler.timing.baseline)
            scheduler.timing.begin(EvaluationKind.BENCHMARK_ONLY)
            self.assertIsNone(scheduler.timing.baseline)

    def test_benchmark_only_does_not_define_first_duration(self):
        scheduler = self.scheduler
        scheduler.performance_index = PerformanceIndex()
        scheduler.simulate_run_info = ()
        scheduler.current_back_path = None
        clock = [100.0]

        with patch("optix.optimizer.scheduler.time.time", side_effect=lambda: clock[0]):
            scheduler.timing.begin(EvaluationKind.BENCHMARK_ONLY)
            clock[0] = 130.0
            scheduler.save_result(fitness=1.0, stop_service=False)
            self.assertIsNone(scheduler.first_duration)

            scheduler.timing.begin(EvaluationKind.FULL)
            clock[0] = 160.0
            scheduler.save_result(fitness=1.0, stop_service=False)

        self.assertEqual(scheduler.first_duration, 30.0)

    def test_a_failed_full_evaluation_does_not_define_first_duration(self):
        """A first trial that failed at 4s is not a lower bound for later evaluations."""
        scheduler = self.scheduler
        scheduler.performance_index = PerformanceIndex()
        scheduler.simulate_run_info = ()
        scheduler.current_back_path = None
        clock = [100.0]

        with patch("optix.optimizer.scheduler.time.time", side_effect=lambda: clock[0]):
            scheduler.timing.begin(EvaluationKind.FULL)
            clock[0] = 104.0
            scheduler._error_info = RuntimeError("service did not start")
            scheduler.save_result(fitness=inf, stop_service=False)

            self.assertIsNone(scheduler.first_duration)

            scheduler._error_info = None
            scheduler.timing.begin(EvaluationKind.FULL)
            clock[0] = 113.0
            scheduler.save_result(fitness=1.0, stop_service=False)

        self.assertEqual(scheduler.first_duration, 9.0)

    def test_an_early_exit_run_does_not_define_a_baseline(self):
        """An early-exit run measures a shorter workload than the next one will."""
        scheduler = self.scheduler
        clock = [0.0]

        with patch("optix.optimizer.scheduler.time.time", side_effect=lambda: clock[0]):
            for kind in (EvaluationKind.FULL, EvaluationKind.BENCHMARK_ONLY):
                scheduler.performance_index = PerformanceIndex(early_exit=True)
                scheduler.timing.begin(kind)
                clock[0] += 3.0
                scheduler._observe_timing()
                self.assertIsNone(scheduler.timing.baseline, kind)

            # The same run without an early exit is a valid sample.
            scheduler.performance_index = PerformanceIndex()
            scheduler.timing.begin(EvaluationKind.BENCHMARK_ONLY)
            clock[0] += 7.0
            scheduler._observe_timing()
            self.assertEqual(scheduler.timing.baseline, 7.0)

    @patch("optix.optimizer.scheduler.logger")
    def test_a_truncated_baseline_does_not_make_every_later_run_warn(self, mock_logger):
        """A 3s early-exit baseline must not turn a normal 7s run into a warning."""
        scheduler = self.scheduler
        clock = [0.0]

        with patch("optix.optimizer.scheduler.time.time", side_effect=lambda: clock[0]):
            scheduler.performance_index = PerformanceIndex(early_exit=True)
            scheduler.timing.begin(EvaluationKind.BENCHMARK_ONLY)
            clock[0] = 3.0
            scheduler._observe_timing()

            scheduler.performance_index = PerformanceIndex()
            scheduler.timing.begin(EvaluationKind.BENCHMARK_ONLY)
            clock[0] = 10.0
            scheduler._observe_timing()
            scheduler.timing.begin(EvaluationKind.BENCHMARK_ONLY)
            for _ in range(5):
                scheduler._warn_if_slow()

        mock_logger.warning.assert_not_called()

    def test_run_target_server_keeps_the_last_retryable_evidence(self):
        """Retrying drops the exception object; the exhaustion error must keep the evidence."""
        scheduler = self.scheduler
        scheduler.retry_number = 2
        failure = ProcessFailure(role=ProcessRole.SERVICE, command=("vllm", "serve"), log_path="/tmp/service.log")
        scheduler.run_simulate = MagicMock(side_effect=RetryableError("network unreachable"))
        scheduler.run_simulate.side_effect.failure = failure
        scheduler.stop_target_server = MagicMock()

        with self.assertRaises(ValueError) as raised:
            scheduler.run_target_server(np.array([1, 2, 3]), ("field1", "field2"))

        self.assertIs(raised.exception.failure, failure)
        self.assertEqual(scheduler.run_simulate.call_count, 2)

    @patch("time.sleep")
    @patch("optix.optimizer.scheduler.get_settings")
    def test_monitoring_timeout_does_not_blame_a_healthy_service(self, mock_settings, mock_sleep):
        """Both processes are watched, so a timeout cannot name one of them as failed.

        Every way the loop can read the service is answered explicitly: whether
        ``isinstance`` against the ``runtime_checkable`` protocols holds for a mock
        depends on the interpreter version, so a bare ``MagicMock`` would raise a
        ``ProcessError`` on Python 3.11 while passing on 3.14.
        """
        mock_settings.return_value.particles_time_out = 2
        scheduler = self.scheduler
        scheduler.simulator.run_log = "/tmp/service.log"
        scheduler.simulator.get_last_log.return_value = "service: serving requests"
        scheduler.simulator.process.poll.return_value = None
        scheduler.simulator.health.return_value = ProcessState(stage=Stage.running)
        scheduler.benchmark.run_log = "/tmp/benchmark.log"
        scheduler.benchmark.get_last_log.return_value = "benchmark: 3/1000 requests done"
        scheduler._benchmark_finished = MagicMock(return_value=False)
        healthy = MagicMock(is_healthy=True)
        scheduler.service_checks = MagicMock(run=MagicMock(return_value=healthy))
        scheduler.benchmark_checks = MagicMock(run=MagicMock(return_value=healthy))

        with self.assertRaises(EvaluationTimeout) as raised:
            scheduler.monitoring_status(monitor_service=True)

        message = str(raised.exception)
        self.assertNotIn("subprocess failed", message)
        self.assertIn("service log: /tmp/service.log", message)
        self.assertIn("benchmark log: /tmp/benchmark.log", message)


class TestWaitSimulateHealthBranches(unittest.TestCase):
    """Test wait_simulate with various health() stage returns"""

    def setUp(self):
        self.simulator = _make_health_simulator()
        self.benchmark = MagicMock()
        self.data_storage = MagicMock()
        self.scheduler = Scheduler(self.simulator, self.benchmark, self.data_storage)
        self.scheduler.simulate_run_info = ()
        self.scheduler.wait_time = 3
        # Mock service_checks to always return healthy
        self.scheduler.service_checks = MagicMock()
        mock_result = MagicMock()
        mock_result.is_healthy = True
        self.scheduler.service_checks.run.return_value = mock_result

    @patch("time.sleep")
    @patch("time.time")
    def test_wait_simulate_health_start_then_running(self, mock_time, mock_sleep):
        """Test wait_simulate with Stage.start followed by Stage.running"""
        # start_time=0, iter1: elapsed+context, iter2: elapsed+context
        mock_time.side_effect = [0, 1, 1, 2, 2]
        from optix.config.constant import ProcessState

        # First call: start (continue), second call: running (return)
        self.simulator.health = MagicMock(
            side_effect=[
                ProcessState(stage=Stage.start, info="loading"),
                ProcessState(stage=Stage.running),
            ]
        )

        self.scheduler.wait_simulate()

    @patch("time.sleep")
    @patch("time.time")
    def test_wait_simulate_no_health_method_raises(self, mock_time, mock_sleep):
        """Test wait_simulate raises RuntimeError if no health/check_success method"""
        # start_time=0, iter1: elapsed+context
        mock_time.side_effect = [0, 1, 1]
        # Remove health; check_success is already absent via _make_health_simulator spec
        del self.simulator.health

        with self.assertRaises(RuntimeError):
            self.scheduler.wait_simulate()

    @patch("time.sleep")
    @patch("time.time")
    def test_wait_simulate_service_error_fatal(self, mock_time, mock_sleep):
        """Test wait_simulate raises FatalError when service check returns unhealthy"""
        # start_time=0, iter1: elapsed+context
        mock_time.side_effect = [0, 1, 1]
        from optix.config.config import ErrorSeverity

        mock_result = MagicMock()
        mock_result.is_healthy = False
        mock_result.error_context = ErrorContext(
            error_type=ErrorType.OUT_OF_MEMORY,
            severity=ErrorSeverity.FATAL,
            message="OOM during startup",
        )
        self.scheduler.service_checks.run.return_value = mock_result

        with self.assertRaises(FatalError):
            self.scheduler.wait_simulate()


class TestMonitoringStatusBranches(unittest.TestCase):
    """Test monitoring_status with check_success and various health paths"""

    def setUp(self):
        self.simulator = MagicMock()
        self.benchmark = MagicMock()
        self.data_storage = MagicMock()
        self.scheduler = Scheduler(self.simulator, self.benchmark, self.data_storage)
        # Mock health check hooks to always return healthy
        self.scheduler.service_checks = MagicMock()
        self.scheduler.benchmark_checks = MagicMock()
        svc_result = MagicMock()
        svc_result.is_healthy = True
        self.scheduler.service_checks.run.return_value = svc_result
        bench_result = MagicMock()
        bench_result.is_healthy = True
        self.scheduler.benchmark_checks.run.return_value = bench_result

    @patch("time.time")
    @patch("time.sleep")
    @patch("optix.optimizer.scheduler.get_settings")
    @patch("optix.optimizer.scheduler.is_mindie")
    @patch("optix.optimizer.scheduler.is_vllm")
    def test_monitoring_check_success_returns(self, mock_vllm, mock_mindie, mock_settings, mock_sleep, mock_time):
        """Test monitoring_status returns when benchmark.check_success() is True"""
        mock_settings.return_value.particles_time_out = 5
        # start_time=0, iter1: elapsed+context
        mock_time.side_effect = [0, 1, 1]
        mock_mindie.return_value = True
        mock_vllm.return_value = False
        self.simulator.process.poll.return_value = None
        self.simulator.check_success = MagicMock(return_value=True)
        self.benchmark.check_success = MagicMock(return_value=True)

        self.scheduler.monitoring_status()
        self.benchmark.check_success.assert_called()

    @patch("time.time")
    @patch("time.sleep")
    @patch("optix.optimizer.scheduler.get_settings")
    @patch("optix.optimizer.scheduler.is_mindie")
    @patch("optix.optimizer.scheduler.is_vllm")
    def test_monitoring_simulator_poll_exited_raises(
        self, mock_vllm, mock_mindie, mock_settings, mock_sleep, mock_time
    ):
        """Test monitoring_status raises when simulator.process.poll() is not None (exited)"""
        import subprocess

        mock_settings.return_value.particles_time_out = 5
        # start_time=0, iter1: elapsed+context
        mock_time.side_effect = [0, 1, 1]
        mock_mindie.return_value = True
        mock_vllm.return_value = False
        self.simulator.check_success = MagicMock(return_value=True)
        self.simulator.process.poll.return_value = 1
        self.simulator.process.returncode = 1
        self.simulator.command = ["vllm", "serve", "model"]
        self.simulator.run_log = "/tmp/sim.log"

        with self.assertRaises(subprocess.SubprocessError) as ctx:
            self.scheduler.monitoring_status()
        message = str(ctx.exception)
        self.assertIn("exit=1", message)
        self.assertIn("command:", message)
        self.assertNotIn("Failed in run simulator", message)

    @patch("time.time")
    @patch("time.sleep")
    @patch("optix.optimizer.scheduler.get_settings")
    def test_monitoring_simulator_health_error_raises(self, mock_settings, mock_sleep, mock_time):
        """Test monitoring_status raises when simulator.health() returns non-running"""
        import subprocess

        mock_settings.return_value.particles_time_out = 5
        mock_time.side_effect = [0, 1, 1]
        simulator = _make_health_simulator()
        self.scheduler.simulator = simulator
        simulator.health = MagicMock(return_value=ProcessState(stage=Stage.error, info="crashed"))
        simulator.command = ["vllm", "serve", "model"]
        simulator.run_log = "/tmp/sim.log"
        simulator.process.returncode = 1

        with self.assertRaises(subprocess.SubprocessError) as ctx:
            self.scheduler.monitoring_status()
        simulator.health.assert_called_once_with()
        message = str(ctx.exception)
        self.assertIn("exit=1", message)
        self.assertIn("command:", message)
        self.assertNotIn("Failed in run simulator", message)

    @patch("time.time")
    @patch("time.sleep")
    @patch("optix.optimizer.scheduler.get_settings")
    def test_monitoring_timeout_raises(self, mock_settings, mock_sleep, mock_time):
        """Test monitoring_status raises TimeoutError when timeout reached"""
        mock_settings.return_value.particles_time_out = 2
        mock_time.side_effect = list(range(10))
        simulator = _make_health_simulator()
        self.scheduler.simulator = simulator
        simulator.health = MagicMock(return_value=ProcessState(stage=Stage.running))
        simulator.run_log = "/tmp/sim.log"
        self.benchmark.check_success = MagicMock(return_value=False)
        self.benchmark.run_log = "/tmp/bench.log"

        with self.assertRaises(EvaluationTimeout) as ctx:
            self.scheduler.monitoring_status()
        self.assertEqual(simulator.health.call_count, 2)
        self.assertEqual(self.benchmark.check_success.call_count, 2)
        text = str(ctx.exception)
        self.assertIn("Benchmark/service runtime timed out after 2s", text)
        self.assertIn("service log: /tmp/sim.log", text)
        self.assertIn("benchmark log: /tmp/bench.log", text)


class TestRunTargetServerRetry(unittest.TestCase):
    """Test run_target_server retry exhaustion"""

    def setUp(self):
        self.simulator = MagicMock()
        self.benchmark = MagicMock()
        self.data_storage = MagicMock()
        self.scheduler = Scheduler(self.simulator, self.benchmark, self.data_storage)
        self.scheduler.simulate_run_info = ()

    @patch("time.sleep")
    def test_retry_exhaustion_raises_value_error(self, mock_sleep):
        """Test run_target_server raises ValueError after all retries exhausted"""
        self.scheduler.run_simulate = MagicMock()
        self.benchmark.run = MagicMock()
        self.scheduler.monitoring_status = MagicMock(side_effect=RetryableError("keep failing"))
        self.scheduler.retry_number = 2

        with self.assertRaises(ValueError) as ctx:
            self.scheduler.run_target_server(np.array([1.0]), (MagicMock(),))
        text = str(ctx.exception)
        self.assertIn("run_target_server failed after 2 attempts", text)
        self.assertIn("last_error=", text)
        self.assertIn("RetryableError", text)

    @patch("time.time")
    @patch("time.sleep")
    def test_save_result_with_backup(self, mock_sleep, mock_time):
        """Test save_result calls backup when bak_path is set"""
        mock_time.return_value = 1010.0
        _begin_full_evaluation(self.scheduler, 1000.0)
        self.scheduler.timing.first_duration = 5.0
        self.scheduler.performance_index = PerformanceIndex()
        self.scheduler.simulate_run_info = ()
        self.scheduler.error_info = None
        self.scheduler.current_back_path = "/tmp/bak/001"
        self.scheduler.bak_path = "/tmp/bak"
        self.scheduler.save_result(real_evaluation=False)
        self.data_storage.save.assert_called_once()
        # pylint: disable=no-member
        self.simulator.backup.assert_called_once()
        self.benchmark.backup.assert_called_once()
        # pylint: enable=no-member


class TestSchedulerRunEvaluation(unittest.TestCase):
    """Tests for _run_evaluation OptimizerError propagation."""

    def setUp(self):
        self.simulator = MagicMock()
        self.benchmark = MagicMock()
        self.data_storage = MagicMock()
        self.scheduler = Scheduler(self.simulator, self.benchmark, self.data_storage)
        self.params_field = (
            OptimizerConfigField(
                name="CONCURRENCY",
                config_position="env",
                value=10,
                min=1,
                max=100,
                dtype="int",
            ),
        )

    @patch("time.sleep")
    def test_run_evaluation_reraises_benchmark_result_error(self, _mock_sleep):
        from optix.optimizer.errors import BenchmarkResultError

        self.scheduler.run_target_server = MagicMock()
        self.benchmark.get_performance_index.side_effect = BenchmarkResultError("csv not unique")

        with self.assertRaises(BenchmarkResultError):
            self.scheduler.run(np.array([10.0]), self.params_field)

        self.assertIsNone(self.scheduler.last_outcome)

    @patch("time.sleep")
    def test_run_evaluation_records_failure_for_runtime_error(self, _mock_sleep):
        from optix.optimizer.outcome import RunStatus

        self.scheduler.run_target_server = MagicMock(side_effect=RuntimeError("bench down"))

        result = self.scheduler.run(np.array([10.0]), self.params_field)

        self.assertIsNotNone(self.scheduler.last_outcome)
        self.assertEqual(self.scheduler.last_outcome.status, RunStatus.FAILED)
        self.assertIsInstance(result, PerformanceIndex)

    def test_optimizer_error_survives_cleanup_failure(self):
        from optix.optimizer.errors import BenchmarkResultError

        original = BenchmarkResultError("original evaluation failure")
        self.scheduler.run_target_server = MagicMock(side_effect=original)
        self.scheduler.stop_target_server = MagicMock(side_effect=RuntimeError("cleanup failed"))

        with self.assertRaises(BenchmarkResultError) as caught:
            self.scheduler.run(np.array([10.0]), self.params_field)

        self.assertIs(caught.exception, original)

    def test_benchmark_cleanup_runs_after_simulator_cleanup_failure(self):
        self.simulator.stop.side_effect = RuntimeError("simulator cleanup failed")

        with self.assertRaisesRegex(RuntimeError, "simulator cleanup failed"):
            self.scheduler.stop_target_server(False)

        self.benchmark.stop.assert_called_once_with(False)


class TestSchedulerRerunBenchmarkOnly(unittest.TestCase):
    """Tests for rerun_benchmark_only: reuse the running simulator, rerun only the benchmark."""

    def setUp(self):
        self.simulator = MagicMock()
        self.benchmark = MagicMock()
        self.benchmark.run_log = "/tmp/benchmark.log"
        self.data_storage = MagicMock()
        self.scheduler = Scheduler(
            simulator=self.simulator,
            benchmark=self.benchmark,
            data_storage=self.data_storage,
        )
        # monitoring_status touches many collaborators; stub it out for these unit tests.
        self.scheduler.monitoring_status = MagicMock()

        self.params = np.array([64.0, 5.0])
        self.params_field = (
            OptimizerConfigField(name="CONCURRENCY", value=64.0, min=1, max=100, dtype="int"),
            OptimizerConfigField(name="REQUESTRATE", value=5.0, min=5.0, max=5.0, dtype="float"),
        )
        self.performance_index = PerformanceIndex(throughput=100.0, generate_speed=100)
        self.benchmark.get_performance_index.return_value = self.performance_index

    @patch("time.time")
    @patch("time.sleep")
    def test_rerun_success_returns_performance_index(self, mock_sleep, mock_time):
        """A successful rerun returns the performance index and records a SUCCESS outcome."""
        from optix.optimizer.outcome import RunStatus

        mock_time.return_value = 1000.0

        result = self.scheduler.rerun_benchmark_only(self.params, self.params_field)

        self.assertIsInstance(result, PerformanceIndex)
        self.assertEqual(result.throughput, 100.0)
        self.assertEqual(self.scheduler.last_outcome.status, RunStatus.SUCCESS)
        self.assertIsNone(self.scheduler.error_info)
        # The live simulator is never stopped; only the benchmark is restarted.
        self.simulator.stop.assert_not_called()
        self.benchmark.run.assert_called_once()

    @patch("time.sleep", return_value=None)
    def test_rerun_three_passes_keeps_service_running_and_uses_only_final_result(self, _):
        self.scheduler = Scheduler(
            simulator=self.simulator,
            benchmark=self.benchmark,
            data_storage=self.data_storage,
            benchmark_run_count=3,
        )
        self.scheduler.monitoring_status = MagicMock()
        phases = []
        self.benchmark.run.side_effect = lambda *args, **kwargs: phases.append(self.scheduler.current_phase)
        measured = PerformanceIndex(throughput=20.0)
        self.benchmark.get_performance_index.side_effect = lambda: (
            measured if self.benchmark.run.call_count == 3 else PerformanceIndex(throughput=999.0)
        )

        result = self.scheduler.rerun_benchmark_only(
            self.params, self.params_field, with_request_rate=False, monitor_service=False
        )

        self.assertEqual(self.benchmark.run.call_count, 3)
        self.benchmark.run.assert_has_calls([call(tuple(self.scheduler.simulate_run_info))] * 3)
        self.simulator.run.assert_not_called()
        self.simulator.stop.assert_not_called()
        self.benchmark.get_performance_index.assert_called_once_with()
        self.assertIs(result, measured)
        self.assertIs(self.scheduler.last_outcome.performance_index, measured)
        self.assertEqual(phases, [EarlyExitPhase.CALIBRATION, EarlyExitPhase.CALIBRATION, EarlyExitPhase.EVALUATION])
        self.assertEqual(self.scheduler.monitoring_status.call_args_list, [call(monitor_service=False)] * 3)

    @patch("time.time")
    @patch("time.sleep")
    def test_rerun_handles_exception_records_failure(self, mock_sleep, mock_time):
        """A runtime error records a FAILED outcome instead of raising."""
        from optix.optimizer.outcome import RunStatus

        mock_time.return_value = 1000.0
        self.benchmark.run.side_effect = RuntimeError("benchmark crashed")

        result = self.scheduler.rerun_benchmark_only(self.params, self.params_field)

        self.assertIsNotNone(self.scheduler.error_info)
        self.assertEqual(self.scheduler.last_outcome.status, RunStatus.FAILED)
        self.assertIsInstance(result, PerformanceIndex)
