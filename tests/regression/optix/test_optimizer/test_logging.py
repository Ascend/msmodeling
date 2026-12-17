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

"""Regression tests for optix structured loguru configuration."""

from __future__ import annotations

from io import StringIO
from math import inf
from pathlib import Path
import subprocess
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from loguru import logger

from optix.config.config import ErrorSeverity, ErrorType, OptimizerConfigField
from optix.failure import (
    EvaluationTimeout,
    ProcessError,
    ProcessFailure,
    ProcessRole,
    capture_process_failure,
    classification_text,
)
from optix.logging import (
    LOG_FORMAT,
    LOG_FORMAT_DEBUG,
    LOG_FORMAT_INFO,
    LogStage,
    configure_logger,
    format_command,
    format_evaluation_failure,
    format_failure_report,
    format_subprocess_start,
    read_log_tail,
    resolve_log_format,
    resolve_log_level,
    set_log_level,
)
from optix.optimizer.agentic.pd_state import WorkflowBudgetExceeded
from optix.optimizer.agentic.validation import classify_failure
from optix.optimizer.errors import ConcurrencySweepError
from optix.optimizer.health_check import ErrorContext, FatalError
from optix.optimizer.scheduler import Scheduler


@pytest.fixture(autouse=True)
def _reset_logger() -> None:
    configure_logger.cache_clear()
    logger.remove()
    yield
    configure_logger.cache_clear()
    logger.remove()


def _capture_logs(**add_kwargs) -> tuple[StringIO, int]:
    buffer = StringIO()
    capture_format = add_kwargs.pop("format", LOG_FORMAT)
    capture_level = add_kwargs.pop("level", "TRACE")
    handler_id = logger.add(buffer, format=capture_format, level=capture_level, **add_kwargs)
    return buffer, handler_id


def test_configure_logger_extra_fields_in_format(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPTIX_LOG_LEVEL", "INFO")
    configure_logger()

    buffer, handler_id = _capture_logs()
    logger.bind(run_id="run-abc", stage=LogStage.INIT.value).info("optimizer starting")
    logger.remove(handler_id)

    output = buffer.getvalue()
    assert "run-abc" in output
    assert LogStage.INIT.value in output
    assert "optimizer starting" in output


def test_optix_log_level_env_overrides_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPTIX_LOG_LEVEL", "warning")
    monkeypatch.setenv("MODELEVALSTATE_LEVEL", "DEBUG")
    assert resolve_log_level() == "WARNING"


def test_contextualize_child_inherits_run_id() -> None:
    buffer, handler_id = _capture_logs()

    with (
        logger.contextualize(run_id="parent-run", stage="-", engine="-"),
        logger.contextualize(stage=LogStage.SEARCH.value),
    ):
        logger.info("search iteration")
    logger.remove(handler_id)

    output = buffer.getvalue()
    assert "parent-run" in output
    assert LogStage.SEARCH.value in output


def test_run_context_propagates_through_global_logger() -> None:
    from tests.regression.optix.test_optimizer.test_pso_optimizer import _make_pso_optimizer

    run_id = "propagate-run-99"
    optimizer = _make_pso_optimizer(n_particles=1, iters=1)
    optimizer.scheduler.run_with_request_rate.side_effect = RuntimeError("bench failed")

    buffer, handler_id = _capture_logs()
    with logger.contextualize(run_id=run_id, engine="vllm", stage=LogStage.INIT.value):
        optimizer.op_func(np.array([[50.0, 25000.0]]))
    logger.remove(handler_id)

    output = buffer.getvalue()
    assert run_id in output
    assert "Evaluation failed, fitness=inf" in output


def test_configure_logger_preserves_custom_sink(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPTIX_LOG_LEVEL", "INFO")

    custom_buffer = StringIO()
    custom_id = logger.add(custom_buffer, format="{message}", level="INFO")

    configure_logger()

    logger.info("custom sink still receives logs")
    custom_output = custom_buffer.getvalue()

    logger.remove(custom_id)
    assert "custom sink still receives logs" in custom_output


def test_set_log_level_preserves_custom_sink(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPTIX_LOG_LEVEL", "INFO")
    configure_logger()

    custom_buffer = StringIO()
    custom_id = logger.add(custom_buffer, format="{message}", level="INFO")
    set_log_level("WARNING")
    logger.warning("custom sink survives set_log_level")
    logger.remove(custom_id)
    assert "custom sink survives set_log_level" in custom_buffer.getvalue()


def test_handle_error_raises_without_logging() -> None:
    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock(), MagicMock())
    error_context = ErrorContext(
        error_type=ErrorType.OUT_OF_MEMORY,
        severity=ErrorSeverity.FATAL,
        message="OOM detected",
    )

    records: list[str] = []

    def _collect(message) -> None:
        records.append(str(message))

    handler_id = logger.add(_collect, level="TRACE")

    with pytest.raises(FatalError, match="OOM detected"):
        scheduler._handle_error(error_context, ProcessRole.SERVICE)

    logger.remove(handler_id)
    assert records == []


def test_op_func_particle_failure_emits_single_warning() -> None:
    from tests.regression.optix.test_optimizer.test_pso_optimizer import _make_pso_optimizer

    optimizer = _make_pso_optimizer(n_particles=1, iters=1)
    optimizer.scheduler.run_with_request_rate.side_effect = RuntimeError("bench failed")

    records: list[tuple[str, str]] = []

    def _sink(message) -> None:
        record = message.record
        records.append((record["level"].name, record["message"]))

    handler_id = logger.add(_sink, level="TRACE")
    result = optimizer.op_func(np.array([[50.0, 25000.0]]))
    logger.remove(handler_id)

    assert result.shape == (1,)
    assert result[0] == inf
    warnings = [message for level, message in records if level == "WARNING"]
    assert len(warnings) == 1
    assert "Evaluation failed, fitness=inf" in warnings[0]
    assert all(level != "ERROR" for level, _ in records)


def test_exception_records_backtrace_in_debug_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPTIX_LOG_LEVEL", "DEBUG")
    configure_logger()

    buffer, handler_id = _capture_logs(diagnose=True, backtrace=True)
    try:
        raise ValueError("optimizer aborted")
    except ValueError:
        logger.exception("Optimizer aborted")
    logger.remove(handler_id)

    output = buffer.getvalue()
    assert "Optimizer aborted" in output
    assert "ValueError" in output
    assert "Traceback" in output or "optimizer aborted" in output


def test_main_logs_unexpected_error_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import patch

    monkeypatch.setenv("OPTIX_LOG_LEVEL", "DEBUG")
    configure_logger()

    buffer, handler_id = _capture_logs(diagnose=True, backtrace=True)
    with patch("optix.optimizer.optimizer._run_optimizer", side_effect=ValueError("boom")):
        from optix.optimizer.optimizer import main

        with pytest.raises(SystemExit) as exc_info:
            main()
    logger.remove(handler_id)

    assert exc_info.value.code == 1
    output = buffer.getvalue()
    assert output.count("Traceback (most recent call last):") == 1
    assert "Optimizer aborted" in output


def test_debug_format_includes_file_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPTIX_LOG_LEVEL", "DEBUG")
    configure_logger()

    buffer, handler_id = _capture_logs(format=LOG_FORMAT_DEBUG)
    logger.debug("debug probe")
    logger.remove(handler_id)

    output = buffer.getvalue()
    assert "test_logging.py:" in output


def test_trace_format_includes_file_line(monkeypatch: pytest.MonkeyPatch) -> None:
    # configure_logger() injects DEFAULT_LOG_EXTRA (run_id/stage/engine) so
    # LOG_FORMAT_DEBUG's ``{extra[run_id]}`` resolves. Without it this test
    # only passed by leaking extra state from a prior test's configure_logger()
    # call — running it in isolation (or first under xdist) raised KeyError.
    monkeypatch.setenv("OPTIX_LOG_LEVEL", "DEBUG")
    configure_logger()
    buffer, handler_id = _capture_logs(format=LOG_FORMAT_DEBUG, level="TRACE")
    logger.trace("trace probe")
    logger.remove(handler_id)

    output = buffer.getvalue()
    assert "test_logging.py:" in output


def test_info_format_omits_file_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPTIX_LOG_LEVEL", "INFO")
    configure_logger()

    buffer, handler_id = _capture_logs(format=LOG_FORMAT_INFO)
    logger.bind(run_id="run-xyz", stage=LogStage.INIT.value).info("info probe")
    logger.remove(handler_id)

    output = buffer.getvalue()
    assert "info probe" in output
    assert "test_logging.py:" not in output


def test_resolve_log_format_debug_and_trace() -> None:
    assert resolve_log_format("DEBUG") == LOG_FORMAT_DEBUG
    assert resolve_log_format("trace") == LOG_FORMAT_DEBUG
    assert resolve_log_format("INFO") == LOG_FORMAT_INFO


def test_format_subprocess_start_multiline_readable() -> None:
    command = ["/usr/bin/vllm", "serve", "model_path", "--port", "8080"]
    log_path = "/tmp/ms_serviceparam_optimizer__abc"
    message = format_subprocess_start(command, log_path, pid=12345)

    assert message.startswith("Starting service subprocess")
    assert "  command: /usr/bin/vllm serve model_path --port 8080" in message
    assert f"  log: {log_path}" in message
    assert "  pid: 12345" in message


def test_format_command_uses_shlex_join() -> None:
    command = ["echo", "hello world"]
    assert format_command(command) == "echo 'hello world'"


def test_process_failure_renders_its_evidence_once() -> None:
    failure = ProcessFailure(
        role=ProcessRole.SERVICE,
        command=("vllm", "serve", "model_path"),
        log_path="/tmp/run.log",
        log_tail="error: port bind failed",
        exit_code=1,
        note="port already bound",
    )
    message = str(failure)

    assert message.startswith("Service subprocess failed (exit=1)")
    assert message.count("vllm serve model_path") == 1
    assert "  log: /tmp/run.log" in message
    assert "  log tail:" in message
    assert "    error: port bind failed" in message
    assert "  note: port already bound" in message
    assert "  hint:" not in message


def test_process_failure_does_not_report_a_clean_exit_code() -> None:
    """A process that exited cleanly gives no evidence of how it failed."""
    target = MagicMock()
    target.command = ["ais_bench", "--concurrency", "16"]
    target.process.returncode = 0

    failure = capture_process_failure(target, ProcessRole.BENCHMARK)

    assert failure is not None
    assert str(failure).startswith("Benchmark subprocess failed (exit=?)")
    assert "(exit=0)" not in str(failure)


def test_read_log_tail_returns_last_lines(tmp_path: Path) -> None:
    log_file = tmp_path / "run.log"
    log_file.write_text("line1\nline2\nline3\n", encoding="utf-8")

    tail = read_log_tail(log_file, lines=2)

    assert tail == "line2\nline3"


def test_read_log_tail_large_file(tmp_path: Path) -> None:
    log_file = tmp_path / "large.log"
    with log_file.open("w", encoding="utf-8") as handle:
        for i in range(50_000):
            handle.write(f"line{i}\n")

    tail = read_log_tail(log_file, lines=2)

    assert tail == "line49998\nline49999"


def test_op_func_emits_warning_on_scheduler_internal_failure() -> None:
    from unittest.mock import patch

    from tests.regression.optix.test_optimizer.test_pso_optimizer import _make_pso_optimizer

    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    scheduler.run_target_server = MagicMock(side_effect=RuntimeError("bench down"))

    optimizer = _make_pso_optimizer(scheduler=scheduler, n_particles=1, iters=1)
    params = np.array([50.0, 25000.0])
    fields = optimizer.target_field

    records: list[tuple[str, str]] = []

    def _sink(message) -> None:
        record = message.record
        records.append((record["level"].name, record["message"]))

    handler_id = logger.add(_sink, level="TRACE")
    with patch("optix.optimizer.scheduler.map_param_with_value") as mock_map:
        mock_map.return_value = fields
        result = optimizer.op_func(np.array([params]))
    logger.remove(handler_id)

    assert result.shape == (1,)
    assert result[0] == inf
    warnings = [message for level, message in records if level == "WARNING"]
    assert len(warnings) == 1
    assert "Evaluation failed, fitness=inf" in warnings[0]
    assert "bench down" in warnings[0]
    assert all(level != "ERROR" for level, _ in records)


def test_op_func_reraises_optimizer_error() -> None:
    from unittest.mock import patch

    from optix.optimizer.errors import BenchmarkResultError
    from tests.regression.optix.test_optimizer.test_pso_optimizer import _make_pso_optimizer

    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    scheduler.run = MagicMock(
        side_effect=BenchmarkResultError("csv not unique"),
    )

    optimizer = _make_pso_optimizer(
        scheduler=scheduler,
        n_particles=1,
        iters=1,
        use_request_rate_calibration=False,
    )
    params = np.array([50.0, 25000.0])

    with patch("optix.optimizer.scheduler.map_param_with_value") as mock_map:
        mock_map.return_value = optimizer.target_field
        with pytest.raises(BenchmarkResultError, match="not unique"):
            optimizer.op_func(np.array([params]))


def test_validate_benchmark_policy_missing_executable() -> None:
    from unittest.mock import patch

    from optix.optimizer.errors import BenchmarkUnavailableError
    from optix.optimizer.register import DEFAULT_BENCHMARK_POLICY, register_ori_functions, validate_benchmark_policy

    register_ori_functions()
    with patch("optix.optimizer.register.shutil.which", return_value=None):
        with pytest.raises(BenchmarkUnavailableError, match="-b ais_bench") as exc_info:
            validate_benchmark_policy("ais_bench")
    assert f"default -b is {DEFAULT_BENCHMARK_POLICY}" in str(exc_info.value)


def test_validate_simulator_policy_missing_vllm() -> None:
    from unittest.mock import patch

    from optix.optimizer.errors import SimulatorUnavailableError
    from optix.optimizer.register import DEFAULT_SIMULATOR_POLICY, register_ori_functions, validate_simulator_policy

    register_ori_functions()
    with patch("optix.optimizer.register.shutil.which", return_value=None):
        with pytest.raises(SimulatorUnavailableError, match="-e vllm") as exc_info:
            validate_simulator_policy("vllm")
    assert f"default -e is {DEFAULT_SIMULATOR_POLICY}" in str(exc_info.value)


def test_validate_custom_benchmark_with_required_executable() -> None:
    from unittest.mock import patch

    from optix.optimizer.errors import BenchmarkUnavailableError
    from optix.optimizer.interfaces.benchmark import BenchmarkInterface
    from optix.optimizer.register import benchmarks, register_benchmarks, validate_benchmark_policy

    class CustomBench(BenchmarkInterface):
        required_executable = "custom_bench_tool"

        def update_command(self) -> None:
            pass

        def get_performance_index(self):
            from optix.config.config import PerformanceIndex

            return PerformanceIndex()

    policy = "_test_custom_bench_policy"
    register_benchmarks(policy, CustomBench)
    try:
        with patch("optix.optimizer.register.shutil.which", return_value=None):
            with pytest.raises(BenchmarkUnavailableError, match="-b " + policy):
                validate_benchmark_policy(policy)
    finally:
        benchmarks.pop(policy, None)


def test_validate_policy_skips_when_required_executable_none() -> None:
    from unittest.mock import patch

    from optix.optimizer.interfaces.benchmark import BenchmarkInterface
    from optix.optimizer.register import benchmarks, register_benchmarks, validate_benchmark_policy

    class NoExecBench(BenchmarkInterface):
        required_executable = None

        def update_command(self) -> None:
            pass

        def get_performance_index(self):
            from optix.config.config import PerformanceIndex

            return PerformanceIndex()

    policy = "_test_no_exec_bench_policy"
    register_benchmarks(policy, NoExecBench)
    try:
        with patch("optix.optimizer.register.shutil.which", return_value=None) as mock_which:
            validate_benchmark_policy(policy)
            mock_which.assert_not_called()
    finally:
        benchmarks.pop(policy, None)


def test_main_domain_error_preserves_run_id_and_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path
    from unittest.mock import patch

    from optix.optimizer.errors import ConfigFileNotFoundError

    monkeypatch.setenv("OPTIX_LOG_LEVEL", "INFO")
    configure_logger()

    buffer, handler_id = _capture_logs(format=LOG_FORMAT_INFO)
    missing = Path("/tmp/optix-missing-config.toml")
    with patch(
        "optix.optimizer.register.register_ori_functions",
        side_effect=ConfigFileNotFoundError(missing),
    ):
        from optix.optimizer.optimizer import main

        with pytest.raises(SystemExit) as exc_info:
            main()
    logger.remove(handler_id)

    assert exc_info.value.code == 1
    output = buffer.getvalue()
    assert " | - | " not in output.split("Custom config file not found")[0][-40:]
    assert LogStage.INIT.value in output
    assert "Custom config file not found" in output
    run_id_match = [part for part in output.split(" | ") if len(part) == 8 and part.isalnum()]
    assert run_id_match, f"expected 8-char run_id in log output: {output!r}"


def test_baseline_run_error_message_structure() -> None:
    import subprocess
    from unittest.mock import MagicMock

    from optix.optimizer.errors import BaselineRunError

    scheduler = MagicMock()
    scheduler.simulator.command = ["vllm", "serve", "model_path"]
    scheduler.simulator.run_log = "/tmp/ms_serviceparam_optimizer__nvppydc"
    scheduler.simulator.process.returncode = 1
    scheduler.simulator.get_last_log = MagicMock(return_value="bind failed on port")
    scheduler.error_info = subprocess.SubprocessError("subprocess failed")

    err = BaselineRunError.from_scheduler(scheduler)
    message = str(err)

    assert "exit=1" in message
    assert "  log: /tmp/ms_serviceparam_optimizer__nvppydc" in message
    assert "vllm serve model_path" in message
    assert "  log tail:" in message
    assert "bind failed on port" in message
    assert "Failed in run simulator" not in message
    assert "Failed to start the default service" not in message


def test_baseline_run_error_reuses_a_captured_failure() -> None:
    from unittest.mock import MagicMock

    from optix.failure import ProcessError
    from optix.optimizer.errors import BaselineRunError

    scheduler = MagicMock()
    scheduler.simulator.command = ["vllm", "serve", "model_path"]
    scheduler.simulator.run_log = "/tmp/run.log"
    scheduler.simulator.process.returncode = 2
    failure = capture_process_failure(scheduler.simulator, ProcessRole.SERVICE)
    scheduler.error_info = ProcessError(failure)
    scheduler.simulator.get_last_log.reset_mock()

    err = BaselineRunError.from_scheduler(scheduler)
    message = str(err)

    assert message.startswith("Service subprocess failed (exit=2)")
    assert "  log: /tmp/run.log" in message
    # The failure is captured where it is raised, so reporting it reads nothing new.
    scheduler.simulator.get_last_log.assert_not_called()


def test_format_evaluation_failure_reads_tail_before_stop() -> None:
    from unittest.mock import MagicMock

    from optix.logging import format_evaluation_failure

    simulator = MagicMock()
    simulator.command = ["vllm", "serve", "model_path", "--port", "port"]
    simulator.run_log = "/tmp/ms_serviceparam_optimizer__abc"
    simulator.process.returncode = 2
    simulator.get_last_log.return_value = "vllm serve: error: invalid int value: 'port'"

    scheduler = MagicMock()
    scheduler.simulator = simulator

    message = format_evaluation_failure(
        scheduler,
        ProcessError(capture_process_failure(simulator, ProcessRole.SERVICE)),
    )

    assert "invalid int value: 'port'" in message
    assert "  log tail:" in message
    simulator.get_last_log.assert_called_once_with(10)


def test_main_domain_error_logs_message_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path
    from unittest.mock import patch

    from optix.optimizer.errors import ConfigFileNotFoundError

    monkeypatch.setenv("OPTIX_LOG_LEVEL", "DEBUG")
    configure_logger()

    buffer, handler_id = _capture_logs(diagnose=True, backtrace=True)
    missing = Path("/tmp/optix-missing-config.toml")
    with patch("optix.optimizer.optimizer._run_optimizer", side_effect=ConfigFileNotFoundError(missing)):
        from optix.optimizer.optimizer import main

        with pytest.raises(SystemExit) as exc_info:
            main()
    logger.remove(handler_id)

    assert exc_info.value.code == 1
    output = buffer.getvalue()
    assert "Custom config file not found" in output
    assert "Traceback (most recent call last):" not in output


def test_format_evaluation_failure_reports_the_raised_benchmark_process(tmp_path: Path) -> None:
    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    scheduler.benchmark.command = ["ais_bench", "--concurrency", "16"]
    scheduler.benchmark.run_log = tmp_path / "benchmark.log"
    scheduler.benchmark.process.returncode = 2
    scheduler.benchmark.get_last_log.return_value = "benchmark: invalid request"
    scheduler.simulator.get_last_log.return_value = "service ready"
    error = ProcessError(capture_process_failure(scheduler.benchmark, ProcessRole.BENCHMARK))

    message = format_evaluation_failure(scheduler, error, fallback_role=ProcessRole.SERVICE)

    assert message.startswith("Benchmark subprocess failed (exit=2)")
    assert "command: ais_bench --concurrency 16" in message
    assert f"log: {scheduler.benchmark.run_log}" in message
    assert "benchmark: invalid request" in message
    assert "service ready" not in message
    scheduler.simulator.get_last_log.assert_not_called()
    scheduler.benchmark.get_last_log.assert_called_once_with(10)


def test_format_evaluation_failure_labels_the_service_by_default(tmp_path: Path) -> None:
    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    scheduler.simulator.command = ["vllm", "serve", "model"]
    scheduler.simulator.run_log = tmp_path / "service.log"
    scheduler.simulator.process.returncode = 1
    scheduler.simulator.get_last_log.return_value = "service: port bind failed"
    scheduler.benchmark.get_last_log.return_value = "benchmark: ready"

    error = subprocess.SubprocessError("service stalled")
    message = format_evaluation_failure(scheduler, error)

    assert message.startswith("Service subprocess failed (exit=1)")
    assert "command: vllm serve model" in message
    assert "service: port bind failed" in message
    assert "benchmark: ready" not in message
    scheduler.benchmark.get_last_log.assert_not_called()


def test_semantic_timeouts_are_not_reported_as_a_process_failure(tmp_path: Path) -> None:
    """A timeout that says nothing about process liveness must not name a process.

    ``TimeoutError`` is also raised for request drain and PD workflow budgets; reading
    those as "the process the caller was watching died" sends the reader to a healthy log.
    """
    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    scheduler.simulator.command = ["vllm", "serve", "model"]
    scheduler.simulator.run_log = tmp_path / "service.log"
    scheduler.simulator.process.returncode = 1
    scheduler.simulator.get_last_log.return_value = "service: healthy"
    scheduler.benchmark.command = ["ais_bench", "--concurrency", "16"]
    scheduler.benchmark.run_log = tmp_path / "benchmark.log"
    scheduler.benchmark.get_last_log.return_value = "benchmark: still running fine"

    for error in (
        TimeoutError("Service requests did not drain after benchmark early exit"),
        WorkflowBudgetExceeded("PD workflow time budget exhausted"),
    ):
        message = format_evaluation_failure(scheduler, error, fallback_role=ProcessRole.BENCHMARK)

        assert message == str(error)
        assert "subprocess failed" not in message
    scheduler.simulator.get_last_log.assert_not_called()
    scheduler.benchmark.get_last_log.assert_not_called()


def test_evaluation_timeout_points_at_both_logs_without_naming_a_culprit(tmp_path: Path) -> None:
    """A healthy service plus a slow benchmark must not be reported as a service failure."""
    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    scheduler.simulator.run_log = tmp_path / "service.log"
    scheduler.simulator.get_last_log.return_value = "service: serving requests"
    scheduler.benchmark.run_log = tmp_path / "benchmark.log"
    scheduler.benchmark.get_last_log.return_value = "benchmark: 3/1000 requests done"
    error = EvaluationTimeout(
        "service and benchmark did not finish within 3600s",
        (ProcessRole.SERVICE, scheduler.simulator),
        (ProcessRole.BENCHMARK, scheduler.benchmark),
    )

    message = format_evaluation_failure(scheduler, error, fallback_role=ProcessRole.SERVICE)

    assert "subprocess failed" not in message
    assert "did not finish within 3600s" in message
    assert f"service log: {scheduler.simulator.run_log}" in message
    assert f"benchmark log: {scheduler.benchmark.run_log}" in message
    assert "service: serving requests" in message
    assert "benchmark: 3/1000 requests done" in message


def test_classification_text_keeps_a_timeout_away_from_its_watched_logs(tmp_path: Path) -> None:
    """A stale line in a still-running process's log must not become the timeout's cause."""
    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    scheduler.simulator.run_log = tmp_path / "service.log"
    scheduler.simulator.get_last_log.return_value = "NPU out of memory"
    scheduler.benchmark.run_log = tmp_path / "benchmark.log"
    scheduler.benchmark.get_last_log.return_value = "benchmark: 3/1000 requests done"
    error = EvaluationTimeout(
        "service and benchmark did not finish within 3600s",
        (ProcessRole.SERVICE, scheduler.simulator),
        (ProcessRole.BENCHMARK, scheduler.benchmark),
    )

    text = classification_text(error)

    assert "out of memory" not in text
    assert "requests done" not in text
    assert "did not finish within 3600s" in text
    # The report still carries the evidence.
    assert "NPU out of memory" in str(error)
    classified = classify_failure(text) or {}
    assert (classified["category"], classified["sub_category"]) == ("benchmark", "timeout")
    assert classified["suggested_action"] == "retry"


def test_classification_text_reads_a_wrapped_timeout_and_leaves_other_errors_alone(tmp_path: Path) -> None:
    """A sweep wraps the timeout's text; a process that did fail keeps its own tail."""
    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    scheduler.simulator.command = ["vllm", "serve", "model"]
    scheduler.simulator.run_log = tmp_path / "service.log"
    scheduler.simulator.process.returncode = 1
    scheduler.simulator.get_last_log.return_value = "service: out of memory"
    timeout = EvaluationTimeout("benchmark did not finish within 3600s", (ProcessRole.BENCHMARK, scheduler.benchmark))

    try:
        raise timeout
    except EvaluationTimeout as exc:
        wrapped = ConcurrencySweepError(str(exc), [])
        wrapped.__cause__ = exc

    assert classification_text(wrapped) == timeout.classification_text()
    failed = ProcessError(capture_process_failure(scheduler.simulator, ProcessRole.SERVICE))
    assert classification_text(failed) == str(failed)
    assert "service: out of memory" in classification_text(failed)
    assert classification_text("concurrency sweep produced no successful level") == (
        "concurrency sweep produced no successful level"
    )


def test_format_evaluation_failure_prefers_the_raised_role_over_the_fallback(tmp_path: Path) -> None:
    """A service crash observed from a benchmark-only loop keeps its own attribution."""
    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    scheduler.simulator.command = ["vllm", "serve", "model"]
    scheduler.simulator.run_log = tmp_path / "service.log"
    scheduler.simulator.process.returncode = 1
    scheduler.simulator.get_last_log.return_value = "service: out of memory"
    failure = capture_process_failure(scheduler.simulator, ProcessRole.SERVICE)

    message = format_evaluation_failure(scheduler, ProcessError(failure), fallback_role=ProcessRole.BENCHMARK)

    assert message.startswith("Service subprocess failed (exit=1)")
    assert "service: out of memory" in message
    scheduler.benchmark.get_last_log.assert_not_called()


def test_format_evaluation_failure_ignores_a_bare_labelled_message() -> None:
    """Only a captured failure attributes a process; a formatted string is just text."""
    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    error = subprocess.SubprocessError("Service subprocess failed (exit=1)\n  command: vllm serve model")

    assert format_evaluation_failure(scheduler, error) != str(error)
    assert format_evaluation_failure(scheduler, RuntimeError("boom")) == "boom"


def test_rerun_benchmark_failure_names_the_benchmark_process(tmp_path: Path) -> None:
    from optix.config.config import OptimizerConfigField
    from optix.optimizer.outcome import RunStatus

    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    scheduler.benchmark.command = ["ais_bench", "--concurrency", "16"]
    scheduler.benchmark.run_log = tmp_path / "benchmark.log"
    scheduler.benchmark.run_log.write_text("loading\nbenchmark: invalid request\n", encoding="utf-8")
    scheduler.benchmark.process.returncode = 2
    scheduler.benchmark.get_last_log.return_value = "loading\nbenchmark: invalid request"
    scheduler.benchmark.run.side_effect = ProcessError(
        capture_process_failure(scheduler.benchmark, ProcessRole.BENCHMARK)
    )
    scheduler.simulator.get_last_log.return_value = "service ready"
    scheduler.current_back_path = "/tmp/back_up/refine_001"
    fields = (OptimizerConfigField(name="CONCURRENCY", min=1, max=100, dtype="int"),)

    buffer, handler = _capture_logs(format="{message}", level="ERROR")
    try:
        scheduler.rerun_benchmark_only(np.array([16.0]), fields, monitor_service=False)
    finally:
        logger.remove(handler)

    message = buffer.getvalue()
    assert message.startswith("Benchmark subprocess failed (exit=2)")
    assert "command: ais_bench --concurrency 16" in message
    assert f"log: {scheduler.benchmark.run_log}" in message
    assert "benchmark: invalid request" in message
    assert "stage: benchmark-only rerun" in message
    assert "'CONCURRENCY': 16" in message
    assert "bak path: /tmp/back_up/refine_001" in message
    assert "service ready" not in message
    assert scheduler.last_outcome.status == RunStatus.FAILED


def test_fine_tune_benchmark_failure_logs_before_saving_the_result(tmp_path: Path) -> None:
    from tests.regression.optix.test_optimizer.test_pso_optimizer import _make_pso_optimizer

    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    optimizer = _make_pso_optimizer(scheduler=scheduler, fine_tune=MagicMock(), max_fine_tune=3)
    optimizer.fine_tune.fine_tune_mode = "mixed"
    fields = optimizer.target_field
    fields[0].value, fields[1].value = 16, 2000
    optimizer.fine_tune.fine_tune_with_concurrency_and_request_rate.return_value = fields
    scheduler.benchmark.command = ["ais_bench", "--concurrency", "16"]
    scheduler.benchmark.run_log = tmp_path / "benchmark.log"
    scheduler.benchmark.run_log.write_text("loading\nbenchmark: invalid request\n", encoding="utf-8")
    scheduler.benchmark.process.returncode = 2
    scheduler.benchmark.get_last_log.return_value = "loading\nbenchmark: invalid request"
    scheduler.simulator.run_log = tmp_path / "service.log"
    scheduler.simulator.get_last_log.return_value = "service ready"

    buffer, handler = _capture_logs(format="{message}", level="ERROR")

    def save(**kwargs):
        assert kwargs == {"fitness": inf, "stop_service": False}
        # The diagnostics must be readable before cleanup removes the logs.
        assert "benchmark: invalid request" in buffer.getvalue()

    scheduler.save_result = MagicMock(side_effect=save)
    try:
        with patch.object(
            scheduler,
            "run_benchmark_only",
            side_effect=ProcessError(capture_process_failure(scheduler.benchmark, ProcessRole.BENCHMARK)),
        ):
            optimizer._fine_tune_from_candidate(
                np.array([10.0, 1000.0]),
                None,
                [inf],
                [np.array([1.0, 1.0])],
                [None],
            )
    finally:
        logger.remove(handler)

    message = buffer.getvalue()
    assert message.startswith("Benchmark subprocess failed (exit=2)")
    assert "command: ais_bench --concurrency 16" in message
    assert f"log: {scheduler.benchmark.run_log}" in message
    assert "benchmark: invalid request" in message
    assert "stage: fine-tune benchmark" in message
    assert "'max_batch_size': 16" in message
    assert "'max_prefill_token': 2000" in message
    assert "service ready" not in message
    assert "Service subprocess failed" not in message
    assert scheduler.save_result.call_count == 1


def test_service_failure_during_benchmark_rerun_is_attributed_to_the_service(tmp_path: Path) -> None:
    """The benchmark-only loop watches both processes; a dead service stays a service failure."""
    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    scheduler.simulator.command = ["vllm", "serve", "model"]
    scheduler.simulator.run_log = tmp_path / "service.log"
    scheduler.simulator.run_log.write_text("loading\nRuntimeError: NPU out of memory\n", encoding="utf-8")
    scheduler.simulator.process.returncode = 1
    scheduler.simulator.get_last_log.return_value = "RuntimeError: NPU out of memory"
    scheduler.benchmark.command = ["ais_bench", "--concurrency", "16"]
    scheduler.benchmark.get_last_log.return_value = "benchmark: running"
    unhealthy = MagicMock()
    unhealthy.is_healthy = False
    unhealthy.error_context = ErrorContext(
        error_type=ErrorType.OUT_OF_MEMORY,
        severity=ErrorSeverity.FATAL,
        message="Detected OutOfMemory in logs",
    )
    scheduler.service_checks = MagicMock()
    scheduler.service_checks.run.return_value = unhealthy
    fields = (OptimizerConfigField(name="CONCURRENCY", min=1, max=100, dtype="int"),)

    buffer, handler = _capture_logs(format="{message}", level="ERROR")
    try:
        scheduler.rerun_benchmark_only(np.array([16.0]), fields, monitor_service=True)
    finally:
        logger.remove(handler)

    message = buffer.getvalue()
    assert "Service subprocess failed (exit=1)" in message
    assert "Benchmark subprocess failed" not in message
    # The evidence block and the diagnosis that raised it both survive, once each.
    assert "NPU out of memory" in message
    assert message.count("Detected OutOfMemory in logs") == 1
    assert "benchmark: running" not in message


def test_plain_exception_is_not_reported_as_a_subprocess_failure() -> None:
    """Only a captured process failure may claim a subprocess died."""
    scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock())
    scheduler.benchmark.run.side_effect = ValueError("benchmark config rejected")
    fields = (OptimizerConfigField(name="CONCURRENCY", min=1, max=100, dtype="int"),)

    buffer, handler = _capture_logs(format="{message}", level="ERROR")
    try:
        scheduler.rerun_benchmark_only(np.array([16.0]), fields, monitor_service=False)
    finally:
        logger.remove(handler)

    message = buffer.getvalue()
    assert "benchmark config rejected" in message
    assert "subprocess failed" not in message


def test_failure_report_prints_the_reason_once() -> None:
    report = format_failure_report(
        "benchmark config rejected",
        stage="fine-tune benchmark",
        params={"CONCURRENCY": 16},
        artifacts=(("benchmark log", "/tmp/bench.log"), ("bak path", None)),
        reason="benchmark config rejected",
    )

    assert report.count("benchmark config rejected") == 1
    assert "stage: fine-tune benchmark" in report
    assert "benchmark log: /tmp/bench.log" in report
    assert "bak path" not in report


def test_failure_report_keeps_a_reason_the_headline_does_not_carry() -> None:
    report = format_failure_report(
        "Service subprocess failed (exit=1)",
        stage="benchmark-only rerun",
        reason="Detected OutOfMemory in logs",
    )

    assert "reason: Detected OutOfMemory in logs" in report
