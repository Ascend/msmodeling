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
"""Run isolation, endpoint discovery and benchmark-only lifecycle regressions."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from optix.config.config import BenchmarkEarlyExitConfig, DataStorageConfig, OptimizerConfigField, PerformanceIndex
from optix.optimizer.early_exit import EarlyExitDecision, EarlyExitTriggered, VllmMetricsClient, VllmMetricsSnapshot
from optix.optimizer.early_exit_context import metrics_endpoint, reference_scope, safe_metrics_url
from optix.optimizer.optimizer import PSOOptimizer
from optix.optimizer.outcome import RunStatus
from optix.optimizer.performance_tunner import PerformanceTuner
from optix.optimizer.scheduler import Scheduler
from optix.optimizer.store import DataStorage


@pytest.mark.parametrize(
    "engine,source",
    [
        ("vllm", "derived_single_vllm"),
        ("multihost_infer", "derived_multihost_master"),
        ("vllm_pd", "derived_pd_proxy"),
    ],
)
def test_discover_service_metrics(engine, source):
    sim = SimpleNamespace(base_url="https://example.org:8443/v1/chat/completions?secret=x")
    assert metrics_endpoint(engine, "", sim, SimpleNamespace()) == ("https://example.org:8443/metrics", source)
    assert metrics_endpoint(engine, "http://metrics:9999/custom", sim, None) == (
        "http://metrics:9999/custom",
        "explicit_config",
    )


def test_external_pd_bound_proxy_and_unsupported_engine():
    external = SimpleNamespace(config=SimpleNamespace(command=SimpleNamespace(host="external", port="9001")))
    assert metrics_endpoint("vllm_pd", "", None, external) == ("http://external:9001/metrics", "derived_pd_proxy")
    bench = SimpleNamespace(_service_endpoint={"host": "::1", "port": 9000})
    assert metrics_endpoint("vllm_pd", "", None, bench) == ("http://[::1]:9000/metrics", "derived_pd_proxy")
    assert metrics_endpoint("mindie", "http://metrics/metrics", None, bench) == (None, None)
    assert metrics_endpoint("vllm_pd", "", None, None) == (None, None)
    assert (
        safe_metrics_url("https://user:password@host:8443/metrics?token=secret#fragment") == "https://host:8443/metrics"
    )


def test_scope_ignores_tuned_values_but_isolates_workload_resource_and_slo():
    sim = SimpleNamespace(config={"command": {"max_num_seqs": 8}, "resources": {"cards": 8}})
    bench = SimpleNamespace(config={"command": {"max_concurrency": 8, "request_rate": 4, "num_prompts": 100}})
    fields = [OptimizerConfigField(name="MAX_NUM_SEQS", config_position="command.max_num_seqs")]
    tuner = PerformanceTuner()

    def signature():
        return reference_scope("vllm", sim, bench, fields, tuner, "vllm_v1")

    original = signature()
    sim.config["command"]["max_num_seqs"] = 16
    bench.config["command"].update(max_concurrency=16, request_rate=8)
    assert signature() == original
    bench.config["command"]["num_prompts"] = 200
    assert signature() != original
    bench.config["command"]["num_prompts"] = 100
    sim.config["resources"]["cards"] = 16
    assert signature() != original
    sim.config["resources"]["cards"] = 8
    tuner.ttft_slo *= 2
    assert signature() != original


def test_reference_excludes_other_runs_scopes_partial_and_slo_failures(tmp_path):
    with patch("optix.optimizer.store.get_settings") as config:
        config.return_value.benchmark_early_exit.enabled = True
        storage = DataStorage(DataStorageConfig(store_dir=tmp_path))
    storage.reference_scope_id = "A"
    settings = SimpleNamespace(ttft_penalty=1, tpot_penalty=1, ttft_slo=1, tpot_slo=1, success_rate_slo=1)

    def save(case, fitness, **overrides):
        values = dict(
            case_id=case,
            generate_speed=100,
            time_to_first_token=0.1,
            time_per_output_token=0.1,
            success_rate=1,
            metrics_window_generate_speed=90,
            metrics_window_time_to_first_token=0.1,
            metrics_window_time_per_output_token=0.1,
            metrics_window_success_rate=1,
            optimization_run_id=storage.optimization_run_id,
            reference_scope_id="A",
        )
        values.update(overrides)
        storage.save(PerformanceIndex(**values), (), fitness=fitness)

    save("complete", 10)
    save("different-run", 1, optimization_run_id="old")
    save("different-scope", 1, reference_scope_id="B")
    save("partial", 1, early_exit=True, usable_as_best=False)
    save("slo-failure", 1, time_to_first_token=2)
    with patch("optix.optimizer.store.get_settings", return_value=settings):
        assert storage.get_reference_performance_index().case_id == "complete"
        save("better-top-k", 5)
        assert storage.get_reference_performance_index().case_id == "better-top-k"
        storage.reference_scope_id = "missing"
        assert storage.get_reference_performance_index() is None


def test_incomplete_proxy_usage_invalidates_window():
    before = VllmMetricsSnapshot(timestamp=0, output_tokens=0, incomplete_requests=0)
    after = VllmMetricsSnapshot(timestamp=10, output_tokens=100, incomplete_requests=1)
    assert after.performance_since(before).generate_speed is None
    client = VllmMetricsClient(fetch_metrics=lambda: "output_tokens_total 123\nmetrics_incomplete_requests_total 2\n")
    assert client.snapshot().output_tokens == 123
    assert client.snapshot().incomplete_requests == 2


def make_scheduler(config):
    settings = SimpleNamespace(benchmark_early_exit=config, wait_start_time=1)
    with patch("optix.optimizer.scheduler.get_settings", return_value=settings):
        scheduler = Scheduler(MagicMock(), MagicMock(), MagicMock(), engine="vllm_pd")
    scheduler.benchmark.process.poll.return_value = -9
    scheduler.early_exit_controller = MagicMock(warmup_result=None)
    scheduler.early_exit_controller.metrics_client.snapshot.return_value = VllmMetricsSnapshot(
        timestamp=1, running_requests=0, waiting_requests=0
    )
    scheduler.monitoring_status = MagicMock()
    return scheduler, settings


def test_first_pd_deployment_refreshes_metrics_auth_endpoint_and_scope(tmp_path):
    config = BenchmarkEarlyExitConfig(enabled=True, apply_to_pso=True)
    scheduler, settings = make_scheduler(config)
    scheduler.early_exit_controller = None
    scheduler.simulator = SimpleNamespace(base_url="http://proxy:8000", config={"groups": []})
    scheduler.data_storage = DataStorage(DataStorageConfig(store_dir=tmp_path))
    scheduler.early_exit_fitness_evaluator = PerformanceTuner()
    scheduler.simulate_run_info = ()
    scheduler.retry_number = 1

    def deploy(*_):
        scheduler.simulator.base_url = "http://proxy:19000"
        scheduler.simulator._early_exit_control_token = "test-runtime-token"
        scheduler.simulator.config["groups"] = [{"cards": 16}]

    def benchmark(*_):
        client = scheduler.early_exit_controller.metrics_client
        assert client.metrics_url == "http://proxy:19000/metrics"
        assert client.bearer_token == "test-runtime-token"
        assert scheduler.data_storage.reference_scope_id == reference_scope(
            "vllm_pd",
            scheduler.simulator,
            scheduler.benchmark,
            (),
            scheduler.early_exit_fitness_evaluator,
            "pd_proxy_v1",
        )

    scheduler.run_simulate = MagicMock(side_effect=deploy)
    scheduler.benchmark.run.side_effect = benchmark
    with (
        patch("optix.optimizer.scheduler.get_settings", return_value=settings),
        patch("time.sleep"),
    ):
        scheduler._configure_early_exit_controller()
        assert scheduler.early_exit_controller.metrics_client.bearer_token is None
        previous_scope = scheduler.data_storage.reference_scope_id
        scheduler.run_target_server(np.array([]), ())
    assert scheduler.data_storage.reference_scope_id != previous_scope
    scheduler.benchmark.run.assert_called_once()


@pytest.mark.parametrize("method", ["run_benchmark_only", "rerun_benchmark_only"])
def test_early_exit_stops_only_benchmark_and_confirms_drain(method):
    config = BenchmarkEarlyExitConfig(enabled=True, apply_to_fine_tune=True)
    scheduler, settings = make_scheduler(config)
    decision = EarlyExitDecision(True, True, "bad windows", PerformanceIndex(early_exit=True, usable_as_best=False))
    scheduler.monitoring_status.side_effect = EarlyExitTriggered(decision)
    with patch("optix.optimizer.scheduler.get_settings", return_value=settings), patch("time.sleep"):
        result = getattr(scheduler, method)(np.array([]), (), monitor_service=False)
    assert scheduler.last_outcome.status == RunStatus.SUCCESS
    assert result.early_exit and not result.usable_as_best
    assert result.request_drain_status == "drained"
    scheduler.simulator.stop.assert_not_called()
    scheduler.early_exit_controller.reset.assert_called()


@pytest.mark.parametrize("notifier_state", ["success", "raises", "missing", "unattributed"])
def test_early_exit_records_proxy_cancellation_attribution(notifier_state):
    scheduler, settings = make_scheduler(BenchmarkEarlyExitConfig(enabled=True, apply_to_fine_tune=True))
    scheduler.simulator.notify_benchmark_early_exit.return_value = notifier_state == "success"
    if notifier_state == "missing":
        scheduler.simulator.notify_benchmark_early_exit = None
    elif notifier_state == "raises":
        scheduler.simulator.notify_benchmark_early_exit.side_effect = RuntimeError("control unavailable")
    decision = EarlyExitDecision(True, True, "bad", PerformanceIndex(early_exit=True, usable_as_best=False))
    scheduler.monitoring_status.side_effect = EarlyExitTriggered(decision)
    with patch("optix.optimizer.scheduler.get_settings", return_value=settings), patch("time.sleep"):
        result = scheduler.run_benchmark_only(np.array([]), (), monitor_service=False)
    assert result.cancelled_by_early_exit is (notifier_state == "success")
    assert result.request_drain_status == "drained"
    assert not result.usable_as_best
    scheduler.benchmark.stop.assert_called_with(False)
    scheduler.simulator.stop.assert_not_called()


def test_unconfirmed_drain_marks_failure_and_blocks_reuse():
    config = BenchmarkEarlyExitConfig(enabled=True, apply_to_fine_tune=True, request_drain_timeout_seconds=0.001)
    scheduler, settings = make_scheduler(config)
    scheduler.early_exit_controller.metrics_client.snapshot.return_value = VllmMetricsSnapshot(timestamp=1)
    decision = EarlyExitDecision(True, True, "bad", PerformanceIndex(early_exit=True, usable_as_best=False))
    scheduler.monitoring_status.side_effect = EarlyExitTriggered(decision)
    with patch("optix.optimizer.scheduler.get_settings", return_value=settings), patch("time.sleep"):
        result = scheduler.run_benchmark_only(np.array([]), ())
        calls = scheduler.benchmark.run.call_count
        scheduler.run_benchmark_only(np.array([]), ())
    assert result.request_drain_status == "unconfirmed"
    assert scheduler.last_outcome.status == RunStatus.FAILED
    assert scheduler.benchmark.run.call_count == calls
    scheduler.simulator.stop.assert_not_called()


def test_fine_tune_partial_result_never_reaches_fitness_or_step_history():
    optimizer = PSOOptimizer.__new__(PSOOptimizer)
    optimizer.target_field = ()
    optimizer.scheduler = MagicMock()
    optimizer.scheduler.last_outcome.status = RunStatus.SUCCESS
    optimizer.params_in_records = MagicMock(return_value=False)
    optimizer.minimum_algorithm = MagicMock()
    result = PerformanceIndex(early_exit=True, usable_as_best=False)
    records = ([], [], [])
    returned = optimizer._run_and_record_fine_tune_params(
        np.array([]), *records, run_method=lambda *_: result, stop_service=False
    )
    assert returned == (None, None, False)
    optimizer.minimum_algorithm.assert_not_called()
    assert records == ([], [], [])
    optimizer.scheduler.save_result.assert_called_once_with(fitness=float("inf"), stop_service=False)


@pytest.mark.parametrize("stage", ["prefill", "decode"])
def test_pd_phase_exclusion_even_with_explicit_metrics(stage):
    scheduler, settings = make_scheduler(BenchmarkEarlyExitConfig(enabled=True, metrics_url="http://host/metrics"))
    scheduler.early_exit_stage = stage
    scheduler.early_exit_controller = None
    with patch("optix.optimizer.scheduler.get_settings", return_value=settings):
        scheduler._configure_early_exit_controller()
    assert scheduler.early_exit_controller is None


def test_fine_tune_opt_in_collects_baseline_without_pso_termination(tmp_path):
    config = BenchmarkEarlyExitConfig(enabled=True, apply_to_pso=False, apply_to_fine_tune=True)
    scheduler, settings = make_scheduler(config)
    scheduler.data_storage = DataStorage(DataStorageConfig(store_dir=tmp_path))
    scheduler.early_exit_controller = None
    scheduler.simulator = SimpleNamespace(base_url="http://proxy:8000/v1/chat/completions", config={})
    scheduler.early_exit_fitness_evaluator = PerformanceTuner()
    scheduler.simulate_run_info = ()
    with patch("optix.optimizer.scheduler.get_settings", return_value=settings):
        scheduler._configure_early_exit_controller()
        assert not scheduler._early_exit_decisions_allowed
        assert scheduler.early_exit_controller is not None
        with patch.object(scheduler.early_exit_controller, "observe") as observe:
            with patch.object(scheduler.early_exit_controller, "check") as check:
                scheduler._check_early_exit()
                observe.assert_called_once()
                check.assert_not_called()
        scheduler._configure_early_exit_controller(fine_tune=True)
        assert scheduler._early_exit_decisions_allowed
        assert scheduler._early_exit_metadata["metrics_url_source"] == "derived_pd_proxy"


def test_partial_pso_metrics_always_have_infinite_fitness():
    tuner = PerformanceTuner()
    for flags in ({"early_exit": True}, {"usable_as_best": False}):
        result = PerformanceIndex(generate_speed=100, success_rate=1, **flags)
        assert tuner.minimum_algorithm(result) == float("inf")


@pytest.mark.parametrize(
    "simulator_fails,benchmark_fails", [(False, False), (True, False), (False, True), (True, True)]
)
def test_service_cleanup_preserves_drain_guard_and_attempts_both_stops(simulator_fails, benchmark_fails):
    scheduler, _ = make_scheduler(BenchmarkEarlyExitConfig())
    scheduler._service_drain_failed = True
    scheduler.pd_agent_context = None
    service_error = RuntimeError("service cleanup failed")
    benchmark_error = RuntimeError("benchmark cleanup failed")
    if simulator_fails:
        scheduler.simulator.stop.side_effect = service_error
    if benchmark_fails:
        scheduler.benchmark.stop.side_effect = benchmark_error

    if simulator_fails or benchmark_fails:
        with pytest.raises(RuntimeError) as raised:
            scheduler.stop_target_server(False)
        assert raised.value is (service_error if simulator_fails else benchmark_error)
    else:
        scheduler.stop_target_server(False)

    scheduler.simulator.stop.assert_called_once_with(False)
    scheduler.benchmark.stop.assert_called_with(False)
    assert scheduler._service_drain_failed is simulator_fails
