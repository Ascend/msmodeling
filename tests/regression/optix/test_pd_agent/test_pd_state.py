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


import json
import time
import pytest
from optix.optimizer.agentic.pd_state import (
    check_search_budget,
    pd_remaining_slots,
    resolve_search_budget,
    search_summary,
)


def record(root, name, **values):
    path = root / "pd_deployments" / name
    path.mkdir(parents=True)
    data = {
        "purpose": "search",
        "started_at": time.time() - 5,
        "finished_at": time.time(),
        "outcome": "measured",
        "layout": {"roles": {"prefill": {"devices": 2, "tp": 1, "dp": 1}, "decode": {"devices": 2, "tp": 1, "dp": 1}}},
    }
    data.update(values)
    (path / "deployment.json").write_text(json.dumps(data), encoding="utf-8")


def test_budget_survives_restart_and_counts_failures(tmp_path):
    limits = {"max_trials": 2, "time_limit_seconds": None}
    check_search_budget(tmp_path, limits)
    record(tmp_path, "first", outcome="failed")
    assert check_search_budget(tmp_path, limits)["attempts"] == 1
    record(tmp_path, "second")
    with pytest.raises(ValueError, match="exhausted"):
        check_search_budget(tmp_path, limits)


def test_budget_cannot_change_after_restart(tmp_path):
    check_search_budget(tmp_path, {"max_trials": 2})
    with pytest.raises(ValueError, match="changed"):
        check_search_budget(tmp_path, {"max_trials": 3})


def test_independent_search_budget_counts_attempts_across_rounds(tmp_path, monkeypatch):
    monkeypatch.setenv("OPTIX_PD_TOTAL_MAX_TRIALS", "3")
    monkeypatch.setenv("OPTIX_PD_TOTAL_TIME_SECONDS", "300")
    limits = resolve_search_budget(tmp_path, max_rounds=2)
    assert limits == {"max_trials": 3, "time_limit_seconds": 300}
    budget_path = tmp_path / "pd_budget.json"
    assert not budget_path.exists()
    check_search_budget(tmp_path, limits)
    record(tmp_path, "round-1-attempt-1", round=1, outcome="failed")
    record(tmp_path, "round-1-attempt-2", round=1)
    assert check_search_budget(tmp_path, resolve_search_budget(tmp_path, 2))["attempts"] == 2
    record(tmp_path, "round-2-attempt-1", round=2)
    with pytest.raises(ValueError, match="trial budget exhausted"):
        check_search_budget(tmp_path, resolve_search_budget(tmp_path, 2))


def test_resuming_an_old_run_preserves_its_frozen_budget(tmp_path, monkeypatch):
    monkeypatch.delenv("OPTIX_PD_TOTAL_MAX_TRIALS", raising=False)
    monkeypatch.delenv("OPTIX_PD_TOTAL_TIME_SECONDS", raising=False)
    old_limits = {"max_trials": 2, "time_limit_seconds": 60}
    check_search_budget(tmp_path, old_limits)
    record(tmp_path, "existing", outcome="failed")
    assert resolve_search_budget(tmp_path, max_rounds=8) == old_limits
    assert check_search_budget(tmp_path, resolve_search_budget(tmp_path, 8))["attempts"] == 1
    monkeypatch.setenv("OPTIX_PD_TOTAL_MAX_TRIALS", "4")
    with pytest.raises(ValueError, match="changed across rounds"):
        check_search_budget(tmp_path, resolve_search_budget(tmp_path, 8))
    assert json.loads((tmp_path / "pd_budget.json").read_text(encoding="utf-8")) == old_limits


@pytest.mark.parametrize(
    ("variable", "value"),
    [("OPTIX_PD_TOTAL_MAX_TRIALS", "0"), ("OPTIX_PD_TOTAL_TIME_SECONDS", "invalid")],
)
def test_invalid_pd_search_budget_override(tmp_path, monkeypatch, variable, value):
    monkeypatch.setenv(variable, value)
    with pytest.raises(ValueError, match=variable):
        resolve_search_budget(tmp_path, max_rounds=3)


def test_only_measured_layouts_cover_plan(tmp_path):
    target = {"prefill": {"devices": 2}, "decode": {"devices": 2}}
    (tmp_path / "pd_search_plan.json").write_text(json.dumps({"layouts": [target]}), encoding="utf-8")
    record(tmp_path, "failed", outcome="failed")
    assert search_summary(tmp_path)["uncovered_layouts"] == [target]
    record(tmp_path, "passed")
    summary = search_summary(tmp_path)
    assert summary["coverage_complete"]
    assert summary["duplicate_layout_attempts"] == 1


def test_baseline_does_not_consume_search_budget(tmp_path):
    record(tmp_path, "baseline", purpose="baseline")
    assert check_search_budget(tmp_path, {"max_trials": 1})["attempts"] == 0


def test_no_declared_plan_never_claims_complete_coverage(tmp_path):
    record(tmp_path, "passed")
    assert not search_summary(tmp_path)["coverage_complete"]


@pytest.mark.parametrize("target", [{}, {"prefill": {}}, {"prefill": {}, "decode": {}}])
def test_empty_coverage_target_cannot_claim_completion(tmp_path, target):
    (tmp_path / "pd_search_plan.json").write_text(json.dumps({"layouts": [target]}), encoding="utf-8")
    with pytest.raises(ValueError):
        search_summary(tmp_path)


def test_verification_budget_is_separate_and_frozen(tmp_path):
    from optix.optimizer.agentic.pd_state import check_verification_budget

    policy = {"required_repetitions": 2, "aggregation": "median_fitness", "max_trials": 4, "time_limit_seconds": 3600}
    path = tmp_path / "pd_verification_budget.json"
    path.write_text(json.dumps(policy), encoding="utf-8")
    record(tmp_path, "search")
    assert check_verification_budget(tmp_path) == policy
    for i in range(4):
        record(tmp_path, f"repeat-{i}", purpose="verification_winner")
    with pytest.raises(ValueError, match="exhausted"):
        check_verification_budget(tmp_path)
    policy["max_trials"] = 6
    path.write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        check_verification_budget(tmp_path)


def test_pd_remaining_slots_cases(tmp_path, monkeypatch):
    monkeypatch.delenv("OPTIX_PD_TOTAL_MAX_TRIALS", raising=False)
    assert pd_remaining_slots(tmp_path, max_rounds=3, purpose="search") == (3, "PD pd_budget.json")
    check_search_budget(tmp_path, {"max_trials": 1})
    record(tmp_path, "failed", outcome="failed")
    assert pd_remaining_slots(tmp_path, max_rounds=3, purpose="search") == (0, "PD pd_budget.json")

    scopes = ("bootstrap", "baseline", "prefill_probe", "decode_probe", "search", "verification")
    budgets = {scope: {"max_trials": 4, "time_limit_seconds": 600} for scope in scopes}
    budgets["total"] = {"max_trials": 8, "time_limit_seconds": 3600}
    (tmp_path / "pd_workflow.json").write_text(json.dumps({"version": 1, "budgets": budgets}), encoding="utf-8")
    (tmp_path / "pd_budget.json").unlink()
    (tmp_path / "pd_deployments" / "failed" / "deployment.json").unlink()
    for name, purpose in (("bootstrap", "bootstrap"), ("baseline", "baseline"), ("search-1", "search")):
        record(tmp_path, name, purpose=purpose)
    assert pd_remaining_slots(tmp_path, max_rounds=8, purpose="search") == (1, "PD pd_workflow.json")

    (tmp_path / "pd_workflow.json").unlink()
    (tmp_path / "pd_verification_budget.json").write_text(
        json.dumps(
            {"required_repetitions": 2, "aggregation": "median_fitness", "max_trials": 4, "time_limit_seconds": 3600}
        ),
        encoding="utf-8",
    )
    record(tmp_path, "repeat-1", purpose="verification_winner")
    record(tmp_path, "repeat-2", purpose="verification_baseline")
    assert pd_remaining_slots(tmp_path, purpose="verification_winner") == (2, "PD pd_verification_budget.json")


def test_search_budget_excludes_bootstrap_and_verification(tmp_path):
    for purpose in ("bootstrap", "baseline", "verification_baseline", "verification_winner"):
        record(tmp_path, purpose, purpose=purpose)
    assert check_search_budget(tmp_path, {"max_trials": 1})["attempts"] == 0


def test_interrupted_attempt_stops_charging_downtime_but_counts_attempt(tmp_path, monkeypatch):
    from optix.optimizer.agentic import pd_state

    monkeypatch.setattr(pd_state.time, "time", lambda: 10000)
    record(tmp_path, "interrupted", started_at=1, outcome="started", cleanup_confirmed=True)
    path = tmp_path / "pd_deployments/interrupted/deployment.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("finished_at")
    pd_state.finish_interrupted_attempt(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert data["outcome"] == "aborted" and data["elapsed_unknown"]
    monkeypatch.setattr(pd_state.time, "time", lambda: 20000)
    summary = pd_state.check_search_budget(tmp_path, {"max_trials": 2, "time_limit_seconds": 10})
    assert summary["attempts"] == 1 and summary["elapsed_seconds"] == 0
    with pytest.raises(ValueError, match="cleanup"):
        pd_state.finish_interrupted_attempt({"started_at": 1, "cleanup_confirmed": False})


def test_active_attempt_still_consumes_workflow_time(tmp_path, monkeypatch):
    from optix.optimizer.agentic import pd_state
    from tests.regression.optix.test_pd_agent.test_five_step_contracts import policy

    policy(tmp_path)
    pd_state.check_workflow_budget(tmp_path, "search")
    record(tmp_path, "running", started_at=90)
    path = tmp_path / "pd_deployments/running/deployment.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("finished_at")
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(pd_state.time, "time", lambda: 100)
    assert pd_state.workflow_seconds_remaining(tmp_path, "search") == 90


@pytest.mark.parametrize(("search_seconds", "expected"), [(60, 30), (180, 70)])
def test_workflow_and_search_use_the_earliest_deadline(tmp_path, monkeypatch, search_seconds, expected):
    from optix.optimizer.agentic import pd_state
    from tests.regression.optix.test_pd_agent.test_five_step_contracts import policy

    policy(tmp_path)
    pd_state.check_workflow_budget(tmp_path, "search")
    check_search_budget(tmp_path, {"time_limit_seconds": search_seconds})
    record(tmp_path, "previous", started_at=40, finished_at=60, outcome="failed")
    record(tmp_path, "active", started_at=90)
    path = tmp_path / "pd_deployments/active/deployment.json"
    attempt = json.loads(path.read_text(encoding="utf-8"))
    attempt.pop("finished_at")
    path.write_text(json.dumps(attempt), encoding="utf-8")
    monkeypatch.setattr(pd_state.time, "time", lambda: 100)

    assert pd_state.workflow_seconds_remaining(tmp_path, "search", cacheable=True) == (expected, True)


@pytest.mark.parametrize("expires_during", ["startup", "benchmark"])
def test_active_pd_search_times_out_and_cleans_up_without_workflow(tmp_path, monkeypatch, expires_during):
    from unittest.mock import Mock

    import numpy as np
    from optix.optimizer import scheduler as module
    from optix.optimizer.agentic import pd_state

    monkeypatch.setenv("OPTIX_PD_TOTAL_TIME_SECONDS", "60")
    monkeypatch.delenv("OPTIX_PD_TOTAL_MAX_TRIALS", raising=False)
    check_search_budget(tmp_path, resolve_search_budget(tmp_path, max_rounds=2))
    now = [100.0]
    monkeypatch.setattr(module.time, "time", lambda: now[0])
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    simulator, benchmark, storage = Mock(), Mock(), Mock()
    storage.next_case_id.return_value = "case-1"
    scheduler = module.Scheduler(simulator, benchmark, storage, engine="vllm_pd")
    scheduler.pd_agent_context = {}
    scheduler.pd_archive_root = tmp_path / "pd_deployments"
    scheduler.wait_time = 1
    scheduler.retry_number = 1
    archive = scheduler.pd_archive_root / "candidate-1"
    verified = Mock(side_effect=lambda plan: plan.update(cleanup_confirmed=True))
    monkeypatch.setattr("optix.optimizer.pd_adapter.verify_saved_shutdown", verified)
    monkeypatch.setattr(scheduler, "update_data_field", Mock())
    monkeypatch.setattr(scheduler, "_persist_trial_log", Mock())

    def launch(*args):
        record(
            tmp_path,
            archive.name,
            started_at=100,
            outcome="started",
            case_id="case-1",
            candidate_id="candidate-1",
            archive_id=archive.name,
            nodes=[{"role": "prefill"}],
        )
        path = archive / "deployment.json"
        attempt = json.loads(path.read_text(encoding="utf-8"))
        attempt.pop("finished_at")
        path.write_text(json.dumps(attempt), encoding="utf-8")
        simulator._optix_pd_launch_plan = attempt
        simulator._optix_pd_archive = archive
        if expires_during == "startup":
            now[0] = 160
            scheduler.wait_simulate()

    monkeypatch.setattr(scheduler, "run_simulate", launch)

    def start_benchmark(*args):
        now[0] = 160

    benchmark.run.side_effect = start_benchmark
    scheduler.run(np.array([]), ())
    assert isinstance(scheduler.last_outcome.error_context, pd_state.WorkflowBudgetExceeded)
    assert benchmark.run.called == (expires_during == "benchmark")

    scheduler.save_result(fitness=float("inf"), candidate_id="candidate-1", run_dir=str(tmp_path))
    simulator.stop.assert_called_once_with(False)
    benchmark.stop.assert_called_once_with(False)
    verified.assert_called_once()
    attempt = json.loads((archive / "deployment.json").read_text(encoding="utf-8"))
    assert attempt["outcome"] == "failed"
    assert attempt["cleanup_confirmed"]
    assert attempt["finished_at"] == 160


def test_search_launch_checks_deadline_without_signal_timer(tmp_path, monkeypatch):
    import signal

    from optix.optimizer.agentic import pd_state

    check_search_budget(tmp_path, {"time_limit_seconds": 60})
    clock = [100.0]
    monkeypatch.delattr(signal, "setitimer", raising=False)
    monkeypatch.setattr(pd_state.time, "monotonic", lambda: clock[0])

    with pytest.raises(pd_state.WorkflowBudgetExceeded):
        with pd_state.workflow_time_limit(tmp_path, "search"):
            clock[0] = 160.0


def test_budget_cache_only_for_one_active_matching_attempt(tmp_path, monkeypatch):
    from optix.optimizer.agentic import pd_state
    from tests.regression.optix.test_pd_agent.test_five_step_contracts import policy

    policy(tmp_path)
    pd_state.check_workflow_budget(tmp_path, "search")
    record(tmp_path, "one", started_at=90)
    path = tmp_path / "pd_deployments/one/deployment.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("finished_at")
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(pd_state.time, "time", lambda: 100)
    assert pd_state.workflow_seconds_remaining(tmp_path, "search", cacheable=True) == (90, True)
    record(tmp_path, "two", started_at=95)
    second = tmp_path / "pd_deployments/two/deployment.json"
    data = json.loads(second.read_text(encoding="utf-8"))
    data.pop("finished_at")
    second.write_text(json.dumps(data), encoding="utf-8")
    assert pd_state.workflow_seconds_remaining(tmp_path, "search", cacheable=True)[1] is False


def test_scheduler_uses_deadline_then_refreshes_on_new_case(monkeypatch, tmp_path):
    from optix.optimizer import scheduler as module
    from optix.optimizer.agentic import pd_state
    from unittest.mock import MagicMock

    scheduler = module.Scheduler.__new__(module.Scheduler)
    scheduler.pd_workflow_root = tmp_path
    scheduler.pd_trial_purpose = "search"
    scheduler._pd_budget_deadline = None
    scheduler.engine = "vllm"
    scheduler.data_storage = MagicMock()
    scheduler.data_storage.next_case_id.return_value = "case-1"
    remaining = MagicMock(return_value=(10, True))
    monkeypatch.setattr(pd_state, "workflow_seconds_remaining", remaining)
    clock = [100.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    scheduler._check_workflow_time()
    clock[0] = 105.0
    scheduler._check_workflow_time()
    assert remaining.call_count == 1
    scheduler._new_case_id()
    scheduler._check_workflow_time()
    assert remaining.call_count == 2
    clock[0] = 116.0
    with pytest.raises(pd_state.WorkflowBudgetExceeded):
        scheduler._check_workflow_time()
