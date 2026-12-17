# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of Mulan PSL v2.
# You may obtain a copy of the License at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""An agent trial classifies the verdict, not the logs a timeout happens to point at."""

import contextlib
from math import inf
from unittest.mock import Mock

from optix.failure import EvaluationTimeout, ProcessRole
from optix.optimizer.agentic.strategies import AgentCandidateStrategy
from optix.optimizer.errors import ConcurrencySweepError


def timeout_over_healthy_processes():
    service = Mock(run_log="/tmp/service.log")
    service.get_last_log.return_value = "NPU out of memory"
    benchmark = Mock(run_log="/tmp/benchmark.log")
    benchmark.get_last_log.return_value = "benchmark: 3/1000 requests done"
    return EvaluationTimeout(
        "service and benchmark did not finish within 3600s",
        (ProcessRole.SERVICE, service),
        (ProcessRole.BENCHMARK, benchmark),
    )


def trial_scheduler():
    scheduler = Mock(error_info=None, last_outcome=None, performance_index=None)
    scheduler.disable_early_exit.return_value = contextlib.nullcontext()
    return scheduler


def assert_timeout_not_read_as_oom(trial):
    assert trial.fitness == inf
    assert trial.failure.category == "benchmark"
    assert trial.failure.sub_category == "timeout"
    assert trial.failure.suggested_action == "retry"
    # The report keeps the evidence the classifier was not allowed to read.
    assert "NPU out of memory" in trial.error


def test_single_trial_timeout_is_not_classified_from_watched_logs(tmp_path):
    scheduler = trial_scheduler()
    scheduler.run.side_effect = timeout_over_healthy_processes()

    trial = AgentCandidateStrategy(tmp_path)._run_trial({"candidate_id": "c1", "params": {}}, scheduler, [], None)

    assert_timeout_not_read_as_oom(trial)


def test_sweep_trial_timeout_is_not_classified_from_watched_logs(tmp_path):
    scheduler = trial_scheduler()
    timeout = timeout_over_healthy_processes()

    def abort(*_args, **_kwargs):
        raise ConcurrencySweepError(str(timeout), []) from timeout

    scheduler.run_concurrency_sweep.side_effect = abort

    trial = AgentCandidateStrategy(tmp_path)._run_sweep_trial(
        {"candidate_id": "c1", "params": {}, "candidate": {"type": "concurrency_sweep", "concurrency_levels": [2, 4]}},
        scheduler,
        [],
        None,
    )

    assert_timeout_not_read_as_oom(trial)
