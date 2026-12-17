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
"""Per-evaluation runtime bookkeeping.

The polling loops ask this object once per second whether the current evaluation is
running long.  Keeping the answer here — instead of scattered scheduler attributes —
is what makes "warn at most once per evaluation" hold for every evaluation kind, and
keeps a baseline comparable only with runs of the same kind.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from enum import Enum

RUNTIME_BASELINE_WARN_RATIO = 2.0


class EvaluationKind(Enum):
    """How much of the stack one evaluation measures."""

    FULL = "full"
    BENCHMARK_ONLY = "benchmark_only"
    BENCHMARK_ONLY_CALIBRATED = "benchmark_only_calibrated"

    @property
    def measures_service_runtime(self) -> bool:
        """Only a full evaluation includes service startup and shutdown."""
        return self is EvaluationKind.FULL


class EvaluationTiming:
    """Tracks one evaluation's runtime and the baseline it may be compared with."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        # Resolved per call so a patched ``time.time`` is honoured, and so tests can
        # inject a deterministic clock.
        self._clock = clock or (lambda: time.time())
        self.kind: EvaluationKind | None = None
        self.started_at: float | None = None
        self.first_duration: float | None = None
        self.warned = False
        # Benchmark-only baselines are per mode; a new candidate invalidates them.
        self._baselines: dict[EvaluationKind, float] = {}

    def begin(self, kind: EvaluationKind) -> None:
        """Start a new evaluation of ``kind``, replacing any timing state left over."""
        self.kind = kind
        self.started_at = self._clock()
        self.warned = False
        if kind.measures_service_runtime:
            # A service rollout starts a new candidate, so earlier benchmark-only
            # baselines were measured against a different deployment.
            self._baselines.clear()

    def elapsed(self) -> float | None:
        """Seconds since ``begin``; ``None`` when no evaluation is in flight."""
        if self.started_at is None:
            return None
        return max(0.0, self._clock() - self.started_at)

    @property
    def baseline(self) -> float | None:
        """The duration this evaluation is compared with, if one exists."""
        if self.kind is None:
            return None
        if self.kind.measures_service_runtime:
            return self.first_duration
        return self._baselines.get(self.kind)

    def observe(self, *, succeeded: bool = True) -> float | None:
        """Record the finished evaluation and return its duration.

        Only a run that completed successfully may become a baseline, for every kind: a
        failed run is not a lower bound for the next one, and a run cut short by an early
        exit measures a shorter workload than the next evaluation will.  Callers decide
        what "completed" means; this method only refuses to learn from an incomplete one.
        """
        duration = self.elapsed()
        if duration is None:
            return None
        if self.kind is not None and succeeded and duration > 0:
            if self.kind.measures_service_runtime:
                if self.first_duration is None:
                    self.first_duration = duration
            else:
                self._baselines.setdefault(self.kind, duration)
        return duration

    def check_runtime(self) -> float | None:
        """Return the elapsed time once it exceeds the baseline, then stay quiet.

        The polling loops call this every second, so an unthrottled check repeats for
        the whole ``particles_time_out`` window.
        """
        if self.warned:
            return None
        baseline = self.baseline
        duration = self.elapsed()
        if not baseline or duration is None:
            return None
        if duration <= RUNTIME_BASELINE_WARN_RATIO * baseline:
            return None
        self.warned = True
        return duration
