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
"""Which process failed, and with what evidence.

A failure is attributed where it is raised, not where it is reported: the polling
loops raise it with the role they were watching, so an error that surfaces inside a
benchmark-only rerun still names the service when the service is what died.  Running
out of time is not a process failure, so :class:`EvaluationTimeout` points at the logs
of the processes involved without naming a culprit.

This module is standard-library only.  Both ``optix.logging`` (which renders
failures) and the scheduler (which raises them) depend on it, while
``optix.optimizer.interfaces.custom_process`` already imports ``optix.logging``, so
anything shared by both sides has to sit below them.
"""

from __future__ import annotations

import shlex
import subprocess  # nosec B404
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any

_UNKNOWN_EXIT_CODE = "?"


class ProcessRole(Enum):
    """Role of a supervised subprocess inside one evaluation."""

    SERVICE = "service"
    BENCHMARK = "benchmark"

    @property
    def target_attr(self) -> str:
        """Scheduler attribute that supervises this role's process."""
        return "simulator" if self is ProcessRole.SERVICE else "benchmark"

    @property
    def label(self) -> str:
        return self.value.capitalize()


def supervised_target(scheduler: object, role: ProcessRole) -> Any:
    """Return the supervised process of ``role`` for ``scheduler``, or ``None``."""
    return getattr(scheduler, role.target_attr, None)


@dataclass(frozen=True)
class ProcessFailure:
    """Snapshot of a failed supervised process, taken while its log is still readable."""

    role: ProcessRole
    command: tuple[str, ...] = ()
    log_path: str | None = None
    log_tail: str | None = None
    exit_code: int | None = None
    log_empty: bool = False
    note: str | None = None

    def __str__(self) -> str:
        return render_process_failure(self)

    def with_note(self, note: str | None) -> ProcessFailure:
        return replace(self, note=note) if note else self


def _read_log_tail(target: object) -> str | None:
    """Ask the process for its own tail; the process owns log rotation and offsets."""
    getter = getattr(target, "get_last_log", None)
    if not callable(getter):
        return None
    try:
        tail = getter(10)
    except (OSError, RuntimeError, ValueError):
        return None
    if isinstance(tail, str) and tail.strip():
        return tail
    return None


def _log_is_empty(log_path: str | None) -> bool:
    if not log_path:
        return False
    try:
        path = Path(log_path)
        return path.is_file() and path.stat().st_size == 0
    except (OSError, TypeError, ValueError):
        return False


def _process_exit_code(target: object) -> int | None:
    process = getattr(target, "process", None)
    if process is None:
        return None
    return getattr(process, "returncode", None)


def capture_process_failure(target: object, role: ProcessRole) -> ProcessFailure | None:
    """Snapshot ``target`` as a failure of ``role``; ``None`` when there is no target.

    A zero return code is not evidence of a failure, so it is dropped instead of
    being reported as ``exit=0`` next to the failure message.
    """
    if target is None:
        return None
    exit_code = _process_exit_code(target)
    if not exit_code:
        exit_code = None
    return ProcessFailure(
        role=role,
        command=tuple(getattr(target, "command", None) or ()),
        log_path=getattr(target, "run_log", None),
        log_tail=_read_log_tail(target),
        exit_code=exit_code,
        log_empty=_log_is_empty(getattr(target, "run_log", None)),
    )


def render_process_failure(failure: ProcessFailure) -> str:
    """Render one failure block: what failed, where to look, and why."""
    exit_code = failure.exit_code if failure.exit_code is not None else _UNKNOWN_EXIT_CODE
    lines = [f"{failure.role.label} subprocess failed (exit={exit_code})"]
    if failure.command:
        lines.append(f"  command: {shlex.join(failure.command)}")
    if failure.log_path:
        lines.append(f"  log: {failure.log_path}")
    if failure.log_tail:
        lines.append("  log tail:")
        lines.extend(f"    {line.strip()}" for line in failure.log_tail.splitlines() if line.strip())
    elif failure.log_empty:
        lines.append(
            f"  hint: log file is empty; {failure.role.value} may still be starting or exited before writing output"
        )
    if failure.note:
        lines.append(f"  note: {failure.note}")
    return "\n".join(lines)


def _render_watched_logs(role: ProcessRole, target: object) -> list[str]:
    """Lines pointing at where ``target`` writes, without claiming that it failed."""
    lines: list[str] = []
    log_path = getattr(target, "run_log", None)
    if log_path:
        lines.append(f"  {role.value} log: {log_path}")
    log_tail = _read_log_tail(target)
    if log_tail:
        lines.append(f"  {role.value} log tail:")
        lines.extend(f"    {line.strip()}" for line in log_tail.splitlines() if line.strip())
    return lines


class EvaluationTimeout(TimeoutError):
    """An evaluation ran out of time; no process failure has been confirmed.

    A timeout only says the evaluation did not finish in time.  Naming a process here
    would repeat the misattribution this module exists to prevent — in fine-tuning the
    service is already up and healthy while the benchmark is simply slow — so it carries
    where to look instead of a :class:`ProcessFailure`.

    Subclassing ``TimeoutError`` keeps every existing ``except TimeoutError`` clause
    matching, including ``WorkflowBudgetExceeded``-style budget checks.
    """

    def __init__(self, message: str, *watched: tuple[ProcessRole, object]) -> None:
        self.reason = message
        detail = [line for role, target in watched if target is not None for line in _render_watched_logs(role, target)]
        super().__init__(f"{message}\n" + "\n".join(detail) if detail else message)

    def classification_text(self) -> str:
        """What a failure classifier may read: the timeout itself, not the logs it points at."""
        return f"{self.reason} (evaluation timeout)"


def classification_text(error: object) -> str:
    """Text a failure classifier may read: the verdict, never a timeout's watched logs.

    A timeout names no failed process, so every line it points at is history from a
    process that is still running; a classifier matching those lines turns an old
    ``NPU out of memory`` in a healthy service log into the cause of a slow benchmark.
    The logs stay in ``str(error)`` for the report.  A process that did fail keeps its
    own tail, because there the last lines are the cause.
    """
    for candidate in (error, getattr(error, "__cause__", None)):
        if isinstance(candidate, EvaluationTimeout):
            return candidate.classification_text()
    return str(error)


class ProcessError(subprocess.SubprocessError):
    """Subprocess failure that carries its own evidence.

    Subclassing ``subprocess.SubprocessError`` keeps every existing ``except`` clause
    matching while the failure facts travel with the exception object, so a caller
    can no longer lose them by catching and re-raising.
    """

    def __init__(self, failure: ProcessFailure, note: str | None = None) -> None:
        self.failure = failure.with_note(note)
        super().__init__(str(self.failure))


def with_failure(error: BaseException, failure: ProcessFailure | None) -> BaseException:
    """Attach ``failure`` to ``error`` without changing its type or ``args``.

    Used for exception types that callers match by class (``TimeoutError``): the
    type stays, the attribution travels with the object.
    """
    if failure is not None:
        setattr(error, "failure", failure)
    return error
