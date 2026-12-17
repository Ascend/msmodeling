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
"""OptiX loguru configuration and structured logging constants."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from collections import deque
from contextlib import suppress
from enum import Enum
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

from loguru import logger

from .failure import (
    ProcessFailure,
    ProcessRole,
    capture_process_failure,
    render_process_failure,
    supervised_target,
)

LOG_FORMAT_INFO = (
    "<green>{time:HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{extra[run_id]}</cyan> | "
    "<yellow>{extra[stage]}</yellow> | "
    "{message}"
)

LOG_FORMAT_DEBUG = (
    "<green>{time:HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{extra[run_id]}</cyan> | "
    "<yellow>{extra[stage]}</yellow> | "
    "<dim>{file.name}:{line}</dim> | "
    "{message}"
)

LOG_FORMAT = LOG_FORMAT_INFO

DEFAULT_LOG_EXTRA = {"run_id": "-", "stage": "-", "engine": "-"}


class LogStage(Enum):
    """High-level optimizer run stages for structured logging."""

    INIT = "init"
    BASELINE = "baseline"
    SEARCH = "search"
    FINE_TUNE = "fine_tune"
    EVALUATE = "evaluate"
    SIM_START = "sim_start"
    SIM_STOP = "sim_stop"
    BENCH_RUN = "bench_run"
    PERSIST = "persist"
    CLEANUP = "cleanup"
    DONE = "done"


def resolve_log_level() -> str:
    """Resolve log level from OPTIX_LOG_LEVEL or legacy MODELEVALSTATE_LEVEL."""
    raw = os.getenv("OPTIX_LOG_LEVEL")
    if raw:
        return raw.upper()
    legacy = os.getenv("MODELEVALSTATE_LEVEL")
    if legacy:
        return legacy.upper()
    return "INFO"


def resolve_log_format(level: str) -> str:
    """Return log format with file:line for DEBUG/TRACE, plain format otherwise."""
    if level.upper() in {"DEBUG", "TRACE"}:
        return LOG_FORMAT_DEBUG
    return LOG_FORMAT_INFO


def format_command(command: Sequence[str]) -> str:
    """Format argv as a single readable shell line."""
    return shlex.join(command)


def read_log_tail(log_path: str | Path | None, *, lines: int = 10) -> str | None:
    """Return the last ``lines`` of a log file, or None if unavailable."""
    if not log_path:
        return None
    from optix.io_utils import open_file

    path = Path(log_path) if isinstance(log_path, str) else log_path
    if not path.is_file():
        return None
    encodings = ("utf-8", "latin-1", "gbk", "cp1252")
    tail_lines: deque[str] | None = None
    for encoding in encodings:
        try:
            with open_file(path, "r", encoding=encoding, errors="replace") as handle:
                tail_lines = deque(handle, maxlen=lines)
            break
        except (UnicodeError, OSError):
            if encoding == encodings[-1]:
                return None
            continue
    if tail_lines is None or not tail_lines:
        return None
    return "".join(tail_lines).rstrip("\n")


def format_subprocess_start(
    command: Sequence[str],
    log_path: str | Path,
    *,
    pid: int | None = None,
) -> str:
    """Multiline INFO message for subprocess startup."""
    lines = [
        "Starting service subprocess",
        f"  command: {format_command(command)}",
        f"  log: {log_path}",
    ]
    if pid is not None:
        lines.append(f"  pid: {pid}")
    return "\n".join(lines)


def format_failure_report(
    headline: str,
    *,
    stage: str,
    params: object = None,
    artifacts: Sequence[tuple[str, object]] = (),
    reason: str | None = None,
) -> str:
    """Assemble the failure block every fine-tune and evaluation error site logs.

    ``headline`` usually already carries the reason (a rendered process failure, or the
    exception text), so ``reason`` is only appended when the headline does not contain
    it; that keeps one reason in the output instead of two.
    """
    lines = [headline, f"  stage: {stage}"]
    if params is not None:
        lines.append(f"  params: {params}")
    for label, value in artifacts:
        if value:
            lines.append(f"  {label}: {value}")
    if reason and reason not in headline:
        lines.append(f"  reason: {reason}")
    return "\n".join(lines)


def format_evaluation_failure(
    scheduler: object,
    error: object,
    *,
    fallback_role: ProcessRole = ProcessRole.SERVICE,
) -> str:
    """Build failure text while the logs of the failed process are still readable.

    ``fallback_role`` is the process the caller knows was driving the evaluation, used
    only when the error does not name one itself: a raised failure carries the role of
    the process the raising loop was watching, so a service crash observed from a
    benchmark-only rerun is still attributed to the service.

    Only ``subprocess.SubprocessError`` is completed from ``fallback_role``.  A bare
    ``TimeoutError`` is deliberately excluded: the repository also raises semantic
    timeouts that say nothing about whether a process is alive (request drain after an
    early exit, ``WorkflowBudgetExceeded``), and every genuine process timeout already
    carries its own evidence or is an ``EvaluationTimeout``.
    """
    failure = getattr(error, "failure", None)
    if not isinstance(failure, ProcessFailure) and isinstance(error, subprocess.SubprocessError):
        failure = capture_process_failure(supervised_target(scheduler, fallback_role), fallback_role)
    if failure is None:
        return str(error)
    rendered = render_process_failure(failure)
    message = str(error)
    if not message or message in rendered:
        return rendered
    # A caller that embedded the report kept extra context; prefer it over the bare render.
    if rendered in message:
        return message
    # The raising site still knows something the evidence does not: keep both.
    return f"{rendered}\n  reason: {message}"


_stderr_handler_id: int | None = None


def _add_stderr_handler(level: str) -> int:
    return logger.add(
        sys.stderr,
        level=level,
        format=resolve_log_format(level),
        enqueue=True,
        diagnose=level == "DEBUG",
        backtrace=level == "DEBUG",
    )


def _replace_stderr_handler(level: str) -> None:
    global _stderr_handler_id
    if _stderr_handler_id is not None:
        with suppress(ValueError):
            logger.remove(_stderr_handler_id)
        _stderr_handler_id = None
    else:
        with suppress(ValueError):
            logger.remove(0)
    logger.configure(extra=DEFAULT_LOG_EXTRA.copy())
    _stderr_handler_id = _add_stderr_handler(level)


@cache
def configure_logger() -> None:
    """Configure optix loguru handler without clearing unrelated handlers."""
    _replace_stderr_handler(resolve_log_level())


def set_log_level(level: str) -> None:
    """Replace the optix stderr handler after CLI log options are parsed."""
    configure_logger.cache_clear()
    _replace_stderr_handler(level.upper())
