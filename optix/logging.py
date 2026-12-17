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


# Subprocess role identifier for logging and formatting.
# A str-Enum so members compare equal to their literal ("service"/"benchmark")
# while still exposing SubprocessRole.SERVICE / .BENCHMARK as first-class values.
class SubprocessRole(str, Enum):
    SERVICE = "service"
    BENCHMARK = "benchmark"


# Prefix used for matched log snippets in error messages
MATCHED_SNIPPET_PREFIX = "matched snippet"

# Keep the visible columns aligned without counting the separator space after
# each field.  The log levels emitted by OptiX currently top out at
# ``WARNING``/``SUCCESS`` (7 characters), while ``baseline`` is the longest
# stage in the normal optimizer lifecycle (8 characters).
LOG_LEVEL_WIDTH = 7
LOG_STAGE_WIDTH = 8


def _is_unset_extra(value: object) -> bool:
    """Return True when an optional format column should be omitted."""
    return value in (None, "", "-")


def _console_format(record) -> str:
    """Build a loguru format string; omit stage / i/p segments when unset.

    Until contextualize/bind sets a real value, optional columns are omitted.
    """
    extra = record["extra"]
    stage = extra.get("stage", "-")
    it = extra.get("iter", "-")
    particle = extra.get("particle", "-")
    show_stage = not _is_unset_extra(stage)
    show_ip = not _is_unset_extra(it) or not _is_unset_extra(particle)

    parts = [
        "<green>{time:HH:mm:ss}</green> | ",
        f"<level>{{level: <{LOG_LEVEL_WIDTH}}}</level> | ",
    ]
    if show_stage:
        parts.append(f"<yellow>{{extra[stage]: <{LOG_STAGE_WIDTH}}}</yellow> | ")
    if show_ip:
        # Use inline rendering to avoid mutating record["extra"]
        iter_display = "-" if _is_unset_extra(it) else it
        particle_display = "-" if _is_unset_extra(particle) else particle
        parts.append(f"i={iter_display} p={particle_display} | ")
    if record["level"].name in {"DEBUG", "TRACE"}:
        parts.append("<dim>{file.name}:{line}</dim> | ")
    # loguru only auto-appends "{exception}" for str formats; a callable format
    # must emit it explicitly or tracebacks from logger.exception() are dropped.
    parts.append("{message}\n{exception}")
    return "".join(parts)


# String templates for tests / static sinks (include i/p placeholders).
LOG_FORMAT_INFO = (
    "<green>{time:HH:mm:ss}</green> | "
    f"<level>{{level: <{LOG_LEVEL_WIDTH}}}</level> | "
    f"<yellow>{{extra[stage]: <{LOG_STAGE_WIDTH}}}</yellow> | "
    "i={extra[iter]} p={extra[particle]} | "
    "{message}"
)

LOG_FORMAT_DEBUG = (
    "<green>{time:HH:mm:ss}</green> | "
    f"<level>{{level: <{LOG_LEVEL_WIDTH}}}</level> | "
    f"<yellow>{{extra[stage]: <{LOG_STAGE_WIDTH}}}</yellow> | "
    "i={extra[iter]} p={extra[particle]} | "
    "<dim>{file.name}:{line}</dim> | "
    "{message}"
)

LOG_FORMAT = LOG_FORMAT_INFO

DEFAULT_LOG_EXTRA = {
    "stage": "-",
    "engine": "-",
    "iter": "-",
    "particle": "-",
}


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


def resolve_log_format(level: str):
    """Return console format callable (omits unset stage/iter/particle columns).

    Static LOG_FORMAT_INFO / LOG_FORMAT_DEBUG strings remain available for tests
    that need a fixed template including i/p placeholders.
    """
    del level  # level-specific file:line is decided per-record in _console_format
    return _console_format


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
    role: str | SubprocessRole = SubprocessRole.SERVICE,
) -> str:
    """Multiline DEBUG message for subprocess startup (includes full command).

    ``role`` is "service" or "benchmark" for distinct wording.
    """
    if role == "service":
        kind = "service"
    elif role == "benchmark":
        kind = "benchmark"
    else:
        raise ValueError(f"Unknown subprocess role: {role}")
    lines = [
        f"Starting {kind} subprocess",
        f"  command: {format_command(command)}",
        f"  log: {log_path}",
    ]
    if pid is not None:
        lines.append(f"  pid: {pid}")
    return "\n".join(lines)


def format_subprocess_ready(*, role: str | SubprocessRole = SubprocessRole.SERVICE, pid: int | None = None) -> str:
    """Single-line INFO message when a subprocess is ready (no Popen / no command)."""
    if role == "benchmark":
        label = "benchmark subprocess"
    elif role == "service":
        label = "service process"
    else:
        raise ValueError(f"Unknown subprocess role: {role}")

    if pid is not None:
        return f"Successfully started the {label} (pid={pid})."
    return f"Successfully started the {label}."


def _append_log_section(
    lines: list[str],
    log_path: str | Path | None,
    log_tail: str | None,
) -> None:
    """Append log path / tail / empty-log hint to a failure message block."""
    if log_path:
        lines.append(f"  log: {log_path}")
    if log_tail is None and log_path:
        log_tail = read_log_tail(log_path)
    if log_tail:
        lines.append("  log tail:")
        lines.extend(f"    {line.strip()}" for line in log_tail.splitlines() if line.strip())
    elif log_path:
        path = Path(log_path)
        if path.is_file() and path.stat().st_size == 0:
            lines.append("  hint: log file is empty; service may still be starting or exited before writing output")


def _format_reason_block(reason: str) -> list[str]:
    """Parse reason text into formatted lines with snippet indentation state machine."""
    reason_lines = [ln.rstrip() for ln in str(reason).splitlines() if ln.strip()]
    if not reason_lines:
        return []

    lines = [f"  reason: {reason_lines[0].strip()}"]
    in_snippet = False
    for ln in reason_lines[1:]:
        stripped = ln.strip()
        if stripped.startswith(MATCHED_SNIPPET_PREFIX):
            lines.append(f"  {stripped}")
            in_snippet = True
        elif in_snippet:
            lines.append(f"    {stripped}")
        else:
            lines.append(f"  {stripped}")
    return lines


class PreformattedFailureMessage(str):
    """String subclass marking user-facing failure text already formatted by optix.logging."""

    _optix_preformatted: bool = True


def format_subprocess_failure(
    command: Sequence[str],
    return_code: int | None,
    log_path: str | Path | None,
    *,
    log_tail: str | None = None,
    title: str | None = None,
    reason: str | None = None,
) -> PreformattedFailureMessage:
    """Single user-facing subprocess failure message without nested wrappers."""
    exit_label = return_code if return_code is not None else "?"
    lines = [
        title or f"Service subprocess failed (exit={exit_label})",
    ]
    if reason:
        lines.extend(_format_reason_block(reason))
    if command:
        lines.append(f"  command: {format_command(command)}")
    _append_log_section(lines, log_path, log_tail)
    return PreformattedFailureMessage("\n".join(lines))


# Messages already fully formatted (do not re-wrap as subprocess failure).
_FORMATTED_TIMEOUT_PREFIXES = (
    "Evaluation timed out",
    "Service startup timed out",
    "Benchmark/service runtime timed out",
    "service not ready within",
)


def _is_pure_timeout_seconds(raw: object) -> bool:
    """Return True when TimeoutError payload is only a bare duration value."""
    if isinstance(raw, (int, float)):
        return True
    text = str(raw).strip()
    if not text:
        return False
    return text.replace(".", "", 1).isdigit()


def _timeout_title_from_error(error: TimeoutError | object) -> str:
    """Build timeout title: bare seconds -> standard phrase; otherwise keep the raised string."""
    if not getattr(error, "args", None):
        return "Evaluation timed out"
    raw = error.args[0]
    if isinstance(raw, (int, float)):
        seconds = int(raw) if float(raw).is_integer() else raw
        return f"Evaluation timed out after {seconds}s"
    text = str(raw).strip()
    if _is_pure_timeout_seconds(text):
        return f"Evaluation timed out after {text}s"
    return text or "Evaluation timed out"


def format_timeout_failure(
    title: str,
    log_path: str | Path | None,
    *,
    command: Sequence[str] | None = None,
    log_tail: str | None = None,
    bench_log: str | Path | None = None,
) -> PreformattedFailureMessage:
    """User-facing timeout message (not labeled as subprocess exit failure).

    ``title`` should already be a complete sentence when raised from scheduler
    (e.g. startup/runtime with seconds and log path). Bare numeric timeouts are
    normalized by callers via ``_timeout_title_from_error``.
    """
    lines = [title]
    if command:
        lines.append(f"  command: {format_command(command)}")
    _append_log_section(lines, log_path, log_tail)
    if bench_log:
        lines.append(f"  benchmark log: {bench_log}")
    return PreformattedFailureMessage("\n".join(lines))


def is_preformatted_timeout(message: str) -> bool:
    """Check if message is already a formatted timeout error."""
    stripped = message.lstrip()
    return any(stripped.startswith(prefix) for prefix in _FORMATTED_TIMEOUT_PREFIXES)


def is_preformatted_failure(cause: object) -> bool:
    """True when ``cause`` carries a preformatted marker or anchored failure prefix."""
    if getattr(cause, "_optix_preformatted", False) is True:
        return True
    if isinstance(cause, BaseException) and cause.args:
        first = cause.args[0]
        if isinstance(first, PreformattedFailureMessage):
            return True
        # A plain subprocess message cannot establish which process failed.
        return isinstance(cause, TimeoutError) and is_preformatted_timeout(str(first))
    message = str(cause)
    return message.lstrip().startswith("Service subprocess failed") or (
        is_preformatted_timeout(message) and "\n" in message
    )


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
    if failure is None:
        if is_preformatted_failure(error):
            return str(error)
        if isinstance(error, TimeoutError) and error.args and _is_pure_timeout_seconds(error.args[0]):
            return _timeout_title_from_error(error)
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
