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

"""Run tests for ``python build.py test`` — CI gate, full suite, or named suites."""

from __future__ import annotations

import json
import subprocess
import time
from typing import TYPE_CHECKING, Final

from scripts.helpers._paths import REPO_ROOT
from scripts.helpers.build.argv import BuildSuite
from scripts.helpers.build.bootstrap import bootstrap
from scripts.helpers.build.runtime_env import apply_test_defaults
from scripts.helpers.build.test_map_fetch import MapFetchError
from scripts.helpers.common._logging import setup_logger
from scripts.helpers.common.subprocess_stream import run_merged_output
from scripts.helpers.defaults import PYTEST_XDIST_ARGS

if TYPE_CHECKING:
    from pathlib import Path

    from scripts.helpers.build.argv import BuildOptions

_SUITE_SCRIPTS: Final = {
    BuildSuite.CI_GATE: REPO_ROOT / "scripts" / "run_ci_gate.sh",
    BuildSuite.SMOKE: REPO_ROOT / "scripts" / "run_smoke.sh",
    BuildSuite.REGRESSION: REPO_ROOT / "scripts" / "run_regression.sh",
    BuildSuite.BENCHMARK: REPO_ROOT / "scripts" / "run_benchmark.sh",
}
_TEST_REPORTS_DIR: Final = REPO_ROOT / "artifacts" / "test-reports"
_SHELL_TIMEOUT_SECONDS: Final = 36000

logger: Final = setup_logger("build")


def run_test(options: BuildOptions) -> int:
    """Dispatch ``python build.py test --suite ...``."""
    if options.suite == BuildSuite.CI_GATE:
        return _run_ci_gate(options)
    if options.suite == BuildSuite.FULL:
        return _run_full_suite(options)
    return _run_named_suite(options)


def _run_teed(cmd: list[str], *, env: dict[str, str], log_path: Path) -> int:
    _TEST_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("running: %s", " ".join(cmd))
    try:
        exit_code = run_merged_output(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            timeout=_SHELL_TIMEOUT_SECONDS,
            tee_path=log_path,
            mirror_stdout=True,
            start_new_session=True,
        )
        if exit_code != 0:
            raise subprocess.CalledProcessError(exit_code, cmd)
        return 0
    except subprocess.CalledProcessError as exc:
        logger.error("command failed (exit %d): %s", exc.returncode, exc.cmd)
        return exc.returncode
    except Exception:
        logger.exception("unexpected error running tests")
        return 1


def _apply_extras(env: dict[str, str], options: BuildOptions) -> dict[str, str]:
    if "offline" in options.extras:
        env["MSMODELING_OFFLINE"] = options.extras["offline"]
    if "weights_prune" in options.extras:
        env["MSMODELING_TEST_WEIGHTS_PRUNE"] = options.extras["weights_prune"]
    if "base_branch" in options.extras:
        env["MSMODELING_TEST_BASE_BRANCH"] = options.extras["base_branch"]
    return env


def _write_summary(*, exit_code: int, mode: str, test_map_path: str | None, started: float) -> None:
    _TEST_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (_TEST_REPORTS_DIR / "gate-summary.json").write_text(
        json.dumps(
            {
                "exit_code": exit_code,
                "mode": mode,
                "test_map_path": test_map_path,
                "duration_seconds": time.monotonic() - started,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _run_full_suite(
    options: BuildOptions,
    xdist_args: tuple[str, ...] = PYTEST_XDIST_ARGS,
    *,
    uv_path: str | None = None,
) -> int:
    """Run ``pytest tests`` with pyproject markers plus xdist worksteal."""
    uv_path = uv_path or bootstrap("test")
    env = _apply_extras(apply_test_defaults(), options)
    env["UV_NO_SYNC"] = "1"
    log_path = _TEST_REPORTS_DIR / "full_suite.log"
    started = time.monotonic()
    cmd = [uv_path, "run", "pytest", "tests", *xdist_args]
    exit_code = _run_teed(cmd, env=env, log_path=log_path)
    _write_summary(exit_code=exit_code, mode="full", test_map_path=None, started=started)
    return exit_code


def _run_named_suite(options: BuildOptions) -> int:
    # Before bootstrap/sync: suite script is not checked in fail_fast (suite-dependent).
    script = _SUITE_SCRIPTS[options.suite]
    if not script.is_file():
        logger.error(
            "Missing suite script for --suite %s: %s. "
            "Re-clone the repository or restore scripts/ from the default branch.",
            options.suite.value,
            script,
        )
        return 1

    bootstrap("test")
    env = _apply_extras(apply_test_defaults(), options)
    env["UV_NO_SYNC"] = "1"
    log_path = _TEST_REPORTS_DIR / f"{options.suite.value}.log"
    started = time.monotonic()
    exit_code = _run_teed(["bash", str(script)], env=env, log_path=log_path)
    _write_summary(
        exit_code=exit_code,
        mode=options.suite.value,
        test_map_path=None,
        started=started,
    )
    return exit_code


def _resolve_gate_map(*, uv_path: str, env: dict[str, str]) -> str:
    """Run validation in the synced project, never in the bootstrap interpreter."""
    result = subprocess.run(
        [uv_path, "run", "--no-sync", "python", "-m", "scripts.helpers.build.test_map_fetch"],
        cwd=REPO_ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        check=True,
        timeout=300,
    )
    # Only an explicit artifact error may select the full-suite fallback.
    match json.loads(result.stdout):
        case {"path": str(path)} if path:
            return path
        case {"error": str(message)}:
            raise MapFetchError(message)
        case _:
            raise ValueError("invalid test_map resolver response")


def _run_ci_gate(options: BuildOptions) -> int:
    """Resolve test_map (download if needed) then run scripts/run_ci_gate.sh."""
    # Before bootstrap/sync: ci_gate script is not checked in fail_fast (suite-dependent).
    script = _SUITE_SCRIPTS[BuildSuite.CI_GATE]
    if not script.is_file():
        logger.error(
            "Missing CI gate script: %s. Re-clone the repository or restore scripts/run_ci_gate.sh.",
            script,
        )
        return 1

    uv_path = bootstrap("test")
    env = _apply_extras(apply_test_defaults(), options)
    env["UV_NO_SYNC"] = "1"
    if options.extras.get("test_map_path"):
        env["MSMODELING_TEST_MAP_PATH"] = options.extras["test_map_path"]
    logger.info("suite=ci_gate base_branch=%s; resolving test_map", env["MSMODELING_TEST_BASE_BRANCH"])
    try:
        test_map_path = _resolve_gate_map(uv_path=uv_path, env=env)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        logger.error("test_map resolver failed in the CI environment: %s", exc)
        return 1
    except MapFetchError as exc:
        logger.warning(
            "test_map unavailable (%s); running the full test suite instead of the incremental gate. "
            "For a GitCode URL set ATOMGIT_TOKEN, or set MSMODELING_TEST_MAP_PATH to a local map.",
            exc,
        )
        from scripts.helpers.common.pytest_runner import schedulable_cpu_count, xdist_worker_args

        return _run_full_suite(
            options,
            xdist_args=tuple(xdist_worker_args(schedulable_cpu_count())),
            uv_path=uv_path,
        )

    # common.sh must reuse uv rather than an inherited launcher interpreter.
    env.pop("PYTHON", None)
    env["MSMODELING_TEST_MAP_PATH"] = test_map_path
    log_path = _TEST_REPORTS_DIR / "ci_gate.log"
    started = time.monotonic()
    exit_code = _run_teed(["bash", str(script)], env=env, log_path=log_path)
    _write_summary(
        exit_code=exit_code,
        mode="ci_gate",
        test_map_path=test_map_path,
        started=started,
    )
    return exit_code
