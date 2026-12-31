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

"""Regression tests for scripts.helpers.build.run_test."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.helpers._paths import REPO_ROOT
from scripts.helpers.build import run_test as run_test_mod
from scripts.helpers.build.argv import BuildSuite
from scripts.helpers.build.main import main
from scripts.helpers.common.test_map_sqlite import write_sqlite_test_map
from scripts.helpers.build.run_test import run_test
from scripts.helpers.defaults import PYTEST_XDIST_ARGS
from tests.helpers.cli_runner import run_cli_main
from tests.regression.scripts.helpers.build.conftest import (
    SubprocessRunCapture,
    build_options,
    patch_subprocess_run,
    patch_uv_in_path,
)


def test_run_test_ci_gate_downloads_when_map_unset(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    subprocess_capture: SubprocessRunCapture,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Normal: unset map → download then CI gate."""
    monkeypatch.delenv("MSMODELING_TEST_MAP_PATH", raising=False)
    monkeypatch.delenv("UV_NO_SYNC", raising=False)
    dest = repo_root / ".msmodeling_cache" / "test_map" / "master" / "test_map.sqlite"

    def fake_resolve(**_kwargs: Any) -> str:
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_sqlite_test_map(dest, {"tests/a.py::test_a": {"cli/a.py": ["run"]}}, built_from_commit="abc")
        return str(dest)

    monkeypatch.setattr(run_test_mod, "_resolve_gate_map", fake_resolve)
    with caplog.at_level("WARNING", logger="build"):
        assert run_test(build_options(is_test=True, suite=BuildSuite.CI_GATE)) == 0
    call = subprocess_capture.merged_output_calls[0]
    assert call["cmd"] == ["bash", str(repo_root / "scripts" / "run_ci_gate.sh")]
    assert call["env"]["MSMODELING_TEST_MAP_PATH"] == str(dest)
    assert call["env"]["UV_NO_SYNC"] == "1"
    summary = json.loads(
        (repo_root / "artifacts" / "test-reports" / "gate-summary.json").read_text(encoding="utf-8"),
    )
    assert summary["mode"] == "ci_gate"
    assert summary["test_map_path"] == str(dest)


def test_run_test_full_suite_uses_xdist(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    subprocess_capture: SubprocessRunCapture,
) -> None:
    monkeypatch.delenv("MSMODELING_TEST_MAP_PATH", raising=False)
    assert run_test(build_options(is_test=True, suite=BuildSuite.FULL)) == 0
    assert len(subprocess_capture.merged_output_calls) == 1
    call = subprocess_capture.merged_output_calls[0]
    assert call["cmd"] == ["/fake/uv", "run", "pytest", "tests", *PYTEST_XDIST_ARGS]
    summary = json.loads(
        (repo_root / "artifacts" / "test-reports" / "gate-summary.json").read_text(encoding="utf-8"),
    )
    assert summary["mode"] == "full"
    assert summary["test_map_path"] is None


def test_run_test_full_suite_propagates_pytest_exit_code(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    subprocess_capture: SubprocessRunCapture,
) -> None:
    monkeypatch.delenv("MSMODELING_TEST_MAP_PATH", raising=False)

    def fail_pytest(_cmd: list[str], **_kwargs: Any) -> int:
        return 5

    subprocess_capture.on_merged_output = fail_pytest
    assert run_test(build_options(is_test=True, suite=BuildSuite.FULL)) == 5
    summary = json.loads(
        (repo_root / "artifacts" / "test-reports" / "gate-summary.json").read_text(encoding="utf-8"),
    )
    assert summary["exit_code"] == 5
    assert summary["mode"] == "full"


def test_run_test_full_suite_applies_offline_extras(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    subprocess_capture: SubprocessRunCapture,
) -> None:
    del repo_root
    monkeypatch.delenv("MSMODELING_TEST_MAP_PATH", raising=False)
    options = build_options(
        is_test=True,
        suite=BuildSuite.FULL,
        extras={"offline": "1", "weights_prune": "1"},
    )
    assert run_test(options) == 0
    env = subprocess_capture.merged_output_calls[0]["env"]
    assert env["MSMODELING_OFFLINE"] == "1"
    assert env["MSMODELING_TEST_WEIGHTS_PRUNE"] == "1"


@pytest.mark.parametrize(
    ("suite", "script_name"),
    [
        (BuildSuite.SMOKE, "run_smoke.sh"),
        (BuildSuite.REGRESSION, "run_regression.sh"),
        (BuildSuite.BENCHMARK, "run_benchmark.sh"),
    ],
)
def test_run_test_named_suite_delegates_to_script(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    subprocess_capture: SubprocessRunCapture,
    suite: BuildSuite,
    script_name: str,
) -> None:
    monkeypatch.delenv("UV_NO_SYNC", raising=False)
    assert run_test(build_options(is_test=True, suite=suite)) == 0
    call = subprocess_capture.merged_output_calls[0]
    assert call["cmd"] == ["bash", str(repo_root / "scripts" / script_name)]
    assert call["env"]["UV_NO_SYNC"] == "1"
    summary = json.loads(
        (repo_root / "artifacts" / "test-reports" / "gate-summary.json").read_text(encoding="utf-8"),
    )
    assert summary["mode"] == suite.value


def test_run_test_delegates_env_and_tee(
    repo_root: Path,
    subprocess_capture: SubprocessRunCapture,
) -> None:
    map_file = repo_root / "map.sqlite"
    write_sqlite_test_map(map_file, {"tests/a.py::test_a": {"cli/a.py": ["run"]}}, built_from_commit="abc")

    options = build_options(
        is_test=True,
        suite=BuildSuite.CI_GATE,
        extras={
            "test_map_path": str(map_file),
            "base_branch": "develop",
            "offline": "1",
            "weights_prune": "1",
        },
    )
    assert run_test(options) == 0
    assert len(subprocess_capture.merged_output_calls) == 1
    call = subprocess_capture.merged_output_calls[0]
    assert call["cmd"] == ["bash", str(repo_root / "scripts" / "run_ci_gate.sh")]
    assert call["env"]["MSMODELING_TEST_MAP_PATH"] == str(map_file)
    assert call["env"]["MSMODELING_TEST_BASE_BRANCH"] == "develop"
    assert call["env"]["MSMODELING_OFFLINE"] == "1"
    assert call["env"]["MSMODELING_TEST_WEIGHTS_PRUNE"] == "1"
    log_path = repo_root / "artifacts" / "test-reports" / "ci_gate.log"
    assert log_path.is_file()
    assert log_path.read_text(encoding="utf-8") == "gate output\n"


def test_run_test_uses_env_test_map_path(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    subprocess_capture: SubprocessRunCapture,
) -> None:
    map_file = repo_root / "env_map.sqlite"
    write_sqlite_test_map(map_file, {"tests/a.py::test_a": {"cli/a.py": ["run"]}}, built_from_commit="abc")
    monkeypatch.setenv("MSMODELING_TEST_MAP_PATH", str(map_file))
    monkeypatch.setenv("PYTHON", "/launcher/python")

    assert run_test(build_options(is_test=True, suite=BuildSuite.CI_GATE)) == 0
    call = subprocess_capture.merged_output_calls[0]
    assert call["env"]["MSMODELING_TEST_MAP_PATH"] == str(map_file)
    assert "PYTHON" not in call["env"]


def test_run_test_propagates_subprocess_exit_code(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    subprocess_capture: SubprocessRunCapture,
) -> None:
    map_file = repo_root / "map.sqlite"
    write_sqlite_test_map(map_file, {"tests/a.py::test_a": {"cli/a.py": ["run"]}}, built_from_commit="abc")

    def fail_gate(_cmd: list[str], **_kwargs: Any) -> int:
        return 17

    subprocess_capture.on_merged_output = fail_gate

    options = build_options(
        is_test=True,
        suite=BuildSuite.CI_GATE,
        extras={"test_map_path": str(map_file)},
    )
    assert run_test(options) == 17
    summary = json.loads(
        (repo_root / "artifacts" / "test-reports" / "gate-summary.json").read_text(encoding="utf-8"),
    )
    assert summary["exit_code"] == 17
    assert summary["mode"] == "ci_gate"
    assert summary["test_map_path"] == str(map_file)


def test_cli_test_default_suite_is_full(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_uv: None,
) -> None:
    del with_uv
    del repo_root
    capture = patch_subprocess_run(monkeypatch, SubprocessRunCapture())
    monkeypatch.delenv("MSMODELING_TEST_MAP_PATH", raising=False)
    result = run_cli_main(main, ["test"], prog="build.py")
    assert result.returncode == 0
    assert capture.merged_output_calls[0]["cmd"][:4] == ["/fake/uv", "run", "pytest", "tests"]


def test_run_test_ci_gate_fail_fast_before_test_map_download(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Python/prereq fail-fast must run before any test_map download."""
    del repo_root
    order: list[str] = []

    def record_fail_fast(*, mode: str) -> None:
        order.append(f"fail_fast:{mode}")
        raise SystemExit(42)

    def record_resolve(**_kwargs: Any) -> str:
        pytest.fail("resolution must not run when bootstrap fails")

    monkeypatch.setattr("scripts.helpers.build.bootstrap.fail_fast", record_fail_fast)
    monkeypatch.setattr(run_test_mod, "_resolve_gate_map", record_resolve)
    monkeypatch.delenv("MSMODELING_TEST_MAP_PATH", raising=False)
    with pytest.raises(SystemExit) as exc_info:
        run_test(build_options(is_test=True, suite=BuildSuite.CI_GATE))
    assert exc_info.value.code == 42
    assert order == ["fail_fast:test"]


def test_run_test_ci_gate_bootstraps_once_before_resolving_map(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    subprocess_capture: SubprocessRunCapture,
) -> None:
    order: list[str] = []
    dest = repo_root / "map.sqlite"
    write_sqlite_test_map(dest, {"tests/a.py::test_a": {"cli/a.py": ["run"]}}, built_from_commit="abc")

    def record_resolve(*, uv_path: str, env: dict[str, str]) -> str:
        assert uv_path == "/fake/uv"
        assert env["UV_NO_SYNC"] == "1"
        order.append("resolve")
        return str(dest)

    def record_bootstrap(mode: str) -> str:
        order.append(f"bootstrap:{mode}")
        return "/fake/uv"

    monkeypatch.setattr(run_test_mod, "_resolve_gate_map", record_resolve)
    monkeypatch.setattr(run_test_mod, "bootstrap", record_bootstrap)
    monkeypatch.delenv("MSMODELING_TEST_MAP_PATH", raising=False)
    assert run_test(build_options(is_test=True, suite=BuildSuite.CI_GATE)) == 0
    assert order == ["bootstrap:test", "resolve"]
    assert subprocess_capture.merged_output_calls


def test_run_test_download_failure_runs_full_suite(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_uv: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    del with_uv
    del repo_root
    from scripts.helpers.build.test_map_fetch import MapFetchError

    monkeypatch.delenv("MSMODELING_TEST_MAP_PATH", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(128)))
    monkeypatch.setattr("scripts.helpers.common.pytest_runner._cgroup_cpu_limit", lambda: 32)
    order: list[str] = []
    full_calls: list[tuple[BuildSuite, tuple[str, ...], str | None]] = []

    def fail_resolve(**_kwargs: Any) -> str:
        raise MapFetchError("HTTP 404")

    def record_bootstrap(mode: str) -> str:
        order.append(f"bootstrap:{mode}")
        return "/fake/uv"

    def record_full(
        options: object,
        xdist_args: tuple[str, ...] = (),
        *,
        uv_path: str | None = None,
    ) -> int:
        order.append("full")
        full_calls.append((getattr(options, "suite"), xdist_args, uv_path))
        return 0

    monkeypatch.setattr(run_test_mod, "_resolve_gate_map", fail_resolve)
    monkeypatch.setattr(run_test_mod, "bootstrap", record_bootstrap)
    monkeypatch.setattr(run_test_mod, "_run_full_suite", record_full)
    with caplog.at_level("WARNING", logger="build"):
        assert run_test(build_options(is_test=True, suite=BuildSuite.CI_GATE)) == 0
    assert order == ["bootstrap:test", "full"]
    assert full_calls == [(BuildSuite.CI_GATE, ("-n", "32", "--dist", "worksteal"), "/fake/uv")]
    assert "running the full test suite" in caplog.text
    assert "ATOMGIT_TOKEN" in caplog.text
    assert "HTTP 404" in caplog.text


# Runs the ci_gate fallback in a nested interpreter whose pydantic imports are
# blocked, mirroring a build image that only has stdlib in the launching Python.
_PYDANTIC_BLOCKED_FALLBACK_SCRIPT = """\
import json
import sys


class _BlockPydantic:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"pydantic", "pydantic_settings"}:
            raise ImportError(f"blocked import: {fullname}")
        return None


sys.meta_path.insert(0, _BlockPydantic())

from scripts.helpers.build import run_test as rt
from scripts.helpers.build.argv import BuildOptions, BuildSuite
from scripts.helpers.build.test_map_fetch import MapFetchError

order = []
seen = {}


def fail_resolve(**_kwargs):
    raise MapFetchError("HTTP 403")


def record_bootstrap(mode):
    assert "pydantic" not in sys.modules, "pydantic was imported before bootstrap"
    order.append(f"bootstrap:{mode}")
    return "/fake/uv"


def record_full(_options, xdist_args=(), *, uv_path=None):
    order.append("full")
    seen["xdist_args"] = list(xdist_args)
    seen["uv_path"] = uv_path
    return 0


rt._resolve_gate_map = fail_resolve
rt.bootstrap = record_bootstrap
rt._run_full_suite = record_full

options = BuildOptions(
    is_test=True,
    is_local=False,
    version=None,
    version_explicit=False,
    extras={},
    suite=BuildSuite.CI_GATE,
)
code = rt.run_test(options)
assert code == 0, code
print(json.dumps({"order": order, **seen}))
"""


def test_run_test_fallback_runs_without_pydantic_in_launcher() -> None:
    """test_map fallback must not need project deps in the launching interpreter."""
    env = {key: value for key, value in os.environ.items() if key != "MSMODELING_TEST_MAP_PATH"}
    proc = subprocess.run(
        [sys.executable, "-c", _PYDANTIC_BLOCKED_FALLBACK_SCRIPT],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["order"] == ["bootstrap:test", "full"]
    assert payload["uv_path"] == "/fake/uv"
    assert payload["xdist_args"][0] == "-n"
    assert int(payload["xdist_args"][1]) >= 1
    assert payload["xdist_args"][2:] == ["--dist", "worksteal"]


def test_run_test_without_uv_install_failure_returns_1(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.helpers.build import bootstrap as bootstrap_mod

    map_file = repo_root / "x.sqlite"
    write_sqlite_test_map(map_file, {"tests/a.py::test_a": {"cli/a.py": ["run"]}}, built_from_commit="abc")
    patch_uv_in_path(monkeypatch, uv_path=None)

    def fail_install(*_args: Any, **_kwargs: Any) -> None:
        raise SystemExit(1)

    monkeypatch.setattr(bootstrap_mod, "ensure_uv", fail_install)
    monkeypatch.setattr(run_test_mod, "bootstrap", bootstrap_mod.bootstrap)
    try:
        code = run_test(
            build_options(
                is_test=True,
                suite=BuildSuite.CI_GATE,
                extras={"test_map_path": str(map_file)},
            )
        )
    except SystemExit as exc:
        code = int(exc.code or 1)
    assert code == 1


def test_run_test_syncs_ci_group_not_build(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.helpers.build import bootstrap as bootstrap_mod

    map_file = repo_root / "map.sqlite"
    write_sqlite_test_map(map_file, {"tests/a.py::test_a": {"cli/a.py": ["run"]}}, built_from_commit="abc")
    patch_uv_in_path(monkeypatch, uv_path="/fake/uv")
    capture = SubprocessRunCapture()
    patch_subprocess_run(monkeypatch, capture)
    monkeypatch.setattr(run_test_mod, "bootstrap", bootstrap_mod.bootstrap)

    assert (
        run_test(
            build_options(
                is_test=True,
                suite=BuildSuite.CI_GATE,
                extras={"test_map_path": str(map_file)},
            )
        )
        == 0
    )
    assert len(capture.sync_calls) == 1
    sync_cmd = capture.sync_calls[0]
    assert sync_cmd[sync_cmd.index("--group") + 1] == "ci"
    assert "build" not in sync_cmd[sync_cmd.index("--group") :]


def test_common_sh_skips_sync_when_parent_already_bootstrapped(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    uv_log = tmp_path / "uv.log"
    fake_uv = fake_bin / "uv"
    fake_uv.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "${UV_LOG}"\n', encoding="utf-8")
    fake_uv.chmod(0o755)

    env = dict(os.environ)
    env.pop("PYTHON", None)
    env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
    env["SCRIPT_DIR"] = str(REPO_ROOT / "scripts")
    env["UV_LOG"] = str(uv_log)
    env["UV_NO_SYNC"] = "1"
    result = subprocess.run(
        ["bash", "-c", 'source "$1"', "common-sh-test", str(REPO_ROOT / "scripts" / "lib" / "common.sh")],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert not uv_log.exists()


def test_run_test_applies_uv_and_hf_defaults(
    monkeypatch: pytest.MonkeyPatch,
    subprocess_capture: SubprocessRunCapture,
) -> None:
    monkeypatch.delenv("UV_INDEX_URL", raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    assert run_test(build_options(is_test=True, suite=BuildSuite.FULL)) == 0
    env = subprocess_capture.merged_output_calls[0]["env"]
    assert env["UV_INDEX_URL"] == "https://repo.huaweicloud.com/repository/pypi/simple"
    assert env["HF_ENDPOINT"] == "https://hf-mirror.com"


@pytest.mark.parametrize("failure", ["process", "malformed", "artifact"])
def test_ci_gate_only_falls_back_for_artifact_errors(
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    subprocess_capture: SubprocessRunCapture,
    failure: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def resolve(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd == ["/fake/uv", "run", "--no-sync", "python", "-m", "scripts.helpers.build.test_map_fetch"]
        assert kwargs["cwd"] == repo_root and kwargs["check"]
        if failure == "process":
            raise subprocess.CalledProcessError(1, cmd)
        payload = {"error": "HTTP 404"} if failure == "artifact" else {}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload))

    monkeypatch.setattr(subprocess, "run", resolve)
    code = run_test(build_options(is_test=True, suite=BuildSuite.CI_GATE))
    if failure == "artifact":
        assert code == 0
        (call,) = subprocess_capture.merged_output_calls
        assert call["cmd"][:4] == ["/fake/uv", "run", "pytest", "tests"]
        assert call["env"]["UV_NO_SYNC"] == "1"
    else:
        assert code != 0
        assert "resolver failed" in caplog.text
        assert not subprocess_capture.merged_output_calls


def test_gate_resolves_sqlite_from_clean_launcher(tmp_path: Path) -> None:
    """The -S launcher cannot use site packages. Only the project child can."""
    path = tmp_path / "valid map.sqlite"
    write_sqlite_test_map(path, {"tests/a.py::test_a": {"cli/a.py": ["run"]}}, built_from_commit="abc")
    script = """
import importlib.util
import os
import subprocess
import sys

from scripts.helpers.build.run_test import _resolve_gate_map

assert importlib.util.find_spec("pydantic") is None
run = subprocess.run

def project_run(cmd, **kwargs):
    # Model uv's interpreter boundary without syncing or touching the network.
    assert cmd[:4] == ["uv", "run", "--no-sync", "python"]
    return run([sys.executable, *cmd[4:]], **kwargs)

subprocess.run = project_run
assert _resolve_gate_map(uv_path="uv", env=dict(os.environ)) == sys.argv[1]
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("MSMODELING_TEST_MAP_")}
    env.pop("PYTHONPATH", None)
    env["MSMODELING_TEST_MAP_PATH"] = str(path)
    subprocess.run([sys.executable, "-S", "-c", script, str(path)], cwd=REPO_ROOT, env=env, check=True, timeout=60)
