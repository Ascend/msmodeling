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

"""Tests for common.pytest_runner."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.helpers._paths import REPO_ROOT
from scripts.helpers.common.pytest_runner import (
    PYTEST_IGNORE_ADDOPTS,
    _cgroup_cpu_limit,
    _parse_collect_only_node_ids,
    _parse_not_found_node_ids,
    _parse_plugin_node_ids,
    _read_cpu_max,
    _read_cpu_quota_files,
    _run_collect_only,
    _whole_cpus,
    build_pytest_cmd,
    collect_all_test_node_ids,
    collect_test_node_ids,
    count_collected_tests,
    filter_collectable_node_ids,
    schedulable_cpu_count,
    xdist_worker_args,
)
from tests.helpers.fake_subprocess import FakeCompleted

# ---------------------------------------------------------------------------
# PYTEST_IGNORE_ADDOPTS
# ---------------------------------------------------------------------------


def test_pytest_ignore_addopts_value() -> None:
    assert PYTEST_IGNORE_ADDOPTS == ["-o", "addopts="]


# ---------------------------------------------------------------------------
# xdist_worker_args
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _unlimited_cgroup_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep worker-count assertions off this process's real CPU quota."""
    monkeypatch.setattr("scripts.helpers.common.pytest_runner._cgroup_cpu_limit", lambda: None)


def test_xdist_worker_args_zero_returns_empty() -> None:
    assert xdist_worker_args(0) == []


def test_xdist_worker_args_positive_caps_at_cpu_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert xdist_worker_args(3) == ["-n", "3", "--dist", "worksteal"]


def test_xdist_worker_args_limited_by_affinity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(2)))
    assert xdist_worker_args(100) == ["-n", "2", "--dist", "worksteal"]


def test_xdist_worker_args_affinity_error_uses_cpu_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(_pid: int) -> set[int]:
        raise OSError("affinity unavailable")

    monkeypatch.setattr(os, "sched_getaffinity", _boom)
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert xdist_worker_args(5) == ["-n", "1", "--dist", "worksteal"]


def test_xdist_worker_args_caps_at_cgroup_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(128)))
    monkeypatch.setattr("scripts.helpers.common.pytest_runner._cgroup_cpu_limit", lambda: 32)
    assert schedulable_cpu_count() == 32
    assert xdist_worker_args(4000) == ["-n", "32", "--dist", "worksteal"]


def test_read_cpu_max_unlimited_and_quota(tmp_path: Path) -> None:
    unlimited = tmp_path / "unlimited"
    unlimited.write_text("max 100000\n", encoding="utf-8")
    assert _read_cpu_max(unlimited) is None
    quota = tmp_path / "quota"
    quota.write_text("3200000 100000\n", encoding="utf-8")
    assert _read_cpu_max(quota) == 32


def test_cgroup_cpu_limit_returns_v2_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("scripts.helpers.common.pytest_runner._read_cpu_max", lambda _path: 16)
    assert _cgroup_cpu_limit() == 16


def test_read_cpu_quota_files_missing_unlimited_and_invalid(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    assert _read_cpu_quota_files(missing, missing) is None
    period = tmp_path / "period"
    period.write_text("100000\n", encoding="utf-8")
    unlimited = tmp_path / "unlimited"
    unlimited.write_text("-1\n", encoding="utf-8")
    assert _read_cpu_quota_files(unlimited, period) is None
    invalid = tmp_path / "invalid"
    invalid.write_text("nope\n", encoding="utf-8")
    assert _read_cpu_quota_files(invalid, period) is None
    assert _whole_cpus("0", "100000") is None
    assert _whole_cpus("100000", "0") is None


# ---------------------------------------------------------------------------
# collect_test_node_ids
# ---------------------------------------------------------------------------


def test_collect_test_node_ids_empty_targets_returns_empty_tuple() -> None:
    assert collect_test_node_ids([], marker="not npu") == ()


def test_collect_all_test_node_ids_skips_marker_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_stdout = (
        "tests/regression/cli/test_generate_comm_microbench.py: 2\n"
        "tests/regression/cli/test_generate_comm_microbench.py::test_plain\n"
        "tests/regression/cli/test_generate_comm_microbench.py"
        "::test_run_bench_kernel_no_sync_returns_positive_duration\n"
    )
    captured: list[list[str]] = []
    envs: list[dict[str, str] | None] = []

    def _fake_run(cmd: list[str], **kw: object) -> FakeCompleted:
        captured.append(cmd)
        env = kw.get("env")
        envs.append(env if isinstance(env, dict) else None)
        return FakeCompleted(0, fake_stdout, "")

    monkeypatch.setenv("PYTEST_ADDOPTS", "-q -m 'not npu and not nightly and not network'")
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw23")
    monkeypatch.setenv("COV_CORE_DATAFILE", ".coverage.worker")
    monkeypatch.setattr("scripts.helpers.common.pytest_runner.subprocess.run", _fake_run)
    npu_node = (
        "tests/regression/cli/test_generate_comm_microbench.py::test_run_bench_kernel_no_sync_returns_positive_duration"
    )
    result = collect_all_test_node_ids(["tests/regression/cli/test_generate_comm_microbench.py"])
    assert result == (
        "tests/regression/cli/test_generate_comm_microbench.py::test_plain",
        npu_node,
    )
    cmd = captured[0]
    pytest_idx = cmd.index("pytest")
    assert "-qq" in cmd
    assert "no:cov" in cmd
    assert "no:xdist" in cmd
    assert "scripts.helpers.common.pytest_collect_ids" in cmd
    marker_idx = cmd.index("-m", pytest_idx + 1)
    assert cmd[marker_idx + 1] == "npu or not npu"
    assert envs[0] is not None
    assert envs[0].get("MSMODELING_COLLECT_NODE_IDS")
    assert "PYTEST_ADDOPTS" not in envs[0]
    assert "PYTEST_XDIST_WORKER" not in envs[0]
    assert "COV_CORE_DATAFILE" not in envs[0]


def test_collect_all_test_node_ids_keeps_parameter_ids_with_spaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node_id = "tests/regression/cli/test_demo.py::test_case[hello world]"

    def _fake_run(_cmd: list[str], **kw: object) -> FakeCompleted:
        env = kw.get("env")
        assert isinstance(env, dict)
        with open(env["MSMODELING_COLLECT_NODE_IDS"], "w", encoding="utf-8") as handle:
            handle.write(f"/repo/{node_id}\n")
        return FakeCompleted(0, "tests/regression/cli/test_demo.py: 1\n", "")

    monkeypatch.setattr("scripts.helpers.common.pytest_runner.subprocess.run", _fake_run)
    assert collect_all_test_node_ids(["tests/regression/cli/test_demo.py"]) == (node_id,)


def test_parse_plugin_node_ids_keeps_spaces_and_stdout_fallback_uses_first_token() -> None:
    node_id = "tests/a.py::test_case[hello world]"
    assert _parse_plugin_node_ids(f"{node_id}\n") == (node_id,)
    assert _parse_collect_only_node_ids(f"{node_id} extra\n") == ("tests/a.py::test_case[hello",)


def test_run_collect_only_returns_completed_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_stdout = "tests/smoke/test_a.py::test_foo\n"

    def _fake_run(cmd: list[str], **_kw: object) -> FakeCompleted:
        del cmd
        return FakeCompleted(0, fake_stdout, "")

    monkeypatch.setattr("scripts.helpers.common.pytest_runner.subprocess.run", _fake_run)
    proc = _run_collect_only(["tests/smoke/test_a.py::test_foo"], marker="not npu")
    assert proc.returncode == 0
    assert "tests/smoke/test_a.py::test_foo" in proc.stdout


def test_parse_not_found_node_ids_multiline_stderr() -> None:
    stderr = "ERROR: not found: tests/a.py::test_one\nsome other line\nERROR: not found: tests/b.py::test_two\n"
    assert _parse_not_found_node_ids(stderr) == frozenset({"tests/a.py::test_one", "tests/b.py::test_two"})


def test_parse_not_found_node_ids_normalizes_absolute_paths() -> None:
    stderr = "ERROR: not found: /build/msmodeling/tests/a.py::test_one\nERROR: not found: tests/b.py::test_two \n"
    assert _parse_not_found_node_ids(stderr) == frozenset({"tests/a.py::test_one", "tests/b.py::test_two"})


def test_filter_collectable_node_ids_exit_four_partial_stale_returns_valid_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stale = "tests/regression/cli/test_b.py::test_stale"
    valid = "tests/regression/cli/test_a.py::test_a"

    def _fake_run(cmd: list[str], **_kw: object) -> FakeCompleted:
        del cmd
        return FakeCompleted(
            4,
            "",
            f"ERROR: not found: /abs/repo/{stale}\n(no match in any of [<Module test_b.py>])",
        )

    monkeypatch.setattr("scripts.helpers.common.pytest_runner._run_collect_only", _fake_run)
    result = filter_collectable_node_ids((valid, stale), marker="not npu")
    assert result == (valid,)


def test_filter_collectable_node_ids_all_stale_skips_per_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collect_calls: list[tuple[str, ...]] = []
    stale = "tests/regression/cli/test_old.py::test_renamed"

    def _fake_run(cmd: list[str], **_kw: object) -> FakeCompleted:
        collect_calls.append(tuple(arg for arg in cmd if "::" in arg))
        return FakeCompleted(
            4,
            "",
            f"ERROR: not found: {stale}\n(no match in any of [<Module test_old.py>])",
        )

    monkeypatch.setattr("scripts.helpers.common.pytest_runner._run_collect_only", _fake_run)
    assert filter_collectable_node_ids((stale,), marker="not npu") == ()
    assert collect_calls == [(stale,)]


def test_filter_collectable_node_ids_exit_zero_summary_stdout_returns_all_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_a = "tests/regression/cli/test_a.py::test_a"
    valid_b = "tests/regression/cli/test_b.py::test_b"

    def _fake_run(cmd: list[str], **_kw: object) -> FakeCompleted:
        del cmd
        return FakeCompleted(
            0,
            "========================= 2 tests collected in 0.01s =========================\n",
            "",
        )

    monkeypatch.setattr("scripts.helpers.common.pytest_runner._run_collect_only", _fake_run)
    result = filter_collectable_node_ids((valid_a, valid_b), marker="not npu")
    assert result == (valid_a, valid_b)


def test_filter_collectable_node_ids_exit_four_unparseable_stderr_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.helpers._config import ConfigError

    def _fake_run(cmd: list[str], **_kw: object) -> FakeCompleted:
        del cmd
        return FakeCompleted(4, "", "internal pytest error without not-found lines")

    monkeypatch.setattr("scripts.helpers.common.pytest_runner._run_collect_only", _fake_run)
    with pytest.raises(ConfigError, match="unparseable stderr"):
        filter_collectable_node_ids(("tests/regression/cli/test_a.py::test_a",), marker="not npu")


def test_filter_collectable_node_ids_expands_parametrized_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = "tests/regression/web_ui/test_integrity.py::test_all_fields_have_ui_props"
    expanded = f"{parent}[text_generate]"
    unrelated = "tests/regression/web_ui/test_integrity.py::test_other[text_generate]"

    def _fake_run(cmd: list[str], **_kw: object) -> FakeCompleted:
        del cmd
        return FakeCompleted(0, f"{expanded}\n{unrelated}\n", "")

    monkeypatch.setattr("scripts.helpers.common.pytest_runner._run_collect_only", _fake_run)
    assert filter_collectable_node_ids((parent,), marker="not npu") == (expanded,)


def test_web_ui_integrity_targets_are_parametrized() -> None:
    path = Path("tests/regression/web_ui/test_integrity.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parametrized = {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(dec, ast.Call) and getattr(dec.func, "attr", None) == "parametrize"
            for dec in node.decorator_list
        )
    }
    assert parametrized == {
        "test_all_fields_have_ui_props",
        "test_validator_has_ui_entry",
        "test_validator_ui_fields_exist",
        "test_ui_choices_is_subset_of_param_choices",
    }


def test_filter_collectable_node_ids_exit_five_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_run(cmd: list[str], **_kw: object) -> FakeCompleted:
        del cmd
        return FakeCompleted(5, "", "")

    monkeypatch.setattr("scripts.helpers.common.pytest_runner._run_collect_only", _fake_run)
    assert filter_collectable_node_ids(("tests/regression/cli/test_a.py::test_a",), marker="not npu") == ()


def test_collect_test_node_ids_parses_node_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_stdout = "tests/smoke/test_a.py::test_foo\ntests/regression/test_b.py::test_bar\nother noise\n"
    monkeypatch.setattr(
        "scripts.helpers.common.pytest_runner.subprocess.run",
        lambda *a, **kw: FakeCompleted(0, fake_stdout, ""),
    )
    assert collect_test_node_ids(["tests/smoke", "tests/regression"], marker="not npu") == (
        "tests/smoke/test_a.py::test_foo",
        "tests/regression/test_b.py::test_bar",
    )


def test_collect_test_node_ids_empty_stdout_returns_empty_tuple(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "scripts.helpers.common.pytest_runner.subprocess.run",
        lambda *a, **kw: FakeCompleted(0, "", ""),
    )
    assert collect_test_node_ids(["tests/smoke"], marker="not npu") == ()


def test_collect_test_node_ids_exit_code_five_treated_as_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "scripts.helpers.common.pytest_runner.subprocess.run",
        lambda *a, **kw: FakeCompleted(5, "", ""),
    )
    assert collect_test_node_ids(["tests/smoke"], marker="not npu") == ()


def test_collect_test_node_ids_nonzero_exit_raises_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.helpers._config import ConfigError

    monkeypatch.setattr(
        "scripts.helpers.common.pytest_runner.subprocess.run",
        lambda *a, **kw: FakeCompleted(1, "", "error"),
    )
    with pytest.raises(ConfigError, match="collect-only failed"):
        collect_test_node_ids(["tests/smoke"], marker="not npu")


def test_collect_test_node_ids_includes_ignore_addopts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: object) -> FakeCompleted:
        captured.append(cmd)
        return FakeCompleted(0, "", "")

    monkeypatch.setattr("scripts.helpers.common.pytest_runner.subprocess.run", _fake_run)
    collect_test_node_ids(["tests/smoke"], marker="not npu")
    assert PYTEST_IGNORE_ADDOPTS[0] in captured[0]
    assert "-m" in captured[0]
    assert "not npu" in captured[0]


# ---------------------------------------------------------------------------
# count_collected_tests
# ---------------------------------------------------------------------------


def test_count_collected_tests_empty_targets_returns_zero() -> None:
    assert count_collected_tests([], marker="not npu") == 0


def test_count_collected_tests_parses_node_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_stdout = "tests/smoke/test_a.py::test_foo\ntests/regression/test_b.py::test_bar\nother noise\n"
    monkeypatch.setattr(
        "scripts.helpers.common.pytest_runner.subprocess.run",
        lambda *a, **kw: FakeCompleted(0, fake_stdout, ""),
    )
    assert count_collected_tests(["tests/smoke", "tests/regression"], marker="not npu") == 2


def test_count_collected_tests_empty_stdout_returns_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "scripts.helpers.common.pytest_runner.subprocess.run",
        lambda *a, **kw: FakeCompleted(0, "", ""),
    )
    assert count_collected_tests(["tests/smoke"], marker="not npu") == 0


def test_count_collected_tests_exit_code_five_treated_as_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "scripts.helpers.common.pytest_runner.subprocess.run",
        lambda *a, **kw: FakeCompleted(5, "", ""),
    )
    assert count_collected_tests(["tests/smoke"], marker="not npu") == 0


def test_count_collected_tests_nonzero_exit_raises_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.helpers._config import ConfigError

    monkeypatch.setattr(
        "scripts.helpers.common.pytest_runner.subprocess.run",
        lambda *a, **kw: FakeCompleted(1, "", "error"),
    )
    with pytest.raises(ConfigError, match="collect-only failed"):
        count_collected_tests(["tests/smoke"], marker="not npu")


def test_count_collected_tests_includes_ignore_addopts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: object) -> FakeCompleted:
        captured.append(cmd)
        return FakeCompleted(0, "", "")

    monkeypatch.setattr("scripts.helpers.common.pytest_runner.subprocess.run", _fake_run)
    count_collected_tests(["tests/smoke"], marker="not npu")
    assert PYTEST_IGNORE_ADDOPTS[0] in captured[0]
    assert "-m" in captured[0]
    assert "not npu" in captured[0]


# ---------------------------------------------------------------------------
# build_pytest_cmd
# ---------------------------------------------------------------------------


def test_build_pytest_cmd_includes_ignore_addopts_and_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    cmd = build_pytest_cmd(
        "python",
        ["tests/smoke/"],
        marker="not npu",
        collected_count=1,
        extra_args=[],
    )
    assert cmd[0] == "python"
    assert "-m" in cmd
    assert "pytest" in cmd
    assert PYTEST_IGNORE_ADDOPTS[0] in cmd
    assert "not npu" in cmd
    assert "-vv" in cmd


def test_build_pytest_cmd_assembles_expected_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    cmd = build_pytest_cmd(
        "/usr/bin/python",
        ["tests/smoke", "tests/regression"],
        marker="not npu and not nightly",
        collected_count=2,
        extra_args=["--junit-xml=out.xml"],
    )
    assert cmd[:4] == ["/usr/bin/python", "-m", "pytest", "tests/smoke"]
    assert "tests/regression" in cmd
    assert PYTEST_IGNORE_ADDOPTS[0] in cmd
    assert "-m" in cmd
    assert "not npu and not nightly" in cmd
    assert "-n" in cmd
    assert "2" in cmd
    assert "--dist" in cmd
    assert "worksteal" in cmd
    assert "-vv" in cmd
    assert "--tb=short" in cmd
    assert "--durations=20" in cmd
    assert "--disable-warnings" in cmd
    assert "--junit-xml=out.xml" in cmd


def test_build_pytest_cmd_zero_collected_omits_xdist() -> None:
    cmd = build_pytest_cmd(
        "python",
        ["tests/smoke"],
        marker="not npu",
        collected_count=0,
        extra_args=[],
    )
    assert "-n" not in cmd
    assert "--dist" not in cmd


# Runs a collect failure in a nested interpreter whose project deps are blocked,
# mirroring a launching Python without pydantic.
_PYDANTIC_BLOCKED_COLLECT_FAILURE_SCRIPT = """\
import subprocess
import sys


class _BlockPydantic:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"pydantic", "pydantic_settings"}:
            raise ImportError(f"blocked import: {fullname}")
        return None


sys.meta_path.insert(0, _BlockPydantic())

from scripts.helpers._errors import ConfigError
from scripts.helpers.common import pytest_runner

assert "scripts.helpers._config" not in sys.modules, "importing pytest_runner loaded _config"
pytest_runner._run_collect_only = lambda *_args, **_kwargs: subprocess.CompletedProcess(
    ["pytest"],
    2,
    stdout="",
    stderr="boom: collection exploded",
)

try:
    pytest_runner.collect_test_node_ids(["tests/fake.py"], marker="unit")
except ConfigError as exc:
    message = str(exc)
    assert "exit 2" in message, message
    assert "collection exploded" in message, message
else:
    raise AssertionError("ConfigError not raised")

assert "pydantic" not in sys.modules, "pydantic was imported on the collect failure path"
print("ok")
"""


def test_collect_failure_reports_exit_code_without_pydantic() -> None:
    """Collect failures must keep pytest's exit code/stderr when pydantic is absent."""
    proc = subprocess.run(
        [sys.executable, "-c", _PYDANTIC_BLOCKED_COLLECT_FAILURE_SCRIPT],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "ok"
