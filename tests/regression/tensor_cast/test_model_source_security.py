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

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import pytest

from tensor_cast.core import model_source_security as security
from tensor_cast.model_config import RemoteSource


def _make_model_dir(path: Path) -> Path:
    path.mkdir()
    path.chmod(0o700)
    config_path = path / "config.json"
    config_path.write_text("{}", encoding="utf-8")
    config_path.chmod(0o600)
    return path


def test_local_model_source_is_normalized_to_absolute_path(tmp_path) -> None:
    model_dir = _make_model_dir(tmp_path / "model")

    source_info = security.normalize_model_source(str(model_dir), RemoteSource.huggingface)

    assert source_info.is_local_path
    assert source_info.model_id == str(model_dir.resolve())


def test_remote_model_id_prints_trust_remote_code_risk_once(capsys: pytest.CaptureFixture[str]) -> None:
    model_id = f"SecurityTest/RemoteCodeWarning-{uuid4()}"

    source_info = security.normalize_model_source(model_id, RemoteSource.huggingface)
    first_warning = capsys.readouterr().err
    security.normalize_model_source(model_id, RemoteSource.huggingface)
    second_warning = capsys.readouterr().err

    assert not source_info.is_local_path
    assert "trust_remote_code=True" in first_warning
    assert "does not provide security guarantees" in first_warning
    assert second_warning == ""


def test_remote_model_id_warning_is_thread_safe(capsys: pytest.CaptureFixture[str]) -> None:
    model_id = f"SecurityTest/ThreadedRemoteCodeWarning-{uuid4()}"

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda _: security.warn_remote_code_risk(model_id, RemoteSource.huggingface), range(32)))

    warning = capsys.readouterr().err
    assert warning.count(model_id) == 1


def test_local_model_path_rejects_symlinked_entry(tmp_path) -> None:
    model_dir = _make_model_dir(tmp_path / "model")
    target = tmp_path / "configuration_target.py"
    target.write_text("# local test target\n", encoding="utf-8")
    target.chmod(0o600)
    (model_dir / "configuration_link.py").symlink_to(target)

    with pytest.raises(ValueError, match="must not contain symlinks"):
        security.validate_local_model_path(model_dir)


def test_normalize_local_model_source_fails_closed_for_unsafe_path(tmp_path) -> None:
    model_dir = _make_model_dir(tmp_path / "model")
    (model_dir / "config_link.json").symlink_to(model_dir / "config.json")

    with pytest.raises(ValueError, match="must not contain symlinks"):
        security.normalize_model_source(str(model_dir), RemoteSource.huggingface)


def test_local_model_path_rejects_group_or_world_writable_permissions(monkeypatch, tmp_path) -> None:
    model_dir = _make_model_dir(tmp_path / "model")
    original_mode = model_dir.stat().st_mode
    monkeypatch.setattr(security, "_permission_bits_are_enforceable", lambda _: True)

    os.chmod(model_dir, 0o777)
    try:
        with pytest.raises(ValueError, match="must not be group- or world-writable"):
            security.validate_local_model_path(model_dir)
    finally:
        os.chmod(model_dir, original_mode)


def test_local_model_path_rechecks_after_successful_validation(monkeypatch, tmp_path) -> None:
    model_dir = _make_model_dir(tmp_path / "model")
    original_mode = model_dir.stat().st_mode
    monkeypatch.setattr(security, "_permission_bits_are_enforceable", lambda _: True)

    assert security.validate_local_model_path(model_dir) == model_dir.resolve()

    os.chmod(model_dir, 0o777)
    try:
        with pytest.raises(ValueError, match="must not be group- or world-writable"):
            security.validate_local_model_path(model_dir)
    finally:
        os.chmod(model_dir, original_mode)


def test_fuse_filesystem_does_not_enforce_synthetic_permission_bits(monkeypatch, tmp_path) -> None:
    model_dir = _make_model_dir(tmp_path / "model")
    original_mode = model_dir.stat().st_mode
    monkeypatch.setattr(security, "_find_mount_type", lambda _: "fuse.sshfs")

    os.chmod(model_dir, 0o777)
    try:
        assert security.validate_local_model_path(model_dir) == model_dir.resolve()
    finally:
        os.chmod(model_dir, original_mode)


def test_local_model_path_fails_closed_when_max_entries_exceeded(tmp_path) -> None:
    model_dir = _make_model_dir(tmp_path / "model")
    tokenizer_path = model_dir / "tokenizer.json"
    tokenizer_path.write_text("{}", encoding="utf-8")
    tokenizer_path.chmod(0o600)

    with pytest.raises(ValueError, match="maximum validation entry count"):
        security.validate_local_model_path(model_dir, max_entries=1)


def test_local_model_path_fails_closed_when_max_depth_exceeded(tmp_path) -> None:
    model_dir = _make_model_dir(tmp_path / "model")
    nested_dir = model_dir / "level1"
    nested_dir.mkdir()
    nested_dir.chmod(0o700)
    nested_config_path = nested_dir / "config.json"
    nested_config_path.write_text("{}", encoding="utf-8")
    nested_config_path.chmod(0o600)

    with pytest.raises(ValueError, match="maximum validation depth"):
        security.validate_local_model_path(model_dir, max_depth=0)


def test_local_model_path_wraps_os_walk_errors(monkeypatch, tmp_path) -> None:
    model_dir = _make_model_dir(tmp_path / "model")
    blocked_path = model_dir / "blocked"

    def fake_walk(root, followlinks=False, onerror=None):
        error = OSError("permission denied")
        error.filename = os.fspath(blocked_path)
        onerror(error)
        yield from ()

    monkeypatch.setattr(security.os, "walk", fake_walk)

    with pytest.raises(ValueError, match=f"Failed to inspect local model path entry: {blocked_path}") as exc_info:
        security.validate_local_model_path(model_dir)

    assert isinstance(exc_info.value.__cause__, OSError)
    assert exc_info.value.__cause__.filename == os.fspath(blocked_path)


def test_missing_explicit_local_path_raises_instead_of_remote_fallback(tmp_path) -> None:
    missing = tmp_path / "no_such_model"

    with pytest.raises(FileNotFoundError, match="Local model path does not exist:"):
        security.normalize_model_source(str(missing), RemoteSource.huggingface)


def test_missing_dot_relative_local_path_raises(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError, match="Local model path does not exist"):
        security.normalize_model_source("./no_such_model", RemoteSource.huggingface)


def test_bare_org_name_with_existing_prefix_stays_remote(tmp_path, monkeypatch) -> None:
    """A bare org/name spelling is always a repo id, even if org exists as a cwd dir."""
    (tmp_path / "models").mkdir()
    monkeypatch.chdir(tmp_path)

    source_info = security.normalize_model_source("models/no_such_model", RemoteSource.huggingface, warn_remote=False)
    assert source_info.is_local_path is False
    assert source_info.model_id == "models/no_such_model"


def test_tilde_user_path_is_treated_as_local_path() -> None:
    # Path.expanduser() raises RuntimeError for an unknown ~user on POSIX, so
    # probe the heuristic directly (os.path.expanduser leaves the string intact).
    assert security._looks_like_local_path("~no_such_user_xyz/no_such_model") is True
    with pytest.raises(FileNotFoundError, match="Local model path does not exist"):
        security.normalize_model_source("~/no_such_model_xyz", RemoteSource.huggingface)


def test_pr_example_missing_multilevel_relative_path_raises() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(repo_root)
        with pytest.raises(FileNotFoundError, match="Local model path does not exist"):
            security.normalize_model_source("tests/assets/model_config/no_such_model", RemoteSource.huggingface)


def test_multilevel_relative_path_with_existing_prefix_raises(tmp_path, monkeypatch) -> None:
    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="Local model path does not exist"):
        security.normalize_model_source("pkg/sub/no_such_model", RemoteSource.huggingface, warn_remote=False)
    # Two-part org/name spelling remains a remote repo id even when org exists.
    info = security.normalize_model_source("pkg/no_such_model", RemoteSource.huggingface, warn_remote=False)
    assert info.is_local_path is False
