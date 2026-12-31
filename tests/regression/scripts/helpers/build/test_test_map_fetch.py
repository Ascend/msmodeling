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

"""Tests for scripts.helpers.build.test_map_fetch and defaults."""

from __future__ import annotations

import json
import os
import stat
import sys
from io import BytesIO
from typing import TYPE_CHECKING
from urllib.error import HTTPError

import urllib.request

import pytest

from scripts.helpers import defaults
from scripts.helpers.build.test_map_fetch import (
    MapFetchError,
    _main,
    _validate_test_map_file,
    download_test_map,
    resolve_test_map_path,
)
from scripts.helpers.common.test_map_sqlite import read_sqlite_snapshot, write_sqlite_test_map
from scripts.helpers.defaults import build_test_map_url, default_test_map_path

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _artifact_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MSMODELING_TEST_MAP_URL_TEMPLATE", raising=False)
    monkeypatch.delenv("MSMODELING_TEST_MAP_REPOSITORY", raising=False)
    monkeypatch.delenv("MSMODELING_TEST_MAP_SQLITE_SHA256", raising=False)


def test_gate_defaults_match_download_and_cache() -> None:
    filename = f"test_map.{defaults.TEST_MAP_GATE_FORMAT}"
    assert default_test_map_path(base_branch="master").name == filename
    assert build_test_map_url("master").endswith(f"/raw/{filename}?ref=test-map/master")


@pytest.fixture
def json_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(defaults, "TEST_MAP_GATE_FORMAT", "json")


def test_cached_sqlite_needs_no_publisher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = default_test_map_path(cache_dir=tmp_path, base_branch="master").with_suffix(".sqlite")
    write_sqlite_test_map(path, {"tests/a.py::test_a": {"cli/a.py": ["run"]}}, built_from_commit="abc")
    missing = str(tmp_path / "missing.sqlite")
    assert resolve_test_map_path(configured=missing, base_branch="master", cache_dir=tmp_path) == path


@pytest.mark.parametrize("configured", [None, "missing.json"])
@pytest.mark.usefixtures("json_mode")
def test_default_download_uses_only_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: str | None
) -> None:
    monkeypatch.setenv("ATOMGIT_TOKEN", "test-token")
    urls = []

    def fetch(request: urllib.request.Request) -> BytesIO:
        urls.append(request.full_url)
        return BytesIO(b'{"map": {}}')

    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", fetch)
    local = str(tmp_path / configured) if configured else None
    path = resolve_test_map_path(configured=local, base_branch="master", cache_dir=tmp_path)
    assert path.name == "test_map.json"
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert resolve_test_map_path(configured=local, base_branch="master", cache_dir=tmp_path) == path
    assert urls == [build_test_map_url("master")]
    assert urls[0].endswith("/raw/test_map.json?ref=test-map/master")


@pytest.mark.usefixtures("json_mode")
def test_build_test_map_url_keeps_branch_slash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MSMODELING_TEST_MAP_REPOSITORY", "example/artifacts")
    url = build_test_map_url("poc/AiClusterHub")
    assert url == ("https://gitcode.com/api/v5/repos/example/artifacts/raw/test_map.json?ref=test-map/poc/AiClusterHub")


@pytest.mark.usefixtures("json_mode")
def test_build_test_map_url_supports_ci_artifact_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "MSMODELING_TEST_MAP_URL_TEMPLATE",
        "https://gitcode.com/example/artifacts/-/raw/test-map/{branch}/test_map.json",
    )

    assert build_test_map_url("release/1.0") == (
        "https://gitcode.com/example/artifacts/-/raw/test-map/release/1.0/test_map.json"
    )


def test_build_test_map_url_encodes_branch_query_characters() -> None:
    url = build_test_map_url("release/1.0&candidate?#fragment")

    assert url.endswith("test-map/release/1.0%26candidate%3F%23fragment")


@pytest.mark.usefixtures("json_mode")
def test_build_test_map_url_requires_explicit_custom_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "MSMODELING_TEST_MAP_URL_TEMPLATE",
        "https://artifacts.example.com/test-map/{branch}.json",
    )

    with pytest.raises(ValueError, match="not allowed"):
        build_test_map_url("master")

    monkeypatch.setenv("MSMODELING_TEST_MAP_ALLOWED_HOSTS", "artifacts.example.com")
    assert build_test_map_url("master") == "https://artifacts.example.com/test-map/master.json"


@pytest.mark.parametrize(
    "template",
    (
        "https://example.com/no-placeholder.json",
        "https://gitcode.com/{branch}/{unknown}.json",
        "file:///tmp/{branch}/test_map.json",
        "https://user:secret@example.com/{branch}/test_map.json",
    ),
)
def test_build_test_map_url_rejects_unsafe_template(
    monkeypatch: pytest.MonkeyPatch,
    template: str,
) -> None:
    monkeypatch.setenv("MSMODELING_TEST_MAP_URL_TEMPLATE", template)

    with pytest.raises(ValueError):
        build_test_map_url("master")


@pytest.mark.usefixtures("json_mode")
def test_default_test_map_path_is_branch_scoped() -> None:
    path = default_test_map_path(cache_dir=".msmodeling_cache", base_branch="poc/AiClusterHub")
    assert path.as_posix() == ".msmodeling_cache/test_map/poc/AiClusterHub/test_map.json"


def test_resolve_downloads_and_reuses_sqlite_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "source.sqlite"
    mapping = {"tests/a.py::test_a": {"tensor_cast/a.py": []}}
    write_sqlite_test_map(source, mapping, built_from_commit="abc")
    monkeypatch.setenv("MSMODELING_TEST_MAP_URL_TEMPLATE", "https://artifacts.example.com/{branch}.sqlite?download=1")
    monkeypatch.setenv("MSMODELING_TEST_MAP_ALLOWED_HOSTS", "artifacts.example.com")
    requests: list[str] = []

    def fake_fetch(request: urllib.request.Request) -> BytesIO:
        requests.append(request.full_url)
        return BytesIO(source.read_bytes())

    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", fake_fetch)
    dest = resolve_test_map_path(configured=None, base_branch="master", cache_dir=tmp_path / "cache")
    assert dest.name == "test_map.sqlite"
    assert dest.read_bytes() == source.read_bytes()
    if os.name == "posix":
        assert stat.S_IMODE(dest.stat().st_mode) == 0o640
    assert read_sqlite_snapshot(dest) == (mapping, "abc")
    assert resolve_test_map_path(configured=None, base_branch="master", cache_dir=tmp_path / "cache") == dest
    assert resolve_test_map_path(configured=str(source), base_branch="master") == source
    assert requests == ["https://artifacts.example.com/master.sqlite?download=1"]


def test_download_rejects_corrupt_sqlite_without_replacing_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "test_map.sqlite"
    write_sqlite_test_map(dest, {"tests/a.py::test_a": {"tensor_cast/a.py": []}}, built_from_commit="abc")
    original = dest.read_bytes()
    if os.name == "posix":
        dest.chmod(0o600)
    monkeypatch.setenv("MSMODELING_TEST_MAP_URL_TEMPLATE", "https://artifacts.example.com/{branch}.sqlite")
    monkeypatch.setenv("MSMODELING_TEST_MAP_ALLOWED_HOSTS", "artifacts.example.com")
    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", lambda request: BytesIO(original[:64]))

    with pytest.raises(MapFetchError, match="SQLite validation failed"):
        download_test_map(base_branch="master", dest=dest)

    assert dest.read_bytes() == original
    if os.name == "posix":
        assert stat.S_IMODE(dest.stat().st_mode) == 0o600
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.usefixtures("json_mode")
def test_resolve_uses_existing_valid_file(tmp_path: Path) -> None:
    map_file = tmp_path / "map.json"
    map_file.write_text('{"schema_version": 1}', encoding="utf-8")
    assert resolve_test_map_path(configured=str(map_file), base_branch="master") == map_file


@pytest.mark.usefixtures("json_mode")
def test_resolve_redownloads_corrupt_configured_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("not-json", encoding="utf-8")
    monkeypatch.setenv("MSMODELING_TEST_MAP_URL_TEMPLATE", "https://gitcode.com/{branch}/test_map.json")
    dest = tmp_path / "cache" / "test_map" / "master" / "test_map.json"

    def fake_download(*, base_branch: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('{"ok": true}', encoding="utf-8")

    monkeypatch.setattr(
        "scripts.helpers.build.test_map_fetch.download_test_map",
        fake_download,
    )
    with caplog.at_level("WARNING"):
        path = resolve_test_map_path(
            configured=str(bad),
            base_branch="master",
            cache_dir=tmp_path / "cache",
        )
    assert path == dest
    assert "not valid UTF-8 JSON" in caplog.text


@pytest.mark.usefixtures("json_mode")
def test_resolve_downloads_when_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("MSMODELING_TEST_MAP_URL_TEMPLATE", "https://gitcode.com/{branch}/test_map.json")
    dest = tmp_path / "cache" / "test_map" / "master" / "test_map.json"

    def fake_download(*, base_branch: str, dest: Path) -> None:
        assert base_branch == "master"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('{"ok": true}', encoding="utf-8")

    monkeypatch.setattr(
        "scripts.helpers.build.test_map_fetch.download_test_map",
        fake_download,
    )
    with caplog.at_level("WARNING"):
        path = resolve_test_map_path(
            configured=str(tmp_path / "missing.json"),
            base_branch="master",
            cache_dir=tmp_path / "cache",
        )
    assert path == dest
    assert path.is_file()
    assert "not a readable file" in caplog.text


@pytest.mark.usefixtures("json_mode")
def test_resolve_reuses_valid_branch_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MSMODELING_TEST_MAP_URL_TEMPLATE", "https://gitcode.com/{branch}/test_map.json")
    dest = tmp_path / "cache" / "test_map" / "master" / "test_map.json"
    dest.parent.mkdir(parents=True)
    dest.write_text('{"cached": true}', encoding="utf-8")
    calls: list[str] = []

    def fake_download(*, base_branch: str, dest: Path) -> None:
        calls.append(base_branch)
        raise AssertionError("should not download")

    monkeypatch.setattr(
        "scripts.helpers.build.test_map_fetch.download_test_map",
        fake_download,
    )
    path = resolve_test_map_path(configured=None, base_branch="master", cache_dir=tmp_path / "cache")
    assert path == dest
    assert calls == []


@pytest.mark.usefixtures("json_mode")
def test_download_http_error_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATOMGIT_TOKEN", "test-token")

    def fake_fetch(request: object) -> object:
        assert getattr(request, "get_header")("Authorization") == "Bearer test-token"
        assert "test-token" not in getattr(request, "full_url")
        raise HTTPError(getattr(request, "full_url"), 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]

    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", fake_fetch)
    with pytest.raises(MapFetchError, match="HTTP 404"):
        download_test_map(base_branch="master", dest=tmp_path / "test_map.json")


@pytest.mark.usefixtures("json_mode")
def test_download_custom_host_omits_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ATOMGIT_TOKEN", raising=False)
    monkeypatch.setenv(
        "MSMODELING_TEST_MAP_URL_TEMPLATE",
        "https://artifacts.example.com/test-map/{branch}.json",
    )
    monkeypatch.setenv("MSMODELING_TEST_MAP_ALLOWED_HOSTS", "artifacts.example.com")

    def fake_fetch(request: object) -> object:
        assert getattr(request, "get_header")("Authorization") is None
        raise HTTPError(getattr(request, "full_url"), 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]

    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", fake_fetch)
    with pytest.raises(MapFetchError, match="HTTP 404"):
        download_test_map(base_branch="master", dest=tmp_path / "test_map.json")


def test_gitcode_subdomain_receives_token_other_hosts_do_not() -> None:
    from scripts.helpers.build.test_map_fetch import _receives_gitcode_token

    assert _receives_gitcode_token("https://gitcode.com/test_map.json")
    assert _receives_gitcode_token("https://raw.gitcode.com/test_map.json")
    assert _receives_gitcode_token("https://api.gitcode.com/test_map.json")
    assert not _receives_gitcode_token("https://notgitcode.com/test_map.json")
    assert not _receives_gitcode_token("https://artifacts.example.com/test_map.json")


def test_redirect_drops_token_outside_gitcode() -> None:
    from scripts.helpers.build.test_map_fetch import _TokenBoundRedirectHandler

    handler = _TokenBoundRedirectHandler()
    request = urllib.request.Request(
        "https://gitcode.com/api/v5/repos/example/artifacts/raw/test_map.json",
        headers={"Authorization": "Bearer test-token"},
    )
    stayed = handler.redirect_request(
        request,
        None,
        302,
        "Found",
        {},
        "https://api.gitcode.com/api/v5/repos/example/artifacts/raw/test_map.json",
    )
    left = handler.redirect_request(
        request,
        None,
        302,
        "Found",
        {},
        "https://artifacts.example.com/test_map.json",
    )
    assert stayed is not None
    assert stayed.get_header("Authorization") == "Bearer test-token"
    assert left is not None
    assert left.get_header("Authorization") is None


def test_fetch_opens_with_token_bound_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.helpers.build.test_map_fetch import _TokenBoundRedirectHandler, _fetch

    seen: dict[str, object] = {}

    class _Opener:
        def open(self, request: object, timeout: float = 0) -> object:
            seen["request"] = request
            seen["timeout"] = timeout
            return object()

    def fake_build_opener(*handlers: object) -> _Opener:
        seen["handlers"] = handlers
        return _Opener()

    monkeypatch.setattr(
        "scripts.helpers.build.test_map_fetch.urllib.request.build_opener",
        fake_build_opener,
    )
    request = urllib.request.Request("https://gitcode.com/test_map.json")
    assert _fetch(request) is not None
    assert seen["request"] is request
    assert seen["timeout"] == 30
    handlers = seen["handlers"]
    assert handlers == (_TokenBoundRedirectHandler,)


@pytest.mark.usefixtures("json_mode")
def test_download_refuses_without_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.delenv("ATOMGIT_TOKEN", raising=False)

    def fake_fetch(_request: object) -> object:
        raise AssertionError("request must not be sent without ATOMGIT_TOKEN")

    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", fake_fetch)
    with caplog.at_level("INFO"), pytest.raises(MapFetchError, match="ATOMGIT_TOKEN is unset"):
        download_test_map(base_branch="master", dest=tmp_path / "test_map.json")
    assert "Bearer" not in caplog.text


@pytest.mark.usefixtures("json_mode")
def test_download_wraps_invalid_url_template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MSMODELING_TEST_MAP_URL_TEMPLATE", "file:///tmp/{branch}.json")

    with pytest.raises(MapFetchError, match="invalid test_map download URL"):
        download_test_map(base_branch="master", dest=tmp_path / "test_map.json")


@pytest.mark.usefixtures("json_mode")
def test_download_rejects_non_object_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATOMGIT_TOKEN", "test-token")

    class _Resp:
        def read(self) -> bytes:
            return b"[1, 2]"

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setattr(
        "scripts.helpers.build.test_map_fetch._fetch",
        lambda _request: _Resp(),
    )
    with pytest.raises(MapFetchError, match="root must be an object"):
        download_test_map(base_branch="master", dest=tmp_path / "test_map.json")


@pytest.mark.usefixtures("json_mode")
def test_download_rejects_corrupt_json_without_replacing_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dest = tmp_path / "test_map.json"
    dest.write_text('{"map": {}}', encoding="utf-8")
    original = dest.read_bytes()
    if os.name == "posix":
        dest.chmod(0o600)
    monkeypatch.setenv("ATOMGIT_TOKEN", "test-token")
    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", lambda _request: BytesIO(b"[1, 2]"))

    with pytest.raises(MapFetchError, match="root must be an object"):
        download_test_map(base_branch="master", dest=dest)

    assert dest.read_bytes() == original
    if os.name == "posix":
        assert stat.S_IMODE(dest.stat().st_mode) == 0o600
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", None),
        ("# comment only", None),
        ("UV_INDEX_URL=https://example.com  # trailing", ("UV_INDEX_URL", "https://example.com")),
        ("  HF_ENDPOINT = https://hf-mirror.com ", ("HF_ENDPOINT", "https://hf-mirror.com")),
        ("MSMODELING_CACHE=.msmodeling_cache", ("MSMODELING_CACHE", ".msmodeling_cache")),
        ("=novalue", None),
    ],
)
def test_parse_defaults_env_line_matches_shell_grammar(
    raw: str,
    expected: tuple[str, str] | None,
) -> None:
    from scripts.helpers.defaults import parse_defaults_env_line

    assert parse_defaults_env_line(raw) == expected


def test_parse_defaults_env_ignores_unknown_keys(tmp_path: Path) -> None:
    from scripts.helpers.defaults import _parse_defaults_env

    path = tmp_path / "defaults.env"
    path.write_text(
        "\n".join(
            [
                "# header",
                "UV_INDEX_URL=https://a.example  # inline",
                "HF_ENDPOINT=https://b.example",
                "MSMODELING_TEST_BASE_BRANCH=master",
                "MSMODELING_CACHE=.cache",
                "NOT_A_DEFAULT=should_ignore",
            ],
        )
        + "\n",
        encoding="utf-8",
    )
    parsed = _parse_defaults_env(path)
    assert parsed == {
        "UV_INDEX_URL": "https://a.example",
        "HF_ENDPOINT": "https://b.example",
        "MSMODELING_TEST_BASE_BRANCH": "master",
        "MSMODELING_CACHE": ".cache",
    }


@pytest.mark.usefixtures("json_mode")
def test_requested_sqlite_download_falls_back_to_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MSMODELING_TEST_MAP_URL_TEMPLATE", raising=False)
    monkeypatch.setenv("ATOMGIT_TOKEN", "test-token")
    urls = []

    def fetch(request: urllib.request.Request) -> BytesIO:
        urls.append(request.full_url)
        if "test_map.sqlite" in request.full_url:
            raise HTTPError(request.full_url, 404, "Missing", hdrs=None, fp=None)
        return BytesIO(b'{"map": {}}')

    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", fetch)
    path = resolve_test_map_path(configured=str(tmp_path / "missing.sqlite"), base_branch="master", cache_dir=tmp_path)
    assert path.name == "test_map.json"
    assert len(urls) == 2
    assert "test_map.json" in urls[1]


def test_no_json_fallback_on_missing_sqlite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(defaults, "TEST_MAP_GATE_FORMAT", "sqlite")
    monkeypatch.setenv("ATOMGIT_TOKEN", "test-token")
    legacy = tmp_path / "test_map" / "master" / "test_map.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text('{"map": {}}', encoding="utf-8")
    urls = []

    def fetch(request: urllib.request.Request) -> BytesIO:
        urls.append(request.full_url)
        raise HTTPError(request.full_url, 404, "Missing", hdrs=None, fp=None)

    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", fetch)
    with pytest.raises(MapFetchError, match="404"):
        resolve_test_map_path(configured=None, base_branch="master", cache_dir=tmp_path)
    assert urls == [build_test_map_url("master")]
    assert urls[0].endswith("/raw/test_map.sqlite?ref=test-map/master")
    assert legacy.is_file()


def test_reject_json_path_and_template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(defaults, "TEST_MAP_GATE_FORMAT", "sqlite")
    path = tmp_path / "test_map.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", lambda _: pytest.fail("unexpected download"))
    with pytest.raises(MapFetchError, match="must end in .sqlite"):
        resolve_test_map_path(configured=str(path), base_branch="master", cache_dir=tmp_path)
    with pytest.raises(MapFetchError, match="must end in .sqlite"):
        download_test_map(base_branch="master", dest=path)
    monkeypatch.setenv("MSMODELING_TEST_MAP_URL_TEMPLATE", "https://gitcode.com/{branch}/test_map.json")
    with pytest.raises(MapFetchError, match="must end in .sqlite"):
        resolve_test_map_path(configured=None, base_branch="master", cache_dir=tmp_path)


def test_reject_unsupported_format_before_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", lambda _: pytest.fail("unexpected download"))
    path = tmp_path / "test_map.db"
    with pytest.raises(MapFetchError, match="must end in"):
        resolve_test_map_path(configured=str(path), base_branch="master", cache_dir=tmp_path)
    with pytest.raises(MapFetchError, match="must end in"):
        download_test_map(base_branch="master", dest=path)
    monkeypatch.setenv("MSMODELING_TEST_MAP_URL_TEMPLATE", "https://gitcode.com/{branch}/test_map.db?x=.json")
    with pytest.raises(MapFetchError, match="must end in"):
        resolve_test_map_path(configured=None, base_branch="master", cache_dir=tmp_path)
    assert not path.exists()


@pytest.mark.parametrize("dependency", ["scripts.helpers.ci_gate.policy", "scripts.helpers.common.test_map_sqlite"])
def test_sqlite_missing_dependency_is_not_an_artifact_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dependency: str
) -> None:
    monkeypatch.setitem(sys.modules, dependency, None)
    with pytest.raises(ImportError):
        _validate_test_map_file(tmp_path / "test_map.sqlite", as_sqlite=True, source="cache")


@pytest.mark.usefixtures("json_mode")
@pytest.mark.parametrize(
    ("endpoint", "branch"),
    [
        ("/maps/{branch}", "release/26.1.0"),
        ("/maps/{branch}", "topic.sqlite"),
        ("/download?ref={branch}", "master"),
        ("/?branch={branch}", "26.1.0"),
    ],
)
def test_legacy_json_endpoint_keeps_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, endpoint: str, branch: str
) -> None:
    template = "https://artifacts.example.com" + endpoint
    monkeypatch.setenv("MSMODELING_TEST_MAP_URL_TEMPLATE", template)
    monkeypatch.setenv("MSMODELING_TEST_MAP_ALLOWED_HOSTS", "artifacts.example.com")
    calls = []

    def fetch(request: urllib.request.Request) -> BytesIO:
        assert request.get_header("Authorization") is None
        calls.append(request.full_url)
        return BytesIO(b'{"map": {}}')

    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", fetch)
    path = resolve_test_map_path(configured=None, base_branch=branch, cache_dir=tmp_path)
    assert path.name == "test_map.json"
    assert path.read_bytes() == b'{"map": {}}'
    assert calls == [template.format(branch=branch)]


@pytest.mark.parametrize("pinned", [True, False])
def test_sqlite_requires_literal_template_suffix(monkeypatch: pytest.MonkeyPatch, pinned: bool) -> None:
    monkeypatch.setenv("MSMODELING_TEST_MAP_URL_TEMPLATE", "https://gitcode.com/maps/{branch}")
    if pinned:
        monkeypatch.setenv("MSMODELING_TEST_MAP_SQLITE_SHA256", "a" * 64)
    else:
        monkeypatch.setattr(defaults, "TEST_MAP_GATE_FORMAT", "sqlite")
    with pytest.raises(ValueError, match="must end in .sqlite"):
        build_test_map_url("branch.sqlite")


def test_resolver_reports_dependency_failure_without_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    path = tmp_path / "map.sqlite"
    path.touch()
    monkeypatch.setenv("MSMODELING_TEST_MAP_PATH", str(path))
    monkeypatch.setitem(sys.modules, "scripts.helpers.ci_gate.policy", None)
    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", lambda _: pytest.fail("unexpected retry"))
    assert _main() != 0
    assert not capsys.readouterr().out
    assert "Cannot initialize test_map validation" in caplog.text


def test_resolver_returns_path_or_artifact_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "map.sqlite"
    write_sqlite_test_map(path, {"tests/a.py::test_a": {"cli/a.py": ["run"]}}, built_from_commit="abc")
    monkeypatch.setenv("MSMODELING_TEST_MAP_PATH", str(path))
    assert _main() == 0
    assert json.loads(capsys.readouterr().out) == {"path": str(path)}
    monkeypatch.setenv("MSMODELING_TEST_MAP_PATH", str(tmp_path / "bad.txt"))
    assert _main() == 0
    assert "error" in json.loads(capsys.readouterr().out)


def _sqlite_bytes(tmp_path: Path) -> bytes:
    source = tmp_path / "source.sqlite"
    write_sqlite_test_map(source, {"tests/a.py::test_a": {"cli/a.py": ["run"]}}, built_from_commit="abc")
    return source.read_bytes()


def _raise_policy_permission_error(*_args: object, **_kwargs: object) -> tuple[str, ...]:
    raise PermissionError("gate_policy.yaml")


def test_resolver_policy_read_error_fails_closed_on_cold_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    cache = tmp_path / "cache"
    fetches: list[str] = []
    monkeypatch.delenv("MSMODELING_TEST_MAP_PATH", raising=False)
    monkeypatch.setenv("MSMODELING_CACHE", str(cache))
    monkeypatch.setenv("MSMODELING_TEST_BASE_BRANCH", "master")
    monkeypatch.setenv("MSMODELING_TEST_MAP_URL_TEMPLATE", "https://artifacts.example.com/{branch}.sqlite")
    monkeypatch.setenv("MSMODELING_TEST_MAP_ALLOWED_HOSTS", "artifacts.example.com")

    def fake_fetch(request: urllib.request.Request) -> BytesIO:
        fetches.append(request.full_url)
        return BytesIO(_sqlite_bytes(tmp_path))

    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", fake_fetch)
    monkeypatch.setattr("scripts.helpers.ci_gate.policy.load_product_roots", _raise_policy_permission_error)
    assert _main() != 0
    assert not capsys.readouterr().out
    assert "gate_policy.yaml" in caplog.text
    assert fetches == ["https://artifacts.example.com/master.sqlite"]
    dest_dir = cache / "test_map" / "master"
    assert not (dest_dir / "test_map.sqlite").exists()
    leftovers = [path.name for path in dest_dir.iterdir()] if dest_dir.exists() else []
    assert leftovers == []


def test_resolver_policy_read_error_fails_closed_on_local_map(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    path = tmp_path / "map.sqlite"
    write_sqlite_test_map(path, {"tests/a.py::test_a": {"cli/a.py": ["run"]}}, built_from_commit="abc")
    monkeypatch.setenv("MSMODELING_TEST_MAP_PATH", str(path))
    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", lambda _: pytest.fail("unexpected download"))
    monkeypatch.setattr("scripts.helpers.ci_gate.policy.load_product_roots", _raise_policy_permission_error)
    assert _main() != 0
    assert not capsys.readouterr().out
    assert "gate_policy.yaml" in caplog.text
