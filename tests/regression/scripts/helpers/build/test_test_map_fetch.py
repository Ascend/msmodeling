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

from typing import TYPE_CHECKING
from urllib.error import HTTPError

import urllib.request

import pytest

from scripts.helpers.build.test_map_fetch import (
    MapFetchError,
    download_test_map,
    resolve_test_map_path,
)
from scripts.helpers.defaults import build_test_map_url, default_test_map_path

if TYPE_CHECKING:
    from pathlib import Path


def test_build_test_map_url_keeps_branch_slash() -> None:
    url = build_test_map_url("poc/AiClusterHub")
    assert url == (
        "https://gitcode.com/api/v5/repos/eveyin1/msmodeling_pr/raw/test_map.json?ref=test-map/poc/AiClusterHub"
    )


def test_build_test_map_url_supports_ci_artifact_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "MSMODELING_TEST_MAP_URL_TEMPLATE",
        "https://gitcode.com/eveyin1/msmodeling_pr/-/raw/test-map/{branch}/test_map.json",
    )

    assert build_test_map_url("release/1.0") == (
        "https://gitcode.com/eveyin1/msmodeling_pr/-/raw/test-map/release/1.0/test_map.json"
    )


def test_build_test_map_url_encodes_branch_query_characters() -> None:
    url = build_test_map_url("release/1.0&candidate?#fragment")

    assert url.endswith("test-map/release/1.0%26candidate%3F%23fragment")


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


def test_default_test_map_path_is_branch_scoped() -> None:
    path = default_test_map_path(cache_dir=".msmodeling_cache", base_branch="poc/AiClusterHub")
    assert path.as_posix() == ".msmodeling_cache/test_map/poc/AiClusterHub/test_map.json"


def test_resolve_uses_existing_valid_file(tmp_path: Path) -> None:
    map_file = tmp_path / "map.json"
    map_file.write_text('{"schema_version": 1}', encoding="utf-8")
    assert resolve_test_map_path(configured=str(map_file), base_branch="master") == map_file


def test_resolve_redownloads_corrupt_configured_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("not-json", encoding="utf-8")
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


def test_resolve_downloads_when_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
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


def test_resolve_reuses_valid_branch_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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


def test_download_http_error_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATOMGIT_TOKEN", "test-token")

    def fake_fetch(request: object) -> object:
        assert getattr(request, "get_header")("Authorization") == "Bearer test-token"
        assert "test-token" not in getattr(request, "full_url")
        raise HTTPError(getattr(request, "full_url"), 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]

    monkeypatch.setattr("scripts.helpers.build.test_map_fetch._fetch", fake_fetch)
    with pytest.raises(MapFetchError, match="HTTP 404"):
        download_test_map(base_branch="master", dest=tmp_path / "test_map.json")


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
        "https://gitcode.com/api/v5/repos/eveyin1/msmodeling_pr/raw/test_map.json",
        headers={"Authorization": "Bearer test-token"},
    )
    stayed = handler.redirect_request(
        request,
        None,
        302,
        "Found",
        {},
        "https://api.gitcode.com/api/v5/repos/eveyin1/msmodeling_pr/raw/test_map.json",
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


def test_download_wraps_invalid_url_template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MSMODELING_TEST_MAP_URL_TEMPLATE", "file:///tmp/{branch}.json")

    with pytest.raises(MapFetchError, match="invalid test_map download URL"):
        download_test_map(base_branch="master", dest=tmp_path / "test_map.json")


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
