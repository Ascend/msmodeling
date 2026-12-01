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

"""Resolve and download the external test_map used by CI gate."""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Final

from scripts.helpers.defaults import build_test_map_url, default_test_map_path

logger: Final = logging.getLogger("build.test_map")

# The map is one JSON file; hanging forever is worse than failing the gate.
_DOWNLOAD_TIMEOUT_SECONDS: Final = 30
# Fixed identity boundary. The download allowlist may add other hosts, but
# ATOMGIT_TOKEN is sent only to gitcode.com and its subdomains (for example
# api.gitcode.com and raw.gitcode.com). Adding a host to
# MSMODELING_TEST_MAP_ALLOWED_HOSTS does not by itself attach the token.


class MapFetchError(Exception):
    """Raised when test_map cannot be resolved or downloaded."""


def resolve_test_map_path(
    *,
    configured: str | None,
    base_branch: str,
    cache_dir: str | Path | None = None,
) -> Path:
    """Return a usable test_map file path.

    If *configured* points to an existing file with valid JSON, use it.
    Otherwise warn and use the branch-scoped cache path under
    ``{cache}/test_map/{base_branch}/test_map.json`` (download when missing
    or corrupt). Download failure raises :class:`MapFetchError`.
    """
    raw = configured.strip() if configured else ""
    if raw:
        path = Path(raw)
        if path.is_file():
            try:
                _validate_test_map_bytes(path.read_bytes(), source=str(path))
            except MapFetchError as exc:
                logger.warning("%s; re-downloading for base branch %r.", exc, base_branch)
            else:
                logger.info("Using test_map at %s", path)
                return path
        else:
            logger.warning(
                "MSMODELING_TEST_MAP_PATH=%s is not a readable file; downloading test_map for base branch %r instead.",
                raw,
                base_branch,
            )
    else:
        logger.warning(
            "MSMODELING_TEST_MAP_PATH is unset; downloading test_map for base branch %r.",
            base_branch,
        )

    dest = default_test_map_path(cache_dir=cache_dir, base_branch=base_branch)
    if not dest.is_absolute():
        from scripts.helpers._paths import REPO_ROOT

        dest = REPO_ROOT / dest

    if dest.is_file():
        try:
            _validate_test_map_bytes(dest.read_bytes(), source=str(dest))
        except MapFetchError as exc:
            logger.warning("%s; re-downloading.", exc)
        else:
            logger.info("Using cached test_map at %s", dest)
            return dest

    download_test_map(base_branch=base_branch, dest=dest)
    return dest


def download_test_map(*, base_branch: str, dest: Path) -> None:
    """Download test_map for *base_branch* to *dest*.

    Uses ``_DOWNLOAD_TIMEOUT_SECONDS`` (30s) as the socket timeout. Writes via
    ``*.tmp`` then replaces. Tmp is removed on failure; a killed process may
    leave a stale ``*.tmp`` (safe to delete manually).
    """
    try:
        url = build_test_map_url(base_branch)
    except ValueError as exc:
        raise MapFetchError(f"invalid test_map download URL for branch {base_branch!r}: {exc}") from exc
    headers: dict[str, str] = {}
    if _receives_gitcode_token(url):
        headers["Authorization"] = _authorization_header()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    logger.info("Downloading test_map from %s → %s", url, dest)
    try:
        request = urllib.request.Request(url, headers=headers)
        with _fetch(request) as response:
            body = response.read()
        _validate_test_map_bytes(body, source=url)
        tmp.write_bytes(body)
        tmp.replace(dest)
    except MapFetchError:
        _cleanup_tmp(tmp)
        raise
    except urllib.error.HTTPError as exc:
        _cleanup_tmp(tmp)
        raise MapFetchError(f"failed to download test_map from {url}: HTTP {exc.code} {exc.reason}") from exc
    except urllib.error.URLError as exc:
        _cleanup_tmp(tmp)
        raise MapFetchError(f"failed to download test_map from {url}: {exc.reason}") from exc
    except OSError as exc:
        _cleanup_tmp(tmp)
        raise MapFetchError(
            f"failed to download test_map from {url} or write to {dest}: {exc}",
        ) from exc
    logger.info("test_map ready at %s (%d bytes)", dest, dest.stat().st_size)


class _TokenBoundRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Drop ATOMGIT_TOKEN when a redirect leaves the GitCode hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and not _receives_gitcode_token(redirected.full_url):
            redirected.remove_header("Authorization")
        return redirected


def _hostname(url: str) -> str:
    return (urllib.parse.urlsplit(url).hostname or "").rstrip(".").lower()


def _receives_gitcode_token(url: str) -> bool:
    host = _hostname(url)
    return host == "gitcode.com" or host.endswith(".gitcode.com")


def _fetch(request: urllib.request.Request):
    opener = urllib.request.build_opener(_TokenBoundRedirectHandler)
    return opener.open(request, timeout=_DOWNLOAD_TIMEOUT_SECONDS)


def _authorization_header() -> str:
    """Return ``Bearer <ATOMGIT_TOKEN>``.

    The token stays in the process environment and the request header. It is
    not written to the URL, logs, or the raised error text.
    """
    token = os.environ.get("ATOMGIT_TOKEN", "").strip()
    if not token:
        raise MapFetchError("ATOMGIT_TOKEN is unset; refusing to download test_map without authorization")
    return f"Bearer {token}"


def _validate_test_map_bytes(body: bytes, *, source: str) -> None:
    if not body:
        raise MapFetchError(f"test_map is empty: {source}")
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MapFetchError(f"test_map is not valid UTF-8 JSON: {source}") from exc
    if not isinstance(payload, dict):
        raise MapFetchError(f"test_map JSON root must be an object: {source}")


def _cleanup_tmp(tmp: Path) -> None:
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        return
