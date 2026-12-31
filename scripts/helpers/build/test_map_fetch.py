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
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Final

from scripts.helpers.defaults import (
    TEST_MAP_SUFFIXES,
    default_test_map_path,
    gate_requires_sqlite,
    resolve_test_map_download,
)

logger: Final = logging.getLogger("build.test_map")

# Hanging forever is worse than failing the gate.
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

    Use a valid configured file, or download into the branch-scoped cache.
    Extensionless URL templates retain the legacy JSON format.
    """
    raw = configured.strip() if configured else ""
    sqlite_only = gate_requires_sqlite()
    if sqlite_only and raw and Path(raw).suffix != ".sqlite":
        raise MapFetchError("test_map path must end in .sqlite")
    if raw:
        path = Path(raw)
        if path.suffix not in TEST_MAP_SUFFIXES:
            raise MapFetchError("test_map path must end in .json or .sqlite")
        if path.is_file():
            try:
                _validate_test_map_file(path, as_sqlite=path.suffix == ".sqlite", source=str(path))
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
    if "MSMODELING_TEST_MAP_URL_TEMPLATE" in os.environ:
        _, suffix = _resolve_download_url(base_branch)
        dest = dest.with_suffix(suffix)
    elif raw and Path(raw).suffix == ".sqlite":
        dest = dest.with_suffix(".sqlite")
    if not dest.is_absolute():
        from scripts.helpers._paths import REPO_ROOT

        dest = REPO_ROOT / dest

    try:
        return _cached_or_download(base_branch, dest)
    except MapFetchError as exc:
        if sqlite_only or "MSMODELING_TEST_MAP_URL_TEMPLATE" in os.environ or dest.suffix != ".sqlite":
            raise
        logger.warning("SQLite unavailable (%s); falling back to the branch JSON artifact.", exc)
        return _cached_or_download(base_branch, dest.with_suffix(".json"))


def _cached_or_download(base_branch: str, dest: Path) -> Path:
    if dest.is_file():
        try:
            _validate_test_map_file(dest, as_sqlite=dest.suffix == ".sqlite", source=str(dest))
        except MapFetchError as exc:
            logger.warning("%s; re-downloading.", exc)
        else:
            logger.info("Using cached test_map at %s", dest)
            return dest

    download_test_map(base_branch=base_branch, dest=dest)
    return dest


def _resolve_download_url(base_branch: str, *, sqlite: bool = False) -> tuple[str, str]:
    try:
        return resolve_test_map_download(base_branch, sqlite=sqlite)
    except ValueError as exc:
        raise MapFetchError(f"invalid test_map download URL for branch {base_branch!r}: {exc}") from exc


def download_test_map(*, base_branch: str, dest: Path) -> None:
    """Validate a temporary download before atomically replacing *dest*."""
    if gate_requires_sqlite() and dest.suffix != ".sqlite":
        raise MapFetchError("test_map destination must end in .sqlite")
    if dest.suffix not in TEST_MAP_SUFFIXES:
        raise MapFetchError("test_map destination must end in .json or .sqlite")
    url, suffix = _resolve_download_url(base_branch, sqlite=dest.suffix == ".sqlite")
    if suffix != dest.suffix:
        raise MapFetchError("test_map URL and destination formats differ")
    headers: dict[str, str] = {}
    if _receives_gitcode_token(url):
        headers["Authorization"] = _authorization_header()
    tmp: Path | None = None
    origin = _hostname(url)
    logger.info("Downloading %s from %s", dest.name, origin)
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers=headers)
        with _fetch(request) as response:
            body = response.read()
        with tempfile.NamedTemporaryFile(
            dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp", delete=False
        ) as handle:
            tmp = Path(handle.name)
            handle.write(body)
        _validate_test_map_file(tmp, as_sqlite=dest.suffix == ".sqlite", source=origin, thorough=True)
        if os.name == "posix":
            tmp.chmod(0o640)
        tmp.replace(dest)
    except urllib.error.HTTPError as exc:
        raise MapFetchError(f"failed to download test_map from {origin}: HTTP {exc.code} {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise MapFetchError(f"failed to download test_map from {origin}: {exc.reason}") from exc
    except OSError as exc:
        raise MapFetchError(
            f"failed to download test_map from {origin} or write to {dest}: {exc}",
        ) from exc
    finally:
        if tmp is not None:
            _cleanup_tmp(tmp)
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


def _validate_test_map_file(path: Path, *, as_sqlite: bool, source: str, thorough: bool = False) -> None:
    if as_sqlite:
        from scripts.helpers._errors import ConfigError

        from scripts.helpers.ci_gate.policy import load_product_roots
        from scripts.helpers.common.test_map_sqlite import SQLiteTestMap

        # Missing dependencies and invalid gate policy are not artifact failures.
        try:
            roots = load_product_roots()
        except OSError as exc:
            raise ConfigError(f"Cannot read gate_policy.yaml for test_map validation: {exc}") from exc
        try:
            SQLiteTestMap(path, check=thorough, roots=roots)
        except ConfigError as exc:
            raise MapFetchError(f"test_map SQLite validation failed for {source}: {exc}") from exc
        return
    try:
        body = path.read_bytes()
    except OSError as exc:
        raise MapFetchError(f"test_map could not be read: {source}: {exc}") from exc
    _validate_test_map_bytes(body, source=source)


def _cleanup_tmp(tmp: Path) -> None:
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        return


def _main() -> int:
    """Return a JSON result on stdout and keep diagnostics on stderr."""
    from scripts.helpers._errors import ConfigError
    from scripts.helpers.common._logging import setup_logger
    from scripts.helpers.defaults import DEFAULT_BASE_BRANCH

    setup_logger("build.test_map")
    try:
        path = resolve_test_map_path(
            configured=os.environ.get("MSMODELING_TEST_MAP_PATH"),
            base_branch=os.environ.get("MSMODELING_TEST_BASE_BRANCH", DEFAULT_BASE_BRANCH),
            cache_dir=os.environ.get("MSMODELING_CACHE"),
        )
    except MapFetchError as exc:
        print(json.dumps({"error": str(exc)}))
    except (ImportError, ConfigError) as exc:
        logger.error("Cannot initialize test_map validation in the CI environment: %s", exc)
        return 1
    else:
        print(json.dumps({"path": str(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
