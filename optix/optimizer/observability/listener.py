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

"""Capture Prometheus snapshots for one benchmark window."""

from __future__ import annotations

import argparse
import http.client
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def _parent_alive(parent_pid: int) -> bool:
    if parent_pid <= 0:
        return True
    try:
        os.kill(parent_pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _capture_once(url: str, raw_dir: Path, timeout: float) -> None:
    target = raw_dir / f"metrics_{time.time_ns()}.prom"
    temporary = raw_dir / f".{target.name}.tmp"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # nosec B310
            temporary.write_bytes(response.read())
        os.replace(temporary, target)
    except (OSError, urllib.error.URLError, http.client.HTTPException, ValueError):
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Prometheus endpoint URL")
    parser.add_argument("--raw-dir", required=True, type=Path, help="Snapshot output directory")
    parser.add_argument("--stop-file", required=True, type=Path, help="Stop when this file exists")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between snapshots")
    parser.add_argument("--timeout", type=float, default=5.0, help="HTTP request timeout in seconds")
    parser.add_argument("--parent-pid", type=int, default=0, help="Exit when the parent process exits")
    args = parser.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    interval = max(args.interval, 0.1)
    try:
        while not args.stop_file.exists() and _parent_alive(args.parent_pid):
            _capture_once(args.url, args.raw_dir, args.timeout)
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
