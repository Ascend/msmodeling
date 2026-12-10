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

"""Dependency-free helpers shared by the perf-data collection tools."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

# Loose validation used when only the directory shape is required.
VERSION_DIR_PATTERN = re.compile(r"^vllm.+_torch.+_cann.+$")
# Capture form used when the caller needs the individual stack versions.
VERSION_DIR_CAPTURE_PATTERN = re.compile(r"^vllm(?P<vllm>[^_]+)_torch(?P<torch>[^_]+)_cann(?P<cann>.+)$")


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_progress(current: int, total: int, width: int = 30) -> str:
    """Render a fixed-width text progress bar."""
    if total <= 0:
        return f"[{'-' * width}]"
    ratio = min(max(current / total, 0.0), 1.0)
    filled = min(width, int(ratio * width))
    return f"[{'#' * filled}{'-' * (width - filled)}]"


def split_slots(value: str) -> list[str]:
    """Split a semicolon-separated slot field while preserving empty slots."""
    text = str(value or "").strip().strip('"')
    if not text:
        return []
    return [slot.strip().strip('"') for slot in text.split(";")]
