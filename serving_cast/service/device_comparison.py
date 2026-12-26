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

"""Write a self-contained chart and its source data."""

import json
import shlex
from pathlib import Path


def format_command(arguments: list[str]) -> str:
    """Format a copyable command with one option group per line."""
    quoted = [shlex.quote(item) for item in arguments]
    if len(quoted) <= 4:
        return " ".join(quoted)
    lines = [" ".join(quoted[:4])]
    group: list[str] = []
    for token in quoted[4:]:
        if token.startswith("--") and group:
            lines[-1] += " \\"
            lines.append("  " + " ".join(group))
            group = [token]
        else:
            group.append(token)
    if group:
        lines[-1] += " \\"
        lines.append("  " + " ".join(group))
    return "\n".join(lines)


def render_comparison(payload: dict) -> str:
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("device_comparison.html").read_text(encoding="utf-8")
    return template.replace("__REPORT__", data)


def write_comparison(output: str, payload: dict) -> None:
    path = Path(output)
    if path.suffix.lower() != ".html":
        raise ValueError("Expected .html output")
    if isinstance(payload["command"], list):
        payload = dict(payload, command=format_command(payload["command"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    html = render_comparison(payload)
    data = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    path.with_suffix(".json").write_text(data, encoding="utf-8")
    path.write_text(html, encoding="utf-8")
    print(f"Wrote {path} and {path.with_suffix('.json')}")
