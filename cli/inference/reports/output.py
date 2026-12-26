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

"""Write the HTML, JSON and terminal summary for a text-generate report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cli.inference.reports.strategy import render_strategy_html, strategy_payload
from cli.inference.reports.sweep import StrategyLatencyReport
from cli.registry.validators import html_output_path


def _validated_html_path(output: str) -> Path:
    error = html_output_path(output)
    if error:
        raise ValueError(error)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_strategy_report(report: StrategyLatencyReport, output: str) -> tuple[Path, Path]:
    html_path = _validated_html_path(output)
    html_path.write_text(render_strategy_html(report, download_name=html_path.name), encoding="utf-8")
    json_path = html_path.with_suffix(".json")
    json_path.write_text(json.dumps(strategy_payload(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return html_path, json_path


def emit_report(report: StrategyLatencyReport, output: str, parser: argparse.ArgumentParser) -> Path:
    """Write both artifacts and print their paths once."""
    try:
        html_path, json_path = write_strategy_report(report, output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Wrote {html_path}")
    print(f"Wrote {json_path}")
    return html_path
