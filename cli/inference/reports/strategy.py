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

"""Render fixed-strategy Batch/TTFT and Batch/ITL comparison reports."""

from __future__ import annotations

import html
from dataclasses import asdict
from typing import Sequence

from cli.inference.reports.sweep import StrategyLatencyPoint, StrategyLatencyReport


COLORS = ("#111827", "#0f6e8c", "#c47b2b", "#1d7a46", "#6d5bd0", "#9f2d2d", "#3f7cac", "#7a4e8a")


def strategy_payload(report: StrategyLatencyReport) -> dict:
    return {
        "model_id": report.model_id,
        "device": report.device,
        "input_length": report.input_length,
        "batch_scope": "global",
        "batch_sizes": list(report.batch_sizes),
        "performance_model": report.performance_model,
        "quantize_linear": report.quantize_linear,
        "ttft_sla_ms": report.ttft_sla_ms,
        "itl_sla_ms": report.itl_sla_ms,
        "command": report.command,
        "metrics": list(report.metrics),
        "strategies": [asdict(strategy) for strategy in report.strategies],
        "points": [
            {
                **asdict(point),
                "ttft_ms": None if point.ttft_s is None else point.ttft_s * 1e3,
                "itl_ms": None if point.itl_s is None else point.itl_s * 1e3,
            }
            for point in report.points
        ],
    }


def comparison_payload(reports: Sequence[StrategyLatencyReport]) -> dict:
    """Keep native per-device data and derive display rows without recalculating latency."""
    first = reports[0]
    points = []
    for report in reports:
        for item in report.points:
            for metric in report.metrics:
                prefill = metric == "ttft"
                seconds = item.ttft_s if prefill else item.itl_s
                points.append(
                    {
                        "device": report.device,
                        "strategy": item.strategy_name,
                        "batch": item.batch_size,
                        "rank_batch": item.batch_per_dp_rank,
                        "phase": "prefill" if prefill else "decode",
                        "latency": None if seconds is None else seconds * 1000,
                        "memory": item.prefill_memory_available_gb if prefill else item.decode_memory_available_gb,
                        "oom": item.prefill_oom if prefill else item.decode_oom,
                        "error": item.error if seconds is None else None,
                        "step": None if prefill or item.decode_step_s is None else item.decode_step_s * 1000,
                        "tokens": None if prefill or seconds is None else item.average_tokens_per_step,
                    }
                )
    return {
        "kind": "strategy",
        "model": first.model_id,
        "devices": [r.device for r in reports],
        "command": first.command,
        "reports": [strategy_payload(r) for r in reports],
        "points": points,
        "limits": {"ttft": first.ttft_sla_ms, "itl": first.itl_sla_ms},
    }


def _point_map(report: StrategyLatencyReport, strategy_name: str) -> dict[int, StrategyLatencyPoint]:
    return {point.batch_size: point for point in report.points if point.strategy_name == strategy_name}


def _strategy_filters(report: StrategyLatencyReport) -> str:
    rows = ["<button class='strategy-filter on' data-strategy='*'>全部策略</button>"]
    for index, strategy in enumerate(report.strategies):
        color = COLORS[index % len(COLORS)]
        detail = f"TP={strategy.tp_size} · PP={strategy.pp_size} · DP={strategy.dp_size} · EP={strategy.ep_size} · DCP={strategy.dcp_size}"
        if strategy.num_mtp_tokens:
            accept = 5.0 if strategy.acceptance_length is None else strategy.acceptance_length
            detail += f" · MTP={strategy.num_mtp_tokens} · accept={min(accept, strategy.num_mtp_tokens):g}"
        rows.append(
            f"<button class='strategy-filter' data-strategy='{html.escape(strategy.name, quote=True)}'>"
            f"<i style='background:{color}'></i><span><b>{html.escape(strategy.name)}</b><small>{detail}</small></span></button>"
        )
    return "<aside class='strategy-filters'><h3>切分策略</h3>" + "".join(rows) + "</aside>"


def _metric_value(seconds: float | None, oom: bool, limit: float | None, name: str) -> str:
    ms = None if seconds is None else seconds * 1e3
    value = "—" if ms is None else f"{ms:.3f}"
    issues = ["OOM"] if oom else []
    if limit is not None and ms is not None and ms > limit:
        issues.append(f"{name} 超时")
    return value + (f"<small class='bad'>{' · '.join(issues)}</small>" if issues else "")


def _table(report: StrategyLatencyReport) -> str:
    """One row per global batch. Keep each strategy's settings in its column header."""
    groups, headings = [], []
    cells = {batch: [] for batch in report.batch_sizes}
    for index, spec in enumerate(report.strategies):
        name = html.escape(spec.name, quote=True)
        attr = f"data-strategy='{name}'"
        detail = f"TP={spec.tp_size} · PP={spec.pp_size} · DP={spec.dp_size} · EP={spec.ep_size} · DCP={spec.dcp_size}"
        by_batch = _point_map(report, spec.name)
        mtp = "itl" in report.metrics and (
            spec.num_mtp_tokens or any(abs(p.average_tokens_per_step - 1.0) > 1e-9 for p in by_batch.values())
        )
        columns = []
        if spec.dp_size > 1:
            columns.append(("Per-DP Batch", "每个数据并行副本的请求数，等于 Global Batch ÷ DP。"))
        if "ttft" in report.metrics:
            columns.append(("TTFT", "Prefill 阶段从请求开始到首个 Token 就绪的模型执行时间（ms）。"))
        if "itl" in report.metrics:
            columns.append(("ITL", "Decode 平均生成一个 Token 的时间（ms/token），已计入 MTP 产出。"))
        if mtp:
            columns.extend([("Decode step ms", "一次 Decode/MTP 执行步骤的总时间。"), ("Token/step", "每步平均产出。")])
        color = COLORS[index % len(COLORS)]
        groups.append(
            f"<th {attr} scope='colgroup' colspan='{len(columns)}' title='{detail}'>"
            f"<i style='background:{color}'></i>{name}</th>"
        )
        for c, (label, help_text) in enumerate(columns):
            border = " class='group-start'" if c == 0 else ""
            headings.append(f"<th {attr}{border} scope='col' title='{help_text}'>{label}</th>")
        for batch, row in cells.items():
            point = by_batch.get(batch)
            if point is None or (point.error and point.ttft_s is None and point.itl_s is None):
                error = html.escape(point.error) if point and point.error else "—"
                row.append(f"<td {attr} class='group-start bad' colspan='{len(columns)}'>{error}</td>")
                continue
            values = []
            if spec.dp_size > 1:
                values.append(str(point.batch_per_dp_rank or "—"))
            if "ttft" in report.metrics:
                values.append(_metric_value(point.ttft_s, point.prefill_oom, report.ttft_sla_ms, "TTFT"))
            if "itl" in report.metrics:
                values.append(_metric_value(point.itl_s, point.decode_oom, report.itl_sla_ms, "ITL"))
            if mtp:
                step = "—" if point.decode_step_s is None else f"{point.decode_step_s * 1e3:.3f}"
                tokens = "—" if point.itl_s is None else f"{point.average_tokens_per_step:.2f}"
                values.extend([step, tokens])
            if point.error:
                values[0] += f"<small class='bad'>{html.escape(point.error)}</small>"
            for c, value in enumerate(values):
                border = " class='group-start'" if c == 0 else ""
                row.append(f"<td {attr}{border}>{value}</td>")
    rows = "".join(f"<tr><th scope='row'>{batch}</th>{''.join(row)}</tr>" for batch, row in cells.items())
    units = []
    if "ttft" in report.metrics:
        units.append("TTFT 首 Token 时延（ms）")
    if "itl" in report.metrics:
        units.append("ITL 生成间隔（ms/token）")

    return (
        "<details class='strategy-details'>"
        "<summary><b>各策略时延对比</b>"
        f"<span>{len(cells)} 个 Batch · <span id='matrix-count'>{len(groups)}</span> 种策略</span>"
        "<strong class='expand'>展开明细</strong><strong class='collapse'>收起明细</strong></summary>"
        f"<div class='matrix-units'>{' · '.join(units)}</div>"
        "<div class='table-wrap'><table class='strategy-matrix' aria-label='各策略时延对比'><thead><tr>"
        "<th scope='col' rowspan='2' title='所有数据并行副本合计的请求数'>Global Batch</th>"
        + "".join(groups)
        + "</tr><tr>"
        + "".join(headings)
        + "</tr></thead><tbody>"
        + rows
        + "</tbody></table></div></details>"
    )
