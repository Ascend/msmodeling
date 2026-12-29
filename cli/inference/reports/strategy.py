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
import json
import shlex
from dataclasses import asdict
from typing import Sequence

from cli.inference.reports.sweep import StrategyLatencyPoint, StrategyLatencyReport


COLORS = ("#111827", "#0f6e8c", "#c47b2b", "#1d7a46", "#6d5bd0", "#9f2d2d", "#3f7cac", "#7a4e8a")


def strategy_payload(report: StrategyLatencyReport) -> dict:
    return {
        "model_id": report.model_id,
        "device": report.device,
        "input_length": report.input_length,
        "context_length": report.context_length,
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


def _base_text_generate_commands(report: StrategyLatencyReport) -> str:
    commands = []
    for strategy in report.strategies:
        batches = [str(batch) for batch in report.batch_sizes if batch % strategy.dp_size == 0]
        if not batches:
            continue
        common = ["msmodeling", "inference", "text-generate", report.model_id, "--num-queries", *batches]
        common.extend(["--device", report.device, "--num-devices", str(strategy.num_devices)])
        common.extend(["--quantize-linear-action", report.quantize_linear])
        if report.num_hidden_layers is not None:
            common.extend(["--num-hidden-layers-override", str(report.num_hidden_layers)])
        for axis in ("tp", "pp", "dp", "ep", "dcp"):
            common.extend([f"--{axis}-size", str(getattr(strategy, f"{axis}_size"))])
        if "ttft" in report.metrics:
            args = [
                *common,
                "--query-length",
                str(report.input_length),
                "--context-length",
                str(report.context_length or 0),
                "--prefill",
                "--html-file",
                f"{strategy.name.lower()}-prefill.html",
            ]
            commands.append((f"{strategy.name} · Prefill / TTFT", shlex.join(args)))
        if "itl" in report.metrics:
            args = [
                *common,
                "--query-length",
                str(report.input_length if report.context_length is not None else 1),
                "--context-length",
                str(report.input_length if report.context_length is None else report.context_length),
                "--decode",
            ]
            if strategy.num_mtp_tokens:
                args.extend(["--speculative-method", "mtp", "--num-speculative-tokens", str(strategy.num_mtp_tokens)])
            args.extend(["--html-file", f"{strategy.name.lower()}-decode.html"])
            commands.append((f"{strategy.name} · Decode / ITL", shlex.join(args)))
    if not commands:
        return ""
    content = "".join(f"<h4>{html.escape(label)}</h4><pre>{html.escape(command)}</pre>" for label, command in commands)
    return (
        "<details class='base-commands'><summary>查看底层 text-generate 等价命令</summary>"
        "<p>多策略命令只负责组织扫描；每个数据点仍复用 text-generate 仿真链路。--num-queries 使用全局 batch，由仿真器按 DP 切分。</p>"
        + content
        + "</details>"
    )


_CHART_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f4f5f7;color:#1f2430;font:14px/1.55 "Segoe UI","Microsoft YaHei UI","PingFang SC",system-ui,sans-serif}
h1{margin:0;font-size:clamp(17px,1.6vw,20px);font-weight:600;line-height:1.35;overflow-wrap:anywhere}
.meta{color:#6b7280;margin:5px 0 0}
.toolbar{display:flex;justify-content:space-between;align-items:center;gap:10px}
button{cursor:pointer;border:1px solid #d5dae3;background:#fff;border-radius:7px;padding:6px 10px;white-space:nowrap;font:inherit;font-size:13px}
.command-block,.base-commands{margin-bottom:12px;padding:10px;border:1px solid #e1e5eb;border-radius:10px;background:#f8f9fb}
.command-block{position:relative}
.command-block pre,.base-commands pre{margin:7px 0 0;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font-family:inherit;font-size:12px;line-height:1.55;color:#233950;tab-size:2}
.base-commands summary{cursor:pointer;font-weight:650}
.base-commands h4{margin:10px 0 0}
.base-commands p{color:#6b7280;font-size:12px}
.table-wrap{overflow:auto;margin-top:16px}
table{width:100%;border-collapse:collapse;background:#fff;font-size:13px}
th,td{padding:8px 10px;border-bottom:1px solid #eef0f4;text-align:right;font-variant-numeric:tabular-nums}
th{font-size:12px;color:#6b7280;font-weight:650}
.bad{color:#b42318}
.strategy-details{border:1px solid #e1e7ee;border-radius:10px;overflow:hidden;margin-top:12px}
.strategy-details summary{display:flex;align-items:center;gap:8px 14px;flex-wrap:wrap;background:#f7f9fb;
padding:12px 14px;cursor:pointer;list-style:none}
.strategy-details summary::-webkit-details-marker{display:none}
.strategy-details summary>span,.matrix-units{color:#59667a;font-size:12px}
.strategy-details summary strong{margin-left:auto;color:#116777;font-weight:600;font-size:13px}
.strategy-details[open] .expand,.strategy-details:not([open]) .collapse{display:none}
.strategy-details .expand:after{content:" ﹀"}
.strategy-details .collapse:after{content:" ︿"}
.matrix-units{padding:8px 14px}
.strategy-details .table-wrap{max-height:460px;margin:0}
.strategy-matrix{border-collapse:separate;border-spacing:0}
.strategy-matrix thead{position:sticky;top:0;z-index:2}
.strategy-matrix th{background:#f7f9fb;text-align:right;white-space:nowrap}
.strategy-matrix th[scope=colgroup],.strategy-matrix .group-start{border-left:1px solid #e3e9ef}
.strategy-matrix th[scope=colgroup]{color:#182a40;text-align:center;font-size:13px}
.strategy-matrix th i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.strategy-matrix th[rowspan],.strategy-matrix th[scope=row]{position:sticky;left:0;z-index:1;text-align:left;color:#23314a}
.strategy-matrix th[scope=row]{background:#fff}
.strategy-matrix tbody tr:hover>*{background:#f1f8fa}
.strategy-matrix td{min-width:72px}
.strategy-matrix small{display:block;overflow-wrap:anywhere}
.strategy-matrix td.bad{max-width:250px;overflow-wrap:anywhere}

.layout{display:grid;grid-template-columns:minmax(0,1fr) 258px;gap:16px;align-items:start;margin-top:12px}
.charts{min-width:0}
.metric-bar,.metric-tabs,.metric-sla{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.metric-bar{gap:12px 18px;margin:14px 0 10px}
.metric-x,.e2e-output{display:flex;align-items:center;gap:7px;color:#4b5563;font-size:13px;max-width:100%}
.metric-x select,.e2e-output input{font:inherit;border:1px solid #dce2ea;border-radius:7px;
padding:6px 9px;min-width:0;background:white;color:#172337}
.e2e-output input{width:96px}
.e2e-output input[aria-invalid=true]{outline:1px solid #b42318}
@media(max-width:650px){.metric-bar .metric-sla{margin:0}.metric-x select{flex:1}}
.metric-tab.on{background:#172337;color:#fff}
.metric-panel h2{font-size:17px;font-weight:650;margin:0}
.metric-panel p{margin:6px 0 0;font-size:13px;color:#59667a}
[hidden]{display:none!important}
.metric-panel svg{display:block;width:100%;height:clamp(320px,29vw,420px);overflow:visible}
.tick,.axis{fill:#58677b;font:12px system-ui,sans-serif}
.sla-label{fill:#b42318;font:600 11px system-ui,sans-serif}
.metric-point{cursor:pointer}
.metric-point:hover circle:last-of-type,.metric-point:focus circle:last-of-type,
.metric-point.selected circle:last-of-type{stroke:#172337;stroke-width:2.5}
.metric-tags{pointer-events:none}
.metric-tags text{font:650 12px system-ui,sans-serif;fill:white}
.strategy-filters{border:1px solid #e3e9ef;background:#f7f9fb;border-radius:11px;padding:12px;max-height:435px;overflow:auto}
.strategy-filters h3{margin:0 0 8px;font-size:14px}
.strategy-filter{display:flex;width:100%;align-items:center;gap:8px;text-align:left;border:0;background:transparent;padding:8px 6px}
.strategy-filter.on,.strategy-filter:hover{background:#e5edf3}
.strategy-filter i{width:9px;height:9px;border-radius:50%;flex:none}
.strategy-filter span{min-width:0;white-space:normal;overflow-wrap:anywhere}
.strategy-filter b,.strategy-filter small{display:block}
.strategy-filter small{color:#627287;font-size:11px;margin-top:3px}
.readout{padding:10px 12px;border-radius:8px;background:#f3f8fa;min-height:40px;font-size:13px;color:#23495c}
@media(max-width:900px){.layout{grid-template-columns:minmax(0,1fr)}.strategy-filters{max-height:235px}}
main{max-width:1400px;margin:auto;padding:24px 3%}
header{margin-bottom:20px}
.card{padding:20px;background:white;border:1px solid #e0e6ec;border-radius:15px}
.metric-tabs{padding:3px;background:#f0f4f7;border-radius:10px;gap:3px}
.metric-tabs button{border:0;background:transparent;color:#44566d;font-weight:600;padding:7px 14px}
.metric-tabs button.on{background:#172337;color:white}
.metric-bar{padding-top:15px;border-top:1px solid #edf0f5}
.switches{display:flex;gap:10px 20px;flex-wrap:wrap;align-items:center;color:#40556c;font-size:13px}
.switches label{display:flex;gap:6px;align-items:center;cursor:pointer}
.switches input{margin:0;accent-color:#087b80;width:15px;height:15px}
#limit{margin-left:auto;color:#8b413a}
#guide{margin:4px 0 10px}
#plot{height:clamp(360px,34vw,510px)}
.strategy-filters{max-height:530px}
.strategy-filter{font-size:14px;padding:10px 7px}
.strategy-filter small{font-size:12px;line-height:1.5}
.strategy-filter.on{color:#07596c}
.readout{margin-top:16px}
#table-view summary{display:none}
#table-view .strategy-details{margin-top:0}
.table-mode .metric-tab{pointer-events:none}
.command-block,.base-commands{margin:12px 0;padding:14px 16px;background:white;border-radius:10px}
.command-block summary,.base-commands summary{cursor:pointer;font-weight:600}
.command-block button{position:absolute;right:14px;top:10px}
.command-block summary{padding-right:96px;line-height:26px}
.command-block pre{margin-top:10px;padding:12px;background:#f7f9fb;border-radius:8px}
.toolbar{flex-wrap:wrap}
#controls label{white-space:nowrap}
#controls select{max-width:100%}
@media(max-width:900px){main{padding:12px 8px}.card{padding:12px}.metric-x{width:100%}.metric-tabs button{padding:7px 9px}
#limit{margin:0}.strategy-filters{max-height:230px}.metric-x select{flex:1}}

"""

_CHART_SCRIPT = r"""
(() => {
 const $=id=>document.getElementById(id);
 const report=JSON.parse($("report-data").textContent), original="<!doctype html>"+document.documentElement.outerHTML;
 const {strategies,batch_sizes:batches,points}=report;
 const limits={ttft:report.ttft_sla_ms,itl:report.itl_sla_ms},input=$("sla");
 const filters=[...document.querySelectorAll(".strategy-filter")];
 const xSel=$("metric-x"),ySel=$("metric-y"),svg=$("plot"),details=$("matrix").querySelector("details");
 const fmt=(v,d=3)=>v.toLocaleString("en-US",{maximumFractionDigits:d});
 const tick=v=>v>=1e6?fmt(v/1e6,2)+"M":v>=1000?fmt(v/1000,2)+"k":fmt(+v.toPrecision(4),4);
 const positive=v=>Number.isFinite(v)&&v>0;
 const paired=p=>positive(p.ttft_ms)&&positive(p.itl_ms)&&!p.prefill_oom&&!p.decode_oom;
 const useE2E=report.metrics.includes("ttft")&&report.metrics.includes("itl")&&points.some(paired);
 const groups=strategies.map((s,i)=>({
  ...s,color:filters[i+1].querySelector("i").style.background,
  samples:new Map(points.filter(p=>p.strategy_name===s.name).map(p=>[p.batch_size,p]))
 }));
 let phase,focus="*",table=false,expanded=false;
 const buttons=selector=>[...document.querySelectorAll(selector)];
 function activate(button,on){
  button.classList.toggle("on",on);button.setAttribute("aria-pressed",on)
 }
 function option(el,key,label){el.add(new Option(label,key))}
 function choosePhase(key){
  phase=key;
  input.value=limits[key]??"";
  $("sla-unit").textContent=key==="ttft"?"ms":"ms/token";
  const pre=key==="ttft",name=pre?"TTFT (ms)":"ITL (ms/token)",kind=pre?"输入":"输出";
  buttons(".metric-tab").forEach(b=>activate(b,b.dataset.metric===key));
  xSel.replaceChildren();ySel.replaceChildren();
  option(xSel,"batch","Global Batch size");
  option(xSel,"time",name);
  if(!pre)option(xSel,"speed","单用户生成速度 (tok/s/用户)");
  if(useE2E)option(xSel,"e2e","E2E Normalized Interactivity (tok/s/用户)");
  option(ySel,"time",name);
  option(ySel,"chip","单卡"+kind+"吞吐 (tok/s/卡)");
  option(ySel,"cost","每美元"+kind+" Token (tok/$)");
  draw()
 }
 function switchView(showTable){
  if(!table)expanded=details.open;
  table=showTable;
  $("phases").hidden=table;$("table-title").hidden=!table;
  $("chart-view").hidden=table;$("controls").hidden=table;
  $("workspace").classList.toggle("table-mode",table);
  (table?$("table-view"):$("below")).append($("matrix"));
  details.open=table||expanded;
  activate($("as-table"),table);activate($("as-chart"),!table);
  draw()
 }
 filters.forEach(btn=>btn.onclick=()=>{
  focus=btn.dataset.strategy;
  filters.forEach(b=>activate(b,b===btn));
  buttons(".strategy-matrix [data-strategy]").forEach(n=>n.hidden=focus!=="*"&&n.dataset.strategy!==focus);
  $("matrix-count").textContent=focus==="*"?groups.length:1;
  draw()
 });
 function mark(tag,attrs,text,parent=svg){
  const n=document.createElementNS(svg.namespaceURI,tag);
  for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
  if(text!=null)n.textContent=text;
  parent.append(n);return n
 }
 function best(points,lower){
  const sorted=points.slice().sort((a,b)=>(lower?1:-1)*(a.x-b.x)||b.y-a.y);
  let peak=-Infinity;
  return sorted.filter(p=>{
   if(p.y<=peak)return false;
   peak=p.y;return true
  })
 }
 function draw(){
  if(table)return;
  const pre=phase==="ttft",byBatch=xSel.value==="batch",byTime=xSel.value==="time";
  const e2e=xSel.value==="e2e",cost=ySel.value==="cost",lat=ySel.value==="time";
  const length=$("length").valueAsNumber,price=$("price").valueAsNumber;
  const sla=input.valueAsNumber;
  const boundary=positive(sla)&&(byTime||lat);
  const frontier=!byBatch&&!lat;
  $("best").parentElement.hidden=!frontier;
  $("length").parentElement.hidden=!e2e;
  $("price").parentElement.hidden=!cost;
  $("extent").parentElement.hidden=!boundary;
  const invalid=input.validity.badInput||input.value!==""&&!positive(sla);
  input.setAttribute("aria-invalid",invalid);
  $("limit").textContent=invalid?"请输入正数或留空":"";
  const X=xSel.selectedOptions[0].text,Y=ySel.selectedOptions[0].text;
  const time=pre?"TTFT":"ITL";
  const desc=e2e?"端到端速度含首 Token 等待时间，按同一策略和 Batch 的 TTFT、ITL 估算。":
   byBatch?"横轴为全局并发请求数。":byTime?"横轴为 "+time+"，越靠左时延越低。":"单用户生成速度按 1,000 ÷ ITL（毫秒）计算。";
  $("guide").textContent=desc+(lat?(pre?"纵轴为首 Token 时延。":"纵轴为平均生成间隔，已计入 MTP 产出。"):
   cost?"每美元 Token 按单卡吞吐 × 3,600 ÷ 卡时成本估算。":"纵轴为当前阶段的单卡"+(pre?"输入":"输出")+"吞吐。");
  svg.setAttribute("aria-label",X+" – "+Y);
  svg.replaceChildren();
  const w=svg.clientWidth,h=svg.clientHeight;
  if(!w||!h)return;
  const label=(x,y,v,a="middle")=>mark("text",{class:"tick",x,y,"text-anchor":a},v);
  const error=msg=>{label(w/2,h/2,msg);$("readout").textContent=msg};
  if(e2e&&(!Number.isSafeInteger(length)||length<1))return error("请填写正整数输出长度");
  if(cost&&!positive(price))return error("请输入每卡每小时成本（美元）");
  const series=[];
  for(const g of groups){
   if(focus!=="*"&&focus!==g.name)continue;
   let list=[],segment=0;
   batches.forEach((batch,i)=>{
    const p=g.samples.get(batch),ms=p?.[phase+"_ms"];
    const oom=pre?p?.prefill_oom:p?.decode_oom;
    if(!positive(ms)||(!lat&&oom)||(e2e&&(!positive(p.ttft_ms)||p.prefill_oom||(length>1&&!paired(p))||oom))){
     segment++;return
    }
    const chip=batch*(pre?report.input_length:1)*1000/ms/g.num_devices;
    const x=byBatch?i:byTime?ms:e2e?1000*length/(p.ttft_ms+(length===1?0:(length-1)*p.itl_ms)):1000/ms;
    const y=lat?ms:cost?chip*3600/price:chip;
    if(!Number.isFinite(x)||!positive(y)){segment++;return}
    const mem=pre?p.prefill_memory_available_gb:p.decode_memory_available_gb;
    const values=[g.name,"Batch "+batch];
    if(g.dp_size>1)values.push("Per-DP Batch "+(p.batch_per_dp_rank??"—"));
    values.push(time+" "+fmt(ms)+(pre?" ms":" ms/token"));
    if(!oom&&positive(chip))values.push("单卡 "+fmt(chip,2)+" tok/s");
    if(!byBatch&&!byTime)values.push((e2e?"端到端":"单用户")+" "+fmt(x,2)+" tok/s/用户");
    if(cost)values.push(fmt(y,2)+" tok/$");
    if(Number.isFinite(mem))values.push("可用显存 "+fmt(mem,2)+" GB");
    if(!pre&&p.average_tokens_per_step>1&&positive(p.decode_step_s))
     values.push("Decode + MTP "+fmt(p.decode_step_s*1000)+" ms/步",fmt(p.average_tokens_per_step)+" token/步");
    if(oom)values.push("OOM");
    if(positive(sla)&&ms>sla)values.push("超过 SLA");
    list.push({x,y,segment,oom,tip:values.join(" · ")})
   });
   if(frontier&&$("best").checked)list=best(list,byTime);
   if(list.length)series.push({g,list})
  }
  const all=series.flatMap(s=>s.list);
  if(!all.length)return error("当前筛选下没有有效数据");
  const idle=all.length+" 个采样点 · 点击圆点查看 Batch、时延、吞吐和显存。";
  $("readout").textContent=idle;
  const left=w<500?52:68,right=w-(w<500?20:118),top=38,bottom=h-52;
  const ceiling=v=>{const step=10**Math.floor(Math.log10(v/5))/2;return Math.ceil(v*1.07/5/step)*5*step};
  const full=boundary&&$("extent").checked;
  const hiY=ceiling(all.reduce((m,p)=>Math.max(m,p.y),full&&lat?sla:0));
  const hiX=byBatch?batches.length-1:ceiling(all.reduce((m,p)=>Math.max(m,p.x),full&&byTime?sla:0));
  const x=v=>left+(right-left)*(hiX?v/hiX:.5),y=v=>bottom-(bottom-top)*v/hiY;
  const line=(a,b,c,d)=>mark("line",{x1:a,y1:b,x2:c,y2:d,stroke:"#e0e7ef"});
  label(left,17,Y,"start");
  label((left+right)/2,h-7,e2e&&w<500?"端到端速度 (tok/s/用户)":X);
  for(let i=0;i<=5;i++){
   const v=i*hiY/5;line(left,y(v),right,y(v));label(left-9,y(v)+4,tick(v),"end")
  }
  const count=Math.max(2,Math.floor((right-left)/75)),stride=Math.max(1,Math.ceil(hiX*40/(right-left)));
  const ticks=byBatch?batches.map((_,i)=>i):Array.from({length:count+1},(_,i)=>hiX*i/count);
  for(const v of ticks){
   if(byBatch&&v!==hiX&&(v%stride||v+stride>hiX))continue;
   line(x(v),top,x(v),bottom);label(x(v),bottom+21,byBatch?batches[v]:tick(v))
  }
  if(boundary&&sla<=(byTime?hiX:hiY)){
   const a=byTime?x(sla):left,b=lat?y(sla):bottom;
   mark("rect",{class:"sla-timeout-region",x:a,y:top,width:right-a,height:b-top,fill:"#b42318",opacity:.07});
   mark("line",{x1:a,y1:byTime?top:b,x2:byTime?a:right,y2:b,stroke:"#c23c36","stroke-dasharray":"5 4"});
   mark("text",{class:"sla-label",x:right,y:Math.max(top-5,b-6),"text-anchor":"end"},"SLA "+sla+" "+$("sla-unit").textContent)
  }
  const ends=[];
  for(const {g,list} of series){
   const segments=new Map();
   for(const p of list){
    if(!segments.has(p.segment))segments.set(p.segment,[]);
    segments.get(p.segment).push(p)
   }
   if($("lines").checked)for(const pts of segments.values()){
    if(pts.length<2)continue;
    pts.sort((a,b)=>a.x-b.x);
    mark("polyline",{points:pts.map(p=>x(p.x)+","+y(p.y)).join(" "),stroke:g.color,fill:"none","stroke-width":2.4,"stroke-linejoin":"round"})
   }
   const end=list.reduce((a,b)=>a.x>b.x?a:b);
   ends.push({name:g.name,color:g.color,x:x(end.x),y:y(end.y)})
  }
  if(w>=500)badges(mark("g",{class:"metric-tags"}),ends,right,top,bottom,101);
  let pinned=null;
  for(const {g,list} of series)for(const p of list){
   const n=mark("g",{class:"metric-point",role:"button",tabindex:0,"aria-label":p.tip,transform:"translate("+x(p.x)+" "+y(p.y)+")"});
   mark("title",{},p.tip,n);
   mark("circle",{r:8,fill:"transparent"},null,n);
   mark("circle",{r:4.8,fill:p.oom?"#b42318":g.color,stroke:"white","stroke-width":1.4},null,n);
   n.onfocus=n.onmouseenter=()=>{$("readout").textContent=p.tip};
   n.onblur=n.onmouseleave=()=>{$("readout").textContent=pinned?.getAttribute("aria-label")||idle};
   n.onclick=()=>{pinned?.classList.remove("selected");pinned=n;n.classList.add("selected");n.onfocus()};
   n.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();n.onclick()}}
  }
 }
 function badges(layer,ends,right,top,bottom,width){
  const gap=25;
  if(ends.length*gap>bottom-top+gap)return;
  ends.sort((a,b)=>a.y-b.y);
  let next=top;
  ends.forEach(e=>{e.target=Math.max(next,e.y);next=e.target+gap});
  next=bottom;
  for(const e of ends.reverse()){
   const y=Math.min(next,e.target);next=y-gap;
   const label=mark("text",{x:right+19,y:y+4},e.name,layer);
   const natural=label.getComputedTextLength();
   const length=Math.min(natural,width-14);
   if(length<natural){label.setAttribute("textLength",length);label.setAttribute("lengthAdjust","spacingAndGlyphs")}
   mark("path",{d:"M"+e.x+" "+e.y+" L"+(right+3)+" "+e.y+" L"+(right+12)+" "+y,
    stroke:e.color,fill:"none",opacity:.72,"stroke-dasharray":xSel.value!=="batch"?"3 3":"none"},null,layer);
   mark("rect",{x:right+12,y:y-10.5,width:length+14,height:21,rx:5,fill:e.color},null,layer);
   layer.append(label)
  }
 }

 buttons(".metric-tab").forEach(b=>b.onclick=()=>choosePhase(b.dataset.metric));
 $("as-chart").onclick=()=>switchView(false);
 $("as-table").onclick=()=>switchView(true);
 xSel.onchange=()=>{
  ySel.options[0].disabled=xSel.value==="time";
  if(xSel.value==="time"&&ySel.value==="time")ySel.value="chip";
  draw()
 };
 ySel.onchange=$("extent").onchange=$("lines").onchange=$("best").onchange=draw;
 input.oninput=()=>{limits[phase]=input.value;draw()};
 $("length").oninput=$("price").oninput=draw;
 $("download").onclick=()=>{
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([original],{type:"text/html;charset=utf-8"}));
  a.download=$("download").dataset.name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
 };
 const copy=$("copy-command");
 if(copy)copy.onclick=async()=>{
  try{await navigator.clipboard.writeText($("command-text").textContent);copy.textContent="已复制"}
  catch{$("command-text").parentElement.open=true;copy.textContent="请手动复制"}
 };
 choosePhase(report.metrics.includes("ttft")?"ttft":report.metrics[0]);
 new ResizeObserver(draw).observe(svg)
})();
"""


def render_strategy_html(report: StrategyLatencyReport, *, download_name: str = "strategy-latency.html") -> str:
    payload = json.dumps(strategy_payload(report), ensure_ascii=False).replace("<", "\\u003c")
    command = ""
    if report.command.strip():
        command = (
            "<details class='command-block' open><summary>生成命令</summary>"
            "<button type='button' id='copy-command'>复制命令</button>"
            f"<pre id='command-text'>{html.escape(report.command.strip())}</pre></details>"
        )
    tabs = "".join(
        f"<button class='metric-tab' data-metric='{metric}'>{label}</button>"
        for metric, label in (("ttft", "Prefill · TTFT"), ("itl", "Decode · ITL"))
        if metric in report.metrics
    )
    model = html.escape(report.model_id.rstrip("/").split("/")[-1])
    length, context = report.input_length, report.context_length
    phases = []
    if "ttft" in report.metrics:
        phases.append(f"TTFT Query {length:,} · Context {context or 0:,}")
    if "itl" in report.metrics:
        base = 1 if context is None else length
        queries = {s.num_mtp_tokens + 1 if s.num_mtp_tokens else base for s in report.strategies}
        query = "/".join(f"{q:,}" for q in sorted(queries or {base}))
        phases.append(f"ITL Query {query} · Context {length if context is None else context:,}")
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<title>{model} · 多切分策略性能对比</title><style>{_CHART_STYLE}</style></head>
<body><main>
<header class='toolbar'><div><h1>{model} · 多切分策略性能对比</h1>
<p class='meta'>{html.escape(report.device)} · {' · '.join(phases)} Token · {len(report.strategies)} 种策略 · {len(report.batch_sizes)} 个 Batch</p>
</div><button id='download' data-name='{html.escape(download_name, quote=True)}'>下载 HTML</button></header>
{command}
<section class='card'>
<div class='toolbar'><b id='table-title' hidden>各策略时延对比</b><div id='phases' class='metric-tabs'>{tabs}</div>
<div class='metric-tabs'><button id='as-chart' class='on'>图表</button><button id='as-table'>表格</button></div></div>
<div id='controls'>
<div class='metric-bar'>
<label class='metric-x'>横轴 <select id='metric-x'></select></label>
<label class='metric-x'>纵轴 <select id='metric-y'></select></label>
<label class='e2e-output'>SLA ≤ <input id='sla' type='number' min='0' step='any' placeholder='选填'
 aria-describedby='limit'><span id='sla-unit'></span></label>
<label class='e2e-output' hidden>假设输出 <input id='length' type='number' min='1' step='1' value='1024'> Token</label>
<label class='e2e-output' hidden>美元 / 卡时 <input id='price' type='number' min='0' step='any' placeholder='填写成本'></label>
</div>
<div class='switches'><label><input type='checkbox' id='lines' checked>显示连线</label>
<label hidden><input type='checkbox' id='best' checked>只看最优点</label>
<label hidden><input type='checkbox' id='extent' checked>显示完整 SLA 范围</label><span id='limit' role='status'></span></div>
</div>
<div id='workspace' class='layout'>
<div class='charts'><div id='chart-view' class='metric-panel'><p id='guide'></p>
<svg id='plot' role='group'></svg><div class='readout' id='readout' aria-live='polite'></div></div>
<div id='table-view'></div></div>{_strategy_filters(report)}</div>
<div id='below'><div id='matrix'>{_table(report)}</div></div>
</section>
{_base_text_generate_commands(report)}
</main><script type='application/json' id='report-data'>{payload}</script>
<script>{_CHART_SCRIPT}</script></body></html>"""
