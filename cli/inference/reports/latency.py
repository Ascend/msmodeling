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

"""Aggregate analytic bound components and render a self-contained HTML report."""

from __future__ import annotations

import html
import json
from dataclasses import asdict, dataclass, field
from operator import attrgetter
from typing import Any, Iterable, Mapping, Optional, Sequence

import torch

from cli.inference.reports.frontier import FRONTIER_PANEL, FRONTIER_SCRIPT, FRONTIER_STYLE
from tensor_cast.performance_model.base import PerformanceModel
from tensor_cast.performance_model.bound_analyzer import (
    COMMUNICATION_BOUND,
    COMPUTE_BOUND_GP,
    COMPUTE_BOUND_MMA,
    MEMORY_BOUND,
    UNKNOWN_BOUND,
    BoundAnalyzer,
)

BOUND_ORDER = (
    MEMORY_BOUND,
    COMPUTE_BOUND_MMA,
    UNKNOWN_BOUND,
)

BOUND_LABELS = {
    MEMORY_BOUND: "访存 memory",
    COMMUNICATION_BOUND: "通信 communication",
    COMPUTE_BOUND_MMA: "计算 compute",
    COMPUTE_BOUND_GP: "计算 compute",
    UNKNOWN_BOUND: "未分类",
}

BOUND_COLORS = {
    MEMORY_BOUND: "#c47b2b",
    COMMUNICATION_BOUND: "#6d5bd0",
    COMPUTE_BOUND_MMA: "#0f6e8c",
    COMPUTE_BOUND_GP: "#0f6e8c",
    UNKNOWN_BOUND: "#8a8175",
}

SERIES_COLORS = (
    "#1c1915",
    "#0f6e8c",
    "#c47b2b",
    "#1d7a46",
    "#6d5bd0",
    "#8d2f2f",
    "#3f7cac",
    "#b85c38",
    "#2f6f4e",
    "#7a4e8a",
)

_COMPONENT_STATS = {
    "memory": "memory_access_time_s",
    "communication": "comm_time_s",
    "mma": "mma_ops_time_s",
    "gp": "gp_ops_time_s",
}


@dataclass
class BoundShare:
    """Seconds attributed to each roofline component."""

    memory_s: float = 0.0
    communication_s: float = 0.0
    mma_s: float = 0.0
    gp_s: float = 0.0

    def total_s(self) -> float:
        return self.memory_s + self.communication_s + self.mma_s + self.gp_s

    def add(self, other: "BoundShare") -> "BoundShare":
        return BoundShare(
            memory_s=self.memory_s + other.memory_s,
            communication_s=self.communication_s + other.communication_s,
            mma_s=self.mma_s + other.mma_s,
            gp_s=self.gp_s + other.gp_s,
        )

    def percent(self) -> dict[str, float]:
        total = self.total_s()
        raw = {
            MEMORY_BOUND: self.memory_s,
            COMMUNICATION_BOUND: self.communication_s,
            COMPUTE_BOUND_MMA: self.mma_s,
            COMPUTE_BOUND_GP: self.gp_s,
        }
        if total <= 0:
            return {key: 0.0 for key in raw}
        return {key: value * 100.0 / total for key, value in raw.items()}

    def dominant(self) -> str:
        """Match trace ``is_compute_bound``: compute_time_s > memory_access_time_s."""
        compute_s = self.mma_s + self.gp_s
        if compute_s <= 0 and self.memory_s <= 0 and self.communication_s <= 0:
            return UNKNOWN_BOUND
        if compute_s > self.memory_s:
            return COMPUTE_BOUND_MMA
        return MEMORY_BOUND

    @classmethod
    def from_mapping(cls, values: Mapping[str, float]) -> "BoundShare":
        return cls(
            memory_s=float(values.get(MEMORY_BOUND, 0.0) or 0.0),
            communication_s=float(values.get(COMMUNICATION_BOUND, 0.0) or 0.0),
            mma_s=float(values.get(COMPUTE_BOUND_MMA, 0.0) or 0.0),
            gp_s=float(values.get(COMPUTE_BOUND_GP, 0.0) or 0.0),
        )

    @classmethod
    def from_result(cls, result: PerformanceModel.Result) -> "BoundShare":
        components = BoundAnalyzer.components(result)
        return cls(
            memory_s=components.memory_time_s,
            communication_s=components.communication_time_s,
            mma_s=components.mma_ops_time_s,
            gp_s=components.gp_ops_time_s,
        )


@dataclass
class OperatorSample:
    """One operator at one input shape. ``latency_s`` is the analytic average."""

    name: str
    latency_s: float
    calls: int
    share: BoundShare
    input_shapes: str = ""
    op_name: str = ""

    @property
    def bound(self) -> str:
        return self.share.dominant()

    @property
    def total_s(self) -> float:
        return self.latency_s * self.calls


@dataclass
class SweepPoint:
    batch_size: int
    latency_s: Optional[float]
    classified: BoundShare
    components: BoundShare
    operators: tuple[OperatorSample, ...] = ()
    memory_available_gb: Optional[float] = None
    oom: bool = False

    @property
    def bound_breakdown(self) -> BoundShare:
        """Prefer runtime component times, falling back to classified buckets for older reports."""
        return self.components if self.components.total_s() > 0 else self.classified

    @property
    def bound(self) -> str:
        return self.bound_breakdown.dominant()


@dataclass(frozen=True)
class BoundTransition:
    batch_size: int
    previous: str
    current: str


@dataclass
class LatencyReport:
    model_id: str
    device: str
    phase: str
    query_length: int
    context_length: int
    tp_size: int
    quantize_linear: str
    performance_model: str
    points: list[SweepPoint] = field(default_factory=list)
    top_k: int = 10
    command: str = ""
    num_devices: Optional[int] = None
    average_tokens_per_step: Optional[float] = None

    def network_transitions(self) -> list[BoundTransition]:
        return bound_transitions([p for p in self.points if not p.oom], lambda point: point.bound)

    def top_operators(self) -> list[str]:
        unify_matmul_curves(self.points)
        unify_grouped_list_shapes(self.points)
        return select_top_operators(self.points, self.top_k)


def bound_transitions(points: Sequence[Any], bound_of, batch_of=None) -> list[BoundTransition]:
    """Record the batch size where the dominant bound changes."""
    if batch_of is None:
        batch_of = attrgetter("batch_size")
    changes: list[BoundTransition] = []
    previous: Optional[str] = None
    for point in points:
        current = bound_of(point)
        if previous is not None and current != previous:
            changes.append(BoundTransition(batch_size=batch_of(point), previous=previous, current=current))
        previous = current
    return changes


def select_top_operators(points: Sequence[SweepPoint], top_k: int) -> list[str]:
    """Keep Top K groups, extending the list for groups reaching 10% at any batch."""
    totals: dict[str, float] = {}
    significant: set[str] = set()
    for point in points:
        for operator in point.operators:
            totals[operator.name] = totals.get(operator.name, 0.0) + operator.total_s
            if point.latency_s and operator.total_s / point.latency_s >= 0.10:
                significant.add(operator.name)
    ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
    return [name for index, (name, _total) in enumerate(ranked) if index < top_k or name in significant]


def _tensor_list_label(values: Sequence[Any]) -> Optional[str]:
    """Summarize a list of expert tensors without listing every token count."""
    tensors = [item for item in values if isinstance(item, torch.Tensor)]
    if not tensors:
        return None
    shapes = [tuple(int(dim) for dim in tensor.shape) for tensor in tensors]
    rank = len(shapes[0])
    if rank == 0 or any(len(shape) != rank for shape in shapes):
        counts: dict[tuple[int, ...], int] = {}
        for shape in shapes:
            counts[shape] = counts.get(shape, 0) + 1
        return ", ".join(f"{count}x{list(shape)}" for shape, count in counts.items())
    groups: dict[tuple[int, ...], list[int]] = {}
    for shape in shapes:
        groups.setdefault(shape[1:], []).append(shape[0])
    parts = []
    for tail, leads in groups.items():
        lead = str(leads[0]) if len(set(leads)) == 1 else "tokens"
        dims = [lead, *(str(dim) for dim in tail)]
        parts.append(f"{len(leads)}x[{', '.join(dims)}]")
    return ", ".join(parts)


def input_shapes_label(op_info: Any) -> str:
    """Tensor shapes in the same text as Runtime.table_averages(group_by_input_shapes=True)."""
    shapes = []
    for arg in getattr(op_info, "args", ()) or ():
        if isinstance(arg, torch.Tensor):
            shapes.append(str(list(arg.shape)))
        elif isinstance(arg, (list, tuple)):
            label = _tensor_list_label(arg)
            if label:
                shapes.append(label)
    return ", ".join(shapes)


def operator_series_name(op_name: str, input_shapes: str) -> str:
    if input_shapes:
        return f"{op_name} {input_shapes}"
    return op_name


def _split_shape_pieces(input_shapes: str) -> Optional[list[list[str]]]:
    pieces: list[list[str]] = []
    for piece in input_shapes.split("], "):
        if not piece.endswith("]"):
            piece += "]"
        if not (piece.startswith("[") and piece.endswith("]")):
            return None
        inner = piece[1:-1].strip()
        pieces.append([] if not inner else [item.strip() for item in inner.split(",")])
    return pieces


def _join_shape_pieces(pieces: Sequence[Sequence[str]]) -> str:
    return ", ".join("[" + ", ".join(dims) + "]" for dims in pieces)


def _mark_batch_extent(dims: list[str], batch_size: int, scale_multiples: bool) -> None:
    """Rewrite a leading extent that is only the current batch."""
    if not dims or batch_size < 1:
        return
    if len(dims) == 1 and dims[0] == str(batch_size + 1):
        dims[0] = "B"
        return
    if dims[0] == str(batch_size):
        dims[0] = "B"
        return
    if not scale_multiples or not dims[0].isdigit():
        return
    size = int(dims[0])
    if size > batch_size and size % batch_size == 0:
        dims[0] = f"B*{size // batch_size}"


def _canonicalize_attention_pieces(pieces: list[list[str]], batch_size: int) -> None:
    """Drop batch-sized cache allocation from the attention shape.

    The latency formula uses heads, head size, and per-request query/seq lengths.
    Key and value share the paged cache shape (total_num_blocks, block, heads, dim);
    total_num_blocks is capacity for the whole batch. query_start_loc is batch + 1.
    Neither one is a second attention shape.
    """
    signatures = [tuple(dims) for dims in pieces]
    for dims, signature in zip(pieces, signatures):
        if len(dims) == 4 and signatures.count(signature) >= 2:
            dims[0] = "cache"
            continue
        _mark_batch_extent(dims, batch_size, scale_multiples=True)


def _is_matmul(op_name: str) -> bool:
    """Gemm whose latency is ``2 * M * K * N``. The second tensor is the weight."""
    return "aten.mm" in op_name or "static_quant_linear" in op_name


def _canonicalize_matmul_pieces(pieces: list[list[str]], batch_size: int) -> None:
    """One curve per weight. ``M`` is the batch or ``batch * query`` token count.

    Only the activation's leading dimension is rewritten. A weight such as
    ``[5120, 25600]`` stays numeric even when 5120 is divisible by the batch.
    """
    if pieces:
        _mark_batch_extent(pieces[0], batch_size, scale_multiples=True)


def _matmul_weight_key(op_name: str, input_shapes: str) -> Optional[tuple]:
    """Identity of a matmul without the token count M."""
    if not _is_matmul(op_name):
        return None
    pieces = _split_shape_pieces(input_shapes)
    if not pieces or not pieces[0]:
        return None
    tail = [tuple(dims) for dims in pieces]
    tail[0] = tuple(tail[0][1:])
    return (op_name, tuple(tail))


def _resolved_matmul_m(label: str, batch_size: int) -> Optional[int]:
    if label == "B":
        return batch_size
    if label.startswith("B*") and label[2:].isdigit():
        return batch_size * int(label[2:])
    if label.isdigit():
        return int(label)
    return None


def _stable_matmul_token(observations: Sequence[tuple[int, str]]) -> str:
    """One label for every batch of the same weight.

    ``B`` and ``B*query`` cover dense decode and prefill. Expert routing loads
    a token count that is not a multiple of the batch, so those stay one curve
    under ``tokens`` for any model.
    """
    quotients = []
    for batch_size, label in observations:
        if label == "tokens":
            return "tokens"
        value = _resolved_matmul_m(label, batch_size)
        if value is None or batch_size < 1 or value % batch_size != 0:
            return "tokens"
        quotients.append(value // batch_size)
    if len(set(quotients)) != 1:
        return "tokens"
    quotient = quotients[0]
    return "B" if quotient == 1 else f"B*{quotient}"


def _replace_matmul_m(input_shapes: str, token: str) -> str:
    pieces = _split_shape_pieces(input_shapes)
    if not pieces or not pieces[0]:
        return input_shapes
    pieces[0][0] = token
    return _join_shape_pieces(pieces)


def unify_matmul_curves(points: Sequence[SweepPoint]) -> None:
    """Join matmul calls that share a weight and differ only by token count."""
    grouped: dict[tuple, list[tuple[SweepPoint, OperatorSample]]] = {}
    for point in points:
        for sample in point.operators:
            op_name = sample.op_name or sample.name.split(" ", 1)[0]
            key = _matmul_weight_key(op_name, sample.input_shapes)
            if key is None:
                continue
            grouped.setdefault(key, []).append((point, sample))
    if not grouped:
        return
    tokens = {
        key: _stable_matmul_token(
            [(point.batch_size, _split_shape_pieces(sample.input_shapes)[0][0]) for point, sample in rows]
        )
        for key, rows in grouped.items()
    }
    for point in points:
        merged: dict[tuple, OperatorSample] = {}
        order: list[tuple] = []
        kept: list[OperatorSample] = []
        for sample in point.operators:
            op_name = sample.op_name or sample.name.split(" ", 1)[0]
            key = _matmul_weight_key(op_name, sample.input_shapes)
            if key is None:
                kept.append(sample)
                continue
            shapes = _replace_matmul_m(sample.input_shapes, tokens[key])
            name = operator_series_name(op_name, shapes)
            current = merged.get(key)
            if current is None:
                sample.input_shapes = shapes
                sample.name = name
                sample.op_name = op_name
                merged[key] = sample
                order.append(key)
                continue
            calls = current.calls + sample.calls
            total_s = current.total_s + sample.total_s
            current.calls = calls
            current.latency_s = total_s / calls if calls else 0.0
            current.share = current.share.add(sample.share)
        ordered = [*kept, *(merged[key] for key in order)]
        point.operators = tuple(sorted(ordered, key=lambda item: (-item.total_s, item.name)))


def _grouped_pieces(input_shapes: str) -> Optional[list[str]]:
    if "x[" not in input_shapes:
        return None
    pieces = []
    for piece in input_shapes.split("], "):
        if not piece.endswith("]"):
            piece += "]"
        if "x[" not in piece:
            return None
        pieces.append(piece)
    return pieces


def _parse_grouped_piece(piece: str) -> Optional[tuple[str, list[str]]]:
    count, marker, rest = piece.partition("x[")
    if not count.isdigit() or marker != "x[" or not rest.endswith("]"):
        return None
    dims = [item.strip() for item in rest[:-1].split(",") if item.strip()]
    if not dims:
        return None
    return count, dims


def _grouped_series_key(op_name: str, parsed: list[tuple[str, list[str]]]) -> tuple:
    _count, first_dims = parsed[0]
    rest = tuple(tuple(dims) for _count, dims in parsed[1:])
    return (op_name, tuple(first_dims[1:]), rest)


def _same_or(values: list[str], fallback: str) -> str:
    return values[0] if len(set(values)) == 1 else fallback


def unify_grouped_list_shapes(points: Sequence[SweepPoint]) -> None:
    """One curve per weight. List length and the token count may follow the batch."""
    grouped: dict[tuple, list[tuple[SweepPoint, OperatorSample]]] = {}
    parsed_by_id: dict[int, list[tuple[str, list[str]]]] = {}
    for point in points:
        for sample in point.operators:
            pieces = _grouped_pieces(sample.input_shapes)
            if not pieces:
                continue
            parsed = [_parse_grouped_piece(piece) for piece in pieces]
            if any(part is None for part in parsed):
                continue
            op_name = sample.op_name or sample.name.split(" ", 1)[0]
            key = _grouped_series_key(op_name, parsed)
            grouped.setdefault(key, []).append((point, sample))
            parsed_by_id[id(sample)] = parsed
    if not grouped:
        return
    labels: dict[tuple, tuple[str, tuple[str, ...]]] = {}
    for key, rows in grouped.items():
        parsed_rows = [parsed_by_id[id(sample)] for _, sample in rows]
        lead = _same_or([parsed[0][1][0] for parsed in parsed_rows], "tokens")
        counts = tuple(
            _same_or([parsed[index][0] for parsed in parsed_rows], "n") for index in range(len(parsed_rows[0]))
        )
        labels[key] = (lead, counts)
    for point in points:
        merged: dict[tuple, OperatorSample] = {}
        order: list[tuple] = []
        kept: list[OperatorSample] = []
        for sample in point.operators:
            parsed = parsed_by_id.get(id(sample))
            if parsed is None:
                kept.append(sample)
                continue
            op_name = sample.op_name or sample.name.split(" ", 1)[0]
            _count, first_dims = parsed[0]
            key = _grouped_series_key(op_name, parsed)
            lead, counts = labels[key]
            first = f"{counts[0]}x[{', '.join([lead, *first_dims[1:]])}]"
            rest = [f"{counts[index]}x[{', '.join(dims)}]" for index, (_count, dims) in enumerate(parsed[1:], start=1)]
            shapes = ", ".join([first, *rest])
            name = operator_series_name(op_name, shapes)
            current = merged.get(key)
            if current is None:
                sample.input_shapes = shapes
                sample.name = name
                sample.op_name = op_name
                merged[key] = sample
                order.append(key)
                continue
            calls = current.calls + sample.calls
            total_s = current.total_s + sample.total_s
            current.calls = calls
            current.latency_s = total_s / calls if calls else 0.0
            current.share = current.share.add(sample.share)
        ordered = [*kept, *(merged[key] for key in order)]
        point.operators = tuple(sorted(ordered, key=lambda item: (-item.total_s, item.name)))


def canonical_input_shapes(input_shapes: str, batch_size: int, op_name: str = "") -> str:
    """Mark a leading dimension equal to this batch as B so the same op stays one curve."""
    if not input_shapes or batch_size < 1:
        return input_shapes
    pieces = _split_shape_pieces(input_shapes)
    if pieces is None:
        return input_shapes
    if "attention" in op_name:
        _canonicalize_attention_pieces(pieces, batch_size)
    elif op_name in ("aten.addmm", "aten.addmm.default"):
        # AddMM takes bias, activation, weight in that order.
        _canonicalize_matmul_pieces(pieces[1:2], batch_size)
    elif _is_matmul(op_name):
        _canonicalize_matmul_pieces(pieces, batch_size)
    else:
        for dims in pieces:
            if dims and dims[0] == str(batch_size):
                dims[0] = "B"
    return _join_shape_pieces(pieces)


def aggregate_operators(
    events: Iterable[Any],
    model_name: str,
    batch_size: int = 0,
) -> tuple[OperatorSample, ...]:
    """Average analytic time for each operator name and input shape."""
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for event in events:
        if getattr(event, "is_spill", False):
            continue
        result = event.perf_results.get(model_name)
        if result is None:
            continue
        op_info = event.op_invoke_info
        op_name = str(op_info.func)
        shapes = canonical_input_shapes(input_shapes_label(op_info), batch_size, op_name)
        slot = grouped.setdefault((op_name, shapes), {"total_s": 0.0, "calls": 0, "share": BoundShare()})
        slot["total_s"] += float(result.execution_time_s)
        slot["calls"] += 1
        slot["share"] = slot["share"].add(BoundShare.from_result(result))
    samples = []
    for (op_name, shapes), slot in grouped.items():
        calls = int(slot["calls"])
        average_s = slot["total_s"] / calls if calls else 0.0
        samples.append(
            OperatorSample(
                name=operator_series_name(op_name, shapes),
                latency_s=average_s,
                calls=calls,
                share=slot["share"],
                input_shapes=shapes,
                op_name=op_name,
            )
        )
    samples.sort(key=lambda sample: (-sample.total_s, sample.name))
    return tuple(samples)


def describe_bounds(points: Sequence[SweepPoint], bound_of, subject: str) -> str:
    points = [p for p in points if not p.oom]
    if not points:
        return f"{subject}没有采样点。"
    first = bound_of(points[0])
    changes = bound_transitions(points, bound_of)
    if not changes:
        return f"{subject}在扫描的 batch 范围内一直是{BOUND_LABELS[first]}。"
    sentence = f"{subject}在 batch {points[0].batch_size} 是{BOUND_LABELS[first]}"
    for change in changes:
        sentence += f"，从 batch {change.batch_size} 起转为{BOUND_LABELS[change.current]}"
    return sentence + "。"


def report_payload(report: LatencyReport) -> dict[str, Any]:
    """JSON-ready view of the sweep, including per-operator bound labels."""
    top = report.top_operators()
    points = []
    for point in report.points:
        operators = []
        for sample in point.operators:
            if sample.name not in top:
                continue
            operators.append(
                {
                    "name": sample.name,
                    "latency_ms": sample.latency_s * 1e3,
                    "calls": sample.calls,
                    "bound": sample.bound,
                    "components_percent": sample.share.percent(),
                    "components_s": asdict(sample.share),
                    "op_name": sample.op_name,
                    "input_shapes": sample.input_shapes,
                    "network_share_percent": _network_share(sample.total_s, point.latency_s),
                }
            )
        points.append(
            {
                "batch_size": point.batch_size,
                "latency_ms": None if point.latency_s is None else point.latency_s * 1e3,
                "oom": point.oom,
                "memory_available_gb": point.memory_available_gb,
                "bound": point.bound,
                "classified_s": asdict(point.classified),
                "components_s": asdict(point.components),
                "classified_percent": point.classified.percent(),
                "components_percent": point.components.percent(),
                "operators": operators,
            }
        )
    return {
        "model_id": report.model_id,
        "device": report.device,
        "phase": report.phase,
        "query_length": report.query_length,
        "context_length": report.context_length,
        "tp_size": report.tp_size,
        **({"num_devices": report.num_devices} if report.num_devices is not None else {}),
        **(
            {"average_tokens_per_step": report.average_tokens_per_step}
            if report.average_tokens_per_step is not None
            else {}
        ),
        "quantize_linear": report.quantize_linear,
        "performance_model": report.performance_model,
        "network_summary": describe_bounds(report.points, lambda point: point.bound, "整网"),
        "transitions": [asdict(item) for item in report.network_transitions()],
        "top_k": report.top_k,
        "top_operators": top,
        "command": report.command,
        "points": points,
    }


def render_html(report: LatencyReport, *, download_name: Optional[str] = None) -> str:
    top = report.top_operators()
    short_labels = _operator_labels(top)
    batches = [point.batch_size for point in report.points]
    network_ms = [None if point.latency_s is None else point.latency_s * 1e3 for point in report.points]
    network_bounds = [point.bound for point in report.points]
    filename = download_name or _download_name(report)
    display_model = _display_model_name(report.model_id)
    phase_label = {"decode": "Decode", "prefill": "Prefill"}.get(report.phase, report.phase)
    body = [
        "<header class='page'>",
        "<div class='page-top'>",
        "<div>",
        f"<h1>{html.escape(display_model)} · {html.escape(phase_label)} 时延趋势</h1>",
        "<p class='header-kicker'>Batch sweep · 调度后的设备执行时间</p>",
        "</div>",
        "<p class='toolbar'><button type='button' id='download-report' data-name='"
        + html.escape(filename, quote=True)
        + "'>下载报告</button></p>",
        "</div>",
        _meta_badges(report),
        _command_block(report.command),
        "</header>",
        FRONTIER_PANEL,
        f"<section><h2>{html.escape(display_model)} · {html.escape(phase_label)} 整网执行时延</h2>",
        "<p class='chart-intro'><strong>横轴</strong> Batch size <i>·</i> "
        "<strong>纵轴</strong> 调度后的设备执行时间（ms）</p>",
        "<div class='network-analysis'><div class='batch-plot'>",
        _latency_chart(
            "整网",
            batches,
            network_ms,
            network_bounds,
            width=960,
            height=400,
            oom=[point.oom for point in report.points],
            available_gb=[point.memory_available_gb for point in report.points],
        ),
        "</div>",
        _network_batch_panel(report),
        "</div>",
        "<div class='section-tools'><p id='network-readout' class='section-readout' aria-live='polite'>"
        "点击圆点或 Batch 读数，查看时延、bound 和可用显存。</p>",
        _legend(),
        "</div>",
        _oom_note(report),
        _network_table(report),
        "</section>",
        f"<section><h2>{html.escape(display_model)} · {html.escape(phase_label)} 关键算子时延趋势</h2>",
        "<div class='chart-head'><p class='chart-intro'><strong>横轴</strong> Batch size <i>·</i> "
        "<strong>纵轴</strong> 算子 analytic avg（ms） <i>·</i> "
        "同一条线表示同一算子和输入 shape。</p>",
        "<div class='view-switch'><button type='button' id='toggle-all-names' aria-expanded='false'>展开全部名称</button>"
        "<span class='view-mode' role='group' aria-label='显示方式'>"
        "<button type='button' class='view-button on' data-view='chart'>曲线</button>"
        "<button type='button' class='view-button' data-view='table'>表格</button></span></div>",
        "</div>",
        "<div class='op-analysis' id='op-chart-view'>",
        _top_trend_chart(report),
        _operator_tags(report, top),
        "<div class='section-tools'><p id='point-readout' class='section-readout' aria-live='polite'>"
        "点击圆点查看 Batch、平均时延、bound 和占整网比例。点击算子单独查看。</p>",
        "</div>",
        "</div>",
        "<div id='op-table-view' hidden>",
        _top_latency_table(report),
        "</div>",
        _operator_detail_panels(report, top, short_labels),
        "</section>",
    ]
    payload = json.dumps(report_payload(report), ensure_ascii=False)
    return (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>Latency bound trend</title><style>"
        + _STYLE
        + FRONTIER_STYLE
        + "</style></head><body>"
        + "".join(body)
        + "<script>"
        + _FILTER_SCRIPT
        + "</script><script type='application/json' id='report-data'>"
        + payload.replace("<", "\\u003c")
        + "</script><script>"
        + FRONTIER_SCRIPT
        + "</script></body></html>\n"
    )


@dataclass
class _OperatorView:
    batch_size: int
    latency_s: float
    bound: str
    network_share: Optional[float]
    calls: int = 0


def _network_share(operator_s: float, network_s: Optional[float]) -> Optional[float]:
    """Operator analytic time as a percent of the scheduled network latency."""
    if network_s is None or network_s <= 0:
        return None
    return operator_s / network_s * 100.0


def _oom_note(report: LatencyReport) -> str:
    entries = []
    for point in report.points:
        if not point.oom:
            continue
        memory = "可用显存 —" if point.memory_available_gb is None else f"可用显存 {point.memory_available_gb:.2f} GB"
        aria = f"batch {point.batch_size} 显存不足 · {memory}"
        entries.append(
            f"<span aria-label='{html.escape(aria, quote=True)}'><b>batch {point.batch_size}</b>{html.escape(memory)}</span>"
        )
    if not entries:
        return ""
    return (
        "<div class='oom-summary'><strong>显存不足</strong>"
        + "".join(entries)
        + "<small>图中红色背景区与圆点表示显存不足。</small></div>"
    )


def _network_batch_panel(report: LatencyReport) -> str:
    rows = [
        "<aside class='network-batch-panel'><div class='filter-head'><strong>Batch 读数</strong></div>",
        "<div class='batch-cols'><span>Batch</span><span>时延 (ms)</span><span>可用 (GB)</span></div>",
        "<div class='batch-list'>",
    ]
    for point in report.points:
        latency = "—" if point.latency_s is None else f"{point.latency_s * 1e3:.3f}"
        memory = "—" if point.memory_available_gb is None else f"{point.memory_available_gb:.2f}"
        status = "OOM" if point.oom else BOUND_LABELS.get(point.bound, point.bound)
        color = "#b42318" if point.oom else BOUND_COLORS.get(point.bound, BOUND_COLORS[UNKNOWN_BOUND])
        rows.append(
            f"<button type='button' class='network-batch-row{' oom-row' if point.oom else ''}' "
            f"data-batch='{point.batch_size}' title='{html.escape(status, quote=True)}'>"
            f"<span><i style='background:{color}'></i>{point.batch_size}</span>"
            f"<span>{latency}</span><span>{memory}</span></button>"
        )
    oom_count = sum(bool(point.oom) for point in report.points)
    summary = f"{len(report.points)} 个 Batch" + (f" · {oom_count} 个显存不足" if oom_count else "")
    rows.append(f"</div><div class='batch-summary'>{summary}</div></aside>")
    return "".join(rows)


def _operator_series(points: Sequence[SweepPoint], name: str) -> list[_OperatorView]:
    series = []
    for point in points:
        match = next((sample for sample in point.operators if sample.name == name), None)
        if match is None:
            continue
        series.append(
            _OperatorView(
                point.batch_size,
                match.latency_s,
                match.bound,
                _network_share(match.total_s, point.latency_s),
                match.calls,
            )
        )
    return series


def _download_name(report: LatencyReport) -> str:
    stem = report.model_id.replace("\\", "/").rstrip("/").split("/")[-1] or "latency-trend"
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in stem).strip("-")
    phase = report.phase if report.phase in {"decode", "prefill"} else "report"
    return f"{cleaned or 'latency-trend'}-{phase}.html"


def _display_model_name(model_id: str) -> str:
    stem = model_id.replace("\\", "/").rstrip("/").split("/")[-1] or "Model"
    parts = []
    for part in stem.replace("-", "_").split("_"):
        if not part:
            continue
        parts.append(part.upper() if part[:-1].isdigit() and part[-1:].lower() == "b" else part.capitalize())
    return " ".join(parts)


def _meta_badges(report: LatencyReport) -> str:
    items = (
        report.device,
        f"Q {report.query_length} · Context {report.context_length}",
        f"TP {report.tp_size}",
        report.quantize_linear,
        report.performance_model,
    )
    return "<div class='meta-badges'>" + "".join(f"<span>{html.escape(str(item))}</span>" for item in items) + "</div>"


def _restore_share(data: Mapping[str, Any], key: str, scale: float) -> BoundShare:
    """Preserve overlapping component times. Only legacy reports need an estimated scale."""
    seconds = data.get(f"{key}_s")
    if seconds is not None:
        return BoundShare(**seconds)
    percent = data.get(f"{key}_percent", {})
    weight = scale if scale > 0 else 1.0

    def _part(key: str) -> float:
        return float(percent.get(key, 0.0) or 0.0) / 100.0 * weight

    return BoundShare(
        memory_s=_part(MEMORY_BOUND),
        communication_s=_part(COMMUNICATION_BOUND),
        mma_s=_part(COMPUTE_BOUND_MMA),
        gp_s=_part(COMPUTE_BOUND_GP),
    )


def report_from_payload(payload: Mapping[str, Any]) -> LatencyReport:
    """Rebuild a report from the JSON written next to the HTML file."""
    points = []
    for raw_point in payload["points"]:
        operators = []
        for raw_operator in raw_point.get("operators", []):
            latency_s = float(raw_operator["latency_ms"]) / 1e3
            calls = int(raw_operator.get("calls", 0))
            name = raw_operator["name"]
            operators.append(
                OperatorSample(
                    name=name,
                    op_name=raw_operator.get("op_name", name.split(" ", 1)[0]),
                    input_shapes=raw_operator.get("input_shapes", ""),
                    latency_s=latency_s,
                    calls=calls,
                    share=_restore_share(raw_operator, "components", latency_s * calls),
                )
            )
        raw_latency = raw_point.get("latency_ms")
        latency_s = None if raw_latency is None else float(raw_latency) / 1e3
        scale = latency_s if latency_s is not None else 0.0
        raw_available = raw_point.get("memory_available_gb")
        points.append(
            SweepPoint(
                batch_size=int(raw_point["batch_size"]),
                latency_s=latency_s,
                classified=_restore_share(raw_point, "classified", scale),
                components=_restore_share(raw_point, "components", scale),
                operators=tuple(operators),
                memory_available_gb=None if raw_available is None else float(raw_available),
                oom=bool(raw_point.get("oom", False)),
            )
        )
    return LatencyReport(
        model_id=payload["model_id"],
        device=payload["device"],
        phase=payload["phase"],
        query_length=int(payload["query_length"]),
        context_length=int(payload["context_length"]),
        tp_size=int(payload["tp_size"]),
        num_devices=payload.get("num_devices"),
        average_tokens_per_step=payload.get("average_tokens_per_step"),
        quantize_linear=payload["quantize_linear"],
        performance_model=payload["performance_model"],
        points=points,
        top_k=int(payload.get("top_k", len(payload.get("top_operators") or []) or 10)),
        command=str(payload.get("command") or ""),
    )


def _command_block(command: str) -> str:
    """Show the exact text-generate command at the top of the report."""
    text = command.strip()
    if not text:
        return ""
    return (
        "<div class='command'><details><summary>生成命令</summary>"
        "<pre id='command-text'>" + html.escape(text) + "</pre></details>"
        "<button type='button' id='copy-command'>复制命令</button></div>"
    )


def _operator_tags(report: LatencyReport, names: Sequence[str]) -> str:
    labels = _operator_labels(names)
    buttons = [
        "<div class='filter-head'><strong>算子筛选</strong>"
        "<button type='button' class='filter-reset tag on' data-op='*'>全部恢复</button></div>",
        "<p class='filter-help'><b>#</b> 按累计耗时排名，<b>shape N</b> 区分同名算子的输入形状。点选后纵轴自动缩放。</p>",
    ]
    for index, name in enumerate(names):
        color = SERIES_COLORS[index % len(SERIES_COLORS)]
        series = _operator_series(report.points, name)
        bound = series[0].bound if series else UNKNOWN_BOUND
        shape = name.split(" ", 1)[1] if " " in name else "无 shape 信息"
        buttons.append(
            "<div class='filter-row-wrap'>"
            f"<button type='button' class='tag filter-row' data-op='{html.escape(name, quote=True)}' "
            f"title='{html.escape(name, quote=True)}'>"
            f"<i style='background:{color}'></i><span><b>{html.escape(labels[name])}</b>"
            f"<small>覆盖 {len(series)} 个 Batch · {html.escape(BOUND_LABELS.get(bound, bound).split()[0])}</small>"
            f"<em>{html.escape(shape)}</em>"
            "</span></button>"
            "<button type='button' class='full-name-toggle' aria-expanded='false'>完整名称</button>"
            f"<div class='full-name-detail' hidden><code>{html.escape(name)}</code></div>"
            "</div>"
        )
    return "<aside class='operator-filter' id='op-tags'>" + "".join(buttons) + "</aside>"


def _operator_detail_panels(report: LatencyReport, names: Sequence[str], labels: Mapping[str, str]) -> str:
    panels = [
        "<section class='operator-details' id='op-details'>",
        "<div class='detail-heading'><h3>算子详情</h3><span>选择算子可查看输入 shape、累计耗时和占整网比例</span></div>",
        "<p class='detail-empty'>请选择一个算子；“全部恢复”用于回到完整对比。</p>",
    ]
    for name in names:
        op_name, _, shape = name.partition(" ")
        rows = []
        total_calls = 0
        for point in report.points:
            sample = next((item for item in point.operators if item.name == name), None)
            if sample is None:
                continue
            total_calls += sample.calls
            total_ms = sample.total_s * 1e3
            network_ms = None if point.latency_s is None else point.latency_s * 1e3
            share = _network_share(sample.total_s, point.latency_s)
            rows.append(
                "<tr>"
                f"<td>{point.batch_size}</td><td>{sample.latency_s * 1e3:.4f}</td>"
                f"<td>{sample.calls}</td><td>{total_ms:.4f}</td>"
                f"<td>{'—' if network_ms is None else f'{network_ms:.4f}'}</td>"
                f"<td>{'—' if share is None else f'{share:.1f}%'}</td>"
                f"<td>{html.escape(BOUND_LABELS.get(sample.bound, sample.bound))}</td>"
                "</tr>"
            )
        panels.append(
            f"<article class='op-detail-panel' data-op='{html.escape(name, quote=True)}' hidden>"
            f"<div class='detail-title'><strong>{html.escape(labels[name])}</strong>"
            f"<span>覆盖 {len(rows)} 个 batch · 该组共调用 {total_calls} 次</span></div>"
            f"<dl><dt>算子名</dt><dd><code>{html.escape(op_name)}</code></dd>"
            f"<dt>输入 shape</dt><dd><code>{html.escape(shape or '无 shape 信息')}</code></dd></dl>"
            "<table class='detail-table'><thead><tr><th>batch</th><th>analytic avg ms</th>"
            "<th>调用次数</th><th>analytic total ms</th><th>整网时间 ms</th>"
            "<th>占整网</th><th>bound</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></article>"
        )
    panels.append("</section>")
    return "".join(panels)


def _operator_base(name: str) -> str:
    """Leaf name without the overload suffix. ``default`` is not an operator."""
    parts = name.split(" ", 1)[0].split(".")
    if parts and parts[-1] in {"default", "Tensor"} and len(parts) > 1:
        parts.pop()
    return parts[-1] if parts else name


def _operator_labels(names: Sequence[str]) -> dict[str, str]:
    """Ranked, unique labels; full shape stays in details/readout."""
    bases = [_operator_base(name) for name in names]
    counts: dict[str, int] = {}
    labels: dict[str, str] = {}
    for rank, (name, base) in enumerate(zip(names, bases), start=1):
        counts[base] = counts.get(base, 0) + 1
        suffix = f" · shape {counts[base]}" if bases.count(base) > 1 else ""
        labels[name] = f"#{rank:02d} {base}{suffix}"
    return labels


def _point_mark(x: float, y: float, radius: float, fill: str, tip: str, stroke: str = "") -> str:
    """Clickable chart point. The value is stored for the readout, not only a hover title."""
    stroke_attr = f" stroke='{stroke}' stroke-width='1.5'" if stroke else ""
    return (
        f"<g class='point' tabindex='0' data-tip='{html.escape(tip, quote=True)}'>"
        f"<circle class='hit' cx='{x:.1f}' cy='{y:.1f}' r='12'/>"
        f"<circle class='dot' cx='{x:.1f}' cy='{y:.1f}' r='{radius}' fill='{fill}'{stroke_attr}>"
        f"<title>{html.escape(tip)}</title></circle></g>"
    )


def _legend() -> str:
    items = "".join(
        f"<span><i style='background:{BOUND_COLORS[key]}'></i>{html.escape(BOUND_LABELS[key])}</span>"
        for key in BOUND_ORDER
        if key != UNKNOWN_BOUND
    )
    return f"<div class='legend'>{items}</div>"


def _batch_axes(
    batches: Sequence[int], width: int, height: int, right: int, y_max: float, title: str
) -> tuple[list[float], int, int, list[str]]:
    """Share the same grid geometry for both batch charts and the rescaled operator view."""
    left, top, bottom = 68, 26, height - 51
    plot_width = width - left - right
    plot_height = bottom - top
    positions = [left + plot_width * (i / (len(batches) - 1) if len(batches) > 1 else 0.5) for i in range(len(batches))]
    parts = [
        f"<text x='{left}' y='15' class='axis'>{title} (ms)</text>",
        f"<text x='{left + plot_width / 2}' y='{height - 6}' text-anchor='middle' class='axis'>Batch size</text>",
    ]
    for step in range(6):
        y = bottom - plot_height * step / 5
        parts.append(
            f"<line x1='{left}' y1='{y:.1f}' x2='{width - right}' y2='{y:.1f}' stroke='#e2e8ee'/>"
            f"<text x='{left - 8}' y='{y + 4:.1f}' text-anchor='end' class='tick y-tick' "
            f"data-step='{step}'>{y_max * step / 5:.4g}</text>"
        )
    # Thin tick labels only. Every measurement stays in the chart and readout.
    gap = max(40, 8 * max(len(str(batch)) for batch in batches) + 10)
    last = -gap
    for batch, x in zip(batches, positions):
        if x != positions[-1] and (x - last < gap or positions[-1] - x < gap):
            continue
        parts.append(
            f"<line x1='{x:.1f}' y1='{top}' x2='{x:.1f}' y2='{bottom}' stroke='#e2e8ee'/>"
            f"<text x='{x:.1f}' y='{bottom + 20}' text-anchor='middle' class='tick'>{batch}</text>"
        )
        last = x
    return positions, top, plot_height, parts


def _latency_chart(
    title: str,
    batches: Sequence[int],
    values_ms: Sequence[Optional[float]],
    bounds: Sequence[str],
    *,
    width: int,
    height: int,
    shares: Optional[Sequence[Optional[float]]] = None,
    oom: Optional[Sequence[bool]] = None,
    available_gb: Optional[Sequence[Optional[float]]] = None,
    metric: str = "",
) -> str:
    if not batches:
        return "<p class='note'>没有数据。</p>"
    finite = [value for value in values_ms if value is not None]
    y_max = max(finite, default=0.0)
    y_max = y_max * 1.12 if y_max > 0 else 1.0
    pad_r = 40
    positions, pad_t, plot_h, grid = _batch_axes(batches, width, height, pad_r, y_max, "整网时延")
    oom_layer: list[str] = []
    oom_indexes = [index for index, is_oom in enumerate(oom or ()) if is_oom and index < len(batches)]
    if oom_indexes:
        first_oom = oom_indexes[0]
        boundary_x = positions[first_oom]
        # Keep a visible red strip when only the very last batch is out of memory.
        end_x = max(width - pad_r, boundary_x + 10)
        oom_layer.extend(
            [
                f"<rect class='oom-region' x='{boundary_x:.1f}' y='{pad_t}' width='{end_x - boundary_x:.1f}' "
                f"height='{plot_h}' fill='#b42318' fill-opacity='0.075'/>",
                f"<line class='oom-boundary' x1='{boundary_x:.1f}' y1='{pad_t}' x2='{boundary_x:.1f}' y2='{pad_t + plot_h}' "
                "stroke='#b42318' stroke-width='1.5' stroke-dasharray='5 4'/>",
                f"<g transform='translate({boundary_x:.1f} {pad_t + 3})'>"
                "<rect x='-23' width='46' height='21' rx='5' fill='#b42318'/>"
                "<text y='15' text-anchor='middle' class='oom first-oom-label'>OOM</text></g>",
            ]
        )
    coords = []
    dots = []
    for index, (batch, value, bound) in enumerate(zip(batches, values_ms, bounds)):
        is_oom = bool(oom and index < len(oom) and oom[index])
        if value is None:
            continue
        x = positions[index]
        y = pad_t + plot_h * (1 - value / y_max)
        coords.append(f"{x:.1f},{y:.1f}")
        share = None if shares is None or index >= len(shares) else shares[index]
        share_text = "" if share is None else f" · 占整网 {share:.1f}%"
        available = None if available_gb is None or index >= len(available_gb) else available_gb[index]
        oom_text = " · OOM" if is_oom else ""
        if available is not None:
            oom_text += f" · 可用显存 {available:.2f} GB"
        label = (
            f"{title} · batch {batch} · {metric + ' ' if metric else ''}{value:.3f} ms · "
            f"{BOUND_LABELS.get(bound, bound)}{share_text}{oom_text}"
        )
        dots.append(
            _point_mark(
                x,
                y,
                5,
                "#b42318" if is_oom else BOUND_COLORS.get(bound, BOUND_COLORS[UNKNOWN_BOUND]),
                label,
                stroke="white",
            )
        )
        dots[-1] = dots[-1].replace(
            "class='point'",
            f"class='point network-point{' oom-point' if is_oom else ''}' data-batch='{batch}'",
            1,
        )
        if not is_oom and len(batches) <= 9:
            # Leave the y-axis tick labels clear on the leftmost data point.
            badge_x = max(positions[0] + 32, x) if len(batches) > 1 else x
            dots.append(
                f"<g class='latency-badge' transform='translate({badge_x:.1f} {y - 31:.1f})'>"
                "<rect x='-31' width='62' height='21' rx='5' fill='#087e83'/>"
                f"<text y='15' text-anchor='middle'>{value:.4g}</text></g>"
            )
    return (
        f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='{html.escape(title)} latency'>"
        + "".join(grid)
        + "".join(oom_layer)
        + (f"<polyline fill='none' stroke='#087e83' stroke-width='2.3' points='{' '.join(coords)}'/>" if coords else "")
        + "".join(dots)
        + "</svg>"
    )


def _series_values(
    report: LatencyReport,
    name: str,
) -> tuple[list[Optional[float]], list[str], list[Optional[float]]]:
    values: list[Optional[float]] = []
    bounds: list[str] = []
    shares: list[Optional[float]] = []
    for point in report.points:
        match = next((sample for sample in point.operators if sample.name == name), None)
        if match is None:
            values.append(None)
            bounds.append(UNKNOWN_BOUND)
            shares.append(None)
        else:
            values.append(match.latency_s * 1e3)
            bounds.append(match.bound)
            shares.append(_network_share(match.total_s, point.latency_s))
    return values, bounds, shares


def _top_trend_chart(report: LatencyReport) -> str:
    """One shared-axis chart of the top operators' latency versus batch size."""
    names = report.top_operators()
    batches = [point.batch_size for point in report.points]
    if not names or not batches:
        return "<p class='note'>没有算子数据。</p>"
    width, height = 960, 400
    pad_r = 205
    prepared = [(name, *_series_values(report, name)) for name in names]
    labels = _operator_labels(names)
    finite = [value for _name, values, _bounds, _shares in prepared for value in values if value is not None]
    y_max = max(finite) * 1.12 if finite else 1.0
    if y_max <= 0:
        y_max = 1.0

    positions, pad_t, plot_h, parts = _batch_axes(batches, width, height, pad_r, y_max, "单次平均时延")
    # Pack labels by last sample height into an independent lane outside the grid.
    # Extra series remain selectable from the sidebar.
    endpoints: dict[str, tuple[int, float]] = {}
    for name, values, _, _ in prepared:
        for index in reversed(range(len(values))):
            value = values[index]
            if value is not None:
                endpoints[name] = (index, value)
                break
    visible = sorted(list(endpoints)[: plot_h // 25], key=lambda key: -endpoints[key][1])
    label_y = {}
    last = pad_t - 13
    for rank, name in enumerate(visible):
        target = pad_t + plot_h * (1 - endpoints[name][1] / y_max)
        limit = pad_t + plot_h - 11 - (len(visible) - rank - 1) * 25
        last = min(limit, max(last + 25, target))
        label_y[name] = last
    for series_index, (name, values, bounds, shares) in enumerate(prepared):
        color = SERIES_COLORS[series_index % len(SERIES_COLORS)]
        all_coords: list[str] = []
        dots: list[str] = []
        previous = None
        for index, value in enumerate(values):
            if value is None:
                previous = None
                continue
            x = positions[index]
            y = pad_t + plot_h * (1 - value / y_max)
            all_coords.append(f"{x:.1f},{y:.1f}")
            bound = bounds[index]
            change = ""
            if previous is not None and previous != bound:
                change = f" · {BOUND_LABELS.get(previous, previous)} → {BOUND_LABELS.get(bound, bound)}"
            previous = bound
            share = shares[index]
            share_text = "" if share is None else f" · 占整网 {share:.1f}%"
            label = (
                f"{name} · batch {batches[index]} · analytic avg {value:.3f} ms · "
                f"{BOUND_LABELS.get(bound, bound)}{change}{share_text}"
            )
            radius = 6 if change else 4.6
            dots.append(
                _point_mark(
                    x,
                    y,
                    radius,
                    color,
                    label,
                    stroke="white",
                )
            )
            dots[-1] = dots[-1].replace(
                "class='point'",
                f"class='point' data-x='{x:.1f}' data-value='{value:.12g}' data-base-y='{y:.1f}'",
                1,
            )
        if len(all_coords) > 1:
            dots.insert(
                0, f"<polyline fill='none' stroke='{color}' stroke-width='2.3' points='{' '.join(all_coords)}'/>"
            )
        if name in endpoints:
            index, value = endpoints[name]
            y = pad_t + plot_h * (1 - value / y_max)
            anchor = label_y.get(name, y)
            x = width - pad_r + 28
            short = labels[name].split(" · shape ")[0]
            short = short if len(short) <= 32 else short[:31] + "…"
            hidden = "" if name in label_y else " hidden"
            if index == len(batches) - 1 and len(batches) > 1:
                dots.append(
                    f"<line class='series-leader' x1='{positions[index] + 6:.1f}' y1='{y:.1f}' "
                    f"x2='{x}' y2='{anchor:.1f}' stroke='{color}' stroke-opacity='.65'{hidden}/>"
                )
            dots.append(
                f"<g class='series-label' data-value='{value:.12g}' data-base-y='{anchor:.1f}' "
                f"data-overflow='{int(name not in label_y)}'{hidden}>"
                f"<title>{html.escape(name)}</title>"
                f"<rect x='{x}' y='{anchor - 10.5:.1f}' width='174' height='21' rx='5' fill='{color}'/>"
                f"<text x='{x + 8}' y='{anchor + 4:.1f}'>{html.escape(short)}</text></g>"
            )
        parts.append(
            f"<g class='op-series' data-op='{html.escape(name, quote=True)}' "
            f"data-label='{html.escape(labels[name], quote=True)}'>" + "".join(dots) + "</g>"
        )
    return (
        "<div id='op-compare'><svg viewBox='0 0 "
        + f"{width} {height}' role='img' data-plot-top='{pad_t}' data-plot-height='{plot_h}' "
        + f"data-y-max='{y_max:.12g}' aria-label='top operator latency trends'>"
        + "".join(parts)
        + "</svg></div>"
    )


def _top_latency_table(report: LatencyReport) -> str:
    names = report.top_operators()
    labels = _operator_labels(names)
    batches = [point.batch_size for point in report.points]
    header = "<th>算子</th>" + "".join(f"<th>{batch}</th>" for batch in batches) + "<th>bound 变化</th>"
    rows = []
    for name in names:
        values, bounds, shares = _series_values(report, name)
        cells = []
        for value, share in zip(values, shares):
            if value is None:
                cells.append("<td>—</td>")
                continue
            share_text = "—" if share is None else f"{share:.1f}%"
            cells.append(f"<td>{value:.3f}<div class='share'>{share_text}</div></td>")
        changes = bound_transitions(
            [item for item in zip(batches, bounds, values) if item[2] is not None],
            lambda item: item[1],
            lambda item: item[0],
        )
        change_text = "；".join(
            f"batch {change.batch_size}: {BOUND_LABELS.get(change.previous, change.previous)} → "
            f"{BOUND_LABELS.get(change.current, change.current)}"
            for change in changes
        )
        rows.append(
            "<tr class='op-row' data-op='"
            + html.escape(name, quote=True)
            + "'><td class='op'>"
            + "<strong>"
            + html.escape(labels[name])
            + "</strong>"
            + "<details><summary>完整名称</summary><code>"
            + html.escape(name)
            + "</code></details>"
            + "</td>"
            + "".join(cells)
            + "<td>"
            + html.escape(change_text)
            + "</td></tr>"
        )
    return (
        "<table class='ops'><caption>上面是同一 shape 的 analytic avg（毫秒），"
        "下面是这一组 analytic total 占整网调度时间的比例。</caption><thead><tr>"
        + header
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _network_table(report: LatencyReport) -> str:
    rows = []
    transitions = {change.batch_size for change in report.network_transitions()}
    for point in report.points:
        percents = point.bound_breakdown.percent()
        changed = "切换" if not point.oom and point.batch_size in transitions else ""
        latency_cell = "—" if point.latency_s is None else f"{point.latency_s * 1e3:.4f}"
        bound_text = BOUND_LABELS.get(point.bound, point.bound)
        status = "OOM" if point.oom else "正常"
        memory = "—" if point.memory_available_gb is None else f"{point.memory_available_gb:.2f}"
        rows.append(
            "<tr>"
            f"<td>{point.batch_size}</td>"
            f"<td>{latency_cell}</td>"
            f"<td>{html.escape(bound_text)}</td>"
            f"<td>{percents[MEMORY_BOUND]:.1f}%</td>"
            f"<td>{percents[COMMUNICATION_BOUND]:.1f}%</td>"
            f"<td>{percents[COMPUTE_BOUND_MMA]:.1f}%</td>"
            f"<td>{percents[COMPUTE_BOUND_GP]:.1f}%</td>"
            f"<td>{memory}</td><td class='status {'oom-cell' if point.oom else ''}'>{status}</td>"
            f"<td>{changed or '—'}</td>"
            "</tr>"
        )
    return (
        "<section class='operator-details network-details'>"
        "<div class='detail-heading'><h3>整网详情</h3>"
        "<span>访存、通信、Cube 矩阵计算、Vec 向量计算</span></div>"
        "<div class='network-table-wrap'><table class='detail-table network-result-table'>"
        "<thead><tr><th>batch</th><th>整网时间 ms</th><th>主导 bound</th>"
        "<th>访存</th><th>通信</th>"
        "<th>Cube 矩阵计算</th><th>Vec 向量计算</th>"
        "<th>可用显存 GB</th><th>状态</th><th>bound 变化</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div></section>"
    )


_STYLE = """
body{margin:0;background:#f4f5f7;color:#1f2430;
font:14px/1.5 ui-sans-serif,system-ui,"Segoe UI","PingFang SC","Noto Sans SC",sans-serif}
body>*{max-width:1360px;box-sizing:border-box;font-variant-numeric:tabular-nums}
header.page,p,section{margin-left:auto;margin-right:auto}
header.page{background:#fff;border:1px solid #e6e8ee;border-radius:16px;
margin:20px auto 0;padding:20px 22px 16px}
.page-top{display:flex;justify-content:space-between;align-items:flex-start;gap:16px}
.page-top>div{min-width:0}
h1{font-size:22px;font-weight:650;letter-spacing:-.02em;margin:0 0 4px}
.toolbar{margin:0}
button{border:1px solid #e6e8ee;background:#fff;color:#1f2430;border-radius:8px;
padding:6px 10px;font:13px/1.3 ui-sans-serif,system-ui,sans-serif;cursor:pointer;white-space:nowrap}
button:hover{border-color:#c5cad3}
h2{font-size:17px;font-weight:650;margin:0;letter-spacing:-.2px}
h3{font-size:13px;font-weight:650;margin:12px 0 4px;color:#4b5160}
.meta,.note{color:#6b7280;margin:0}.note{margin:4px 0 0;padding-left:18px}.note li{margin:2px 0}
.header-kicker{margin:1px 0 0;color:#6b7280;font-size:12px}
.meta-badges{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}.meta-badges span{display:inline-flex;align-items:center;
padding:3px 8px;border:1px solid #e3e6ec;background:#f7f8fa;border-radius:999px;color:#4b5563;font-size:11px}
.command{position:relative;margin-top:14px;padding-top:10px;border-top:1px solid #eef0f4}
.command summary{cursor:pointer;line-height:31px;font-weight:600;font-size:13px;width:fit-content}
.command #copy-command{position:absolute;right:0;top:10px}
#command-text{margin:8px 0 0;padding:12px 14px;background:#f7f8fa;color:#1f2430;border:1px solid #e6e8ee;
border-radius:10px;overflow:auto;white-space:pre;font:12px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
section{background:white;border:1px solid #e1e5eb;border-radius:14px;margin:14px auto;padding:16px 18px}
.section-tools{grid-column:1/-1;display:flex;align-items:center;justify-content:space-between;gap:12px;
padding:10px 12px;background:#f3f8fa;border-radius:8px}.section-readout{margin:0;color:#23495c;font-size:13px;overflow-wrap:anywhere}
.section-tools .legend{padding:0;flex:0 0 auto}
.point:hover .dot,.point:focus .dot{stroke:#192d45;stroke-width:2.5}
.point{cursor:pointer}
.point .hit{fill:transparent}
.point.on .dot{stroke:#111827;stroke-width:2.5}
.share{color:#6b7280;font:11px/1.3 ui-sans-serif,system-ui,sans-serif}
caption{caption-side:bottom;text-align:left;color:#6b7280;
font:12px/1.4 ui-sans-serif,system-ui,sans-serif;padding-top:.3rem}
.legend{display:flex;flex-wrap:wrap;gap:8px 14px;padding:4px 2px 0}
.view-switch{display:flex;align-items:center;justify-content:flex-end;gap:8px;margin:8px 0 10px}.view-mode{display:flex}
.view-switch .view-button{border-radius:0;margin-left:-1px}.view-switch .view-button:first-child{border-radius:8px 0 0 8px}
.view-switch .view-button:last-child{border-radius:0 8px 8px 0}.view-button.on{background:#111827;color:#fff}
.op-analysis,.network-analysis{display:grid;grid-template-columns:minmax(0,1fr) 258px;gap:12px 16px;align-items:start}
.network-analysis{margin-bottom:12px}
.chart-head{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.chart-intro{margin:10px 0;color:#59667a;font-size:13px}
.chart-intro strong{color:#374151}.chart-intro i{padding:0 6px;color:#b0b5bf;font-style:normal}
#op-compare,.batch-plot{min-width:0;overflow-x:auto;background:#fff}
#op-compare svg,.batch-plot svg{min-width:710px}
.operator-filter,.network-batch-panel{border:1px solid #e3e9ef;border-radius:11px;background:#f7f9fb;padding:12px}
.operator-filter{max-height:clamp(300px,28vw,396px);overflow:auto}
.filter-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:2px}
#toggle-all-names{padding:4px 7px;border:1px solid #d4d9e2;border-radius:6px;background:#fff;color:#4b5563;font-size:11px}
#toggle-all-names:hover{border-color:#9ca3af;color:#111827}
.filter-reset{font-size:11px!important;padding:4px 7px!important;width:auto!important}.filter-help{margin:0 0 8px;color:#6b7280;font-size:11px}
.filter-row-wrap{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;border-radius:8px}
.filter-row-wrap:hover{background:#eef1f5}.filter-row-wrap .tag.filter-row:hover{background:transparent}
.full-name-toggle{grid-area:1/2;align-self:end;z-index:1;margin:0 5px 10px 0;padding:3px 6px;border:1px solid #d4d9e2;border-radius:6px;background:#fff;color:#4b5563;font-size:10px;white-space:nowrap}
.full-name-toggle:hover{border-color:#9ca3af;color:#111827}.full-name-detail{grid-column:1/-1;margin:0 6px 7px;padding:7px 8px;border-radius:7px;background:#fff;border:1px solid #e1e5eb}
.full-name-detail code{display:block;overflow-wrap:anywhere;color:#374151;font:10px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.tag.filter-row{display:grid;grid-area:1/1/2/-1;grid-template-columns:10px minmax(0,1fr);width:100%;align-items:center;gap:2px 7px;text-align:left;border:0;border-radius:8px;background:transparent;
padding:7px 6px;color:#374151}.tag.filter-row:hover{background:#eef1f5}.tag.filter-row.on{background:#e5e7eb;color:#111827}
.tag.filter-row i{width:10px;height:10px;flex:0 0 10px;border-radius:50%}.tag.filter-row span{display:contents}
.tag.filter-row b{grid-column:2;white-space:normal;overflow-wrap:anywhere;text-wrap:balance;font-size:12px;letter-spacing:-.25px}.tag.filter-row small{grid-column:2;margin-right:54px;color:#627287;font-size:10px;white-space:normal}
.tag.filter-row em{grid-column:2;margin-right:54px;max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
color:#4b5563;font:10px/1.35 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.series-label{cursor:pointer}.series-label text,.latency-badge text,.first-oom-label{font:650 12px system-ui,sans-serif;fill:white}
.series-label:hover rect{stroke:#172337;stroke-width:1.5}
.latency-badge,.series-leader{pointer-events:none}
.operator-details{max-width:none!important;margin:14px 0 0!important;padding:0!important;border:1px solid #dfe3ea!important;
border-radius:12px!important;overflow:hidden;background:#fff!important}
.detail-heading{display:flex;align-items:baseline;gap:10px;padding:10px 14px;background:#f6f7f9;border-bottom:1px solid #e5e7eb}
.detail-heading h3{margin:0;color:#111827;font-size:14px}.detail-heading span{color:#6b7280;font-size:11px}
.detail-empty{margin:0!important;padding:18px 14px;color:#6b7280}.op-detail-panel{padding:14px}
.detail-title{display:flex;align-items:baseline;gap:10px;margin-bottom:10px}.detail-title strong{font-size:16px}
.detail-title span{color:#6b7280;font-size:12px}.op-detail-panel dl{display:grid;grid-template-columns:70px minmax(0,1fr);gap:6px 10px;margin:0 0 12px}
.op-detail-panel dt{color:#6b7280;font-size:12px}.op-detail-panel dd{margin:0;min-width:0}.op-detail-panel dd code{display:block;
padding:6px 8px;background:#f5f6f8;border-radius:6px;overflow-wrap:anywhere;font:11px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.detail-table th,.detail-table td{text-align:right!important;white-space:nowrap}.detail-table th:first-child,.detail-table td:first-child{text-align:left!important}
.network-table-wrap{padding:0 14px 12px;overflow-x:auto}.network-result-table{margin-top:10px}
.network-result-table th{white-space:normal;line-height:1.25}
.network-result-table .status{font-weight:650}.network-result-table .oom-cell{color:#b42318}
.grid.solo{grid-template-columns:1fr}
[hidden]{display:none !important}
table.ops td.op,table.ops th:first-child{text-align:left}
.legend span{display:inline-flex;align-items:center;gap:6px;color:#4b5160;font-size:12px}
.legend i{width:8px;height:8px;border-radius:99px;display:inline-block}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}
.card{background:#fafbfc;border:1px solid #e6e8ee;border-radius:12px;padding:8px 10px 2px}
.card h3{font-size:15px;color:#1f2430}.coverage{margin:4px 0;color:#6b7280;font-size:12px}
details{margin:3px 0;color:#6b7280;font-size:12px}summary{cursor:pointer;white-space:nowrap}
details code{display:block;margin-top:5px;padding:7px 8px;background:#f1f3f6;border-radius:7px;
overflow-wrap:anywhere;color:#374151;font:11px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
svg{width:100%;height:auto;display:block}
.tick,.axis{font:12px system-ui,sans-serif;fill:#58677b}
.oom-summary{max-height:96px;overflow:auto;display:flex;align-items:center;flex-wrap:wrap;gap:7px;margin:8px 0 12px;padding:8px 10px;
border:1px solid #f0c7c3;background:#fff8f7;border-radius:9px;color:#8f2d24;font-size:11px}
.oom-summary>strong{font-size:12px}.oom-summary span{display:inline-flex;gap:5px;padding:3px 7px;background:#fff;border:1px solid #f1d6d3;border-radius:999px}
.oom-summary small{color:#9a5b55}
.batch-list{max-height:308px;overflow:auto}
.network-batch-row,.batch-cols{display:grid;width:100%;grid-template-columns:1fr 1.15fr 1.2fr;gap:4px;
text-align:right;padding:8px 4px;box-sizing:border-box}
.network-batch-row{border:0;background:transparent;font-size:13px;font-variant-numeric:tabular-nums}
.batch-cols{font-size:12px;color:#627287;margin-top:4px}
.network-batch-row span:first-child,.batch-cols span:first-child{text-align:left}
.network-batch-row i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.network-batch-row:hover,.network-batch-row.on,.tag.filter-row.on{background:#e5edf3;color:#172337}
.network-batch-row.oom-row span:last-child{color:#b42318}
.batch-summary{margin-top:6px;border-top:1px solid #dfe7ee;padding:10px 4px 0;color:#59667a;font-size:12px}
table{border-collapse:collapse;width:100%;background:#fff;margin:8px 0 4px;font-size:13px}
th,td{text-align:right;padding:8px 10px;border-bottom:1px solid #eef0f4;font-variant-numeric:tabular-nums}
th:nth-child(3),td:nth-child(3),th:last-child,td:last-child{text-align:left}
th{font-size:12px;color:#6b7280;font-weight:650}
tr:hover td{background:#fafbfc}
@media(max-width:1000px){
.op-analysis,.network-analysis{grid-template-columns:minmax(0,1fr)}.operator-filter{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));
gap:2px 10px;max-height:300px}.filter-head,.filter-help{grid-column:1/-1}.tag.filter-row{min-width:0}
.batch-list{max-height:165px}
}
@media(max-width:720px){
body>*{max-width:calc(100% - 16px)}header.page{margin-top:8px;padding:14px}
section{padding:12px;margin-top:8px}.page-top{align-items:center}.meta{font-size:12px}
h1{font-size:18px}.toolbar{flex:0 0 auto}
#command-text{font-size:11px}.operator-filter{grid-template-columns:1fr;max-height:320px}
.chart-head{gap:0}
.view-switch{margin:8px 0}.grid{grid-template-columns:1fr}table{display:block;overflow-x:auto;white-space:nowrap}
.section-tools{align-items:flex-start;flex-direction:column}.section-tools .legend{width:100%;justify-content:flex-start;flex-wrap:nowrap;overflow-x:auto}
}
"""

_FILTER_SCRIPT = """
const tags=document.querySelectorAll('#op-tags .tag');
function selectOp(name){
  const all=name==='*';
  document.querySelectorAll('.op-series,.op-row').forEach(el=>{
    el.toggleAttribute('hidden', !all && el.dataset.op!==name);
  });
  document.querySelectorAll('.op-detail-panel').forEach(el=>{
    el.toggleAttribute('hidden', all || el.dataset.op!==name);
  });
  document.querySelector('.detail-empty')?.toggleAttribute('hidden',!all);
  const compare=document.getElementById('op-compare');
  if(compare) compare.hidden=false;
  const readout=document.getElementById('point-readout');
  if(readout) readout.textContent=all ? '已显示全部算子，点击圆点查看详情。' : name;
  tags.forEach(btn=>btn.classList.toggle('on', btn.dataset.op===name));
  rescaleCompare(name);
}
function rescaleCompare(name){
  const svg=document.querySelector('#op-compare svg');
  if(!svg) return;
  const top=Number(svg.dataset.plotTop), height=Number(svg.dataset.plotHeight);
  const baseMax=Number(svg.dataset.yMax);
  const chosen=name==='*' ? [...svg.querySelectorAll('.op-series')] :
    [...svg.querySelectorAll('.op-series')].filter(el=>el.dataset.op===name);
  const values=chosen.flatMap(series=>[...series.querySelectorAll('.point')]
    .map(point=>Number(point.dataset.value)).filter(Number.isFinite));
  const max=(values.length ? Math.max(...values)*1.12 : baseMax) || 1;
  svg.querySelectorAll('.op-series').forEach(series=>{
    const pointCoords=[];
    series.querySelectorAll('.point').forEach(point=>{
      const value=Number(point.dataset.value);
      const baseY=Number(point.dataset.baseY);
      const nextY=top+height*(1-value/max);
      point.setAttribute('transform',`translate(0 ${nextY-baseY})`);
      pointCoords.push(`${Number(point.dataset.x)},${nextY}`);
    });
    series.querySelectorAll('.series-label').forEach(label=>{
      const overflow=label.dataset.overflow==='1';
      series.querySelector('.series-leader')?.toggleAttribute('hidden',name!=='*' || overflow);
      label.toggleAttribute('hidden',name==='*' && overflow);
      if(name==='*'){label.removeAttribute('transform');return;}
      const value=Number(label.dataset.value);
      const baseY=Number(label.dataset.baseY);
      const nextY=top+height*(1-value/max);
      label.setAttribute('transform',`translate(0 ${nextY-baseY})`);
    });
    series.querySelectorAll('polyline').forEach((line,index)=>{
      line.toggleAttribute('hidden',index>0 || pointCoords.length<2);
      if(index===0) line.setAttribute('points',pointCoords.join(' '));
    });
  });
  svg.querySelectorAll('.y-tick').forEach(tick=>{
    tick.textContent=Number((max*Number(tick.dataset.step)/5).toPrecision(4)).toString();
  });
}
document.querySelectorAll('.series-label').forEach(label=>{
  const text=label.querySelector('text');
  if(text.getComputedTextLength?.()>158){
    text.setAttribute('lengthAdjust','spacingAndGlyphs');
    text.setAttribute('textLength','158');
  }
  label.addEventListener('click',()=>selectOp(label.parentElement.dataset.op));
});
tags.forEach(btn=>btn.addEventListener('click',()=>selectOp(btn.dataset.op)));
document.querySelectorAll('.full-name-toggle').forEach(btn=>btn.addEventListener('click',()=>{
  const detail=btn.parentElement?.querySelector('.full-name-detail');
  if(!detail) return;
  const expanded=detail.hasAttribute('hidden');
  detail.toggleAttribute('hidden',!expanded);
  btn.setAttribute('aria-expanded',String(expanded));
  btn.textContent=expanded?'收起名称':'完整名称';
}));
const toggleAllNames=document.getElementById('toggle-all-names');
if(toggleAllNames) toggleAllNames.addEventListener('click',()=>{
  const expand=toggleAllNames.getAttribute('aria-expanded')!=='true';
  document.querySelectorAll('.full-name-detail').forEach(detail=>detail.toggleAttribute('hidden',!expand));
  document.querySelectorAll('#op-table-view details').forEach(detail=>detail.open=expand);
  document.querySelectorAll('.full-name-toggle').forEach(btn=>{
    btn.setAttribute('aria-expanded',String(expand));
    btn.textContent=expand?'收起名称':'完整名称';
  });
  toggleAllNames.setAttribute('aria-expanded',String(expand));
  toggleAllNames.textContent=expand?'收起全部名称':'展开全部名称';
});
const viewButtons=document.querySelectorAll('.view-button');
viewButtons.forEach(btn=>btn.addEventListener('click',()=>{
  const table=btn.dataset.view==='table';
  document.getElementById('op-chart-view')?.toggleAttribute('hidden',table);
  document.getElementById('op-table-view')?.toggleAttribute('hidden',!table);
  viewButtons.forEach(item=>item.classList.toggle('on',item===btn));
}));
const readout=document.getElementById('point-readout');
const networkReadout=document.getElementById('network-readout');
function showPoint(el){
  document.querySelectorAll('.point.on').forEach(node=>node.classList.remove('on'));
  el.classList.add('on');
  const target=el.classList.contains('network-point') ? networkReadout : readout;
  if(target) target.textContent=el.dataset.tip || '';
  if(el.dataset.batch){
    document.querySelectorAll('.network-batch-row').forEach(row=>
      row.classList.toggle('on',row.dataset.batch===el.dataset.batch));
  }
}
document.querySelectorAll('.point').forEach(el=>{
  el.addEventListener('click',event=>{event.stopPropagation(); showPoint(el);});
  el.addEventListener('keydown',event=>{
    if(event.key==='Enter' || event.key===' '){event.preventDefault(); showPoint(el);}
  });
});
document.querySelectorAll('.network-batch-row').forEach(row=>{
  row.addEventListener('click',()=>{
    const point=document.querySelector(`.network-point[data-batch="${row.dataset.batch}"]`);
    if(point) showPoint(point);
  });
});
const download=document.getElementById('download-report');
if(download) download.addEventListener('click',()=>{
  const name=download.dataset.name || 'latency-trend.html';
  const html='<!doctype html>'+document.documentElement.outerHTML;
  const blob=new Blob([html],{type:'text/html;charset=utf-8'});
  const url=URL.createObjectURL(blob);
  const link=document.createElement('a');
  link.href=url;
  link.download=name;
  link.click();
  URL.revokeObjectURL(url);
});
const copyCommand=document.getElementById('copy-command');
const commandText=document.getElementById('command-text');
if(copyCommand && commandText) copyCommand.addEventListener('click',()=>{
  const text=commandText.textContent || '';
  const done=()=>{ copyCommand.textContent='已复制'; };
  if(navigator.clipboard && navigator.clipboard.writeText){
    navigator.clipboard.writeText(text).then(done).catch(()=>copyWithSelection(text, done));
  } else {
    copyWithSelection(text, done);
  }
});
function copyWithSelection(text, done){
  const area=document.createElement('textarea');
  area.value=text;
  document.body.appendChild(area);
  area.select();
  document.execCommand('copy');
  area.remove();
  done();
}
"""
