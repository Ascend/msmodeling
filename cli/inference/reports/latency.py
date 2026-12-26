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
from dataclasses import asdict, dataclass, field
from operator import attrgetter
from typing import Any, Iterable, Mapping, Optional, Sequence

import torch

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


def _network_share(operator_s: float, network_s: Optional[float]) -> Optional[float]:
    """Operator analytic time as a percent of the scheduled network latency."""
    if network_s is None or network_s <= 0:
        return None
    return operator_s / network_s * 100.0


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
