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

"""Categorised replay of the accounting event stream.

Replays allocations and frees in occurrence order, classifies each allocation
(phase + op semantics) and snapshots the live set at the moment of the global
peak — this is the "composition at peak" the RFC promises. Phase watermarks
additionally report the high-water mark reached within each accounting phase.
"""

from __future__ import annotations

from dataclasses import dataclass, field

CATEGORY_PARAMETERS = "parameters"
CATEGORY_ACTIVATIONS = "activations"
CATEGORY_BACKWARD = "backward_dynamic"
CATEGORY_PARAM_COMM = "param_comm"
CATEGORY_GRAD_REDUCE = "grad_reduce"
CATEGORY_GRAD_SHARDED = "grad_sharded"
CATEGORY_OPTIMIZER = "optimizer"
CATEGORY_OTHER = "other"


def categorize(event) -> str:
    """Map an allocation event to a reporting category."""
    if event.phase == "build":
        return CATEGORY_PARAMETERS
    if event.op == "resident.parameter_shard":
        return CATEGORY_PARAMETERS
    if event.op == "resident.optimizer_state":
        return CATEGORY_OPTIMIZER
    if event.op == "fsdp2.all_gather":
        return CATEGORY_PARAM_COMM
    if event.op == "fsdp2.reduce_scatter_grad":
        return CATEGORY_GRAD_REDUCE
    if event.op == "fsdp2.sharded_grad":
        return CATEGORY_GRAD_SHARDED
    if event.phase in ("forward", "loss"):
        return CATEGORY_ACTIVATIONS
    if event.phase == "backward":
        return CATEGORY_BACKWARD
    return CATEGORY_OTHER


@dataclass
class CategoryReport:
    """Categorised replay outcome: composition at peak plus phase watermarks."""

    peak_bytes: int = 0
    composition_at_peak: dict[str, int] = field(default_factory=dict)
    phase_watermarks: dict[str, int] = field(default_factory=dict)
    category_totals: dict[str, int] = field(default_factory=dict)
    alloc_count: int = 0
    free_count: int = 0


def filter_events(alloc_events, free_events, *, exclude_phases=frozenset({"build"})):
    """Drop allocations of the excluded phases together with their frees.

    Build-phase allocations represent unsharded parameter material from the
    fake model build; the device view replaces them with the sharded static
    ledger, so they must not flow into the device-side peak replay.
    """
    excluded_ids = {event.event_id for event in alloc_events if event.phase in exclude_phases}
    kept_allocs = [e for e in alloc_events if e.event_id not in excluded_ids]
    kept_frees = [e for e in free_events if e.alloc_event_id not in excluded_ids]
    return kept_allocs, kept_frees


def replay_attributed(alloc_events, free_events) -> CategoryReport:
    """Interleave allocations and frees and save the composition at the peak."""
    timeline: list[tuple[int, str, object]] = []
    for event in alloc_events:
        timeline.append((event.event_id, "a", event))
    for event in free_events:
        timeline.append((event.order, "f", event))
    timeline.sort(key=lambda item: item[0])

    report = CategoryReport()
    live: dict[int, tuple[int, str]] = {}
    # Incremental live-set accounting per category: keeps peak-moment
    # snapshots O(1) instead of rescanning the live set on every new peak
    # (the naive scan is quadratic on streams with many near-peak moments,
    # e.g. the multi-million-event full-scale replay).
    cat_sums: dict[str, int] = {}
    current = 0
    for _, kind, event in timeline:
        if kind == "a":
            category = categorize(event)
            live[event.event_id] = (event.size_bytes, category)
            current += event.size_bytes
            cat_sums[category] = cat_sums.get(category, 0) + event.size_bytes
            report.alloc_count += 1
            report.category_totals[category] = report.category_totals.get(category, 0) + event.size_bytes
            if current > report.peak_bytes:
                report.peak_bytes = current
                report.composition_at_peak = dict(cat_sums)
            phase = event.phase
            if current > report.phase_watermarks.get(phase, 0):
                report.phase_watermarks[phase] = current
        else:
            entry = live.pop(event.alloc_event_id, None)
            if entry is None:
                continue
            size, category = entry
            current -= size
            cat_sums[category] = cat_sums.get(category, 0) - size
            report.free_count += 1
    return report
