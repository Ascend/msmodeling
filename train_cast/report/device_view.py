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

"""Replay the training trace with the reference rank's resident allocations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import chain

from ..tracker.events import AllocEvent, FreeEvent
from .attribution import categorize, replay_attributed


def build_resident_requests(per_group_bytes, extra_resident_bytes, capture_end_order):
    """Add residents before the training trace and queue their post-capture cleanup."""
    groups = (
        (op, size, idx)
        for idx, sizes in enumerate(per_group_bytes)
        for op, size in zip(("resident.parameter_shard", "resident.optimizer_state"), sizes, strict=True)
    )
    extras = ((op, size, -1) for op, size in extra_resident_bytes)
    allocs = []
    frees = []
    for op, size, group_index in chain(groups, extras):
        if size <= 0:
            continue
        event_id = -len(allocs) - 1
        allocs.append(AllocEvent(event_id, op, size, "resident", (), "external", resident_group_index=group_index))
        frees.append(FreeEvent(capture_end_order + len(allocs), event_id, size, "resident", "capture_end"))
    return allocs, frees


@dataclass
class IntervalResult:
    """One phase-occurrence interval, per metric (codex batch contract #2).

    The three metrics share the interval IDENTITY (phase/occurrence and the
    boundary orders) while each keeps its own entry watermark, peak and
    closing value. ``end_order`` is None when the interval spans the cutoff
    (entered before it, exits after) -- ``final_bytes`` then reads at the
    cutoff.
    """

    phase: str
    occurrence: int
    start_order: int
    end_order: int | None = None
    entry_bytes: int = 0
    peak_bytes: int = 0
    peak_order: int = 0
    final_bytes: int = 0


@dataclass
class MetricResult:
    """One metric's peak / position / phase occurrence / final state."""

    peak_bytes: int = 0
    peak_order: int = 0
    peak_phase: str = ""
    phase_occurrence: int = 0
    phase_peaks: dict = field(default_factory=dict)  # phase -> max peak
    final_bytes: int = 0
    intervals: list = field(default_factory=list)  # [IntervalResult]


@dataclass
class DeviceViewReport:
    """P1.3 device view: resident + dynamic, three metrics, closed checks."""

    logical_live: MetricResult = field(default_factory=MetricResult)
    allocator_allocated: MetricResult = field(default_factory=MetricResult)
    allocator_reserved: MetricResult = field(default_factory=MetricResult)
    composition_at_logical_peak: dict = field(default_factory=dict)
    live_at_capture_end: dict = field(default_factory=dict)
    resident_bytes: int = 0
    coverage: dict = field(default_factory=dict)
    modeling_assumptions: dict = field(default_factory=dict)
    # codex P3-R2a: the MERGED SECTION this view itself replays -- the
    # resident requests + the cutoff dynamic requests + the cutoff phase
    # boundaries. The capacity simulation consumes THIS section (never the
    # bare dynamic stream -- the review ran the whole device at
    # 35720450317 B against a 35-GiB budget and the dynamic-only replay
    # answered feasible; the merged section must answer with the
    # residents on board).
    section_allocs: list = field(default_factory=list)
    section_frees: list = field(default_factory=list)
    section_boundaries: list = field(default_factory=list)
    post_cutoff: dict = field(default_factory=dict)


def serialize_device_view(report: DeviceViewReport, *, origin: dict | None = None) -> dict:
    """Export the memory report without copying the replay streams."""
    payload = {
        "metrics": {
            "logical_live": asdict(report.logical_live),
            "allocator_allocated": asdict(report.allocator_allocated),
            "allocator_reserved": asdict(report.allocator_reserved),
        },
        "resident_bytes": report.resident_bytes,
        "composition_at_logical_peak": report.composition_at_logical_peak,
        "live_at_capture_end": report.live_at_capture_end,
        "coverage": report.coverage,
        "modeling_assumptions": report.modeling_assumptions,
        "post_cutoff": report.post_cutoff,
    }
    if origin is not None:
        payload["origin"] = origin
    return payload


def _merge_timeline(alloc_events, free_events, phase_boundaries=None):
    """One ordered replay: allocs, frees and phase boundaries together."""
    items = [(a.event_id, "a", a) for a in alloc_events]
    items += [(f.order, "f", f) for f in free_events]
    if phase_boundaries:
        items += [(b.order, "b", b) for b in phase_boundaries]
    # stable sort: at equal keys the insertion order decides (allocs before
    # frees before boundaries of the same order value)
    items.sort(key=lambda item: item[0])
    return items


def _logical_live_tracked(alloc_events, free_events, phase_boundaries=None) -> MetricResult:
    """Logical-live triple: unrounded request bytes summed over the live set.

    Phase semantics (codex F2): enter/exit boundaries join the SAME ordered
    replay as the allocs and frees. Entering a phase samples the CURRENT
    live as that interval's initial watermark -- the interval's peak never
    falls below its entry watermark, so empty phases and phases whose first
    event is a free both inherit the incoming state. Exiting restores the
    enclosing interval (a stack); events outside every boundary belong to
    the "init" interval. Repeated phase names keep per-occurrence peaks and
    the summary reports the max across occurrences.

    codex batch contract #2: every occurrence interval is ALSO delivered as
    an IntervalResult (start/end orders, entry watermark, peak and its
    position, closing value). An interval entered before and exiting after
    the section's end keeps end_order None with the closing value read at
    the end of the section.

    Without boundaries (synthetic callers), each event falls into its own
    declared phase.
    """
    items = _merge_timeline(alloc_events, free_events, phase_boundaries)
    stack: list[tuple[str, int]] = [("init", 0)]
    entry_live: dict[tuple[str, int], int] = {}
    interval_peaks: dict[tuple[str, int], int] = {}
    open_intervals: dict[tuple[str, int], IntervalResult] = {}
    closed_intervals: list[IntervalResult] = []
    live = 0
    result = MetricResult()
    for key, kind, event in items:
        if kind == "b":
            if event.kind == "enter":
                stack.append((event.phase, event.occurrence))
                ident = (event.phase, event.occurrence)
                entry_live[ident] = live
                # the interval's first sample: its entry watermark
                interval_peaks[ident] = max(interval_peaks.get(ident, 0), live)
                open_intervals[ident] = IntervalResult(
                    phase=event.phase,
                    occurrence=event.occurrence,
                    start_order=key,
                    entry_bytes=live,
                    peak_bytes=live,
                    peak_order=key,
                    final_bytes=live,
                )
            else:  # exit: restore the enclosing interval, close this one
                if len(stack) > 1:
                    stack.pop()
                ident = (event.phase, event.occurrence)
                ir = open_intervals.pop(ident, None)
                if ir is not None:
                    ir.end_order = key
                    ir.final_bytes = live
                    closed_intervals.append(ir)
            continue
        if kind == "a":
            live += event.size_bytes
        else:
            live -= event.size_bytes
        if phase_boundaries:
            ident = stack[-1]
        else:
            ident = (getattr(event, "phase", "init"), 0)
        # the interval's peak inherits the entry watermark and never falls
        current = max(live, entry_live.get(ident, 0))
        if current > interval_peaks.get(ident, 0):
            interval_peaks[ident] = current
        # codex F6: a water-level change updates EVERY open interval on the
        # stack, not only the innermost -- a nested child's allocation
        # raises the parent's peak too (the parent's [enter, exit] range
        # includes the child), and each interval keeps its own earliest
        # peak position and closing value.
        for open_ident in stack:
            ir = open_intervals.get(open_ident)
            if ir is None:
                continue
            level = max(live, entry_live.get(open_ident, live))
            if level > ir.peak_bytes:
                ir.peak_bytes = level
                ir.peak_order = key
            ir.final_bytes = live
        if live > result.peak_bytes:
            result.peak_bytes = live
            result.peak_order = key
            result.peak_phase, result.phase_occurrence = ident
    # intervals spanning the section's end stay open: closing value read now
    for ir in open_intervals.values():
        ir.final_bytes = live
        closed_intervals.append(ir)
    result.intervals = sorted(closed_intervals, key=lambda r: r.start_order)
    # Per-NAME summaries merge BOTH sources (codex F7): the plain per-event
    # map carries the IMPLICIT phases (the stack-bottom "init" section --
    # events outside every boundary), while the per-occurrence interval
    # results carry the nested-parent peaks (F6). Taking the max over both
    # keeps the init coverage AND the children-inclusive parent highs.
    for (phase, _occ), value in interval_peaks.items():
        result.phase_peaks[phase] = max(result.phase_peaks.get(phase, 0), value)
    for ir in result.intervals:
        result.phase_peaks[ir.phase] = max(result.phase_peaks.get(ir.phase, 0), ir.peak_bytes)
    result.final_bytes = live
    return result


def _allocator_triples(alloc_events, free_events, phase_boundaries=None):
    """Allocator allocated + reserved triples from ONE stepped SCA replay.

    codex F3: every request and boundary steps the simulator; the peaks
    carry their position and phase, and every interval's peak inherits the
    phase-entry watermark exactly like the logical metric. All three
    metrics share one input and one cutoff by construction.
    """
    from ..allocator import NpuCachingAllocatorSim

    sim = NpuCachingAllocatorSim()
    items = _merge_timeline(alloc_events, free_events, phase_boundaries)
    stack: list[tuple[str, int]] = [("init", 0)]
    entry: dict[tuple[str, int], tuple[int, int]] = {}
    interval_alloc: dict[tuple[str, int], int] = {}
    interval_res: dict[tuple[str, int], int] = {}
    # codex batch contract #2: per-occurrence interval results, one per
    # metric, sharing the interval identity with the logical metric
    open_alloc: dict[tuple[str, int], IntervalResult] = {}
    open_res: dict[tuple[str, int], IntervalResult] = {}
    closed_alloc: list[IntervalResult] = []
    closed_res: list[IntervalResult] = []

    allocated = MetricResult(final_bytes=0)
    reserved = MetricResult(final_bytes=0)

    def open_intervals_for(event, key: int) -> None:
        ident = (event.phase, event.occurrence)
        a, r = sim.current_allocated, sim.current_reserved
        open_alloc[ident] = IntervalResult(
            phase=event.phase,
            occurrence=event.occurrence,
            start_order=key,
            entry_bytes=a,
            peak_bytes=a,
            peak_order=key,
            final_bytes=a,
        )
        open_res[ident] = IntervalResult(
            phase=event.phase,
            occurrence=event.occurrence,
            start_order=key,
            entry_bytes=r,
            peak_bytes=r,
            peak_order=key,
            final_bytes=r,
        )

    def close_intervals_for(event, key: int) -> None:
        ident = (event.phase, event.occurrence)
        ir = open_alloc.pop(ident, None)
        if ir is not None:
            ir.end_order = key
            ir.final_bytes = sim.current_allocated
            closed_alloc.append(ir)
        ir = open_res.pop(ident, None)
        if ir is not None:
            ir.end_order = key
            ir.final_bytes = sim.current_reserved
            closed_res.append(ir)

    def note(key: int, event) -> None:
        # codex F3 residual: without boundaries the allocator falls back to
        # the event's DECLARED phase exactly like the logical metric (the
        # stack top stays ("init", 0) in that compatibility mode and would
        # otherwise bucket every request under "init").
        if phase_boundaries:
            ident = stack[-1]
        else:
            ident = (getattr(event, "phase", "init"), 0)
        a, r = sim.current_allocated, sim.current_reserved
        base_a, base_r = entry.get(ident, (a, r))
        if max(a, base_a) > interval_alloc.get(ident, 0):
            interval_alloc[ident] = max(a, base_a)
        if max(r, base_r) > interval_res.get(ident, 0):
            interval_res[ident] = max(r, base_r)
        # codex F6: EVERY open interval on the stack sees this water-level
        # change (a nested child's allocation raises the parent's peak too);
        # each interval keeps its own earliest peak position and closing
        # value.
        for open_ident in stack:
            ir = open_alloc.get(open_ident)
            if ir is not None:
                base = entry.get(open_ident, (a, r))[0]
                level = max(a, base)
                if level > ir.peak_bytes:
                    ir.peak_bytes = level
                    ir.peak_order = key
                ir.final_bytes = a
            ir = open_res.get(open_ident)
            if ir is not None:
                base = entry.get(open_ident, (a, r))[1]
                level = max(r, base)
                if level > ir.peak_bytes:
                    ir.peak_bytes = level
                    ir.peak_order = key
                ir.final_bytes = r
        if a > allocated.peak_bytes:
            allocated.peak_bytes = a
            allocated.peak_order = key
            allocated.peak_phase, allocated.phase_occurrence = ident
        if r > reserved.peak_bytes:
            reserved.peak_bytes = r
            reserved.peak_order = key
            reserved.peak_phase, reserved.phase_occurrence = ident

    for key, kind, event in items:
        if kind == "b":
            if event.kind == "enter":
                stack.append((event.phase, event.occurrence))
                ident = (event.phase, event.occurrence)
                entry[ident] = (sim.current_allocated, sim.current_reserved)
                interval_alloc[ident] = max(interval_alloc.get(ident, 0), sim.current_allocated)
                interval_res[ident] = max(interval_res.get(ident, 0), sim.current_reserved)
                open_intervals_for(event, key)
            else:
                if len(stack) > 1:
                    stack.pop()
                close_intervals_for(event, key)
            continue
        if kind == "a":
            sim.malloc(event.size_bytes, tag=event.event_id)
        else:
            sim.free(tag=event.alloc_event_id)
        note(key, event)
    # intervals spanning the section's end: closing values read at the end
    for ir in open_alloc.values():
        ir.final_bytes = sim.current_allocated
        closed_alloc.append(ir)
    for ir in open_res.values():
        ir.final_bytes = sim.current_reserved
        closed_res.append(ir)
    allocated.intervals = sorted(closed_alloc, key=lambda r: r.start_order)
    reserved.intervals = sorted(closed_res, key=lambda r: r.start_order)
    # Per-NAME summaries merge BOTH sources (codex F7): the per-event map
    # carries the IMPLICIT phases (stack-bottom init, boundary-less mode),
    # the per-occurrence intervals carry the nested-parent peaks (F6).
    for (phase, _occ), value in interval_alloc.items():
        allocated.phase_peaks[phase] = max(allocated.phase_peaks.get(phase, 0), value)
    for ir in allocated.intervals:
        allocated.phase_peaks[ir.phase] = max(allocated.phase_peaks.get(ir.phase, 0), ir.peak_bytes)
    for (phase, _occ), value in interval_res.items():
        reserved.phase_peaks[phase] = max(reserved.phase_peaks.get(phase, 0), value)
    for ir in reserved.intervals:
        reserved.phase_peaks[ir.phase] = max(reserved.phase_peaks.get(ir.phase, 0), ir.peak_bytes)
    allocated.final_bytes = sim.current_allocated
    reserved.final_bytes = sim.current_reserved
    return allocated, reserved, None


def replay_device_view(
    dynamic_allocs,
    dynamic_frees,
    capture_end_order: int,
    *,
    phase_boundaries=(),
    per_group_bytes=(),
    extra_resident_bytes=(),
) -> DeviceViewReport:
    """Replay the same captured section for all three memory metrics."""
    cut_allocs = [event for event in dynamic_allocs if event.event_id <= capture_end_order]
    cut_frees = [event for event in dynamic_frees if event.order <= capture_end_order]
    cut_boundaries = [event for event in phase_boundaries if event.order <= capture_end_order]
    res_allocs, res_frees = build_resident_requests(per_group_bytes, extra_resident_bytes, capture_end_order)
    # merged SECTION: resident allocs + cutoff dynamic allocs; the
    # residents' cleanup frees (order > cutoff) stay OUT of the section --
    # they are reported in post_cutoff instead.
    merged_allocs = sorted(res_allocs + cut_allocs, key=lambda e: e.event_id)
    merged_frees = list(cut_frees)

    report = DeviceViewReport()
    report.resident_bytes = sum(a.size_bytes for a in res_allocs)
    # codex P3-R2a: export the merged section -- the capacity simulation
    # and every section consumer replay the SAME requests this view does
    report.section_allocs = list(merged_allocs)
    report.section_frees = list(merged_frees)
    report.section_boundaries = list(cut_boundaries)
    report.logical_live = _logical_live_tracked(merged_allocs, merged_frees, cut_boundaries)
    report.allocator_allocated, report.allocator_reserved, _ = _allocator_triples(
        merged_allocs, merged_frees, cut_boundaries
    )
    # composition at the logical peak: reuse the attribution categorisation
    attributed = replay_attributed(merged_allocs, merged_frees)
    report.composition_at_logical_peak = attributed.composition_at_peak
    # the cutoff live list: every section alloc whose free has not fired BY
    # the capture end. Resident frees sit at capture_end+1 -- strictly AFTER
    # the cutoff, so the resident blocks count as alive at the snapshot.
    live_allocs = {a.event_id: a for a in merged_allocs}
    for f in merged_frees:
        if f.order <= capture_end_order:
            live_allocs.pop(f.alloc_event_id, None)
    # codex batch contract #3: per-REQUEST tail rows -- alloc ID, op,
    # category, bytes, origin phase and (for residents) the ORIGINAL ledger
    # group index; the owner-audit metadata joins on alloc_event_id at the
    # caller (see summary['capture']).
    tail_rows = [
        {
            "alloc_event_id": a.event_id,
            "op": a.op,
            "category": categorize(a),
            "bytes": a.size_bytes,
            "origin_phase": a.phase,
            "resident_group_index": getattr(a, "resident_group_index", -1),
            # codex A1: the sharded-grad / optimizer rows carry their LEDGER
            # group index so per-group tail assertions cannot silently skip
            # (a row without the field is untagged by construction);
            # codex R4: per-member optimizer rows carry the member identity;
            # codex C2: sharded-grad rows carry the ISSUE-TIME member set
            "shard_group_index": getattr(a, "shard_group_index", -1),
            "shard_member_index": getattr(a, "shard_member_index", -1),
            "shard_members": tuple(getattr(a, "shard_members", ())),
            # codex F8 provenance: synthetic workspace slots, synthetic
            # ledger-derived residents and original captured blocks are told
            # apart; the slot's owner join (caller side) reads the OPENER's
            # capture-time audit, residents carry their group index
            "source": "resident" if a.phase == "resident" else "captured",
        }
        for a in sorted(live_allocs.values(), key=lambda e: e.event_id)
    ]
    report.live_at_capture_end = {
        "count": len(live_allocs),
        "bytes": sum(a.size_bytes for a in live_allocs.values()),
        "resident_blocks": sum(1 for a in live_allocs.values() if a.phase == "resident"),
        "resident_bytes": sum(a.size_bytes for a in live_allocs.values() if a.phase == "resident"),
        "dynamic_blocks": sum(1 for a in live_allocs.values() if a.phase != "resident"),
        "dynamic_bytes": sum(a.size_bytes for a in live_allocs.values() if a.phase != "resident"),
        "requests": tail_rows,
    }
    # closure: the section's final logical live IS the cutoff live list
    report.live_at_capture_end["closes"] = report.live_at_capture_end["bytes"] == report.logical_live.final_bytes
    # F4: post-cutoff cleanup -- the residents' release strictly AFTER the
    # snapshot, expressed in its OWN time window (never mixed into the
    # section metrics above)
    report.post_cutoff = {
        "resident_cleanup_frees": len(res_frees),
        "resident_cleanup_bytes": sum(f.size_bytes for f in res_frees),
        "logical_final_after_cleanup": (report.logical_live.final_bytes - report.resident_bytes),
        "dynamic_frees_after_cutoff": sum(1 for f in dynamic_frees if f.order > capture_end_order),
    }
    # migration check: the device logical peak equals dynamic peak + resident
    # (the dynamic peak is taken on the SAME cutoff section)
    dyn_logical = _logical_live_tracked(cut_allocs, cut_frees, cut_boundaries)
    expected = dyn_logical.peak_bytes + report.resident_bytes
    report.coverage["migration_check_bytes"] = {
        "dynamic_logical_peak": dyn_logical.peak_bytes,
        "resident_bytes": report.resident_bytes,
        "expected_sum": expected,
        "device_logical_peak": report.logical_live.peak_bytes,
        "closes": expected == report.logical_live.peak_bytes,
    }
    return report
