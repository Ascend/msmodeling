# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You should not use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
"""The capacity timeline: budget, reclamation and the OOM verdict (P3 G2).

The capacity simulation drives the SAME event stream as the plain replay,
but the segment growth now crosses a PHYSICAL BUDGET gate:

* every NEW-SEGMENT request checks ``reserved + external(now) <= budget``
  -- the budget is the device's schedulable physical capacity and the
  external occupancies (runtime/HCCL/colocation) are phase-scoped and
  counted ONCE (never both deducted from the budget AND billed as events
  -- the caller declares which side each occupancy lives on);
* crossing the budget triggers the DECLARED reclamation policy: fully
  free cached segments release, then the request retries -- an active
  fragment is NOT reclaimable (the plan's rule: releasing only-fully-
  free segments must not treat active fragments as reclaimable);
* if the retry still cannot serve, the request FAILS with the exact
  critical request, the allocated/reserved/free state, the reclaim
  history and the reason -- the verdict never silently shrinks;
* a policy that is not simulated (stream-delayed free, cross-stream
  reuse) leaves the coverage PENDING -- the caller's gate must block the
  verdict on it.

The three metrics, the failure position and the conservation close per
event (check_invariants still runs).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from train_cast.allocator.npu_caching import NpuCachingAllocatorSim


@dataclass(frozen=True)
class ExternalOccupancy:
    """A non-model occupant of the physical budget, phase-scoped.

    Exactly ONE side of the ledger: either it deduces from the budget
    (deduct=True, never billed as an event) or it rides the event stream
    (deduct=False, never deducted) -- the plan's no-double-count rule.
    """

    label: str
    bytes_amount: int
    active_phases: tuple[str, ...]  # empty = the whole run
    source: str
    deduct_from_budget: bool = True

    def active_at(self, phase: str) -> bool:
        return not self.active_phases or phase in self.active_phases


@dataclass(frozen=True)
class CapacityBudget:
    """The physical capacity contract, with its declared sources."""

    total_bytes: int
    source: str = "declared device capacity"
    external: tuple[ExternalOccupancy, ...] = ()

    def external_bytes(self, phase: str) -> int:
        return sum(o.bytes_amount for o in self.external if o.deduct_from_budget and o.active_at(phase))


@dataclass
class ReclaimAttempt:
    """One reclamation cycle at a budget crossing."""

    request_bytes: int
    phase: str
    segments_before: int
    freed_segments: int
    freed_bytes: int
    retry_succeeded: bool


@dataclass
class CapacityResult:
    verdict: str  # "feasible" | "oom" | "pending"
    peak_allocated: int = 0
    peak_reserved: int = 0
    final_allocated: int = 0
    final_reserved: int = 0
    failing_request_bytes: int | None = None
    failing_request_op: str | None = None
    failing_request_order: int | None = None
    failing_phase: str | None = None
    state_at_failure: dict = field(default_factory=dict)
    reclaims: list[ReclaimAttempt] = field(default_factory=list)
    pending_reasons: list[str] = field(default_factory=list)
    # codex P3-§10: the crossed/unmatched exit frames, STRUCTURED and
    # verdict-gating -- a timeline with unresolved gaps reads pending
    protocol_gaps: list[str] = field(default_factory=list)


class CapacitySim(NpuCachingAllocatorSim):
    """The budget-gated replay with declared reclamation and hard OOM.

    Overrides the segment-growth path only: the block index, the
    coalescing, the pools and the invariants are the G0-fixed allocator.
    """

    def __init__(
        self,
        *,
        budget: CapacityBudget,
        reclaim_cached_segments: bool = True,
        stream_delayed_free: bool = False,
        **allocator_kwargs,
    ) -> None:
        super().__init__(**allocator_kwargs)
        self.budget = budget
        self._reclaim_enabled = reclaim_cached_segments
        # codex G2: a stream-delayed free policy that is NOT simulated
        # leaves the verdict pending -- the caller's gate decides on it
        self._stream_delayed_free = stream_delayed_free
        self.reclaims: list[ReclaimAttempt] = []
        self.failing: dict | None = None
        self._phase: str = "init"
        # codex R3: the ALLOC EVENT's own op rides the request so the
        # failing state names the exact critical request (was always
        # None while the original event carried the op all along)
        self._pending_op: str | None = None

    # ---------------------------------------------------------------- gate
    def malloc(self, size_bytes: int, tag: int, op: str | None = None):
        """The base malloc plus the request's own op riding along (R3:
        the failing state names the exact critical request's op).
        """
        self._pending_op = op
        try:
            return super().malloc(size_bytes, tag)
        finally:
            self._pending_op = None

    def _headroom(self, phase: str) -> int:
        return self.budget.total_bytes - self.budget.external_bytes(phase)

    def _new_segment_block(self, pool, rounded):
        headroom = self._headroom(self._phase)
        if self.current_reserved + self._segment_bytes_for(pool, rounded) > headroom:
            attempt = self._reclaim_and_retry(pool, rounded)
            if attempt is None:
                self._fail_segment(pool, rounded)
        return super()._new_segment_block(pool, rounded)

    def _reclaim_and_retry(self, pool, rounded):
        """Release fully-free cached segments, then retry the request.

        Only FULLY FREE segments release (an active fragment is never
        reclaimable -- the plan's rule); the attempt is recorded whether
        it saved the request or not.
        """
        if not self._reclaim_enabled:
            return None
        before = len(self._segments)
        freed_bytes = 0
        for segment in [s for s in self._segments if s.free_bytes == s.total_bytes]:
            freed_bytes += segment.total_bytes
            self._remove_segment(segment)
        headroom = self._headroom(self._phase)
        succeeded = freed_bytes > 0 and self.current_reserved + self._segment_bytes_for(pool, rounded) <= headroom
        self.reclaims.append(
            ReclaimAttempt(
                request_bytes=rounded,
                phase=self._phase,
                segments_before=before,
                freed_segments=before - len(self._segments),
                freed_bytes=freed_bytes,
                retry_succeeded=succeeded,
            )
        )
        return True if succeeded else None

    def _fail_segment(self, pool, rounded):
        """Record the critical request and hard-fail with the full state."""
        headroom = self._headroom(self._phase)  # budget - external(now)
        available = headroom - self.current_reserved  # what may still carve
        self.failing = {
            "request_bytes": rounded,
            "op": self._pending_op,
            "phase": self._phase,
            "current_allocated": self.current_allocated,
            "current_reserved": self.current_reserved,
            "headroom": headroom,
            "available_after_reserved": available,
            "external_bytes": self.budget.external_bytes(self._phase),
            "free_bytes_by_segment": [(s.address, s.free_bytes) for s in self._segments],
            "reason": (
                f"a new segment of {self._segment_bytes_for(pool, rounded)} B "
                f"does not fit the remaining {available} B "
                f"(budget {self.budget.total_bytes} B, external "
                f"{self.budget.external_bytes(self._phase)} B, reserved "
                f"{self.current_reserved} B) and the declared "
                "reclamation could not free enough fully-free segments"
            ),
        }
        raise CapacityOverflow(self.failing["reason"])

    # ---------------------------------------------------------------- replay
    def _enforce_phase_headroom(self, incoming_phase: str) -> None:
        """The crossing body without the same-phase short-circuit: an
        external occupancy's activation gates EVEN with no model request.

        Used by the init check below (init is the STARTING phase -- it has
        never been through a crossing, so the first headroom check must not
        be skipped by the same-phase guard) and by _external_crossing_check.
        """
        headroom = self._headroom(incoming_phase)
        if self.current_reserved > headroom and self._reclaim_enabled:
            # the declared policy: reclaim fully-free cached segments and
            # re-check the crossing (an active fragment never releases)
            self._reclaim_and_retry_crossing(incoming_phase)
        headroom = self._headroom(incoming_phase)
        if self.current_reserved > headroom:
            self.failing = {
                "request_bytes": 0,
                "op": "external-occupancy-activation",
                "phase": incoming_phase,
                "current_allocated": self.current_allocated,
                "current_reserved": self.current_reserved,
                "headroom": headroom,
                "available_after_reserved": headroom - self.current_reserved,
                "external_bytes": self.budget.external_bytes(incoming_phase),
                "free_bytes_by_segment": [(s.address, s.free_bytes) for s in self._segments],
                "reason": (
                    f"entering phase {incoming_phase!r} activates "
                    f"{self.budget.external_bytes(incoming_phase)} B of "
                    f"external occupancy -- the reserved line "
                    f"{self.current_reserved} B exceeds the phase "
                    f"headroom {headroom} B with NO model request involved"
                    + (" (the declared reclamation was tried first and could not free enough)" if self.reclaims else "")
                ),
            }
            raise CapacityOverflow(self.failing["reason"])
        self._phase = incoming_phase

    def _external_crossing_check(self, incoming_phase: str) -> None:
        """codex P3-R3: an EXTERNAL occupancy's activation is a capacity
        event of its own -- entering a phase whose external footprint
        grows must be checked EVEN when no model allocation fires (the
        review's counterexample: budget 16, a live 12-B block, a loss-phase
        external of +8 -- the model stream never crossed the gate again
        and the run read feasible while the physical device held 21 B).

        codex P3-R3 (the reclamation counterexample): the crossing first
        TRIES THE DECLARED RECLAMATION -- fully-free cached segments
        release and the check retries (budget 16, an alloc-8-then-freed
        16-B segment, a loss external of +8: the old code hard-failed
        while the declared reclaimable cache held the whole segment);
        only when the reclamation cannot free enough does the crossing
        hard-fail with the reclaim history on record.
        """
        if incoming_phase == self._phase:
            return
        self._enforce_phase_headroom(incoming_phase)

    def _reclaim_and_retry_crossing(self, phase: str) -> None:
        """Release fully-free cached segments and record the attempt at a
        PHASE crossing (the same declared policy the segment-growth gate
        uses; an active fragment is never reclaimable).
        """
        before = len(self._segments)
        freed_bytes = 0
        for segment in [s for s in self._segments if s.free_bytes == s.total_bytes]:
            freed_bytes += segment.total_bytes
            self._remove_segment(segment)
        headroom = self._headroom(phase)
        succeeded = freed_bytes > 0 and self.current_reserved <= headroom
        self.reclaims.append(
            ReclaimAttempt(
                request_bytes=0,
                phase=phase,
                segments_before=before,
                freed_segments=before - len(self._segments),
                freed_bytes=freed_bytes,
                retry_succeeded=succeeded,
            )
        )

    def replay_with_capacity(
        self,
        alloc_events,
        free_events,
        *,
        phase_boundaries=(),
        capture_end_order=None,
    ) -> CapacityResult:
        """Replay the cutoff timeline: model requests, frees AND phase
        boundaries in ONE ordering (codex P3-R3 -- the external
        occupancies ride the phase boundaries, so an external growth is
        checked at the boundary even with no model allocation in the
        phase; the empty-phase peak the plain alloc/free merge could
        never express).

        ``phase_boundaries`` items need ``order``/``phase`` (the frozen
        capture's PhaseBoundary); ``capture_end_order`` truncates the
        timeline (events past the cutoff never enter the simulation).
        """
        timeline: list[tuple[int, str, object]] = []
        for event in alloc_events:
            timeline.append((event.event_id, "a", event))
        for event in free_events:
            timeline.append((event.order, "f", event))
        for boundary in phase_boundaries or ():
            timeline.append((boundary.order, "b", boundary))
        timeline.sort(key=lambda item: item[0])
        failing = None
        failing_order = None
        order = None
        # codex P3-R3/§9 (the occurrence-frame contract): the phase stack
        # keeps ORDERED (phase, occurrence) FRAMES -- never a name set.
        # The same phase nests (forward#1 -> loss#1 -> forward#2), an
        # exit pairs with its OWN most-recent frame (LIFO) and restores
        # the true parent's footprint (the review: a name-set stack let
        # forward#2's exit delete forward#1 and the loss exit then read
        # 'init' -- the forward external of 16 B never re-checked); an
        # unmatched exit is a PROTOCOL GAP, reported -- never a silent
        # switch to init.
        phase_stack: list[tuple[str, int]] = []
        protocol_gaps: list[str] = []

        def _frame_phase() -> str:
            return phase_stack[-1][0] if phase_stack else "init"

        def _enter(phase: str, occurrence: int) -> None:
            phase_stack.append((phase, occurrence))
            # a phase entry checks even when NOTHING in the model stream
            # fires (R3) -- the entry's own footprint gates
            self._external_crossing_check(phase)

        def _exit(phase: str, occurrence: int) -> None:
            # codex P3-§10: LIFO STRICT -- an exit pairs ONLY with the
            # CURRENT TOP frame. A crossed exit (the top is a different
            # frame: 'enter forward#1 -> enter loss#1 -> exit forward#1')
            # is a PROTOCOL GAP: the stack stays AS-IS (the parent state
            # is preserved -- a crossed exit never silently deletes a
            # mid-stack frame) and the gap rides the structured result;
            # an unmatched exit is the same gap. The verdict itself turns
            # PENDING -- a timeline with unresolved gaps can never read
            # feasible and then supported_feasible off the gap text.
            if phase_stack and phase_stack[-1] == (phase, occurrence):
                phase_stack.pop()
                self._external_crossing_check(_frame_phase())
                return
            if (phase, occurrence) in phase_stack:
                protocol_gaps.append(
                    f"crossed exit {phase}#{occurrence} at order {order} "
                    f"-- the top frame is {phase_stack[-1][0]}"
                    f"#{phase_stack[-1][1]}; the stack stays as-is "
                    "(protocol gap)"
                )
            else:
                protocol_gaps.append(
                    f"unmatched exit {phase}#{occurrence} at order {order} -- no matching enter frame (protocol gap)"
                )

        try:
            # The INIT phase's own external footprint gates BEFORE the
            # first event: an over-budget initial occupancy with an empty
            # event stream must read oom at phase 'init' with the capacity
            # evidence on record, never feasible (review: hepeixian,
            # !1274). init is the starting phase and has never been
            # through a crossing, so the same-phase short-circuit in
            # _external_crossing_check would skip this very check.
            self._enforce_phase_headroom("init")
            for order, kind, event in timeline:
                if capture_end_order is not None and order > capture_end_order:
                    break
                if kind == "a":
                    phase = getattr(event, "phase", None)
                    if phase and phase != _frame_phase():
                        # the alloc's phase IS a phase entry: the external
                        # footprint at the phase must hold BEFORE the model
                        # request is served (R3: no phase rides in unpriced)
                        _enter(phase, getattr(event, "phase_occurrence", 1))
                    self.malloc(
                        event.size_bytes,
                        tag=event.event_id,
                        op=getattr(event, "op", None),
                    )
                elif kind == "f":
                    self.free(tag=event.alloc_event_id)
                else:
                    boundary_kind = getattr(event, "kind", "enter")
                    occurrence = getattr(event, "occurrence", 1)
                    if boundary_kind == "enter":
                        _enter(event.phase, occurrence)
                    else:
                        _exit(event.phase, occurrence)
        except CapacityOverflow:
            failing = dict(self.failing)
            failing_order = order
        result = CapacityResult(
            verdict="oom" if failing else "feasible",
            peak_allocated=self.peak_allocated,
            peak_reserved=self.peak_reserved,
            final_allocated=self.current_allocated,
            final_reserved=self.current_reserved,
            reclaims=list(self.reclaims),
        )
        # codex P3-§10: the protocol gaps are STRUCTURED and they GATE the
        # verdict -- a timeline with unresolved gaps (crossed/unmatched
        # exits) reads PENDING, never feasible-then-supported off the
        # gap text (the review ran the gap result through a supportive
        # judge and read supported_feasible)
        if protocol_gaps:
            result.protocol_gaps = list(protocol_gaps)
            result.pending_reasons.extend(protocol_gaps)
            if result.verdict == "feasible":
                result.verdict = "pending"
        if failing:
            result.failing_request_bytes = failing.get("request_bytes")
            result.failing_phase = failing.get("phase")
            result.failing_request_order = failing_order
            result.failing_request_op = failing.get("op")
            result.state_at_failure = failing
        if self._stream_delayed_free:
            # the policy is declared but NOT simulated in this timeline:
            # the verdict cannot claim a stream-delayed-free environment
            result.verdict = "pending"
            result.pending_reasons.append(
                "stream-delayed free is declared but not simulated -- "
                "the verdict must not claim coverage over a "
                "stream-delayed-free environment"
            )
        return result


class CapacityOverflow(RuntimeError):
    """A new segment cannot be served within the physical budget."""
