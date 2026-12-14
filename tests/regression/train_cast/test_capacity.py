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
"""P3 G2: the capacity timeline -- budget, reclamation, the OOM verdict.

The plan's fixed scenario set, every one closing on the allocator's hard
invariants: cached-but-fragmented un-serviceable requests, reclaim-then-
succeed, reclaim-then-still-fail, phase-scoped external occupancies, and
the never-simulated policy leaving the verdict PENDING.
"""

from train_cast.allocator.capacity import (
    CapacityBudget,
    CapacitySim,
    ExternalOccupancy,
)
from train_cast.tracker.events import PhaseBoundary


class _E:
    """Minimal alloc event (event_id/size_bytes/phase)."""

    def __init__(self, order, size, phase="forward"):
        self.event_id = order
        self.size_bytes = size
        self.phase = phase


class _F:
    """Minimal free event (order/alloc_event_id)."""

    def __init__(self, order, tag):
        self.order = order
        self.alloc_event_id = tag


def _sim(budget_bytes, *, reclaim=True, **kw):
    base = {
        "granularity_bytes": 1,
        "small_segment_bytes": 16,
        "large_segment_bytes": 16,
        "large_alloc_threshold_bytes": 100,
    }
    base.update(kw)
    return CapacitySim(
        budget=CapacityBudget(total_bytes=budget_bytes),
        reclaim_cached_segments=reclaim,
        **base,
    )


def _replay(sim, allocs, frees):
    alloc_events = []
    for row in allocs:
        order, size = row[0], row[1]
        phase = row[2] if len(row) > 2 else "forward"
        alloc_events.append(_E(order, size, phase))
    return sim.replay_with_capacity(alloc_events, [_F(o, t) for o, t in frees])


def test_g2_fits_within_budget():
    result = _replay(_sim(64), [(1, 8), (3, 8)], [(2, 1)])
    assert result.verdict == "feasible"
    assert result.reclaims == []
    assert result.peak_reserved <= 64


def test_g2_cached_but_fragmented_unserviceable_crosses_to_oom():
    """The plan's critical case: free bytes EXIST but no contiguous
    block serves the request, and the new segment does not fit the
    headroom -> the exact critical request, state and reason.
    """
    sim = _sim(32)
    # 8+8 fills a segment; freeing the first block leaves 8 free bytes
    # next to a LIVE 8-B block -- the next 20-B request needs a new
    # segment, the fragment cannot serve it and is not reclaimable
    allocs = [(1, 8), (2, 8), (5, 20)]
    frees = [(3, 1)]
    result = _replay(sim, allocs, frees)
    assert result.verdict == "oom"
    assert result.failing_request_bytes == 20
    state = result.state_at_failure
    # the live neighbour pins the segment: the fragment is NOT reclaimable
    assert state["free_bytes_by_segment"] == [(0, 8)]
    assert "reclamation" in state["reason"]
    # nothing fully free existed: the reclaim found nothing to free
    if result.reclaims:
        assert all(not r.retry_succeeded for r in result.reclaims)


def test_g2_reclaim_then_succeed():
    """A fully-free cached segment releases on the budget crossing and
    the retried request fits -- the attempt is recorded as saved.
    """
    sim = _sim(32)
    # phase 1: an 8-B block goes fully free (segment 1)
    # phase 2: a 20-B request crosses -> reclaim frees the 16-B segment,
    # the 20-B segment fits the 32-B headroom
    result = _replay(
        sim,
        [(1, 8), (3, 20)],
        [(2, 1)],
    )
    assert result.verdict == "feasible"
    assert result.reclaims and result.reclaims[0].retry_succeeded
    assert result.reclaims[0].freed_bytes == 16
    assert result.final_reserved == 20  # only the served 20-B segment


def test_g2_reclaim_still_fails():
    """Even a successful reclaim may not free ENOUGH: the request still
    fails with the exact state (the verdict never silently shrinks).
    """
    sim = _sim(40)
    # a 16-B block fills segment A; an 8-B block pins segment B: a 30-B
    # request crosses the 8-B headroom, reclaims the fully-free A (16 B)
    # -- the headroom opens to 24 B but 30 still does not fit
    result = _replay(
        sim,
        [(1, 16), (2, 8), (5, 30)],
        [(3, 1)],
    )
    assert result.verdict == "oom"
    assert result.reclaims and result.reclaims[0].freed_bytes == 16
    assert not result.reclaims[0].retry_succeeded
    assert result.failing_request_bytes == 30
    # the state names BOTH figures: the phase headroom (budget-external)
    # and what remains after the reserved line
    assert result.state_at_failure["headroom"] == 40
    assert result.state_at_failure["available_after_reserved"] == 24
    assert "does not fit the remaining 24 B" in result.state_at_failure["reason"]


def test_g2_no_reclaim_policy_means_hard_oom():
    """With reclamation not declared, the crossing fails immediately --
    the policy is a declared version, never an implicit behaviour.
    """
    sim = _sim(32, reclaim=False)
    result = _replay(sim, [(1, 8), (3, 20)], [(2, 1)])
    assert result.verdict == "oom"
    assert result.reclaims == []


def test_g2_phase_scoped_external_deduction():
    """A runtime occupancy that lives only in the optimizer phase eats
    the budget exactly there -- the forward phase keeps its headroom.
    """
    sim = CapacitySim(
        budget=CapacityBudget(
            total_bytes=36,
            external=(
                ExternalOccupancy(
                    label="hccl-buffers",
                    bytes_amount=16,
                    active_phases=("optimizer_step",),
                    source="declared once-per-phase HCCL staging",
                ),
            ),
        ),
        granularity_bytes=1,
        small_segment_bytes=16,
        large_segment_bytes=16,
        large_alloc_threshold_bytes=100,
    )
    # forward: headroom 36, a 16-B segment fits; the optimizer phase
    # carries the 16-B external -> headroom 20 -> a 32-B request fails
    result = _replay(sim, [(1, 8), (2, 32, "optimizer_step")], [])
    assert result.verdict == "oom"
    assert result.failing_phase == "optimizer_step"
    assert result.state_at_failure["external_bytes"] == 16
    assert result.state_at_failure["headroom"] == 20


def test_g2_occupancy_on_the_event_side_never_double_counts():
    """An occupancy declared deduct_from_budget=False is NEVER deducted
    -- it rides the event stream instead; the headroom ignores it.
    """
    sim = CapacitySim(
        budget=CapacityBudget(
            total_bytes=32,
            external=(
                ExternalOccupancy(
                    label="runtime-resident",
                    bytes_amount=999,
                    active_phases=(),
                    source="billed as an event, not a deduction",
                    deduct_from_budget=False,
                ),
            ),
        ),
        granularity_bytes=1,
        small_segment_bytes=16,
        large_segment_bytes=16,
        large_alloc_threshold_bytes=100,
    )
    result = _replay(sim, [(1, 8), (2, 16)], [])
    assert result.verdict == "feasible"  # the 999-B side occupancy never gated


def test_g2_phase_boundary_reclaims_cached_segments_without_a_model_request():
    sim = CapacitySim(
        budget=CapacityBudget(
            total_bytes=16,
            external=(ExternalOccupancy("communication", 8, ("loss",), "declared runtime occupancy"),),
        ),
        granularity_bytes=1,
        small_segment_bytes=16,
        large_segment_bytes=16,
        large_alloc_threshold_bytes=100,
    )
    result = sim.replay_with_capacity(
        [_E(1, 8)],
        [_F(2, 1)],
        phase_boundaries=[PhaseBoundary(order=3, kind="enter", phase="loss", occurrence=1)],
    )
    assert result.verdict == "feasible"
    assert len(result.reclaims) == 1
    (reclaim,) = result.reclaims
    assert (reclaim.phase, reclaim.request_bytes, reclaim.freed_bytes) == ("loss", 0, 16)
    assert reclaim.retry_succeeded


def test_g2_unsimulated_stream_delayed_free_leaves_pending():
    """A declared-but-unsimulated policy leaves the verdict PENDING with
    its reason -- the caller's gate must block on it.
    """
    sim = _sim(64, stream_delayed_free=True)
    result = _replay(sim, [(1, 8)], [])
    assert result.verdict == "pending"
    assert any("stream-delayed" in r for r in result.pending_reasons)


def test_g2_invariants_hold_through_the_capacity_runs():
    """The capacity timeline runs on the G0-fixed allocator: the
    partition/occupancy invariants close on both the feasible and the
    OOM paths.
    """
    sim = _sim(32)
    _replay(sim, [(1, 8), (3, 20)], [(2, 1)])
    sim.check_invariants()
    sim2 = _sim(64)
    _replay(sim2, [(1, 8), (3, 8), (5, 12)], [(4, 1)])
    sim2.check_invariants()


def test_budget_replay_uses_mainline_segment_geometry():
    mib = 2**20
    sim = CapacitySim(budget=CapacityBudget(total_bytes=16 * mib))
    result = _replay(sim, [(1, 12 * mib)], [])
    assert result.verdict == "feasible"
    assert result.peak_reserved == 12 * mib


def test_g2_init_external_over_budget_ooms_with_empty_stream():
    """The INIT phase's own external footprint gates BEFORE the first
    event: an empty event stream whose initial occupancy already exceeds
    the budget reads oom at phase 'init' with the capacity evidence on
    record, never feasible (review: hepeixian, !1274).
    """
    sim = CapacitySim(
        budget=CapacityBudget(
            total_bytes=16,
            external=(
                ExternalOccupancy(
                    label="init-resident",
                    bytes_amount=20,
                    active_phases=("init",),
                    source="declared runtime footprint active from process start",
                ),
            ),
        ),
        granularity_bytes=1,
        small_segment_bytes=16,
        large_segment_bytes=16,
        large_alloc_threshold_bytes=100,
    )
    result = sim.replay_with_capacity([], [])
    assert result.verdict == "oom"
    assert result.failing_phase == "init"
    assert result.failing_request_op == "external-occupancy-activation"
    assert result.failing_request_bytes == 0
    assert result.state_at_failure["external_bytes"] == 20
    assert result.state_at_failure["headroom"] == -4
    assert result.state_at_failure["current_reserved"] == 0


def test_g2_init_external_exactly_at_budget_stays_feasible():
    """Sitting exactly at the budget line is NOT an overflow: an empty
    stream with external == total reads feasible (review: hepeixian,
    !1274 -- the equal boundary).
    """
    sim = CapacitySim(
        budget=CapacityBudget(
            total_bytes=12,
            external=(
                ExternalOccupancy(
                    label="init-resident",
                    bytes_amount=12,
                    active_phases=("init",),
                    source="declared runtime footprint active from process start",
                ),
            ),
        ),
        granularity_bytes=1,
        small_segment_bytes=16,
        large_segment_bytes=16,
        large_alloc_threshold_bytes=100,
    )
    result = sim.replay_with_capacity([], [])
    assert result.verdict == "feasible"
    assert result.peak_reserved == 0


def test_g2_init_external_below_budget_keeps_phase_crossings_unchanged():
    """An in-budget init footprint pre-checks once and leaves the phase
    semantics untouched: a later phase's external growth still re-checks
    and the declared reclamation still fires (review: hepeixian, !1274 --
    the no-regression side).
    """
    sim = CapacitySim(
        budget=CapacityBudget(
            total_bytes=36,
            external=(
                ExternalOccupancy(
                    label="init-resident",
                    bytes_amount=4,
                    active_phases=("init",),
                    source="declared runtime footprint active from process start",
                ),
                ExternalOccupancy(
                    label="optimizer-cubes",
                    bytes_amount=16,
                    active_phases=("optimizer_step",),
                    source="declared once-per-phase HCCL staging",
                ),
            ),
        ),
        granularity_bytes=1,
        small_segment_bytes=16,
        large_segment_bytes=16,
        large_alloc_threshold_bytes=100,
    )
    # forward headroom 36: the 16-B segment allocates and frees fully
    result = _replay(sim, [(1, 8)], [(2, 8)])
    assert result.verdict == "feasible"
    # a cached fully-free segment releases at the optimizer crossing
    sim2 = CapacitySim(
        budget=CapacityBudget(
            total_bytes=36,
            external=(
                ExternalOccupancy(
                    label="init-resident",
                    bytes_amount=4,
                    active_phases=("init",),
                    source="declared runtime footprint active from process start",
                ),
                ExternalOccupancy(
                    label="optimizer-cubes",
                    bytes_amount=24,
                    active_phases=("optimizer_step",),
                    source="declared once-per-phase HCCL staging",
                ),
            ),
        ),
        granularity_bytes=1,
        small_segment_bytes=16,
        large_segment_bytes=16,
        large_alloc_threshold_bytes=100,
    )
    result2 = _replay(sim2, [(1, 8), (3, 32, "optimizer_step")], [(2, 1)])
    assert result2.verdict == "oom"
    assert result2.failing_phase == "optimizer_step"
    # the crossing itself reclaims the cached 16-B segment before the
    # request's own retry finds nothing left to free
    assert result2.reclaims and result2.reclaims[0].freed_bytes == 16
    assert result2.reclaims[-1].request_bytes == 32
