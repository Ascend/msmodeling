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

"""Event-stream data structures for the memory accounting tracker.

The event stream is the source of truth for later passes: the allocator
simulation (segment rounding / block coalescing / dual-metric peak) and the
attribution report both replay these events. Events only carry shapes, sizes
and phases -- never tensor values.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AllocEvent:
    """A fresh (non-aliasing) tensor allocation produced by a dispatched op."""

    event_id: int
    op: str
    size_bytes: int
    phase: str
    shape: tuple
    dtype: str
    ## Non-zero for sharded per-device allocations (e.g. ``fsdp2.sharded_grad``):
    ## the *global* element count the shard is derived from. Replays at another
    ## world size rescale these events as ``ceil(shard_elements / world_size)``
    ## so the sweep matches a direct run at the target size; zero = the event
    ## size is world-size-independent and replays unchanged.
    shard_elements: int = 0
    ## True when this allocation's storage has been saved for backward
    ## (autograd packed handle). Saved storages are exempt from the workspace
    ## fold: two independent same-shape storages held by different backward
    ## passes are two physical blocks, and folding them by shape would
    ## under-count peaks exactly where the saved set is the peak driver.
    saved_storage: bool = False
    ## P1.3 resident requests only: the stable index of the ledger group the
    ## parameter/optimizer shard belongs to (-1 = not a resident request).
    ## Skipped groups (zero-byte states) produce no events, so the surviving
    ## indices keep addressing the ORIGINAL ledger group list.
    resident_group_index: int = -1
    ## P2-F1: the ledger group index behind an fsdp2.sharded_grad request
    ## (-1 = not group-tagged). The sweep rescales such events through the
    ## per-group member-detail formula instead of the flat projection.
    shard_group_index: int = -1
    ## codex R4: the GROUP-LOCAL member index of the owner member -- the
    ## stable per-member identity for optimizer state/temporary requests
    ## (a global numel is NOT an identity: two members of one group can
    ## share an element count with different shard shapes).
    shard_member_index: int = -1
    ## codex C2: the ISSUE-TIME member-set snapshot of an fsdp2.sharded_grad
    ## request (the members whose padded backings the block carries; a
    ## later microbatch's NEW members extend with their OWN block -- never
    ## a retroactive rewrite of this one). Empty = the pre-C2 group event.
    shard_members: tuple = ()
    ## codex P3-G1: the CALL-DOMAIN dispatch identity -- "aten.op@module".
    ## The same shape under a different calling module is a DIFFERENT
    ## kernel context; the attribution matches the domain FIRST and only
    ## falls back to shape heuristics for untagged events. Empty = no
    ## domain was active when the op fired.
    dispatch: str = ""


@dataclass
class FreeEvent:
    """Release of a previously recorded allocation.

    ``order`` is a global monotonic sequence shared with allocation ids so
    that the allocator replay can interleave allocs and frees in true
    occurrence order; ``alloc_event_id`` points back to the freed allocation.
    """

    order: int
    alloc_event_id: int
    size_bytes: int
    phase: str
    reason: str = "gc"


@dataclass
class ViewEvent:
    """An alias-only output (view/alias/inplace), recorded for audit, never counted.

    Views never create new storage; counting them would double-count memory.
    Kept in the log for debugging and for later alias-plan analysis.
    """

    op: str
    phase: str
    shape: tuple


@dataclass
class PhaseBoundary:
    """An enter/exit marker of an accounting phase (P1.3).

    ``order`` draws from the SAME global sequence as alloc ids and free
    orders, so boundaries interleave with the event stream in true
    occurrence order. ``occurrence`` numbers repeated visits of the same
    phase name (microbatch loops) so consumers can keep every interval.
    """

    order: int
    kind: str  # "enter" | "exit"
    phase: str
    occurrence: int
