# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You should not use this software except in the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
"""P3 G0: the allocator base and the partition/occupancy invariants.

The two P2-exit-review counterexamples: (1) a reused free block must LEAVE
its bytes on the segment ledger (take_best popped the indexes but never the
bookkeeping); (2) a DIFFERENTLY-SIZED left neighbour must merge (the
address probe at addr - own size misses it). The invariants hold hard:
per-segment live + free == total, both address indexes agree, the size
buckets hold exactly the free blocks, and the scalars close.
"""

import pytest

from train_cast.allocator.npu_caching import NpuCachingAllocatorSim

_KIB = 1024
_MIB = 1024 * 1024


def _tiny(**overrides):
    kwargs = dict(
        granularity_bytes=1,
        small_segment_bytes=16,
        large_segment_bytes=16,
        large_alloc_threshold_bytes=100,
    )
    kwargs.update(overrides)
    return NpuCachingAllocatorSim(**kwargs)


def test_g0_reused_block_leaves_its_bytes_on_the_segment():
    """Counterexample 1 (the review's exact probe): after malloc(4)/free/
    malloc(8) the 16-B segment holds live 8 + free 8, and the invariants
    close (the reused block used to leave free_bytes at 16).
    """
    a = _tiny()
    a.malloc(4, 1)
    a.free(1)
    a.malloc(8, 2)
    assert (a.current_allocated, a.current_reserved) == (8, 16)
    assert a._segments[0].free_bytes == 8
    a.check_invariants()


def test_g0_differently_sized_left_neighbour_merges():
    """Counterexample 2 (the review's exact probe): 4+8+4 fills a 16-B
    segment; freeing the 4 and then the 8 coalesces to ONE 12-B block
    (the address probe at addr - own size missed the differently-sized
    left neighbour and left [(0,4),(4,8)]).
    """
    b = _tiny()
    b.malloc(4, 1)
    b.malloc(8, 2)
    b.malloc(4, 3)
    b.free(1)
    b.free(2)
    free = sorted((block.address, block.size) for block in b._pools["small"]._by_addr.values())
    assert free == [(0, 12)]
    b.check_invariants()


def test_g0_bidirectional_merge_and_multi_segment_growth():
    """Free in the middle first, then both sides: the three blocks chain
    into ONE whole-segment block; a request the freed hole cannot serve
    grows the reserved line with a NEW segment.
    """
    a = _tiny()
    a.malloc(4, 1)
    a.malloc(4, 2)
    a.malloc(4, 3)
    a.free(2)  # hole in the middle
    a.check_invariants()
    a.free(1)  # left merges with the middle hole
    a.check_invariants()
    a.free(3)  # right merges with the left+middle hole -> the whole segment
    free = [(block.address, block.size) for block in a._pools["small"]._by_addr.values()]
    assert free == [(0, 16)]
    assert a._segments[0].free_bytes == 16
    a.malloc(20, 4)  # bigger than the 16-B segment -> a NEW segment
    assert a.current_reserved == 16 + 20
    assert a.segment_count == 2
    a.check_invariants()


def test_g0_right_side_merge_of_a_different_size():
    """The mirror counterexample: the RIGHT neighbour of a different size
    merges too (the right probe already keyed by start address).
    """
    a = _tiny()
    a.malloc(8, 1)
    a.malloc(4, 2)
    a.malloc(4, 3)
    a.free(1)
    a.free(2)
    free = sorted((block.address, block.size) for block in a._pools["small"]._by_addr.values())
    assert free == [(0, 12)]
    a.check_invariants()


def test_g0_split_and_reuse_round_trip_conserves():
    """A big free block splits on reuse; the remainder re-enters the free
    index and closes the conservation on every step.
    """
    a = _tiny()
    a.malloc(16, 1)
    a.free(1)
    a.malloc(10, 2)
    assert a._segments[0].free_bytes == 6
    a.check_invariants()
    a.malloc(6, 3)
    assert a._segments[0].free_bytes == 0
    a.check_invariants()
    a.free(2)
    assert a._segments[0].free_bytes == 10
    a.check_invariants()


def test_g0_two_pools_never_cross_reuse():
    """A large-pool request never reuses a small-pool free block even when
    the sizes would fit -- the pools partition the address space.
    """
    a = _tiny(small_segment_bytes=16, large_segment_bytes=32)
    a.malloc(4, 1)  # small pool (below threshold 100)
    a.free(1)
    a.malloc(100, 2)  # large pool -> its own 32-B segment, never the small free block
    assert a.segment_count == 2
    assert a._pools["small"]._by_addr  # the small free block is still there
    a.check_invariants()


def test_g0_cached_release_removes_fully_free_segments():
    """With release_cached_segments a fully-free segment leaves the
    reserved line; without the flag it stays cached.
    """
    a = _tiny(release_cached_segments=True)
    a.malloc(4, 1)
    a.free(1)
    assert a.segment_count == 0
    assert a.current_reserved == 0
    a.check_invariants()
    b = _tiny()  # default: cached segments stay
    b.malloc(4, 1)
    b.free(1)
    assert b.segment_count == 1
    assert b.current_reserved == 16
    b.check_invariants()


def test_g0_determinism_under_repeated_replay():
    """The same event stream replays to identical metrics across runs
    (lowest-address tie-break is deterministic).
    """

    class _E:
        def __init__(self, order, size):
            self.event_id = order
            self.size_bytes = size

    class _F:
        def __init__(self, order, tag):
            self.order = order
            self.alloc_event_id = tag

    # a hand-rolled interleaved stream: five allocs, frees of 1 and 2 between
    # the allocs, then the rest -- the exact order matters. Every alloc's
    # ``event_id`` IS its global-sequence position, and each free's
    # ``alloc_event_id`` points at that position -- one shared number space
    # for both sorting and pair-up (the replay contract; review: minghang_c,
    # !1240). Local per-alloc ids would interleave wrongly and inflate the
    # peak.
    timeline = [
        ("a", 4, None),
        ("a", 8, None),
        ("f", None, 1),
        ("a", 4, None),
        ("f", None, 2),
        ("a", 6, None),
        ("f", None, 4),
        ("a", 12, None),
        ("f", None, 6),
        ("f", None, 8),
    ]
    allocs: list = []
    frees: list = []
    order = 0
    for kind, size, freed_id in timeline:
        order += 1
        if kind == "a":
            allocs.append(_E(order, size))
        else:
            frees.append(_F(order, freed_id))

    def run_once():
        sim = NpuCachingAllocatorSim(
            granularity_bytes=1,
            small_segment_bytes=16,
            large_segment_bytes=16,
            large_alloc_threshold_bytes=100,
        )
        sim.replay(allocs, frees)
        sim.check_invariants()
        return sim

    first = run_once()
    # expected peaks by hand over the true interleaved order:
    # 4 -> 12 -> (free 4) 8 -> 12 -> (free 8) 4 -> 10 -> (free 4) 6
    # -> 18 (second segment) -> (free 6) 12 -> (free 12) 0
    assert first.peak_allocated == 18
    assert first.current_allocated == 0
    assert first.peak_reserved == 32
    for _ in range(3):
        again = run_once()
        assert (again.peak_allocated, again.peak_reserved, again.current_reserved) == (
            first.peak_allocated,
            first.peak_reserved,
            first.current_reserved,
        )


def test_g0_duplicate_tag_malloc_raises():
    """A reused tag before its free would orphan the first block and break
    the scalar ledger (review: hepeixian, !1240); malloc now refuses it,
    and the tag is allocatable again once freed.
    """
    a = _tiny()
    a.malloc(512, tag=1)
    with pytest.raises(ValueError, match="already live"):
        a.malloc(1024, tag=1)
    a.check_invariants()
    a.free(1)
    a.check_invariants()
    reused = a.malloc(1024, tag=1)  # the tag is fine to reuse after free
    assert reused.size == 1024
    a.check_invariants()


def test_g0_many_equal_size_blocks_reallocate_in_address_order():
    """The equal-size bucket keeps lowest-address preference and correct
    reuse when many same-size free blocks exist (review: hepeixian, !1240 --
    ``min(bucket)`` scanned the whole bucket per allocation; the size-heap
    must not change the tie-break behavior).
    """
    sim = NpuCachingAllocatorSim(
        granularity_bytes=1,
        small_segment_bytes=4096,
        large_segment_bytes=4096,
        large_alloc_threshold_bytes=100000,
    )
    for i in range(256):
        sim.malloc(4, tag=i)
    for i in range(0, 256, 2):  # free the even slots: 128 same-size
        sim.free(tag=i)  # free blocks, none adjacent -> no coalescing
    assert sim.current_allocated == 128 * 4
    addresses = [sim.malloc(4, tag=1000 + k).address for k in range(128)]
    assert addresses == sorted(addresses)  # lowest address taken first, always
    assert sim.current_allocated == 256 * 4
    sim.check_invariants()


def test_g0_unsorted_streams_replay_matches_sorted_path():
    """Unsorted input streams take the indexed-sort fallback while sorted
    streams merge lazily via heapq.merge (review: h7star, !1240); both
    paths must replay to the same metrics.
    """

    class _E:
        def __init__(self, order, size):
            self.event_id = order
            self.size_bytes = size

    class _F:
        def __init__(self, order, tag):
            self.order = order
            self.alloc_event_id = tag

    timeline = [
        ("a", 4, None),
        ("a", 8, None),
        ("f", None, 1),
        ("a", 4, None),
        ("f", None, 2),
        ("a", 6, None),
        ("f", None, 4),
        ("a", 12, None),
        ("f", None, 6),
        ("f", None, 8),
    ]
    allocs, frees = [], []
    order = 0
    for kind, size, freed_id in timeline:
        order += 1
        if kind == "a":
            allocs.append(_E(order, size))
        else:
            frees.append(_F(order, freed_id))

    def replay_with(alloc_stream, free_stream):
        sim = NpuCachingAllocatorSim(
            granularity_bytes=1,
            small_segment_bytes=16,
            large_segment_bytes=16,
            large_alloc_threshold_bytes=100,
        )
        sim.replay(alloc_stream, free_stream)
        sim.check_invariants()
        return sim

    sorted_sim = replay_with(allocs, frees)  # heapq.merge fast path
    unsorted_sim = replay_with(allocs[::-1], frees)  # indexed-sort fallback
    assert (unsorted_sim.peak_allocated, unsorted_sim.current_allocated, unsorted_sim.peak_reserved) == (
        sorted_sim.peak_allocated,
        sorted_sim.current_allocated,
        sorted_sim.peak_reserved,
    )
    assert sorted_sim.peak_allocated == 18


def test_g0_large_rounding_aligns_to_granularity():
    """Large-allocation segment rounding aligns to the allocation
    granularity: a non-multiple rounding quantum (19968 / 10 = 1996 with
    granularity 512) used to carve 11976-B segments whose 200-B tail
    cleared the split threshold, entered the free index, and could never
    serve any 512-aligned request (review: minghang_c, !1254).
    """

    sim = NpuCachingAllocatorSim(
        granularity_bytes=512,
        small_segment_bytes=2048,
        large_segment_bytes=19968,
        large_alloc_threshold_bytes=128,
    )
    for tag in range(4):
        sim.malloc(11776, tag=tag)  # 11776 -> 6 * 2048 = 12288-B segments
    assert {segment.total_bytes for segment in sim._segments} == {12288}
    for pool in sim._pools.values():
        for size, bucket in pool._by_size.items():
            assert size >= sim.granularity
            assert size % sim.granularity == 0
            assert len(bucket) > 0  # every indexed free block is reusable
    sim.check_invariants()


def test_g0_unpaired_free_is_counted_not_swallowed():
    """``free`` returns whether it released a block; replay separates
    unpaired frees into ``skipped_free_count`` so stream anomalies stay
    visible instead of inflating ``free_count`` (review: jia_ya_nan &
    yuyinkai1, !1240).
    """

    class _E:
        def __init__(self, order, size):
            self.event_id = order
            self.size_bytes = size

    class _F:
        def __init__(self, order, tag):
            self.order = order
            self.alloc_event_id = tag

    allocs = [_E(1, 4), _E(2, 8)]
    frees = [_F(3, 1), _F(4, 99)]  # 99: unknown pair id -> skipped

    a = _tiny()
    assert a.free(1) is False  # nothing live yet
    a.malloc(4, tag=1)
    a.malloc(8, tag=2)
    assert a.free(1) is True
    assert a.free(1) is False  # already freed
    a.check_invariants()

    sim = _tiny()
    report = sim.replay(allocs, frees)
    assert report.alloc_count == 2
    assert report.free_count == 1
    assert report.skipped_free_count == 1
    assert report.final_allocated == 8  # the unpaired free released nothing
    sim.check_invariants()


def test_g0_constructor_rejects_non_positive_geometry():
    """Non-positive granularity/segment sizes/threshold fail at construction
    instead of surfacing mid-replay as ZeroDivision or negative bookkeeping
    (review: jia_ya_nan, !1240); floats and bools are rejected too so the
    byte-count contract stays literal (review: tt0cool, !1254).
    """
    with pytest.raises(ValueError, match="positive"):
        NpuCachingAllocatorSim(granularity_bytes=0)
    with pytest.raises(ValueError, match="positive"):
        NpuCachingAllocatorSim(small_segment_bytes=-16)
    with pytest.raises(ValueError, match="positive"):
        NpuCachingAllocatorSim(large_alloc_threshold_bytes=0)
    with pytest.raises(ValueError, match="integer"):
        NpuCachingAllocatorSim(granularity_bytes=512.5)
    with pytest.raises(ValueError, match="integer"):
        NpuCachingAllocatorSim(granularity_bytes=True)


def test_g0_lazy_deletion_heap_stays_bounded_under_churn():
    """Churn that removes and re-adds one address through coalesce/split
    cycles must not grow the lazy-deletion heap without bound; it rebuilds
    once the heap carries more than twice the live addresses (review:
    jia_ya_nan, !1240; guard made non-vacuous after atomgit-bot, !1254).

    Layout: the 4-byte bucket keeps TWO non-adjacent members (@0 freed,
    @32 freed, both fenced by live blocks), so removing @0 for the
    coalesce leaves the bucket non-empty -- the heap survives with a
    stale @0, and every split re-pushes the churned tail address. One
    stale entry accumulates per cycle while the bucket size stays 2.
    """
    sim = NpuCachingAllocatorSim(
        granularity_bytes=1,
        small_segment_bytes=64,
        large_segment_bytes=64,
        large_alloc_threshold_bytes=100000,
    )
    sim.malloc(4, tag=1)  # @0
    sim.malloc(12, tag=2)  # @4  <- the churned pair
    sim.malloc(4, tag=3)  # @16 fence, stays live
    sim.malloc(12, tag=4)  # @20 fence, stays live
    sim.malloc(4, tag=5)  # @32 second bucket member
    sim.malloc(4, tag=6)  # @36 fence, stays live
    sim.free(tag=1)  # 4 B @0 enters the bucket
    sim.free(tag=5)  # 4 B @32 enters the bucket -> size 2
    for _ in range(200):
        # free(tag=2) coalesces 12 B @4 with the 4 B left neighbour @0:
        # the bucket drops @0 (still holding @32, so the heap is NOT
        # destroyed and @0 goes stale); the split then re-pushes @4.
        sim.free(tag=2)
        sim.malloc(12, tag=2)
    heap = sim._pools["small"]._heaps.get(4)
    bucket = sim._pools["small"]._by_size.get(4)
    assert heap is not None and bucket is not None
    assert len(bucket) == 2
    assert len(heap) <= 2 * len(bucket) + 8
    sim.check_invariants()


def test_g0_heap_compacts_on_remove_only_churn():
    """A bucket that only SHEDS addresses (blocks coalescing into larger
    sizes, nothing re-pushed at this size) must also trigger the heap
    compaction -- the check used to live only in add_free, so a long
    merge-only trajectory left the heap at its historical high-water mark
    (reviews: tt0cool & lutean, !1254: the churn phases must be SEPARATED
    -- interleaving per-group A/C/B frees emptied the bucket between
    groups, so the earlier guard never exercised remove-side compaction).

    Phase 1 frees every group's A and C plus the survivor: the 4 B bucket
    holds 41 addresses and nothing merges (the live B blocks fence them).
    Phase 2 then frees each group's B -- A+B+C coalesce into one 16 B
    block: two 4 B removals per group, zero re-insertions, and the
    survivor keeps the bucket alive throughout.
    """
    sim = NpuCachingAllocatorSim(
        granularity_bytes=1,
        small_segment_bytes=2048,
        large_segment_bytes=2048,
        large_alloc_threshold_bytes=100000,
    )
    tag = 0
    groups = []
    for _ in range(20):
        base = tag + 1
        for size in (4, 8, 4, 8):  # [4 A][8 B][4 C][8 fence]
            tag += 1
            sim.malloc(size, tag=tag)
        groups.append(base)
    sim.malloc(4, tag=900)  # survivor, fenced by the next malloc
    sim.malloc(4, tag=901)
    # Phase 1: build the 41-address bucket (20x A + 20x C + survivor).
    for base in groups:
        sim.free(tag=base)  # A
        sim.free(tag=base + 2)  # C
    sim.free(tag=900)
    # Phase 2: merge-only removal -- B coalesces A+B+C into 16 B per group.
    for base in groups:
        sim.free(tag=base + 1)  # B
    heap = sim._pools["small"]._heaps.get(4)
    bucket = sim._pools["small"]._by_size.get(4)
    assert heap is not None and bucket is not None
    assert len(bucket) == 1  # only the survivor
    assert len(heap) <= 2 * len(bucket) + 8
    sim.check_invariants()


def test_g0_block_repr_is_a_debugging_aid():
    """_Block.__repr__ is exercised once so the new-source coverage gate
    sees the debugging-aid symbol (CI gate finding, !1254).
    """
    a = _tiny()
    block = a.malloc(4, tag=1)
    text = repr(block)
    assert "addr=" in text and "size=4" in text
    a.check_invariants()


def test_g0_torch_pool_split_and_segment_sizing():
    """Pool split and segment sizing follow torch's caching allocator: an
    exactly-1-MiB request serves from the small pool (2 MiB segment);
    large requests below 10 MiB get 20 MiB segments; at/above 10 MiB the
    segment rounds to 2 MiB multiples (12 -> 12 MiB, 21 -> 22 MiB); and a
    large remainder not exceeding 1 MiB stays absorbed in the block
    instead of splitting into a tail neither pool can serve (review:
    ChenHuiwen, !1254).
    """
    sim = NpuCachingAllocatorSim()
    sim.malloc(_MIB, tag=1)  # exactly the threshold -> small pool
    assert sim._segments[0].pool_name == "small"
    assert sim.current_reserved == 2 * _MIB
    sim.check_invariants()

    sim = NpuCachingAllocatorSim()
    sim.malloc(12 * _MIB, tag=1)  # >= 10 MiB: 2-MiB rounding, not the 20 MiB default
    assert sim.current_reserved == 12 * _MIB
    sim.check_invariants()

    sim = NpuCachingAllocatorSim()
    sim.malloc(21 * _MIB, tag=1)
    assert sim.current_reserved == 22 * _MIB
    sim.check_invariants()

    sim = NpuCachingAllocatorSim()
    request = 19 * _MIB + 512 * _KIB  # 19.5 MiB out of a 20 MiB segment
    block = sim.malloc(request, tag=1)
    assert sim.current_reserved == 20 * _MIB
    # the unsplittable 0.5 MiB tail stays charged to the block: the whole
    # segment belongs to it, so free bookkeeping matches the free blocks
    # (review: tt0cool, !1254)
    assert block.size == 20 * _MIB
    assert sim._segments[0].free_bytes == 0
    assert sum(len(v) for v in sim._pools["large"]._by_size.values()) == 0
    sim.check_invariants()
    # after the free the whole-segment block serves the NEXT 20 MiB request
    # without a new segment (the account-only 0.5 MiB tail used to strand
    # the segment: free_bytes said "empty" while no 20 MiB block existed)
    sim.free(tag=1)
    sim.malloc(20 * _MIB, tag=2)
    assert sim.segment_count == 1
    assert sim.current_reserved == 20 * _MIB
    sim.check_invariants()
