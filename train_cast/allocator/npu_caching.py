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

"""Caching-allocator replay simulator (dual metric: allocated / reserved).

Semantics follow the public caching-allocator model used by torch (and,
with the same structure, by open-source torch_npu): allocations are served
from per-pool free lists via best-fit; a miss carves a new segment (rounded
to the pool's segment size) from the device; frees return blocks to the free
list and coalesce with same-segment neighbours; fully-free segments stay
cached (reserved) unless released explicitly. The difference between the
sum of live tensors and the metric the real device reports is exactly the
segment rounding / fragmentation this layer models.

The free index uses O(1) address-neighbour coalescing plus size-bucketed
best-fit (bisect over sorted free sizes, any block within the smallest
fitting size bucket). Semantics are identical to the naive list scan --
the allocated metric is invariant to which equally-sized block serves a
request, so peaks match the list version bit-for-bit -- while the full
42-layer replay (multi-million events) stays linearithmic instead of
quadratic (2026-11-04 profile: the list rebuild inside every free used to
cost 90% of the 42L wall clock).

Pool parameters (segment sizes, granularity, large-allocation threshold) are
constructor arguments: device profiles provide the concrete values, and the
self-calibration workflow refines them per device.
"""

from __future__ import annotations

from bisect import bisect_left, insort
from dataclasses import dataclass
from heapq import heapify, merge as _heap_merge, heappop, heappush

_MIB = 1024 * 1024


def _round_up(value: int, granularity: int) -> int:
    if value <= 0:
        return granularity
    return ((value + granularity - 1) // granularity) * granularity


class _Block:
    """A serving unit within a segment; ``size`` absorbs sub-granularity remainders."""

    __slots__ = ("address", "is_free", "segment", "size")

    def __init__(self, address: int, size: int, segment: _Segment):
        self.address = address
        self.size = size
        self.segment = segment
        self.is_free = False

    def __repr__(self) -> str:  # debugging aid; exercised once by the regression suite
        return f"_Block(addr={self.address}, size={self.size}, free={self.is_free})"


class _Segment:
    __slots__ = ("address", "free_bytes", "pool_name", "total_bytes")

    def __init__(self, address: int, total_bytes: int, pool_name: str):
        self.address = address
        self.total_bytes = total_bytes
        self.free_bytes = total_bytes
        self.pool_name = pool_name


@dataclass
class AllocatorReport:
    """Dual-metric outcome of replaying an event stream."""

    peak_allocated: int = 0
    peak_reserved: int = 0
    final_allocated: int = 0
    final_reserved: int = 0
    segment_count: int = 0
    cached_free_bytes: int = 0
    alloc_count: int = 0
    free_count: int = 0
    ## Free events whose alloc id had no live block (duplicate free, wrong
    ## pair id, or a free sequenced before its alloc). Counted separately so
    ## stream anomalies stay visible instead of being silently swallowed
    ## (review: jia_ya_nan & yuyinkai1, !1240).
    skipped_free_count: int = 0


class _PoolState:
    """Free-block index: O(1) address neighbours + size-bucketed best-fit."""

    __slots__ = ("_by_addr", "_by_end", "_by_size", "_heaps", "_sizes", "pool_name", "segment_bytes")

    def __init__(self, segment_bytes: int, pool_name: str):
        self.segment_bytes = segment_bytes
        self.pool_name = pool_name
        self._by_addr: dict[int, _Block] = {}
        self._by_end: dict[int, _Block] = {}
        # size -> {address: block}. An address-keyed dict (NOT a set of
        # blocks): set iteration order depends on object identity, so
        # ``bucket.pop()`` picked whichever equal-size block happened to sit
        # at the lower memory address of the Python heap -- the fixed-input
        # 40 MiB reserved variance codex measured came from exactly that
        # (p12-acceptance-20261110).
        self._by_size: dict[int, dict[int, _Block]] = {}
        # size -> min-heap of addresses, mirroring _by_size buckets with lazy
        # deletion: remove_free drops only the authoritative dict entry, and
        # take_best pops stale heap heads until it finds a live address.
        # ``min(bucket)`` used to scan the whole bucket per allocation
        # (review: hepeixian, !1240 -- 256 equal-size blocks cost 32,896
        # comparisons on re-allocation, 4x for 512).
        self._heaps: dict[int, list[int]] = {}
        self._sizes: list[int] = []  # sorted unique free sizes

    def add_free(self, block: _Block) -> None:
        self._by_addr[block.address] = block
        # codex P3-G0 counterexample 2: the left-neighbour lookup must be
        # EXACT -- an end-address index finds a differently-sized left
        # neighbour that a start-address probe at (addr - own size) misses
        self._by_end[block.address + block.size] = block
        bucket = self._by_size.get(block.size)
        if bucket is None:
            self._by_size[block.size] = {block.address: block}
            self._heaps[block.size] = [block.address]
            insort(self._sizes, block.size)
        else:
            bucket[block.address] = block
            heappush(self._heaps[block.size], block.address)
            self._compact_heap_if_needed(block.size, bucket)

    def _compact_heap_if_needed(self, size: int, bucket: dict[int, _Block]) -> None:
        """Rebuild a size bucket's lazy-deletion heap from its authoritative
        addresses once the heap carries more than twice the live entries.

        Compaction must run on BOTH ends: pushes grow the heap, but a
        bucket that only sheds addresses (blocks coalescing into larger
        sizes, never re-pushed at this size) also strands stale entries at
        the historical high-water mark (reviews: jia_ya_nan & atomgit-bot &
        tt0cool, !1240/!1254).
        """
        heap = self._heaps.get(size)
        if heap is not None and len(heap) > 2 * len(bucket) + 8:
            heap[:] = bucket
            heapify(heap)

    def remove_free(self, block: _Block) -> None:
        self._discard(block)

    def _discard(self, block: _Block, bucket: dict[int, _Block] | None = None, idx: int | None = None) -> None:
        """Drop ``block`` from every index; destroy an emptied size bucket.

        The single detach path shared by ``remove_free`` and ``take_best``:
        both used to carry their own copy of the pops, and the two copies
        had already drifted (bisect re-probe with bounds check in one,
        a trusted loop index in the other) -- any future index change must
        land in exactly one place (review: h7star, !1240).
        """
        self._by_addr.pop(block.address, None)
        self._by_end.pop(block.address + block.size, None)
        if bucket is None:
            bucket = self._by_size.get(block.size)
        if bucket is None:
            return
        # Lazy heap deletion: the authoritative bucket drops the address
        # now; the heap entry is discarded when it surfaces at the head.
        bucket.pop(block.address, None)
        if bucket:
            self._compact_heap_if_needed(block.size, bucket)
            return
        del self._by_size[block.size]
        self._heaps.pop(block.size, None)
        if idx is None:
            idx = bisect_left(self._sizes, block.size)
        if idx < len(self._sizes) and self._sizes[idx] == block.size:
            self._sizes.pop(idx)

    def take_best(self, rounded: int) -> _Block | None:
        """Pop the LOWEST-ADDRESS block of the smallest free size >= ``rounded``.

        The address tie-break makes equal-size candidates deterministic and
        mirrors the physical best-fit allocators' lowest-address preference.
        """
        idx = bisect_left(self._sizes, rounded)
        if idx == len(self._sizes):
            return None
        size = self._sizes[idx]
        bucket = self._by_size[size]
        heap = self._heaps[size]
        while heap and heap[0] not in bucket:
            heappop(heap)  # discard lazily-deleted addresses
        address = heappop(heap)
        block = bucket.pop(address)
        self._discard(block, bucket=bucket, idx=idx)
        return block

    def drop_segment(self, segment: _Segment) -> None:
        for block in [b for b in self._by_addr.values() if b.segment is segment]:
            self.remove_free(block)


class NpuCachingAllocatorSim:
    """Best-fit two-pool caching allocator replay over (alloc, free) events."""

    def __init__(
        self,
        *,
        granularity_bytes: int = 512,
        small_segment_bytes: int = 2 * _MIB,
        large_segment_bytes: int = 20 * _MIB,
        large_alloc_threshold_bytes: int = 1 * _MIB,
        release_cached_segments: bool = False,
    ) -> None:
        # Fail at construction, not mid-replay with a confusing ZeroDivision
        # or negative-size bookkeeping (review: jia_ya_nan, !1240). Reject
        # floats and bools as well: 512.5 would leak into the address index
        # and the reports as a half-byte, and True is an int subclass but
        # not a byte count (review: tt0cool, !1254).
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in (
                granularity_bytes,
                small_segment_bytes,
                large_segment_bytes,
                large_alloc_threshold_bytes,
            )
        ):
            raise ValueError("allocator geometry must use positive integer byte counts")
        self.granularity = granularity_bytes
        self.large_alloc_threshold = large_alloc_threshold_bytes
        self.release_cached_segments = release_cached_segments
        self._pools: dict[str, _PoolState] = {
            "small": _PoolState(segment_bytes=small_segment_bytes, pool_name="small"),
            "large": _PoolState(segment_bytes=large_segment_bytes, pool_name="large"),
        }
        self._segments: list[_Segment] = []
        self._next_address = 0
        self._live: dict[int, _Block] = {}  # tag -> block
        self.current_allocated = 0
        self.current_reserved = 0
        self.peak_allocated = 0
        self.peak_reserved = 0

    # ---------------------------------------------------------------- metrics
    @property
    def segment_count(self) -> int:
        return len(self._segments)

    def check_invariants(self) -> None:
        """codex P3-G0: the partition/occupancy invariants, checked hard.

        (1) per segment: live + free == total (the conservation the
        review's counterexample 1 broke -- a reused block left its bytes
        on both sides of the ledger);
        (2) every free block sits in its segment's pool with BOTH indexes
        (start address and end address) naming the same block;
        (3) the size buckets hold exactly the free blocks the address
        index holds, at the addresses they claim;
        (4) the global scalars agree with the per-block/segment sums;
        (5) no two free blocks of one segment overlap or interleave
        (each pair sorted by address is contiguous and disjoint).
        Raises AssertionError on any violation.
        """
        live_bytes: dict[int, int] = {}
        for block in self._live.values():
            live_bytes[id(block.segment)] = live_bytes.get(id(block.segment), 0) + block.size
        for segment in self._segments:
            live = live_bytes.get(id(segment), 0)
            assert live + segment.free_bytes == segment.total_bytes, (
                f"segment {segment.address}: live {live} + free {segment.free_bytes} != total {segment.total_bytes}"
            )
            assert 0 <= segment.free_bytes <= segment.total_bytes
        for pool in self._pools.values():
            for block in pool._by_addr.values():
                assert block.is_free
                assert pool._by_end.get(block.address + block.size) is block
                assert pool._by_size.get(block.size, {}).get(block.address) is block
            for block in pool._by_end.values():
                assert pool._by_addr.get(block.address) is block
            bucket_total = sum(len(bucket) for bucket in pool._by_size.values())
            assert bucket_total == len(pool._by_addr), (
                f"pool {pool.pool_name}: size buckets hold {bucket_total} "
                f"blocks, address index holds {len(pool._by_addr)}"
            )
            assert sorted(pool._sizes) == sorted(pool._by_size)
            by_segment: dict[int, list[_Block]] = {}
            for block in pool._by_addr.values():
                by_segment.setdefault(id(block.segment), []).append(block)
            for blocks in by_segment.values():
                blocks.sort(key=lambda b: b.address)
                for first, second in zip(blocks, blocks[1:]):
                    assert first.address + first.size <= second.address, (
                        f"free blocks overlap/interleave in one segment: "
                        f"{first.address}+{first.size} > {second.address}"
                    )
        assert self.current_allocated == sum(block.size for block in self._live.values()), (
            f"current_allocated {self.current_allocated} != live sum {sum(block.size for block in self._live.values())}"
        )
        assert self.current_reserved == sum(segment.total_bytes for segment in self._segments)

    # ---------------------------------------------------------------- malloc / free
    def malloc(self, size_bytes: int, tag: int) -> _Block:
        # A reused tag before its free would silently orphan the first block:
        # ``self._live[tag]`` overwrote the old registration, so the block
        # could never be freed again and ``check_invariants`` failed on the
        # scalar ledger (review: hepeixian, !1240).
        if tag in self._live:
            raise ValueError(f"tag {tag} is already live; free it before allocating again with the same tag")
        rounded = _round_up(size_bytes, self.granularity)
        # Pool split mirrors torch's get_pool: size <= kSmallSize (1 MiB)
        # stays in the small pool -- an exactly-threshold request used to
        # fall through to the 20 MiB large segments (review: ChenHuiwen,
        # !1254).
        pool_name = "large" if rounded > self.large_alloc_threshold else "small"
        pool = self._pools[pool_name]
        block = pool.take_best(rounded)
        if block is None:
            block = self._new_segment_block(pool, rounded)
        else:
            self._split_if_profitable(block, rounded, pool)
            # codex P3-G0 counterexample 1: a reused free block leaves
            # its segment -- the accounted free space must LEAVE with it
            # (take_best only pops the indexes, never the bookkeeping)
            block.segment.free_bytes -= block.size
        block.is_free = False
        self._live[tag] = block
        self.current_allocated += block.size
        self.peak_allocated = max(self.peak_allocated, self.current_allocated)
        self.peak_reserved = max(self.peak_reserved, self.current_reserved)
        return block

    def free(self, tag: int) -> bool:
        """Release the block registered under ``tag``.

        Returns True when a live block was released; False when the tag had
        no live block (unknown, already freed, or freed before its alloc --
        the caller decides whether that is an error). The explicit return
        keeps replay accounting honest: an unpaired free no longer silently
        vanishes while ``free_count`` still counts it (review: jia_ya_nan &
        yuyinkai1, !1240).
        """
        block = self._live.pop(tag, None)
        if block is None:
            return False
        self.current_allocated -= block.size
        block.is_free = True
        block.segment.free_bytes += block.size
        self._coalesce(block)
        if block.segment.free_bytes == block.segment.total_bytes and self.release_cached_segments:
            self._remove_segment(block.segment)
        return True

    # ---------------------------------------------------------------- replay
    def replay(self, alloc_events, free_events) -> AllocatorReport:
        """Replay tracker events in global occurrence order.

        ``alloc_events`` items need ``event_id``/``size_bytes``; ``free_events``
        items need ``order``/``alloc_event_id`` (see tracker.events). Sorting
        compares the two keys directly, so they MUST live in one shared global
        monotonic sequence: ``AllocEvent.event_id`` is the allocation's
        position in that sequence (and the ``free`` pair id), never a local
        per-alloc counter. Mixing the two number spaces reorders allocs
        ahead of their frees and inflates peaks (review: minghang_c, !1240).

        Memory: when each sequence arrives already ascending on the shared
        key (the tracker-exported case), the two streams are merged lazily
        with ``heapq.merge`` and no interleaved copy is materialized --
        a million-event replay only pays O(1) working memory instead of
        an extra ~70+ B per event for tuples and list slots (review:
        h7star, !1240). Unsorted input falls back to an explicit sort of
        lightweight (key, kind, index) tuples and indexes back into the
        original sequences.
        """

        def _ascending(stream, key):
            previous = None
            for event in stream:
                current = key(event)
                if previous is not None and current < previous:
                    return False
                previous = current
            return True

        allocs = alloc_events if isinstance(alloc_events, list) else list(alloc_events)
        frees = free_events if isinstance(free_events, list) else list(free_events)
        if _ascending(allocs, lambda e: e.event_id) and _ascending(frees, lambda e: e.order):
            merged = _heap_merge(
                ((event.event_id, "a", event) for event in allocs),
                ((event.order, "f", event) for event in frees),
                key=lambda item: item[0],
            )
        else:
            indexed = [(event.event_id, "a", i) for i, event in enumerate(allocs)]
            indexed += [(event.order, "f", i) for i, event in enumerate(frees)]
            indexed.sort(key=lambda item: item[0])
            merged = ((key, kind, (allocs if kind == "a" else frees)[i]) for key, kind, i in indexed)

        alloc_count = free_count = skipped_free_count = 0
        for _, kind, event in merged:
            if kind == "a":
                self.malloc(event.size_bytes, tag=event.event_id)
                alloc_count += 1
            elif self.free(tag=event.alloc_event_id):
                free_count += 1
            else:
                skipped_free_count += 1
        cached = sum(segment.free_bytes for segment in self._segments)
        return AllocatorReport(
            peak_allocated=self.peak_allocated,
            peak_reserved=self.peak_reserved,
            final_allocated=self.current_allocated,
            final_reserved=self.current_reserved,
            segment_count=self.segment_count,
            cached_free_bytes=cached,
            alloc_count=alloc_count,
            free_count=free_count,
            skipped_free_count=skipped_free_count,
        )

    # ---------------------------------------------------------------- internals
    def _split_if_profitable(self, block: _Block, rounded: int, pool: _PoolState) -> None:
        remainder = block.size - rounded
        if self._tail_is_splittable(pool, remainder):
            tail = _Block(block.address + rounded, remainder, block.segment)
            tail.is_free = True
            pool.add_free(tail)
            block.size = rounded
        # remainders below the pool's split threshold stay absorbed in
        # block.size (fragmentation)

    def _tail_is_splittable(self, pool: _PoolState, remainder: int) -> bool:
        """Small pool keeps the granularity split; the large pool only
        splits a remainder strictly larger than the large-allocation
        threshold, as torch does (remaining > kSmallSize) -- a 0.5 MiB tail
        carved off a 19.5 MiB request would be unusable by either pool
        (review: ChenHuiwen, !1254).
        """
        if pool.pool_name == "small":
            return remainder >= self.granularity
        return remainder > self.large_alloc_threshold

    def _segment_bytes_for(self, pool: _PoolState, rounded: int) -> int:
        """Segment size per torch's get_allocation_size, parameterized:

        - small pool: the pool's segment size (2 MiB at defaults);
        - large pool below min-large (half the large segment size, 10 MiB
          at defaults): the large segment size (20 MiB);
        - large pool at/above min-large: rounded up to the large rounding
          quantum (a tenth of the large segment size, 2 MiB at defaults) --
          12 MiB -> 12 MiB, 21 MiB -> 22 MiB (review: ChenHuiwen, !1254).

        The rounding quantum itself aligns UP to the granularity: a
        non-multiple quantum (segment 19968 / 10 = 1996 with granularity
        512) carved 11976-B segments whose 200-B tail cleared the split
        threshold, entered the free index, and could never serve any
        512-aligned request -- an unreusable dead block per allocation
        (review: minghang_c, !1254).
        """
        if pool.pool_name == "small" or rounded < pool.segment_bytes // 2:
            return _round_up(max(rounded, pool.segment_bytes), self.granularity)
        round_large = _round_up(max(pool.segment_bytes // 10, self.granularity), self.granularity)
        return _round_up(rounded, round_large)

    def _new_segment_block(self, pool: _PoolState, rounded: int) -> _Block:
        segment_bytes = self._segment_bytes_for(pool, rounded)
        segment = _Segment(self._next_address, segment_bytes, pool_name=pool.pool_name)
        self._next_address += segment_bytes
        self._segments.append(segment)
        self.current_reserved += segment_bytes
        self.peak_reserved = max(self.peak_reserved, self.current_reserved)
        # Carve the WHOLE segment first and reuse the split logic: when the
        # large pool's remainder does not exceed its split threshold the
        # block keeps the whole segment (torch charges the full segment to
        # the allocation), so no free bookkeeping without a free block, and
        # a freed whole-segment block can serve the next same-size request
        # without a new segment (review: tt0cool, !1254).
        block = _Block(segment.address, segment.total_bytes, segment)
        self._split_if_profitable(block, rounded, pool)
        segment.free_bytes = segment.total_bytes - block.size
        return block

    def _coalesce(self, block: _Block) -> None:
        """Merge the freed block with adjacent free blocks of the same segment.

        O(1) exact-neighbour lookup on BOTH sides: the right neighbour by
        its start address, the left neighbour by its END address (the
        codex P3-G0 counterexample: probing (addr - own size) only finds
        a left neighbour whose size happens to equal ours -- a
        differently-sized left neighbour silently stayed split). Pool
        membership follows the segment (segments are carved per pool), so
        the merged block re-enters its segment's pool free index even
        when its size crosses the large-allocation threshold.
        """
        pool = self._pools[block.segment.pool_name]
        left = pool._by_end.get(block.address)
        if left is not None and left.segment is block.segment:
            pool.remove_free(left)
            block = _Block(left.address, left.size + block.size, block.segment)
        right = pool._by_addr.get(block.address + block.size)
        if right is not None and right.segment is block.segment:
            pool.remove_free(right)
            block = _Block(block.address, block.size + right.size, block.segment)
        block.is_free = True
        pool.add_free(block)

    def _remove_segment(self, segment: _Segment) -> None:
        for pool in self._pools.values():
            pool.drop_segment(segment)
        self._segments.remove(segment)
        self.current_reserved -= segment.total_bytes
