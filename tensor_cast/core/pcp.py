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

"""Shared Prefill Context Parallel shape rules."""

from dataclasses import dataclass
from typing import Optional, Sequence

import torch


class UnsupportedPCPConfigurationError(ValueError):
    """An explicitly requested PCP layout cannot be modeled safely."""


@dataclass(frozen=True)
class PCPBatchLayout:
    """Logical requests and rank-major physical rows; -1 identifies padding.

    Decode requests are replicated. Prefill rows use head/tail chunks. Original
    sequence lengths and context offsets never change when physical rows pad.
    """

    query_lens: tuple[int, ...]
    seq_lens: tuple[int, ...]
    is_decode: tuple[bool, ...]
    size: int

    def __post_init__(self):
        if self.size < 1 or not (len(self.query_lens) == len(self.seq_lens) == len(self.is_decode)):
            raise ValueError("PCP requires matching request lengths, phases and a positive size")
        if any(q < 1 or s < q for q, s in zip(self.query_lens, self.seq_lens)):
            raise ValueError("PCP requires positive query lengths and seq_len >= query_len")

    @property
    def local_lens(self) -> tuple[int, ...]:
        return tuple(
            q if d else compute_pcp_local_tokens(q, self.size) for q, d in zip(self.query_lens, self.is_decode)
        )

    def rank_rows(self, rank: int) -> tuple[int, ...]:
        if not 0 <= rank < self.size:
            raise ValueError("PCP rank out of range")
        result = []
        offset = 0
        for q, local, decode in zip(self.query_lens, self.local_lens, self.is_decode):
            if decode or self.size == 1:
                positions = range(q)
            else:
                chunk = local // 2
                positions = [
                    *range(rank * chunk, (rank + 1) * chunk),
                    *range((2 * self.size - 1 - rank) * chunk, (2 * self.size - rank) * chunk),
                ]
            result.extend(offset + i if i < q else -1 for i in positions)
            offset += q
        return tuple(result)

    def restore_indices(self) -> torch.Tensor:
        # A replicated decode row appears on every rank: keep one copy.
        source = {}
        for rank in range(self.size):
            for i, row in enumerate(self.rank_rows(rank)):
                if row >= 0:
                    source.setdefault(row, rank * sum(self.local_lens) + i)
        return torch.tensor([source[i] for i in range(sum(self.query_lens))], dtype=torch.long)

    def output_indices(self) -> torch.Tensor:
        # The caller appends a zero row at this sentinel before packing.
        sentinel = sum(self.query_lens)
        return torch.tensor(
            [i if i >= 0 else sentinel for rank in range(self.size) for i in self.rank_rows(rank)], dtype=torch.long
        )

    def causal_pairs(self, rank: int, window: int | None = None) -> int:
        """Exact valid Q/K interactions, excluding padding and other ranks' Q."""
        if not 0 <= rank < self.size or (window is not None and window < 1):
            raise ValueError("invalid PCP rank or attention window")
        total = 0
        for q, seq, local, decode in zip(self.query_lens, self.seq_lens, self.local_lens, self.is_decode):
            context = seq - q
            if decode or self.size == 1:
                intervals = [(0, q)]
            else:
                chunk = local // 2
                intervals = [
                    (rank * chunk, (rank + 1) * chunk),
                    ((2 * self.size - 1 - rank) * chunk, (2 * self.size - rank) * chunk),
                ]
            for start, stop in intervals:
                start, stop = min(start, q), min(stop, q)
                if window is None:
                    split = stop
                else:
                    split = min(stop, max(start, window - context))
                n = split - start
                total += n * (context + 1) + (start + split - 1) * n // 2
                if window is not None:
                    total += (stop - split) * window
        return total

    def metadata(self) -> dict:
        return {
            "pcp_layout": self,
            "pcp_restore_idx": self.restore_indices().to("meta"),
            "pcp_output_idx": self.output_indices().to("meta"),
            "pcp_global_query_lens": torch.tensor(self.query_lens, dtype=torch.long),
            "pcp_global_seq_lens": torch.tensor(self.seq_lens, dtype=torch.long),
            "pcp_slot_mapping": torch.empty(sum(self.query_lens), dtype=torch.long, device="meta"),
        }

    def pairs_by_request(self, rank: int, window: int | None = None) -> list[int]:
        return [
            PCPBatchLayout((q,), (s,), (d,), self.size).causal_pairs(rank, window)
            for q, s, d in zip(self.query_lens, self.seq_lens, self.is_decode)
        ]

    def visible_lengths(self, rank: int, owners: int = 1, owner_rank: int = 0) -> list[int]:
        """Owner-local causal lengths for every physical local query, padding=0."""
        rows = self.rank_rows(rank)
        result = []
        offset = 0
        for query, seq, local in zip(self.query_lens, self.seq_lens, self.local_lens):
            for row in rows[len(result) : len(result) + local]:
                visible = seq - query + row - offset + 1 if row >= 0 else 0
                result.append(max(0, (visible + owners - 1 - owner_rank) // owners))
            offset += query
        return result


def gather_pcp_rows(tensor, metadata, group, dim=0):
    """Gather padded/replicated rows and restore only logical valid rows."""
    layout = getattr(metadata, "pcp_layout", None)
    if group.world_size == 1 or layout is None or all(layout.is_decode):
        return tensor
    return torch.index_select(group.all_gather(tensor, dim=dim), dim, metadata.pcp_restore_idx)


def scatter_pcp_rows(tensor, metadata, group, dim=0, reduce=False, reduce_mode="reduce_scatter"):
    """Return the owner's padded rows, with optional head-partial reduction."""
    layout = getattr(metadata, "pcp_layout", None)
    if group.world_size == 1 or layout is None:
        return tensor
    if all(layout.is_decode):
        return group.all_reduce(tensor) if reduce else tensor
    shape = list(tensor.shape)
    shape[dim] = 1
    tensor = torch.cat((tensor, tensor.new_zeros(shape)), dim=dim)
    packed = torch.index_select(tensor, dim, metadata.pcp_output_idx)
    if not reduce:
        return group.slice(packed, dim)
    if reduce_mode == "all_reduce":
        # The measured Kimi K3.1 KDA path all-reduces all rows across the PCP group
        # and restores the owner rows locally.
        return group.slice(group.all_reduce(packed), dim)
    return group.reduce_scatter(packed, dim)


def global_pcp_metadata(metadata):
    """A new logical metadata view for recurrent/whole-context consumers."""
    from dataclasses import replace

    layout = metadata.pcp_layout
    starts = [0]
    for query in layout.query_lens:
        starts.append(starts[-1] + query)
    offsets = [s - q for q, s in zip(layout.query_lens, layout.seq_lens)]
    return replace(
        metadata,
        pcp_layout=None,
        query_start_loc=torch.tensor(starts, dtype=torch.long),
        query_lens=metadata.pcp_global_query_lens,
        seq_lens=metadata.pcp_global_seq_lens,
        query_lens_values=list(layout.query_lens),
        seq_lens_values=list(layout.seq_lens),
        slot_mapping=metadata.pcp_slot_mapping,
        compressed_slot_mapping=metadata.pcp_slot_mapping,
        max_total_seq_len=max(layout.seq_lens),
        start_pos=offsets[0] if len(set(offsets)) == 1 else None,
    )


def exchange_pcp_cache_rows(cache, metadata, group):
    """Exchange packed rows produced by a fused prolog with local cache writes."""
    if getattr(metadata, "pcp_layout", None) is None or all(metadata.pcp_layout.is_decode):
        return
    cache_rows = cache.view(-1, cache.shape[-1])
    values = torch.ops.tensor_cast.sfa_c8_cache_index_select(cache_rows, metadata.slot_mapping)
    values = gather_pcp_rows(values, metadata, group)
    torch.ops.tensor_cast.siso_reshape_and_cache(values, cache, metadata.pcp_slot_mapping)


def compute_pcp_local_tokens(query_len: int, pcp_size: int) -> int:
    """Return the padded token count of one PCP head-tail pair.

    DualChunkSwap assigns chunks ``r`` and ``2*PCP-1-r`` to rank ``r``. The
    closed-form upper bound is ``2 * ceil(L / (2*PCP))``; PCP=1 is identity.
    """
    if query_len < 0:
        raise ValueError(f"query_len must be non-negative, got {query_len}")
    if pcp_size < 1:
        raise ValueError(f"pcp_size must be >= 1, got {pcp_size}")
    if pcp_size == 1:
        return query_len
    return 2 * ((query_len + 2 * pcp_size - 1) // (2 * pcp_size))


def project_pcp_request_lengths(query_len: int, seq_len: int, pcp_size: int) -> tuple[int, int]:
    """Project query/sequence lengths while preserving ``seq_len >= query_len``."""
    local_query_len = compute_pcp_local_tokens(query_len, pcp_size)
    return local_query_len, max(seq_len, local_query_len)


def project_pcp_prefill_lengths(
    query_len: int,
    seq_len: int,
    context_length: int,
    pcp_size: int,
) -> tuple[int, int, int]:
    """Project one prefill request onto the DualChunkSwap rank-local view.

    ``context_length`` carries the cached prefix (prefix-cache hits and an
    explicit ``--context-length``). It is history rather than new tokens: it is
    never token-sharded and never counted twice. Only the *new* token block is
    DualChunkSwap-projected, so the first return value is the rank-local query
    slice ``2 * ceil(query_len / (2 * PCP))``.

    The second return value stays the *global* sequence length rather than the
    rank slice: PCP keeps one replicated KV cache per rank, so attention reads
    the whole cache and the KV blocks are sized from it. The projection only
    lifts ``seq_len`` when the padded rank slice no longer fits inside it --
    ``seq_len >= context_length + local_query_len`` -- which keeps a
    single-token request at two positions instead of inventing a third. PCP=1
    is the identity.

    ``start_pos`` must therefore come from the returned ``context_length`` and
    not from ``seq_len - local_query_len``: once the query is rank-local that
    difference is padding, not the cached prefix. The uniform and varlen entries
    both go through this function, so the prefix and the padding cannot drift
    apart between them.
    """
    if context_length < 0:
        raise ValueError(f"context_length must be non-negative, got {context_length}")
    if query_len < 1:
        raise ValueError(f"PCP prefill needs at least one new token, got query_len={query_len}")
    if pcp_size < 1:
        raise ValueError(f"pcp_size must be >= 1, got {pcp_size}")
    if pcp_size == 1:
        return query_len, max(seq_len, context_length + query_len), context_length
    local_query_len = compute_pcp_local_tokens(query_len, pcp_size)
    # ``seq_len`` already contains the cached prefix and stays global (the cache
    # is replicated). Only lift it when the padded rank slice would not fit.
    projected_seq_len = max(seq_len, context_length + local_query_len)
    return local_query_len, projected_seq_len, context_length


def _pcp_chunk_size(local_tokens: int) -> int:
    """Return the per-chunk token count of one DualChunkSwap rank slice."""
    if local_tokens % 2:
        raise ValueError(f"DualChunkSwap needs an even rank-local token count, got {local_tokens}")
    return local_tokens // 2


def pcp_restore_index(local_lens: Sequence[int], pcp_size: int) -> torch.Tensor:
    """Return the row permutation that undoes DualChunkSwap after an all-gather.

    Each rank contributes ``local_lens[r]`` rows that are chunk-major
    (``[first chunk, last chunk]``), so the gathered buffer holds every rank's
    two chunks in rank order rather than in causal order. Layer blocks that must
    see the whole sequence (the KDA recurrent update, KV/Indexer cache writes)
    gather first and then apply this index to recover the natural token order.

    The result is a permutation of ``range(sum(local_lens) * pcp_size)``: entry
    ``k`` is the natural-order row that gathered row ``k`` corresponds to.
    """
    if pcp_size < 1:
        raise ValueError(f"pcp_size must be >= 1, got {pcp_size}")
    rows = []
    offset = 0
    for local_tokens in local_lens:
        chunk = _pcp_chunk_size(local_tokens)
        gathered = torch.arange(pcp_size * local_tokens)
        owner = gathered // local_tokens
        within = gathered % local_tokens
        # Chunk 0 of a rank is the sequence head, chunk 1 is the mirrored tail.
        chunk_of = torch.where(within < chunk, owner, 2 * pcp_size - 1 - owner)
        rows.append(chunk_of * chunk + within % chunk + offset)
        offset += pcp_size * local_tokens
    return torch.cat(rows) if rows else torch.empty(0, dtype=torch.long)


def pcp_output_index(local_lens: Sequence[int], pcp_size: int) -> torch.Tensor:
    """Return the row permutation that packs each rank's own rows into chunk ``r``.

    ``reduce_scatter`` keeps chunk ``r`` of the input on rank ``r``, so the
    head-sharded KDA projection must first reorder the all-gathered rows such
    that every rank's slice of the buffer is exactly the rows rank ``r`` owns.
    Entry ``k`` is the natural-order row that output row ``k`` takes.
    """
    if pcp_size < 1:
        raise ValueError(f"pcp_size must be >= 1, got {pcp_size}")
    rows = []
    offset = 0
    for local_tokens in local_lens:
        chunk = _pcp_chunk_size(local_tokens)
        per_rank = []
        for owner in range(pcp_size):
            head = chunk * owner
            tail = chunk * (2 * pcp_size - 1 - owner)
            per_rank.append(torch.arange(head, head + chunk))
            per_rank.append(torch.arange(tail, tail + chunk))
        rows.append(torch.cat(per_rank) + offset)
        offset += pcp_size * local_tokens
    return torch.cat(rows) if rows else torch.empty(0, dtype=torch.long)


def pcp_local_rows(
    local_lens: Sequence[int], pcp_size: int, rank: int, device: Optional[torch.device] = None
) -> torch.Tensor:
    """Return the natural-order rows owned by ``rank`` in its DualChunkSwap order.

    After a PCP ``all_reduce`` every rank holds the full gathered sequence in
    natural token order. A rank keeps chunk ``rank`` (the sequence head slice)
    and chunk ``2*PCP-1-rank`` (the mirrored tail slice); the returned index
    selects them so the local tensor keeps the same row order as the rank-local
    input (first chunk, then tail chunk).
    """
    if pcp_size < 1:
        raise ValueError(f"pcp_size must be >= 1, got {pcp_size}")
    if not 0 <= rank < pcp_size:
        raise ValueError(f"pcp rank must be in [0, {pcp_size}), got {rank}")
    rows = []
    offset = 0
    for local_tokens in local_lens:
        chunk = _pcp_chunk_size(local_tokens)
        head = chunk * rank
        tail = chunk * (2 * pcp_size - 1 - rank)
        rows.append(torch.arange(head, head + chunk, device=device) + offset)
        rows.append(torch.arange(tail, tail + chunk, device=device) + offset)
        offset += pcp_size * local_tokens
    return torch.cat(rows) if rows else torch.empty(0, dtype=torch.long, device=device)


def build_pcp_batch_metadata(
    local_query_lens: Sequence[int],
    local_seq_lens: Sequence[int],
    pcp_size: int,
    local_context_lens: Optional[Sequence[int]] = None,
) -> dict:
    """Return the attention-metadata payload restored-batch PCP layers consume.

    ``local_*`` are the DualChunkSwap-projected per-rank lengths and
    ``local_context_lens`` the unsharded cached prefix of each row (omitted means
    "no prefix"). Layers that all-gather the global batch need both the row
    permutations above and the padded global lengths, because their cost model
    validates that the per request breakdown adds up to the tensor token count.
    The cached prefix is history that is never gathered back, so it is carried
    through instead of being multiplied by ``pcp_size``.
    """
    if len(local_query_lens) != len(local_seq_lens):
        raise ValueError("PCP needs one sequence length per query length")
    if local_context_lens is None:
        local_context_lens = [0] * len(local_query_lens)
    if len(local_context_lens) != len(local_query_lens):
        raise ValueError("PCP needs one cached-prefix length per query length")
    global_query_lens = [pcp_size * query for query in local_query_lens]
    # The prefix is already inside ``local_seq_lens``; only the gathered rows are
    # added back, and never twice.
    global_seq_lens = [
        max(seq, context + query) for seq, context, query in zip(local_seq_lens, local_context_lens, global_query_lens)
    ]
    # Row permutations are gathered with the activation they index, so they live
    # on the meta device like ``slot_mapping`` and stay device-compatible with the
    # FakeTensor graph. The lens stay real CPU tensors because their cost models
    # materialize the per-request split with ``.tolist()``.
    return {
        "pcp_restore_idx": pcp_restore_index(local_query_lens, pcp_size).to("meta"),
        "pcp_output_idx": pcp_output_index(local_query_lens, pcp_size).to("meta"),
        "pcp_global_query_lens": torch.tensor(global_query_lens, dtype=torch.long),
        "pcp_global_seq_lens": torch.tensor(global_seq_lens, dtype=torch.long),
        "pcp_global_seq_lens_values": global_seq_lens,
        # The replicated paged cache is written for the whole gathered sequence.
        "pcp_slot_mapping": torch.empty(pcp_size * sum(local_query_lens), dtype=torch.long, device="meta"),
        "pcp_local_context_lens": torch.tensor(list(local_context_lens), dtype=torch.long),
    }
