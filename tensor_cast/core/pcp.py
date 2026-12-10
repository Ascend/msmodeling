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

from typing import Optional, Sequence

import torch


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
        # The replicated paged cache is written for the whole gathered sequence.
        "pcp_slot_mapping": torch.empty(pcp_size * sum(local_query_lens), dtype=torch.long, device="meta"),
        "pcp_local_context_lens": torch.tensor(list(local_context_lens), dtype=torch.long),
    }
