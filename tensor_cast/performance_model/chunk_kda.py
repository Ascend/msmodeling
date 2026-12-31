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

"""Work and materialized edges of the three-stage chunk KDA algorithm.

Reference: flashserve/flash-linear-attention-npu at fc0bc08ec64e244027934046fb257ff7245d2b13,
fla/ops/ascendc/kda/chunk_kda_fwd/op_kernel/arch35.
Counts GM traffic only (on-chip copies excluded; H per chunk, solve scratch reused).
"""

from dataclasses import dataclass, field

import torch

from .cost_utils import l2norm_ops


@dataclass
class KDAStage:
    mma_ops: int = 0
    fp32_mma_ops: int = 0
    fp32_gp_ops: int = 0
    read_bytes: int = 0
    write_bytes: int = 0
    components: dict[str, "KDAStage"] = field(default_factory=dict)

    def add_work(self, other):
        self.mma_ops += other.mma_ops
        self.fp32_mma_ops += other.fp32_mma_ops
        self.fp32_gp_ops += other.fp32_gp_ops
        self.read_bytes += other.read_bytes
        self.write_bytes += other.write_bytes

    @property
    def traffic_bytes(self):
        return self.read_bytes + self.write_bytes


def _solve_stage_cost(chunk_size, diagonal, safe_gate, cur_t):
    """Return ``(mma_ops, read_bytes, write_bytes, gp_ops)`` for one chunk solve."""
    mma = read = write = 0
    # Both gates run the full-chunk merge: two IEEE-FP32 Cube products per merge.
    block = diagonal * 2
    while block <= chunk_size:
        half = block // 2
        products = 2 * (chunk_size // block)
        mma += products * 2 * half**3
        read += products * 2 * half**2 * 4
        write += products * half**2 * 4
        block *= 2
    if safe_gate:
        valid_rows = sum(max(min(cur_t - block, diagonal) - 2, 0) for block in range(0, chunk_size, diagonal))
        gp = valid_rows * 2 * diagonal**2
    elif cur_t == chunk_size:
        products = (chunk_size // diagonal) * 6
        mma += products * 2 * diagonal**3
        read += products * 2 * diagonal**2 * 4
        write += products * diagonal**2 * 4
        gp = (chunk_size // diagonal) * 3 * diagonal**2
    else:
        gp = 0
    return mma, read, write, gp


def chunk_kda_stages(
    lengths,
    heads,
    key_dim,
    value_dim,
    dtype,
    *,
    safe_gate=True,
    chunk_size=64,
    score_block_size=16,
):
    """Count source matrix products and inter-stage GM transfers per request.

    Each length is an independent recurrent chain. Tail products and diagonal
    solves use curT, while merge scratch and H snapshots retain the chunk layout.
    """
    if chunk_size < 16 or chunk_size & (chunk_size - 1):
        raise ValueError("KDA chunk_size must be a power of two, at least the solve block size (16)")
    if any(length < 0 for length in lengths):
        raise ValueError("KDA request lengths must be non-negative")
    if score_block_size <= 0:
        raise ValueError("KDA score_block_size must be positive")
    element_bytes = torch.empty((), dtype=dtype).element_size()
    prepare_math = KDAStage()
    solve = KDAStage()
    wu_recompute = KDAStage()
    forward = KDAStage()
    final = KDAStage()
    diagonal = 16

    def score_pairs(size):
        active_subchunks = (size + score_block_size - 1) // score_block_size
        return score_block_size * sum(
            min(chunk_size, (subchunk + 1) * score_block_size) for subchunk in range(active_subchunks)
        )

    solve_full = _solve_stage_cost(chunk_size, diagonal, safe_gate, chunk_size)

    for length in lengths:
        if not length:
            continue
        chunks = (length + chunk_size - 1) // chunk_size
        full_chunks, tail = divmod(length, chunk_size)
        solve_tail = _solve_stage_cost(chunk_size, diagonal, safe_gate, tail) if tail else (0, 0, 0, 0)
        solve_costs = tuple(heads * (full_chunks * full + tail_c) for full, tail_c in zip(solve_full, solve_tail))
        solve.fp32_mma_ops += solve_costs[0]
        solve.fp32_gp_ops += solve_costs[3]
        solve.read_bytes += solve_costs[1]
        solve.write_bytes += solve_costs[2]
        rows = heads * length
        valid_rows = heads * length
        pairs = heads * (full_chunks * chunk_size**2 + tail**2)
        computed_score_pairs = heads * (full_chunks * score_pairs(chunk_size) + score_pairs(tail))
        chunk_heads = heads * chunks
        k_bytes = rows * key_dim * element_bytes
        v_bytes = rows * value_dim * element_bytes
        gate_bytes = rows * key_dim * 4
        matrix_bytes = rows * chunk_size * 4
        h_bytes = chunk_heads * key_dim * value_dim * element_bytes
        state_bytes = heads * key_dim * value_dim * 4

        prepare_math.mma_ops += 4 * computed_score_pairs * key_dim
        prepare_math.fp32_gp_ops += (
            2 * l2norm_ops(valid_rows, key_dim)
            + rows * key_dim  # gate prefix scan
            + rows * key_dim * 10  # exp/scaling Qg, Kg, beta*K^- RHS
            + rows * value_dim  # beta*V RHS
            + 6 * pairs  # masks, beta, identity/sign preparation
        )
        prepare_math.read_bytes += 2 * k_bytes + v_bytes + gate_bytes + valid_rows * 4
        prepare_math.write_bytes += gate_bytes + 3 * k_bytes + v_bytes + 2 * matrix_bytes

        wu_recompute.mma_ops += 2 * pairs * (key_dim + value_dim)
        wu_recompute.fp32_gp_ops += rows * key_dim  # W rescaling
        wu_recompute.read_bytes += 2 * matrix_bytes + k_bytes + v_bytes + gate_bytes
        wu_recompute.write_bytes += rows * key_dim * 4 + k_bytes + v_bytes
        wu_recompute.read_bytes += rows * key_dim * 4

        forward.mma_ops += 4 * rows * key_dim * value_dim
        forward.fp32_gp_ops += rows * value_dim + chunk_heads * (2 * key_dim * value_dim + key_dim)
        forward.read_bytes += 2 * k_bytes + v_bytes + chunk_heads * key_dim * 4 + state_bytes + h_bytes
        forward.write_bytes += h_bytes + v_bytes + state_bytes
        forward.read_bytes += rows * value_dim * 4 + k_bytes + v_bytes + chunk_heads * key_dim * value_dim * 4
        forward.write_bytes += rows * value_dim * 4 + k_bytes + chunk_heads * key_dim * value_dim * 4

        final.mma_ops += 2 * rows * key_dim * value_dim + 2 * pairs * value_dim
        final.fp32_gp_ops += valid_rows * value_dim
        final.read_bytes += k_bytes + h_bytes + matrix_bytes + v_bytes + 2 * rows * value_dim * 4
        final.write_bytes += 2 * rows * value_dim * 4 + valid_rows * value_dim * element_bytes
    prepare = KDAStage(components={"solve": solve, "prepare_math": prepare_math, "wu_recompute": wu_recompute})
    prepare.add_work(solve)
    prepare.add_work(prepare_math)
    prepare.add_work(wu_recompute)
    return {"prepare": prepare, "fwd_h": forward, "finalize": final}
