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

import torch

from ..utils import PerfDType
from .op_invoke_info import OpInvokeInfo
from .utils import bytes_of_elements


def elementwise_sigmoid_ops(numel: int) -> int:
    return numel * 4


def elementwise_softplus_ops(numel: int) -> int:
    return numel * 4


def elementwise_silu_ops(numel: int) -> int:
    return numel * 6


def rmsnorm_ops(num_rows: int, row_width: int) -> int:
    """Return the FP32 GP estimate for RMSNorm."""
    return num_rows * row_width * 5


def l2norm_ops(num_rows: int, row_width: int) -> int:
    """Return the FP32 GP estimate for L2 normalization."""
    return num_rows * row_width * 4


def accumulate_compute_ops(
    properties: OpInvokeInfo.PerformanceProperties,
    dtype: PerfDType,
    mma_ops: int = 0,
    gp_ops: int = 0,
) -> None:
    """Add compute work to performance properties without charging extra IO."""
    if mma_ops == 0 and gp_ops == 0:
        return
    delta = OpInvokeInfo.PerformanceProperties(
        compute_ops={
            dtype: OpInvokeInfo.ComputeOps(mma_ops=mma_ops, gp_ops=gp_ops),
        }
    )
    properties.combine(delta, compute_only=True)


def byte_count(num_elements: int, dtype: torch.dtype) -> int:
    return int(bytes_of_elements(num_elements, dtype))


def mla_projection_mma_ops(tokens, hidden, qrank, heads, qdim, kvdim):
    """Q(A/B) and KV-A projections; no normalization or Q-absorb included."""
    q = hidden * heads * qdim if qrank is None else hidden * qrank + qrank * heads * qdim
    return 2 * tokens * (q + hidden * kvdim)
