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

from typing import List, Optional

import torch

from ..utils import exact_division, register_tensor_cast_op


@register_tensor_cast_op("all_to_all")
def _(
    x: torch.Tensor,
    output_split_sizes: List[int],
    input_split_sizes: List[int],
    rank: int,
    rank_group: List[int],
) -> torch.Tensor:
    output_num = sum(output_split_sizes)
    return torch.empty((output_num, *x.shape[1:]), dtype=x.dtype, device=x.device)


@register_tensor_cast_op("all_reduce")
def _(x: torch.Tensor, rank: int, rank_group: List[int]) -> torch.Tensor:
    return torch.empty_like(x)


@register_tensor_cast_op("reduce_scatter")
def _(x: torch.Tensor, dim: int, rank: int, rank_group: List[int]) -> torch.Tensor:
    world_size = len(rank_group)
    new_shape = list(x.shape)
    new_shape[dim] = exact_division(new_shape[dim], world_size)
    return torch.empty(new_shape, dtype=x.dtype, device=x.device)


@register_tensor_cast_op("pp_sp_all_gather")
@register_tensor_cast_op("all_gather")
def _(x: torch.Tensor, dim: int, rank: int, rank_group: List[int]) -> torch.Tensor:
    world_size = len(rank_group)
    new_shape = list(x.shape)
    new_shape[dim] = new_shape[dim] * world_size
    return torch.empty(new_shape, dtype=x.dtype, device=x.device)


@register_tensor_cast_op("moe_allgather_comm")
def _(
    routed: torch.Tensor,
    payload: torch.Tensor,
    out_rows: int,
    rank: int,
    rank_group: List[int],
) -> torch.Tensor:
    """Dedicated billing op for the moe_allgather_token_threshold fast path.

    vLLM-Ascend swaps the MoE dispatch/combine all_to_all (per-pair small
    messages, latency dominated) for a single aggregated AllGather per
    direction when the per-rank token count is at or below the threshold.
    Modeling this as ``all_gather(x) + slice + cat`` composition is folded
    away by graph passes (the collective, routing and expert compute get
    DCE'd together), so the fast path needs an opaque op whose parts cannot
    be split apart:

    - ``routed`` (init_routing_v2 output / rearranged expert output) is
      consumed as a real argument, so its producer chain (routing compute,
      expert GMM) survives DCE.
    - The output shape follows ``out_rows`` (the routed row budget of the
      all_to_all path it replaces), so downstream expert compute and
      unpermute keep their exact shapes.
    - The communication charge is a single AllGather of ``payload``, billed
      by the registered estimator on the payload's actual shape. The two
      call sites pass different payloads, mirroring the runtime semantics:
      dispatch gathers the original tokens (local_tokens x hidden), while
      combine gathers ALL local-expert output rows this rank computed (the
      routed rows — under balanced routing that equals the top_k expansion
      of the gathered tokens, and a hot rank broadcasts its full share).
      ``rank`` and ``rank_group`` select the topology like any
      other collective.
    """
    return torch.empty((out_rows, *routed.shape[1:]), dtype=routed.dtype, device=routed.device)


@register_tensor_cast_op("pipeline_send_recv")
def _(
    x: torch.Tensor,
    source_rank: int,
    target_rank: int,
    source_stage_id: int,
    target_stage_id: int,
) -> torch.Tensor:
    """Model one PP boundary transfer for residual-applied hidden states."""
    del source_rank, target_rank, source_stage_id, target_stage_id
    return torch.empty_like(x)


@register_tensor_cast_op("kv_offload_transfer")
def _(kv: torch.Tensor, direction: int) -> torch.Tensor:
    """Model a host<->device KV cache offload transfer (no real copy in sim).

    direction: 0 = device->host (save), 1 = host->device (onload).
    """
    del direction
    return torch.empty_like(kv)


@register_tensor_cast_op("matmul_all_reduce")
def _(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    bias: Optional[torch.Tensor],
    rank: int,
    rank_group: List[int],
) -> torch.Tensor:
    matmul_out = torch.matmul(mat1, mat2)
    return torch.empty_like(matmul_out)


@register_tensor_cast_op("static_quant_linear_all_reduce")
def _(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    w_offset: Optional[torch.Tensor],
    x_scale: Optional[torch.Tensor],
    x_offset: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
    rank: int,
    rank_group: List[int],
) -> torch.Tensor:
    linear_out = torch.ops.tensor_cast.static_quant_linear.default(
        x,
        w,
        w_scale,
        w_offset,
        x_scale,
        x_offset,
        bias,
        out_dtype if out_dtype is not None else x.dtype,
    )
    return torch.empty_like(linear_out)


@register_tensor_cast_op("static_quant_linear_int4_all_reduce")
def _(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    w_offset: Optional[torch.Tensor],
    x_scale: Optional[torch.Tensor],
    x_offset: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
    rank: int,
    rank_group: List[int],
) -> torch.Tensor:
    linear_out = torch.ops.tensor_cast.static_quant_linear_int4.default(
        x,
        w,
        w_scale,
        w_offset,
        x_scale,
        x_offset,
        bias,
        out_dtype if out_dtype is not None else x.dtype,
    )
    return torch.empty_like(linear_out)


@register_tensor_cast_op("fp8_linear_all_reduce")
def _(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
    rank: int,
    rank_group: List[int],
) -> torch.Tensor:
    linear_out = torch.ops.tensor_cast.fp8_linear.default(
        x,
        w,
        x_scale,
        w_scale,
        bias,
        out_dtype,
    )
    return torch.empty_like(linear_out)


@register_tensor_cast_op("w4a4_mxfp_linear_all_reduce")
def _(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
    rank: int,
    rank_group: List[int],
) -> torch.Tensor:
    linear_out = torch.ops.tensor_cast.w4a4_mxfp_linear.default(
        x,
        w,
        x_scale,
        w_scale,
        bias,
        out_dtype,
    )
    return torch.empty_like(linear_out)


@register_tensor_cast_op("w8a8_mxfp_linear_all_reduce")
def _(
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
    rank: int,
    rank_group: List[int],
) -> torch.Tensor:
    linear_out = torch.ops.tensor_cast.w8a8_mxfp_linear.default(
        x,
        w,
        x_scale,
        w_scale,
        bias,
        out_dtype,
    )
    return torch.empty_like(linear_out)
