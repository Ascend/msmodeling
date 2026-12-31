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

import math
from typing import Tuple

import torch

from ..utils import register_tensor_cast_op


SWIGLU_STEP_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def is_valid_swiglu_step_limit(limit: object) -> bool:
    """Require a positive finite scalar literal rather than a graph or tensor input."""
    if type(limit) not in (int, float):
        return False
    try:
        return limit > 0 and math.isfinite(limit)
    except OverflowError:
        return False


def _symmetric_quant_scale_shape(x_shape: torch.Size, dims: list[int]) -> torch.Size:
    if not dims:
        return torch.Size([])
    scale_shape = list(x_shape)
    for dim in dims:
        scale_shape[dim] = 1
    return torch.Size(scale_shape)


def _check_gate_up_shape_match(gate: torch.Tensor, up: torch.Tensor, op_name: str) -> None:
    if gate.shape != up.shape:
        raise RuntimeError(f"Shape mismatch in {op_name}: gate {gate.shape} vs up {up.shape}")


@register_tensor_cast_op("swiglu")
def _(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    _check_gate_up_shape_match(gate, up, "swiglu")

    output_shape = list(gate.shape)
    return torch.empty(output_shape, dtype=gate.dtype, device="meta")


@register_tensor_cast_op("clamped_swiglu")
def _(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """SwiGLU with the gate and up projections clamped before activation."""
    _check_gate_up_shape_match(gate, up, "clamped_swiglu")
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


@register_tensor_cast_op("swiglu_step")
def _(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """SwigluStep's fused post-SiLU clipping with FP32 arithmetic."""
    _check_gate_up_shape_match(gate, up, "swiglu_step")
    if gate.dtype != up.dtype or gate.dtype not in SWIGLU_STEP_DTYPES:
        raise RuntimeError("swiglu_step requires matching BF16, FP16 or FP32 inputs")
    if not is_valid_swiglu_step_limit(limit):
        raise ValueError("swiglu_step limit must be finite and strictly positive")

    # An FP32 kernel treats bounds larger than its finite range as infinity.
    bound = limit if limit <= torch.finfo(torch.float32).max else math.inf
    gate_fp32 = torch.nn.functional.silu(gate.float()).clamp(max=bound)
    up_fp32 = up.float().clamp(min=-bound, max=bound)
    return (gate_fp32 * up_fp32).to(gate.dtype).contiguous()


@register_tensor_cast_op("m3_swiglu")
def _(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    """Fused M3 SwiGLU-OAI meta op.

    alpha and limit are accepted to keep the TensorCast op signature aligned
    with the upstream MiniMax-M3 activation.  This meta op only infers output
    shape and dtype, so those scalar values do not affect the returned tensor.
    """
    _check_gate_up_shape_match(gate, up, "m3_swiglu")

    output_shape = list(gate.shape)
    return torch.empty(output_shape, dtype=gate.dtype, device="meta")


@register_tensor_cast_op("m3_swiglu_quant")
def _(
    gate: torch.Tensor,
    up: torch.Tensor,
    alpha: float,
    limit: float,
    group_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused M3 SwiGLU-OAI + post activation quant meta op.

    alpha, limit, and group_size are accepted for interface compatibility with
    the upstream activation and quantized down-projection path.  Shape inference
    uses per-sample activation quantization over the last dimension, so
    group_size does not change the scale tensor shape here.
    """
    _check_gate_up_shape_match(gate, up, "m3_swiglu_quant")

    scale_shape = _symmetric_quant_scale_shape(gate.shape, [-1])
    return (
        torch.empty(list(gate.shape), dtype=torch.int8, device=gate.device),
        torch.empty(scale_shape, dtype=torch.float32, device=gate.device),
    )
