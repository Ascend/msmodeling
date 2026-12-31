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

from typing import List, Optional, Tuple

import torch

from ..quantize_utils import validate_hif8_matmul
from ..utils import register_tensor_cast_op


@register_tensor_cast_op("grouped_matmul")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    bias: List[Optional[torch.Tensor]],
    *,
    is_mtp_unfused: bool = False,
) -> torch.Tensor:
    """
    Perform grouped quantized matrix multiplication. The arguments follow
    the same convention as `static_quant_linear` but are grouped as lists.
    The output is a concatenation of the individual matmul results, not a list
    of tensors.
    """
    M = sum(xi.shape[0] for xi in x)
    N = w[0].shape[1]
    return torch.empty((M, N), dtype=x[0].dtype, device="meta")


@register_tensor_cast_op("grouped_matmul_quant.packed")
@register_tensor_cast_op("grouped_matmul_quant")
@register_tensor_cast_op("grouped_matmul_quant_int4")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    w_scale: List[torch.Tensor],
    w_offset: List[Optional[torch.Tensor]],
    x_scale: List[torch.Tensor],
    x_offset: List[Optional[torch.Tensor]],
    bias: List[Optional[torch.Tensor]],
    out_dtype: Optional[torch.dtype],
    *,
    is_mtp_unfused: bool = False,
) -> torch.Tensor:
    """Similar to `grouped_matmul` but with quantization parameters."""
    if out_dtype is None:
        out_dtype = x[0].dtype
    M = sum(xi.shape[0] for xi in x)
    N = w[0].shape[1]
    return torch.empty((M, N), dtype=out_dtype, device="meta")


@register_tensor_cast_op("grouped_matmul_fp8")
@register_tensor_cast_op("grouped_matmul_mxfp4")
@register_tensor_cast_op("grouped_matmul_w4a8_mxfp")
@register_tensor_cast_op("grouped_matmul_mxfp8")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    w_scale: List[torch.Tensor],
    x_scale: List[torch.Tensor],
    bias: List[Optional[torch.Tensor]],
    out_dtype: Optional[torch.dtype],
    *,
    is_mtp_unfused: bool = False,
) -> torch.Tensor:
    """Grouped matmul with FP8 or MX block scales."""
    if out_dtype is None:
        out_dtype = x[0].dtype
    M = sum(xi.shape[0] for xi in x)
    N = w[0].shape[1]
    return torch.empty((M, N), dtype=out_dtype, device="meta")


@register_tensor_cast_op("grouped_matmul_hif8")
def grouped_matmul_hif8(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    w_scale: List[torch.Tensor],
    x_scale: List[torch.Tensor],
    bias: List[Optional[torch.Tensor]],
    out_dtype: torch.dtype,
    *,
    is_mtp_unfused: bool = False,
) -> torch.Tensor:
    if not x or not (len(x) == len(w) == len(w_scale) == len(x_scale) == len(bias)):
        raise ValueError("HIF8 GMM requires nonempty equally sized expert lists")
    for xi, wi, xsi, wsi, bi in zip(x, w, x_scale, w_scale, bias):
        validate_hif8_matmul(xi, wi, xsi, wsi, bi, out_dtype)
        if wi.shape[1] != w[0].shape[1]:
            raise ValueError("HIF8 GMM experts must share the output width")
    return torch.empty(
        (sum(xi.shape[0] for xi in x), w[0].shape[1]),
        dtype=out_dtype,
        device=x[0].device,
    )


def _grouped_matmul_swiglu_out(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    dtype: torch.dtype,
    *,
    packed_4bit_weight: bool,
) -> torch.Tensor:
    """Infer the fused GMM+SwiGLU output shape.

    ``swiglu_limit`` only changes the epilogue arithmetic, so it never affects
    the shape inferred here.
    """
    M = sum(xi.shape[0] for xi in x)
    if not w:
        return torch.empty((M, 0), dtype=dtype, device="meta")

    weight = w[0]
    if packed_4bit_weight:
        if not x or x[0].shape[-1] <= 0:
            raise ValueError("packed 4-bit GMM+SwiGLU requires a positive input feature dimension")
        input_features = x[0].shape[-1]
        pack_factor = (weight.element_size() * 8) // 4
        logical_weight_elements = weight.numel() * pack_factor
        if logical_weight_elements % input_features != 0:
            raise ValueError("packed 4-bit weight elements must be divisible by the input feature dimension")
        gate_up_features = logical_weight_elements // input_features
    else:
        gate_up_features = weight.shape[1]

    if gate_up_features % 2 != 0:
        raise ValueError("GMM+SwiGLU gate/up feature dimension must be even")
    return torch.empty((M, gate_up_features // 2), dtype=dtype, device="meta")


@register_tensor_cast_op("grouped_matmul_swiglu")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    bias: List[Optional[torch.Tensor]],
    *,
    is_mtp_unfused: bool = False,
    swiglu_limit: Optional[float] = None,
) -> torch.Tensor:
    dtype = x[0].dtype if x else torch.float32
    return _grouped_matmul_swiglu_out(x, w, dtype, packed_4bit_weight=False)


@register_tensor_cast_op("grouped_matmul_quant_swiglu")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    w_scale: List[torch.Tensor],
    w_offset: List[Optional[torch.Tensor]],
    x_scale: List[torch.Tensor],
    x_offset: List[Optional[torch.Tensor]],
    bias: List[Optional[torch.Tensor]],
    out_dtype: Optional[torch.dtype],
    *,
    is_mtp_unfused: bool = False,
    swiglu_limit: Optional[float] = None,
) -> torch.Tensor:
    if out_dtype is None:
        out_dtype = x[0].dtype if x else torch.float32
    return _grouped_matmul_swiglu_out(x, w, out_dtype, packed_4bit_weight=False)


@register_tensor_cast_op("grouped_matmul_quant_int4_swiglu")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    w_scale: List[torch.Tensor],
    w_offset: List[Optional[torch.Tensor]],
    x_scale: List[torch.Tensor],
    x_offset: List[Optional[torch.Tensor]],
    bias: List[Optional[torch.Tensor]],
    out_dtype: Optional[torch.dtype],
    *,
    is_mtp_unfused: bool = False,
    swiglu_limit: Optional[float] = None,
) -> torch.Tensor:
    if out_dtype is None:
        out_dtype = x[0].dtype if x else torch.float32
    return _grouped_matmul_swiglu_out(x, w, out_dtype, packed_4bit_weight=True)


@register_tensor_cast_op("grouped_matmul_quant_swiglu.quantized")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    w_scale: List[torch.Tensor],
    w_offset: List[Optional[torch.Tensor]],
    x_scale: List[torch.Tensor],
    x_offset: List[Optional[torch.Tensor]],
    bias: List[Optional[torch.Tensor]],
    out_dtype: Optional[torch.dtype],
    swiglu_limit: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ascend W8A8 GMM1 + SwiGLU + per-token requantization.

    The physical kernel returns INT8 activations and FP32 scales for GMM2;
    there is no intervening BF16 tensor or standalone DynamicQuant kernel.
    ``out_dtype`` describes the floating-point activation epilogue.
    """
    count = len(x)
    if not count or any(len(values) != count for values in (w, w_scale, w_offset, x_scale, x_offset, bias)):
        raise ValueError("W8A8 GMM+SwiGLU+Quant requires equally sized nonempty expert lists")
    if any(t.dtype != torch.int8 for t in (*x, *w)):
        raise ValueError("W8A8 GMM+SwiGLU+Quant requires INT8 payloads and weights")
    if out_dtype not in (torch.bfloat16, torch.float16) or swiglu_limit < 0:
        raise ValueError("W8A8 GMM+SwiGLU+Quant requires a floating epilogue and non-negative clamp")
    result = _grouped_matmul_swiglu_out(x, w, torch.int8, packed_4bit_weight=False)
    return result, torch.empty((result.shape[0],), dtype=torch.float32, device=result.device)


@register_tensor_cast_op("grouped_matmul_fp8_swiglu")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    w_scale: List[torch.Tensor],
    x_scale: List[torch.Tensor],
    bias: List[Optional[torch.Tensor]],
    out_dtype: Optional[torch.dtype],
    *,
    is_mtp_unfused: bool = False,
    swiglu_limit: Optional[float] = None,
) -> torch.Tensor:
    if out_dtype is None:
        out_dtype = x[0].dtype if x else torch.float32
    return _grouped_matmul_swiglu_out(x, w, out_dtype, packed_4bit_weight=False)


@register_tensor_cast_op("grouped_matmul_mxfp4_swiglu")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    w_scale: List[torch.Tensor],
    x_scale: List[torch.Tensor],
    bias: List[Optional[torch.Tensor]],
    out_dtype: Optional[torch.dtype],
    *,
    is_mtp_unfused: bool = False,
    swiglu_limit: Optional[float] = None,
) -> torch.Tensor:
    if out_dtype is None:
        out_dtype = x[0].dtype if x else torch.float32
    return _grouped_matmul_swiglu_out(x, w, out_dtype, packed_4bit_weight=True)


@register_tensor_cast_op("grouped_matmul_mxfp4_swiglu_quant")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    w_scale: List[torch.Tensor],
    x_scale: List[torch.Tensor],
    bias: List[Optional[torch.Tensor]],
    out_dtype: Optional[torch.dtype],
    group_size: int,
    *,
    is_mtp_unfused: bool = False,
    swiglu_limit: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Native MXFP4 GMM1 fusion: GMM + SwiGLU + post-activation MX quant.

    The payload/scale pair is directly consumable by the following MXFP4
    grouped matmul.  ``out_dtype`` describes the high-precision epilogue
    computation before quantization; it is retained for performance modeling.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    M = sum(xi.shape[0] for xi in x)
    N = w[0].shape[1] if w else 0
    swiglu_width = N // 2
    scale_width = (swiglu_width + group_size - 1) // group_size
    return (
        torch.empty((M, swiglu_width), dtype=torch.int4, device="meta"),
        torch.empty((M, scale_width), dtype=torch.float8_e8m0fnu, device="meta"),
    )


@register_tensor_cast_op("grouped_matmul_w4a8_mxfp_swiglu")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    w_scale: List[torch.Tensor],
    x_scale: List[torch.Tensor],
    bias: List[Optional[torch.Tensor]],
    out_dtype: Optional[torch.dtype],
    *,
    is_mtp_unfused: bool = False,
) -> torch.Tensor:
    """Fused W4A8 MXFP grouped matmul (FP4 weights, MXFP8 activations) + SwiGLU.

    Weight tensors follow the ``grouped_matmul_w4a8_mxfp`` convention:
    ``w[i]`` is ``(K, N_gate_up)`` with the FP4 payload carrier dtype, and the
    output halves the gate+up width just like the other GMM+SwiGLU meta ops.
    """
    if out_dtype is None:
        out_dtype = x[0].dtype if x else torch.float32
    return _grouped_matmul_swiglu_out(x, w, out_dtype, packed_4bit_weight=False)


@register_tensor_cast_op("grouped_matmul_w4a8_mxfp_swiglu_quant")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    w_scale: List[torch.Tensor],
    x_scale: List[torch.Tensor],
    bias: List[Optional[torch.Tensor]],
    out_dtype: Optional[torch.dtype],
    group_size: int,
    *,
    is_mtp_unfused: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused W4A8 MXFP GMM1 + SwiGLU + post-activation MXFP8 block quant.

    GMM2 consumes the same MXFP8 E4M3 payload/E8M0 scale pair that
    ``dynamic_quantize_mxfp8`` would emit, so the requantization is folded
    into the native kernel without materializing a high-precision
    intermediate.  ``out_dtype`` describes the floating epilogue computation
    before quantization; it is retained for performance modeling.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    out = _grouped_matmul_swiglu_out(x, w, out_dtype or torch.bfloat16, packed_4bit_weight=False)
    return torch.ops.tensor_cast.dynamic_quantize_mxfp8(out, group_size=group_size)


@register_tensor_cast_op("grouped_matmul_w4a8_mxfp_situ_quant")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    w_scale: List[torch.Tensor],
    x_scale: List[torch.Tensor],
    bias: List[Optional[torch.Tensor]],
    out_dtype: Optional[torch.dtype],
    group_size: int,
    beta: float,
    linear_beta: Optional[float],
    *,
    is_mtp_unfused: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Native W4A8 MXFP GMM1 + SiTU + MXFP8 quant, without BF16 intermediates."""
    if group_size != 32 or beta <= 0 or (linear_beta is not None and linear_beta <= 0):
        raise ValueError("SiTU MXFP requires group size 32 and positive activation parameters")
    out = _grouped_matmul_swiglu_out(x, w, out_dtype or torch.bfloat16, packed_4bit_weight=False)
    return torch.ops.tensor_cast.dynamic_quantize_mxfp8(out, group_size=group_size)


@register_tensor_cast_op("grouped_matmul_mxfp8_swiglu_quant")
def _(
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    w_scale: List[torch.Tensor],
    x_scale: List[torch.Tensor],
    bias: List[Optional[torch.Tensor]],
    out_dtype: Optional[torch.dtype],
    group_size: int,
    *,
    is_mtp_unfused: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused MXFP8 grouped matmul, SwiGLU and block quantization."""
    out = _grouped_matmul_swiglu_out(x, w, out_dtype or torch.bfloat16, packed_4bit_weight=False)
    return torch.ops.tensor_cast.dynamic_quantize_mxfp8(out, group_size=group_size)
