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

import logging
import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from numbers import Real
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch
from torch._subclasses.fake_tensor import FakeTensor

from .. import config as tensor_cast_config  # noqa: F401
from .. import ops  # noqa: F401
from ..core.quantization.datatypes import MXFP8_GROUP_SIZE
from ..device import DeviceProfile, require_hif8_support
from ..ops.fused_moe import estimate_general_mega_moe
from ..ops.mla import local_mla_phase_token_counts
from ..utils import HIF8_STORAGE_DTYPE, is_fp8_dtype, performance_dtype, SimFormat
from .bound_analyzer import StatsKey
from .base import PerformanceModel
from .cost_utils import accumulate_compute_ops, mla_projection_mma_ops
from .cost_utils import (
    accumulate_compute_ops as _accumulate_compute_ops,
    elementwise_sigmoid_ops as _elementwise_sigmoid_ops,
    elementwise_silu_ops as _elementwise_silu_ops,
    elementwise_softplus_ops as _elementwise_softplus_ops,
    rmsnorm_ops as _rmsnorm_ops,
)
from .op_estimator_registry import register_op_estimator
from .op_invoke_info import OpInvokeInfo, get_named_args
from . import kimi_k31_local_tp  # noqa: F401
from .utils import bytes_of_elements, bytes_of_tensor, is_noop_self_copy_op, is_view_op


register_op_estimator(torch.ops.tensor_cast.mega_moe.general, None, supports_op_efficiency=True)(
    estimate_general_mega_moe
)

logger = logging.getLogger(__name__)
# Deduplication: Each (dtype, category) combination is warned only once to avoid hundreds of duplicate logs
_warned_unsupported_dtypes = set()


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.moe_gating_top_k_grouped_sigmoid.default)
def _grouped_sigmoid_routing_properties(
    info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    named = get_named_args(info)
    x, top_k = named["x"], named["top_k"]
    groups, selected_groups = named["n_group"], named["topk_group"]
    tokens, experts = x.shape
    properties = info.get_memory_access_properties()
    # Streaming top-k comparison work: group top-2, group selection, then expert top-k.
    comparisons = tokens * (experts * 2 + groups * selected_groups + experts * top_k)
    # Sigmoid, bias, group sum/mask, gathering, scaling, and optional normalization.
    gp_ops = _elementwise_sigmoid_ops(x.numel()) + x.numel() * 2 + tokens * groups + comparisons
    gp_ops += tokens * top_k * (4 if top_k > 1 else 1)
    _accumulate_compute_ops(properties, torch.float32, gp_ops=gp_ops)
    return properties


def _get_device_ops_for_dtype(
    perf_ops: dict[torch.dtype, float],
    dtype: torch.dtype,
) -> Optional[float]:
    return perf_ops.get(performance_dtype(dtype))


def _quantized_weight_compute_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.int8 if dtype == torch.uint8 else dtype


def _load_custom_op():
    try:
        custom_op_dir = Path(__file__).resolve().parent / "custom_op"

        if not custom_op_dir.exists():
            logger.warning("custom operator folder %s not found", custom_op_dir)
            return False

        for py_file in custom_op_dir.glob("*.py"):
            if py_file.name.startswith("_"):
                continue
            module_name = py_file.stem
            import importlib.util

            spec = importlib.util.spec_from_file_location(module_name, py_file)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
        return True

    except Exception:
        logger.warning("Failed to load custom op modules ", exc_info=True)
        return False


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.moe_local_dispatch.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    return op_invoke_info.get_memory_access_properties()


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.moe_local_combine.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    properties = op_invoke_info.get_memory_access_properties()
    properties.compute_ops[torch.float32] = OpInvokeInfo.ComputeOps(gp_ops=2 * op_invoke_info.args[0].numel())
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.unpermute_tokens.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    properties = op_invoke_info.get_memory_access_properties()
    if get_named_args(op_invoke_info).get("probs") is not None:
        # npu_moe_token_unpermute multiplies route probabilities and reduces top-k
        # inside the kernel; no expanded BF16/FP32 intermediate is written to HBM.
        properties.compute_ops[torch.float32] = OpInvokeInfo.ComputeOps(gp_ops=2 * op_invoke_info.args[0].numel())
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.aten.bmm.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 2
    mat1 = op_invoke_info.args[0]
    mat2 = op_invoke_info.args[1]
    assert isinstance(mat1, torch.Tensor)
    assert isinstance(mat2, torch.Tensor)
    assert mat1.ndim == 3
    assert mat2.ndim == 3
    b = mat1.size(0)
    m = mat1.size(1)
    k = mat1.size(2)
    n = mat2.size(2)
    assert mat2.size(0) == b
    assert mat2.size(1) == k

    mma_ops = b * m * n * k * 2
    if mma_ops == 0:
        return OpInvokeInfo.PerformanceProperties()

    properties = op_invoke_info.get_memory_access_properties()
    properties.compute_ops[mat1.dtype] = OpInvokeInfo.ComputeOps()
    properties.compute_ops[mat1.dtype].mma_ops = mma_ops
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.batch_matmul_quant.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    named = get_named_args(op_invoke_info)
    x = named["x"]
    w = named["w"]
    bias = named["bias"]
    assert isinstance(x, torch.Tensor) and x.ndim == 3
    assert isinstance(w, torch.Tensor) and w.ndim == 3
    b, m, k = x.shape
    assert w.shape[0] == b and w.shape[1] == k
    n = w.shape[2]

    # Each matrix FMA is counted as one multiply plus one add (2 FLOPs).
    mma_ops = b * m * n * k * 2
    if mma_ops == 0:
        return OpInvokeInfo.PerformanceProperties()

    properties = op_invoke_info.get_memory_access_properties()
    compute_dtype = _quantized_weight_compute_dtype(w.dtype)
    properties.compute_ops[compute_dtype] = OpInvokeInfo.ComputeOps(mma_ops=mma_ops)
    if bias is not None:
        properties.compute_ops[compute_dtype].gp_ops = b * m * n
    return properties


def _mm_properties_helper(op_invoke_info: OpInvokeInfo, mat1, mat2, bias) -> OpInvokeInfo.PerformanceProperties:
    # Get the logical dimensions of the operation.
    # mat1 is (M, K).
    m = mat1.size(0)
    k = mat1.size(1)
    n = mat2.size(1)

    # Matrix Multiplication: mat1 @ mat2
    # Cost is M * N * K fused multiply-adds (FMAs), which are 2 FLOPs each.
    matmul_ops = m * n * k * 2

    # Bias Addition: ... + bias
    # M * N additions.
    bias_ops = 0
    if bias is not None:
        bias_ops = m * n

    if matmul_ops == 0:
        return OpInvokeInfo.PerformanceProperties()

    properties = op_invoke_info.get_memory_access_properties()
    properties.compute_ops[mat1.dtype] = OpInvokeInfo.ComputeOps()
    properties.compute_ops[mat1.dtype].mma_ops = matmul_ops
    if bias is not None:
        compute_ops = properties.compute_ops.setdefault(bias.dtype, OpInvokeInfo.ComputeOps())
        compute_ops.gp_ops = bias_ops
        properties.compute_ops[bias.dtype] = compute_ops

    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.moe_router_linear.default)
def _moe_router_linear_properties(info):
    x, weight = info.args
    return _mm_properties_helper(info, x, weight.t(), None)


@OpInvokeInfo.register_op_properties(torch.ops.aten.mm.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 2
    return _mm_properties_helper(op_invoke_info, op_invoke_info.args[0], op_invoke_info.args[1], None)


def _static_quant_linear_properties_helper(
    op_invoke_info: OpInvokeInfo,
    x,
    w,
    w_offset,
    bias,
    weight_is_packed_4bit: bool,
    requires_explicit_dequant: bool,
) -> OpInvokeInfo.PerformanceProperties:
    # Get the logical dimensions of the operation.
    # x is (M, K).
    m = x.size(0)
    k = x.size(1)

    if weight_is_packed_4bit:
        # The new Grouped MatMul + SwiGLU fusion pass uses
        # optimized/tilled weight layouts that break
        # the old hardcoded 'K/2' assumption. We must infer dimensions dynamically.

        # 1. Dynamic packing: Adapt to any storage dtype (uint8=2x, int32=8x) instead of hardcoding '2'.
        pack_factor = (w.element_size() * 8) // 4

        # 2. Conservation law: Total logical values = Physical elements × Packing factor.
        # This remains true regardless of how dimensions are shuffled or tiled.
        logical_total_elements = w.numel() * pack_factor

        if logical_total_elements % k != 0:
            raise AssertionError(
                f"Shape mismatch: Cannot infer logical N. "
                f"Input K={k}, Weight shape={w.shape}, Dtype={w.dtype}. "
                f"Logical elements ({logical_total_elements}) is not divisible by K."
            )

        n = logical_total_elements // k
    else:
        n = w.size(1)

    # W4A8 is modeled as an explicit lowered dequantization path because its
    # packed payload cannot be consumed directly by the modeled MMA.  MXFP4
    # deliberately does not use this branch: its block scale work is modeled
    # by _mx_linear_properties_helper without materializing high-precision
    # weights.
    dequant_ops = 0
    if requires_explicit_dequant:
        if w_offset is not None:
            # K * N subtractions (offset) + K * N multiplications (scale)
            dequant_ops = k * n * 2
        else:
            # K * N multiplications (scale only)
            dequant_ops = k * n

    # Matrix Multiplication: dequant(x) @ dequant(w)
    # Cost is M * N * K fused multiply-adds (FMAs), which are 2 FLOPs each.
    matmul_ops = m * n * k * 2

    # Bias Addition: ... + bias
    # M * N additions.
    bias_ops = 0
    if bias is not None:
        bias_ops = m * n

    if matmul_ops == 0:
        return OpInvokeInfo.PerformanceProperties()

    properties = op_invoke_info.get_memory_access_properties()
    properties.compute_ops[x.dtype] = OpInvokeInfo.ComputeOps()
    properties.compute_ops[x.dtype].mma_ops = matmul_ops
    if requires_explicit_dequant:
        # TODO(jgong5): use fp32 flops for int4->int8, should use something more accurate
        compute_ops = properties.compute_ops.setdefault(torch.float32, OpInvokeInfo.ComputeOps())
        compute_ops.gp_ops = dequant_ops
    if bias is not None:
        compute_ops = properties.compute_ops.setdefault(bias.dtype, OpInvokeInfo.ComputeOps())
        compute_ops.gp_ops += bias_ops
        properties.compute_ops[bias.dtype] = compute_ops

    return properties


def _mx_linear_properties_helper(
    op_invoke_info: OpInvokeInfo,
    x: torch.Tensor,
    w: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> OpInvokeInfo.PerformanceProperties:
    """Model a native fused MXFP4, MXFP8, or W4A8_MXFP matmul.

    ``torch.int4`` is an MXFP4 payload carrier, not a request for the W4A8
    unpack/dequant path.  The native kernel consumes the microscale tensors
    inside its MMA pipeline and writes ``out_dtype`` directly.  Scale
    tensors therefore contribute their normal HBM reads through
    ``get_memory_access_properties()``, but do not imply a separate FP32 GP
    kernel or a materialized high-precision intermediate.

    W4A8_MXFP modelling boundary (A5 MXA8W4 reference path): weights are
    FP4 payloads with E8M0 block scales, activations are MXFP8 E4M3; the
    on-chip FP4->FP8 conversion inside the kernel is assumed to overlap
    with compute and is NOT charged as a separate GP pass or extra HBM
    traffic.  MMA is therefore counted on the activation dtype (FP8) while
    memory is charged on the real payload widths (FP4 weights / E4M3
    activations / one E8M0 byte per 32-element block).  This is an
    analytical estimate: hardware calibration needs measured data with
    matching group shapes before the conversion overhead can be judged.
    """
    m = x.size(0)
    k = x.size(1)
    n = w.size(1)
    matmul_ops = m * n * k * 2
    if matmul_ops == 0:
        return OpInvokeInfo.PerformanceProperties()

    properties = op_invoke_info.get_memory_access_properties()
    properties.compute_ops[x.dtype] = OpInvokeInfo.ComputeOps(mma_ops=matmul_ops)

    if bias is not None:
        _accumulate_compute_ops(properties, bias.dtype, gp_ops=m * n)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.static_quant_linear_int4.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) >= 3
    x = op_invoke_info.args[0]
    w = op_invoke_info.args[1]
    w_offset = op_invoke_info.args[3] if len(op_invoke_info.args) > 3 else None
    bias = op_invoke_info.args[6] if len(op_invoke_info.args) > 6 else None
    return _static_quant_linear_properties_helper(
        op_invoke_info,
        x,
        w,
        w_offset,
        bias,
        weight_is_packed_4bit=True,
        requires_explicit_dequant=True,
    )


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.static_quant_linear.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) >= 3
    x = op_invoke_info.args[0]
    w = op_invoke_info.args[1]
    w_offset = op_invoke_info.args[3] if len(op_invoke_info.args) > 3 else None
    bias = op_invoke_info.args[6] if len(op_invoke_info.args) > 6 else None
    return _static_quant_linear_properties_helper(
        op_invoke_info,
        x,
        w,
        w_offset,
        bias,
        weight_is_packed_4bit=False,
        requires_explicit_dequant=False,
    )


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.hif8_linear.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_hif8.default)
def _hif8_matmul_properties(info):
    named = get_named_args(info)
    x, w = named["x"], named["w"]
    biases = named["bias"]
    xs, ws = named["x_scale"], named["w_scale"]
    if isinstance(x, torch.Tensor):
        x, w, biases = [x], [w], [biases]
        xs, ws = [xs], [ws]
    properties = info.get_memory_access_properties(exclude_input_ids={"x", "w", "x_scale", "w_scale", "bias"})
    for xi, wi, xsi, wsi, bias in zip(x, w, xs, ws, biases):
        m, k, n = xi.shape[0], xi.shape[1], wi.shape[1]
        if m == 0 or k == 0 or n == 0:
            continue
        properties.memory_read_bytes += sum(bytes_of_tensor(t) for t in (xi, wi, xsi, wsi))
        if bias is not None:
            properties.memory_read_bytes += bytes_of_tensor(bias)
        _accumulate_compute_ops(properties, SimFormat.HIF8, mma_ops=2 * m * n * k)
        # Two output scaling multiplies; weights stay encoded inside MMA.
        # No separate dequantization kernel or high-precision weight buffer.
        _accumulate_compute_ops(properties, torch.float32, gp_ops=2 * m * n)
        if bias is not None:
            _accumulate_compute_ops(properties, bias.dtype, gp_ops=m * n)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.fp8_linear.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) >= 3
    x = op_invoke_info.args[0]
    w = op_invoke_info.args[1]
    bias = op_invoke_info.args[4] if len(op_invoke_info.args) > 4 else None
    return _static_quant_linear_properties_helper(
        op_invoke_info,
        x,
        w,
        None,
        bias,
        weight_is_packed_4bit=False,
        requires_explicit_dequant=False,
    )


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.w4a8_mxfp_linear.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.w8a8_mxfp_linear.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.w4a4_mxfp_linear.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) >= 5
    return _mx_linear_properties_helper(
        op_invoke_info,
        x=op_invoke_info.args[0],
        w=op_invoke_info.args[1],
        x_scale=op_invoke_info.args[2],
        w_scale=op_invoke_info.args[3],
        bias=op_invoke_info.args[4],
    )


def _hif8_quantization_ops(x: torch.Tensor, output_dtype: torch.dtype, num_scales: int = 0) -> int:
    """Count logical FP32 GP stages, not instructions in an A5 conversion kernel.

    HiFloat8 white paper, sections 2 and 3 (https://arxiv.org/abs/2409.16626):
    conversion selects the Dot/exponent range and variable mantissa precision,
    then applies forward-pass round-half-away and encodes the result. Count this
    as one complete format conversion, as for FP8; the paper does not establish
    separate instruction costs for those internal steps. uint8 is only storage,
    so integer rounding/offset operations must not be added to this conversion.
    """
    if output_dtype != HIF8_STORAGE_DTYPE:
        raise ValueError("HIF8 quantization requires uint8 payload storage")
    elements = x.numel()
    if elements == 0:
        return 0
    input_conversion = elements if x.dtype != torch.float32 else 0
    scaling = elements
    lower_saturation = elements
    upper_saturation = elements
    hif8_conversion = elements
    work = input_conversion + scaling + lower_saturation + upper_saturation + hif8_conversion
    if num_scales:
        # absmax per group: one abs per element and (group_size - 1) max
        # comparisons, followed by one division to construct each FP32 scale.
        absolute_value = elements
        maximum_reduction = elements - num_scales
        scale_generation = num_scales
        work += absolute_value + maximum_reduction + scale_generation
    return work


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.dynamic_quantize_hif8.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.quantize_hif8.default)
def _hif8_quantization_properties(info):
    named = get_named_args(info)
    x = named["x"]
    properties = info.get_memory_access_properties()
    dynamic = info.func == torch.ops.tensor_cast.dynamic_quantize_hif8.default
    payload = info.out[0] if dynamic else info.out
    num_scales = info.out[1].numel() if dynamic else 0
    work = _hif8_quantization_ops(x, payload.dtype, num_scales)
    _accumulate_compute_ops(properties, torch.float32, gp_ops=work)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.quantize.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    """Estimate static quantization arithmetic without adding intermediate traffic."""
    x = op_invoke_info.args[0] if op_invoke_info.args else op_invoke_info.kwargs["x"]
    offset = op_invoke_info.args[2] if len(op_invoke_info.args) > 2 else op_invoke_info.kwargs.get("offset")
    properties = op_invoke_info.get_memory_access_properties()
    # FP32 scaling, lower/upper saturation, and output conversion. FP8 rounding
    # belongs to the conversion; integer quantization rounds before adding offset.
    # These are logical GP operations, not hardware instruction counts. Static
    # scales are inputs: no absmax reduction or scale-generation cost is added.
    ops_per_element = 4 + int(x.dtype != torch.float32)
    if not is_fp8_dtype(op_invoke_info.out.dtype):
        ops_per_element += 1
    if offset is not None:
        ops_per_element += 1
    _accumulate_compute_ops(properties, torch.float32, gp_ops=x.numel() * ops_per_element)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.dynamic_quantize_symmetric.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    """Model absmax reduction, scale construction, and output quantization."""
    x = op_invoke_info.args[0]
    payload, scale = op_invoke_info.out
    properties = op_invoke_info.get_memory_access_properties()

    # Dynamic symmetric quantization performs the static quantization work
    # plus abs/max reduction and one scale construction per reduction result.
    # These are logical operations rather than hardware instruction counts.
    quant_ops_per_element = 4 + int(x.dtype != torch.float32)
    if not is_fp8_dtype(payload.dtype):
        quant_ops_per_element += 1
    static_quant_ops = x.numel() * quant_ops_per_element
    reduction_ops = x.numel() + max(x.numel() - scale.numel(), 0)
    scale_ops = scale.numel()
    _accumulate_compute_ops(
        properties,
        torch.float32,
        gp_ops=static_quant_ops + reduction_ops + scale_ops,
    )
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.dynamic_quantize_mxfp8.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.dynamic_quantize_mxfp4.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    x = op_invoke_info.args[0]
    _, scale = op_invoke_info.out
    properties = op_invoke_info.get_memory_access_properties()
    # Every payload element participates in block reduction and is converted
    # to the MX payload dtype. A scale is then constructed for each block.  This remains a
    # format-level estimate and deliberately avoids hardware-specific tiling.
    _accumulate_compute_ops(properties, x.dtype, gp_ops=2 * x.numel() + scale.numel())
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.aten.embedding.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) >= 2
    weight = op_invoke_info.args[0]
    indices = op_invoke_info.args[1]
    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={0})
    properties.memory_read_bytes += bytes_of_tensor(indices, weight.dtype) * weight.shape[-1]
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.sfa_c8_cache_index_select.default)
def _sfa_c8_cache_index_select_properties(info):
    rows, slots = info.args
    return OpInvokeInfo(torch.ops.aten.index_select.default, (rows, 0, slots), {}, info.out).get_perf_properties()


@OpInvokeInfo.register_op_properties(torch.ops.aten.index_select.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) >= 3
    input = op_invoke_info.args[0]
    dim = op_invoke_info.args[1]
    index = op_invoke_info.args[2]
    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={0})
    properties.memory_read_bytes += bytes_of_tensor(input) * index.numel() / input.shape[dim]
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.masked_scatter.default)
def _masked_scatter_properties(info):
    # Read base embeddings, Boolean mask and image features; write the merged
    # embeddings. This is a memory movement, not another vision computation.
    return info.get_memory_access_properties()


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.hif8_kv_cache_write.default)
def _hif8_kv_cache_write_properties(info):
    named = get_named_args(info)
    properties = info.get_memory_access_properties(exclude_input_ids={"kv_cache"})
    cache_dtype = named["kv_cache"].dtype
    for x in (named["key"], named["value"]):
        if x is not None:
            properties.memory_write_bytes += bytes_of_elements(x.numel(), cache_dtype)
            _accumulate_compute_ops(properties, torch.float32, gp_ops=_hif8_quantization_ops(x, cache_dtype))
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.reshape_and_cache.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    args = get_named_args(op_invoke_info)
    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={"kv_cache"})
    key, value = args["key"], args["value"]
    key_scale = args.get("key_scale")
    cache_dtype = args["kv_cache"].dtype if key_scale is None else None
    properties.memory_write_bytes = bytes_of_tensor(key, cache_dtype) + bytes_of_tensor(value, cache_dtype)
    if key_scale is not None:
        properties.memory_write_bytes += bytes_of_tensor(key_scale)
        # The separate scale scatter uses block, segment and lane indices.
        properties.memory_read_bytes += 3 * bytes_of_tensor(args["slot_mapping"])
        properties.extra_static_cost_count = 1
    return properties


def _mxfp_attention_properties(info, args):
    query, key = args["query"], args["key"]
    seq_lens, query_lens = args["seq_lens_values"], args["query_lens_values"]
    properties = info.get_memory_access_properties(
        exclude_input_ids={"key", "value", "kv_scale", "value_scale", "block_table", "attention_mask", "schedule"}
    )
    page_size, fragment_bytes = key.shape[-2:]
    payload_bytes = key.size(1) * key.size(2) * fragment_bytes
    cache_tokens = sum(seq_lens)
    group_size = MXFP8_GROUP_SIZE
    v_scale_groups = sum((length + group_size - 1) // group_size for length in seq_lens)
    table_entries = sum((length + page_size - 1) // page_size for length in seq_lens)
    _, heads, head_dim = query.shape
    # K scales run along D. V scales run along the token axis and need a
    # scale for the last (possibly partial) group of each request.
    scale_row = key.size(1) * head_dim
    # Include QFA metadata preparation: reread the lengths and write the first
    # schedule row. The second row is reserved for backward.
    schedule_bytes = bytes_of_tensor(args["schedule"]) // 2
    properties.extra_static_cost_count = 1
    properties.memory_write_bytes += schedule_bytes
    properties.memory_read_bytes += (
        2 * cache_tokens * payload_bytes  # K and V payloads only
        + cache_tokens * (scale_row // group_size)
        + v_scale_groups * scale_row
        + bytes_of_elements(table_entries, args["block_table"].dtype)
        + schedule_bytes
        + bytes_of_tensor(args["query_start_loc"])
        + bytes_of_tensor(args["seq_lens"])
    )
    score_elements = heads * sum(q * (s - q) + q * (q + 1) // 2 for q, s in zip(query_lens, seq_lens))
    if args["attention_mask"] is not None:
        # Long queries reuse the fixed mask across tiles. Count row reads,
        # with the mask width bounding the traffic per row.
        mask_width = args["attention_mask"].size(-1)
        properties.memory_read_bytes += sum(q * min(q, mask_width) for q in query_lens)
    _accumulate_compute_ops(properties, query.dtype, mma_ops=4 * score_elements * head_dim)
    packed = query.dtype == torch.int4
    _accumulate_compute_ops(properties, torch.float16 if packed else torch.float32, gp_ops=4 * score_elements)
    # Probability quantization stays inside QFA with the score tiles.
    _accumulate_compute_ops(properties, torch.float32, gp_ops=score_elements * (2 if packed else 1))
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mimo_v2_reshape_and_cache.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 6
    key = op_invoke_info.args[0]
    value = op_invoke_info.args[1]
    kv_cache = op_invoke_info.args[2]

    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={2})
    properties.memory_write_bytes += bytes_of_tensor(key, kv_cache.dtype) + bytes_of_tensor(value, kv_cache.dtype)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.sfa_c8_local_cache_write.default)
def _sfa_c8_local_cache_write_properties(info):
    properties = info.get_memory_access_properties(exclude_input_ids={3})
    properties.memory_write_bytes += sum(bytes_of_tensor(tensor) for tensor in info.args[:3])
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.indexer_cache_scatter.default)
def _indexer_cache_scatter_properties(info):
    args = get_named_args(info)
    cache = args["cache"]
    valid_rows = info.indexer_cache_scatter_valid_rows
    if valid_rows is None:
        valid_rows = args["indices"].numel()
    properties = info.get_memory_access_properties(exclude_input_ids={"cache"})
    properties.memory_write_bytes += bytes_of_elements(valid_rows * cache.size(-1), cache.dtype)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.siso_reshape_and_cache.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 3
    key = op_invoke_info.args[0]
    kv_cache = op_invoke_info.args[1]

    # key read is auto-counted by get_memory_access_properties; the cache write
    # is attributed to kv_cache via memory_write_bytes.
    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={1})
    properties.memory_write_bytes += bytes_of_tensor(key, dtype=kv_cache.dtype)
    return properties


def _attention_properties_helper(
    op_invoke_info: OpInvokeInfo,
    query,
    key,
    seq_lens,
    query_lens,
    softmax_dtype,
) -> OpInvokeInfo.PerformanceProperties:
    block_table = op_invoke_info.args[4]
    if query.ndim == 4:
        # The core computation involves multiplying query tokens for a sequence with all
        # key tokens of that same sequence. Under uniform sequence lengths across the batch,
        # this product is the same for every sequence, and the total across the batch is:
        # batch_size * query_len_per_seq * key_len_per_seq.
        # This gives a measure of the total QK^T and Score*V interactions.
        assert block_table is None, "4D query implies no KV cache; block_table must be None"
        batch_size, query_len_per_seq, num_q_heads, head_size = query.size()
        assert key.ndim == 4, "key size must be 4"
        _, key_len_per_seq, _, _ = key.size()
        context_len_product_sum = batch_size * query_len_per_seq * key_len_per_seq
    else:
        hidden_size = query.size(-1)
        head_size = key.size(-1)
        assert hidden_size % head_size == 0
        num_q_heads = hidden_size // head_size

        if _tensor_value_unavailable(seq_lens) or _tensor_value_unavailable(query_lens):
            context_len_product_sum = _attention_context_sum_from_metadata(query, key, block_table)
        else:
            context_len_product_sum = torch.sum(query_lens.to(seq_lens.dtype) * seq_lens).item()

    # 1. First Batched Matrix Multiplication (BMM): Q @ K^T
    # For each query head, this is a sum of (num_tokens_per_seq * seq_len) dot products,
    # where each dot product has `head_size` multiply-adds.
    # Total FMA ops = sum(num_tokens_i * seq_len_i) * num_q_heads * head_size
    # Total FLOPs = FMA_ops * 2
    bmm1_ops = context_len_product_sum * num_q_heads * head_size * 2

    # 2. Softmax
    # This operates on the score matrix. The number of elements is sum(num_tokens_i * seq_len_i) * num_q_heads.
    # Each softmax element (exp, sum, div) is often approximated as ~4 FLOPs.
    softmax_ops = context_len_product_sum * num_q_heads * 4

    # 3. Second Batched Matrix Multiplication (BMM): Scores @ V
    # This has the same computational cost as the first BMM.
    # Total FMA ops = sum(num_tokens_i * seq_len_i) * num_q_heads * head_size
    # Total FLOPs = FMA_ops * 2
    bmm2_ops = context_len_product_sum * num_q_heads * head_size * 2

    if block_table is None:
        properties = op_invoke_info.get_memory_access_properties()
    else:
        properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={1, 2})
        if _tensor_value_unavailable(seq_lens):
            properties.memory_read_bytes += _attention_cache_read_bytes_from_metadata(key, block_table, seq_lens)
        else:
            properties.memory_read_bytes += torch.sum(
                seq_lens * 2 * bytes_of_elements(key.size(-1) * key.size(-2), key.dtype)
            ).item()

    compute_ops = properties.compute_ops.setdefault(query.dtype, OpInvokeInfo.ComputeOps())
    compute_ops.mma_ops = bmm1_ops + bmm2_ops
    compute_ops = properties.compute_ops.setdefault(softmax_dtype, OpInvokeInfo.ComputeOps())
    compute_ops.gp_ops = softmax_ops

    return properties


def _tensor_value_unavailable(value) -> bool:
    # Fake/meta tensors only carry metadata. Reading their contents via item/max
    # can either fail or create unbacked symbols during torch.compile.
    return isinstance(value, torch.Tensor) and (value.device.type == "meta" or isinstance(value, FakeTensor))


def _query_token_count(query: torch.Tensor) -> int:
    if query.ndim == 4:
        return int(query.size(0) * query.size(1))
    return int(query.size(0))


def _attention_context_sum_from_metadata(query: torch.Tensor, key: torch.Tensor, block_table) -> int:
    query_tokens = _query_token_count(query)
    if block_table is not None:
        # KV cache layout is (total_blocks, block_size, kv_heads, head_size).
        # Without concrete seq_lens/query_lens values, use each request's maximum
        # addressable cache length from block_table as a conservative upper bound.
        return query_tokens * int(block_table.size(1) * key.size(1))
    return query_tokens * int(key.size(0))


def _attention_cache_read_bytes_from_metadata(key: torch.Tensor, block_table, seq_lens) -> float:
    # Mirrors the concrete seq_lens path below, but replaces the unknown runtime
    # sequence length with the cache extent addressable from metadata.
    if block_table is not None:
        batch_size = int(block_table.size(0))
        max_seq_len = int(block_table.size(1) * key.size(1))
    else:
        batch_size = int(seq_lens.size(0))
        max_seq_len = int(key.size(0))
    cache_row_bytes = 2 * bytes_of_elements(key.size(-1) * key.size(-2), key.dtype)
    return batch_size * max_seq_len * cache_row_bytes


def _max_seq_len_or_metadata_bound(seq_lens: Optional[torch.Tensor], fallback_len: int) -> Optional[int]:
    if seq_lens is None:
        return None
    if _tensor_value_unavailable(seq_lens):
        # The estimator needs a cache length, not the exact token values. When
        # values are unavailable, use the known cache capacity as an upper bound.
        return int(fallback_len)
    return int(seq_lens.max().item())


def _default_query_lens_and_request_total_seq_lens(
    query,
) -> Tuple[torch.Tensor, torch.Tensor]:
    seq_len = query.size(-2)
    batch_size = query.size(0) if query.ndim == 3 else 1
    request_total_seq_lens = torch.full((batch_size,), seq_len, dtype=torch.long)
    query_lens = torch.full((batch_size,), seq_len, dtype=torch.long)
    return query_lens, request_total_seq_lens


def _normalize_query_lens_and_request_total_seq_lens(
    query: torch.Tensor,
    query_lens: Optional[torch.Tensor],
    request_total_seq_lens: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    if query_lens is None or request_total_seq_lens is None:
        return _default_query_lens_and_request_total_seq_lens(query)
    return query_lens, request_total_seq_lens


# Semantic fusion estimators add arithmetic only. get_memory_access_properties() charges
# the stored bytes of every tensor argument as a read and every tensor output as a
# write, including broadcast operands at their physical (not expanded) sizes. Fused
# decomposition intermediates are deliberately not charged as separate HBM traffic.
# None of the following normalization, activation, residual, or RoPE formulas has MMA.


def _gelu_ops(numel: int, approximate: str) -> int:
    if approximate == "tanh":
        # GELU_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
        # Its algebra costs 8 GP ops: x^3 (2 mul), coefficient multiply, inner add,
        # sqrt(2/pi) multiply, final add, x/2 multiply, and final multiply. Model
        # tanh's approximate special-function work as 5 GP-equivalents, for 13N total.
        return numel * 13

    # GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2))). Its algebra costs 4 GP ops:
    # divide by sqrt(2), add one, x/2 multiply, and final multiply. Model erf as
    # 12 GP-equivalents for its heavier exact special-function evaluation, for 16N total.
    # The 5/12 special-function weights are architecture-agnostic GP-equivalent costs,
    # rather than literal instruction counts; they preserve erf GELU as the slower path.
    return numel * 16


def _layernorm_ops(num_rows: int, row_width: int, has_weight: bool, has_bias: bool) -> int:
    # Let N = num_rows * row_width. LayerNorm core (mean/variance, center, rsqrt,
    # normalize) is 6N fp32 GP ops; each independently present affine operand adds N.
    num_elements = num_rows * row_width
    gp_ops = num_elements * 6
    if has_weight:
        gp_ops += num_elements
    if has_bias:
        gp_ops += num_elements
    return gp_ops


def _norm_rows_and_width(x: torch.Tensor) -> Tuple[int, int]:
    if x.ndim == 0:
        raise ValueError("Normalization input must have at least one dimension, got a scalar tensor.")
    row_width = int(x.size(-1))
    if row_width == 0:
        return 0, 0
    num_rows = int(x.numel() // row_width)
    return num_rows, row_width


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.rms_norm.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    x = op_invoke_info.args[0]
    assert isinstance(x, torch.Tensor)
    num_rows, row_width = _norm_rows_and_width(x)
    properties = op_invoke_info.get_memory_access_properties()
    _accumulate_compute_ops(properties, torch.float32, gp_ops=_rmsnorm_ops(num_rows, row_width))
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.add_rms_norm.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    # Fused residual add + RMSNorm: one residual add on top of the norm core.
    x = op_invoke_info.args[0]
    assert isinstance(x, torch.Tensor)
    num_rows, row_width = _norm_rows_and_width(x)
    properties = op_invoke_info.get_memory_access_properties()
    _accumulate_compute_ops(properties, torch.float32, gp_ops=_rmsnorm_ops(num_rows, row_width) + x.numel())
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.add_rms_norm2.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    # Same kernel as add_rms_norm; the second output only returns the summed
    # residual, which the fused kernel already has in registers.
    x = op_invoke_info.args[0]
    assert isinstance(x, torch.Tensor)
    num_rows, row_width = _norm_rows_and_width(x)
    properties = op_invoke_info.get_memory_access_properties()
    _accumulate_compute_ops(properties, torch.float32, gp_ops=_rmsnorm_ops(num_rows, row_width) + x.numel())
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.swiglu.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    # SiLU(gate) * up in one pass: sigmoid + mul for the gate, then the product.
    gate = op_invoke_info.args[0]
    assert isinstance(gate, torch.Tensor)
    properties = op_invoke_info.get_memory_access_properties()
    _accumulate_compute_ops(properties, gate.dtype, gp_ops=gate.numel() * 7)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.rms_norm_dynamic_quant_mxfp8.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.add_rms_norm_dynamic_quant_mxfp8.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.add_rms_norm_dynamic_quant2_mxfp8.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    x = op_invoke_info.args[0]
    scale = op_invoke_info.out[1]
    num_rows, row_width = _norm_rows_and_width(x)
    properties = op_invoke_info.get_memory_access_properties()
    _accumulate_compute_ops(properties, torch.float32, gp_ops=_rmsnorm_ops(num_rows, row_width))
    vector_ops = 2 * x.numel() + scale.numel()
    if op_invoke_info.func != torch.ops.tensor_cast.rms_norm_dynamic_quant_mxfp8.default:
        vector_ops += x.numel()
    _accumulate_compute_ops(properties, x.dtype, gp_ops=vector_ops)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.layer_norm.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    x = op_invoke_info.args[0]
    weight = op_invoke_info.args[1]
    bias = op_invoke_info.args[2]
    assert isinstance(x, torch.Tensor)
    num_rows, row_width = _norm_rows_and_width(x)
    properties = op_invoke_info.get_memory_access_properties()
    # FP32 GP = 6N + N * [weight is present] + N * [bias is present].
    _accumulate_compute_ops(
        properties, torch.float32, gp_ops=_layernorm_ops(num_rows, row_width, weight is not None, bias is not None)
    )
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.silu.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    x = op_invoke_info.args[0]
    assert isinstance(x, torch.Tensor)
    properties = op_invoke_info.get_memory_access_properties()
    # FP32 GP = N * (sigmoid approximation: 5 + final x * sigmoid(x): 1) = 6N.
    _accumulate_compute_ops(properties, torch.float32, gp_ops=x.numel() * 6)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.aten.clamp.default)
@OpInvokeInfo.register_op_properties(torch.ops.aten.clamp_min.default)
@OpInvokeInfo.register_op_properties(torch.ops.aten.clamp_max.default)
def _clamp_properties(info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    named = get_named_args(info)
    x = named["self"]
    comparisons = int(named.get("min") is not None) + int(named.get("max") is not None)
    properties = info.get_memory_access_properties()
    _accumulate_compute_ops(properties, info.out.dtype, gp_ops=x.numel() * comparisons)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.bailing_mla_output_gate.default)
def _bailing_mla_output_gate_properties(info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    named = get_named_args(info)
    output, gate = named["output"], named["gate"]
    properties = info.get_memory_access_properties()
    _accumulate_compute_ops(properties, torch.float32, gp_ops=_elementwise_sigmoid_ops(gate.numel()))
    _accumulate_compute_ops(properties, output.dtype, gp_ops=output.numel())
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.gated_residual_add.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    output = op_invoke_info.out
    assert isinstance(output, torch.Tensor)
    properties = op_invoke_info.get_memory_access_properties()
    # y = residual + update * gate: one multiply plus one add for every output element.
    # GP = 2N_out in the promoted output dtype, including broadcast-expanded elements.
    _accumulate_compute_ops(properties, output.dtype, gp_ops=output.numel() * 2)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.modulated_layer_norm.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    x = op_invoke_info.args[0]
    weight = op_invoke_info.args[1]
    bias = op_invoke_info.args[2]
    assert isinstance(x, torch.Tensor)
    num_rows, row_width = _norm_rows_and_width(x)
    properties = op_invoke_info.get_memory_access_properties()
    # FP32 normalization GP = 6N + N * [weight] + N * [bias].
    _accumulate_compute_ops(
        properties, torch.float32, gp_ops=_layernorm_ops(num_rows, row_width, weight is not None, bias is not None)
    )
    # Activation-dtype GP = N * ((scale + 1) + normed * adjusted_scale + shift add) = 3N.
    _accumulate_compute_ops(properties, x.dtype, gp_ops=x.numel() * 3)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.gelu.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    x = op_invoke_info.args[0]
    assert isinstance(x, torch.Tensor)
    approximate = op_invoke_info.kwargs.get("approximate")
    if approximate is None:
        approximate = op_invoke_info.args[1] if len(op_invoke_info.args) > 1 else "none"
    properties = op_invoke_info.get_memory_access_properties()
    _accumulate_compute_ops(properties, torch.float32, gp_ops=_gelu_ops(x.numel(), approximate))
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.apply_rope.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    q = op_invoke_info.args[0]
    k = op_invoke_info.args[1]
    cos = op_invoke_info.args[2]
    sin = op_invoke_info.args[3]
    assert isinstance(q, torch.Tensor)
    assert isinstance(k, torch.Tensor)
    assert isinstance(cos, torch.Tensor)
    assert isinstance(sin, torch.Tensor)
    properties = op_invoke_info.get_memory_access_properties()
    # Per result element, x * cos + rotate(x) * sin costs two multiplies and one add.
    # The fused pattern promotes each query/key multiplication to the frequency dtype.
    q_compute_dtype = torch.promote_types(q.dtype, torch.promote_types(cos.dtype, sin.dtype))
    k_compute_dtype = torch.promote_types(k.dtype, torch.promote_types(cos.dtype, sin.dtype))
    _accumulate_compute_ops(properties, q_compute_dtype, gp_ops=q.numel() * 3)
    _accumulate_compute_ops(properties, k_compute_dtype, gp_ops=k.numel() * 3)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mrope_cache_lookup.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    cos_sin_cache = op_invoke_info.args[0]
    position_ids = op_invoke_info.args[1]
    output = op_invoke_info.out
    assert isinstance(cos_sin_cache, torch.Tensor)
    assert isinstance(position_ids, torch.Tensor)
    assert isinstance(output, torch.Tensor)

    # Do not charge reading the full static table.  A GatherV2-style lookup
    # reads only the selected rows, whose total payload equals the output.
    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={0})
    properties.memory_read_bytes += bytes_of_tensor(output)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.materialize.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    """Device-side materialization copy (e.g. the VL merger grid reshape).

    A materialization reads its source once and writes the reshaped output
    once — the same traffic TensorMove charges for a contiguous copy. Only
    the tensors carry bytes: the shape list is host-side metadata.
    """
    src = op_invoke_info.args[0]
    output = op_invoke_info.out
    assert isinstance(src, torch.Tensor)
    assert isinstance(output, torch.Tensor)
    return op_invoke_info.get_memory_access_properties()


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.apply_rope_single.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    x = op_invoke_info.args[0]
    cos = op_invoke_info.args[1]
    sin = op_invoke_info.args[2]
    assert isinstance(x, torch.Tensor)
    assert isinstance(cos, torch.Tensor)
    assert isinstance(sin, torch.Tensor)
    properties = op_invoke_info.get_memory_access_properties()
    # The fused pattern converts x to FP32 before its two multiplies and one add per rotated element.
    compute_dtype = torch.promote_types(torch.float32, torch.promote_types(cos.dtype, sin.dtype))
    rope_dim = get_named_args(op_invoke_info).get("rope_head_dim", -1)
    rotary_elements = x.numel()
    if rope_dim >= 0 and x.shape[-1] != 0:
        rotary_elements = rotary_elements // x.shape[-1] * rope_dim
    _accumulate_compute_ops(properties, compute_dtype, gp_ops=rotary_elements * 3)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.fused_rope.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    query = op_invoke_info.args[0]
    key = op_invoke_info.args[1]
    cos_sin = op_invoke_info.args[2]
    if len(op_invoke_info.args) > 3:
        rotary_dim = op_invoke_info.args[3]
    else:
        rotary_dim = op_invoke_info.kwargs.get("rotary_dim", -1)
    assert isinstance(query, torch.Tensor)
    assert isinstance(key, torch.Tensor)
    assert isinstance(cos_sin, torch.Tensor)
    properties = op_invoke_info.get_memory_access_properties()

    # Partial RoPE: only the leading ``rotary_dim`` channels of each head
    # rotate — x * cos + rotate(x) * sin, i.e. two multiplies and one add per
    # rotated element, the same per-element convention as ``apply_rope``. The
    # remaining channels pass through unmodified and contribute memory traffic
    # only. ``rotary_dim <= 0`` rotates the full head. ``is_neox_style=False``
    # merely changes the pair indexing layout (e.g. mrope-style interleaved
    # frequencies), not the per-element op count.
    def _rotated_elements(t: torch.Tensor) -> int:
        head_dim = t.shape[-1]
        effective = head_dim if rotary_dim is None or int(rotary_dim) <= 0 else min(int(rotary_dim), head_dim)
        return math.prod(t.shape[:-1]) * effective

    q_compute_dtype = torch.promote_types(query.dtype, cos_sin.dtype)
    k_compute_dtype = torch.promote_types(key.dtype, cos_sin.dtype)
    _accumulate_compute_ops(properties, q_compute_dtype, gp_ops=_rotated_elements(query) * 3)
    _accumulate_compute_ops(properties, k_compute_dtype, gp_ops=_rotated_elements(key) * 3)
    return properties


def _attention_4d_dimensions(query: torch.Tensor, key: torch.Tensor) -> tuple[int, int, int, int, int]:
    assert query.ndim == 4, "sparse attention expects 4D query"
    assert key.ndim == 4, "sparse attention expects 4D key"
    batch_size, query_len_per_seq, num_q_heads, head_size = query.size()
    _, key_len_per_seq, _, _ = key.size()
    return batch_size, query_len_per_seq, key_len_per_seq, num_q_heads, head_size


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.attention_route_generate.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 4
    query = op_invoke_info.args[0]
    key = op_invoke_info.args[1]
    block_size = op_invoke_info.args[2]
    batch_size, query_len_per_seq, key_len_per_seq, num_q_heads, head_size = _attention_4d_dimensions(query, key)
    q_blocks = _ceil_div(query_len_per_seq, block_size)
    kv_blocks = _ceil_div(key_len_per_seq, block_size)
    block_pairs = batch_size * num_q_heads * q_blocks * kv_blocks

    properties = op_invoke_info.get_memory_access_properties()
    pooled_qk_ops = block_pairs * head_size * 2
    selection_ops = block_pairs
    _accumulate_compute_ops(properties, query.dtype, gp_ops=pooled_qk_ops + selection_ops)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.block_sparse_attention.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 7
    query = op_invoke_info.args[0]
    key = op_invoke_info.args[1]
    block_size = op_invoke_info.args[5]
    sparsity = op_invoke_info.args[6]
    batch_size, query_len_per_seq, key_len_per_seq, num_q_heads, head_size = _attention_4d_dimensions(query, key)
    q_blocks = _ceil_div(query_len_per_seq, block_size)
    kv_blocks = _ceil_div(key_len_per_seq, block_size)
    # Preserve the mathematical ceil at decimal boundaries such as 10 * (1 - 0.7) == 3.
    kept_kv_blocks = max(
        1,
        int((Decimal(kv_blocks) * (Decimal(1) - Decimal(str(sparsity)))).to_integral_value(rounding=ROUND_CEILING)),
    )
    selected_block_pairs = batch_size * num_q_heads * q_blocks * kept_kv_blocks
    padded_interactions = selected_block_pairs * block_size * block_size

    bmm1_ops = padded_interactions * head_size * 2
    softmax_ops = padded_interactions * 4
    bmm2_ops = bmm1_ops

    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={4})
    properties.memory_read_bytes += bytes_of_tensor(op_invoke_info.args[4])
    _accumulate_compute_ops(properties, query.dtype, mma_ops=bmm1_ops + bmm2_ops)
    _accumulate_compute_ops(properties, query.dtype, gp_ops=softmax_ops)
    return properties


from .linear_attention import (  # noqa: E402
    chunk_gated_delta_rule_ops as _linear_attention_chunk_gated_delta_ops,
    recurrent_gated_delta_rule_ops as _linear_attention_recurrent_gated_delta_ops,
)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.kimi_delta_attention_core.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    q, _k, v, f, beta, gate, state, query_lens, _seq_lens, conv_kernel_size = op_invoke_info.args
    num_tokens = q.numel() // (q.size(-2) * q.size(-1))
    num_heads = q.size(-2)
    head_dim = q.size(-1)
    projection_size = num_heads * head_dim

    properties = op_invoke_info.get_memory_access_properties()
    properties.memory_write_bytes += bytes_of_tensor(state)

    conv_gp_ops = num_tokens * 3 * projection_size * conv_kernel_size * 2 + _elementwise_silu_ops(
        num_tokens * 3 * projection_size
    )
    beta_gp_ops = _elementwise_sigmoid_ops(beta.numel())
    # -exp(A_log) * softplus(f.float() + dt_bias): one cast, one add,
    # one multiply per gate element, plus one exp per head.
    forget_gate_gp_ops = num_heads + f.numel() * (_elementwise_softplus_ops(1) + 3)
    output_gate_gp_ops = (
        _rmsnorm_ops(num_tokens * num_heads, head_dim) + _elementwise_sigmoid_ops(gate.numel()) + gate.numel()
    )

    try:
        request_query_lens = [int(value) for value in query_lens.tolist()]
    except (RuntimeError, TypeError) as exc:
        logger.warning(
            "Failed to read Kimi Delta Attention query_lens (%s); falling back to a single-request "
            "assumption with num_tokens=%d. Batched FLOPs estimates may be inaccurate.",
            exc,
            num_tokens,
        )
        request_query_lens = [num_tokens]

    recurrence_mma_ops = 0
    recurrence_gp_ops = 0
    recurrence_fp32_gp_ops = 0
    for query_len in request_query_lens:
        if query_len <= 64:
            mma_ops, gp_ops, fp32_gp_ops = _linear_attention_recurrent_gated_delta_ops(
                1, query_len, num_heads, head_dim, head_dim
            )
        else:
            mma_ops, gp_ops, fp32_gp_ops = _linear_attention_chunk_gated_delta_ops(
                1, query_len, num_heads, head_dim, head_dim
            )
        recurrence_mma_ops += mma_ops
        recurrence_gp_ops += gp_ops
        recurrence_fp32_gp_ops += fp32_gp_ops

    _accumulate_compute_ops(
        properties,
        q.dtype,
        mma_ops=recurrence_mma_ops,
        gp_ops=conv_gp_ops + beta_gp_ops + forget_gate_gp_ops + output_gate_gp_ops + recurrence_gp_ops,
    )
    _accumulate_compute_ops(
        properties,
        torch.float32,
        gp_ops=recurrence_fp32_gp_ops,
    )
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.attention.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 8
    query = op_invoke_info.args[0]
    key = op_invoke_info.args[1]
    request_total_seq_lens = op_invoke_info.args[6]
    query_lens = op_invoke_info.args[7]
    query_lens, request_total_seq_lens = _normalize_query_lens_and_request_total_seq_lens(
        query, query_lens, request_total_seq_lens
    )
    return _attention_properties_helper(op_invoke_info, query, key, request_total_seq_lens, query_lens, query.dtype)


def _mimo_causal_counts(query, key, block_table, seq_lens, query_lens, window):
    """Count visible query-key pairs and distinct KV rows. Zero means full history."""

    def visible_pairs(total, queries):
        # Sum the increasing causal prefix, then the queries with a full window.
        first = total - queries + 1
        if not window:
            return queries * (first + total) // 2
        if isinstance(total, torch.Tensor):
            end = total.clamp_max(window)
            count = (end - first + 1).clamp_min(0)
        else:
            end = min(total, window)
            count = max(0, end - first + 1)
        return count * (first + end) // 2 + (queries - count) * window

    if query.ndim == 4:
        batch, queries = query.shape[:2]
        total = key.size(1)
        if not queries:
            return 0, 0
        rows = min(total, window + queries - 1) if window else total
        return batch * visible_pairs(total, queries), batch * rows

    if _tensor_value_unavailable(seq_lens) or _tensor_value_unavailable(query_lens):
        # Bound each query by the window and each request by its addressable cache.
        tokens = _query_token_count(query)
        if block_table is None:
            return tokens * min(window or key.size(0), key.size(0)), key.size(0)
        batch, capacity = block_table.size(0), block_table.size(1) * key.size(1)
        window = window or capacity
        rows = tokens + min(batch, tokens) * (window - 1)
        return tokens * min(window, capacity), min(batch * capacity, rows)

    # Use int64 before multiplying lengths. The first query reads up to W rows,
    # and each subsequent query in the same request adds only one new row.
    total, queries = seq_lens.long(), query_lens.long()
    pairs = visible_pairs(total, queries)
    rows = torch.minimum(total, queries + window - 1) if window else total
    return pairs.sum().item(), rows.masked_fill(queries == 0, 0).sum().item()


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mimo_v2_attention.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    named = get_named_args(op_invoke_info)
    window = named.get("sliding_window")
    query, key, value = named["query"], named["key"], named["value"]
    block_table = named["block_table"]
    qk_head_dim = int(named["qk_head_dim"])
    v_head_dim = int(named["v_head_dim"])
    sinks = named["sinks"]
    out_dtype = named["out_dtype"]
    query_lens, request_total_seq_lens = _normalize_query_lens_and_request_total_seq_lens(
        query, named["query_lens"], named["seq_lens"]
    )

    if query.ndim == 4:
        assert block_table is None, "4D query implies no KV cache; block_table must be None"
        batch_size, query_len_per_seq, num_q_heads, actual_qk_head_dim = query.size()
        if actual_qk_head_dim != qk_head_dim:
            raise ValueError("MiMo V2 query head dimension does not match qk_head_dim")
    else:
        if query.size(-1) % qk_head_dim != 0:
            raise ValueError("MiMo V2 query width must be divisible by qk_head_dim")
        num_q_heads = query.size(-1) // qk_head_dim

    if window is not None:
        context_len_product_sum, cache_tokens = _mimo_causal_counts(
            query, key, block_table, request_total_seq_lens, query_lens, window
        )
    elif query.ndim == 4:
        context_len_product_sum = batch_size * query_len_per_seq * key.size(1)
    elif _tensor_value_unavailable(request_total_seq_lens) or _tensor_value_unavailable(query_lens):
        context_len_product_sum = _attention_context_sum_from_metadata(query, key, block_table)
    else:
        context_len_product_sum = torch.sum(query_lens.long() * request_total_seq_lens.long()).item()

    bmm1_ops = context_len_product_sum * num_q_heads * qk_head_dim * 2
    bmm2_ops = context_len_product_sum * num_q_heads * v_head_dim * 2
    sink_columns = 1 if sinks is not None else 0
    softmax_elements = context_len_product_sum + _query_token_count(query) * sink_columns
    softmax_ops = softmax_elements * num_q_heads * 4

    if block_table is None and window is None:
        properties = op_invoke_info.get_memory_access_properties()
    else:
        properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={1, 2})
        kv_row_elements = key.size(-2) * (qk_head_dim + v_head_dim)
        if window is not None:
            if key.ndim == 2:
                kv_row_elements = key.size(-1) + value.size(-1)
        elif _tensor_value_unavailable(request_total_seq_lens):
            batch_size = int(block_table.size(0))
            max_seq_len = int(block_table.size(1) * key.size(1))
            cache_tokens = batch_size * max_seq_len
        else:
            cache_tokens = torch.sum(request_total_seq_lens).item()
        properties.memory_read_bytes += cache_tokens * bytes_of_elements(kv_row_elements, key.dtype)

    properties.compute_ops.setdefault(query.dtype, OpInvokeInfo.ComputeOps()).mma_ops = bmm1_ops + bmm2_ops
    properties.compute_ops.setdefault(out_dtype, OpInvokeInfo.ComputeOps()).gp_ops = softmax_ops
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.attention_hif8_kv.default)
def _hif8_kv_attention_properties(info):
    named = get_named_args(info)
    query, key, value = named["query"], named["key"], named["value"]
    # Reuse the asymmetric BF16 attention formula, but retain the actual uint8
    # KV tensors for byte counting. No integer/HIF8 MMA is introduced.
    proxy = OpInvokeInfo(
        torch.ops.tensor_cast.mimo_v2_attention.default,
        tuple(
            named[k]
            for k in (
                "query",
                "key",
                "value",
                "attention_mask",
                "block_table",
                "query_start_loc",
                "seq_lens",
                "query_lens",
            )
        )
        + (named["qk_head_dim"], named["v_head_dim"], named.get("sinks"), torch.bfloat16),
        {},
        info.out,
    )
    properties = proxy.get_perf_properties()
    properties.memory_read_bytes += bytes_of_tensor(named["kv_scale"])
    if named["block_table"] is None:
        elements = key.numel() + value.numel()
    else:
        _, seq_lens = _normalize_query_lens_and_request_total_seq_lens(query, named["query_lens"], named["seq_lens"])
        if _tensor_value_unavailable(seq_lens):
            cache_tokens = named["block_table"].shape[0] * named["block_table"].shape[1] * key.shape[1]
        else:
            cache_tokens = int(seq_lens.sum().item())
        elements = cache_tokens * key.shape[-2] * (key.shape[-1] + value.shape[-1])
    # Decode payload to FP32, multiply by scale, cast to BF16. Tile-local data
    # does not create a second, full-size BF16 cache or extra HBM write/read.
    _accumulate_compute_ops(properties, torch.float32, gp_ops=3 * elements)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.attention_quant.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    named = get_named_args(op_invoke_info)
    if named.get("value_scale") is not None:
        return _mxfp_attention_properties(op_invoke_info, named)
    query, key = named["query"], named["key"]
    request_total_seq_lens, query_lens = named["seq_lens"], named["query_lens"]
    query_scale = named["query_scale"]
    is_query_scaled = query_scale is not None and (
        _tensor_value_unavailable(query_scale) or not torch.isclose(query_scale, torch.tensor(1.0))
    )
    out_dtype = named["out_dtype"]
    query_lens, request_total_seq_lens = _normalize_query_lens_and_request_total_seq_lens(
        query, query_lens, request_total_seq_lens
    )
    if out_dtype is None or out_dtype == query.dtype:
        # use half as default softmax dtype
        softmax_dtype = torch.half
    else:
        softmax_dtype = out_dtype
    properties = _attention_properties_helper(
        op_invoke_info, query, key, request_total_seq_lens, query_lens, softmax_dtype
    )

    # According to
    #   `out = dequant(quant(softmax(dequant(Q @ K^T)), attention_prob_scale/offset) @ V)`
    # Calculate additional quantization and dequantization ops

    # 0. Calculate dimensions for quantization ops
    hidden_size = query.size(-1)
    head_size = key.size(-1)
    num_q_heads = hidden_size // head_size
    num_tokens_per_seq = query_lens
    if _tensor_value_unavailable(num_tokens_per_seq) or _tensor_value_unavailable(request_total_seq_lens):
        context_len_product_sum = _attention_context_sum_from_metadata(query, key, op_invoke_info.args[4])
    else:
        context_len_product_sum = torch.sum(
            num_tokens_per_seq.to(request_total_seq_lens.dtype) * request_total_seq_lens
        ).item()

    # FP8: only 1 op per element (scale multiplication, no offset applied).
    # Assume FP8 is not natively supported
    qdq_op_factor = 1 if is_fp8_dtype(key.dtype) else 2

    # 1. Dequantization of Q @ K^T (score matrix):
    #    scale multiplication + optional offset subtraction
    # Number of elements: context_len_product_sum * num_q_heads
    # Assuming 2 ops per element (scale + offset) for worst case
    dequant_qkt_ops = context_len_product_sum * num_q_heads * qdq_op_factor

    # 2. Quantization of softmax output (attention probabilities):
    #    scale multiplication + optional offset addition
    # Same number of elements as above
    quant_softmax_ops = context_len_product_sum * num_q_heads * qdq_op_factor

    # 3. Dequantization of final output:
    #    scale multiplication + optional offset subtraction
    # Number of elements: total_tokens * num_q_heads * head_size
    if out_dtype is None or out_dtype == query.dtype:
        dequant_output_ops = 0
    else:
        if _tensor_value_unavailable(num_tokens_per_seq):
            total_tokens = _query_token_count(query)
        else:
            total_tokens = torch.sum(num_tokens_per_seq).item()
        dequant_output_ops = total_tokens * num_q_heads * head_size * qdq_op_factor

    if is_query_scaled:
        dequant_qkt_ops += context_len_product_sum * num_q_heads

    # Add quantization/dequantization ops to gp_ops
    total_quant_dequant_ops = dequant_qkt_ops + quant_softmax_ops + dequant_output_ops
    _accumulate_compute_ops(
        properties,
        softmax_dtype,
        gp_ops=total_quant_dequant_ops,
    )

    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.concat_and_cache_mla.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 4
    kv_c_normed = op_invoke_info.args[0]
    k_rot = op_invoke_info.args[1]
    kv_cache = op_invoke_info.args[2]

    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={2})
    properties.memory_write_bytes += bytes_of_tensor(kv_c_normed, dtype=kv_cache.dtype) + bytes_of_tensor(
        k_rot, dtype=kv_cache.dtype
    )
    return properties


_PREDICTIVE_DECODING_THRESHOLD = 6


def _mla_sparse_topk(topk_limit, topk_indices) -> Optional[int]:
    if topk_indices is not None:
        return int(topk_indices.shape[-1])
    if topk_limit is not None:
        return int(topk_limit)
    return None


def _mla_metadata_attn_len(kv_cache: torch.Tensor, block_table) -> int:
    # Metadata-only MLA path: infer the largest addressable attention length from
    # cache shape. This avoids reading query_lens/request_total_seq_lens values.
    if block_table is not None:
        return int(block_table.size(1) * kv_cache.size(1))
    return int(kv_cache.size(0))


def _mla_metadata_sparse_attn_len(kv_cache: torch.Tensor, block_table, sparse_topk: Optional[int]) -> int:
    attn_len = _mla_metadata_attn_len(kv_cache, block_table)
    if sparse_topk is not None:
        return min(attn_len, sparse_topk)
    return attn_len


def _mla_lengths_unavailable(seq_lens: torch.Tensor, query_lens: torch.Tensor, packed_sparse_kv: bool) -> bool:
    # Packed page-touch accounting consumes host metadata only.
    return any(
        _tensor_value_unavailable(t) or (packed_sparse_kv and t.device.type != "cpu") for t in (seq_lens, query_lens)
    )


def _mla_num_heads(info: OpInvokeInfo) -> int:
    q, projected_kv, absorbed_q = info.args[:3]
    if info.kwargs.get("prefill_latent_kv", False):
        return q.size(1)
    return (absorbed_q if absorbed_q.size(0) > 0 else projected_kv).size(1)


def _mla_excluded_inputs(info: OpInvokeInfo) -> set[int]:
    # Latent prefill uses projected KV only as a shape carrier.
    return {0, 1, 3, 4} if info.kwargs.get("prefill_latent_kv", False) else {0, 3, 4}


def _mla_metadata_properties(
    op_invoke_info: OpInvokeInfo,
    softmax_dtype: torch.dtype,
    q: torch.Tensor,
    projected_kv: torch.Tensor,
    absorbed_q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table,
    request_total_seq_lens,
    v_head_dim: int,
    kv_lora_rank: int,
    sparse_topk: Optional[int],
    qk_rope_head_dim: int,
    kv_read_efficiency_overrides: tuple[Optional[float], Optional[float]] | None = None,
) -> OpInvokeInfo.PerformanceProperties:
    # Without available runtime lengths, keep the larger of the valid phase costs.
    num_heads = int(_mla_num_heads(op_invoke_info))
    q_head_dim = int(q.size(2))
    total_tokens = int(q.size(0))
    prefill_attn_len = _mla_metadata_sparse_attn_len(kv_cache, block_table, sparse_topk)
    decode_attn_len = _mla_metadata_sparse_attn_len(kv_cache, block_table, sparse_topk)
    prefill_context_sum = total_tokens * prefill_attn_len
    decode_context_sum = total_tokens * decode_attn_len

    prefill_fma_ops = 0
    prefill_gp_ops = 0
    if projected_kv.size(0) > 0:
        prefill_fma_ops = (
            prefill_context_sum * num_heads * q_head_dim * 2 + prefill_context_sum * num_heads * v_head_dim * 2
        )
        prefill_gp_ops = prefill_context_sum * num_heads * 4

    decode_fma_ops = 0
    decode_gp_ops = 0
    if absorbed_q.size(0) > 0:
        decode_fma_ops = (
            decode_context_sum * num_heads * (kv_lora_rank + qk_rope_head_dim) * 2
            + decode_context_sum * num_heads * kv_lora_rank * 2
        )
        decode_gp_ops = decode_context_sum * num_heads * 4

    # Projection outputs cross kernel boundaries; cache traffic is added below.
    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids=_mla_excluded_inputs(op_invoke_info))
    if total_tokens > 0:
        properties.memory_read_bytes += bytes_of_tensor(q) // total_tokens * int(projected_kv.size(0))
    cache_entry_size = bytes_of_elements(kv_cache.size(-1), kv_cache.dtype)
    if block_table is not None:
        batch_size = int(block_table.size(0))
    elif request_total_seq_lens is not None:
        batch_size = int(request_total_seq_lens.size(0))
    else:
        batch_size = 1
    # Memory traffic should cover the full cache read upper bound. Using the
    # sparse decode top-k bound here would undercount prefill cache reads.
    kv_read_bytes = batch_size * _mla_metadata_attn_len(kv_cache, block_table) * cache_entry_size
    if kv_read_efficiency_overrides is not None:
        decode, prefill = (override or 1.0 for override in kv_read_efficiency_overrides)
        has_decode, has_prefill = absorbed_q.size(0) > 0, projected_kv.size(0) > 0
        # Mixed or unknown phases use the slowest efficiency for the full-cache bound.
        efficiency = min(decode, prefill) if has_decode == has_prefill else (decode if has_decode else prefill)
        if efficiency != 1.0:
            kv_read_bytes /= efficiency
    properties.memory_read_bytes += kv_read_bytes

    _accumulate_compute_ops(properties, q.dtype, mma_ops=max(prefill_fma_ops, decode_fma_ops))
    _accumulate_compute_ops(properties, softmax_dtype, gp_ops=max(prefill_gp_ops, decode_gp_ops))
    if kv_read_efficiency_overrides is not None:
        _accumulate_compute_ops(properties, torch.float32, gp_ops=decode_context_sum * kv_lora_rank * 3)
    return properties


def _mlapo_properties_helper(
    op_invoke_info: OpInvokeInfo,
    hidden_states,
    kv_a_proj_weight,
    num_heads,
    qk_head_dim,
    qk_rope_head_dim,
    kv_lora_rank,
    q_lora_rank,
) -> OpInvokeInfo.PerformanceProperties:
    num_tokens = hidden_states.size(0)
    hidden_size = hidden_states.size(1)

    total_mma_ops = 0
    total_gp_ops = 0

    # Norm work is separate from the shared Q/KV projection formula below.
    op2_ops = 0 if q_lora_rank is None else num_tokens * q_lora_rank * 5

    # Op4: q_RoPE
    # Each RoPE element (multiply by cos, rotate + multiply by sin, add) is approximated as ~3 FLOPs.
    op4_ops = num_tokens * num_heads * qk_rope_head_dim * 3

    # Op5: kv_a_proj_with_mqa
    # Shapes: (num_tokens, hidden_size) @ (hidden_size, kv_lora_rank + qk_rope_head_dim)

    # Op6: kv_a_layernorm
    op6_ops = num_tokens * kv_lora_rank * 5

    # Op7: k_RoPE
    op7_ops = num_tokens * qk_rope_head_dim * 3

    total_mma_ops += mla_projection_mma_ops(
        num_tokens, hidden_size, q_lora_rank, num_heads, qk_head_dim, kv_lora_rank + qk_rope_head_dim
    )
    total_gp_ops += op2_ops + op4_ops + op6_ops + op7_ops

    fusion_args = get_named_args(op_invoke_info)
    fused_projection = fusion_args.get("kv_b_proj")
    if fused_projection is not None:
        # One kernel: intermediate activations stay internal and cache writes
        # count only the appended rows, never the complete cache allocation.
        cache = fusion_args.get("kv_cache")
        if cache is not None and cache.numel() == 0:
            cache = None
        properties = op_invoke_info.get_memory_access_properties(
            exclude_input_ids={"kv_cache", "kv_b_proj", "w_uk_t"},
            exclude_output_ids={1, 2} if cache is not None else set(),
        )
        prefill, decode = local_mla_phase_token_counts(
            int(num_tokens),
            fusion_args.get("num_prefill_tokens", 0),
            fusion_args.get("num_decode_tokens", 0),
        )
        # Optional: a caller may fuse the projections while leaving the decode
        # absorb weight absent (prefill-only batches), so do not index directly.
        w_uk = fusion_args.get("w_uk_t")
        _accumulate_compute_ops(
            properties,
            _quantized_weight_compute_dtype(fused_projection.dtype),
            mma_ops=2 * prefill * fused_projection.numel() + (2 * decode * w_uk.numel() if w_uk is not None else 0),
        )
        # A mixed batch reads both weight matrices, so these must be independent
        # checks. An ``elif`` would drop the W_UK read whenever Prefill and
        # Decode coexist, while the mma_ops term above already charges both.
        if prefill:
            properties.memory_read_bytes += bytes_of_tensor(fused_projection)
        if decode and w_uk is not None:
            properties.memory_read_bytes += bytes_of_tensor(w_uk)
        if fusion_args.get("projection_weight_scale") is not None:
            total_gp_ops += 2 * (prefill * fused_projection.shape[-1] + decode * num_heads * kv_lora_rank)
        if cache is not None:
            properties.memory_write_bytes += bytes_of_elements(
                num_tokens * (kv_lora_rank + qk_rope_head_dim), cache.dtype
            )
            if fusion_args.get("kv_scale") is not None:
                total_gp_ops += 2 * num_tokens * (kv_lora_rank + qk_rope_head_dim)
    else:
        properties = op_invoke_info.get_memory_access_properties()
        activation_bytes = hidden_states.element_size()
        if q_lora_rank is None:
            q_a_bytes = num_tokens * num_heads * qk_head_dim * activation_bytes
            qa_normed_read_bytes = 0
        else:
            q_a_bytes = num_tokens * q_lora_rank * activation_bytes
            qa_normed_read_bytes = q_a_bytes
        compressed_kv_bytes = num_tokens * (kv_lora_rank + qk_rope_head_dim) * activation_bytes
        properties.memory_readwrite_bytes += 2 * (q_a_bytes + compressed_kv_bytes)
        properties.memory_read_bytes += qa_normed_read_bytes
        properties.extra_static_cost_count += 15

    mma_dtype = _quantized_weight_compute_dtype(kv_a_proj_weight.dtype)
    compute_ops = properties.compute_ops.setdefault(mma_dtype, OpInvokeInfo.ComputeOps())
    compute_ops.mma_ops += total_mma_ops
    compute_ops = properties.compute_ops.setdefault(hidden_states.dtype, OpInvokeInfo.ComputeOps())
    compute_ops.gp_ops += total_gp_ops
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mlapo.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    hidden_states = op_invoke_info.args[0]
    kv_a_proj_weight = op_invoke_info.args[6]
    num_heads = op_invoke_info.args[8]
    qk_head_dim = op_invoke_info.args[9]
    qk_rope_head_dim = op_invoke_info.args[11]
    kv_lora_rank = op_invoke_info.args[12]
    q_lora_rank = op_invoke_info.args[13]

    return _mlapo_properties_helper(
        op_invoke_info,
        hidden_states,
        kv_a_proj_weight,
        num_heads,
        qk_head_dim,
        qk_rope_head_dim,
        kv_lora_rank,
        q_lora_rank,
    )


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mlapo_quant.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    hidden_states = op_invoke_info.args[0]
    kv_a_proj_weight = op_invoke_info.args[6]
    num_heads = op_invoke_info.args[8]
    qk_head_dim = op_invoke_info.args[9]
    qk_rope_head_dim = op_invoke_info.args[11]
    kv_lora_rank = op_invoke_info.args[12]
    q_lora_rank = op_invoke_info.args[13]
    q_a_proj_offset = op_invoke_info.args[15]
    q_b_proj_offset = op_invoke_info.args[17]
    kv_a_proj_offset = op_invoke_info.args[19]
    num_tokens = hidden_states.size(0)
    hidden_size = hidden_states.size(1)
    properties = _mlapo_properties_helper(
        op_invoke_info,
        hidden_states,
        kv_a_proj_weight,
        num_heads,
        qk_head_dim,
        qk_rope_head_dim,
        kv_lora_rank,
        q_lora_rank,
    )
    qdq_op_factor1 = 2 if q_a_proj_offset else 1
    qdq_op_factor2 = 2 if q_b_proj_offset else 1
    qdq_op_factor3 = 2 if kv_a_proj_offset else 1
    if is_fp8_dtype(kv_a_proj_weight.dtype):
        # QDQ for q_a_proj
        quant1_ops = num_tokens * hidden_size
        if q_lora_rank is None:
            dequant1_ops = hidden_size * num_heads * qk_head_dim
            quant2_ops = 0
            dequant2_ops = 0
        else:
            dequant1_ops = hidden_size * q_lora_rank
            quant2_ops = num_tokens * q_lora_rank
            dequant2_ops = q_lora_rank * num_heads * qk_head_dim
        # QDQ for kv_a_proj
        quant3_ops = num_tokens * hidden_size
        dequant3_ops = hidden_size * (kv_lora_rank + qk_rope_head_dim)
    else:
        # QDQ for q_a_proj
        quant1_ops = num_tokens * hidden_size * qdq_op_factor1
        if q_lora_rank is None:
            dequant1_ops = hidden_size * num_heads * qk_head_dim * qdq_op_factor1
            quant2_ops = 0
            dequant2_ops = 0
        else:
            dequant1_ops = hidden_size * q_lora_rank * qdq_op_factor1
            quant2_ops = num_tokens * q_lora_rank * qdq_op_factor2
            dequant2_ops = q_lora_rank * num_heads * qk_head_dim * qdq_op_factor2
        # QDQ for kv_a_proj
        quant3_ops = num_tokens * hidden_size * qdq_op_factor3
        dequant3_ops = hidden_size * (kv_lora_rank + qk_rope_head_dim) * qdq_op_factor3
    total_quant_dequant_ops = quant1_ops + dequant1_ops + quant2_ops + dequant2_ops + quant3_ops + dequant3_ops
    _accumulate_compute_ops(
        properties,
        hidden_states.dtype,
        gp_ops=total_quant_dequant_ops,
    )

    return properties


# Sparse MLA reads a small, index-selected KV working set from paged cache.  The
# roofline model keeps this hardware-agnostic by converting physical KV bytes into
# effective memory bytes with a data-movement efficiency, rather than modeling a
# concrete cache level or DMA pipeline.  Formula: effective_bytes = physical_bytes / eta,
# where eta is a sparse/paged data-movement efficiency in (0, 1].
_SPARSE_MLA_S1_BASE_SIZE = 64
# Reference sparse page count for decode efficiency interpolation.  More selected
# pages slightly improve effective bandwidth because the fixed random-access overhead
# is amortized over more useful KV bytes.
_SPARSE_MLA_REFERENCE_SPARSE_PAGE_COUNT = 16
# Decode sparse-KV reads are highly scattered: the calibrated efficiency is low and
# changes logarithmically with selected page count, with floor/ceil clamps to avoid
# overfitting very small or very large top-k shapes.  Formula:
# eta_decode = clamp(base + scale * log2(page_count / reference_page_count), floor, ceil).
_SPARSE_MLA_PAGED_KV_READ_EFFICIENCY_DECODE_BASE = 0.025
_SPARSE_MLA_PAGED_KV_READ_EFFICIENCY_DECODE_LOG2_PAGE_SCALE = 0.006
_SPARSE_MLA_PAGED_KV_READ_EFFICIENCY_DECODE_FLOOR = 0.015
_SPARSE_MLA_PAGED_KV_READ_EFFICIENCY_DECODE_CEIL = 0.080
# Prefill sparse-KV access is much more sequential across query tokens, so use a
# fixed calibrated efficiency for the current fixed-block-size paged-cache layout.
# Formula: eta_prefill = prefill_eta.
_SPARSE_MLA_PAGED_KV_READ_EFFICIENCY_PREFILL = 0.92
_SPARSE_MLA_SPARSE_INDEX_DTYPE_BYTES = 4


def _sparse_mla_decode_mask(
    query_lens: torch.Tensor,
    is_decode_values: Optional[List[bool]] = None,
) -> torch.Tensor:
    """Return the per-request phase used by sparse MLA analytic accounting.

    Request metadata is authoritative when available because a final chunked-
    prefill block can contain fewer tokens than the predictive decode threshold.
    Older callers without phase metadata retain the query-length heuristic.
    """
    if is_decode_values is None:
        return query_lens < _PREDICTIVE_DECODING_THRESHOLD

    if (
        not isinstance(is_decode_values, (list, tuple))
        or len(is_decode_values) != query_lens.numel()
        or not all(isinstance(value, bool) for value in is_decode_values)
    ):
        raise ValueError(
            "is_decode_values must contain one boolean per sparse MLA request "
            f"(got {is_decode_values!r} for {query_lens.numel()} requests)"
        )

    return torch.tensor(is_decode_values, dtype=torch.bool, device=query_lens.device).reshape(query_lens.shape)


def _sparse_mla_query_tile_count(query_lens: torch.Tensor) -> torch.Tensor:
    """Compute ceil(query_len / S1_BASE_SIZE) for decode KV staging. SparseFlashAttention stages one selected sparse-KV working set per S1 tile, so using tile count rather than token count models reuse across adjacent decode/MTP query tokens."""
    return torch.div(query_lens + _SPARSE_MLA_S1_BASE_SIZE - 1, _SPARSE_MLA_S1_BASE_SIZE, rounding_mode="floor")


def _expected_sparse_page_touches(length: int, selected: int, page_size: int) -> float:
    """Expected pages hit when top-k selects token rows without replacement."""
    if length <= 0 or selected <= 0:
        return 0.0

    def touch_probability(rows):
        if selected > length - rows:
            return 1.0
        # Probability of missing the page: C(length - rows, selected) / C(length, selected).
        log_miss = (
            math.lgamma(length - rows + 1)
            + math.lgamma(length - selected + 1)
            - math.lgamma(length - rows - selected + 1)
            - math.lgamma(length + 1)
        )
        return min(max(-math.expm1(log_miss), 0.0), 1.0)

    pages, tail = divmod(length, page_size)
    touched = pages * touch_probability(page_size)
    if tail:
        touched += touch_probability(tail)
    return min(touched, selected, pages + bool(tail))


def _packed_sparse_mla_read_efficiency_overrides() -> tuple[Optional[float], Optional[float]]:
    config = tensor_cast_config.performance_model.sparse_mla
    overrides = (config.decode_kv_read_efficiency, config.prefill_kv_read_efficiency)
    for phase, override in zip(("decode", "prefill"), overrides):
        if override is not None and (
            not isinstance(override, Real) or isinstance(override, bool) or not 0.0 < override <= 1.0
        ):
            raise ValueError(f"Sparse MLA {phase} KV read efficiency must be in (0, 1], got {override!r}")
    return overrides


def _estimate_sparse_mla_decode_page_efficiency(sparse_page_count: float) -> float:
    """Estimate decode sparse-KV efficiency as clamp(base + scale * log2(page_count / reference), floor, ceil).
    The logarithmic term models random-access overhead being amortized as more useful sparse pages are selected,
    while clamps keep extrapolated very-small and very-large top-k shapes bounded.
    """
    page_count = max(sparse_page_count, 1)
    log2_page_scale = math.log2(page_count / _SPARSE_MLA_REFERENCE_SPARSE_PAGE_COUNT)
    eta = (
        _SPARSE_MLA_PAGED_KV_READ_EFFICIENCY_DECODE_BASE
        + _SPARSE_MLA_PAGED_KV_READ_EFFICIENCY_DECODE_LOG2_PAGE_SCALE * log2_page_scale
    )
    return max(
        _SPARSE_MLA_PAGED_KV_READ_EFFICIENCY_DECODE_FLOOR,
        min(eta, _SPARSE_MLA_PAGED_KV_READ_EFFICIENCY_DECODE_CEIL),
    )


def _estimate_sparse_mla_paged_kv_read_breakdown(
    kv_cache: torch.Tensor,
    block_table: Optional[torch.Tensor],
    request_total_seq_lens: torch.Tensor,
    query_lens: torch.Tensor,
    sparse_topk: Optional[int],
    topk_indices: Optional[torch.Tensor] = None,
    decode_mask: Optional[torch.Tensor] = None,
    kv_read_efficiency_overrides: tuple[Optional[float], Optional[float]] | None = None,
):
    """Break down sparse MLA cache traffic for roofline memory bytes. The helper first caps each request's attention length with sparse_topk, then converts selected KV entries into physical bytes, applies decode/prefill efficiencies separately, and returns effective bytes = physical_bytes / eta so random sparse gathers reduce usable bandwidth without hard-coding a cache level."""
    packed_sparse_kv = kv_read_efficiency_overrides is not None
    block_size = kv_cache.size(1)
    cache_entry_size = bytes_of_elements(kv_cache.size(-1), kv_cache.dtype)
    # Dense MLA has no sparse index indirection, so physical and effective KV read
    # bytes are identical.  Return the same compact schema as sparse mode: effective
    # bytes for the calibrated path, physical bytes for the quant/raw path, and the
    # optional index/table streams consumed by the caller.
    if sparse_topk is None:
        selected_cache_entries = int(torch.sum(request_total_seq_lens).item())
        kv_read_bytes = selected_cache_entries * cache_entry_size
        block_table_read_bytes = 0
        if block_table is not None:
            dense_block_table_entries = (request_total_seq_lens + block_size - 1) // block_size
            block_table_read_bytes = bytes_of_elements(
                int(torch.sum(dense_block_table_entries).item()), block_table.dtype
            )
        return {
            "kv_effective_read_bytes": kv_read_bytes,
            "block_table_read_bytes": block_table_read_bytes,
            "sparse_index_read_bytes": 0,
            "kv_physical_read_bytes": kv_read_bytes,
            "physical_block_table_read_bytes": block_table_read_bytes,
            "physical_sparse_index_read_bytes": 0,
            "kv_selected_entries": selected_cache_entries,
        }

    # Sparse top-k caps the logical attention length.  This is the useful KV work
    # before accounting for paged-cache indirection and sparse gather inefficiency.
    # Formula: attn_len_i = min(request_total_seq_len_i, sparse_topk).
    attn_lens = torch.minimum(
        request_total_seq_lens,
        torch.tensor(sparse_topk, device=request_total_seq_lens.device),
    )
    transfer_size = cache_entry_size
    if packed_sparse_kv:
        sparse_page_counts = torch.tensor(
            [
                _expected_sparse_page_touches(length, selected, block_size)
                for length, selected in zip(request_total_seq_lens.tolist(), attn_lens.tolist())
            ],
            dtype=torch.float64,
            device=attn_lens.device,
        )
        # The gather transfers independently aligned packed records, not entire pages.
        transfer_size = (cache_entry_size + 31) // 32 * 32
    else:
        sparse_page_counts = torch.div(attn_lens + block_size - 1, block_size, rounding_mode="floor")

    # raw_* is the unoptimized selected-KV traffic: every query token reads its own
    # sparse KV set.  It is kept for the quant MLA path, whose calibration still uses
    # the older selected-KV accounting.  Formula: raw_entries = sum_i(query_len_i * attn_len_i).
    raw_sparse_cache_entries = query_lens.to(attn_lens.dtype) * attn_lens
    raw_selected_cache_entries = int(torch.sum(raw_sparse_cache_entries).item())
    raw_selected_kv_physical_read_bytes = raw_selected_cache_entries * cache_entry_size

    is_decode = _sparse_mla_decode_mask(query_lens) if decode_mask is None else decode_mask
    # Decode kernels stage sparse KV per S1 tile, so multiple adjacent query tokens can
    # reuse the same selected pages.  Prefill keeps per-token accounting because its
    # query dimension is already large enough to expose mostly sequential access.
    # Formula: selected_entries = sum_i(query_units_i * attn_len_i), where decode
    # query_units_i = ceil(query_len_i / S1_BASE_SIZE), prefill query_units_i = query_len_i.
    cache_read_query_units = query_lens.clone()
    if torch.any(is_decode).item():
        cache_read_query_units[is_decode] = _sparse_mla_query_tile_count(query_lens[is_decode])
    sparse_cache_entries = cache_read_query_units.to(attn_lens.dtype) * attn_lens
    selected_cache_entries = int(torch.sum(sparse_cache_entries).item())

    is_prefill = ~is_decode
    decode_entries = int(torch.sum(sparse_cache_entries[is_decode]).item()) if torch.any(is_decode).item() else 0
    prefill_entries = int(torch.sum(sparse_cache_entries[is_prefill]).item()) if torch.any(is_prefill).item() else 0
    decode_physical_read_bytes = decode_entries * transfer_size
    prefill_physical_read_bytes = prefill_entries * transfer_size

    # Apply efficiency separately for decode and prefill so mixed batches do not get
    # a single blended coefficient before the physical byte split is known.
    # Formula: physical_bytes = selected_entries * cache_entry_size.
    decode_override, prefill_override = kv_read_efficiency_overrides or (None, None)
    decode_efficiency = 1.0
    if decode_entries > 0:
        decode_sparse_page_count = torch.max(sparse_page_counts[is_decode]).item()
        decode_efficiency = decode_override or _estimate_sparse_mla_decode_page_efficiency(decode_sparse_page_count)
    prefill_efficiency = 1.0
    if prefill_entries > 0:
        prefill_efficiency = prefill_override or _SPARSE_MLA_PAGED_KV_READ_EFFICIENCY_PREFILL

    # Effective bytes are the physical bytes divided by data-movement efficiency; the
    # analytic roofline then treats them as ordinary memory traffic.  Formula:
    # effective_bytes = decode_physical_bytes / eta_decode + prefill_physical_bytes / eta_prefill.
    selected_kv_effective_read_bytes = (
        decode_physical_read_bytes / decode_efficiency + prefill_physical_read_bytes / prefill_efficiency
    )
    # If topk_indices is not passed as an input tensor, account for the implicit sparse
    # index stream consumed by the kernel.  Explicit topk_indices are already covered by
    # get_memory_access_properties().
    sparse_index_read_bytes = 0
    physical_sparse_index_read_bytes = 0
    if topk_indices is None:
        sparse_index_read_bytes = selected_cache_entries * _SPARSE_MLA_SPARSE_INDEX_DTYPE_BYTES
        physical_sparse_index_read_bytes = raw_selected_cache_entries * _SPARSE_MLA_SPARSE_INDEX_DTYPE_BYTES

    def table_read_bytes(query_units):
        if block_table is None:
            return 0
        entries = torch.sum(query_units.to(sparse_page_counts.dtype) * sparse_page_counts).item()
        if packed_sparse_kv:
            return entries * block_table.element_size()
        return bytes_of_elements(int(entries), block_table.dtype)

    return {
        "kv_effective_read_bytes": selected_kv_effective_read_bytes,
        "block_table_read_bytes": table_read_bytes(cache_read_query_units),
        "sparse_index_read_bytes": sparse_index_read_bytes,
        "kv_physical_read_bytes": raw_selected_kv_physical_read_bytes,
        "physical_block_table_read_bytes": table_read_bytes(query_lens),
        "physical_sparse_index_read_bytes": physical_sparse_index_read_bytes,
        "kv_selected_entries": selected_cache_entries,
    }


def _multihead_latent_attention_properties_helper(
    op_invoke_info: OpInvokeInfo,
    softmax_dtype: torch.dtype,
    enable_sparse_mla_paged_kv_efficiency: bool = True,
) -> OpInvokeInfo.PerformanceProperties:
    # 1. Argument and Dimension Extraction
    assert len(op_invoke_info.args) >= 10
    (
        q,
        projected_kv,
        absorbed_q,
        kv_cache,
        block_table,
        query_start_loc,
        request_total_seq_lens,
        query_lens,
        v_head_dim,
        kv_lora_rank,
        *rest,
    ) = op_invoke_info.args

    topk_limit = rest[0] if len(rest) > 0 else None
    topk_indices = rest[1] if len(rest) > 1 else None

    packed_sparse_kv = op_invoke_info.kwargs.get("packed_sparse_kv", False)
    overrides = _packed_sparse_mla_read_efficiency_overrides() if packed_sparse_kv else None

    # Extract dimensions from input tensors.
    num_heads = _mla_num_heads(op_invoke_info)
    q_head_dim = q.size(2)
    # The absorbed query carries logical width, which differs from packed row storage.
    qk_rope_head_dim = (absorbed_q if packed_sparse_kv else kv_cache).size(-1) - kv_lora_rank
    sparse_topk = topk_indices.shape[-1] if topk_indices is not None else topk_limit

    if _mla_lengths_unavailable(request_total_seq_lens, query_lens, packed_sparse_kv):
        return _mla_metadata_properties(
            op_invoke_info,
            softmax_dtype,
            q,
            projected_kv,
            absorbed_q,
            kv_cache,
            block_table,
            request_total_seq_lens,
            v_head_dim,
            kv_lora_rank,
            _mla_sparse_topk(topk_limit, topk_indices),
            int(qk_rope_head_dim),
            overrides,
        )

    # 2. Separate Prefill and Decode Sequences.
    # q_len == 5 with a long active context is the MTP target decode shape in SFA traces.
    num_tokens_per_seq = query_lens
    is_decode = _sparse_mla_decode_mask(
        num_tokens_per_seq,
        op_invoke_info.kwargs.get("is_decode_values"),
    )
    is_prefill = ~is_decode

    total_fma_ops = 0
    total_gp_ops = 0
    # Cache/table traffic is added below. Decode consumes absorbed_q; only
    # prefill reads the original query rows.
    exclude_input_ids = _mla_excluded_inputs(op_invoke_info)

    # 3. Calculate FLOPs for the Prefill Phase
    num_prefill_tokens = torch.sum(num_tokens_per_seq[is_prefill]).item()
    if num_prefill_tokens > 0:
        prefill_request_total_seq_lens = request_total_seq_lens[is_prefill]
        prefill_num_tokens_per_seq = num_tokens_per_seq[is_prefill]

        # For attention ops, we need the sum of (query_len * key_len) over the batch
        prefill_attn_len = (
            torch.clamp(prefill_request_total_seq_lens, max=sparse_topk)
            if sparse_topk is not None
            else prefill_request_total_seq_lens
        )
        prefill_context_sum = torch.sum(prefill_num_tokens_per_seq.to(prefill_attn_len.dtype) * prefill_attn_len).item()

        if (pairs := op_invoke_info.kwargs.get("context_pairs")) is not None:
            prefill_context_sum = sum(value for value, decode in zip(pairs, is_decode.tolist()) if not decode)

        # Op 2: Score calculation: `q @ K`
        prefill_op2_ops = prefill_context_sum * num_heads * q_head_dim * 2

        # Op 3: Softmax
        prefill_op3_ops = prefill_context_sum * num_heads * 4

        # Op 4: Score aggregation: `Scores @ V`
        prefill_op4_ops = prefill_context_sum * num_heads * v_head_dim * 2

        total_fma_ops += prefill_op2_ops + prefill_op4_ops
        total_gp_ops += prefill_op3_ops

    # 4. Calculate FLOPs for the Decode Phase
    num_decode_tokens = torch.sum(num_tokens_per_seq[is_decode]).item()
    if num_decode_tokens > 0:
        decode_request_total_seq_lens = request_total_seq_lens[is_decode]
        decode_num_tokens_per_seq = num_tokens_per_seq[is_decode]

        # The total number of key/value tokens to attend to across all decode sequences
        decode_attn_len = (
            torch.clamp(decode_request_total_seq_lens, max=sparse_topk)
            if sparse_topk is not None
            else decode_request_total_seq_lens
        )
        decode_context_sum = torch.sum(decode_num_tokens_per_seq.to(decode_attn_len.dtype) * decode_attn_len).item()

        if (pairs := op_invoke_info.kwargs.get("context_pairs")) is not None:
            decode_context_sum = sum(value for value, decode in zip(pairs, is_decode.tolist()) if decode)

        # Core decode attention consumes the already absorbed query and latent KV.
        decode_op2_ops = decode_context_sum * num_heads * (kv_lora_rank + qk_rope_head_dim) * 2

        # Op 3: Softmax
        decode_op3_ops = decode_context_sum * num_heads * 4

        # Op 4: `Scores @ v_cache`
        decode_op4_ops = decode_context_sum * num_heads * kv_lora_rank * 2

        total_fma_ops += decode_op2_ops + decode_op4_ops
        total_gp_ops += decode_op3_ops

    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids=exclude_input_ids)
    if q.size(0) > 0:
        properties.memory_read_bytes += bytes_of_tensor(q) // int(q.size(0)) * int(projected_kv.size(0))

    # Estimate paged sparse-KV reads with a local page efficiency. Decode shapes reuse
    # the staged sparse KV set across an S1 tile, while prefill reads scale with query tokens.
    sparse_mla_paged_kv = _estimate_sparse_mla_paged_kv_read_breakdown(
        kv_cache,
        block_table,
        request_total_seq_lens,
        query_lens,
        sparse_topk,
        topk_indices,
        is_decode,
        overrides,
    )
    if enable_sparse_mla_paged_kv_efficiency or packed_sparse_kv:
        properties.memory_read_bytes += (
            sparse_mla_paged_kv["kv_effective_read_bytes"]
            + sparse_mla_paged_kv["block_table_read_bytes"]
            + sparse_mla_paged_kv["sparse_index_read_bytes"]
        )
    else:
        properties.memory_read_bytes += (
            sparse_mla_paged_kv["kv_physical_read_bytes"]
            + sparse_mla_paged_kv["physical_block_table_read_bytes"]
            + sparse_mla_paged_kv["physical_sparse_index_read_bytes"]
        )

    if packed_sparse_kv:
        dequant_ops = sparse_mla_paged_kv["kv_selected_entries"] * kv_lora_rank * 3
        _accumulate_compute_ops(properties, torch.float32, gp_ops=dequant_ops)
        _accumulate_compute_ops(properties, q.dtype, mma_ops=total_fma_ops)
        _accumulate_compute_ops(properties, softmax_dtype, gp_ops=total_gp_ops)
    else:
        properties.compute_ops.setdefault(q.dtype, OpInvokeInfo.ComputeOps()).mma_ops = total_fma_ops
        properties.compute_ops.setdefault(softmax_dtype, OpInvokeInfo.ComputeOps()).gp_ops = total_gp_ops

    return properties


def _mla_input_projection_properties(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    # Quant variants append scales/offsets after this structural prefix.
    activation, weight, num_tokens, _layout = op_invoke_info.args[:4]
    sibling_tokens = 0
    if len(op_invoke_info.args) > 4 and not isinstance(op_invoke_info.args[4], torch.Tensor):
        sibling_tokens = int(op_invoke_info.args[4])
    # Read phase-local activation rows, weights and quant metadata, and write
    # the materialized projection output consumed by the attention kernel.
    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={0})
    compute_ops = properties.compute_ops.setdefault(activation.dtype, OpInvokeInfo.ComputeOps())
    is_kv = "mla_kv_projection" in str(op_invoke_info.func)
    prefill_tokens = int(num_tokens) if is_kv else sibling_tokens
    decode_tokens = sibling_tokens if is_kv else int(num_tokens)
    prefill_local, decode_local = local_mla_phase_token_counts(int(activation.size(0)), prefill_tokens, decode_tokens)
    token_count = prefill_local if is_kv else decode_local
    if token_count == 0:
        return OpInvokeInfo.PerformanceProperties()
    properties.memory_read_bytes += bytes_of_tensor(activation) // int(activation.size(0)) * token_count
    compute_ops.mma_ops = token_count * int(weight.numel()) * 2
    if "_quant" in str(op_invoke_info.func):
        if weight.ndim == 2:
            compute_ops.gp_ops = token_count * int(weight.shape[1]) * 2
        else:
            compute_ops.gp_ops = token_count * int(weight.shape[0]) * int(weight.shape[-1]) * 2
    return properties


def _mla_v_up_projection_properties(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    attention_output, w_uv = op_invoke_info.args
    if attention_output.size(0) == 0:
        return OpInvokeInfo.PerformanceProperties()
    properties = op_invoke_info.get_memory_access_properties()
    compute_ops = properties.compute_ops.setdefault(attention_output.dtype, OpInvokeInfo.ComputeOps())
    compute_ops.mma_ops = int(attention_output.size(0)) * int(w_uv.numel()) * 2
    if "_quant" in str(op_invoke_info.func):
        compute_ops.gp_ops = int(attention_output.size(0)) * int(w_uv.size(0)) * int(w_uv.size(1)) * 2
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mla_kv_projection.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    return _mla_input_projection_properties(op_invoke_info)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mla_kv_projection_quant.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    return _mla_input_projection_properties(op_invoke_info)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mla_q_absorb_projection.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    return _mla_input_projection_properties(op_invoke_info)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mla_q_absorb_projection_quant.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    return _mla_input_projection_properties(op_invoke_info)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mla_v_up_projection.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    return _mla_v_up_projection_properties(op_invoke_info)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mla_v_up_projection_quant.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    return _mla_v_up_projection_properties(op_invoke_info)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mla_merge_phase_outputs.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    return OpInvokeInfo.PerformanceProperties()


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.multihead_latent_attention_with_lse.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.multihead_latent_attention.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    q = op_invoke_info.args[0]
    return _multihead_latent_attention_properties_helper(op_invoke_info, q.dtype)


def _calculate_mla_quant_ops(
    op_invoke_info: OpInvokeInfo,
    num_heads: int,
    v_head_dim: int,
    request_total_seq_lens: torch.Tensor,
    query_lens: torch.Tensor,
    out_dtype: torch.dtype,
    q_dtype: torch.dtype,
) -> int:
    """
    Calculate quantization/dequantization ops for MLA quantization.
    Check `torch.ops.tensor_cast.multihead_latent_attention_quant` docstring for details.
    """
    # Separate prefill and decode sequences.
    num_tokens_per_seq = query_lens
    is_decode = _sparse_mla_decode_mask(
        num_tokens_per_seq,
        op_invoke_info.kwargs.get("is_decode_values"),
    )
    is_prefill = ~is_decode

    total_quant_dequant_ops = 0

    # Calculate quant/dequant ops for prefill phase
    num_prefill_tokens = torch.sum(num_tokens_per_seq[is_prefill]).item()
    if num_prefill_tokens > 0:
        prefill_request_total_seq_lens = request_total_seq_lens[is_prefill]
        prefill_num_tokens_per_seq = num_tokens_per_seq[is_prefill]
        prefill_context_sum = torch.sum(
            prefill_num_tokens_per_seq.to(prefill_request_total_seq_lens.dtype) * prefill_request_total_seq_lens
        ).item()

        # Quantization of attention probabilities (softmax output)
        # Number of elements: prefill_context_sum * num_heads
        quant_attention_prob_ops = prefill_context_sum * num_heads * 2

        total_quant_dequant_ops += quant_attention_prob_ops

    # Calculate quant/dequant ops for decode phase
    num_decode_tokens = torch.sum(num_tokens_per_seq[is_decode]).item()
    if num_decode_tokens > 0:
        decode_request_total_seq_lens = request_total_seq_lens[is_decode]
        decode_num_tokens_per_seq = num_tokens_per_seq[is_decode]
        decode_context_sum = torch.sum(
            decode_num_tokens_per_seq.to(decode_request_total_seq_lens.dtype) * decode_request_total_seq_lens
        ).item()

        # Quantization of attention probabilities (softmax output)
        # Number of elements: decode_context_sum * num_heads
        quant_attention_prob_ops = decode_context_sum * num_heads * 2

        total_quant_dequant_ops += quant_attention_prob_ops

    # Optional final output dtype conversion (both prefill and decode).
    if out_dtype is not None and out_dtype != q_dtype:
        total_tokens = torch.sum(num_tokens_per_seq).item()
        # Number of elements: total_tokens * num_heads * v_head_dim
        quant_output_ops = total_tokens * num_heads * v_head_dim * 2
        total_quant_dequant_ops += quant_output_ops

    return total_quant_dequant_ops


def _calculate_mla_metadata_quant_ops(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table,
    projected_kv,
    absorbed_q,
    num_heads: int,
    v_head_dim: int,
    sparse_topk: Optional[int],
    out_dtype: torch.dtype,
    q_dtype: torch.dtype,
) -> int:
    total_tokens = int(q.size(0))
    prefill_attn_len = _mla_metadata_sparse_attn_len(kv_cache, block_table, sparse_topk)
    decode_attn_len = _mla_metadata_sparse_attn_len(kv_cache, block_table, sparse_topk)
    prefill_context_sum = total_tokens * prefill_attn_len
    decode_context_sum = total_tokens * decode_attn_len

    prefill_ops = 0
    if projected_kv.size(0) > 0:
        prefill_ops = prefill_context_sum * num_heads * 2

    decode_ops = 0
    if absorbed_q.size(0) > 0:
        decode_ops = decode_context_sum * num_heads * 2

    total_quant_dequant_ops = max(prefill_ops, decode_ops)
    if out_dtype is not None and out_dtype != q_dtype:
        total_quant_dequant_ops += total_tokens * num_heads * v_head_dim * 2
    return total_quant_dequant_ops


def _mla_quant_analytic_properties(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    """Shared analytic properties for dense and sparse quant MLA handlers.

    The packed sparse layout adds gather, KV dequantization and calibrated traffic.
    """
    q = op_invoke_info.args[0]
    projected_kv = op_invoke_info.args[1]
    absorbed_q = op_invoke_info.args[2]
    kv_cache = op_invoke_info.args[3]
    request_total_seq_lens = op_invoke_info.args[6]
    query_lens = op_invoke_info.args[7]
    v_head_dim = op_invoke_info.args[8]
    out_dtype = op_invoke_info.kwargs.get("out_dtype")
    if out_dtype is None and len(op_invoke_info.args) > 22:
        out_dtype = op_invoke_info.args[22]

    if out_dtype is None or out_dtype == q.dtype:
        # use half as default softmax dtype
        softmax_dtype = torch.half
    else:
        softmax_dtype = out_dtype

    # Unpacked quant MLA keeps raw KV traffic. Packed sparse MLA uses calibrated effective bytes.
    properties = _multihead_latent_attention_properties_helper(
        op_invoke_info,
        softmax_dtype,
        enable_sparse_mla_paged_kv_efficiency=False,
    )

    num_heads = _mla_num_heads(op_invoke_info)

    # Calculate additional quant/dequant ops
    packed_sparse_kv = op_invoke_info.kwargs.get("packed_sparse_kv", False)
    topk_limit = op_invoke_info.args[10] if len(op_invoke_info.args) > 10 else None
    topk_indices = op_invoke_info.args[11] if len(op_invoke_info.args) > 11 else None
    if _mla_lengths_unavailable(request_total_seq_lens, query_lens, packed_sparse_kv):
        total_quant_dequant_ops = _calculate_mla_metadata_quant_ops(
            q,
            kv_cache,
            op_invoke_info.args[4],
            projected_kv,
            absorbed_q,
            num_heads,
            v_head_dim,
            _mla_sparse_topk(topk_limit, topk_indices),
            out_dtype,
            q.dtype,
        )
    else:
        sparse_topk = _mla_sparse_topk(topk_limit, topk_indices) if packed_sparse_kv else None
        if sparse_topk is not None:
            request_total_seq_lens = request_total_seq_lens.clamp(max=sparse_topk)
        total_quant_dequant_ops = _calculate_mla_quant_ops(
            op_invoke_info,
            num_heads,
            v_head_dim,
            request_total_seq_lens,
            query_lens,
            out_dtype,
            q.dtype,
        )

    # Add all quantization/dequantization ops to gp_ops
    _accumulate_compute_ops(
        properties,
        softmax_dtype,
        gp_ops=total_quant_dequant_ops,
    )

    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.multihead_latent_attention_hif8_kv_with_lse.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.multihead_latent_attention_hif8_kv.default)
def _hif8_kv_mla_properties(info):
    # Do not inherit BF16 sparse-kernel fitted memory efficiency for an unverified
    # HIF8 storage kernel. Use the existing physical/raw sparse read formula.
    properties = _multihead_latent_attention_properties_helper(info, torch.bfloat16, False)
    named = get_named_args(info)
    cache = named["kv_cache"]
    seq_lens, query_lens = named["seq_lens"], named["query_lens"]
    if _tensor_value_unavailable(seq_lens) or _tensor_value_unavailable(query_lens):
        batch = named["block_table"].shape[0]
        elements = batch * _mla_metadata_attn_len(cache, named["block_table"]) * cache.shape[-1]
    else:
        topk = named["topk_indices"].shape[-1] if named["topk_indices"] is not None else named["topk_limit"]
        breakdown = _estimate_sparse_mla_paged_kv_read_breakdown(
            cache,
            named["block_table"],
            seq_lens,
            query_lens,
            topk,
            named["topk_indices"],
            _sparse_mla_decode_mask(query_lens, named.get("is_decode_values")),
        )
        elements = breakdown["kv_physical_read_bytes"]  # uint8, one byte per value
    _accumulate_compute_ops(properties, torch.float32, gp_ops=3 * elements)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.multihead_latent_attention_quant_with_lse.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.multihead_latent_attention_quant.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    return _mla_quant_analytic_properties(op_invoke_info)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mla_sparse_attention.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    # Sparse MLA (DSA / SFA path) shares the dense bf16 analytic accounting; the
    # sparse variant only changes which NPU attention kernel the empirical path
    # maps to (SparseFlashAttention vs FusedInferAttentionScore).
    q = op_invoke_info.args[0]
    return _multihead_latent_attention_properties_helper(op_invoke_info, q.dtype)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mla_sparse_attention_quant.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    return _mla_quant_analytic_properties(op_invoke_info)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 3
    x = op_invoke_info.args[0]
    w = op_invoke_info.args[1]
    bias = op_invoke_info.args[2]
    assert len(x) == len(w) == len(bias)
    properties = op_invoke_info.get_memory_access_properties()
    for xi, wi, biasi in zip(x, w, bias):
        properties_i = _mm_properties_helper(op_invoke_info, xi, wi, biasi)
        properties.combine(properties_i, compute_only=True)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_quant.packed)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_quant.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 8
    x = op_invoke_info.args[0]
    w = op_invoke_info.args[1]
    w_offset = op_invoke_info.args[3]
    bias = op_invoke_info.args[6]
    assert len(x) == len(w) == len(w_offset) == len(bias)

    properties = op_invoke_info.get_memory_access_properties()
    for xi, wi, w_offseti, biasi in zip(x, w, w_offset, bias):
        properties_i = _static_quant_linear_properties_helper(
            op_invoke_info,
            xi,
            wi,
            w_offseti,
            biasi,
            weight_is_packed_4bit=False,
            requires_explicit_dequant=False,
        )
        properties.combine(properties_i, compute_only=True)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_quant_int4.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 8
    x = op_invoke_info.args[0]
    w = op_invoke_info.args[1]
    w_offset = op_invoke_info.args[3]
    bias = op_invoke_info.args[6]
    assert len(x) == len(w) == len(w_offset) == len(bias)

    properties = op_invoke_info.get_memory_access_properties()
    for xi, wi, w_offseti, biasi in zip(x, w, w_offset, bias):
        properties_i = _static_quant_linear_properties_helper(
            op_invoke_info,
            xi,
            wi,
            w_offseti,
            biasi,
            weight_is_packed_4bit=True,
            requires_explicit_dequant=True,
        )
        properties.combine(properties_i, compute_only=True)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_fp8.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 6
    x = op_invoke_info.args[0]
    w = op_invoke_info.args[1]
    bias = op_invoke_info.args[4]
    assert len(x) == len(w) == len(bias)
    properties = op_invoke_info.get_memory_access_properties()
    for xi, wi, biasi in zip(x, w, bias):
        properties_i = _static_quant_linear_properties_helper(
            op_invoke_info,
            xi,
            wi,
            None,
            biasi,
            weight_is_packed_4bit=False,
            requires_explicit_dequant=False,
        )
        properties.combine(properties_i, compute_only=True)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_mxfp8.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_mxfp4.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 6
    x = op_invoke_info.args[0]
    w = op_invoke_info.args[1]
    w_scale = op_invoke_info.args[2]
    x_scale = op_invoke_info.args[3]
    bias = op_invoke_info.args[4]
    assert len(x) == len(w) == len(w_scale) == len(x_scale) == len(bias)
    properties = op_invoke_info.get_memory_access_properties()
    for xi, wi, w_scalei, x_scalei, biasi in zip(x, w, w_scale, x_scale, bias):
        properties_i = _mx_linear_properties_helper(op_invoke_info, xi, wi, x_scalei, w_scalei, biasi)
        properties.combine(properties_i, compute_only=True)
    return properties


def _swiglu_epilogue_dtype(op_invoke_info: OpInvokeInfo, out_dtype_arg_index: int) -> torch.dtype:
    """Return the vector compute dtype for a grouped SwiGLU epilogue.

    FX preserves keyword arguments while direct custom-op calls may pass them
    positionally.  In either case an omitted out_dtype means the performance
    model uses the common BF16 epilogue rather than the quantized MMA payload.
    """
    out_dtype = op_invoke_info.kwargs.get("out_dtype")
    if out_dtype is None and len(op_invoke_info.args) > out_dtype_arg_index:
        out_dtype = op_invoke_info.args[out_dtype_arg_index]
    return out_dtype or torch.bfloat16


def _swiglu_clamp_enabled(op_invoke_info: OpInvokeInfo) -> bool:
    """Return whether this grouped SwiGLU epilogue carries an enabled clamp.

    The kw-only ``swiglu_limit`` defaults to ``None`` on the fused GMM+SwiGLU
    ops; any explicit limit enables the two clamp comparisons on both gate and
    up before SiLU/multiply.  The legacy ``grouped_matmul_quant_swiglu.quantized``
    op instead defaults its positional limit to ``0.0`` and only enables the
    clamp when the limit is positive.
    """
    limit = op_invoke_info.kwargs.get("swiglu_limit")
    if limit is None and len(op_invoke_info.args) > 8:
        limit = op_invoke_info.args[8]
    if limit is None:
        return False
    if op_invoke_info.func == torch.ops.tensor_cast.grouped_matmul_quant_swiglu.quantized:
        return limit > 0
    return True


@dataclass
class _GroupedMatmulContext:
    x: torch.Tensor
    w: torch.Tensor
    bias: Optional[torch.Tensor]
    w_offset: Optional[torch.Tensor]
    w_scale: Optional[torch.Tensor]
    x_scale: Optional[torch.Tensor]
    is_int4_weight: bool


def _grouped_matmul_properties_helper(
    op_invoke_info: OpInvokeInfo,
    context: _GroupedMatmulContext,
) -> OpInvokeInfo.PerformanceProperties:
    return _mm_properties_helper(op_invoke_info, context.x, context.w, context.bias)


def _grouped_static_quant_matmul_properties_helper(
    op_invoke_info: OpInvokeInfo,
    context: _GroupedMatmulContext,
) -> OpInvokeInfo.PerformanceProperties:
    return _static_quant_linear_properties_helper(
        op_invoke_info,
        context.x,
        context.w,
        context.w_offset,
        context.bias,
        weight_is_packed_4bit=context.is_int4_weight,
        requires_explicit_dequant=context.is_int4_weight,
    )


def _grouped_mx_matmul_properties_helper(
    op_invoke_info: OpInvokeInfo,
    context: _GroupedMatmulContext,
) -> OpInvokeInfo.PerformanceProperties:
    assert context.w_scale is not None and context.x_scale is not None
    return _mx_linear_properties_helper(
        op_invoke_info,
        context.x,
        context.w,
        context.x_scale,
        context.w_scale,
        context.bias,
    )


@dataclass
class _SwiGLUFusionConfig:
    bias: List[Optional[torch.Tensor]]
    matmul_helper: Callable[[OpInvokeInfo, _GroupedMatmulContext], OpInvokeInfo.PerformanceProperties]
    is_int4_weight: bool
    w_offset: Optional[List[Optional[torch.Tensor]]] = None
    w_scale: Optional[List[torch.Tensor]] = None
    x_scale: Optional[List[torch.Tensor]] = None
    epilogue_dtype: Optional[torch.dtype] = None
    post_quant_group_size: Optional[int] = None


def _swiglu_fusion_properties_helper(
    op_invoke_info: OpInvokeInfo,
    x: List[torch.Tensor],
    w: List[torch.Tensor],
    config: _SwiGLUFusionConfig,
) -> OpInvokeInfo.PerformanceProperties:
    """
    Common performance modeling logic for all grouped_matmul_*_swiglu variants.

    Args:
        config: Quantization and epilogue settings shared by all grouped matmuls.
    """
    if not x:
        dtype = torch.float32
        properties = op_invoke_info.get_memory_access_properties()
        properties.compute_ops[dtype] = OpInvokeInfo.ComputeOps()
        return properties

    # Quantized grouped matmul inputs carry the MMA payload dtype (FP8/INT4),
    # while SwiGLU is evaluated on the GEMM epilogue/output values.  Keep the
    # latter in a GP bucket with a device peak (normally BF16/FP16), rather
    # than silently dropping it when the device has no FP8/INT4 vector peak.
    dtype = config.epilogue_dtype if config.epilogue_dtype is not None else x[0].dtype
    total_swiglu_ops = 0
    total_post_quant_ops = 0
    # SiLU (~6 FLOPs) + Gate Mul (1 FLOP) = 7 FLOPs per output; an enabled
    # clamped SwiGLU adds four clamp comparisons (gate/up min/max bounds).
    swiglu_ops_per_output = 11 if _swiglu_clamp_enabled(op_invoke_info) else 7
    properties = op_invoke_info.get_memory_access_properties()

    count = len(x)

    for i in range(count):
        xi = x[i]
        wi = w[i]
        biasi = config.bias[i] if (config.bias and i < len(config.bias)) else None
        w_offseti = config.w_offset[i] if (config.w_offset and i < len(config.w_offset)) else None
        w_scalei = config.w_scale[i] if (config.w_scale and i < len(config.w_scale)) else None
        x_scalei = config.x_scale[i] if (config.x_scale and i < len(config.x_scale)) else None

        # 1. Calculate MatMul Costs
        props_i = config.matmul_helper(
            op_invoke_info,
            _GroupedMatmulContext(
                x=xi,
                w=wi,
                bias=biasi,
                w_offset=w_offseti,
                w_scale=w_scalei,
                x_scale=x_scalei,
                is_int4_weight=config.is_int4_weight,
            ),
        )

        properties.combine(props_i, compute_only=True)

        # 2. Calculate SwiGLU Activation Costs (Internal Logic)
        M = xi.shape[0]
        k = xi.size(1)

        if k > 0 and wi.numel() > 0:
            n_total = 0
            if config.is_int4_weight:
                # Quantized (Int4/MXFP4): Infer logical N from packed storage
                pack_factor = (wi.element_size() * 8) // 4
                logical_total = wi.numel() * pack_factor
                if logical_total % k == 0:
                    n_total = logical_total // k
            else:
                # Non-quantized: Use physical shape directly
                if wi.dim() == 2:
                    n_total = wi.shape[1]
                else:
                    n_total = wi.shape[-1]

                # Safety fallback for shape mismatches
                if wi.dim() == 2 and wi.shape[0] != k and wi.numel() % k == 0:
                    n_total = wi.numel() // k

            if n_total > 0:
                n_gate = n_total // 2
                total_swiglu_ops += M * n_gate * swiglu_ops_per_output
                if config.post_quant_group_size is not None:
                    group_size = config.post_quant_group_size
                    total_post_quant_ops += 2 * M * n_gate + M * math.ceil(n_gate / group_size)

    # 3. Accumulate SwiGLU and native post-SwiGLU MX quant epilogue work.
    _accumulate_compute_ops(properties, dtype, gp_ops=total_swiglu_ops + total_post_quant_ops)

    return properties


def _symmetric_quant_scale_shape(x_shape: torch.Size, dims: list[int]) -> torch.Size:
    if not dims:
        return torch.Size([])
    scale_shape = list(x_shape)
    for dim in dims:
        scale_shape[dim] = 1
    return torch.Size(scale_shape)


def _m3_swiglu_quant_properties_helper(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    """Model fused M3 SwiGLU + post activation quant."""
    gate = op_invoke_info.args[0]
    dtype = gate.dtype
    properties = op_invoke_info.get_memory_access_properties()

    n = gate.shape[-1] if gate.ndim > 0 else 0
    m = gate.numel() // n if n > 0 else 0
    _accumulate_compute_ops(properties, dtype, gp_ops=m * n * 7)

    scale_shape = _symmetric_quant_scale_shape(gate.shape, [-1])
    quant_info = OpInvokeInfo(
        torch.ops.tensor_cast.dynamic_quantize_symmetric.default,
        (gate, [-1]),
        {"scale_dtype": torch.float32, "out_dtype": torch.int8},
        (
            torch.empty(gate.shape, dtype=torch.int8, device=gate.device),
            torch.empty(scale_shape, dtype=torch.float32, device=gate.device),
        ),
    )
    properties.combine(quant_info.get_memory_access_properties())
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.m3_swiglu.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    """Model MiniMax-M3 SwiGLU-OAI: clamp, sigmoid gate, up+1, and multiply."""
    gate = op_invoke_info.args[0]
    dtype = gate.dtype
    properties = op_invoke_info.get_memory_access_properties()

    n = gate.shape[-1] if gate.ndim > 0 else 0
    m = gate.numel() // n if n > 0 else 0
    _accumulate_compute_ops(properties, dtype, gp_ops=m * n * 7)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.clamped_swiglu.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    """Model clamp(gate), clamp(up), SiLU(gate), and their product."""
    gate, up, _ = op_invoke_info.args
    properties = op_invoke_info.get_memory_access_properties()
    dtype = gate.dtype if gate.dtype == up.dtype else torch.float32
    _accumulate_compute_ops(properties, dtype, gp_ops=up.numel() * 11)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.swiglu_step.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    """Charge one SiLU, three bound comparisons and one multiply per element."""
    n = get_named_args(op_invoke_info)["gate"].numel()
    properties = op_invoke_info.get_memory_access_properties()
    _accumulate_compute_ops(properties, torch.float32, gp_ops=_elementwise_silu_ops(n) + 4 * n)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.m3_swiglu_quant.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    return _m3_swiglu_quant_properties_helper(op_invoke_info)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_swiglu.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    # Args: (x, w, bias)
    return _swiglu_fusion_properties_helper(
        op_invoke_info,
        op_invoke_info.args[0],
        op_invoke_info.args[1],
        _SwiGLUFusionConfig(
            bias=op_invoke_info.args[2],
            matmul_helper=_grouped_matmul_properties_helper,
            is_int4_weight=False,
        ),
    )


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    # Args: (x, w, w_scale, w_offset, x_scale, x_offset, bias, out_dtype)
    return _swiglu_fusion_properties_helper(
        op_invoke_info,
        op_invoke_info.args[0],
        op_invoke_info.args[1],
        _SwiGLUFusionConfig(
            bias=op_invoke_info.args[6],
            matmul_helper=_grouped_static_quant_matmul_properties_helper,
            is_int4_weight=False,
            w_offset=op_invoke_info.args[3],
            epilogue_dtype=_swiglu_epilogue_dtype(op_invoke_info, 7),
        ),
    )


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_quant_int4_swiglu.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    # Args: offset=3, bias=6, out_dtype=7
    return _swiglu_fusion_properties_helper(
        op_invoke_info,
        op_invoke_info.args[0],
        op_invoke_info.args[1],
        _SwiGLUFusionConfig(
            bias=op_invoke_info.args[6],
            matmul_helper=_grouped_static_quant_matmul_properties_helper,
            is_int4_weight=True,
            w_offset=op_invoke_info.args[3],
            epilogue_dtype=_swiglu_epilogue_dtype(op_invoke_info, 7),
        ),
    )


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_quant_swiglu.quantized)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    # Native W8A8 GMM1 produces INT8 + FP32 scales. Intermediate BF16
    # activation remains inside the kernel and has no separate HBM pass.
    properties = _swiglu_fusion_properties_helper(
        op_invoke_info,
        op_invoke_info.args[0],
        op_invoke_info.args[1],
        _SwiGLUFusionConfig(
            bias=op_invoke_info.args[6],
            matmul_helper=_grouped_static_quant_matmul_properties_helper,
            is_int4_weight=False,
            w_offset=op_invoke_info.args[3],
            epilogue_dtype=_swiglu_epilogue_dtype(op_invoke_info, 7),
        ),
    )
    payload = op_invoke_info.out[0]
    # Per-token max reduction, scale, round, and clamp/cast.  Gate/up clamp
    # comparisons are accounted by _swiglu_fusion_properties_helper above.
    _accumulate_compute_ops(
        properties,
        _swiglu_epilogue_dtype(op_invoke_info, 7),
        gp_ops=payload.numel() * 5,
    )
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_fp8_swiglu.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    # Args: (x, w, w_scale, x_scale, bias, out_dtype)
    return _swiglu_fusion_properties_helper(
        op_invoke_info,
        op_invoke_info.args[0],
        op_invoke_info.args[1],
        _SwiGLUFusionConfig(
            bias=op_invoke_info.args[4],
            matmul_helper=_grouped_static_quant_matmul_properties_helper,
            is_int4_weight=False,
            epilogue_dtype=_swiglu_epilogue_dtype(op_invoke_info, 5),
        ),
    )


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp_swiglu.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    # Args: bias=4, out_dtype=5, no offset
    return _swiglu_fusion_properties_helper(
        op_invoke_info,
        op_invoke_info.args[0],
        op_invoke_info.args[1],
        _SwiGLUFusionConfig(
            bias=op_invoke_info.args[4],
            matmul_helper=_grouped_mx_matmul_properties_helper,
            is_int4_weight=False,
            w_scale=op_invoke_info.args[2],
            x_scale=op_invoke_info.args[3],
            epilogue_dtype=_swiglu_epilogue_dtype(op_invoke_info, 5),
        ),
    )


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_mxfp8_swiglu_quant.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp_swiglu_quant.default)
@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu_quant.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    # Args: (x, w, w_scale, x_scale, bias, out_dtype, group_size)
    return _swiglu_fusion_properties_helper(
        op_invoke_info,
        op_invoke_info.args[0],
        op_invoke_info.args[1],
        _SwiGLUFusionConfig(
            bias=op_invoke_info.args[4],
            matmul_helper=_grouped_mx_matmul_properties_helper,
            is_int4_weight=False,
            w_scale=op_invoke_info.args[2],
            x_scale=op_invoke_info.args[3],
            epilogue_dtype=_swiglu_epilogue_dtype(op_invoke_info, 5),
            post_quant_group_size=op_invoke_info.args[6],
        ),
    )


# ---------------------------------------------------------------------------
# SiTU activation performance models (Kimi K3)
#
# SiTU: beta * tanh(gate/beta) * sigmoid(gate) * up
# When linear_beta is set: up = linear_beta * tanh(up/linear_beta)
#
# Elementwise cost per output element (approximate, pending profiling):
#   gate path:  div(1) + tanh(~5) + sigmoid(~5) + mul×2 = ~13 ops
#   up path (linear_beta): div(1) + tanh(~5) + mul(1) = ~7 ops
#   final mul: 1 op
#   Total: ~21 ops/elem (linear_beta enabled, K3 default)
# Conservative estimate: 18 ops/elem (design doc §5.1).
# ---------------------------------------------------------------------------

_SITU_OPS_PER_ELEM = 18  # tanh×2 + sigmoid + mul×3 (conservative, design doc §5.1)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp_situ_quant.default)
def _grouped_situ_mx_quant_properties(info):
    x, w, ws, xs, bias = info.args[:5]
    group_size = info.args[6]
    properties = info.get_memory_access_properties()
    elements = 0
    blocks = 0
    for xi, wi, wsi, xsi, bi in zip(x, w, ws, xs, bias):
        part = _mx_linear_properties_helper(info, xi, wi, xsi, wsi, bi)
        properties.combine(part, compute_only=True)
        width = wi.shape[-1] // 2
        elements += xi.shape[0] * width
        blocks += xi.shape[0] * math.ceil(width / group_size)
    accumulate_compute_ops(properties, torch.float32, gp_ops=elements * _SITU_OPS_PER_ELEM)
    accumulate_compute_ops(properties, info.args[5] or torch.bfloat16, gp_ops=2 * elements + blocks)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.situ.default)
def _(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    gate = op_invoke_info.args[0]
    dtype = torch.float32  # Native SiTU evaluates tanh/sigmoid/products in FP32.
    properties = op_invoke_info.get_memory_access_properties()
    # gate and up have the same shape; output has the same shape as gate.
    output_numel = gate.numel()
    _accumulate_compute_ops(properties, dtype, gp_ops=output_numel * _SITU_OPS_PER_ELEM)
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.aten.addmm.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    assert len(op_invoke_info.args) == 3 or len(op_invoke_info.args) == 5
    (input, mat1, mat2) = op_invoke_info.args[:3]

    # mat1:[M,K], mat2:[K,N]
    M, K = mat1.shape
    N = mat2.shape[-1]

    # mat_output = mat1 @ mat2 ; mat_output: [M,N]
    bmm1 = 2 * M * N * K

    if bmm1 == 0:
        return OpInvokeInfo.PerformanceProperties()

    properties = op_invoke_info.get_memory_access_properties()
    compute_ops = properties.compute_ops.setdefault(input.dtype, OpInvokeInfo.ComputeOps())
    compute_ops.mma_ops = bmm1
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.aten.convolution.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    # op_invoke_info.args length: torch.nn.functional.conv2d is 7, nn.Conv2d is 9
    assert len(op_invoke_info.args) == 7 or len(op_invoke_info.args) == 9
    # Conv2D input:(B, C_in, H, W), weight:(C_out, C_in/groups, K_h, K_w)
    # Conv3D input:(B, C_in, D, H, W), weight:(C_out, C_in/groups, K_d, K_h, K_w)
    (
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
    ) = op_invoke_info.args[:6]
    if len(op_invoke_info.args) == 9:
        groups = op_invoke_info.args[8]
    else:
        groups = op_invoke_info.args[6]

    input_shape = input.shape
    weight_shape = weight.shape
    B = input_shape[0]
    C_in = input_shape[1]
    C_out = weight_shape[0]
    if input.dim() == 3:
        # Conv1D
        _, _, L_in = input_shape
        _, _, K_l = weight_shape
        (s_l,) = stride
        (p_l,) = padding
        (d_l,) = dilation

        L_out = math.floor((L_in + 2 * p_l - d_l * (K_l - 1) - 1) / s_l + 1)

        flops_per_output = 2 * (C_in / groups) * K_l
        total_flops = B * C_out * L_out * flops_per_output
        if bias is not None:
            total_flops += B * C_out * L_out

    elif input.dim() == 4:
        # Conv2D
        _, _, H_in, W_in = input_shape
        _, _, K_h, K_w = weight_shape
        s_h, s_w = stride
        p_h, p_w = padding
        d_h, d_w = dilation

        H_out = math.floor((H_in + 2 * p_h - d_h * (K_h - 1) - 1) / s_h + 1)
        W_out = math.floor((W_in + 2 * p_w - d_w * (K_w - 1) - 1) / s_w + 1)

        flops_per_output = 2 * (C_in / groups) * K_h * K_w
        total_flops = B * C_out * H_out * W_out * flops_per_output

        if bias is not None:
            total_flops += B * C_out * H_out * W_out

    elif input.dim() == 5:
        # Conv3D
        _, _, D_in, H_in, W_in = input_shape
        _, _, K_d, K_h, K_w = weight_shape
        s_d, s_h, s_w = stride
        p_d, p_h, p_w = padding
        d_d, d_h, d_w = dilation

        D_out = math.floor((D_in + 2 * p_d - d_d * (K_d - 1) - 1) / s_d + 1)
        H_out = math.floor((H_in + 2 * p_h - d_h * (K_h - 1) - 1) / s_h + 1)
        W_out = math.floor((W_in + 2 * p_w - d_w * (K_w - 1) - 1) / s_w + 1)

        flops_per_output = 2 * (C_in / groups) * K_d * K_h * K_w
        total_flops = B * C_out * D_out * H_out * W_out * flops_per_output

        if bias is not None:
            total_flops += B * C_out * D_out * H_out * W_out

    else:
        raise ValueError(f"Unsupported convolution dimension: {input.dim()}")

    if total_flops == 0:
        return OpInvokeInfo.PerformanceProperties()

    properties = op_invoke_info.get_memory_access_properties()
    compute_ops = properties.compute_ops.setdefault(input.dtype, OpInvokeInfo.ComputeOps())
    compute_ops.mma_ops = total_flops
    return properties


def _estimate_static_cost(
    perf_properties: OpInvokeInfo.PerformanceProperties,
    device_profile: DeviceProfile,
) -> float:
    for dtype, compute_ops in perf_properties.compute_ops.items():
        if _get_device_ops_for_dtype(device_profile.mma_ops, dtype) is None:
            continue
        if compute_ops.mma_ops > 0:
            return device_profile.static_cost.mma_op_cost_s
    return device_profile.static_cost.gp_op_cost_s


def _estimate_default_without_static_cost(
    op_invoke_info: OpInvokeInfo,
    device_profile: DeviceProfile,
    *,
    op_efficiency=None,
    packed_sparse_kv=False,
) -> PerformanceModel.Result:
    if is_view_op(op_invoke_info.func) or is_noop_self_copy_op(op_invoke_info.func, op_invoke_info.args):
        return PerformanceModel.Result(0.0)
    perf_properties = op_invoke_info.get_perf_properties()
    compute_efficiency = (
        device_profile.compute_efficiency if op_efficiency is None else op_efficiency.compute_efficiency
    )
    # By default, we do not consider instruction-level parallelism when counting computation time
    mma_ops_time_s = 0
    gp_ops_time_s = 0
    for dtype, compute_ops in perf_properties.compute_ops.items():
        if compute_ops.mma_ops > 0:
            device_mma_ops = _get_device_ops_for_dtype(device_profile.mma_ops, dtype)
            if device_mma_ops is not None:
                device_mma_ops *= compute_efficiency
                mma_ops_time_s += compute_ops.mma_ops / device_mma_ops
            else:
                logger.warning(
                    "Ignoring mma compute ops of %s for %s since it is not supported on %s",
                    dtype,
                    op_invoke_info.func,
                    device_profile.name,
                )
        if compute_ops.gp_ops > 0:
            device_gp_ops = _get_device_ops_for_dtype(device_profile.gp_ops, dtype)
            if device_gp_ops is not None:
                device_gp_ops *= compute_efficiency
                gp_ops_time_s += compute_ops.gp_ops / device_gp_ops
            else:
                logger.warning(
                    "Ignoring gp compute ops of %s for %s since it is not supported on %s",
                    dtype,
                    op_invoke_info.func,
                    device_profile.name,
                )
    compute_time_s = mma_ops_time_s + gp_ops_time_s
    memory_efficiency = device_profile.memory_efficiency if op_efficiency is None else op_efficiency.memory_efficiency
    memory_bandwidth = device_profile.memory_bandwidth_bytes_ps * memory_efficiency
    memory_read_time_s = perf_properties.memory_read_bytes / memory_bandwidth
    memory_write_time_s = perf_properties.memory_write_bytes / memory_bandwidth
    memory_readwrite_time_s = perf_properties.memory_readwrite_bytes / memory_bandwidth
    memory_access_time_s = memory_read_time_s + memory_write_time_s + memory_readwrite_time_s
    if op_efficiency is not None:
        op_efficiency.compute_applied |= compute_time_s > 0
        op_efficiency.memory_applied |= memory_access_time_s > 0
    h2d_bandwidth = device_profile.host_bandwidth_bytes_ps * device_profile.host_transfer_efficiency
    h2d_time_s = 0.0
    if perf_properties.host_to_device_bytes:
        if h2d_bandwidth <= 0:
            raise ValueError(
                f"Host-to-device bandwidth is required for {op_invoke_info.func} "
                f"with {perf_properties.host_to_device_bytes} transfer bytes on {device_profile.name}"
            )
        h2d_time_s = device_profile.host_latency_s + perf_properties.host_to_device_bytes / h2d_bandwidth
    utilization = None
    if packed_sparse_kv and (compute_time_s or memory_access_time_s or h2d_time_s):
        utilization = tensor_cast_config.performance_model.sparse_mla.compute_utilization
        if not 0.0 < utilization <= 1.0:
            raise ValueError(f"Sparse MLA compute utilization must be in (0, 1], got {utilization!r}")
        # The packed kernel overlaps Cube QK/PV with vector gather, unpack and softmax.
        mma_ops_time_s /= utilization
        gp_ops_time_s /= utilization
        compute_time_s = max(mma_ops_time_s, gp_ops_time_s)
    device_work_time_s = max(compute_time_s, memory_access_time_s)
    time_s = (
        h2d_time_s + device_work_time_s
        if perf_properties.host_to_device_serial
        else max(device_work_time_s, h2d_time_s)
    )
    result = PerformanceModel.Result(
        execution_time_s=time_s,
        statistics={
            "memory_read_time_s": memory_read_time_s,
            "memory_write_time_s": memory_write_time_s,
            "memory_readwrite_time_s": memory_readwrite_time_s,
            "host_to_device_time_s": h2d_time_s,
            StatsKey.MEMORY_ACCESS: memory_access_time_s,
            StatsKey.COMPUTE: compute_time_s,
            StatsKey.MMA_OPS: mma_ops_time_s,
            StatsKey.GP_OPS: gp_ops_time_s,
            "is_compute_bound": compute_time_s > memory_access_time_s,
        },
    )
    if utilization is not None:
        result.statistics["sparse_mla_compute_utilization"] = utilization
    return result


def _estimate_default(
    op_invoke_info: OpInvokeInfo, device_profile: DeviceProfile, *, op_efficiency=None, packed_sparse_kv=False
) -> PerformanceModel.Result:
    result = _estimate_default_without_static_cost(
        op_invoke_info, device_profile, op_efficiency=op_efficiency, packed_sparse_kv=packed_sparse_kv
    )
    if result.execution_time_s == 0:
        return result
    # An end-to-end efficiency already includes the operator's static cost.
    if (
        op_efficiency is not None
        and op_efficiency.includes_static_cost
        and (
            (op_efficiency.compute_source == "override" and result.statistics[StatsKey.COMPUTE] > 0)
            or (op_efficiency.memory_source == "override" and result.statistics[StatsKey.MEMORY_ACCESS] > 0)
        )
    ):
        result.statistics["static_cost_time_s"] = 0.0
        return result
    perf_properties = op_invoke_info.get_perf_properties()
    static_cost_time_s = _estimate_static_cost(perf_properties, device_profile) * (
        1 + perf_properties.extra_static_cost_count
    )
    result.execution_time_s += static_cost_time_s
    result.statistics["static_cost_time_s"] = static_cost_time_s
    return result


register_op_estimator(None, None, supports_op_efficiency=True)(_estimate_default)


@register_op_estimator(torch.ops.tensor_cast.mla_sparse_attention_quant.default, None, supports_op_efficiency=True)
def _estimate_quantized_sparse_mla(info, device_profile, *, op_efficiency=None):
    result = _estimate_default(
        info, device_profile, op_efficiency=op_efficiency, packed_sparse_kv=info.kwargs.get("packed_sparse_kv", False)
    )
    # Keep the packed diagnostic after the standard roofline statistics.
    stats = result.statistics
    if "sparse_mla_compute_utilization" in stats:
        stats["sparse_mla_compute_utilization"] = stats.pop("sparse_mla_compute_utilization")
    return result


@register_op_estimator(torch.ops.tensor_cast.attention_quant.default, None, supports_op_efficiency=True)
def _estimate_quantized_attention(info, device_profile, *, op_efficiency=None):
    args = get_named_args(info)
    if args.get("value_scale") is not None:
        dtype = args["query"].dtype
        peak = _get_device_ops_for_dtype(device_profile.mma_ops, dtype)
        if peak is None or not math.isfinite(peak) or peak <= 0:
            raise ValueError(
                f"MXFP attention requires a positive {performance_dtype(dtype)} MMA rate on {device_profile.name}"
            )
    return _estimate_default(info, device_profile, op_efficiency=op_efficiency)


@register_op_estimator(torch.ops.tensor_cast.dynamic_quantize_symmetric.default, None, supports_op_efficiency=True)
def _estimate_dynamic_quantize_symmetric(
    op_invoke_info: OpInvokeInfo,
    device_profile: DeviceProfile,
    *,
    op_efficiency=None,
) -> PerformanceModel.Result:
    """Estimate dependent reduction and requantization work analytically.

    Dynamic quantization cannot use the default single-envelope Roofline: the
    output quantization depends on the absmax reduction and generated scale.
    Charge the memory and GP envelopes sequentially instead of assuming that
    all bytes and arithmetic overlap.  The inputs remain only tensor shapes,
    dtypes, and device peaks; no measured latency or shape-specific multiplier
    enters this estimator.
    """
    if "dims" in op_invoke_info.kwargs:
        dims = op_invoke_info.kwargs["dims"]
    elif len(op_invoke_info.args) > 1:
        # The custom-op schema is (x, dims, scale_dtype, out_dtype).
        dims = op_invoke_info.args[1]
    else:
        dims = []
    if not dims:
        return _estimate_default(op_invoke_info, device_profile, op_efficiency=op_efficiency)

    result = _estimate_default(op_invoke_info, device_profile, op_efficiency=op_efficiency)
    memory_time_s = result.statistics[StatsKey.MEMORY_ACCESS]
    compute_time_s = result.statistics[StatsKey.COMPUTE]
    if memory_time_s == 0 and compute_time_s == 0:
        return result

    perf_properties = op_invoke_info.get_perf_properties()
    host_to_device_time_s = result.statistics["host_to_device_time_s"]
    serialized_device_time_s = memory_time_s + compute_time_s
    device_and_host_time_s = (
        host_to_device_time_s + serialized_device_time_s
        if perf_properties.host_to_device_serial
        else max(serialized_device_time_s, host_to_device_time_s)
    )
    static_cost_time_s = result.statistics.get("static_cost_time_s", 0)
    result.execution_time_s = device_and_host_time_s + static_cost_time_s
    result.statistics.update(
        {
            "dynamic_quant_dependency_serialized": True,
            "dynamic_quant_memory_envelope_s": memory_time_s,
            "dynamic_quant_compute_envelope_s": compute_time_s,
            "static_cost_time_s": static_cost_time_s,
        }
    )
    return result


def _internal_spill_properties(op_invoke_info: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
    """Control event: carries no data movement, its duration comes from the timeline."""
    del op_invoke_info
    return OpInvokeInfo.PerformanceProperties()


OpInvokeInfo.register_op_properties(torch.ops.tensor_cast._internal_spill.default)(_internal_spill_properties)


@register_op_estimator(torch.ops.tensor_cast._internal_wait_and_bind.default, None)
@register_op_estimator(torch.ops.tensor_cast._internal_record.default, None)
@register_op_estimator(torch.ops.tensor_cast._internal_order_barrier.default, None)
@register_op_estimator(torch.ops.tensor_cast._internal_mark_lane_begin.default, None)
@register_op_estimator(torch.ops.tensor_cast._internal_mark_lane_end.default, None)
@register_op_estimator(torch.ops.tensor_cast._internal_spill.default, None)
def _estimate_internal_multistream_anchor(
    op_invoke_info: OpInvokeInfo, device_profile: DeviceProfile
) -> PerformanceModel.Result:
    return PerformanceModel.Result(0.0)


@register_op_estimator(torch.ops.tensor_cast.all_reduce.default, None, supports_op_efficiency=True)
@register_op_estimator(torch.ops.tensor_cast.all_gather.default, None, supports_op_efficiency=True)
@register_op_estimator(torch.ops.tensor_cast.reduce_scatter.default, None, supports_op_efficiency=True)
@register_op_estimator(torch.ops.tensor_cast.all_to_all.default, None, supports_op_efficiency=True)
def _estimate_collective_comm(
    op_invoke_info: OpInvokeInfo,
    device_profile: DeviceProfile,
    *,
    op_efficiency=None,
    communication_context=None,
    fused=False,
) -> PerformanceModel.Result:
    from .comm_analytic import CommAnalyticModel

    result = _estimate_default_without_static_cost(op_invoke_info, device_profile, op_efficiency=op_efficiency)
    context = communication_context or op_efficiency
    comm_model = CommAnalyticModel(device_profile, op_efficiency=context)
    comm_result = comm_model.process_op(op_invoke_info)
    result.combine(comm_result)
    # A dynamic-only fused op pays the launch at the caller, not per subcollective.
    if not (
        context is not None
        and (
            (fused and context.uses_dynamic_only_override)
            or (
                context.includes_static_cost
                and context.communication_override is not None
                and comm_result.statistics.get("message_size_bytes", 0) > 0
            )
        )
    ):
        latency_floor_s = device_profile.static_cost.comm_fixed_latency_s
        if latency_floor_s > 0.0:
            # Measured eager-dispatch floor: a collective cannot finish faster
            # than the calibrated per-collective latency, whatever the payload
            # size. Skipped alongside the static cost when a measured
            # communication override already bills the real collective cost.
            result.execution_time_s = max(result.execution_time_s, latency_floor_s)
        result.execution_time_s += device_profile.static_cost.comm_op_cost_s
    return result


@register_op_estimator(torch.ops.tensor_cast.moe_allgather_comm.default, None, supports_op_efficiency=True)
def _estimate_moe_allgather_comm(
    op_invoke_info: OpInvokeInfo, device_profile: DeviceProfile, *, op_efficiency=None
) -> PerformanceModel.Result:
    """Bill the moe_allgather_token_threshold fast path (issue #660).

    The op itself is shape-only; its communication charge is a single
    AllGather of ``payload``, dispatched through the shared collective
    estimator so topology/algorithm selection and the comm static cost stay
    identical to a plain all_gather. The payload mirrors the two call sites
    in moe_layer: dispatch gathers the original tokens (local_tokens x
    hidden), while combine gathers this rank's full local-expert output
    rows. Statistics are tagged ``moe_allgather.*`` so traces distinguish
    the fast path from a plain all_gather node.
    """
    payload = op_invoke_info.args[1]
    rank = op_invoke_info.args[3]
    rank_group = op_invoke_info.args[4]
    gather_info = OpInvokeInfo(
        torch.ops.tensor_cast.all_gather.default,
        (payload, 0, rank, rank_group),
        None,
        payload,
    )
    gather_result = _estimate_collective_comm(gather_info, device_profile, communication_context=op_efficiency)
    return PerformanceModel.Result(
        execution_time_s=gather_result.execution_time_s,
        statistics=_tag_statistics(gather_result.statistics, "moe_allgather"),
    )


def _get_p2p_topology_idx(device_profile: DeviceProfile, ranks: List[int]) -> int:
    comm_grid = device_profile.comm_grid
    grid_shape = comm_grid.grid.shape
    total_ranks = math.prod(grid_shape)
    if any(rank < 0 or rank >= total_ranks for rank in ranks):
        raise ValueError(f"Pipeline communication ranks {ranks} exceed device grid size {total_ranks}.")

    coords = []
    for rank in ranks:
        coord = []
        temp_rank = rank
        for dim_size in reversed(grid_shape):
            coord.insert(0, temp_rank % dim_size)
            temp_rank //= dim_size
        coords.append(coord)

    diff_dim = -1
    for dim_idx in range(comm_grid.grid.dim()):
        first_coord = coords[0][dim_idx]
        if any(coord[dim_idx] != first_coord for coord in coords[1:]):
            diff_dim = dim_idx
            break

    if diff_dim == -1:
        return max(comm_grid.topologies.keys())

    for start_dim in sorted(comm_grid.topologies.keys(), reverse=True):
        if start_dim <= diff_dim:
            return start_dim
    raise ValueError(f"No interconnect topology can cover pipeline communication dimension {diff_dim}.")


@register_op_estimator(torch.ops.tensor_cast.pipeline_send_recv.default, None, supports_op_efficiency=True)
def _estimate_pipeline_send_recv(
    op_invoke_info: OpInvokeInfo,
    device_profile: DeviceProfile,
    *,
    op_efficiency=None,
) -> PerformanceModel.Result:
    x = op_invoke_info.args[0]
    source_rank = int(op_invoke_info.args[1])
    target_rank = int(op_invoke_info.args[2])
    source_stage_id = int(op_invoke_info.args[3])
    target_stage_id = int(op_invoke_info.args[4])

    topology_idx = _get_p2p_topology_idx(device_profile, [source_rank, target_rank])
    topology = device_profile.comm_grid.topologies[topology_idx]
    payload_bytes = int(bytes_of_tensor(x))
    efficiency = topology.comm_efficiency
    if op_efficiency is not None:
        efficiency = op_efficiency.communication_efficiency(efficiency, payload_bytes)
    # PP models one transfer against the tier budget, not a two-rank collective.
    # This is a modeling assumption, not a measured point-to-point link rate.
    bandwidth_bytes_ps = topology.transfer_bandwidth_bytes_ps * efficiency
    if bandwidth_bytes_ps <= 0:
        raise ValueError(f"Invalid pipeline transfer bandwidth for topology {topology_idx}: {bandwidth_bytes_ps}.")

    transfer_time_s = 0.0
    latency_s = 0.0
    if payload_bytes > 0:
        transfer_time_s = payload_bytes / bandwidth_bytes_ps
        if (
            op_efficiency is None
            or not op_efficiency.includes_static_cost
            or op_efficiency.communication_override is None
        ):
            latency_s = topology.latency_s
            transfer_time_s += device_profile.static_cost.comm_op_cost_s + latency_s

    return PerformanceModel.Result(
        execution_time_s=transfer_time_s,
        statistics={
            StatsKey.COMMUNICATION: transfer_time_s,
            "message_size_bytes": payload_bytes,
            "source_rank": source_rank,
            "target_rank": target_rank,
            "source_stage_id": source_stage_id,
            "target_stage_id": target_stage_id,
            "topology_idx": topology_idx,
            "latency_s": latency_s,
            "bandwidth_bytes_ps": bandwidth_bytes_ps if payload_bytes > 0 else 0.0,
        },
    )


@register_op_estimator(torch.ops.tensor_cast.kv_offload_transfer.default, None)
def _estimate_kv_offload_transfer(
    op_invoke_info: OpInvokeInfo,
    device_profile: DeviceProfile,
) -> PerformanceModel.Result:
    """Estimate a host<->device KV cache offload transfer.

    Models ``time = host_latency + payload_bytes / (host_bandwidth * efficiency)``;
    a zero-payload transfer still pays ``host_latency`` (a host round trip never
    happens for free). The effective bandwidth is
    ``host_bandwidth_bytes_ps * host_transfer_efficiency`` -- a profile whose
    product is ``<= 0`` cannot model this op; emit the op only on profiles whose
    host link is configured, and report the effective bandwidth (never 0.0) in
    the statistics so downstream analysis sees the real link.
    """
    kv = op_invoke_info.args[0]
    direction = int(op_invoke_info.args[1]) if len(op_invoke_info.args) > 1 else 0

    host_bandwidth = device_profile.host_bandwidth_bytes_ps
    host_latency = device_profile.host_latency_s
    bandwidth_bytes_ps = host_bandwidth * device_profile.host_transfer_efficiency
    if bandwidth_bytes_ps <= 0:
        raise ValueError(
            f"effective bandwidth is {bandwidth_bytes_ps} for device {device_profile.name}; "
            "host_bandwidth_bytes_ps and host_transfer_efficiency must both be > 0 "
            "to model kv_offload_transfer."
        )

    payload_bytes = int(bytes_of_tensor(kv))
    # A zero-payload transfer still pays the host-link latency.
    transfer_time_s = host_latency + (payload_bytes / bandwidth_bytes_ps if payload_bytes > 0 else 0.0)

    return PerformanceModel.Result(
        execution_time_s=transfer_time_s,
        statistics={
            StatsKey.COMMUNICATION: transfer_time_s,
            "message_size_bytes": payload_bytes,
            "direction": direction,
            "host_latency_s": host_latency,
            "bandwidth_bytes_ps": bandwidth_bytes_ps,
        },
    )


def _tag_statistics(stats: dict[str, object], prefix: str) -> dict[str, object]:
    tagged: dict[str, object] = {}
    for key, value in stats.items():
        key_name = key.value if hasattr(key, "value") else key
        tagged[f"{prefix}.{key_name}"] = value
    return tagged


def _estimate_fused_linear_all_reduce(
    linear_info: OpInvokeInfo,
    comm_info: OpInvokeInfo,
    device_profile: DeviceProfile,
    overlap_label: str,
    stats_prefix: str,
    time_key: str,
    *,
    op_efficiency=None,
) -> PerformanceModel.Result:
    linear_result = _estimate_default(linear_info, device_profile, op_efficiency=op_efficiency)
    comm_result = _estimate_collective_comm(comm_info, device_profile, communication_context=op_efficiency, fused=True)
    launch_s = 0.0
    if op_efficiency is not None and op_efficiency.uses_dynamic_only_override:
        # The fused launch precedes both branches; it cannot overlap communication.
        launch_s = linear_result.statistics.get("static_cost_time_s", 0.0)
        linear_result.execution_time_s -= launch_s
        linear_result.statistics["static_cost_time_s"] = 0.0
    statistics = {
        "overlap_model": overlap_label,
        time_key: linear_result.execution_time_s,
        "all_reduce_time_s": comm_result.execution_time_s,
        **_tag_statistics(linear_result.statistics, stats_prefix),
        **_tag_statistics(comm_result.statistics, "all_reduce"),
    }
    if launch_s:
        statistics["static_cost_time_s"] = launch_s
    return PerformanceModel.Result(
        max(linear_result.execution_time_s, comm_result.execution_time_s) + launch_s, statistics
    )


@register_op_estimator(torch.ops.tensor_cast.matmul_all_reduce.default, None, supports_op_efficiency=True)
def _estimate_matmul_all_reduce(
    op_invoke_info: OpInvokeInfo, device_profile: DeviceProfile, *, op_efficiency=None
) -> PerformanceModel.Result:
    mat1 = op_invoke_info.args[0]
    mat2 = op_invoke_info.args[1]
    rank = op_invoke_info.args[3]
    rank_group = op_invoke_info.args[4]

    mm_info = OpInvokeInfo(
        torch.ops.aten.mm.default,
        (mat1, mat2),
        None,
        op_invoke_info.out,
    )
    comm_info = OpInvokeInfo(
        torch.ops.tensor_cast.all_reduce.default,
        (op_invoke_info.out, rank, rank_group),
        None,
        op_invoke_info.out,
    )
    return _estimate_fused_linear_all_reduce(
        mm_info,
        comm_info,
        device_profile,
        "max(matmul, all_reduce)",
        "matmul",
        "matmul_time_s",
        op_efficiency=op_efficiency,
    )


@register_op_estimator(torch.ops.tensor_cast.static_quant_linear_all_reduce.default, None, supports_op_efficiency=True)
def _estimate_static_quant_linear_all_reduce(
    op_invoke_info: OpInvokeInfo,
    device_profile: DeviceProfile,
    *,
    op_efficiency=None,
) -> PerformanceModel.Result:
    (
        x,
        w,
        w_scale,
        w_offset,
        x_scale,
        x_offset,
        bias,
        out_dtype,
        rank,
        rank_group,
    ) = op_invoke_info.args

    linear_info = OpInvokeInfo(
        torch.ops.tensor_cast.static_quant_linear.default,
        (x, w, w_scale, w_offset, x_scale, x_offset, bias, out_dtype),
        None,
        op_invoke_info.out,
    )
    comm_info = OpInvokeInfo(
        torch.ops.tensor_cast.all_reduce.default,
        (op_invoke_info.out, rank, rank_group),
        None,
        op_invoke_info.out,
    )
    return _estimate_fused_linear_all_reduce(
        linear_info,
        comm_info,
        device_profile,
        "max(static_quant_linear, all_reduce)",
        "static_quant_linear",
        "static_quant_linear_time_s",
        op_efficiency=op_efficiency,
    )


@register_op_estimator(
    torch.ops.tensor_cast.static_quant_linear_int4_all_reduce.default, None, supports_op_efficiency=True
)
def _estimate_static_quant_linear_int4_all_reduce(
    op_invoke_info: OpInvokeInfo,
    device_profile: DeviceProfile,
    *,
    op_efficiency=None,
) -> PerformanceModel.Result:
    (
        x,
        w,
        w_scale,
        w_offset,
        x_scale,
        x_offset,
        bias,
        out_dtype,
        rank,
        rank_group,
    ) = op_invoke_info.args

    linear_info = OpInvokeInfo(
        torch.ops.tensor_cast.static_quant_linear_int4.default,
        (x, w, w_scale, w_offset, x_scale, x_offset, bias, out_dtype),
        None,
        op_invoke_info.out,
    )
    comm_info = OpInvokeInfo(
        torch.ops.tensor_cast.all_reduce.default,
        (op_invoke_info.out, rank, rank_group),
        None,
        op_invoke_info.out,
    )
    return _estimate_fused_linear_all_reduce(
        linear_info,
        comm_info,
        device_profile,
        "max(static_quant_linear_int4, all_reduce)",
        "static_quant_linear_int4",
        "static_quant_linear_int4_time_s",
        op_efficiency=op_efficiency,
    )


@register_op_estimator(torch.ops.tensor_cast.hif8_linear.default, None, supports_op_efficiency=True)
@register_op_estimator(torch.ops.tensor_cast.grouped_matmul_hif8.default, None, supports_op_efficiency=True)
@register_op_estimator(torch.ops.tensor_cast.dynamic_quantize_hif8.default, None, supports_op_efficiency=True)
@register_op_estimator(torch.ops.tensor_cast.quantize_hif8.default, None, supports_op_efficiency=True)
def _estimate_hif8(info, device_profile, *, op_efficiency=None):
    require_hif8_support(device_profile)
    for dtype, work in info.get_perf_properties().compute_ops.items():
        gp_peak = device_profile.gp_ops.get(dtype, 0)
        if work.gp_ops and (not math.isfinite(gp_peak) or gp_peak <= 0):
            raise ValueError(f"HIF8 simulation requires positive {dtype} GP throughput on {device_profile.name}")
    result = _estimate_default(info, device_profile, op_efficiency=op_efficiency)
    result.statistics.update(
        logical_format="hif8",
        storage_dtype="uint8",
        performance_source="analytic",
    )
    return result


@register_op_estimator(torch.ops.tensor_cast.hif8_kv_cache_write.default, None, supports_op_efficiency=True)
@register_op_estimator(torch.ops.tensor_cast.attention_hif8_kv.default, None, supports_op_efficiency=True)
@register_op_estimator(
    torch.ops.tensor_cast.multihead_latent_attention_hif8_kv_with_lse.default, None, supports_op_efficiency=True
)
@register_op_estimator(
    torch.ops.tensor_cast.multihead_latent_attention_hif8_kv.default, None, supports_op_efficiency=True
)
def _estimate_hif8_kv(info, device_profile, *, op_efficiency=None):
    # Storage-only quantization must not depend on HIF8 matrix throughput.
    if not math.isfinite(device_profile.compute_efficiency) or device_profile.compute_efficiency <= 0:
        raise ValueError("HIF8 KV simulation requires positive finite compute efficiency")
    for dtype, work in info.get_perf_properties().compute_ops.items():
        for count, rates in ((work.mma_ops, device_profile.mma_ops), (work.gp_ops, device_profile.gp_ops)):
            peak = rates.get(dtype, 0)
            if count and (not math.isfinite(peak) or peak <= 0):
                raise ValueError(f"HIF8 KV simulation requires positive {dtype} throughput on {device_profile.name}")
    result = _estimate_default(info, device_profile, op_efficiency=op_efficiency)
    result.statistics.update(
        logical_format="hif8",
        storage_dtype="uint8",
        kv_cache_format="hif8",
        compute_dtype="bfloat16",
        kv_scale_mode="static_per_tensor",
        performance_source="analytic",
        kv_conversion_model="tile_local_unverified",
    )
    return result


@register_op_estimator(torch.ops.tensor_cast.fp8_linear_all_reduce.default, None, supports_op_efficiency=True)
def _estimate_fp8_linear_all_reduce(
    op_invoke_info: OpInvokeInfo,
    device_profile: DeviceProfile,
    *,
    op_efficiency=None,
) -> PerformanceModel.Result:
    (
        x,
        w,
        x_scale,
        w_scale,
        bias,
        out_dtype,
        rank,
        rank_group,
    ) = op_invoke_info.args

    linear_info = OpInvokeInfo(
        torch.ops.tensor_cast.fp8_linear.default,
        (x, w, x_scale, w_scale, bias, out_dtype),
        None,
        op_invoke_info.out,
    )
    comm_info = OpInvokeInfo(
        torch.ops.tensor_cast.all_reduce.default,
        (op_invoke_info.out, rank, rank_group),
        None,
        op_invoke_info.out,
    )
    return _estimate_fused_linear_all_reduce(
        linear_info,
        comm_info,
        device_profile,
        "max(fp8_linear, all_reduce)",
        "fp8_linear",
        "fp8_linear_time_s",
        op_efficiency=op_efficiency,
    )


@register_op_estimator(torch.ops.tensor_cast.w8a8_mxfp_linear_all_reduce.default, None, supports_op_efficiency=True)
@register_op_estimator(torch.ops.tensor_cast.w4a4_mxfp_linear_all_reduce.default, None, supports_op_efficiency=True)
def _estimate_mx_linear_all_reduce(
    op_invoke_info: OpInvokeInfo,
    device_profile: DeviceProfile,
    *,
    op_efficiency=None,
) -> PerformanceModel.Result:
    (
        x,
        w,
        x_scale,
        w_scale,
        bias,
        out_dtype,
        rank,
        rank_group,
    ) = op_invoke_info.args

    linear_target = (
        torch.ops.tensor_cast.w8a8_mxfp_linear.default
        if op_invoke_info.func == torch.ops.tensor_cast.w8a8_mxfp_linear_all_reduce.default
        else torch.ops.tensor_cast.w4a4_mxfp_linear.default
    )
    linear_name = linear_target._schema.name.split("::")[1]
    linear_info = OpInvokeInfo(
        linear_target,
        (x, w, x_scale, w_scale, bias, out_dtype),
        None,
        op_invoke_info.out,
    )
    comm_info = OpInvokeInfo(
        torch.ops.tensor_cast.all_reduce.default,
        (op_invoke_info.out, rank, rank_group),
        None,
        op_invoke_info.out,
    )
    return _estimate_fused_linear_all_reduce(
        linear_info,
        comm_info,
        device_profile,
        f"max({linear_name}, all_reduce)",
        linear_name,
        f"{linear_name}_time_s",
        op_efficiency=op_efficiency,
    )


# ---------------------------------------------------------------------------
# DFC (DispatchFFNCombine) analytic roofline estimator
# ---------------------------------------------------------------------------


_INT4_GMM_TARGETS = frozenset(
    {
        torch.ops.tensor_cast.grouped_matmul_quant_int4.default,
        torch.ops.tensor_cast.grouped_matmul_quant_int4_swiglu.default,
    }
)


def _compute_time_from_properties(
    properties: OpInvokeInfo.PerformanceProperties,
    device_profile: DeviceProfile,
    *,
    op_efficiency=None,
) -> float:
    """Extract FLOPs from op properties and compute time (no memory).

    Logic mirrors _estimate_default_without_static_cost but returns only
    the compute component, ignoring memory access time.  Used by the DFC
    estimator to avoid double-counting intermediate activation HBM access.
    """
    compute_efficiency = (
        device_profile.compute_efficiency if op_efficiency is None else op_efficiency.compute_efficiency
    )
    compute_time_s = 0.0
    for dtype, compute_ops in properties.compute_ops.items():
        device_mma_ops = _get_device_ops_for_dtype(device_profile.mma_ops, dtype)
        if compute_ops.mma_ops > 0 and device_mma_ops is not None:
            device_mma_ops *= compute_efficiency
            compute_time_s += compute_ops.mma_ops / device_mma_ops
        device_gp_ops = _get_device_ops_for_dtype(device_profile.gp_ops, dtype)
        if compute_ops.gp_ops > 0 and device_gp_ops is not None:
            device_gp_ops *= compute_efficiency
            compute_time_s += compute_ops.gp_ops / device_gp_ops
    if op_efficiency is not None:
        op_efficiency.compute_applied |= compute_time_s > 0
    return compute_time_s


def _logical_weight_k(w: torch.Tensor, is_int4: bool) -> int:
    """Derive logical K (input dimension) from a weight tensor.

    For INT4 packed weights the physical shape encodes 2 values per byte,
    so shape[0] is K/pack_factor.  Uses the same pack_factor formula as
    _static_quant_linear_properties_helper (L120-139).

    For all other dtypes (BF16, INT8, FP8, MXFP4) shape[0] is logical K.
    """
    if is_int4 and w.dim() == 2:
        pack_factor = (w.element_size() * 8) // 4
        logical_total = w.numel() * pack_factor
        return logical_total // w.shape[1]
    return w.shape[0]


def _estimate_dfc_common(
    op_invoke_info: OpInvokeInfo,
    device_profile: DeviceProfile,
    x: torch.Tensor,
    expert_indices: torch.Tensor,
    gmm1_swiglu_target,
    gmm1_w_args: tuple,
    gmm2_target,
    gmm2_w_args: tuple,
    rank: int,
    rank_group,
    *,
    op_efficiency=None,
) -> PerformanceModel.Result:
    """Core DFC estimator: T_dfc = max(T_compute, T_memory) + T_comm.

    T_compute = T_gmm1 + T_gmm2  (sum, no pipeline overlap)
    T_memory  = real HBM only (x + weights + output, NOT intermediates)
    T_comm    = 2 * T_all_to_all  (serial, no overlap with compute)
    """
    # --- Build dummy activation for grouped_matmul calls ---
    # M_total = total dispatched tokens across all experts = bs * seq * top_k
    M_total = expert_indices.numel()
    hidden_size = x.shape[-1]

    # Use the weight dtype for dummy activation so that MMA throughput is
    # computed for the correct dtype (e.g. INT8 for W8A8, not float16).
    # This is critical: grouped_matmul properties key MMA ops off x.dtype.
    first_w = gmm1_w_args[0]
    if isinstance(first_w, (list, tuple)):
        first_w = first_w[0] if first_w else None
    raw_weight_dtype = first_w.dtype if first_w is not None else x.dtype
    weight_dtype = _quantized_weight_compute_dtype(raw_weight_dtype)

    # Determine number of experts from the weight list length.
    # gmm1_w_args[0] is the weight list (List[Tensor]), one per expert.
    first_w_list = gmm1_w_args[0]
    num_experts = len(first_w_list) if isinstance(first_w_list, (list, tuple)) else 1

    # Build dummy activation list matching the expert count.
    # Distribute M_total evenly across experts so FLOPs and memory are both correct.
    # FLOPs = sum(M_i * N * K * 2) = M_total * N * K * 2 when all experts share (N,K).
    tokens_per_expert = max(1, M_total // num_experts) if num_experts > 0 else M_total
    dummy_gmm1_x_list = [
        torch.empty((tokens_per_expert, hidden_size), dtype=weight_dtype, device="meta") for _ in range(num_experts)
    ]

    # --- GMM1 (gate_up_proj + SwiGLU) ---
    gmm1_full_args = _build_grouped_gmm_args_for_estimator(gmm1_swiglu_target, dummy_gmm1_x_list, gmm1_w_args)
    gmm1_out = gmm1_swiglu_target(*gmm1_full_args)
    gmm1_info = OpInvokeInfo(gmm1_swiglu_target, gmm1_full_args, None, gmm1_out)
    gmm1_props = gmm1_info.get_perf_properties()
    gmm1_compute_s = _compute_time_from_properties(gmm1_props, device_profile, op_efficiency=op_efficiency)

    # --- GMM2 (down_proj) ---
    gmm2_first_w_list = gmm2_w_args[0]
    gmm2_first_w = gmm2_first_w_list[0] if isinstance(gmm2_first_w_list, (list, tuple)) else gmm2_first_w_list
    gmm2_weight_dtype = gmm2_first_w.dtype if gmm2_first_w is not None else weight_dtype
    # Derive logical K from weight shape. For INT4 packed weights the physical
    # shape[0] is K/pack_factor; use the same is_int4 + pack_factor logic as
    # _static_quant_linear_properties_helper (L120-139) for consistency.
    is_int4 = gmm2_target in _INT4_GMM_TARGETS
    gmm2_K = _logical_weight_k(gmm2_first_w, is_int4)
    gmm2_num_experts = len(gmm2_first_w_list) if isinstance(gmm2_first_w_list, (list, tuple)) else 1
    dummy_gmm2_x_list = [
        torch.empty((tokens_per_expert, gmm2_K), dtype=gmm2_weight_dtype, device="meta")
        for _ in range(gmm2_num_experts)
    ]

    gmm2_full_args = _build_grouped_gmm_args_for_estimator(gmm2_target, dummy_gmm2_x_list, gmm2_w_args)
    gmm2_out = gmm2_target(*gmm2_full_args)
    gmm2_info = OpInvokeInfo(gmm2_target, gmm2_full_args, None, gmm2_out)
    gmm2_props = gmm2_info.get_perf_properties()
    gmm2_compute_s = _compute_time_from_properties(gmm2_props, device_profile, op_efficiency=op_efficiency)

    total_compute_s = gmm1_compute_s + gmm2_compute_s

    # --- HBM memory: x + expert_indices + all weights + output (no intermediates) ---
    memory_bytes = 0.0
    # Input activation + routing indices
    memory_bytes += bytes_of_tensor(x)
    memory_bytes += bytes_of_tensor(expert_indices)
    # Output
    memory_bytes += bytes_of_tensor(op_invoke_info.out)
    # GMM1 weight args (already weights-only, iterate all list-of-tensor args)
    for a in gmm1_w_args:
        if isinstance(a, (list, tuple)):
            for t in a:
                if isinstance(t, torch.Tensor):
                    memory_bytes += bytes_of_tensor(t)
        elif isinstance(a, torch.Tensor):
            memory_bytes += bytes_of_tensor(a)
    # GMM2 weight args
    for a in gmm2_w_args:
        if isinstance(a, (list, tuple)):
            for t in a:
                if isinstance(t, torch.Tensor):
                    memory_bytes += bytes_of_tensor(t)
        elif isinstance(a, torch.Tensor):
            memory_bytes += bytes_of_tensor(a)

    memory_efficiency = device_profile.memory_efficiency if op_efficiency is None else op_efficiency.memory_efficiency
    memory_bandwidth = device_profile.memory_bandwidth_bytes_ps * memory_efficiency
    memory_time_s = memory_bytes / memory_bandwidth
    if op_efficiency is not None:
        op_efficiency.memory_applied |= memory_time_s > 0

    # --- Communication: 2 x all_to_all (dispatch + combine) ---
    # Comm runs on the ROUTED tensor (after init_routing_v2), not pre-routing x.
    # Routed tensor shape = (M_total, hidden_size) where M_total = bs*seq*top_k.
    comm_time_s = 0.0
    comm_mode = "all_to_all"
    ep_size = len(rank_group) if isinstance(rank_group, (list, tuple)) else 1
    if ep_size > 1 and M_total > 0:
        tokens_per_rank = max(1, M_total // ep_size)
        split_sizes = [tokens_per_rank] * ep_size
        # DFC kernel dispatches quantized tokens: INT8 for W8A8, BF16 for BF16.
        # weight_dtype matches the dispatch dtype for all current variants.
        # TODO: if a future variant breaks this assumption, add explicit
        # comm_dtype parameter to _estimate_dfc_common.
        routed_x = torch.empty((M_total, hidden_size), dtype=weight_dtype, device="meta")

        # vLLM-Ascend moe_allgather_token_threshold: small batches swap the
        # per-pair all_to_all for a single aggregated AllGather per direction
        # (small messages are latency dominated). Mirrors the moe_layer fast
        # path: the dispatch AllGather carries the ORIGINAL tokens (x,
        # pre-routing), while the combine AllGather carries this rank's
        # local-expert outputs (local_tokens * top_k rows) — same payload
        # semantics as the graph-level moe_allgather_comm call sites.
        threshold = int(getattr(tensor_cast_config.moe_comm, "allgather_token_threshold", 0) or 0)
        local_tokens = x.numel() // x.shape[-1] if x is not None and x.dim() > 0 else 0
        top_k = max(1, M_total // max(1, local_tokens))
        if threshold > 0 and local_tokens <= threshold:
            dispatch_payload = torch.empty((local_tokens, hidden_size), dtype=x.dtype, device="meta")
            combine_payload = torch.empty((local_tokens * top_k, hidden_size), dtype=x.dtype, device="meta")
            dispatch_info = OpInvokeInfo(
                torch.ops.tensor_cast.all_gather.default,
                (dispatch_payload, 0, rank, rank_group),
                None,
                dispatch_payload,
            )
            combine_info = OpInvokeInfo(
                torch.ops.tensor_cast.all_gather.default,
                (combine_payload, 0, rank, rank_group),
                None,
                combine_payload,
            )
            dispatch_result = _estimate_collective_comm(
                dispatch_info, device_profile, communication_context=op_efficiency, fused=True
            )
            combine_result = _estimate_collective_comm(
                combine_info, device_profile, communication_context=op_efficiency, fused=True
            )
            comm_time_s = dispatch_result.execution_time_s + combine_result.execution_time_s
            comm_mode = "moe_allgather"
        else:
            comm_info = OpInvokeInfo(
                torch.ops.tensor_cast.all_to_all.default,
                (routed_x, split_sizes, split_sizes, rank, rank_group),
                None,
                routed_x,
            )
            one_a2a_result = _estimate_collective_comm(
                comm_info, device_profile, communication_context=op_efficiency, fused=True
            )
            comm_time_s = 2 * one_a2a_result.execution_time_s

    roofline_time_s = max(total_compute_s, memory_time_s)
    total_time_s = roofline_time_s + comm_time_s

    result = PerformanceModel.Result(
        execution_time_s=total_time_s,
        statistics={
            "overlap_model": f"max(gmm1+gmm2, memory) + 2*{comm_mode}",
            "comm_mode": comm_mode,
            "gmm1_compute_s": gmm1_compute_s,
            "gmm2_compute_s": gmm2_compute_s,
            StatsKey.COMPUTE: total_compute_s,
            StatsKey.MEMORY_ACCESS: memory_time_s,
            "memory_bytes": memory_bytes,
            "comm_time_s": comm_time_s,
            "is_compute_bound": total_compute_s > memory_time_s,
        },
    )
    if op_efficiency is not None and op_efficiency.uses_dynamic_only_override:
        launch_s = _estimate_static_cost(gmm1_props, device_profile)
        result.execution_time_s += launch_s
        result.statistics["static_cost_time_s"] = launch_s
    return result


def _build_grouped_gmm_args_for_estimator(gmm_target, dummy_x_list: list[torch.Tensor], gmm_w_args: tuple) -> tuple:
    """Materialize grouped_matmul args for estimator-only dummy invocation."""
    if gmm_target in {
        torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_quant_int4_swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_quant.default,
        torch.ops.tensor_cast.grouped_matmul_quant_int4.default,
    }:
        if len(gmm_w_args) != 5:
            raise ValueError(
                f"Unexpected DFC grouped quant GMM weight arg count for {gmm_target}: expected 5, got {len(gmm_w_args)}"
            )
        gmm_w, gmm_ws, gmm_wo, gmm_bias, gmm_dt = gmm_w_args
        x_scale = [torch.empty((), dtype=torch.float32, device="meta")] * len(dummy_x_list)
        x_offset = [None] * len(dummy_x_list)
        return (
            dummy_x_list,
            gmm_w,
            gmm_ws,
            gmm_wo,
            x_scale,
            x_offset,
            gmm_bias,
            gmm_dt,
        )
    return (dummy_x_list, *gmm_w_args)


@register_op_estimator(torch.ops.tensor_cast.dispatch_ffn_combine.default, None, supports_op_efficiency=True)
def _estimate_dfc_bf16(
    op_invoke_info: OpInvokeInfo, device_profile: DeviceProfile, *, op_efficiency=None
) -> PerformanceModel.Result:
    (x, expert_indices, gmm1_w, gmm1_bias, gmm2_w, gmm2_bias, rank, rank_group) = op_invoke_info.args
    return _estimate_dfc_common(
        op_invoke_info,
        device_profile,
        x,
        expert_indices,
        gmm1_swiglu_target=torch.ops.tensor_cast.grouped_matmul_swiglu.default,
        gmm1_w_args=(gmm1_w, gmm1_bias),
        gmm2_target=torch.ops.tensor_cast.grouped_matmul.default,
        gmm2_w_args=(gmm2_w, gmm2_bias),
        rank=rank,
        rank_group=rank_group,
        op_efficiency=op_efficiency,
    )


@register_op_estimator(torch.ops.tensor_cast.dispatch_ffn_combine_quant.default, None, supports_op_efficiency=True)
def _estimate_dfc_quant(
    op_invoke_info: OpInvokeInfo, device_profile: DeviceProfile, *, op_efficiency=None
) -> PerformanceModel.Result:
    (
        x,
        ei,
        gmm1_w,
        gmm1_ws,
        gmm1_wo,
        gmm1_bias,
        gmm1_dt,
        gmm2_w,
        gmm2_ws,
        gmm2_wo,
        gmm2_bias,
        gmm2_dt,
        rank,
        rg,
    ) = op_invoke_info.args
    return _estimate_dfc_common(
        op_invoke_info,
        device_profile,
        x,
        ei,
        gmm1_swiglu_target=torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default,
        gmm1_w_args=(gmm1_w, gmm1_ws, gmm1_wo, gmm1_bias, gmm1_dt),
        gmm2_target=torch.ops.tensor_cast.grouped_matmul_quant.default,
        gmm2_w_args=(gmm2_w, gmm2_ws, gmm2_wo, gmm2_bias, gmm2_dt),
        rank=rank,
        rank_group=rg,
        op_efficiency=op_efficiency,
    )


@register_op_estimator(torch.ops.tensor_cast.dispatch_ffn_combine_quant_int4.default, None, supports_op_efficiency=True)
def _estimate_dfc_quant_int4(
    op_invoke_info: OpInvokeInfo, device_profile: DeviceProfile, *, op_efficiency=None
) -> PerformanceModel.Result:
    (
        x,
        ei,
        gmm1_w,
        gmm1_ws,
        gmm1_wo,
        gmm1_bias,
        gmm1_dt,
        gmm2_w,
        gmm2_ws,
        gmm2_wo,
        gmm2_bias,
        gmm2_dt,
        rank,
        rg,
    ) = op_invoke_info.args
    return _estimate_dfc_common(
        op_invoke_info,
        device_profile,
        x,
        ei,
        gmm1_swiglu_target=torch.ops.tensor_cast.grouped_matmul_quant_int4_swiglu.default,
        gmm1_w_args=(gmm1_w, gmm1_ws, gmm1_wo, gmm1_bias, gmm1_dt),
        gmm2_target=torch.ops.tensor_cast.grouped_matmul_quant_int4.default,
        gmm2_w_args=(gmm2_w, gmm2_ws, gmm2_wo, gmm2_bias, gmm2_dt),
        rank=rank,
        rank_group=rg,
        op_efficiency=op_efficiency,
    )


@register_op_estimator(torch.ops.tensor_cast.dispatch_ffn_combine_fp8.default, None, supports_op_efficiency=True)
def _estimate_dfc_fp8(
    op_invoke_info: OpInvokeInfo, device_profile: DeviceProfile, *, op_efficiency=None
) -> PerformanceModel.Result:
    (
        x,
        ei,
        gmm1_w,
        gmm1_ws,
        gmm1_xs,
        gmm1_bias,
        gmm1_dt,
        gmm2_w,
        gmm2_ws,
        gmm2_xs,
        gmm2_bias,
        gmm2_dt,
        rank,
        rg,
    ) = op_invoke_info.args
    return _estimate_dfc_common(
        op_invoke_info,
        device_profile,
        x,
        ei,
        gmm1_swiglu_target=torch.ops.tensor_cast.grouped_matmul_fp8_swiglu.default,
        gmm1_w_args=(gmm1_w, gmm1_ws, gmm1_xs, gmm1_bias, gmm1_dt),
        gmm2_target=torch.ops.tensor_cast.grouped_matmul_fp8.default,
        gmm2_w_args=(gmm2_w, gmm2_ws, gmm2_xs, gmm2_bias, gmm2_dt),
        rank=rank,
        rank_group=rg,
        op_efficiency=op_efficiency,
    )


@register_op_estimator(torch.ops.tensor_cast.dispatch_ffn_combine_mxfp4.default, None, supports_op_efficiency=True)
def _estimate_dfc_mxfp4(
    op_invoke_info: OpInvokeInfo, device_profile: DeviceProfile, *, op_efficiency=None
) -> PerformanceModel.Result:
    (
        x,
        ei,
        gmm1_w,
        gmm1_ws,
        gmm1_xs,
        gmm1_bias,
        gmm1_dt,
        gmm1_group_size,
        gmm2_w,
        gmm2_ws,
        gmm2_xs,
        gmm2_bias,
        gmm2_dt,
        rank,
        rg,
    ) = op_invoke_info.args
    return _estimate_dfc_common(
        op_invoke_info,
        device_profile,
        x,
        ei,
        gmm1_swiglu_target=torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu_quant.default,
        gmm1_w_args=(gmm1_w, gmm1_ws, gmm1_xs, gmm1_bias, gmm1_dt, gmm1_group_size),
        gmm2_target=torch.ops.tensor_cast.grouped_matmul_mxfp4.default,
        gmm2_w_args=(gmm2_w, gmm2_ws, gmm2_xs, gmm2_bias, gmm2_dt),
        rank=rank,
        rank_group=rg,
        op_efficiency=op_efficiency,
    )


# dsa_indexer scores query tokens against a paged historical indexer cache.  Model
# sparse/random cache access as physical historical-cache bytes expanded by an
# efficiency factor; do not model hardware-specific L1/L2/MTE behavior here.
# Formula: historical_effective_read_bytes = historical_physical_read_bytes / eta.
_DSA_INDEXER_PAGED_CACHE_READ_EFFICIENCY_DECODE_BASE = 0.30
_DSA_INDEXER_PAGED_CACHE_READ_EFFICIENCY_DECODE_LOG2_BLOCK_SCALE = 0.23
_DSA_INDEXER_PAGED_CACHE_READ_EFFICIENCY_DECODE_REFERENCE_BLOCK_COUNT = 128
_DSA_INDEXER_PAGED_CACHE_READ_EFFICIENCY_DECODE_FLOOR = 0.15
# Prefill walks many adjacent queries over the same historical cache span, so use
# a fixed calibrated efficiency for the current fixed-block-size paged-cache layout.
# Formula: eta_prefill = prefill_eta.
_DSA_INDEXER_PAGED_CACHE_READ_EFFICIENCY_PREFILL = 0.90
# Fraction of prefill query tokens that effectively cause independent historical
# cache reads after adjacent-query reuse is amortized.  This is a generic data reuse
# factor, not a cache-level-specific optimization.  Formula:
# prefill_query_units = ceil(query_len * prefill_query_scale).
_DSA_INDEXER_PREFILL_CACHE_READ_QUERY_SCALE = 0.25


def _dsa_indexer_metadata_cache_len(indexer_cache: torch.Tensor, block_tables: Optional[torch.Tensor]) -> int:
    block_size = int(indexer_cache.size(1))
    if block_tables is not None:
        return int(block_tables.size(1) * block_size)
    return int(indexer_cache.size(0) * block_size)


def _estimate_dsa_indexer_decode_page_efficiency(logical_cache_block_count: int) -> float:
    """Estimate decode historical-cache read efficiency from active cache blocks.
    eta = max(floor, min(base + scale * log2(block_count / reference_block_count), 1));
    more blocks amortize random page traversal, but efficiency is bounded to
    avoid hardware-specific cache assumptions.
    """
    block_count = max(logical_cache_block_count, 1)
    log2_block_scale = math.log2(block_count / _DSA_INDEXER_PAGED_CACHE_READ_EFFICIENCY_DECODE_REFERENCE_BLOCK_COUNT)
    eta = (
        _DSA_INDEXER_PAGED_CACHE_READ_EFFICIENCY_DECODE_BASE
        + _DSA_INDEXER_PAGED_CACHE_READ_EFFICIENCY_DECODE_LOG2_BLOCK_SCALE * log2_block_scale
    )
    return max(_DSA_INDEXER_PAGED_CACHE_READ_EFFICIENCY_DECODE_FLOOR, min(eta, 1.0))


def _dsa_indexer_request_accounting(
    hidden_states: torch.Tensor,
    indexer_cache: torch.Tensor,
    request_total_seq_lens: Optional[torch.Tensor],
    request_query_lens: Optional[torch.Tensor],
    is_decode_values: Optional[List[bool]],
    block_tables: Optional[torch.Tensor],
) -> List[Tuple[int, int, bool]]:
    """Return concrete ``(query_len, seq_len, is_decode)`` values per request."""
    batch, query_len, _ = hidden_states.shape
    total_query_tokens = int(batch * query_len)

    query_values = None
    if isinstance(request_query_lens, torch.Tensor) and not _tensor_value_unavailable(request_query_lens):
        query_values = [int(value) for value in request_query_lens.reshape(-1).tolist()]

    seq_values = None
    if isinstance(request_total_seq_lens, torch.Tensor) and not _tensor_value_unavailable(request_total_seq_lens):
        seq_values = [int(value) for value in request_total_seq_lens.reshape(-1).tolist()]

    if query_values is not None:
        request_count = len(query_values)
    elif seq_values is not None:
        request_count = len(seq_values)
    elif isinstance(request_query_lens, torch.Tensor):
        request_count = int(request_query_lens.numel())
    elif isinstance(request_total_seq_lens, torch.Tensor):
        request_count = int(request_total_seq_lens.numel())
    elif is_decode_values is not None:
        request_count = len(is_decode_values)
    else:
        request_count = int(batch)

    if request_count <= 0:
        raise ValueError("dsa_indexer request metadata must describe at least one request")

    if query_values is None:
        tokens_per_request, remainder = divmod(total_query_tokens, request_count)
        query_values = [tokens_per_request + int(index < remainder) for index in range(request_count)]

    if seq_values is None:
        active_cache_len = _dsa_indexer_metadata_cache_len(indexer_cache, block_tables)
        seq_values = [active_cache_len] * request_count
    elif len(seq_values) != request_count:
        raise ValueError(
            "dsa_indexer seq_lens and query_lens must describe the same number of requests "
            f"(got {len(seq_values)} and {request_count})"
        )

    decode_values = _sparse_mla_decode_mask(
        torch.tensor(query_values, dtype=torch.int64),
        is_decode_values,
    ).tolist()
    return list(zip(query_values, seq_values, decode_values))


def _estimate_dsa_indexer_paged_cache_read_breakdown(
    hidden_states: torch.Tensor,
    indexer_cache: torch.Tensor,
    head_dim: int,
    request_total_seq_lens: Optional[torch.Tensor],
    request_query_lens: Optional[torch.Tensor] = None,
    is_decode_values: Optional[List[bool]] = None,
    block_tables: Optional[torch.Tensor] = None,
    fp8_mode: bool = False,
    key_scale: Optional[torch.Tensor] = None,
):
    """Break down DSA cache traffic while preserving each request's explicit phase."""
    batch, query_len, _ = hidden_states.shape
    index_head_dim = indexer_cache.size(-1)
    block_size = indexer_cache.size(1)
    dtype_size = indexer_cache.element_size()
    scale_bytes_per_token = ((head_dim + 127) // 128) * 4 if fp8_mode else 0
    if key_scale is not None:
        scale_bytes_per_token = math.prod(key_scale.shape[2:]) * key_scale.element_size()
    bytes_per_historical_token = index_head_dim * dtype_size + scale_bytes_per_token
    historical_effective_read_bytes = 0.0

    for request_query_len, request_seq_len, is_decode in _dsa_indexer_request_accounting(
        hidden_states,
        indexer_cache,
        request_total_seq_lens,
        request_query_lens,
        is_decode_values,
        block_tables,
    ):
        logical_cache_block_count = math.ceil(request_seq_len / block_size)
        if is_decode:
            eta = _estimate_dsa_indexer_decode_page_efficiency(logical_cache_block_count)
            query_units = int(request_query_len > 0) if key_scale is not None else request_query_len
        else:
            eta = _DSA_INDEXER_PAGED_CACHE_READ_EFFICIENCY_PREFILL
            query_units = math.ceil(request_query_len * _DSA_INDEXER_PREFILL_CACHE_READ_QUERY_SCALE)
        historical_physical_read_bytes = query_units * request_seq_len * bytes_per_historical_token
        if historical_physical_read_bytes != 0:
            historical_effective_read_bytes += historical_physical_read_bytes / eta

    append_cache_write_bytes = batch * query_len * index_head_dim * dtype_size
    append_scale_write_bytes = batch * query_len * scale_bytes_per_token

    return {
        "historical_effective_read_bytes": historical_effective_read_bytes,
        "append_cache_write_bytes": append_cache_write_bytes,
        "append_scale_write_bytes": append_scale_write_bytes,
    }


def _estimate_dsa_indexer_breakdown(
    hidden_states: torch.Tensor,
    qa_normed: torch.Tensor,
    indexer_cache: torch.Tensor,
    num_heads: int,
    head_dim: int,
    qk_rope_head_dim: int,
    topk_limit: int,
    request_total_seq_lens: torch.Tensor,
    request_query_lens: Optional[torch.Tensor] = None,
    is_decode_values: Optional[List[bool]] = None,
    block_tables: Optional[torch.Tensor] = None,
    fp8_mode: bool = False,
):
    """Estimate dsa_indexer MMA/GP work and cache traffic for analytic roofline. Projection and score math use active sequence lengths for compute, while cache traffic is delegated to the paged-cache breakdown so sparse historical reads are expanded by efficiency and append writes stay physical."""
    batch, seq_len, hidden_size = hidden_states.shape
    q_lora_rank = qa_normed.shape[-1]

    # DeepSeek-V3.2 splits the Indexer into a few distinct buckets:
    #   1) q projection from the low-rank query stream into [num_heads, head_dim]
    #   2) k projection from hidden states into head_dim
    #   3) head-routing projection from hidden states into num_heads
    #   4) RoPE on the query/key rotary slices
    #   5) fp8-only rotate_activation + blockwise quantization
    #   6) fp8_index-style scoring over the active cache
    #   7) top-k selection over the active sequence axis
    #
    # The counts below are intentionally split so the roofline model can place the
    # heavy matrix multiplies in MMA buckets and the elementwise / reduction work in
    # GP buckets.  All matrix multiply terms use FMA -> 2 FLOPs.

    # 1) q projection: (B * S, q_lora_rank) @ (q_lora_rank, H * D)
    q_proj_mma = 2 * batch * seq_len * q_lora_rank * num_heads * head_dim

    # 2) k projection: (B * S, hidden_size) @ (hidden_size, D)
    k_proj_mma = 2 * batch * seq_len * hidden_size * head_dim

    # 3) head routing projection: (B * S, hidden_size) @ (hidden_size, H)
    # This is the learned head-weight projection used to mix per-head scores.
    weights_proj_mma = 2 * batch * seq_len * hidden_size * num_heads

    # 4) RoPE work on the q/k rotary slices.  The q slice is per-head, while k is
    #    shared across heads, so the two terms have different widths.
    rope_gp = batch * seq_len * (num_heads * qk_rope_head_dim + qk_rope_head_dim) * 3

    # 5) fp8-only activation rotation and blockwise quantization.  DeepSeek-V3.2's
    #    reference kernel applies a Hadamard-style rotate_activation before quantizing
    #    q and k to FP8.  We model those as GP because they are elementwise transforms.
    rotate_activation_gp = 0
    act_quant_gp = 0
    if fp8_mode:
        # rotate_activation is applied after q/k are fully reassembled, so it runs
        # over the full query head tensor plus the full key tensor.
        rotate_activation_gp = batch * seq_len * (num_heads * head_dim + head_dim)
        # act_quant performs blockwise fp8 quantization over the same full tensors.
        act_quant_gp = batch * seq_len * (num_heads * head_dim + head_dim)

    # 6) score work.  The reference implementation computes a per-head score tensor
    #    against the active cache, then combines those head scores with the learned
    #    routing weights into one index score.
    max_request_total_seq_len = _max_seq_len_or_metadata_bound(
        request_total_seq_lens,
        _dsa_indexer_metadata_cache_len(indexer_cache, block_tables),
    )
    active_cache_len = max_request_total_seq_len or seq_len
    qk_index_mma = 2 * batch * seq_len * num_heads * active_cache_len * head_dim

    paged_cache_read_breakdown = _estimate_dsa_indexer_paged_cache_read_breakdown(
        hidden_states,
        indexer_cache,
        head_dim,
        request_total_seq_lens=request_total_seq_lens,
        request_query_lens=request_query_lens,
        is_decode_values=is_decode_values,
        block_tables=block_tables,
        fp8_mode=fp8_mode,
    )
    # BF16/GLM5-style head mixing keeps the learned weight multiply in the base path.
    # The fp8-only terms are layered on top when fp8_mode is enabled.
    head_weight_mul_gp = batch * seq_len * num_heads * active_cache_len
    head_reduce_gp = batch * seq_len * num_heads * active_cache_len
    head_relu_gp = 0
    head_q_scale_mul_gp = 0
    head_k_scale_mul_gp = 0
    if fp8_mode:
        # DeepSeek-V3.2 adds fp8-only score shaping around the head mix.
        head_relu_gp = batch * seq_len * num_heads * active_cache_len
        head_q_scale_mul_gp = batch * seq_len * num_heads * active_cache_len
        head_k_scale_mul_gp = batch * seq_len * active_cache_len

    # 7) top-k selection over the active axis.
    topk_gp = batch * seq_len * active_cache_len

    return {
        "q_proj_mma": q_proj_mma,
        "k_proj_mma": k_proj_mma,
        "weights_proj_mma": weights_proj_mma,
        "rope_gp": rope_gp,
        "rotate_activation_gp": rotate_activation_gp,
        "act_quant_gp": act_quant_gp,
        "qk_index_mma": qk_index_mma,
        "head_relu_gp": head_relu_gp,
        "head_q_scale_mul_gp": head_q_scale_mul_gp,
        "head_weight_mul_gp": head_weight_mul_gp,
        "head_reduce_gp": head_reduce_gp,
        "head_k_scale_mul_gp": head_k_scale_mul_gp,
        "topk_gp": topk_gp,
        **paged_cache_read_breakdown,
    }


from . import builtin_model  # noqa: E402,F401  # Triggers built-in op registrations at import time.


def _safe_tensor_int_list(values, fallback_total: int | None = None) -> list[int]:
    """Return concrete integer values, or a conservative compile-time fallback.

    During torch.compile, multistream scheduling estimates custom op costs with
    FakeTensors. Calling ``tolist()`` on those tensors can recurse through fake
    dispatch indefinitely, so cost formulas must not require their real values.
    """
    if isinstance(values, torch.Tensor):
        size = int(values.shape[0]) if values.dim() > 0 else 1
        if getattr(values, "fake_mode", None) is not None or values.device.type == "meta":
            if fallback_total is None:
                return [1] * size
            base = int(fallback_total) // max(size, 1)
            rem = int(fallback_total) % max(size, 1)
            return [base + (i < rem) for i in range(size)]
        try:
            return [int(v) for v in values.detach().cpu().tolist()]
        except Exception:
            if fallback_total is None:
                return [1] * size
            base = int(fallback_total) // max(size, 1)
            rem = int(fallback_total) % max(size, 1)
            return [base + (i < rem) for i in range(size)]
    return [int(v) for v in values]


def _resolve_attention_lengths(
    tensor_values: torch.Tensor,
    materialized_values: list[int] | None,
    fallback_total: int,
) -> list[int]:
    if materialized_values is None:
        return _safe_tensor_int_list(tensor_values, fallback_total=fallback_total)

    values = [int(value) for value in materialized_values]
    expected_size = int(tensor_values.shape[0]) if tensor_values.dim() > 0 else 1
    if len(values) != expected_size:
        raise ValueError(f"Expected {expected_size} materialized attention lengths, got {len(values)}")
    return values


def _minimax_m3_is_prefill_request(
    query_len: int,
    request_idx: int,
    is_decode_values: list[bool] | None,
) -> bool:
    if is_decode_values is not None:
        return not bool(is_decode_values[request_idx])
    return query_len > 1


def _estimate_minimax_m3_prefill_sparse_attention_kv_read_pairs(
    context_len: int,
    query_len: int,
    topk_blocks: int,
    block_size: int,
    attended_pairs: int,
) -> int:
    """Estimate effective K/V read pairs for MiniMax-M3 prefill sparse attention.

    ``attended_pairs`` is the semantic upper bound produced by summing every
    query token's selected key tokens. Use ``topk_blocks * block_size`` as the
    minimum selected K/V capacity and take a geometric mean between that lower
    bound and the semantic upper bound as a conservative middle ground.
    """

    del context_len
    if query_len <= 0 or block_size <= 0 or topk_blocks <= 0 or attended_pairs <= 0:
        return 0

    selected_kv_capacity = topk_blocks * block_size
    return max(selected_kv_capacity, math.ceil(math.sqrt(selected_kv_capacity * attended_pairs)))


def _estimate_minimax_indexer_breakdown(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    seq_lens: torch.Tensor,
    query_lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
    seq_lens_values: list[int] | None = None,
    query_lens_values: list[int] | None = None,
    is_decode_values: list[bool] | None = None,
):
    """Estimate FLOPs and memory bytes for minimax_indexer.

    Formula reference: M3-msmodeling.md section 4.1.
    Variable naming: N = num_indexer_heads, D = indexer_head_dim.
    """
    T = idx_q.shape[0]
    N = idx_q.shape[1]
    D = idx_q.shape[2]
    K = topk_blocks
    B_s = block_size

    s = idx_q.element_size()

    # --- MMA ---
    # 4.1.4 Index Block Score (QK^T scoring)
    # sum_b(Q_b * N * L_b * D) * 2
    Q_b_list = _resolve_attention_lengths(query_lens, query_lens_values, fallback_total=T)
    L_b_list = _resolve_attention_lengths(seq_lens, seq_lens_values, fallback_total=T)
    if is_decode_values is not None and len(is_decode_values) != len(Q_b_list):
        raise ValueError(f"Expected {len(Q_b_list)} attention phase values, got {len(is_decode_values)}")
    index_qk_mma = 0
    sum_qb_nb_lb = 0
    sum_qb_nb_bn = 0
    for Q_b, L_b in zip(Q_b_list, L_b_list):
        B_n = math.ceil(L_b / B_s) if B_s > 0 else 0
        index_qk_mma += 2 * Q_b * N * L_b * D
        sum_qb_nb_lb += Q_b * N * L_b
        sum_qb_nb_bn += Q_b * N * B_n

    # --- GP ---
    # 4.1.4 Block reduce (score_type = max)
    block_reduce_gp = sum_qb_nb_lb

    # 4.1.5 Top-k selection
    c_topk = max(int(math.ceil(math.log2(max(K, 2)))), 1)
    topk_gp = c_topk * sum_qb_nb_bn

    # Index K cache write is modeled by the standalone siso_reshape_and_cache op
    # and therefore excluded from minimax_indexer's bytes_total.

    # 4.1.4 Block Score
    bytes_score = bytes_of_tensor(idx_q)
    for Q_b, L_b in zip(Q_b_list, L_b_list):
        B_n = math.ceil(L_b / B_s) if B_s > 0 else 0
        # The local Hugging Face source computes idx_q.float() @ idx_k.float().T.
        # Model one logical read of the visible K tensor per request; deployment
        # TopK tile shapes are not treated as fewer semantic candidate blocks.
        bytes_score += L_b * D * s
        bytes_score += 4 * Q_b * N * B_n

    # 4.1.5 Top-k Selection
    bytes_topk = 4 * sum_qb_nb_bn + 4 * T * N * K

    mma_total = index_qk_mma
    gp_total = block_reduce_gp + topk_gp
    bytes_total = bytes_score + bytes_topk

    return {
        "mma_total": mma_total,
        "gp_total": gp_total,
        "bytes_total": bytes_total,
    }


def _estimate_minimax_sparse_attention_breakdown(
    query: torch.Tensor,
    seq_lens: torch.Tensor,
    query_lens: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    topk_blocks: int,
    block_size: int,
    local_blocks: int,
    seq_lens_values: list[int] | None = None,
    query_lens_values: list[int] | None = None,
    is_decode_values: list[bool] | None = None,
):
    """Estimate FLOPs and memory bytes for minimax_sparse_attention.

    Formula reference: M3-msmodeling.md section 4.2.
    Boundary: sparse attention body. Q/K/V projection, QK norm, RoPE, cache write, and o_proj are separate ops.
    """
    T = math.prod(query.shape[:-1])
    N_q = num_q_heads
    N_kv = num_kv_heads
    D = head_dim
    K = topk_blocks
    B_s = block_size
    s = query.element_size()

    # --- Sparse Attention ---
    Q_b_list = _resolve_attention_lengths(query_lens, query_lens_values, fallback_total=T)
    L_b_list = _resolve_attention_lengths(seq_lens, seq_lens_values, fallback_total=T)
    if is_decode_values is not None and len(is_decode_values) != len(Q_b_list):
        raise ValueError(f"Expected {len(Q_b_list)} attention phase values, got {len(is_decode_values)}")

    attn_mma = 0
    attn_gp = 0
    qo_bytes = 2 * s * T * N_q * D
    kv_bytes = 0
    topk_bytes = 4 * T * N_kv * K

    for request_idx, (Q_b, L_b) in enumerate(zip(Q_b_list, L_b_list)):
        context_len = max(L_b - Q_b, 0)
        attended_pairs = 0
        for query_idx in range(Q_b):
            visible_tokens = context_len + query_idx + 1
            visible_blocks = math.ceil(visible_tokens / B_s) if B_s > 0 else 0
            selected_blocks = min(visible_blocks, K)
            if selected_blocks <= 0:
                continue
            if local_blocks > 0:
                current_block_tokens = (visible_tokens - 1) % B_s + 1
                attended_tokens = (selected_blocks - 1) * B_s + current_block_tokens
            else:
                attended_tokens = min(visible_tokens, selected_blocks * B_s)
            attended_pairs += attended_tokens

        # MMA: QK^T + PV => 4 * N_q * sum_q(attended_tokens_q) * D
        attn_mma += 4 * N_q * attended_pairs * D

        # GP: softmax ~6 ops per attended score.
        attn_gp += 6 * N_q * attended_pairs

        # KV read: prefill uses a geometric mean between selected K/V capacity
        # and semantic attended pairs; decode is capped by selected K/V capacity.
        if _minimax_m3_is_prefill_request(Q_b, request_idx, is_decode_values):
            effective_attended_pairs = _estimate_minimax_m3_prefill_sparse_attention_kv_read_pairs(
                context_len,
                Q_b,
                K,
                B_s,
                attended_pairs,
            )
        else:
            effective_attended_pairs = min(K * B_s, L_b)
        kv_read_bytes = 2 * s * effective_attended_pairs * N_kv * D
        kv_bytes += kv_read_bytes

    # --- Aggregate ---
    mma_total = attn_mma
    gp_total = attn_gp
    bytes_total = qo_bytes + kv_bytes + topk_bytes

    return {
        "mma_total": mma_total,
        "gp_total": gp_total,
        "bytes_total": bytes_total,
    }


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.minimax_indexer.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    idx_q = op_invoke_info.args[0]
    idx_k = op_invoke_info.args[1]
    seq_lens = op_invoke_info.args[2]
    query_lens = op_invoke_info.args[3]
    topk_blocks = op_invoke_info.kwargs["topk_blocks"]
    block_size = op_invoke_info.kwargs["block_size"]

    breakdown = _estimate_minimax_indexer_breakdown(
        idx_q,
        idx_k,
        seq_lens,
        query_lens,
        topk_blocks,
        block_size,
        op_invoke_info.kwargs.get("seq_lens_values"),
        op_invoke_info.kwargs.get("query_lens_values"),
        op_invoke_info.kwargs.get("is_decode_values"),
    )

    # Exclude idx_q (args[0]) and idx_k (args[1]): idx_q read is counted inside
    # breakdown["bytes_total"] (block score formula), and idx_k is read by the
    # block score K-cache term. Index K cache write is modeled by the standalone
    # siso_reshape_and_cache op, not here.
    properties = op_invoke_info.get_memory_access_properties(
        exclude_input_ids={0, 1},
        exclude_output_ids={0},
    )
    _accumulate_compute_ops(
        properties,
        idx_q.dtype,
        mma_ops=breakdown["mma_total"],
        gp_ops=breakdown["gp_total"],
    )
    properties.memory_readwrite_bytes += breakdown["bytes_total"]
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.minimax_sparse_attention.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    query = op_invoke_info.args[0]
    seq_lens = op_invoke_info.args[4]
    query_lens = op_invoke_info.args[5]
    num_q_heads = op_invoke_info.kwargs["num_q_heads"]
    num_kv_heads = op_invoke_info.kwargs["num_kv_heads"]
    head_dim = op_invoke_info.kwargs["head_dim"]
    topk_blocks = op_invoke_info.kwargs["topk_blocks"]
    block_size = op_invoke_info.kwargs["block_size"]
    local_blocks = op_invoke_info.kwargs["local_blocks"]

    breakdown = _estimate_minimax_sparse_attention_breakdown(
        query,
        seq_lens,
        query_lens,
        num_q_heads,
        num_kv_heads,
        head_dim,
        topk_blocks,
        block_size,
        local_blocks,
        op_invoke_info.kwargs.get("seq_lens_values"),
        op_invoke_info.kwargs.get("query_lens_values"),
        op_invoke_info.kwargs.get("is_decode_values"),
    )

    properties = op_invoke_info.get_memory_access_properties(
        exclude_input_ids={0, 1, 2, 3},
        exclude_output_ids={0},
    )
    _accumulate_compute_ops(
        properties,
        query.dtype,
        mma_ops=breakdown["mma_total"],
        gp_ops=breakdown["gp_total"],
    )
    properties.memory_readwrite_bytes += breakdown["bytes_total"]
    return properties


def _qsa_is_prefill_request(
    query_len: int,
    request_idx: int,
    is_decode_values: list[bool] | None,
) -> bool:
    if is_decode_values is not None:
        return not bool(is_decode_values[request_idx])
    return query_len > 1


def _estimate_qsa_prefill_kv_read_pairs(
    context_len: int,
    query_len: int,
    topk_blocks: int,
    block_size: int,
    attended_pairs: int,
):
    """Prefill KV read pairs for qsa_sparse_attention.

    Mirrors the MiniMax-M3 prefill modeling: the gathered KV read lies between
    the per-query selected capacity and the semantic attended pairs; use their
    geometric mean, floored at the selected capacity. Both bounds are clamped
    to ``attended_pairs``: a short prompt that has not yet filled the sparse
    budget must not be billed for KV entries that do not exist.
    """
    selected_kv_capacity = topk_blocks * block_size
    estimate = max(selected_kv_capacity, math.ceil(math.sqrt(selected_kv_capacity * attended_pairs)))
    return min(estimate, attended_pairs)


def _estimate_qsa_indexer_breakdown(
    idx_q: torch.Tensor,
    seq_lens: torch.Tensor,
    query_lens: torch.Tensor,
    topk_blocks: int,
    compress_ratio: int,
    seq_lens_values: list[int] | None = None,
    query_lens_values: list[int] | None = None,
    is_decode_values: list[bool] | None = None,
    k_cache: torch.Tensor | None = None,
):
    """Estimate FLOPs and memory bytes for qsa_indexer (Qwen Sparse Attention).

    QSA scores each query token against *compressed* micro-blocks of
    ``compress_ratio`` tokens, then reduces scores over the indexer heads
    (MQA) before a head-shared top-k. Billing assumption: the measured
    aclnnQuantLightningIndexerV2 kernel consumes a pre-pooled micro-block
    cache (one D-dim entry per ``compress_ratio`` tokens plus one FP32
    scale per block for a 1-byte cache) and keeps the head scores on-chip,
    so the formula bills that read; the simulated graph itself still keeps
    the per-token cache write (see the qsa_indexer op docstring).
    Variable naming: N = num_indexer_heads, D = indexer_head_dim,
    c = compress_ratio, B_n = visible compressed blocks.
    """
    T = idx_q.shape[0]
    N = idx_q.shape[1]
    D = idx_q.shape[2]
    K = topk_blocks
    c = compress_ratio

    s = idx_q.element_size()
    s_k = k_cache.element_size() if k_cache is not None else s
    # One FP32 scale per micro-block when the cache holds 1-byte keys.
    scale_bytes = 4 if s_k == 1 else 0

    Q_b_list = _resolve_attention_lengths(query_lens, query_lens_values, fallback_total=T)
    L_b_list = _resolve_attention_lengths(seq_lens, seq_lens_values, fallback_total=T)
    if is_decode_values is not None and len(is_decode_values) != len(Q_b_list):
        raise ValueError(f"Expected {len(Q_b_list)} attention phase values, got {len(is_decode_values)}")

    # --- MMA ---
    # Compressed-block score: sum_b(Q_b * N * B_n * D) * 2. Scoring happens on
    # the B_n pooled block vectors, so the MMA term scales with the block
    # count, not with L_b tokens (the QSA saving vs a token-granularity
    # indexer).
    score_mma = 0
    head_reduce_gp = 0
    sum_qb_bn = 0
    bytes_score = bytes_of_tensor(idx_q)
    for Q_b, L_b in zip(Q_b_list, L_b_list):
        B_n = math.ceil(L_b / c) if c > 0 else 0
        score_mma += 2 * Q_b * N * B_n * D
        # Head-mean reduction over N indexer heads, 1 op per score element
        # (same reduce convention as the MiniMax-M3 block reduce).
        head_reduce_gp += Q_b * N * B_n
        sum_qb_bn += Q_b * B_n
        # One logical read of the visible pooled K cache per request
        # (kv_heads=1): B_n block vectors of D elements each, plus one FP32
        # scale per block for a 1-byte cache (see docstring). Head scores
        # stay on-chip, so no HBM score round-trip is billed.
        bytes_score += B_n * (D * s_k + scale_bytes)

    # --- GP ---
    # Head-shared top-k over B_n reduced candidates per query.
    c_topk = max(int(math.ceil(math.log2(max(K, 2)))), 1)
    topk_gp = c_topk * sum_qb_bn

    # --- bytes ---
    # Only the int32 selected indices reach HBM; candidate scores stay
    # on-chip for the fused top-k.
    bytes_topk = 4 * T * K

    mma_total = score_mma
    gp_total = head_reduce_gp + topk_gp
    bytes_total = bytes_score + bytes_topk

    return {
        "mma_total": mma_total,
        "gp_total": gp_total,
        "bytes_total": bytes_total,
    }


def _estimate_qsa_sparse_attention_breakdown(
    query: torch.Tensor,
    seq_lens: torch.Tensor,
    query_lens: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    topk_blocks: int,
    compress_ratio: int,
    seq_lens_values: list[int] | None = None,
    query_lens_values: list[int] | None = None,
    is_decode_values: list[bool] | None = None,
    kv_quant_dtype: torch.dtype | None = None,
):
    """Estimate FLOPs and memory bytes for qsa_sparse_attention.

    Boundary: sparse attention body over the top-k selected micro-blocks
    (compress_ratio tokens per block). Q/K/V projection, partial RoPE,
    cache write and o_proj are separate ops.
    Variable naming: N_q = num query heads, N_kv = num KV heads, D = head_dim,
    K = topk_blocks, c = compress_ratio.
    """
    T = math.prod(query.shape[:-1])
    N_q = num_q_heads
    N_kv = num_kv_heads
    D = head_dim
    K = topk_blocks
    B_s = compress_ratio
    s = query.element_size()
    # KV cache storage precision (defaults to the query precision): the kernel
    # reads K/V at cache precision and dequantizes before the BF16 MMA.
    s_kv = kv_quant_dtype.itemsize if kv_quant_dtype is not None else s

    Q_b_list = _resolve_attention_lengths(query_lens, query_lens_values, fallback_total=T)
    L_b_list = _resolve_attention_lengths(seq_lens, seq_lens_values, fallback_total=T)
    if is_decode_values is not None and len(is_decode_values) != len(Q_b_list):
        raise ValueError(f"Expected {len(Q_b_list)} attention phase values, got {len(is_decode_values)}")

    attn_mma = 0
    attn_gp = 0
    qo_bytes = 2 * s * T * N_q * D
    kv_bytes = 0
    # QSA block indices are shared across heads (head-reduced top-k in the
    # indexer), so the topk index tensor has no head axis.
    topk_bytes = 4 * T * K

    for request_idx, (Q_b, L_b) in enumerate(zip(Q_b_list, L_b_list)):
        context_len = max(L_b - Q_b, 0)
        attended_pairs = 0
        for query_idx in range(Q_b):
            # Official semantics (Qwen4ExpTextQSAIndexer): only *complete*
            # micro-blocks compete for the budget; the frontier partial
            # block's tokens are always attended free of charge.
            visible_tokens = context_len + query_idx + 1
            complete_blocks = visible_tokens // B_s if B_s > 0 else 0
            frontier_tokens = visible_tokens - complete_blocks * B_s
            selected_blocks = min(complete_blocks, K)
            attended_tokens = selected_blocks * B_s + frontier_tokens
            attended_pairs += attended_tokens

        # MMA: QK^T + PV => 4 * N_q * sum_q(attended_tokens_q) * D
        attn_mma += 4 * N_q * attended_pairs * D

        # GP: softmax ~6 ops per attended score.
        attn_gp += 6 * N_q * attended_pairs

        # KV read: prefill uses a geometric mean between selected K/V capacity
        # and semantic attended pairs; decode is capped by selected K/V capacity.
        if _qsa_is_prefill_request(Q_b, request_idx, is_decode_values):
            effective_attended_pairs = _estimate_qsa_prefill_kv_read_pairs(
                context_len,
                Q_b,
                K,
                B_s,
                attended_pairs,
            )
        else:
            # Decode: selected complete-block capacity plus the always-visible
            # frontier tokens.
            effective_attended_pairs = min(K, L_b // B_s if B_s > 0 else 0) * B_s + L_b % B_s
        kv_read_bytes = 2 * s_kv * effective_attended_pairs * N_kv * D
        kv_bytes += kv_read_bytes
        if kv_quant_dtype is not None and s_kv < s:
            # In-kernel dequant of K and V: one mul + one add per cached
            # element for every attended pair (2 tensors, N_kv heads).
            attn_gp += 2 * effective_attended_pairs * N_kv * D

    mma_total = attn_mma
    gp_total = attn_gp
    bytes_total = qo_bytes + kv_bytes + topk_bytes

    return {
        "mma_total": mma_total,
        "gp_total": gp_total,
        "bytes_total": bytes_total,
    }


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.qsa_indexer.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    idx_q = op_invoke_info.args[0]
    seq_lens = op_invoke_info.args[2]
    query_lens = op_invoke_info.args[3]
    topk_blocks = op_invoke_info.kwargs["topk_blocks"]
    compress_ratio = op_invoke_info.kwargs["compress_ratio"]

    breakdown = _estimate_qsa_indexer_breakdown(
        idx_q,
        seq_lens,
        query_lens,
        topk_blocks,
        compress_ratio,
        op_invoke_info.kwargs.get("seq_lens_values"),
        op_invoke_info.kwargs.get("query_lens_values"),
        op_invoke_info.kwargs.get("is_decode_values"),
        k_cache=op_invoke_info.args[1],
    )

    # Exclude idx_q (args[0]) and idx_k_cache (args[1]): both reads are
    # counted inside breakdown["bytes_total"] (pooled block score formula).
    # The cache write belongs to the surrounding siso_reshape_and_cache op.
    properties = op_invoke_info.get_memory_access_properties(
        exclude_input_ids={0, 1},
        exclude_output_ids={0},
    )
    _accumulate_compute_ops(
        properties,
        idx_q.dtype,
        mma_ops=breakdown["mma_total"],
        gp_ops=breakdown["gp_total"],
    )
    properties.memory_readwrite_bytes += breakdown["bytes_total"]
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.qsa_sparse_attention.default)
def _(
    op_invoke_info: OpInvokeInfo,
) -> OpInvokeInfo.PerformanceProperties:
    query = op_invoke_info.args[0]
    seq_lens = op_invoke_info.args[4]
    query_lens = op_invoke_info.args[5]
    num_q_heads = op_invoke_info.kwargs["num_q_heads"]
    num_kv_heads = op_invoke_info.kwargs["num_kv_heads"]
    head_dim = op_invoke_info.kwargs["head_dim"]
    topk_blocks = op_invoke_info.kwargs["topk_blocks"]
    compress_ratio = op_invoke_info.kwargs["compress_ratio"]

    breakdown = _estimate_qsa_sparse_attention_breakdown(
        query,
        seq_lens,
        query_lens,
        num_q_heads,
        num_kv_heads,
        head_dim,
        topk_blocks,
        compress_ratio,
        op_invoke_info.kwargs.get("seq_lens_values"),
        op_invoke_info.kwargs.get("query_lens_values"),
        op_invoke_info.kwargs.get("is_decode_values"),
        kv_quant_dtype=op_invoke_info.kwargs.get("kv_quant_dtype"),
    )

    properties = op_invoke_info.get_memory_access_properties(
        exclude_input_ids={0, 1, 2, 3},
        exclude_output_ids={0},
    )
    _accumulate_compute_ops(
        properties,
        query.dtype,
        mma_ops=breakdown["mma_total"],
        gp_ops=breakdown["gp_total"],
    )
    properties.memory_readwrite_bytes += breakdown["bytes_total"]
    return properties


from . import hyper_connection  # noqa: E402,F401
from .builtin_model import glm5_next  # noqa: E402,F401

_load_custom_op()


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.dsa_indexer.default)
def _dsa_indexer_properties(op_invoke_info):
    query, weights, cache, tables, lengths, topk = op_invoke_info.args[:6]
    query_lens = op_invoke_info.args[6] if len(op_invoke_info.args) > 6 else op_invoke_info.kwargs.get("query_lens")
    tokens, heads, dim = query.shape
    # Only scoring terms are consumed; projection/append terms belong to the
    # explicit preparation ops. The proxy tensors contain no model weights.
    hidden = query.new_empty((1, tokens, 1))
    if isinstance(query_lens, torch.Tensor) and not _tensor_value_unavailable(query_lens):
        values = [int(v) for v in query_lens.tolist()]
        total = sum(values)
        if total > tokens:
            # Local query rows form a contiguous rank slice. For analytic
            # rank-zero execution, retain the prefix request intersections.
            remaining = tokens
            local = []
            for value in values:
                count = min(value, remaining)
                local.append(count)
                remaining -= count
            query_lens = torch.tensor(local, dtype=torch.int64)
    requests = _dsa_indexer_request_accounting(
        hidden,
        cache,
        lengths,
        query_lens,
        op_invoke_info.kwargs.get("is_decode_values"),
        tables,
    )
    score_elements = sum(q_len * seq_len for q_len, seq_len, _ in requests)
    if (pairs := op_invoke_info.kwargs.get("context_pairs")) is not None:
        score_elements = sum(pairs)
    key_scale = get_named_args(op_invoke_info).get("key_scale")
    cache_traffic = _estimate_dsa_indexer_paged_cache_read_breakdown(
        hidden,
        cache,
        dim,
        lengths,
        query_lens,
        op_invoke_info.kwargs.get("is_decode_values"),
        tables,
        fp8_mode=is_fp8_dtype(cache.dtype),
        key_scale=key_scale,
    )
    properties = op_invoke_info.get_memory_access_properties(exclude_input_ids={2, "key_scale"})
    # Per-head score scaling, ReLU, head-weight multiply and head reduction;
    # plus head-weight scaling and token selection. These remain in the core.
    score_mma = 2 * score_elements * heads * dim
    _accumulate_compute_ops(properties, cache.dtype if is_fp8_dtype(cache.dtype) else query.dtype, mma_ops=score_mma)
    _accumulate_compute_ops(
        properties,
        weights.dtype if key_scale is not None else query.dtype,
        gp_ops=4 * score_elements * heads + tokens * heads + score_elements,
    )
    properties.memory_read_bytes += cache_traffic["historical_effective_read_bytes"]
    return properties


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.rotary_cache_lookup.default)
def _dsa_rotary_lookup_properties(info):
    a = get_named_args(info)
    p = info.get_memory_access_properties(exclude_input_ids={"cache"})
    # Lookup traffic scales with requested positions, not the resident cache.
    p.memory_read_bytes += 2 * a["positions"].numel() * a["dim"] * torch.empty((), dtype=a["out_dtype"]).element_size()
    return p


def causal_local_lengths(lengths, queries, owners, rank):
    """Interleave=1, causal visibility BEFORE local Top-K, including spec tokens."""
    if len(lengths) != len(queries) or owners < 1 or not 0 <= rank < owners:
        raise ValueError("invalid K3.1 owner or request lengths")
    return [
        max(0, (s - n + i + owners - 1 - rank) // owners) for s, n in zip(lengths, queries) for i in range(1, n + 1)
    ]


def _dsa_gp(properties, tensor, count):
    accumulate_compute_ops(properties, tensor.dtype, gp_ops=count)


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.mla_prolog_v3.default)
def _dsa_prolog_properties(info):
    a = get_named_args(info)
    x = a["x"]
    t, hidden = x.shape
    p = info.get_memory_access_properties(exclude_input_ids={"cache"})
    projections = mla_projection_mma_ops(
        t, hidden, a["qrank"], a["heads"], a["nope"] + a["extra"], a["latent"] + a["extra"]
    )
    accumulate_compute_ops(p, a["wqa"].dtype, mma_ops=projections)
    # Q absorption is dense BF16 even when the three Linear projections are W8A8.
    accumulate_compute_ops(p, a["wuk"].dtype, mma_ops=2 * t * a["heads"] * a["nope"] * a["latent"])
    _dsa_gp(
        p,
        a["qa_gamma"],
        t * (9 * a["qrank"] + 9 * a["latent"] + 3 * a["heads"] * (a["nope"] + a["extra"])),
    )
    # slot ownership affects writes, not the preceding replicated projections.
    written = a["local_tokens"]
    width = a["latent"] + 2 * a["extra"] + 4 * math.ceil(a["latent"] / 128)
    p.memory_write_bytes += written * width
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.context_parallel_owner_slots.default)
def _dsa_slot_properties(info):
    p = info.get_memory_access_properties()
    accumulate_compute_ops(p, torch.float32, gp_ops=4 * info.args[0].numel())
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.index_cache_write.default)
def _dsa_index_write_properties(info):
    a = get_named_args(info)
    p = info.get_memory_access_properties(exclude_input_ids={"cache", "scales"})
    count = a["local_tokens"]
    p.memory_write_bytes += count * (a["k"].shape[-1] + 4)
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.quant_lightning_indexer_local.default)
def _dsa_qli_properties(info):
    a = get_named_args(info)
    q = a["q"]
    local = a.get("visible_lengths")
    if local is None:
        local = causal_local_lengths(a["lengths"], a["queries"], a["owners"], a["rank"])
    if len(local) != q.shape[0]:
        raise ValueError("K3.1 QLI token count disagrees with request metadata")
    p = info.get_memory_access_properties(exclude_input_ids={"cache", "scales"})
    pairs = sum(local)
    accumulate_compute_ops(p, q.dtype, mma_ops=2 * pairs * q.shape[1] * q.shape[2])
    # Score scaling, ReLU, head mixing, reduction and top-k comparator work.
    accumulate_compute_ops(
        p, torch.float32, gp_ops=4 * pairs * q.shape[1] + pairs * max(1, math.ceil(math.log2(a["topk"])))
    )
    # Decode reads the causal local K/scale rows once per query at efficiency 1.
    # Prefill retains the explicit eight-query reuse assumption.
    offset = 0
    for n, decode in zip(a["queries"], a["phases"]):
        visible = local[offset : offset + n]
        offset += n
        if decode:
            effective = sum(visible)
        else:
            effective = sum(max(visible[i : i + 8], default=0) for i in range(0, len(visible), 8))
        p.memory_read_bytes += math.ceil(effective * (q.shape[-1] + 4))
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.indexer_candidate_pack.default)
def _dsa_candidate_pack_properties(info):
    p = info.get_memory_access_properties()
    ids = info.args[0]
    accumulate_compute_ops(p, torch.float32, gp_ops=ids.numel() * (4 + math.ceil(math.log2(ids.shape[-1]))))
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.indexer_candidate_merge.default)
def _dsa_candidate_merge_properties(info):
    p = info.get_memory_access_properties()
    # Sorted candidate lists: comparison/owner compaction over all incoming IDs.
    a = get_named_args(info)
    accumulate_compute_ops(
        p, torch.float32, gp_ops=a["packed"].numel() // 2 * (4 + max(1, math.ceil(math.log2(a["owners"]))))
    )
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.latent_sparse_attention.default)
def _dsa_sparse_properties(info):
    a = get_named_args(info)
    q = a["q"]
    local = a.get("visible_lengths")
    if local is None:
        local = causal_local_lengths(a["lengths"], a["queries"], a["owners"], a["rank"])
    # Worst-rank selected candidates, not an unsupported K/owners uniformity.
    pairs = sum(min(a["topk"], n) for n in local)
    p = info.get_memory_access_properties(exclude_input_ids={"cache"})
    width = a["latent"] + a["extra"]
    compute_dtype = {0: q.dtype, 1: torch.float8_e4m3fn, 2: torch.int8}.get(a["quantization"])
    if compute_dtype is None:
        raise ValueError(f"unsupported K3.1 sparse attention quantization: {a['quantization']}")
    accumulate_compute_ops(p, compute_dtype, mma_ops=2 * pairs * q.shape[1] * (width + a["latent"]))
    accumulate_compute_ops(p, torch.float32, gp_ops=6 * pairs * q.shape[1])
    # KV loads are shared across heads; math follows the actual Q head count.
    packed_width = a["latent"] + 2 * a["extra"] + 4 * math.ceil(a["latent"] / 128)
    p.memory_read_bytes += pairs * packed_width
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.attention_cp_pack.default)
def _dsa_dcp_pack_properties(info):
    p = info.get_memory_access_properties()
    out = info.args[0]
    accumulate_compute_ops(p, torch.float32, gp_ops=out.shape[0] * out.shape[1] * 18)
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.pack_dcp_output_lse.default)
def _dense_dcp_pack_properties(info):
    p = info.get_memory_access_properties()
    out = info.args[0]
    # FP32 LSE encoding into four 16-bit lanes, matching the native pack.
    if out.dtype != torch.float32:
        accumulate_compute_ops(p, torch.float32, gp_ops=out.shape[0] * out.shape[1] * 18)
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.dcp_lse_combine.default)
def _dense_dcp_combine_properties(info):
    from ..ops.attention import dcp_lse_width

    p = info.get_memory_access_properties()
    x = info.args[0]
    owners, heads, tokens, width = x.shape
    lanes = dcp_lse_width(x.dtype)
    dim = width - lanes
    rows = heads * tokens
    # Native combine scans LSE twice: max, then exp/weighted reduction.
    p.memory_read_bytes += owners * rows * lanes * x.element_size()
    # Per source: max + exp/sub + weight sum + vector FMA; final normalize.
    work = rows * (owners * (1 + 9 + 2 * dim) + dim)
    if lanes == 4:
        work += owners * rows * 2 * 18  # two FP32-LSE decode passes
    accumulate_compute_ops(p, torch.float32, gp_ops=work)
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.attention_cp_combine.default)
def _dsa_dcp_combine_properties(info):
    p = info.get_memory_access_properties()
    x = info.args[0]
    owners, heads, tokens, width = x.shape
    accumulate_compute_ops(p, torch.float32, gp_ops=owners * heads * tokens * (18 + 2 * (width - 4)))
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.attn_res_fused.default)
def _attn_res_fused_properties(info):
    a = get_named_args(info)
    prefix, blocks = a["prefix"], a["blocks"]
    mix = a.get("mix", True)
    p = info.get_memory_access_properties(exclude_input_ids={"blocks", "score_norm", "score_proj"})
    count = prefix.numel()
    gp = count if a["addend"] is not None else 0
    if mix and blocks.shape[1]:
        rows = prefix.shape[0] * (blocks.shape[1] + 1)
        elements = rows * prefix.shape[-1]
        gp += 9 * elements + 5 * rows  # norm, scores, softmax, weighted reduction
        p.memory_read_bytes += blocks.numel() * blocks.element_size()
        p.memory_read_bytes += a["score_norm"].numel() * a["score_norm"].element_size()
        p.memory_read_bytes += a["score_proj"].numel() * a["score_proj"].element_size()
    gp += _rmsnorm_ops(prefix.shape[0], prefix.shape[-1])
    accumulate_compute_ops(p, torch.float32, gp_ops=gp)
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.quant_lightning_indexer_metadata.default)
def _qli_metadata_properties(info):
    a = get_named_args(info)
    p = info.get_memory_access_properties()
    # Ideal request-bound scan and per-core descriptor emission, no KV scan.
    requests = a["seq_lens"].numel()
    accumulate_compute_ops(p, torch.float32, gp_ops=12 * requests + info.out.numel())
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.query_gather_prep_head_major.default)
def _query_gather_prep_properties(info):
    # Pure layout/copy kernel: both input fragments read once, output written
    # once. No materialized token-major concatenation or second copy.
    return info.get_memory_access_properties()
