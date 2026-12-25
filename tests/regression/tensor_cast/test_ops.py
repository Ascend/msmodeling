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

import types

import pytest
import torch
import torch.fx as fx
from tensor_cast.config import performance_model as perf_config
from tensor_cast.compilation.shape_prop import shape_propagation
from tensor_cast.device import TEST_DEVICE
from tensor_cast.model_config import (
    AttentionBackend,
    AttentionQuantConfig,
    AttentionRoutePlan,
    DEFAULT_BLOCK_SPARSE_ATTENTION_BLOCK_SIZE,
    QuantConfig,
)
from tensor_cast.performance_model.op_benchmark import (
    OpBenchmark,
    get_op_impl,
    register_op_impl,
)
from tensor_cast.performance_model.op_estimator_registry import (
    _op_estimator_table,
    get_op_estimator,
    register_op_estimator,
)
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.bound_analyzer import StatsKey
from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo
from tensor_cast.quantize_utils import AttentionQuantType


class _NonDefaultEpsRMSNormModule(torch.nn.Module):
    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))

    def _rms_norm(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        return self.weight * hidden_states.to(input_dtype)

    def forward(self, hidden_states, residual):
        rms = self._rms_norm(hidden_states)
        add_rms = self._rms_norm(hidden_states + residual)
        added = hidden_states + residual
        add_rms2 = self._rms_norm(added)
        return rms, add_rms, add_rms2, added


def test_register_and_get_op_estimator():
    op_key = object()
    original = _op_estimator_table.get(None, {}).get(op_key)

    @register_op_estimator(op_key, None, True)
    def _estimator(op_invoke_info, device_profile):
        return "ok"

    assert get_op_estimator(op_key, None) is _estimator

    if original is None:
        _op_estimator_table[None].pop(op_key, None)
    else:
        _op_estimator_table[None][op_key] = original


def test_get_op_estimator_falls_back_when_device_has_partial_registrations():
    device_name = "_TEST_CUSTOM_DEVICE_FALLBACK"
    op_a = object()
    op_b = object()
    op_unregistered = object()

    try:

        @register_op_estimator(op_a, device_name, True)
        def _est_dev_a(op_invoke_info, device_profile):
            return "dev_a"

        @register_op_estimator(op_b, None, True)
        def _est_generic_b(op_invoke_info, device_profile):
            return "generic_b"

        assert get_op_estimator(op_a, device_name) is _est_dev_a
        assert get_op_estimator(op_b, device_name) is _est_generic_b
        assert get_op_estimator(op_unregistered, device_name) is get_op_estimator(None, None)

        @register_op_estimator(None, device_name, True)
        def _est_dev_default(op_invoke_info, device_profile):
            return "dev_default"

        assert get_op_estimator(op_b, device_name) is _est_generic_b
        assert get_op_estimator(op_unregistered, device_name) is _est_dev_default
    finally:
        _op_estimator_table.pop(device_name, None)
        _op_estimator_table.get(None, {}).pop(op_b, None)


def test_rms_norm_non_default_eps_path_consistency():
    module = _NonDefaultEpsRMSNormModule(eps=1e-6)
    hidden_states = torch.randn(2, 4, dtype=torch.float32)
    residual = torch.randn(2, 4, dtype=torch.float32)
    _, add_rms, add_rms2, added = module(hidden_states, residual)
    torch.testing.assert_close(add_rms, add_rms2, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(added, hidden_states + residual, rtol=0.0, atol=0.0)


def _semantic_op_properties(op, *args):
    out = op(*args)
    return out, OpInvokeInfo(op, args, {}, out).get_perf_properties()


def test_siso_reshape_and_cache_allows_pre_sp_slot_mapping_shape():
    key = torch.empty((512, 640), device="meta", dtype=torch.bfloat16)
    cache = torch.empty((32, 128, 640), device="meta", dtype=torch.bfloat16)
    global_slots = torch.empty((4096,), device="meta", dtype=torch.int64)

    torch.ops.tensor_cast.siso_reshape_and_cache.default(key, cache, global_slots)


@pytest.mark.parametrize(
    ("key_shape", "cache_shape"),
    [
        ((2, 3, 4), (8, 4)),
        ((2, 4), (8,)),
        ((2, 4), (8, 5)),
    ],
)
def test_siso_reshape_and_cache_rejects_invalid_value_or_cache_shape(key_shape, cache_shape):
    key = torch.empty(key_shape, device="meta", dtype=torch.bfloat16)
    cache = torch.empty(cache_shape, device="meta", dtype=torch.bfloat16)
    slots = torch.empty((2,), device="meta", dtype=torch.int64)

    with pytest.raises(ValueError, match="supported value shape and matching cache width"):
        torch.ops.tensor_cast.siso_reshape_and_cache.default(key, cache, slots)


def test_dynamic_quantize_mxfp4_uses_per_row_block_scales_and_costs():
    x = torch.empty((2, 3, 65), device="meta", dtype=torch.bfloat16)
    out = torch.ops.tensor_cast.dynamic_quantize_mxfp4.default(x, 32)
    payload, scale = out

    assert payload.shape == x.shape
    assert payload.dtype == torch.int4
    assert scale.shape == (2, 3, 3)
    assert scale.dtype == torch.float8_e8m0fnu

    properties = OpInvokeInfo(
        torch.ops.tensor_cast.dynamic_quantize_mxfp4.default,
        (x, 32),
        {},
        out,
    ).get_perf_properties()
    assert properties.compute_ops[torch.bfloat16].gp_ops == 2 * x.numel() + scale.numel()


@pytest.mark.parametrize("width,scale_width", [(32, 1), (65, 3)])
@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16])
def test_mxfp8_residual_norm_quant_preserves_shape_and_block_scales(width, scale_width, input_dtype):
    x = torch.empty((2, 3, width), device="meta", dtype=input_dtype)
    residual = torch.empty_like(x)
    weight = torch.empty((width,), device="meta", dtype=input_dtype)

    payload, scale = torch.ops.tensor_cast.add_rms_norm_dynamic_quant_mxfp8.default(x, residual, weight, 1e-6, 32)

    assert payload.shape == (2, 3, width)
    assert payload.dtype == torch.float8_e4m3fn
    assert payload.device.type == "meta"
    assert scale.shape == (2, 3, scale_width)
    assert scale.dtype == torch.float8_e8m0fnu
    assert scale.device.type == "meta"


def test_mxfp8_residual_norm_quant_rejects_nonstandard_group_size():
    x = torch.empty((2, 64), device="meta", dtype=torch.bfloat16)
    weight = torch.empty((64,), device="meta", dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="MXFP8 requires group_size=32"):
        torch.ops.tensor_cast.add_rms_norm_dynamic_quant_mxfp8.default(x, torch.empty_like(x), weight, 1e-6, 64)


def test_dynamic_quantize_symmetric_per_sample_models_scale_and_reduction_costs():
    x = torch.empty((4, 32), device="meta", dtype=torch.bfloat16)
    op = torch.ops.tensor_cast.dynamic_quantize_symmetric.default
    kwargs = {"scale_dtype": torch.float32, "out_dtype": torch.int8}
    out = op(x, [-1], **kwargs)
    payload, scale = out

    assert payload.shape == x.shape
    assert scale.shape == (4, 1)

    properties = OpInvokeInfo(
        op,
        (x, [-1]),
        kwargs,
        out,
    ).get_perf_properties()
    expected_gp_ops = x.numel() * 6 + x.numel() + (x.numel() - scale.numel()) + scale.numel()
    assert properties.compute_ops[torch.float32].gp_ops == expected_gp_ops
    assert properties.memory_write_bytes == payload.numel() * payload.element_size() + scale.numel() * 4

    invoke = OpInvokeInfo(op, (x, [-1]), kwargs, out)
    result = get_op_estimator(op, TEST_DEVICE.name)(invoke, TEST_DEVICE)
    memory_time_s = result.statistics[StatsKey.MEMORY_ACCESS]
    compute_time_s = result.statistics[StatsKey.COMPUTE]
    assert result.statistics["dynamic_quant_dependency_serialized"] is True
    assert result.execution_time_s == pytest.approx(
        memory_time_s + compute_time_s + TEST_DEVICE.static_cost.gp_op_cost_s
    )
    assert result.execution_time_s > max(memory_time_s, compute_time_s) + TEST_DEVICE.static_cost.gp_op_cost_s


def test_dynamic_quantize_symmetric_per_tensor_keeps_default_roofline():
    x = torch.empty((4, 32), device="meta", dtype=torch.bfloat16)
    op = torch.ops.tensor_cast.dynamic_quantize_symmetric.default
    kwargs = {"scale_dtype": torch.float32, "out_dtype": torch.int8}
    out = op(x, [], **kwargs)
    invoke = OpInvokeInfo(op, (x, []), kwargs, out)

    result = get_op_estimator(op, TEST_DEVICE.name)(invoke, TEST_DEVICE)
    memory_time_s = result.statistics[StatsKey.MEMORY_ACCESS]
    compute_time_s = result.statistics[StatsKey.COMPUTE]

    assert "dynamic_quant_dependency_serialized" not in result.statistics
    assert result.execution_time_s == pytest.approx(
        max(memory_time_s, compute_time_s) + TEST_DEVICE.static_cost.gp_op_cost_s
    )


def test_dynamic_quantize_symmetric_preserves_h2d_and_extra_static_costs(monkeypatch):
    x = torch.empty((4, 32), device="meta", dtype=torch.bfloat16)
    op = torch.ops.tensor_cast.dynamic_quantize_symmetric.default
    kwargs = {"scale_dtype": torch.float32, "out_dtype": torch.int8}
    out = op(x, [-1], **kwargs)
    invoke = OpInvokeInfo(op, (x, [-1]), kwargs, out)
    properties = invoke.get_perf_properties()
    properties.host_to_device_bytes = 4096
    properties.host_to_device_serial = True
    properties.extra_static_cost_count = 2
    monkeypatch.setattr(invoke, "get_perf_properties", lambda: properties)

    result = get_op_estimator(op, TEST_DEVICE.name)(invoke, TEST_DEVICE)
    memory_time_s = result.statistics[StatsKey.MEMORY_ACCESS]
    compute_time_s = result.statistics[StatsKey.COMPUTE]
    h2d_time_s = result.statistics["host_to_device_time_s"]
    expected_static_time_s = TEST_DEVICE.static_cost.gp_op_cost_s * 3

    assert result.statistics["static_cost_time_s"] == pytest.approx(expected_static_time_s)
    assert result.execution_time_s == pytest.approx(
        h2d_time_s + memory_time_s + compute_time_s + expected_static_time_s
    )


def test_dynamic_quantize_symmetric_estimator_accepts_keyword_dims():
    x = torch.empty((4, 32), device="meta", dtype=torch.bfloat16)
    op = torch.ops.tensor_cast.dynamic_quantize_symmetric.default
    positional_out = op(x, [-1], scale_dtype=torch.float32, out_dtype=torch.int8)
    keyword_out = op(x, dims=[-1], scale_dtype=torch.float32, out_dtype=torch.int8)

    positional = OpInvokeInfo(
        op,
        (x, [-1]),
        {"scale_dtype": torch.float32, "out_dtype": torch.int8},
        positional_out,
    )
    keyword = OpInvokeInfo(
        op,
        (x,),
        {"dims": [-1], "scale_dtype": torch.float32, "out_dtype": torch.int8},
        keyword_out,
    )

    positional_result = get_op_estimator(op, TEST_DEVICE.name)(positional, TEST_DEVICE)
    keyword_result = get_op_estimator(op, TEST_DEVICE.name)(keyword, TEST_DEVICE)

    assert keyword_result.execution_time_s == pytest.approx(positional_result.execution_time_s)
    assert keyword_result.statistics["dynamic_quant_dependency_serialized"] is True


def test_w8a8_qmm_reads_per_sample_scale_payload():
    m, k, n = 4, 32, 16
    x = torch.empty((m, k), device="meta", dtype=torch.int8)
    w = torch.empty((k, n), device="meta", dtype=torch.int8)
    w_scale = torch.empty((), device="meta", dtype=torch.float32)
    op = torch.ops.tensor_cast.static_quant_linear.default

    def memory_read_bytes(x_scale):
        args = (x, w, w_scale, None, x_scale, None, None, torch.bfloat16)
        out = op(*args)
        return OpInvokeInfo(op, args, {}, out).get_perf_properties().memory_read_bytes

    scalar_scale = torch.empty((), device="meta", dtype=torch.float32)
    per_sample_scale = torch.empty((m, 1), device="meta", dtype=torch.float32)

    assert memory_read_bytes(per_sample_scale) - memory_read_bytes(scalar_scale) == (m - 1) * 4


def test_w4a4_mxfp_linear_uses_native_mma_without_int4_dequant():
    m, k, n, group_size = 4, 64, 8, 32
    k_groups = k // group_size
    x_mxfp4 = torch.empty((m, k), device="meta", dtype=torch.int4)
    w_mxfp4 = torch.empty((k, n), device="meta", dtype=torch.int4)
    x_scale = torch.empty((m, k_groups), device="meta", dtype=torch.float8_e8m0fnu)
    w_scale = torch.empty((n, k_groups), device="meta", dtype=torch.float8_e8m0fnu)
    mx_args = (x_mxfp4, w_mxfp4, x_scale, w_scale, None, None)
    mx_out = torch.ops.tensor_cast.w4a4_mxfp_linear.default(*mx_args)
    mx_info = OpInvokeInfo(torch.ops.tensor_cast.w4a4_mxfp_linear.default, mx_args, {}, mx_out)
    mx_properties = mx_info.get_perf_properties()

    # MXFP4 microscale tensors are read by the fused kernel.  They do not
    # create a separate FP32 dequant/scale GP path.
    assert torch.float32 not in mx_properties.compute_ops
    assert mx_properties.compute_ops[torch.int4].mma_ops == m * n * k * 2

    x_fp8 = torch.empty((m, k), device="meta", dtype=torch.float8_e5m2)
    w_fp8 = torch.empty((k, n), device="meta", dtype=torch.float8_e5m2)
    fp_args = (x_fp8, w_fp8, x_scale, w_scale, None, None)
    fp_out = torch.ops.tensor_cast.fp8_linear.default(*fp_args)
    fp_properties = OpInvokeInfo(torch.ops.tensor_cast.fp8_linear.default, fp_args, {}, fp_out).get_perf_properties()
    assert torch.float32 not in fp_properties.compute_ops


@pytest.mark.parametrize("out_dtype", [None, torch.int8])
def test_batch_matmul_quant_requires_explicit_floating_output(out_dtype):
    x = torch.empty((2, 1, 8), device="meta", dtype=torch.int8)
    w = torch.empty((2, 8, 16), device="meta", dtype=torch.int8)
    scale = torch.ones(1, device="meta")

    with pytest.raises(ValueError, match="floating-point out_dtype"):
        torch.ops.tensor_cast.batch_matmul_quant.default(x, w, scale, None, scale, None, None, out_dtype)


def test_batch_matmul_quant_preserves_explicit_floating_output():
    x = torch.empty((2, 1, 8), device="meta", dtype=torch.int8)
    w = torch.empty((2, 8, 16), device="meta", dtype=torch.int8)
    scale = torch.ones(1, device="meta")

    out = torch.ops.tensor_cast.batch_matmul_quant.default(x, w, scale, None, scale, None, None, torch.bfloat16)

    assert out.shape == (2, 1, 16)
    assert out.dtype == torch.bfloat16


def test_grouped_mxfp4_uses_the_same_native_mma_model_as_dense_linear():
    m, k, n, k_groups = 3, 64, 6, 2
    x = [torch.empty((m, k), device="meta", dtype=torch.int4)]
    w = [torch.empty((k, n), device="meta", dtype=torch.int4)]
    x_scale = [torch.empty((m, k_groups), device="meta", dtype=torch.float8_e8m0fnu)]
    w_scale = [torch.empty((n, k_groups), device="meta", dtype=torch.float8_e8m0fnu)]
    bias = [None]
    args = (x, w, w_scale, x_scale, bias, None)
    out = torch.ops.tensor_cast.grouped_matmul_mxfp4.default(*args)
    properties = OpInvokeInfo(torch.ops.tensor_cast.grouped_matmul_mxfp4.default, args, {}, out).get_perf_properties()

    assert torch.float32 not in properties.compute_ops
    assert properties.compute_ops[torch.int4].mma_ops == m * n * k * 2


@pytest.mark.parametrize(
    ("op", "payload_dtype"),
    (
        (torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu.default, torch.int4),
        (torch.ops.tensor_cast.grouped_matmul_fp8_swiglu.default, torch.float8_e5m2),
    ),
)
def test_grouped_quant_swiglu_bills_epilogue_gp_at_output_dtype(op, payload_dtype):
    m, k, n, k_groups = 4, 64, 16, 2
    x = [torch.empty((m, k), device="meta", dtype=payload_dtype)]
    w = [torch.empty((k, n), device="meta", dtype=payload_dtype)]
    x_scale = [torch.empty((m, k_groups), device="meta", dtype=torch.float8_e8m0fnu)]
    w_scale = [torch.empty((n, k_groups), device="meta", dtype=torch.float8_e8m0fnu)]
    args = (x, w, w_scale, x_scale, [None], torch.bfloat16)
    out = op(*args)
    info = OpInvokeInfo(op, args, {}, out)
    properties = info.get_perf_properties()

    expected_swiglu_gp_ops = m * (n // 2) * 7
    assert properties.compute_ops[torch.bfloat16].gp_ops == expected_swiglu_gp_ops
    assert properties.compute_ops[payload_dtype].gp_ops == 0
    assert AnalyticPerformanceModel(TEST_DEVICE).process_op(info).statistics[StatsKey.GP_OPS] > 0


def test_grouped_mxfp4_swiglu_quant_returns_payload_scale_and_bills_post_quant():
    m, k, n, group_size = 4, 64, 16, 32
    x = [torch.empty((m, k), device="meta", dtype=torch.int4)]
    w = [torch.empty((k, n), device="meta", dtype=torch.int4)]
    x_scale = [torch.empty((m, k // group_size), device="meta", dtype=torch.float8_e8m0fnu)]
    w_scale = [torch.empty((n, k // group_size), device="meta", dtype=torch.float8_e8m0fnu)]
    args = (x, w, w_scale, x_scale, [None], torch.bfloat16, group_size)
    op = torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu_quant.default
    payload, scale = op(*args)

    assert payload.shape == (m, n // 2)
    assert payload.dtype == torch.int4
    assert scale.shape == (m, 1)
    assert scale.dtype == torch.float8_e8m0fnu

    properties = OpInvokeInfo(op, args, {}, (payload, scale)).get_perf_properties()
    expected_swiglu_ops = m * (n // 2) * 7
    expected_post_quant_ops = 2 * m * (n // 2) + scale.numel()
    assert properties.compute_ops[torch.int4].mma_ops == m * n * k * 2
    assert properties.compute_ops[torch.bfloat16].gp_ops == expected_swiglu_ops + expected_post_quant_ops


def test_dsa_indexer_fp8_bills_score_shaping_gp_at_activation_dtype():
    query = torch.empty((2, 2, 8), device="meta", dtype=torch.bfloat16)
    weights = torch.empty((2, 2), device="meta", dtype=torch.bfloat16)
    indexer_cache = torch.empty((1, 8, 8), device="meta", dtype=torch.float8_e4m3fn)
    args = (
        query,
        weights,
        indexer_cache,
        torch.empty((1, 1), device="meta", dtype=torch.long),
        torch.tensor([8]),
        4,
        torch.tensor([2]),
    )
    op = torch.ops.tensor_cast.dsa_indexer.default
    out = op(*args)
    info = OpInvokeInfo(op, args, {}, out)
    properties = info.get_perf_properties()

    # Two queries score eight cache rows on two heads. Scaling, ReLU,
    # head weighting and reduction each cost 32 GP ops; weight scaling
    # costs 4 and top-k selection costs 16. Preparation ops are external.
    assert properties.compute_ops[torch.bfloat16].gp_ops == 148
    assert properties.compute_ops[torch.float8_e4m3fn].gp_ops == 0
    assert properties.compute_ops[torch.float8_e4m3fn].mma_ops == 512
    assert AnalyticPerformanceModel(TEST_DEVICE).process_op(info).statistics[StatsKey.GP_OPS] > 0


@pytest.mark.parametrize(
    ("op", "extra_args"),
    (
        (torch.ops.tensor_cast.rms_norm.default, (None, 1e-6)),
        (torch.ops.tensor_cast.layer_norm.default, (None, None, 1e-6)),
        (
            torch.ops.tensor_cast.modulated_layer_norm.default,
            (
                None,
                None,
                torch.empty((2, 1, 0), device="meta", dtype=torch.bfloat16),
                torch.empty((2, 1, 0), device="meta", dtype=torch.bfloat16),
                1e-6,
            ),
        ),
    ),
)
def test_norm_properties_support_zero_width(op, extra_args):
    x = torch.empty((2, 3, 0), device="meta", dtype=torch.bfloat16)

    out, properties = _semantic_op_properties(op, x, *extra_args)

    assert out.shape == x.shape
    assert properties.compute_ops == {}
    assert properties.memory_read_bytes == 0
    assert properties.memory_write_bytes == 0


@pytest.mark.parametrize(
    ("op", "extra_args"),
    (
        (torch.ops.tensor_cast.rms_norm.default, (None, 1e-6)),
        (torch.ops.tensor_cast.layer_norm.default, (None, None, 1e-6)),
        (
            torch.ops.tensor_cast.modulated_layer_norm.default,
            (
                None,
                None,
                torch.empty((), device="meta", dtype=torch.bfloat16),
                torch.empty((), device="meta", dtype=torch.bfloat16),
                1e-6,
            ),
        ),
    ),
)
def test_norm_properties_reject_scalar_inputs(op, extra_args):
    x = torch.empty((), device="meta", dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="at least one dimension"):
        _semantic_op_properties(op, x, *extra_args)


def test_semantic_fusion_ops_preserve_meta_contracts_and_roofline_properties():
    x = torch.empty((2, 3, 4), device="meta", dtype=torch.bfloat16)
    weight = torch.empty((4,), device="meta", dtype=torch.float32)
    bias = torch.empty((4,), device="meta", dtype=torch.float32)

    expected_layer_norm_cases = [
        (None, None, 144, 48),
        (weight, None, 168, 64),
        (None, bias, 168, 64),
        (weight, bias, 192, 80),
    ]
    for layer_weight, layer_bias, expected_gp_ops, expected_read_bytes in expected_layer_norm_cases:
        out, properties = _semantic_op_properties(
            torch.ops.tensor_cast.layer_norm.default,
            x,
            layer_weight,
            layer_bias,
            1e-6,
        )
        assert out.shape == x.shape
        assert out.dtype == x.dtype
        assert properties.compute_ops[torch.float32].gp_ops == expected_gp_ops
        assert properties.memory_read_bytes == expected_read_bytes
        assert properties.memory_write_bytes == 48
        assert properties.memory_readwrite_bytes == 0

    scale = torch.empty((2, 1, 4), device="meta", dtype=torch.bfloat16)
    shift = torch.empty((2, 1, 4), device="meta", dtype=torch.bfloat16)
    out, properties = _semantic_op_properties(
        torch.ops.tensor_cast.modulated_layer_norm.default,
        x,
        weight,
        bias,
        scale,
        shift,
        1e-6,
    )
    assert out.shape == x.shape
    assert properties.compute_ops[torch.float32].gp_ops == 192
    assert properties.compute_ops[torch.bfloat16].gp_ops == 72
    assert properties.memory_read_bytes == 112
    assert properties.memory_write_bytes == 48

    for approximate, expected_gp_ops in (("none", 384), ("tanh", 312)):
        out, properties = _semantic_op_properties(torch.ops.tensor_cast.gelu.default, x, approximate)
        assert out.shape == x.shape
        assert out.dtype == x.dtype
        assert properties.compute_ops[torch.float32].gp_ops == expected_gp_ops
        assert properties.memory_read_bytes == 48
        assert properties.memory_write_bytes == 48

    residual = torch.empty((1, 3, 1), device="meta", dtype=torch.float16)
    update = torch.empty((2, 1, 4), device="meta", dtype=torch.float32)
    gate = torch.empty((1, 3, 4), device="meta", dtype=torch.bfloat16)
    out, properties = _semantic_op_properties(torch.ops.tensor_cast.gated_residual_add.default, residual, update, gate)
    assert out.shape == (2, 3, 4)
    assert out.dtype == torch.float32
    assert properties.compute_ops[torch.float32].gp_ops == 48
    assert properties.memory_read_bytes == 62
    assert properties.memory_write_bytes == 96

    query = torch.empty((2, 3, 4), device="meta", dtype=torch.bfloat16)
    key = torch.empty((2, 3, 4), device="meta", dtype=torch.float32)
    cos = torch.empty((3, 4), device="meta", dtype=torch.float32)
    sin = torch.empty((3, 4), device="meta", dtype=torch.float32)
    (query_out, key_out), properties = _semantic_op_properties(
        torch.ops.tensor_cast.apply_rope.default,
        query,
        key,
        cos,
        sin,
        False,
    )
    assert query_out.dtype == torch.bfloat16
    assert key_out.dtype == torch.float32
    assert torch.bfloat16 not in properties.compute_ops
    assert properties.compute_ops[torch.float32].gp_ops == 144
    assert properties.memory_read_bytes == 240
    assert properties.memory_write_bytes == 144

    out, properties = _semantic_op_properties(
        torch.ops.tensor_cast.apply_rope_single.default,
        query,
        cos,
        sin,
        False,
        False,
    )
    assert out.shape == query.shape
    assert out.dtype == query.dtype
    assert torch.bfloat16 not in properties.compute_ops
    assert properties.compute_ops[torch.float32].gp_ops == 72
    assert properties.memory_read_bytes == 144
    assert properties.memory_write_bytes == 48

    out, properties = _semantic_op_properties(
        torch.ops.tensor_cast.apply_rope_single.default,
        query,
        cos.to(torch.bfloat16),
        sin.to(torch.bfloat16),
        False,
        False,
    )
    assert out.dtype == query.dtype
    assert torch.bfloat16 not in properties.compute_ops
    assert properties.compute_ops[torch.float32].gp_ops == 72
    assert properties.memory_read_bytes == 96
    assert properties.memory_write_bytes == 48

    # fused_rope is partial RoPE: only the leading ``rotary_dim`` channels of
    # each head rotate; the tail channels pass through with no ALU work.
    fused_key = torch.empty((2, 3, 4), device="meta", dtype=torch.bfloat16)
    cos_sin = torch.empty((2, 4), device="meta", dtype=torch.float32)
    (query_out, key_out), properties = _semantic_op_properties(
        torch.ops.tensor_cast.fused_rope.default,
        query,
        fused_key,
        cos_sin,
        2,
        True,
    )
    assert query_out.shape == query.shape
    assert query_out.dtype == query.dtype
    assert key_out.shape == fused_key.shape
    assert key_out.dtype == fused_key.dtype
    # BF16 q/k promoted with FP32 frequencies compute in FP32; rotary_dim=2 of
    # head_dim=4 rotates 12 elements each for q and k at 3 ops per element.
    assert torch.bfloat16 not in properties.compute_ops
    assert properties.compute_ops[torch.float32].gp_ops == 72
    # Reads: q 48 + k 48 + cos_sin 32; writes: cloned q 48 + cloned k 48.
    assert properties.memory_read_bytes == 128
    assert properties.memory_write_bytes == 96

    # rotary_dim <= 0 rotates the full head.
    _, properties = _semantic_op_properties(
        torch.ops.tensor_cast.fused_rope.default,
        query,
        fused_key,
        cos_sin,
        0,
        True,
    )
    assert properties.compute_ops[torch.float32].gp_ops == 144


def test_block_sparse_attention_route_plan_and_semantic_ops():
    route_plan = AttentionRoutePlan(backend="block_sparse_attention")
    assert route_plan.backend is AttentionBackend.block_sparse_attention
    assert route_plan.block_size == DEFAULT_BLOCK_SPARSE_ATTENTION_BLOCK_SIZE
    with pytest.raises(ValueError, match="block size"):
        AttentionRoutePlan(block_size=0)
    with pytest.raises(ValueError, match="sparsity"):
        AttentionRoutePlan(sparsity=1.0)
    with pytest.raises(ValueError, match="dense attention.*sparsity"):
        AttentionRoutePlan(sparsity=0.5)
    with pytest.raises(ValueError, match="dense attention.*block size"):
        AttentionRoutePlan(block_size=64)

    query = torch.empty((1, 5, 2, 4), device="meta", dtype=torch.float16)
    attention_mask = torch.empty((1, 1, 5, 5), device="meta", dtype=torch.bool)
    route_metadata, route_properties = _semantic_op_properties(
        torch.ops.tensor_cast.attention_route_generate.default,
        query,
        query,
        4,
        0.5,
    )
    assert route_metadata.shape == (1, 2, 2, 2)
    assert route_metadata.dtype == torch.int32
    assert route_properties.compute_ops[torch.float16].gp_ops == 72
    assert route_properties.memory_write_bytes == 32

    dense_out, dense_properties = _semantic_op_properties(
        torch.ops.tensor_cast.block_sparse_attention.default,
        query,
        query,
        query,
        None,
        route_metadata,
        4,
        0.0,
    )
    sparse_out, sparse_properties = _semantic_op_properties(
        torch.ops.tensor_cast.block_sparse_attention.default,
        query,
        query,
        query,
        None,
        route_metadata,
        4,
        0.5,
    )
    masked_out, masked_properties = _semantic_op_properties(
        torch.ops.tensor_cast.block_sparse_attention.default,
        query,
        query,
        query,
        attention_mask,
        route_metadata,
        4,
        0.5,
    )
    assert dense_out.shape == sparse_out.shape == masked_out.shape == query.shape
    assert dense_out.dtype == sparse_out.dtype == masked_out.dtype == query.dtype
    assert (
        sparse_properties.compute_ops[torch.float16].mma_ops * 2 == dense_properties.compute_ops[torch.float16].mma_ops
    )
    assert sparse_properties.compute_ops[torch.float16].gp_ops * 2 == dense_properties.compute_ops[torch.float16].gp_ops
    assert sparse_properties.memory_read_bytes == 272
    assert sparse_properties.memory_write_bytes == 80
    assert masked_properties.memory_read_bytes == 297
    assert masked_properties.memory_write_bytes == 80


@pytest.mark.parametrize(
    ("block_size", "query_len", "key_len", "sparsity", "expected_mma", "expected_gp"),
    (
        (4, 9, 17, 0.5, 4608, 1152),
        (8, 9, 17, 0.5, 8192, 2048),
    ),
)
def test_block_sparse_attention_charges_padded_block_interactions(
    block_size, query_len, key_len, sparsity, expected_mma, expected_gp
):
    query = torch.empty((1, query_len, 2, 4), device="meta", dtype=torch.float16)
    route_metadata = torch.empty(
        (1, 2, (query_len + block_size - 1) // block_size, (key_len + block_size - 1) // block_size),
        device="meta",
        dtype=torch.int32,
    )

    _, properties = _semantic_op_properties(
        torch.ops.tensor_cast.block_sparse_attention.default,
        query,
        torch.empty((1, key_len, 2, 4), device="meta", dtype=torch.float16),
        torch.empty((1, key_len, 2, 4), device="meta", dtype=torch.float16),
        None,
        route_metadata,
        block_size,
        sparsity,
    )

    assert properties.compute_ops[torch.float16].mma_ops == expected_mma
    assert properties.compute_ops[torch.float16].gp_ops == expected_gp


def test_block_sparse_attention_rounds_retained_blocks_at_decimal_boundary():
    block_size = 4
    query = torch.empty((1, 5, 1, 2), device="meta", dtype=torch.float16)
    route_metadata = torch.empty((1, 1, 2, 50), device="meta", dtype=torch.int32)

    _, properties = _semantic_op_properties(
        torch.ops.tensor_cast.block_sparse_attention.default,
        query,
        torch.empty((1, 200, 1, 2), device="meta", dtype=torch.float16),
        torch.empty((1, 200, 1, 2), device="meta", dtype=torch.float16),
        None,
        route_metadata,
        block_size,
        0.58,
    )

    # ceil(50 * (1 - 0.58)) is mathematically 21, despite binary float artifacts.
    assert properties.compute_ops[torch.float16].mma_ops == 5376
    assert properties.compute_ops[torch.float16].gp_ops == 2688


def test_block_sparse_attention_memory_is_independent_of_sparsity():
    query = torch.empty((1, 5, 2, 4), device="meta", dtype=torch.float16)
    key = torch.empty((1, 9, 2, 4), device="meta", dtype=torch.float16)
    route_metadata = torch.empty((1, 2, 2, 3), device="meta", dtype=torch.int32)
    op = torch.ops.tensor_cast.block_sparse_attention.default

    properties = [
        _semantic_op_properties(op, query, key, key, None, route_metadata, 4, sparsity)[1]
        for sparsity in (0.0, 0.5, 0.9)
    ]

    assert [(p.memory_read_bytes, p.memory_write_bytes) for p in properties] == [(416, 80)] * 3


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
def test_block_sparse_attention_softmax_uses_query_dtype(dtype):
    query = torch.empty((1, 5, 2, 4), device="meta", dtype=dtype)
    route_metadata = torch.empty((1, 2, 2, 2), device="meta", dtype=torch.int32)

    _, properties = _semantic_op_properties(
        torch.ops.tensor_cast.block_sparse_attention.default,
        query,
        query,
        query,
        None,
        route_metadata,
        4,
        0.5,
    )

    assert properties.compute_ops[dtype].gp_ops > 0
    assert torch.half not in properties.compute_ops


def test_quant_attention_config_can_target_single_layer():
    quant_config = QuantConfig()
    attn_config = AttentionQuantConfig(
        quant_type=AttentionQuantType.INT8,
        query_scale=torch.tensor(1.0),
        kv_scale=torch.tensor(1.0),
        attention_prob_scale=torch.tensor(1.0),
    )
    quant_config.attention_configs[0] = attn_config
    assert 0 in quant_config.attention_configs
    assert quant_config.attention_configs[0].quant_type == AttentionQuantType.INT8


def test_multistream_count_nodes_helper_behavior():
    graph = fx.Graph()
    x = graph.placeholder("x")
    y = graph.call_function(torch.ops.aten.neg.default, args=(x,))
    graph.output(y)
    gm = fx.GraphModule({}, graph)
    count = sum(1 for node in gm.graph.nodes if node.target == torch.ops.aten.neg.default)
    assert count == 1


def test_grouped_matmul_meta_ops_preserve_shapes_and_dtype():
    x = [torch.empty((2, 3), device="meta"), torch.empty((1, 3), device="meta")]
    w = [torch.empty((3, 4), device="meta"), torch.empty((3, 4), device="meta")]
    bias = [None, torch.empty((4,), device="meta")]
    scales = [torch.empty((1,), device="meta"), torch.empty((1,), device="meta")]

    assert torch.ops.tensor_cast.grouped_matmul.default(x, w, bias).shape == (3, 4)
    quant_out = torch.ops.tensor_cast.grouped_matmul_quant.default(
        x,
        w,
        scales,
        [None, None],
        scales,
        [None, None],
        bias,
        None,
    )
    assert quant_out.shape == (3, 4)
    int4_out = torch.ops.tensor_cast.grouped_matmul_quant_int4.default(
        x,
        w,
        scales,
        [None, None],
        scales,
        [None, None],
        bias,
        torch.float16,
    )
    assert int4_out.dtype == torch.float16
    assert torch.ops.tensor_cast.grouped_matmul_fp8.default(x, w, scales, scales, bias, torch.bfloat16).dtype == (
        torch.bfloat16
    )
    assert torch.ops.tensor_cast.grouped_matmul_mxfp4.default(x, w, scales, scales, bias, None).dtype == torch.float32
    assert torch.ops.tensor_cast.grouped_matmul_swiglu.default([], [], []).shape == (
        0,
        0,
    )
    assert torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default([], [], [], [], [], [], [], None).dtype == (
        torch.float32
    )
    quant_swiglu_out = torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default(
        [torch.empty((2, 4), dtype=torch.int8, device="meta")],
        [torch.empty((4, 6), dtype=torch.int8, device="meta")],
        [torch.empty((), device="meta")],
        [None],
        [torch.empty((), device="meta")],
        [None],
        [None],
        torch.int8,
    )
    assert quant_swiglu_out.shape == (2, 3)
    assert torch.ops.tensor_cast.grouped_matmul_fp8_swiglu.default([], [], [], [], [], None).shape == (0, 0)


def test_grouped_quant_swiglu_overloads_preserve_output_contracts():
    x = [torch.empty((2, 4), dtype=torch.int8, device="meta"), torch.empty((1, 4), dtype=torch.int8, device="meta")]
    w = [torch.empty((4, 12), dtype=torch.int8, device="meta") for _ in x]
    w_scale = [torch.empty((12,), device="meta") for _ in x]
    x_scale = [torch.empty((value.shape[0],), device="meta") for value in x]
    missing = [None] * len(x)
    args = (x, w, w_scale, missing, x_scale, missing, missing, torch.bfloat16)
    op = torch.ops.tensor_cast.grouped_matmul_quant_swiglu

    floating = op.default(*args)
    assert isinstance(floating, torch.Tensor)
    assert floating.shape == (3, 6)
    assert floating.dtype == torch.bfloat16

    payload, scale = op.quantized(*args, swiglu_limit=7.0)
    assert payload.shape == floating.shape
    assert payload.dtype == torch.int8
    assert scale.shape == (3,)
    assert scale.dtype == torch.float32


@pytest.mark.parametrize("limit", [0.0, 7.0])
@pytest.mark.parametrize("keyword_limit", [False, True])
def test_grouped_quant_swiglu_properties_include_native_quantization(limit, keyword_limit):
    x = [torch.empty((2, 4), dtype=torch.int8, device="meta"), torch.empty((1, 4), dtype=torch.int8, device="meta")]
    w = [torch.empty((4, 12), dtype=torch.int8, device="meta") for _ in x]
    w_scale = [torch.empty((12,), device="meta") for _ in x]
    x_scale = [torch.empty((value.shape[0],), device="meta") for value in x]
    missing = [None] * len(x)
    args = (x, w, w_scale, missing, x_scale, missing, missing, torch.bfloat16)
    op = torch.ops.tensor_cast.grouped_matmul_quant_swiglu
    base = OpInvokeInfo(op.default, args, {}, op.default(*args)).get_perf_properties()
    quant_args = args if keyword_limit else (*args, limit)
    kwargs = {"swiglu_limit": limit} if keyword_limit else {}
    output = op.quantized(*quant_args, **kwargs)

    props = OpInvokeInfo(op.quantized, quant_args, kwargs, output).get_perf_properties()

    # Both experts perform 3 * 4 * 12 multiply-adds on INT8 inputs.
    assert props.compute_ops[torch.int8].mma_ops == 2 * 3 * 4 * 12
    assert props.compute_ops[torch.int8].mma_ops == base.compute_ops[torch.int8].mma_ops
    # Each of the 18 SwiGLU outputs adds five quantization operations;
    # enabled gate/up clipping adds four comparisons per output.
    assert props.compute_ops[torch.bfloat16].gp_ops - base.compute_ops[torch.bfloat16].gp_ops == 18 * (
        9 if limit > 0 else 5
    )
    assert props.memory_read_bytes == base.memory_read_bytes
    # Only the INT8 payload and three FP32 row scales leave the fused kernel.
    assert props.memory_write_bytes == 18 + 3 * 4


def test_grouped_matmul_swiglu_clamped_still_fuses():
    """Clamped GMM+SwiGLU properties read swiglu_limit and bill clamp work.

    Scenario: one expert with M=2 and N=12 gate/up features (6 output features)
    runs grouped_matmul_swiglu without and with swiglu_limit=7.0. The clamped
    epilogue must add four clamp comparisons per output activation (11 vs 7 GP
    ops) instead of falling back to the unclamped seven-op formula after the
    fusion pass writes swiglu_limit.
    """
    x = [torch.empty((2, 4), dtype=torch.bfloat16, device="meta")]
    w = [torch.empty((4, 12), dtype=torch.bfloat16, device="meta")]
    bias = [None]
    op = torch.ops.tensor_cast.grouped_matmul_swiglu
    base_args = (x, w, bias)
    base_out = op.default(*base_args)
    base = OpInvokeInfo(op.default, base_args, {}, base_out).get_perf_properties()
    clamped_out = op.default(*base_args, swiglu_limit=7.0)
    clamped = OpInvokeInfo(op.default, base_args, {"swiglu_limit": 7.0}, clamped_out).get_perf_properties()

    # Fused clamped epilogue billing must match the standalone clamped_swiglu
    # op for the same [M=2, n_gate=6] output shape.
    gate = torch.empty((2, 6), dtype=torch.bfloat16, device="meta")
    up = torch.empty((2, 6), dtype=torch.bfloat16, device="meta")
    standalone_out = torch.ops.tensor_cast.clamped_swiglu.default(gate, up, 7.0)
    standalone = OpInvokeInfo(
        torch.ops.tensor_cast.clamped_swiglu.default, (gate, up, 7.0), {}, standalone_out
    ).get_perf_properties()

    # M * n_gate = 2 * 6 = 12 output activations, each gaining four clamps.
    assert clamped.compute_ops[torch.bfloat16].gp_ops - base.compute_ops[torch.bfloat16].gp_ops == 12 * 4
    assert clamped.compute_ops[torch.bfloat16].gp_ops == standalone.compute_ops[torch.bfloat16].gp_ops
    assert clamped.memory_read_bytes == base.memory_read_bytes
    assert clamped.memory_write_bytes == base.memory_write_bytes


def test_grouped_matmul_swiglu_meta_ops_halve_gate_up_features():
    x = [torch.empty((2, 4), device="meta"), torch.empty((1, 4), device="meta")]
    w = [torch.empty((4, 12), device="meta"), torch.empty((4, 12), device="meta")]
    packed_w = [
        torch.empty((2, 12), dtype=torch.uint8, device="meta"),
        torch.empty((2, 12), dtype=torch.uint8, device="meta"),
    ]
    mxfp4_w = [
        torch.empty((2, 12), dtype=torch.int4, device="meta"),
        torch.empty((2, 12), dtype=torch.int4, device="meta"),
    ]
    bias = [None, torch.empty((12,), device="meta")]
    scales = [torch.empty((1,), device="meta"), torch.empty((1,), device="meta")]

    assert torch.ops.tensor_cast.grouped_matmul_swiglu.default(x, w, bias).shape == (3, 6)
    assert torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default(
        x, w, scales, [None, None], scales, [None, None], bias, None
    ).shape == (3, 6)
    assert torch.ops.tensor_cast.grouped_matmul_quant_int4_swiglu.default(
        x, packed_w, scales, [None, None], scales, [None, None], bias, torch.float16
    ).shape == (3, 6)
    assert torch.ops.tensor_cast.grouped_matmul_fp8_swiglu.default(x, w, scales, scales, bias, None).shape == (3, 6)
    assert torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu.default(x, mxfp4_w, scales, scales, bias, None).shape == (
        3,
        6,
    )

    with pytest.raises(ValueError, match="must be even"):
        torch.ops.tensor_cast.grouped_matmul_swiglu.default(x, [torch.empty((4, 11), device="meta")], [None])


def test_grouped_mxfp4_swiglu_quant_accepts_mtp_unfused_marker():
    payload, scale = torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu_quant.default(
        [], [], [], [], [], None, 32, is_mtp_unfused=True
    )

    assert payload.shape == (0, 0)
    assert scale.shape == (0, 0)


def test_communication_meta_ops_compute_collective_shapes(monkeypatch):
    x = torch.empty((4, 3), device="meta")

    assert torch.ops.tensor_cast.all_to_all.default(x, [1, 3], [2, 2], 0, [0, 1]).shape == (4, 3)
    assert torch.ops.tensor_cast.all_reduce.default(x, 0, [0, 1]).shape == x.shape
    assert torch.ops.tensor_cast.reduce_scatter.default(x, 0, 0, [0, 1]).shape == (2, 3)
    assert torch.ops.tensor_cast.all_gather.default(x, 1, 0, [0, 1]).shape == (4, 6)
    matmul_out = torch.ops.tensor_cast.matmul_all_reduce.default(x, torch.empty((3, 5), device="meta"), None, 0, [0])
    assert matmul_out.shape == (4, 5)

    linear_out = torch.empty((4, 5), device="meta", dtype=torch.float16)
    monkeypatch.setattr(torch.ops.tensor_cast.static_quant_linear, "default", lambda *args: linear_out)
    monkeypatch.setattr(
        torch.ops.tensor_cast.static_quant_linear_int4,
        "default",
        lambda *args: linear_out,
    )
    monkeypatch.setattr(torch.ops.tensor_cast.fp8_linear, "default", lambda *args: linear_out)
    monkeypatch.setattr(torch.ops.tensor_cast.w4a4_mxfp_linear, "default", lambda *args: linear_out)

    quant_args = (
        x,
        torch.empty((3, 5), device="meta"),
        torch.empty((1,), device="meta"),
        None,
        None,
        None,
        None,
        None,
        0,
        [0],
    )
    assert torch.ops.tensor_cast.static_quant_linear_all_reduce.default(*quant_args).shape == (4, 5)
    assert torch.ops.tensor_cast.static_quant_linear_int4_all_reduce.default(*quant_args).dtype == torch.float16
    fp_args = (
        x,
        torch.empty((3, 5), device="meta"),
        torch.empty((1,), device="meta"),
        torch.empty((1,), device="meta"),
        None,
        None,
        0,
        [0],
    )
    assert torch.ops.tensor_cast.fp8_linear_all_reduce.default(*fp_args).shape == (4, 5)
    assert torch.ops.tensor_cast.w4a4_mxfp_linear_all_reduce.default(*fp_args).shape == (
        4,
        5,
    )


def test_shape_propagation_records_tensor_metadata():
    class Tiny(torch.nn.Module):
        def forward(self, x):
            return x + 1

    gm = fx.symbolic_trace(Tiny())
    result = shape_propagation(gm, [torch.empty((2, 3), device="meta")])

    output_node = next(node for node in result.graph.nodes if node.op == "output")
    produced_node = output_node.args[0]
    assert tuple(produced_node.meta["tensor_meta"].shape) == (2, 3)


def test_op_benchmark_registry_runtime_and_quantize(monkeypatch):
    quantize_impl = get_op_impl(torch.ops.tensor_cast.quantize.default, torch.device("cpu"))
    x = torch.tensor([1.1, 2.1])
    scale = torch.tensor([1.0, 1.0])
    assert torch.equal(
        quantize_impl(x, scale, torch.tensor([1.0, -1.0])),
        torch.tensor([2, 1], dtype=torch.int8),
    )

    op_name = "unit_test_op"
    register_op_impl(op_name, "cpu")(lambda tensor: tensor)
    with pytest.raises(ValueError, match="already registered"):
        register_op_impl(op_name, "cpu")(lambda tensor: tensor)

    benchmark = OpBenchmark(TEST_DEVICE)
    assert benchmark.runtime_device == torch.device("cpu")
    monkeypatch.setattr(perf_config.empirical, "warmup_runs", 0)
    monkeypatch.setattr(perf_config.empirical, "benchmark_runs", 1)
    result = benchmark.do_bench(lambda tensor: tensor + 1, (torch.empty((2, 2), device="meta"),), {})
    assert result.execution_time_s >= 0

    monkeypatch.setattr(perf_config.empirical, "runtime_device_override", torch.device("cpu"))
    try:
        assert OpBenchmark(TEST_DEVICE).infer_runtime_device() == torch.device("cpu")
    finally:
        monkeypatch.setattr(perf_config.empirical, "runtime_device_override", None)

    class FakeTensorCastOp:
        namespace = "tensor_cast"
        is_view = False

    fake_func = FakeTensorCastOp()
    info = OpInvokeInfo(fake_func, (), {}, None, cache_key="unit")
    with pytest.raises(ValueError, match="No implementation registered"):
        benchmark.benchmark(info)


def test_op_benchmark_handles_non_tensor_cast_ops(monkeypatch):
    benchmark = OpBenchmark(TEST_DEVICE)
    monkeypatch.setattr(benchmark, "do_bench", lambda op_impl, args, kwargs: op_impl(*args, **kwargs))
    info = types.SimpleNamespace(
        func=torch.ops.aten.neg.default,
        args=(torch.tensor([1.0]),),
        kwargs={},
    )

    assert torch.equal(benchmark.benchmark(info), torch.tensor([-1.0]))
