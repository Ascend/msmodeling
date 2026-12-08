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

"""Unit tests for the operator estimators in tensor_cast/performance_model."""

import math

import pytest
import torch

import tensor_cast.ops  # noqa: F401 — register custom ops for the performance model
from tensor_cast.device import TEST_DEVICE
from tensor_cast.performance_model import (
    _SwiGLUFusionConfig,
    _dsa_indexer_metadata_cache_len,
    _dsa_indexer_request_accounting,
    _estimate_dfc_common,
    _estimate_dsa_indexer_decode_page_efficiency,
    _gelu_ops,
    _get_device_ops_for_dtype,
    _grouped_matmul_properties_helper,
    _grouped_static_quant_matmul_properties_helper,
    _layernorm_ops,
    _norm_rows_and_width,
    _quantized_weight_compute_dtype,
    _swiglu_epilogue_dtype,
    _swiglu_fusion_properties_helper,
)
from tensor_cast.performance_model.bound_analyzer import StatsKey
from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo
from tensor_cast.utils import DTYPE_FP8


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def test_quantized_weight_compute_dtype_maps_uint8_to_int8():
    assert _quantized_weight_compute_dtype(torch.uint8) == torch.int8
    assert _quantized_weight_compute_dtype(torch.int8) == torch.int8
    assert _quantized_weight_compute_dtype(torch.bfloat16) == torch.bfloat16


def test_get_device_ops_for_dtype_normalizes_fp8_variants():
    perf_ops = {DTYPE_FP8: 2.0, torch.bfloat16: 1.0}
    assert _get_device_ops_for_dtype(perf_ops, torch.float8_e4m3fn) == 2.0
    assert _get_device_ops_for_dtype(perf_ops, torch.bfloat16) == 1.0
    assert _get_device_ops_for_dtype(perf_ops, torch.int32) is None


def test_gelu_ops_approximate_variants():
    assert _gelu_ops(10, "tanh") == 130
    assert _gelu_ops(10, "none") == 160


@pytest.mark.parametrize("has_weight,has_bias,expected", [(False, False, 60), (True, False, 70), (True, True, 80)])
def test_layernorm_ops_affine_operands(has_weight, has_bias, expected):
    assert _layernorm_ops(2, 5, has_weight, has_bias) == expected


def test_norm_rows_and_width():
    rows, width = _norm_rows_and_width(torch.empty(2, 3, 4))
    assert (rows, width) == (6, 4)
    assert _norm_rows_and_width(torch.empty(5, 0)) == (0, 0)
    with pytest.raises(ValueError, match="at least one dimension"):
        _norm_rows_and_width(torch.empty(()))


# ---------------------------------------------------------------------------
# Matmul family estimators
# ---------------------------------------------------------------------------


def test_bmm_properties_compute_and_memory():
    mat1 = torch.empty(2, 3, 4, dtype=torch.bfloat16)
    mat2 = torch.empty(2, 4, 5, dtype=torch.bfloat16)
    out = torch.empty(2, 3, 5, dtype=torch.bfloat16)
    props = OpInvokeInfo(torch.ops.aten.bmm.default, (mat1, mat2), {}, out).get_perf_properties()
    assert props.compute_ops[torch.bfloat16].mma_ops == 2 * 3 * 5 * 4 * 2
    assert props.compute_ops[torch.bfloat16].gp_ops == 0
    assert props.memory_read_bytes == (2 * 3 * 4 + 2 * 4 * 5) * 2
    assert props.memory_write_bytes == 2 * 3 * 5 * 2


def test_bmm_zero_volume_returns_empty_properties():
    mat1 = torch.empty(2, 0, 4, dtype=torch.bfloat16)
    mat2 = torch.empty(2, 4, 5, dtype=torch.bfloat16)
    props = OpInvokeInfo(torch.ops.aten.bmm.default, (mat1, mat2), {}, None).get_perf_properties()
    assert props.compute_ops == {}
    assert props.memory_read_bytes == 0
    assert props.memory_write_bytes == 0


def test_mm_properties_compute_and_memory():
    mat1 = torch.empty(3, 4, dtype=torch.bfloat16)
    mat2 = torch.empty(4, 5, dtype=torch.bfloat16)
    out = torch.empty(3, 5, dtype=torch.bfloat16)
    props = OpInvokeInfo(torch.ops.aten.mm.default, (mat1, mat2), {}, out).get_perf_properties()
    assert props.compute_ops[torch.bfloat16].mma_ops == 3 * 5 * 4 * 2
    assert props.memory_read_bytes == (3 * 4 + 4 * 5) * 2
    assert props.memory_write_bytes == 3 * 5 * 2


def test_addmm_properties_keyed_on_input_dtype():
    input_bias = torch.empty(3, 5, dtype=torch.float32)
    mat1 = torch.empty(3, 4, dtype=torch.bfloat16)
    mat2 = torch.empty(4, 5, dtype=torch.bfloat16)
    out = torch.empty(3, 5, dtype=torch.bfloat16)
    props = OpInvokeInfo(torch.ops.aten.addmm.default, (input_bias, mat1, mat2), {}, out).get_perf_properties()
    # mma_ops are keyed on the first (input/bias) argument's dtype.
    assert props.compute_ops[torch.float32].mma_ops == 3 * 5 * 4 * 2


def test_batch_matmul_quant_uint8_weight_maps_to_int8_bucket():
    x = torch.empty(2, 3, 8, dtype=torch.int8)
    w = torch.empty(2, 8, 12, dtype=torch.uint8)
    w_scale = torch.empty(2, 8, 12, dtype=torch.float32)
    bias = torch.empty(2, 3, 12, dtype=torch.bfloat16)
    out = torch.empty(2, 3, 12, dtype=torch.bfloat16)
    args = (x, w, w_scale, None, None, None, bias, torch.bfloat16)
    props = OpInvokeInfo(torch.ops.tensor_cast.batch_matmul_quant.default, args, {}, out).get_perf_properties()
    assert props.compute_ops[torch.int8].mma_ops == 2 * 3 * 12 * 8 * 2
    # Bias gp_ops share the quantized-weight compute dtype bucket.
    assert props.compute_ops[torch.int8].gp_ops == 2 * 3 * 12


def test_batch_matmul_quant_zero_volume_returns_empty_properties():
    x = torch.empty(2, 0, 8, dtype=torch.int8)
    w = torch.empty(2, 8, 12, dtype=torch.int8)
    args = (x, w, None, None, None, None, None, torch.bfloat16)
    props = OpInvokeInfo(torch.ops.tensor_cast.batch_matmul_quant.default, args, {}, None).get_perf_properties()
    assert props.compute_ops == {}


# ---------------------------------------------------------------------------
# SwiGLU epilogue dtype resolution
# ---------------------------------------------------------------------------


def _gmm_quant_swiglu_info(args, kwargs, out):
    return OpInvokeInfo(torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default, args, kwargs, out)


def test_swiglu_epilogue_dtype_prefers_out_dtype_keyword():
    out = torch.empty(1, dtype=torch.bfloat16)
    info = _gmm_quant_swiglu_info((), {"out_dtype": torch.float16}, out)
    assert _swiglu_epilogue_dtype(info, 7) == torch.float16


def test_swiglu_epilogue_dtype_falls_back_to_positional_arg():
    out = torch.empty(1, dtype=torch.bfloat16)
    args = (None, None, None, None, None, None, None, torch.float16)
    info = _gmm_quant_swiglu_info(args, {}, out)
    assert _swiglu_epilogue_dtype(info, 7) == torch.float16


def test_swiglu_epilogue_dtype_defaults_to_bfloat16():
    out = torch.empty(1, dtype=torch.bfloat16)
    args = (None, None, None, None, None, None, None)
    info = _gmm_quant_swiglu_info(args, {}, out)
    assert _swiglu_epilogue_dtype(info, 7) == torch.bfloat16
    assert _swiglu_epilogue_dtype(_gmm_quant_swiglu_info((), {"out_dtype": None}, out), 7) == torch.bfloat16


# ---------------------------------------------------------------------------
# Grouped matmul + SwiGLU fusion helper
# ---------------------------------------------------------------------------


def _swiglu_helper_info(x_list, w_list, bias_list=None):
    bias_list = bias_list if bias_list is not None else [None] * len(x_list)
    out = torch.empty(1, 1, dtype=torch.bfloat16)
    info = OpInvokeInfo(torch.ops.tensor_cast.grouped_matmul_swiglu.default, (x_list, w_list, bias_list), {}, out)
    return info


def test_swiglu_fusion_empty_expert_list_uses_fp32_bucket():
    info = _swiglu_helper_info([], [])
    props = _swiglu_fusion_properties_helper(
        info,
        [],
        [],
        _SwiGLUFusionConfig(bias=[], matmul_helper=_grouped_matmul_properties_helper, is_int4_weight=False),
    )
    assert torch.float32 in props.compute_ops
    assert props.compute_ops[torch.float32].mma_ops == 0
    assert props.compute_ops[torch.float32].gp_ops == 0


def test_swiglu_fusion_bf16_mma_and_activation_costs():
    x = [torch.empty(2, 8, dtype=torch.bfloat16), torch.empty(3, 8, dtype=torch.bfloat16)]
    w = [torch.empty(8, 16, dtype=torch.bfloat16), torch.empty(8, 16, dtype=torch.bfloat16)]
    info = _swiglu_helper_info(x, w)
    props = _swiglu_fusion_properties_helper(
        info,
        x,
        w,
        _SwiGLUFusionConfig(bias=[None, None], matmul_helper=_grouped_matmul_properties_helper, is_int4_weight=False),
    )
    # MMA: sum over experts of M * N * K * 2 = 5 * 16 * 8 * 2
    assert props.compute_ops[torch.bfloat16].mma_ops == 1280
    # SwiGLU: SiLU (~6) + gate mul (1) = 7 ops per gate element, N_gate = 8
    assert props.compute_ops[torch.bfloat16].gp_ops == 5 * 8 * 7


def test_swiglu_fusion_quant_uses_epilogue_dtype_for_activation_bucket():
    x = [torch.empty(2, 8, dtype=torch.int8)]
    w = [torch.empty(8, 16, dtype=torch.int8)]
    info = _swiglu_helper_info(x, w)
    config = _SwiGLUFusionConfig(
        bias=[None],
        matmul_helper=_grouped_static_quant_matmul_properties_helper,
        is_int4_weight=False,
        w_offset=[None],
        epilogue_dtype=torch.bfloat16,
    )
    props = _swiglu_fusion_properties_helper(info, x, w, config)
    assert props.compute_ops[torch.int8].mma_ops == 2 * 16 * 8 * 2
    assert props.compute_ops[torch.bfloat16].gp_ops == 2 * 8 * 7


def test_swiglu_fusion_int4_packed_weight_and_post_quant_epilogue():
    x = [torch.empty(2, 8, dtype=torch.int8)]
    # Packed INT4 payload: 1 byte stores 2 logical values, logical N = 96 * 2 / 8 = 24.
    w = [torch.empty(8, 12, dtype=torch.int8)]
    info = _swiglu_helper_info(x, w)
    config = _SwiGLUFusionConfig(
        bias=[None],
        matmul_helper=_grouped_static_quant_matmul_properties_helper,
        is_int4_weight=True,
        epilogue_dtype=torch.bfloat16,
        post_quant_group_size=4,
    )
    props = _swiglu_fusion_properties_helper(info, x, w, config)
    n_gate = 24 // 2
    assert props.compute_ops[torch.int8].mma_ops == 2 * 24 * 8 * 2
    # W4A8 explicit dequant (scale only, no offset): K * N FP32 ops.
    assert props.compute_ops[torch.float32].gp_ops == 8 * 24
    # SwiGLU: M * n_gate * 7; post quant: 2*M*n_gate + M*ceil(n_gate/group_size), M=2.
    expected = 2 * n_gate * 7 + (2 * 2 * n_gate + 2 * math.ceil(n_gate / 4))
    assert props.compute_ops[torch.bfloat16].gp_ops == expected


def test_swiglu_fusion_shape_mismatch_fallback_infers_n_from_numel():
    x = [torch.empty(2, 8, dtype=torch.bfloat16)]
    # w.shape[0] (4) != k (8) but numel (128) is divisible by k -> N = 16.
    w = [torch.empty(4, 32, dtype=torch.bfloat16)]
    info = _swiglu_helper_info(x, w)
    props = _swiglu_fusion_properties_helper(
        info,
        x,
        w,
        _SwiGLUFusionConfig(bias=[None], matmul_helper=_grouped_matmul_properties_helper, is_int4_weight=False),
    )
    assert props.compute_ops[torch.bfloat16].mma_ops == 2 * 32 * 8 * 2
    assert props.compute_ops[torch.bfloat16].gp_ops == 2 * 8 * 7


# ---------------------------------------------------------------------------
# DFC (dispatch-FFN-combine) common estimator
# ---------------------------------------------------------------------------


def _dfc_quant_tensors(num_experts=2, tokens_per_expert=2, hidden=16, gate_up=32, n_out=16):
    x = torch.empty(tokens_per_expert * 1, hidden, dtype=torch.bfloat16, device="meta")
    expert_indices = torch.empty(2, 2, dtype=torch.int64, device="meta")
    w1 = [torch.empty(hidden, gate_up, dtype=torch.int8, device="meta") for _ in range(num_experts)]
    ws1 = [torch.empty(1, dtype=torch.float32, device="meta") for _ in range(num_experts)]
    w2 = [torch.empty(hidden, n_out, dtype=torch.int8, device="meta") for _ in range(num_experts)]
    ws2 = [torch.empty(1, dtype=torch.float32, device="meta") for _ in range(num_experts)]
    return (
        x,
        expert_indices,
        (w1, ws1, [None] * num_experts, [None] * num_experts, torch.bfloat16),
        (
            w2,
            ws2,
            [None] * num_experts,
            [None] * num_experts,
            torch.bfloat16,
        ),
    )


def _run_dfc_quant(rank_group):
    x, ei, gmm1_w_args, gmm2_w_args = _dfc_quant_tensors()
    out = torch.empty(4, 16, dtype=torch.bfloat16, device="meta")
    info = OpInvokeInfo(torch.ops.tensor_cast.dispatch_ffn_combine_quant.default, (x, ei), {}, out)
    return _estimate_dfc_common(
        info,
        TEST_DEVICE,
        x,
        ei,
        gmm1_swiglu_target=torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default,
        gmm1_w_args=gmm1_w_args,
        gmm2_target=torch.ops.tensor_cast.grouped_matmul_quant.default,
        gmm2_w_args=gmm2_w_args,
        rank=0,
        rank_group=rank_group,
    )


def _expected_dfc_compute_time():
    int8_mma_peak = TEST_DEVICE.mma_ops[torch.int8] * TEST_DEVICE.compute_efficiency
    bf16_gp_peak = TEST_DEVICE.gp_ops[torch.bfloat16] * TEST_DEVICE.compute_efficiency
    gmm1_mma = 4 * 32 * 16 * 2
    gmm2_mma = 4 * 16 * 16 * 2
    swiglu_gp = 4 * 16 * 7
    return gmm1_mma / int8_mma_peak + gmm2_mma / int8_mma_peak + swiglu_gp / bf16_gp_peak


def test_dfc_quant_compute_and_memory_accounting():
    result = _run_dfc_quant(rank_group=[0])
    stats = result.statistics
    assert stats["overlap_model"] == "max(gmm1+gmm2, memory) + 2*all_to_all"
    assert stats["gmm1_compute_s"] > 0
    assert stats["gmm2_compute_s"] > 0
    assert stats[StatsKey.COMPUTE] == pytest.approx(_expected_dfc_compute_time())
    # x(2*16*2) + expert_indices(4*8) + out(4*16*2) + gmm1 weights/scales + gmm2 weights/scales
    assert stats["memory_bytes"] == pytest.approx(64 + 32 + 128 + 2 * 16 * 32 + 8 + 2 * 16 * 16 + 8)
    assert stats["memory_bytes"] / stats[StatsKey.MEMORY_ACCESS] == pytest.approx(
        TEST_DEVICE.memory_bandwidth_bytes_ps * TEST_DEVICE.memory_efficiency
    )
    assert stats["is_compute_bound"] == (stats[StatsKey.COMPUTE] > stats[StatsKey.MEMORY_ACCESS])


def test_dfc_quant_single_rank_has_no_communication():
    result = _run_dfc_quant(rank_group=[0])
    stats = result.statistics
    assert stats["comm_time_s"] == 0.0
    expected = max(stats[StatsKey.COMPUTE], stats[StatsKey.MEMORY_ACCESS])
    assert result.execution_time_s == pytest.approx(expected)


def test_dfc_quant_multi_rank_adds_two_all_to_all():
    result = _run_dfc_quant(rank_group=[0, 1])
    stats = result.statistics
    assert stats["comm_time_s"] > 0
    expected = max(stats[StatsKey.COMPUTE], stats[StatsKey.MEMORY_ACCESS]) + stats["comm_time_s"]
    assert result.execution_time_s == pytest.approx(expected)


# ---------------------------------------------------------------------------
# DSA indexer request accounting
# ---------------------------------------------------------------------------


def test_dsa_indexer_request_accounting_explicit_metadata():
    hidden_states = torch.empty(2, 3, 4)
    indexer_cache = torch.empty(8, 4, 64)
    query_lens = torch.tensor([2, 1])
    seq_lens = torch.tensor([16, 8])
    result = _dsa_indexer_request_accounting(hidden_states, indexer_cache, seq_lens, query_lens, [True, False], None)
    assert result == [(2, 16, True), (1, 8, False)]


def test_dsa_indexer_request_accounting_splits_query_tokens_evenly():
    hidden_states = torch.empty(5, 1, 4)  # 5 query tokens total
    indexer_cache = torch.empty(8, 4, 64)
    seq_lens = torch.tensor([10, 10])
    result = _dsa_indexer_request_accounting(hidden_states, indexer_cache, seq_lens, None, None, None)
    assert [entry[0] for entry in result] == [3, 2]
    assert all(entry[1] == 10 for entry in result)
    # Decode heuristic: query_len < _PREDICTIVE_DECODING_THRESHOLD (6)
    assert all(entry[2] for entry in result)


def test_dsa_indexer_request_accounting_derives_seq_len_from_cache():
    hidden_states = torch.empty(2, 3, 4)
    indexer_cache = torch.empty(8, 4, 64)
    result = _dsa_indexer_request_accounting(hidden_states, indexer_cache, None, None, None, None)
    assert result == [(3, 32, True), (3, 32, True)]


def test_dsa_indexer_request_accounting_derives_seq_len_from_block_tables():
    hidden_states = torch.empty(2, 3, 4)
    indexer_cache = torch.empty(8, 4, 64)
    block_tables = torch.zeros(2, 3, dtype=torch.int32)
    assert _dsa_indexer_metadata_cache_len(indexer_cache, None) == 32
    assert _dsa_indexer_metadata_cache_len(indexer_cache, block_tables) == 12
    result = _dsa_indexer_request_accounting(hidden_states, indexer_cache, None, None, None, block_tables)
    assert all(entry[1] == 12 for entry in result)


def test_dsa_indexer_request_accounting_rejects_mismatched_seq_lens():
    hidden_states = torch.empty(2, 3, 4)
    indexer_cache = torch.empty(8, 4, 64)
    with pytest.raises(ValueError, match="same number of requests"):
        _dsa_indexer_request_accounting(
            hidden_states, indexer_cache, torch.tensor([16, 8, 4]), torch.tensor([2, 1]), None, None
        )


def test_dsa_indexer_request_accounting_rejects_empty_metadata():
    hidden_states = torch.empty(0, 3, 4)
    indexer_cache = torch.empty(8, 4, 64)
    with pytest.raises(ValueError, match="at least one request"):
        _dsa_indexer_request_accounting(hidden_states, indexer_cache, None, None, None, None)


def test_dsa_indexer_decode_page_efficiency_bounds():
    # Reference block count (128) returns the base efficiency.
    assert _estimate_dsa_indexer_decode_page_efficiency(128) == pytest.approx(0.30)
    # Tiny cache saturates at the floor, huge cache saturates at 1.0.
    assert _estimate_dsa_indexer_decode_page_efficiency(1) == pytest.approx(0.15)
    assert _estimate_dsa_indexer_decode_page_efficiency(2**31) == 1.0
    # Mid-range anchor pins the LOG2_BLOCK_SCALE constant: base + 0.23 * log2(512 / 128) = 0.76.
    eta = _estimate_dsa_indexer_decode_page_efficiency(512)
    assert eta == pytest.approx(0.76)
