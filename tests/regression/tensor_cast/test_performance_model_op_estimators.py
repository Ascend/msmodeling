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
from contextlib import nullcontext

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import tensor_cast.ops  # noqa: F401 — register custom ops for the performance model
from tensor_cast import config as tensor_cast_config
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
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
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


@pytest.mark.parametrize(
    "op_name,bound_names",
    [("clamp", ("max",)), ("clamp", ("min", "max")), ("clamp_min", ("min",)), ("clamp_max", ("max",))],
)
@pytest.mark.parametrize(
    "dtype,bound,out_dtype",
    [(torch.int64, 0.5, torch.float32), (torch.int64, 1, torch.int64), (torch.bfloat16, 4.0, torch.bfloat16)],
)
def test_scalar_clamp_properties(op_name, bound_names, dtype, bound, out_dtype):
    x = (
        torch.empty(3, 8, dtype=dtype, device="meta")
        if dtype == torch.bfloat16
        else torch.tensor([-2, 0, 2], dtype=dtype)
    )
    bounds = {name: -bound if name == "min" else bound for name in bound_names}
    op = getattr(torch.ops.aten, op_name).default
    out = op(x, **bounds)
    if dtype == torch.bfloat16 and op_name == "clamp":
        args, kwargs = (x, bounds.get("min"), bounds.get("max")), {}
    elif dtype == torch.bfloat16:
        args, kwargs = (), {"self": x, **bounds}
    else:
        args, kwargs = (x,), bounds
    props = OpInvokeInfo(op, args, kwargs, out).get_perf_properties()
    assert out.dtype == out_dtype
    assert props.memory_read_bytes == x.numel() * x.element_size()
    assert props.memory_write_bytes == out.numel() * out.element_size()
    assert props.compute_ops == {out_dtype: OpInvokeInfo.ComputeOps(gp_ops=x.numel() * len(bound_names))}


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


def _sparse_mla_quant_info(length_kind, prefill, decode, *, packed=True, raw_q_width=576, explicit_offsets=False):
    op = torch.ops.tensor_cast.mla_sparse_attention_quant.default
    tokens = prefill + decode
    requests = max(tokens, 1)
    q = torch.empty(tokens, 8, raw_q_width, dtype=torch.bfloat16, device="meta")
    projected, absorbed = q.new_empty(prefill, 8, 448), q.new_empty(decode, 8, 576)
    cache = (
        q.new_empty(1, 128, 656, dtype=torch.int8)
        if packed is not None
        else q.new_empty(1, 128, 576, dtype=torch.float8_e4m3fn)
    )
    length_device = "meta" if length_kind == "meta" else "cpu"
    kwargs = {} if packed is None else {"packed_sparse_kv": packed}
    if length_kind == "cpu" or explicit_offsets:
        kwargs["is_decode_values"] = [False] * prefill + [True] * decode
    offsets = torch.arange(requests + 1, device=length_device if explicit_offsets else "meta")
    pages = torch.empty(requests, 1, dtype=torch.long, device="meta")
    with FakeTensorMode(allow_non_fake_inputs=True) if length_kind == "fake" else nullcontext():
        seq_lens = torch.full((requests,), 128, device=length_device)
        query_lens = torch.ones(requests, dtype=torch.long, device=length_device)
        args = (q, projected, absorbed, cache, pages, offsets, seq_lens, query_lens, 256, 512, 16, None)
        args += (*([None] * 10), q.dtype)
        out = op(*args, **kwargs)
    return OpInvokeInfo(op, args, kwargs, out)


@pytest.mark.parametrize("raw_q_width", [256, 576], ids=["unfused", "fused"])
@pytest.mark.parametrize("length_device", ["cpu", "meta"])
@pytest.mark.parametrize("packed", [False, True], ids=["legacy-fp8", "packed"])
def test_sparse_mla_decode_bills_absorbed_q_and_full_latent(raw_q_width, length_device, packed):
    info = _sparse_mla_quant_info(
        length_device, 0, 1, packed=True if packed else None, raw_q_width=raw_q_width, explicit_offsets=True
    )
    q, _, absorbed_q = info.args[:3]
    props = info.get_perf_properties()
    assert props.compute_ops[q.dtype].mma_ops == 2 * 8 * 16 * (576 + 512)
    gp = props.compute_ops.get(torch.float32)
    assert (gp.gp_ops if gp is not None else None) == (16 * 512 * 3 if packed else None)
    if length_device == "cpu":
        row_bytes = 672 if packed else 576  # Packed reads align each 656-byte row to 32 bytes.
        metadata_reads = 5 * 8 + 16 * 4  # Four length scalars, one page, implicit int32 top-k.
        query_bytes = absorbed_q.numel() * absorbed_q.element_size()
        assert props.memory_read_bytes == query_bytes + 16 * row_bytes + metadata_reads
    stats = AnalyticPerformanceModel(TEST_DEVICE).process_op(info).statistics
    assert stats.get("sparse_mla_compute_utilization") == (0.70 if packed else None)


@pytest.mark.parametrize("length_kind", ["cpu", "meta", "fake"])
@pytest.mark.parametrize("efficiency", [0.0, -0.5, 1.1, math.nan, math.inf, True, "0.5"])
def test_packed_sparse_mla_rejects_invalid_kv_read_efficiency(monkeypatch, length_kind, efficiency):
    # Validate even the inactive prefill setting for decode-only inputs.
    for phase in ("decode", "prefill"):
        with monkeypatch.context() as patch:
            patch.setattr(tensor_cast_config.performance_model.sparse_mla, f"{phase}_kv_read_efficiency", efficiency)
            with pytest.raises(ValueError, match="KV read efficiency"):
                _sparse_mla_quant_info(length_kind, 0, 1).get_perf_properties()
            _sparse_mla_quant_info(length_kind, 0, 1, packed=False).get_perf_properties()


@pytest.mark.parametrize(
    "length_kind,prefill,decode,decode_eta,prefill_eta,metadata_eta",
    [("cpu", 1, 1, eta, 0.25, None) for eta in (None, 0.5)]
    + [
        (kind, prefill, decode, decode_eta, prefill_eta, eta)
        for kind in ("meta", "fake")
        for prefill, decode, decode_eta, prefill_eta, eta in (
            (0, 1, 0.5, 0.25, 0.5),
            (1, 0, 0.5, 0.25, 0.25),
            (1, 1, 0.5, 0.25, 0.25),
            (0, 0, 0.25, 0.5, 0.25),
            (1, 0, 0.5, None, 1.0),
            (1, 1, None, 0.5, 0.5),
            (1, 1, None, None, 1.0),
        )
    ],
)
def test_packed_sparse_mla_efficiency_scales_only_kv_reads(
    monkeypatch, length_kind, prefill, decode, decode_eta, prefill_eta, metadata_eta
):
    info = _sparse_mla_quant_info(length_kind, prefill, decode)
    baseline = info.get_perf_properties()
    settings = tensor_cast_config.performance_model.sparse_mla
    monkeypatch.setattr(settings, "decode_kv_read_efficiency", decode_eta)
    monkeypatch.setattr(settings, "prefill_kv_read_efficiency", prefill_eta)
    props = info.get_perf_properties()
    if length_kind == "cpu":
        # A one-page decode uses the fitted 0.015 efficiency floor without an override.
        delta = 16 * 672 * (1 / (decode_eta or 0.015) + 1 / prefill_eta - 2)
        assert props.memory_read_bytes == pytest.approx(baseline.memory_read_bytes + delta)
    else:
        q, projected, absorbed = info.args[:3]
        phase_elements = prefill * q.shape[1] * q.shape[2] + projected.numel() + absorbed.numel()
        non_kv = phase_elements * q.element_size() + sum(t.numel() for t in info.args[5:8]) * 8
        kv_bytes = max(prefill + decode, 1) * 128 * 656
        assert baseline.memory_read_bytes == non_kv + kv_bytes
        assert props.memory_read_bytes == non_kv + kv_bytes / metadata_eta
    assert props.memory_write_bytes == baseline.memory_write_bytes
    assert props.compute_ops == baseline.compute_ops


@pytest.mark.parametrize(("rope_head_dim", "width"), [(None, 32), (16, 32), (0, 32), (0, 0)])
def test_apply_rope_single_charges_only_rotated_channels(rope_head_dim, width):
    op = torch.ops.tensor_cast.apply_rope_single.default
    batch, heads, tokens = 2, 4, 3
    x = torch.empty(batch, heads, tokens, width, device="meta", dtype=torch.bfloat16)
    rotated_width = width if rope_head_dim is None else rope_head_dim
    cos = sin = x.new_empty(batch, 1, tokens, rotated_width)
    args = (x, cos, sin)
    kwargs = {} if rope_head_dim is None else {"rope_head_dim": rope_head_dim}
    out = op(*args, **kwargs)
    props = OpInvokeInfo(op, args, kwargs, out).get_perf_properties()
    assert (out.shape, out.dtype) == ((batch, tokens, heads, width), x.dtype)
    assert sum(ops.gp_ops for ops in props.compute_ops.values()) == 3 * batch * heads * tokens * rotated_width
    assert props.memory_write_bytes == x.numel() * x.element_size()


@pytest.mark.parametrize("scale_width", [None, 1, 3], ids=["legacy", "c8", "multi-scale"])
def test_dsa_indexer_bills_historical_key_scales_once(scale_width):
    op = torch.ops.tensor_cast.dsa_indexer.default
    cache = torch.empty(128, 128, 128, dtype=torch.float8_e4m3fn, device="meta")
    query = cache.new_empty(2, 8, 128)
    weights = query.new_empty(2, 8, dtype=torch.bfloat16)
    query_scale = query.new_empty(2, 8, dtype=torch.float32)
    key_scale = None if scale_width is None else query_scale.new_empty(128, 128, scale_width)
    args = (query, weights, cache, None, torch.tensor([128 * 128]), 16, torch.tensor([2]), query_scale, key_scale)
    kwargs = {"is_decode_values": [True]}
    props = OpInvokeInfo(op, args, kwargs, op(*args, **kwargs)).get_perf_properties()
    # At the 128-block reference (0.30 efficiency), C8 stages shared history once.
    query_units = 2 if scale_width is None else 1
    history = query_units * (128 * 128) * (128 + 4 * (scale_width or 1)) / 0.30
    assert props.memory_read_bytes == pytest.approx(2 * 8 * (128 + 2 + 4) + 2 * 8 + history)
