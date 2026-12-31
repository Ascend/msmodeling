# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# MindStudio is licensed under Mulan PSL v2.
# You may obtain a copy of the License at
# http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
# -------------------------------------------------------------------------

from copy import copy

import pytest
import torch

from tensor_cast.compilation.compile_backend import CompilerBackend
from tensor_cast.device import TEST_DEVICE
from tensor_cast.patch_torch import patch_torch
from tensor_cast.performance_model import OpInvokeInfo
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.runtime import Runtime


def _info(op, *args, **kwargs):
    return OpInvokeInfo(op, args, kwargs, op(*args, **kwargs))


@pytest.mark.parametrize(
    "dtype,channels",
    [(torch.float16, 4), (torch.float32, 4), (torch.bfloat16, 4), (torch.bfloat16, 8), (torch.bfloat16, 12)],
)
def test_shared_conv_reads_implicit_local_weights_once(dtype, channels):
    x = torch.empty(1, channels, 6, dtype=dtype, device="meta")
    op = torch.ops.tensor_cast.linear_attn_causal_conv.default
    info = _info(op, x, 3)
    props = info.get_perf_properties()
    assert info.out.shape == x.shape
    assert props.compute_ops[x.dtype].gp_ops == 2 * x.numel() * 3 + 6 * x.numel()
    assert props.memory_read_bytes == (x.numel() + channels * 3) * x.element_size()
    assert props.memory_write_bytes == x.numel() * x.element_size()
    assert props.memory_readwrite_bytes == 0
    assert props == _info(op, mixed_qkv=x, conv_kernel_size=3).get_perf_properties()
    legacy = _info(torch.ops.tensor_cast.linear_attn_causal_conv_update.default, x, 3).get_perf_properties()
    assert legacy.memory_readwrite_bytes == x.shape[0] * channels * 3 * x.element_size()
    assert legacy.extra_static_cost_count == 0


def _packed_inputs(capacity, active, dtype=torch.bfloat16, carrier=torch.uint8):
    output = torch.empty(1, 4, 6, dtype=dtype, device="meta")
    # A recurrent FP32 region plus three convolution states per request.
    cache_bytes = capacity * (2 * 2 * 2 * 4 + 3 * 4 * 3 * dtype.itemsize)
    packed = torch.empty(cache_bytes // carrier.itemsize, dtype=carrier, device="meta")
    indices = torch.empty(active, dtype=torch.int64, device="meta")
    return output, packed, indices


def test_separate_io_exposes_compute_memory_overlap_instead_of_forcing_equal_latency():
    x, packed, indices = _packed_inputs(4, 2)
    compute = _info(torch.ops.tensor_cast.linear_attn_causal_conv.default, x, 3)
    io = _info(torch.ops.tensor_cast.linear_attn_causal_conv_state_io.packed, compute.out, packed, indices, 1, 4, 3)
    # Unit rates force a compute-bound counterexample; these are not hardware coefficients.
    profile = copy(TEST_DEVICE)
    profile.gp_ops = {x.dtype: 1.0}
    profile.memory_bandwidth_bytes_ps = 1.0
    profile.compute_efficiency = profile.memory_efficiency = 1.0
    model = AnalyticPerformanceModel(profile)
    main_result, io_result = model.process_op(compute), model.process_op(io)
    compute_time = main_result.statistics["compute_time_s"]
    memory_time = main_result.statistics["memory_access_time_s"]
    io_time = io_result.statistics["memory_access_time_s"]
    assert compute_time > memory_time + io_time
    coupled = max(compute_time, memory_time + io_time) + main_result.statistics["static_cost_time_s"]
    separated = main_result.execution_time_s + io_result.execution_time_s
    assert separated - coupled == pytest.approx(io_time + io_result.statistics["static_cost_time_s"])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("carrier", [torch.uint8, torch.float32])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("capacity,active", [(0, 0), (1, 0), (1, 1), (2, 2), (64, 0), (64, 1), (64, 2)])
def test_packed_state_io_counts_selected_rows_without_copy(dtype, carrier, index_dtype, capacity, active):
    output, packed, indices = _packed_inputs(capacity, active, dtype, carrier)
    indices = indices.to(index_dtype)
    op = torch.ops.tensor_cast.linear_attn_causal_conv_state_io.packed
    row_bytes = 4 * 3 * dtype.itemsize
    for initial in range(active + 1):
        info = _info(op, output, packed, indices, initial, capacity, 3)
        props = info.get_perf_properties()
        assert info.out is None
        assert props.compute_ops == {} and props.memory_readwrite_bytes == 0
        assert props.memory_read_bytes == active * indices.element_size() + initial * row_bytes
        assert props.memory_write_bytes == active * row_bytes
        result = AnalyticPerformanceModel(TEST_DEVICE).process_op(info)
        if not active:
            # The default estimator returns before adding static-cost statistics
            # when there is no work. Check the total, not an optional field.
            assert result.execution_time_s == 0
        named = dict(zip((arg.name for arg in op._schema.arguments), info.args))
        assert _info(op, **named).get_perf_properties() == info.get_perf_properties()
    assert [arg.name for arg in op._schema.arguments if arg.alias_info and arg.alias_info.is_write] == ["packed_state"]


@pytest.mark.parametrize(
    "field,value,error",
    [
        ("output", torch.empty(4, 6, device="meta"), "3D floating"),
        ("output", torch.empty(1, 4, 6, dtype=torch.int32, device="meta"), "3D floating"),
        ("state_indices", torch.empty(1, 2, dtype=torch.int64, device="meta"), "1D indices"),
        ("state_indices", torch.empty(2, dtype=torch.float32, device="meta"), "integer"),
        ("state_capacity", -1, "non-negative"),
        ("state_capacity", 1, "active request"),
        ("state_capacity", 1000, "declared state rows"),
        ("conv_history", 0, "history positive"),
        ("conv_history", -1, "history positive"),
        ("num_initial_states", -1, "initial-state"),
        ("num_initial_states", 3, "initial-state"),
        ("packed_state", torch.empty(0, dtype=torch.uint8, device="meta"), "declared state rows"),
        ("packed_state", torch.empty(1024, dtype=torch.uint8, device="meta")[::2], "contiguous"),
    ],
)
def test_packed_state_io_rejects_invalid_layout_metadata(field, value, error):
    output, packed, indices = _packed_inputs(2, 2)
    named = dict(
        output=output,
        packed_state=packed,
        state_indices=indices,
        num_initial_states=1,
        state_capacity=2,
        conv_history=3,
    )
    named[field] = value
    with pytest.raises(ValueError, match=error):
        torch.ops.tensor_cast.linear_attn_causal_conv_state_io.packed(**named)


@pytest.mark.parametrize("capacity", [0, 64])
def test_compiler_keeps_empty_packed_marker_without_pool_traffic(capacity):
    torch.compiler.reset()
    output, packed, indices = _packed_inputs(capacity, 0)

    def forward(output, packed, indices):
        torch.ops.tensor_cast.linear_attn_causal_conv_state_io.packed(output, packed, indices, 0, capacity, 3)
        return output

    try:
        compiled = torch.compile(forward, backend=CompilerBackend(), fullgraph=True)
        with patch_torch(), torch.no_grad():
            compiled(output, packed, indices)
            with Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
                compiled(output, packed, indices)
        markers = [
            event
            for event in runtime.event_list
            if event.op_invoke_info.func == torch.ops.tensor_cast.linear_attn_causal_conv_state_io.packed
        ]
        assert len(markers) == 1
        props = markers[0].op_invoke_info.get_perf_properties()
        assert props.memory_read_bytes == props.memory_write_bytes == props.memory_readwrite_bytes == 0
        assert markers[0].perf_results["analytic"].execution_time_s == 0
    finally:
        torch.compiler.reset()


def test_ordinary_slice_scatter_remains_a_costed_copy():
    base = torch.empty(100, dtype=torch.uint8, device="meta")
    source = torch.empty(10, dtype=base.dtype, device="meta")
    info = _info(torch.ops.aten.slice_scatter.default, base, source, 0, 10, 20)
    props = info.get_perf_properties()
    assert props.memory_read_bytes == 110
    assert props.memory_write_bytes == 100
    assert AnalyticPerformanceModel(TEST_DEVICE).process_op(info).execution_time_s > 0
