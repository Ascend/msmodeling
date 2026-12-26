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

from copy import copy
from functools import partial

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from tensor_cast.device import DeviceProfile
from tensor_cast.ops import fused_moe
from tensor_cast.performance_model import OpInvokeInfo
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.comm_analytic import CommAnalyticModel
from tensor_cast.performance_model.op_efficiency import STAT_KEY, OpEfficiencyProfile, resolve_efficiencies
from tensor_cast.utils import DTYPE_FP4, DTYPE_FP8


def _general_args(device="meta", scenario="mxfp8", dispatch_mode="internal", token_shape=(2,)):
    stage = fused_moe.MegaMoeStage
    bf16 = stage("bf16", "bf16", "none", "none")
    int8 = stage("int8", "int8", "token_fp32", "channel_uint64")
    mx8 = stage("mxfp8_e4m3", "mxfp8_e4m3", "mx_e8m0", "mx_e8m0")
    mx84 = mx8._replace(weight="mxfp4", weight_scale="mx_e8m0_pairs")
    deep8 = mx8._replace(activation_scale="mx_ue8m0_int32", weight_scale="mx_ue8m0_int32")
    backend = "deepgemm" if scenario.startswith("deep_") else "ascend"
    gemm2 = {
        "bf16": bf16,
        "int8": int8,
        "msd": int8._replace(weight="int4"),
        "mxfp8": mx8,
        "mxfp8_e5m2": mx8._replace(activation="mxfp8_e5m2", weight="mxfp8_e5m2"),
        "mxfp8_fp4": mx84,
        "mxfp4": mx84,
        "deep_bf16": bf16,
        "deep_fp8": deep8,
        "deep_fp8_fp4": deep8._replace(weight="mxfp4"),
    }[scenario]
    gemm1 = gemm2._replace(activation="mxfp4") if scenario == "mxfp4" else gemm2

    # Dtype and physical shapes for weight matrices with logical shapes [64, 64] and [64, 32].
    payloads = {
        "bf16": (torch.bfloat16, (64, 64), (64, 32)),
        "int8": (torch.int8, (64, 64), (64, 32)),
        "int4": (torch.int32, (8, 64), (8, 32)),
        "mxfp8_e4m3": (torch.float8_e4m3fn, (64, 64), (64, 32)),
        "mxfp8_e5m2": (torch.float8_e5m2, (64, 64), (64, 32)),
        "mxfp4": (torch.uint8, (64, 32), (64, 16)),
    }
    dtype, first, second = payloads[gemm2.weight]
    empty = partial(torch.empty, device=device)
    e8m0 = torch.float8_e8m0fnu
    experts = []
    for shape, groups in ((first, 2), (second, 1)):
        experts.append([empty(shape, dtype=dtype)] * 2)
        scales = {
            "channel_uint64": ((64,), torch.uint64),
            "mx_e8m0": ((64, groups), e8m0),
            "mx_e8m0_pairs": ((64, 1, 2), e8m0),
            "mx_ue8m0_int32": ((64, 1), torch.int32),
        }
        layout = scales.get(gemm2.weight_scale)
        experts.append([empty(layout[0], dtype=layout[1])] * 2 if layout else [])

    if gemm1 == bf16:
        dispatch_mode = "unquantized"
    elif backend == "deepgemm":
        dispatch_mode = "prequantized"
    prequantized = dispatch_mode == "prequantized"
    input_dtype, (_, width), _ = payloads[gemm1.activation if prequantized else "bf16"]
    scale_width, scale_dtype = (1, torch.int32) if backend == "deepgemm" else (2, e8m0)
    x_scale = empty((*token_shape, scale_width), dtype=scale_dtype) if prequantized else None
    routing = (0, [0, 1], [1, 3], [1, 2], [0, 3])
    biases = [[empty((64,), dtype=torch.float32)] * 2 for _ in range(2)] if scenario == "msd" else [None, None]
    return (
        empty((*token_shape, width), dtype=input_dtype),
        empty((*token_shape, 2), dtype=torch.int64),
        empty((*token_shape, 2), dtype=torch.bfloat16),
        *experts,
        *routing,
        64,
        32,
        backend,
        gemm1,
        gemm2,
        dispatch_mode,
        x_scale,
        *biases,
    )


def _sm100_profile():
    device = copy(DeviceProfile.all_device_profiles["TEST_DEVICE"])
    device.name, device.vendor = "NVIDIA_SM100", "NVIDIA"
    return device


def _estimate_general(args, device=None, *, efficiency_profile=None, **kwargs):
    if device is None:
        device = DeviceProfile.all_device_profiles["ATLAS_950_486T_96G"]
    op = torch.ops.tensor_cast.mega_moe.general
    out = op(*args, **kwargs)
    assert out.shape == (*args[0].shape[:-1], args[12])
    assert out.dtype == kwargs.get("out_dtype", torch.bfloat16)
    model = AnalyticPerformanceModel(device, op_efficiency_profile=efficiency_profile)
    return model.process_op(OpInvokeInfo(op, args, kwargs, out))


@pytest.mark.parametrize(
    "scenario,device_name,dispatch_row,first_mma,second_mma",
    [
        ("bf16", "ATLAS_800_A2_376T_64G", 128, "bf16", "bf16"),
        ("bf16", "ATLAS_800_A3_752T_128G_DIE", 128, "bf16", "bf16"),
        ("bf16", "ATLAS_950_486T_96G", 128, "bf16", "bf16"),
        ("int8", "ATLAS_800_A2_376T_64G", 68, "int8", "int8"),
        ("int8", "ATLAS_800_A3_752T_128G_DIE", 68, "int8", "int8"),
        ("msd", "ATLAS_800_A3_752T_128G_DIE", 68, "int4_msd", "int4_msd"),
        ("mxfp8", "ATLAS_950_486T_96G", 66, "fp8", "fp8"),
        ("mxfp8_e5m2", "ATLAS_950_486T_96G", 66, "fp8", "fp8"),
        ("mxfp8_fp4", "ATLAS_950_486T_96G", 66, "fp8", "fp8"),
        ("mxfp4", "ATLAS_950_486T_96G", 34, "fp4", "fp8"),
        ("deep_bf16", "NVIDIA_SM100", 128, "bf16", "bf16"),
        ("deep_fp8", "NVIDIA_SM100", 68, "fp8", "fp8"),
        ("deep_fp8_fp4", "NVIDIA_SM100", 68, "fp8_fp4", "fp8_fp4"),
    ],
)
def test_general_mega_moe_vendor_formats(scenario, device_name, dispatch_row, first_mma, second_mma):
    device = _sm100_profile() if device_name == "NVIDIA_SM100" else DeviceProfile.all_device_profiles[device_name]
    peaks = {"bf16": torch.bfloat16, "int8": torch.int8, "fp8": DTYPE_FP8, "fp4": DTYPE_FP4}
    missing = {"int4_msd": 1e12, "fp8_fp4": 2e12}
    rates = {
        f"gemm{index}_mma_rate": missing[mode]
        for index, mode in enumerate((first_mma, second_mma), 1)
        if mode in missing
    }
    args = _general_args(scenario=scenario)
    stats = _estimate_general(args, device, **rates).statistics
    for phase, row_bytes, sent, received in (("dispatch", dispatch_row, 3, 2), ("combine", 64 * 2, 2, 3)):
        assert stats[f"{phase}_bytes"] == 3 * row_bytes
        assert stats[f"{phase}_sent_bytes"] == sent * row_bytes
        assert stats[f"{phase}_received_bytes"] == received * row_bytes
    for index, mode, n, k in [(1, first_mma, 64, 64), (2, second_mma, 64, 32)]:
        peak = missing[mode] if mode in missing else device.mma_ops[peaks[mode]]
        ops = 2 * 3 * n * k * (2 if mode == "int4_msd" else 1)
        assert stats[f"gemm{index}_mma_ops"] == ops
        assert stats[f"gemm{index}_mma_time_s"] == pytest.approx(ops / (peak * device.compute_efficiency), abs=0)
    if scenario == "msd":
        # Both matrices use INT32 carriers for eight INT4 values. Scales and compensation are per output channel.
        assert stats["memory_bytes"] == 2 * (2 * 64 * 2) + 4 * (8 + 2) + (64 * 64 + 64 * 32) // 2 + 2 * 64 * (8 + 4)


def test_general_mega_moe_rejects_unsupported_and_does_not_borrow_mma_rates(monkeypatch):
    def rejects(scenario, device, error, **rates):
        with pytest.raises(ValueError, match=error):
            _estimate_general(_general_args(scenario=scenario), device, **rates)

    a3 = DeviceProfile.all_device_profiles["ATLAS_800_A3_752T_128G_DIE"]
    a5 = DeviceProfile.all_device_profiles["ATLAS_950_486T_96G"]
    rejects("int8", a5, "unsupported.*ATLAS_950", gemm1_mma_rate=1e12)
    rejects("mxfp8", a3, "unsupported.*ATLAS_800_A3", gemm1_mma_rate=1e12)
    monkeypatch.setitem(a3.mma_ops, DTYPE_FP4, 1e12)
    rejects("msd", a3, "missing.*int4_msd.*GEMM1")
    monkeypatch.delitem(a5.mma_ops, DTYPE_FP8)
    rejects("mxfp4", a5, "missing.*fp8.*GEMM2")
    sm100 = _sm100_profile()
    rejects("deep_fp8_fp4", sm100, "missing.*fp8_fp4.*GEMM1")
    sm100.name = "NVIDIA_SM90"
    rejects("deep_fp8", sm100, "unsupported.*NVIDIA_SM90")


@pytest.mark.parametrize("send_only", [False, True], ids=["receive-only", "send-only"])
def test_general_mega_moe_one_way_dispatch_reverses_combine(send_only):
    if send_only:
        args = list(_general_args(scenario="deep_fp8_fp4"))
        args[9:12] = [[0, 4], [0, 0], [0, 0]]
        stats = _estimate_general(tuple(args), _sm100_profile()).statistics
        assert stats["mma_ops"] == stats["compute_time_s"] == 0
        dispatch, combine = (4 * 68, 0), (0, 4 * 128)
    else:
        args = list(_general_args(token_shape=(0,)))
        args[9:11] = [[0, 0], [0, 3]]
        stats = _estimate_general(tuple(args)).statistics
        dispatch, combine = (0, 3 * 66), (3 * 128, 0)
    for phase, (sent, received) in (("dispatch", dispatch), ("combine", combine)):
        assert stats[f"{phase}_sent_bytes"] == sent
        assert stats[f"{phase}_received_bytes"] == received
    assert stats["comm_time_s"] > 0


def test_general_mega_moe_deepgemm_fp32_output_keeps_bf16_combine():
    device = _sm100_profile()
    args = _general_args(scenario="deep_fp8")
    bf16 = _estimate_general(args, device).statistics
    fp32 = _estimate_general(args, device, out_dtype=torch.float32).statistics
    assert fp32["combine_bytes"] == bf16["combine_bytes"] == 3 * 128
    assert fp32["memory_bytes"] - bf16["memory_bytes"] == 2 * 64 * 2


def test_general_mega_moe_prequant_skips_only_dispatch_quantization():
    internal = _estimate_general(_general_args(scenario="mxfp4")).statistics
    prequant = _estimate_general(_general_args(scenario="mxfp4", dispatch_mode="prequantized")).statistics
    assert prequant["dispatch_quant_ops"] == 0 < internal["dispatch_quant_ops"]
    assert prequant["post_activation_quant_ops"] == internal["post_activation_quant_ops"] > 0
    assert prequant["dispatch_bytes"] == internal["dispatch_bytes"]
    assert prequant["memory_bytes"] == internal["memory_bytes"] - 2 * (128 - 34)
    assert prequant["compute_time_s"] < internal["compute_time_s"]


@pytest.mark.parametrize("compute_override,comm_override", [(None, None), (0.001, None), (None, 0.02)])
def test_general_mega_moe_mxfp8_roofline_and_efficiency_overrides(compute_override, comm_override):
    device = DeviceProfile.all_device_profiles["ATLAS_950_486T_96G"]
    profile = None
    if compute_override is not None or comm_override is not None:
        profile = OpEfficiencyProfile(
            device.name,
            {"tensor_cast.mega_moe.general": (compute_override, None, comm_override)},
            {},
            match="operator",
        )
    result = _estimate_general(_general_args(token_shape=(1, 2)), device, efficiency_profile=profile)
    stats = result.statistics

    # Two input tokens send four routed rows; one local expert computes the three received rows.
    mma_ops = 2 * 3 * (64 * 64 + 64 * 32)
    dispatch_quant_ops = 2 * (2 * 64 + 2)
    post_activation_quant_ops = 3 * (2 * 32 + 1)
    vector_ops = 7 * 3 * 32 + dispatch_quant_ops + post_activation_quant_ops
    compute = (mma_ops / device.mma_ops[DTYPE_FP8] + vector_ops / device.gp_ops[torch.bfloat16]) / (
        compute_override or device.compute_efficiency
    )
    # Input/output BF16, four ID/probability pairs, and only the active expert's FP8 weights and E8M0 scales.
    memory_bytes = 2 * (2 * 64 * 2) + 4 * (8 + 2) + 64 * (64 + 2 + 32 + 1)
    memory = memory_bytes / (device.memory_bandwidth_bytes_ps * device.memory_efficiency)
    # Price the two expected collectives without duplicating the device's topology policy.
    comm_model = CommAnalyticModel(device, op_efficiency=resolve_efficiencies(device, communication=comm_override))
    dispatch = torch.empty((4, 66), device="meta", dtype=torch.uint8)
    combine = torch.empty((3, 128), device="meta", dtype=torch.uint8)
    comm = (
        comm_model.all_to_all(dispatch, 0, [0, 1], [1, 2], [1, 3]).execution_time_s
        + comm_model.all_to_all(combine, 0, [0, 1], [1, 3], [1, 2]).execution_time_s
    )
    launch = device.static_cost.mma_op_cost_s if compute_override is None else 0

    assert stats["routed_tokens"] == 3
    assert stats["active_experts"] == 1
    assert stats["mma_ops"] == mma_ops
    assert stats["dispatch_quant_ops"] == dispatch_quant_ops
    assert stats["post_activation_quant_ops"] == post_activation_quant_ops
    assert stats["memory_bytes"] == memory_bytes
    assert stats["memory_access_time_s"] == pytest.approx(memory, rel=1e-9, abs=0)
    assert stats["compute_time_s"] == pytest.approx(compute, rel=1e-9, abs=0)
    assert stats["comm_time_s"] == pytest.approx(comm, rel=1e-9, abs=0)
    assert stats["static_cost_time_s"] == launch
    assert stats["is_compute_bound"] == (compute > memory)
    assert result.execution_time_s == pytest.approx(max(compute, memory) + comm + launch, rel=1e-9, abs=0)
    if compute_override is not None:
        assert stats[STAT_KEY]["compute"]["source"] == "override"
    if comm_override is not None:
        assert stats[STAT_KEY]["communication"]["source"] == "override"


def _trace_call(op, args):
    graph = make_fx(op, tracing_mode="fake")(*args)
    (node,) = [node for node in graph.graph.nodes if node.op == "call_function"]
    return node


def test_general_mega_moe_preserves_shape_only_trace():
    op = torch.ops.tensor_cast.mega_moe.general
    args = _general_args("cpu", "mxfp4", "prequantized", token_shape=(1, 2))
    node = _trace_call(op, args)
    assert node.target is op
    assert (node.meta["val"].shape, node.meta["val"].dtype) == ((1, 2, 64), torch.bfloat16)


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("ids_shape,weights_shape", [((1, 4), (1, 4)), ((2, 2), (4, 1))])
def test_general_mega_moe_rejects_mismatched_route_shapes(device, ids_shape, weights_shape):
    x, _, _, *rest = _general_args(device)
    ids = torch.empty(ids_shape, dtype=torch.int64, device=device)
    weights = torch.empty(weights_shape, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="matching token dimensions"):
        torch.ops.tensor_cast.mega_moe.general(x, ids, weights, *rest)


@pytest.mark.parametrize(
    "arg, invalid, error",
    [
        (3, lambda args: [args[3][0]], "one weight matrix"),
        (3, lambda args: [args[3][0][:, :-1]] * 2, "packing"),
        (4, lambda args: [args[4][0][..., :1]] * 2, "scale"),
        (5, lambda args: [torch.transpose(args[5][0], 0, 1), args[5][1]], "packing"),
        (7, lambda _: 2, "rank group"),
        (9, lambda _: [4], "rank group"),
        (9, lambda _: [1, 2], "splits"),
        (10, lambda _: [0, 3], "splits"),
        (11, lambda _: [1, -1], "nonnegative"),
        (16, lambda args: args[15], "unsupported"),
        (18, lambda _: None, "scale"),
    ],
)
def test_general_mega_moe_validates_metadata(arg, invalid, error):
    args = list(_general_args(scenario="mxfp4", dispatch_mode="prequantized"))
    args[arg] = invalid(args)
    with pytest.raises(ValueError, match=error):
        torch.ops.tensor_cast.mega_moe.general(*args)


@pytest.mark.parametrize("index", [3, 4, 5, 6])
def test_general_mega_moe_mxfp8_rejects_wrong_dtype_on_second_expert(index):
    args = _general_args()
    args[index][1] = torch.empty_like(args[index][1], dtype=torch.float32)
    with pytest.raises(ValueError, match="dtype"):
        torch.ops.tensor_cast.mega_moe.general(*args)


def test_moe_router_linear_fp32_logits_trace_and_bf16_cost():
    op = torch.ops.tensor_cast.moe_router_linear.default
    x = torch.tensor([[1, 1, 1], [2, 1, -2]], dtype=torch.bfloat16)
    weight = torch.tensor([[256, 1, 0], [1, -1, 2]], dtype=torch.bfloat16)
    expected = torch.tensor([[257, 2], [513, -3]], dtype=torch.float32)
    out = op(x, weight)
    torch.testing.assert_close(out, expected)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(op(x, weight), expected)

    node = _trace_call(op, (x, weight))
    assert str(node.target) == "tensor_cast.moe_router_linear.default"
    assert (node.meta["val"].shape, node.meta["val"].dtype) == (expected.shape, expected.dtype)
    props = OpInvokeInfo(op, (x, weight), {}, out).get_perf_properties()
    assert set(props.compute_ops) == {torch.bfloat16}
    assert props.compute_ops[torch.bfloat16].mma_ops == 2 * 2 * 2 * 3
    assert props.memory_read_bytes == (6 + 6) * 2
    assert props.memory_write_bytes == 4 * 4


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize(
    "x_shape,weight_shape,weight_dtype,error",
    [
        pytest.param((1, 2, 3), (2, 3), torch.bfloat16, "matrices", id="rank"),
        pytest.param((2, 3), (2, 4), torch.bfloat16, "matrices", id="width"),
        pytest.param((2, 3), (2, 3), torch.float32, "BF16", id="dtype"),
    ],
)
def test_moe_router_linear_validates_operands(device, x_shape, weight_shape, weight_dtype, error):
    x = torch.empty(x_shape, dtype=torch.bfloat16, device=device)
    weight = torch.empty(weight_shape, dtype=weight_dtype, device=device)
    with pytest.raises(ValueError, match=error):
        torch.ops.tensor_cast.moe_router_linear(x, weight)
