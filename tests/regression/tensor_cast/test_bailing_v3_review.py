# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# MindStudio is licensed under Mulan PSL v2.
# You may obtain a copy of the License at
# http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
# -------------------------------------------------------------------------

from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from tensor_cast.compilation.compile_backend import CompilerBackend
from tensor_cast.core.input_generator import _resolve_bailing_v3_kda_cache_bytes
from tensor_cast.device import TEST_DEVICE
from tensor_cast.patch_torch import patch_torch
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.runtime import Runtime
from tensor_cast.transformers.builtin_model.bailing_v3 import BailingV3KimiDeltaAttentionTensorCast


def tiny_attention(**overrides):
    attention = torch.nn.Module()
    attention.layer_idx, attention.head_dim, attention.conv_size = 0, 2, 3
    attention.num_heads, attention.no_kda_lora = 2, True
    for name in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
        setattr(attention, name, torch.nn.Linear(4, 4, bias=False, device="meta"))
    attention.b_proj = torch.nn.Linear(4, 2, bias=False, device="meta")
    attention.A_log = torch.nn.Parameter(torch.zeros(2, device="meta"))
    attention.dt_bias = torch.nn.Parameter(torch.zeros(4, device="meta"))
    for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
        setattr(attention, name, torch.nn.Conv1d(4, 4, 3, groups=4, bias=False, device="meta"))
    attention.o_proj = attention.o_norm = torch.nn.Identity()
    for name, value in overrides.items():
        setattr(attention, name, value)
    return attention


@pytest.mark.parametrize(
    "dtype,tp_size,rank,decode",
    [
        (torch.float16, 1, 0, False),
        (torch.float16, 2, 1, True),
        (torch.bfloat16, 2, 0, False),
        (torch.bfloat16, 1, 0, True),
        (torch.float32, 2, 1, False),
        (torch.float32, 2, 0, True),
    ],
)
def test_bailing_qkv_convolution_keeps_one_local_combined_boundary(dtype, tp_size, rank, decode):
    attention = tiny_attention().to(dtype)
    attention.q_proj.tp_size, attention.q_proj.tp_rank = tp_size, rank
    attention.A_log = torch.nn.Parameter(torch.empty(2 * tp_size, device="meta"))
    attention.dt_bias = torch.nn.Parameter(torch.empty(4 * tp_size, device="meta"))
    wrapper = BailingV3KimiDeltaAttentionTensorCast(attention)
    lengths = [1, 1] if decode else [2, 4]
    tokens = sum(lengths)
    hidden = torch.empty(1, tokens, 4, dtype=dtype, device="meta")
    metadata = SimpleNamespace(
        query_lens=torch.empty(2, dtype=torch.int64, device="meta"),
        query_lens_values=lengths,
        seq_lens_values=[lengths[0], lengths[1] + 3],
        is_decode_values=[decode] * 2,
    )
    cache = torch.empty(4 * (2 * 2 * 2 * 4 + 3 * 4 * 3 * dtype.itemsize), dtype=torch.uint8, device="meta")
    with patch_torch(), torch.no_grad():
        graph = make_fx(lambda x: wrapper(x, attention_meta=metadata, kv_cache_by_layers={0: cache})[0])(hidden)
    convs = [node for node in graph.graph.nodes if node.target == torch.ops.tensor_cast.linear_attn_causal_conv.default]
    markers = [
        node
        for node in graph.graph.nodes
        if node.target == torch.ops.tensor_cast.linear_attn_causal_conv_state_io.packed
    ]
    # Three independent depthwise weight sets do not imply three kernel boundaries.
    assert len(convs) == len(markers) == 1
    assert convs[0].args[0].meta["val"].shape == (1, 3 * 4, tokens)
    assert markers[0].args[0] is convs[0]
    assert markers[0].args[3:] == (1, 4, 3)


@pytest.mark.parametrize(
    "dtype,active,initial",
    [
        (torch.bfloat16, 1, 0),
        (torch.bfloat16, 2, 1),
        (torch.bfloat16, 2, 2),
        (torch.float32, 1, 1),
        (torch.float32, 2, 0),
        (torch.float32, 2, 2),
    ],
)
def test_packed_cache_decode_compilation_does_not_copy_the_state_pool(dtype, active, initial):
    measurements = []
    for capacity in (active, 64):
        torch.compiler.reset()
        wrapper = BailingV3KimiDeltaAttentionTensorCast(tiny_attention().to(dtype))
        hidden = torch.empty(1, active, 4, dtype=dtype, device="meta")
        # Recurrent FP32[2,2,2] followed by three activation-dtype[4,3] states.
        cache = torch.empty(capacity * (2 * 2 * 2 * 4 + 3 * 4 * 3 * dtype.itemsize), dtype=torch.uint8, device="meta")
        metadata = SimpleNamespace(
            query_lens=torch.empty(active, dtype=torch.int64, device="meta"),
            query_lens_values=[1] * active,
            seq_lens_values=[2] * initial + [1] * (active - initial),
            is_decode_values=[True] * active,
        )
        try:
            compiled = torch.compile(wrapper, backend=CompilerBackend(), fullgraph=True)
            with patch_torch(), torch.no_grad():
                compiled(hidden, attention_meta=metadata, kv_cache_by_layers={0: cache})
                with Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
                    output = compiled(hidden, attention_meta=metadata, kv_cache_by_layers={0: cache})[0]
            assert output.shape == hidden.shape
            infos = [event.op_invoke_info for event in runtime.event_list]
            markers = [info for info in infos if "linear_attn_causal_conv_state_io" in str(info.func)]
            assert len(markers) == 1
            assert all(info.out is None for info in markers)
            for info in markers:
                props = info.get_perf_properties()
                assert info.func == torch.ops.tensor_cast.linear_attn_causal_conv_state_io.packed
                assert props.memory_read_bytes == active * 8 + initial * 3 * 4 * 3 * dtype.itemsize
                assert props.memory_write_bytes == active * 3 * 4 * 3 * dtype.itemsize
            assert not any(info.func == torch.ops.aten.slice_scatter.default for info in infos)
            measurements.append(([info.get_perf_properties() for info in markers], runtime.total_execution_time_s()))
        finally:
            torch.compiler.reset()
    assert measurements[0][0] == measurements[1][0]
    assert measurements[0][1] == pytest.approx(measurements[1][1])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_bailing_conv_cache_retains_full_reference_kernel_history(dtype):
    attention = tiny_attention()
    wrapper = BailingV3KimiDeltaAttentionTensorCast(attention)
    capacity = 3
    # TorchShortConvolution returns history[..., -kernel_size:], not K-1.
    expected_bytes = capacity * (2 * 2 * 2 * 4 + 3 * 4 * 3 * dtype.itemsize)
    allocated = _resolve_bailing_v3_kda_cache_bytes(
        attention, SimpleNamespace(dtype=dtype), SimpleNamespace(tensor_parallel_size=1), capacity
    )
    assert allocated == expected_bytes
    recurrent, convolutions = wrapper._state_views(
        torch.empty(expected_bytes, dtype=torch.uint8, device="meta"), 2, dtype
    )
    assert recurrent.shape == (capacity, 2, 2, 2)
    assert all(state.shape == (capacity, 4, 3) for state in convolutions)


@pytest.mark.parametrize("bound", [None, 0.0, 1.0, -6.0])
def test_safe_gate_bounds_are_validated_by_the_wrapper(bound):
    with pytest.raises(ValueError, match="safe_gate"):
        BailingV3KimiDeltaAttentionTensorCast(tiny_attention(safe_gate=True, lower_bound=bound))


def test_non_safe_bounded_gate_retains_reference_formula_outside_safe_interval():
    BailingV3KimiDeltaAttentionTensorCast(tiny_attention(safe_gate=False, lower_bound=-6.0))
    g, a_log, bias = torch.randn(1, 3, 2, 2), torch.randn(2), torch.randn(4)
    result = torch.ops.tensor_cast.bailing_kda_gate(g, a_log, bias, -6.0)
    expected = -6.0 * torch.sigmoid(a_log.exp().view(-1, 1) * (g + bias.view(2, 2)))
    torch.testing.assert_close(result, expected)
