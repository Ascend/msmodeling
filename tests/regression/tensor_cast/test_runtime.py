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

import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch
from parameterized import parameterized
from torch._subclasses.fake_tensor import FakeTensorMode

from tensor_cast.compilation import get_backend
from tensor_cast.core.model_builder import build_model
from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.device import TEST_DEVICE
from tensor_cast.layers.parallel_linear import ColumnParallelLinear
from tensor_cast.performance_model import _estimate_dsa_indexer_breakdown
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel, OpBoundClassifier
from tensor_cast.performance_model.base import PerformanceModel
from tensor_cast.performance_model.bound_analyzer import BoundAnalyzer, StatsKey
from tensor_cast.performance_model.empirical import EmpiricalPerformanceModel
from tensor_cast.performance_model.memory_tracker import MemoryTracker
from tensor_cast.performance_model.op_invoke_info import get_named_args, OpInvokeInfo, Region
from tensor_cast.performance_model.profiling_database.data_source import (
    DataSourcePerformanceModel,
    QueryResult,
    QuerySource,
)
from tensor_cast.runtime import Runtime, RuntimeEvent
from tests.helpers.model_assets import vendored_model_config_path

from .test_common import (
    assert_close,
    create_attn_metadata_and_kv_cache,
    create_mla_metadata_and_kv_cache,
    get_cached_build_model,
    has_submodule_with_cls_name,
)

# Core runtime quantization zero-size assertions were moved to the unified entry in test_dtype.py.


@pytest.mark.parametrize("num_q_heads", [2, 4])
@pytest.mark.parametrize("channel_gate", [False, True])
def test_chunk_delta_rule_gqa_preserves_value_shape(num_q_heads, channel_gate):
    query = torch.empty(1, 6, num_q_heads, 8, dtype=torch.bfloat16, device="meta")
    key = torch.empty_like(query)
    value = torch.empty(1, 6, 4, 16, dtype=query.dtype, device=query.device)
    beta = torch.empty(1, 6, 4, dtype=query.dtype, device=query.device)
    gate_shape = (1, 6, 4, 8) if channel_gate else (1, 6, 4)
    gate = torch.empty(gate_shape, dtype=torch.float32, device=query.device)
    state = torch.empty(2, 4, 8, 16, dtype=torch.float32, device=query.device)

    output, final_state = torch.ops.tensor_cast.linear_attn_chunk_gated_delta_rule(
        query, key, value, beta, gate, 64, 0, 0, initial_state=state
    )

    assert output.shape == value.shape
    assert output.dtype == query.dtype
    assert output.device == query.device
    assert final_state.shape == state.shape
    assert final_state.dtype == state.dtype


@pytest.mark.parametrize(
    ("num_v_heads", "gate_heads", "message"),
    [
        (3, 3, "head counts"),
        (4, 2, "beta and g"),
    ],
)
def test_chunk_delta_rule_gqa_rejects_invalid_heads(num_v_heads, gate_heads, message):
    query = torch.empty(1, 6, 2, 8, dtype=torch.bfloat16, device="meta")
    key = torch.empty_like(query)
    value = torch.empty(1, 6, num_v_heads, 16, dtype=query.dtype, device=query.device)
    beta = torch.empty(1, 6, num_v_heads, dtype=query.dtype, device=query.device)
    gate = torch.empty(1, 6, gate_heads, dtype=torch.float32, device=query.device)
    state = torch.empty(2, num_v_heads, 8, 16, dtype=torch.float32, device=query.device)

    with pytest.raises(ValueError, match=message):
        torch.ops.tensor_cast.linear_attn_chunk_gated_delta_rule(
            query, key, value, beta, gate, 64, 0, 0, initial_state=state
        )


def test_runtime_region_v2_tracks_distinct_real_input_and_output():
    region_id = 11
    representative_input = torch.empty(1, 8, 16, device="meta")
    begin_output = torch.ops.tensor_cast._internal_mark_region_begin(representative_input, region_id)
    representative_output = begin_output[:, :4]
    end_output = torch.ops.tensor_cast._internal_mark_region_end(representative_output, region_id)
    copied_input = torch.empty(1, 12, 16, device="meta")
    copied_output = torch.ops.tensor_cast._internal_copy_region_v2(copied_input, end_output, region_id)

    runtime = Runtime(
        AnalyticPerformanceModel(TEST_DEVICE),
        TEST_DEVICE,
        memory_tracker=MemoryTracker(TEST_DEVICE),
    )
    other_runtime = Runtime(
        AnalyticPerformanceModel(TEST_DEVICE),
        TEST_DEVICE,
        memory_tracker=MemoryTracker(TEST_DEVICE),
    )
    runtime.op_invoke_infos = [
        OpInvokeInfo(
            torch.ops.tensor_cast._internal_mark_region_begin.default,
            (representative_input, region_id),
            {},
            begin_output,
        ),
        OpInvokeInfo(torch.ops.aten.slice.Tensor, (begin_output, 1, 0, 4), {}, representative_output),
        OpInvokeInfo(
            torch.ops.tensor_cast._internal_mark_region_end.default,
            (representative_output, region_id),
            {},
            end_output,
        ),
        OpInvokeInfo(
            torch.ops.tensor_cast._internal_copy_region_v2.default,
            (copied_input, end_output, region_id),
            {},
            copied_output,
        ),
    ]

    runtime.region_identity_registry = None
    runtime.repeat_op_invoke_infos()

    representative, copied = runtime.op_info_group
    assert representative.real_input_tensor is representative_input
    assert representative.real_output_tensor is end_output
    assert copied.real_input_tensor is copied_input
    assert copied.real_output_tensor is copied_output
    assert copied.real_input_tensor.shape == (1, 12, 16)
    assert copied.real_output_tensor.shape == (1, 4, 16)
    assert representative.identity_registry is runtime.region_identity_registry
    assert copied.identity_registry is runtime.region_identity_registry
    assert runtime.memory_tracker.region_identity_registry is runtime.region_identity_registry
    assert other_runtime.region_identity_registry is not runtime.region_identity_registry
    assert runtime.region_identity_registry.region_id_to_root_region_id
    assert not other_runtime.region_identity_registry.region_id_to_root_region_id
    assert runtime.memory_tracker._get_real_tensor_id(
        representative_input, copied.reference_id
    ) == runtime.memory_tracker._get_real_tensor_id(copied.real_input_tensor, 0)
    assert other_runtime.memory_tracker._get_real_tensor_id(
        representative_input, copied.reference_id
    ) != other_runtime.memory_tracker._get_real_tensor_id(copied.real_input_tensor, 0)


def test_region_identity_registry_is_required():
    tensor = torch.empty(1, device="meta")

    with pytest.raises(ValueError, match="identity_registry is required"):
        Region(None, None)
    with pytest.raises(ValueError, match="identity_registry is required"):
        Region.get_tensor_id(tensor, 0, identity_registry=None)


def test_chrome_trace_preserves_submicrosecond_durations():
    model = AnalyticPerformanceModel(TEST_DEVICE)
    runtime = Runtime(model, TEST_DEVICE)
    x = torch.empty(8, device="meta")
    op = OpInvokeInfo(torch.ops.aten.add.Tensor, (x, x), {}, x)
    runtime.event_list = [
        RuntimeEvent(op_invoke_info=op, perf_results={model.name: PerformanceModel.Result(0.2e-6)}) for _ in range(3)
    ]
    events = [event for event in runtime.get_trace_events() if event["ph"] == "X"]
    assert [event["ts"] for event in events] == pytest.approx([0.0, 0.2, 0.4])
    assert [event["dur"] for event in events] == pytest.approx([0.2, 0.2, 0.2])
    assert sum(event["dur"] for event in events) * 1e-6 == pytest.approx(runtime.total_execution_time_s()[model.name])


@pytest.mark.parametrize("dtype,width", [(torch.float8_e4m3fn, 128), (torch.float32, 1)])
@pytest.mark.parametrize("device", ["cpu", "meta", "fake"])
def test_runtime_indexer_cache_scatter(dtype, width, device):
    scatter = torch.ops.tensor_cast.indexer_cache_scatter.default
    with FakeTensorMode() if device == "fake" else nullcontext():
        place = "cpu" if device == "fake" else device
        updates = (torch.arange(4 * width, device=place).reshape(4, width) % 11 + 1).to(dtype)
        cache = updates.new_full((2, 128, width), 7)
        slots = torch.tensor([[255], [-1], [0], [-1]], device=place)
        args = (updates, cache, slots)
        if device != "cpu":
            assert scatter(*args) is None
            info = OpInvokeInfo(scatter, args, {}, None)
        else:
            with Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
                scatter(*args)
                with torch._C._DisableTorchDispatch():
                    first_payload = cache.float().clone()
                    slots[1] = 1
                scatter(*args)
            first, second = [event.op_invoke_info for event in runtime.event_list]
            assert first.cache_key != second.cache_key
            assert first.func == second.func == scatter
            info = first
            expected = torch.full((256, width), 7.0)
            expected[0], expected[-1] = updates.float()[[2, 0]].unbind()
            torch.testing.assert_close(first_payload.view_as(expected), expected)
            expected[1] = updates[1].float()
            torch.testing.assert_close(cache.view_as(expected).float(), expected)
            bandwidth = TEST_DEVICE.memory_bandwidth_bytes_ps * TEST_DEVICE.memory_efficiency
            write_times = [n * width * cache.element_size() / bandwidth for n in (2, 3)]
            durations = []
            for _ in range(2):
                events = runtime.event_list
                actual = [event.perf_results["analytic"].statistics["memory_write_time_s"] for event in events]
                assert actual == pytest.approx(write_times, abs=0)
                trace = [event for event in runtime.get_trace_events() if event["ph"] == "X"]
                assert [event["name"] for event in trace] == [str(scatter)] * 2
                durations.append([event["dur"] for event in trace])
                runtime.replay_op_invoke_infos()
            assert durations[0] == durations[1] and durations[0][0] < durations[0][1]
            wrong_dtype = cache.new_zeros(cache.shape, dtype=torch.int8)
            with pytest.raises(ValueError):
                scatter(updates, wrong_dtype, slots)
            assert torch.count_nonzero(wrong_dtype) == 0
        props = info.get_perf_properties()
        assert props.memory_read_bytes == 4 * (width * updates.element_size() + slots.element_size())
        assert props.memory_write_bytes == (2 if device == "cpu" else 4) * width * cache.element_size()
        assert props.memory_readwrite_bytes == 0


class PerfAnalysisTestMixin:
    @classmethod
    def setUpClass(cls):
        cls._model_cache = {}

    @classmethod
    def _get_model(cls, user_config: UserInputConfig):
        return get_cached_build_model(cls._model_cache, user_config)

    def setUp(self):
        self.data_source = Mock(spec=DataSourcePerformanceModel)
        self.fallback_model = Mock(spec=PerformanceModel)
        # Configure fallback to return a valid Result for M5 latency tracking
        fallback_result = Mock()
        fallback_result.execution_time_s = 1e-6
        self.fallback_model.process_op.return_value = fallback_result
        torch.compiler.reset()


class PerfAnalysisTestCase(PerfAnalysisTestMixin, unittest.TestCase):
    def _execute_attention_and_get_base_data(self, attention_args):
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            torch.ops.tensor_cast.attention(*attention_args)
        self.assertEqual(len(runtime.event_list), 1)
        analytic_result = runtime.event_list[0].perf_results.get("analytic")
        actual_execution_time = analytic_result.execution_time_s
        return actual_execution_time

    def _execute_multihead_latent_attention_and_get_base_data(self, mla_args):
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            torch.ops.tensor_cast.multihead_latent_attention(*mla_args)
        self.assertEqual(len(runtime.event_list), 1)
        analytic_result = runtime.event_list[0].perf_results.get("analytic")
        actual_execution_time = analytic_result.execution_time_s
        return actual_execution_time

    def _execute_mlapo_and_get_base_data(self, mlapo_args):
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        cache = torch.empty(0, device="meta")
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            torch.ops.tensor_cast.mlapo(*mlapo_args, cache)
        self.assertEqual(len(runtime.event_list), 1)
        analytic_result = runtime.event_list[0].perf_results.get("analytic")
        actual_execution_time = analytic_result.execution_time_s
        return actual_execution_time

    def _execute_mlapo_quant_and_get_base_data(self, mlapo_args):
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        cache = torch.empty(0, device="meta")
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            torch.ops.tensor_cast.mlapo_quant(*mlapo_args, cache)
        self.assertEqual(len(runtime.event_list), 1)
        analytic_result = runtime.event_list[0].perf_results.get("analytic")
        actual_execution_time = analytic_result.execution_time_s
        return actual_execution_time

    def test_mlapo_quant_uint8_weights_use_int8_mma_modeling(self):
        hidden_states = torch.empty((4, 6144), device="meta", dtype=torch.float16)
        cos = torch.empty((1, 4, 64), device="meta", dtype=torch.float16)
        sin = torch.empty((1, 4, 64), device="meta", dtype=torch.float16)
        q_a_proj_weight = torch.empty((2048, 3072), device="meta", dtype=torch.uint8)
        q_a_layernorm_weight = torch.empty((2048,), device="meta", dtype=torch.float16)
        q_b_proj_weight = torch.empty((1024, 1024), device="meta", dtype=torch.uint8)
        kv_a_proj_weight = torch.empty((576, 3072), device="meta", dtype=torch.uint8)
        kv_a_layernorm_weight = torch.empty((512,), device="meta", dtype=torch.float16)
        scale = torch.tensor(1.0, device="meta")
        args = (
            hidden_states,
            cos,
            sin,
            q_a_proj_weight,
            q_a_layernorm_weight,
            q_b_proj_weight,
            kv_a_proj_weight,
            kv_a_layernorm_weight,
            4,
            256,
            192,
            64,
            512,
            2048,
            scale,
            None,
            scale,
            None,
            scale,
            None,
        )
        out = torch.ops.tensor_cast.mlapo_quant(*args, torch.empty(0, device="meta"))
        op_invoke_info = OpInvokeInfo(torch.ops.tensor_cast.mlapo_quant.default, args, None, out)

        properties = op_invoke_info.get_perf_properties()
        self.assertNotIn(torch.uint8, properties.compute_ops)
        self.assertGreater(properties.compute_ops[torch.int8].mma_ops, 0)
        self.assertEqual(properties.extra_static_cost_count, 15)

        result = AnalyticPerformanceModel(TEST_DEVICE).process_op(op_invoke_info)
        self.assertGreater(result.statistics[StatsKey.MMA_OPS], 0)

    def test_mlapo_uses_extra_static_cost_modeling(self):
        hidden_states = torch.empty((4, 16), device="meta", dtype=torch.float16)
        cos = torch.empty((1, 4, 4), device="meta", dtype=torch.float16)
        sin = torch.empty((1, 4, 4), device="meta", dtype=torch.float16)
        q_a_proj_weight = torch.empty((8, 16), device="meta", dtype=torch.float16)
        q_a_layernorm_weight = torch.empty((8,), device="meta", dtype=torch.float16)
        q_b_proj_weight = torch.empty((16, 8), device="meta", dtype=torch.float16)
        kv_a_proj_weight = torch.empty((12, 16), device="meta", dtype=torch.float16)
        kv_a_layernorm_weight = torch.empty((8,), device="meta", dtype=torch.float16)
        args = (
            hidden_states,
            cos,
            sin,
            q_a_proj_weight,
            q_a_layernorm_weight,
            q_b_proj_weight,
            kv_a_proj_weight,
            kv_a_layernorm_weight,
            2,
            8,
            4,
            4,
            8,
            8,
        )
        out = torch.ops.tensor_cast.mlapo(*args, torch.empty(0, device="meta"))
        properties = OpInvokeInfo(torch.ops.tensor_cast.mlapo.default, args, None, out).get_perf_properties()

        self.assertEqual(properties.extra_static_cost_count, 15)

    def test_simple_model_eager(self):
        def func(x):
            return x + x

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            x = torch.randn([100], device="meta")
            _ = func(x)
        self.assertEqual(len(runtime.event_list), 3)

    def test_simple_model_compile(self):
        @torch.compile(backend=get_backend())
        def func(x):
            return x + x

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            x = torch.randn([100], device="meta")
            _ = func(x)
        self.assertEqual(len(runtime.event_list), 3)

    def test_runtime_closes_torch_patches(self):
        from torch import _prims_common

        original_dtype_to_type = _prims_common.dtype_to_type
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)

        with self.assertRaisesRegex(RuntimeError, "stop runtime"), Runtime(perf_model, device_profile):
            self.assertIsNot(_prims_common.dtype_to_type, original_dtype_to_type)
            raise RuntimeError("stop runtime")

        self.assertIs(_prims_common.dtype_to_type, original_dtype_to_type)

    def test_cached_compiled_forward_registers_folded_weights_in_each_runtime(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.empty((8, 8), device="meta"))

            def forward(self, x):
                return x @ (self.weight * 2)

        model = Model().eval()
        compiled = torch.compile(model, backend=get_backend(), fullgraph=True)
        x = torch.empty((2, 8), device="meta")
        device = TEST_DEVICE
        for _ in range(2):
            tracker = MemoryTracker(device)
            with Runtime(AnalyticPerformanceModel(device), device, memory_tracker=tracker), torch.no_grad():
                tracker.register_static_weight(model.weight)
                compiled(x)
            self.assertEqual(tracker.get_forward_memory_summary().request_input_bytes, x.numel() * x.element_size())

    def test_attention_dit_eager(self):
        B, S, num_heads, head_dim = 2, 256, 6, 64
        dtype = torch.float16

        q = torch.randn(B, S, num_heads, head_dim, device="meta", dtype=dtype)
        k = torch.randn(B, S, num_heads, head_dim, device="meta", dtype=dtype)
        v = torch.randn(B, S, num_heads, head_dim, device="meta", dtype=dtype)

        actual_execution_time = self._execute_attention_and_get_base_data((q, k, v, None, None, None, None, None))

        _assert_close(actual_execution_time, 6.49e-6)

    def test_attention_llm_eager(self):
        B, S, num_kv_heads, head_dim = 2, 256, 8, 64
        block_size, dtype = 128, torch.float16
        hidden_size, query_len = num_kv_heads * head_dim, 1
        total_tokens = B * query_len

        q = torch.randn(total_tokens, hidden_size, device="meta", dtype=dtype)
        max_num_blocks_per_seq = (S + block_size - 1) // block_size
        num_blocks = B * max_num_blocks_per_seq
        k = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="meta", dtype=dtype)
        v = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="meta", dtype=dtype)
        block_table = torch.empty((B, max_num_blocks_per_seq), dtype=torch.long, device="meta")
        request_total_seq_lens = torch.full((B,), S, dtype=torch.long, device="cpu")
        query_lens = torch.full((B,), query_len, dtype=torch.long, device="cpu")

        actual_execution_time = self._execute_attention_and_get_base_data(
            (q, k, v, None, block_table, None, request_total_seq_lens, query_lens)
        )

        _assert_close(actual_execution_time, 5.99e-6)

    @parameterized.expand([(4, 16, 32), (65, 8, 16), (1, 8, 8)])
    def test_gdn_separate_qk_norm(self, tokens, q_heads, v_heads):
        query = torch.empty(1, tokens, q_heads, 128, device="meta", dtype=torch.float16)
        key = torch.empty_like(query)
        value = torch.empty(1, tokens, v_heads, 128, device="meta", dtype=torch.float16)
        beta = torch.empty(1, tokens, v_heads, device="meta", dtype=torch.float16)
        g = torch.empty_like(beta, dtype=torch.float32)
        for op, args in (
            (torch.ops.tensor_cast.linear_attn_chunk_gated_delta_rule, (64, 0, 1)),
            (torch.ops.tensor_cast.linear_attn_recurrent_gated_delta_rule, (1, 1)),
        ):
            with Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime, torch.no_grad():
                op(query, key, value, beta, g, *args)
                op(query, key, value, beta, g, *args, separate_qk_norm=True)
            default, separate = [event.op_invoke_info.get_perf_properties() for event in runtime.event_list]
            self.assertEqual(default.compute_ops[query.dtype].gp_ops, 2 * tokens * v_heads * 128 * 4)
            self.assertEqual(separate.compute_ops[query.dtype].gp_ops, 2 * tokens * q_heads * 128 * 4)
            self.assertEqual(default.compute_ops[torch.float32], separate.compute_ops[torch.float32])
            self.assertEqual(default.memory_read_bytes, separate.memory_read_bytes)
            self.assertEqual(default.memory_write_bytes, separate.memory_write_bytes)

    def test_linear_attn_chunk_rule_includes_scratch_memory_and_extra_static(self):
        batch_size, seq_len, num_heads, head_dim = 1, 65, 32, 128
        query = torch.randn(batch_size, seq_len, num_heads // 2, head_dim, device="meta", dtype=torch.float16)
        key = torch.randn_like(query)
        value = torch.randn(batch_size, seq_len, num_heads, head_dim, device="meta", dtype=torch.float16)
        beta = torch.randn(batch_size, seq_len, num_heads, device="meta", dtype=torch.float16)
        g = torch.randn(batch_size, seq_len, num_heads, device="meta", dtype=torch.float32)

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out, _ = torch.ops.tensor_cast.linear_attn_chunk_gated_delta_rule(query, key, value, beta, g, 64, 0, 1)

        self.assertEqual(out.shape, value.shape)
        self.assertEqual(len(runtime.event_list), 1)
        properties = runtime.event_list[0].op_invoke_info.get_perf_properties()
        self.assertEqual(properties.memory_write_bytes, out.nbytes + 4 * batch_size * num_heads * head_dim**2)
        self.assertGreater(properties.memory_readwrite_bytes, 0)
        self.assertGreater(properties.extra_static_cost_count, 0)

        with self.assertRaisesRegex(ValueError, "beta and g head counts must match value"):
            torch.ops.tensor_cast.linear_attn_chunk_gated_delta_rule(query, key, value, beta[..., :1], g, 64, 0, 1)
        with self.assertRaisesRegex(ValueError, "equal Q/K head counts"):
            torch.ops.tensor_cast.linear_attn_chunk_gated_delta_rule(query, key[:, :, :1], value, beta, g, 64, 0, 1)
        with self.assertRaisesRegex(ValueError, "equal Q/K head dimensions"):
            torch.ops.tensor_cast.linear_attn_chunk_gated_delta_rule(query, key[..., :-1], value, beta, g, 64, 0, 1)

    def test_linear_attn_causal_conv_eager(self):
        batch_size, conv_dim, seq_len = 1, 1536, 8
        conv_kernel_size = 4
        mixed_qkv = torch.randn(batch_size, conv_dim, seq_len, device="meta", dtype=torch.float16)

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out = torch.ops.tensor_cast.linear_attn_causal_conv(mixed_qkv, conv_kernel_size)

        self.assertEqual(out.shape, (batch_size, conv_dim, seq_len))
        self.assertEqual(len(runtime.event_list), 1)
        properties = runtime.event_list[0].op_invoke_info.get_perf_properties()
        self.assertGreater(properties.memory_read_bytes, 0)
        self.assertGreater(properties.memory_write_bytes, 0)
        # linear_attn_causal_conv does NOT include state memory
        self.assertEqual(properties.memory_readwrite_bytes, 0)

    def test_linear_attn_causal_conv_update_eager(self):
        batch_size, conv_dim, seq_len = 1, 1536, 1
        conv_kernel_size = 4
        mixed_qkv = torch.randn(batch_size, conv_dim, seq_len, device="meta", dtype=torch.float16)

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out = torch.ops.tensor_cast.linear_attn_causal_conv_update(mixed_qkv, conv_kernel_size)

        self.assertEqual(out.shape, (batch_size, conv_dim, seq_len))
        self.assertEqual(len(runtime.event_list), 1)
        properties = runtime.event_list[0].op_invoke_info.get_perf_properties()
        self.assertGreater(properties.memory_read_bytes, 0)
        self.assertGreater(properties.memory_write_bytes, 0)
        # linear_attn_causal_conv_update includes state memory
        self.assertGreater(properties.memory_readwrite_bytes, 0)

    def test_linear_attn_apply_padding_mask_eager(self):
        batch_size, seq_len, hidden_size = 2, 8, 256
        hidden_states = torch.randn(batch_size, seq_len, hidden_size, device="meta", dtype=torch.float16)
        attention_mask = torch.ones(batch_size, 1, 1, seq_len, device="meta")

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out = torch.ops.tensor_cast.linear_attn_apply_padding_mask(hidden_states, attention_mask)

        self.assertEqual(out.shape, (batch_size, seq_len, hidden_size))
        self.assertEqual(len(runtime.event_list), 1)

    def test_linear_attn_fused_gdn_gating_eager(self):
        batch_size, seq_len, num_k_heads, head_k_dim = 1, 4, 16, 128
        num_v_heads = 32
        query = torch.randn(batch_size, seq_len, num_k_heads, head_k_dim, device="meta", dtype=torch.float16)
        key = torch.randn(batch_size, seq_len, num_k_heads, head_k_dim, device="meta", dtype=torch.float16)
        b = torch.randn(batch_size, seq_len, num_v_heads, device="meta", dtype=torch.float16)
        a = torch.randn(batch_size, seq_len, num_v_heads, device="meta", dtype=torch.float16)
        a_log = torch.randn(num_v_heads, device="meta", dtype=torch.float32)
        dt_bias = torch.randn(num_v_heads, device="meta", dtype=torch.float32)

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            query_out, key_out, beta, g = torch.ops.tensor_cast.linear_attn_fused_gdn_gating(
                query, key, b, a, a_log, dt_bias, num_v_heads
            )

        self.assertEqual(query_out.shape, query.shape)
        self.assertEqual(key_out.shape, key.shape)
        self.assertEqual(beta.shape, (batch_size, seq_len, num_v_heads))
        self.assertEqual(g.shape, (batch_size, seq_len, num_v_heads))
        self.assertEqual(len(runtime.event_list), 1)

    def test_linear_attn_recurrent_gated_delta_rule_eager(self):
        batch_size, seq_len, num_heads, head_dim = 1, 1, 4, 16
        query = torch.randn(batch_size, seq_len, num_heads // 2, head_dim, device="meta", dtype=torch.float16)
        key = torch.randn_like(query)
        value = torch.randn(batch_size, seq_len, num_heads, head_dim, device="meta", dtype=torch.float16)
        beta = torch.randn(batch_size, seq_len, num_heads, device="meta", dtype=torch.float16)
        g = torch.randn(batch_size, seq_len, num_heads, device="meta", dtype=torch.float32)

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out = torch.ops.tensor_cast.linear_attn_recurrent_gated_delta_rule(query, key, value, beta, g, 1, 1)

        self.assertEqual(out.shape, (batch_size, seq_len, num_heads, head_dim))
        self.assertEqual(len(runtime.event_list), 1)
        properties = runtime.event_list[0].op_invoke_info.get_perf_properties()
        # State memory read/write should be present
        self.assertGreater(properties.memory_read_bytes, 0)
        self.assertEqual(properties.memory_write_bytes, out.nbytes + 4 * batch_size * num_heads * head_dim**2)

        with self.assertRaisesRegex(ValueError, "beta and g head counts must match value"):
            torch.ops.tensor_cast.linear_attn_recurrent_gated_delta_rule(query, key, value, beta, g[..., :1], 1, 1)
        with self.assertRaisesRegex(ValueError, "positive multiple"):
            torch.ops.tensor_cast.linear_attn_recurrent_gated_delta_rule(
                query, key, value[:, :, :3], beta[..., :3], g[..., :3], 1, 1
            )

    def test_linear_attn_gated_rmsnorm_eager(self):
        batch_size, seq_len, num_heads, head_dim = 1, 8, 4, 16
        core_attn_out = torch.randn(batch_size, seq_len, num_heads, head_dim, device="meta", dtype=torch.float16)
        z = torch.randn(batch_size, seq_len, num_heads, head_dim, device="meta", dtype=torch.float16)
        weight = torch.randn(head_dim, device="meta", dtype=torch.float32)
        eps = 1e-6

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out = torch.ops.tensor_cast.linear_attn_gated_rmsnorm(core_attn_out, z, weight, eps)

        self.assertEqual(out.shape, (batch_size, seq_len, num_heads, head_dim))
        self.assertEqual(len(runtime.event_list), 1)

    def test_extra_static_cost_count_combines(self):
        p1 = OpInvokeInfo.PerformanceProperties()
        p1.extra_static_cost_count = 3
        p2 = OpInvokeInfo.PerformanceProperties()
        p2.extra_static_cost_count = 5
        p1.combine(p2)
        self.assertEqual(p1.extra_static_cost_count, 8)

    def test_qwen3_5_linear_attention_with_padding_mask(self):
        user_config = UserInputConfig(
            model_id=vendored_model_config_path("Qwen/Qwen3.5-397B-A17B"),
            tp_size=16,
            world_size=16,
            ep_size=16,
            do_compile=False,
            num_hidden_layers_override=1,
            quantize_linear_action=QuantizeLinearAction.DISABLED,
        )
        model = build_model(user_config)
        linear_attn = model.unwrap().language_model.layers[0].linear_attn
        hidden_states = torch.randn(1, 8, model.hidden_size, device="meta")
        attention_mask = torch.ones(1, 1, 1, 8, device="meta")

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out = linear_attn(hidden_states, attention_mask=attention_mask)

        self.assertEqual(out.shape, hidden_states.shape)
        op_names = {str(event.op_invoke_info.func) for event in runtime.event_list}
        self.assertIn("tensor_cast.linear_attn_apply_padding_mask.default", op_names)
        self.assertIn("tensor_cast.linear_attn_chunk_gated_delta_rule.default", op_names)

    @parameterized.expand(
        [
            (1, 2, 1, (1, 1), 0),
            (2, 2, 4, (4, 4), 3),
            (1, 1, 5, (1, 4), 3),
            (2, 2, 1, (4, 4), 3),
            (1, 2, 1, (2,), 1),
        ]
    )
    def test_qwen_gdn_state_traffic(self, tp, batch, seq, lengths, drafts):
        model = build_model(
            UserInputConfig(
                model_id=vendored_model_config_path("Qwen/Qwen3.5-397B-A17B"),
                tp_size=tp,
                world_size=tp,
                ep_size=tp,
                do_compile=False,
                num_hidden_layers_override=1,
                quantize_linear_action=QuantizeLinearAction.DISABLED,
            )
        )
        layer = model.unwrap().language_model.layers[0].linear_attn
        hidden = torch.randn(batch, seq, model.hidden_size, device="meta")
        position = torch.arange(8, 8 + batch * seq)
        position.tensor_cast_query_lens = lengths
        position.tensor_cast_is_decode = (True, True)
        position.tensor_cast_has_previous_state = True
        position.tensor_cast_num_mtp_tokens = drafts
        with Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime, torch.no_grad():
            out = layer(hidden, cache_position=position)
        self.assertEqual(out.shape, hidden.shape)
        ops = {event.op_invoke_info.func: event.op_invoke_info for event in runtime.event_list}
        recurrent = ops[torch.ops.tensor_cast.linear_attn_recurrent_gated_delta_rule.default]
        conv = ops[torch.ops.tensor_cast.linear_attn_causal_conv_update.default]
        query, _, value = recurrent.args[:3]
        state = 4 * value.size(2) * query.size(3) * value.size(3)
        base = recurrent.get_memory_access_properties()
        cost = recurrent.get_perf_properties()
        self.assertEqual(cost.memory_read_bytes - base.memory_read_bytes, 2 * state)
        self.assertEqual(cost.memory_write_bytes - base.memory_write_bytes, batch * seq * state)
        if seq == 1:
            for op in (conv, recurrent):
                options = get_named_args(op)
                self.assertEqual(options["query_lens"], [1] * batch)
                self.assertFalse(options.get("save_intermediate_states", False))
        data, kernel = conv.args[:2]
        width = data.size(1) * data.element_size()
        base = conv.get_memory_access_properties()
        cost = conv.get_perf_properties()
        self.assertEqual(cost.memory_read_bytes - base.memory_read_bytes, (kernel + 2 * (kernel - 1)) * width)
        self.assertEqual(
            cost.memory_write_bytes - base.memory_write_bytes, (2 * (kernel - 1) + batch * seq - 2) * width
        )

    def test_qwen3_5_linear_attention_uses_local_tp_heads(self):
        user_config = UserInputConfig(
            model_id=vendored_model_config_path("Qwen/Qwen3.5-397B-A17B"),
            tp_size=16,
            world_size=16,
            ep_size=16,
            do_compile=False,
            num_hidden_layers_override=1,
            quantize_linear_action=QuantizeLinearAction.DISABLED,
        )
        model = build_model(user_config)
        linear_attn = model.unwrap().language_model.layers[0].linear_attn
        hidden_states = torch.randn(1, 8, model.hidden_size, device="meta")

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out = linear_attn(hidden_states)

        self.assertEqual(out.shape, hidden_states.shape)
        self.assertEqual(getattr(linear_attn, "tensor_cast_tp_size", None), 16)
        op_names = {str(event.op_invoke_info.func) for event in runtime.event_list}
        self.assertIn("tensor_cast.linear_attn_fused_gdn_gating.default", op_names)
        self.assertIn("tensor_cast.linear_attn_chunk_gated_delta_rule.default", op_names)

        hidden_states = torch.randn(1, 1, model.hidden_size, device="meta")
        cache_position = torch.tensor([8], dtype=torch.long, device="cpu")
        cache_position.tensor_cast_query_lens = (1,)
        cache_position.tensor_cast_is_decode = (True,)
        cache_position.tensor_cast_has_previous_state = True

        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out = linear_attn(hidden_states, cache_position=cache_position)

        self.assertEqual(out.shape, hidden_states.shape)
        op_names = {str(event.op_invoke_info.func) for event in runtime.event_list}
        self.assertIn("tensor_cast.linear_attn_causal_conv_update.default", op_names)
        self.assertIn("tensor_cast.linear_attn_recurrent_gated_delta_rule.default", op_names)
        self.assertNotIn("tensor_cast.linear_attn_chunk_gated_delta_rule.default", op_names)

        decoder_layer = model.unwrap().language_model.layers[0]
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out = decoder_layer(
                hidden_states,
                position_embeddings=None,
                cache_position=cache_position,
            )

        self.assertEqual(out.shape, hidden_states.shape)
        op_names = {str(event.op_invoke_info.func) for event in runtime.event_list}
        self.assertIn("tensor_cast.linear_attn_causal_conv_update.default", op_names)
        self.assertIn("tensor_cast.linear_attn_recurrent_gated_delta_rule.default", op_names)
        self.assertNotIn("tensor_cast.linear_attn_chunk_gated_delta_rule.default", op_names)

        hidden_states = torch.randn(1, 1, model.hidden_size, device="meta")
        cache_position = torch.tensor([8], dtype=torch.long, device="cpu")
        cache_position.tensor_cast_query_lens = (1,)
        cache_position.tensor_cast_is_decode = (True,)
        cache_position.tensor_cast_has_previous_state = True
        cache_position.tensor_cast_num_mtp_tokens = 3

        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out = linear_attn(hidden_states, cache_position=cache_position)

        self.assertEqual(out.shape, hidden_states.shape)
        op_names = {str(event.op_invoke_info.func) for event in runtime.event_list}
        self.assertIn("tensor_cast.linear_attn_causal_conv_update.default", op_names)
        self.assertIn("tensor_cast.linear_attn_recurrent_gated_delta_rule.default", op_names)
        self.assertNotIn("tensor_cast.linear_attn_chunk_gated_delta_rule.default", op_names)

    def test_qwen3_next_linear_attention_uses_decomposed_ops(self):
        user_config = UserInputConfig(
            model_id="tests/assets/model_config/qwen3_next_80b_a3b",
            do_compile=False,
            num_hidden_layers_override=1,
            quantize_linear_action=QuantizeLinearAction.DISABLED,
        )
        model = build_model(user_config)
        linear_attn = model.unwrap().layers[0].linear_attn
        hidden_states = torch.randn(1, 8, model.hidden_size, device="meta", dtype=torch.bfloat16)

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out = linear_attn(hidden_states)

        self.assertEqual(out.shape, hidden_states.shape)
        op_names = {str(event.op_invoke_info.func) for event in runtime.event_list}
        self.assertIn("tensor_cast.linear_attn_causal_conv.default", op_names)
        self.assertIn("tensor_cast.linear_attn_fused_gdn_gating.default", op_names)
        self.assertIn("tensor_cast.linear_attn_chunk_gated_delta_rule.default", op_names)
        self.assertIn("tensor_cast.linear_attn_gated_rmsnorm.default", op_names)
        self.assertNotIn("tensor_cast.linear_attention.default", op_names)

        cache_position = torch.tensor([8], dtype=torch.long, device="cpu")
        cache_position.tensor_cast_has_previous_state = True
        cache_position.tensor_cast_query_lens = (1,)
        cache_position.tensor_cast_is_decode = (True,)
        hidden_states = torch.randn(1, 1, model.hidden_size, device="meta", dtype=torch.bfloat16)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out = linear_attn(hidden_states, cache_position=cache_position)

        self.assertEqual(out.shape, hidden_states.shape)
        op_names = {str(event.op_invoke_info.func) for event in runtime.event_list}
        self.assertIn("tensor_cast.linear_attn_causal_conv_update.default", op_names)
        self.assertIn("tensor_cast.linear_attn_recurrent_gated_delta_rule.default", op_names)
        self.assertNotIn("tensor_cast.linear_attn_chunk_gated_delta_rule.default", op_names)

    def test_qwen3_5_linear_attention_w8a8_reuses_quant_linear(self):
        user_config = UserInputConfig(
            model_id=vendored_model_config_path("Qwen/Qwen3.5-397B-A17B"),
            tp_size=16,
            world_size=16,
            ep_size=16,
            do_compile=False,
            num_hidden_layers_override=1,
            quantize_linear_action=QuantizeLinearAction.W8A8_STATIC,
        )
        model = build_model(user_config)
        linear_attn = model.unwrap().language_model.layers[0].linear_attn
        hidden_states = torch.randn(1, 8, model.hidden_size, device="meta")

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            out = linear_attn(hidden_states)

        self.assertEqual(out.shape, hidden_states.shape)
        op_names = {str(event.op_invoke_info.func) for event in runtime.event_list}
        self.assertIn("tensor_cast.quantize.default", op_names)
        self.assertIn("tensor_cast.static_quant_linear.default", op_names)
        self.assertIn("tensor_cast.linear_attn_chunk_gated_delta_rule.default", op_names)
        self.assertNotIn("tensor_cast.linear_attention.default", op_names)

    def test_qwen3_5_linear_attention_rejects_invalid_tp_size(self):
        user_config = UserInputConfig(
            model_id=vendored_model_config_path("Qwen/Qwen3.5-397B-A17B"),
            tp_size=32,
            world_size=32,
            ep_size=16,
            do_compile=False,
            num_hidden_layers_override=1,
            quantize_linear_action=QuantizeLinearAction.DISABLED,
        )

        with self.assertRaises(ValueError) as cm:
            build_model(user_config)

        self.assertIn("num_k_heads=16", str(cm.exception))
        self.assertIn("tp_size=32", str(cm.exception))

    def test_qwen3_5_vision_tp_defaults_to_unsharded(self):
        user_config = UserInputConfig(
            model_id="Qwen/Qwen3.5-27B",
            tp_size=2,
            world_size=2,
            do_compile=False,
            num_hidden_layers_override=1,
            quantize_linear_action=QuantizeLinearAction.DISABLED,
        )

        model = build_model(user_config)
        vision_attn = model.unwrap().visual.blocks[0].attn

        self.assertEqual(model.parallel_group_manager.vision_tp_group.world_size, 1)
        self.assertEqual(vision_attn.num_heads, 16)
        self.assertNotIsInstance(vision_attn.qkv, ColumnParallelLinear)

    def test_qwen3_5_vision_tp_can_be_enabled_explicitly(self):
        user_config = UserInputConfig(
            model_id="Qwen/Qwen3.5-27B",
            tp_size=2,
            vision_tp_size=2,
            world_size=2,
            do_compile=False,
            num_hidden_layers_override=1,
            quantize_linear_action=QuantizeLinearAction.DISABLED,
        )

        model = build_model(user_config)
        vision_attn = model.unwrap().visual.blocks[0].attn

        self.assertEqual(model.parallel_group_manager.vision_tp_group.world_size, 2)
        self.assertEqual(vision_attn.num_heads, 8)
        self.assertIsInstance(vision_attn.qkv, ColumnParallelLinear)

    def test_qwen3_5_mtp_lm_head_uses_lmhead_tp_plan(self):
        user_config = UserInputConfig(
            model_id="Qwen/Qwen3.5-27B",
            tp_size=2,
            world_size=2,
            num_mtp_tokens=1,
            do_compile=False,
            num_hidden_layers_override=1,
            quantize_linear_action=QuantizeLinearAction.DISABLED,
        )

        model = build_model(user_config)

        self.assertIsInstance(model._inner.mtp.lm_head, ColumnParallelLinear)
        self.assertEqual(model._inner.mtp.lm_head.tp_group.world_size, 2)

    @staticmethod
    def _dsa_indexer_breakdown_for_requests(query_lens, seq_lens, is_decode_values):
        total_query_tokens = sum(query_lens)
        hidden_states = torch.empty(1, total_query_tokens, 16, device="meta", dtype=torch.float16)
        qa_normed = torch.empty(1, total_query_tokens, 4, device="meta", dtype=torch.float16)
        max_cache_blocks = (max(seq_lens) + 127) // 128
        indexer_cache = torch.empty(max_cache_blocks, 128, 7, device="meta", dtype=torch.float16)
        return _estimate_dsa_indexer_breakdown(
            hidden_states,
            qa_normed,
            indexer_cache,
            num_heads=2,
            head_dim=8,
            qk_rope_head_dim=4,
            topk_limit=5,
            request_total_seq_lens=torch.tensor(seq_lens, dtype=torch.long),
            request_query_lens=torch.tensor(query_lens, dtype=torch.long),
            is_decode_values=is_decode_values,
        )

    @staticmethod
    def _dsa_indexer_op_info(query_len, seq_len, is_decode):
        cache_blocks = (seq_len + 127) // 128
        args = (
            torch.empty(query_len, 2, 8, device="meta", dtype=torch.float16),
            torch.empty(query_len, 2, device="meta", dtype=torch.float16),
            torch.empty(cache_blocks, 128, 8, device="meta", dtype=torch.float16),
            torch.empty(1, cache_blocks, device="meta", dtype=torch.int64),
            torch.tensor([seq_len], dtype=torch.long),
            5,
            torch.tensor([query_len], dtype=torch.long),
        )
        kwargs = {"is_decode_values": [is_decode]}
        out = torch.empty(query_len, 5, device="meta", dtype=torch.long)
        return OpInvokeInfo(torch.ops.tensor_cast.dsa_indexer.default, args, kwargs, out)

    def test_dsa_indexer_breakdown_helper_bf16(self):
        hidden_states = torch.randn(2, 3, 16, device="meta", dtype=torch.float16)
        qa_normed = torch.randn(2, 3, 4, device="meta", dtype=torch.float16)
        indexer_cache = torch.randn(2, 5, 7, device="meta", dtype=torch.float16)
        request_total_seq_lens = torch.tensor([3, 3], dtype=torch.long)

        breakdown = _estimate_dsa_indexer_breakdown(
            hidden_states,
            qa_normed,
            indexer_cache,
            num_heads=2,
            head_dim=8,
            qk_rope_head_dim=4,
            topk_limit=5,
            request_total_seq_lens=request_total_seq_lens,
        )
        self.assertEqual(breakdown["q_proj_mma"], 768)
        self.assertEqual(breakdown["k_proj_mma"], 1536)
        self.assertEqual(breakdown["weights_proj_mma"], 384)
        self.assertEqual(breakdown["rope_gp"], 216)
        self.assertEqual(breakdown["rotate_activation_gp"], 0)
        self.assertEqual(breakdown["act_quant_gp"], 0)
        self.assertEqual(breakdown["qk_index_mma"], 576)
        self.assertEqual(breakdown["head_relu_gp"], 0)
        self.assertEqual(breakdown["head_q_scale_mul_gp"], 0)
        self.assertEqual(breakdown["head_weight_mul_gp"], 36)
        self.assertEqual(breakdown["head_reduce_gp"], 36)
        self.assertEqual(breakdown["head_k_scale_mul_gp"], 0)
        self.assertEqual(breakdown["topk_gp"], 18)
        _assert_close(breakdown["historical_effective_read_bytes"], 252 / 0.15)
        self.assertEqual(breakdown["append_cache_write_bytes"], 84)
        self.assertEqual(breakdown["append_scale_write_bytes"], 0)
        self.assertNotIn("cache_rw_bytes", breakdown)
        self.assertNotIn("scale_cache_rw_bytes", breakdown)

    @parameterized.expand([(1,), (5,)])
    def test_dsa_indexer_tiny_prefill_uses_explicit_phase(self, query_len):
        seq_len = 40960 + query_len

        prefill = self._dsa_indexer_breakdown_for_requests([query_len], [seq_len], [False])
        decode = self._dsa_indexer_breakdown_for_requests([query_len], [seq_len], [True])

        prefill_query_units = (query_len + 3) // 4
        expected_prefill_read_bytes = prefill_query_units * seq_len * 7 * 2 / 0.90
        _assert_close(prefill["historical_effective_read_bytes"], expected_prefill_read_bytes)
        self.assertLess(prefill["historical_effective_read_bytes"], decode["historical_effective_read_bytes"])

    def test_dsa_indexer_one_token_decode_uses_explicit_phase(self):
        seq_len = 40961

        decode = self._dsa_indexer_breakdown_for_requests([1], [seq_len], [True])
        legacy = self._dsa_indexer_breakdown_for_requests([1], [seq_len], None)

        _assert_close(decode["historical_effective_read_bytes"], legacy["historical_effective_read_bytes"])

    def test_dsa_indexer_mixed_phase_accounts_each_request(self):
        mixed = self._dsa_indexer_breakdown_for_requests([5, 1], [40965, 8193], [False, True])
        prefill = self._dsa_indexer_breakdown_for_requests([5], [40965], [False])
        decode = self._dsa_indexer_breakdown_for_requests([1], [8193], [True])

        assert_close(
            self,
            mixed["historical_effective_read_bytes"],
            prefill["historical_effective_read_bytes"] + decode["historical_effective_read_bytes"],
        )

    def test_empirical_dsa_indexer_miss_preserves_explicit_prefill_phase(self):
        data_source = Mock(spec=DataSourcePerformanceModel)
        data_source.lookup.return_value = None
        perf_model = EmpiricalPerformanceModel(TEST_DEVICE, data_source)

        prefill = perf_model.process_op(self._dsa_indexer_op_info(5, 40965, False))
        decode = perf_model.process_op(self._dsa_indexer_op_info(5, 40965, True))

        self.assertEqual(prefill.statistics["shape_match_rule"], "analytic")
        self.assertEqual(decode.statistics["shape_match_rule"], "analytic")
        self.assertLess(prefill.statistics[StatsKey.MEMORY_ACCESS], decode.statistics[StatsKey.MEMORY_ACCESS])
        self.assertTrue(all(record.lookup_result is None for record in perf_model.op_records))

    def test_dsa_indexer_breakdown_helper_uses_request_total_seq_lens_for_score_length(
        self,
    ):
        hidden_states = torch.randn(2, 3, 16, device="meta", dtype=torch.float16)
        qa_normed = torch.randn(2, 3, 4, device="meta", dtype=torch.float16)
        indexer_cache = torch.randn(2, 2, 7, device="meta", dtype=torch.float16)
        request_total_seq_lens = torch.tensor([5, 5], dtype=torch.long)

        breakdown = _estimate_dsa_indexer_breakdown(
            hidden_states,
            qa_normed,
            indexer_cache,
            num_heads=2,
            head_dim=8,
            qk_rope_head_dim=4,
            topk_limit=5,
            request_total_seq_lens=request_total_seq_lens,
        )

        self.assertEqual(breakdown["qk_index_mma"], 960)
        self.assertEqual(breakdown["topk_gp"], 30)

    def test_dsa_indexer_breakdown_helper_uses_block_table_for_metadata_cache_bound(
        self,
    ):
        hidden_states = torch.randn(2, 3, 16, device="meta", dtype=torch.float16)
        qa_normed = torch.randn(2, 3, 4, device="meta", dtype=torch.float16)
        indexer_cache = torch.randn(8, 2, 7, device="meta", dtype=torch.float16)
        block_tables = torch.empty((2, 4), device="meta", dtype=torch.int64)
        request_total_seq_lens = torch.empty((2,), device="meta", dtype=torch.int64)

        breakdown = _estimate_dsa_indexer_breakdown(
            hidden_states,
            qa_normed,
            indexer_cache,
            num_heads=2,
            head_dim=8,
            qk_rope_head_dim=4,
            topk_limit=5,
            request_total_seq_lens=request_total_seq_lens,
            block_tables=block_tables,
        )

        active_cache_len = block_tables.size(1) * indexer_cache.size(1)
        expected_qk_index_mma = 2 * 2 * 3 * 2 * active_cache_len * 8
        self.assertEqual(breakdown["qk_index_mma"], expected_qk_index_mma)
        self.assertEqual(breakdown["topk_gp"], 2 * 3 * active_cache_len)

    def test_dsa_indexer_breakdown_helper_uses_request_total_seq_lens_for_cache_traffic(
        self,
    ):
        hidden_states = torch.randn(2, 3, 16, device="meta", dtype=torch.float16)
        qa_normed = torch.randn(2, 3, 4, device="meta", dtype=torch.float16)
        indexer_cache = torch.randn(2, 2, 7, device="meta", dtype=torch.float16)
        request_total_seq_lens = torch.tensor([5, 5], dtype=torch.long)

        breakdown = _estimate_dsa_indexer_breakdown(
            hidden_states,
            qa_normed,
            indexer_cache,
            num_heads=2,
            head_dim=8,
            qk_rope_head_dim=4,
            topk_limit=5,
            request_total_seq_lens=request_total_seq_lens,
            fp8_mode=True,
        )

        _assert_close(breakdown["historical_effective_read_bytes"], 540 / 0.15)
        self.assertEqual(breakdown["append_cache_write_bytes"], 84)
        self.assertEqual(breakdown["append_scale_write_bytes"], 24)
        self.assertNotIn("cache_rw_bytes", breakdown)
        self.assertNotIn("scale_cache_rw_bytes", breakdown)

    def test_dsa_indexer_breakdown_helper_fp8(self):
        hidden_states = torch.randn(2, 3, 16, device="meta", dtype=torch.float16)
        qa_normed = torch.randn(2, 3, 4, device="meta", dtype=torch.float16)
        indexer_cache = torch.empty(2, 5, 7, device="meta", dtype=torch.float8_e4m3fn)
        request_total_seq_lens = torch.tensor([3, 3], dtype=torch.long)

        breakdown = _estimate_dsa_indexer_breakdown(
            hidden_states,
            qa_normed,
            indexer_cache,
            num_heads=2,
            head_dim=8,
            qk_rope_head_dim=4,
            topk_limit=5,
            request_total_seq_lens=request_total_seq_lens,
            fp8_mode=True,
        )
        self.assertEqual(breakdown["q_proj_mma"], 768)
        self.assertEqual(breakdown["k_proj_mma"], 1536)
        self.assertEqual(breakdown["weights_proj_mma"], 384)
        self.assertEqual(breakdown["rope_gp"], 216)
        self.assertEqual(breakdown["rotate_activation_gp"], 144)
        self.assertEqual(breakdown["act_quant_gp"], 144)
        self.assertEqual(breakdown["qk_index_mma"], 576)
        self.assertEqual(breakdown["head_relu_gp"], 36)
        self.assertEqual(breakdown["head_q_scale_mul_gp"], 36)
        self.assertEqual(breakdown["head_weight_mul_gp"], 36)
        self.assertEqual(breakdown["head_reduce_gp"], 36)
        self.assertEqual(breakdown["head_k_scale_mul_gp"], 18)
        self.assertEqual(breakdown["topk_gp"], 18)
        _assert_close(breakdown["historical_effective_read_bytes"], 198 / 0.15)
        self.assertEqual(breakdown["append_cache_write_bytes"], 42)
        self.assertEqual(breakdown["append_scale_write_bytes"], 24)
        self.assertNotIn("cache_rw_bytes", breakdown)
        self.assertNotIn("scale_cache_rw_bytes", breakdown)

    def test_mlapo_eager(self):
        num_tokens = 8192
        hidden_size = 7168
        dtype = torch.float16
        num_heads = 64
        qk_head_dim = 192
        qk_rope_head_dim = 64
        qk_nope_head_dim = qk_head_dim - qk_rope_head_dim
        kv_lora_rank = 512
        q_lora_rank = 1536

        hidden_states = torch.randn(num_tokens, hidden_size, device="meta", dtype=dtype)
        cos = torch.randn(1, num_tokens, qk_rope_head_dim, device="meta", dtype=dtype)
        sin = torch.randn(1, num_tokens, qk_rope_head_dim, device="meta", dtype=dtype)
        q_a_proj_weight = torch.randn(hidden_size, q_lora_rank, device="meta", dtype=dtype)
        q_a_layernorm_weight = torch.randn(q_lora_rank, device="meta", dtype=dtype)
        q_b_proj_weight = torch.randn(q_lora_rank, num_heads * qk_head_dim, device="meta", dtype=dtype)
        kv_a_proj_weight = torch.randn(hidden_size, kv_lora_rank + qk_rope_head_dim, device="meta", dtype=dtype)
        kv_a_layernorm_weight = torch.randn(kv_lora_rank + qk_rope_head_dim, device="meta", dtype=dtype)

        actual_execution_time = self._execute_mlapo_and_get_base_data(
            (
                hidden_states,
                cos,
                sin,
                q_a_proj_weight,
                q_a_layernorm_weight,
                q_b_proj_weight,
                kv_a_proj_weight,
                kv_a_layernorm_weight,
                num_heads,
                qk_head_dim,
                qk_nope_head_dim,
                qk_rope_head_dim,
                kv_lora_rank,
                q_lora_rank,
            )
        )

        _assert_close(actual_execution_time, 2.3537e-3)

    def test_mlapo_quant(self):
        num_tokens = 8192
        hidden_size = 7168
        dtype = torch.float16
        quant_dtype = torch.int8
        num_heads = 64
        qk_head_dim = 192
        qk_rope_head_dim = 64
        qk_nope_head_dim = qk_head_dim - qk_rope_head_dim
        kv_lora_rank = 512
        q_lora_rank = 1536

        hidden_states = torch.randn(num_tokens, hidden_size, device="meta", dtype=dtype)
        cos = torch.randn(1, num_tokens, qk_rope_head_dim, device="meta", dtype=dtype)
        sin = torch.randn(1, num_tokens, qk_rope_head_dim, device="meta", dtype=dtype)
        q_a_proj_weight = torch.empty(hidden_size, q_lora_rank, device="meta", dtype=quant_dtype)
        q_a_layernorm_weight = torch.randn(q_lora_rank, device="meta", dtype=dtype)
        q_b_proj_weight = torch.empty(q_lora_rank, num_heads * qk_head_dim, device="meta", dtype=quant_dtype)
        kv_a_proj_weight = torch.empty(
            hidden_size,
            kv_lora_rank + qk_rope_head_dim,
            device="meta",
            dtype=quant_dtype,
        )
        kv_a_layernorm_weight = torch.randn(kv_lora_rank + qk_rope_head_dim, device="meta", dtype=dtype)

        q_a_proj_scale = torch.ones(q_lora_rank, device="meta")
        q_b_proj_scale = torch.ones(num_heads * qk_head_dim, device="meta")
        kv_a_proj_scale = torch.ones(kv_lora_rank + qk_rope_head_dim, device="meta")

        actual_execution_time = self._execute_mlapo_quant_and_get_base_data(
            (
                hidden_states,
                cos,
                sin,
                q_a_proj_weight,
                q_a_layernorm_weight,
                q_b_proj_weight,
                kv_a_proj_weight,
                kv_a_layernorm_weight,
                num_heads,
                qk_head_dim,
                qk_nope_head_dim,
                qk_rope_head_dim,
                kv_lora_rank,
                q_lora_rank,
                q_a_proj_scale,
                None,
                q_b_proj_scale,
                None,
                kv_a_proj_scale,
                None,
            )
        )

        _assert_close(actual_execution_time, 1.2502e-3)

    def test_moe_gating_top_k_softmax(
        self,
    ):
        """Tests the execution time of the `moe_gating_top_k_softmax` operation under AnalyticPerformanceModel.

        Given input logits and a top-k value, executes the operation and verifies that
        the analytic execution time is sufficiently close to the expected value (2.0e-6 seconds).
        """
        perf_model = AnalyticPerformanceModel(TEST_DEVICE)
        test_logits = torch.randn(1, 4, 4, device="meta", dtype=torch.float16)
        top_k = 2
        expected_shape = (*test_logits.shape[:-1], top_k)
        with (
            Runtime(perf_model, TEST_DEVICE, memory_tracker=MemoryTracker(TEST_DEVICE)) as runtime,
            torch.no_grad(),
        ):
            topk_weights, topk_indices = torch.ops.tensor_cast.moe_gating_top_k_softmax(test_logits, top_k)
            self.assertEqual(topk_weights.shape, expected_shape)
            self.assertEqual(topk_indices.shape, expected_shape)
        self.assertEqual(len(runtime.event_list), 1)
        analytic_result = runtime.event_list[0].perf_results.get("analytic")
        actual_execution_time = analytic_result.execution_time_s
        _assert_close(actual_execution_time, 2.0e-6)

    def test_mla_eager_prefill_without_context(self):
        B, S, num_heads, q_head_dim = 2, 3500, 8, 192
        block_size, dtype = 128, torch.float16
        kv_lora_rank, qk_rope_head_dim = 512, 64
        query_len = 3500
        qk_nope_head_dim = q_head_dim - qk_rope_head_dim
        total_tokens = B * query_len
        topk_limit = 1
        v_head_dim = 128

        q = torch.randn(total_tokens, num_heads, q_head_dim, device="meta", dtype=dtype)
        max_num_blocks_per_seq = (S + block_size - 1) // block_size
        num_blocks = B * max_num_blocks_per_seq
        kv_cache = torch.randn(
            num_blocks,
            block_size,
            kv_lora_rank + qk_rope_head_dim,
            dtype=dtype,
            device="meta",
        )
        request_total_seq_lens = torch.full((B,), S, dtype=torch.long, device="cpu")
        query_lens = torch.full((B,), query_len, dtype=torch.long, device="cpu")

        actual_execution_time = self._execute_multihead_latent_attention_and_get_base_data(
            (
                q,
                torch.empty(total_tokens, num_heads, qk_nope_head_dim + v_head_dim, device="meta", dtype=dtype),
                torch.empty(0, num_heads, kv_lora_rank + qk_rope_head_dim, device="meta", dtype=dtype),
                kv_cache,
                None,
                None,
                request_total_seq_lens,
                query_lens,
                v_head_dim,
                kv_lora_rank,
                topk_limit,
            )
        )

        # Core-only MLA: projection compute is billed on mla_kv_projection.
        # Add the projected KV read at the independent attention-kernel boundary.
        projected_kv_bytes = total_tokens * num_heads * (qk_nope_head_dim + v_head_dim) * 2
        bandwidth = TEST_DEVICE.memory_bandwidth_bytes_ps * TEST_DEVICE.memory_efficiency
        _assert_close(actual_execution_time, 4.728510737228394e-05 + projected_kv_bytes / bandwidth)

    def test_mla_eager_prefill_with_context(self):
        B, S, num_heads, q_head_dim = 2, 7008, 8, 192
        block_size, dtype = 128, torch.float16
        kv_lora_rank, qk_rope_head_dim = 512, 64
        query_len = 3500
        qk_nope_head_dim = q_head_dim - qk_rope_head_dim
        total_tokens = B * query_len
        topk_limit = 1
        v_head_dim = 128

        q = torch.randn(total_tokens, num_heads, q_head_dim, device="meta", dtype=dtype)
        max_num_blocks_per_seq = (S + block_size - 1) // block_size
        num_blocks = B * max_num_blocks_per_seq
        kv_cache = torch.randn(
            num_blocks,
            block_size,
            kv_lora_rank + qk_rope_head_dim,
            dtype=dtype,
            device="meta",
        )
        request_total_seq_lens = torch.full((B,), S, dtype=torch.long, device="cpu")
        query_lens = torch.full((B,), query_len, dtype=torch.long, device="cpu")

        actual_execution_time = self._execute_multihead_latent_attention_and_get_base_data(
            (
                q,
                torch.empty(total_tokens, num_heads, qk_nope_head_dim + v_head_dim, device="meta", dtype=dtype),
                torch.empty(0, num_heads, kv_lora_rank + qk_rope_head_dim, device="meta", dtype=dtype),
                kv_cache,
                None,
                None,
                request_total_seq_lens,
                query_lens,
                v_head_dim,
                kv_lora_rank,
                topk_limit,
            )
        )

        # Core-only MLA: projection compute is billed on mla_kv_projection.
        # Add the projected KV read at the independent attention-kernel boundary.
        projected_kv_bytes = total_tokens * num_heads * (qk_nope_head_dim + v_head_dim) * 2
        bandwidth = TEST_DEVICE.memory_bandwidth_bytes_ps * TEST_DEVICE.memory_efficiency
        _assert_close(actual_execution_time, 4.728510737228394e-05 + projected_kv_bytes / bandwidth)

    def test_mla_eager_decode(self):
        B, S, num_heads, q_head_dim = 16, 7008, 8, 192
        block_size, dtype = 128, torch.float16
        kv_lora_rank, qk_rope_head_dim = 512, 64
        query_len = 1
        qk_nope_head_dim = q_head_dim - qk_rope_head_dim
        total_tokens = B * query_len
        topk_limit = 1
        v_head_dim = 128

        q = torch.randn(total_tokens, num_heads, q_head_dim, device="meta", dtype=dtype)
        max_num_blocks_per_seq = (S + block_size - 1) // block_size
        num_blocks = B * max_num_blocks_per_seq
        kv_cache = torch.randn(
            num_blocks,
            block_size,
            kv_lora_rank + qk_rope_head_dim,
            dtype=dtype,
            device="meta",
        )
        request_total_seq_lens = torch.full((B,), S, dtype=torch.long, device="cpu")
        query_lens = torch.full((B,), query_len, dtype=torch.long, device="cpu")

        actual_execution_time = self._execute_multihead_latent_attention_and_get_base_data(
            (
                q,
                torch.empty(0, num_heads, qk_nope_head_dim + v_head_dim, device="meta", dtype=dtype),
                torch.empty(total_tokens, num_heads, kv_lora_rank + qk_rope_head_dim, device="meta", dtype=dtype),
                kv_cache,
                None,
                None,
                request_total_seq_lens,
                query_lens,
                v_head_dim,
                kv_lora_rank,
                topk_limit,
            )
        )

        # Core-only MLA: Q absorb and V up-projection are billed on dedicated ops.
        # Replace original Q reads with absorbed Q reads and latent output writes.
        extra_bytes = total_tokens * num_heads * (kv_lora_rank + qk_rope_head_dim + kv_lora_rank - q_head_dim) * 2
        bandwidth = TEST_DEVICE.memory_bandwidth_bytes_ps * TEST_DEVICE.memory_efficiency
        _assert_close(actual_execution_time, 6.2113847732543945e-06 + extra_bytes / bandwidth)

    def _run_test_model(self, model_id, do_compile):
        num_tokens = 100
        user_config = UserInputConfig(model_id=model_id, do_compile=do_compile, num_hidden_layers_override=2)
        model = self._get_model(user_config)
        inputs = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        attn_meta, kv_cache_by_layers, num_tokens = create_attn_metadata_and_kv_cache(model, model.model_config)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            outputs = model.forward(
                inputs,
                position_ids,
                attention_meta=attn_meta,
                kv_cache_by_layers=kv_cache_by_layers,
            )
            self.assertEqual(outputs.shape, (1, num_tokens, model.vocab_size))
        self.assertIn("tensor_cast.", runtime.table_averages())

    def _run_test_deepseek(self, model_id, do_compile):
        user_config = UserInputConfig(
            model_id=model_id,
            do_compile=do_compile,
            enable_dispatch_ffn_combine=False,
        )
        model = self._get_model(user_config)
        attn_meta, kv_cache_by_layers, num_tokens = create_mla_metadata_and_kv_cache(model, model.model_config)
        # make sure all original attention modules have been replaced
        self.assertTrue(has_submodule_with_cls_name(model, "MultiheadLatentAttentionTensorCast"))
        inputs = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            outputs = model.forward(
                inputs,
                position_ids,
                attention_meta=attn_meta,
                kv_cache_by_layers=kv_cache_by_layers,
            )
            self.assertEqual(outputs.shape, (1, num_tokens, model.vocab_size))
        result = runtime.table_averages()
        self.assertIn("tensor_cast.init_routing_v2", result)
        self.assertNotIn("tensor_cast.concat_and_cache_mla", result)
        self.assertIn("tensor_cast.apply_rope_single", result)
        self.assertIn("tensor_cast.multihead_latent_attention", result)

    @parameterized.expand(
        [
            ["Qwen/Qwen3-32B", False],
            ["Qwen/Qwen3-235B-A22B", False],
            ["zai-org/GLM-4.5", False],
        ]
    )
    def test_model(self, model_id, do_compile):
        self._run_test_model(model_id, do_compile)

    @pytest.mark.nightly
    @parameterized.expand(
        [
            ["deepseek-ai/DeepSeek-V3.1", False],
        ]
    )
    def test_deepseek(self, model_id, do_compile):
        self._run_test_deepseek(model_id, do_compile)

    def test_table_averages_default(self):
        def func(x):
            return x + 2 * x + x

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            x = torch.randn([100], device="meta")
            _ = func(x)
        result = runtime.table_averages()
        self.assertIn("analytic total", result)
        self.assertIn("analytic avg", result)
        self.assertIn("aten.randn", result)
        self.assertIn("aten.add", result)
        self.assertIn("aten.mul", result)
        self.assertIn("# of Calls", result)

    def test_table_averages_group_by_shape(self):
        def func(x, y):
            return x + 2 * x + x + y

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            x = torch.randn([10, 10], device="meta")
            y = torch.randn([10, 1], device="meta")
            _ = func(x, y)
        result = runtime.table_averages(group_by_input_shapes=True)
        self.assertIn("analytic total", result)
        self.assertIn("analytic avg", result)
        self.assertIn("Input Shapes", result)
        self.assertIn("aten.randn", result)
        self.assertIn("aten.add", result)
        self.assertIn("aten.mul", result)
        self.assertIn("# of Calls", result)

    def test_table_averages_splits_same_op_by_dominant_bound(self):
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        runtime = Runtime(perf_model, device_profile)
        x = torch.randn([10, 10], device="meta")
        op_info = OpInvokeInfo(torch.ops.aten.add.Tensor, (x, x), {}, x)
        runtime.event_list = [
            RuntimeEvent(
                op_invoke_info=op_info,
                perf_results={
                    "analytic": PerformanceModel.Result(
                        execution_time_s=2e-6,
                        statistics={
                            StatsKey.MEMORY_ACCESS: 2e-6,
                            StatsKey.COMPUTE: 1e-6,
                            StatsKey.MMA_OPS: 1e-6,
                            StatsKey.GP_OPS: 0.0,
                        },
                    )
                },
            ),
            RuntimeEvent(
                op_invoke_info=op_info,
                perf_results={
                    "analytic": PerformanceModel.Result(
                        execution_time_s=3e-6,
                        statistics={
                            StatsKey.MEMORY_ACCESS: 1e-6,
                            StatsKey.COMPUTE: 3e-6,
                            StatsKey.MMA_OPS: 3e-6,
                            StatsKey.GP_OPS: 0.0,
                        },
                    )
                },
            ),
        ]

        result = runtime.table_averages(dump_op_bound_results=True)

        self.assertIn("Bound (analytic)", result)
        self.assertIn("memory_bound", result)
        self.assertIn("compute_bound_mma", result)
        self.assertEqual(result.count("aten.add.Tensor"), 2)

    def test_table_averages_does_not_group_by_bound_by_default(self):
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        runtime = Runtime(perf_model, device_profile)
        x = torch.randn([10, 10], device="meta")
        op_info = OpInvokeInfo(torch.ops.aten.add.Tensor, (x, x), {}, x)
        runtime.event_list = [
            RuntimeEvent(
                op_invoke_info=op_info,
                perf_results={
                    "analytic": PerformanceModel.Result(
                        execution_time_s=2e-6,
                        statistics={
                            StatsKey.MEMORY_ACCESS: 2e-6,
                            StatsKey.COMPUTE: 1e-6,
                            StatsKey.MMA_OPS: 1e-6,
                            StatsKey.GP_OPS: 0.0,
                        },
                    )
                },
            ),
            RuntimeEvent(
                op_invoke_info=op_info,
                perf_results={
                    "analytic": PerformanceModel.Result(
                        execution_time_s=3e-6,
                        statistics={
                            StatsKey.MEMORY_ACCESS: 1e-6,
                            StatsKey.COMPUTE: 3e-6,
                            StatsKey.MMA_OPS: 3e-6,
                            StatsKey.GP_OPS: 0.0,
                        },
                    )
                },
            ),
        ]

        result = runtime.table_averages()

        self.assertNotIn("Bound (analytic)", result)
        self.assertNotIn("memory_bound", result)
        self.assertNotIn("compute_bound_mma", result)
        self.assertEqual(result.count("aten.add.Tensor"), 1)

    def test_table_averages_dump_op_bound_ratios(self):
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        runtime = Runtime(perf_model, device_profile)
        x = torch.randn([10, 10], device="meta")
        runtime.event_list = [
            RuntimeEvent(
                op_invoke_info=OpInvokeInfo(torch.ops.aten.mm.default, (x, x), {}, x),
                perf_results={
                    "analytic": PerformanceModel.Result(
                        execution_time_s=4e-6,
                        statistics={
                            StatsKey.MEMORY_ACCESS: 1e-6,
                            StatsKey.COMMUNICATION: 1e-6,
                            StatsKey.COMPUTE: 2e-6,
                            StatsKey.MMA_OPS: 2e-6,
                            StatsKey.GP_OPS: 0.0,
                        },
                    )
                },
            )
        ]

        result = runtime.table_averages(dump_op_bound_results=True)

        self.assertIn("analytic memory %", result)
        self.assertIn("analytic comm %", result)
        self.assertIn("analytic mma %", result)
        self.assertIn("analytic gp %", result)
        mm_lines = [line for line in result.splitlines() if "aten.mm.default" in line]
        self.assertEqual(len(mm_lines), 1)
        self.assertRegex(mm_lines[0], r"25\.00%\s+25\.00%\s+50\.00%\s+0\.00%")

    def test_table_averages_uses_compute_first_bound_semantics(self):
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        runtime = Runtime(perf_model, device_profile)
        x = torch.randn([10, 10], device="meta")
        runtime.event_list = [
            RuntimeEvent(
                op_invoke_info=OpInvokeInfo(torch.ops.aten.mm.default, (x, x), {}, x),
                perf_results={
                    "analytic": PerformanceModel.Result(
                        execution_time_s=10e-6,
                        statistics={
                            StatsKey.MEMORY_ACCESS: 5e-6,
                            StatsKey.COMMUNICATION: 1e-6,
                            StatsKey.COMPUTE: 10e-6,
                            StatsKey.MMA_OPS: 1e-6,
                            StatsKey.GP_OPS: 2e-6,
                        },
                    )
                },
            )
        ]

        result = runtime.table_averages(dump_op_bound_results=True)

        self.assertIn("compute_bound_gp", result)
        self.assertNotIn("memory_bound", result)

    def test_runtime_and_op_bound_classifier_share_bound_semantics(self):
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        runtime = Runtime(perf_model, device_profile)
        x = torch.randn([10, 10], device="meta")
        result = PerformanceModel.Result(
            execution_time_s=10e-6,
            statistics={
                StatsKey.MEMORY_ACCESS: 5e-6,
                StatsKey.COMMUNICATION: 1e-6,
                StatsKey.COMPUTE: 10e-6,
                StatsKey.MMA_OPS: 1e-6,
                StatsKey.GP_OPS: 2e-6,
            },
        )
        op_info = OpInvokeInfo(torch.ops.aten.mm.default, (x, x), {}, x)
        runtime.event_list = [RuntimeEvent(op_invoke_info=op_info, perf_results={"analytic": result})]

        table_result = runtime.table_averages(dump_op_bound_results=True)
        classifier_result = OpBoundClassifier().classify([(op_info, result)])

        self.assertIn("compute_bound_gp", table_result)
        self.assertEqual(classifier_result["memory_bound"], 0)
        self.assertEqual(classifier_result["communication_bound"], 0)
        self.assertEqual(classifier_result["compute_bound_mma"], 1e-6)
        self.assertEqual(classifier_result["compute_bound_gp"], 2e-6)

    def test_table_averages_bound_fallback_for_incomplete_estimator_fields(self):
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        runtime = Runtime(perf_model, device_profile)
        x = torch.randn([10, 10], device="meta")
        runtime.event_list = [
            RuntimeEvent(
                op_invoke_info=OpInvokeInfo(torch.ops.tensor_cast.dispatch_ffn_combine.default, (x,), {}, x),
                perf_results={
                    "analytic": PerformanceModel.Result(
                        execution_time_s=3e-6,
                        statistics={
                            StatsKey.COMPUTE: 3e-6,
                            StatsKey.MEMORY_ACCESS: 1e-6,
                            StatsKey.COMMUNICATION: 0.0,
                        },
                    )
                },
            )
        ]

        result = runtime.table_averages(dump_op_bound_results=True)

        self.assertIn("compute_bound_mma", result)
        self.assertIn("75.00%", result)

    def test_bound_analyzer_collects_flat_prefixed_stats(self):
        result = PerformanceModel.Result(
            execution_time_s=4e-6,
            statistics={
                "matmul.mma_ops_time_s": 3e-6,
                "matmul.gp_ops_time_s": 0.0,
                "all_reduce.comm_time_s": 1e-6,
            },
        )

        components = BoundAnalyzer.components(result)

        self.assertEqual(components.mma_ops_time_s, 3e-6)
        self.assertEqual(components.gp_ops_time_s, 0.0)
        self.assertEqual(components.communication_time_s, 1e-6)
        self.assertEqual(BoundAnalyzer.dominant(result), "compute_bound_mma")

    def test_bound_analyzer_collects_nested_stats(self):
        result = PerformanceModel.Result(
            execution_time_s=4.5e-6,
            statistics={
                "matmul": {
                    "mma_ops_time_s": 3e-6,
                    "gp_ops_time_s": 0.5e-6,
                },
                "all_reduce": {
                    "comm_time_s": 1e-6,
                },
            },
        )

        components = BoundAnalyzer.components(result)

        self.assertEqual(components.mma_ops_time_s, 3e-6)
        self.assertEqual(components.gp_ops_time_s, 0.5e-6)
        self.assertEqual(components.communication_time_s, 1e-6)
        self.assertEqual(BoundAnalyzer.dominant(result), "compute_bound_mma")

    def test_bound_analyzer_falls_back_compute_time_to_mma(self):
        result = PerformanceModel.Result(
            execution_time_s=3e-6,
            statistics={
                StatsKey.COMPUTE: 3e-6,
                StatsKey.MEMORY_ACCESS: 1e-6,
            },
        )

        components = BoundAnalyzer.components(result)

        self.assertEqual(components.memory_time_s, 1e-6)
        self.assertEqual(components.mma_ops_time_s, 3e-6)
        self.assertEqual(components.gp_ops_time_s, 0.0)
        self.assertEqual(BoundAnalyzer.dominant(result), "compute_bound_mma")

    def test_table_averages_bound_fallback_for_prefixed_estimator_fields(self):
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        runtime = Runtime(perf_model, device_profile)
        x = torch.randn([10, 10], device="meta")
        runtime.event_list = [
            RuntimeEvent(
                op_invoke_info=OpInvokeInfo(torch.ops.tensor_cast.matmul_all_reduce.default, (x,), {}, x),
                perf_results={
                    "analytic": PerformanceModel.Result(
                        execution_time_s=4e-6,
                        statistics={
                            "matmul.mma_ops_time_s": 3e-6,
                            "matmul.gp_ops_time_s": 0.0,
                            "all_reduce.comm_time_s": 1e-6,
                            StatsKey.MEMORY_ACCESS: 0.0,
                        },
                    )
                },
            )
        ]

        result = runtime.table_averages(dump_op_bound_results=True)

        self.assertIn("compute_bound_mma", result)
        self.assertIn("75.00%", result)

    def test_export_chrome_trace(self):
        def func(x):
            return x + 2 * x + x

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            x = torch.randn([100], device="meta")
            _ = func(x)
        with tempfile.TemporaryFile(mode="w+") as temp_file:
            runtime.export_chrome_trace(temp_file)
            temp_file.seek(0)
            content = temp_file.read()
            self.assertIn("aten.randn", content)
            self.assertIn("aten.add", content)
            self.assertIn("aten.mul", content)

    def test_export_chrome_trace_rejects_directory_and_missing_parent(self):
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            x = torch.randn([16], device="meta")
            _ = x + 1
        with tempfile.TemporaryDirectory() as tmp_dir:
            with self.assertRaisesRegex(ValueError, "must be a file, got a directory"):
                runtime.export_chrome_trace(tmp_dir)
            with self.assertRaisesRegex(ValueError, "must be a file, got a directory"):
                runtime.export_chrome_trace(tmp_dir + os.sep)
            with self.assertRaisesRegex(ValueError, "must be a file, got a directory"):
                runtime.export_chrome_trace(os.path.join(tmp_dir, "trace.json") + "/")
            missing_parent = os.path.join(tmp_dir, "missing", "trace.json")
            with self.assertRaisesRegex(ValueError, "output directory does not exist"):
                runtime.export_chrome_trace(missing_parent)

    def test_model_cost_with_noop_self_copy(self):
        x = torch.randn([16], device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile) as runtime,
            torch.no_grad(),
        ):
            torch.ops.aten.copy_.default(x, x)
        self.assertEqual(len(runtime.event_list), 1)
        self.assertEqual(runtime.total_execution_time_s()[perf_model.name], 0)
        self.assertIn("aten.copy_.default", runtime.table_averages())

    def test_model_cost_with_non_noop_copy(self):
        dst = torch.randn([16], device="meta")
        src = torch.randn([16], device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile) as runtime,
            torch.no_grad(),
        ):
            torch.ops.aten.copy_.default(dst, src)
        self.assertEqual(len(runtime.event_list), 1)
        self.assertGreater(runtime.total_execution_time_s()[perf_model.name], 0)
        self.assertIn("aten.copy_.default", runtime.table_averages())

    def test_multistream_total_execution_time_critical_path(self):
        def func(x):
            c0 = torch.ops.tensor_cast._internal_wait_and_bind.default(x, 0, [])
            a = torch.ops.aten.relu.default(c0)
            _ = torch.ops.tensor_cast._internal_record.default(a, 0)

            c1 = torch.ops.tensor_cast._internal_wait_and_bind.default(x, 1, [])
            b = torch.ops.aten.sigmoid.default(c1)
            token_b = torch.ops.tensor_cast._internal_record.default(b, 1)

            c2 = torch.ops.tensor_cast._internal_wait_and_bind.default(a, 0, [token_b])
            out = torch.ops.aten.tanh.default(c2)
            _ = torch.ops.tensor_cast._internal_record.default(out, 0)
            return out

        durations_s = {
            torch.ops.aten.relu.default: 3.0,
            torch.ops.aten.sigmoid.default: 5.0,
            torch.ops.aten.tanh.default: 2.0,
        }
        perf_model = _fixed_duration_model(durations_s)
        x = torch.randn([8, 8], device="meta")
        with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
            _ = func(x)

        # Serial sum is 10s, but critical path is 7s:
        # max(relu=3s on stream0, sigmoid=5s on stream1) + tanh=2s (depends on sigmoid).
        total_time_s = runtime.total_execution_time_s()[perf_model.name]
        _assert_close(total_time_s, 7.0)
        tracked_events = [event for event in runtime.event_list if event.op_invoke_info.func in durations_s]
        self.assertEqual(len(tracked_events), 3)
        self.assertEqual([event.stream_id for event in tracked_events], [0, 1, 0])

    def test_multistream_anchor_pair_binds_all_enclosed_ops(self):
        durations_s = {
            torch.ops.aten.relu.default: 3.0,
            torch.ops.aten.sigmoid.default: 5.0,
        }
        perf_model = _fixed_duration_model(durations_s)
        x = torch.randn([8, 8], device="meta")

        with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
            positive = torch.ops.tensor_cast._internal_wait_and_bind.default(x, 0, [])
            positive = torch.ops.aten.relu.default(positive)
            positive = torch.ops.aten.relu.default(positive)
            positive = torch.ops.aten.relu.default(positive)
            _ = torch.ops.tensor_cast._internal_record.default(positive, 0)

            negative = torch.ops.tensor_cast._internal_wait_and_bind.default(x, 1, [])
            negative = torch.ops.aten.sigmoid.default(negative)
            negative = torch.ops.aten.sigmoid.default(negative)
            negative = torch.ops.aten.sigmoid.default(negative)
            _ = torch.ops.tensor_cast._internal_record.default(negative, 1)

        self.assertEqual(
            [event.stream_id for event in runtime.event_list],
            [0, 0, 0, 1, 1, 1],
        )
        assert_close(
            self,
            runtime.total_execution_time_s()[perf_model.name],
            15.0,
        )

    def test_multistream_chrome_trace_exports_stream_ids(self):
        def func(x):
            c0 = torch.ops.tensor_cast._internal_wait_and_bind.default(x, 0, [])
            a = torch.ops.aten.relu.default(c0)
            _ = torch.ops.tensor_cast._internal_record.default(a, 0)

            c1 = torch.ops.tensor_cast._internal_wait_and_bind.default(x, 1, [])
            b = torch.ops.aten.sigmoid.default(c1)
            token_b = torch.ops.tensor_cast._internal_record.default(b, 1)

            c2 = torch.ops.tensor_cast._internal_wait_and_bind.default(a, 0, [token_b])
            return torch.ops.aten.tanh.default(c2)

        durations_s = {
            torch.ops.aten.relu.default: 3.0,
            torch.ops.aten.sigmoid.default: 5.0,
            torch.ops.aten.tanh.default: 2.0,
        }
        perf_model = _fixed_duration_model(durations_s)
        x = torch.randn([8, 8], device="meta")
        with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
            _ = func(x)

        with tempfile.TemporaryFile(mode="w+") as temp_file:
            runtime.export_chrome_trace(temp_file)
            temp_file.seek(0)
            trace = json.load(temp_file)

        events = [event for event in trace["traceEvents"] if event.get("ph") == "X"]
        op_streams = {
            event["name"]: event["tid"]
            for event in events
            if event["name"] in {"aten.relu.default", "aten.sigmoid.default", "aten.tanh.default"}
        }
        self.assertEqual(
            op_streams,
            {
                "aten.relu.default": 0,
                "aten.sigmoid.default": 1,
                "aten.tanh.default": 0,
            },
        )

    def test_multistream_anchors_do_not_inflate_memory_tracking(self):
        x = torch.randn([8, 8], device="meta")
        y = torch.ops.aten.neg.default(x)
        token = torch.empty((), dtype=torch.int64, device="meta")
        plain_runtime = Runtime([], TEST_DEVICE, memory_tracker=MemoryTracker(TEST_DEVICE))
        plain_runtime.op_info_group = [
            OpInvokeInfo(torch.ops.aten.neg.default, (x,), {}, y),
        ]
        plain_runtime.replay_op_invoke_infos()
        plain_runtime.memory_tracker.analyze()

        anchored_runtime = Runtime([], TEST_DEVICE, memory_tracker=MemoryTracker(TEST_DEVICE))
        anchored_runtime.op_info_group = [
            OpInvokeInfo(torch.ops.tensor_cast._internal_wait_and_bind.default, (x, 0, []), {}, x),
            OpInvokeInfo(torch.ops.aten.neg.default, (x,), {}, y),
            OpInvokeInfo(torch.ops.tensor_cast._internal_record.default, (y, 0), {}, token),
        ]
        anchored_runtime.replay_op_invoke_infos()
        anchored_runtime.memory_tracker.analyze()

        self.assertEqual(
            anchored_runtime.memory_tracker.peak_mem_usage(),
            plain_runtime.memory_tracker.peak_mem_usage(),
        )
        self.assertEqual(
            len(anchored_runtime.memory_tracker.get_profile()),
            len(plain_runtime.memory_tracker.get_profile()),
        )

    def test_model_cost_with_view(self):
        def func(x):
            return x.reshape(10, 10)

        x = torch.randn([100], device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(
                perf_model,
                device_profile,
            ) as runtime,
            torch.no_grad(),
        ):
            _ = func(x)
        self.assertEqual(runtime.total_execution_time_s()[perf_model.name], 0)

    def test_model_cost_with_zero_shape_matmul(self):
        def func(x, y):
            return torch.matmul(x, y)

        x = torch.randn([0, 10], device="meta")
        y = torch.randn([10, 10], device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(
                perf_model,
                device_profile,
            ) as runtime,
            torch.no_grad(),
        ):
            _ = func(x, y)
        self.assertEqual(runtime.total_execution_time_s()[perf_model.name], 0)

    def test_model_cost_with_zero_shape_batched_matmul(self):
        def func(x, y):
            return torch.matmul(x, y)

        x = torch.randn([0, 10, 10], device="meta")
        y = torch.randn([10, 10], device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(
                perf_model,
                device_profile,
            ) as runtime,
            torch.no_grad(),
        ):
            _ = func(x, y)
        self.assertEqual(runtime.total_execution_time_s()[perf_model.name], 0)

    def test_model_cost_with_zero_shape_conv1d(self):
        def func(x, y):
            return torch.nn.functional.conv1d(x, y)

        x = torch.randn([0, 3, 32], device="meta")
        y = torch.randn([16, 3, 3], device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(
                perf_model,
                device_profile,
            ) as runtime,
            torch.no_grad(),
        ):
            _ = func(x, y)
        self.assertEqual(runtime.total_execution_time_s()[perf_model.name], 0)

    def test_model_cost_with_zero_shape_conv2d(self):
        def func(x, y):
            return torch.nn.functional.conv2d(x, y)

        x = torch.randn([0, 3, 32, 32], device="meta")
        y = torch.randn([16, 3, 3, 3], device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(
                perf_model,
                device_profile,
            ) as runtime,
            torch.no_grad(),
        ):
            _ = func(x, y)
        self.assertEqual(runtime.total_execution_time_s()[perf_model.name], 0)

    def test_model_cost_with_zero_shape_conv3d(self):
        def func(x, y):
            return torch.nn.functional.conv3d(x, y)

        x = torch.randn([0, 3, 8, 32, 32], device="meta")
        y = torch.randn([16, 3, 3, 3, 3], device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(
                perf_model,
                device_profile,
            ) as runtime,
            torch.no_grad(),
        ):
            _ = func(x, y)
        self.assertEqual(runtime.total_execution_time_s()[perf_model.name], 0)

    def test_model_cost_with_zero_shape_addmm(self):
        def func(input_tensor, mat1, mat2):
            return torch.addmm(input_tensor, mat1, mat2)

        input_tensor = torch.randn([0, 10], device="meta")
        mat1 = torch.randn([0, 5], device="meta")
        mat2 = torch.randn([5, 10], device="meta")

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)

        with (
            Runtime(
                perf_model,
                device_profile,
            ) as runtime,
            torch.no_grad(),
        ):
            _ = func(input_tensor, mat1, mat2)
        self.assertEqual(runtime.total_execution_time_s()[perf_model.name], 0)

    # deprecated: migrated to test_dtype.py::test_zero_shape_static_quant_linear_keeps_shape
    def test_model_cost_with_zero_shape_static_quant_linear(self):
        def func(x, w, w_scale):
            return torch.ops.tensor_cast.static_quant_linear(
                x,
                w,
                w_scale,
                w_offset=None,
                x_scale=None,
                x_offset=None,
                bias=None,
                out_dtype=None,
            )

        x = torch.randn([0, 10], device="meta")
        w = torch.randint(0, 255, [10, 10], dtype=torch.uint8, device="meta")
        w_scale = torch.randn([10], device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(
                perf_model,
                device_profile,
            ) as runtime,
            torch.no_grad(),
        ):
            _ = func(x, w, w_scale)
        self.assertEqual(runtime.total_execution_time_s()[perf_model.name], 0)

    def test_runtime_breakdown_compute_bound(self):
        def func(x, y):
            return torch.matmul(x, y)

        x = torch.randn([1000, 1000], device="meta")
        y = torch.randn([1000, 1000], device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile) as runtime,
            torch.no_grad(),
        ):
            func(x, y)
        breakdowns = runtime.get_breakdowns()
        self.assertGreater(len(breakdowns), 0)
        self.assertTrue(any(key.endswith("OpBound") for key in breakdowns))
        for key, breakdown in breakdowns.items():
            if key.endswith("OpBound"):
                self.assertGreater(breakdown["compute_bound_mma"], 0)
                self.assertEqual(breakdown["compute_bound_gp"], 0)
                self.assertEqual(breakdown["memory_bound"], 0)
                self.assertEqual(breakdown["communication_bound"], 0)

    def test_runtime_breakdown_memory_bound(self):
        def func(x, y):
            return torch.add(x, y)

        x = torch.randn([1000, 1000], device="meta")
        y = torch.randn([1000, 1000], device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile) as runtime,
            torch.no_grad(),
        ):
            func(x, y)
        breakdowns = runtime.get_breakdowns()
        self.assertGreater(len(breakdowns), 0)
        self.assertTrue(any(key.endswith("OpBound") for key in breakdowns))
        for key, breakdown in breakdowns.items():
            if key.endswith("OpBound"):
                self.assertEqual(breakdown["compute_bound_mma"], 0)
                self.assertEqual(breakdown["compute_bound_gp"], 0)
                self.assertGreater(breakdown["memory_bound"], 0)
                self.assertEqual(breakdown["communication_bound"], 0)

    def test_runtime_breakdown_comm_bound(self):
        def func(x):
            return torch.ops.tensor_cast.all_reduce(x, 0, [0, 1])

        x = torch.randn([1000, 1000], device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile) as runtime,
            torch.no_grad(),
        ):
            func(x)
        breakdowns = runtime.get_breakdowns()
        self.assertGreater(len(breakdowns), 0)
        self.assertTrue(any(key.endswith("OpBound") for key in breakdowns))
        for key, breakdown in breakdowns.items():
            if key.endswith("OpBound"):
                self.assertEqual(breakdown["compute_bound_mma"], 0)
                self.assertEqual(breakdown["compute_bound_gp"], 0)
                self.assertEqual(breakdown["memory_bound"], 0)
                self.assertGreater(breakdown["communication_bound"], 0)

    def test_empirical_model_torch_op(self):
        def func(x, y):
            return torch.matmul(x, y)

        x = torch.randn([100, 100], device="meta")
        y = torch.randn([100, 100], device="meta")
        device_profile = TEST_DEVICE

        # Configure mock data source to return a result
        query_result = Mock(spec=QueryResult)
        query_result.latency_us = 100.0
        query_result.confidence = 0.95
        query_result.source = QuerySource.MEASURED
        query_result.details = {"kernel_type": "MatMulV2"}
        query_result.shape_debug_statistics.return_value = {}
        self.data_source.lookup.return_value = query_result

        perf_model = EmpiricalPerformanceModel(device_profile, self.data_source, self.fallback_model)
        with (
            Runtime(perf_model, device_profile) as runtime,
            torch.no_grad(),
        ):
            func(x, y)
        total_time_s = runtime.total_execution_time_s()[perf_model.name]
        self.assertGreater(total_time_s, 0)
        result = runtime.table_averages()
        self.assertIn("aten.mm.default", result)

    def test_empirical_model_torch_op_view(self):
        def func(x):
            return x.reshape(10, 10)

        x = torch.randn([100], device="meta")
        device_profile = TEST_DEVICE

        # Configure mock data source to return None (cache miss) to use fallback
        self.data_source.lookup.return_value = None

        # Configure fallback model to return a result with execution_time_s = 0
        fallback_result = Mock()
        fallback_result.execution_time_s = 0
        self.fallback_model.process_op.return_value = fallback_result

        perf_model = EmpiricalPerformanceModel(device_profile, self.data_source, self.fallback_model)
        with (
            Runtime(perf_model, device_profile) as runtime,
            torch.no_grad(),
        ):
            func(x)
        total_time_s = runtime.total_execution_time_s()[perf_model.name]
        self.assertEqual(total_time_s, 0)
        result = runtime.table_averages()
        self.assertIn("aten.view.default", result)

    def test_empirical_model_tensorcast_op(self):
        # test tensor_cast.quantize
        def func(x, scale):
            return torch.ops.tensor_cast.quantize(x, scale, None, torch.int8)

        x = torch.randn([100, 100], device="meta")
        scale = torch.tensor(0.1, device="meta")
        device_profile = TEST_DEVICE

        # Configure mock data source to return a result
        query_result = Mock(spec=QueryResult)
        query_result.latency_us = 50.0
        query_result.confidence = 0.95
        query_result.source = QuerySource.MEASURED
        query_result.details = {"kernel_type": "AscendQuantV2"}
        query_result.shape_debug_statistics.return_value = {}
        self.data_source.lookup.return_value = query_result

        perf_model = EmpiricalPerformanceModel(device_profile, self.data_source, self.fallback_model)
        with (
            Runtime(perf_model, device_profile) as runtime,
            torch.no_grad(),
        ):
            func(x, scale)
        total_time_s = runtime.total_execution_time_s()[perf_model.name]
        self.assertGreater(total_time_s, 0)
        result = runtime.table_averages()
        self.assertIn("tensor_cast.quantize.default", result)


@pytest.mark.nightly
class PerfAnalysisNightlyTestCase(PerfAnalysisTestMixin, unittest.TestCase):
    @parameterized.expand(
        [
            ["Qwen/Qwen3-32B"],
            ["Qwen/Qwen3-235B-A22B"],
            ["zai-org/GLM-4.5"],
        ]
    )
    def test_model(self, model_id):
        PerfAnalysisTestCase._run_test_model(self, model_id, True)

    @parameterized.expand(
        [
            ["deepseek-ai/DeepSeek-V3.1"],
            ["moonshotai/Kimi-K2-Base"],
        ]
    )
    def test_deepseek(self, model_id):
        PerfAnalysisTestCase._run_test_deepseek(self, model_id, True)


def _assert_close(value1, value2, rtol=0.01):
    assert abs(value1 - value2) / max(value1, 1e-12) <= rtol, f"{value1} vs. {value2}"


def _fixed_duration_model(durations_s):
    perf_model = Mock(spec=PerformanceModel, record_op_efficiency=False)
    perf_model.name = "fixed"
    perf_model.device_profile = TEST_DEVICE
    perf_model.cache_key_for.side_effect = lambda op: op.cache_key
    perf_model.get_classifiers.return_value = []
    perf_model.process_op.side_effect = lambda op: PerformanceModel.Result(
        execution_time_s=durations_s.get(op.func, 0.0)
    )
    return perf_model


def test_shared_expert_lane_markers_are_transparent():
    """Markers must not create events, change the binding stream, or be counted."""
    durations_s = {torch.ops.aten.relu.default: 2.0}
    perf_model = _fixed_duration_model(durations_s)
    x = torch.randn([8, 8], device="meta")

    with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
        c0 = torch.ops.tensor_cast._internal_wait_and_bind.default(x, 0, [])
        marked = torch.ops.tensor_cast._internal_mark_lane_begin.default(c0, "shared_expert")
        out = torch.ops.aten.relu.default(marked)
        marked_out = torch.ops.tensor_cast._internal_mark_lane_end.default(out, "shared_expert")
        _ = torch.ops.tensor_cast._internal_record.default(marked_out, 0)

    assert [event.op_invoke_info.func for event in runtime.event_list] == [torch.ops.aten.relu.default]
    assert runtime.event_list[0].stream_id == 0
    assert "internal_mark_lane" not in runtime.table_averages()


def test_shared_expert_lane_stage_runs_on_its_stream():
    durations_s = {torch.ops.aten.relu.default: 3.0, torch.ops.aten.sigmoid.default: 5.0}
    perf_model = _fixed_duration_model(durations_s)
    x = torch.randn([8, 8], device="meta")

    def func(t):
        routed = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        routed = torch.ops.aten.relu.default(routed)
        _ = torch.ops.tensor_cast._internal_record.default(routed, 0)

        lane = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 2, [])
        lane = torch.ops.aten.sigmoid.default(lane)
        _ = torch.ops.tensor_cast._internal_record.default(lane, 2, "shared_expert:gate_up:anchor")
        return routed, lane

    with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
        func(x)

    assert [event.stream_id for event in runtime.event_list] == [0, 2]
    _assert_close(runtime.total_execution_time_s()[perf_model.name], 5.0)


def test_shared_expert_spill_absorbs_stage_residual():
    """Stream 0 waits from the moment it goes idle until the stage finishes."""
    durations_s = {torch.ops.aten.relu.default: 3.0, torch.ops.aten.sigmoid.default: 5.0}
    perf_model = _fixed_duration_model(durations_s)
    x = torch.randn([8, 8], device="meta")

    def func(t):
        routed = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        routed = torch.ops.aten.relu.default(routed)  # 3s on stream 0
        anchor = torch.ops.tensor_cast._internal_record.default(routed, 0)

        lane = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 2, [anchor])
        lane = torch.ops.aten.sigmoid.default(lane)  # 5s on stream 2 (3..8s)
        _ = torch.ops.tensor_cast._internal_record.default(lane, 2, "tag")

        spill_wait = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        spill = torch.ops.tensor_cast._internal_spill.default(spill_wait, "shared_expert:gate_up", "tag")
        _ = torch.ops.tensor_cast._internal_record.default(spill, 0)
        return routed, lane, spill

    with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
        func(x)

    events = [event for event in runtime.get_trace_events() if event.get("ph") == "X"]
    spills = [event for event in events if event["name"] == "shared_expert.spill[gate_up]"]
    assert len(spills) == 1
    # stream 0 goes idle at 3s, the stage finishes at 8s -> the wait is the 5s residual.
    _assert_close(spills[0]["ts"], 3e6)
    _assert_close(spills[0]["dur"], 5e6)
    _assert_close(runtime.total_execution_time_s()[perf_model.name], 8.0)


def test_shared_expert_spill_hidden_when_stage_fits():
    durations_s = {torch.ops.aten.relu.default: 5.0, torch.ops.aten.sigmoid.default: 1.0}
    perf_model = _fixed_duration_model(durations_s)
    x = torch.randn([8, 8], device="meta")

    def func(t):
        c0 = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        lane = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 2, [])
        lane = torch.ops.aten.sigmoid.default(lane)  # 0..1s on stream 2
        _ = torch.ops.tensor_cast._internal_record.default(lane, 2, "tag")
        routed = torch.ops.aten.relu.default(c0)  # 5s on stream 0
        spill_wait = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        spill = torch.ops.tensor_cast._internal_spill.default(spill_wait, "shared_expert:prep", "tag")
        _ = torch.ops.tensor_cast._internal_record.default(spill, 0)
        return routed, lane, spill

    with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
        func(x)

    events = [event for event in runtime.get_trace_events() if event.get("ph") == "X"]
    assert not [event for event in events if event["name"].startswith("shared_expert.spill")]
    assert "internal_spill" not in runtime.table_averages()
    _assert_close(runtime.total_execution_time_s()[perf_model.name], 5.0)


def test_shared_expert_spill_resolves_a_forward_referenced_stage_token():
    """The real lowering order: the spill runs before the stage record it waits on."""
    durations_s = {torch.ops.aten.relu.default: 3.0, torch.ops.aten.sigmoid.default: 5.0}
    perf_model = _fixed_duration_model(durations_s)
    x = torch.randn([8, 8], device="meta")

    def func(t):
        routed = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        routed = torch.ops.aten.relu.default(routed)  # 0..3s on stream 0
        anchor = torch.ops.tensor_cast._internal_record.default(routed, 0)

        # The spill sits at the window boundary, *before* the stage publishes its tag.
        spill_wait = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        spill = torch.ops.tensor_cast._internal_spill.default(spill_wait, "shared_expert:gate_up", "stage-tag")
        _ = torch.ops.tensor_cast._internal_record.default(spill, 0)

        lane = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 2, [anchor])
        lane = torch.ops.aten.sigmoid.default(lane)  # 3..8s on stream 2
        _ = torch.ops.tensor_cast._internal_record.default(lane, 2, "stage-tag")
        return routed, lane, spill

    with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
        func(x)

    events = [event for event in runtime.get_trace_events() if event.get("ph") == "X"]
    spill_blocks = [event for event in events if event["name"] == "shared_expert.spill[gate_up]"]
    assert len(spill_blocks) == 1
    # Stream 0 goes idle at 3s and the stage ends at 8s, so the wait is 5s.
    _assert_close(spill_blocks[0]["ts"], 3e6)
    _assert_close(spill_blocks[0]["dur"], 5e6)
    _assert_close(runtime.total_execution_time_s()[perf_model.name], 8.0)

    metrics = runtime.lane_metrics["gate_up"]
    _assert_close(metrics["delay"], 5.0)
    assert metrics["overrun"] == max(0.0, metrics["t_stage"])


def test_shared_expert_spills_propagate_across_rounds():
    """Two forward-referenced spills: the later one depends on the earlier residual."""
    durations_s = {
        torch.ops.aten.relu.default: 3.0,
        torch.ops.aten.sigmoid.default: 5.0,
        torch.ops.aten.tanh.default: 2.0,
    }
    perf_model = _fixed_duration_model(durations_s)
    x = torch.randn([8, 8], device="meta")

    def func(t):
        routed = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        routed = torch.ops.aten.relu.default(routed)  # 0..3s
        anchor1 = torch.ops.tensor_cast._internal_record.default(routed, 0)

        spill1_wait = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        spill1 = torch.ops.tensor_cast._internal_spill.default(spill1_wait, "shared_expert:gate_up", "tag1")
        spill1_done = torch.ops.tensor_cast._internal_record.default(spill1, 0)
        # The second stage starts once stream 0 got past spill1, so its residual can only
        # be resolved after the first one is known.
        anchor2 = torch.ops.tensor_cast._internal_record.default(spill1_done, 0)
        spill2_wait = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        spill2 = torch.ops.tensor_cast._internal_spill.default(spill2_wait, "shared_expert:down", "tag2")
        _ = torch.ops.tensor_cast._internal_record.default(spill2, 0)

        lane1 = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 2, [anchor1])
        lane1 = torch.ops.aten.sigmoid.default(lane1)  # 3..8s on stream 2
        _ = torch.ops.tensor_cast._internal_record.default(lane1, 2, "tag1")

        lane2 = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 2, [anchor2])
        lane2 = torch.ops.aten.tanh.default(lane2)  # max(8s, anchor2) .. +2s
        _ = torch.ops.tensor_cast._internal_record.default(lane2, 2, "tag2")
        return routed, lane1, lane2

    with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
        func(x)

    events = [event for event in runtime.get_trace_events() if event.get("ph") == "X"]
    spills = {event["name"]: event for event in events if event["name"].startswith("shared_expert.spill")}
    assert set(spills) == {"shared_expert.spill[gate_up]", "shared_expert.spill[down]"}
    # First residual: stream 0 idle at 3s, stage 1 ends at 8s -> 5s.
    _assert_close(spills["shared_expert.spill[gate_up]"]["ts"], 3e6)
    _assert_close(spills["shared_expert.spill[gate_up]"]["dur"], 5e6)
    # The second spill only starts after the first one, so its residual (stage 2 ends at
    # 10s) can only be resolved in a later round than the first.
    _assert_close(spills["shared_expert.spill[down]"]["ts"], 8e6)
    _assert_close(spills["shared_expert.spill[down]"]["dur"], 2e6)
    assert runtime.lane_metrics["gate_up"]["delay"] > 0
    assert runtime.lane_metrics["down"]["delay"] > 0
    _assert_close(runtime.total_execution_time_s()[perf_model.name], 10.0)


def test_shared_expert_spill_feedback_loop_raises():
    """A spill tag fed by the spill's own output diverges; the resolver must fail loudly.

    The lane stage consumes the spill output, so the tag it publishes can only be
    resolved after the spill duration is known: every fixed-point round pushes the
    wait further out (+100s per round here). After the round cap the wait (800s)
    exceeds the serial total of all non-spill ops (101s), which cannot happen for a
    legal wait graph; the resolver must raise instead of emitting a poisoned
    timeline (issue #659: ~1e12 ms TPOT/TTFT with throughput 0).
    """
    durations_s = {
        torch.ops.aten.relu.default: 1.0,  # routed work on stream 0
        torch.ops.aten.sigmoid.default: 100.0,  # lane stage gated on the spill output
    }
    perf_model = _fixed_duration_model(durations_s)
    x = torch.randn([8, 8], device="meta")

    def func(t):
        routed = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        routed = torch.ops.aten.relu.default(routed)  # 0..1s
        _ = torch.ops.tensor_cast._internal_record.default(routed, 0)

        spill_wait = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        spill = torch.ops.tensor_cast._internal_spill.default(spill_wait, "shared_expert:gate_up", "loop-tag")
        spill_done = torch.ops.tensor_cast._internal_record.default(spill, 0)
        gate = torch.ops.tensor_cast._internal_record.default(spill_done, 0, "after-spill")

        lane = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 2, [gate])
        lane = torch.ops.aten.sigmoid.default(lane)
        _ = torch.ops.tensor_cast._internal_record.default(lane, 2, "loop-tag")
        return routed, lane, spill

    with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
        func(x)

    with pytest.raises(ValueError, match="multistream_overlap_shared_expert"):
        runtime.total_execution_time_s()


def test_shared_expert_spill_pairs_with_own_replay_stage_token():
    """Layer reuse: the k-th spill of a tag must wait on the k-th record, not the last.

    Replaying the same lane graph once per layer (the default layer-reuse mode) publishes
    the *same* stage tag on every replay. Before issue #675 the resolver kept only the
    last record per tag, so every spill — including layer 1's — waited on the final
    layer's stage; the bogus waits fed back into the timeline and the fixed point
    diverged (~1e12 ms on Ling-3.0-flash-VL). Each spill must pair with the record of
    its own replay, which keeps every wait bounded by its own layer.
    """
    durations_s = {
        torch.ops.aten.relu.default: 3.0,  # routed work on stream 0
        torch.ops.aten.sigmoid.default: 5.0,  # lane stage on stream 2
    }
    perf_model = _fixed_duration_model(durations_s)
    x = torch.randn([8, 8], device="meta")

    def layer(t):
        routed = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        routed = torch.ops.aten.relu.default(routed)  # routed window on stream 0
        anchor = torch.ops.tensor_cast._internal_record.default(routed, 0)

        spill_wait = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        spill = torch.ops.tensor_cast._internal_spill.default(spill_wait, "shared_expert:gate_up", "stage-tag")
        _ = torch.ops.tensor_cast._internal_record.default(spill, 0)

        lane = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 2, [anchor])
        lane = torch.ops.aten.sigmoid.default(lane)
        _ = torch.ops.tensor_cast._internal_record.default(lane, 2, "stage-tag")
        return routed, lane, spill

    with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
        for _ in range(3):
            layer(x)

    events = [event for event in runtime.get_trace_events() if event.get("ph") == "X"]
    spill_blocks = [event for event in events if event["name"] == "shared_expert.spill[gate_up]"]
    assert len(spill_blocks) == 3
    # Per replay: routed 3s -> spill starts; the lane stage (gated on this replay's
    # anchor) ends 5s later. Layer k starts at 8s * (k - 1) on stream 0 because the
    # previous spill blocked it, so the three waits are all 5s.
    for block in spill_blocks:
        _assert_close(block["dur"], 5e6)
    _assert_close(spill_blocks[0]["ts"], 3e6)
    _assert_close(spill_blocks[1]["ts"], 11e6)
    _assert_close(spill_blocks[2]["ts"], 19e6)
    # No cross-layer wait: the total is the three serialized layers, not a divergence.
    _assert_close(runtime.total_execution_time_s()[perf_model.name], 24.0)


def test_shared_expert_spill_tag_state_resets_across_replay():
    """A Runtime instance replayed twice must not carry stale tag->event state.

    ``replay_flat_op_invoke_infos`` clears ``event_list`` and re-replays the same
    invocations (the frozen-workload / workload-cache path). The pre-fix tag map
    kept event indices from earlier rounds, so a replay's spill resolved against
    positions of a *previous* event list. The token-id keyed map was self-healing
    here (fresh tensors get fresh ids), the event-index keyed map is not — it must
    be reset with the event list itself (issue #675 review finding).
    """
    durations_s = {
        torch.ops.aten.relu.default: 3.0,  # routed window on stream 0
        torch.ops.aten.sigmoid.default: 5.0,  # lane stage on stream 2
    }
    perf_model = _fixed_duration_model(durations_s)
    x = torch.randn([8, 8], device="meta")

    def layer(t):
        routed = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        routed = torch.ops.aten.relu.default(routed)
        anchor = torch.ops.tensor_cast._internal_record.default(routed, 0)
        spill_wait = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        spill = torch.ops.tensor_cast._internal_spill.default(spill_wait, "shared_expert:gate_up", "stage-tag")
        _ = torch.ops.tensor_cast._internal_record.default(spill, 0)
        lane = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 2, [anchor])
        lane = torch.ops.aten.sigmoid.default(lane)
        _ = torch.ops.tensor_cast._internal_record.default(lane, 2, "stage-tag")
        return routed, lane, spill

    with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
        layer(x)
    # __exit__ has run repeat + replay once: op_info_group is built and the
    # first timeline exists. Re-replaying the same flattened invocations is
    # the frozen-workload / workload-cache path.
    invocations = runtime._iter_flat_invocations()
    assert invocations, "expected flattened invocations after the runtime context"

    runtime.replay_flat_op_invoke_infos(invocations)
    first_replay_total = runtime.total_execution_time_s()[perf_model.name]
    # The tag state must not grow across replays: one record per tag per round.
    assert all(len(indices) == 1 for indices in runtime._tag_record_events.values())
    runtime.replay_flat_op_invoke_infos(invocations)
    second_replay_total = runtime.total_execution_time_s()[perf_model.name]
    assert all(len(indices) == 1 for indices in runtime._tag_record_events.values())

    # Both replays see the identical program; the totals must match exactly.
    _assert_close(second_replay_total, first_replay_total)
    # And the replayed program is one layer: routed 3s window, lane 3..8s, spill 3..8s.
    _assert_close(second_replay_total, 8.0)


def test_tag_occurrence_ready_s_unmatched_spill_has_no_wait_target():
    """An occurrence beyond the recorded ones resolves to 0.0, never clamps to the last.

    Clamping out-of-range occurrences onto the last record re-introduces the
    cross-replay pairing that diverged #675: when a spill outlives its record
    (e.g. the record was DCE'd while the spill survived), the unmatched spill has
    no wait target and must not wait on the last replay's record.
    """
    perf_model = _fixed_duration_model({})
    with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
        pass
    runtime._tag_record_events["stage-tag"] = [1, 2]

    # In-range occurrences pair with their own record's event end.
    assert runtime._tag_occurrence_ready_s("stage-tag", 0, [0.0, 5.0, 9.0]) == 5.0
    assert runtime._tag_occurrence_ready_s("stage-tag", 1, [0.0, 5.0, 9.0]) == 9.0
    # Out of range: no matching record -> no wait (0.0), NOT the last record's end.
    assert runtime._tag_occurrence_ready_s("stage-tag", 2, [0.0, 5.0, 9.0]) == 0.0
    assert runtime._tag_occurrence_ready_s("stage-tag", 99, [0.0, 5.0, 9.0]) == 0.0
    # Unknown or empty tags stay 0.0 as well.
    assert runtime._tag_occurrence_ready_s("missing-tag", 0, [0.0, 5.0, 9.0]) == 0.0
    assert runtime._tag_occurrence_ready_s("", 0, [0.0, 5.0, 9.0]) == 0.0


def test_shared_expert_lane_name_in_trace():
    durations_s = {torch.ops.aten.sigmoid.default: 1.0}
    perf_model = _fixed_duration_model(durations_s)
    x = torch.randn([8, 8], device="meta")

    with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
        lane = torch.ops.tensor_cast._internal_wait_and_bind.default(x, 2, [])
        lane = torch.ops.tensor_cast._internal_mark_lane_begin.default(lane, "shared_expert")
        lane = torch.ops.aten.sigmoid.default(lane)
        lane = torch.ops.tensor_cast._internal_mark_lane_end.default(lane, "shared_expert")
        _ = torch.ops.tensor_cast._internal_record.default(lane, 2)

    names = {
        event["args"]["name"]
        for event in runtime.get_trace_events()
        if event.get("name") == "thread_name" and event.get("tid") == 2
    }
    assert names == {"Stream 2 (shared_expert)"}


def test_shared_expert_lane_never_slower_than_serial():
    """Ours must not exceed the fully serial layout for the same program."""
    durations_s = {torch.ops.aten.relu.default: 3.0, torch.ops.aten.sigmoid.default: 5.0}
    perf_model = _fixed_duration_model(durations_s)
    x = torch.randn([8, 8], device="meta")

    def serial(t):
        c0 = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        a = torch.ops.aten.relu.default(c0)
        _ = torch.ops.tensor_cast._internal_record.default(a, 0)
        c1 = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        b = torch.ops.aten.sigmoid.default(c1)
        _ = torch.ops.tensor_cast._internal_record.default(b, 0)
        return a, b

    def overlapped(t):
        routed = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        routed = torch.ops.aten.relu.default(routed)
        _ = torch.ops.tensor_cast._internal_record.default(routed, 0)

        lane = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 2, [])
        lane = torch.ops.aten.sigmoid.default(lane)
        token = torch.ops.tensor_cast._internal_record.default(lane, 2, "tag")

        spill_input = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [token])
        spill = torch.ops.tensor_cast._internal_spill.default(spill_input, "shared_expert:gate_up", "tag")
        _ = torch.ops.tensor_cast._internal_record.default(spill, 0)
        return routed, lane

    with Runtime(perf_model, TEST_DEVICE) as serial_runtime, torch.no_grad():
        serial(x)
    with Runtime(perf_model, TEST_DEVICE) as lane_runtime, torch.no_grad():
        overlapped(x)

    assert (
        lane_runtime.total_execution_time_s()[perf_model.name]
        <= serial_runtime.total_execution_time_s()[perf_model.name] + 1e-9
    )


def test_shared_expert_spill_reports_overrun_and_delay_separately():
    """overrun = stage - window; delay = stage - routed-idle. Tail absorbs the rest."""
    durations_s = {
        torch.ops.aten.relu.default: 3.0,  # routed window end at 3s
        torch.ops.aten.tanh.default: 2.0,  # routed tail after the window (3..5s)
        torch.ops.aten.sigmoid.default: 5.0,  # lane stage (3..8s)
        torch.ops.aten.add.Tensor: 1.0,  # join
    }
    perf_model = _fixed_duration_model(durations_s)
    x = torch.randn([8, 8], device="meta")

    def func(t):
        c0 = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        window = torch.ops.aten.relu.default(c0)  # 0..3s
        window_token = torch.ops.tensor_cast._internal_record.default(window, 0, "w")

        lane = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 2, [window_token])
        stage = torch.ops.aten.sigmoid.default(lane)  # 3..8s
        _ = torch.ops.tensor_cast._internal_record.default(stage, 2, "s")

        tail = torch.ops.aten.tanh.default(window)  # 3..5s on stream 0
        spill_input = torch.ops.tensor_cast._internal_wait_and_bind.default(tail, 0, [])
        spill = torch.ops.tensor_cast._internal_spill.default(spill_input, "shared_expert:down", "s", "w")
        _ = torch.ops.tensor_cast._internal_record.default(spill, 0)
        return torch.ops.aten.add.Tensor(spill, stage)

    with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
        func(x)

    events = [event for event in runtime.get_trace_events() if event.get("ph") == "X"]
    spills = [event for event in events if event["name"] == "shared_expert.spill[down]"]
    assert len(spills) == 1
    # The block length is the blocking part (delay) only; the window deficit (overrun)
    # is a diagnostic and is deliberately absent from every reported figure.
    assert spills[0]["dur"] == pytest.approx(3e6)
    assert "lane" not in spills[0]["args"]
    metric = runtime.lane_metrics["down"]
    # stage 8s - window 3s = 5s overrun, but the routed tail absorbs 2s of it
    assert metric["overrun"] == pytest.approx(5.0)
    assert metric["delay"] == pytest.approx(3.0)
    assert metric["overrun"] >= metric["delay"]
    # the join waits for the stage, not for the overrun: 3 + 2 + 3 + 1
    assert_close_value = runtime.total_execution_time_s()[perf_model.name]
    assert abs(assert_close_value - 9.0) < 1e-9


def test_shared_expert_lane_reports_missed_window_without_blocking(caplog):
    """overrun > 0 with delay == 0: no trace block, but the deficit is still reported."""
    durations_s = {
        torch.ops.aten.relu.default: 3.0,  # window ends at 3s
        torch.ops.aten.tanh.default: 5.0,  # routed tail 3..8s absorbs everything
        torch.ops.aten.sigmoid.default: 4.0,  # lane stage 3..7s -> overrun 4s, delay 0
    }
    perf_model = _fixed_duration_model(durations_s)
    x = torch.randn([8, 8], device="meta")

    def func(t):
        c0 = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 0, [])
        window = torch.ops.aten.relu.default(c0)  # 0..3s
        window_token = torch.ops.tensor_cast._internal_record.default(window, 0, "w")

        lane = torch.ops.tensor_cast._internal_wait_and_bind.default(t, 2, [window_token])
        stage = torch.ops.aten.sigmoid.default(lane)  # 3..7s
        _ = torch.ops.tensor_cast._internal_record.default(stage, 2, "s")

        tail = torch.ops.aten.tanh.default(window)  # 3..8s
        spill_input = torch.ops.tensor_cast._internal_wait_and_bind.default(tail, 0, [])
        spill = torch.ops.tensor_cast._internal_spill.default(spill_input, "shared_expert:down", "s", "w")
        _ = torch.ops.tensor_cast._internal_record.default(spill, 0)
        return torch.ops.aten.add.Tensor(spill, stage)

    import logging

    with caplog.at_level(logging.INFO, logger="tensor_cast.runtime"):
        with Runtime(perf_model, TEST_DEVICE) as runtime, torch.no_grad():
            func(x)
        # Metrics are resolved while the timeline is built (trace / total time).
        events = [event for event in runtime.get_trace_events() if event.get("ph") == "X"]
        metric = runtime.lane_metrics["down"]

    # stage 3..7s against a window that ends at 3s -> 4s deficit, tail 3..8s absorbs it
    assert metric["overrun"] == pytest.approx(4.0)
    assert metric["delay"] == pytest.approx(0.0)
    assert not [event for event in events if "spill" in event["name"]]
    assert any("missed its window" in record.message for record in caplog.records)
