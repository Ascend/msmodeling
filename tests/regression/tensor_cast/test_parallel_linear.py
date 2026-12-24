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
import unittest

import pytest
import torch
from parameterized import parameterized
from tensor_cast.compilation import get_backend
from tensor_cast.device import TEST_DEVICE
from tensor_cast.layers.attention import AttentionTensorCast
from tensor_cast.layers.mla import MultiheadLatentAttentionTensorCast
from tensor_cast.layers.parallel_linear import (
    ColumnParallelLinear,
    InvalidHeadParallelismError,
    PcpWeightSwitchLinear,
    RowParallelLinear,
    get_qparam_shard_dim,
)
from tensor_cast.layers.quant_linear import TensorCastQuantLinear
from tensor_cast.model_config import (
    LinearQuantConfig,
    MlaConfig,
    ModelConfig,
    ParallelConfig,
    QuantConfig,
    WordEmbeddingTPMode,
)
from tensor_cast.parallel_group import ParallelGroup
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.quantize_utils import LinearQuantType, QuantGranularity, QuantScheme
from tensor_cast.runtime import Runtime
from tensor_cast.transformers.custom_model_registry import get_moe_config
from tensor_cast.transformers.model import TransformerModel

from .conftest import get_session_hf_config
from .test_common import create_mla_metadata_and_kv_cache
from .test_quant_linear import get_quant_config

# Core parallel-topology assertions were moved to test_layers.py::test_parallel_config_topology_flags.


def _make_parallel_group(world_size: int) -> ParallelGroup:
    return ParallelGroup(
        rank=0,
        rank_groups=[list(range(world_size))],
        global_world_size=world_size,
    )


@pytest.mark.parametrize(
    ("wrapper_cls", "head_num", "tp_size", "kwargs", "message"),
    [
        (RowParallelLinear, 3, 2, {}, "RowParallelLinear requires head_num=3 to be divisible by tp_size=2"),
        (ColumnParallelLinear, 3, 2, {}, "ColumnParallelLinear requires head_num=3 to be divisible by tp_size=2"),
        (
            ColumnParallelLinear,
            3,
            4,
            {"is_replicable": True},
            "ColumnParallelLinear replication requires tp_size=4 to be divisible by head_num=3",
        ),
    ],
)
def test_invalid_head_parallelism_warns_and_raises(wrapper_cls, head_num, tp_size, kwargs, message, caplog):
    group = _make_parallel_group(tp_size)
    linear = torch.nn.Linear(12, 12, bias=False, device="meta")

    with caplog.at_level(logging.WARNING, logger="tensor_cast.layers.parallel_linear"):
        with pytest.raises(InvalidHeadParallelismError, match=message):
            wrapper_cls(linear, group, group, head_num=head_num, **kwargs)

    assert [record.message for record in caplog.records if record.name == "tensor_cast.layers.parallel_linear"] == [
        message
    ]


@pytest.mark.parametrize("use_weight_switch", [False, True], ids=["combined-row", "legacy-weight-switch"])
def test_tp_pcp_decode_projection(monkeypatch, use_weight_switch):
    # Global rank 1 is TP rank 1 and PCP rank 0, hence K shard 2, not 1.
    combined = ParallelGroup(1, [[0, 1, 2, 3]], 4)
    tp = ParallelGroup(1, [[0, 1], [2, 3]], 4)
    pcp = ParallelGroup(1, [[0, 2], [1, 3]], 4)
    linear = torch.nn.Linear(8, 1, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.arange(8))
    reductions = []

    def reduce(partial, rank, ranks):
        assert rank == 1
        reductions.append(ranks)
        expected, peers = {(0, 1, 2, 3): (131.0, 289), (0, 1): (131.0, 11), (1, 3): (142.0, 278)}[tuple(ranks)]
        torch.testing.assert_close(partial, torch.tensor([[expected]]))
        return partial + peers

    monkeypatch.setattr(torch.ops.tensor_cast, "all_reduce", reduce)
    tp_local_x = torch.arange(14.0, 18.0).view(1, 4)
    if use_weight_switch:
        projection = PcpWeightSwitchLinear(linear, tp, pcp, head_num=4)
        output = projection(tp_local_x, is_prefill=False)
        assert reductions == [[0, 1], [1, 3]]
    else:
        projection = RowParallelLinear(linear, combined, combined, head_num=4, pcp_shard_rank=2, pcp_input_group=pcp)
        output = projection(tp_local_x)
        assert reductions == [[0, 1, 2, 3]]
        with pytest.raises(ValueError):
            projection(torch.ones(1, 8))
    torch.testing.assert_close(output, torch.tensor([[420.0]]))


@pytest.mark.parametrize(
    ("quant_type", "op_name"),
    [(LinearQuantType.MXFP4, "w4a4_mxfp_linear"), (LinearQuantType.MXFP8, "w8a8_mxfp_linear")],
)
def test_tp_pcp_decode_projection_keeps_mx_gemm_shapes(monkeypatch, quant_type, op_name):
    combined = ParallelGroup(1, [[0, 1, 2, 3]], 4)
    pcp = ParallelGroup(1, [[0, 2], [1, 3]], 4)
    linear = TensorCastQuantLinear(
        torch.nn.Linear(256, 3, bias=False, device="meta"),
        LinearQuantConfig(
            quant_type=quant_type, weight_group_size=32, weight_quant_granularity=QuantGranularity.PER_GROUP
        ),
    )
    projection = RowParallelLinear(linear, combined, combined, head_num=4, pcp_shard_rank=2, pcp_input_group=pcp)

    def gemm(x, weight, *, x_scale, w_scale, bias, out_dtype):
        assert x.shape == (5, 64)
        assert weight.shape == (64, 3)
        assert x_scale.shape == (5, 2)
        assert w_scale.shape == (3, 2)
        assert bias is None
        return x.new_empty((5, 3), dtype=out_dtype)

    monkeypatch.setattr(torch.ops.tensor_cast, op_name, gemm)
    assert projection(torch.empty(1, 5, 128, device="meta")).shape == (1, 5, 3)


@pytest.mark.parametrize(
    "granularity", [QuantGranularity.PER_GROUP, QuantGranularity.PER_CHANNEL, QuantGranularity.PER_TENSOR]
)
def test_tp_pcp_resident_projection_shards_only_k_qparams(granularity):
    class PrequantizedLinear(TensorCastQuantLinear):
        def quantize_weight(self, tensor, scale, offset, dtype):
            return torch.empty_like(tensor, dtype=dtype)

    combined = ParallelGroup(1, [[0, 1, 2, 3]], 4)
    scales = {
        QuantGranularity.PER_GROUP: torch.arange(1.0, 13.0).reshape(3, 4),
        QuantGranularity.PER_CHANNEL: torch.arange(1.0, 4.0),
        QuantGranularity.PER_TENSOR: torch.tensor(1.0),
    }[granularity]
    per_group = granularity == QuantGranularity.PER_GROUP
    linear = PrequantizedLinear(
        torch.nn.Linear(8, 3, bias=False),
        LinearQuantConfig(
            quant_type=LinearQuantType.W8A8 if per_group else LinearQuantType.HIF8,
            weight_quant_granularity=granularity,
            weight_group_size=2 if per_group else None,
            weight_scale=scales,
            weight_offset=scales + 12 if per_group else None,
        ),
    )
    RowParallelLinear(linear, combined, combined, head_num=4, pcp_shard_rank=2)
    expected = scales[:, 2:3] if per_group else scales
    torch.testing.assert_close(linear.weight_scale, expected)
    if per_group:
        torch.testing.assert_close(linear.weight_offset, expected + 12)


def test_tp_pcp_resident_projection_rejects_split_k_groups():
    combined = _make_parallel_group(4)
    linear = TensorCastQuantLinear(
        torch.nn.Linear(192, 3, bias=False, device="meta"),
        LinearQuantConfig(
            quant_type=LinearQuantType.MXFP8, weight_group_size=32, weight_quant_granularity=QuantGranularity.PER_GROUP
        ),
    )
    with pytest.raises(AssertionError, match="48 is not divisible by 32"):
        RowParallelLinear(linear, combined, combined, head_num=4, pcp_shard_rank=0)


class TestGetQparamShardDim(unittest.TestCase):
    def test_1d_tensor_shards_dim_zero(self):
        self.assertEqual(get_qparam_shard_dim(torch.randn(128), weight_dim=1), 0)

    def test_2d_tensor_shards_last_dim(self):
        self.assertEqual(get_qparam_shard_dim(torch.randn(128, 64), weight_dim=1), 1)

    def test_higher_rank_tensor_uses_weight_dim(self):
        self.assertEqual(get_qparam_shard_dim(torch.randn(2, 128, 64), weight_dim=1), 1)


class TestParallelLinearGatherSliceData(unittest.TestCase):
    def test_column_parallel_linear_keeps_auto_gather_slice_default(self):
        module = torch.nn.Linear(8, 8, bias=False, device="meta")

        wrapper = ColumnParallelLinear(
            module,
            tp_group=_make_parallel_group(4),
            global_tp_group=_make_parallel_group(8),
        )

        self.assertTrue(wrapper.gather_slice_data)

    def test_column_parallel_linear_allows_gather_slice_override(self):
        module = torch.nn.Linear(8, 8, bias=False, device="meta")

        wrapper = ColumnParallelLinear(
            module,
            tp_group=_make_parallel_group(4),
            global_tp_group=_make_parallel_group(8),
            gather_slice_data=False,
        )

        self.assertFalse(wrapper.gather_slice_data)

    def test_row_parallel_linear_keeps_auto_gather_slice_default(self):
        module = torch.nn.Linear(8, 8, bias=False, device="meta")

        wrapper = RowParallelLinear(
            module,
            tp_group=_make_parallel_group(4),
            global_tp_group=_make_parallel_group(8),
        )

        self.assertTrue(wrapper.gather_slice_data)

    def test_row_parallel_linear_allows_gather_slice_override(self):
        module = torch.nn.Linear(8, 8, bias=False, device="meta")

        wrapper = RowParallelLinear(
            module,
            tp_group=_make_parallel_group(4),
            global_tp_group=_make_parallel_group(8),
            gather_slice_data=False,
        )

        self.assertFalse(wrapper.gather_slice_data)


class TestDisableTpParallelLinear(unittest.TestCase):
    def setUp(self):
        self.tp_group = ParallelGroup(rank=0, rank_groups=[[0, 1]], global_world_size=2)
        self.global_tp_group = ParallelGroup(rank=0, rank_groups=[[0, 1, 2, 3]], global_world_size=4)

    def test_column_parallel_disable_tp_keeps_full_weight_and_skips_gather(self):
        linear = torch.nn.Linear(8, 16, bias=False)
        module = ColumnParallelLinear(
            linear,
            self.tp_group,
            self.global_tp_group,
            gather_output=True,
            disable_tp=True,
        )

        self.assertTrue(module.disable_tp)
        self.assertTrue(module.gather_output)
        self.assertEqual(module.tp_size, 1)
        self.assertEqual(module.out_features_per_partition, 16)
        self.assertFalse(module.gather_slice_data)
        self.assertEqual(module._inner.weight.shape, torch.Size([16, 8]))
        self.assertEqual(module(torch.randn(3, 8)).shape, torch.Size([3, 16]))

    def test_row_parallel_disable_tp_keeps_full_weight_and_skips_reduce(self):
        linear = torch.nn.Linear(8, 16, bias=False)
        module = RowParallelLinear(
            linear,
            self.tp_group,
            self.global_tp_group,
            reduce_output=True,
            disable_tp=True,
        )

        self.assertTrue(module.disable_tp)
        self.assertEqual(module.tp_size, 1)
        self.assertEqual(module.in_features_per_partition, 8)
        self.assertFalse(module.gather_slice_data)
        self.assertEqual(module._inner.weight.shape, torch.Size([16, 8]))
        self.assertEqual(module(torch.randn(3, 8)).shape, torch.Size([3, 16]))

    def test_parallel_linear_repr_includes_tp_size(self):
        column = ColumnParallelLinear(
            torch.nn.Linear(8, 16, bias=False),
            self.tp_group,
            self.global_tp_group,
        )
        row = RowParallelLinear(
            torch.nn.Linear(8, 16, bias=False),
            self.tp_group,
            self.global_tp_group,
        )

        self.assertIn("tp_size=2", repr(column))
        self.assertNotIn("tp_rank", repr(column))
        self.assertIn("gather_output=False", repr(column))
        self.assertIn("tp_size=2", repr(row))
        self.assertNotIn("tp_rank", repr(row))
        self.assertIn("reduce_output=True", repr(row))


def get_parallel_config(parallel_configuration: tuple):
    parallel_config = ParallelConfig(
        world_size=parallel_configuration[0],
        tensor_parallel_size=parallel_configuration[1],
        o_proj_tensor_parallel_size=parallel_configuration[2],
        mlp_tensor_parallel_size=parallel_configuration[3],
        lmhead_tensor_parallel_size=parallel_configuration[4],
    )
    if len(parallel_configuration) > 5:
        parallel_config.embedding_parallel = WordEmbeddingTPMode.col if parallel_configuration[5] else None
    return parallel_config


def has_dp_transform(parallel_config: ParallelConfig):
    if parallel_config.data_parallel_size != parallel_config.mlp_data_parallel_size:
        return True
    if parallel_config.data_parallel_size != parallel_config.o_proj_data_parallel_size:
        return True
    if parallel_config.data_parallel_size != parallel_config.lmhead_data_parallel_size:
        return True
    return False


class ParallelLinearTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._model_cache = {}

    @classmethod
    def _get_hf_config(cls, model_id: str):
        return get_session_hf_config(model_id)

    @classmethod
    def _get_transformer_model(cls, model_id: str, model_config: ModelConfig) -> TransformerModel:
        key = (model_id, repr(model_config))
        if key not in cls._model_cache:
            cls._model_cache[key] = TransformerModel(model_id, model_config)
        return cls._model_cache[key]

    def setUp(self):
        num_tokens = 100
        self.input_batch_size = 2
        self.compile_backend = get_backend()
        with torch.device("meta"):
            self.inputs = torch.empty([self.input_batch_size, num_tokens], dtype=torch.long)
            self.position_ids = torch.empty([self.input_batch_size, num_tokens], dtype=torch.long)

    def _check_comm_analytic(self, trace_events, comm_op_name):
        count = 0
        for event in trace_events:
            if event["name"] == comm_op_name:
                self.assertIn("message_size_bytes", event["args"])
                count += 1
        self.assertGreater(count, 0)

    def _validate_comm_result(self, result: str, runtime: Runtime, parallel_config: ParallelConfig):
        comm_op_name = "tensor_cast.all_reduce.default"
        if parallel_config.has_attn_tp() or parallel_config.has_o_proj_tp() or parallel_config.has_mlp_tp():
            self.assertIn(comm_op_name, result)
            self._check_comm_analytic(runtime.get_trace_events(), comm_op_name)
        else:
            self.assertNotIn(comm_op_name, result)

        comm_op_name = "tensor_cast.all_gather.default"
        if parallel_config.has_lmhead_tp() or has_dp_transform(parallel_config):
            self.assertIn(comm_op_name, result)
            self._check_comm_analytic(runtime.get_trace_events(), comm_op_name)
        else:
            self.assertNotIn(comm_op_name, result)

    def _run_test_model_with_tp_and_dp(self, model_id, parallel_configuration):
        hf_config = self._get_hf_config(model_id)
        moe_config = get_moe_config(hf_config.model_type)
        parallel_config = get_parallel_config(parallel_configuration)
        model_config = ModelConfig(
            parallel_config,
            QuantConfig(),
            attention_cls=AttentionTensorCast,
            enable_repetition=True,
            hf_config=hf_config,
            moe_config=moe_config,
        )
        model = self._get_transformer_model(model_id, model_config)

        num_tokens = 100
        output_batch_size = self.input_batch_size
        machine_config = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(machine_config)
        with Runtime(perf_model, machine_config) as runtime, torch.no_grad():
            outputs = model.forward(self.inputs, self.position_ids)
            self.assertEqual(outputs.shape, (output_batch_size, num_tokens, model.vocab_size))
        result = runtime.table_averages()
        self._validate_comm_result(result, runtime, parallel_config)

    @parameterized.expand(
        [
            ["Qwen/Qwen3-32B", (16, 1, 1, 1, 1)],
            ["Qwen/Qwen3-32B", (16, 8, 8, 8, 8)],
            ["Qwen/Qwen3-32B", (16, 16, 16, 16, 16)],
            ["Qwen/Qwen3-32B", (16, 4, 2, 8, 16)],
            ["Qwen/Qwen3-32B", (16, 4, 2, 8, 16, True)],
        ]
    )
    def test_model_with_tp_and_dp(self, model_id, parallel_configuration):
        self._run_test_model_with_tp_and_dp(model_id, parallel_configuration)

    def _run_test_deepseek_with_tp_and_dp(self, model_id, parallel_configuration):
        hf_config = self._get_hf_config(model_id)
        moe_config = get_moe_config(hf_config.model_type)
        parallel_config = get_parallel_config(parallel_configuration)

        model_config = ModelConfig(
            parallel_config,
            QuantConfig(),
            enable_repetition=True,
            moe_config=moe_config,
            hf_config=hf_config,
            trust_remote_code=False,
        )
        mla_config = MlaConfig(
            module_name="DeepseekV3Attention",
            mla_cls=MultiheadLatentAttentionTensorCast,
        )
        model_config.mla_config = mla_config
        model = self._get_transformer_model(model_id, model_config)

        attn_meta, kv_cache_by_layers, num_tokens = create_mla_metadata_and_kv_cache(model, model_config)
        inputs = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")

        machine_config = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(machine_config)
        with (
            Runtime(perf_model, machine_config) as runtime,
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
        self._validate_comm_result(result, runtime, parallel_config)

    @pytest.mark.nightly
    @parameterized.expand(
        [
            ["deepseek-ai/DeepSeek-V3.1", (16, 4, 2, 8, 16)],
            ["deepseek-ai/DeepSeek-V3.1", (16, 4, 2, 8, 16, True)],
        ]
    )
    def test_deepseek_with_tp_and_dp(self, model_id, parallel_configuration):
        self._run_test_deepseek_with_tp_and_dp(model_id, parallel_configuration)

    def _run_test_model_quant_with_tp_and_dp(self, model_id, parallel_configuration):
        parallel_config = get_parallel_config(parallel_configuration)
        hf_config = self._get_hf_config(model_id)
        moe_config = get_moe_config(hf_config.model_type)
        model_config = ModelConfig(
            parallel_config,
            QuantConfig(),
            attention_cls=AttentionTensorCast,
            enable_repetition=True,
            moe_config=moe_config,
            hf_config=hf_config,
            trust_remote_code=False,
        )
        model = self._get_transformer_model(model_id, model_config)

        model_config.quant_config = get_quant_config(model.unwrap(), quant_type=LinearQuantType.W4A8)
        model_config.quant_linear_cls = TensorCastQuantLinear
        qmodel = self._get_transformer_model(model_id, model_config)

        num_tokens = 100
        output_batch_size = self.input_batch_size
        machine_config = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(machine_config)
        with Runtime(perf_model, machine_config) as runtime, torch.no_grad():
            outputs = qmodel.forward(self.inputs, self.position_ids)
            self.assertEqual(outputs.shape, (output_batch_size, num_tokens, qmodel.vocab_size))
        result = runtime.table_averages()

        self._validate_comm_result(result, runtime, parallel_config)
        self.assertTrue("tensor_cast.dynamic_quantize_symmetric.default" in result)

    @parameterized.expand(
        [
            ["Qwen/Qwen3-32B", (16, 1, 1, 1, 1)],
            ["Qwen/Qwen3-32B", (16, 8, 8, 8, 8)],
            ["Qwen/Qwen3-32B", (16, 16, 16, 16, 16)],
            ["Qwen/Qwen3-32B", (16, 4, 2, 8, 16)],
            ["Qwen/Qwen3-32B", (16, 4, 2, 8, 16, True)],
        ]
    )
    def test_model_quant_with_tp_and_dp(self, model_id, parallel_configuration):
        self._run_test_model_quant_with_tp_and_dp(model_id, parallel_configuration)

    def _deepseek_quant_with_tp_and_dp(self, model_id, parallel_configuration):
        hf_config = self._get_hf_config(model_id)
        moe_config = get_moe_config(hf_config.model_type)
        parallel_config = get_parallel_config(parallel_configuration)

        model_config = ModelConfig(
            parallel_config,
            QuantConfig(),
            enable_repetition=True,
            moe_config=moe_config,
            hf_config=hf_config,
            trust_remote_code=False,
        )
        mla_config = MlaConfig(
            module_name="DeepseekV3Attention",
            mla_cls=MultiheadLatentAttentionTensorCast,
        )
        model_config.mla_config = mla_config
        model = self._get_transformer_model(model_id, model_config)

        model_config.quant_config = get_quant_config(model.unwrap(), quant_type=LinearQuantType.W4A8)
        model_config.quant_linear_cls = TensorCastQuantLinear
        qmodel = self._get_transformer_model(model_id, model_config)

        attn_meta, kv_cache_by_layers, num_tokens = create_mla_metadata_and_kv_cache(qmodel, model_config)
        inputs = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")

        machine_config = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(machine_config)
        with (
            Runtime(perf_model, machine_config) as runtime,
            torch.no_grad(),
        ):
            outputs = qmodel.forward(
                inputs,
                position_ids,
                attention_meta=attn_meta,
                kv_cache_by_layers=kv_cache_by_layers,
            )
            self.assertEqual(outputs.shape, (1, num_tokens, qmodel.vocab_size))

        result = runtime.table_averages()
        self._validate_comm_result(result, runtime, parallel_config)
        self.assertTrue("tensor_cast.dynamic_quantize_symmetric.default" in result)

    def _run_test_model_quant_mxfp4_with_tp_and_dp(self, model_id, parallel_configuration):
        hf_config = self._get_hf_config(model_id)
        moe_config = get_moe_config(hf_config.model_type)
        parallel_config = get_parallel_config(parallel_configuration)
        mxfp4_quant_config = get_quant_config(
            quant_type=LinearQuantType.MXFP4,
            weight_group_size=32,
            weight_quant_granularity=QuantGranularity.PER_GROUP,
            weight_quant_scheme=QuantScheme.SYMMETRIC,
        )
        model_config_with_mxfp4 = ModelConfig(
            parallel_config,
            mxfp4_quant_config,
            attention_cls=AttentionTensorCast,
            enable_repetition=True,
            quant_linear_cls=TensorCastQuantLinear,
            num_hidden_layers_override=2,
            moe_config=moe_config,
            hf_config=hf_config,
            trust_remote_code=False,
        )
        qmodel = self._get_transformer_model(model_id, model_config_with_mxfp4)

        num_tokens = 100
        output_batch_size = self.input_batch_size
        machine_config = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(machine_config)
        with (
            Runtime(perf_model, machine_config) as runtime,
            torch.no_grad(),
        ):
            outputs = qmodel.forward(self.inputs, self.position_ids)
            self.assertEqual(outputs.shape, (output_batch_size, num_tokens, qmodel.vocab_size))
        result = runtime.table_averages()

        self._validate_comm_result(result, runtime, parallel_config)

        self.assertIn("tensor_cast.dynamic_quantize_mxfp4.default", result)
        self.assertIn("tensor_cast.w4a4_mxfp_linear.default", result)

    @parameterized.expand(
        [
            ["Qwen/Qwen3-32B", (16, 8, 8, 8, 8)],
            ["Qwen/Qwen3-32B", (16, 4, 2, 8, 16)],
            ["Qwen/Qwen3-32B", (16, 4, 2, 8, 16, True)],
        ]
    )
    def test_model_quant_mxfp4_with_tp_and_dp(self, model_id, parallel_configuration):
        self._run_test_model_quant_mxfp4_with_tp_and_dp(model_id, parallel_configuration)


@pytest.mark.nightly
class ParallelLinearNightlyTestCase(unittest.TestCase):
    _get_hf_config = ParallelLinearTestCase._get_hf_config
    _get_transformer_model = ParallelLinearTestCase._get_transformer_model
    _check_comm_analytic = ParallelLinearTestCase._check_comm_analytic
    _validate_comm_result = ParallelLinearTestCase._validate_comm_result
    _deepseek_quant_with_tp_and_dp = ParallelLinearTestCase._deepseek_quant_with_tp_and_dp

    @classmethod
    def setUpClass(cls):
        ParallelLinearTestCase.setUpClass()
        cls._model_cache = {}

    def setUp(self):
        ParallelLinearTestCase.setUp(self)

    @parameterized.expand(
        [
            ["deepseek-ai/DeepSeek-V3.1", (16, 4, 2, 8, 16)],
            ["deepseek-ai/DeepSeek-V3.1", (16, 4, 2, 8, 16, True)],
            ["moonshotai/Kimi-K2-Base", (16, 4, 2, 8, 16)],
        ]
    )
    def test_deepseek_quant_with_tp_and_dp(self, model_id, parallel_configuration):
        ParallelLinearTestCase._deepseek_quant_with_tp_and_dp(self, model_id, parallel_configuration)

    @parameterized.expand(
        [
            ["zai-org/GLM-4.5", (16, 4, 2, 8, 16)],
        ]
    )
    def test_model_quant_with_tp_and_dp_glm(self, model_id, parallel_configuration):
        ParallelLinearTestCase._run_test_model_quant_with_tp_and_dp(self, model_id, parallel_configuration)

    @parameterized.expand(
        [
            ["moonshotai/Kimi-K2-Base", (16, 4, 2, 8, 16)],
        ]
    )
    def test_deepseek_with_tp_and_dp_kimi(self, model_id, parallel_configuration):
        ParallelLinearTestCase._run_test_deepseek_with_tp_and_dp(self, model_id, parallel_configuration)

    @parameterized.expand(
        [
            ["zai-org/GLM-4.5", (16, 4, 2, 8, 16)],
        ]
    )
    def test_model_with_tp_and_dp_glm(self, model_id, parallel_configuration):
        ParallelLinearTestCase._run_test_model_with_tp_and_dp(self, model_id, parallel_configuration)

    @parameterized.expand(
        [
            ["zai-org/GLM-4.5", (16, 4, 2, 8, 16)],
        ]
    )
    def test_model_quant_mxfp4_with_tp_and_dp_glm(self, model_id, parallel_configuration):
        ParallelLinearTestCase._run_test_model_quant_mxfp4_with_tp_and_dp(self, model_id, parallel_configuration)
