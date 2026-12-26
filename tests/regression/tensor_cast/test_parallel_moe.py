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

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from parameterized import parameterized
from tensor_cast.compilation import get_backend
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.device import TEST_DEVICE
from tensor_cast.layers.moe_layer import (
    ExpertWrapper,
    FusedMoETensorCast,
    MoELayer,
    ParallelMoELayer,
    assign_experts,
)
from tensor_cast.model_config import ModelConfig, MoEConfig, ParallelConfig, QuantConfig
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.runtime import Runtime
from tensor_cast.transformers.custom_model_registry import get_moe_config
from tensor_cast.transformers.model import TransformerModel

from .conftest import get_session_hf_config
from .test_common import create_mla_metadata_and_kv_cache, get_cached_build_model


def get_parallel_config(parallel_configuration: tuple):
    world_size = parallel_configuration[0]
    do_ep = parallel_configuration[4]
    ep_size = world_size if do_ep else 1
    moe_dp_size = 1 if do_ep else world_size
    parallel_config = ParallelConfig(
        world_size=parallel_configuration[0],
        tensor_parallel_size=parallel_configuration[1],
        mlp_tensor_parallel_size=parallel_configuration[2],
        lmhead_tensor_parallel_size=parallel_configuration[3],
        expert_parallel_size=ep_size,
        moe_data_parallel_size=moe_dp_size,
        moe_tensor_parallel_size=1,
    )
    return parallel_config


class ParallelMoETestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._model_cache = {}
        cls._transformer_cache = {}

    @classmethod
    def _get_transformer_model(cls, model_id: str, model_config: ModelConfig) -> TransformerModel:
        key = (model_id, repr(model_config))
        if key not in cls._transformer_cache:
            cls._transformer_cache[key] = TransformerModel(model_id, model_config)
        return cls._transformer_cache[key]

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

    @parameterized.expand(
        [
            ["Qwen/Qwen3-235B-A22B", (16, 1, 1, 1, False)],
            ["Qwen/Qwen3-235B-A22B", (16, 2, 4, 1, False)],
            ["Qwen/Qwen3-235B-A22B", (16, 1, 1, 1, True)],
            ["Qwen/Qwen3-235B-A22B", (16, 2, 4, 1, True)],
        ]
    )
    def test_model_with_ep(self, model_id, parallel_configuration):
        hf_config = get_session_hf_config(model_id)
        moe_config = get_moe_config(hf_config.model_type)
        parallel_config = get_parallel_config(parallel_configuration)
        model_config = ModelConfig(
            parallel_config,
            QuantConfig(),
            enable_repetition=True,
            moe_config=moe_config,
            hf_config=hf_config,
        )
        model = self._get_transformer_model(model_id, model_config)

        num_tokens = 100
        output_batch_size = self.input_batch_size
        machine_config = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(machine_config)
        with (
            Runtime(perf_model, machine_config) as runtime,
            torch.no_grad(),
        ):
            outputs = model.forward(self.inputs, self.position_ids)
            self.assertEqual(outputs.shape, (output_batch_size, num_tokens, model.vocab_size))
        result = runtime.table_averages()
        self.assertIn("tensor_cast.init_routing_v2.default", result)
        self.assertIn("tensor_cast.unpermute_tokens.default", result)
        if parallel_config.has_ep():
            self.assertIn("tensor_cast.all_to_all.default", result)
            self._check_comm_analytic(runtime.get_trace_events(), "tensor_cast.all_to_all.default")

    @parameterized.expand(
        [
            ["deepseek-ai/DeepSeek-V3.1", (16, 2, 4, 1, True), (False, False)],
            # ["deepseek-ai/DeepSeek-V3.1", (16, 2, 4, 1, True), (True, False)],
            # ["deepseek-ai/DeepSeek-V3.1", (16, 2, 4, 1, True), (False, True)],
            # ["moonshotai/Kimi-K2-Base", (16, 2, 4, 1, True), (True, True)],
        ]
    )
    def test_deepseek_with_ep(self, model_id, parallel_configuration, moe_configuration):
        user_config = UserInputConfig(
            model_id=model_id,
            world_size=parallel_configuration[0],
            tp_size=parallel_configuration[1],
            mlp_tp_size=parallel_configuration[2],
            lmhead_tp_size=parallel_configuration[3],
            ep_size=parallel_configuration[0] if parallel_configuration[4] else 1,
            moe_dp_size=1 if parallel_configuration[4] else parallel_configuration[0],
            moe_tp_size=1,
            enable_redundant_experts=moe_configuration[0],
            enable_external_shared_experts=moe_configuration[1],
        )

        model = get_cached_build_model(self._model_cache, user_config)

        attn_meta, kv_cache_by_layers, num_tokens = create_mla_metadata_and_kv_cache(model, model.model_config)
        inputs = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")

        machine_config = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(machine_config)
        with Runtime(perf_model, machine_config) as runtime, torch.no_grad():
            outputs = model.forward(
                inputs,
                position_ids,
                attention_meta=attn_meta,
                kv_cache_by_layers=kv_cache_by_layers,
            )
            self.assertEqual(outputs.shape, (1, num_tokens, model.vocab_size))

        result = runtime.table_averages()
        self.assertIn("tensor_cast.init_routing_v2.default", result)
        self.assertIn("tensor_cast.unpermute_tokens.default", result)
        if model.model_config.parallel_config.has_ep():
            self.assertIn("tensor_cast.all_to_all.default", result)
            self._check_comm_analytic(runtime.get_trace_events(), "tensor_cast.all_to_all.default")

    @parameterized.expand(
        [
            ["deepseek-ai/DeepSeek-V3.1", (64, 2, 4, 1, True), (True, True), 8, 24],
            ["deepseek-ai/DeepSeek-V3.1", (64, 2, 4, 1, True), (False, False), 0, 0],
            ["deepseek-ai/DeepSeek-V3.1", (64, 2, 4, 1, True), (True, False), 0, 64],
            ["deepseek-ai/DeepSeek-V3.1", (64, 2, 4, 1, True), (False, True), 8, 24],
        ]
    )
    def test_deepseek_with_redundant_experts_and_external_shared_expert(
        self,
        model_id,
        parallel_configuration,
        moe_configuration,
        num_external_shared_experts,
        num_redundant_experts,
    ):
        user_config = UserInputConfig(
            model_id=model_id,
            world_size=parallel_configuration[0],
            tp_size=parallel_configuration[1],
            mlp_tp_size=parallel_configuration[2],
            lmhead_tp_size=parallel_configuration[3],
            ep_size=parallel_configuration[0] if parallel_configuration[4] else 1,
            moe_dp_size=1 if parallel_configuration[4] else parallel_configuration[0],
            moe_tp_size=1,
            enable_redundant_experts=moe_configuration[0],
            enable_external_shared_experts=moe_configuration[1],
        )

        model = get_cached_build_model(self._model_cache, user_config)
        self.assertEqual(
            model.num_external_shared_experts,
            num_external_shared_experts,
        )
        self.assertEqual(
            model.num_redundant_experts,
            num_redundant_experts,
        )


def _make_fake_gate(top_k, tp_size=1, tp_rank=0, shard_by_tp=False):
    """Return an nn.Identity whose output is replaced by gate-shaped zeros via hooks."""
    module = torch.nn.Identity()
    module.top_k = top_k
    module.tp_size = tp_size
    module.tp_rank = tp_rank
    module.shard_by_tp = shard_by_tp
    module.seen_shape = None

    def _pre_hook(m, args):
        m.seen_shape = tuple(args[0].shape)

    def _post_hook(m, inp, out):
        hidden_states = inp[0]
        num_tokens = hidden_states.shape[0]
        local_tokens = num_tokens
        if m.shard_by_tp and hidden_states.dim() == 2 and m.tp_size > 1:
            local_tokens = (num_tokens + m.tp_size - 1) // m.tp_size
        return torch.zeros(
            local_tokens,
            256,
            device=hidden_states.device,
            dtype=torch.float32,
        )

    module.register_forward_pre_hook(_pre_hook)
    module.register_forward_hook(_post_hook)
    return module


def _make_fake_fused_moe(
    moe_config,
    experts,
    shared_experts,
    shared_experts_gate,
    top_k,
    ep_group=None,
    num_external_shared_experts=0,
    num_global_experts=None,
    global_tp_size=1,
):
    """Return an nn.Identity that records forward inputs via hooks."""
    module = torch.nn.Identity()
    module.moe_config = moe_config
    if experts is None:
        module.experts = None
    elif isinstance(experts, ExpertWrapper):
        module.experts = experts
    else:
        module.experts = ExpertWrapper(experts)
    module.shared_experts = shared_experts
    module.shared_experts_gate = shared_experts_gate
    module.top_k = top_k
    module.ep_group = ep_group
    module.num_external_shared_experts = num_external_shared_experts
    module.num_global_experts = num_global_experts or (module.experts.num_experts if module.experts is not None else 0)
    module.forward_inputs = []

    def _run_shared_experts(hidden_states):
        assert shared_experts is not None
        output = shared_experts(hidden_states)
        if shared_experts_gate:
            output = torch.nn.functional.sigmoid(shared_experts_gate(hidden_states)) * output
        return output

    module._run_shared_experts = _run_shared_experts

    def _pre_hook(m, args, kwargs):
        skip = args[3] if len(args) > 3 else kwargs.get("skip_shared_experts", False)
        m.forward_inputs.append(
            (
                tuple(args[0].shape),
                tuple(args[1].shape),
                tuple(args[2].shape),
                skip,
            )
        )
        # Filter args to (hidden_states,) so Identity.forward works.
        return (args[0],), {}

    module.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    _make_fake_fused_moe.last_instance = module
    return module


_make_fake_fused_moe.last_instance = None


def _make_spy_identity():
    """Return an nn.Identity with call_count and seen_shape tracked via forward_pre_hook."""
    module = torch.nn.Identity()
    module.call_count = 0
    module.seen_shape = None

    def _hook(m, args):
        m.call_count += 1
        m.seen_shape = tuple(args[0].shape)

    module.register_forward_pre_hook(_hook)
    return module


def _make_spy_zeros_gate():
    """Like _make_spy_identity but forward_hook replaces the output with zeros."""
    module = torch.nn.Identity()
    module.call_count = 0
    module.seen_shape = None

    def _pre_hook(m, args):
        m.call_count += 1
        m.seen_shape = tuple(args[0].shape)

    def _post_hook(m, inp, out):
        return torch.zeros_like(out)

    module.register_forward_pre_hook(_pre_hook)
    module.register_forward_hook(_post_hook)
    return module


class _FakeParallelGroup:
    def __init__(self, world_size, rank_in_group=0, name="pg"):
        self.world_size = world_size
        self.rank_in_group = rank_in_group
        self.name = name
        self.all_reduce_calls = 0
        self.all_reduce_shapes = []
        self.all_gather_shapes = []
        self.reduce_scatter_shapes = []

    def all_reduce(self, input_):
        self.all_reduce_calls += 1
        self.all_reduce_shapes.append(tuple(input_.shape))
        return input_

    def slice(self, input_, dim=0):
        split_size = input_.shape[dim] // self.world_size
        start = self.rank_in_group * split_size
        return torch.narrow(input_, dim=dim, start=start, length=split_size)

    def all_gather(self, input_, dim=0):
        self.all_gather_shapes.append((tuple(input_.shape), dim))
        return torch.cat([input_] * self.world_size, dim=dim)

    def reduce_scatter(self, input_, dim=0):
        self.reduce_scatter_shapes.append((tuple(input_.shape), dim))
        return input_.chunk(self.world_size, dim=dim)[self.rank_in_group]

    def all_to_all(self, input_, output_split_sizes, input_split_sizes):
        return input_


class _PadSensitiveExpert(torch.nn.Module):
    def __init__(self, divisor):
        super().__init__()
        self.divisor = divisor
        self.call_count = 0
        self.seen_shape = None

    def forward(self, x):
        self.call_count += 1
        self.seen_shape = tuple(x.shape)
        assert x.shape[0] % self.divisor == 0
        return x + 1


def test_parallel_moe_ep_route_before_tp_slice_smoke():
    gate = _make_fake_gate(top_k=2, tp_size=2, shard_by_tp=False)
    module = SimpleNamespace(
        gate=gate,
        top_k=2,
        norm_topk_prob=False,
        experts=torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)]),
        shared_experts=None,
        shared_experts_gate=None,
    )
    moe_config = MoEConfig(module_name="FakeMoE")

    with patch("tensor_cast.layers.moe_layer.FusedMoETensorCast", _make_fake_fused_moe):
        moe_layer = MoELayer(moe_config, module)
        parallel_moe = ParallelMoELayer(
            module=moe_layer,
            global_dp_group=_FakeParallelGroup(world_size=1),
            global_tp_group=_FakeParallelGroup(world_size=2, rank_in_group=0),
            shared_expert_tp_group=_FakeParallelGroup(world_size=2, rank_in_group=0),
            ep_group=_FakeParallelGroup(world_size=2, rank_in_group=0),
            num_external_shared_experts=0,
            num_redundant_experts=0,
        )

        hidden_states = torch.empty(1, 6, 16, device="meta", dtype=torch.float16)
        output = parallel_moe(hidden_states)

    assert output.shape == (1, 6, 16)
    # For non-shared_expert_tp path, routing happens after TP slice.
    # With tp_size=2 and seq_len=6, each TP rank routes 3 tokens.
    assert gate.seen_shape == (3, 16)

    fused_moe = _make_fake_fused_moe.last_instance
    assert fused_moe is not None
    # After TP slice (world_size=2): 6/2 = 3 tokens per rank.
    assert fused_moe.forward_inputs == [((3, 16), (3, 2), (3, 2), False)]


def test_parallel_moe_ep_route_before_tp_slice_small_seq_len():
    gate = _make_fake_gate(top_k=2, tp_size=8, shard_by_tp=False)
    module = SimpleNamespace(
        gate=gate,
        top_k=2,
        norm_topk_prob=False,
        experts=torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)]),
        shared_experts=None,
        shared_experts_gate=None,
    )
    moe_config = MoEConfig(module_name="FakeMoE")

    with patch("tensor_cast.layers.moe_layer.FusedMoETensorCast", _make_fake_fused_moe):
        moe_layer = MoELayer(moe_config, module)
        parallel_moe = ParallelMoELayer(
            module=moe_layer,
            global_dp_group=_FakeParallelGroup(world_size=1),
            global_tp_group=_FakeParallelGroup(world_size=8, rank_in_group=0),
            shared_expert_tp_group=_FakeParallelGroup(world_size=8, rank_in_group=0),
            ep_group=_FakeParallelGroup(world_size=2, rank_in_group=0),
            num_external_shared_experts=0,
            num_redundant_experts=0,
        )

        hidden_states = torch.empty(1, 1, 16, device="meta", dtype=torch.float16)
        output = parallel_moe(hidden_states)

    assert output.shape == (1, 1, 16)
    # Gate still sees the real token count before TP-domain alignment.
    assert gate.seen_shape == (1, 16)

    fused_moe = _make_fake_fused_moe.last_instance
    assert fused_moe is not None
    # seq_len=1 pads to tp_size=8, then TP slice keeps 1 token per rank.
    assert fused_moe.forward_inputs == [((1, 16), (1, 2), (1, 2), False)]


def test_fused_moe_per_expert_local_padding_restores_real_token_count():
    hidden_states = torch.arange(64, dtype=torch.float32).view(4, 16)
    topk_indices = torch.zeros(4, 1, dtype=torch.long)
    topk_weights = torch.ones(4, 1, dtype=torch.float32)
    expert = _PadSensitiveExpert(divisor=8)
    fused_moe = FusedMoETensorCast(
        moe_config=MoEConfig(module_name="FakeMoE"),
        experts=torch.nn.ModuleList([expert, torch.nn.Identity()]),
        shared_experts=None,
        shared_experts_gate=None,
        top_k=1,
        ep_group=_FakeParallelGroup(world_size=1),
        num_global_experts=2,
        global_tp_size=8,
    )

    output = fused_moe(hidden_states, topk_indices, topk_weights)

    assert expert.call_count == 1
    assert expert.seen_shape == (8, 16)
    assert output.shape == hidden_states.shape
    assert output.dtype == hidden_states.dtype


def _make_split_test_fused_moe(
    world_size,
    rank,
    num_global_experts,
    top_k,
    num_external_shared_experts=0,
):
    ep_group = _FakeParallelGroup(world_size=world_size, rank_in_group=rank)
    is_external_shared_expert_rank = rank < num_external_shared_experts
    experts = (
        None
        if is_external_shared_expert_rank
        else torch.nn.ModuleList([torch.nn.Identity() for _ in range(num_global_experts)])
    )
    shared_experts = torch.nn.Identity() if is_external_shared_expert_rank else None
    return FusedMoETensorCast(
        moe_config=MoEConfig(module_name="FakeMoE"),
        experts=experts,
        shared_experts=shared_experts,
        shared_experts_gate=None,
        top_k=top_k,
        ep_group=ep_group,
        num_external_shared_experts=num_external_shared_experts,
        num_global_experts=num_global_experts,
    )


class FusedMoESplitSizesTestCase(unittest.TestCase):
    def test_model_soft_routed_tokens_across_ep_ranks(self):
        world_size = 32
        num_global_experts = 384
        top_k = 6

        for num_tokens, expected_input_by_device in (
            (48, [10] + [2] * 7 + [1] * 24),
            (192, [12] + [6] * 25 + [5] * 6),
        ):
            fused_moe = _make_split_test_fused_moe(world_size, 0, num_global_experts, top_k)
            input_by_device, output_by_device, input_by_expert, output_by_expert = fused_moe.get_split_sizes(
                num_tokens, top_k
            )

            self.assertEqual(input_by_device, expected_input_by_device)
            self.assertEqual(output_by_device, [expected_input_by_device[0]] * world_size)
            self.assertEqual(sum(input_by_device), num_tokens)
            self.assertEqual(sum(input_by_expert), num_tokens)

            for rank, expected_rank_tokens in enumerate(expected_input_by_device):
                start, num_local_experts = assign_experts(num_global_experts, world_size, rank)
                local_split_sizes = input_by_expert[start : start + num_local_experts]
                self.assertEqual(sum(local_split_sizes), expected_rank_tokens)
                self.assertLessEqual(max(local_split_sizes) - min(local_split_sizes), 1)

            self.assertEqual(output_by_expert, [input_by_expert[: fused_moe.num_local_experts]] * world_size)

    def test_preserve_external_shared_expert_splits(self):
        num_tokens = 10  # 5 original tokens routed with top_k=2
        world_size = 4
        num_global_experts = 6
        top_k = 2

        external_rank = _make_split_test_fused_moe(
            world_size,
            0,
            num_global_experts,
            top_k,
            num_external_shared_experts=1,
        )
        input_by_device, output_by_device, input_by_expert, output_by_expert = external_rank.get_split_sizes(
            num_tokens, top_k
        )
        self.assertEqual(input_by_device, [5, 4, 3, 3])
        self.assertEqual(output_by_device, [5] * world_size)
        self.assertEqual(input_by_expert, [2, 2, 2, 1, 2, 1])
        self.assertIsNone(output_by_expert)

        routing_rank = _make_split_test_fused_moe(
            world_size,
            2,
            num_global_experts,
            top_k,
            num_external_shared_experts=1,
        )
        _, output_by_device, _, output_by_expert = routing_rank.get_split_sizes(num_tokens, top_k)
        self.assertEqual(output_by_device, [3] * world_size)
        self.assertEqual(output_by_expert, [[2, 1]] * world_size)

    def test_support_non_divisible_expert_and_ep_sizes(self):
        world_size = 3
        num_global_experts = 5
        num_tokens = 7
        top_k = 1
        fused_moe = _make_split_test_fused_moe(world_size, 0, num_global_experts, top_k)

        input_by_device, output_by_device, input_by_expert, output_by_expert = fused_moe.get_split_sizes(
            num_tokens, top_k
        )

        self.assertEqual(input_by_device, [3, 2, 2])
        self.assertEqual(output_by_device, [3] * world_size)
        self.assertEqual(input_by_expert, [2, 1, 1, 1, 2])
        self.assertEqual(output_by_expert, [[2, 1]] * world_size)


@pytest.mark.parametrize("num_tokens,tp_size", [(6, 2), (5, 2), (2, 4), (1, 2)])
@pytest.mark.parametrize("gate_kind", ["tuple", "triple", "logits", "custom", "raw_logits", "route_after"])
def test_parallel_moe_shared_expert_tp_routing_alignment(num_tokens, tp_size, gate_kind):
    # Distinct token values expose a wrong-rank slice, even when shapes match.
    hidden = torch.arange(num_tokens, dtype=torch.float32).view(1, num_tokens, 1).expand(-1, -1, 16)
    local_tokens = (num_tokens + tp_size - 1) // tp_size
    for rank in range(tp_size):
        gate = torch.nn.Identity()

        def gate_output(module, args, output):
            token = args[0][:, 0]
            indices = torch.stack((token.long(), token.long() + 1), dim=-1)
            weights = torch.stack((token + 2, token + 1), dim=-1)
            if gate_kind in ("logits", "raw_logits"):
                return weights
            if gate_kind == "triple":
                return weights, weights, indices
            return indices, weights

        gate.register_forward_hook(gate_output)

        def custom_router(gate, states, top_k, input_ids, layer_idx, **kwargs):
            indices, weights = gate(states)
            start = rank * local_tokens
            stop = min(start + local_tokens, num_tokens)
            local_indices = torch.zeros(local_tokens, 2, dtype=indices.dtype)
            local_weights = torch.zeros(local_tokens, 2, dtype=weights.dtype)
            if start < num_tokens:
                local_indices[: stop - start] = indices[start:stop]
                local_weights[: stop - start] = weights[start:stop]
            return local_indices, local_weights

        config = MoEConfig(
            module_name="FakeMoE",
            gate_returns_raw_logits=gate_kind == "raw_logits",
            gate_router=custom_router if gate_kind == "custom" else None,
            route_after_dp_transform=gate_kind == "route_after",
        )
        shared = _make_spy_identity()
        module = SimpleNamespace(
            gate=gate,
            top_k=2,
            norm_topk_prob=False,
            experts=torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)]),
            shared_experts=shared,
            shared_experts_gate=None,
        )
        with patch("tensor_cast.layers.moe_layer.FusedMoETensorCast", _make_fake_fused_moe):
            parallel_moe = ParallelMoELayer(
                MoELayer(config, module),
                _FakeParallelGroup(1),
                _FakeParallelGroup(tp_size, rank),
                _FakeParallelGroup(tp_size, rank),
                _FakeParallelGroup(tp_size, rank),
                0,
                0,
            )
            captured = []
            parallel_moe._inner.fused_moe.register_forward_pre_hook(
                lambda module, args: captured.append(tuple(t.clone() for t in args[:3])),
                prepend=True,
            )
            output = parallel_moe(hidden)

        states, indices, weights = captured[0]
        assert states.shape == (local_tokens, 16)
        assert indices.shape == weights.shape == (local_tokens, 2)
        assert output.shape == hidden.shape
        assert parallel_moe.shared_expert_tp_group.all_reduce_calls == 1
        if gate_kind == "raw_logits":
            # The custom kernel models shapes, not routing values.
            continue
        for offset in range(local_tokens):
            token = rank * local_tokens + offset
            valid = token < num_tokens
            assert states[offset, 0].item() == (token if valid else 0)
            if valid:
                expected_indices = [0, 1] if gate_kind == "logits" else [token, token + 1]
                expected_weights = [token + 2, token + 1]
            elif gate_kind == "route_after":
                expected_indices, expected_weights = [0, 1], [2, 1]
            else:
                expected_indices, expected_weights = [0, 0], [0, 0]
            assert indices[offset].tolist() == expected_indices
            assert weights[offset].tolist() == expected_weights


@pytest.mark.parametrize("indices_shape,weights_shape", [((4, 2), (4, 2)), ((6, 2), (3, 2)), ((1, 6, 2), (1, 6, 2))])
def test_parallel_moe_shared_expert_tp_rejects_invalid_routing(indices_shape, weights_shape):
    owner = SimpleNamespace(
        _inner=SimpleNamespace(moe_config=MoEConfig(module_name="FakeMoE")),
        global_tp_group=_FakeParallelGroup(2),
    )
    with pytest.raises(ValueError, match="MoE routing"):
        ParallelMoELayer._align_routing_to_tp_slice(
            owner,
            torch.zeros(indices_shape),
            torch.zeros(weights_shape),
            6,
            3,
        )


def test_parallel_moe_shared_expert_tp_skip_inner_shared_experts():
    gate = _make_fake_gate(top_k=2, tp_size=2, shard_by_tp=True)
    shared_experts = _make_spy_identity()
    module = SimpleNamespace(
        gate=gate,
        top_k=2,
        norm_topk_prob=False,
        experts=torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)]),
        shared_experts=shared_experts,
        shared_experts_gate=None,
    )
    moe_config = MoEConfig(
        module_name="FakeMoE",
    )

    with patch("tensor_cast.layers.moe_layer.FusedMoETensorCast", _make_fake_fused_moe):
        moe_layer = MoELayer(moe_config, module)
        global_tp_group = _FakeParallelGroup(world_size=2, rank_in_group=0, name="tp")
        mlp_tp_group = _FakeParallelGroup(world_size=4, rank_in_group=0, name="mlp_tp")
        parallel_moe = ParallelMoELayer(
            module=moe_layer,
            global_dp_group=_FakeParallelGroup(world_size=1),
            global_tp_group=global_tp_group,
            shared_expert_tp_group=mlp_tp_group,
            ep_group=_FakeParallelGroup(world_size=2, rank_in_group=0),
            num_external_shared_experts=0,
            num_redundant_experts=0,
        )

        hidden_states = torch.empty(1, 6, 16, device="meta", dtype=torch.float16)
        output = parallel_moe(hidden_states)

    assert output.shape == (1, 6, 16)
    assert gate.seen_shape == (6, 16)
    assert shared_experts.call_count == 1
    assert shared_experts.seen_shape == (6, 16)
    assert global_tp_group.all_reduce_calls == 0
    assert mlp_tp_group.all_reduce_calls == 1

    fused_moe = _make_fake_fused_moe.last_instance
    assert fused_moe is not None
    assert fused_moe.forward_inputs == [((3, 16), (3, 2), (3, 2), True)]


def test_parallel_moe_shared_expert_tp_with_gate():
    gate = _make_fake_gate(top_k=2, tp_size=2, shard_by_tp=True)
    shared_experts = _make_spy_identity()
    shared_experts_gate = _make_spy_zeros_gate()
    module = SimpleNamespace(
        gate=gate,
        top_k=2,
        norm_topk_prob=False,
        experts=torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)]),
        shared_experts=shared_experts,
        shared_experts_gate=shared_experts_gate,
    )
    moe_config = MoEConfig(
        module_name="FakeMoE",
    )

    with patch("tensor_cast.layers.moe_layer.FusedMoETensorCast", _make_fake_fused_moe):
        moe_layer = MoELayer(moe_config, module)
        global_tp_group = _FakeParallelGroup(world_size=2, rank_in_group=0, name="tp")
        mlp_tp_group = _FakeParallelGroup(world_size=4, rank_in_group=0, name="mlp_tp")
        parallel_moe = ParallelMoELayer(
            module=moe_layer,
            global_dp_group=_FakeParallelGroup(world_size=1),
            global_tp_group=global_tp_group,
            shared_expert_tp_group=mlp_tp_group,
            ep_group=_FakeParallelGroup(world_size=2, rank_in_group=0),
            num_external_shared_experts=0,
            num_redundant_experts=0,
        )

        hidden_states = torch.empty(1, 6, 16, device="meta", dtype=torch.float16)
        output = parallel_moe(hidden_states)

    assert output.shape == (1, 6, 16)
    assert gate.seen_shape == (6, 16)
    assert shared_experts.call_count == 1
    assert shared_experts.seen_shape == (6, 16)
    assert shared_experts_gate.call_count == 1
    assert shared_experts_gate.seen_shape == (6, 16)
    assert global_tp_group.all_reduce_calls == 0
    assert mlp_tp_group.all_reduce_calls == 1

    fused_moe = _make_fake_fused_moe.last_instance
    assert fused_moe is not None
    assert fused_moe.forward_inputs == [((3, 16), (3, 2), (3, 2), True)]


def test_parallel_moe_shared_expert_tp_without_dp_transform():
    gate = _make_fake_gate(top_k=2)
    shared_experts = _make_spy_identity()
    module = SimpleNamespace(
        gate=gate,
        top_k=2,
        norm_topk_prob=False,
        experts=torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)]),
        shared_experts=shared_experts,
        shared_experts_gate=None,
    )
    moe_config = MoEConfig(
        module_name="FakeMoE",
    )

    with patch("tensor_cast.layers.moe_layer.FusedMoETensorCast", _make_fake_fused_moe):
        moe_layer = MoELayer(moe_config, module)
        global_tp_group = _FakeParallelGroup(world_size=2, rank_in_group=0, name="tp")
        mlp_tp_group = _FakeParallelGroup(world_size=4, rank_in_group=0, name="mlp_tp")
        parallel_moe = ParallelMoELayer(
            module=moe_layer,
            global_dp_group=_FakeParallelGroup(world_size=2),
            global_tp_group=global_tp_group,
            shared_expert_tp_group=mlp_tp_group,
            ep_group=_FakeParallelGroup(world_size=2, rank_in_group=0),
            num_external_shared_experts=0,
            num_redundant_experts=0,
        )

        hidden_states = torch.empty(1, 6, 16, device="meta", dtype=torch.float16)
        output = parallel_moe(hidden_states)

    assert output.shape == (1, 6, 16)
    assert parallel_moe.transform_dp_group is False
    assert gate.seen_shape == (6, 16)
    assert shared_experts.call_count == 1
    assert shared_experts.seen_shape == (6, 16)
    assert global_tp_group.all_reduce_calls == 0
    assert mlp_tp_group.all_reduce_calls == 1

    fused_moe = _make_fake_fused_moe.last_instance
    assert fused_moe is not None
    assert fused_moe.forward_inputs == [((6, 16), (6, 2), (6, 2), True)]


def test_parallel_moe_shared_expert_global_tp_uses_all_reduce_on_full_tokens():
    gate = _make_fake_gate(top_k=2)
    shared_experts = _make_spy_identity()
    module = SimpleNamespace(
        gate=gate,
        top_k=2,
        norm_topk_prob=False,
        experts=torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)]),
        shared_experts=shared_experts,
        shared_experts_gate=None,
    )
    group = _FakeParallelGroup(world_size=2, rank_in_group=0, name="global_tp")

    with patch("tensor_cast.layers.moe_layer.FusedMoETensorCast", _make_fake_fused_moe):
        parallel = ParallelMoELayer(
            MoELayer(MoEConfig(module_name="FakeMoE"), module),
            global_dp_group=_FakeParallelGroup(world_size=2),
            global_tp_group=group,
            shared_expert_tp_group=group,
            ep_group=_FakeParallelGroup(world_size=2, rank_in_group=0),
            num_external_shared_experts=0,
            num_redundant_experts=0,
        )
        output = parallel(torch.empty(1, 6, 16, device="meta", dtype=torch.float16))

    assert output.shape == (1, 6, 16)
    assert shared_experts.seen_shape == (6, 16)
    assert group.all_reduce_shapes == [(6, 16)]
    assert group.all_gather_shapes == []
    assert group.reduce_scatter_shapes == []


# ---------------------------------------------------------------------------
# Tests for non-shared-expert-tp EP path with gate_returns_raw_logits=True
# (GLM5-style: gate on full packed-local tokens, router_logits pad+sliced
#  inside route(), hidden_states sliced by _dp_transform_enter afterwards)
# ---------------------------------------------------------------------------


def _make_router_test_layer(gate, *, raw_logits=True, gate_router=None):
    config = MoEConfig(module_name="FakeMoE", gate_returns_raw_logits=raw_logits, gate_router=gate_router)
    return MoELayer(config, SimpleNamespace(gate=gate, top_k=1))


@pytest.mark.parametrize(
    "kwargs,bias,expected",
    [
        pytest.param({}, None, [257.5, 2.0], id="default-fp32"),
        pytest.param({"use_bf16_router": False}, None, [257.5, 2.0], id="explicit-fp32"),
        pytest.param({"use_bf16_router": True}, None, [257.0, 2.0], id="opt-in-bf16"),
        pytest.param({"use_bf16_router": True}, [-1.0, 2.0], [256.0, 4.0], id="bf16-with-bias"),
    ],
)
def test_router_linear_logits(kwargs, bias, expected):
    gate = torch.nn.Linear(3, 2, bias=bias is not None)
    with torch.no_grad():
        gate.weight.copy_(torch.tensor([[256.5, 1.0, 0.0], [1.0, -1.0, 2.0]]))
        if bias is not None:
            gate.bias.copy_(torch.tensor(bias))
    layer = _make_router_test_layer(gate)
    logits, _, _ = layer.route(torch.ones(1, 3), return_logits=True, **kwargs)
    torch.testing.assert_close(logits, torch.tensor([expected]))


@pytest.mark.parametrize("raw_logits,custom_router", [(False, False), (True, True)])
def test_bf16_router_rejects_routing_that_bypasses_projection(raw_logits, custom_router):
    def gate_router(*args, **kwargs):
        pytest.fail("BF16 routing must reject the custom router before calling it")

    layer = _make_router_test_layer(
        torch.nn.Linear(2, 2), raw_logits=raw_logits, gate_router=gate_router if custom_router else None
    )
    with pytest.raises(ValueError, match="raw logits without a custom router"):
        layer.route(torch.ones(1, 2), use_bf16_router=True)


def test_bf16_router_rejects_a_nonlinear_gate_instead_of_bypassing_its_forward():
    class NonlinearGate(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x).square(), None

    gate = NonlinearGate(2, 2)
    layer = _make_router_test_layer(gate)
    x = torch.ones(1, 2)
    logits, _, _ = layer.route(x, return_logits=True)
    torch.testing.assert_close(logits, gate(x)[0])
    with pytest.raises(ValueError, match="standard torch.nn.Linear"):
        layer.route(x, use_bf16_router=True)


def test_raw_logits_non_shared_ep_gate_sees_full_tokens():
    """Gate must receive pre-TP-slice token count (27), not post-slice (7)."""
    top_k = 2
    tp_size = 4
    seq_len = 27  # packed local tokens; pad to 28 then slice to 7 per TP rank
    gate = _make_fake_gate(top_k=top_k, tp_size=tp_size, shard_by_tp=False)
    module = SimpleNamespace(
        gate=gate,
        top_k=top_k,
        norm_topk_prob=False,
        experts=torch.nn.ModuleList([torch.nn.Identity() for _ in range(8)]),
        shared_experts=None,
        shared_experts_gate=None,
    )
    moe_config = MoEConfig(module_name="FakeMoE", gate_returns_raw_logits=True)

    with patch("tensor_cast.layers.moe_layer.FusedMoETensorCast", _make_fake_fused_moe):
        moe_layer = MoELayer(moe_config, module)
        parallel_moe = ParallelMoELayer(
            module=moe_layer,
            global_dp_group=_FakeParallelGroup(world_size=1),
            global_tp_group=_FakeParallelGroup(world_size=tp_size, rank_in_group=0),
            shared_expert_tp_group=_FakeParallelGroup(world_size=tp_size, rank_in_group=0),
            ep_group=_FakeParallelGroup(world_size=tp_size, rank_in_group=0),
            num_external_shared_experts=0,
            num_redundant_experts=0,
        )

        hidden_states = torch.empty(seq_len, 16, device="meta", dtype=torch.float16)
        output = parallel_moe(hidden_states)

    assert output.shape == (seq_len, 16)
    # Gate must see the full packed-local token count, not the TP-sliced count.
    assert gate.seen_shape == (seq_len, 16), f"gate saw {gate.seen_shape}, want ({seq_len}, 16)"

    # fused_moe receives hidden_states after _dp_transform_enter:
    # 27 -> pad to 28 -> slice by tp_size=4 -> 7 tokens per rank.
    expected_local_tokens = (seq_len + tp_size - 1) // tp_size
    fused_moe = _make_fake_fused_moe.last_instance
    assert fused_moe is not None
    assert fused_moe.forward_inputs[0][0] == (expected_local_tokens, 16), (
        f"fused_moe saw {fused_moe.forward_inputs[0][0]}, want ({expected_local_tokens}, 16)"
    )


def test_raw_logits_non_shared_ep_small_seq_len_pad_boundary():
    """seq_len=1 with tp_size=4: pad to 4, slice to 1; gate still sees 1 token."""
    top_k = 2
    tp_size = 4
    seq_len = 1
    gate = _make_fake_gate(top_k=top_k, tp_size=tp_size, shard_by_tp=False)
    module = SimpleNamespace(
        gate=gate,
        top_k=top_k,
        norm_topk_prob=False,
        experts=torch.nn.ModuleList([torch.nn.Identity() for _ in range(8)]),
        shared_experts=None,
        shared_experts_gate=None,
    )
    moe_config = MoEConfig(module_name="FakeMoE", gate_returns_raw_logits=True)

    with patch("tensor_cast.layers.moe_layer.FusedMoETensorCast", _make_fake_fused_moe):
        moe_layer = MoELayer(moe_config, module)
        parallel_moe = ParallelMoELayer(
            module=moe_layer,
            global_dp_group=_FakeParallelGroup(world_size=1),
            global_tp_group=_FakeParallelGroup(world_size=tp_size, rank_in_group=0),
            shared_expert_tp_group=_FakeParallelGroup(world_size=tp_size, rank_in_group=0),
            ep_group=_FakeParallelGroup(world_size=tp_size, rank_in_group=0),
            num_external_shared_experts=0,
            num_redundant_experts=0,
        )

        hidden_states = torch.empty(seq_len, 16, device="meta", dtype=torch.float16)
        output = parallel_moe(hidden_states)

    assert output.shape == (seq_len, 16)
    assert gate.seen_shape == (seq_len, 16)

    # 1 -> pad to 4 -> slice to 1 per rank (rank 0 gets index [0:1])
    fused_moe = _make_fake_fused_moe.last_instance
    assert fused_moe is not None
    assert fused_moe.forward_inputs[0][0] == (seq_len, 16)


def test_raw_logits_non_shared_ep_no_dp_transform():
    """transform_dp_group=False with gate_returns_raw_logits=True: _inner runs directly."""
    top_k = 2
    tp_size = 4
    seq_len = 6
    gate = _make_fake_gate(top_k=top_k, tp_size=tp_size, shard_by_tp=False)
    module = SimpleNamespace(
        gate=gate,
        top_k=top_k,
        norm_topk_prob=False,
        experts=torch.nn.ModuleList([torch.nn.Identity() for _ in range(8)]),
        shared_experts=None,
        shared_experts_gate=None,
    )
    moe_config = MoEConfig(module_name="FakeMoE", gate_returns_raw_logits=True)

    with patch("tensor_cast.layers.moe_layer.FusedMoETensorCast", _make_fake_fused_moe):
        moe_layer = MoELayer(moe_config, module)
        # dp_group.world_size == ep_group.world_size → transform_dp_group=False
        parallel_moe = ParallelMoELayer(
            module=moe_layer,
            global_dp_group=_FakeParallelGroup(world_size=tp_size),
            global_tp_group=_FakeParallelGroup(world_size=tp_size, rank_in_group=0),
            shared_expert_tp_group=_FakeParallelGroup(world_size=tp_size, rank_in_group=0),
            ep_group=_FakeParallelGroup(world_size=tp_size, rank_in_group=0),
            num_external_shared_experts=0,
            num_redundant_experts=0,
        )

        hidden_states = torch.empty(seq_len, 16, device="meta", dtype=torch.float16)
        output = parallel_moe(hidden_states)

    assert parallel_moe.transform_dp_group is False
    assert output.shape == (seq_len, 16)
    # No TP slice: gate and fused_moe both see the full token count.
    assert gate.seen_shape == (seq_len, 16)
    fused_moe = _make_fake_fused_moe.last_instance
    assert fused_moe is not None
    assert fused_moe.forward_inputs[0][0] == (seq_len, 16)


def test_raw_logits_false_non_shared_ep_regression():
    """gate_returns_raw_logits=False path must be unaffected: gate sees post-slice tokens.

    Uses 3D input (1, seq_len, 16) to also exercise the flatten/unflatten
    reshape path in forward(), covering origin_shape[:2] view restore.
    """
    top_k = 2
    tp_size = 2
    seq_len = 6
    gate = _make_fake_gate(top_k=top_k, tp_size=tp_size, shard_by_tp=False)
    module = SimpleNamespace(
        gate=gate,
        top_k=top_k,
        norm_topk_prob=False,
        experts=torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)]),
        shared_experts=None,
        shared_experts_gate=None,
    )
    moe_config = MoEConfig(module_name="FakeMoE")

    with patch("tensor_cast.layers.moe_layer.FusedMoETensorCast", _make_fake_fused_moe):
        moe_layer = MoELayer(moe_config, module)
        parallel_moe = ParallelMoELayer(
            module=moe_layer,
            global_dp_group=_FakeParallelGroup(world_size=1),
            global_tp_group=_FakeParallelGroup(world_size=tp_size, rank_in_group=0),
            shared_expert_tp_group=_FakeParallelGroup(world_size=tp_size, rank_in_group=0),
            ep_group=_FakeParallelGroup(world_size=tp_size, rank_in_group=0),
            num_external_shared_experts=0,
            num_redundant_experts=0,
        )

        hidden_states = torch.empty(1, seq_len, 16, device="meta", dtype=torch.float16)
        output = parallel_moe(hidden_states)

    assert output.shape == (1, seq_len, 16)
    # False path: _dp_transform_enter runs first, gate sees sliced token count.
    assert gate.seen_shape == ((seq_len + tp_size - 1) // tp_size, 16)


def _w8a8_dispatch_fixture(enabled=True, ep_size=2, per_token=True):
    from tensor_cast.layers.quant_linear import TensorCastQuantLinear
    from tensor_cast.model_config import LinearQuantConfig, LinearQuantType, QuantGranularity, QuantScheme
    from tensor_cast.parallel_group import ParallelGroup

    class Expert(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.swiglu_limit = 7.0
            for name, k, n in (("gate_proj", 16, 8), ("up_proj", 16, 8), ("down_proj", 8, 16)):
                linear = torch.nn.Linear(k, n, bias=False, device="meta", dtype=torch.bfloat16)
                config = LinearQuantConfig(
                    quant_type=LinearQuantType.W8A8,
                    weight_scale=torch.ones(n, 1, device="meta", dtype=torch.float32),
                    dynamic_quant_granularity=QuantGranularity.PER_SAMPLE if per_token else QuantGranularity.PER_TENSOR,
                    dynamic_quant_scheme=QuantScheme.SYMMETRIC,
                    out_dtype=torch.bfloat16,
                )
                setattr(self, name, TensorCastQuantLinear(linear, config))

        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    experts = torch.nn.ModuleList(Expert() for _ in range(4))
    return FusedMoETensorCast(
        MoEConfig(module_name="mlp", dispatch_with_quant=enabled),
        experts,
        None,
        None,
        2,
        ep_group=ParallelGroup(0, [list(range(ep_size))], ep_size),
    )


@pytest.mark.parametrize("per_token", [False, True])
def test_ascend_w8a8_dispatch_has_three_collectives_and_fused_requant(per_token):
    from torch.fx.experimental.proxy_tensor import make_fx

    module = _w8a8_dispatch_fixture(per_token=per_token)
    original_splits = module.get_split_sizes(16, 2)
    x = torch.empty(8, 16, device="meta", dtype=torch.bfloat16)
    indices = torch.empty(8, 2, device="meta", dtype=torch.int32)
    weights = torch.empty(8, 2, device="meta", dtype=torch.float32)
    graph = make_fx(module)(x, indices, weights)
    collectives = [node for node in graph.graph.nodes if node.target == torch.ops.tensor_cast.all_to_all.default]
    assert len(collectives) == 3
    assert [node.args[0].meta["val"].dtype for node in collectives] == [torch.float32, torch.int8, torch.bfloat16]
    assert [node.args[0].meta["val"].numel() for node in collectives[:2]] == [16, 16 * 16]
    assert module.get_split_sizes(16, 2) == original_splits
    assert len([node for node in graph.graph.nodes if node.target == torch.ops.tensor_cast.all_gather.default]) == 1
    assert (
        len(
            [
                node
                for node in graph.graph.nodes
                if node.target == torch.ops.tensor_cast.dynamic_quantize_symmetric.default
            ]
        )
        == 1
    )
    up = next(
        node for node in graph.graph.nodes if node.target == torch.ops.tensor_cast.grouped_matmul_quant_swiglu.quantized
    )
    assert up.meta["val"][0].dtype == torch.int8
    assert up.meta["val"][1].dtype == torch.float32
    assert any(node.target == torch.ops.tensor_cast.grouped_matmul_quant.packed for node in graph.graph.nodes)
    assert up.meta["val"][1].numel() == up.meta["val"][0].shape[0]
    assert up.args[8] == 7.0
    output = next(node for node in graph.graph.nodes if node.op == "output")
    assert output.args[0].meta["val"].shape == x.shape
    assert output.args[0].meta["val"].dtype == x.dtype


@pytest.mark.parametrize("enabled,ep_size", [(False, 2), (True, 1)])
def test_quantized_ep_dispatch_is_opt_in_and_requires_expert_parallel(enabled, ep_size):
    assert not _w8a8_dispatch_fixture(enabled, ep_size)._quantized_dispatch_experts


def _plain_ep_moe_fixture(ep_size=2, real_experts=False, hidden=16):
    from tensor_cast.parallel_group import ParallelGroup

    if real_experts:
        # A real expert GEMM keeps expert compute in the graph, so compile-mode
        # regressions can assert the pass pipeline does not erase the expert
        # charge (PR #1167 review: identity experts cannot guard that).
        class Expert(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(hidden, hidden, bias=False, device="meta", dtype=torch.bfloat16)

            def forward(self, x):
                return self.proj(x)

    else:

        class Expert(torch.nn.Module):
            def forward(self, x):
                return x

    experts = torch.nn.ModuleList(Expert() for _ in range(4))
    return FusedMoETensorCast(
        MoEConfig(module_name="mlp"),
        experts,
        None,
        None,
        2,
        ep_group=ParallelGroup(0, [list(range(ep_size))], ep_size),
    )


@pytest.mark.parametrize(
    "threshold,tokens,expect_comm,expect_a2a",
    [
        (4, 4, 2, 0),  # at or below threshold -> one moe_allgather_comm per dispatch/combine direction
        (4, 64, 0, 2),  # above threshold -> plain all_to_all
        (0, 4, 0, 2),  # disabled -> plain all_to_all even for tiny batches
        (3, 3, 2, 0),  # boundary: tokens == threshold -> fast path
    ],
)
def test_moe_small_batch_allgather_switch(threshold, tokens, expect_comm, expect_a2a):
    """Below moe_allgather_token_threshold, dispatch/combine route via the
    dedicated moe_allgather_comm billing op (issue #660).
    """
    from torch.fx.experimental.proxy_tensor import make_fx

    from tensor_cast import config as tensor_cast_config

    module = _plain_ep_moe_fixture(ep_size=2)
    x = torch.empty(tokens, 16, device="meta", dtype=torch.bfloat16)
    indices = torch.empty(tokens, 2, device="meta", dtype=torch.int32)
    weights = torch.empty(tokens, 2, device="meta", dtype=torch.float32)

    old = tensor_cast_config.moe_comm.allgather_token_threshold
    tensor_cast_config.moe_comm.allgather_token_threshold = threshold
    try:
        graph = make_fx(module)(x, indices, weights)
    finally:
        tensor_cast_config.moe_comm.allgather_token_threshold = old

    output = next(node for node in graph.graph.nodes if node.op == "output")
    assert output.args[0].meta["val"].shape == x.shape

    a2a_nodes = [n for n in graph.graph.nodes if n.target == torch.ops.tensor_cast.all_to_all.default]
    comm_nodes = [n for n in graph.graph.nodes if n.target == torch.ops.tensor_cast.moe_allgather_comm.default]
    assert len(comm_nodes) == expect_comm
    assert len(a2a_nodes) == expect_a2a


def test_moe_allgather_comm_keeps_routing_and_expert_shapes():
    """The fast path must not DCE the routing op nor disturb expert-compute
    shapes: init_routing_v2 feeds the billing op, whose output keeps the
    routed row budget (compile-mode regression for issue #660).
    """
    from torch.fx.experimental.proxy_tensor import make_fx

    from tensor_cast import config as tensor_cast_config

    module = _plain_ep_moe_fixture(ep_size=2)
    tokens, hidden, top_k = 4, 16, 2
    x = torch.empty(tokens, hidden, device="meta", dtype=torch.bfloat16)
    indices = torch.empty(tokens, top_k, device="meta", dtype=torch.int32)
    weights = torch.empty(tokens, top_k, device="meta", dtype=torch.float32)

    old = tensor_cast_config.moe_comm.allgather_token_threshold
    tensor_cast_config.moe_comm.allgather_token_threshold = tokens
    try:
        graph = make_fx(module)(x, indices, weights)
    finally:
        tensor_cast_config.moe_comm.allgather_token_threshold = old

    routing_nodes = [n for n in graph.graph.nodes if n.target == torch.ops.tensor_cast.init_routing_v2.default]
    assert len(routing_nodes) == 1, "fast path must keep the routing op for its compute charge"

    comm_nodes = [n for n in graph.graph.nodes if n.target == torch.ops.tensor_cast.moe_allgather_comm.default]
    assert len(comm_nodes) == 2
    # dispatch direction: routed (init_routing_v2) is consumed, out rows = routed budget
    dispatch_comm = comm_nodes[0]
    assert dispatch_comm.args[0] is routing_nodes[0]
    assert dispatch_comm.args[1] is next(iter(graph.graph.nodes))  # payload = original tokens
    assert dispatch_comm.meta["val"].shape[0] == tokens * top_k
    # combine direction: out rows = the same routed budget the all_to_all path
    # produces (unpermute consumes M_total rows); the payload is the FULL
    # local-expert output tensor this rank computed (no clamped slice — a hot
    # rank's larger share is billed in full; == routed budget under the
    # balanced fixture).
    combine_comm = comm_nodes[1]
    assert combine_comm.meta["val"].shape[0] == tokens * top_k
    assert combine_comm.args[0] is combine_comm.args[1]  # routed == payload: the whole expert output
    assert combine_comm.args[1].meta["val"].shape[0] == tokens * top_k


def test_moe_allgather_fast_path_survives_full_compile_pipeline():
    """Compile-mode regression through the real pass pipeline (PR #1167 review).

    The make_fx-level test above guards fast-path *shapes* on the traced graph;
    this one runs the full torch.compile(get_backend()) pipeline with real
    expert GEMMs and asserts the pass chain does not erase the routing,
    communication, or expert charges — the failure mode that motivated the
    opaque billing op (an all_gather+slice+cat composition was folded away and
    silently dropped the collective, GMM, and routing billing).
    """
    import torch._dynamo

    from tensor_cast import config as tensor_cast_config
    from tensor_cast.compilation import get_backend
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.runtime import Runtime

    a2a = str(torch.ops.tensor_cast.all_to_all.default)
    comm = str(torch.ops.tensor_cast.moe_allgather_comm.default)
    routing = str(torch.ops.tensor_cast.init_routing_v2.default)
    unpermute = str(torch.ops.tensor_cast.unpermute_tokens.default)
    gmm = str(torch.ops.tensor_cast.grouped_matmul.default)

    def run_compiled(threshold):
        torch._dynamo.reset()
        module = _plain_ep_moe_fixture(ep_size=2, real_experts=True)
        compiled = torch.compile(module, backend=get_backend(), fullgraph=True)
        tokens, hidden, top_k = 4, 16, 2
        x = torch.empty(tokens, hidden, device="meta", dtype=torch.bfloat16)
        indices = torch.empty(tokens, top_k, device="meta", dtype=torch.int32)
        weights = torch.empty(tokens, top_k, device="meta", dtype=torch.float32)
        old = tensor_cast_config.moe_comm.allgather_token_threshold
        tensor_cast_config.moe_comm.allgather_token_threshold = threshold
        try:
            with Runtime([], TEST_DEVICE) as runtime, torch.no_grad():
                compiled(x, indices, weights)
        finally:
            tensor_cast_config.moe_comm.allgather_token_threshold = old
            torch._dynamo.reset()
        counts = {}
        for info in runtime.op_invoke_infos:
            name = str(info.func)
            counts[name] = counts.get(name, 0) + 1
        return counts

    counts_off = run_compiled(0)  # plain all_to_all path
    counts_on = run_compiled(4)  # tokens // top_k == 4 <= threshold -> fast path

    # Communication switches per direction and nothing else changed:
    assert counts_off.get(a2a, 0) == 2
    assert counts_off.get(comm, 0) == 0
    assert counts_on.get(a2a, 0) == 0
    assert counts_on.get(comm, 0) == 2
    # The routing charge survives the pass pipeline in both modes.
    assert counts_off.get(routing, 0) == 1
    assert counts_on.get(routing, 0) == 1
    # The expert GEMM charge survives the pass pipeline (the real-expert linear
    # is fused into grouped_matmul by the GMM pass — exactly the E2E surface)
    # and is identical across modes (billing invariance: the fast path only
    # replaces the collectives).
    assert counts_on.get(gmm, 0) >= 1, "real-expert fixture must keep at least one expert GEMM"
    assert counts_off.get(gmm, 0) == counts_on.get(gmm, 0)
    # The unpermute shape contract (fast-path output rows) is preserved.
    assert counts_off.get(unpermute, 0) == counts_on.get(unpermute, 0) == 1


def test_quantized_dispatch_threshold_warns_at_build_time_and_keeps_all_to_all(caplog):
    """PR #1167 review: the quantized-dispatch/threshold warning must be visible
    under torch.compile — the previous forward-time check was compile-blind
    (``not torch.compiler.is_compiling()``) and silently dropped the knob — and
    the quantized path must keep all_to_all regardless of the threshold.
    """
    import logging

    import torch._dynamo

    from tensor_cast import config as tensor_cast_config
    from tensor_cast.compilation import get_backend
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.layers import moe_layer
    from tensor_cast.runtime import Runtime

    a2a = str(torch.ops.tensor_cast.all_to_all.default)
    comm = str(torch.ops.tensor_cast.moe_allgather_comm.default)

    old_threshold = tensor_cast_config.moe_comm.allgather_token_threshold
    tensor_cast_config.moe_comm.allgather_token_threshold = 4
    # Reset the process-wide once-flag so this test observes the warning even
    # if an earlier test in the same process already triggered it.
    moe_layer._quantized_allgather_threshold_warned = False
    try:
        with caplog.at_level(logging.WARNING, logger="tensor_cast.layers.moe_layer"):
            torch._dynamo.reset()
            # Build time is outside any Dynamo capture: the warning fires here
            # and therefore also covers compiled execution.
            fixture = _w8a8_dispatch_fixture(enabled=True, ep_size=2)
            compiled = torch.compile(fixture, backend=get_backend(), fullgraph=True)
            x = torch.empty(4, 16, device="meta", dtype=torch.bfloat16)
            indices = torch.empty(4, 2, device="meta", dtype=torch.int32)
            weights = torch.empty(4, 2, device="meta", dtype=torch.float32)
            with Runtime([], TEST_DEVICE) as runtime, torch.no_grad():
                compiled(x, indices, weights)
            torch._dynamo.reset()
        assert any("dispatch_with_quant" in rec.message for rec in caplog.records), (
            "build-time warning must fire for the quantized dispatch + threshold combination"
        )
        counts = {}
        for info in runtime.op_invoke_infos:
            name = str(info.func)
            counts[name] = counts.get(name, 0) + 1
        # The quantized dispatch path always uses all_to_all; the threshold has
        # no effect here (and must not introduce the fast-path billing op).
        assert counts.get(a2a, 0) >= 2
        assert counts.get(comm, 0) == 0
    finally:
        tensor_cast_config.moe_comm.allgather_token_threshold = old_threshold
        moe_layer._quantized_allgather_threshold_warned = False


def test_moe_allgather_comm_estimator_bills_payload_gather():
    """The billing op charges a single AllGather of the original-token payload
    (not the routed expansion) and tags statistics as moe_allgather.*.
    """
    from tensor_cast.device import DeviceProfile
    from tensor_cast.performance_model.op_estimator_registry import get_op_estimator
    from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo

    device_profile = DeviceProfile.all_device_profiles["ATLAS_800_A3_752T_128G_DIE"]
    routed = torch.empty(8, 16, device="meta", dtype=torch.bfloat16)  # top_k-expanded
    payload = torch.empty(4, 16, device="meta", dtype=torch.bfloat16)  # original tokens
    out = torch.empty(8, 16, device="meta", dtype=torch.bfloat16)
    rank, group = 0, [0, 1]

    comm_info = OpInvokeInfo(
        torch.ops.tensor_cast.moe_allgather_comm.default,
        (routed, payload, 8, rank, group),
        None,
        out,
    )
    estimator = get_op_estimator(comm_info.func, None)
    result = estimator(comm_info, device_profile)

    expected_info = OpInvokeInfo(
        torch.ops.tensor_cast.all_gather.default,
        (payload, 0, rank, group),
        None,
        payload,
    )
    expected = get_op_estimator(expected_info.func, None)(expected_info, device_profile)
    assert result.execution_time_s == expected.execution_time_s
    assert result.statistics["moe_allgather.algorithm"] == expected.statistics["algorithm"]
    assert result.statistics["moe_allgather.message_size_bytes"] == payload.numel() * payload.element_size()


def _dfc_bf16_result(x, expert_indices, rank, rank_group):
    from tensor_cast.device import DeviceProfile
    from tensor_cast.performance_model.op_estimator_registry import get_op_estimator
    from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo

    gmm1_w = [torch.empty((x.shape[-1], 32), device="meta", dtype=torch.bfloat16)]
    gmm2_w = [torch.empty((32, x.shape[-1]), device="meta", dtype=torch.bfloat16)]
    args = (x, expert_indices, gmm1_w, [None], gmm2_w, [None], rank, rank_group)
    out = torch.ops.tensor_cast.dispatch_ffn_combine.default(*args)
    info = OpInvokeInfo(torch.ops.tensor_cast.dispatch_ffn_combine.default, args, None, out)
    device_profile = DeviceProfile.all_device_profiles["ATLAS_800_A3_752T_128G_DIE"]
    estimator = get_op_estimator(info.func, None)
    return estimator(info, device_profile)


def test_dfc_estimator_skipped_comm_block_defines_comm_mode():
    """Regression (issue #660 review): ``comm_mode`` must be defined even when
    the EP comm block is skipped (ep_size == 1 or M_total == 0).
    """
    x = torch.empty(4, 16, device="meta", dtype=torch.bfloat16)
    indices = torch.empty(4, 2, device="meta", dtype=torch.int32)

    # ep_size == 1: no communication at all, statistics must still carry comm_mode.
    result = _dfc_bf16_result(x, indices, 0, [0])
    assert result.statistics["comm_mode"] == "all_to_all"
    assert result.statistics["comm_time_s"] == 0.0

    # M_total == 0: empty routed batch.
    empty_indices = torch.empty(0, 2, device="meta", dtype=torch.int32)
    result = _dfc_bf16_result(x, empty_indices, 0, [0, 1])
    assert result.statistics["comm_mode"] == "all_to_all"
    assert result.statistics["comm_time_s"] == 0.0


def test_dfc_estimator_fast_path_bills_dispatch_and_combine_payloads():
    """Fast path parity with the graph-level moe_allgather_comm call sites:
    the dispatch AllGather payload is the original tokens (local_tokens x
    hidden), the combine payload is the local-expert outputs
    (local_tokens * top_k rows).
    """
    from tensor_cast import config as tensor_cast_config
    from tensor_cast.device import DeviceProfile
    from tensor_cast.performance_model.op_estimator_registry import get_op_estimator
    from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo

    x = torch.empty(4, 16, device="meta", dtype=torch.bfloat16)
    indices = torch.empty(4, 2, device="meta", dtype=torch.int32)

    old = tensor_cast_config.moe_comm.allgather_token_threshold
    tensor_cast_config.moe_comm.allgather_token_threshold = 4
    try:
        result = _dfc_bf16_result(x, indices, 0, [0, 1])
    finally:
        tensor_cast_config.moe_comm.allgather_token_threshold = old

    assert result.statistics["comm_mode"] == "moe_allgather"

    device_profile = DeviceProfile.all_device_profiles["ATLAS_800_A3_752T_128G_DIE"]

    def _gather_time(rows):
        payload = torch.empty(rows, 16, device="meta", dtype=torch.bfloat16)
        gather_info = OpInvokeInfo(
            torch.ops.tensor_cast.all_gather.default,
            (payload, 0, 0, [0, 1]),
            None,
            payload,
        )
        return get_op_estimator(gather_info.func, None)(gather_info, device_profile).execution_time_s

    expected = _gather_time(4) + _gather_time(4 * 2)
    assert result.statistics["comm_time_s"] == expected


@pytest.mark.parametrize("ep_size", [1, 2])
def test_shared_expert_local_tp_restores_owner_tokens_without_reducing_routed(ep_size):
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    remote = torch.tensor([[10.0, 20.0], [30.0, 40.0]])

    from copy import deepcopy
    from tensor_cast.layers.parallel_linear import ColumnParallelLinear, RowParallelLinear

    class SharedMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(2, 4, bias=False)
            self.up_proj = torch.nn.Linear(2, 4, bias=False)
            self.down_proj = torch.nn.Linear(4, 2, bias=False)
            with torch.no_grad():
                for projection in (self.gate_proj, self.up_proj, self.down_proj):
                    projection.weight.copy_(torch.arange(8).reshape_as(projection.weight) / 10)

        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    dense = SharedMLP()
    gathered_input = torch.cat((hidden.flatten(0, -2), remote), dim=0)

    def make_shard(group):
        shard = deepcopy(dense)
        shard.gate_proj = ColumnParallelLinear(shard.gate_proj, group, group)
        shard.up_proj = ColumnParallelLinear(shard.up_proj, group, group)
        shard.down_proj = RowParallelLinear(shard.down_proj, group, group, reduce_output=False)
        return shard

    remote_shard = make_shard(_FakeParallelGroup(2, 1))

    class SharedGroup(_FakeParallelGroup):
        def all_gather(self, input_, dim=0):
            self.all_gather_shapes.append((tuple(input_.shape), dim))
            assert dim == 0
            torch.testing.assert_close(input_, hidden.flatten(0, -2))
            return gathered_input

        def reduce_scatter(self, partial, dim=0):
            self.reduce_scatter_shapes.append((tuple(partial.shape), dim))
            summed = partial + remote_shard(gathered_input)
            torch.testing.assert_close(summed, dense(gathered_input))
            return summed.chunk(self.world_size, dim=dim)[0]

    class Gate(torch.nn.Module):
        def forward(self, x):
            shape = (*x.shape[:-1], 1)
            return torch.zeros(shape, dtype=torch.int64), torch.ones(shape)

    shared_group = SharedGroup(2)
    module = SimpleNamespace(
        gate=Gate(),
        top_k=1,
        norm_topk_prob=False,
        experts=torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)]),
        shared_experts=make_shard(shared_group),
        shared_experts_gate=None,
    )
    with patch("tensor_cast.layers.moe_layer.FusedMoETensorCast", _make_fake_fused_moe):
        parallel = ParallelMoELayer(
            MoELayer(MoEConfig(module_name="FakeMoE"), module),
            _FakeParallelGroup(2),
            _FakeParallelGroup(1),
            shared_group,
            _FakeParallelGroup(ep_size),
            0,
            0,
            shared_expert_local_tp=True,
        )
        torch.testing.assert_close(parallel(hidden), hidden + dense(hidden))
    assert shared_group.all_reduce_calls == 0
    assert shared_group.all_gather_shapes == [((2, 2), 0)]
    assert shared_group.reduce_scatter_shapes == [((4, 2), 0)]
    fused_moe = _make_fake_fused_moe.last_instance
    assert fused_moe is not None
    expected_routed_shape = (4, 2) if ep_size == 1 else (1, 2, 2)
    assert fused_moe.forward_inputs == [
        (expected_routed_shape, (*expected_routed_shape[:-1], 1), (*expected_routed_shape[:-1], 1), True)
    ]
