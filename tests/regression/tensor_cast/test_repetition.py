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

import pytest
import torch
from parameterized import parameterized
from tensor_cast import config
from tensor_cast.compilation import get_backend
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.device import TEST_DEVICE
from tensor_cast.layers.attention import AttentionTensorCast
from tensor_cast.layers.internal import CopyLayerWrapper, RegionMarkerWrapper
from tensor_cast.layers.mtp import MtpWrapper
from tensor_cast.layers.sampler import SamplingMetadata
from tensor_cast.model_config import ModelConfig, ParallelConfig, QuantConfig
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.memory_tracker import MemoryTracker
from tensor_cast.runtime import Runtime
from tensor_cast.transformers.custom_model_registry import get_mtp_block_module_name
from tensor_cast.transformers.model import TransformerModel
from tensor_cast.transformers.transformations import maybe_reuse_layers

from .conftest import get_session_hf_config
from .test_common import (
    assert_close,
    create_mla_metadata_and_kv_cache,
    get_cached_build_model,
    has_submodule_with_cls_name,
)

# Core repetition layer-behavior assertions were moved to the unified entry in test_layers.py.


def test_copy_region_v2_uses_current_input_and_representative_output_template():
    class SliceLayer(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states[:, :2]

    representative = RegionMarkerWrapper(region_id=7, layer=SliceLayer())
    copied = CopyLayerWrapper(region_id=7, layer=SliceLayer(), representative=representative)

    representative_output = representative(torch.empty(1, 4, 8, device="meta"))
    copied_output = copied(torch.empty(1, 6, 8, device="meta"))

    assert representative_output.shape == (1, 2, 8)
    assert copied_output.shape == representative_output.shape
    assert copied_output.shape != (1, 6, 8)
    assert "_region_output_template" not in representative.state_dict()


@pytest.mark.parametrize("is_compile_enabled", [False, True])
def test_compiled_mtp_layers_do_not_use_region_replay(monkeypatch, is_compile_enabled):
    class FakeMtpWrapper(MtpWrapper):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self._inner = torch.nn.Identity()
            self.hf_config = SimpleNamespace(model_type="test")
            self.mtp = torch.nn.Module()
            self.mtp.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(3)])

    mtp_wrapper = FakeMtpWrapper()
    monkeypatch.setattr("tensor_cast.transformers.transformations.get_visual_layers", lambda _model: None)
    model = SimpleNamespace(
        model_config=SimpleNamespace(enable_repetition=True, is_compile_enabled=is_compile_enabled),
        is_vl_model=False,
        _inner=mtp_wrapper,
        unwrap=lambda: SimpleNamespace(),
    )

    maybe_reuse_layers(model)

    mtp_layers = model._inner.mtp.layers
    if is_compile_enabled:
        assert all(isinstance(layer, torch.nn.Linear) for layer in mtp_layers)
    else:
        assert isinstance(mtp_layers[0], RegionMarkerWrapper)
        assert all(isinstance(layer, CopyLayerWrapper) for layer in mtp_layers[1:])


def test_glm5_indexer_flow_layers_are_not_reused(monkeypatch):
    class FakeAttention(torch.nn.Module):
        def __init__(self, layer_idx, skip_topk=False, next_skip_topk=False):
            super().__init__()
            self.layer_idx = layer_idx
            self.skip_topk = skip_topk
            self.next_skip_topk = next_skip_topk

    class FakeLayer(torch.nn.Module):
        def __init__(self, layer_idx, skip_topk=False, next_skip_topk=False):
            super().__init__()
            self.self_attn = FakeAttention(layer_idx, skip_topk=skip_topk, next_skip_topk=next_skip_topk)

    layers = torch.nn.ModuleList(
        [
            FakeLayer(0),
            FakeLayer(1),
            FakeLayer(2, next_skip_topk=True),
            FakeLayer(3, skip_topk=True, next_skip_topk=True),
            FakeLayer(4, skip_topk=True),
        ]
    )
    model = SimpleNamespace(
        model_config=SimpleNamespace(enable_repetition=True),
        is_vl_model=False,
        _inner=None,
        unwrap=lambda: SimpleNamespace(layers=layers),
    )
    monkeypatch.setattr("tensor_cast.transformers.transformations.get_visual_layers", lambda _model: None)

    maybe_reuse_layers(model)

    assert isinstance(layers[1], CopyLayerWrapper)
    assert not isinstance(layers[2], CopyLayerWrapper)
    assert not isinstance(layers[3], CopyLayerWrapper)
    assert not isinstance(layers[4], CopyLayerWrapper)


def test_glm5_indexer_flow_layers_are_not_reused_from_config(monkeypatch):
    class FakeAttention(torch.nn.Module):
        def __init__(self, layer_idx):
            super().__init__()
            self.layer_idx = layer_idx

    class FakeLayer(torch.nn.Module):
        def __init__(self, layer_idx):
            super().__init__()
            self.self_attn = FakeAttention(layer_idx)

    layers = torch.nn.ModuleList([FakeLayer(i) for i in range(6)])
    hf_config = SimpleNamespace(
        model_type="glm_moe_dsa",
        indexer_types=["full", "shared", "shared", "shared", "full", "full"],
    )
    model = SimpleNamespace(
        model_config=SimpleNamespace(enable_repetition=True),
        is_vl_model=False,
        _inner=SimpleNamespace(hf_config=hf_config),
        hf_config=hf_config,
        unwrap=lambda: SimpleNamespace(layers=layers),
    )
    monkeypatch.setattr("tensor_cast.transformers.transformations.get_visual_layers", lambda _model: None)

    maybe_reuse_layers(model)

    assert not isinstance(layers[0], CopyLayerWrapper)
    assert not isinstance(layers[1], CopyLayerWrapper)
    assert not isinstance(layers[2], CopyLayerWrapper)
    assert not isinstance(layers[3], CopyLayerWrapper)
    assert isinstance(layers[5], CopyLayerWrapper)


def test_glm5_indexshare_reuses_mlp_submodules_only(monkeypatch):
    class FakeAttention(torch.nn.Module):
        def __init__(self, layer_idx):
            super().__init__()
            self.layer_idx = layer_idx

    class FakeMlp(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    class FakeLayer(torch.nn.Module):
        def __init__(self, layer_idx):
            super().__init__()
            self.self_attn = FakeAttention(layer_idx)
            self.mlp = FakeMlp()

    layers = torch.nn.ModuleList([FakeLayer(i) for i in range(6)])
    hf_config = SimpleNamespace(
        model_type="glm_moe_dsa",
        indexer_types=["full", "shared", "shared", "shared", "full", "full"],
    )
    model = SimpleNamespace(
        model_config=SimpleNamespace(enable_repetition=True),
        is_vl_model=False,
        _inner=SimpleNamespace(hf_config=hf_config),
        hf_config=hf_config,
        unwrap=lambda: SimpleNamespace(layers=layers),
    )
    monkeypatch.setattr("tensor_cast.transformers.transformations.get_visual_layers", lambda _model: None)

    maybe_reuse_layers(model)

    assert all(not isinstance(layer, CopyLayerWrapper) for layer in layers)
    assert isinstance(layers[0].mlp, RegionMarkerWrapper)
    assert layers[0].mlp.repeat_count == len(layers)
    assert all(isinstance(layer.mlp, CopyLayerWrapper) for layer in layers[1:])


def test_glm5_next_reuses_mlp_submodules_only(monkeypatch):
    class FakeAttention(torch.nn.Module):
        def __init__(self, layer_idx):
            super().__init__()
            self.layer_idx = layer_idx

    class FakeMlp(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    class FakeLayer(torch.nn.Module):
        def __init__(self, layer_idx):
            super().__init__()
            self.self_attn = FakeAttention(layer_idx)
            self.mlp = FakeMlp()

    layers = torch.nn.ModuleList([FakeLayer(i) for i in range(4)])
    hf_config = SimpleNamespace(model_type="glm5_next_text")
    model = SimpleNamespace(
        model_config=SimpleNamespace(enable_repetition=True),
        is_vl_model=False,
        _inner=SimpleNamespace(hf_config=hf_config),
        hf_config=hf_config,
        unwrap=lambda: SimpleNamespace(layers=layers),
    )
    monkeypatch.setattr("tensor_cast.transformers.transformations.get_visual_layers", lambda _model: None)

    maybe_reuse_layers(model)

    assert all(not isinstance(layer, (RegionMarkerWrapper, CopyLayerWrapper)) for layer in layers)
    assert isinstance(layers[0].mlp, RegionMarkerWrapper)
    assert layers[0].mlp.repeat_count == len(layers)
    assert all(isinstance(layer.mlp, CopyLayerWrapper) for layer in layers[1:])


def test_glm51_sequence_parallel_reuses_mlp_submodules_only(monkeypatch):
    class FakeAttention(torch.nn.Module):
        def __init__(self, layer_idx):
            super().__init__()
            self.layer_idx = layer_idx

    class FakeMlp(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    class FakeLayer(torch.nn.Module):
        def __init__(self, layer_idx):
            super().__init__()
            self.self_attn = FakeAttention(layer_idx)
            self.mlp = FakeMlp()

    layers = torch.nn.ModuleList([FakeLayer(i) for i in range(6)])
    hf_config = SimpleNamespace(
        model_type="glm_moe_dsa",
        indexer_types=["full"] * len(layers),
    )
    model = SimpleNamespace(
        model_config=SimpleNamespace(enable_repetition=True),
        is_vl_model=False,
        _inner=SimpleNamespace(hf_config=hf_config),
        hf_config=hf_config,
        unwrap=lambda: SimpleNamespace(layers=layers),
    )
    monkeypatch.setattr("tensor_cast.transformers.transformations.get_visual_layers", lambda _model: None)
    monkeypatch.setattr(config.compilation.passes, "enable_sequence_parallel", True)

    maybe_reuse_layers(model)

    assert all(not isinstance(layer, (RegionMarkerWrapper, CopyLayerWrapper)) for layer in layers)
    assert isinstance(layers[0].mlp, RegionMarkerWrapper)
    assert layers[0].mlp.repeat_count == len(layers)
    assert all(isinstance(layer.mlp, CopyLayerWrapper) for layer in layers[1:])


@pytest.mark.parametrize("model_type", ["deepseek_v41", "deepseek_v41_text"])
def test_deepseek_v41_reuses_mlp_only_and_deduplicates_language_layers(monkeypatch, model_type):
    class FakeMlp(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    class FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = FakeMlp()

    layers = torch.nn.ModuleList([FakeLayer() for _ in range(4)])
    hf_config = SimpleNamespace(model_type=model_type)
    unwrapped = SimpleNamespace(layers=layers)
    model = SimpleNamespace(
        model_config=SimpleNamespace(enable_repetition=True),
        is_vl_model=True,
        _inner=SimpleNamespace(hf_config=hf_config),
        hf_config=hf_config,
        unwrap=lambda: unwrapped,
    )
    monkeypatch.setattr("tensor_cast.transformers.transformations.get_visual_layers", lambda _model: None)
    monkeypatch.setattr("tensor_cast.transformers.transformations.get_language_layers", lambda _model_type: "layers")

    maybe_reuse_layers(model)

    assert all(not isinstance(layer, (RegionMarkerWrapper, CopyLayerWrapper)) for layer in layers)
    assert isinstance(layers[0].mlp, RegionMarkerWrapper)
    assert layers[0].mlp.repeat_count == 4
    assert all(isinstance(layer.mlp, CopyLayerWrapper) for layer in layers[1:])


@pytest.mark.parametrize("first_use_rope", [False, True])
def test_reuse_splits_layers_by_attention_use_rope(monkeypatch, first_use_rope):
    class FakeAttention(torch.nn.Module):
        def __init__(self, use_rope):
            super().__init__()
            self.use_rope = use_rope

    class FakeLayer(torch.nn.Module):
        def __init__(self, use_rope):
            super().__init__()
            self.self_attn = FakeAttention(use_rope)

    flags = [first_use_rope] * 3 + [not first_use_rope] + [first_use_rope] * 3 + [not first_use_rope]
    layers = torch.nn.ModuleList([FakeLayer(use_rope) for use_rope in flags])
    model = SimpleNamespace(
        model_config=SimpleNamespace(enable_repetition=True),
        is_vl_model=False,
        _inner=None,
        unwrap=lambda: SimpleNamespace(layers=layers),
    )
    monkeypatch.setattr("tensor_cast.transformers.transformations.get_visual_layers", lambda _model: None)

    maybe_reuse_layers(model)

    representatives = [layer for layer in layers if isinstance(layer, RegionMarkerWrapper)]
    assert sorted(layer.repeat_count for layer in representatives) == [2, 6]
    assert isinstance(layers[0], RegionMarkerWrapper)
    assert isinstance(layers[3], RegionMarkerWrapper)
    assert layers[0].repeat_count == 6
    assert layers[3].repeat_count == 2
    for index in (1, 2, 4, 5, 6, 7):
        assert isinstance(layers[index], CopyLayerWrapper)
        expected = layers[0] if flags[index] == first_use_rope else layers[3]
        assert layers[index].representative is expected


class RepetitionTestMixin:
    _model_cache: dict = {}

    @classmethod
    def setUpClass(cls):
        cls._transformer_cache = {}

    @classmethod
    def _get_transformer_model(cls, model_id: str, model_config: ModelConfig) -> TransformerModel:
        key = (model_id, repr(model_config))
        if key not in cls._transformer_cache:
            cls._transformer_cache[key] = TransformerModel(model_id, model_config)
        return cls._transformer_cache[key]

    def setUp(self):
        torch.compiler.reset()

    def check_num_effective_layers(self, layers, expected_num):
        count = sum(1 for layer in layers if not isinstance(layer, CopyLayerWrapper))
        self.assertEqual(count, expected_num, f"{layers}")

    def check_representative_layers(self, layers, expected_repeat_counts):
        region_layers = [layer for layer in layers if isinstance(layer, RegionMarkerWrapper)]
        self.assertEqual(len(region_layers), len(expected_repeat_counts), f"{layers}")
        for layer, expected_repeat_count in zip(region_layers, expected_repeat_counts):
            self.assertEqual(layer.repeat_count, expected_repeat_count)

    def check_copy_layers_hidden(self, layers):
        copy_layers = [layer for layer in layers if isinstance(layer, CopyLayerWrapper)]
        self.assertTrue(copy_layers, f"{layers}")
        for layer in copy_layers:
            self.assertEqual(list(layer.children()), [])
            self.assertEqual(list(layer.named_children()), [])


class RepetitionTestCase(RepetitionTestMixin, unittest.TestCase):
    def _run_test_vanilla_transformer_model(self, model_id, do_compile):
        num_tokens = 100
        # Note that specifying `AttentionTensorCast` as the `attention_cls`
        # is needed otherwise CSE would optimize out the attention mask
        # computation from the original attention implementation across layers,
        # resulting in larger op count gap between original trace and repetitive trace.
        model_config = ModelConfig(
            ParallelConfig(),
            QuantConfig(),
            attention_cls=AttentionTensorCast,
            num_hidden_layers_override=3,
        )
        model_config_with_repeats = ModelConfig(
            ParallelConfig(),
            QuantConfig(),
            attention_cls=AttentionTensorCast,
            num_hidden_layers_override=3,
            enable_repetition=True,
        )
        model_config.hf_config = get_session_hf_config(model_id)
        model_config_with_repeats.hf_config = get_session_hf_config(model_id)
        model = self._get_transformer_model(model_id, model_config)
        model_with_repeats = self._get_transformer_model(model_id, model_config_with_repeats)
        self.check_num_effective_layers(model_with_repeats.unwrap().layers, 1)
        self.assertEqual(len(model_with_repeats.unwrap().layers), 3)
        self.check_representative_layers(model_with_repeats.unwrap().layers, [3])
        self.check_copy_layers_hidden(model_with_repeats.unwrap().layers)
        if do_compile:
            model = torch.compile(model, backend=get_backend(), dynamic=True, fullgraph=True)
            model_with_repeats = torch.compile(model_with_repeats, backend=get_backend(), dynamic=True, fullgraph=True)
        inputs = torch.empty([2, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([2, num_tokens], dtype=torch.long, device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            outputs = model.forward(inputs, position_ids)
            self.assertEqual(outputs.shape, (2, num_tokens, model.vocab_size))

        with (
            Runtime(perf_model, device_profile, MemoryTracker(device_profile)) as runtime_with_repeats,
            torch.no_grad(),
        ):
            outputs = model_with_repeats.forward(inputs, position_ids)
            self.assertEqual(outputs.shape, (2, num_tokens, model_with_repeats.vocab_size))

        # NOTE: we might miss some cross-layer fusion patterns with repetitions
        #       so we allow some errors here.
        assert_close(
            self,
            len(runtime.event_list),
            len(runtime_with_repeats.event_list),
            rtol=0.027 if do_compile else 0,
        )
        runtime_cost_s = runtime.total_execution_time_s()[perf_model.name]
        runtime_cost_with_repeats_s = runtime_with_repeats.total_execution_time_s()[perf_model.name]
        assert_close(
            self,
            runtime_cost_s,
            runtime_cost_with_repeats_s,
            rtol=0.01 if do_compile else 0,
        )
        # This direct tracker test does not register model weights, so the raw
        # graph-input working set includes transformed parameters and is not a
        # comparable memory total across the two model representations. The
        # forward-created activation peak is the representation-independent
        # accounting result that repetition must preserve.
        peak_mem_usage = runtime.memory_tracker.get_forward_memory_summary().activation_peak_bytes
        peak_mem_usage_with_repeats = (
            runtime_with_repeats.memory_tracker.get_forward_memory_summary().activation_peak_bytes
        )
        assert_close(
            self,
            peak_mem_usage,
            peak_mem_usage_with_repeats,
        )

    def _run_test_deepseek_with_kvcache(self, model_id):
        num_mtp_layers = 3
        user_config = UserInputConfig(
            model_id=model_id,
            num_mtp_tokens=num_mtp_layers,
        )

        model = get_cached_build_model(RepetitionTestMixin._model_cache, user_config)

        mtp_block_module_name = get_mtp_block_module_name(model.model_config.hf_config.model_type)
        self.assertIsNotNone(mtp_block_module_name)

        self.check_num_effective_layers(model.unwrap().layers, 2)
        self.assertEqual(len(model.unwrap().layers), model.text_config.num_hidden_layers)
        self.check_copy_layers_hidden(model.unwrap().layers)
        if model_id == "deepseek-ai/DeepSeek-V3.1":
            self.check_representative_layers(model.unwrap().layers, [3, 58])
        else:
            self.assertEqual(
                sum(layer.repeat_count for layer in model.unwrap().layers if isinstance(layer, RegionMarkerWrapper)),
                model.text_config.num_hidden_layers,
            )
        self.check_num_effective_layers(model._inner.mtp.layers, 1)
        attn_meta, kv_cache_by_layers, num_tokens = create_mla_metadata_and_kv_cache(model, model.model_config)
        # make sure all original attention modules have been replaced
        self.assertTrue(has_submodule_with_cls_name(model, "MultiheadLatentAttentionTensorCast"))
        inputs = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile) as runtime,
            torch.no_grad(),
        ):
            outputs = model.forward(
                inputs,
                position_ids,
                attention_meta=attn_meta,
                kv_cache_by_layers=kv_cache_by_layers,
                sampling_metadata=SamplingMetadata(
                    query_start_loc=attn_meta.query_start_loc,
                    selected_token_indices=None,
                ),
            )
            self.assertEqual(outputs.shape, (2, num_mtp_layers + 1))
        result = runtime.table_averages()
        start_str = "tensor_cast.multihead_latent_attention.default"
        end_str = "64"
        found = any(
            line.strip().startswith(start_str) and line.strip().endswith(end_str) for line in result.splitlines()
        )
        self.assertTrue(found, result)

    @parameterized.expand(
        [
            ["Qwen/Qwen3-32B", False],
        ]
    )
    def test_vanilla_transformer_model(self, model_id, do_compile):
        self._run_test_vanilla_transformer_model(model_id, do_compile)

    @parameterized.expand(
        [
            ["deepseek-ai/DeepSeek-V3.1"],
        ]
    )
    def test_deepseek_with_kvcache(self, model_id):
        self._run_test_deepseek_with_kvcache(model_id)


@pytest.mark.nightly
class RepetitionNightlyTestCase(RepetitionTestMixin, unittest.TestCase):
    @parameterized.expand(
        [
            ["Qwen/Qwen3-32B"],
        ]
    )
    def test_vanilla_transformer_model(self, model_id):
        RepetitionTestCase._run_test_vanilla_transformer_model(self, model_id, True)

    @parameterized.expand(
        [
            ["moonshotai/Kimi-K2-Base"],
        ]
    )
    def test_deepseek_with_kvcache(self, model_id):
        RepetitionTestCase._run_test_deepseek_with_kvcache(self, model_id)
