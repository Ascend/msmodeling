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

"""Regression tests for real-split pipeline-parallel model construction."""

from __future__ import annotations

import copy
import contextlib
import json
import logging
import os
import re
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensor_cast.core import model_builder
from tensor_cast.core.input_generator import (
    generate_inputs_varlen,
    get_sparse_attention_indexer_cache_info,
    RequestInfo,
)
from tensor_cast.core.model_runner import ModelRunner, ModelRunnerMetrics, _spec_decode_skips_runner_sampler
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.device import A5, DeviceProfile
from tensor_cast.memory_accounting import CacheMemoryEntry, CacheMemoryInventory
from tensor_cast.model_config import (
    AttentionQuantConfig,
    DflashConfig,
    DsparkConfig,
    MlaConfig,
    ModelConfig,
    MoEConfig,
    MtpConfig,
    ParallelConfig,
    QuantConfig,
)
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.base import PerformanceModel
from tensor_cast.performance_model.utils import bytes_of_tensor
from tensor_cast.parallel_group import ParallelGroupManager
from tensor_cast.pipeline_parallel import (
    apply_stage_boundaries,
    build_pipeline_stage_kwargs,
    build_stage_model_config,
    PipelineModel,
    PPMissingLayer,
    PipelineRunResult,
    PipelineRunner,
    PipelineStageCacheStats,
    PipelineStageSpec,
    PipelineStageModel,
    PipelineTransferStats,
    StageRunner,
    UnsupportedPPConfigurationError,
    build_pipeline_plan,
    _pipeline_parallel_breakdowns,
    _pipeline_total_time_s,
    _stage_latency_breakdown_entries,
    _stage_outgoing_comm_times,
    _stage_boundary_ranks,
    _PP_OVERVIEW_TID,
)
from tensor_cast.runtime import Runtime
from tensor_cast.transformers.utils import get_attention_quant_config
from tests.helpers.model_assets import vendored_model_config_path


@pytest.mark.parametrize("sparse", [False, True])
def test_k3_family_sp_stage_rebases_attention_types_without_losing_global_boundary(monkeypatch, sparse):
    from tensor_cast import config

    monkeypatch.setattr(config.compilation.passes, "enable_sequence_parallel", True)
    cfg = _make_model_config(num_layers=6, pp_size=2, world_size=4)
    text = cfg.hf_config.get_text_config()
    cfg.hf_config.model_type = "kimi_k3"
    text.linear_attn_config = {"full_attn_layers": [2, 6], "kda_layers": [1, 3, 4, 5]}
    if sparse:
        text.dsa_config = {"dsa_layers": [2, 6]}
    stage = PipelineStageSpec(1, 2, 3, 6, False, True)
    local = build_stage_model_config(cfg, stage)
    assert local.hf_config._kimi_pipeline_stage == stage
    assert local.hf_config.get_text_config().linear_attn_config == {"full_attn_layers": [3], "kda_layers": [1, 2]}
    if sparse:
        assert local.hf_config.get_text_config().dsa_config["dsa_layers"] == [3]
    assert local.hf_config.get_text_config().num_hidden_layers == 3
    assert text.linear_attn_config["full_attn_layers"] == [2, 6]


@pytest.mark.parametrize("sparse", [False, True])
def test_k3_family_pp4_keeps_last_full_attention_layer(monkeypatch, sparse):
    from tensor_cast import config

    monkeypatch.setattr(config.compilation.passes, "enable_sequence_parallel", True)
    cfg = _make_model_config(num_layers=93, pp_size=4, world_size=32)
    cfg.hf_config.model_type = "kimi_k3"
    text = cfg.hf_config.get_text_config()
    full = [*range(4, 93, 4), 93]
    kda = [i for i in range(1, 94) if i not in full]
    text.linear_attn_config = {"full_attn_layers": full, "kda_layers": kda}
    if sparse:
        text.dsa_config = {"dsa_layers": full}
    total_full = total_kda = start = 0
    for index, count in enumerate((24, 24, 24, 21)):
        stage = PipelineStageSpec(index, 4, start, start + count, index == 0, index == 3)
        local = build_stage_model_config(cfg, stage).hf_config.get_text_config()
        attention = local.linear_attn_config
        assert len(attention["full_attn_layers"]) == 6
        assert set(attention["full_attn_layers"]) | set(attention["kda_layers"]) == set(range(1, count + 1))
        assert not set(attention["full_attn_layers"]) & set(attention["kda_layers"])
        if sparse:
            assert local.dsa_config["dsa_layers"] == attention["full_attn_layers"]
        total_full += len(attention["full_attn_layers"])
        total_kda += len(attention["kda_layers"])
        start += count
    assert (total_full, total_kda) == (24, 69)
    assert 21 in attention["full_attn_layers"]  # global layer 93 on the last stage
    assert text.linear_attn_config == {"full_attn_layers": full, "kda_layers": kda}


def test_pp_passes_sparse_indexer_scales_to_local_dsa_layers():
    stage = PipelineStageSpec(1, 2, 2, 4, False, True)
    kv = {i: torch.empty(1, 128, 16, device="meta") for i in range(4)}
    idx = {
        1: torch.empty(1, 128, 128, dtype=torch.int8, device="meta"),
        3: torch.empty(1, 128, 128, dtype=torch.int8, device="meta"),
    }
    scales = {i: torch.empty(1, 128, 1, dtype=torch.float32, device="meta") for i in idx}
    kwargs, stats = build_pipeline_stage_kwargs(
        stage,
        {
            "position_ids": torch.empty(1, 2, dtype=torch.int64, device="meta"),
            "kv_cache_by_layers": kv,
            "kv_cache_per_token": 16,
            "indexer_cache_by_layers": idx,
            "indexer_cache_per_token": 132,
            "indexer_scale_cache_by_layers": scales,
            "indexer_scale_cache_per_token": 4,
        },
        hidden_states=torch.empty(1, 2, 16, device="meta"),
    )
    assert kwargs["indexer_scale_cache_by_layers"] == {1: scales[3]}
    assert stats.indexer_cache_bytes == 128 * (128 + 4)
    assert stats.indexer_cache_per_token_bytes == 66


@dataclass
class _FakeTextConfig:
    num_hidden_layers: int
    hidden_size: int = 16
    vocab_size: int = 32
    num_attention_heads: int = 4
    num_key_value_heads: int = 4
    model_type: str = "fake_decoder"
    max_position_embeddings: int = 128

    def get_text_config(self):
        return self


class _FakeTransformerModel(torch.nn.Module):
    builds: list[ModelConfig] = []
    omitted_path_builds: list[tuple[str, ...]] = []

    def iter_weight_tensor_registrations(self):
        for tensor in self.parameters():
            yield tensor, False
        for tensor in self.buffers():
            yield tensor, False

    def __init__(
        self,
        model_id: str,
        model_config: ModelConfig,
        omitted_paths: tuple[str, ...] = (),
    ):
        super().__init__()
        self.model_id = model_id
        self.model_config = model_config
        self.hf_config = model_config.hf_config
        self.text_config = self.hf_config.get_text_config()
        self.is_vl_model = hasattr(self.hf_config, "vision_config")
        self.num_hidden_layers = model_config.num_hidden_layers_override or self.text_config.num_hidden_layers
        self.hidden_size = self.text_config.hidden_size
        self.vocab_size = self.text_config.vocab_size
        self.weight_size = self.num_hidden_layers * 10
        self.forward_calls = []
        type(self).builds.append(model_config)
        type(self).omitted_path_builds.append(omitted_paths)

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        inputs_embeds=None,
        output_intermediate_hidden_states: bool = False,
        **kwargs,
    ):
        self.forward_calls.append(
            {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "inputs_embeds": inputs_embeds,
                "output_intermediate_hidden_states": output_intermediate_hidden_states,
                "kwargs": kwargs,
            }
        )
        if inputs_embeds is None:
            batch, seq_len = input_ids.shape
            hidden_states = torch.empty(batch, seq_len, self.hidden_size, device="meta")
        else:
            hidden_states = inputs_embeds
        logits = torch.empty(
            hidden_states.shape[0],
            hidden_states.shape[1],
            self.vocab_size,
            device="meta",
        )
        if output_intermediate_hidden_states:
            return logits, hidden_states
        return logits


class _LogitsOnlyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.forward_calls = []

    def forward(self, **kwargs):
        self.forward_calls.append(kwargs)
        return torch.empty(1, 2, 99, device="meta")


class _InvalidHiddenStatesModel(torch.nn.Module):
    def forward(self, **_kwargs):
        logits = torch.empty(1, 2, 99, device="meta")
        return logits, object()


class _FakeResolver:
    model_config: ModelConfig

    def __init__(self, user_input: UserInputConfig):
        self.user_input = user_input

    def resolve(self) -> ModelConfig:
        model_config = copy.deepcopy(type(self).model_config)
        model_config.is_compile_enabled = self.user_input.do_compile
        return model_config


def _make_model_config(num_layers: int = 5, *, pp_size: int = 2, world_size: int = 4) -> ModelConfig:
    return ModelConfig(
        parallel_config=ParallelConfig(
            world_size=world_size,
            tensor_parallel_size=2,
            pipeline_parallel_size=pp_size,
        ),
        quant_config=QuantConfig(),
        hf_config=_FakeTextConfig(num_hidden_layers=num_layers),
    )


class _ConstantPerformanceModel(PerformanceModel):
    def __init__(self, execution_time_s: float = 1e-4):
        super().__init__("constant", DeviceProfile.all_device_profiles["TEST_DEVICE"])
        self.execution_time_s = execution_time_s

    def process_op(self, op_invoke_info):
        del op_invoke_info
        return PerformanceModel.Result(execution_time_s=self.execution_time_s)


class _TransferAwarePerformanceModel(PerformanceModel):
    def __init__(self, name: str, *, compute_time_s: float, transfer_time_s: float):
        super().__init__(name, DeviceProfile.all_device_profiles["TEST_DEVICE"])
        self.compute_time_s = compute_time_s
        self.transfer_time_s = transfer_time_s

    def process_op(self, op_invoke_info):
        execution_time_s = (
            self.transfer_time_s
            if op_invoke_info.func == torch.ops.tensor_cast.pipeline_send_recv.default
            else self.compute_time_s
        )
        return PerformanceModel.Result(execution_time_s=execution_time_s)


@dataclass
class _FakeAttentionMeta:
    query_lens: torch.Tensor


class _FakeSparseAttention(torch.nn.Module):
    def __init__(self, *, compress_ratio: int = 4, index_head_dim: int = 5):
        super().__init__()
        self.use_indexer = True
        self.compress_ratio = compress_ratio
        self._index_head_dim = index_head_dim


class _FakeDenseAttention(torch.nn.Module):
    use_indexer = False


class _FakeDecoderLayer(torch.nn.Module):
    def __init__(self, attention: torch.nn.Module):
        super().__init__()
        self.self_attn = attention


class _StageLayerModel(torch.nn.Module):
    def __init__(self, model_config: ModelConfig, layers: list[torch.nn.Module]):
        super().__init__()
        self.model_config = model_config
        self.layers = torch.nn.ModuleList(layers)
        self.weight_size = len(layers)

    def unwrap(self):
        return self


class _RequiresIndexerCache:
    @staticmethod
    def requires_indexer_cache() -> bool:
        return True


def _install_fake_builder(monkeypatch, model_config: ModelConfig):
    _FakeTransformerModel.builds = []
    _FakeTransformerModel.omitted_path_builds = []
    _FakeResolver.model_config = model_config
    monkeypatch.setattr(model_builder, "ConfigResolver", _FakeResolver)
    monkeypatch.setattr(model_builder, "TransformerModel", _FakeTransformerModel)
    return _FakeTransformerModel.builds


def _make_pipeline_model(num_layers: int = 6, *, pp_size: int = 3, world_size: int = 6) -> PipelineModel:
    model_config = _make_model_config(num_layers=num_layers, pp_size=pp_size, world_size=world_size)
    plan = build_pipeline_plan(model_config, pp_size=pp_size)
    local_world_size = world_size // pp_size
    stages = [
        PipelineStageModel(
            stage_spec=stage_spec,
            model=_FakeTransformerModel(
                "fake/model",
                _make_model_config(
                    num_layers=stage_spec.num_layers,
                    pp_size=1,
                    world_size=local_world_size,
                ),
            ),
        )
        for stage_spec in plan.stages
    ]
    return PipelineModel(model_config=model_config, plan=plan, stages=stages)


def _make_pipeline_input_kwargs(
    num_layers: int = 6,
    *,
    batch: int = 2,
    seq_len: int = 7,
) -> dict:
    kv_cache_by_layers = {layer_idx: torch.empty(2, 4, 1, 4, device="meta") for layer_idx in range(num_layers)}
    indexer_cache_by_layers = {layer_idx: torch.empty(2, 4, device="meta") for layer_idx in range(num_layers)}
    input_kwargs = {
        "input_ids": torch.empty(batch, seq_len, dtype=torch.long, device="meta"),
        "position_ids": torch.empty(batch, seq_len, dtype=torch.long, device="meta"),
        "attention_meta": object(),
        "kv_cache_by_layers": kv_cache_by_layers,
        "kv_cache_per_token": 64,
        "indexer_cache_by_layers": indexer_cache_by_layers,
        "indexer_cache_per_token": 16,
        "sampling_metadata": object(),
    }
    return input_kwargs


def test_pipeline_model_attention_quant_config_uses_global_model_config_without_inner():
    model = _make_pipeline_model(num_layers=4, pp_size=2, world_size=4)
    attention_config = AttentionQuantConfig()
    model.model_config.quant_config.attention_configs[2] = attention_config

    assert get_attention_quant_config(model, 2) is attention_config
    assert get_attention_quant_config(model, 1) is None


def test_get_attention_quant_config_returns_none_for_draft_layers():
    """Draft attention layers must be completely isolated from quantization.

    quantize_attention() skips draft layers (quant_config stays None).
    get_attention_quant_config must NOT fall back to the model-level default
    config for those layers; it must return None so the KV cache uses the
    model working dtype.
    """
    from tensor_cast.transformers.utils import _is_draft_attention_layer

    # Build a minimal mock: model._inner.draft._draft_attn_layer_indices = [26, 27, 28]
    fp8_config = AttentionQuantConfig()
    model = MagicMock()
    model.model_config.quant_config.attention_configs = {-1: fp8_config}
    model.attention_by_layers = MagicMock()
    model.attention_by_layers.__contains__ = lambda self, key: True
    model.attention_by_layers.__getitem__ = lambda self, key: MagicMock(quant_config=None)
    draft = MagicMock()
    draft._draft_attn_layer_indices = [26, 27, 28]
    inner = MagicMock()
    inner.draft = draft
    model._inner = inner

    # Draft layers → None (no quant, despite model-level default FP8 config)
    assert _is_draft_attention_layer(model, 26) is True
    assert get_attention_quant_config(model, 26) is None
    assert get_attention_quant_config(model, 28) is None

    # Non-draft layers → fall back to model-level default (FP8)
    assert _is_draft_attention_layer(model, 0) is False
    result = get_attention_quant_config(model, 0)
    assert result is fp8_config


def test_build_model_keeps_single_model_path_when_pp_size_is_one(monkeypatch):
    builds = _install_fake_builder(monkeypatch, _make_model_config(pp_size=1, world_size=2))
    user_input = UserInputConfig(model_id="fake/model", world_size=2, tp_size=2, pp_size=1)

    model = model_builder.build_model(user_input)

    assert isinstance(model, _FakeTransformerModel)
    assert not isinstance(model, PipelineModel)
    assert len(builds) == 1
    assert builds[0].parallel_config.pipeline_parallel_size == 1


@pytest.mark.parametrize("pp_size", [1, 2])
def test_language_model_only_is_noop_for_text_model(monkeypatch, pp_size):
    world_size = 2 * pp_size
    _install_fake_builder(monkeypatch, _make_model_config(num_layers=4, pp_size=pp_size, world_size=world_size))
    user_input = UserInputConfig(
        model_id="fake/model",
        world_size=world_size,
        tp_size=2,
        pp_size=pp_size,
        language_model_only=True,
    )

    model_builder.build_model(user_input)

    assert _FakeTransformerModel.omitted_path_builds == [()] * pp_size


@pytest.mark.parametrize("pp_size", [1, 2])
def test_build_model_passes_compile_mode_to_pipeline_stages(monkeypatch, pp_size):
    _install_fake_builder(monkeypatch, _make_model_config(num_layers=4, pp_size=pp_size, world_size=4))
    monkeypatch.setattr(torch, "compile", lambda model, **_kwargs: model)
    monkeypatch.setattr("tensor_cast.compilation.get_backend", lambda **_kwargs: "eager")
    user_input = UserInputConfig(model_id="fake/model", world_size=4, tp_size=4 // pp_size, pp_size=pp_size)
    user_input.do_compile = True

    model = model_builder.build_model(user_input)

    stages = model.stages if isinstance(model, PipelineModel) else [SimpleNamespace(model=model)]
    assert all(stage.model.model_config.is_compile_enabled for stage in stages)


def test_build_model_returns_real_split_pipeline_model_for_pp_size(monkeypatch):
    builds = _install_fake_builder(monkeypatch, _make_model_config(num_layers=5, pp_size=2, world_size=4))
    user_input = UserInputConfig(model_id="fake/model", world_size=4, tp_size=2, pp_size=2)

    model = model_builder.build_model(user_input)

    assert isinstance(model, PipelineModel)
    assert len(model.stages) == 2
    assert [(stage.stage_spec.layer_start, stage.stage_spec.layer_end) for stage in model.stages] == [(0, 3), (3, 5)]
    assert [stage.stage_spec.num_layers for stage in model.stages] == [3, 2]
    assert [build.num_hidden_layers_override for build in builds] == [3, 2]
    assert all(build.parallel_config.pipeline_parallel_size == 1 for build in builds)
    assert all(build.parallel_config.world_size == 2 for build in builds)
    assert all(build.parallel_config.data_parallel_size == 1 for build in builds)


def test_build_model_passes_language_model_only_paths_to_every_pipeline_stage(monkeypatch):
    model_config = _make_model_config(num_layers=4, pp_size=2, world_size=4)
    model_config.hf_config.model_type = "fake_vl"
    model_config.hf_config.vision_config = SimpleNamespace()
    _install_fake_builder(monkeypatch, model_config)
    profile = SimpleNamespace(
        visual_module_path="model.visual",
        language_model_only_extra_paths=("linear_proj", "image_start"),
        language_module_path="model.language_model",
        language_layers_path_str="model.language_model.layers",
    )
    monkeypatch.setattr(model_builder, "get_model_profile", lambda _model_type: profile)
    user_input = UserInputConfig(
        model_id="fake/model",
        world_size=4,
        tp_size=2,
        pp_size=2,
        language_model_only=True,
    )

    model = model_builder.build_model(user_input)

    assert isinstance(model, PipelineModel)
    assert _FakeTransformerModel.omitted_path_builds == [
        ("model.visual", "linear_proj", "image_start"),
        ("model.visual", "linear_proj", "image_start"),
    ]


def test_build_model_keeps_mtp_only_on_last_pipeline_stage(monkeypatch):
    model_config = _make_model_config(num_layers=5, pp_size=2, world_size=4)
    model_config.mtp_config = MtpConfig(num_mtp_layers=2)
    builds = _install_fake_builder(monkeypatch, model_config)
    user_input = UserInputConfig(model_id="fake/model", world_size=4, tp_size=2, pp_size=2)

    model = model_builder.build_model(user_input)

    assert isinstance(model, PipelineModel)
    assert model.num_hidden_layers == 7
    assert [stage.stage_spec.extra_tail_layers for stage in model.stages] == [0, 2]
    assert builds[0].mtp_config is None
    assert builds[1].mtp_config is not None
    assert builds[1].mtp_config.num_mtp_layers == 2
    assert [build.num_hidden_layers_override for build in builds] == [3, 2]


def test_pipeline_model_supports_standard_decoder_input_generation():
    model = _make_pipeline_model(num_layers=4, pp_size=2, world_size=4)

    inputs = generate_inputs_varlen(
        model,
        [RequestInfo(query_len=3, seq_len=5, is_decode=False)],
        block_size=4,
    )

    assert model.head_dim == 4
    assert len(inputs["kv_cache_by_layers"]) == 4
    assert inputs["kv_cache_by_layers"][0].shape[-2:] == (2, 4)
    assert inputs["kv_cache_per_token"] > 0


def test_pipeline_stage_model_uses_hidden_state_contract():
    plan = build_pipeline_plan(_make_model_config(num_layers=6, pp_size=3, world_size=6), pp_size=3)
    stage0 = PipelineStageModel(
        stage_spec=plan.stages[0],
        model=_FakeTransformerModel("fake/model", _make_model_config(num_layers=2, pp_size=1, world_size=2)),
    )
    middle_stage = PipelineStageModel(
        stage_spec=plan.stages[1],
        model=_FakeTransformerModel("fake/model", _make_model_config(num_layers=2, pp_size=1, world_size=2)),
    )
    last_stage = PipelineStageModel(
        stage_spec=plan.stages[2],
        model=_FakeTransformerModel("fake/model", _make_model_config(num_layers=2, pp_size=1, world_size=2)),
    )
    input_ids = torch.empty(2, 7, dtype=torch.long, device="meta")
    position_ids = torch.empty(2, 7, dtype=torch.long, device="meta")

    hidden_states = stage0(input_ids=input_ids, position_ids=position_ids)
    middle_hidden_states = middle_stage(hidden_states=hidden_states, position_ids=position_ids)
    logits = last_stage(hidden_states=middle_hidden_states, position_ids=position_ids)

    assert hidden_states.shape == (2, 7, 16)
    assert middle_hidden_states.shape == (2, 7, 16)
    assert logits.shape == (2, 7, 32)
    assert stage0.model.forward_calls[-1]["input_ids"] is input_ids
    assert stage0.model.forward_calls[-1]["output_intermediate_hidden_states"] is True
    assert middle_stage.model.forward_calls[-1]["inputs_embeds"] is hidden_states
    assert middle_stage.model.forward_calls[-1]["output_intermediate_hidden_states"] is True
    assert last_stage.model.forward_calls[-1]["inputs_embeds"] is middle_hidden_states
    assert last_stage.model.forward_calls[-1]["output_intermediate_hidden_states"] is False


def test_last_pipeline_stage_passes_input_ids_for_mtp_tail():
    stage_spec = PipelineStageSpec(
        stage_id=1,
        pp_size=2,
        layer_start=3,
        layer_end=5,
        is_first=False,
        is_last=True,
        extra_tail_layers=3,
    )
    stage = PipelineStageModel(
        stage_spec=stage_spec,
        model=_FakeTransformerModel("fake/model", _make_model_config(num_layers=2, pp_size=1, world_size=2)),
    )
    input_ids = torch.empty(2, 7, dtype=torch.long, device="meta")
    position_ids = torch.empty(2, 7, dtype=torch.long, device="meta")
    hidden_states = torch.empty(2, 7, 16, device="meta")

    stage(input_ids=input_ids, hidden_states=hidden_states, position_ids=position_ids)

    assert stage.model.forward_calls[-1]["input_ids"] is input_ids
    assert stage.model.forward_calls[-1]["inputs_embeds"] is hidden_states


def test_pipeline_stage_model_rejects_missing_intermediate_hidden_states():
    stage_spec = PipelineStageSpec(
        stage_id=0,
        pp_size=2,
        layer_start=0,
        layer_end=2,
        is_first=True,
        is_last=False,
    )
    stage = PipelineStageModel(stage_spec=stage_spec, model=_LogitsOnlyModel())

    with pytest.raises(ValueError, match="must return \\(logits, hidden_states\\)"):
        stage(
            input_ids=torch.empty(1, 2, dtype=torch.long, device="meta"),
            position_ids=torch.empty(1, 2, dtype=torch.long, device="meta"),
        )


def test_pipeline_stage_model_rejects_non_tensor_intermediate_hidden_states():
    stage_spec = PipelineStageSpec(
        stage_id=0,
        pp_size=2,
        layer_start=0,
        layer_end=2,
        is_first=True,
        is_last=False,
    )
    stage = PipelineStageModel(stage_spec=stage_spec, model=_InvalidHiddenStatesModel())

    with pytest.raises(ValueError, match="Got object"):
        stage(
            input_ids=torch.empty(1, 2, dtype=torch.long, device="meta"),
            position_ids=torch.empty(1, 2, dtype=torch.long, device="meta"),
        )


def test_last_pipeline_stage_does_not_request_intermediate_hidden_states():
    stage_spec = PipelineStageSpec(
        stage_id=1,
        pp_size=2,
        layer_start=2,
        layer_end=4,
        is_first=False,
        is_last=True,
    )
    model = _LogitsOnlyModel()
    stage = PipelineStageModel(stage_spec=stage_spec, model=model)
    hidden_states = torch.empty(1, 2, 16, device="meta")
    position_ids = torch.empty(1, 2, dtype=torch.long, device="meta")

    logits = stage(hidden_states=hidden_states, position_ids=position_ids)

    assert logits.shape == (1, 2, 99)
    assert "output_intermediate_hidden_states" not in model.forward_calls[-1]


def test_build_pipeline_plan_slices_layer_metadata_lists():
    model_config = _make_model_config(num_layers=5)
    model_config.hf_config.layer_types = ["dense", "dense", "moe", "dense", "moe"]

    plan = build_pipeline_plan(model_config, pp_size=2)

    assert [stage.layer_types for stage in plan.stages] == [
        ("dense", "dense", "moe"),
        ("dense", "moe"),
    ]


def test_build_pipeline_plan_defaults_to_even_split_with_remainder():
    plan = build_pipeline_plan(_make_model_config(num_layers=78, pp_size=4, world_size=8), pp_size=4)

    assert [stage.num_layers for stage in plan.stages] == [19, 20, 20, 19]


def test_build_pipeline_plan_accepts_explicit_layer_partition():
    model_config = _make_model_config(num_layers=78, pp_size=4, world_size=8)
    model_config.hf_config.layer_types = [f"layer_{idx}" for idx in range(78)]

    plan = build_pipeline_plan(model_config, pp_size=4, layer_partition=(20, 20, 20, 18))

    assert [(stage.layer_start, stage.layer_end) for stage in plan.stages] == [
        (0, 20),
        (20, 40),
        (40, 60),
        (60, 78),
    ]
    assert [stage.num_layers for stage in plan.stages] == [20, 20, 20, 18]
    assert plan.stages[2].layer_types == tuple(f"layer_{idx}" for idx in range(40, 60))


def test_build_pipeline_plan_explains_glm5_shared_indexer_boundary():
    model_config = _make_model_config(num_layers=78, pp_size=4, world_size=8)
    model_config.hf_config.model_type = "glm_moe_dsa"
    model_config.hf_config.indexer_types = ["full", "full", "full"] + [
        "full" if (idx - 2) % 4 == 0 else "shared" for idx in range(3, 78)
    ]

    with pytest.raises(ValueError, match=r"PP layer boundary .*--pp-layer-partitions.*valid boundary indices"):
        build_pipeline_plan(model_config, pp_size=4, layer_partition=(20, 20, 19, 19))

    plan = build_pipeline_plan(model_config, pp_size=4, layer_partition=(22, 20, 20, 16))
    assert [stage.layer_start for stage in plan.stages] == [0, 22, 42, 62]


def test_build_pipeline_plan_rejects_short_glm5_indexer_types_before_boundary_lookup():
    model_config = _make_model_config(num_layers=78, pp_size=4, world_size=8)
    model_config.hf_config.model_type = "glm_moe_dsa"
    model_config.hf_config.indexer_types = ["full", *["shared"] * 74]

    with pytest.raises(ValueError, match="indexer_types has 75 entries, but num_hidden_layers is 78"):
        build_pipeline_plan(model_config, pp_size=4, layer_partition=(20, 20, 36, 2))


@pytest.mark.parametrize(
    ("layer_partition", "match"),
    [
        ((20, 20, 18), "pp_layer_partition length"),
        ((20, 20, 20, 19), "pp_layer_partition sum"),
        ((20, 20, 0, 18), "pp_layer_partition entries"),
        ((20, -1, 20, 39), "pp_layer_partition entries"),
    ],
)
def test_build_pipeline_plan_rejects_invalid_explicit_layer_partition(layer_partition, match):
    with pytest.raises(ValueError, match=match):
        build_pipeline_plan(
            _make_model_config(num_layers=78, pp_size=4, world_size=8),
            pp_size=4,
            layer_partition=layer_partition,
        )


def test_build_stage_model_config_rebases_layer_indexed_model_config():
    model_config = _make_model_config(num_layers=6, pp_size=3, world_size=6)
    model_config.hf_config.layer_types = ["dense", "dense", "moe", "moe", "moe", "moe"]
    model_config.hf_config.compress_ratios = [0, 0, 1, 2, 4, 8]
    model_config.hf_config.hybrid_layer_pattern = [1, 0, 1, 0, 1, 0]
    model_config.hf_config.moe_layer_freq = [0, 0, 1, 0, 1, 1]
    model_config.hf_config.first_k_dense_replace = 3
    model_config.hf_config.num_hash_layers = 2
    default_attention_config = "default_attention_config"
    layer2_attention_config = "layer2_attention_config"
    layer3_attention_config = "layer3_attention_config"
    layer5_attention_config = "layer5_attention_config"
    model_config.quant_config.attention_configs = {
        -1: default_attention_config,
        0: object(),
        2: layer2_attention_config,
        3: layer3_attention_config,
        5: layer5_attention_config,
    }
    stage_spec = build_pipeline_plan(model_config, pp_size=3).stages[1]

    stage_config = build_stage_model_config(model_config, stage_spec)

    assert stage_config.num_hidden_layers_override == 2
    assert stage_config.hf_config.layer_types == ["moe", "moe"]
    assert stage_config.hf_config.compress_ratios == [1, 2]
    assert stage_config.hf_config.hybrid_layer_pattern == [1, 0]
    assert stage_config.hf_config.moe_layer_freq == [1, 0]
    assert stage_config.hf_config.first_k_dense_replace == 1
    assert stage_config.hf_config.num_hash_layers == 1
    assert stage_config.quant_config.attention_configs == {
        -1: default_attention_config,
        0: layer2_attention_config,
        1: layer3_attention_config,
    }


def test_build_stage_model_config_drops_pipeline_rank_coordinate_without_losing_dp_rank():
    model_config = ModelConfig(
        parallel_config=ParallelConfig(
            world_size=8,
            rank=4,
            tensor_parallel_size=2,
            data_parallel_size=2,
            pipeline_parallel_size=2,
        ),
        quant_config=QuantConfig(),
        hf_config=_FakeTextConfig(num_hidden_layers=4),
    )
    stage0, stage1 = build_pipeline_plan(model_config, pp_size=2).stages

    stage0_config = build_stage_model_config(model_config, stage0)
    stage1_config = build_stage_model_config(model_config, stage1)

    assert stage0_config.parallel_config.world_size == 4
    assert stage1_config.parallel_config.world_size == 4
    assert stage0_config.parallel_config.rank == 2
    assert stage1_config.parallel_config.rank == 2
    assert stage0_config.parallel_config.expert_parallel_size == 1
    assert stage0_config.parallel_config.moe_tensor_parallel_size == 1
    assert stage0_config.parallel_config.moe_data_parallel_size == 4

    model_config.parallel_config.rank = 6
    stage0_config = build_stage_model_config(model_config, stage0)
    stage1_config = build_stage_model_config(model_config, stage1)

    assert stage0_config.parallel_config.rank == 2
    assert stage1_config.parallel_config.rank == 2


def test_build_stage_model_config_moe_rank_mapping_still_only_drops_pipeline_coordinate():
    model_config = ModelConfig(
        parallel_config=ParallelConfig(
            world_size=8,
            rank=4,
            tensor_parallel_size=2,
            data_parallel_size=2,
            pipeline_parallel_size=2,
            expert_parallel_size=2,
            moe_tensor_parallel_size=2,
            moe_data_parallel_size=1,
        ),
        quant_config=QuantConfig(),
        moe_config=MoEConfig(module_name="mlp"),
        hf_config=_FakeTextConfig(num_hidden_layers=4),
    )
    stage0 = build_pipeline_plan(model_config, pp_size=2).stages[0]

    stage0_config = build_stage_model_config(model_config, stage0)

    assert stage0_config.parallel_config.rank == 2
    assert stage0_config.parallel_config.expert_parallel_size == 2
    assert stage0_config.parallel_config.moe_tensor_parallel_size == 2
    assert stage0_config.parallel_config.moe_data_parallel_size == 1


def test_parallel_config_uses_stage_local_moe_world_size_when_pipeline_parallel_is_enabled():
    parallel_config = ParallelConfig(
        world_size=32,
        tensor_parallel_size=8,
        data_parallel_size=1,
        pipeline_parallel_size=4,
        expert_parallel_size=8,
        moe_tensor_parallel_size=1,
        moe_data_parallel_size=1,
    )

    assert parallel_config.moe_tensor_parallel_size == 1
    assert parallel_config.moe_data_parallel_size == 1
    assert parallel_config.expert_parallel_size == 8


def test_parallel_config_rejects_global_moe_world_size_when_pipeline_parallel_is_enabled():
    with pytest.raises(ValueError, match="pipeline stage world_size \\(8\\)"):
        ParallelConfig(
            world_size=32,
            tensor_parallel_size=8,
            data_parallel_size=1,
            pipeline_parallel_size=4,
            expert_parallel_size=8,
            moe_tensor_parallel_size=1,
            moe_data_parallel_size=4,
        )


def test_parallel_group_manager_initializes_pp_moe_all_rank_group():
    parallel_config = ParallelConfig(
        world_size=32,
        tensor_parallel_size=8,
        data_parallel_size=1,
        pipeline_parallel_size=4,
        expert_parallel_size=8,
        moe_tensor_parallel_size=1,
        moe_data_parallel_size=1,
    )

    manager = ParallelGroupManager(parallel_config)

    assert manager.all_rank_group.rank_groups == [
        list(range(0, 8)),
        list(range(8, 16)),
        list(range(16, 24)),
        list(range(24, 32)),
    ]
    assert manager.ep_group.rank_group == list(range(0, 8))


def test_parallel_group_manager_all_rank_group_keeps_pp1_global_behavior():
    parallel_config = ParallelConfig(
        world_size=8,
        tensor_parallel_size=8,
        data_parallel_size=1,
        pipeline_parallel_size=1,
        expert_parallel_size=1,
        moe_tensor_parallel_size=1,
        moe_data_parallel_size=8,
    )

    manager = ParallelGroupManager(parallel_config)

    assert manager.all_rank_group.rank_group == list(range(8))


def test_parallel_config_rejects_non_positive_pipeline_parallel_size():
    with pytest.raises(ValueError, match="pipeline_parallel_size must be at least 1"):
        ParallelConfig(
            world_size=4,
            tensor_parallel_size=2,
            pipeline_parallel_size=0,
        )


def test_parallel_config_rejects_pipeline_size_that_does_not_divide_world_size():
    with pytest.raises(
        ValueError,
        match="world_size \\(10\\) must be divisible by pipeline_parallel_size \\(4\\)",
    ):
        ParallelConfig(
            world_size=10,
            tensor_parallel_size=2,
            pipeline_parallel_size=4,
        )


def test_build_stage_model_config_keeps_stage_local_moe_parallel_dimensions():
    model_config = ModelConfig(
        parallel_config=ParallelConfig(
            world_size=32,
            tensor_parallel_size=8,
            data_parallel_size=1,
            pipeline_parallel_size=4,
            expert_parallel_size=8,
            moe_tensor_parallel_size=1,
            moe_data_parallel_size=1,
        ),
        quant_config=QuantConfig(),
        moe_config=MoEConfig(module_name="mlp"),
        hf_config=_FakeTextConfig(num_hidden_layers=78),
    )
    stage0 = build_pipeline_plan(model_config, pp_size=4, layer_partition=(20, 20, 20, 18)).stages[0]

    stage0_config = build_stage_model_config(model_config, stage0)

    assert stage0_config.parallel_config.world_size == 8
    assert stage0_config.parallel_config.tensor_parallel_size == 8
    assert stage0_config.parallel_config.data_parallel_size == 1
    assert stage0_config.parallel_config.pipeline_parallel_size == 1
    assert stage0_config.parallel_config.source_pipeline_parallel_size == 4
    assert stage0_config.parallel_config.expert_parallel_size == 8
    assert stage0_config.parallel_config.moe_tensor_parallel_size == 1
    assert stage0_config.parallel_config.moe_data_parallel_size == 1


def test_stage_boundary_ranks_follow_pipeline_parallel_group_layout():
    parallel_config = ParallelConfig(
        world_size=8,
        tensor_parallel_size=2,
        data_parallel_size=2,
        pipeline_parallel_size=2,
    )

    assert _stage_boundary_ranks(parallel_config, stage_id=0) == (0, 2)

    rank_specific_config = copy.deepcopy(parallel_config)
    rank_specific_config.rank = 5

    assert _stage_boundary_ranks(rank_specific_config, stage_id=0) == (5, 7)


@pytest.mark.parametrize(("pcp_size", "dp_size", "dcp_size"), [(1, 2, 1), (2, 1, 2), (2, 2, 2)])
def test_pipeline_rank_round_trip_preserves_dense_coordinates(pcp_size, dp_size, dcp_size):
    tp_size = pp_size = 2
    world_size = dp_size * pp_size * pcp_size * tp_size
    for rank in range(world_size):
        parallel = ParallelConfig(
            world_size=world_size,
            rank=rank,
            tensor_parallel_size=tp_size,
            data_parallel_size=dp_size,
            pipeline_parallel_size=pp_size,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
            o_proj_tensor_parallel_size=1,
            o_proj_data_parallel_size=dp_size * tp_size,
            mlp_tensor_parallel_size=1,
            mlp_data_parallel_size=dp_size * tp_size,
        )
        model_config = ModelConfig(parallel, QuantConfig(), hf_config=_FakeTextConfig(num_hidden_layers=4))
        stages = build_pipeline_plan(model_config, pp_size).stages
        dp, pp, pcp, tp = torch.unravel_index(torch.tensor(rank), (dp_size, pp_size, pcp_size, tp_size))
        local_rank = int((dp * pcp_size + pcp) * tp_size + tp)
        peers = _stage_boundary_ranks(parallel, stage_id=0)
        assert peers[int(pp)] == rank
        assert peers[1] - peers[0] == pcp_size * tp_size
        for stage in stages:
            config = build_stage_model_config(model_config, stage).parallel_config
            groups = ParallelGroupManager(config)
            assert config.rank == local_rank
            assert config.data_parallel_size == dp_size
            assert groups.o_proj_dp_group.world_size == dp_size * tp_size
            assert groups.mlp_dp_group.world_size == dp_size * tp_size
            assert groups.pcp_group.rank_in_group == int(pcp)
            assert groups.dcp_group.world_size == dcp_size
            assert groups.dcp_group.rank_in_group == int(tp) % dcp_size


def test_qwen3_pipeline_sends_between_stages_not_within_pcp_group(monkeypatch):
    original_get_parallel_config = UserInputConfig.get_parallel_config

    def rank_two(user_input):
        parallel = original_get_parallel_config(user_input)
        parallel.rank = 2
        return parallel

    monkeypatch.setattr(UserInputConfig, "get_parallel_config", rank_two)
    user_input = UserInputConfig(
        model_id=vendored_model_config_path("Qwen/Qwen3-0.6B"),
        device="TEST_DEVICE",
        world_size=8,
        pp_size=2,
        pcp_size=2,
        tp_size=2,
        dcp_size=2,
        num_queries=1,
        query_len=16,
        num_hidden_layers_override=2,
        disable_repetition=True,
    )
    runner = ModelRunner(user_input)
    runtimes = []
    runner.run_inference(runtime_observer=runtimes.append)
    transfers = [
        event.op_invoke_info.args[1:3]
        for runtime in runtimes
        for event in runtime.event_list
        if event.op_invoke_info.func == torch.ops.tensor_cast.pipeline_send_recv.default
    ]
    assert transfers == [(2, 6)]
    assert [stage.model.model_config.parallel_config.rank for stage in runner.model.stages] == [2, 2]
    lm_head = runner.model.stages[-1].model._inner.lm_head
    assert lm_head.tp_group.world_size == 4


def test_pp_missing_layer_passthroughs_inputs():
    layer = PPMissingLayer()
    inputs_embeds = torch.empty(2, 3)
    hidden_states = torch.empty(2, 3)
    positional = torch.empty(2, 3)
    fallback = torch.empty(2, 3)

    assert layer(inputs_embeds=inputs_embeds, hidden_states=hidden_states) is inputs_embeds
    assert layer(hidden_states=hidden_states) is hidden_states
    assert layer(positional, inputs_embeds=None, hidden_states=None, fallback=fallback) is positional
    assert layer(inputs_embeds=None, hidden_states=None, fallback=fallback) is fallback
    with pytest.raises(ValueError, match="requires at least one non-None input"):
        layer(inputs_embeds=None, hidden_states=None)
    with pytest.raises(ValueError, match="requires at least one non-None input"):
        layer(None, inputs_embeds=None, hidden_states=None)


def test_apply_stage_boundaries_keeps_rotary_embedding():
    class _Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Linear(1, 1)
            self.model.norm = torch.nn.LayerNorm(1)
            self.rotary_emb = torch.nn.Linear(1, 1)
            self.lm_head = torch.nn.Linear(1, 1)

    class _Wrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._inner = _Inner()

        def unwrap(self):
            return self._inner

    stage_model = _Wrapped()
    rotary_emb = stage_model.unwrap().rotary_emb
    apply_stage_boundaries(
        stage_model,
        PipelineStageSpec(
            stage_id=1,
            pp_size=4,
            layer_start=1,
            layer_end=2,
            is_first=False,
            is_last=False,
        ),
    )

    assert stage_model._pipeline_stage_is_first is False
    assert stage_model.unwrap().rotary_emb is rotary_emb
    assert isinstance(stage_model.unwrap().lm_head, PPMissingLayer)


def test_apply_stage_boundaries_replaces_nested_causal_lm_modules():
    class _BaseModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(8, 4)
            self.word_embeddings = torch.nn.Embedding(8, 4)
            self.norm = torch.nn.LayerNorm(4)

    class _CausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _BaseModel()
            self.language_model = _BaseModel()
            self.language_model.lm_head = torch.nn.Linear(4, 8)
            self.lm_head = torch.nn.Linear(4, 8)

    class _Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self._inner = inner

    class _StageModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._base = _CausalLM()
            self._inner = _Wrapper(self._base)

        def unwrap(self):
            return self._base

    stage_model = _StageModel()
    stage_spec = PipelineStageSpec(
        stage_id=1,
        pp_size=3,
        layer_start=2,
        layer_end=4,
        is_first=False,
        is_last=False,
    )

    apply_stage_boundaries(stage_model, stage_spec)

    assert isinstance(stage_model.unwrap().model.embed_tokens, PPMissingLayer)
    assert isinstance(stage_model.unwrap().model.word_embeddings, PPMissingLayer)
    assert isinstance(stage_model.unwrap().model.norm, PPMissingLayer)
    assert isinstance(stage_model.unwrap().language_model.embed_tokens, PPMissingLayer)
    assert isinstance(stage_model.unwrap().language_model.word_embeddings, PPMissingLayer)
    assert isinstance(stage_model.unwrap().language_model.norm, PPMissingLayer)
    assert isinstance(stage_model.unwrap().language_model.lm_head, PPMissingLayer)
    assert isinstance(stage_model.unwrap().lm_head, PPMissingLayer)


def test_build_model_rejects_unsupported_pipeline_vl_without_language_path(monkeypatch):
    vl_config = _make_model_config()
    vl_config.hf_config.vision_config = object()
    _install_fake_builder(monkeypatch, vl_config)
    user_input = UserInputConfig(model_id="fake/model", world_size=4, tp_size=2, pp_size=2)
    with pytest.raises(ValueError, match="Pipeline parallel model construction only supports text-only"):
        model_builder.build_model(user_input)


def test_build_model_allows_vl_profile_with_language_path_for_pipeline(monkeypatch):
    builds = _install_fake_builder(monkeypatch, _make_model_config(num_layers=4, pp_size=2, world_size=4))
    _FakeResolver.model_config.hf_config.model_type = "minimax_m3_vl"
    _FakeResolver.model_config.hf_config.vision_config = object()
    monkeypatch.setattr(
        model_builder,
        "get_model_profile",
        lambda model_type: (
            SimpleNamespace(
                language_module_path="language_model",
                language_layers_path_str="language_model.layers",
            )
            if model_type == "minimax_m3_vl"
            else None
        ),
    )
    user_input = UserInputConfig(model_id="fake/model", world_size=4, tp_size=2, pp_size=2)

    model = model_builder.build_model(user_input)

    assert isinstance(model, PipelineModel)
    assert len(builds) == 2
    assert [build.num_hidden_layers_override for build in builds] == [2, 2]


def test_pipeline_vl_stage_uses_language_model_wrapper(monkeypatch):
    class _VLStage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hf_config = SimpleNamespace(model_type="minimax_m3_vl")
            self.text_config = _FakeTextConfig(num_hidden_layers=2)
            self.language_model = torch.nn.Module()
            self.language_model.layers = torch.nn.ModuleList()
            self._inner = torch.nn.Module()
            self._inner.lm_head = torch.nn.Identity()
            self.is_vl_model = True

        def unwrap(self):
            return self

    monkeypatch.setattr(
        model_builder,
        "get_model_profile",
        lambda _model_type: SimpleNamespace(
            language_module_path="language_model",
            language_layers_path_str="language_model.layers",
        ),
    )
    stage_model = _VLStage()

    narrowed = model_builder._narrow_pipeline_vl_stage_to_language_model(stage_model)

    assert narrowed is stage_model
    assert isinstance(stage_model._inner, model_builder.CausalLmWrapper)
    assert stage_model._inner._inner is stage_model.language_model
    assert isinstance(stage_model._inner.lm_head, torch.nn.Identity)
    assert stage_model.is_vl_model is False


def test_pipeline_vl_stage_preserves_existing_mtp_wrapper(monkeypatch):
    class _FakeMtpWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self._inner = inner

        def __getattr__(self, item):
            try:
                return super().__getattr__(item)
            except AttributeError:
                return getattr(self._inner, item)

    class _VLStage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hf_config = SimpleNamespace(model_type="minimax_m3_vl")
            self.text_config = _FakeTextConfig(num_hidden_layers=2)
            self.language_model = torch.nn.Module()
            self.language_model.layers = torch.nn.ModuleList()
            original_inner = torch.nn.Module()
            original_inner.lm_head = torch.nn.Identity()
            self._inner = _FakeMtpWrapper(original_inner)
            self.is_vl_model = True

        def unwrap(self):
            return self

    monkeypatch.setattr(model_builder, "MtpWrapper", _FakeMtpWrapper)
    monkeypatch.setattr(
        model_builder,
        "get_model_profile",
        lambda _model_type: SimpleNamespace(
            language_module_path="language_model",
            language_layers_path_str="language_model.layers",
        ),
    )
    stage_model = _VLStage()
    mtp_wrapper = stage_model._inner

    narrowed = model_builder._narrow_pipeline_vl_stage_to_language_model(stage_model)

    assert narrowed is stage_model
    assert stage_model._inner is mtp_wrapper
    assert isinstance(stage_model._inner._inner, model_builder.CausalLmWrapper)
    assert stage_model._inner._inner._inner is stage_model.language_model
    assert isinstance(stage_model._inner._inner.lm_head, torch.nn.Identity)
    assert stage_model.is_vl_model is False


def test_pipeline_vl_stage_fallback_lm_head_uses_meta_dtype(monkeypatch):
    class _VLStage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hf_config = SimpleNamespace(model_type="minimax_m3_vl")
            self.text_config = _FakeTextConfig(num_hidden_layers=2)
            self.language_model = torch.nn.Module()
            self.language_model.layers = torch.nn.ModuleList()
            self._inner = torch.nn.Module()
            self.is_vl_model = True
            self.model_config = SimpleNamespace(dtype=torch.float16)

        def unwrap(self):
            return self

        @contextlib.contextmanager
        def set_default_dtype(self):
            original_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.float16)
            try:
                yield
            finally:
                torch.set_default_dtype(original_dtype)

    monkeypatch.setattr(
        model_builder,
        "get_model_profile",
        lambda _model_type: SimpleNamespace(
            language_module_path="language_model",
            language_layers_path_str="language_model.layers",
        ),
    )
    stage_model = _VLStage()

    narrowed = model_builder._narrow_pipeline_vl_stage_to_language_model(stage_model)

    assert narrowed._inner.lm_head.weight.device.type == "meta"
    assert narrowed._inner.lm_head.weight.dtype == torch.float16


def test_build_model_allows_text_config_with_none_vision_config(monkeypatch):
    user_input = UserInputConfig(model_id="fake/model", world_size=4, tp_size=2, pp_size=2)
    model_config = _make_model_config(pp_size=2, world_size=4)
    model_config.hf_config.vision_config = None
    _install_fake_builder(monkeypatch, model_config)
    pipeline_model = object()

    monkeypatch.setattr(
        model_builder,
        "_build_pipeline_model",
        lambda _user_input, _model_config, **_kwargs: pipeline_model,
    )

    assert model_builder.build_model(user_input) is pipeline_model


def test_pipeline_runner_remaps_stage_local_kv_and_indexer_cache():
    model = _make_pipeline_model()
    input_kwargs = _make_pipeline_input_kwargs()
    hidden_states = torch.empty(2, 7, 16, device="meta")

    stage_kwargs, cache_stats = build_pipeline_stage_kwargs(
        model.plan.stages[1],
        input_kwargs,
        hidden_states=hidden_states,
    )

    assert stage_kwargs["hidden_states"] is hidden_states
    assert "input_ids" not in stage_kwargs
    assert "sampling_metadata" not in stage_kwargs
    assert set(stage_kwargs["kv_cache_by_layers"]) == {0, 1}
    assert set(stage_kwargs["indexer_cache_by_layers"]) == {0, 1}
    assert stage_kwargs["kv_cache_by_layers"][0] is input_kwargs["kv_cache_by_layers"][2]
    assert stage_kwargs["kv_cache_by_layers"][1] is input_kwargs["kv_cache_by_layers"][3]
    assert stage_kwargs["indexer_cache_by_layers"][0] is input_kwargs["indexer_cache_by_layers"][2]
    assert stage_kwargs["indexer_cache_by_layers"][1] is input_kwargs["indexer_cache_by_layers"][3]
    assert cache_stats.kv_cache_bytes == sum(
        bytes_of_tensor(input_kwargs["kv_cache_by_layers"][layer_idx]) for layer_idx in (2, 3)
    )
    assert cache_stats.indexer_cache_bytes == sum(
        bytes_of_tensor(input_kwargs["indexer_cache_by_layers"][layer_idx]) for layer_idx in (2, 3)
    )
    assert cache_stats.kv_cache_per_token_bytes == input_kwargs[
        "kv_cache_per_token"
    ] * cache_stats.kv_cache_bytes / sum(
        bytes_of_tensor(cache) for cache in input_kwargs["kv_cache_by_layers"].values()
    )
    assert cache_stats.indexer_cache_per_token_bytes == input_kwargs[
        "indexer_cache_per_token"
    ] * cache_stats.indexer_cache_bytes / sum(
        bytes_of_tensor(cache) for cache in input_kwargs["indexer_cache_by_layers"].values()
    )


def test_pipeline_stage_inventory_assigns_fixed_state_to_owning_stage():
    model = _make_pipeline_model()
    input_kwargs = _make_pipeline_input_kwargs()
    entries = []
    for layer_idx, tensor in input_kwargs["kv_cache_by_layers"].items():
        size = bytes_of_tensor(tensor)
        entries.append(CacheMemoryEntry(f"kv_cache_by_layers:{layer_idx}", (tensor,), size, size, layer_idx))
    for layer_idx in (1, 2):
        entries.append(
            CacheMemoryEntry(
                f"kimi_kda_state:{layer_idx}",
                (input_kwargs["kv_cache_by_layers"][layer_idx],),
                10 + layer_idx,
                0,
                layer_idx,
            )
        )
    inventory = CacheMemoryInventory(tuple(entries))

    _, first_stats = build_pipeline_stage_kwargs(
        model.plan.stages[0],
        input_kwargs,
        cache_inventory=inventory,
    )
    _, second_stats = build_pipeline_stage_kwargs(
        model.plan.stages[1],
        input_kwargs,
        hidden_states=torch.empty(2, 7, 16, device="meta"),
        cache_inventory=inventory,
    )

    assert first_stats.fixed_cache_bytes == 11
    assert second_stats.fixed_cache_bytes == 12
    assert [entry.owner_key for entry in first_stats.inventory.entries if not entry.token_pool_bytes] == [
        "kimi_kda_state:1"
    ]
    assert [entry.owner_key for entry in second_stats.inventory.entries if not entry.token_pool_bytes] == [
        "kimi_kda_state:2"
    ]


def test_pipeline_stage_kwargs_remaps_mtp_tail_cache_to_last_stage():
    model_config = _make_model_config(num_layers=5, pp_size=2, world_size=4)
    model_config.mtp_config = MtpConfig(num_mtp_layers=2)
    plan = build_pipeline_plan(model_config, pp_size=2)
    hidden_states = torch.empty(2, 7, 16, device="meta")
    input_kwargs = {
        "position_ids": torch.empty(2, 7, dtype=torch.long, device="meta"),
        "input_ids": torch.empty(2, 7, dtype=torch.long, device="meta"),
        "kv_cache_by_layers": {
            layer_idx: torch.empty(1, layer_idx + 1, device="meta")
            for layer_idx in range(model_config.hf_config.num_hidden_layers + 2)
        },
        "kv_cache_per_token": 1.0,
        "indexer_cache_by_layers": {
            layer_idx: torch.empty(1, layer_idx + 1, device="meta")
            for layer_idx in range(model_config.hf_config.num_hidden_layers + 2)
        },
        "indexer_cache_per_token": 1.0,
    }

    stage_kwargs, _ = build_pipeline_stage_kwargs(
        plan.stages[-1],
        input_kwargs,
        hidden_states=hidden_states,
    )

    assert set(stage_kwargs["kv_cache_by_layers"]) == {0, 1, 2, 3}
    assert set(stage_kwargs["indexer_cache_by_layers"]) == {0, 1, 2, 3}
    assert stage_kwargs["input_ids"] is input_kwargs["input_ids"]
    assert stage_kwargs["kv_cache_by_layers"][0] is input_kwargs["kv_cache_by_layers"][3]
    assert stage_kwargs["kv_cache_by_layers"][1] is input_kwargs["kv_cache_by_layers"][4]
    assert stage_kwargs["kv_cache_by_layers"][2] is input_kwargs["kv_cache_by_layers"][5]
    assert stage_kwargs["kv_cache_by_layers"][3] is input_kwargs["kv_cache_by_layers"][6]


def test_build_pipeline_plan_sets_extra_draft_layers_for_dflash():
    """DFlash draft layers must be counted in extra_draft_layers on the last stage.

    13 target layers / PP=2 leaves 6 decoder layers on the last stage, exactly
    fitting the 6-layer draft (guard boundary).
    """
    model_config = _make_model_config(num_layers=13, pp_size=2, world_size=4)
    model_config.dflash_config = DflashConfig(num_draft_layers=6)
    plan = build_pipeline_plan(model_config, pp_size=2)

    assert [s.extra_draft_layers for s in plan.stages] == [0, 6]


def test_pipeline_stage_kwargs_remaps_draft_cache_to_last_stage():
    """DFlash draft layer KV cache must be sliced into the last stage's local cache."""
    model_config = _make_model_config(num_layers=7, pp_size=2, world_size=4)
    model_config.dflash_config = DflashConfig(num_draft_layers=3)
    plan = build_pipeline_plan(model_config, pp_size=2)
    hidden_states = torch.empty(2, 7, 16, device="meta")
    total_layers = model_config.hf_config.num_hidden_layers + 3  # 7 decoder + 3 draft
    input_kwargs = {
        "position_ids": torch.empty(2, 7, dtype=torch.long, device="meta"),
        "input_ids": torch.empty(2, 7, dtype=torch.long, device="meta"),
        "kv_cache_by_layers": {
            layer_idx: torch.empty(1, layer_idx + 1, device="meta") for layer_idx in range(total_layers)
        },
        "kv_cache_per_token": 1.0,
    }

    stage_kwargs, _ = build_pipeline_stage_kwargs(
        plan.stages[-1],
        input_kwargs,
        hidden_states=hidden_states,
    )

    # Last stage has decoder layers [4,7) (3 layers) + 3 draft layers = 6 local indices [0..5]
    assert set(stage_kwargs["kv_cache_by_layers"]) == {0, 1, 2, 3, 4, 5}
    # input_ids forwarded because extra_draft_layers > 0
    assert stage_kwargs["input_ids"] is input_kwargs["input_ids"]
    # Decoder layers: local 0,1,2 ← global 4,5,6
    assert stage_kwargs["kv_cache_by_layers"][0] is input_kwargs["kv_cache_by_layers"][4]
    assert stage_kwargs["kv_cache_by_layers"][1] is input_kwargs["kv_cache_by_layers"][5]
    assert stage_kwargs["kv_cache_by_layers"][2] is input_kwargs["kv_cache_by_layers"][6]
    # Draft layers: local 3,4,5 ← global 7,8,9
    assert stage_kwargs["kv_cache_by_layers"][3] is input_kwargs["kv_cache_by_layers"][7]
    assert stage_kwargs["kv_cache_by_layers"][4] is input_kwargs["kv_cache_by_layers"][8]
    assert stage_kwargs["kv_cache_by_layers"][5] is input_kwargs["kv_cache_by_layers"][9]


def test_pipeline_model_sparse_indexer_cache_resolves_stage_layers():
    model_config = _make_model_config(num_layers=4, pp_size=2, world_size=4)
    model_config.mla_config = MlaConfig(module_name="self_attn", mla_cls=_RequiresIndexerCache)
    model_config.hf_config.model_type = "deepseek_v4"
    model_config.hf_config.index_head_dim = 5
    plan = build_pipeline_plan(model_config, pp_size=2)
    stages = [
        PipelineStageModel(
            stage_spec=plan.stages[0],
            model=_StageLayerModel(
                model_config,
                [
                    _FakeDecoderLayer(_FakeDenseAttention()),
                    _FakeDecoderLayer(_FakeSparseAttention()),
                ],
            ),
        ),
        PipelineStageModel(
            stage_spec=plan.stages[1],
            model=_StageLayerModel(
                model_config,
                [
                    _FakeDecoderLayer(_FakeDenseAttention()),
                    _FakeDecoderLayer(_FakeSparseAttention()),
                ],
            ),
        ),
    ]
    model = PipelineModel(model_config=model_config, plan=plan, stages=stages)

    cache_info = get_sparse_attention_indexer_cache_info(
        model,
        num_blocks=8,
        block_size=16,
        batch_size=2,
        total_kv_tokens=128,
    )

    assert set(cache_info["indexer_cache_by_layers"]) == {1, 3}
    assert cache_info["indexer_cache_by_layers"][1].shape == (2, 16, 5)
    assert cache_info["indexer_cache_by_layers"][3].shape == (2, 16, 5)


def test_pipeline_runner_remaps_sparse_indexer_cache_without_requiring_dense_layers():
    model = _make_pipeline_model()
    input_kwargs = _make_pipeline_input_kwargs()
    input_kwargs["indexer_cache_by_layers"] = {3: torch.empty(2, 4, device="meta")}
    hidden_states = torch.empty(2, 7, 16, device="meta")

    stage_kwargs, cache_stats = build_pipeline_stage_kwargs(
        model.plan.stages[1],
        input_kwargs,
        hidden_states=hidden_states,
    )

    assert set(stage_kwargs["kv_cache_by_layers"]) == {0, 1}
    assert set(stage_kwargs["indexer_cache_by_layers"]) == {1}
    assert stage_kwargs["indexer_cache_by_layers"][1] is input_kwargs["indexer_cache_by_layers"][3]
    assert cache_stats.indexer_cache_bytes == bytes_of_tensor(input_kwargs["indexer_cache_by_layers"][3])
    assert cache_stats.indexer_cache_per_token_bytes == input_kwargs["indexer_cache_per_token"]

    broken_input_kwargs = _make_pipeline_input_kwargs()
    del broken_input_kwargs["kv_cache_by_layers"][2]
    with pytest.raises(ValueError, match="kv_cache_by_layers is missing global layer"):
        build_pipeline_stage_kwargs(
            model.plan.stages[1],
            broken_input_kwargs,
            hidden_states=hidden_states,
        )


def test_pipeline_runner_rejects_world_size_larger_than_device_grid():
    model = _make_pipeline_model(num_layers=4, pp_size=2, world_size=2052)
    perf_model = _ConstantPerformanceModel()

    with pytest.raises(ValueError, match="world_size .* exceeds device grid capacity"):
        PipelineRunner(
            model,
            perf_models=[perf_model],
            device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
        )


def test_pipeline_runner_constructs_stage_runners():
    model = _make_pipeline_model()
    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )

    assert len(runner.stage_runners) == len(model.stages)
    assert all(isinstance(stage_runner, StageRunner) for stage_runner in runner.stage_runners)
    assert [stage_runner.stage for stage_runner in runner.stage_runners] == list(model.stages)


def test_stage_runner_validates_sampler_inputs():
    model = _make_pipeline_model()
    last_stage = model.stages[-1]
    runner = StageRunner(
        last_stage,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )
    hidden_states = torch.empty(2, 7, 16, device="meta")
    stage_kwargs = {
        "position_ids": torch.empty(2, 7, dtype=torch.long, device="meta"),
        "hidden_states": hidden_states,
        "sampling_metadata": object(),
    }

    with pytest.raises(ValueError, match="StageRunner.run requires sampler"):
        runner.run(stage_kwargs, cache_stats=PipelineStageCacheStats(), with_sampler=True)

    stage_kwargs_without_sampling_metadata = {
        "position_ids": stage_kwargs["position_ids"],
        "hidden_states": hidden_states,
    }
    with pytest.raises(ValueError, match="requires sampling_metadata"):
        runner.run(
            stage_kwargs_without_sampling_metadata,
            cache_stats=PipelineStageCacheStats(),
            with_sampler=True,
            sampler=torch.nn.Identity(),
        )


def test_stage_runner_records_stage_runtime_result_and_observer():
    model = _make_pipeline_model()
    stage = model.stages[0]
    runner = StageRunner(
        stage,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )
    stage_kwargs, cache_stats = build_pipeline_stage_kwargs(stage.stage_spec, _make_pipeline_input_kwargs())
    observed_runtimes = []

    result = runner.run(stage_kwargs, cache_stats=cache_stats, runtime_observer=observed_runtimes.append)

    assert len(observed_runtimes) == 1
    assert result.stage_spec is stage.stage_spec
    assert result.output.shape == (2, 7, 16)
    assert isinstance(result.execution_time_s, dict)
    assert isinstance(result.table_result, str)
    assert isinstance(result.breakdowns, dict)
    assert isinstance(result.runtime_events, list)
    assert isinstance(result.trace_events, list)
    assert result.cache_stats is cache_stats
    assert result.peak_memory_usage_bytes >= 0


def test_pipeline_schedule_sums_stage_compute_and_transfer_costs():
    transfers = [
        PipelineTransferStats(0, 1, 1024, 1.0, 0.0, 0.0),
        PipelineTransferStats(1, 2, 1024, 0.2, 0.0, 0.0),
    ]

    assert _stage_outgoing_comm_times(3, transfers) == [1.0, 0.2, 0.0]
    assert _pipeline_total_time_s([2.0, 5.0, 3.0], transfers) == pytest.approx(11.2)

    breakdowns = _pipeline_parallel_breakdowns({"constant": [2.0, 5.0, 3.0]}, transfers)
    assert breakdowns["constant_pipeline_parallel"] == {
        "compute": pytest.approx(10.0),
        "communication": pytest.approx(1.2),
        "bubble": pytest.approx(0.0),
    }


def test_pipeline_schedule_uses_per_model_transfer_times():
    transfers = [
        PipelineTransferStats(
            source_stage_id=0,
            target_stage_id=1,
            payload_bytes=1024,
            time_s=0.5,
            bandwidth_bytes_ps=0.0,
            latency_s=0.0,
            time_s_by_model={"analytic": 0.05, "empirical": 0.07},
        )
    ]

    assert _pipeline_total_time_s([0.1, 0.2], transfers, model_name="analytic") == pytest.approx(0.35)
    assert _pipeline_total_time_s([0.1, 0.2], transfers, model_name="empirical") == pytest.approx(0.37)
    assert _pipeline_total_time_s([0.1, 0.2], transfers, model_name="unknown") == pytest.approx(0.8)

    breakdowns = _pipeline_parallel_breakdowns({"analytic": [0.1, 0.2], "empirical": [0.1, 0.2]}, transfers)
    assert breakdowns["analytic_pipeline_parallel"]["communication"] == pytest.approx(0.05)
    assert breakdowns["empirical_pipeline_parallel"]["communication"] == pytest.approx(0.07)


def test_pipeline_runner_reports_per_model_transfer_costs():
    model = _make_pipeline_model(num_layers=4, pp_size=2, world_size=4)
    fast_model = _TransferAwarePerformanceModel("fast", compute_time_s=0.1, transfer_time_s=0.03)
    slow_model = _TransferAwarePerformanceModel("slow", compute_time_s=0.1, transfer_time_s=0.13)
    runner = PipelineRunner(
        model=model,
        perf_models=[fast_model, slow_model],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )

    logits, stage_results, transfer_results = runner._run_stage_chain(_make_pipeline_input_kwargs(num_layers=4))
    result = runner._build_run_result(logits, stage_results, transfer_results)

    assert transfer_results[0].stats.time_s == pytest.approx(0.03)
    assert transfer_results[0].stats.time_s_by_model["fast"] == pytest.approx(0.03)
    assert transfer_results[0].stats.time_s_by_model["slow"] == pytest.approx(0.13)
    assert result.breakdowns["fast_pipeline_parallel"]["communication"] == pytest.approx(0.03)
    assert result.breakdowns["slow_pipeline_parallel"]["communication"] == pytest.approx(0.13)
    assert result.execution_time_s["slow"] - result.execution_time_s["fast"] == pytest.approx(0.10)


def test_pipeline_runner_executes_stage_dataflow_and_reports_pipeline_costs():
    model = _make_pipeline_model()
    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )
    input_kwargs = _make_pipeline_input_kwargs()

    class _Sampler(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(self, logits, sampling_metadata):
            self.calls.append((logits, sampling_metadata))
            return logits

    sampler = _Sampler()
    observed_runtimes = []
    result = runner.run(
        input_kwargs,
        with_sampler=True,
        sampler=sampler,
        runtime_observer=observed_runtimes.append,
    )

    assert result.logits.shape == (2, 7, 32)
    assert sampler.calls == [(result.logits, input_kwargs["sampling_metadata"])]
    assert model.stages[0].model.forward_calls[-1]["input_ids"] is input_kwargs["input_ids"]
    assert model.stages[1].model.forward_calls[-1]["inputs_embeds"].shape == (2, 7, 16)
    assert model.stages[2].model.forward_calls[-1]["inputs_embeds"].shape == (2, 7, 16)
    assert "sampling_metadata" not in model.stages[0].model.forward_calls[-1]["kwargs"]
    assert "sampling_metadata" not in model.stages[1].model.forward_calls[-1]["kwargs"]
    assert model.stages[2].model.forward_calls[-1]["kwargs"]["sampling_metadata"] is input_kwargs["sampling_metadata"]
    assert any("pipeline_send_recv" in event["name"] for event in result.runtime_event_list)
    assert any("pipeline_send_recv" in event["name"] for event in result.trace_events)
    transfer_runtimes = [
        runtime
        for runtime in observed_runtimes
        if any(
            event.op_invoke_info.func == torch.ops.tensor_cast.pipeline_send_recv.default
            for event in runtime.event_list
        )
    ]
    assert len(transfer_runtimes) == 2
    first_transfer_event = transfer_runtimes[0].event_list[0]
    assert first_transfer_event.op_invoke_info.args[1:3] == _stage_boundary_ranks(
        model.model_config.parallel_config,
        stage_id=0,
    )
    assert result.breakdowns["constant_pipeline_parallel"]["communication"] > 0
    assert result.breakdowns["constant_pipeline_parallel"]["bubble"] >= 0
    assert result.execution_time_s["constant"] == pytest.approx(
        sum(result.breakdowns["constant_pipeline_parallel"].values())
    )
    assert result.kv_cache_size_bytes == max(
        sum(bytes_of_tensor(input_kwargs["kv_cache_by_layers"][layer_idx]) for layer_idx in (0, 1)),
        sum(bytes_of_tensor(input_kwargs["kv_cache_by_layers"][layer_idx]) for layer_idx in (2, 3)),
        sum(bytes_of_tensor(input_kwargs["kv_cache_by_layers"][layer_idx]) for layer_idx in (4, 5)),
    )


def test_pipeline_runner_exports_pp_trace_with_global_timeline_and_tracks():
    model = _make_pipeline_model(num_layers=4, pp_size=2, world_size=4)
    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )

    result = runner.run(_make_pipeline_input_kwargs(num_layers=4))
    complete_events = [event for event in result.trace_events if event.get("ph") == "X"]
    stage0_events = [event for event in complete_events if event["name"].startswith("pp_stage_0:")]
    stage1_events = [event for event in complete_events if event["name"].startswith("pp_stage_1:")]
    comm_events = [event for event in complete_events if event["name"].startswith("pp_comm_0_to_1:")]

    assert stage0_events
    assert stage1_events
    assert comm_events
    assert {event["tid"] for event in stage0_events} == {0}
    assert {event["tid"] for event in stage1_events} == {1}
    assert {event["tid"] for event in comm_events} == {10_000}

    stage0_end_us = max(event["ts"] + event["dur"] for event in stage0_events)
    comm_start_us = min(event["ts"] for event in comm_events)
    comm_end_us = max(event["ts"] + event["dur"] for event in comm_events)
    stage1_start_us = min(event["ts"] for event in stage1_events)
    assert comm_start_us >= stage0_end_us
    assert stage1_start_us >= comm_end_us

    thread_names = {
        event.get("args", {}).get("name")
        for event in result.trace_events
        if event.get("ph") == "M" and event.get("name") == "thread_name"
    }
    # Track names carry a "[start-end ms]" range suffix appended by the global
    # timeline builder; compare on the base names.
    base_track_names = {name.split(" [")[0] for name in thread_names}
    assert {"PP Stage 0", "PP Stage 1", "PP Comm 0->1"}.issubset(base_track_names)


def test_pipeline_runner_pp_trace_exposes_overview_track_and_track_ranges():
    model = _make_pipeline_model(num_layers=4, pp_size=2, world_size=4)
    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )

    result = runner.run(_make_pipeline_input_kwargs(num_layers=4))
    complete_events = [event for event in result.trace_events if event.get("ph") == "X"]
    op_events = [event for event in complete_events if event.get("cat") != "pipeline_overview"]

    overview_events = [event for event in complete_events if event.get("tid") == _PP_OVERVIEW_TID]
    overview_slices = [event for event in overview_events if event.get("ph") == "X"]
    assert {event["name"] for event in overview_slices} == {
        "PP Pipeline Total (2 stages)",
        "PP Stage 0",
        "PP Stage 1",
        "PP Comm 0->1",
    }
    total_slices = [event for event in overview_slices if event["name"] == "PP Pipeline Total (2 stages)"]
    assert len(total_slices) == 1
    total = total_slices[0]
    assert total["args"]["pipeline_stage_count"] == 2

    # The total slice must cover every shifted op event so the full pipeline
    # extent is visible no matter which time window the viewer opens on.
    op_start_us = min(event["ts"] for event in op_events)
    op_end_us = max(event["ts"] + event["dur"] for event in op_events)
    assert total["ts"] <= op_start_us
    assert total["ts"] + total["dur"] >= op_end_us

    # Per-stage/comm overview slices nest inside the total slice.
    for event in overview_slices:
        if event is total:
            continue
        assert event["ts"] >= total["ts"]
        assert event["ts"] + event["dur"] <= total["ts"] + total["dur"]
    stage1_overview = next(event for event in overview_slices if event["name"] == "PP Stage 1")
    assert stage1_overview["args"]["trace_start_ms"] > 0

    # Track names carry the shifted time range so a partial initial view can
    # still reveal where each stage's events live.
    range_pattern = re.compile(r"^PP (Stage \d+|Comm \d+->\d+) \[(\d+\.\d+)-(\d+\.\d+) ms\]$")
    all_track_names = [
        str(event.get("args", {}).get("name", ""))
        for event in result.trace_events
        if event.get("ph") == "M" and event.get("name") == "thread_name"
    ]
    ranged_names = {name for name in all_track_names if range_pattern.match(name)}
    assert len(ranged_names) == 3
    ranges_by_prefix = {}
    for name in ranged_names:
        match = range_pattern.match(name)
        ranges_by_prefix[match.group(1)] = (float(match.group(2)), float(match.group(3)))
    assert ranges_by_prefix["Stage 1"][0] >= ranges_by_prefix["Stage 0"][1]
    assert any(name.startswith("PP Overview (") for name in all_track_names)


def test_pipeline_runner_chrome_trace_export_writes_display_time_unit_and_layout_summary(tmp_path, capsys):
    model = _make_pipeline_model(num_layers=4, pp_size=2, world_size=4)
    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )
    result = runner.run(_make_pipeline_input_kwargs(num_layers=4))

    trace_path = tmp_path / "pp_trace.json"
    PipelineRunner.export_chrome_trace(str(trace_path), result.trace_events)

    with open(trace_path, encoding="utf-8") as f:
        exported = json.load(f)
    assert exported["displayTimeUnit"] == "ms"
    assert exported["traceEvents"]
    assert any(event.get("tid") == _PP_OVERVIEW_TID for event in exported["traceEvents"])

    captured = capsys.readouterr().out
    assert "PP chrome trace layout" in captured
    assert "PP Stage 0 [" in captured
    assert "PP Stage 1 [" in captured
    assert "Fit all" in captured
    # Each segment carries exactly one range suffix (no doubled "[..] [..]").
    assert "ms] [" not in captured
    assert "] -> " in captured
    # The overview track is covered by the trailing full-pipeline-range sentence,
    # so it must not also appear as a layout segment with a repeated range.
    segments = captured.split("timeline): ", 1)[1].split("; full pipeline range", 1)[0]
    assert "PP Overview" not in segments
    assert "'PP Overview'" in captured


def test_pipeline_runner_uses_stage_consistent_memory_accounting():
    model = _make_pipeline_model(num_layers=4, pp_size=2, world_size=4)
    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )

    result = runner._build_run_result(
        logits=torch.ones(1, 1, 16),
        stage_results=[
            SimpleNamespace(
                stage_spec=model.plan.stages[0],
                stage_id=0,
                execution_time_s={"constant": 0.1},
                table_result="stage table",
                breakdowns={"constant": {}},
                runtime_events=[],
                trace_events=[],
                peak_memory_usage_bytes=8,
                activation_peak_bytes=5,
                request_input_bytes=0,
                cache_stats=PipelineStageCacheStats(kv_cache_bytes=1, indexer_cache_bytes=1),
                weight_size_bytes=1,
            ),
            SimpleNamespace(
                stage_spec=model.plan.stages[1],
                stage_id=1,
                execution_time_s={"constant": 0.1},
                table_result="stage table",
                breakdowns={"constant": {}},
                runtime_events=[],
                trace_events=[],
                peak_memory_usage_bytes=1,
                activation_peak_bytes=0,
                request_input_bytes=0,
                cache_stats=PipelineStageCacheStats(kv_cache_bytes=4, indexer_cache_bytes=4),
                weight_size_bytes=100,
            ),
        ],
        transfer_results=[
            SimpleNamespace(
                stats=PipelineTransferStats(
                    source_stage_id=0,
                    target_stage_id=1,
                    payload_bytes=1,
                    time_s=0.0,
                    bandwidth_bytes_ps=0.0,
                    latency_s=0.0,
                ),
                table_result="transfer table",
                runtime_events=[],
                trace_events=[],
                peak_memory_usage_bytes=1000,
            )
        ],
    )

    assert result.peak_memory_usage_bytes == 1003
    # Summary binds to the peak-max stage (stage0, peak=8 > stage1 peak=1): all
    # metrics come from stage0, so weight/kv/indexer are stage0's values (1/1/1),
    # not the global maxima on stage1 (100/4/4). Per-stage traceability is in
    # stage_memory_breakdown.
    assert result.kv_cache_size_bytes == 1
    assert result.indexer_cache_size_bytes == 1
    assert result.model_weight_size_bytes == 1


def _make_divergent_stage_results(model):
    """Three stages where weight-max / kv-max / indexer-max / peak-max differ.

    stage0: raw peak=100, weight=10, kv=1,  indexer=1
    stage1: raw peak=80,  weight=60, kv=2,  indexer=2
    stage2: raw peak=70,  weight=20, kv=50, indexer=9
    """
    stages = []
    for stage_id, (peak, weight, kv, indexer) in enumerate([(100, 10, 1, 1), (80, 60, 2, 2), (70, 20, 50, 9)]):
        stages.append(
            SimpleNamespace(
                stage_spec=model.plan.stages[stage_id],
                stage_id=stage_id,
                execution_time_s={"constant": 0.1},
                table_result="stage table",
                breakdowns={"constant": {}},
                runtime_events=[],
                trace_events=[],
                peak_memory_usage_bytes=peak,
                activation_peak_bytes=[80, 12, 0][stage_id],
                request_input_bytes=0,
                cache_stats=PipelineStageCacheStats(
                    kv_cache_bytes=kv,
                    kv_cache_per_token_bytes=float(kv),
                    indexer_cache_bytes=indexer,
                    indexer_cache_per_token_bytes=float(indexer),
                ),
                weight_size_bytes=weight,
            )
        )
    return stages


def test_pipeline_runner_reports_peak_stage_summary():
    # Summary binds to one real bottleneck rank; global maxes remain visible in stage_memory_breakdown.
    model = _make_pipeline_model(num_layers=6, pp_size=3, world_size=6)
    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )
    stage_results = _make_divergent_stage_results(model)
    result = runner._build_run_result(
        logits=torch.ones(1, 1, 16),
        stage_results=stage_results,
        transfer_results=[],
    )
    assert result.peak_memory_usage_bytes == 100  # stage0 peak (transfer=0)
    assert result.model_weight_size_bytes == 10  # stage0 weight (not max 60)
    assert result.kv_cache_size_bytes == 1  # stage0 kv (not max 50)
    assert result.kv_cache_per_token_bytes == 1.0  # stage0
    assert result.indexer_cache_size_bytes == 1  # stage0 indexer (not max 9)
    assert result.indexer_cache_per_token_bytes == 1.0  # stage0


def test_pipeline_runner_reports_stage_consistent_activation():
    # Activation comes from stage-local liveness, not peak minus weight/cache.
    # Stage0 also has 8 bytes of ordinary request inputs.
    model = _make_pipeline_model(num_layers=6, pp_size=3, world_size=6)
    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )
    stage_results = _make_divergent_stage_results(model)
    result = runner._build_run_result(
        logits=torch.ones(1, 1, 16),
        stage_results=stage_results,
        transfer_results=[],
    )
    assert result.model_activation_size_bytes == 80


def test_pipeline_result_carries_per_stage_memory_breakdown():
    # Per-stage entries keep non-summary weight/kv maxima traceable.
    model = _make_pipeline_model(num_layers=6, pp_size=3, world_size=6)
    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )
    stage_results = _make_divergent_stage_results(model)
    result = runner._build_run_result(
        logits=torch.ones(1, 1, 16),
        stage_results=stage_results,
        transfer_results=[],
    )
    breakdown = result.stage_memory_breakdown
    assert len(breakdown) == 3
    for index, entry in enumerate(breakdown):
        spec = stage_results[index].stage_spec
        assert entry["stage_id"] == spec.stage_id
        assert entry["layer_start"] == spec.layer_start
        assert entry["layer_end"] == spec.layer_end
    assert breakdown[0] == {
        "stage_id": 0,
        "layer_start": stage_results[0].stage_spec.layer_start,
        "layer_end": stage_results[0].stage_spec.layer_end,
        "weight_bytes": 10,
        "kv_cache_bytes": 1,
        "kv_cache_per_token_bytes": 1.0,
        "indexer_cache_bytes": 1,
        "indexer_cache_per_token_bytes": 1.0,
        "fixed_cache_bytes": 0,
        "peak_bytes": 100,
        "activation_bytes": 80,
    }
    assert breakdown[1]["weight_bytes"] == 60  # stage1 weight-max, visible here
    assert breakdown[1]["stage_id"] == 1
    assert breakdown[2]["kv_cache_bytes"] == 50  # stage2 kv-max, visible here
    assert breakdown[2]["activation_bytes"] == 0  # 70-20-50-9 clamped to 0
    assert breakdown[2]["stage_id"] == 2


def test_pipeline_runner_attributes_transfer_peak_to_source_stage():
    # Transfer workspace belongs to the source stage and can drive the summary peak.
    model = _make_pipeline_model(num_layers=6, pp_size=3, world_size=6)
    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )
    stage_results = _make_divergent_stage_results(model)
    transfer_results = [
        SimpleNamespace(
            stats=PipelineTransferStats(
                source_stage_id=0,
                target_stage_id=1,
                payload_bytes=1,
                time_s=0.0,
                bandwidth_bytes_ps=0.0,
                latency_s=0.0,
            ),
            output=torch.ones(1),
            table_result="transfer table",
            runtime_events=[],
            trace_events=[],
            peak_memory_usage_bytes=1000,
        )
    ]
    result = runner._build_run_result(
        logits=torch.ones(1, 1, 16),
        stage_results=stage_results,
        transfer_results=transfer_results,
    )
    assert result.peak_memory_usage_bytes == 1012
    assert result.model_weight_size_bytes == 10  # stage0 weight
    assert result.kv_cache_size_bytes == 1  # stage0 kv
    assert result.model_activation_size_bytes == 80
    breakdown = result.stage_memory_breakdown
    assert breakdown[0]["peak_bytes"] == 1012
    assert breakdown[1]["peak_bytes"] == 80  # stage1, no outgoing transfer
    assert breakdown[2]["peak_bytes"] == 70  # stage2, no outgoing transfer


def test_model_runner_uses_pipeline_provided_activation_when_present():
    # When PipelineRunResult carries a stage-consistent activation, the PP metrics
    # path must use it directly instead of the cross-stage `peak - kv - weight`
    # formula (which would yield 100-60-50-9 = -19 GB and get clamped to 0).
    gib = 1024**3
    runner = ModelRunner.__new__(ModelRunner)
    runner.device_profile = DeviceProfile.all_device_profiles["TEST_DEVICE"]
    runner.user_input = SimpleNamespace(
        num_queries=8,
        query_len=16,
        world_size=4,
        reserved_memory_gb=0.5,
    )
    runner.total_device_memory_gb = 16.0
    runner.model_weight_size_gb = 1.0
    runner.engram_host_resident_size_gb = 0.0
    runner.engram_host_resident_per_rank_gb = 0.0
    runner.ple_ngram_host_resident_size_gb = 0.0
    runner.perf_models = [SimpleNamespace(name="constant")]
    pipeline_result = PipelineRunResult(
        logits=torch.empty(1, 4, 32, device="meta"),
        execution_time_s={"constant": 2.0},
        table_result="pipeline table",
        breakdowns={"constant_pipeline_parallel": {"compute": 1.5, "communication": 0.5}},
        runtime_event_list=[{"name": "pipeline stage"}],
        peak_memory_usage_bytes=100 * gib,
        kv_cache_size_bytes=50 * gib,
        kv_cache_per_token_bytes=1024.0,
        indexer_cache_size_bytes=9 * gib,
        indexer_cache_per_token_bytes=512.0,
        model_weight_size_bytes=60 * gib,
        model_activation_size_bytes=88 * gib,
    )

    metrics = runner._build_pipeline_metrics(
        pipeline_result,
        batch_size=2,
        run_time_s=0.25,
    )

    assert metrics.model_activation_size_gb == 88.0
    assert metrics.engram_host_resident_size_gb == 0.0
    assert metrics.engram_host_resident_per_rank_gb == 0.0
    # peak is not rewritten by a clamp when activation comes from the PP path.
    assert metrics.peak_memory_usage_gb == 100.0


def test_pipeline_parallel_single_module_has_coverage_visible_entrypoints(tmp_path):
    import tensor_cast.pipeline_parallel as pipeline_parallel_module

    assert pipeline_parallel_module.PipelineRunner is PipelineRunner
    assert pipeline_parallel_module.__file__.replace("\\", "/").endswith("tensor_cast/pipeline_parallel.py")
    assert "PipelineRunner" in pipeline_parallel_module.__all__
    assert "_pipeline_total_time_s" not in pipeline_parallel_module.__all__
    assert hasattr(pipeline_parallel_module, "_pipeline_total_time_s")

    spec = PipelineStageSpec(
        stage_id=0,
        pp_size=2,
        layer_start=3,
        layer_end=7,
        is_first=True,
        is_last=False,
    )
    assert spec.num_layers == 4

    model = _make_pipeline_model(num_layers=2, pp_size=2, world_size=4)
    assert model.weight_size > 0
    assert model.is_vl_model is False
    assert model.total_weight_size == 20
    assert model.vocab_size == 32
    logits = model(**_make_pipeline_input_kwargs(num_layers=2, batch=1, seq_len=4))
    assert logits.shape == (1, 4, 32)

    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )
    result = runner.run(_make_pipeline_input_kwargs(num_layers=2, batch=1, seq_len=4))

    assert result.logits.shape == (1, 4, 32)
    trace_path = tmp_path / "pipeline_trace.json"
    PipelineRunner.export_chrome_trace(str(trace_path), [{"name": "pipeline-stage"}])
    assert json.loads(trace_path.read_text(encoding="utf-8")) == {
        "displayTimeUnit": "ms",
        "traceEvents": [{"name": "pipeline-stage"}],
    }


def test_model_runner_builds_metrics_from_pipeline_result():
    gib = 1024**3
    runner = ModelRunner.__new__(ModelRunner)
    runner.device_profile = DeviceProfile.all_device_profiles["TEST_DEVICE"]
    runner.user_input = SimpleNamespace(
        num_queries=8,
        query_len=16,
        world_size=4,
        reserved_memory_gb=0.5,
    )
    runner.total_device_memory_gb = 16.0
    runner.model_weight_size_gb = 1.0
    runner.engram_host_resident_size_gb = 8.0
    runner.engram_host_resident_per_rank_gb = 2.0
    runner.ple_ngram_host_resident_size_gb = 0.0
    runner.perf_models = [SimpleNamespace(name="constant")]
    pipeline_result = PipelineRunResult(
        logits=torch.empty(1, 4, 32, device="meta"),
        execution_time_s={"constant": 2.0},
        table_result="pipeline table",
        breakdowns={"constant_pipeline_parallel": {"compute": 1.5, "communication": 0.5}},
        runtime_event_list=[{"name": "pipeline stage"}],
        peak_memory_usage_bytes=4 * gib,
        kv_cache_size_bytes=gib,
        kv_cache_per_token_bytes=1024.0,
        indexer_cache_size_bytes=gib // 2,
        indexer_cache_per_token_bytes=512.0,
        model_weight_size_bytes=gib,
        model_activation_size_bytes=1.25 * gib,
    )

    metrics = runner._build_pipeline_metrics(
        pipeline_result,
        batch_size=2,
        run_time_s=0.25,
    )

    assert metrics.execution_time_s == {"constant": 2.0}
    assert metrics.tps_per_model == {"constant": 16.0}
    assert metrics.peak_memory_usage_gb == 4.0
    assert metrics.kv_cache_size_gb == 1.5
    assert metrics.model_weight_size_gb == 1.0
    assert metrics.engram_host_resident_size_gb == 8.0
    assert metrics.engram_host_resident_per_rank_gb == 2.0
    assert metrics.model_activation_size_gb == 1.25
    assert metrics.device_memory_available_gb == 11.5
    assert metrics.table_result == "pipeline table"
    assert metrics.runtime_event_list == [{"name": "pipeline stage"}]
    assert metrics.batch_size == 2
    assert metrics.run_time_s == 0.25


def test_pipeline_send_recv_op_preserves_tensor_metadata():
    hidden_states = torch.empty(2, 7, 16, dtype=torch.float16, device="meta")

    output = torch.ops.tensor_cast.pipeline_send_recv(hidden_states, 0, 2, 0, 1)

    assert output.shape == hidden_states.shape
    assert output.dtype == hidden_states.dtype
    assert output.device == hidden_states.device


def test_pipeline_send_recv_estimator_records_p2p_statistics():
    device_profile = DeviceProfile.all_device_profiles["TEST_DEVICE"]
    perf_model = AnalyticPerformanceModel(device_profile)
    hidden_states = torch.empty(2, 7, 16, device="meta")

    with Runtime(perf_model, device_profile) as runtime:
        output = torch.ops.tensor_cast.pipeline_send_recv(hidden_states, 0, 2, 0, 1)

    assert output.shape == hidden_states.shape
    assert len(runtime.event_list) == 1
    result = runtime.event_list[0].perf_results["analytic"]
    assert result.execution_time_s > 0
    assert result.statistics["message_size_bytes"] == bytes_of_tensor(hidden_states)
    assert result.statistics["source_rank"] == 0
    assert result.statistics["target_rank"] == 2
    assert result.statistics["source_stage_id"] == 0
    assert result.statistics["target_stage_id"] == 1


@pytest.mark.parametrize(
    ("device_profile", "target_rank", "topology_idx", "link_count"),
    [
        pytest.param(A5.A950_486T_96G, 1, 2, 7, id="pod-same-mesh"),
        pytest.param(A5.A950_486T_96G, 8, 1, 8, id="pod-cross-mesh"),
        pytest.param(A5.A850_486T_112G_FM16, 1, 0, 15, id="non-pod-fm16"),
    ],
)
def test_pipeline_send_recv_uses_bandwidth_at_selected_tier(device_profile, target_rank, topology_idx, link_count):
    perf_model = AnalyticPerformanceModel(device_profile)
    hidden_states = torch.empty(2, 1024, 1024, dtype=torch.float16, device="meta")

    with Runtime(perf_model, device_profile) as runtime:
        torch.ops.tensor_cast.pipeline_send_recv(hidden_states, 0, target_rank, 0, 1)

    result = runtime.event_list[0].perf_results["analytic"]
    expected_bandwidth = 56 * link_count * 1e9 * 0.85
    assert result.statistics["topology_idx"] == topology_idx
    assert result.statistics["bandwidth_bytes_ps"] == pytest.approx(expected_bandwidth)
    assert result.execution_time_s == pytest.approx(
        bytes_of_tensor(hidden_states) / expected_bandwidth
        + device_profile.comm_grid.topologies[topology_idx].latency_s
        + device_profile.static_cost.comm_op_cost_s
    )


def test_pipeline_send_recv_estimator_handles_empty_payload_and_invalid_rank():
    device_profile = DeviceProfile.all_device_profiles["TEST_DEVICE"]
    perf_model = AnalyticPerformanceModel(device_profile)
    empty_hidden_states = torch.empty(0, 7, 16, device="meta")

    with Runtime(perf_model, device_profile) as runtime:
        _ = torch.ops.tensor_cast.pipeline_send_recv(empty_hidden_states, 0, 2, 0, 1)

    result = runtime.event_list[0].perf_results["analytic"]
    assert result.execution_time_s == 0
    assert result.statistics["message_size_bytes"] == 0

    invalid_rank = int(device_profile.comm_grid.grid.numel())
    with pytest.raises(ValueError, match="exceed device grid size"):
        with Runtime(perf_model, device_profile):
            _ = torch.ops.tensor_cast.pipeline_send_recv(torch.empty(1, 1, 16, device="meta"), 0, invalid_rank, 0, 1)


def _make_stage_latency_result(stage_id: int, execution_time_s: dict[str, float]):
    return SimpleNamespace(
        stage_spec=PipelineStageSpec(
            stage_id=stage_id,
            pp_size=2,
            layer_start=stage_id * 4,
            layer_end=(stage_id + 1) * 4,
            is_first=stage_id == 0,
            is_last=stage_id == 1,
        ),
        execution_time_s=execution_time_s,
    )


def test_stage_latency_breakdown_attributes_outgoing_comm_to_source_stage():
    stage_results = [
        _make_stage_latency_result(0, {"empirical": 1.0}),
        _make_stage_latency_result(1, {"empirical": 2.0}),
    ]
    transfers = [
        PipelineTransferStats(
            source_stage_id=0,
            target_stage_id=1,
            payload_bytes=1024,
            time_s=99.0,
            bandwidth_bytes_ps=1.0,
            latency_s=0.0,
            time_s_by_model={"empirical": 0.25},
        )
    ]

    breakdown = _stage_latency_breakdown_entries(stage_results, transfers)

    assert breakdown == [
        {
            "stage_id": 0,
            "layer_start": 0,
            "layer_end": 4,
            "compute_time_s": {"empirical": 1.0},
            "outgoing_comm_time_s": {"empirical": 0.25},
            "total_time_s": {"empirical": 1.25},
        },
        {
            "stage_id": 1,
            "layer_start": 4,
            "layer_end": 8,
            "compute_time_s": {"empirical": 2.0},
            "outgoing_comm_time_s": {"empirical": 0.0},
            "total_time_s": {"empirical": 2.0},
        },
    ]
    # This assertion locks that every transfer is attributed exactly once to its source stage.
    stage_total = sum(stage["total_time_s"]["empirical"] for stage in breakdown)
    assert stage_total == _pipeline_total_time_s([1.0, 2.0], transfers, model_name="empirical")


def test_stage_latency_breakdown_warns_when_transfer_model_time_is_missing(caplog):
    stage_results = [
        _make_stage_latency_result(0, {"empirical": 1.0}),
        _make_stage_latency_result(1, {"empirical": 2.0}),
    ]
    transfers = [
        PipelineTransferStats(
            source_stage_id=0,
            target_stage_id=1,
            payload_bytes=1024,
            time_s=0.5,
            bandwidth_bytes_ps=1.0,
            latency_s=0.0,
            time_s_by_model={},
        )
    ]

    with caplog.at_level(logging.WARNING, logger="tensor_cast.pipeline_parallel"):
        breakdown = _stage_latency_breakdown_entries(stage_results, transfers)

    assert breakdown[0]["outgoing_comm_time_s"] == {"empirical": 0.0}
    assert "Pipeline transfer 0->1 has no time estimate for perf model 'empirical'" in caplog.text


def _make_profile_stage_result(stage_spec, *, execution_time_s, peak, weight, kv, indexer):
    """Build a synthetic _PipelineStageRunResult for profile contract tests."""
    return SimpleNamespace(
        stage_spec=stage_spec,
        output=torch.empty(0),
        execution_time_s=execution_time_s,
        table_result="stage table",
        breakdowns={"constant": {}},
        runtime_events=[],
        trace_events=[],
        peak_memory_usage_bytes=peak,
        activation_peak_bytes=8,
        request_input_bytes=0,
        cache_stats=PipelineStageCacheStats(
            kv_cache_bytes=kv,
            kv_cache_per_token_bytes=32.5,
            indexer_cache_bytes=indexer,
            indexer_cache_per_token_bytes=8.25,
        ),
        weight_size_bytes=weight,
    )


def _make_profile_transfer_result(source_stage_id, target_stage_id, *, payload_bytes, time_s, time_s_by_model):
    return SimpleNamespace(
        stats=PipelineTransferStats(
            source_stage_id=source_stage_id,
            target_stage_id=target_stage_id,
            payload_bytes=payload_bytes,
            time_s=time_s,
            bandwidth_bytes_ps=1.0e9,
            latency_s=0.0,
            time_s_by_model=time_s_by_model,
        ),
        output=torch.empty(0),
        table_result="transfer table",
        runtime_events=[],
        trace_events=[],
        peak_memory_usage_bytes=payload_bytes,
    )


def test_pipeline_run_result_exposes_structured_profile():
    # Two stages, one boundary transfer. The typed PipelineProfile must carry
    # every field the ServingCast scheduler and the Task-4 memory formula need,
    # sourced from the same stage_results / transfers used by existing breakdowns.
    model = _make_pipeline_model(num_layers=4, pp_size=2, world_size=4)
    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )
    stage_results = [
        _make_profile_stage_result(
            model.plan.stages[0],
            execution_time_s={"analytic": 0.2},
            peak=104,
            weight=48,
            kv=4,
            indexer=2,
        ),
        _make_profile_stage_result(
            model.plan.stages[1],
            execution_time_s={"analytic": 0.3},
            peak=90,
            weight=40,
            kv=4,
            indexer=2,
        ),
    ]
    transfer_results = [
        _make_profile_transfer_result(
            0,
            1,
            payload_bytes=4096,
            time_s=0.05,
            time_s_by_model={"analytic": 0.05},
        )
    ]
    result = runner._build_run_result(
        logits=torch.ones(1, 1, 16),
        stage_results=stage_results,
        transfer_results=transfer_results,
    )

    profile = result.pipeline_profile
    assert profile is not None
    assert profile.pp_size == 2
    assert profile.layer_partition == (2, 2)

    assert len(profile.stages) == 2
    stage0 = profile.stages[0]
    assert stage0.stage_id == 0
    assert stage0.layer_start == 0
    assert stage0.layer_end == 2
    assert stage0.compute_time_s_by_model == {"analytic": 0.2}
    # outgoing comm for stage 0 is the single transfer's per-model time
    assert stage0.outgoing_comm_time_s_by_model == {"analytic": 0.05}
    assert stage0.weight_bytes == 48
    assert stage0.kv_cache_bytes == 4
    assert stage0.kv_cache_per_token_bytes == 32.5  # float preserved, not int-truncated
    assert stage0.indexer_cache_bytes == 2
    assert stage0.indexer_cache_per_token_bytes == 8.25  # float preserved
    assert stage0.runtime_peak_bytes == 104
    assert stage0.outgoing_payload_bytes == 4096
    # Activation is the stage-local lifecycle peak (8 bytes), not a residual.
    assert stage0.activation_bytes == 8

    # last stage has no outgoing transfer
    stage1 = profile.stages[1]
    assert stage1.outgoing_comm_time_s_by_model == {"analytic": 0.0}
    assert stage1.outgoing_payload_bytes == 0
    assert stage1.runtime_peak_bytes == 90

    assert len(profile.transfers) == 1
    transfer0 = profile.transfers[0]
    assert transfer0.source_stage_id == 0
    assert transfer0.target_stage_id == 1
    assert transfer0.payload_bytes == 4096
    assert transfer0.time_s_by_model == {"analytic": 0.05}
    assert transfer0.bandwidth_bytes_ps == 1.0e9
    assert transfer0.latency_s == 0.0


def test_pipeline_profile_is_none_when_no_stages():
    # An empty PP run must not synthesize a profile.
    model = _make_pipeline_model(num_layers=4, pp_size=2, world_size=4)
    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )
    result = runner._build_run_result(
        logits=torch.ones(1, 1, 16),
        stage_results=[],
        transfer_results=[],
    )
    assert result.pipeline_profile is None


def test_non_pipeline_metrics_keep_pipeline_profile_none():
    # ModelRunnerMetrics for an ordinary (non-PP) TransformerModel run must not
    # carry a pipeline_profile. Constructed directly, the default must be None.
    metrics = ModelRunnerMetrics(
        total_device_memory_gb=16.0,
        model_weight_size_gb=1.0,
        peak_memory_usage_gb=2.0,
        kv_cache_size_gb=0.1,
        kv_cache_per_token_gb=0.0,
        model_activation_size_gb=0.5,
        reserved_memory_gb=0.0,
        device_memory_available_gb=13.0,
        execution_time_s={"analytic": 1.0},
        tps_per_model={"analytic": 10.0},
        run_time_s=1.0,
        batch_size=1,
    )
    assert metrics.pipeline_profile is None


def test_spec_decode_skips_runner_sampler_for_mtp():
    """MtpWrapper always samples internally; runner sampler must be skipped."""
    from tensor_cast.layers.mtp import MtpWrapper

    # Model chain: TransformerModel -> MtpWrapper -> CausalLmWrapper -> HF model
    mtp_wrapper = MagicMock(spec=MtpWrapper)
    mtp_wrapper._inner = MagicMock()
    mtp_wrapper._inner._inner = None  # end of chain

    assert _spec_decode_skips_runner_sampler(mtp_wrapper, {}) is True


def test_spec_decode_skips_runner_sampler_without_spec_decode():
    """No MtpWrapper/DflashWrapper in chain → runner sampler stays on."""
    model = MagicMock()
    model._inner = None  # end of chain

    assert _spec_decode_skips_runner_sampler(model, {}) is False


def test_build_stage_model_clears_dflash_dspark_on_non_last_stage(monkeypatch):
    """DFlash/DSpark configs must be cleared on non-last PP stages (like MTP)."""
    model_config = _make_model_config(num_layers=14, pp_size=2, world_size=4)
    model_config.dflash_config = DflashConfig(num_draft_layers=6)
    builds = _install_fake_builder(monkeypatch, model_config)
    user_input = UserInputConfig(model_id="fake/model", world_size=4, tp_size=2, pp_size=2)

    model_builder.build_model(user_input)

    assert builds[0].dflash_config is None  # non-last stage cleared
    assert builds[1].dflash_config is not None  # last stage retains
    assert builds[1].dflash_config.num_draft_layers == 6


def test_pipeline_model_num_hidden_layers_includes_draft_layers(monkeypatch):
    """PipelineModel.num_hidden_layers must include draft layers for KV cache."""
    model_config = _make_model_config(num_layers=14, pp_size=2, world_size=4)
    model_config.dflash_config = DflashConfig(num_draft_layers=6)
    _install_fake_builder(monkeypatch, model_config)
    user_input = UserInputConfig(model_id="fake/model", world_size=4, tp_size=2, pp_size=2)

    model = model_builder.build_model(user_input)

    assert isinstance(model, PipelineModel)
    # 14 decoder + 6 draft = 20
    assert model.num_hidden_layers == 20


def test_spec_decode_skips_runner_sampler_for_pp_with_dflash(monkeypatch):
    """PP PipelineModel with DflashWrapper on last stage → sampler guard returns True."""
    from tensor_cast.layers.dflash import DflashWrapper

    # Build a fake PipelineModel: last stage's model contains a DflashWrapper
    dflash_wrapper = MagicMock(spec=DflashWrapper)
    dflash_wrapper._inner = MagicMock()
    dflash_wrapper._inner._inner = None

    last_stage = SimpleNamespace(model=dflash_wrapper)
    early_stage = SimpleNamespace(model=MagicMock())
    early_stage.model._inner = None

    pipeline_model = MagicMock()
    pipeline_model.stages = [early_stage, last_stage]
    # Remove _inner so the function can't shortcut (PipelineModel has no _inner)
    del pipeline_model._inner

    # DFlash decode step → should return True
    monkeypatch.setattr(DflashWrapper, "_is_decode_step", lambda _: True)
    assert _spec_decode_skips_runner_sampler(pipeline_model, {}) is True


def test_pipeline_vl_stage_preserves_existing_dflash_wrapper(monkeypatch):
    """VL narrowing must keep the DFlash/DSpark wrapper and only re-wire its target inner.

    DsparkWrapper subclasses DflashWrapper, so the isinstance branch covers both.
    """

    class _FakeDflashWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self._inner = inner

        def __getattr__(self, item):
            try:
                return super().__getattr__(item)
            except AttributeError:
                return getattr(self._inner, item)

    class _VLStage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hf_config = SimpleNamespace(model_type="minimax_m3_vl")
            self.text_config = _FakeTextConfig(num_hidden_layers=2)
            self.language_model = torch.nn.Module()
            self.language_model.layers = torch.nn.ModuleList()
            original_inner = torch.nn.Module()
            original_inner.lm_head = torch.nn.Identity()
            self._inner = _FakeDflashWrapper(original_inner)
            self.is_vl_model = True

        def unwrap(self):
            return self

    monkeypatch.setattr(model_builder, "DflashWrapper", _FakeDflashWrapper)
    monkeypatch.setattr(
        model_builder,
        "get_model_profile",
        lambda _model_type: SimpleNamespace(
            language_module_path="language_model",
            language_layers_path_str="language_model.layers",
        ),
    )
    stage_model = _VLStage()
    dflash_wrapper = stage_model._inner

    narrowed = model_builder._narrow_pipeline_vl_stage_to_language_model(stage_model)

    assert narrowed is stage_model
    # Wrapper preserved (not overwritten by a bare CausalLmWrapper)...
    assert stage_model._inner is dflash_wrapper
    # ...with its target inner re-wired to the narrowed language model.
    assert isinstance(stage_model._inner._inner, model_builder.CausalLmWrapper)
    assert stage_model._inner._inner._inner is stage_model.language_model
    assert isinstance(stage_model._inner._inner.lm_head, torch.nn.Identity)
    assert stage_model.is_vl_model is False


def test_pipeline_model_draft_hf_config_exposed_from_last_stage(monkeypatch):
    """PipelineModel.draft_hf_config must reach the last stage's speculative wrapper."""
    model_config = _make_model_config(num_layers=14, pp_size=2, world_size=4)
    model_config.dflash_config = DflashConfig(num_draft_layers=6)
    _install_fake_builder(monkeypatch, model_config)
    user_input = UserInputConfig(model_id="fake/model", world_size=4, tp_size=2, pp_size=2)

    model = model_builder.build_model(user_input)

    assert isinstance(model, PipelineModel)
    # _FakeTransformerModel stages carry no speculative wrapper -> unreachable
    assert model.draft_hf_config is None

    draft_cfg = SimpleNamespace(num_key_value_heads=2, head_dim=3)
    model.stages[-1].model._inner = SimpleNamespace(draft_hf_config=draft_cfg)
    assert model.draft_hf_config is draft_cfg


def test_build_stage_model_clears_dspark_on_non_last_stage(monkeypatch):
    """DSpark configs must be cleared on non-last PP stages (like MTP and DFlash)."""
    model_config = _make_model_config(num_layers=14, pp_size=2, world_size=4)
    model_config.dspark_config = DsparkConfig(num_draft_layers=6, dspark_block_size=8)
    builds = _install_fake_builder(monkeypatch, model_config)
    user_input = UserInputConfig(model_id="fake/model", world_size=4, tp_size=2, pp_size=2)

    model_builder.build_model(user_input)

    assert builds[0].dspark_config is None  # non-last stage cleared
    assert builds[1].dspark_config is not None  # last stage retains
    assert builds[1].dspark_config.dspark_block_size == 8


@pytest.mark.parametrize(
    ("spec_attr", "spec_config", "expected_total", "expected_tail"),
    [
        ("mtp_config", MtpConfig(num_mtp_layers=2), 16, 2),
        ("dflash_config", DflashConfig(num_draft_layers=6, dflash_block_size=8), 20, 6),
        ("dspark_config", DsparkConfig(num_draft_layers=6, dspark_block_size=8), 20, 6),
    ],
)
def test_pp_spec_decode_candidate_to_profile_contract(
    monkeypatch, spec_attr, spec_config, expected_total, expected_tail
):
    """Candidate -> ConfigResolver -> PipelineModel -> PipelineRunner profile contract.

    Locks the cross-layer contract for MTP/DFlash/DSpark: spec layers are counted
    at the top level, stage configs are split (cleared non-last / retained last),
    the last stage slices a draft-inclusive KV cache, and the runner-level sampler
    runs exactly once per executed decode pass.
    """
    model_config = _make_model_config(num_layers=14, pp_size=2, world_size=4)
    setattr(model_config, spec_attr, spec_config)
    builds = _install_fake_builder(monkeypatch, model_config)
    user_input = UserInputConfig(model_id="fake/model", world_size=4, tp_size=2, pp_size=2)

    model = model_builder.build_model(user_input)

    # ConfigResolver -> PipelineModel: spec layers counted, stage configs split.
    assert isinstance(model, PipelineModel)
    assert model.num_hidden_layers == expected_total
    spec_cfgs = [getattr(b, spec_attr) for b in builds]
    assert spec_cfgs[0] is None  # non-last stage cleared
    assert spec_cfgs[1] is not None  # last stage retains
    # MTP tail layers stay in the decoder ModuleList remap (extra_tail_layers),
    # not extra_draft_layers; DFlash/DSpark draft layers use extra_draft_layers.
    assert model.plan.stages[-1].extra_draft_layers == (0 if spec_attr == "mtp_config" else expected_tail)

    # PipelineModel -> profile: real run with draft-inclusive caches.
    runner = PipelineRunner(
        model=model,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )
    input_kwargs = _make_pipeline_input_kwargs(num_layers=expected_total, batch=1, seq_len=4)
    result = runner.run(input_kwargs)

    profile = result.pipeline_profile
    assert profile is not None
    last_stage = profile.stages[-1]
    assert last_stage.kv_cache_bytes > 0
    # Last stage slices decoder layers [7,14) (7 layers) plus the spec tail:
    # 7 + 2 MTP tail = 9 local KV entries for MTP; 7 + 6 draft = 13 for
    # DFlash/DSpark (draft layers come via extra_draft_layers).
    local_kv_entries = 7 + expected_tail
    per_entry_bytes = bytes_of_tensor(torch.empty(2, 4, 1, 4))
    assert last_stage.kv_cache_bytes == local_kv_entries * per_entry_bytes
    assert last_stage.compute_time_s_by_model  # non-empty compute record

    # Runner-level sampler executes exactly once per decode pass with
    # with_sampler=True (ModelRunner downgrades to False for spec decode;
    # see test_run_inference_wires_sampler_skip_to_pipeline_runner).
    sampler_calls = []
    runner.run(input_kwargs, with_sampler=True, sampler=lambda *args: sampler_calls.append(args))
    assert len(sampler_calls) == 1


@pytest.mark.parametrize("wrapper_spec", ["mtp", "dflash", "dspark", None])
def test_run_inference_wires_sampler_skip_to_pipeline_runner(monkeypatch, wrapper_spec):
    """ModelRunner must forward with_sampler=False to PipelineRunner.run for spec decode.

    Helper-level tests alone can't catch a wiring regression that would feed
    already-sampled token IDs back into the runner sampler.
    """
    from tensor_cast.layers.dflash import DflashWrapper
    from tensor_cast.layers.dspark import DsparkWrapper
    from tensor_cast.layers.mtp import MtpWrapper

    captured = {}

    def _fake_run(self, input_kwargs, *, with_sampler=False, sampler=None, runtime_observer=None):
        captured["with_sampler"] = with_sampler
        return SimpleNamespace(trace_events=[])

    monkeypatch.setattr(PipelineRunner, "run", _fake_run)
    monkeypatch.setattr(ModelRunner, "_build_pipeline_metrics", lambda self, result, **kw: "metrics-sentinel")
    monkeypatch.setattr(ModelRunner, "_log_empirical_model_stats", lambda self: None)
    if wrapper_spec in ("dflash", "dspark"):
        monkeypatch.setattr(DflashWrapper, "_is_decode_step", lambda _: True)

    wrapper_classes = {"mtp": MtpWrapper, "dflash": DflashWrapper, "dspark": DsparkWrapper}
    # A real PipelineModel so run_inference takes the PP branch; only the last
    # stage's model is replaced with the spec wrapper.
    fake_model = _make_pipeline_model(num_layers=2, pp_size=2, world_size=4)
    if wrapper_spec is not None:
        wrapper = MagicMock(spec=wrapper_classes[wrapper_spec])
        wrapper._inner = MagicMock()
        wrapper._inner._inner = None
        fake_model.stages[-1].model = wrapper
    runner = ModelRunner.__new__(ModelRunner)
    runner.user_input = SimpleNamespace(num_queries=1, block_size=16, chrome_trace=None)
    runner.model = fake_model
    runner.sampler = MagicMock()
    runner.perf_models = []
    runner.device_profile = DeviceProfile.all_device_profiles["TEST_DEVICE"]
    runner.request_info_default = None

    metrics = runner.run_inference(
        requests=None,
        generate_inputs_func=lambda model, requests, block_size: {},
        with_sampler=True,
    )

    assert metrics == "metrics-sentinel"
    # MTP/DFlash/DSpark downgrade the runner sampler; plain models keep it on.
    assert captured["with_sampler"] is (wrapper_spec is None)


def test_build_pipeline_plan_rejects_draft_deeper_than_last_stage():
    """Last stage must fit the draft model: a too-deep draft is a candidate skip.

    8 target layers / PP=2 leaves 4 decoder layers on the last stage; a 6-layer
    DFlash draft would previously abort the worker with a plain ValueError from
    sync_target_layer_ids. build_pipeline_plan must raise
    UnsupportedPPConfigurationError instead so the serving layer skips the
    candidate.
    """
    model_config = _make_model_config(num_layers=8, pp_size=2, world_size=4)
    model_config.dflash_config = DflashConfig(num_draft_layers=6)
    with pytest.raises(UnsupportedPPConfigurationError, match="4 target decoder layer"):
        build_pipeline_plan(model_config, pp_size=2)

    # DSpark shares the same draft depth budget via draft_num_layers().
    model_config.dspark_config = DsparkConfig(num_draft_layers=6, dspark_block_size=8)
    model_config.dflash_config = None
    with pytest.raises(UnsupportedPPConfigurationError, match="4 target decoder layer"):
        build_pipeline_plan(model_config, pp_size=2)

    # Boundary: draft depth equal to the last stage's decoder count is accepted.
    model_config.dspark_config = None
    model_config.dflash_config = DflashConfig(num_draft_layers=4)
    plan = build_pipeline_plan(model_config, pp_size=2)
    assert [s.num_layers for s in plan.stages] == [4, 4]
    assert plan.stages[-1].extra_draft_layers == 4


def test_pipeline_stage_config_uses_generic_profile_hook(monkeypatch):
    from tensor_cast.transformers import custom_model_registry as registry

    cfg = _make_model_config(num_layers=6, pp_size=2, world_size=4)
    cfg.hf_config.model_type = "synthetic_stage_adapter"
    calls = []

    def configure(local, spec):
        calls.append(spec)
        local.hf_config.get_text_config().adapter_stage_start = spec.layer_start

    monkeypatch.setitem(
        registry._MODEL_PROFILE_REGISTRY,
        "synthetic_stage_adapter",
        registry.ModelProfile(model_type="synthetic_stage_adapter", pipeline_stage_config=configure),
    )
    stage = PipelineStageSpec(1, 2, 3, 6, False, True)
    local = build_stage_model_config(cfg, stage)
    assert calls == [stage]
    assert local.hf_config.get_text_config().adapter_stage_start == 3
    assert not hasattr(cfg.hf_config.get_text_config(), "adapter_stage_start")


def test_pipeline_export_chrome_trace_rejects_directory_and_missing_parent(tmp_path):
    from tensor_cast.pipeline_parallel import PipelineRunner

    with pytest.raises(ValueError, match="must be a file, got a directory"):
        PipelineRunner.export_chrome_trace(str(tmp_path), [])
    with pytest.raises(ValueError, match="must be a file, got a directory"):
        PipelineRunner.export_chrome_trace(str(tmp_path) + os.sep, [])
    with pytest.raises(ValueError, match="must be a file, got a directory"):
        PipelineRunner.export_chrome_trace(str(tmp_path / "trace.json") + "/", [])
    with pytest.raises(ValueError, match="output directory does not exist"):
        PipelineRunner.export_chrome_trace(str(tmp_path / "missing" / "trace.json"), [])
    path_output = tmp_path / "trace_path.json"
    PipelineRunner.export_chrome_trace(path_output, [])
    assert path_output.is_file()
