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

from types import SimpleNamespace

import pytest
import torch

from tensor_cast.core.cache_layout import AttentionCacheLayout, attention_cache_layout, owner_local_page_count
from tensor_cast.core.resident_memory import resident_memory_policy
from tensor_cast.memory_accounting import CacheMemoryEntry, CacheMemoryInventory, ForwardMemorySummary
from tensor_cast.layers.rotary_embedding import RotaryCacheLayout


def test_non_kimi_backend_can_declare_cache_layout():
    class Backend:
        @staticmethod
        def cache_layout(config, dtype):
            return AttentionCacheLayout(80, torch.float32, 2) if dtype == torch.float8_e4m3fn else None

    model = SimpleNamespace(
        text_config=SimpleNamespace(),
        model_config=SimpleNamespace(dtype=torch.float8_e4m3fn, mla_config=SimpleNamespace(mla_cls=Backend)),
    )
    assert attention_cache_layout(model).main_bytes_per_token == 80
    assert attention_cache_layout(model, dtype=torch.bfloat16) is None
    assert owner_local_page_count([1, 1], 8, 128) == 2
    assert owner_local_page_count([1025], 8, 128) == 2


def test_dsa_config_alone_does_not_select_a_cache_layout():
    model = SimpleNamespace(
        text_config=SimpleNamespace(dsa_config={"index_topk": 2048}), model_config=SimpleNamespace(mla_config=None)
    )
    assert attention_cache_layout(model) is None
    assert not resident_memory_policy(model).retain_vision


def test_persistent_resources_are_counted_once():
    inventory = CacheMemoryInventory((CacheMemoryEntry("kda:0", (), 10, 0, 0), CacheMemoryEntry("kv:1", (), 40, 40, 1)))
    summary = ForwardMemorySummary(request_input_bytes=5, activation_peak_bytes=20)
    assert inventory.fixed_bytes == 10
    assert summary.peak_memory_bytes(1000, sum(e.size_bytes for e in inventory.entries)) == 1075


def test_rope_storage_derived_from_tables_and_dtype():
    pair = RotaryCacheLayout(1048576, 64, torch.bfloat16)
    packed_and_pair = RotaryCacheLayout(1048576, 64, torch.bfloat16, retain_packed=True)
    fp32_pair = RotaryCacheLayout(1048576, 64, torch.float32)
    assert pair.size_bytes == 2**28
    assert packed_and_pair.size_bytes == 3 * 2**27
    assert fp32_pair.size_bytes == 2**29
    owner = torch.nn.Module()
    packed_and_pair.register(owner)
    assert sum(t.numel() * t.element_size() for t in owner.buffers()) == packed_and_pair.size_bytes


def test_common_rope_cache_materializes_declared_packed_storage():
    from tensor_cast.layers.rotary_embedding import CachingRotaryEmb

    class Rotary(torch.nn.Module):
        rope_cache_layout = RotaryCacheLayout(32, 8, torch.bfloat16, retain_packed=True)

        def forward(self, x, positions):
            return (
                torch.empty(1, positions.numel(), 8, device="meta", dtype=x.dtype),
                torch.empty(1, positions.numel(), 8, device="meta", dtype=x.dtype),
            )

    cached = CachingRotaryEmb(Rotary(), torch.bfloat16, 32)
    assert sum(t.numel() * t.element_size() for t in cached.buffers()) == Rotary.rope_cache_layout.size_bytes
    assert cached.packed_cache.shape == (32, 8)


@pytest.mark.parametrize("width,scale", [(0, 1), (656, 0), (-1, 1)])
def test_cache_layout_rejects_invalid_widths(width, scale):
    with pytest.raises(ValueError, match="positive"):
        AttentionCacheLayout(width, torch.float32, scale)


def test_quant_profile_receives_hf_metadata_without_changing_legacy_callbacks(monkeypatch):
    from tensor_cast.core import config_resolver
    from tensor_cast.model_config import QuantConfig

    original = QuantConfig()
    hf = SimpleNamespace(model_type="synthetic")
    seen = []

    def resolver(quant, *, hf_config=None):
        seen.append(hf_config)
        return quant

    monkeypatch.setattr(config_resolver, "get_model_profile", lambda _: SimpleNamespace(quant_config_resolver=resolver))
    assert config_resolver._resolve_model_quant_config("synthetic", original, hf) is original
    assert seen == [hf]
    monkeypatch.setattr(
        config_resolver, "get_model_profile", lambda _: SimpleNamespace(quant_config_resolver=lambda q: q)
    )
    assert config_resolver._resolve_model_quant_config("legacy", original, hf) is original


def test_config_loader_registry_handles_unowned_sources_and_propagates_failures(monkeypatch):
    from tensor_cast.transformers import custom_model_registry as registry

    monkeypatch.setattr(registry, "_CONFIG_LOADERS", {})
    result = SimpleNamespace(model_type="synthetic")
    registry.register_config_loader("synthetic", lambda source: result if source == "owned" else None)
    assert registry.load_registered_config("other") is None
    assert registry.load_registered_config("owned") is result

    def fail(source):
        raise ValueError("invalid owned configuration")

    registry.register_config_loader("failure", fail)
    with pytest.raises(ValueError, match="invalid owned"):
        registry.load_registered_config("other")


def test_new_profile_policies_require_callable_implementations():
    from tensor_cast.adapter.profile import validate_profile
    from tensor_cast.transformers.custom_model_registry import ModelProfile

    for name in ("post_shard_method", "mla_class_resolver", "reuse_mlp_only", "pipeline_stage_config"):
        report = validate_profile(ModelProfile(model_type="synthetic", **{name: "invalid"}))
        assert name in {issue.field for issue in report.issues}


def test_pinned_remote_loader_does_not_pass_hub_revision_to_model_constructor(monkeypatch):
    from unittest.mock import MagicMock
    from tensor_cast.transformers.utils import AutoModelConfigLoader
    from tensor_cast.transformers import utils
    from transformers import AutoModel

    config = SimpleNamespace(model_type="synthetic", auto_map={"AutoModel": "repo/model--module.Model"})
    loader = AutoModelConfigLoader()
    monkeypatch.setattr(utils, "get_model_profile", lambda _: SimpleNamespace(remote_code_revision="reviewed-sha"))
    model_class = MagicMock()
    resolve = MagicMock(return_value=model_class)
    monkeypatch.setattr("transformers.dynamic_module_utils.get_class_from_dynamic_module", resolve)
    register = MagicMock()
    create = MagicMock(return_value="loaded")
    monkeypatch.setattr(AutoModel, "register", register)
    monkeypatch.setattr(AutoModel, "from_config", create)
    for _ in range(2):
        assert loader.load_model(config, torch.bfloat16) == "loaded"
    resolve.assert_called_with("module.Model", "repo/model", code_revision="reviewed-sha")
    create.assert_called_with(config, dtype=torch.bfloat16, trust_remote_code=True)
    assert "code_revision" not in create.call_args.kwargs


@pytest.mark.parametrize("language_model_only", [False, True])
@pytest.mark.parametrize("is_first", [False, True])
def test_pipeline_vision_residency_respects_explicit_language_only(monkeypatch, language_model_only, is_first):
    from tensor_cast.core import model_builder
    from tensor_cast.core.resident_memory import ResidentMemoryPolicy
    from tensor_cast.transformers.module_omission import omit_model_parts

    class Stage(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._inner = torch.nn.Module()
            self._inner.language_model = torch.nn.Linear(4, 4, device="meta")
            self._inner.vision_tower = torch.nn.Linear(4, 8, device="meta")
            self._inner.mm_projector = torch.nn.Linear(8, 4, device="meta")
            self.is_vl_model = True
            self.text_config = SimpleNamespace()
            self.resident_memory_policy = ResidentMemoryPolicy(retain_vision=True)

        def unwrap(self):
            return self._inner

    stage = Stage()
    vision_parameters = list(stage._inner.vision_tower.parameters())
    connector_parameters = list(stage._inner.mm_projector.parameters())
    language_parameters = list(stage._inner.language_model.parameters())
    if language_model_only:
        omit_model_parts(stage._inner, ("vision_tower", "mm_projector"))
    monkeypatch.setattr(model_builder, "get_vl_language_model", lambda m: m.unwrap().language_model)
    monkeypatch.setattr(model_builder, "get_visual", lambda m: m.unwrap().vision_tower)
    monkeypatch.setattr(model_builder, "CausalLmWrapper", lambda config, language: language)

    result = model_builder._narrow_pipeline_vl_stage_to_language_model(stage, SimpleNamespace(is_first=is_first))
    registered = {id(p) for p in result.parameters()}
    assert {id(p) for p in language_parameters} <= registered
    expected_resident = is_first and not language_model_only
    for parameter in vision_parameters + connector_parameters:
        assert (id(parameter) in registered) == expected_resident


@pytest.mark.parametrize("owners", [1, 8])
@pytest.mark.parametrize("draft_sharded", [False, True])
def test_explicit_capacity_separates_main_indexer_scale_and_draft(monkeypatch, owners, draft_sharded):
    from tensor_cast.core import input_generator as inputs
    from tensor_cast.core import cache_layout

    monkeypatch.setattr(cache_layout, "attention_cache_layout", lambda model: AttentionCacheLayout(656, torch.float32))
    monkeypatch.setattr(inputs, "kv_cache_excluded_layer_indices", lambda model: {1})
    monkeypatch.setattr(inputs, "_draft_layer_count", lambda config: 1)
    model = SimpleNamespace(
        num_hidden_layers=3,
        model_config=SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=owners)),
        _inner=SimpleNamespace(draft_hf_config=SimpleNamespace(tensor_cast_draft_dcp=draft_sharded)),
    )
    payload = {
        "kv_cache_by_layers": {
            0: torch.empty((5, 128, 656), dtype=torch.uint8, device="meta"),
            1: torch.empty((1,), device="meta"),
            2: torch.empty((5, 128, 576), dtype=torch.bfloat16, device="meta"),
        },
        "indexer_cache_by_layers": {0: torch.empty((7, 128, 128), dtype=torch.int8, device="meta")},
        "indexer_scale_cache_by_layers": {0: torch.empty((7, 128, 1), device="meta")},
    }
    assert inputs.explicit_layout_capacity_bytes_per_token(model, payload) == (
        (656 + 128 + 4) / owners + 1152 / (owners if draft_sharded else 1)
    )
