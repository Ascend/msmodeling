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

"""Speculators GQA checkpoint compatibility through the public draft loader."""

from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from tensor_cast.layers.dflash import build_draft_hf_config, load_dflash_draft_config_dict
from tensor_cast.layers.draft_registry import normalize_draft_config
from tensor_cast.layers.dspark import apply_cli_overrides_to_dspark_config, build_dspark_draft_and_wrapper
from tensor_cast.model_config import DsparkConfig


@pytest.fixture
def nested_source():
    return {
        "architectures": ["DSparkDraftModel"],
        "aux_hidden_state_layer_ids": [76, 80, 84, 88, 92],
        "block_size": 7,
        "markov_rank": 512,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "sample_from_anchor": True,
        "transformer_layer_config": {
            "model_type": "qwen3",
            "hidden_size": 7168,
            "vocab_size": 163840,
            "num_hidden_layers": 5,
            "num_attention_heads": 96,
            "num_key_value_heads": 16,
            "head_dim": 64,
            "intermediate_size": 14336,
            "layer_types": ["sliding_attention"] * 5,
            "sliding_window": 2048,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000},
        },
    }


def test_nested_checkpoint_resolves_real_geometry_and_cli_overrides():
    path = Path(__file__).resolve().parents[3] / "tensor_cast/runtime_configs/draft_configs/gqa-draft-config.json"
    original = path.read_bytes()
    scfg = DsparkConfig(draft_model_config_path=str(path), dspark_acceptance_length=1.7)
    apply_cli_overrides_to_dspark_config(scfg, cli_block_size=4)
    assert scfg.num_draft_layers == 5
    assert scfg.dspark_block_size == 4
    assert scfg.dspark_acceptance_length == 1.7
    assert scfg.aux_hidden_state_layer_ids == [76, 80, 84, 88, 92]
    assert scfg.markov_rank == 512
    assert scfg.enable_confidence_head and scfg.confidence_head_with_markov
    cfg = build_draft_hf_config(scfg.to_dflash_config(), target_hidden_size=7168, target_vocab_size=163840)
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (96, 16, 64)
    assert cfg.intermediate_size == 14336
    assert cfg.layer_types == ["sliding_attention"] * 5
    assert cfg.sliding_window == 2048
    assert not hasattr(cfg, "transformer_layer_config")
    assert getattr(cfg, "tensor_cast_draft_family", None) is None
    assert path.read_bytes() == original


def test_cli_layers_and_markov_override_checkpoint(tmp_path, nested_source):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(nested_source), encoding="utf-8")
    scfg = DsparkConfig(draft_model_config_path=str(path), markov_rank_override=128)
    apply_cli_overrides_to_dspark_config(scfg, cli_block_size=4, cli_num_draft_layers=3)
    assert scfg.num_draft_layers == 3
    assert scfg.layer_types == ["sliding_attention"] * 3
    assert scfg.markov_rank == 128
    assert scfg.aux_hidden_state_layer_ids == [76, 80, 84, 88, 92]


def test_flat_fields_and_existing_target_ids_keep_priority(nested_source):
    nested_source.update(num_hidden_layers=3, target_layer_ids=[1, 2])
    nested_source["dflash_config"] = {"target_layer_ids": [3, 4]}
    normalized = normalize_draft_config(nested_source)
    assert normalized["num_hidden_layers"] == 3
    assert normalized["target_layer_ids"] == [1, 2]
    assert normalized["dflash_config"]["target_layer_ids"] == [3, 4]


def test_normalization_is_nonmutating_and_idempotent(nested_source):
    original = deepcopy(nested_source)
    normalized = normalize_draft_config(nested_source)
    assert nested_source == original
    assert normalize_draft_config(normalized) == normalized


@pytest.mark.parametrize("invalid", [None, [], "qwen3", 1])
def test_malformed_nested_geometry_is_rejected(invalid):
    with pytest.raises(ValueError, match="transformer_layer_config must be an object"):
        normalize_draft_config({"transformer_layer_config": invalid})


def test_flat_gqa_profile_is_unchanged(nested_source):
    flat = dict(nested_source["transformer_layer_config"], target_layer_ids=[1, 2])
    assert normalize_draft_config(flat) == flat


@pytest.mark.parametrize("conflict", [{"attention_type": "mla"}, {"kv_lora_rank": 512}])
def test_gqa_architecture_rejects_conflicting_mla_geometry(nested_source, conflict):
    nested_source.update(conflict)
    with pytest.raises(ValueError, match="requires GQA attention geometry"):
        normalize_draft_config(nested_source)


def test_top_level_aux_alias_loads_without_nested_geometry(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"model_type": "qwen3", "aux_hidden_state_layer_ids": [1, 2]}))
    assert load_dflash_draft_config_dict(str(path))["target_layer_ids"] == [1, 2]


def test_legacy_flat_dspark_adapts_target_layers_to_pipeline_stage(monkeypatch):
    path = Path(__file__).resolve().parents[3] / "tensor_cast/runtime_configs/draft_configs/kimi-k3-dspark7.json"
    scfg = DsparkConfig(draft_model_config_path=str(path))
    draft_cls, wrapper_cls = Mock(), Mock()
    draft_cls.__name__ = "MockDraft"
    monkeypatch.setattr("tensor_cast.layers.dspark.get_dspark_family", lambda *args, **kwargs: (draft_cls, wrapper_cls))
    monkeypatch.setattr("tensor_cast.layers.dspark.resolve_target_embed_and_lm_head", lambda model: (None, None))

    wrapper = build_dspark_draft_and_wrapper(
        Mock(), scfg, None, num_target_hidden_layers=25, target_hidden_size=7168, target_vocab_size=163840
    )

    assert wrapper is wrapper_cls.return_value
    assert scfg.aux_hidden_state_layer_ids == [0, 6, 12, 18, 24]


def test_nested_dspark_rejects_target_layers_outside_visible_depth(tmp_path, nested_source):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(nested_source), encoding="utf-8")
    scfg = DsparkConfig(draft_model_config_path=str(path))

    with pytest.raises(ValueError, match="Draft target_layer_ids exceed the target model depth"):
        build_dspark_draft_and_wrapper(
            Mock(), scfg, None, num_target_hidden_layers=25, target_hidden_size=7168, target_vocab_size=163840
        )
