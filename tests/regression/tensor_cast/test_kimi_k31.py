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

"""Structural guardrails for the experimental config-only K3.1 variant."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensor_cast.layers.mla import DeepseekSparseAttentionIndexer
from tensor_cast.transformers.builtin_model.kimi_k31 import (
    KimiK31Indexer,
    KimiK31SparseAttention,
    validate_dsa_config,
)


def config():
    return SimpleNamespace(
        num_hidden_layers=4,
        hidden_size=32,
        q_lora_rank=16,
        linear_attn_config={"full_attn_layers": [4], "kda_layers": [1, 2, 3]},
        dsa_config={
            "dsa_layers": [4],
            "index_topk": 2048,
            "index_head_dim": 128,
            "index_num_heads": 32,
            "index_rope-dim": 0,
            "indexer_use_fp8": False,
            "index_k_norm_type": "layernorm",
            "index_topk_freq": 1,
            "index_skip_topk_offset": 1,
        },
    )


def test_config_normalization_and_partition():
    c = config()
    assert validate_dsa_config(c)["index_rope_dim"] == 0
    c.dsa_config["dsa_layers"] = [3]
    with pytest.raises(ValueError, match="full_attn_layers"):
        validate_dsa_config(c)


@pytest.mark.parametrize("key,value", [("indexer_use_fp8", True), ("index_topk_freq", 2), ("index_rope_dim", 64)])
def test_unsupported_variants_fail_explicitly(key, value):
    c = config()
    validate_dsa_config(c)
    c.dsa_config[key] = value
    with pytest.raises(ValueError):
        validate_dsa_config(c)


@pytest.mark.parametrize("context,selected", [(1024, 1024), (4096, 2048)])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_no_rope_indexer_shapes_and_topk_cap(context, selected, cache_dtype):
    c = config()
    validate_dsa_config(c)
    with torch.device("meta"):
        indexer = DeepseekSparseAttentionIndexer(KimiK31Indexer(c), split_bf16=True).to(torch.bfloat16)
        meta = SimpleNamespace(
            max_total_seq_len=context,
            slot_mapping=None,
            block_table_tensor=None,
            seq_lens=None,
            query_lens=None,
        )
        result = indexer(
            torch.empty(1, 1, 32, dtype=torch.bfloat16),
            torch.empty(1, 16, dtype=torch.bfloat16),
            (torch.empty(1, 64), torch.empty(1, 64)),
            torch.empty(64, 16, 128, dtype=cache_dtype),
            meta,
        )
    assert result.shape == (1, 1, selected)
    assert result.dtype == torch.int64


@pytest.mark.parametrize(
    "action,expected_dtype",
    [("DISABLED", torch.bfloat16), ("FP8", torch.float8_e4m3fn), ("INT8", torch.int8)],
)
def test_indexer_cache_storage_follows_cli_fp8(action, expected_dtype):
    from tensor_cast.core.input_generator import _resolve_indexer_cache_dtype
    from tensor_cast.core.quantization.config import create_quant_config
    from tensor_cast.core.quantization.datatypes import QuantizeAttentionAction

    quant_config = create_quant_config(quantize_attention_action=QuantizeAttentionAction(action))
    # Exercise the wrapper property and the allocator's wrapper-dtype precedence.
    wrapper = KimiK31SparseAttention.__new__(KimiK31SparseAttention)
    torch.nn.Module.__init__(wrapper)
    wrapper.quant_config = quant_config.attention_configs.get(-1)
    model = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16), text_config=None)
    cache_dtype = _resolve_indexer_cache_dtype(model, 3, wrapper)
    assert cache_dtype == expected_dtype
    cache = torch.empty(64, 16, 128, dtype=cache_dtype, device="meta")
    assert cache.numel() * cache.element_size() == 64 * 16 * 128 * (2 if action == "DISABLED" else 1)


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.int8])
def test_dsa_packed_cache_layout_supports_byte_quantization(dtype):
    from tensor_cast.transformers.builtin_model.kimi_k31 import KimiK31SparseAttention

    config = SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)
    layout = KimiK31SparseAttention.cache_layout(config, dtype)
    assert layout.main_bytes_per_token == 656
    assert layout.shard_main_tokens and layout.shard_indexer_tokens
    assert layout.indexer_scale_dtype is torch.float32


def test_vl_decoder_resolution_and_indexer_forwarding():
    from tensor_cast.core.input_generator import _resolve_decoder_layers
    from tensor_cast.transformers.model import _EXTRA_TC_KWARGS_KEYS

    layers = [object(), object()]
    vl = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)))
    assert _resolve_decoder_layers(vl) is layers
    assert "indexer_cache_by_layers" in _EXTRA_TC_KWARGS_KEYS


def test_indexer_constructor_is_scoped_and_idempotent():
    from tensor_cast.transformers.builtin_model import kimi_k3
    from tensor_cast.transformers.builtin_model.kimi_k31 import install_indexer_constructor

    class Attention(torch.nn.Module):
        def __init__(self, config, layer_idx):
            super().__init__()

    original = Attention.__init__
    c = config()
    root = SimpleNamespace(text_config=c)
    try:
        with patch.object(kimi_k3, "_get_k3_class_from_source", return_value=Attention):
            install_indexer_constructor(root, "unused")
            first = Attention.__init__
            install_indexer_constructor(root, "unused")
            assert Attention.__init__ is first
        with torch.device("meta"):
            assert isinstance(Attention(c, 3).indexer, KimiK31Indexer)
            assert not hasattr(Attention(c, 0), "indexer")
            assert not hasattr(Attention(SimpleNamespace(), 3), "indexer")
    finally:
        Attention.__init__ = original
        kimi_k3._K3_PATCH_ORIGINALS.pop("KimiK31.indexer_constructor", None)


def test_structure_scan_excludes_attnres_helpers():
    from tensor_cast.adapter.inspect import inspect_model_structure

    model = torch.nn.Module()
    model.self_attn = torch.nn.Identity()
    model.output_attn_res_norm = torch.nn.LayerNorm(4)
    model.output_attn_res_proj = torch.nn.Linear(4, 1)
    facts, _ = inspect_model_structure(model, SimpleNamespace(model_type="unknown"))
    assert [m.path for m in facts.attention_like_modules] == ["self_attn"]


@pytest.mark.parametrize("exported_config", [False, True])
def test_local_json_uses_user_dimensions_and_qualified_k3_code(exported_config):
    from tensor_cast.transformers.builtin_model.kimi_k31 import load_config_only_variant

    class Config:
        @classmethod
        def from_dict(cls, data):
            return SimpleNamespace(**{**data, "text_config": SimpleNamespace(**data["text_config"])})

    c = config()
    data = {
        "architectures": ["KimiK31ForConditionalGeneration"],
        "auto_map": {"AutoModel": "modeling_kimi_k3.KimiK3ForConditionalGeneration"},
        "text_config": {**vars(c), "auto_map": {"AutoConfig": "configuration_kimi_k3.KimiLinearConfig"}},
    }
    if exported_config:
        data["auto_map"] = {"AutoConfig": "configuration_kimi_k3.KimiK3Config"}
        del data["text_config"]["auto_map"]
    with patch("transformers.dynamic_module_utils.get_class_from_dynamic_module", return_value=Config):
        result = load_config_only_variant(data)
    assert result.text_config.hidden_size == 32
    assert result.text_config.dsa_config["index_rope_dim"] == 0
    assert result.text_config.auto_map["AutoConfig"].startswith("moonshotai/Kimi-K3--")
    assert result.auto_map["AutoModelForCausalLM"] == (
        "moonshotai/Kimi-K3--modeling_kimi_k3.KimiK3ForConditionalGeneration"
    )
    assert result.architectures == ["KimiK31ForConditionalGeneration"]
    assert ("auto_map" in data["text_config"]) is not exported_config
    assert "index_rope-dim" in data["text_config"]["dsa_config"]  # original JSON is not mutated


@pytest.mark.parametrize("window", [7, 8])
def test_speculative_decode_dcp_uses_explicit_phase(window):
    from tensor_cast.layers.attention import is_dcp_decode_batch

    assert is_dcp_decode_batch(None, None, [131072], [window], [True])
    assert not is_dcp_decode_batch(None, None, [131072], [window], [False])
    assert not is_dcp_decode_batch(None, None, [131072, 131072], [window, window], [True, False])
    assert not is_dcp_decode_batch(None, None, [window], [window], [True])


def test_dsa_dcp_main_blocks_use_backend_layout():
    from tensor_cast.core.input_generator import dcp_sharded_num_blocks, dcp_kv_token_capacity_factor
    from tensor_cast.transformers.builtin_model.kimi_k31 import KimiK31SparseAttention

    model = SimpleNamespace(
        model_config=SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=4),
            mla_config=SimpleNamespace(mla_cls=KimiK31SparseAttention),
            dtype=torch.float8_e4m3fn,
        ),
        text_config=SimpleNamespace(model_type="kimi_k3", kv_lora_rank=512, qk_rope_head_dim=64),
    )
    assert dcp_sharded_num_blocks(model, 17) == 5
    # Explicit owner-local allocation handles the caches; do not multiply the combined warmup pool again.
    assert dcp_kv_token_capacity_factor(model) == 1


def test_dsa_dcp_global_topk_to_local_owner():
    from tensor_cast.transformers.builtin_model.kimi_k31 import KimiK31SparseAttention

    indices = torch.tensor([[1, 4, 6, -1]])
    stub = SimpleNamespace(dcp_group=SimpleNamespace(world_size=2, rank_in_group=0))
    assert torch.equal(KimiK31SparseAttention._remap_dcp_topk(stub, indices), torch.tensor([[-1, 2, 3, -1]]))


def test_public_config_preserves_identity_and_defaults_missing_indexer_flag():
    from tensor_cast.transformers.builtin_model.kimi_k31 import load_config_only_variant
    from tensor_cast.transformers.custom_model_registry import get_model_profile

    class Parser:
        @classmethod
        def from_dict(cls, data):
            return SimpleNamespace(**{**data, "text_config": SimpleNamespace(**data["text_config"])})

    # Minimal public-schema case; no external fixture or network dependency.
    full = list(range(4, 93, 4)) + [93]
    text = config()
    text.num_hidden_layers = 93
    text.linear_attn_config = {
        "full_attn_layers": full,
        "kda_layers": [i for i in range(1, 94) if i not in full],
    }
    text.dsa_config["dsa_layers"] = full
    del text.dsa_config["indexer_use_fp8"]
    data = {"model_type": "kimi_k31", "text_config": vars(text)}
    with patch("transformers.dynamic_module_utils.get_class_from_dynamic_module", return_value=Parser):
        loaded = load_config_only_variant(data)
    assert loaded.model_type == "kimi_k31"
    assert get_model_profile(loaded.model_type).model_family == "kimi_k3"
    assert loaded.text_config.dsa_config["indexer_use_fp8"] is False
    assert len(loaded.text_config.dsa_config["dsa_layers"]) == 24
    assert len(loaded.text_config.linear_attn_config["kda_layers"]) == 69
    assert "indexer_use_fp8" not in data["text_config"]["dsa_config"]


def test_config_only_bridge_pins_reviewed_python_revision():
    from tensor_cast.transformers.builtin_model.kimi_k31 import load_config_only_variant
    from tensor_cast.transformers.builtin_model.kimi_k3 import KIMI_K3_IMPLEMENTATION_REVISION

    class Parser:
        @classmethod
        def from_dict(cls, data):
            return SimpleNamespace(**{**data, "text_config": SimpleNamespace(**data["text_config"])})

    data = {"model_type": "kimi_k31", "text_config": vars(config())}
    with patch("transformers.dynamic_module_utils.get_class_from_dynamic_module", return_value=Parser) as loader:
        load_config_only_variant(data)
    assert loader.call_args.kwargs["code_revision"] == KIMI_K3_IMPLEMENTATION_REVISION


@pytest.mark.parametrize("suffix", ["norm", "proj"])
def test_structure_scan_excludes_attention_named_helper_classes(suffix):
    from tensor_cast.adapter.inspect import inspect_model_structure

    helper_type = type("SomeAttentionHelper", (torch.nn.Module,), {})
    model = torch.nn.Module()
    model.self_attn = torch.nn.Identity()
    setattr(model, f"attn_{suffix}", helper_type())
    facts, _ = inspect_model_structure(model, SimpleNamespace(model_type="unknown"))
    assert [module.path for module in facts.attention_like_modules] == ["self_attn"]


def test_kimi_variant_routes_dense_and_sparse_without_reverse_imports():
    from tensor_cast.layers.mla import MultiheadLatentAttentionTensorCast
    from tensor_cast.transformers.builtin_model import kimi_k3, kimi_k31

    dense = SimpleNamespace(get_text_config=lambda: SimpleNamespace())
    sparse = SimpleNamespace(get_text_config=lambda: SimpleNamespace(dsa_config={"index_topk": 2048}))
    assert kimi_k3.resolve_kimi_variant(dense) is None
    assert kimi_k3._resolve_kimi_mla_class(dense) is MultiheadLatentAttentionTensorCast
    variant = kimi_k3.resolve_kimi_variant(sparse)
    assert variant.prepare_config is kimi_k31.install_indexer_constructor
    assert variant.configure_precision is kimi_k31.configure_deployment_precision
    assert kimi_k3._resolve_kimi_mla_class(sparse) is kimi_k31.KimiK31SparseAttention


def test_variant_registry_rejects_duplicates_and_ambiguous_matches(monkeypatch):
    from tensor_cast.transformers.builtin_model import kimi_k3

    def matches(_):
        return True

    variant = kimi_k3.KimiVariant(matches, matches, matches, torch.nn.Identity)
    monkeypatch.setattr(kimi_k3, "_KIMI_VARIANTS", {})
    kimi_k3.register_kimi_variant("first", variant)
    kimi_k3.register_kimi_variant("first", variant)
    with pytest.raises(ValueError, match="already registered"):
        kimi_k3.register_kimi_variant("first", kimi_k3.KimiVariant(matches, matches, matches, torch.nn.Linear))
    kimi_k3.register_kimi_variant("second", variant)
    with pytest.raises(ValueError, match="Multiple Kimi variants"):
        kimi_k3.resolve_kimi_variant(SimpleNamespace())
