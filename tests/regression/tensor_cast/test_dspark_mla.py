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


"""Route MLA checkpoint geometry without silently constructing a GQA draft."""

import json
from types import SimpleNamespace

import pytest
import torch

from tensor_cast.layers.dflash import build_draft_hf_config
from tensor_cast.layers.draft_registry import get_dspark_family, normalize_draft_config
from tensor_cast.layers.dspark import apply_cli_overrides_to_dspark_config
from tensor_cast.layers.dspark_mla import DsparkMLADraft
from tensor_cast.layers.dspark import DsparkWrapper
from tensor_cast.model_config import DsparkConfig
from tensor_cast.parallel_group import _DEFAULT_PG


def checkpoint():
    return {
        "architectures": ["K3DSparkModel"],
        "model_type": "k3_dspark",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "q_lora_rank": 16,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "layer_types": ["full_attention"] * 2,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "attention_bias": False,
        "vocab_size": 128,
        "target_layer_ids": [1, 3],
        "block_size": 7,
        "markov_rank": 32,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "sample_from_anchor": True,
        "full_attention_causal": True,
        "dflash_config": {"causal": True},
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    }


def build(tmp_path, **overrides):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(checkpoint()), encoding="utf-8")
    scfg = DsparkConfig(draft_model_config_path=str(path), context_length=1024, **overrides)
    apply_cli_overrides_to_dspark_config(scfg, cli_block_size=4)
    cfg = build_draft_hf_config(scfg.to_dflash_config(), target_hidden_size=64, target_vocab_size=128)
    with torch.device("meta"):
        draft = DsparkMLADraft(cfg, scfg.to_dflash_config(), scfg, layer_idx_offset=4)
    return scfg, cfg, draft


def test_config_routes_to_mla_and_owns_latent_projections(tmp_path):
    scfg, cfg, draft = build(tmp_path)
    assert get_dspark_family(cfg.tensor_cast_draft_family, default=(None, None)) == (
        DsparkMLADraft,
        DsparkWrapper,
    )
    assert scfg.num_draft_layers == 2 and scfg.aux_hidden_state_layer_ids == [1, 3]
    assert scfg.dspark_block_size == 4 and scfg.markov_rank == 32
    assert cfg.tensor_cast_latent_cache_width == 24
    assert not hasattr(draft, "context_kv_proj")
    attn = draft.layers[0].dflash_block.self_attn
    assert attn._inner.fused_qkv_a_proj.weight.shape == (40, 64)
    assert not hasattr(attn._inner, "k_proj")
    assert attn.W_UK_T.shape == (4, 8, 16)
    assert attn.W_UV.shape == (4, 16, 8)
    assert attn._use_mlapo_fusion() is False
    assert draft.markov_head.markov_rank == 32
    assert draft.confidence_head.proj.in_features == 96


@pytest.mark.parametrize("rank", [0, 16, 256])
def test_explicit_markov_override_wins_over_file(tmp_path, rank):
    scfg, _, _ = build(tmp_path, markov_rank_override=rank)
    assert scfg.markov_rank == rank
    apply_cli_overrides_to_dspark_config(scfg, prefer_existing=True)
    assert scfg.markov_rank == rank


@pytest.mark.parametrize(
    "field,value",
    [
        ("kv_lora_rank", 0),
        ("layer_types", ["sliding_attention"] * 2),
        ("full_attention_causal", False),
        ("target_layer_ids", []),
    ],
)
def test_unsupported_or_incomplete_checkpoint_fails_before_build(field, value):
    source = checkpoint()
    source[field] = value
    with pytest.raises(ValueError):
        normalize_draft_config(source)


def test_context_and_noise_use_per_layer_latent_cache(tmp_path):
    _, cfg, draft = build(tmp_path)
    caches = {i: torch.empty(10, 128, 24, device="meta", dtype=torch.bfloat16) for i in [4, 5]}
    context = torch.empty(1, 4, 128, device="meta", dtype=torch.bfloat16)
    noise = torch.empty(1, 4, 64, device="meta", dtype=torch.bfloat16)
    positions = torch.arange(1024, 1028, device="meta").view(1, 4)
    draft.configure_parallel(SimpleNamespace(tp_group=_DEFAULT_PG))
    prepared = draft.prepare_context_kv(
        context,
        batch=1,
        block=4,
        attn_use_configured_context=True,
        kv_cache_by_layers=caches,
    )
    assert prepared["context"] == 1024
    assert prepared["kv_cache_by_layers"] is caches
    assert draft.run_noise_decoder(noise, positions, prepared).shape == (
        1,
        4,
        cfg.hidden_size,
    )


def test_traced_draft_contains_mla_and_cache_writes_not_gqa(tmp_path):
    from torch.fx.experimental.proxy_tensor import make_fx

    _, _, draft = build(tmp_path)
    caches = {i: torch.empty(10, 128, 24, device="meta", dtype=torch.bfloat16) for i in [4, 5]}
    positions = torch.arange(1024, 1028, device="meta").view(1, 4)

    def forward(context, noise):
        prepared = draft.prepare_context_kv(
            context, batch=1, block=4, attn_use_configured_context=True, kv_cache_by_layers=caches
        )
        return draft.run_noise_decoder(noise, positions, prepared)

    graph = make_fx(forward)(
        torch.empty(1, 4, 128, device="meta", dtype=torch.bfloat16),
        torch.empty(1, 4, 64, device="meta", dtype=torch.bfloat16),
    )
    targets = [n.target for n in graph.graph.nodes if n.op == "call_function"]
    assert targets.count(torch.ops.tensor_cast.multihead_latent_attention.default) == 2
    assert targets.count(torch.ops.tensor_cast.siso_reshape_and_cache.default) == 4
    assert not any("flash_attention" in str(t) for t in targets)


def test_tp_changes_heads_but_not_latent_cache_width(tmp_path):
    from tensor_cast.layers.parallel_linear import ColumnParallelLinear, RowParallelLinear
    from tensor_cast.parallel_group import ParallelGroup

    _, _, draft = build(tmp_path)
    group = ParallelGroup(0, [[0, 1]], 2)
    for layer in draft.layers:
        inner = layer.dflash_block.self_attn._inner
        inner.q_b_proj = ColumnParallelLinear(inner.q_b_proj, tp_group=group, global_tp_group=group, head_num=4)
        inner.kv_b_proj = ColumnParallelLinear(inner.kv_b_proj, tp_group=group, global_tp_group=group, head_num=4)
        inner.o_proj = RowParallelLinear(inner.o_proj, tp_group=group, global_tp_group=group, head_num=4)
    draft.configure_parallel(SimpleNamespace(tp_group=group))
    attn = draft.layers[0].dflash_block.self_attn
    assert attn.W_UK_T.shape == (2, 8, 16)
    assert attn.W_UV.shape == (2, 16, 8)
    assert attn.kv_lora_rank + attn.qk_rope_head_dim == 24


@pytest.mark.parametrize("owners", [1, 2, 8])
def test_latent_cache_dcp_allocates_whole_pages_per_request(tmp_path, monkeypatch, owners):
    from tensor_cast.core import input_generator as generator

    scfg, cfg, draft = build(tmp_path)
    model = SimpleNamespace(
        model_config=SimpleNamespace(
            mla_config=None,
            dspark_config=scfg,
            dflash_config=None,
            parallel_config=SimpleNamespace(tensor_parallel_size=8, decode_context_parallel_size=owners),
            draft_num_layers=lambda: 2,
        ),
        num_hidden_layers=2,
        text_config=SimpleNamespace(model_type="test"),
        _inner=SimpleNamespace(draft=draft, draft_hf_config=cfg),
    )
    monkeypatch.setattr(generator, "kv_cache_excluded_layer_indices", lambda _: [])
    monkeypatch.setattr(generator, "_resolve_main_kv_cache_format", lambda *_: (torch.bfloat16, False))
    caches, _ = generator._get_kv_cache_info(
        model, 100, 128, batch_size=2, total_kv_tokens=2050, request_seq_lens=[1025, 1025], draft_tail_tokens=4
    )
    expected_pages = 2 * ((((1029 + owners - 1) // owners) + 127) // 128)
    assert caches[0].shape == caches[1].shape == (expected_pages, 128, 24)
    assert caches[0].dtype == torch.bfloat16


def test_dcp_mla_collects_heads_and_merges_outputs(tmp_path):
    from torch.fx.experimental.proxy_tensor import make_fx
    from tensor_cast.parallel_group import ParallelGroup

    _, _, draft = build(tmp_path)
    group = ParallelGroup(0, [[0, 1]], 2)
    # This test isolates DCP ownership/merge; the independent TP test checks weight sharding.
    draft.configure_parallel(SimpleNamespace(tp_group=_DEFAULT_PG, dcp_group=group))
    caches = {i: torch.empty(5, 128, 24, device="meta", dtype=torch.bfloat16) for i in [4, 5]}
    positions = torch.arange(1024, 1028, device="meta").view(1, 4)

    def forward(context, noise):
        prepared = draft.prepare_context_kv(
            context, batch=1, block=4, attn_use_configured_context=True, kv_cache_by_layers=caches
        )
        return draft.run_noise_decoder(noise, positions, prepared)

    graph = make_fx(forward)(
        torch.empty(1, 4, 128, device="meta", dtype=torch.bfloat16),
        torch.empty(1, 4, 64, device="meta", dtype=torch.bfloat16),
    )
    cores = [
        n for n in graph.graph.nodes if n.target == torch.ops.tensor_cast.multihead_latent_attention_with_lse.default
    ]
    assert len(cores) == 2
    assert all(n.args[2].meta['val'].shape == (4, 8, 24) for n in cores)
    assert all(n.args[4].meta['val'].shape == (1, 5) for n in cores)
    assert sum(n.target == torch.ops.tensor_cast.all_to_all.default for n in graph.graph.nodes) == 2


@pytest.mark.parametrize("proposals", [1, 3, 7])
def test_anchor_sampling_draft_queries_exclude_verifier_bonus(tmp_path, proposals):
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
    from tensor_cast.runtime import Runtime

    scfg, cfg, draft = build(tmp_path)
    scfg.dspark_block_size = proposals + 1
    dcfg = scfg.to_dflash_config()
    wrapper = DsparkWrapper(scfg, dcfg, cfg, torch.nn.Identity(), draft, cfg)
    assert wrapper.dflash_block_size == proposals + 1
    assert wrapper._draft_query_length() == proposals
    assert not wrapper._exclude_anchor_from_lm_head()
    hidden = torch.empty(2, proposals, 64, device="meta", dtype=torch.bfloat16)
    anchor = torch.zeros(2, 1, dtype=torch.long)
    with Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE):
        logits, count = wrapper._apply_draft_lm_head(hidden, proposals)
        out = wrapper._propose_draft_tokens(hidden, logits, 2, proposals, anchor)
    assert count == proposals
    assert out[0].shape == out[2].shape == (2, proposals)


@pytest.mark.parametrize("architecture", [[], ["OtherDSparkModel"]])
def test_mla_routing_does_not_require_kimi_architecture(architecture):
    source = checkpoint()
    source["architectures"] = architecture
    normalized = normalize_draft_config(source)
    assert normalized["attention_type"] == normalized["tensor_cast_draft_family"] == "mla"
    assert get_dspark_family(normalized["tensor_cast_draft_family"], default=(None, None)) == (
        DsparkMLADraft,
        DsparkWrapper,
    )


@pytest.mark.parametrize("attention", ["gqa", "unsupported"])
def test_conflicting_mla_geometry_is_rejected(attention):
    source = checkpoint()
    source["attention_type"] = attention
    with pytest.raises(ValueError, match="conflicts"):
        normalize_draft_config(source)


@pytest.mark.parametrize("anchor,expected", [(True, 3), (False, 4), (None, 4)])
def test_dspark_anchor_query_policy_is_independent_of_attention(anchor, expected):
    wrapper = object.__new__(DsparkWrapper)
    torch.nn.Module.__init__(wrapper)
    wrapper.dflash_block_size = 4
    wrapper.draft_hf_config = SimpleNamespace(**({} if anchor is None else {"sample_from_anchor": anchor}))
    assert wrapper._draft_query_length() == expected


def test_legacy_gqa_config_keeps_default_family():
    source = {"architectures": ["OtherDraft"], "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64}
    assert normalize_draft_config(source) == source


def test_unimplemented_mla_fusion_is_not_silently_enabled():
    source = checkpoint()
    source["disable_mlapo"] = False
    with pytest.raises(ValueError, match="unfused"):
        normalize_draft_config(source)


def test_mla_tp_plan_shards_heads_and_preserves_replicated_latent_projection(tmp_path):
    from tensor_cast.layers import COLWISE_LINEAR, ROWWISE_LINEAR
    from tensor_cast.parallel_group import ParallelGroup

    _, _, draft = build(tmp_path)
    group = ParallelGroup(0, [[0, 1]], 2)
    plan = draft.build_tp_plan(SimpleNamespace(tp_group=group))
    prefix = "draft.layers.*.dflash_block"
    for name in ("q_b_proj", "kv_b_proj"):
        style, params = plan[f"{prefix}.self_attn.{name}"]
        assert style == COLWISE_LINEAR
        assert params["head_num"] == 4
        assert params["tp_group"] is params["global_tp_group"] is group
    assert plan[f"{prefix}.self_attn.o_proj"][0] == ROWWISE_LINEAR
    assert plan[f"{prefix}.mlp.down_proj"][0] == ROWWISE_LINEAR
    assert plan["draft.fc"][1]["gather_output"] is True
    assert not any("fused_qkv_a_proj" in name for name in plan)


@pytest.mark.parametrize("from_context", [False, True])
def test_dspark_position_ids_use_declared_origin(from_context):
    wrapper = object.__new__(DsparkWrapper)
    torch.nn.Module.__init__(wrapper)
    wrapper.draft_hf_config = SimpleNamespace(draft_position_from_context=from_context)
    wrapper.draft = SimpleNamespace(context_length=1024)
    positions = wrapper._block_position_ids(2, 3, device="cpu", dtype=torch.int64)
    expected = torch.arange(1024 if from_context else 0, 1027 if from_context else 3).expand(2, -1)
    torch.testing.assert_close(positions, expected)


def test_geometry_parser_registration_rejects_conflicts():
    from tensor_cast.layers import draft_registry

    def parser(source):
        return source

    draft_registry.register_draft_attention_parser("test_geometry", parser)
    try:
        draft_registry.register_draft_attention_parser("test_geometry", parser)
        with pytest.raises(ValueError, match="already registered"):
            draft_registry.register_draft_attention_parser("test_geometry", dict)
    finally:
        draft_registry._ATTENTION_PARSERS.pop("test_geometry")


def test_geometry_parser_missing_is_explicit(monkeypatch):
    from tensor_cast.layers import draft_registry

    monkeypatch.setattr(draft_registry, "_ATTENTION_PARSERS", {})
    with pytest.raises(ValueError, match="No draft attention parser registered"):
        normalize_draft_config({"attention_type": "mla"})


def test_dspark_mla_forwards_pcp_cache_metadata(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock, sentinel

    from tensor_cast.layers.dspark_mla import DsparkMLAAttention
    from tensor_cast.layers.mla import MultiheadLatentAttentionTensorCast

    write = Mock(return_value=sentinel.result)
    monkeypatch.setattr(MultiheadLatentAttentionTensorCast, "_write_unfused_mla_cache", write)
    attention = DsparkMLAAttention.__new__(DsparkMLAAttention)
    object.__setattr__(attention, "dcp_group", SimpleNamespace(world_size=1))
    result = attention._write_unfused_mla_cache(
        sentinel.kv,
        sentinel.rope,
        sentinel.cache,
        sentinel.slots,
        sentinel.pcp_slots,
        already_global=True,
        metadata=sentinel.metadata,
    )
    assert result is sentinel.result
    write.assert_called_once_with(
        sentinel.kv,
        sentinel.rope,
        sentinel.cache,
        sentinel.slots,
        sentinel.pcp_slots,
        already_global=True,
        metadata=sentinel.metadata,
    )
