# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under the Mulan PSL v2.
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
"""Registration and patch-structure tests for the qwen4_exp ModelProfile
(Qwen3.8-Flash-Next: 48-layer hybrid [GDN x3, QSA x1] x 12 stack).
"""

from types import SimpleNamespace

import pytest
import torch

import transformers.models.qwen4_exp.modeling_qwen4_exp as hf_qwen4_exp
from tensor_cast.layers.moe_layer import ParallelMoELayer
from tensor_cast.layers.mtp import Qwen4ExpMultiTokenPredictorLayer
from tensor_cast.layers.parallel_linear import RowParallelLinear
from tensor_cast.layers.qwen4_exp_attention import Qwen4ExpQSAAttentionWrapper
from tensor_cast.parallel_group import ParallelGroup
from tensor_cast.transformers.builtin_model import qwen4_exp as qwen4_exp_adapter
from tensor_cast.transformers.builtin_model.qwen4_exp import (
    _patch_qwen4_exp_qsa_attention,
    _set_qwen4_exp_linear_attn_tp_size,
)
from tensor_cast.transformers.custom_model_registry import get_model_profile


def _fake_text_config(**overrides):
    config = SimpleNamespace(
        hidden_size=2560,
        num_attention_heads=24,
        head_dim=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        partial_rotary_factor=0.25,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


class _FakeIndexer(torch.nn.Module):
    def __init__(self, in_features, q_heads, kv_heads, head_dim):
        super().__init__()
        self.index_qk_proj = torch.nn.Linear(in_features, q_heads * head_dim + kv_heads * head_dim, bias=False)


class _FakeQsaAttention(torch.nn.Module):
    def __init__(self, in_features, q_heads, kv_heads, head_dim):
        super().__init__()
        self.indexer = _FakeIndexer(in_features, q_heads, kv_heads, head_dim)

    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


class Qwen4ExpTextDecoderLayer(torch.nn.Module):
    """Name-matched stand-in: patch discovery matches on type name."""

    def __init__(self, in_features, q_heads, kv_heads, head_dim):
        super().__init__()
        self.self_attn = _FakeQsaAttention(in_features, q_heads, kv_heads, head_dim)


def _fake_model(num_layers, in_features=2560, q_heads=4, kv_heads=1, head_dim=128):
    inner = torch.nn.Module()
    for layer_idx in range(num_layers):
        inner.add_module(
            f"layer_{layer_idx}",
            Qwen4ExpTextDecoderLayer(in_features, q_heads, kv_heads, head_dim),
        )
    model = SimpleNamespace(
        _inner=inner,
        parallel_group_manager=None,
        text_config=_fake_text_config(),
    )
    return model


def test_qwen4_exp_profile_is_registered():
    profile = get_model_profile("qwen4_exp")
    assert profile is not None
    # The GDN linear-attention TP plan in transformations.py is gated on
    # model_family == "qwen3_5" (four independent in_proj_qkv/z/b/a
    # projections); qwen4_exp reuses that exact layout.
    assert profile.model_family == "qwen3_5"
    assert profile.moe_module_name == "Qwen4ExpTextSparseMoeBlock"
    assert profile.moe_gate_returns_raw_logits is False
    # qwen4_exp ships as a VL wrapper: num_experts lives under text_config.
    assert profile.moe_num_experts_key == ["text_config", "num_experts"]
    assert profile.moe_field_names_override is not None
    assert profile.patch_method is not None


def test_patch_qsa_attention_installs_wrappers():
    model = _fake_model(num_layers=2)
    patched_count = _patch_qwen4_exp_qsa_attention(model, model.text_config)

    assert patched_count == 2
    for layer in model._inner.modules():
        if not isinstance(layer, Qwen4ExpTextDecoderLayer):
            continue
        wrapper = layer.self_attn
        assert isinstance(wrapper, Qwen4ExpQSAAttentionWrapper)
        # input_generator detection hooks for the indexer cache allocation.
        assert wrapper.is_sparse_layer is True
        assert wrapper.indexer_cache_width == 128
        assert wrapper.block_topk == 2048 // 4
        # The fused indexer projection must be rebound to the wrapper-local
        # copy so the generic TP plan cannot slice the shared KV rows apart,
        # while the official fallback path still finds a usable projection.
        assert wrapper._inner.indexer.index_qk_proj is wrapper.index_qk_linear
        assert wrapper.index_qk_linear is not None
        assert wrapper.index_qk_linear.out_features == (4 + 1) * 128
    # Idempotent: re-running must not double-wrap.
    assert _patch_qwen4_exp_qsa_attention(model, model.text_config) == 0


def test_qsa_wrapper_replicates_indexer_q_rows_under_tp():
    # The indexer is TP-replicated: reference semantics sum block scores
    # over ALL indexer heads before the head-shared top-k, so every rank
    # keeps the full 4 heads and a full copy of the fused projection. This
    # also keeps TP8 (indexer_n_heads=4 not divisible by 8) legal.
    for tp_size, tp_rank in ((2, 1), (8, 5)):
        model = _fake_model(num_layers=1)
        model.parallel_group_manager = SimpleNamespace(
            tp_group=SimpleNamespace(world_size=tp_size, rank_in_group=tp_rank)
        )
        layer = next(m for m in model._inner.modules() if isinstance(m, Qwen4ExpTextDecoderLayer))
        fused = layer.self_attn.indexer.index_qk_proj
        full_q_rows = 4 * 128
        kv_rows = 1 * 128

        _patch_qwen4_exp_qsa_attention(model, model.text_config)

        wrapper = layer.self_attn
        assert isinstance(wrapper, Qwen4ExpQSAAttentionWrapper)
        assert wrapper.num_indexer_heads == 4
        assert wrapper.indexer_head_start == 0
        # Full copy: [all q rows | full shared kv rows] of the fused weight.
        assert torch.equal(wrapper.index_qk_linear.weight[:full_q_rows], fused.weight[:full_q_rows])
        assert torch.equal(
            wrapper.index_qk_linear.weight[full_q_rows:],
            fused.weight[full_q_rows : full_q_rows + kv_rows],
        )


def test_qsa_wrapper_without_attention_meta_falls_back_to_inner():
    model = _fake_model(num_layers=1)
    _patch_qwen4_exp_qsa_attention(model, model.text_config)
    layer = next(m for m in model._inner.modules() if isinstance(m, Qwen4ExpTextDecoderLayer))

    # The official fallback path must stay callable after wrapper
    # construction: the indexer projection is rebound to the wrapper-local
    # copy (TP-shard safe) instead of being cleared to None.
    official_proj = layer.self_attn._inner.indexer.index_qk_proj
    assert isinstance(official_proj, torch.nn.Linear)
    assert official_proj.out_features == (4 + 1) * 128

    hidden_states = torch.randn(2, 3, 2560)
    out = layer.self_attn(hidden_states)
    # The fake inner forward is an identity, so the golden-test passthrough
    # must return the input untouched.
    assert out is hidden_states


def test_qsa_wrapper_unwraps_nested_inner_and_copies_bias():
    # The wrapper constructor walks nested _inner chains to find the HF
    # module holding the indexer, and copies the fused index_qk_proj rows
    # (full q rows + full shared kv rows) including the bias slot.

    class _OuterWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self._inner = inner

    config = _fake_text_config()
    layer = Qwen4ExpTextDecoderLayer(2560, config.indexer_n_heads, config.indexer_kv_heads, config.indexer_head_dim)
    # Give the fused indexer projection a bias so the bias-copy branch runs,
    # and wrap the attention in an extra _inner level so the discovery loop
    # must see through it.
    layer.self_attn.indexer.index_qk_proj = torch.nn.Linear(
        2560, (config.indexer_n_heads + config.indexer_kv_heads) * config.indexer_head_dim, bias=True
    )
    layer.self_attn = _OuterWrapper(layer.self_attn)
    holder = torch.nn.Module()
    holder.add_module("layer_0", layer)
    model = SimpleNamespace(
        _inner=holder,
        parallel_group_manager=None,
        text_config=config,
    )

    assert _patch_qwen4_exp_qsa_attention(model, config) == 1
    wrapper = layer.self_attn
    assert isinstance(wrapper, Qwen4ExpQSAAttentionWrapper)
    # The discovery loop saw through the _OuterWrapper level.
    assert isinstance(wrapper._inner, _OuterWrapper)
    assert isinstance(wrapper._unwrap(), type(layer.self_attn._inner._inner))
    assert wrapper.index_qk_linear is not None
    assert wrapper.index_qk_linear.bias is not None
    expected_rows = (config.indexer_n_heads + config.indexer_kv_heads) * config.indexer_head_dim
    assert wrapper.index_qk_linear.bias.shape == (expected_rows,)


def test_set_linear_attn_tp_size_validates_head_divisibility():
    gdn = SimpleNamespace(num_k_heads=16, num_v_heads=48, head_k_dim=128, head_v_dim=128)
    model = SimpleNamespace(
        _inner=SimpleNamespace(modules=lambda: iter([gdn])),
        parallel_group_manager=SimpleNamespace(tp_group=SimpleNamespace(world_size=4, rank_in_group=0)),
    )
    _set_qwen4_exp_linear_attn_tp_size(model)
    assert gdn.tensor_cast_tp_size == 4

    bad = SimpleNamespace(num_k_heads=16, num_v_heads=48, head_k_dim=128, head_v_dim=128)
    model_bad = SimpleNamespace(
        _inner=SimpleNamespace(modules=lambda: iter([bad])),
        parallel_group_manager=SimpleNamespace(tp_group=SimpleNamespace(world_size=3, rank_in_group=0)),
    )
    try:
        _set_qwen4_exp_linear_attn_tp_size(model_bad)
    except ValueError as exc:
        assert "num_k_heads" in str(exc)
    else:
        raise AssertionError("tp_size=3 must not divide num_k_heads=16")


class _FakeTextModel(torch.nn.Module):
    """isinstance stand-in for the HF Qwen4ExpTextModel (patched into the HF module)."""

    def __init__(self, layers):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)


class _FakeMtpLayer(Qwen4ExpMultiTokenPredictorLayer):
    """MTP layer shell: only ``mtp_block`` matters for the sequence-parallel setup."""

    def __init__(self, mtp_block):
        torch.nn.Module.__init__(self)
        self.mtp_block = mtp_block


def _sp_parallel_layout(tp=2, o_proj_tp=2, dp=2, ep=4, has_ep=True):
    return SimpleNamespace(
        parallel_group_manager=SimpleNamespace(
            tp_group=SimpleNamespace(world_size=tp),
            o_proj_tp_group=SimpleNamespace(world_size=o_proj_tp),
            dp_group=SimpleNamespace(world_size=dp),
            ep_group=SimpleNamespace(world_size=ep),
        ),
        model_config=SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=1, shared_expert_tp_size=1, has_ep=lambda: has_ep),
            moe_config=SimpleNamespace(gate_returns_raw_logits=False),
        ),
    )


def test_sequence_parallel_marks_main_and_mtp_layers(monkeypatch):
    monkeypatch.setattr(hf_qwen4_exp, "Qwen4ExpTextModel", _FakeTextModel)
    main_layers = [Qwen4ExpTextDecoderLayer(2560, 4, 1, 128) for _ in range(3)]
    mtp_block = Qwen4ExpTextDecoderLayer(2560, 4, 1, 128)
    mtp_layer = _FakeMtpLayer(mtp_block)
    inner = torch.nn.Module()
    text_model = _FakeTextModel(main_layers)
    inner.add_module("model", text_model)
    inner.add_module("mtp", mtp_layer)
    layout = _sp_parallel_layout()
    layout._inner = inner
    tp_group = SimpleNamespace(world_size=2)
    layout.parallel_group_manager.tp_group = tp_group

    assert qwen4_exp_adapter._enable_qwen4_exp_sequence_parallel(layout) == 4
    assert all(layer.tensor_cast_sp_group is tp_group for layer in [*main_layers, mtp_block])
    # The bundle is scattered where it enters the main stack and gathered where it leaves it.
    entry, exit_boundary = text_model.layers[0], text_model.layers[-1]
    assert isinstance(entry, qwen4_exp_adapter.Qwen4ExpSequenceParallelBoundary)
    assert (entry.scatter_input, entry.gather_output, entry._inner) == (True, False, main_layers[0])
    assert isinstance(exit_boundary, qwen4_exp_adapter.Qwen4ExpSequenceParallelBoundary)
    assert (exit_boundary.scatter_input, exit_boundary.gather_output) == (False, True)
    assert exit_boundary._inner is main_layers[-1]
    # An MTP block is a one-layer stack of its own.
    block_boundary = mtp_layer.mtp_block
    assert isinstance(block_boundary, qwen4_exp_adapter.Qwen4ExpSequenceParallelBoundary)
    assert (block_boundary.scatter_input, block_boundary.gather_output) == (True, True)
    assert block_boundary._inner is mtp_block


@pytest.mark.parametrize(
    "overrides",
    [
        {"tp": 1, "o_proj_tp": 1},
        {"o_proj_tp": 1},
        {"dp": 4},
        {"has_ep": False},
    ],
)
def test_sequence_parallel_stays_off_for_unsupported_layouts(monkeypatch, overrides):
    monkeypatch.setattr(hf_qwen4_exp, "Qwen4ExpTextModel", _FakeTextModel)
    layers = [Qwen4ExpTextDecoderLayer(2560, 4, 1, 128)]
    layout = _sp_parallel_layout(**overrides)
    layout._inner = _FakeTextModel(layers)

    assert qwen4_exp_adapter._enable_qwen4_exp_sequence_parallel(layout) == 0
    assert not hasattr(layers[0], "tensor_cast_sp_group")


class _StubHyperConnection(torch.nn.Module):
    def __init__(self, streams, hidden):
        super().__init__()
        self.streams, self.hidden = streams, hidden
        self.tokens = None

    def forward(self, hidden_states):
        self.tokens = hidden_states.shape[1]
        batch, tokens, _ = hidden_states.shape
        return hidden_states[..., : self.hidden], hidden_states, hidden_states.new_ones((batch, tokens, self.streams))


class _StubAttention(torch.nn.Module):
    def __init__(self, out_proj, proj_name):
        super().__init__()
        self.add_module(proj_name, out_proj)
        self.out_proj = out_proj
        # Row-parallel input: per-rank features feeding the output projection.
        self.core_proj = torch.nn.Linear(out_proj.out_features, out_proj.in_features // out_proj.tp_size, bias=False)
        self.tokens, self.mask_tokens = [], None
        self.returns_tuple = proj_name == "o_proj"

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
        # GDN takes ``cache_params=`` while the QSA wrapper takes ``past_key_values=``.
        self.cache = kwargs["past_key_values"] if self.returns_tuple else kwargs["cache_params"]
        self.tokens.append(hidden_states.shape[1])
        self.mask_tokens = None if attention_mask is None else attention_mask.shape[1]
        output = self.out_proj(self.core_proj(hidden_states))
        return (output, None) if self.returns_tuple else output


class _StubMoe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fused_moe = _StubFusedMoe()
        self.tokens = None

    def route(self, hidden_states, input_ids=None):
        self.tokens = hidden_states.shape[0]
        return None, None


class _StubFusedMoe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_experts = None

    def forward(self, hidden_states, ids, weights, skip_shared_experts=False):
        return torch.zeros_like(hidden_states)


class _StubPle(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = None

    def forward(self, hidden_states, input_ids, past_key_values, conv_mask=None):
        self.seen = (hidden_states.shape[1], input_ids.shape[1], conv_mask.shape[1])
        self.cache = past_key_values
        return torch.zeros_like(hidden_states)


def _sp_stub_layer(layer_type, tp_group, streams=2, hidden=8):
    layer = torch.nn.Module()
    layer.layer_type = layer_type
    out_proj = RowParallelLinear(
        torch.nn.Linear(hidden * tp_group.world_size, hidden, bias=False), tp_group=tp_group, global_tp_group=tp_group
    )
    proj_name = "out_proj" if layer_type == "linear_attention" else "o_proj"
    layer.add_module(
        "linear_attn" if layer_type == "linear_attention" else "self_attn",
        _StubAttention(out_proj, proj_name),
    )
    layer.add_module("attn_hyper_connection", _StubHyperConnection(streams, hidden))
    layer.add_module("mlp_hyper_connection", _StubHyperConnection(streams, hidden))
    moe = object.__new__(ParallelMoELayer)
    torch.nn.Module.__init__(moe)
    moe.has_ep = True
    moe.transform_dp_group = True
    moe.sequence_parallel_input = False
    moe.num_external_shared_experts = 0
    moe._inner = _StubMoe()
    layer.add_module("mlp", moe)
    layer.ple = None
    layer.tensor_cast_sp_group = tp_group
    layer.tensor_cast_sp_configured = False
    return layer, moe


@pytest.mark.parametrize("full_tokens", [8, 5])
def test_sequence_parallel_boundary_scatter_and_gather(full_tokens):
    tp_group = ParallelGroup(0, [[0, 1]], 2)
    seen = {}

    class _Stack(torch.nn.Module):
        def forward(self, hidden_states, position_embeddings=None, **kwargs):
            seen["tokens"] = hidden_states.shape[1]
            return (hidden_states, None)

    position_embeddings = (torch.zeros(1, full_tokens, 4), torch.zeros(1, full_tokens, 4))
    # 5 tokens over TP=2 exercises the padding branch (3 tokens per rank).
    local_tokens = (full_tokens + 1) // 2
    entry = qwen4_exp_adapter.Qwen4ExpSequenceParallelBoundary(
        _Stack(), tp_group, scatter_input=True, gather_output=False
    )
    out = entry(torch.randn(1, full_tokens, 16), position_embeddings=position_embeddings)

    assert seen["tokens"] == local_tokens
    assert out[0].shape == (1, local_tokens, 16)

    exit_boundary = qwen4_exp_adapter.Qwen4ExpSequenceParallelBoundary(
        _Stack(), tp_group, scatter_input=False, gather_output=True
    )
    out = exit_boundary(torch.randn(1, local_tokens, 16), position_embeddings=position_embeddings)

    assert seen["tokens"] == local_tokens
    assert isinstance(out, tuple) and out[1] is None
    assert out[0].shape == (1, full_tokens, 16)


@pytest.mark.parametrize("full_tokens", [8, 5])
@pytest.mark.parametrize("layer_type", ["linear_attention", "full_attention"])
def test_sequence_parallel_decoder_layer_forward(full_tokens, layer_type):
    tp_group = ParallelGroup(0, [[0, 1]], 2)
    layer, moe = _sp_stub_layer(layer_type, tp_group)
    layer.ple = _StubPle()
    attn = layer.linear_attn if layer_type == "linear_attention" else layer.self_attn
    # The layer receives the local shard scattered by the boundary wrapper.
    local_tokens = (full_tokens + 1) // 2
    hidden = torch.randn(1, local_tokens, 16)
    position_embeddings = (torch.zeros(1, full_tokens, 4), torch.zeros(1, full_tokens, 4))
    conv_mask = torch.ones(1, full_tokens, dtype=torch.bool)
    ple_input_ids = torch.zeros(1, full_tokens, dtype=torch.long)
    # The HF text model passes the cache as ``past_key_values=``; the SP
    # forward must hand it to PLE/GDN/QSA under the names they expect.
    cache = object()

    out = qwen4_exp_adapter._qwen4_exp_decoder_layer_forward(
        layer,
        hidden,
        position_embeddings,
        conv_mask=conv_mask,
        ple_input_ids=ple_input_ids,
        attention_mask=torch.ones(1, full_tokens, dtype=torch.bool),
        past_key_values=cache,
        attention_meta=object(),
    )

    local_tokens = (full_tokens + 1) // 2
    assert layer.tensor_cast_sp_configured is True
    assert attn.out_proj.reduce_output is False
    assert moe.sequence_parallel_input is True
    # PLE, both gated residuals and the MoE run on the local token shard ...
    assert layer.ple.seen == (local_tokens, local_tokens, local_tokens)
    assert layer.ple.cache is cache
    assert attn.cache is cache
    assert layer.attn_hyper_connection.tokens == local_tokens
    assert layer.mlp_hyper_connection.tokens == local_tokens
    assert moe._inner.tokens == local_tokens
    # ... while attention and its padding mask see the full length.
    assert attn.tokens == [full_tokens]
    assert attn.mask_tokens == full_tokens
    assert out.shape == (1, local_tokens, 16)


def test_sequence_parallel_falls_back_to_stock_forward(monkeypatch):
    tp_group = ParallelGroup(0, [[0, 1]], 2)
    layer, _moe = _sp_stub_layer("linear_attention", tp_group)
    layer.mlp = torch.nn.Identity()
    monkeypatch.setattr(
        qwen4_exp_adapter, "_QWEN4_EXP_DECODER_LAYER_ORIGINAL_FORWARD", lambda self, *args, **kwargs: "stock"
    )

    assert qwen4_exp_adapter._qwen4_exp_decoder_layer_forward(layer, torch.randn(1, 8, 16), None) == "stock"
    assert layer.tensor_cast_sp_group is None
    assert layer.linear_attn.out_proj.reduce_output is True
