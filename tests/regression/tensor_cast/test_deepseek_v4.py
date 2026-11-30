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

"""Regression test for DeepSeek-V4 model support."""

import copy
import unittest
from unittest.mock import patch, MagicMock

import pytest
import torch
import torch.nn as nn
from transformers.initialization import no_init_weights

import tensor_cast.performance_model.builtin_model  # noqa: F401 — register V4 perf handlers

from tensor_cast.core.quantization.config import create_attention_quant_config
from tensor_cast.core.quantization.datatypes import QuantizeAttentionAction
from tensor_cast.device import DeviceProfile, TEST_DEVICE
from tensor_cast.performance_model import _rmsnorm_ops
from tensor_cast.performance_model.builtin_model.deepseek_v4 import (
    _safe_max_int,
)
from tensor_cast.performance_model.op_estimator_registry import get_op_estimator
from tensor_cast.transformers.builtin_model.deepseek_v4 import (
    DeepseekV4Compressor,
    DeepseekV4Config,
    DeepseekV4DecoderLayer,
    DeepseekV4Indexer,
    DeepseekV4MLP,
    DeepseekV4Model,
    DeepseekV4RotaryEmbedding,
    DeepseekV4SparseAttention as BuiltinDeepseekV4SparseAttention,
)
from tensor_cast.transformers.utils import init_on_device_without_buffers
from tensor_cast.layers.deepseek_v4 import (
    DeepseekV4SparseAttention,
    DeepseekV4SparseAttentionIndexer,
    _is_decode_attention_batch,
    route_deepseek_v4_gate,
    has_deepseek_v4_hash_routing,
    get_window_topk_idxs,
    get_compress_topk_idxs,
)
from tensor_cast.layers.quant_linear import TensorCastQuantLinear
from tensor_cast.layers.rotary_embedding import CachingRotaryEmb
from tensor_cast.layers.attention import AttentionMetadataTensorCast
from tensor_cast.layers.mla import (
    DeepseekSparseAttention,
    MultiheadLatentAttentionBase,
    _resolve_sparse_topk_limit,
)
from tensor_cast.model_config import LinearQuantConfig, MlaConfig
from tensor_cast.performance_model.bound_analyzer import StatsKey
from tensor_cast.performance_model.op_invoke_info import is_hif8_op_from_info, OpInvokeInfo
from tensor_cast.quantize_utils import LinearQuantType, QuantGranularity, QuantScheme
from tensor_cast.utils import SimFormat
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.utils import is_hif8_op
from tensor_cast.performance_model.profiling_database.interpolating_data_source import InterpolatingDataSource
from tensor_cast.performance_model.calibration.signature import build_calibration_signature
from tensor_cast.performance_model.profiling_database.profiling_data_source import ProfilingDataSource


def _v4_perf_props(op):
    """Resolve the performance-properties functor registered for a V4 op."""
    return OpInvokeInfo._op_properties_functors[op]


def _stub_mla_tensor_cast_init(self, mla_config, mla_module, tp_group, decode_only=False, parallel_group_manager=None):
    """Minimal MLA init for wrapper unit tests (avoids TP/kv-b setup)."""
    MultiheadLatentAttentionBase.__init__(self, mla_config, mla_module, decode_only)


def _tiny_v4_config(**overrides) -> DeepseekV4Config:
    """Small V4 config for fast builtin shell / model construction tests."""
    defaults = {
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_hidden_layers": 2,
        "vocab_size": 512,
        "compress_ratios": [0, 4],
        "topk_limit": 4,
        "index_n_heads": 4,
        "index_head_dim": 32,
        "hc_mult": 2,
        "hc_sinkhorn_iters": 2,
        "qk_rope_head_dim": 16,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "qk_nope_head_dim": 48,
        "v_head_dim": 16,
        "o_groups": 2,
        "o_lora_rank": 64,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "head_dim": 32,
    }
    defaults.update(overrides)
    return DeepseekV4Config(**defaults)


@pytest.mark.parametrize("hc_mult", [1, 2, 4])
@pytest.mark.parametrize("batch_shape", [(7,), (2, 3), (0,)])
def test_fused_hc_pre_shape_dtype_contract(hc_mult, batch_shape):
    hidden = 64
    mix_width = (2 + hc_mult) * hc_mult
    x = torch.empty(*batch_shape, hc_mult, hidden, device="meta", dtype=torch.bfloat16)
    hc_fn = torch.empty(mix_width, hc_mult * hidden, device="meta", dtype=torch.float32)
    hc_scale = torch.empty(3, device="meta", dtype=torch.float32)
    hc_base = torch.empty(mix_width, device="meta", dtype=torch.float32)

    reduced, post, comb, next_pre = torch.ops.tensor_cast.hc_pre_v3(
        x, hc_fn, hc_scale, hc_base, None, hc_mult, 20, 1e-5, 1e-6, "current"
    )
    assert next_pre is None

    assert reduced.shape == (*batch_shape, hidden)
    assert post.shape == (*batch_shape, hc_mult)
    assert comb.shape == (*batch_shape, hc_mult, hc_mult)
    assert reduced.dtype == x.dtype
    assert post.dtype == comb.dtype == torch.float32
    assert reduced.device == post.device == comb.device == x.device


@pytest.mark.parametrize("use_kwargs", [False, True])
def test_fused_hc_pre_accounts_for_projection_and_only_external_memory(use_kwargs):
    op = torch.ops.tensor_cast.hc_pre_v3.default
    inputs = (
        torch.empty(6, 4, 64, device="meta", dtype=torch.bfloat16),
        torch.empty(24, 256, device="meta", dtype=torch.float32),
        torch.empty(3, device="meta", dtype=torch.float32),
        torch.empty(24, device="meta", dtype=torch.float32),
    )
    args = inputs if use_kwargs else (*inputs, None, 4, 2, 1e-6, 1e-6, "current")
    kwargs = (
        {
            "pre_mix": None,
            "hc_mult": 4,
            "sinkhorn_iters": 2,
            "norm_eps": 1e-6,
            "hc_eps": 1e-6,
            "pre_mix_mode": "current",
        }
        if use_kwargs
        else {}
    )
    outputs = op(*args, **kwargs)
    properties = OpInvokeInfo(op, args, kwargs, outputs).get_perf_properties()

    assert properties.compute_ops[torch.float32].mma_ops == 73728
    assert properties.compute_ops[torch.float32].gp_ops == 13848
    assert properties.compute_ops[torch.bfloat16].gp_ops == 384
    assert properties.memory_read_bytes == 27756
    assert properties.memory_write_bytes == 1248
    assert properties.memory_readwrite_bytes == 0
    assert properties.extra_static_cost_count == 0

    # One iteration performs less work but keeps the same external tensors.
    shorter = (*inputs, None, 4, 1, 1e-6, 1e-6, "current")
    shorter_outputs = op(*shorter)
    assert (
        OpInvokeInfo(op, shorter, {}, shorter_outputs).get_perf_properties().compute_ops[torch.float32].gp_ops
        < properties.compute_ops[torch.float32].gp_ops
    )


@pytest.mark.parametrize("batch_shape", [(1, 7), (2, 3)])
def test_emit_hc_pre_trace_has_one_fused_node(batch_shape):
    from torch.fx.experimental.proxy_tensor import make_fx

    config = _tiny_v4_config(num_hidden_layers=1, compress_ratios=[0], hc_mult=4, hc_sinkhorn_iters=20)
    with torch.device("meta"):
        layer = DeepseekV4DecoderLayer(config, layer_idx=0)
    x = torch.empty(*batch_shape, config.hc_mult, config.hidden_size, device="meta", dtype=torch.bfloat16)
    args = (x, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base)

    graph = make_fx(lambda x, fn, scale, base: layer._emit_hc_pre(x, fn, scale, base))(*args)
    operators = [node.target for node in graph.graph.nodes if node.op == "call_function"]
    assert operators.count(torch.ops.tensor_cast.hc_pre_v3.default) == 1
    for excluded in (
        torch.ops.tensor_cast.hc_pre_inv_rms.default,
        torch.ops.tensor_cast.hc_pre_sinkhorn.default,
        torch.ops.aten.mm.default,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten._to_copy.default,
    ):
        assert excluded not in operators
    fused_node = next(node for node in graph.graph.nodes if node.target == torch.ops.tensor_cast.hc_pre_v3.default)
    assert fused_node.args[0].meta["val"].shape == x.shape
    assert fused_node.args[4] is None
    assert fused_node.args[5:7] == (4, 20)
    assert fused_node.args[9] == "current"
    reduced, post, comb = graph(*args)
    assert reduced.shape == (*batch_shape, config.hidden_size)
    assert post.shape == (*batch_shape, 4)
    assert comb.shape == (*batch_shape, 4, 4)


class TestDeepseekV4Config(unittest.TestCase):
    """Test DeepseekV4Config initialization and validation."""

    def test_config_with_all_v4_fields(self):
        """Test config with all V4-specific fields."""
        config = DeepseekV4Config(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=32,
            num_hidden_layers=3,
            vocab_size=128256,
            compress_ratios=[0, 4, 128],
            topk_limit=16,
            num_hash_layers=2,
            hc_mult=4,
            hc_sinkhorn_iters=20,
            hc_eps=1e-6,
            o_groups=8,
            o_lora_rank=1024,
            score_func="sqrtsoftplus",
            route_scale=1.0,
            swiglu_limit=10.0,
        )
        assert config.model_type == "deepseek_v4"
        assert config.compress_ratios == [0, 4, 128]
        assert config.topk_limit == 16
        assert config.num_hash_layers == 2
        assert config.hc_mult == 4
        assert config.o_groups == 8
        assert config.swiglu_limit == 10.0

    def test_compress_ratios_length_validation(self):
        """Test compress_ratios must have at least num_hidden_layers entries."""
        with self.assertRaises(ValueError, msg="compress_ratios must provide at least"):
            DeepseekV4Config(
                hidden_size=4096,
                num_attention_heads=32,
                num_key_value_heads=32,
                num_hidden_layers=5,
                vocab_size=128256,
                compress_ratios=[0, 4],  # Only 2 entries, need 5
            )

    def test_layer_types_validation(self):
        """Test layer_types must match compress_ratios."""
        config = DeepseekV4Config(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=32,
            num_hidden_layers=2,
            vocab_size=128256,
            compress_ratios=[0, 4],
            layer_types=["sliding_attention", "compressed_sparse_attention"],
        )
        assert config.layer_types == ["sliding_attention", "compressed_sparse_attention"]

    def test_hf_513_config_aliases_are_normalized(self):
        """Test Transformers 5.13 DeepSeek-V4 field names map to local V4 fields."""
        config = DeepseekV4Config(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=32,
            num_hidden_layers=4,
            vocab_size=128256,
            layer_types=[
                "sliding_attention",
                "compressed_sparse_attention",
                "heavily_compressed_attention",
                "compressed_sparse_attention",
            ],
            compress_rates={
                "compressed_sparse_attention": 4,
                "heavily_compressed_attention": 128,
            },
            mlp_layer_types=["hash_moe", "hash_moe", "moe", "moe"],
        )

        assert config.compress_ratios == [0, 4, 128, 4]
        assert config.num_hash_layers == 2

    def test_auto_model_uses_builtin_deepseek_v4_model(self):
        """Test local DeepSeek-V4 configs are bound to the local modeling class."""
        from transformers import AutoModel

        assert AutoModel._model_mapping[DeepseekV4Config] is DeepseekV4Model

    def test_index_topk_alias_to_topk_limit(self):
        """Test index_topk is aliased to topk_limit."""
        config = DeepseekV4Config(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=32,
            num_hidden_layers=2,
            vocab_size=128256,
            compress_ratios=[0, 4],
            index_topk=32,
        )
        assert config.topk_limit == 32


class TestDeepseekV4RotaryEmbedding(unittest.TestCase):
    def test_cache_uses_only_rope_dimensions(self):
        max_position_embeddings = 1_048_576
        config = _tiny_v4_config(
            head_dim=512,
            qk_rope_head_dim=64,
            max_position_embeddings=max_position_embeddings,
            rope_scaling={
                "type": "yarn",
                "factor": 16,
                "original_max_position_embeddings": 65_536,
                "beta_fast": 32,
                "beta_slow": 1,
            },
        )

        rotary = DeepseekV4RotaryEmbedding(config)
        cached = CachingRotaryEmb(rotary, torch.bfloat16, max_position_embeddings)

        assert config.head_dim == 512
        assert rotary.inv_freq.shape == (32,)
        assert cached.cos_cache.shape == (max_position_embeddings, 64)
        assert cached.sin_cache.shape == (max_position_embeddings, 64)
        cache_bytes = sum(buffer.numel() * buffer.element_size() for buffer in (cached.cos_cache, cached.sin_cache))
        assert cache_bytes == 256 * 1024**2
        full_head_cache_bytes = 2 * max_position_embeddings * config.head_dim * torch.bfloat16.itemsize
        assert full_head_cache_bytes - cache_bytes == 1_792 * 1024**2

    def test_rope_cache_lookup_reads_only_selected_rows(self):
        cache = torch.empty(1_048_576, 64, dtype=torch.bfloat16, device="meta")
        indices = torch.empty(65_536, dtype=torch.long, device="meta")
        output = torch.empty(65_536, 64, dtype=torch.bfloat16, device="meta")

        properties = OpInvokeInfo(
            torch.ops.aten.index_select.default,
            (cache, 0, indices),
            {},
            output,
        ).get_perf_properties()

        expected_selected_bytes = 65_536 * 64 * torch.bfloat16.itemsize
        assert properties.memory_read_bytes == expected_selected_bytes + indices.numel() * indices.element_size()
        assert properties.memory_write_bytes == expected_selected_bytes


class TestDeepseekV4HCOperators(unittest.TestCase):
    """Test Head Compression semantic operators."""

    def test_hc_pre_inv_rms_op(self):
        """Test hc_pre_inv_rms operator returns correct shape."""
        x = torch.randn(2, 8, 4, 4096)  # [B, S, Hc, D]
        result = torch.ops.tensor_cast.hc_pre_inv_rms(x, hc_mult=4)
        # Result shape: [B, S, 1]
        assert result.shape == (2, 8, 1)

    def test_hc_pre_sinkhorn_op(self):
        """Test hc_pre_sinkhorn operator returns correct shapes."""
        x = torch.randn(2, 8, 32)  # [B, S, mix_hc] where mix_hc = (2+4)*4 = 24
        hidden_states = torch.randn(2, 8, 4, 4096)  # [B, S, Hc, D]
        hc_scale = torch.randn(3, 4)  # [3, Hc]
        hc_base = torch.randn(3, 4)  # [3, Hc]

        reduced, post, comb = torch.ops.tensor_cast.hc_pre_sinkhorn(
            x, hidden_states, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, hc_eps=1e-6
        )
        # reduced: [B, S, D]
        assert reduced.shape == (2, 8, 4096)
        # post: [B, S, Hc]
        assert post.shape == (2, 8, 4)
        # comb: [B, S, Hc, Hc]
        assert comb.shape == (2, 8, 4, 4)

    def test_hc_post_op(self):
        """Test hc_post operator combines residual correctly."""
        x = torch.randn(2, 8, 4096)  # [B, S, D]
        residual = torch.randn(2, 8, 4, 4096)
        post = torch.randn(2, 8, 4)
        comb = torch.randn(2, 8, 4, 4)

        result = torch.ops.tensor_cast.hc_post(x, residual, post, comb, hc_mult=4)
        # Result shape: [B, S, Hc, D]
        assert result.shape == residual.shape

    def test_hc_post_preserves_residual_shape_for_compiled_token_flattening(self):
        """Compiled sublayers may return [T,D], but HC restores [B,S,Hc,D]."""
        x = torch.empty(6, 16, device="meta")
        residual = torch.empty(2, 3, 4, 16, device="meta")
        post = torch.empty(2, 3, 4, device="meta")
        comb = torch.empty(2, 3, 4, 4, device="meta")

        result = torch.ops.tensor_cast.hc_post(x, residual, post, comb, hc_mult=4)

        assert result.shape == residual.shape

    def test_hc_post_drops_extra_compiled_token_axis(self):
        """A transient extra token axis must not propagate to the next layer."""
        x = torch.empty(1, 4, 4, 16, device="meta")
        residual = torch.empty(1, 4, 5, 16, device="meta")
        post = torch.empty(1, 4, 5, device="meta")
        comb = torch.empty(1, 4, 5, 5, device="meta")

        result = torch.ops.tensor_cast.hc_post(x, residual, post, comb, hc_mult=5)

        assert result.shape == residual.shape

    def test_hc_head_op(self):
        """Test hc_head operator reduces HC dimension."""
        x = torch.randn(2, 8, 4, 4096)  # [B, S, Hc, D]
        hc_head_fn = torch.randn(4, 4 * 4096, dtype=torch.float32)
        hc_head_scale = torch.randn(1, dtype=torch.float32)
        hc_head_base = torch.randn(4, dtype=torch.float32)

        result = torch.ops.tensor_cast.hc_head(x, hc_head_fn, hc_head_scale, hc_head_base, hc_mult=4, hc_eps=1e-6)
        # Result shape: [B, S, D]
        assert result.shape == (2, 8, 4096)


class TestDeepseekV4AttentionOperators(unittest.TestCase):
    """Test V4 attention semantic operators."""

    def test_scatter_nd_update_mla_op(self):
        """Test scatter_nd_update_mla operator."""
        kv = torch.randn(2, 8, 512)  # [B, seq, head_dim]
        kv_cache = torch.randn(2, 128, 512)
        slot_mapping = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)

        result = torch.ops.tensor_cast.scatter_nd_update_mla(kv, kv_cache, slot_mapping, seq_lens=None)
        assert result.shape == kv_cache.shape

    def test_compressor_op(self):
        """Test compressor operator."""
        hidden_states = torch.randn(2, 32, 4096)  # [B, S, D]
        kv_cache = torch.randn(2, 128, 512)
        seq_lens = torch.tensor([32, 32], dtype=torch.long)

        compressed_kv, kv_cache_handle = torch.ops.tensor_cast.compressor(
            hidden_states, kv_cache, compress_ratio=4, head_dim=512, rope_head_dim=64, rotate=False, seq_lens=seq_lens
        )
        # compressed_kv: [B, seq/compress_ratio, head_dim]
        assert compressed_kv.shape[0] == 2
        assert compressed_kv.shape[2] == 512
        assert kv_cache_handle.shape == kv_cache.shape

    def test_compressor_rotate_true(self):
        """Test compressor with rotate=True for indexer path."""
        hidden_states = torch.randn(2, 32, 4096)
        kv_cache = torch.randn(2, 128, 128)  # indexer cache uses index_head_dim
        seq_lens = torch.tensor([32, 32], dtype=torch.long)

        compressed_kv, kv_cache_handle = torch.ops.tensor_cast.compressor(
            hidden_states, kv_cache, compress_ratio=4, head_dim=128, rope_head_dim=64, rotate=True, seq_lens=seq_lens
        )
        assert compressed_kv.shape[2] == 128  # index_head_dim

    def test_quant_lightning_indexer_op(self):
        """Test quant_lightning_indexer operator."""
        q_states = torch.randn(2, 8, 8, 128)  # [B, S, H, D]
        weights = torch.randn(2, 8, 8)  # [B, S, H]
        indexer_cache = torch.randn(2, 16, 128)  # [B, cache_len, head_dim]
        seq_lens = torch.tensor([32, 32], dtype=torch.long)

        topk_indices = torch.ops.tensor_cast.quant_lightning_indexer(
            q_states, weights, indexer_cache, topk_limit=8, tp_world_size=1, seq_lens=seq_lens
        )
        # topk_indices: [B, S, topk]
        assert topk_indices.shape[0] == 2
        assert topk_indices.shape[1] == 8
        assert topk_indices.dtype == torch.long

    def test_sparse_attn_sharedkv_op(self):
        """Test sparse_attn_sharedkv operator."""
        q = torch.randn(2, 8, 8, 512)  # [B, S, H, D]
        kv = torch.randn(2, 16, 8, 512)  # [B, total_kv_len, H, D]
        attn_sink = torch.randn(8, dtype=torch.float32)
        topk_indices = torch.randint(0, 16, (2, 8, 4))  # [B, S, topk]

        result = torch.ops.tensor_cast.sparse_attn_sharedkv(
            q,
            kv,
            attn_sink,
            topk_indices,
            softmax_scale=0.01,
            head_dim=512,
            kv_dependency=kv,
        )
        # Result shape: [B, S, H, D]
        assert result.shape == (2, 8, 8, 512)

    def test_sparse_attn_sharedkv_mixed_cache_output_dtype(self):
        q = torch.empty(2, 8, 8, 512, dtype=torch.bfloat16)
        kv = torch.empty(2, 16, 576, dtype=torch.uint8)
        result = torch.ops.tensor_cast.sparse_attn_sharedkv(
            q,
            kv,
            torch.empty(8),
            torch.zeros(2, 8, 4, dtype=torch.int32),
            0.01,
            512,
            kv_dependency=kv,
            kv_quant_dtype=torch.float8_e4m3fn,
            rope_head_dim=64,
        )
        assert result.shape == q.shape
        assert result.dtype == torch.bfloat16


class TestDeepseekV4MoEOperators(unittest.TestCase):
    """Test V4 MoE routing operators."""

    def test_moe_gating_top_k_op(self):
        """Test moe_gating_top_k operator for non-hash routing."""
        scores = torch.randn(4, 128)  # [batch*seq, num_experts]
        bias = torch.randn(128) if False else None  # Optional bias

        topk_weights, topk_indices = torch.ops.tensor_cast.moe_gating_top_k(
            scores, top_k=8, normalize_weights=True, route_scale=1.0, bias=bias
        )
        assert topk_weights.shape == (4, 8)
        assert topk_indices.shape == (4, 8)
        assert topk_indices.dtype == torch.int64

    def test_moe_gating_top_k_with_bias(self):
        """Test moe_gating_top_k with bias."""
        scores = torch.randn(4, 128)
        bias = torch.randn(128)

        topk_weights, topk_indices = torch.ops.tensor_cast.moe_gating_top_k(
            scores, top_k=8, normalize_weights=True, route_scale=1.0, bias=bias
        )
        assert topk_weights.shape == (4, 8)
        assert topk_indices.shape == (4, 8)

    def test_moe_gating_top_k_hash_op(self):
        """Test moe_gating_top_k_hash operator for hash routing."""
        scores = torch.randn(4, 128)
        input_ids = torch.tensor([100, 200, 300, 400], dtype=torch.long)
        tid2eid = torch.randint(0, 128, (1000, 8), dtype=torch.int32)  # [vocab_size, top_k]

        topk_weights, topk_indices = torch.ops.tensor_cast.moe_gating_top_k_hash(
            scores, top_k=8, normalize_weights=True, route_scale=1.0, input_ids=input_ids, tid2eid=tid2eid
        )
        assert topk_weights.shape == (4, 8)
        assert topk_indices.shape == (4, 8)

    def test_moe_gating_top_k_hash_requires_input_ids(self):
        """Test moe_gating_top_k_hash raises without input_ids."""
        scores = torch.randn(4, 128)
        tid2eid = torch.randint(0, 128, (1000, 8), dtype=torch.int32)

        with self.assertRaisesRegex(ValueError, "requires input_ids"):
            torch.ops.tensor_cast.moe_gating_top_k_hash(
                scores, top_k=8, normalize_weights=True, route_scale=1.0, input_ids=None, tid2eid=tid2eid
            )

    def test_clamped_swiglu_op(self):
        """Test the shared clamped_swiglu operator used by DeepSeek V4."""
        gate = torch.randn(4, 1024)
        up = torch.randn(4, 1024)

        result = torch.ops.tensor_cast.clamped_swiglu(gate, up, limit=10.0)
        expected = torch.nn.functional.silu(gate.clamp(max=10.0)) * up.clamp(min=-10.0, max=10.0)
        assert result.shape == up.shape
        assert result.dtype == up.dtype
        torch.testing.assert_close(result, expected)


class TestDeepseekV4SparseAttentionIndexer(unittest.TestCase):
    """Test DeepseekV4SparseAttentionIndexer wrapper."""

    def setUp(self):
        self.batch_size = 2
        self.seq_len = 16

        # Create mock inner indexer module
        inner = nn.Module()
        inner.num_heads = 8
        inner.head_dim = 128
        inner.qk_rope_head_dim = 64
        inner.config = type("Config", (), {"topk_limit": 8})()
        inner.hidden_size = 4096
        inner.q_lora_rank = 512

        inner.wq_b = nn.Linear(inner.q_lora_rank, inner.num_heads * inner.head_dim, bias=False)
        inner.weights_proj = nn.Linear(inner.hidden_size, inner.num_heads, bias=False)

        self.inner = inner

    def test_indexer_initialization(self):
        """Test indexer wrapper initialization."""
        indexer = DeepseekV4SparseAttentionIndexer(self.inner, topk_limit=8, compress_ratio=4)
        assert indexer.topk_limit == 8
        assert indexer.compress_ratio == 4

    def test_indexer_head_dim_property(self):
        """Test indexer exposes head_dim correctly."""
        indexer = DeepseekV4SparseAttentionIndexer(self.inner)
        assert indexer.head_dim == 128

    @patch("torch.ops.tensor_cast.quant_lightning_indexer")
    @patch("torch.ops.tensor_cast.compressor")
    @patch("torch.ops.tensor_cast.apply_rope_inplace")
    def test_indexer_forward(self, mock_rope, mock_compressor, mock_indexer):
        """Test indexer forward pass."""
        mock_compressor.return_value = (torch.randn(2, 4, 128), torch.randn(2, 64, 128))
        mock_indexer.return_value = torch.randint(0, 8, (self.batch_size, self.seq_len, 4))

        indexer = DeepseekV4SparseAttentionIndexer(self.inner, topk_limit=8, compress_ratio=4)

        hidden_states = torch.randn(self.batch_size, self.seq_len, 4096)
        qa_normed = torch.randn(self.batch_size, self.seq_len, 512)
        position_embeddings = (torch.randn(self.seq_len, 64), torch.randn(self.seq_len, 64))
        indexer_cache = torch.randn(self.batch_size, 64, 128)

        result = indexer(hidden_states, qa_normed, position_embeddings, indexer_cache)

        assert result.shape[0] == self.batch_size
        assert result.shape[1] == self.seq_len
        mock_indexer.assert_called_once()


class TestDeepseekV4SparseAttention(unittest.TestCase):
    """Test DeepseekV4SparseAttention wrapper."""

    def setUp(self):
        self.batch_size = 2
        self.seq_len = 16

    def _create_mock_config(self, ratio=0):
        """Create mock V4 config for attention wrapper."""
        config = MagicMock()
        config.hidden_size = 4096
        config.num_attention_heads = 32
        config.num_key_value_heads = 32
        config.head_dim = 512
        config.qk_rope_head_dim = 64
        config.q_lora_rank = 512
        config.qk_nope_head_dim = 448
        config.qk_head_dim = 512
        config.kv_lora_rank = 512
        config.v_head_dim = 128
        config.attention_dropout = 0.0
        config.attention_bias = False
        config.sliding_window = 128
        config.max_position_embeddings = 8192
        config.compress_ratios = [ratio]
        config.hc_mult = 4
        config.o_groups = 8
        config.o_lora_rank = 1024
        config.rms_norm_eps = 1e-6
        config.index_n_heads = 8
        config.index_head_dim = 128
        config.index_topk = 8
        config.topk_limit = 8
        return config

    def _create_mock_inner_module(self, ratio=0, use_indexer=False):
        """Create mock V4 attention inner module."""
        inner = MagicMock()
        inner.hidden_size = 4096
        inner.num_heads = 32
        inner.head_dim = 512
        inner.qk_rope_head_dim = 64
        inner.q_lora_rank = 512
        inner.qk_nope_head_dim = 448
        inner.kv_lora_rank = 512
        inner.v_head_dim = 128
        inner.attention_dropout = 0.0
        inner.config = self._create_mock_config(ratio)
        inner.compress_ratio = ratio
        inner.use_indexer = use_indexer
        inner.use_compressor = ratio > 0
        inner.window_size = 128
        inner.n_groups = 8
        inner.o_lora_rank = 1024
        inner.head_dim = 512
        inner.softmax_scale = 1.0 / (512**0.5)
        inner.scaling = 1.0 / (512**0.5)

        inner.q_a_proj = nn.Linear(4096, 512, bias=False)
        inner.q_a_layernorm = nn.LayerNorm(512)
        inner.q_b_proj = nn.Linear(512, 32 * 512, bias=False)
        inner.kv_a_proj_with_mqa = nn.Linear(4096, 512, bias=False)
        inner.kv_a_layernorm = nn.LayerNorm(512)
        inner.wo_a = nn.Linear(32 * 512 // 8, 8 * 1024, bias=False)  # per-group
        inner.o_proj = nn.Linear(8 * 1024, 4096, bias=False)
        inner.attention_sink = nn.Parameter(torch.zeros(32))

        if use_indexer:
            mock_indexer = MagicMock()
            mock_indexer.num_heads = 8
            mock_indexer.head_dim = 128
            mock_indexer.qk_rope_head_dim = 64
            mock_indexer.config = MagicMock(topk_limit=8)
            mock_indexer.hidden_size = 4096
            mock_indexer.q_lora_rank = 512
            mock_indexer.wq_b = nn.Linear(512, 8 * 128, bias=False)
            mock_indexer.weights_proj = nn.Linear(4096, 8, bias=False)
            inner.indexer = mock_indexer
        else:
            inner.indexer = None

        return inner

    def _mock_tp_group(self, world_size=1):
        tp_group = MagicMock()
        tp_group.world_size = world_size
        return tp_group

    def _create_tiny_forward_inner_module(self):
        """Create a small V4 attention module that can execute forward in CPU UT."""
        inner = MagicMock()
        inner.hidden_size = 8
        inner.num_heads = 2
        inner.head_dim = 4
        inner.qk_rope_head_dim = 2
        inner.q_lora_rank = 4
        inner.qk_nope_head_dim = 2
        inner.kv_lora_rank = 4
        inner.v_head_dim = 2
        inner.config = self._create_mock_config(ratio=0)
        inner.compress_ratio = 0
        inner.use_indexer = False
        inner.use_compressor = False
        inner.window_size = 4
        inner.n_groups = 1
        inner.o_lora_rank = 6
        inner.softmax_scale = 0.5
        inner.scaling = 0.5

        inner.q_a_proj = nn.Linear(8, 4, bias=False)
        inner.q_a_layernorm = nn.LayerNorm(4)
        inner.q_b_proj = nn.Linear(4, 2 * 4, bias=False)
        inner.kv_a_proj_with_mqa = nn.Linear(8, 4, bias=False)
        inner.kv_a_layernorm = nn.LayerNorm(4)
        inner.wo_a = nn.Linear(2 * 4, 6, bias=False)
        inner.o_proj = nn.Linear(6, 8, bias=False)
        inner.attention_sink = nn.Parameter(torch.zeros(2))
        inner.indexer = None
        return inner

    def test_v4_attention_wrapper_initialization(self):
        """Test V4 attention wrapper initialization."""
        inner = self._create_mock_inner_module(ratio=0)
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")

        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, self._mock_tp_group())

        assert wrapper.compress_ratio == 0
        assert wrapper.use_indexer is False
        assert wrapper.use_compressor is False
        assert wrapper.qk_rope_head_dim == 64

    def test_v4_attention_wrapper_with_compressor(self):
        """Test V4 attention wrapper with compressor (ratio=4)."""
        inner = self._create_mock_inner_module(ratio=4, use_indexer=True)
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")

        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, self._mock_tp_group())

        assert wrapper.compress_ratio == 4
        assert wrapper.use_indexer is True
        assert wrapper.use_compressor is True

    def test_short_query_length_is_decode_for_mtp_shape(self):
        """MTP decode uses one sampled token plus speculative tokens."""
        attn_meta = AttentionMetadataTensorCast(
            query_start_loc=torch.tensor([0, 4, 8], dtype=torch.long),
            seq_lens=torch.tensor([4254, 4254], dtype=torch.long),
            query_lens=torch.tensor([4, 4], dtype=torch.long),
        )

        assert _is_decode_attention_batch(4, attn_meta) is True

    def test_query_length_five_is_prefill(self):
        """The V4 decode heuristic is seq_length < 5, not <= 5."""
        attn_meta = AttentionMetadataTensorCast(
            query_start_loc=torch.tensor([0, 5, 10], dtype=torch.long),
            seq_lens=torch.tensor([5, 5], dtype=torch.long),
            query_lens=torch.tensor([5, 5], dtype=torch.long),
        )

        assert _is_decode_attention_batch(5, attn_meta) is False

    def test_flattened_short_query_length_is_decode(self):
        """Flattened input should use per-request query length."""
        attn_meta = AttentionMetadataTensorCast(
            query_start_loc=torch.tensor([0, 4, 8], dtype=torch.long),
            seq_lens=torch.tensor([1000004, 1000004], dtype=torch.long),
            query_lens=torch.tensor([4, 4], dtype=torch.long),
        )

        assert _is_decode_attention_batch(8, attn_meta, batch_size=1) is True

    def test_v4_attention_forward_window_only_prefill_with_cache(self):
        """Exercise the V4 forward cache path without full-size model tensors."""
        inner = self._create_tiny_forward_inner_module()
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")

        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, self._mock_tp_group())
        wrapper.layer_idx = 0

        hidden_states = torch.randn(1, 5, 8)
        cos = torch.ones(1, 5, 2)
        sin = torch.zeros(1, 5, 2)
        attention_meta = AttentionMetadataTensorCast(
            query_start_loc=torch.tensor([0, 5], dtype=torch.long),
            seq_lens=torch.tensor([5], dtype=torch.long),
            query_lens=torch.tensor([5], dtype=torch.long),
            slot_mapping=torch.tensor([0, 1, 2, 3, 4], dtype=torch.long),
        )
        kv_cache = torch.randn(2, 4, 4)
        scatter_calls = []

        def _dynamic_quantize_symmetric(x, *_args, **_kwargs):
            return x, torch.ones(1, dtype=torch.float32, device=x.device)

        def _sparse_attn_sharedkv(q, _kv, *_args, kv_dependency=None, **_kwargs):
            assert kv_dependency is kv_cache
            assert _kwargs["compress_ratio"] == 0
            assert _kwargs["window_size"] == wrapper.window_size
            assert _kwargs["seq_lens"] is attention_meta.seq_lens
            assert _kwargs["query_lens"] is attention_meta.query_lens
            return q

        def _scatter_full_prefill(update, cache, indices, *_args):
            scatter_calls.append((update, cache, indices))
            return kv_cache

        with (
            patch("torch.ops.tensor_cast.rms_norm", side_effect=lambda x, *_args, **_kwargs: x),
            patch("torch.ops.tensor_cast.apply_rope_inplace", side_effect=lambda *_args, **_kwargs: None),
            patch("torch.ops.tensor_cast.dynamic_quantize_symmetric", side_effect=_dynamic_quantize_symmetric),
            patch("torch.ops.tensor_cast.scatter_nd_update_mla", side_effect=_scatter_full_prefill),
            patch("torch.ops.tensor_cast.sparse_attn_sharedkv", side_effect=_sparse_attn_sharedkv),
        ):
            result, cache = wrapper(
                hidden_states,
                (cos, sin),
                attention_mask=None,
                attention_meta=attention_meta,
                kv_cache_by_layers={0: kv_cache},
            )

        assert result.shape == hidden_states.shape
        assert cache is None
        assert len(scatter_calls) == 1
        update, paged_cache, indices = scatter_calls[0]
        assert update.shape == (5, 1, 4)
        assert paged_cache.shape == (2, 4, 1, 4)
        assert indices.shape == (5, 2)
        assert indices.dtype == torch.int32

    def test_v4_prefill_scatter_keeps_all_8070_rows(self):
        inner = self._create_tiny_forward_inner_module()
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")
        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, self._mock_tp_group())

        num_tokens = 8070
        block_size = 32
        kv = torch.empty(1, num_tokens, 4)
        cache = torch.empty((num_tokens + block_size - 1) // block_size, block_size, 4)
        slots = torch.arange(num_tokens)
        captured = []

        def _scatter(update, paged_cache, indices, *_args):
            captured.append((update.shape, paged_cache.shape, indices.shape, indices.dtype))
            return paged_cache

        with patch("torch.ops.tensor_cast.scatter_nd_update_mla", side_effect=_scatter):
            kv_for_attn, cache_handle = wrapper._scatter_full_kv_prefill(kv, cache, slots, num_tokens, None)

        assert kv_for_attn is kv
        assert cache_handle.shape == cache.shape
        assert captured == [
            (
                torch.Size([8070, 1, 4]),
                torch.Size([253, 32, 1, 4]),
                torch.Size([8070, 2]),
                torch.int32,
            )
        ]

    def test_v4_prefill_scatter_validates_cache_metadata(self):
        inner = self._create_tiny_forward_inner_module()
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")
        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, self._mock_tp_group())

        kv = torch.empty(1, 2, 4)
        slots = torch.arange(2)

        kv_for_attn, cache_handle = wrapper._scatter_full_kv_prefill(kv, None, slots, 2, None)
        assert kv_for_attn is kv
        assert cache_handle is kv

        with pytest.raises(ValueError, match="requires slot_mapping"):
            wrapper._scatter_full_kv_prefill(kv, torch.empty(1, 2, 4), None, 2, None)
        with pytest.raises(ValueError, match="Expected paged KV cache"):
            wrapper._scatter_full_kv_prefill(kv, torch.empty(1, 2, 1, 4), slots, 2, None)
        with pytest.raises(ValueError, match="Prefill produced 2 KV rows"):
            wrapper._scatter_full_kv_prefill(kv, torch.empty(1, 2, 4), torch.arange(1), 2, None)

    def test_v4_attention_quant_config_describes_kv_storage(self):
        inner = self._create_tiny_forward_inner_module()
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")
        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, self._mock_tp_group())
        wrapper.layer_idx = 0
        wrapper.quant_config = create_attention_quant_config(QuantizeAttentionAction.FP8)

        hidden_states = torch.randn(1, 5, 8)
        cos = torch.ones(1, 5, 2)
        sin = torch.zeros(1, 5, 2)
        attention_meta = AttentionMetadataTensorCast(
            query_start_loc=torch.tensor([0, 5], dtype=torch.long),
            seq_lens=torch.tensor([5], dtype=torch.long),
            query_lens=torch.tensor([5], dtype=torch.long),
            slot_mapping=torch.arange(5, dtype=torch.long),
        )
        kv_cache = torch.empty(1, 4, 6, dtype=torch.uint8)

        def _dynamic_quantize_symmetric(x, *_args, **_kwargs):
            return x, torch.ones(1, dtype=torch.float32, device=x.device)

        def _quant_core(q, kv, *_args, kv_quant_dtype=None, rope_head_dim=0, kv_dependency=None, **_kwargs):
            assert kv_quant_dtype == torch.float8_e4m3fn
            assert rope_head_dim == 2
            assert kv.dtype == torch.uint8
            assert kv.shape[-1] == 6
            assert kv_dependency.shape == kv_cache.shape
            assert kv_dependency.untyped_storage().data_ptr() == kv_cache.untyped_storage().data_ptr()
            assert kv_dependency.dtype == torch.uint8
            return q

        with (
            patch("torch.ops.tensor_cast.rms_norm", side_effect=lambda x, *_args, **_kwargs: x),
            patch("torch.ops.tensor_cast.apply_rope_inplace", side_effect=lambda *_args, **_kwargs: None),
            patch("torch.ops.tensor_cast.dynamic_quantize_symmetric", side_effect=_dynamic_quantize_symmetric),
            patch("torch.ops.tensor_cast.quantize", side_effect=lambda x, _s, _o, dtype: x.to(dtype)),
            patch("torch.ops.tensor_cast.scatter_nd_update_mla", side_effect=lambda _kv, cache, *_args: cache),
            patch("torch.ops.tensor_cast.sparse_attn_sharedkv", side_effect=_quant_core) as quant_core,
        ):
            result, cache = wrapper(
                hidden_states,
                (cos, sin),
                attention_mask=None,
                attention_meta=attention_meta,
                kv_cache_by_layers={0: kv_cache},
            )

        quant_core.assert_called_once()
        assert result.shape == hidden_states.shape
        assert cache is None

    def test_v4_ratio128_topk_uses_total_seq_len(self):
        """Deterministic compressed topk should include previous context chunks."""
        inner = self._create_tiny_forward_inner_module()
        inner.compress_ratio = 128
        inner.use_compressor = True
        inner.window_size = 4
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")

        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, self._mock_tp_group())
        wrapper.layer_idx = 0

        hidden_states = torch.randn(1, 8, 8)
        cos = torch.ones(1, 8, 2)
        sin = torch.zeros(1, 8, 2)
        attention_meta = AttentionMetadataTensorCast(
            query_start_loc=torch.tensor([0, 8], dtype=torch.long),
            seq_lens=torch.tensor([1024], dtype=torch.long),
            query_lens=torch.tensor([8], dtype=torch.long),
            slot_mapping=torch.arange(8, dtype=torch.long),
            max_total_seq_len=1024,
        )
        kv_cache = torch.randn(8, 128, 4)
        expected_topk_width = 4 + 1024 // 128

        def _dynamic_quantize_symmetric(x, *_args, **_kwargs):
            return x, torch.ones(1, dtype=torch.float32, device=x.device)

        def _compressor(_hidden_states, cache, *_args, **_kwargs):
            # Compressor sees the full context, independently of the window
            # used by the scatter path (four tokens in this case).
            assert _args[4].tolist() == [1024]
            assert _args[5].tolist() == [8]
            return torch.randn(1, 8, 4), cache

        def _sparse_attn_sharedkv(q, _kv, _sink, topk_indices, *_args, kv_dependency=None, **_kwargs):
            assert topk_indices.shape == (1, 8, expected_topk_width)
            assert kv_dependency is kv_cache
            return q

        with (
            patch("torch.ops.tensor_cast.rms_norm", side_effect=lambda x, *_args, **_kwargs: x),
            patch("torch.ops.tensor_cast.apply_rope_inplace", side_effect=lambda *_args, **_kwargs: None),
            patch("torch.ops.tensor_cast.dynamic_quantize_symmetric", side_effect=_dynamic_quantize_symmetric),
            patch("torch.ops.tensor_cast.scatter_nd_update_mla", side_effect=lambda _kv, cache, *_args: cache),
            patch("torch.ops.tensor_cast.compressor", side_effect=_compressor),
            patch("torch.ops.tensor_cast.sparse_attn_sharedkv", side_effect=_sparse_attn_sharedkv),
        ):
            result, cache = wrapper(
                hidden_states,
                (cos, sin),
                attention_mask=None,
                attention_meta=attention_meta,
                kv_cache_by_layers={0: kv_cache},
            )

        assert result.shape == hidden_states.shape
        assert cache is None

    def test_w4a8_wo_a_weight_is_unpacked_before_grouped_einsum(self):
        inner = self._create_tiny_forward_inner_module()
        inner.wo_a = TensorCastQuantLinear(
            inner.wo_a,
            LinearQuantConfig(
                quant_type=LinearQuantType.W4A8,
                weight_scale=torch.tensor(1.0),
            ),
        )
        inner.wo_a.out_features = 2
        inner.wo_a.in_features = 4

        weight = DeepseekV4SparseAttention._extract_logical_linear_weight(inner.wo_a)

        assert weight.shape == (inner.wo_a.qweight.shape[0], inner.wo_a.qweight.shape[1] * 2)
        assert inner.wo_a.qweight.shape[-1] * 2 == weight.shape[-1]
        weight.reshape(inner.n_groups, inner.o_lora_rank, inner.num_heads * inner.head_dim // inner.n_groups)

    def test_w8a8_wo_a_exposes_int8_qparams_for_fused_batched_matmul(self):
        """Issue #694: W8A8 wo_a must feed the fused matmul, not an fp16 copy.

        The fused path consumes the int8 weight directly, so the layer never
        materializes a floating-point copy of this constant weight per step.
        """
        inner = self._create_tiny_forward_inner_module()
        inner.wo_a = TensorCastQuantLinear(
            inner.wo_a,
            LinearQuantConfig(
                quant_type=LinearQuantType.W8A8,
                weight_scale=torch.tensor(1.0),
                dynamic_quant_granularity=QuantGranularity.PER_SAMPLE,
            ),
        )
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")
        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, self._mock_tp_group())
        wrapper._n_local_groups = inner.n_groups
        wrapper._o_lora_rank = inner.o_lora_rank

        qparams = wrapper._extract_w8a8_qparams(inner.wo_a)

        assert qparams is not None
        (
            qweight,
            weight_scale,
            _weight_offset,
            activation_scale,
            _activation_offset,
            granularity,
            scheme,
        ) = qparams
        assert qweight.dtype == torch.int8
        assert weight_scale is inner.wo_a.weight_scale
        assert activation_scale is None  # dynamic recipe: the fused op builds the scale
        assert granularity == QuantGranularity.PER_SAMPLE
        assert scheme is QuantScheme.SYMMETRIC
        per_group_in_dim = inner.num_heads * inner.head_dim // inner.n_groups
        fused_weight = wrapper._group_wo_a_weight(qweight, per_group_in_dim)
        # Stored (G * R, D) -> fused (G, K=D, N=R): the operator contracts over
        # the per-group input width and emits the group's lora rank.
        assert fused_weight.shape == (inner.n_groups, per_group_in_dim, inner.o_lora_rank)

    def test_wo_a_fused_path_only_applies_to_w8a8(self):
        """BF16 and packed/int4 weights keep the eager grouped einsum."""
        inner = self._create_tiny_forward_inner_module()
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")
        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, self._mock_tp_group())

        assert wrapper._extract_w8a8_qparams(inner.wo_a) is None

        inner.wo_a = TensorCastQuantLinear(
            inner.wo_a,
            LinearQuantConfig(quant_type=LinearQuantType.W4A8, weight_scale=torch.tensor(1.0)),
        )
        assert wrapper._extract_w8a8_qparams(inner.wo_a) is None

    def test_w8a8_wo_a_unsupported_granularity_keeps_eager_path(self):
        """PER_GROUP/PER_CHANNEL must not degrade silently to per-tensor billing."""
        inner = self._create_tiny_forward_inner_module()
        inner.wo_a = TensorCastQuantLinear(
            inner.wo_a,
            LinearQuantConfig(
                quant_type=LinearQuantType.W8A8,
                weight_scale=torch.tensor(1.0),
                dynamic_quant_granularity=QuantGranularity.PER_GROUP,
            ),
        )
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")
        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, self._mock_tp_group())

        assert wrapper._extract_w8a8_qparams(inner.wo_a) is None

    def test_w8a8_wo_a_forward_bills_fused_batched_matmul_without_weight_cast(self):
        """Issue #694: W8A8 wo_a forward must consume int8, not an fp16 copy."""
        inner = self._create_tiny_forward_inner_module()
        inner.wo_a = TensorCastQuantLinear(
            inner.wo_a,
            LinearQuantConfig(
                quant_type=LinearQuantType.W8A8,
                weight_scale=torch.tensor(1.0),
                dynamic_quant_granularity=QuantGranularity.PER_SAMPLE,
            ),
        )
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")
        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, self._mock_tp_group())
        wrapper.layer_idx = 0
        wrapper._n_local_groups = inner.n_groups
        wrapper._o_lora_rank = inner.o_lora_rank

        hidden_states = torch.randn(1, 5, 8)
        cos = torch.ones(1, 5, 2)
        sin = torch.zeros(1, 5, 2)
        attention_meta = AttentionMetadataTensorCast(
            query_start_loc=torch.tensor([0, 5], dtype=torch.long),
            seq_lens=torch.tensor([5], dtype=torch.long),
            query_lens=torch.tensor([5], dtype=torch.long),
            slot_mapping=torch.tensor([0, 1, 2, 3, 4], dtype=torch.long),
        )
        kv_cache = torch.randn(2, 4, 4)
        fused_calls = []
        einsum_calls = []
        real_einsum = torch.einsum

        def _fused(x, w, w_scale, w_offset, x_scale, x_offset, bias, out_dtype):
            fused_calls.append((x, w, w_scale, w_offset, x_scale, out_dtype))
            return torch.empty((x.shape[0], x.shape[1], w.shape[2]), dtype=out_dtype)

        def _dynamic_quantize_symmetric(x, *_args, **_kwargs):
            return torch.empty_like(x, dtype=torch.int8), torch.ones(1, dtype=torch.float32)

        def _einsum(*args, **kwargs):
            einsum_calls.append(args)
            return real_einsum(*args, **kwargs)

        with (
            patch("torch.ops.tensor_cast.rms_norm", side_effect=lambda x, *_a, **_k: x),
            patch("torch.ops.tensor_cast.apply_rope_inplace", side_effect=lambda *_a, **_k: None),
            patch("torch.ops.tensor_cast.dynamic_quantize_symmetric", side_effect=_dynamic_quantize_symmetric),
            patch("torch.ops.tensor_cast.scatter_nd_update_mla", side_effect=lambda *_a, **_k: kv_cache),
            patch("torch.ops.tensor_cast.sparse_attn_sharedkv", side_effect=lambda q, *_a, **_k: q),
            patch("torch.ops.tensor_cast.batch_matmul_quant", side_effect=_fused),
            patch("torch.einsum", side_effect=_einsum),
        ):
            result, cache = wrapper(
                hidden_states,
                (cos, sin),
                attention_mask=None,
                attention_meta=attention_meta,
                kv_cache_by_layers={0: kv_cache},
            )

        assert result.shape == hidden_states.shape
        assert cache is None
        assert len(fused_calls) == 1
        assert einsum_calls == []
        x, w, w_scale, _w_offset, x_scale, out_dtype = fused_calls[0]
        per_group_in_dim = inner.num_heads * inner.head_dim // inner.n_groups
        # The operator receives the int8 weight (no fp16 materialization) and one
        # activation scale per token (PER_SAMPLE).
        assert w.dtype == torch.int8
        assert w.shape == (inner.n_groups, per_group_in_dim, inner.o_lora_rank)
        assert w_scale is inner.wo_a.weight_scale
        assert x.dtype == torch.int8
        assert x.shape == (inner.n_groups, 5, per_group_in_dim)
        assert x_scale is not None
        assert out_dtype == hidden_states.dtype

    def test_w8a8_static_wo_a_forward_reuses_activation_scale(self):
        """W8A8_STATIC keeps its fixed scale/offset; no dynamic reduction for wo_a."""
        inner = self._create_tiny_forward_inner_module()
        static_scale = torch.tensor(2.0)
        static_offset = torch.tensor(3.0)
        inner.wo_a = TensorCastQuantLinear(
            inner.wo_a,
            LinearQuantConfig(
                quant_type=LinearQuantType.W8A8,
                weight_scale=torch.tensor(1.0),
                activation_scale=static_scale,
                activation_offset=static_offset,
            ),
        )
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")
        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, self._mock_tp_group())
        wrapper.layer_idx = 0
        wrapper._n_local_groups = inner.n_groups
        wrapper._o_lora_rank = inner.o_lora_rank

        hidden_states = torch.randn(1, 5, 8)
        cos = torch.ones(1, 5, 2)
        sin = torch.zeros(1, 5, 2)
        attention_meta = AttentionMetadataTensorCast(
            query_start_loc=torch.tensor([0, 5], dtype=torch.long),
            seq_lens=torch.tensor([5], dtype=torch.long),
            query_lens=torch.tensor([5], dtype=torch.long),
            slot_mapping=torch.tensor([0, 1, 2, 3, 4], dtype=torch.long),
        )
        kv_cache = torch.randn(2, 4, 4)
        fused_calls = []
        quantize_calls = []
        dynamic_calls = []
        per_group_in_dim = inner.num_heads * inner.head_dim // inner.n_groups
        grouped_act_shape = (inner.n_groups, 5, per_group_in_dim)

        def _fused(x, w, w_scale, w_offset, x_scale, x_offset, bias, out_dtype):
            fused_calls.append((x, w, x_scale, x_offset, out_dtype))
            return torch.empty((x.shape[0], x.shape[1], w.shape[2]), dtype=out_dtype)

        def _quantize(x, scale, offset, out_dtype=torch.int8):
            quantize_calls.append((x, scale, offset, out_dtype))
            return torch.empty_like(x, dtype=out_dtype)

        def _dynamic_quantize(x, *_args, **_kwargs):
            # Other projections in the block legitimately quantize dynamically;
            # only the grouped wo_a activation must be absent from this stream.
            dynamic_calls.append(tuple(x.shape))
            return torch.empty_like(x, dtype=torch.int8), torch.ones(1)

        with (
            patch("torch.ops.tensor_cast.rms_norm", side_effect=lambda x, *_a, **_k: x),
            patch("torch.ops.tensor_cast.apply_rope_inplace", side_effect=lambda *_a, **_k: None),
            patch("torch.ops.tensor_cast.dynamic_quantize_symmetric", side_effect=_dynamic_quantize),
            patch("torch.ops.tensor_cast.dynamic_quantize_asymmetric", side_effect=_dynamic_quantize),
            patch("torch.ops.tensor_cast.scatter_nd_update_mla", side_effect=lambda *_a, **_k: kv_cache),
            patch("torch.ops.tensor_cast.sparse_attn_sharedkv", side_effect=lambda q, *_a, **_k: q),
            patch("torch.ops.tensor_cast.batch_matmul_quant", side_effect=_fused),
            patch("torch.ops.tensor_cast.quantize", side_effect=_quantize),
        ):
            result, _cache = wrapper(
                hidden_states,
                (cos, sin),
                attention_mask=None,
                attention_meta=attention_meta,
                kv_cache_by_layers={0: kv_cache},
            )

        assert result.shape == hidden_states.shape
        # A static recipe must not emit a dynamic reduction for wo_a.
        assert grouped_act_shape not in dynamic_calls
        # The fixed activation scale/offset are consumed as-is, with an int8 payload.
        assert len(quantize_calls) == 1
        qx, qscale, qoffset, qdtype = quantize_calls[0]
        assert qscale is static_scale
        assert qoffset is static_offset
        assert qdtype == torch.int8
        assert qx.shape == grouped_act_shape
        assert len(fused_calls) == 1
        x, _w, x_scale, x_offset, _out_dtype = fused_calls[0]
        assert x.dtype == torch.int8
        assert x_scale is static_scale
        # Dropping the dequantization offset here would silently change the
        # denominator of an asymmetric static recipe.
        assert x_offset is static_offset

    def test_w8a8_wo_a_asymmetric_dynamic_bills_asymmetric_reduction(self):
        """An asymmetric dynamic recipe must keep its offset, not turn symmetric."""
        inner = self._create_tiny_forward_inner_module()
        inner.wo_a = TensorCastQuantLinear(
            inner.wo_a,
            LinearQuantConfig(
                quant_type=LinearQuantType.W8A8,
                weight_scale=torch.tensor(1.0),
                dynamic_quant_granularity=QuantGranularity.PER_SAMPLE,
                dynamic_quant_scheme=QuantScheme.ASYMMETRIC,
            ),
        )
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")
        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, self._mock_tp_group())
        wrapper.layer_idx = 0
        wrapper._n_local_groups = inner.n_groups
        wrapper._o_lora_rank = inner.o_lora_rank
        assert wrapper._extract_w8a8_qparams(inner.wo_a)[6] is QuantScheme.ASYMMETRIC

        hidden_states = torch.randn(1, 5, 8)
        cos = torch.ones(1, 5, 2)
        sin = torch.zeros(1, 5, 2)
        attention_meta = AttentionMetadataTensorCast(
            query_start_loc=torch.tensor([0, 5], dtype=torch.long),
            seq_lens=torch.tensor([5], dtype=torch.long),
            query_lens=torch.tensor([5], dtype=torch.long),
            slot_mapping=torch.tensor([0, 1, 2, 3, 4], dtype=torch.long),
        )
        kv_cache = torch.randn(2, 4, 4)
        asymmetric_offset = torch.tensor(0.5)
        asymmetric_calls = []
        symmetric_calls = []
        fused_calls = []
        per_group_in_dim = inner.num_heads * inner.head_dim // inner.n_groups
        grouped_act_shape = (inner.n_groups, 5, per_group_in_dim)

        def _asymmetric(x, dims, **_kwargs):
            asymmetric_calls.append((x, dims))
            return torch.empty_like(x, dtype=torch.int8), torch.ones(1), asymmetric_offset

        def _symmetric(x, dims, **_kwargs):
            # Other projections in the block legitimately quantize symmetrically.
            symmetric_calls.append(tuple(x.shape))
            return torch.empty_like(x, dtype=torch.int8), torch.ones(1)

        def _fused(x, w, w_scale, w_offset, x_scale, x_offset, bias, out_dtype):
            fused_calls.append((x, x_scale, x_offset, out_dtype))
            return torch.empty((x.shape[0], x.shape[1], w.shape[2]), dtype=out_dtype)

        with (
            patch("torch.ops.tensor_cast.rms_norm", side_effect=lambda x, *_a, **_k: x),
            patch("torch.ops.tensor_cast.apply_rope_inplace", side_effect=lambda *_a, **_k: None),
            patch("torch.ops.tensor_cast.dynamic_quantize_symmetric", side_effect=_symmetric),
            patch("torch.ops.tensor_cast.dynamic_quantize_asymmetric", side_effect=_asymmetric),
            patch("torch.ops.tensor_cast.scatter_nd_update_mla", side_effect=lambda *_a, **_k: kv_cache),
            patch("torch.ops.tensor_cast.sparse_attn_sharedkv", side_effect=lambda q, *_a, **_k: q),
            patch("torch.ops.tensor_cast.batch_matmul_quant", side_effect=_fused),
        ):
            result, _cache = wrapper(
                hidden_states,
                (cos, sin),
                attention_mask=None,
                attention_meta=attention_meta,
                kv_cache_by_layers={0: kv_cache},
            )

        assert result.shape == hidden_states.shape
        # An asymmetric recipe must not bill its grouped activation as symmetric.
        assert grouped_act_shape not in symmetric_calls
        assert len(asymmetric_calls) == 1
        assert asymmetric_calls[0][1] == [-1]  # PER_SAMPLE keeps one scale per token
        assert len(fused_calls) == 1
        x, x_scale, x_offset, _out_dtype = fused_calls[0]
        assert x.dtype == torch.int8
        assert x_scale is not None
        assert x_offset is asymmetric_offset


class TestDeepseekV4Helpers(unittest.TestCase):
    """Test V4 helper functions."""

    def test_has_deepseek_v4_hash_routing_from_gate_attr(self):
        """Test hash routing detection from gate attribute."""
        gate = nn.Linear(4096, 128)
        gate.hash = True

        assert has_deepseek_v4_hash_routing(gate, moe_layer_idx=None) is True

    def test_has_deepseek_v4_hash_routing_from_gate_attr_false(self):
        """Test hash routing detection returns False."""
        gate = nn.Linear(4096, 128)
        gate.hash = False

        assert has_deepseek_v4_hash_routing(gate, moe_layer_idx=None) is False

    def test_has_deepseek_v4_hash_routing_from_moe_layer_idx(self):
        """Test hash routing detection from moe_layer_idx."""
        gate = nn.Linear(4096, 128)
        # No hash attribute, use moe_layer_idx
        assert has_deepseek_v4_hash_routing(gate, moe_layer_idx=2) is True  # idx < 3
        assert has_deepseek_v4_hash_routing(gate, moe_layer_idx=3) is False  # idx >= 3
        assert has_deepseek_v4_hash_routing(gate, moe_layer_idx=0) is True  # idx < 3

    def test_get_window_topk_idxs_prefill(self):
        """Test window topk indices for prefill."""
        indices = get_window_topk_idxs(window_size=128, batch_size=2, seq_length=32, device="cpu", is_decode=False)
        # width = min(32, 128) = 32
        assert indices.shape == (2, 32, 32)

    def test_get_window_topk_idxs_decode(self):
        """Test window topk indices for decode."""
        indices = get_window_topk_idxs(window_size=128, batch_size=2, seq_length=1, device="cpu", is_decode=True)
        # width = 128 (is_decode overrides)
        assert indices.shape == (2, 1, 128)

    def test_get_compress_topk_idxs(self):
        """Test compress topk indices."""
        indices = get_compress_topk_idxs(ratio=4, batch_size=2, seq_length=32, device="cpu")
        # width = max(32 // 4, 1) = 8
        assert indices.shape == (2, 32, 8)

    def test_get_compress_topk_idxs_uses_total_seq_length(self):
        """Context-prefill compressed topk width follows total seq length."""
        indices = get_compress_topk_idxs(
            ratio=128,
            batch_size=2,
            seq_length=32,
            total_seq_length=1024,
            device="cpu",
        )
        assert indices.shape == (2, 32, 8)


class TestResolveSparseTopkLimit(unittest.TestCase):
    """Test _resolve_sparse_topk_limit helper."""

    def test_resolve_from_explicit(self):
        """Test resolving from explicit topk_limit parameter."""
        inner = MagicMock()
        result = _resolve_sparse_topk_limit(inner, topk_limit=16)
        assert result == 16

    def test_resolve_from_inner_module(self):
        """Test resolving from inner module attribute."""
        inner = MagicMock()
        inner.topk_limit = 24
        result = _resolve_sparse_topk_limit(inner)
        assert result == 24

    def test_resolve_from_config(self):
        """Test resolving from config attribute."""
        inner = MagicMock()
        inner.topk_limit = None
        inner.config = MagicMock(topk_limit=32)
        result = _resolve_sparse_topk_limit(inner)
        assert result == 32

    def test_resolve_from_index_topk(self):
        """Test resolving from index_topk (GLM5 style)."""
        inner = MagicMock()
        inner.topk_limit = None
        inner.config = MagicMock(topk_limit=None, index_topk=48)
        result = _resolve_sparse_topk_limit(inner)
        assert result == 48


class TestDeepseekV4PerformanceModel(unittest.TestCase):
    """Test V4 performance model operators."""

    def test_hc_pre_inv_rms_performance(self):
        """Test hc_pre_inv_rms performance properties."""
        hc_pre_inv_rms_props = _v4_perf_props(torch.ops.tensor_cast.hc_pre_inv_rms.default)

        mock_invoke = MagicMock(spec=OpInvokeInfo)
        # x shape [B, S, hc_mult * nope_head_dim] (already flattened 2D)
        x = torch.randn(2, 8, 4 * 64)
        mock_invoke.args = [x, 4]
        mock_invoke.get_memory_access_properties.return_value = OpInvokeInfo.PerformanceProperties()

        props = hc_pre_inv_rms_props(mock_invoke)
        assert props is not None
        mock_invoke.get_memory_access_properties.assert_called_once_with(exclude_input_ids={0})
        num_rows = 2 * 8
        row_width = 4 * 64
        assert props.memory_read_bytes == num_rows * row_width * torch.float32.itemsize
        assert props.memory_readwrite_bytes == 0
        assert props.compute_ops[torch.float32].gp_ops == _rmsnorm_ops(num_rows, row_width)

    def test_hc_pre_sinkhorn_performance(self):
        """Test hc_pre_sinkhorn performance properties."""
        hc_sinkhorn_props = _v4_perf_props(torch.ops.tensor_cast.hc_pre_sinkhorn.default)

        mock_invoke = MagicMock(spec=OpInvokeInfo)
        # x shape [B, S, hc] where hc = hc_mult * nope_head_dim
        x = torch.randn(2, 8, 32)
        hidden_states = torch.randn(2, 8, 4, 4096)
        hc_scale = torch.randn(3, 4)
        hc_base = torch.randn(3, 4)
        # args: (x, hidden_states, hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps)
        mock_invoke.args = [x, hidden_states, hc_scale, hc_base, 4, 20, 1e-6]
        mock_invoke.get_memory_access_properties.return_value = MagicMock(
            memory_read_bytes=0, memory_write_bytes=0, memory_readwrite_bytes=0
        )

        props = hc_sinkhorn_props(mock_invoke)
        assert props is not None

    def test_hc_post_performance(self):
        """Test hc_post performance properties."""
        hc_post_props = _v4_perf_props(torch.ops.tensor_cast.hc_post.default)

        mock_invoke = MagicMock(spec=OpInvokeInfo)
        x = torch.randn(2, 8, 4096, dtype=torch.bfloat16)
        residual = torch.randn(2, 8, 4, 4096, dtype=torch.bfloat16)
        post = torch.randn(2, 8, 4, dtype=torch.float32)
        comb = torch.randn(2, 8, 4, 4, dtype=torch.float32)
        mock_invoke.args = [x, residual, post, comb, 4]
        mock_invoke.get_memory_access_properties.return_value = OpInvokeInfo.PerformanceProperties()

        props = hc_post_props(mock_invoke)
        assert props is not None
        num_rows = 2 * 8
        output_elements = num_rows * 4 * 4096
        assert props.memory_readwrite_bytes == 0
        assert props.compute_ops[torch.float32].gp_ops == num_rows * (4 * 4 + 4) * 4096 * 2
        assert props.compute_ops[torch.bfloat16].gp_ops == output_elements

    def test_hc_head_performance(self):
        """Test hc_head performance properties."""
        hc_head_props = _v4_perf_props(torch.ops.tensor_cast.hc_head.default)

        mock_invoke = MagicMock()
        x = torch.randn(2, 8, 4, 4096)
        hc_head_fn = torch.randn(4, 4 * 4096, dtype=torch.float32)
        hc_head_scale = torch.randn(1, dtype=torch.float32)
        hc_head_base = torch.randn(4, dtype=torch.float32)
        mock_invoke.args = [x, hc_head_fn, hc_head_scale, hc_head_base, 4, 1e-6]
        mock_invoke.get_memory_access_properties.return_value = MagicMock(
            memory_read_bytes=0, memory_write_bytes=0, memory_readwrite_bytes=0
        )

        props = hc_head_props(mock_invoke)
        assert props is not None

    def test_compressor_performance(self):
        """Test compressor performance properties."""
        compressor_props = _v4_perf_props(torch.ops.tensor_cast.compressor.default)

        mock_invoke = MagicMock()
        hidden_states = torch.randn(2, 32, 4096)
        kv_cache = torch.randn(2, 128, 512)
        seq_lens = torch.tensor([32, 32], dtype=torch.long)
        # args: (hidden_states, kv_cache, compress_ratio, head_dim, nope_head_dim, rotate, seq_lens)
        mock_invoke.args = [hidden_states, kv_cache, 4, 512, 64, False, seq_lens]
        mock_invoke.get_memory_access_properties.return_value = MagicMock(
            memory_read_bytes=0, memory_write_bytes=0, memory_readwrite_bytes=0
        )

        props = compressor_props(mock_invoke)
        assert props is not None

    def test_quant_lightning_indexer_performance(self):
        """Test quant_lightning_indexer performance properties."""
        indexer_props = _v4_perf_props(torch.ops.tensor_cast.quant_lightning_indexer.default)

        mock_invoke = MagicMock()
        q_states = torch.randn(2, 8, 8, 128)
        indexer_cache = torch.randn(2, 16, 128)
        seq_lens = torch.tensor([32, 32], dtype=torch.long)
        mock_invoke.args = [q_states, torch.randn(2, 8, 8), indexer_cache, 8, 1, seq_lens]
        mock_invoke.get_memory_access_properties.return_value = MagicMock(
            memory_read_bytes=0, memory_write_bytes=0, memory_readwrite_bytes=0
        )

        props = indexer_props(mock_invoke)
        assert props is not None

    def test_quant_lightning_indexer_performance_uses_safe_max_int_fallback(self):
        """Cover _safe_max_int when seq_lens is present but query_lens metadata is absent."""
        indexer_props = _v4_perf_props(torch.ops.tensor_cast.quant_lightning_indexer.default)

        mock_invoke = MagicMock()
        q_states = torch.randn(2, 8, 4, 32)
        indexer_cache = torch.randn(2, 16, 32)
        seq_lens = torch.tensor([16, 20], dtype=torch.long)
        mock_invoke.args = [q_states, torch.randn(2, 8, 4), indexer_cache, 4, 1, seq_lens]
        mock_invoke.get_memory_access_properties.return_value = MagicMock(
            memory_read_bytes=0, memory_write_bytes=0, memory_readwrite_bytes=0
        )

        props = indexer_props(mock_invoke)
        assert props is not None
        assert _safe_max_int(seq_lens) == 20

    def test_safe_max_int_handles_meta_and_none(self):
        assert _safe_max_int(None) is None
        assert _safe_max_int(torch.empty(2, dtype=torch.long, device="meta")) is None
        assert _safe_max_int(torch.tensor([3, 7], dtype=torch.long)) == 7

    def test_sparse_attn_sharedkv_performance(self):
        """Test sparse_attn_sharedkv performance properties."""
        attn_props = _v4_perf_props(torch.ops.tensor_cast.sparse_attn_sharedkv.default)

        mock_invoke = MagicMock()
        q = torch.randn(2, 8, 8, 512)
        kv = torch.randn(2, 16, 8, 512)
        attn_sink = torch.randn(8, dtype=torch.float32)
        topk_indices = torch.randint(0, 16, (2, 8, 4))
        mock_invoke.args = [q, kv, attn_sink]
        mock_invoke.kwargs = {"topk_indices": topk_indices, "softmax_scale": 0.01, "head_dim": 512}
        mock_invoke.get_memory_access_properties.return_value = MagicMock(
            memory_read_bytes=0, memory_write_bytes=0, memory_readwrite_bytes=0
        )

        props = attn_props(mock_invoke)
        assert props is not None
        mock_invoke.get_memory_access_properties.assert_called_once_with(
            exclude_input_ids={"kv", "topk_indices", "seq_lens", "query_lens"}
        )

    def test_sparse_attn_sharedkv_performance_reports_missing_required_arg(self):
        """Missing kwargs should report the schema name instead of leaking KeyError."""
        attn_props = _v4_perf_props(torch.ops.tensor_cast.sparse_attn_sharedkv.default)

        mock_invoke = MagicMock()
        q = torch.randn(2, 8, 8, 512)
        kv = torch.randn(2, 16, 8, 512)
        attn_sink = torch.randn(8, dtype=torch.float32)
        topk_indices = torch.randint(0, 16, (2, 8, 4))
        mock_invoke.args = [q, kv, attn_sink]
        mock_invoke.kwargs = {"topk_indices": topk_indices, "softmax_scale": 0.01}

        with self.assertRaisesRegex(ValueError, "head_dim"):
            attn_props(mock_invoke)

    def test_moe_gating_top_k_performance(self):
        """Test moe_gating_top_k performance properties."""
        gating_props = _v4_perf_props(torch.ops.tensor_cast.moe_gating_top_k.default)

        mock_invoke = MagicMock()
        scores = torch.randn(4, 128)
        mock_invoke.args = [scores, 8, True, 1.0, None, 0]
        mock_invoke.get_memory_access_properties.return_value = MagicMock(
            memory_read_bytes=0, memory_write_bytes=0, memory_readwrite_bytes=0
        )

        props = gating_props(mock_invoke)
        assert props is not None

    def test_moe_gating_top_k_hash_performance(self):
        """Test moe_gating_top_k_hash performance properties."""
        hash_gating_props = _v4_perf_props(torch.ops.tensor_cast.moe_gating_top_k_hash.default)

        mock_invoke = MagicMock()
        scores = torch.randn(4, 128)
        mock_invoke.args = [scores, 8, True, 1.0, None, torch.randint(0, 128, (1000, 8), dtype=torch.int32)]
        mock_invoke.get_memory_access_properties.return_value = MagicMock(
            memory_read_bytes=0, memory_write_bytes=0, memory_readwrite_bytes=0
        )

        props = hash_gating_props(mock_invoke)
        assert props is not None

    def test_clamped_swiglu_performance(self):
        """Test shared clamped_swiglu performance properties."""
        swiglu_props = _v4_perf_props(torch.ops.tensor_cast.clamped_swiglu.default)

        mock_invoke = MagicMock()
        gate = torch.randn(4, 1024)
        up = torch.randn(4, 1024)
        # Handler unpacks (gate, up, clamp_limit).
        mock_invoke.args = [gate, up, 10.0]
        mock_invoke.get_memory_access_properties.return_value = MagicMock(
            memory_read_bytes=0, memory_write_bytes=0, memory_readwrite_bytes=0
        )

        props = swiglu_props(mock_invoke)
        assert props is not None


class TestDeepseekV4DecoderLayer(unittest.TestCase):
    """Test DeepseekV4DecoderLayer."""

    def test_decoder_layer_initialization(self):
        """Test decoder layer initialization with all components."""
        config = DeepseekV4Config(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=32,
            num_hidden_layers=2,
            vocab_size=128256,
            compress_ratios=[0, 4],
            topk_limit=8,
            hc_mult=4,
            hc_sinkhorn_iters=20,
            hc_eps=1e-6,
            first_k_dense_replace=0,
        )

        with init_on_device_without_buffers("meta"), no_init_weights():
            layer = DeepseekV4DecoderLayer(config, layer_idx=0)
        assert layer.hidden_size == 4096
        assert layer.layer_idx == 0
        assert layer.hc_mult == 4
        assert hasattr(layer, "self_attn")
        assert hasattr(layer, "mlp")

    def test_decoder_layer_dense_mlp_layer(self):
        """Test decoder layer with dense MLP (first layers)."""
        config = DeepseekV4Config(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=32,
            num_hidden_layers=5,
            vocab_size=128256,
            compress_ratios=[0, 0, 0, 4, 128],
            topk_limit=8,
            index_n_heads=8,
            index_head_dim=128,
            hc_mult=4,
            first_k_dense_replace=3,
        )

        with init_on_device_without_buffers("meta"), no_init_weights():
            layer0 = DeepseekV4DecoderLayer(config, layer_idx=0)
            layer3 = DeepseekV4DecoderLayer(config, layer_idx=3)

        assert hasattr(layer0, "mlp")
        assert hasattr(layer3, "mlp")

    def test_decoder_layer_ratio4_builds_indexer_and_compressor(self):
        config = _tiny_v4_config(num_hidden_layers=2, compress_ratios=[0, 4])
        layer = DeepseekV4DecoderLayer(config, layer_idx=1)

        assert isinstance(layer.self_attn, BuiltinDeepseekV4SparseAttention)
        assert layer.self_attn.use_indexer is True
        assert layer.self_attn.use_compressor is True
        assert isinstance(layer.self_attn.indexer, DeepseekV4Indexer)
        assert isinstance(layer.self_attn.compressor, DeepseekV4Compressor)

    def test_dense_mlp_forward_with_swiglu_limit(self):
        config = _tiny_v4_config(
            num_hidden_layers=1,
            compress_ratios=[0],
            first_k_dense_replace=1,
            swiglu_limit=5.0,
        )
        mlp = DeepseekV4MLP(config)
        x = torch.randn(2, 4, config.hidden_size)

        with patch("torch.ops.tensor_cast.clamped_swiglu") as mock_swiglu:
            mock_swiglu.return_value = torch.randn(2, 4, config.intermediate_size)
            out = mlp(x)

        mock_swiglu.assert_called_once()
        assert out.shape == (2, 4, config.hidden_size)

    def test_moe_decoder_applies_swiglu_limit_patch(self):
        config = _tiny_v4_config(
            num_hidden_layers=1,
            compress_ratios=[0],
            first_k_dense_replace=0,
            swiglu_limit=8.0,
        )
        layer = DeepseekV4DecoderLayer(config, layer_idx=0)
        shared_experts = getattr(layer.mlp, "shared_experts", None)
        assert shared_experts is not None
        assert getattr(shared_experts, "_v4_swiglu_patched", False) is True
        assert getattr(shared_experts, "swiglu_limit", 0.0) == 8.0


class TestDeepseekV4Model(unittest.TestCase):
    """Test DeepseekV4Model construction."""

    def test_tiny_model_initialization(self):
        """Fast full-model shell test (covers embed/layers/norm without nightly budget)."""
        config = _tiny_v4_config(num_hidden_layers=2, compress_ratios=[0, 4])
        model = DeepseekV4Model(config)

        assert len(model.layers) == 2
        assert isinstance(model.layers[1].self_attn.indexer, DeepseekV4Indexer)
        assert hasattr(model, "embed_tokens")
        assert hasattr(model, "rotary_emb")


@pytest.mark.nightly
class TestDeepseekV4ModelNightly(unittest.TestCase):
    """Full-size V4 model init (large hidden_size; too slow for default CI)."""

    def test_model_initialization(self):
        """Test model can be initialized with V4 config."""
        config = DeepseekV4Config(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=32,
            num_hidden_layers=2,
            vocab_size=128256,
            compress_ratios=[0, 4],
            topk_limit=8,
            index_n_heads=8,
            index_head_dim=128,
            hc_mult=4,
        )

        with init_on_device_without_buffers("meta"), no_init_weights():
            model = DeepseekV4Model(config)
        assert hasattr(model, "embed_tokens")
        assert hasattr(model, "layers")
        assert hasattr(model, "norm")
        assert hasattr(model, "rotary_emb")
        assert len(model.layers) == 2


class TestDeepseekV4RouteFunctions(unittest.TestCase):
    """Test V4 routing functions."""

    def test_route_deepseek_v4_gate_non_hash(self):
        """Test routing with non-hash MoE."""
        gate = nn.Linear(4096, 128)
        gate.score_func = "sqrtsoftplus"
        gate.route_scale = 1.0
        gate.weight = nn.Parameter(torch.randn(128, 4096))
        gate.bias = None

        hidden_states = torch.randn(2, 16, 4096)

        topk_indices, topk_weights = route_deepseek_v4_gate(gate, hidden_states, top_k=8, moe_layer_idx=5)

        # [batch_size, seq_len, top_k]
        assert topk_indices.shape == (2, 16, 8)
        assert topk_weights.shape == (2, 16, 8)

    def test_route_deepseek_v4_gate_hash(self):
        """Test routing with hash MoE."""
        gate = nn.Linear(4096, 128)
        gate.score_func = "sqrtsoftplus"
        gate.route_scale = 1.0
        gate.weight = nn.Parameter(torch.randn(128, 4096))
        gate.hash = True
        gate.tid2eid = torch.randint(0, 128, (128000, 8), dtype=torch.int32)

        hidden_states = torch.randn(2, 16, 4096)
        input_ids = torch.randint(0, 128000, (2, 16), dtype=torch.long)

        topk_indices, topk_weights = route_deepseek_v4_gate(
            gate, hidden_states, top_k=8, input_ids=input_ids, moe_layer_idx=1
        )

        # [batch_size, seq_len, top_k]
        assert topk_indices.shape == (2, 16, 8)
        assert topk_weights.shape == (2, 16, 8)

    def test_route_deepseek_v4_gate_non_hash_with_tp_slice(self):
        """Test non-hash routing slices post-score logits for shared expert TP."""
        gate = nn.Linear(4096, 128)
        gate.score_func = "sqrtsoftplus"
        gate.route_scale = 1.0
        gate.weight = nn.Parameter(torch.randn(128, 4096))
        gate.bias = None

        hidden_states = torch.randn(16, 4096)

        topk_indices, topk_weights = route_deepseek_v4_gate(
            gate,
            hidden_states,
            top_k=8,
            moe_layer_idx=5,
            tp_size=4,
            tp_rank=1,
        )

        assert topk_indices.shape == (4, 8)
        assert topk_weights.shape == (4, 8)

    def test_route_deepseek_v4_gate_hash_with_tp_slice(self):
        """Test hash routing slices scores and input ids for shared expert TP."""
        gate = nn.Linear(4096, 128)
        gate.score_func = "sqrtsoftplus"
        gate.route_scale = 1.0
        gate.weight = nn.Parameter(torch.randn(128, 4096))
        gate.hash = True
        gate.tid2eid = torch.randint(0, 128, (128000, 8), dtype=torch.int32)

        hidden_states = torch.randn(16, 4096)
        input_ids = torch.randint(0, 128000, (1, 16), dtype=torch.long)

        topk_indices, topk_weights = route_deepseek_v4_gate(
            gate,
            hidden_states,
            top_k=8,
            input_ids=input_ids,
            moe_layer_idx=1,
            tp_size=4,
            tp_rank=1,
        )

        assert topk_indices.shape == (4, 8)
        assert topk_weights.shape == (4, 8)

    def test_compute_v4_gate_scores_softmax(self):
        """Test gate scores computation with softmax."""
        from tensor_cast.layers.deepseek_v4 import compute_v4_gate_scores

        gate = nn.Linear(4096, 128)
        gate.weight = nn.Parameter(torch.randn(128, 4096))
        gate.score_func = "softmax"
        gate.route_scale = 1.0

        hidden_states = torch.randn(2, 16, 4096)
        scores, route_scale, normalize_weights = compute_v4_gate_scores(gate, hidden_states)

        # [batch_size, seq_len, num_experts]
        assert scores.shape == (2, 16, 128)
        assert route_scale == 1.0
        assert normalize_weights is False

    def test_compute_v4_gate_scores_sigmoid(self):
        """Test gate scores computation with sigmoid."""
        from tensor_cast.layers.deepseek_v4 import compute_v4_gate_scores

        gate = nn.Linear(4096, 128)
        gate.weight = nn.Parameter(torch.randn(128, 4096))
        gate.score_func = "sigmoid"
        gate.route_scale = 2.0

        hidden_states = torch.randn(2, 16, 4096)
        scores, route_scale, normalize_weights = compute_v4_gate_scores(gate, hidden_states)

        # [batch_size, seq_len, num_experts]
        assert scores.shape == (2, 16, 128)
        assert normalize_weights is True


@pytest.mark.parametrize("rope_type", ["default", "yarn"])
def test_v4_rotary_cache_uses_partial_head_dim(rope_type):
    rope_parameters = {"rope_type": rope_type, "rope_theta": 10000.0}
    if rope_type == "yarn":
        rope_parameters.update(factor=16.0, original_max_position_embeddings=65536, beta_fast=32.0, beta_slow=1.0)
    config = _tiny_v4_config(
        head_dim=512,
        qk_rope_head_dim=64,
        max_position_embeddings=1048576,
        rope_parameters=rope_parameters,
    )
    original_config = copy.deepcopy(config.to_dict())
    rotary = DeepseekV4RotaryEmbedding(config, device="meta")
    cache = CachingRotaryEmb(rotary, torch.bfloat16, config.max_position_embeddings)

    assert config.to_dict() == original_config
    assert rotary.inv_freq.shape == (32,)
    assert cache.cos_cache.shape == cache.sin_cache.shape == (1048576, 64)
    assert sum(buffer.numel() * buffer.element_size() for buffer in cache.buffers()) == 268435456
    cos, sin = cache(
        torch.empty(1, 3, 128, device="meta", dtype=torch.bfloat16),
        torch.empty(1, 3, device="meta", dtype=torch.long),
    )
    assert cos.shape == sin.shape == (1, 3, 64)
    assert cos.dtype == sin.dtype == torch.bfloat16


def test_v4_rotary_default_frequencies_use_rotary_dimension():
    config = _tiny_v4_config(
        head_dim=512, qk_rope_head_dim=64, rope_parameters={"rope_type": "default", "rope_theta": 10000.0}
    )
    rotary = DeepseekV4RotaryEmbedding(config)
    positions = torch.tensor([[0, 1, 17]])
    cos, sin = rotary(torch.empty(1, 3, 128), positions)
    # Independent 64-dimensional RoPE formula; truncating a 512-wide table is incorrect.
    frequencies = 10000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    angles = positions.float().unsqueeze(-1) * frequencies
    angles = torch.cat((angles, angles), dim=-1)
    torch.testing.assert_close(cos, angles.cos())
    torch.testing.assert_close(sin, angles.sin())


class TestDeepseekV4ConfigEdgeCases(unittest.TestCase):
    """Test V4 config edge cases."""

    def test_config_with_aliases(self):
        """Test config field name aliases."""
        config = DeepseekV4Config(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=32,
            num_hidden_layers=2,
            vocab_size=128256,
            compress_ratios=[0, 4],
            n_routed_experts=64,
            n_shared_experts=2,
            n_activated_experts=8,
            dim=4096,
            n_layers=2,
        )

        assert config.n_routed_experts == 64
        assert config.num_hidden_layers == 2

    def test_config_with_rope_scaling(self):
        """Test config with rope scaling parameters."""
        config = DeepseekV4Config(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=32,
            num_hidden_layers=2,
            vocab_size=128256,
            compress_ratios=[0, 4],
            rope_scaling={"type": "yarn", "factor": 1.0},
            rope_parameters={"type": "yarn", "factor": 1.0, "beta_fast": 32, "beta_slow": 1},
        )

        rope_params = getattr(config, "rope_parameters", None)
        assert rope_params is not None


class TestDeepseekV4MlaHooks(unittest.TestCase):
    def test_v4_indexer_is_replicated_and_wo_a_shards_whole_groups(self):
        from tensor_cast.layers.deepseek_v4 import DeepseekV4AscendSparseAttention
        from tensor_cast.layers.parallel_linear import ColumnParallelLinear
        from tensor_cast.parallel_group import ParallelGroup

        group = ParallelGroup(1, [[0, 1]], 2)
        config = _tiny_v4_config(o_groups=4)
        params = {"tp_group": group, "global_tp_group": group, "head_num": config.num_attention_heads}
        assert DeepseekV4AscendSparseAttention.build_tp_plan_extras("model.layers", params, config) == {}
        assert DeepseekV4SparseAttention.build_tp_plan_extras("model.layers", params, config)
        plan = DeepseekV4SparseAttention.build_o_proj_tp_plan_extras("model.layers", params, config)
        _, shard_params = plan["model.layers.*.self_attn.wo_a"]
        linear = nn.Linear(16, 24, bias=False)
        original = torch.arange(24 * 16, dtype=torch.float32).view(24, 16)
        linear.weight = nn.Parameter(original.clone())
        sharded = ColumnParallelLinear(linear, **shard_params)
        torch.testing.assert_close(sharded._inner.weight, original[12:])

    def test_requires_indexer_cache_inherited(self):
        assert DeepseekV4SparseAttention.requires_indexer_cache()
        assert DeepseekSparseAttention.requires_indexer_cache()

    def test_kv_b_hooks_are_no_ops(self):
        wrapper = DeepseekV4SparseAttention.__new__(DeepseekV4SparseAttention)
        wrapper._setup_kv_b_decomposition(MagicMock())
        wrapper._quantize_kv_b_decomposition()

    def test_build_tp_plan_extras_registers_indexer(self):
        params = {"tp_group": MagicMock()}
        config_info = MagicMock(index_n_heads=8)
        plan = DeepseekV4SparseAttention.build_tp_plan_extras("model.layers", params, config_info)
        assert "model.layers.*.self_attn.indexer.wq_b" in plan
        assert "model.layers.*.self_attn.indexer.weights_proj" in plan

    def test_build_o_proj_tp_plan_extras_registers_v4_projections(self):
        params = {"tp_group": MagicMock(), "global_tp_group": MagicMock(), "disable_tp": True}
        config = _tiny_v4_config(o_groups=4)
        plan = DeepseekV4SparseAttention.build_o_proj_tp_plan_extras("model.layers", params, config)
        assert "model.layers.*.self_attn.wo_a" in plan
        assert "model.layers.*.self_attn.o_proj" not in plan
        _, wo_a_params = plan["model.layers.*.self_attn.wo_a"]
        assert wo_a_params["dim"] == 0
        assert wo_a_params["head_num"] == config.o_groups
        parallel_type, o_proj_params = plan["model.layers.*.o_proj"]
        assert parallel_type == "rowwise"
        assert o_proj_params["disable_tp"] is False

    def test_v4_attention_wrapper_skips_legacy_kv_b_setup(self):
        inner = TestDeepseekV4SparseAttention()._create_mock_inner_module(ratio=4, use_indexer=True)
        mla_config = MlaConfig(module_name="DeepseekV4SparseAttention")

        with patch(
            "tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__",
            _stub_mla_tensor_cast_init,
        ):
            wrapper = DeepseekV4SparseAttention(mla_config, inner, TestDeepseekV4SparseAttention()._mock_tp_group())

        assert not hasattr(wrapper, "W_UV")


class TestDeepseekV4BuiltinModelRegistration(unittest.TestCase):
    """Test V4 builtin model registration."""

    def test_auto_model_register(self):
        """Test AutoModel registration for V4."""
        from transformers import AutoModel

        from tensor_cast.transformers.custom_model_registry import get_model_profile

        mapping = getattr(AutoModel, "_model_mapping", None)
        assert mapping is not None

        profile = get_model_profile("deepseek_v4")
        mla_config = profile.build_mla_config()
        assert mla_config is not None
        assert mla_config.field_names.kv_b_proj is None

    def test_model_profile_keeps_wo_b_unquantized(self):
        from tensor_cast.core.quantization.config import create_quant_config
        from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
        from tensor_cast.layers.quant_linear import TensorCastQuantLinear
        from tensor_cast.quantize_utils import LinearQuantType, quantize_linear_modules
        from tensor_cast.transformers.custom_model_registry import get_model_profile

        profile = get_model_profile("deepseek_v4")
        quant_config = create_quant_config(
            quantize_linear_action=QuantizeLinearAction.W4A8_DYNAMIC,
            quantize_non_expert_linear_action=QuantizeLinearAction.W8A8_DYNAMIC,
        )

        resolved = profile.quant_config_resolver(quant_config)
        profile.quant_config_resolver(resolved)

        pattern = r"re:.*self_attn(?:\._inner)?\.o_proj$"
        assert pattern in resolved.modules_to_not_convert
        assert resolved.modules_to_not_convert.count(pattern) == 1
        assert "*.self_attn.q_a_proj" not in resolved.modules_to_not_convert

        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.q_a_proj = nn.Linear(16, 8, bias=False)
        layer.self_attn.o_proj = nn.Linear(8, 16, bias=False)
        layer.mlp = nn.Module()
        layer.mlp.experts = nn.ModuleList([nn.Module()])
        layer.mlp.experts[0].down_proj = nn.Linear(8, 16, bias=False)
        root = nn.Module()
        root.layers = nn.ModuleList([layer])
        mtp_block = nn.Module()
        mtp_block.self_attn = nn.Module()
        mtp_block.self_attn.o_proj = nn.Linear(8, 16, bias=False)
        mtp_block.self_attn._inner = nn.Module()
        mtp_block.self_attn._inner.o_proj = nn.Linear(8, 16, bias=False)
        mtp_layer = nn.Module()
        mtp_layer.mtp_block = mtp_block
        root.mtp = nn.Module()
        root.mtp.layers = nn.ModuleList([mtp_layer])

        quantize_linear_modules(root, TensorCastQuantLinear, resolved, default_config_name=None, strip_module_fn=None)

        assert isinstance(root.layers[0].self_attn.o_proj, nn.Linear)
        assert isinstance(root.mtp.layers[0].mtp_block.self_attn.o_proj, nn.Linear)
        assert isinstance(root.mtp.layers[0].mtp_block.self_attn._inner.o_proj, nn.Linear)
        assert not isinstance(root.mtp.layers[0].mtp_block.self_attn.o_proj, TensorCastQuantLinear)
        assert not isinstance(root.mtp.layers[0].mtp_block.self_attn._inner.o_proj, TensorCastQuantLinear)
        assert isinstance(root.layers[0].self_attn.q_a_proj, TensorCastQuantLinear)
        assert root.layers[0].self_attn.q_a_proj.quant_config.quant_type == LinearQuantType.W8A8
        assert isinstance(root.layers[0].mlp.experts[0].down_proj, TensorCastQuantLinear)
        assert root.layers[0].mlp.experts[0].down_proj.quant_config.quant_type == LinearQuantType.W4A8

    def test_config_normalize_methods(self):
        """Test config normalization methods."""
        DeepseekV4Config(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=32,
            num_hidden_layers=3,
            vocab_size=128256,
            compress_ratios=[0, 4, 128],
        )

        normalized = DeepseekV4Config._normalize_rope_params({"type": "yarn", "factor": 1.0})
        assert normalized["type"] == "yarn"
        assert normalized["rope_type"] == "yarn"

    def test_normalize_layer_policy(self):
        """Test layer policy normalization."""
        ratios, types = DeepseekV4Config._normalize_layer_policy(
            compress_ratios=[0, 4, 128],
            layer_types=None,
            num_hidden_layers=3,
            config_path=None,
        )

        assert ratios == [0, 4, 128]
        assert types == ["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"]


@pytest.mark.parametrize(
    "dtype,width,expected_bytes",
    [
        (torch.bfloat16, 512, 1024),
        (torch.float8_e4m3fn, 576, 576),
    ],
)
def test_v4_mixed_cache_payload_size(dtype, width, expected_bytes):
    from tensor_cast.core.input_generator import _v4_main_cache_storage

    shape, storage_dtype = _v4_main_cache_storage([3, 16, 512], dtype, 64)
    cache = torch.empty(shape, dtype=storage_dtype, device="meta")
    assert shape == [3, 16, width]
    assert cache.numel() * cache.element_size() == 3 * 16 * expected_bytes


@pytest.mark.parametrize("query_len", [1, 8])
@pytest.mark.parametrize("ratio", [4, 128])
def test_v4_compressor_preserves_mixed_storage_width(query_len, ratio):
    hidden = torch.empty(1, query_len, 16, dtype=torch.bfloat16)
    cache = torch.empty(1, 20, 576, dtype=torch.uint8)
    compressed, updated = torch.ops.tensor_cast.compressor(
        hidden,
        cache,
        ratio,
        512,
        64,
        False,
        torch.tensor([128]),
        torch.tensor([query_len]),
    )
    assert compressed.shape[-1] == 576
    assert compressed.dtype == updated.dtype == torch.uint8
    assert updated.shape == cache.shape


@pytest.mark.parametrize("row_bytes", [576, 1024])
def test_v4_sparse_attention_reads_physical_rows(row_bytes):
    quantized = row_bytes == 576
    op = torch.ops.tensor_cast.sparse_attn_sharedkv.default
    invoke = MagicMock()
    q = torch.empty(1, 2, 16, 512, dtype=torch.bfloat16)
    cache = torch.empty(1, 8, 576, dtype=torch.uint8) if quantized else torch.empty(1, 8, 512, dtype=torch.bfloat16)
    invoke.args = [q, cache, torch.empty(16), torch.empty(1, 2, 4, dtype=torch.int32), 0.1, 512]
    invoke.kwargs = {"kv_quant_dtype": torch.float8_e4m3fn, "rope_head_dim": 64} if quantized else {}
    invoke.get_memory_access_properties.return_value = MagicMock(
        memory_read_bytes=0, memory_write_bytes=0, memory_readwrite_bytes=0
    )
    props = _v4_perf_props(op)(invoke)
    # Two queries gather four rows each, plus the padded 64 INT32 indices.
    assert props.memory_read_bytes == 2 * 4 * row_bytes + 2 * 64 * 4


def test_v4_scatter_and_compressor_write_mixed_row_bytes():
    invoke = MagicMock()
    cache = torch.empty(1, 16, 576, dtype=torch.uint8)
    indices = torch.empty(2, 2, dtype=torch.int32)
    invoke.args = [torch.empty(1, 2, 576, dtype=torch.uint8), cache, indices, 2, None]
    expected_read_bytes = 2 * 576 + indices.numel() * indices.element_size()
    invoke.get_memory_access_properties.return_value = MagicMock(
        memory_read_bytes=expected_read_bytes,
        memory_write_bytes=0,
        memory_readwrite_bytes=0,
    )
    props = _v4_perf_props(torch.ops.tensor_cast.scatter_nd_update_mla.default)(invoke)
    assert props.memory_read_bytes == expected_read_bytes
    assert props.memory_write_bytes == 2 * 576

    writes = []
    for width in (512, 576):
        invoke.args = [
            torch.empty(1, 128, 16),
            torch.empty(1, 16, width, dtype=torch.uint8),
            128,
            512,
            64,
            False,
            torch.tensor([128]),
        ]
        invoke.get_memory_access_properties.return_value = MagicMock(
            memory_read_bytes=0, memory_write_bytes=0, memory_readwrite_bytes=0
        )
        props = _v4_perf_props(torch.ops.tensor_cast.compressor.default)(invoke)
        writes.append(props.memory_write_bytes)
    assert writes[1] - writes[0] == 64


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_v4_compressor_projection_uses_runtime_low_precision_dtype(dtype):
    invoke = MagicMock()
    hidden_states = torch.empty(1, 8, 64, dtype=dtype)
    invoke.args = [
        hidden_states,
        torch.empty(1, 8, 16, dtype=torch.bfloat16),
        4,
        16,
        4,
        False,
        torch.tensor([8]),
    ]
    invoke.get_memory_access_properties.return_value = OpInvokeInfo.PerformanceProperties()

    props = _v4_perf_props(torch.ops.tensor_cast.compressor.default)(invoke)

    expected_mma_ops = 2 * (1 * 8 * 64 * (2 * 16) * 2)
    assert props.compute_ops[dtype].mma_ops == expected_mma_ops
    assert props.compute_ops[torch.float32].mma_ops == 0


def test_v4_indexer_compressor_adds_per_token_quant_and_dual_cache_writes():
    def compressor_props(rotate):
        invoke = MagicMock()
        invoke.args = [
            torch.empty(1, 8, 64, dtype=torch.bfloat16),
            torch.empty(1, 8, 16, dtype=torch.int8 if rotate else torch.bfloat16),
            4,
            16,
            4,
            rotate,
            torch.tensor([8]),
        ]
        invoke.get_memory_access_properties.return_value = OpInvokeInfo.PerformanceProperties()
        return _v4_perf_props(torch.ops.tensor_cast.compressor.default)(invoke)

    main = compressor_props(rotate=False)
    indexer = compressor_props(rotate=True)

    assert indexer.compute_ops[torch.float32].gp_ops > main.compute_ops[torch.float32].gp_ops
    assert indexer.memory_read_bytes > main.memory_read_bytes


def test_v4_bnd_int8_indexer_writes_value_and_scale():
    _assert_v4_indexer_cache_accounting(torch.int8, 8, 10)


@pytest.mark.parametrize(
    "device_name",
    [
        "ATLAS_800_A3_752T_128G_DIE",
        "ATLAS_800_A3_560T_128G_DIE",
        "ATLAS_800_A3_560T_128G_DIE_ROCE",
        TEST_DEVICE.name,
    ],
)
@pytest.mark.parametrize("rotate", [False, True])
def test_v4_bnd_compressor_uses_generic_roofline(device_name, rotate):
    device = DeviceProfile.all_device_profiles[device_name]
    op = torch.ops.tensor_cast.compressor.default
    hidden_states = torch.empty(1, 8, 64, dtype=torch.bfloat16)
    cache = torch.empty(1, 8, 16, dtype=torch.int8 if rotate else torch.bfloat16)
    invoke = MagicMock()
    invoke.func = op
    invoke.args = [hidden_states, cache, 4, 16, 4, rotate, torch.tensor([8])]
    invoke.out = (torch.empty(1, 2, 16, dtype=torch.bfloat16), cache)
    invoke.get_memory_access_properties.return_value = OpInvokeInfo.PerformanceProperties()
    invoke.get_perf_properties.return_value = _v4_perf_props(op)(invoke)

    result = get_op_estimator(op, device.name)(invoke, device)
    expected = get_op_estimator(None, None)(invoke, device)
    assert result.execution_time_s == pytest.approx(expected.execution_time_s)
    assert result.statistics == expected.statistics


@pytest.mark.parametrize(
    ("cache_dtype", "storage_width", "bytes_per_cache_row"), [(torch.bfloat16, 8, 16), (torch.uint8, 6, 6)]
)
def test_v4_rotated_non_int8_cache_uses_physical_storage(cache_dtype, storage_width, bytes_per_cache_row):
    _assert_v4_indexer_cache_accounting(cache_dtype, storage_width, bytes_per_cache_row)


def _assert_v4_indexer_cache_accounting(cache_dtype, storage_width, bytes_per_cache_row):
    invoke = MagicMock()
    hidden_states = torch.empty(1, 8, 64, dtype=torch.bfloat16)
    cache = torch.empty(1, 8, storage_width, dtype=cache_dtype)
    invoke.func = torch.ops.tensor_cast.compressor.default
    invoke.args = [hidden_states, cache, 4, 8, 4, True, torch.tensor([8])]
    rows = 2
    invoke.out = (torch.empty(1, rows, storage_width, dtype=cache_dtype), cache)
    invoke.get_memory_access_properties.return_value = OpInvokeInfo.PerformanceProperties()
    properties = _v4_perf_props(torch.ops.tensor_cast.compressor.default)(invoke)

    cache_write_bytes = rows * bytes_per_cache_row
    # Two FP32 state streams keep one 4-token overlap block at width 2 * 8.
    state_write_bytes = 2 * 4 * (2 * 8) * torch.float32.itemsize
    assert properties.memory_write_bytes == state_write_bytes + cache_write_bytes


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_v4_paged_scatter_bills_only_projected_indices(slot_dtype):
    tokens, block = 129, 128
    update = torch.empty(1, tokens, 512, device="meta", dtype=torch.bfloat16)
    cache = torch.empty(2, block, 512, device="meta", dtype=torch.bfloat16)
    slots = torch.empty(tokens, device="meta", dtype=slot_dtype)
    op = torch.ops.tensor_cast.scatter_nd_update_mla.default
    args = [update, cache, slots, block, None, "PA_BSND"]
    props = OpInvokeInfo(op, args, {}, op(*args)).get_perf_properties()

    update_bytes = update.numel() * update.element_size()
    assert props.memory_read_bytes == update_bytes + tokens * 2 * torch.int32.itemsize
    assert props.memory_write_bytes == update_bytes


@pytest.mark.parametrize("device", [DeviceProfile.all_device_profiles["ATLAS_800_A3_752T_128G_DIE"], TEST_DEVICE])
def test_v4_scatter_uses_generic_roofline_with_full_write_traffic(device):
    tokens, block = 8070, 32
    update = torch.empty(1, tokens, 512, device="meta", dtype=torch.bfloat16)
    cache = torch.empty(362, block, 512, device="meta", dtype=torch.bfloat16)
    slots = torch.empty(tokens, device="meta", dtype=torch.int64)
    op = torch.ops.tensor_cast.scatter_nd_update_mla.default
    args = [update, cache, slots, block, None, "PA_BSND"]
    info = OpInvokeInfo(op, args, {}, op(*args))

    estimator = get_op_estimator(op, device.name)
    assert estimator is get_op_estimator(None, None)
    result = estimator(info, device)
    update_bytes = update.numel() * update.element_size()
    index_bytes = tokens * 2 * torch.int32.itemsize
    expected_memory_s = (2 * update_bytes + index_bytes) / (device.memory_bandwidth_bytes_ps * device.memory_efficiency)
    assert result.statistics[StatsKey.GP_OPS] == 0.0
    assert result.statistics[StatsKey.MEMORY_ACCESS] == pytest.approx(expected_memory_s)
    assert result.execution_time_s == pytest.approx(expected_memory_s + device.static_cost.gp_op_cost_s)


@pytest.mark.parametrize("query_len", [1, 8])
@pytest.mark.parametrize("ratio", [0, 4, 128])
def test_v4_fp8_forward_mixed_cache(query_len, ratio):
    helper = TestDeepseekV4SparseAttention()
    inner = helper._create_tiny_forward_inner_module()
    inner.compress_ratio = ratio
    inner.use_compressor = ratio > 0
    with patch("tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__", _stub_mla_tensor_cast_init):
        wrapper = DeepseekV4SparseAttention(
            MlaConfig(module_name="DeepseekV4SparseAttention"), inner, helper._mock_tp_group()
        )
    wrapper.layer_idx = 0
    wrapper.quant_config = create_attention_quant_config(QuantizeAttentionAction.FP8)
    cache = torch.empty(1, 132, 6, dtype=torch.uint8)
    meta = AttentionMetadataTensorCast(
        query_start_loc=torch.tensor([0, query_len]),
        seq_lens=torch.tensor([128]),
        query_lens=torch.tensor([query_len]),
        slot_mapping=torch.arange(query_len),
    )
    # The eager RoPE semantic op aliases its input; its separate tests cover
    # rotation. Exercise real quantize/pack/scatter/compressor/attention here.
    with patch("torch.ops.tensor_cast.apply_rope_inplace", return_value=None):
        result, _ = wrapper(
            torch.randn(1, query_len, 8),
            (torch.ones(1, query_len, 2), torch.zeros(1, query_len, 2)),
            attention_mask=None,
            attention_meta=meta,
            kv_cache_by_layers={0: cache},
        )
    assert result.shape == (1, query_len, 8)


def test_v4_mixed_byte_views_compile_and_preserve_rope():
    def pack(nope, rope):
        return torch.cat(
            [nope.contiguous().view(torch.uint8), rope.to(torch.bfloat16).contiguous().view(torch.uint8)], dim=-1
        )

    nope = torch.zeros(1, 2, 448, dtype=torch.float8_e4m3fn)
    rope = torch.arange(128, dtype=torch.bfloat16).reshape(1, 2, 64)
    compiled = torch.compile(pack, backend="eager", fullgraph=True)
    packed = compiled(nope, rope)
    assert packed.shape == (1, 2, 576)
    assert torch.equal(packed[..., 448:].contiguous().view(torch.bfloat16), rope)


@pytest.mark.parametrize("heads", [16, 32])
def test_v4_fp8_storage_keeps_bf16_compute_and_dequantizes_shared_kv(heads):
    def properties(quantized):
        invoke = MagicMock()
        q = torch.empty(1, 2, heads, 512, dtype=torch.bfloat16)
        kv = torch.empty(1, 8, 576, dtype=torch.uint8) if quantized else torch.empty(1, 8, 512, dtype=torch.bfloat16)
        invoke.args = [q, kv, torch.empty(heads), torch.empty(1, 2, 4, dtype=torch.int32), 0.1, 512]
        invoke.kwargs = {"kv_quant_dtype": torch.float8_e4m3fn, "rope_head_dim": 64} if quantized else {}
        invoke.get_memory_access_properties.return_value = OpInvokeInfo.PerformanceProperties()
        return _v4_perf_props(torch.ops.tensor_cast.sparse_attn_sharedkv.default)(invoke)

    plain, packed = properties(False), properties(True)
    assert torch.float8_e4m3fn not in packed.compute_ops
    assert packed.compute_ops[torch.bfloat16].mma_ops == 2 * 64 * heads * 512 * 4
    assert packed.compute_ops[torch.bfloat16].mma_ops == plain.compute_ops[torch.bfloat16].mma_ops
    # Two queries, four gathered rows, 448 non-RoPE values. No head multiplier,
    # no separate Q/P quantization, and no separate K/V dequantization passes.
    assert packed.compute_ops[torch.float32].gp_ops - plain.compute_ops[torch.float32].gp_ops == 2 * 4 * 448 * 3
    assert packed.memory_read_bytes == 2 * 4 * 576 + 2 * 64 * 4


@pytest.mark.parametrize("heads", [4, 16, 32])
@pytest.mark.parametrize("positional", [False, True])
def test_v4_hif8_shared_kv_gather_and_compute_cost(heads, positional):
    q = torch.empty(1, 2, heads, 8, device="meta", dtype=torch.bfloat16)
    kv = torch.empty(1, 1024, 8, device="meta", dtype=torch.uint8)
    sink = torch.empty(heads, device="meta", dtype=torch.float32)
    indices = torch.empty(1, 2, 4, device="meta", dtype=torch.int32)
    scale = torch.empty((), device="meta", dtype=torch.float32)
    op = torch.ops.tensor_cast.sparse_attn_sharedkv.default
    args = (q, kv, sink, indices, 0.1, 8)
    kwargs = {"kv_dependency": kv, "kv_scale": scale, "kv_format": "hif8"}
    if positional:
        args += (kv, None, 0, scale, "hif8")
        kwargs = {}
    info = OpInvokeInfo(op, args, kwargs, op(*args, **kwargs))
    assert is_hif8_op_from_info(info)
    assert not is_hif8_op(op)
    native = torch.ops.tensor_cast.sparse_attn_sharedkv.default
    native_args = (q, kv.to(torch.bfloat16), sink, indices, 0.1, 8)
    baseline = OpInvokeInfo(native, native_args, {}, native(*native_args)).get_perf_properties()
    props = info.get_perf_properties()
    assert props.compute_ops[torch.bfloat16].mma_ops == baseline.compute_ops[torch.bfloat16].mma_ops
    assert SimFormat.HIF8 not in props.compute_ops and torch.uint8 not in props.compute_ops
    # Decode a shared row once, without a head multiplier or separate K/V passes.
    assert props.compute_ops[torch.float32].gp_ops - baseline.compute_ops[torch.float32].gp_ops == 2 * 4 * 8 * 3
    assert baseline.memory_read_bytes - props.memory_read_bytes == 2 * 4 * 8 - 4
    assert props.memory_write_bytes == baseline.memory_write_bytes
    assert props.memory_readwrite_bytes == 0
    device = copy.copy(TEST_DEVICE)
    device.mma_ops = {dtype: peak for dtype, peak in device.mma_ops.items() if dtype != SimFormat.HIF8}
    result = AnalyticPerformanceModel(device).process_op(info)
    assert result.statistics["compute_dtype"] == "bfloat16"
    assert result.statistics["kv_layout"] == "deepseek_v4_shared"
    signature = build_calibration_signature(info, result, device_name=device.name)
    assert signature.op_family == "attention"
    assert signature.dtype == "hif8"
    assert signature.features["kv_cache_dtype"] == "hif8"
    assert signature.features["topk"] == 4
    assert signature.features["kv_len"] == 1024
    source = ProfilingDataSource.__new__(ProfilingDataSource)
    source._op_mapping = {"operator_mappings": {str(op): {"zero_cost": True}}}
    assert source.lookup(info) is None
    assert source.last_miss_reason == "hif8_requires_verified_profile"
    wrapper = InterpolatingDataSource.__new__(InterpolatingDataSource)
    wrapper.base = source
    assert wrapper.lookup(info) is None
    # FP8 uses the same op and uint8 carrier, but must retain ordinary lookup.
    fp8_args = (q, kv, sink, indices, 0.1, 8)
    fp8_kwargs = {"kv_quant_dtype": torch.float8_e4m3fn}
    fp8_info = OpInvokeInfo(op, fp8_args, fp8_kwargs, op(*fp8_args, **fp8_kwargs))
    assert not is_hif8_op_from_info(fp8_info)
    assert fp8_info.cache_key != info.cache_key
    assert wrapper.lookup(fp8_info) is not None
    assert source.last_miss_reason == ""
    fp8_result = AnalyticPerformanceModel(device).process_op(fp8_info)
    assert "logical_format" not in fp8_result.statistics
    fp8_signature = build_calibration_signature(fp8_info, fp8_result, device_name=device.name)
    assert fp8_signature.dtype != "hif8"


@pytest.mark.parametrize("ratio", [4, 128])
@pytest.mark.parametrize("seq_len,query_len", [(8, 8), (129, 129), (127, 1), (128, 1)])
@pytest.mark.parametrize("positional", [False, True])
def test_v4_hif8_compressor_charges_only_produced_rows(ratio, seq_len, query_len, positional):
    hidden = torch.empty(1, query_len, 16, device="meta", dtype=torch.bfloat16)
    cache = torch.empty(1, 256, 8, device="meta", dtype=torch.uint8)
    lengths = torch.tensor([seq_len])
    queries = torch.tensor([query_len])
    scale = torch.empty((), device="meta", dtype=torch.float32)
    op = torch.ops.tensor_cast.compressor.default
    args = (hidden, cache, ratio, 8, 2, False, lengths, queries)
    kwargs = {"kv_scale": scale, "kv_format": "hif8"}
    if positional:
        args += (scale, "hif8")
        kwargs = {}
    out = op(*args, **kwargs)
    info = OpInvokeInfo(op, args, kwargs, out)
    props = info.get_perf_properties()
    native = torch.ops.tensor_cast.compressor.default
    native_args = (hidden, cache.to(torch.bfloat16), ratio, 8, 2, False, lengths, queries)
    baseline = OpInvokeInfo(native, native_args, {}, native(*native_args)).get_perf_properties()
    rows = query_len // ratio if seq_len == query_len else int(seq_len % ratio == 0)
    # Replace native non-RoPE FP8 simulation with full-row static HIF8 encoding.
    assert props.compute_ops[torch.float32].gp_ops - baseline.compute_ops[torch.float32].gp_ops == rows * (
        5 * 8 - 3 * (8 - 2)
    )
    assert props.compute_ops[torch.float32].mma_ops == baseline.compute_ops[torch.float32].mma_ops
    assert props.memory_read_bytes == baseline.memory_read_bytes + 4
    assert baseline.memory_write_bytes - props.memory_write_bytes == rows * 8
    assert props.memory_readwrite_bytes == baseline.memory_readwrite_bytes
    assert all(x.dtype == torch.uint8 for x in out)
    result = AnalyticPerformanceModel(TEST_DEVICE).process_op(info)
    assert result.statistics["compute_dtype"] == "float32"
    signature = build_calibration_signature(info, result, device_name=TEST_DEVICE.name)
    assert signature.features["compute_dtype"] == "float32"
    assert signature.features["compress_ratio"] == ratio
    source = ProfilingDataSource.__new__(ProfilingDataSource)
    assert source.lookup(info) is None
    assert source.last_miss_reason == "hif8_requires_verified_profile"


@pytest.mark.parametrize(
    "bad_scale", [torch.empty(2, device="meta"), torch.empty((), device="meta", dtype=torch.float16)]
)
def test_v4_hif8_shared_ops_validate_scale(bad_scale):
    q = torch.empty(1, 2, 4, 8, device="meta", dtype=torch.bfloat16)
    cache = torch.empty(1, 64, 8, device="meta", dtype=torch.uint8)
    with pytest.raises(ValueError, match="scalar float32"):
        torch.ops.tensor_cast.sparse_attn_sharedkv(
            q,
            cache,
            torch.empty(4),
            torch.empty(1, 2, 4, dtype=torch.int32),
            0.1,
            8,
            kv_scale=bad_scale,
            kv_format="hif8",
        )
    with pytest.raises(ValueError, match="scalar float32"):
        torch.ops.tensor_cast.compressor(
            q.reshape(1, 2, 32), cache, 4, 8, 2, False, kv_scale=bad_scale, kv_format="hif8"
        )


@pytest.mark.parametrize("tokens", [128, 129, 1024, 18432])
@pytest.mark.parametrize("paged", [False, True])
def test_v4_prefill_cache_write_follows_backend(tokens, paged):
    from types import SimpleNamespace

    wrapper = SimpleNamespace(window_size=128, use_paged_kv_cache=paged)
    kv = torch.empty(1, tokens, 512, device="meta", dtype=torch.bfloat16)
    cache = torch.empty(200, 128, 512, device="meta", dtype=kv.dtype)
    slots = torch.empty(tokens, device="meta", dtype=torch.int64)
    writes = []

    def scatter(update, target, indices, *_args):
        writes.append((update.shape, target.shape, indices.shape, _args[2:]))
        return target

    with patch("torch.ops.tensor_cast.scatter_nd_update_mla", side_effect=scatter):
        visible, handle = DeepseekV4SparseAttention._scatter_full_kv_prefill(wrapper, kv, cache, slots, tokens, None)
    assert visible is kv
    assert handle.shape == cache.shape
    if paged:
        assert writes == [(kv.shape, cache.shape, slots.shape, ("PA_BSND",))]
    else:
        assert writes == [((tokens, 1, 512), (200, 128, 1, 512), (tokens, 2), ())]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int8])
@pytest.mark.parametrize("boundary_rows", [0, 3])
def test_v4_paged_compressor_write_preserves_scatter_contract(dtype, boundary_rows):
    from tensor_cast.layers.deepseek_v4 import _write_v4_paged_kv

    rows = torch.empty(2, 4, 128, device="meta", dtype=dtype)
    cache = torch.empty(8, 128, 128, device="meta", dtype=dtype)
    lengths = torch.tensor([16, 16], dtype=torch.int32)
    scatter = torch.ops.tensor_cast.scatter_nd_update_mla

    with patch("torch.ops.tensor_cast.scatter_nd_update_mla", wraps=scatter) as write:
        result = _write_v4_paged_kv(rows, cache, lengths, boundary_rows)

    args = write.call_args.args
    assert args[0] is rows
    assert args[1] is cache
    assert args[2].shape == (8,)
    assert args[2].dtype == torch.int32
    assert args[2].device == rows.device
    assert args[3] == 128
    assert args[4] is lengths
    assert args[5:] == ("PA_BSND", boundary_rows)
    assert result.shape == cache.shape
    assert result.dtype == cache.dtype


@pytest.mark.parametrize("with_scale_cache", [False, True])
@pytest.mark.parametrize("query_len", [1, 16])
def test_v4_paged_indexer_forward_writes_quantized_keys_and_scales(query_len, with_scale_cache):
    from types import SimpleNamespace

    with torch.device("meta"):
        inner = nn.Module()
        inner.num_heads = 2
        inner.head_dim = 8
        inner.qk_rope_head_dim = 4
        inner.config = SimpleNamespace(topk_limit=8)
        inner.wq_b = nn.Linear(4, 16, bias=False)
        inner.weights_proj = nn.Linear(16, 2, bias=False)
        indexer = DeepseekV4SparseAttentionIndexer(inner, topk_limit=8, compress_ratio=4)
        indexer.use_paged_kv_cache = True
        hidden = torch.empty(1, query_len, 16)
        query = torch.empty(1, query_len, 4)
        rope = (torch.empty(1, query_len, 4), torch.empty(1, query_len, 4))
        cache = torch.empty(2, 128, 8, dtype=torch.int8)
        scales = torch.empty(2, 128, 1, dtype=torch.float16) if with_scale_cache else None
    meta = AttentionMetadataTensorCast(
        query_start_loc=torch.tensor([0, query_len]),
        seq_lens=torch.tensor([32 if query_len == 1 else query_len]),
        query_lens=torch.tensor([query_len]),
    )
    scatter = torch.ops.tensor_cast.scatter_nd_update_mla
    core = torch.ops.tensor_cast.quant_lightning_indexer
    with (
        patch("torch.ops.tensor_cast.scatter_nd_update_mla", wraps=scatter) as writes,
        patch("torch.ops.tensor_cast.quant_lightning_indexer", wraps=core) as lookup,
    ):
        result = indexer(hidden, query, rope, cache, meta, indexer_scale_cache=scales)

    assert result.shape == (1, query_len, 8)
    assert result.dtype == torch.int32
    key_write, scale_write = (call.args for call in writes.call_args_list)
    rows = query_len // 4 + 1
    assert key_write[0].shape == (1, rows, 8)
    assert key_write[0].dtype == key_write[1].dtype == torch.int8
    assert scale_write[0].shape == (1, rows, 1)
    assert scale_write[0].dtype == scale_write[1].dtype == torch.float16
    if with_scale_cache:
        assert scale_write[1] is scales
    for write in (key_write, scale_write):
        assert write[2].shape == (rows,)
        assert write[4] is meta.seq_lens
        assert write[5:] == ("PA_BSND", 0 if query_len == 1 else 1)
    args = lookup.call_args.args
    assert args[0].dtype == torch.int8
    assert args[1].dtype == args[8].dtype == torch.float16
    assert args[4] == 1
    assert args[5] is meta.seq_lens and args[6] is meta.query_lens
    assert args[7] == "PA_BSND"


def test_v4_paged_attention_prefill_writes_boundary_but_excludes_it_from_active_keys():
    helper = TestDeepseekV4SparseAttention()
    with torch.device("meta"):
        inner = helper._create_tiny_forward_inner_module()
        inner.compress_ratio = 4
        inner.use_compressor = True
        with patch("tensor_cast.layers.mla.MultiheadLatentAttentionTensorCast.__init__", _stub_mla_tensor_cast_init):
            wrapper = DeepseekV4SparseAttention(
                MlaConfig(module_name="DeepseekV4SparseAttention", use_paged_kv_cache=True),
                inner,
                helper._mock_tp_group(),
            )
        wrapper.layer_idx = 0
        hidden = torch.empty(1, 16, 8)
        rope = (torch.empty(1, 16, 2), torch.empty(1, 16, 2))
        cache = torch.empty(2, 128, 4)
    meta = AttentionMetadataTensorCast(
        query_start_loc=torch.tensor([0, 16]),
        seq_lens=torch.tensor([16]),
        query_lens=torch.tensor([16]),
        slot_mapping=torch.arange(16),
    )
    scatter = torch.ops.tensor_cast.scatter_nd_update_mla
    attention = torch.ops.tensor_cast.sparse_attn_sharedkv
    with (
        patch("torch.ops.tensor_cast.scatter_nd_update_mla", wraps=scatter) as writes,
        patch("torch.ops.tensor_cast.sparse_attn_sharedkv", wraps=attention) as attend,
    ):
        result, _ = wrapper(hidden, rope, attention_mask=None, attention_meta=meta, kv_cache_by_layers={0: cache})

    assert result.shape == hidden.shape
    window_write, compressed_write = (call.args for call in writes.call_args_list)
    assert window_write[0].shape == (1, 16, 4)
    assert compressed_write[0].shape == (1, 5, 4)
    assert compressed_write[4] is meta.seq_lens
    assert compressed_write[5:] == ("PA_BSND", 1)
    assert attend.call_args.args[1].shape == (1, 20, 4)
    assert attend.call_args.kwargs["cache_layout"] == "PA_BSND"
    assert attend.call_args.kwargs["compress_ratio"] == 4
    assert attend.call_args.kwargs["kv_dependency"].shape == cache.shape


@pytest.mark.parametrize("query_len,total_len", [(1024, 1024), (18432, 18432), (1, 18432)])
def test_v4_paged_indexer_cost_uses_all_active_pages(query_len, total_len):
    op = torch.ops.tensor_cast.quant_lightning_indexer.default
    q = torch.empty(1, query_len, 64, 128, device="meta", dtype=torch.bfloat16)
    cache = torch.empty((total_len // 4 + 127) // 128, 128, 128, device="meta", dtype=q.dtype)
    args = [
        q,
        torch.empty(q.shape[:-1], device="meta", dtype=q.dtype),
        cache,
        512,
        1,
        torch.tensor([total_len]),
        torch.tensor([query_len]),
    ]
    paged = OpInvokeInfo(op, args, {"cache_layout": "PA_BSND"}, op(*args, cache_layout="PA_BSND"))
    reference = OpInvokeInfo(op, args, {}, op(*args))
    paged_mma = sum(value.mma_ops for value in _v4_perf_props(op)(paged).compute_ops.values())
    reference_mma = sum(value.mma_ops for value in _v4_perf_props(op)(reference).compute_ops.values())
    assert paged_mma == 2 * query_len * 64 * 128 * (total_len // 4)
    assert reference_mma == 2 * query_len * 64 * 128 * 128


def test_v4_indexer_query_preparation_and_int8_core_are_separate():
    q = torch.empty(1, 1024, 64, 128, device="meta", dtype=torch.bfloat16)
    prepare = torch.ops.tensor_cast.v4_indexer_query_quant.default
    quantized, scale = prepare(q)
    assert quantized.dtype == torch.int8 and scale.dtype == torch.float16
    assert scale.shape == q.shape[:-1]
    props = _v4_perf_props(prepare)(OpInvokeInfo(prepare, [q], {}, (quantized, scale)))
    assert sum(ops.mma_ops for ops in props.compute_ops.values()) == 2 * q.numel() * 128
    core = _v4_cache_query()
    core_props = _v4_perf_props(core.func)(core)
    assert sum(ops.mma_ops for ops in core_props.compute_ops.values()) == 2 * 1024 * 64 * 128 * 256
    assert any(dtype == torch.float32 and ops.gp_ops > 0 for dtype, ops in core_props.compute_ops.items())


@pytest.mark.parametrize("rotate,width,cache_dtype", [(False, 512, torch.bfloat16), (True, 128, torch.int8)])
def test_v4_ascend_compressor_core_has_bf16_boundary_stream_without_external_cache_cost(rotate, width, cache_dtype):
    op = torch.ops.tensor_cast.compressor.default
    x = torch.empty(1, 4096, 4096, device="meta", dtype=torch.bfloat16)
    cache = torch.empty(8, 128, width, device="meta", dtype=cache_dtype)
    args = [x, cache, 4, width, 64, rotate, torch.tensor([4096]), torch.tensor([4096])]
    out = op(*args, cache_layout="PA_BSND")
    assert out[0].shape == (1, 1025, width)
    assert out[0].dtype == torch.bfloat16
    props = _v4_perf_props(op)(OpInvokeInfo(op, args, {"cache_layout": "PA_BSND"}, out))
    assert props.compute_ops[torch.bfloat16].mma_ops == 4 * 4096 * 4096 * (2 * width)
    # Only the core scratch output is written; K and scale cache scatters
    # must be emitted by the caller rather than charged a second time here.
    assert props.memory_write_bytes == out[0].numel() * 2
    quant = torch.ops.tensor_cast.v4_indexer_query_quant.default
    if rotate:
        key, scale = quant(out[0])
        assert key.dtype == torch.int8 and scale.dtype == torch.float16
        assert scale.shape == (1, 1025)


def test_v4_indexer_compressor_paged_core_accepts_int8_cache_but_keeps_reference_guard():
    from tensor_cast.performance_model.op_invoke_info import get_named_args
    from tensor_cast.performance_model.profiling_database.backend_projector import _v4_semantic_workload

    op = torch.ops.tensor_cast.compressor.default
    args = [
        torch.empty(1, 4096, 4096, device="meta", dtype=torch.bfloat16),
        torch.empty(8, 128, 128, device="meta", dtype=torch.int8),
        4,
        128,
        64,
        True,
        torch.tensor([4096]),
        torch.tensor([4096]),
        None,
        None,
        "PA_BSND",
    ]
    info = OpInvokeInfo(op, args, {}, op(*args))
    named = get_named_args(info)
    workload = _v4_semantic_workload("Compressor", named, {"contract": "v4_requests_v2"})
    assert workload["tokens"] == 4096 and workload["head_dim"] == 128
    assert info.out[0].dtype == torch.bfloat16
    a3 = DeviceProfile.all_device_profiles["ATLAS_800_A3_752T_128G_DIE"]
    estimate = get_op_estimator(op, a3.name)
    generic = get_op_estimator(None, None)
    result = estimate(info, a3)
    assert result.execution_time_s == pytest.approx(generic(info, a3).execution_time_s)
    assert "cache_scatter_count" not in result.statistics
    named["cache_layout"] = "BND"
    with pytest.raises(ValueError, match="v4_paged_runtime_required"):
        _v4_semantic_workload("Compressor", named, {"contract": "v4_requests_v2"})


@pytest.mark.parametrize("dtype,width,physical_rank", [(torch.int8, 128, 2), (torch.float16, 1, 3)])
def test_v4_compressed_cache_scatter_projects_boundary_rows_without_relaxing_dtype(
    tmp_path, dtype, width, physical_rank
):
    dtype_text = "INT8" if dtype == torch.int8 else "FLOAT16"
    physical_update = f"1025,{width}" if physical_rank == 2 else f"1025,1,{width}"
    row = {
        "Input Shapes": f"64,128,1,{width};1025,2;{physical_update}",
        "Input Data Types": f"{dtype_text};INT32;{dtype_text}",
        "Input Formats": "NCHW;ND;" + ("ND" if physical_rank == 2 else "NCL"),
        "Output Shapes": f"64,128,1,{width}",
        "Output Data Types": dtype_text,
        "Output Formats": "NCHW",
        "Average Duration(us)": "19",
    }
    _write_v4_cache_database(tmp_path, {"ScatterNdUpdateV2": row})
    op = torch.ops.tensor_cast.scatter_nd_update_mla.default
    args = [
        torch.empty(1, 1025, width, device="meta", dtype=dtype),
        torch.empty(8, 128, width, device="meta", dtype=dtype),
        torch.empty(1025, device="meta", dtype=torch.int32),
        128,
        torch.tensor([4096]),
        "PA_BSND",
        1,
    ]
    source = ProfilingDataSource(tmp_path)
    hit = source.lookup(OpInvokeInfo(op, args, {}, op(*args)))
    assert hit is not None and hit.latency_us == 19
    args[-1] = 0
    assert source.lookup(OpInvokeInfo(op, args, {}, op(*args))) is None


def test_v4_indexer_packed_requests_are_not_multiplied_by_batch_again():
    op = torch.ops.tensor_cast.quant_lightning_indexer.default
    q = torch.empty(2, 1024, 64, 128, device="meta", dtype=torch.bfloat16)
    args = [
        q,
        torch.empty(q.shape[:-1], device="meta", dtype=q.dtype),
        torch.empty(4, 128, 128, device="meta", dtype=q.dtype),
        512,
        1,
        torch.tensor([1024, 1024]),
        torch.tensor([1024, 1024]),
        "PA_BSND",
    ]
    info = OpInvokeInfo(op, args, {}, op(*args))
    props = _v4_perf_props(op)(info)
    assert sum(value.mma_ops for value in props.compute_ops.values()) == 2 * 2 * 1024 * 64 * 128 * 256


def _v4_cache_rows(tokens=1024):
    return {
        "ScatterNdUpdateV2": {
            "Input Shapes": f"64,128,1,512;{tokens},2;{tokens},1,512",
            "Input Data Types": "DT_BF16;INT32;DT_BF16",
            "Input Formats": "NCHW;ND;NCL",
            "Output Shapes": "64,128,1,512",
            "Output Data Types": "DT_BF16",
            "Output Formats": "NCHW",
            "Average Duration(us)": "17",
        },
        "VllmQuantLightningIndexer": {
            "Input Shapes": f"{tokens},64,128;64,128,1,128;{tokens},64;{tokens},64;64,128,1;1;1;1,40;1024",
            "Input Data Types": "INT8;INT8;FLOAT16;FLOAT16;FLOAT16;INT32;INT32;INT32;INT32",
            "Input Formats": ";".join(["ND"] * 9),
            "Output Shapes": f"{tokens},1,256;",
            "Output Data Types": "INT32;FLOAT",
            "Output Formats": "ND;ND",
            "Average Duration(us)": "37",
        },
    }


def _v4_cache_query(tokens=1024, total_len=1024):
    op = torch.ops.tensor_cast.quant_lightning_indexer.default
    q = torch.empty(1, tokens, 64, 128, device="meta", dtype=torch.int8)
    weights = torch.empty(q.shape[:-1], device="meta", dtype=torch.float16)
    cache = torch.empty(8, 128, 128, device="meta", dtype=torch.int8)
    args = [q, weights, cache, 256, 1, torch.tensor([total_len]), torch.tensor([tokens]), "PA_BSND", weights]
    return OpInvokeInfo(op, args, {}, op(*args))


def _write_v4_cache_database(tmp_path, rows):
    import csv

    (tmp_path / "op_mapping.yaml").write_text(
        'version: test\noperator_mappings:\n'
        '  "tensor_cast.scatter_nd_update_mla.default":\n'
        '    kernel_type: ScatterNdUpdateV2\n    query_mode: scatter_nd_update_mla\n'
        '  "tensor_cast.quant_lightning_indexer.default":\n'
        '    kernel_type: VllmQuantLightningIndexer\n    query_mode: attention_lightning_indexer\n',
        encoding="utf-8",
    )
    for kernel, row in rows.items():
        with (tmp_path / f"{kernel}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)


def test_v4_cache_exact_queries_use_physical_abi_without_forcing_reference(tmp_path):
    _write_v4_cache_database(tmp_path, _v4_cache_rows())
    source = InterpolatingDataSource(ProfilingDataSource(tmp_path))
    query = _v4_cache_query()
    hit = source.lookup(query)
    assert hit is not None and hit.latency_us == 37
    assert hit.shape_match_info.shape_match_rule == "v4_cache_physical"
    op = torch.ops.tensor_cast.scatter_nd_update_mla.default
    args = [
        torch.empty(1, 1024, 512, device="meta", dtype=torch.bfloat16),
        torch.empty(8, 128, 512, device="meta", dtype=torch.bfloat16),
        torch.empty(1024, device="meta", dtype=torch.int64),
        128,
        None,
        "PA_BSND",
    ]
    scatter = OpInvokeInfo(op, args, {}, op(*args))
    assert source.lookup(scatter).latency_us == 17
    query.args[7] = "BND"
    assert source.lookup(query) is None


@pytest.mark.parametrize(
    "mutation",
    ["decode", "missing_lengths", "wrong_dtype", "insufficient_pool", "multiple_requests", "conflicting_row_metadata"],
)
def test_v4_indexer_query_rejects_unverified_contracts(tmp_path, mutation):
    rows = _v4_cache_rows()
    query = _v4_cache_query()
    if mutation == "decode":
        query = _v4_cache_query(tokens=1, total_len=1024)
    elif mutation == "missing_lengths":
        query.args[5] = None
    elif mutation == "wrong_dtype":
        query.args[0] = query.args[0].to(torch.bfloat16)
    elif mutation == "insufficient_pool":
        query.args[2] = torch.empty(1, 128, 128, device="meta", dtype=torch.int8)
    elif mutation == "conflicting_row_metadata":
        rows["VllmQuantLightningIndexer"].update(
            {
                "Runtime actual_seq_lengths_values": "1024",
                "Runtime actual_seq_lengths_kv_values": "2048",
                "Runtime phase": "chunked_prefill",
            }
        )
    else:
        query.args[5] = torch.tensor([512, 512])
        query.args[6] = torch.tensor([512, 512])
    _write_v4_cache_database(tmp_path, rows)
    assert InterpolatingDataSource(ProfilingDataSource(tmp_path)).lookup(query) is None


def test_v4_int8_short_prefill_keeps_physical_sparse_count_width(tmp_path):
    query = _v4_cache_query()
    query.args[3] = 512
    query.out = query.func(*query.args)
    assert query.out.shape == (1, 1024, 512)  # Only 256 compressed candidates; output is padded.
    rows = _v4_cache_rows()
    rows["VllmQuantLightningIndexer"]["Output Shapes"] = "1024,1,512;"
    _write_v4_cache_database(tmp_path, rows)
    assert ProfilingDataSource(tmp_path).lookup(query) is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
