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

"""Kimi-K3.1-Pro DSA adapter; common K3-family layout lives in kimi_k3.

The public checkpoint supplies config/tokenization but no full model Python;
the simulation composes the existing K3 implementation with a DSA backend.
"""

from dataclasses import replace
from . import kimi_k3 as _kimi_family  # noqa: F401 -- shared profile registration
from ..custom_model_registry import get_model_profile, register_model_profile, register_config_loader
from copy import deepcopy

import torch
from torch import nn

from ...layers.mla import DeepseekSparseAttention, DeepseekSparseAttentionIndexer
from ...layers.parallel_linear import ParallelLinearBase
from ...layers.quant_linear import QuantLinearBase, TensorCastQuantLinear
from ...model_config import LinearQuantConfig
from ...quantize_utils import LinearQuantType, replace_module


def validate_dsa_config(text_config):
    """Normalize the supplied spelling and reject unsupported scheduling/math."""
    cfg = deepcopy(text_config.dsa_config)
    cfg.setdefault("indexer_use_fp8", False)
    if "index_rope-dim" in cfg:
        value = cfg.pop("index_rope-dim")
        if "index_rope_dim" in cfg and cfg["index_rope_dim"] != value:
            raise ValueError("Conflicting index_rope_dim and index_rope-dim")
        cfg["index_rope_dim"] = value
    for key in ("index_topk", "index_head_dim", "index_num_heads"):
        if type(cfg.get(key)) is not int or cfg[key] <= 0:
            raise ValueError(f"dsa_config.{key} must be a positive integer")
    supported = {
        "index_rope_dim": 0,
        "indexer_use_fp8": False,
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    }
    for key, value in supported.items():
        if key not in cfg or type(cfg[key]) is not type(value) or cfg[key] != value:
            raise ValueError(f"K3.1 requires {key}={value!r}")
    layers = cfg.get("dsa_layers")
    full = text_config.linear_attn_config["full_attn_layers"]
    kda = text_config.linear_attn_config["kda_layers"]
    if not isinstance(layers, list) or any(type(i) is not int for i in layers):
        raise ValueError("dsa_layers must contain 1-based integer layer indices")
    if len(layers) != len(set(layers)) or set(layers) != set(full):
        raise ValueError("K3.1 dsa_layers must exactly match full_attn_layers")
    if set(layers) & set(kda) or set(layers) | set(kda) != set(range(1, text_config.num_hidden_layers + 1)):
        raise ValueError("KDA and DSA layers must partition the decoder stack")
    text_config.dsa_config = cfg
    return cfg


def load_config_only_variant(config_dict):
    """Load a local JSON with K3's config parser; retain local structural fields."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    source = "moonshotai/Kimi-K3"
    cls = get_class_from_dynamic_module(
        "configuration_kimi_k3.KimiK3Config",
        source,
        code_revision=_kimi_family.KIMI_K3_IMPLEMENTATION_REVISION,
    )
    data = deepcopy(config_dict)
    # Config-only exports may omit model mappings and advertise a K3.1
    # architecture name. Construct through K3's implementation; the DSA
    # constructor hook supplies the variant while user dimensions stay intact.
    defaults = (
        {
            "AutoConfig": "configuration_kimi_k3.KimiK3Config",
            "AutoModel": "modeling_kimi_k3.KimiK3ForConditionalGeneration",
            "AutoModelForCausalLM": "modeling_kimi_k3.KimiK3ForConditionalGeneration",
        },
        {
            "AutoConfig": "configuration_kimi_k3.KimiLinearConfig",
            "AutoModel": "modeling_kimi_linear.KimiLinearModel",
            "AutoModelForCausalLM": "modeling_kimi_linear.KimiLinearForCausalLM",
        },
    )
    for section, fallback in zip((data, data["text_config"]), defaults):
        mappings = {**fallback, **(section.get("auto_map") or {})}
        section["auto_map"] = {key: f"{source}--{value.split('--')[-1]}" for key, value in mappings.items()}
    config = cls.from_dict(data)
    config.model_type = data.get("model_type", "kimi_k3")
    config._name_or_path = source
    validate_dsa_config(config.text_config)
    return config


class KimiK31Indexer(nn.Module):
    """DSA projections: shared normalized K and 32 independent Q/score heads."""

    def __init__(self, config):
        super().__init__()
        cfg = config.dsa_config
        self.num_heads = cfg["index_num_heads"]
        self.head_dim = cfg["index_head_dim"]
        self.qk_rope_head_dim = cfg["index_rope_dim"]
        self.topk_limit = cfg["index_topk"]
        self.wq_b = nn.Linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=cfg.get("index_k_norm_eps", 1e-5))
        self.weights_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)


def install_indexer_constructor(config, source):
    """Add indexers before meta construction, without modifying K3 dependencies."""
    validate_dsa_config(config.text_config)

    def transform(original):
        if getattr(original, "_k31_indexer", False):
            return original

        def init(self, config, layer_idx):
            original(self, config, layer_idx)
            cfg = getattr(config, "dsa_config", None)
            if cfg and layer_idx + 1 in cfg["dsa_layers"]:
                self.indexer = KimiK31Indexer(config)

        init._k31_indexer = True
        return init

    _kimi_family.patch_kimi_attention_constructor(source, "KimiK31.indexer_constructor", transform)


def _prepare_owner_slots(metadata, owners, rank, forward_cache):
    """Reuse ownership metadata within a forward, never across request steps.

    Slot tensor identity keeps independent physical cache groups separate even
    when their request lengths and DCP geometry match.
    """
    key = ("owner_slots", id(metadata.slot_mapping), owners, rank)
    if key not in forward_cache:
        slots = metadata.slot_mapping.reshape(-1)
        forward_cache[key] = (
            torch.ops.tensor_cast.context_parallel_owner_slots(slots, owners, rank) if owners > 1 else slots
        )
    return forward_cache[key]


class KimiK31SparseAttention(DeepseekSparseAttention):
    """Reuse K3's gate/prolog hooks and MLA phase split with a sparse backend."""

    @staticmethod
    def cache_layout(text_config, dtype):
        if dtype not in (torch.float8_e4m3fn, torch.int8):
            return None
        from ...core.cache_layout import AttentionCacheLayout

        latent, extra = text_config.kv_lora_rank, text_config.qk_rope_head_dim
        return AttentionCacheLayout(latent + 2 * extra + 4 * ((latent + 127) // 128), torch.float32)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Unlike DS-V3.2, this variant uses BF16 indexer preparation/keys.
        self.indexer = DeepseekSparseAttentionIndexer(self._inner.indexer, split_bf16=True)
        # super().__init__ wired pcp_group onto the indexer it created; this
        # replacement must carry it over, otherwise PCP>1 indexer collectives
        # raise AttributeError (the fresh indexer has no pcp_group).
        self.indexer.pcp_group = self.pcp_group
        # PROLOG_V3's Q absorption remains dense, independently of cache dtype.
        # Keep the original view while the existing quantizer owns W_UV.
        self._prolog_wuk = self.W_UK_T
        self.register_buffer(
            "_index_hadamard",
            torch.empty(self.indexer.head_dim, self.indexer.head_dim, dtype=torch.bfloat16, device="meta"),
            persistent=False,
        )

    def _quantize_kv_b_decomposition(self):
        super()._quantize_kv_b_decomposition()
        if self.indexer_cache_dtype in (torch.float8_e4m3fn, torch.int8):
            self.W_UK_T = self._prolog_wuk

    def _prolog_v3(self, hidden, cache, slots, local_tokens):
        wqa, sqa, _ = self.extract_qparams(self.q_a_proj)
        wqb, sqb, _ = self.extract_qparams(self.q_b_proj)
        wkv, skv, _ = self.extract_qparams(self.kv_a_proj_with_mqa)
        if (
            wqa.dtype != wqb.dtype
            or wqa.dtype != wkv.dtype
            or wqa.shape[-1] != hidden.shape[-1]
            or wqb.shape[-1] != self.q_lora_rank
            or wkv.shape[-1] != hidden.shape[-1]
        ):
            raise ValueError("K3.1 PROLOG_V3 requires compatible projection formats and dimensions")
        mx = sqa is not None and sqa.dtype == torch.float8_e8m0fnu
        if mx:
            if wqa.dtype != torch.float8_e4m3fn or any(
                s is None or s.dtype != torch.float8_e8m0fnu for s in (sqb, skv)
            ):
                raise ValueError("K3.1 MX PROLOG_V3 requires W8A8_MXFP projections")
            x, scale = torch.ops.tensor_cast.dynamic_quantize_mxfp8(hidden, 32)
        elif wqa.dtype == torch.int8:
            x, scale = torch.ops.tensor_cast.dynamic_quantize_symmetric(hidden, [-1])
        elif wqa.dtype == torch.float8_e4m3fn:
            x, scale = torch.ops.tensor_cast.dynamic_quantize_symmetric(hidden, [-1], torch.float32, wqa.dtype)
        elif wqa.dtype in (torch.bfloat16, torch.float16):
            x, scale = hidden, hidden.new_empty(0, dtype=torch.float32)
        else:
            raise ValueError(f"Unsupported K3.1 PROLOG_V3 projection dtype: {wqa.dtype}")
        return torch.ops.tensor_cast.mla_prolog_v3(
            x,
            scale,
            wqa,
            wqb,
            wkv,
            self.W_UK_T,
            self.q_a_layernorm.weight,
            self.kv_a_layernorm.weight,
            sqa,
            sqb,
            skv,
            cache,
            slots,
            self._num_heads_per_rank,
            self.q_lora_rank,
            self.kv_lora_rank,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            local_tokens,
            qa_dtype=wqa.dtype,
            qa_group_size=32 if mx else 0,
        )

    def _local_indexer(
        self,
        hidden,
        qa,
        qa_scale,
        cache,
        scale_cache,
        slots,
        lengths,
        queries,
        phases,
        owners,
        local_tokens,
        metadata=None,
        pcp_metadata=None,
    ):
        indexer = self.indexer
        k = indexer.wk(hidden)
        # Schedule both independent projections before K normalization so the
        # compiler can emit the measured joint Indexer MatMul.
        weights = indexer.weights_proj(hidden)
        k = torch.ops.tensor_cast.layer_norm(
            k.float(), indexer.k_norm_weight, indexer.k_norm_bias, indexer.k_norm_eps
        ).to(hidden.dtype)
        # PROLOG_V3 already quantized Q latent. Reuse its scale, as the runtime
        # quant-matmul does, instead of dynamically quantizing it a second time.
        wq, wq_scale, wq_offset = self.extract_qparams(indexer.wq_b)
        if wq.shape[-1] != qa.shape[-1]:
            raise ValueError("K3.1 indexer Q projection input dimension disagrees with PROLOG_V3")
        if wq.dtype == torch.int8 and qa.dtype == torch.int8:
            q = torch.ops.tensor_cast.static_quant_linear(
                qa, wq.t(), wq_scale, wq_offset, qa_scale, None, None, hidden.dtype
            )
        elif wq.dtype == qa.dtype == torch.float8_e4m3fn:
            if wq_scale is not None and wq_scale.dtype == torch.float8_e8m0fnu:
                q = torch.ops.tensor_cast.w8a8_mxfp_linear(qa, wq.t(), qa_scale, wq_scale, None, hidden.dtype)
            else:
                q = torch.ops.tensor_cast.fp8_linear(qa, wq.t(), qa_scale, wq_scale, None, hidden.dtype)
        elif wq.dtype == qa.dtype and qa.dtype in (torch.bfloat16, torch.float16):
            q = torch.nn.functional.linear(qa, wq)
        else:
            raise ValueError("K3.1 indexer Q projection must match the PROLOG_V3 quantization format")
        q = q.view(-1, indexer.num_heads, indexer.head_dim)
        q = torch.matmul(q, self._index_hadamard)
        k = torch.matmul(k, self._index_hadamard)
        q, qs = torch.ops.tensor_cast.dynamic_quantize_symmetric(q, [-1], torch.float32, cache.dtype)
        k, ks = torch.ops.tensor_cast.dynamic_quantize_symmetric(k, [-1], torch.float32, cache.dtype)
        qs = qs.view(q.shape[0], q.shape[1])
        visible = None
        if getattr(pcp_metadata, "pcp_layout", None) is not None:
            from tensor_cast.core.pcp import gather_pcp_rows

            k = gather_pcp_rows(k, pcp_metadata, self.pcp_group)
            ks = gather_pcp_rows(ks, pcp_metadata, self.pcp_group)
            slots = pcp_metadata.pcp_slot_mapping
            local_tokens = sum(
                (seq + owners - 1 - self.dcp_group.rank_in_group) // owners
                - (seq - query + owners - 1 - self.dcp_group.rank_in_group) // owners
                for seq, query in zip(pcp_metadata.pcp_layout.seq_lens, pcp_metadata.pcp_layout.query_lens)
            )
            visible = pcp_metadata.pcp_layout.visible_lengths(
                self.pcp_group.rank_in_group, owners, self.dcp_group.rank_in_group
            )
        torch.ops.tensor_cast.index_cache_write(k, ks, cache, scale_cache, slots, local_tokens)
        ids, scores = torch.ops.tensor_cast.quant_lightning_indexer_local(
            q,
            weights.float(),
            qs,
            cache,
            scale_cache,
            lengths,
            queries,
            phases,
            owners,
            self.dcp_group.rank_in_group,
            indexer.topk_limit,
            metadata,
            **({"visible_lengths": visible} if visible is not None else {}),
        )
        if owners == 1:
            return ids
        packed = torch.ops.tensor_cast.indexer_candidate_pack(ids, scores, owners, self.dcp_group.rank_in_group)
        packed = self.dcp_group.all_gather(packed, dim=0)
        return torch.ops.tensor_cast.indexer_candidate_merge(
            packed, hidden.shape[0], indexer.topk_limit, owners, self.dcp_group.rank_in_group
        )

    def forward(
        self,
        hidden_states,
        position_embeddings=None,
        attention_mask=None,
        kv_cache_unused=None,
        attention_meta=None,
        **kwargs,
    ):
        # Keep BF16 as the legacy path; FP8 and INT8 use the same packed-cache,
        # owner-page and Prolog V3 contracts with their respective byte format.
        cache_dtype = self.indexer_cache_dtype
        if cache_dtype not in (torch.float8_e4m3fn, torch.int8):
            return super().forward(
                hidden_states, position_embeddings, attention_mask, kv_cache_unused, attention_meta, **kwargs
            )
        if attention_meta is None or attention_meta.seq_lens_values is None or attention_meta.query_lens_values is None:
            raise ValueError("K3.1 PROLOG_V3 requires materialized request metadata")
        lengths = attention_meta.seq_lens_values
        queries = attention_meta.query_lens_values
        phases = attention_meta.is_decode_values
        if phases is None:
            raise ValueError("K3.1 PROLOG_V3 requires explicit prefill/decode phases")
        owners = self.dcp_group.world_size
        rank = self.dcp_group.rank_in_group
        hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        cache = kwargs["kv_cache_by_layers"][self.layer_idx]
        index_cache = kwargs["indexer_cache_by_layers"][self.layer_idx]
        scale_cache = kwargs["indexer_scale_cache_by_layers"][self.layer_idx]
        metadata_cache = kwargs.get("_kimi_qli_metadata_cache", {})
        slots = _prepare_owner_slots(attention_meta, owners, rank, metadata_cache)
        local_tokens = sum(
            (s + owners - 1 - rank) // owners - (s - n + owners - 1 - rank) // owners for s, n in zip(lengths, queries)
        )
        q, extra, qa, qa_scale = self._prolog_v3(hidden, cache, slots, local_tokens)
        early_gate = None
        if getattr(getattr(self, "_inner", None), "tensor_cast_k31_fused_gate", False):
            from ...layers.kda_projection_tp import project_owner_inputs

            group = self._inner.tensor_cast_gproj_group
            (early_gate,) = project_owner_inputs(hidden_states, group, self._inner.g_proj)
        if getattr(attention_meta, "pcp_layout", None) is not None:
            from tensor_cast.core.pcp import exchange_pcp_cache_rows

            exchange_pcp_cache_rows(cache, attention_meta, self.pcp_group)
        # Head-major communication leaves a strided token-major view, as in
        # the runtime. Serialized collectives remain a conservative overlap model.
        joined = torch.ops.tensor_cast.query_gather_prep_head_major(q, extra)
        if owners > 1:
            joined = self.dcp_group.all_gather(joined, dim=0)
        q = joined.transpose(0, 1)
        metadata_key = (
            self.indexer.num_heads,
            self.indexer.head_dim,
            self.indexer.topk_limit,
            owners,
            rank,
            tuple(lengths),
            tuple(queries),
            tuple(index_cache.shape),
        )
        if metadata_key not in metadata_cache:
            starts = getattr(attention_meta, "query_start_loc", None)
            seq_lens = getattr(attention_meta, "seq_lens", None)
            if starts is None:
                starts = torch.empty(len(queries) + 1, dtype=torch.int32, device=hidden.device)
            if seq_lens is None:
                seq_lens = torch.empty(len(lengths), dtype=torch.int32, device=hidden.device)
            metadata_cache[metadata_key] = torch.ops.tensor_cast.quant_lightning_indexer_metadata(
                starts,
                seq_lens,
                self.indexer.num_heads,
                self.indexer.head_dim,
                self.indexer.topk_limit,
                owners,
                rank,
            )
        ids = self._local_indexer(
            hidden,
            qa,
            qa_scale,
            index_cache,
            scale_cache,
            slots,
            lengths,
            queries,
            phases,
            owners,
            local_tokens,
            metadata_cache[metadata_key],
            **({"pcp_metadata": attention_meta} if getattr(attention_meta, "pcp_layout", None) is not None else {}),
        )
        # Quantized SFA accepts the actual TP-local / DCP-gathered head count.
        # Do not carry the legacy FP8 head padding into the native C8 path.
        out, maximum, total = torch.ops.tensor_cast.latent_sparse_attention(
            q,
            cache,
            ids,
            lengths,
            queries,
            owners,
            rank,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            self.indexer.topk_limit,
            1 if cache_dtype == torch.float8_e4m3fn else 2,
            **(
                {
                    "visible_lengths": attention_meta.pcp_layout.visible_lengths(
                        self.pcp_group.rank_in_group, owners, rank
                    )
                }
                if getattr(attention_meta, "pcp_layout", None) is not None
                else {}
            ),
        )
        if owners > 1:
            packed = torch.ops.tensor_cast.attention_cp_pack(out, maximum, total, owners)
            packed = self.dcp_group.all_to_all(packed, [1] * owners, [1] * owners)
            out = torch.ops.tensor_cast.attention_cp_combine(packed)
        # Deliberately retain V recovery, gating and O projection behavior.
        out = torch.ops.tensor_cast.mla_v_up_projection_quant(out, self.W_UV)
        out = out.reshape(*hidden_states.shape[:-1], -1)
        if early_gate is not None:
            out = torch.ops.tensor_cast.kimi_k31_post_sfa_gate(out, early_gate)
        else:
            out = self._postprocess_attention_output(out, hidden_states)
        return self._format_forward_output(self.o_proj(out), None, ids)

    @property
    def indexer_cache_dtype(self) -> torch.dtype:
        """Keep BF16 keys by default; honor FP8 and INT8 attention storage modes."""
        if self.quant_config is not None:
            dtype = self.quant_config.get_quant_dtype()
            if dtype in (torch.float8_e4m3fn, torch.int8):
                return dtype
        return torch.bfloat16

    def _remap_dcp_topk(self, indices):
        # Interleave=1 ownership. Keep the full padded Top-K width: the
        # analytic cost is a conservative worst-rank bound, not K / DCP.
        dcp = self.dcp_group.world_size
        owner = indices.remainder(dcp)
        local = torch.div(indices, dcp, rounding_mode="floor")
        return torch.where((indices >= 0) & (owner == self.dcp_group.rank_in_group), local, -1)


# Separate public model identity, shared family implementation and metadata.

register_model_profile(replace(get_model_profile("kimi_k3"), model_type="kimi_k31", model_family="kimi_k3"))


class KimiK31QuantLinear(TensorCastQuantLinear):
    """Local W8/W4 payload with channel or K-group scales, dynamic INT8 input."""

    def __init__(self, linear, bits=8, group_size=32, scale_dtype=torch.float32):
        nn.Module.__init__(self)
        if isinstance(linear, QuantLinearBase):
            self.in_features, self.out_features = linear.in_features, linear.out_features
        else:
            self.out_features, self.in_features = linear.weight.shape
        self.weight_dtype = torch.bfloat16
        self.quant_config = LinearQuantConfig(
            quant_type=LinearQuantType.W4A8 if bits == 4 else LinearQuantType.W8A8,
            out_dtype=torch.bfloat16,
        )
        self.dynamic_quant_dtype = torch.int8
        self.group_size = group_size
        self.bits = bits
        packed_k = (self.in_features + 1) // 2 if bits == 4 else self.in_features
        groups = (self.in_features + group_size - 1) // group_size if group_size else 1
        scale_shape = (self.out_features, groups) if group_size else (self.out_features,)
        self.register_buffer(
            "qweight",
            torch.empty((self.out_features, packed_k), dtype=torch.uint8 if bits == 4 else torch.int8, device="meta"),
        )
        self.register_buffer("weight_scale", torch.empty(scale_shape, dtype=scale_dtype, device="meta"))
        self.register_buffer("weight_offset", None)
        self.register_buffer("activation_scale", None)
        self.register_buffer("activation_offset", None)
        self.register_buffer("bias", getattr(linear, "bias", None))

    def forward(self, x, external_activation_scale=None):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        scale = external_activation_scale
        if scale is None:
            x, scale = torch.ops.tensor_cast.dynamic_quantize_symmetric(x, [-1], torch.float32, torch.int8)
        op = (
            torch.ops.tensor_cast.static_quant_linear_int4
            if self.bits == 4
            else torch.ops.tensor_cast.static_quant_linear
        )
        out = op(x, self.qweight.t(), self.weight_scale, None, scale, None, self.bias, torch.bfloat16)
        return out.reshape(*shape[:-1], self.out_features)


def _replace_quant(root, name, module, **kwargs):
    if isinstance(module, ParallelLinearBase):
        module._inner = KimiK31QuantLinear(module._inner, **kwargs)
        module.is_quant = True
        module.inner_weight_name = "qweight"
    else:
        replace_module(name, KimiK31QuantLinear(module, **kwargs), root)


def _restore_bf16_linear(owner, name):
    linear = getattr(owner, name)
    inner = linear._inner if isinstance(linear, ParallelLinearBase) else linear
    if isinstance(inner, QuantLinearBase):
        restored = nn.Linear(
            inner.in_features, inner.out_features, bias=inner.bias is not None, dtype=torch.bfloat16, device="meta"
        )
        if isinstance(linear, ParallelLinearBase):
            linear._inner = restored
            linear.is_quant = False
            linear.inner_weight_name = "weight"
        else:
            setattr(owner, name, restored)
    else:
        inner.to(dtype=torch.bfloat16)


def _apply_requested_precision(owner, name, quant_config):
    """Rebuild only excluded deployment linears; never infer INT from bitwidth."""
    if quant_config is None:
        _restore_bf16_linear(owner, name)
        return
    linear = getattr(owner, name)
    inner = linear._inner if isinstance(linear, ParallelLinearBase) else linear
    if isinstance(inner, QuantLinearBase) and inner.quant_config is quant_config:
        return
    source = nn.Linear(
        inner.in_features, inner.out_features, bias=inner.bias is not None, dtype=torch.bfloat16, device="meta"
    )
    converted = TensorCastQuantLinear(source, deepcopy(quant_config))
    if isinstance(linear, ParallelLinearBase):
        linear._inner = converted
        linear.is_quant = True
        linear.inner_weight_name = "qweight"
    else:
        setattr(owner, name, converted)


def configure_deployment_precision(model):
    """Preserve requested quantization and apply K3.1 BF16 deployment exceptions."""
    hf = model.hf_config
    text = hf.get_text_config() if hasattr(hf, "get_text_config") else getattr(hf, "text_config", hf)
    if hf.model_type != "kimi_k31" and not (hf.model_type == "kimi_k3" and getattr(text, "dsa_config", None)):
        return
    if getattr(model, "_k31_precision_configured", False):
        return
    root = model._inner
    model_config = getattr(model, "model_config", None)
    configs = getattr(getattr(model_config, "quant_config", None), "linear_configs", {})
    non_expert = configs.get("*.self_attn.*")
    use_mxfp = getattr(non_expert, "quant_type", None) == LinearQuantType.MXFP8
    for name, module in list(root.named_modules()):
        if not isinstance(module, (nn.Linear, QuantLinearBase, ParallelLinearBase)):
            continue
        if name.endswith("._inner") or ".draft." in f".{name}.":
            continue
        if name.endswith(("self_attention_res_proj", "mlp_res_proj", "output_attn_res_proj")):
            # AttnRes consumes real unquantized scoring vectors. QuantLinear's
            # compatibility .weight property would allocate a fake vector in
            # every forward and incorrectly turn it into a device operation.
            owner_name, _, attr = name.rpartition(".")
            owner = root.get_submodule(owner_name) if owner_name else root
            _restore_bf16_linear(owner, attr)
        elif ".shared_experts." in name or name.endswith(("routed_expert_down_proj", "routed_expert_up_proj")):
            if use_mxfp:
                owner_name, _, attr = name.rpartition(".")
                _apply_requested_precision(root.get_submodule(owner_name), attr, non_expert)
            elif ".shared_experts." in name:
                _replace_quant(root, name, module, group_size=None)
            else:
                _replace_quant(root, name, module)
        elif not use_mxfp and ".experts." in name and name.endswith(("w1", "w2", "w3")):
            _replace_quant(root, name, module, bits=4, scale_dtype=torch.uint8)
    for module in list(root.modules()):
        if isinstance(module, KimiK31SparseAttention):
            if use_mxfp:
                for attr in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa"):
                    field = getattr(module.mla_config.field_names, attr, attr)
                    owner = getattr(module, "_inner", module)
                    if hasattr(owner, field):
                        _apply_requested_precision(owner, field, non_expert)
                if hasattr(module, "indexer"):
                    _apply_requested_precision(module.indexer, "wq_b", non_expert)
            # Native deployment keeps post-attention gate and O projections BF16.
            for attr in ("g_proj", "o_proj"):
                inner = getattr(module, "_inner", None)
                field = getattr(module.mla_config.field_names, attr, attr)
                if inner is not None and getattr(inner, field, None) is not None:
                    _restore_bf16_linear(inner, field)
                elif getattr(module, attr, None) is not None:
                    _restore_bf16_linear(module, attr)
        if not all(attr in module._modules for attr in ("q_conv1d", "f_a_proj", "f_b_proj")):
            continue
        for attr in ("q_proj", "k_proj", "v_proj"):
            if use_mxfp or getattr(module, "tensor_cast_qkv_iproj_group", None) is not None:
                _apply_requested_precision(module, attr, non_expert)
            else:
                _replace_quant(module, attr, getattr(module, attr))
        for attr in ("q_conv1d", "k_conv1d", "v_conv1d"):
            getattr(module, attr).to(dtype=torch.float32)
        for attr in ("A_log", "dt_bias"):
            setattr(module, attr, nn.Parameter(getattr(module, attr).to(torch.float32), requires_grad=False))
        for attr in ("f_a_proj", "f_b_proj", "b_proj", "g_proj", "o_proj"):
            _restore_bf16_linear(module, attr)
        module.o_norm.to(dtype=torch.bfloat16)
    model._k31_precision_configured = True
    parallel = getattr(model_config, "parallel_config", None)
    if parallel is None:
        return
    if parallel.qkv_iproj_tp_size > 1 or parallel.shared_expert_tp_size > 1:
        from ...layers.kda_projection_tp import FusedKimiQKVProjection

        for name, module in list(root.named_modules()):
            if ".draft." in f".{name}.":
                continue
            if getattr(module, "tensor_cast_qkv_iproj_group", None) is not None:
                object.__setattr__(
                    module,
                    "tensor_cast_fused_qkv_projection",
                    FusedKimiQKVProjection.from_projections((module.q_proj, module.k_proj, module.v_proj)),
                )

    if parallel.tensor_parallel_size == 1 and parallel.mlp_tensor_parallel_size > 1:
        from ...layers.kimi_k31_local_tp import LocalTokenParallelMLP

        for name, module in list(root.named_modules()):
            if not name.endswith("mlp") or ".draft." in f".{name}.":
                continue
            projections = [getattr(module, attr, None) for attr in ("gate_proj", "up_proj", "down_proj")]
            if not all(isinstance(linear, ParallelLinearBase) for linear in projections):
                continue
            owner_name, _, attr = name.rpartition(".")
            setattr(root.get_submodule(owner_name), attr, LocalTokenParallelMLP(module, projections[-1].tp_group))


def _load_kimi_config_source(source):
    import json
    from pathlib import Path

    if not source.is_local_path:
        if source.model_id != "moonshotai/Kimi-K3.1-Pro":
            return None
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(source.model_id, "config.json")
        return load_config_only_variant(json.loads(Path(path).read_text(encoding="utf-8")))
    path = Path(source.model_id)
    path = path / "config.json" if path.is_dir() else path
    if not path.is_file() or path.suffix.lower() != ".json":
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("model_type") in ("kimi_k3", "kimi_k31") and data.get("text_config", {}).get("dsa_config"):
        return load_config_only_variant(data)
    return None


register_config_loader("kimi_k31_config_only", _load_kimi_config_source)


def _matches_k31_config(hf_config):
    text = (
        hf_config.get_text_config()
        if hasattr(hf_config, "get_text_config")
        else getattr(hf_config, "text_config", hf_config)
    )
    return getattr(hf_config, "model_type", None) == "kimi_k31" or bool(getattr(text, "dsa_config", None))


_kimi_family.register_kimi_variant(
    "k31_dsa",
    _kimi_family.KimiVariant(
        matches=_matches_k31_config,
        prepare_config=install_indexer_constructor,
        configure_precision=configure_deployment_precision,
        mla_class=KimiK31SparseAttention,
    ),
)
