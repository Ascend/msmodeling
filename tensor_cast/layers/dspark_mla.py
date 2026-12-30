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


"""DSpark MLA draft: per-layer latent cache, unfused MLA and dense FFN."""

import torch
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)

from ..model_config import MlaConfig
from ..parallel_group import _DEFAULT_PG
from .dflash import DflashDraftLayer, build_draft_attention_metadata
from .dspark import ConfidenceHead, DsparkDraftModel, MarkovHead
from .mla import MultiheadLatentAttentionTensorCast


class DsparkMLAAttention(MultiheadLatentAttentionTensorCast):
    """Reuse the dense MLA costs; draft precision and context ownership are independent."""

    def __init__(self, config, layer_idx):
        inner = nn.Module()
        inner.config = config
        inner.layer_idx = layer_idx
        for name in (
            "q_lora_rank",
            "kv_lora_rank",
            "qk_head_dim",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
        ):
            setattr(inner, name, int(getattr(config, name)))
        inner.num_heads = config.num_attention_heads
        inner.fused_qkv_a_proj = nn.Linear(
            config.hidden_size,
            config.q_lora_rank + config.kv_lora_rank + config.qk_rope_head_dim,
            bias=False,
        )
        inner.q_a_layernorm = Qwen3RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        inner.kv_a_layernorm = Qwen3RMSNorm(config.kv_lora_rank, eps=config.rms_norm_eps)
        inner.q_b_proj = nn.Linear(
            config.q_lora_rank,
            config.num_attention_heads * config.qk_head_dim,
            bias=False,
        )
        inner.kv_b_proj = nn.Linear(
            config.kv_lora_rank,
            config.num_attention_heads * (config.qk_nope_head_dim + config.v_head_dim),
            bias=False,
        )
        inner.o_proj = nn.Linear(
            config.num_attention_heads * config.v_head_dim,
            config.hidden_size,
            bias=False,
        )
        super().__init__(
            MlaConfig(module_name="DsparkMLAAttention"),
            inner,
            _DEFAULT_PG,
            decode_only=True,
        )

    def _use_mlapo_fusion(self):
        return not self.config.disable_mlapo

    def _write_unfused_mla_cache(self, kv, rope, cache, slots, pcp_slots=None, already_global=False, metadata=None):
        if slots is not None and self.dcp_group.world_size > 1:
            slots = torch.ops.tensor_cast.context_parallel_owner_slots(
                slots, self.dcp_group.world_size, self.dcp_group.rank_in_group
            )
        # Keep the base signature: the MLA base gathers PCP KV rows and rewrites
        # ``pcp_slots``; dropping the argument here silently fell back to the 4
        # positional form and raised a TypeError on every DSpark draft write.
        return super()._write_unfused_mla_cache(
            kv, rope, cache, slots, pcp_slots, already_global=already_global, metadata=metadata
        )

    def _setup_kv_b_decomposition(self, tp_group):
        # kv_b_proj is physically sharded by this draft's TP plan. Never shard it twice.
        weight = self.kv_b_proj.weight
        self.kv_b_proj_weight_t = weight.transpose(0, 1)
        packed = self.kv_b_proj_weight_t.view(
            self.kv_lora_rank,
            self._num_heads_per_rank,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        wk, wv = packed.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        self.W_UK_T = wk.permute(1, 2, 0)
        self.W_UV = wv.transpose(0, 1)

    def project_kv(self, hidden, cos, sin):
        fused = self._inner.fused_qkv_a_proj(hidden)
        qa, kv, rope = fused.split([self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv = self.kv_a_layernorm(kv)
        rope = torch.ops.tensor_cast.apply_rope_single(rope, cos, sin, not self.config.rope_interleave, False)
        return qa, kv, rope

    def _compute_mla_prolog(self, hidden_states_view, cos, sin, **kwargs):
        qa, kv, rope = self.project_kv(hidden_states_view, cos, sin)
        qa = self.q_a_layernorm(qa)
        q = self.q_b_proj(qa).view(-1, self._num_heads_per_rank, self.qk_head_dim)
        qn, qr = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        qr = torch.ops.tensor_cast.apply_rope_single(qr, cos, sin, not self.config.rope_interleave, False)
        return torch.cat((qn, qr), dim=-1), kv, rope, qa


class DsparkMLALayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = DsparkMLAAttention(config, layer_idx)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen3MLP(config)

    def forward(
        self,
        hidden_states,
        position_embeddings=None,
        draft_noise_attention_meta=None,
        **kwargs,
    ):
        out = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings,
            None,
            attention_meta=draft_noise_attention_meta,
            kv_cache_by_layers=kwargs["kv_cache_by_layers"],
        )[0]
        hidden_states = hidden_states + out
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class DsparkMLADraft(DsparkDraftModel):
    """The generic wrapper supplies proposal sampling; this family owns MLA geometry."""

    def __init__(self, config, dcfg, scfg, *, layer_idx_offset=0):
        nn.Module.__init__(self)
        self.hf_config = config
        self.dflash_config = dcfg
        self.dspark_config = scfg
        self.num_draft_layers = dcfg.num_draft_layers
        self.target_layer_ids = list(dcfg.aux_hidden_state_layer_ids)
        self.num_selected_layers = len(self.target_layer_ids)
        self.layer_types = list(dcfg.layer_types)
        self.sliding_window = None
        self.context_length = int(dcfg.context_length)
        self.sliding_window_indices = []
        self.fc = nn.Linear(
            self.num_selected_layers * config.hidden_size,
            config.hidden_size,
            bias=False,
        )
        self.hidden_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [DflashDraftLayer(DsparkMLALayer(config, layer_idx_offset + i)) for i in range(self.num_draft_layers)]
        )
        self._draft_attn_layer_indices = list(range(layer_idx_offset, layer_idx_offset + self.num_draft_layers))
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._shared_vocab = False
        self.markov_head = (
            MarkovHead(
                config.vocab_size,
                config.vocab_size,
                scfg.markov_rank,
                hidden_size=config.hidden_size,
                head_type=scfg.markov_head_type,
            )
            if scfg.markov_rank
            else None
        )
        conf_dim = config.hidden_size + (scfg.markov_rank if scfg.confidence_head_with_markov else 0)
        self.confidence_head = ConfidenceHead(conf_dim) if scfg.enable_confidence_head else None

    def build_tp_plan(self, groups):
        from . import COLWISE_LINEAR, ROWWISE_LINEAR

        tp = groups.tp_group
        q = {
            "tp_group": tp,
            "global_tp_group": tp,
            "head_num": self.hf_config.num_attention_heads,
        }
        mlp = {"tp_group": tp, "global_tp_group": tp}
        return {
            "draft.fc": (COLWISE_LINEAR, {**mlp, "gather_output": True}),
            "draft.layers.*.dflash_block.self_attn.q_b_proj": (COLWISE_LINEAR, q),
            "draft.layers.*.dflash_block.self_attn.kv_b_proj": (COLWISE_LINEAR, q),
            "draft.layers.*.dflash_block.self_attn.o_proj": (ROWWISE_LINEAR, q),
            "draft.layers.*.dflash_block.mlp.gate_proj": (COLWISE_LINEAR, mlp),
            "draft.layers.*.dflash_block.mlp.up_proj": (COLWISE_LINEAR, mlp),
            "draft.layers.*.dflash_block.mlp.down_proj": (ROWWISE_LINEAR, mlp),
        }

    def configure_parallel(self, groups):
        for layer in self.layers:
            attn = layer.dflash_block.self_attn
            if attn.num_heads % groups.tp_group.world_size:
                raise ValueError("MLA draft heads must be divisible by TP size")
            attn.tp_group = groups.tp_group
            attn.dcp_group = getattr(groups, "dcp_group", _DEFAULT_PG)
            attn._num_heads_per_rank = attn.num_heads // groups.tp_group.world_size
            attn._setup_kv_b_decomposition(groups.tp_group)

    def prepare_context_kv(
        self,
        target_context,
        *,
        batch,
        block,
        attn_use_configured_context=False,
        **kwargs,
    ):
        target = self.hidden_norm(self.fc(target_context))
        written = target.shape[1]
        context = max(self.context_length, written) if attn_use_configured_context else written
        positions = torch.arange(context - written, context, device=target.device).expand(batch, -1)
        cos, sin = self.rotary_emb(target, positions)
        slots = (torch.arange(batch, device=target.device)[:, None] * (context + block) + positions).reshape(-1)
        caches = kwargs["kv_cache_by_layers"]
        for layer in self.layers:
            attn = layer.dflash_block.self_attn
            _, kv, rope = attn.project_kv(target.reshape(-1, target.shape[-1]), cos, sin)
            attn._write_unfused_mla_cache(kv, rope, caches[attn.layer_idx], slots)
        return {"context": context, "block": block, "kv_cache_by_layers": caches}

    def run_noise_decoder(
        self,
        noise_embedding,
        position_ids,
        prepared,
        position_embeddings=None,
        **kwargs,
    ):
        if position_embeddings is None:
            position_embeddings = self.rotary_emb(noise_embedding, position_ids)
        _, meta = build_draft_attention_metadata(
            noise_embedding.shape[0],
            prepared["context"],
            prepared["block"],
            device=noise_embedding.device,
        )
        owners = self.layers[0].dflash_block.self_attn.dcp_group.world_size
        meta.is_dcp_decode = owners > 1
        if owners > 1:
            # Fake/meta length tensors fall back to the addressable table extent
            # in the analytic core. Keep that extent owner-local as in DCPManager.
            local_tokens = (prepared["context"] + prepared["block"] + owners - 1) // owners
            local_pages = (local_tokens + 127) // 128
            meta.block_table_tensor = meta.block_table_tensor[:, :local_pages]
        hidden = noise_embedding
        for layer in self.layers:
            hidden = layer(
                hidden,
                position_ids,
                position_embeddings=position_embeddings,
                draft_noise_attention_meta=meta,
                kv_cache_by_layers=prepared["kv_cache_by_layers"],
            )
        return self.norm(hidden)
