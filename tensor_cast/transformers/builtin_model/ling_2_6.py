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

"""TensorCast backbone for inclusionAI/Ling-2.6-flash and Ling-2.6-1T."""

import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3Attention
from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextRotaryEmbedding

from ..custom_model_registry import (
    ModelProfile,
    register_config_loader,
    register_model_profile,
)
from .bailing_moe_hf.configuration_bailing_moe_v2 import BailingMoeV2Config
from .bailing_moe_hf.modeling_bailing_moe_v2 import (
    BailingMoeV2MLP,
    BailingMoeV2PreTrainedModel,
    BailingMoeV2RMSNorm,
    BailingMoeV2SparseMoeBlock,
    apply_rotary_pos_emb,
)
from .bailing_v3 import BailingV3MultiheadLatentAttentionTensorCast


class Ling26Config(BailingMoeV2Config):
    # The published bailing_hybrid key is shared with Ling 3.0 (KDA).
    model_type = "bailing_moe_v2_5"


def _load_ling26(source):
    if source.is_local_path:
        path = Path(source.model_id)
        if path.is_dir():
            path = path / "config.json"
        if path.suffix.lower() != ".json" or not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    elif source.model_id in ("inclusionAI/Ling-2.6-flash", "inclusionAI/Ling-2.6-1T"):
        data, _ = Ling26Config.get_config_dict(source.model_id)
    else:
        return None
    if data.get("model_type") != "bailing_hybrid" or data.get("architectures") != ["BailingMoeV2_5ForCausalLM"]:
        return None

    # The local implementation needs neither checkpoint Python nor FLA kernels.
    data.pop("model_type")
    data.pop("auto_map", None)
    _validate_ling26(data)
    config = Ling26Config.from_dict(data)
    config.attention_bias = config.use_qkv_bias
    config.rope_parameters = {
        "rope_type": "default",
        "rope_theta": config.rope_theta,
        "partial_rotary_factor": config.partial_rotary_factor,
    }
    return config


def _validate_ling26(data):
    """Fail before constructing a checkpoint with inconsistent projection or routing shapes."""
    for field in (
        "layer_group_size",
        "group_norm_size",
        "num_attention_heads",
        "num_kv_heads_for_linear_attn",
        "num_key_value_heads",
        "head_dim",
        "q_lora_rank",
        "qk_head_dim",
        "qk_rope_head_dim",
        "rotary_dim",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "v_head_dim",
        "num_hidden_layers",
        "n_group",
        "num_experts",
        "num_experts_per_tok",
        "topk_group",
        "num_shared_experts",
        "moe_intermediate_size",
        "moe_shared_expert_intermediate_size",
    ):
        value = data.get(field)
        if type(value) is not int or value < 1:
            raise ValueError(f"Ling 2.6 requires a positive integer {field}")
    dense = data.get("first_k_dense_replace")
    if type(dense) is not int or not 0 <= dense <= data["num_hidden_layers"]:
        raise ValueError("first_k_dense_replace must be within the Ling 2.6 decoder stack")
    if not data["num_attention_heads"] == data["num_kv_heads_for_linear_attn"] == data["num_key_value_heads"]:
        raise ValueError("Ling 2.6 requires equal query and KV head counts")
    if data["num_attention_heads"] * data["head_dim"] % data["group_norm_size"]:
        raise ValueError("group_norm_size must divide the projected attention width")
    if data["qk_head_dim"] != data["qk_nope_head_dim"] + data["qk_rope_head_dim"]:
        raise ValueError("qk_head_dim must equal qk_nope_head_dim + qk_rope_head_dim")
    factor = data.get("partial_rotary_factor")
    if (
        not isinstance(factor, (float, int))
        or not 0 < factor <= 1
        or not data["rotary_dim"] == data["qk_rope_head_dim"] == factor * data["head_dim"]
        or data["rotary_dim"] % 2
    ):
        raise ValueError("Ling 2.6 requires matching even rotary dimensions for linear attention and MLA")
    per_group, remainder = divmod(data["num_experts"], data["n_group"])
    if (
        remainder
        or per_group < 2
        or data["topk_group"] > data["n_group"]
        or data["num_experts_per_tok"] > data["topk_group"] * per_group
    ):
        raise ValueError("Invalid Ling 2.6 expert grouping or top-k")
    if data["moe_shared_expert_intermediate_size"] != data["moe_intermediate_size"] * data["num_shared_experts"]:
        raise ValueError("Unsupported Ling 2.6 shared expert width")


class Ling26LinearAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        width = self.num_heads * self.head_dim
        self.group_width = width // config.group_norm_size
        self.eps = config.rms_norm_eps
        # Separate projections expose the head shards to the Bailing TP plan.
        self.q_proj = nn.Linear(config.hidden_size, width, bias=config.use_qkv_bias)
        self.k_proj = nn.Linear(config.hidden_size, width, bias=config.use_qkv_bias)
        self.v_proj = nn.Linear(config.hidden_size, width, bias=config.use_qkv_bias)
        self.g_proj = nn.Linear(config.hidden_size, width, bias=False)
        self.g_norm = nn.Parameter(torch.ones(config.group_norm_size, self.group_width))
        self.o_proj = nn.Linear(width, config.hidden_size, bias=config.use_bias)
        self.q_norm = BailingMoeV2RMSNorm(self.head_dim, self.eps) if config.use_qk_norm else nn.Identity()
        self.k_norm = BailingMoeV2RMSNorm(self.head_dim, self.eps) if config.use_qk_norm else nn.Identity()

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_meta,
        kv_cache_by_layers,
        pcp_layout=None,
        **kwargs,
    ):
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(shape))
        k = self.k_norm(self.k_proj(hidden_states).view(shape))
        v = self.v_proj(hidden_states).view(shape)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings, unsqueeze_dim=2)
        query_lens = attention_meta.query_lens_values
        seq_lens = attention_meta.seq_lens_values
        if pcp_layout is not None:
            # Lightning heads are TP-sharded and replicated over PCP. Restore the
            # full causal stream before updating each replica's recurrent state.
            group, query_lens, causal_rows, local_rows = pcp_layout
            seq_lens = attention_meta.pcp_global_seq_lens_values
            gathered = group.all_gather(torch.stack((q, k, v), dim=2), dim=1)
            q, k, v = gathered.index_select(1, causal_rows).unbind(dim=2)
        output = torch.ops.tensor_cast.lightning_attention(
            q,
            k,
            v,
            kv_cache_by_layers[self.layer_idx],
            query_lens,
            seq_lens,
        )
        if pcp_layout is not None:
            output = output.index_select(1, local_rows)
        groups = (*hidden_states.shape[:-1], -1, self.group_width)
        output = torch.ops.tensor_cast.linear_attn_gated_rmsnorm(
            output.view(groups),
            self.g_proj(hidden_states).view(groups),
            self.g_norm,
            self.eps,
            "sigmoid",
        )
        return self.o_proj(output.flatten(-2)), None, None


def _configure_pipeline_stage(stage_config, stage):
    # Stage-local indices address the cache, but the attention schedule is global.
    config = stage_config.hf_config
    config.layer_offset = stage.layer_start
    config.total_layers = stage_config.num_hidden_layers_override or config.num_hidden_layers


class Ling26DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        group = config.layer_group_size
        index = getattr(config, "layer_offset", 0) + layer_idx
        depth = getattr(config, "total_layers", config.num_hidden_layers)
        is_mtp = layer_idx >= config.num_hidden_layers
        if is_mtp and layer_idx >= config.num_hidden_layers + config.num_nextn_predict_layers:
            raise ValueError("Ling 2.6 MTP exceeds num_nextn_predict_layers")
        # Every complete group ends in MLA. All layers in an incomplete tail use MLA too.
        is_mla = is_mtp or (index + 1) % group == 0 or index >= depth // group * group
        self.self_attn = (DeepseekV3Attention if is_mla else Ling26LinearAttention)(config, layer_idx)
        self.mlp = (
            BailingMoeV2MLP(config, config.intermediate_size)
            if not is_mtp and layer_idx < config.first_k_dense_replace
            else BailingMoeV2SparseMoeBlock(config)
        )
        self.input_layernorm = BailingMoeV2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = BailingMoeV2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.final_layernorm = BailingMoeV2RMSNorm(config.hidden_size, config.rms_norm_eps) if is_mtp else None

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
        output = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            **kwargs,
        )[0]
        hidden_states = hidden_states + output
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return self.final_layernorm(hidden_states) if self.final_layernorm is not None else hidden_states


class Ling26Model(BailingMoeV2PreTrainedModel):
    config_class = Ling26Config
    _input_embed_layer = "word_embeddings"

    def __init__(self, config):
        super().__init__(config)
        # Preserve the published Ling input path for embedding sharding and MTP.
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        # Share a partial RoPE table between Lightning and MLA without changing head_dim.
        self.rotary_emb = Qwen3NextRotaryEmbedding(config)
        self.layers = nn.ModuleList(Ling26DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = BailingMoeV2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.pcp_group = None

    def _pcp_layout(self, metadata):
        if all(metadata.is_decode_values):
            return None
        if metadata.pcp_restore_idx is None:
            raise ValueError("Ling 2.6 PCP requires a separate prefill batch to restore causal order")
        # The permutation is request-major, whereas all_gather is rank-major.
        # Invert it once for all Lightning layers, keeping only this rank's output rows.
        size = self.pcp_group.world_size
        lengths = [size * n for n in metadata.query_lens_values]
        blocks = metadata.pcp_restore_idx.split(lengths)
        rows = torch.cat([block.view(size, -1) for block in blocks], dim=1)
        return self.pcp_group, lengths, rows.flatten().argsort(), rows[self.pcp_group.rank_in_group]

    def forward(self, input_ids=None, position_ids=None, inputs_embeds=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Ling 2.6 requires exactly one of input_ids or inputs_embeds")
        hidden_states = self.word_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        if self.pcp_group is not None:
            kwargs["pcp_layout"] = self._pcp_layout(kwargs["attention_meta"])
        for layer in self.layers:
            hidden_states = layer(hidden_states, position_embeddings=position_embeddings, **kwargs)
        return (self.norm(hidden_states),)


def _finalize_sharding(model):
    wrapper = model._inner
    if model.model_config.mtp_config is not None:
        # The published predictor shares the embedding table and output head.
        wrapper.mtp.embed_tokens = model.unwrap().get_input_embeddings()
        wrapper.mtp.lm_head = wrapper.lm_head
        wrapper.rotary_emb = model.unwrap().rotary_emb
    pcp = model.parallel_group_manager.pcp_group
    if pcp.world_size > 1:
        model.unwrap().pcp_group = pcp
    tp = model.parallel_group_manager.tp_group
    if tp.world_size == 1:
        return
    for module in model.unwrap().modules():
        if isinstance(module, Ling26LinearAttention):
            if module.g_norm.shape[0] % tp.world_size:
                raise ValueError("Ling 2.6 requires TP to divide group_norm_size without splitting a norm group")
            module.g_norm = nn.Parameter(module.g_norm.chunk(tp.world_size)[tp.rank_in_group])


register_config_loader("ling_2_6", _load_ling26)
AutoModel.register(Ling26Config, Ling26Model)
register_model_profile(
    ModelProfile(
        model_type=Ling26Config.model_type,
        embedding_module_path=Ling26Model._input_embed_layer,
        moe_module_name="BailingMoeV2SparseMoeBlock",
        custom_expert_module_type=None,
        mla_module_name="DeepseekV3Attention",
        mla_module_class_type=BailingV3MultiheadLatentAttentionTensorCast,
        mtp_block_module_name="Ling26DecoderLayer",
        post_shard_method=_finalize_sharding,
        pipeline_stage_config=_configure_pipeline_stage,
    )
)
