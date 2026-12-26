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

import torch

from ...model_config import MoEFieldNames
from ...layers.minimax_m3_attention import GemmaRMSNormFusedWrapper
from ..custom_model_registry import (
    ModelProfile,
    register_model_profile,
    resolve_visual_config,
)
from ..utils import has_previous_linear_attention_state, is_recurrent_linear_attention_decode_batch
from .qwen_packed_projections import local_gdn_layout, pack_qwen_projections

QWEN3_5_VISUAL_CONFIG = resolve_visual_config({})


def _set_qwen3_5_linear_attn_tp_size(model):
    tp_size = model.parallel_group_manager.tp_group.world_size
    if tp_size <= 1:
        return

    for module in model._inner.modules():
        if hasattr(module, "num_k_heads") and hasattr(module, "num_v_heads"):
            if module.num_k_heads % tp_size != 0:
                raise ValueError(
                    "Qwen3.5 linear attention requires tp_size to divide "
                    f"num_k_heads exactly, but got num_k_heads={module.num_k_heads} "
                    f"and tp_size={tp_size}."
                )
            if module.num_v_heads % tp_size != 0:
                raise ValueError(
                    "Qwen3.5 linear attention requires tp_size to divide "
                    f"num_v_heads exactly, but got num_v_heads={module.num_v_heads} "
                    f"and tp_size={tp_size}."
                )
            if module.head_k_dim != module.head_v_dim:
                raise ValueError(
                    "Qwen3.5 linear attention TP sharding requires head_k_dim to equal "
                    f"head_v_dim, but got head_k_dim={module.head_k_dim} and "
                    f"head_v_dim={module.head_v_dim}."
                )
            module.tensor_cast_tp_size = tp_size


def _fuse_qwen3_5_rmsnorm_modules(model) -> int:
    """Swap Qwen3.5 RMSNorm modules for the fused ``rms_norm`` wrapper.

    Qwen3.5 uses the Gemma-style ``(1 + weight)`` RMSNorm. Left as-is, eager
    simulation traces the decomposed graph (to_copy/pow/mean/rsqrt/mul) and
    charges every elementwise step, which inflated prefill elementwise time by
    ~2x versus the fused AddRmsNormBias / GemmaRmsNorm kernels in production.
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm

    targets = []
    for module in model._inner.modules():
        # Never descend into an already-wrapped norm: its `_inner` child is the
        # original Qwen3_5RMSNorm and would be wrapped again in an endless nest.
        if isinstance(module, GemmaRMSNormFusedWrapper):
            continue
        for child_name, child in module.named_children():
            # Match by class, not by class name: a transformers rename would
            # otherwise disable the fusion silently.
            if isinstance(child, Qwen3_5RMSNorm):
                targets.append((module, child_name, child))

    # Collect first, then swap: never mutate the module tree while the
    # ``modules()`` generator is still walking it.
    for module, child_name, child in targets:
        setattr(module, child_name, GemmaRMSNormFusedWrapper(child))
    return len(targets)


def _get_qwen3_5_layer_type(layer) -> str:
    layer_type = getattr(layer, "layer_type", None)
    if layer_type is None:
        layer_type = getattr(layer, "block_type", None)
    if layer_type is None:
        raise AttributeError(f"{type(layer).__name__} has neither 'layer_type' nor 'block_type' attribute")
    return str(layer_type)


def patch_qwen3_5_and_3_8_decoders(model):
    """Patch the shared Qwen3.5 Dense/MoE and Qwen3.8 text MoE decoder interfaces."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5GatedDeltaNet,
        Qwen3_5DecoderLayer,
        Qwen3_5Model,
        Qwen3_5TextModel,
    )
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeGatedDeltaNet,
        Qwen3_5MoeDecoderLayer,
        Qwen3_5MoeModel,
        Qwen3_5MoeTextModel,
    )

    def _patched_update_linear_attn_mask(self, attention_mask, cache_position):
        # Qwen3.5 linear-attention mask path has tensor-value-based branches that
        # are compile-unfriendly under TensorCast tracing; return None in compile
        # mode to keep a stable graph and align with decode behavior.
        if torch.compiler.is_compiling():
            return None

        if cache_position is not None and hasattr(cache_position, "device") and cache_position.device.type == "meta":
            return attention_mask

        linear_attn_mask = attention_mask

        is_meta_tensor = (hasattr(cache_position, "is_meta") and cache_position.is_meta) or (
            attention_mask is not None and hasattr(attention_mask, "is_meta") and attention_mask.is_meta
        )

        if is_meta_tensor:
            return None

        try:
            if cache_position is None:
                cache_condition = False
            elif hasattr(cache_position, "has_previous_state"):
                cache_condition = cache_position.has_previous_state()
            else:
                cache_condition = cache_position[0] > 0 if cache_position.numel() > 0 else False
            mask_condition = (
                torch.all(attention_mask == 1).item()
                if attention_mask is not None and attention_mask.numel() > 0
                else False
            )

            if cache_condition or mask_condition:
                linear_attn_mask = None
        except RuntimeError:
            return None

        return linear_attn_mask

    def _patched_linear_attn_forward(
        self,
        hidden_states: torch.Tensor,
        cache_params=None,
        cache_position=None,
        attention_mask=None,
        **kwargs,
    ):
        local_num_k_heads, local_num_v_heads, qkvz_widths = local_gdn_layout(self)
        batch_size, seq_len, _ = hidden_states.shape
        has_previous_state = has_previous_linear_attention_state(
            cache_params,
            cache_position,
            self.layer_idx,
        )
        num_tokens = batch_size * seq_len
        use_recurrent = has_previous_state and (
            seq_len == 1 or is_recurrent_linear_attention_decode_batch(num_tokens, cache_position)
        )
        flatten_decode_batch = use_recurrent and seq_len != 1

        if attention_mask is not None:
            hidden_states = torch.ops.tensor_cast.linear_attn_apply_padding_mask(hidden_states, attention_mask)

        if hasattr(self, "in_proj_qkvz"):
            mixed_qkv, z = self.in_proj_qkvz(hidden_states).split(qkvz_widths, dim=-1)
        else:
            mixed_qkv = self.in_proj_qkv(hidden_states)
            z = self.in_proj_z(hidden_states)
        z = z.reshape(batch_size, seq_len, local_num_v_heads, self.head_v_dim)
        if hasattr(self, "in_proj_ba"):
            b, a = self.in_proj_ba(hidden_states).chunk(2, dim=-1)
        else:
            b = self.in_proj_b(hidden_states)
            a = self.in_proj_a(hidden_states)

        core_batch_size = batch_size
        core_seq_len = seq_len
        if flatten_decode_batch:
            core_batch_size = batch_size * seq_len
            core_seq_len = 1
            mixed_qkv = mixed_qkv.reshape(core_batch_size, core_seq_len, -1)
            z = z.reshape(core_batch_size, core_seq_len, local_num_v_heads, self.head_v_dim)
            b = b.reshape(core_batch_size, core_seq_len, -1)
            a = a.reshape(core_batch_size, core_seq_len, -1)

        mixed_qkv = mixed_qkv.transpose(1, 2)
        if use_recurrent:
            if seq_len == 1:
                # A stale verification window can have the same token count as this draft step.
                query_lens = [1] * batch_size
                save_states = False
            else:
                lengths = getattr(cache_position, "tensor_cast_query_lens", None)
                query_lens = list(lengths) if lengths and sum(lengths) == num_tokens and min(lengths) > 0 else None
                drafts = getattr(cache_position, "tensor_cast_num_mtp_tokens", 0) or 0
                save_states = drafts > 0 and any(n > 1 for n in (query_lens or ()))
            mixed_qkv = torch.ops.tensor_cast.linear_attn_causal_conv_update(
                mixed_qkv, self.conv_kernel_size, query_lens, save_states
            )
        else:
            mixed_qkv = torch.ops.tensor_cast.linear_attn_causal_conv(mixed_qkv, self.conv_kernel_size)
        mixed_qkv = mixed_qkv.transpose(1, 2)

        key_dim = local_num_k_heads * self.head_k_dim
        value_dim = local_num_v_heads * self.head_v_dim
        query, key, value = torch.split(mixed_qkv, [key_dim, key_dim, value_dim], dim=-1)
        query = query.reshape(core_batch_size, core_seq_len, local_num_k_heads, self.head_k_dim)
        key = key.reshape(core_batch_size, core_seq_len, local_num_k_heads, self.head_k_dim)
        value = value.reshape(core_batch_size, core_seq_len, local_num_v_heads, self.head_v_dim)

        query, key, beta, g = torch.ops.tensor_cast.linear_attn_fused_gdn_gating(
            query,
            key,
            b,
            a,
            self.A_log,
            self.dt_bias,
            local_num_v_heads,
        )

        # Model the Ascend path that normalizes Q/K before the delta rule.
        if use_recurrent:
            core_attn_out = torch.ops.tensor_cast.linear_attn_recurrent_gated_delta_rule(
                query, key, value, beta, g, 1, 1, query_lens, save_states, separate_qk_norm=True
            )
        else:
            chunk_size = kwargs.get("chunk_size", 64)
            state_read_passes = 1 if has_previous_state else 0
            state_write_passes = 1
            core_attn_out, _ = torch.ops.tensor_cast.linear_attn_chunk_gated_delta_rule(
                query,
                key,
                value,
                beta,
                g,
                chunk_size,
                state_read_passes,
                state_write_passes,
                separate_qk_norm=True,
            )

        norm_weight = getattr(self.norm, "weight", None)
        core_attn_out = torch.ops.tensor_cast.linear_attn_gated_rmsnorm(
            core_attn_out,
            z,
            norm_weight,
            self.layer_norm_epsilon,
        )
        if flatten_decode_batch:
            core_attn_out = core_attn_out.reshape(batch_size, seq_len, local_num_v_heads, self.head_v_dim)
        core_attn_out = core_attn_out.reshape(batch_size * seq_len, -1)
        output = self.out_proj(core_attn_out)
        return output.reshape(batch_size, seq_len, -1)

    def _patched_decoder_layer_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        cache_position = kwargs.get("cache_position")

        layer_type = _get_qwen3_5_layer_type(self)
        if layer_type == "linear_attention":
            hidden_states = self.linear_attn(
                cache_params=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
                hidden_states=hidden_states,
            )
        elif layer_type == "full_attention":
            hidden_states, _ = self.self_attn(
                position_ids=position_ids,
                past_key_values=past_key_values,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                hidden_states=hidden_states,
                **kwargs,
            )
        else:
            raise ValueError(f"Unknown layer_type: {layer_type}")

        post_attention_norm = self.post_attention_layernorm
        if isinstance(post_attention_norm, GemmaRMSNormFusedWrapper):
            # vLLM fuses the residual add with the following RMSNorm into
            # AddRmsNormBias; model that as one add_rms_norm2 op instead of a
            # standalone add followed by a decomposed normalization.
            hidden_states, residual = post_attention_norm(hidden_states, residual)
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = post_attention_norm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if isinstance(hidden_states, tuple):
            hidden_states, _ = hidden_states
        return residual + hidden_states

    target_classes = [Qwen3_5Model, Qwen3_5MoeModel]
    original_methods = {cls: cls.get_placeholder_mask for cls in target_classes}

    def _patched_get_placeholder_mask(self, *args, **kwargs):
        # In meta/simulation runs, HF strict image_features-vs-token-count checks
        # can fail even when we only need shape simulation; skip this check.
        kwargs["image_features"] = None
        return original_methods[type(self)](self, *args, **kwargs)

    def _patched_mlp_forward(self, x):
        # vLLM computes SiLU(gate) * up inside a single SwiGlu kernel; without
        # the fusion the graph charges a separate silu plus a full-tensor mul.
        if hasattr(self, "gate_up_proj"):
            gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        else:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
        if getattr(getattr(self, "config", None), "hidden_act", "silu") in ("silu", "swish"):
            hidden_states = torch.ops.tensor_cast.swiglu(gate, up)
        else:
            hidden_states = self.act_fn(gate) * up
        return self.down_proj(hidden_states)

    # Model-specific monkey patches required for TensorCast simulation:
    # - linear attention op routing and mask behavior for compile stability
    # - VL placeholder-mask relaxation for meta execution
    # - fused SwiGLU activation for the dense MLP
    Qwen3_5TextModel._update_linear_attn_mask = _patched_update_linear_attn_mask
    Qwen3_5MoeTextModel._update_linear_attn_mask = _patched_update_linear_attn_mask
    Qwen3_5GatedDeltaNet.forward = _patched_linear_attn_forward
    Qwen3_5MoeGatedDeltaNet.forward = _patched_linear_attn_forward
    Qwen3_5DecoderLayer.forward = _patched_decoder_layer_forward
    Qwen3_5MoeDecoderLayer.forward = _patched_decoder_layer_forward
    for cls in target_classes:
        cls.get_placeholder_mask = _patched_get_placeholder_mask

    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP

    Qwen3_5MLP.forward = _patched_mlp_forward

    _set_qwen3_5_linear_attn_tp_size(model)
    _fuse_qwen3_5_rmsnorm_modules(model)


register_model_profile(
    ModelProfile(
        model_type="qwen3_5_moe",
        moe_module_name="Qwen3_5MoeSparseMoeBlock",
        moe_gate_returns_raw_logits=False,
        moe_num_experts_key=["text_config", "num_experts"],
        moe_field_names_override=MoEFieldNames(
            shared_experts="shared_expert",
            shared_experts_gate="shared_expert_gate",
        ),
        mtp_block_module_name="Qwen3_5MoeDecoderLayer",
        model_family="qwen3_5",
        patch_method=patch_qwen3_5_and_3_8_decoders,
        post_shard_method=pack_qwen_projections,
        **QWEN3_5_VISUAL_CONFIG,
    )
)
