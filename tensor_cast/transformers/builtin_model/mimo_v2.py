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

"""Config-only simulation of XiaomiMiMo/MiMo-V2.5-Pro."""

import logging
from math import isfinite

from transformers import AutoConfig, AutoModel

from ...quantize_utils import AttentionQuantType, LinearQuantType
from ...utils import DTYPE_FP8
from ..custom_model_registry import ModelProfile, register_model_profile
from .mimo_v2_flash import _patch_mimo_v2_attention, MiMoV2FlashConfig, MiMoV2Model


logger = logging.getLogger(__name__)


class MiMoV2Config(MiMoV2FlashConfig):
    model_type = "mimo_v2"
    # The shared MTP predictor reads this under its standard HF name.
    attribute_map = {**MiMoV2FlashConfig.attribute_map, "rms_norm_eps": "layernorm_epsilon"}

    def _positive_int(self, name):
        value = getattr(self, name, None)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"MiMo V2.5 Pro requires a positive integer {name}, got {value!r}")
        return value

    def _validate_scales(self):
        for name in (
            "attention_value_scale",
            "partial_rotary_factor",
            "rope_theta",
            "swa_rope_theta",
            "routed_scaling_factor",
        ):
            value = getattr(self, name, None)
            # A null routing multiplier is explicitly interpreted as one by MiMoV2MoEGate.
            if name == "routed_scaling_factor" and hasattr(self, name) and value is None:
                continue
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"MiMo V2.5 Pro requires a finite positive {name}, got {value!r}")

    def _validate_attention(self):
        if self.partial_rotary_factor > 1:
            raise ValueError(f"partial_rotary_factor must be at most 1, got {self.partial_rotary_factor}")
        window = self._positive_int("sliding_window")
        if hasattr(self, "sliding_window_size") and self._positive_int("sliding_window_size") != window:
            raise ValueError(f"sliding_window_size={self.sliding_window_size} must match sliding_window={window}")
        for prefix in ("", "swa_"):
            heads = self._positive_int(prefix + "num_attention_heads")
            kv_heads = self._positive_int(prefix + "num_key_value_heads")
            if heads % kv_heads:
                raise ValueError(
                    f"{prefix}num_attention_heads={heads} must be divisible by {prefix}num_key_value_heads={kv_heads}"
                )
            self._positive_int(prefix + "v_head_dim")
            width = self._positive_int(prefix + "head_dim")
            dim = int(width * self.partial_rotary_factor)
            if not dim or dim % 2:
                raise ValueError(
                    f"partial_rotary_factor={self.partial_rotary_factor} must produce a positive even rotary "
                    f"dimension within {prefix}head_dim={width}"
                )
        # The shared MiMo module allocates one sink per global query head.
        if self.add_swa_attention_sink_bias and self.swa_num_attention_heads != self.num_attention_heads:
            raise ValueError("With sliding attention sinks, swa_num_attention_heads must equal num_attention_heads")

    def _validate_router(self):
        for name, expected in (("scoring_func", "sigmoid"), ("topk_method", "noaux_tc")):
            actual = getattr(self, name, None)
            if actual != expected:
                raise ValueError(f"MiMo V2.5 Pro requires {name}={expected}, got {actual!r}")
        if getattr(self, "n_shared_experts", None):
            raise ValueError(f"MiMo V2.5 Pro does not support n_shared_experts={self.n_shared_experts}")
        experts = self._positive_int("n_routed_experts")
        groups = self._positive_int("n_group")
        selected = self._positive_int("topk_group")
        top_k = self._positive_int("num_experts_per_tok")
        # MiMoV2MoEGate sums the two largest scores in each equal-sized group.
        per_group, remainder = divmod(experts, groups)
        if remainder or per_group < 2:
            raise ValueError(
                f"n_group={groups} must split n_routed_experts={experts} evenly with at least two per group"
            )
        if selected > groups:
            raise ValueError(f"topk_group={selected} exceeds n_group={groups}")
        if top_k > per_group * selected:
            raise ValueError(f"num_experts_per_tok={top_k} exceeds the {per_group * selected} selectable experts")

    def _validate_checkpoint(self):
        native = getattr(self, "quantization_config", None)
        if native is None:
            return
        if not isinstance(native, dict) or native.get("quant_method") != "fp8":
            raise ValueError("MiMo V2.5 Pro expects FP8 quantization_config or an unquantized config")
        ignored = native.get("ignored_layers")
        if not isinstance(ignored, list) or not ignored or not all(isinstance(name, str) for name in ignored):
            raise ValueError("MiMo V2.5 Pro FP8 ignored_layers must be a non-empty list of module names")
        expected = {f"model.layers.{i}.self_attn.o_proj" for i in range(self.num_hidden_layers)}
        # The release also lists a decoder outside the simulated text layers.
        actual = set(ignored) - {"model.decoder.self_attn.o_proj"}
        if actual != expected:
            raise ValueError(
                f"Unsupported FP8 ignored_layers: extra={sorted(actual - expected)}, missing={sorted(expected - actual)}"
            )

    def validate_pro(self, options):
        for name in ("num_hidden_layers", "hidden_size", "intermediate_size", "moe_intermediate_size"):
            self._positive_int(name)
        for name in ("attention_bias", "add_swa_attention_sink_bias", "add_full_attention_sink_bias", "norm_topk_prob"):
            if not isinstance(getattr(self, name, None), bool):
                raise ValueError(f"MiMo V2.5 Pro requires a boolean {name}")
        # model_mtp.safetensors contains three distinct prediction layers.
        if type(options.num_mtp_tokens) is not int or not 0 <= options.num_mtp_tokens <= 3:
            raise ValueError("MiMo V2.5 Pro supports 0 to 3 MTP layers")
        if options.dcp_size > 1 or options.pcp_size > 1:
            raise ValueError("MiMo V2.5 Pro attention does not implement DCP or PCP communication")
        if options.num_hidden_layers_override and not 0 < options.num_hidden_layers_override <= self.num_hidden_layers:
            raise ValueError("MiMo V2.5 Pro can only simulate a prefix of the configured layers")

        # The checkpoint packs Q/K/V. Keep them logical for the existing TP plan
        # and let MergeLinearPass coalesce compatible projections during compilation.
        layout = getattr(self, "attention_projection_layout", None)
        if layout != "fused_qkv":
            raise ValueError(f"MiMo V2.5 Pro expects attention_projection_layout=fused_qkv, got {layout!r}")
        for name in ("hybrid_layer_pattern", "moe_layer_freq"):
            pattern = getattr(self, name, None)
            if (
                not isinstance(pattern, list)
                or len(pattern) != self.num_hidden_layers
                or any(type(x) is not int or x not in (0, 1) for x in pattern)
            ):
                raise ValueError(f"MiMo V2.5 Pro requires one 0 or 1 per layer in {name}")
        self._validate_scales()
        self._validate_attention()
        self._validate_router()
        self._validate_checkpoint()


class MiMoV2ProModel(MiMoV2Model):
    config_class = MiMoV2Config


def _share_mtp_modules(model):
    if model.model_config.mtp_config is None:
        return
    from ...layers.dflash import resolve_target_embed_and_lm_head

    # TP and quantization may replace both modules. Share their final versions
    # so that the draft uses the same vocabulary shards without a second copy.
    wrapper = model._inner
    wrapper.mtp.embed_tokens, wrapper.mtp.lm_head = resolve_target_embed_and_lm_head(model)
    wrapper.rotary_emb = model.unwrap().swa_rotary_emb


def _resolve_quant_config(quant_config, hf_config):
    for cfg in quant_config.attention_configs.values():
        if cfg is not None and cfg.quant_type not in (AttentionQuantType.INT8, AttentionQuantType.FP8):
            raise ValueError(f"MiMo V2.5 Pro packed KV cache does not support {cfg.quant_type.name}")
    # Checkpoint metadata describes the stored weights. QuantConfig owns simulation
    # precision, including explicit FLOAT overrides and disabled quantization.
    native = getattr(hf_config, "quantization_config", None) or {}
    if isinstance(native, dict) and native.get("quant_method") == "fp8":
        for rules in (quant_config.linear_configs, quant_config.linear_overrides):
            if any(cfg is not None and cfg.quant_type == LinearQuantType.FP8 for cfg in rules.values()):
                logger.warning(
                    "MiMo V2.5 Pro linear FP8 simulates %s with scalar scales. Checkpoint format %s, "
                    "weight_block_size=%s and ignored_layers are not applied. Use FLOAT JSON overrides "
                    "for projections that should stay unquantized.",
                    DTYPE_FP8,
                    native.get("fmt"),
                    native.get("weight_block_size"),
                )
                break
    return quant_config


def _route(gate, hidden_states, top_k, input_ids, moe_layer_idx, **kwargs):
    # EP flattens local tokens. The existing MiMo gate expects [batch, sequence, hidden].
    return gate(hidden_states.unsqueeze(0) if hidden_states.ndim == 2 else hidden_states)


AutoConfig.register(MiMoV2Config.model_type, MiMoV2Config)
AutoModel.register(MiMoV2Config, MiMoV2ProModel)
register_model_profile(
    ModelProfile(
        model_type=MiMoV2Config.model_type,
        # The builtin already provides a ModuleList of distinct experts.
        custom_expert_module_type=None,
        moe_module_name="MiMoV2MoE",
        moe_num_experts_key="n_routed_experts",
        patch_method=_patch_mimo_v2_attention,
        mtp_block_module_name="MiMoV2DecoderLayer",
        post_shard_method=_share_mtp_modules,
        moe_gate_router=_route,
        quant_config_resolver=_resolve_quant_config,
    )
)
