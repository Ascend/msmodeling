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

# _*_coding:utf-8_*_
"""
config of quantization
"""

import torch

from ...model_config import (
    AttentionQuantConfig,
    LinearQuantConfig,
    MultiheadLatentAttentionQuantConfig,
    QuantConfig,
)
from ...quantize_utils import (
    get_attention_quant_type,
    LinearQuantType,
    QuantGranularity,
)
from .datatypes import QuantizeAttentionAction, QuantizeLinearAction, MX_QUANT_TYPES, MXFP8_GROUP_SIZE


def create_linear_quant_config(quantize_linear_action: QuantizeLinearAction, **kwargs):
    # TODO: support per-channel/per-group setting
    # TODO: support asymmetric quant setting

    if quantize_linear_action in ("W8A16_STATIC", "W8A16_DYNAMIC"):
        quant_type = LinearQuantType.W8A16
    elif quantize_linear_action in ("W8A8_STATIC", "W8A8_DYNAMIC"):
        quant_type = LinearQuantType.W8A8
    elif quantize_linear_action == "FP8":
        quant_type = LinearQuantType.FP8
    elif quantize_linear_action == "HIF8":
        quant_type = LinearQuantType.HIF8
    elif quantize_linear_action == "W4A4_MXFP":
        quant_type = LinearQuantType.MXFP4
        if "weight_group_size" not in kwargs:
            raise ValueError("weight_group_size must be provided for W4A4_MXFP quantization")
    elif quantize_linear_action in ("W8A8_MXFP", "W4A8_MXFP"):
        quant_type = LinearQuantType.MXFP8 if quantize_linear_action == "W8A8_MXFP" else LinearQuantType.W4A8_MXFP
        kwargs.setdefault("weight_group_size", MXFP8_GROUP_SIZE)
        kwargs.setdefault("weight_quant_granularity", QuantGranularity.PER_GROUP)
    elif quantize_linear_action in ("W4A8_STATIC", "W4A8_DYNAMIC"):
        quant_type = LinearQuantType.W4A8
    else:
        raise ValueError(f"Unsupported quantization action {quantize_linear_action}")

    config_args = {
        "quant_type": quant_type,
    }

    if "weight_scale" not in kwargs and quant_type not in (*MX_QUANT_TYPES, LinearQuantType.HIF8):
        # MX block scales are created during layer initialization.
        config_args["weight_scale"] = torch.tensor(1.0)

    if quantize_linear_action in ("W8A16_STATIC", "W8A8_STATIC", "W4A8_STATIC"):
        config_args["activation_scale"] = torch.tensor(1.0)
    config_args.update(kwargs)
    return LinearQuantConfig(**config_args)


def create_attention_quant_config(quantize_attention_action: QuantizeAttentionAction):
    if quantize_attention_action in (QuantizeAttentionAction.MXFP8, QuantizeAttentionAction.MXFP4):
        return AttentionQuantConfig(quant_type=get_attention_quant_type(quantize_attention_action))
    if quantize_attention_action == QuantizeAttentionAction.HIF8:
        # Static per-layer scale shared by K/V. Q/probability and MLA projection
        # weights are deliberately not quantized by this storage-only recipe.
        return MultiheadLatentAttentionQuantConfig(quant_type=get_attention_quant_type(quantize_attention_action))
    # default to symmetric quant with dummy scales
    # for simplicity, we use MLA quant config for both MLA and regular attention
    return MultiheadLatentAttentionQuantConfig(
        quant_type=get_attention_quant_type(quantize_attention_action),
        query_scale=torch.tensor(1.0),
        kv_scale=torch.tensor(1.0),
        attention_prob_scale=torch.tensor(1.0),
        kv_projected_scale=torch.tensor(1.0),
        qk_scale=torch.tensor(1.0),
        v_scale=torch.tensor(1.0),
        out_scale=torch.tensor(1.0),
    )


# MXFP4-only weight-group kwargs. They must never leak into a non-MXFP4 config:
# LinearQuantConfig.__post_init__ would otherwise promote the activation
# granularity to PER_GROUP (e.g. turning FP8 non-expert layers into per-group dynamic).
_MXFP4_ONLY_KWARGS = ("weight_group_size", "weight_quant_granularity")

# Non-expert linear layers: attention projections, dense MLP,
# and shared experts across the model families TensorCast supports. Routed MoE
# experts (``*.experts.<id>.*``) are intentionally excluded so they keep the
# broad ``--quantize-linear-action`` quant type.
_NON_EXPERT_LINEAR_PATTERNS = (
    "*.self_attn.*",
    "*.attn.qkv",
    "*.attn.proj",
    "*.mlp.gate_proj",
    "*.mlp.up_proj",
    "*.mlp.down_proj",
    # DeepSeek-style shared experts: ``...mlp.shared_experts.{gate,up,down}_proj``.
    "*.mlp.shared_experts.gate_proj",
    "*.mlp.shared_experts.up_proj",
    "*.mlp.shared_experts.down_proj",
    # Other shared-expert layouts (per-expert indexed / fused MoE wrappers).
    "*.shared_expert.*.gate_proj",
    "*.shared_expert.*.up_proj",
    "*.shared_expert.*.down_proj",
    "*.mlp.fused_moe.shared_experts.gate_proj",
    "*.mlp.fused_moe.shared_experts.up_proj",
    "*.mlp.fused_moe.shared_experts.down_proj",
)

# Broad patterns cover every linear (including routed experts). ``default_dit``
# is the DiT fallback (see replace_with_quant_modules default_config_name).
_BROAD_LINEAR_PATTERNS = ("layers.*", "*.layers.*", "default_dit")
_LMHEAD_MODULE_NAME = "lm_head"
_LMHEAD_PATTERNS = (_LMHEAD_MODULE_NAME, f"*.{_LMHEAD_MODULE_NAME}")

# This policy is applied while constructing QuantConfig, rather than in a
# ModelProfile post-resolver, because ``PER_TENSOR`` is both the public default
# and a valid explicit user override.  After construction those two cases are
# indistinguishable; ``setdefault`` here preserves an explicit override.
_PER_SAMPLE_NON_EXPERT_MODELS = {"deepseek_v4"}


def _filter_action_kwargs(action: QuantizeLinearAction, kwargs: dict) -> dict:
    """Strip MX weight-group kwargs when the target action is not an MX action.

    W4A4_MXFP / W4A8_MXFP / W8A8_MXFP all consume the block-scaled weight
    kwargs, so an explicitly passed group size reaches their validation
    instead of being dropped here.
    """
    if action in (
        QuantizeLinearAction.W4A4_MXFP,
        QuantizeLinearAction.W4A8_MXFP,
        QuantizeLinearAction.W8A8_MXFP,
    ):
        return kwargs
    return {key: value for key, value in kwargs.items() if key not in _MXFP4_ONLY_KWARGS}


def _set_linear_patterns(quant_config: QuantConfig, patterns, quantize_linear_action: QuantizeLinearAction, **kwargs):
    linear_config = create_linear_quant_config(quantize_linear_action, **kwargs)
    for pattern in patterns:
        quant_config.linear_configs[pattern] = linear_config


def _non_expert_quant_kwargs(
    model_type: str | None,
    quantize_linear_action: QuantizeLinearAction,
    kwargs: dict,
) -> dict:
    """Return model-specific activation quantization settings for non-expert linears."""
    result = _filter_action_kwargs(quantize_linear_action, kwargs)
    if model_type in _PER_SAMPLE_NON_EXPERT_MODELS and quantize_linear_action == QuantizeLinearAction.W8A8_DYNAMIC:
        result.setdefault("dynamic_quant_granularity", QuantGranularity.PER_SAMPLE)
    return result


def create_quant_config(
    quantize_linear_action: QuantizeLinearAction = QuantizeLinearAction.DISABLED,
    quantize_non_expert_linear_action: QuantizeLinearAction = QuantizeLinearAction.DISABLED,
    quantize_lmhead: bool = False,
    quantize_attention_action: QuantizeAttentionAction = QuantizeAttentionAction.DISABLED,
    model_type: str | None = None,
    **kwargs,
):
    quant_config = QuantConfig()

    # Register the non-expert override BEFORE the broad patterns. get_quant_config()
    # returns the first matching wildcard in insertion order, so non-expert-specific
    # patterns must come first to override the broad action for those modules
    # (e.g. ``--quantize-linear-action W4A4_MXFP`` for experts + non-expert FP8).
    if quantize_non_expert_linear_action != QuantizeLinearAction.DISABLED:
        effective_non_expert_action = quantize_non_expert_linear_action
    elif model_type in _PER_SAMPLE_NON_EXPERT_MODELS and quantize_linear_action == QuantizeLinearAction.W8A8_DYNAMIC:
        effective_non_expert_action = quantize_linear_action
    else:
        effective_non_expert_action = QuantizeLinearAction.DISABLED

    if effective_non_expert_action != QuantizeLinearAction.DISABLED:
        _set_linear_patterns(
            quant_config,
            _NON_EXPERT_LINEAR_PATTERNS,
            effective_non_expert_action,
            **_non_expert_quant_kwargs(model_type, effective_non_expert_action, kwargs),
        )

    if quantize_linear_action != QuantizeLinearAction.DISABLED:
        broad_kwargs = _filter_action_kwargs(quantize_linear_action, kwargs)
        _set_linear_patterns(quant_config, _BROAD_LINEAR_PATTERNS, quantize_linear_action, **broad_kwargs)
        if quantize_lmhead:
            # The explicit option must override QuantConfig's default LM Head exclusion.
            quant_config.modules_to_not_convert = [
                name for name in quant_config.modules_to_not_convert if name != _LMHEAD_MODULE_NAME
            ]
            _set_linear_patterns(quant_config, _LMHEAD_PATTERNS, quantize_linear_action, **broad_kwargs)

    if quantize_attention_action != QuantizeAttentionAction.DISABLED:
        # default to symmetric quant with dummy scales
        quant_config.attention_configs[-1] = create_attention_quant_config(quantize_attention_action)

    return quant_config
