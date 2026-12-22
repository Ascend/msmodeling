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

import json
import re
from pathlib import Path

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
from ...utils import DTYPE_FP8, pattern_match
from .datatypes import linear_name, QuantizeAttentionAction, QuantizeLinearAction, MX_QUANT_TYPES, MXFP8_GROUP_SIZE


def create_linear_quant_config(quantize_linear_action: QuantizeLinearAction, **kwargs):
    # TODO: support per-channel/per-group setting
    # TODO: support asymmetric quant setting

    if quantize_linear_action in ("W8A16_STATIC", "W8A16_DYNAMIC"):
        quant_type = LinearQuantType.W8A16
    elif quantize_linear_action in ("W8A8_STATIC", "W8A8_DYNAMIC"):
        quant_type = LinearQuantType.W8A8
    elif quantize_linear_action == "FP8":
        quant_type = LinearQuantType.FP8
        kwargs.setdefault("dynamic_quant_out_dtype", DTYPE_FP8)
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


def _uses_per_sample(model_type: str | None, action: QuantizeLinearAction) -> bool:
    return model_type in _PER_SAMPLE_NON_EXPERT_MODELS and action == QuantizeLinearAction.W8A8_DYNAMIC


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
    if _uses_per_sample(model_type, quantize_linear_action):
        result.setdefault("dynamic_quant_granularity", QuantGranularity.PER_SAMPLE)
    return result


def create_quant_config(
    quantize_linear_action: QuantizeLinearAction = QuantizeLinearAction.DISABLED,
    quantize_non_expert_linear_action: QuantizeLinearAction = QuantizeLinearAction.DISABLED,
    quantize_lmhead: bool = False,
    quantize_attention_action: QuantizeAttentionAction = QuantizeAttentionAction.DISABLED,
    model_type: str | None = None,
    *,
    linear_overrides: dict[str, str] | None = None,
    from_description: bool = False,
    num_mtp_layers: int = 0,
    **kwargs,
):
    quant_config = QuantConfig()

    # Register the non-expert override BEFORE the broad patterns. get_quant_config()
    # returns the first matching wildcard in insertion order, so non-expert-specific
    # patterns must come first to override the broad action for those modules
    # (e.g. ``--quantize-linear-action W4A4_MXFP`` for experts + non-expert FP8).
    if quantize_non_expert_linear_action != QuantizeLinearAction.DISABLED:
        effective_non_expert_action = quantize_non_expert_linear_action
    elif _uses_per_sample(model_type, quantize_linear_action):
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

    if linear_overrides:
        _set_linear_overrides(
            quant_config,
            linear_overrides,
            model_type,
            is_description=from_description,
            num_mtp_layers=num_mtp_layers,
            **kwargs,
        )
    return quant_config


_WEIGHT_NAME = re.compile(r"[A-Za-z_]\w*(?:\.(?:[A-Za-z_]\w*|\d+))*\.weight")
_DESCRIPTION_LAYER = re.compile(
    r"(?:layers|mtp)\.\d+\.(?:(?:attn|self_attn|linear_attn|ffn|mlp|block_sparse_moe)\..+"
    r"|eh_proj|mlp_res_proj|self_attention_res_proj)"
)
_LAYER_PATH = re.compile(r"layers\.(\d+)\.(.+)")
_ACTION_ALIASES = {
    **QuantizeLinearAction.CLI_ALIASES,
    "FLOAT": "DISABLED",
    "W4A4_MXFP4": "W4A4_MXFP",
    "W8A8_MXFP8": "W8A8_MXFP",
}
_V4_TYPES = {"deepseek_v4", "deepseek_v41", "deepseek_v41_text"}
# These V4-family weights belong to routing or normalization, not quantizable linears.
_V4_NON_LINEAR_WEIGHTS = {
    "mlp.gate",
    "self_attn.q_norm",
    "self_attn.kv_norm",
    "self_attn.compressor.norm",
    "self_attn.indexer.compressor.norm",
}
# V4 has no standalone compressor projections. V4.1 passes Linear weights directly to CSA2.
_V4_COMPRESSOR_WEIGHTS = {
    "self_attn.compressor.wkv",
    "self_attn.compressor.wgate",
    "self_attn.indexer.compressor.wkv",
    "self_attn.indexer.compressor.wgate",
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate quantization JSON key: {key}")
        result[key] = value
    return result


def load_quantization_json(path: str, *, enable_mtp: bool = False) -> tuple[dict[str, str], bool]:
    """Read an exact weight map or extract text decoder weights from a checkpoint description."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        document = json.load(stream, object_pairs_hook=_unique_object)
    if not isinstance(document, dict):
        raise ValueError("Quantization JSON must be an object mapping weight names to actions")
    overrides = {}
    is_description = "model_quant_type" in document
    for name, action in document.items():
        if is_description and not name.endswith(".weight"):
            continue
        normalized = linear_name(name)
        if is_description and normalized not in {"head", "lm_head"} and not _DESCRIPTION_LAYER.fullmatch(normalized):
            continue
        if not enable_mtp and normalized.startswith("mtp."):
            if not is_description:
                raise ValueError(f"Quantization JSON target {name} requires MTP to be enabled")
            continue
        if not _WEIGHT_NAME.fullmatch(name):
            raise ValueError(f"Quantization target must be an exact parameter name ending in .weight: {name}")
        normalized_action = _ACTION_ALIASES.get(action, action) if isinstance(action, str) else None
        if normalized_action not in QuantizeLinearAction.__members__ or normalized_action == "W4A8_MXFP":
            raise ValueError(f"Unsupported quantization action for {name}: {action!r}")
        overrides[name] = normalized_action
    if is_description and not overrides:
        raise ValueError("Quantization description contains no supported text weight entries")
    if is_description and QuantizeLinearAction.W8A8_MXFP in overrides.values():
        group_size = document.get("group_size")
        if group_size not in (None, 0, MXFP8_GROUP_SIZE):
            raise ValueError(
                f"MXFP8 quantization description group_size must be {MXFP8_GROUP_SIZE}, got {group_size!r}"
            )
    return overrides, is_description


def _glm_mtp_layers(overrides: dict[str, str]) -> dict[int, int]:
    """GLM descriptions append MTP decoder layers after the backbone using eh_proj markers."""
    layer_ids = set()
    for source in overrides:
        if source.endswith(".eh_proj.weight") and (match := _LAYER_PATH.fullmatch(linear_name(source))):
            layer_ids.add(int(match[1]))
    return {layer: index for index, layer in enumerate(sorted(layer_ids))}


def _set_linear_overrides(
    quant_config: QuantConfig,
    overrides: dict[str, str],
    model_type: str | None,
    *,
    is_description: bool,
    num_mtp_layers: int,
    **kwargs,
) -> None:
    quant_config.linear_overrides_from_description = is_description
    glm_mtp_layers = _glm_mtp_layers(overrides) if is_description and model_type == "glm_moe_dsa" else {}
    is_v4_family = model_type in _V4_TYPES
    recipes = {}
    for source, action in overrides.items():
        name = linear_name(source, model_type)
        if glm_mtp_layers and (match := _LAYER_PATH.fullmatch(name)) is not None:
            draft_index = glm_mtp_layers.get(int(match[1]))
            if draft_index is not None:
                suffix = "linear_proj" if match[2] == "eh_proj" else match[2]
                name = f"mtp.{draft_index}.{suffix}"
        if is_description and name.startswith("mtp.") and int(name.split(".", 2)[1]) >= num_mtp_layers:
            continue
        layer_path = name.split(".", 2)[-1]
        fixed_weight = is_v4_family and layer_path in _V4_NON_LINEAR_WEIGHTS
        if fixed_weight or (is_v4_family and layer_path in _V4_COMPRESSOR_WEIGHTS):
            if action != QuantizeLinearAction.DISABLED:
                raise ValueError(f"Quantization JSON target {source} is handled by the model and cannot be quantized")
            if is_description and fixed_weight:
                continue
        if name in quant_config.linear_overrides:
            raise ValueError(f"Multiple quantization JSON names resolve to {name}: {source}")
        per_sample = _uses_per_sample(model_type, action) and pattern_match(name, _NON_EXPERT_LINEAR_PATTERNS)
        key = (action, per_sample)
        if key not in recipes:
            recipe_kwargs = _non_expert_quant_kwargs(model_type if per_sample else None, action, kwargs)
            recipes[key] = (
                None if action == QuantizeLinearAction.DISABLED else create_linear_quant_config(action, **recipe_kwargs)
            )
        quant_config.linear_overrides[name] = recipes[key]
    if is_description and not quant_config.linear_overrides:
        raise ValueError("Quantization description contains no enabled Linear weight entries")
