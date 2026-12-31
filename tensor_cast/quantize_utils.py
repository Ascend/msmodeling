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
import fnmatch
from enum import auto, Enum
from typing import Callable, Optional

import torch
import torch.nn as nn

from .core.quantization.datatypes import (
    linear_name,
    QuantizeAttentionAction,
    LinearQuantType as LinearQuantType,
    MX_QUANT_TYPES as MX_QUANT_TYPES,
    MXFP8_GROUP_SIZE as MXFP8_GROUP_SIZE,
)
from .utils import DTYPE_FP4, DTYPE_FP8, HIF8_STORAGE_DTYPE, pattern_match


def quant_type_to_dynamic_quant_dtype(
    quant_type: LinearQuantType,
) -> Optional[torch.dtype]:
    if quant_type in (LinearQuantType.W8A8, LinearQuantType.W4A8):
        return torch.int8
    elif quant_type == LinearQuantType.FP8:
        return DTYPE_FP8
    elif quant_type == LinearQuantType.HIF8:
        return HIF8_STORAGE_DTYPE
    elif quant_type == LinearQuantType.MXFP4:
        return DTYPE_FP4
    elif quant_type in (LinearQuantType.MXFP8, LinearQuantType.W4A8_MXFP):
        return torch.float8_e4m3fn
    elif quant_type == LinearQuantType.W8A16:
        return None
    else:
        raise ValueError(f"Unsupported quant_type for dynamic quant: {quant_type}")


def quant_type_to_weight_dtype(quant_type: LinearQuantType) -> torch.dtype:
    if quant_type == LinearQuantType.HIF8:
        return HIF8_STORAGE_DTYPE
    if quant_type in (
        LinearQuantType.W8A8,
        LinearQuantType.W4A8,
        LinearQuantType.W8A16,
    ):
        return torch.int8
    elif quant_type == LinearQuantType.FP8:
        return DTYPE_FP8
    elif quant_type in (LinearQuantType.MXFP4, LinearQuantType.W4A8_MXFP):
        return DTYPE_FP4
    elif quant_type == LinearQuantType.MXFP8:
        return torch.float8_e4m3fn
    else:
        raise ValueError(f"Unsupported quant_type for weight quant: {quant_type}")


class AttentionQuantType(Enum):
    INT8 = auto()
    FP8 = auto()
    HIF8 = auto()
    MXFP8 = auto()
    MXFP4 = auto()


def get_attention_quant_type(action: QuantizeAttentionAction) -> AttentionQuantType:
    action_name = getattr(action, "name", action)
    if not isinstance(action_name, str):
        raise ValueError(f"Unsupported quantization action: {action!r}.")
    try:
        return getattr(AttentionQuantType, action_name)
    except AttributeError:
        raise ValueError(
            f"Unsupported quantization action: {action}. Ensure '{action_name}' is defined in AttentionQuantType."
        ) from None


_QUANT_TYPE_TO_TORCH_DTYPE_MAP = {
    AttentionQuantType.INT8: torch.int8,
    AttentionQuantType.FP8: torch.float8_e4m3fn,
    AttentionQuantType.HIF8: torch.uint8,  # Storage only; dedicated KV ops compute in BF16.
    AttentionQuantType.MXFP8: torch.float8_e4m3fn,
    AttentionQuantType.MXFP4: DTYPE_FP4,
}


def get_torch_dtype_from_quant_type(quant_type: AttentionQuantType) -> torch.dtype:
    if quant_type not in _QUANT_TYPE_TO_TORCH_DTYPE_MAP:
        raise ValueError(
            f"Unsupported attention quant type: {quant_type}. "
            f"Supported types: {list(_QUANT_TYPE_TO_TORCH_DTYPE_MAP.keys())}"
        )
    return _QUANT_TYPE_TO_TORCH_DTYPE_MAP[quant_type]


def get_torch_quant_type(action: QuantizeAttentionAction) -> AttentionQuantType:
    action_name = getattr(action, "name", action)
    if not isinstance(action_name, str):
        raise ValueError(f"Unsupported quantization action: {action!r}.")
    try:
        return getattr(AttentionQuantType, action_name)
    except AttributeError:
        raise ValueError(
            f"Unsupported quantization action: {action}. Ensure '{action_name}' is defined in AttentionQuantType."
        ) from None


class QuantGranularity(Enum):
    PER_TENSOR = auto()  # use a single quant param for the entire tensor
    PER_SAMPLE = auto()  # use quant param per sample in the batch (e.g. per-token for LLM)
    PER_GROUP = auto()  # use quant param per channel group
    PER_CHANNEL = auto()  # independent scale for each output channel of a Linear


class QuantScheme(Enum):
    SYMMETRIC = auto()
    ASYMMETRIC = auto()


_HIF8_OUTPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def validate_hif8_kv_scale(scale: torch.Tensor) -> None:
    """Validate KV scale metadata; configuration owns real-value checks.

    Real CPU scales, Meta tensors and FakeTensors all use the same metadata
    contract. Operators must not read scale values during performance simulation.
    """
    if scale.dtype != torch.float32 or scale.numel() != 1:
        raise ValueError("HIF8 KV cache requires a scalar float32 static scale")


def validate_hif8_matmul(x, w, x_scale, w_scale, bias, out_dtype):
    if x.dtype != HIF8_STORAGE_DTYPE or w.dtype != HIF8_STORAGE_DTYPE:
        raise ValueError("HIF8 matmul requires uint8 payloads from HIF8 quantization")
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[0]:
        raise ValueError("HIF8 matmul requires compatible [M,K] and [K,N] inputs")
    if out_dtype not in _HIF8_OUTPUT_DTYPES:
        raise ValueError("HIF8 matmul output must use float16, bfloat16 or float32")
    if x_scale.dtype != torch.float32 or w_scale.dtype != torch.float32:
        raise ValueError("HIF8 matmul scales must use float32")
    if x_scale.ndim != 0 and tuple(x_scale.shape) not in ((1,), (x.shape[0], 1)):
        raise ValueError("HIF8 activation scale must be scalar or [M,1]")
    if w_scale.ndim != 0 and tuple(w_scale.shape) != (w.shape[1],):
        raise ValueError("HIF8 weight scale must be scalar or [N]")
    if bias is not None and (tuple(bias.shape) != (w.shape[1],) or bias.dtype != out_dtype):
        raise ValueError("HIF8 bias must have shape [N] and use the output dtype")


def validate_hif8_kv_payload(payload, scale):
    if payload.dtype != torch.uint8:
        raise ValueError("HIF8 KV cache requires uint8 storage")
    validate_hif8_kv_scale(scale)


def get_quant_config(name, quant_config, default_config_name, *, module_name=None):
    if quant_config.linear_overrides:
        normalized = linear_name(name)
        if normalized in quant_config.linear_overrides:
            recipe = quant_config.linear_overrides[normalized]
            if (
                module_name
                and recipe is not None
                and pattern_match(module_name, quant_config.required_linear_exclusions)
            ):
                raise ValueError(f"Quantization JSON target {normalized}.weight must remain floating point")
            return recipe
    if module_name is not None and pattern_match(module_name, quant_config.modules_to_not_convert):
        return None
    if not hasattr(quant_config, "_cached_wildcard_configs"):
        quant_config._cached_wildcard_configs = {
            n: quant_config.linear_configs[n] for n in quant_config.linear_configs if "*" in n or "?" in n
        }
    wildcard_configs = quant_config._cached_wildcard_configs
    if name in quant_config.linear_configs:
        return quant_config.linear_configs[name]
    for pattern, config in wildcard_configs.items():
        if fnmatch.fnmatch(name, pattern):
            return config
    return quant_config.linear_configs.get(default_config_name)


def get_linear_module_config(name, quant_config, default_config_name=None, strip_module_fn=None):
    lookup = strip_module_fn(name) if strip_module_fn else name
    return get_quant_config(lookup, quant_config, default_config_name, module_name=name)


def replace_module(name, new_module, root_module):
    if not root_module:
        return
    path = name.split(".")
    parent_name, child_name = ".".join(path[:-1]), path[-1]
    parent_module = root_module
    if parent_name:
        parent_module = parent_module.get_submodule(parent_name)
    setattr(parent_module, child_name, new_module)


def quantize_linear_modules(
    root_module: nn.Module,
    quant_linear_cls: Optional["QuantLinearBase"],  # noqa: F821
    quant_config: Optional["QuantConfig"],  # noqa: F821
    default_config_name: str,
    strip_module_fn: Optional[Callable[[str], str]],
) -> None:
    """
    Quantize Linear modules in a root module with specified quantization config and class.

    Args:
        root_module: (nn.Module) Root module containing Linear layers to be quantized
        quant_linear_cls: (QuantLinearBase) Quantized Linear class to replace original Linear modules
        quant_config: (QuantConfig) Quantization configuration object with linear config rules and exclude list
        default_config_name: (str) Fallback config name if no match found for a target Linear module
        strip_module_fn:
            (Optional[Callable[[str], str]]) Function to clean/normalize module names,
            None = use raw module name without modification
    """
    if not quant_linear_cls or not root_module:
        return
    for name, module in root_module.named_modules():
        if isinstance(module, torch.nn.Linear):
            cfg = get_linear_module_config(name, quant_config, default_config_name, strip_module_fn)
            if cfg:
                if quant_config.linear_overrides and callable(clone_qparams := getattr(cfg, "clone_qparams", None)):
                    # A mixed-quantization representative accounts for scale and offset
                    # storage per logical Linear. Give materialized Linears that same storage.
                    cfg = clone_qparams()
                new_module = quant_linear_cls(module, cfg)
                replace_module(name, new_module, root_module)
