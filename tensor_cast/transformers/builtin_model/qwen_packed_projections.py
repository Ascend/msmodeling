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

import logging
from collections import Counter
from types import MethodType

import torch

from ...layers.parallel_linear import ColumnParallelLinear
from ...layers.quant_linear import TensorCastQuantLinear
from ...utils import exact_division


logger = logging.getLogger(__name__)


def _pack(module, target, names, widths):
    """Pack local rows once, after the original names have resolved quantization and TP."""
    if hasattr(module, target):
        return False
    projections = [getattr(module, name, None) for name in names]
    first = projections[0]
    if any(type(proj) is not type(first) for proj in projections):
        return False
    if isinstance(first, ColumnParallelLinear):
        if any(
            proj.gather_output or proj.gather_slice_data or proj.tp_group is not first.tp_group for proj in projections
        ):
            return False
        layers = [proj._inner for proj in projections]
    else:
        layers = projections
    base = layers[0]
    if type(base) not in (torch.nn.Linear, TensorCastQuantLinear):
        return False
    if any(type(layer) is not type(base) or layer.in_features != base.in_features for layer in layers):
        return False
    if tuple(layer.out_features for layer in layers) != widths:
        return False
    fields = ("weight", "bias")
    if isinstance(base, TensorCastQuantLinear):
        # Distinct recipes can carry different static activation scales.
        if any(layer.quant_config is not base.quant_config for layer in layers):
            return False
        fields = ("qweight", "bias", "weight_scale", "weight_offset")
    packed = {}
    for field in fields:
        tensors = [getattr(layer, field) for layer in layers]
        if all(t is None for t in tensors):
            continue
        if field in ("weight_scale", "weight_offset") and all(t is not None and t.ndim == 0 for t in tensors):
            tensors = [t.expand(width) for t, width in zip(tensors, widths)]
        if any(t is None or not t.ndim or t.shape[0] != width for t, width in zip(tensors, widths)):
            return False
        if len({(t.dtype, t.device, t.shape[1:], t.requires_grad) for t in tensors}) != 1:
            return False
        value = torch.cat(tensors, dim=0)
        original = getattr(base, field)
        if isinstance(original, torch.nn.Parameter):
            value = torch.nn.Parameter(value, requires_grad=original.requires_grad)
        packed[field] = value
    for field, value in packed.items():
        setattr(base, field, value)
    base.out_features = sum(widths)
    if isinstance(first, ColumnParallelLinear):
        first.out_features = sum(proj.out_features for proj in projections)
        first.out_features_per_partition = base.out_features
        first.head_num = None
    for name in names:
        delattr(module, name)
    setattr(module, target, first)
    return True


def _packed_mlp_forward(self, x):
    gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
    return self.down_proj(self.act_fn(gate) * up)


def _packed_attention_forward(
    self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs
):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, eager_attention_forward

    shape = hidden_states.shape[:-1]
    heads = (*shape, -1, self.head_dim)
    q, k, v = self.qkv_proj(hidden_states).split(self.qkv_widths, dim=-1)
    q, gate = q.view(*shape, -1, self.head_dim * 2).chunk(2, dim=-1)
    q = self.q_norm(q.reshape(heads)).transpose(1, 2)
    k = self.k_norm(k.view(heads)).transpose(1, 2)
    v = v.view(heads).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, self.layer_idx)
    attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
    output, weights = attention(
        self,
        q,
        k,
        v,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        **kwargs,
    )
    output = output.reshape(*shape, -1) * torch.sigmoid(gate.reshape(*shape, -1))
    return self.o_proj(output), weights


def local_gdn_layout(module):
    """Return local K/V head counts and the two non-interleaved QKV/Z widths."""
    tp = getattr(module, "tensor_cast_tp_size", 1)
    k_heads = exact_division(module.num_k_heads, tp)
    v_heads = exact_division(module.num_v_heads, tp)
    v_width = v_heads * module.head_v_dim
    return k_heads, v_heads, (2 * k_heads * module.head_k_dim + v_width, v_width)


def pack_qwen_projections(model):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5GatedDeltaNet, Qwen3_5MLP
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeAttention,
        Qwen3_5MoeGatedDeltaNet,
        Qwen3_5MoeMLP,
    )

    counts = Counter() if logger.isEnabledFor(logging.DEBUG) else None

    def try_pack(module, target, names, widths):
        if counts is None:
            return _pack(module, target, names, widths)
        existing = hasattr(module, target)
        packed = _pack(module, target, names, widths)
        status = "already_packed" if existing else "packed" if packed else "fallback"
        counts[f"{type(module).__name__}.{target} {status}"] += 1
        return packed

    for module in model._inner.modules():
        if isinstance(module, (Qwen3_5GatedDeltaNet, Qwen3_5MoeGatedDeltaNet)):
            # vLLM-Ascend attention/gdn.py uses a different split for interleaved
            # heads. HF Qwen3.5 does not set this flag, but adapters may do so.
            if getattr(module, "gqa_interleaved_layout", False):
                if counts is not None:
                    counts[f"{type(module).__name__} skipped_interleaved"] += 1
                continue
            _, heads, widths = local_gdn_layout(module)
            try_pack(module, "in_proj_qkvz", ("in_proj_qkv", "in_proj_z"), widths)
            try_pack(module, "in_proj_ba", ("in_proj_b", "in_proj_a"), (heads, heads))
        elif isinstance(module, (Qwen3_5Attention, Qwen3_5MoeAttention)):
            tp = getattr(getattr(module, "q_proj", None), "tp_size", 1)
            q = exact_division(module.config.num_attention_heads, tp) * module.head_dim * 2
            kv = max(1, module.config.num_key_value_heads // tp) * module.head_dim
            if try_pack(module, "qkv_proj", ("q_proj", "k_proj", "v_proj"), (q, kv, kv)):
                module.qkv_widths = (q, kv, kv)
                module.forward = MethodType(_packed_attention_forward, module)
        elif isinstance(module, (Qwen3_5MLP, Qwen3_5MoeMLP)):
            width = getattr(getattr(module, "gate_proj", None), "out_features_per_partition", module.intermediate_size)
            packed = try_pack(module, "gate_up_proj", ("gate_proj", "up_proj"), (width, width))
            # Dense MLPs already route both layouts through the patched SwiGLU forward.
            if packed and isinstance(module, Qwen3_5MoeMLP):
                module.forward = MethodType(_packed_mlp_forward, module)

    if counts is not None:
        logger.debug(
            "Qwen projection packing: %s", ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
        )
