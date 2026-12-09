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

"""Projection-only tensor parallelism over request-owning DP ranks."""

import torch
import torch.nn.functional as functional

from .quant_linear import TensorCastQuantLinear


class FusedKimiQKVProjection:
    """Run the three local QKV shards as one projection operation."""

    def __init__(self, projections):
        self.projections = tuple(projections)
        self.layers = tuple(getattr(projection, "_inner", projection) for projection in self.projections)

    @classmethod
    def from_projections(cls, projections):
        layers = tuple(getattr(projection, "_inner", projection) for projection in projections)
        if len(layers) != 3 or len({layer.in_features for layer in layers}) != 1:
            return None
        if len({layer.bias is not None for layer in layers}) != 1:
            return None
        if all(isinstance(layer, torch.nn.Linear) for layer in layers):
            return cls(projections)
        if not all(isinstance(layer, TensorCastQuantLinear) for layer in layers):
            return None

        first = layers[0]
        for layer in layers[1:]:
            if (
                layer.quant_config.quant_type != first.quant_config.quant_type
                or layer.group_size != first.group_size
                or layer.quant_config.dynamic_quant_granularity != first.quant_config.dynamic_quant_granularity
                or layer.quant_config.dynamic_quant_scheme != first.quant_config.dynamic_quant_scheme
                or layer.quant_config.out_dtype != first.quant_config.out_dtype
                or not _same_optional_tensor(layer.activation_scale, first.activation_scale)
                or not _same_optional_tensor(layer.activation_offset, first.activation_offset)
            ):
                return None
        return cls(projections)

    def __call__(self, hidden_states):
        layers = self.layers
        if isinstance(layers[0], torch.nn.Linear):
            weight = torch.cat([layer.weight for layer in layers], dim=0)
            bias = _concat_optional_tensors([layer.bias for layer in layers])
            return functional.linear(hidden_states, weight, bias)

        qweight = torch.cat([layer.qweight for layer in layers], dim=0)
        weight_scale = _concat_quant_parameter([layer.weight_scale for layer in layers], layers)
        weight_offset = _concat_quant_parameter([layer.weight_offset for layer in layers], layers)
        bias = _concat_optional_tensors([layer.bias for layer in layers])
        return layers[0](
            hidden_states,
            qweight_override=qweight,
            weight_scale_override=weight_scale,
            weight_offset_override=weight_offset,
            bias_override=bias,
        )


def _same_optional_tensor(left, right):
    if left is None or right is None:
        return left is right
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if left is right:
        return True
    if left.is_meta or right.is_meta:
        return False
    return torch.equal(left, right)


def _concat_optional_tensors(values):
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError("Fused QKV projections must either all have bias or all omit bias")
    return torch.cat(values, dim=0)


def _concat_quant_parameter(values, layers):
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError("Fused QKV projections have incompatible quantization parameters")
    if values[0].ndim == 0:
        values = [value.expand(layer.qweight.shape[0]).reshape(-1) for value, layer in zip(values, layers)]
    return torch.cat(values, dim=0)


def project_owner_inputs(hidden_states, group, *projections, gathered_input=None):
    """Restore full projected features for each rank's original tokens.

    The simulation uses equal token capacity across DP peers. Gather rows
    once, then exchange projected shards back by token owner.
    """
    if group is None or group.world_size == 1:
        return tuple(projection(hidden_states) for projection in projections)

    token_shape = hidden_states.shape[:-1]
    local_input = hidden_states.flatten(0, -2)
    if gathered_input is None:
        gathered_input = group.all_gather(local_input, dim=0)
    projected = tuple(projection(gathered_input) for projection in projections)
    widths = tuple(shard.shape[-1] for shard in projected)
    packed = torch.cat(projected, dim=-1) if len(projected) > 1 else projected[0]
    tokens = local_input.shape[0]
    splits = [tokens] * group.world_size
    received = group.all_to_all(packed, splits, splits)
    received = received.reshape(group.world_size, tokens, sum(widths))
    return tuple(
        shard.transpose(0, 1).reshape(*token_shape, width * group.world_size)
        for shard, width in zip(received.split(widths, dim=-1), widths)
    )
