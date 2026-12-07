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

from .. import config, ops  # noqa: F401
from .utils import ModelWrapperBase


class OpEfficiencyLayerWrapper(ModelWrapperBase):
    def __init__(self, layer, name, layer_type):
        super().__init__(layer)
        self.layer_name = name
        self.op_efficiency_layer_type = layer_type

    def forward(self, *args, **kwargs):
        mark = torch.ops.tensor_cast._internal_op_efficiency_layer
        if args:
            args = (mark(args[0], self.layer_name, self.op_efficiency_layer_type, True), *args[1:])
        else:
            kwargs["hidden_states"] = mark(
                kwargs["hidden_states"], self.layer_name, self.op_efficiency_layer_type, True
            )
        result = self._inner(*args, **kwargs)
        if isinstance(result, tuple):
            return (mark(result[0], self.layer_name, self.op_efficiency_layer_type, False), *result[1:])
        return mark(result, self.layer_name, self.op_efficiency_layer_type, False)


class RegionMarkerWrapper(ModelWrapperBase):
    def __init__(
        self,
        region_id: int,
        layer: torch.nn.Module,
        repeat_count: int = 1,
    ):
        """
        Wrap a layer with region markers.
        Args:
            region_id: The id of the region to mark.
            layer: Original layer instance to wrap
            repeat_count: Number of structurally equivalent layers represented by this
                wrapper. The first occurrence runs the real layer, the rest replay the
                marked region.
        """
        super().__init__(layer)
        self.region_id = region_id
        self.repeat_count = repeat_count
        self.returns_tuple = True
        self.return_length = 1
        # Runtime-only output template for later CopyLayerWrapper instances.
        # Bypass nn.Module.__setattr__ so a Tensor is never registered as
        # persistent module state.
        object.__setattr__(self, "_region_output_template", None)

    def forward(self, *args, **kwargs):
        hidden_states = args[0]
        hidden_states = torch.ops.tensor_cast._internal_mark_region_begin(
            hidden_states,
            self.region_id,
        )
        # Keep the begin marker in the dataflow so compile/DCE cannot drop it
        # while preserving the paired end marker.
        args = (hidden_states,) + args[1:]
        result = self._inner.forward(*args, **kwargs)

        # Handle both single tensor and tuple returns
        if isinstance(result, tuple):
            self.returns_tuple = True
            self.return_length = len(result)
            # Extract the first element (hidden_states) from tuple
            hidden_states = result[0]
            hidden_states = torch.ops.tensor_cast._internal_mark_region_end(
                hidden_states,
                self.region_id,
            )
            object.__setattr__(self, "_region_output_template", hidden_states)
            # Return tuple with marked hidden_states and other elements
            return (hidden_states,) + result[1:]
        else:
            self.returns_tuple = False
            # Single tensor return
            hidden_states = result
            hidden_states = torch.ops.tensor_cast._internal_mark_region_end(
                hidden_states,
                self.region_id,
            )
            object.__setattr__(self, "_region_output_template", hidden_states)
            return hidden_states


class CopyLayerWrapper(torch.nn.Module):
    def __init__(
        self,
        region_id: int,
        layer: torch.nn.Module,
        representative: RegionMarkerWrapper,
    ):
        """
        Wrap a layer with a copy operation that copies a previously marked region.
        Args:
            region_id: The id of the range to repeat.
            layer: Original layer instance used only to copy lightweight metadata.
            representative: The representative layer whose return format should be mirrored.
        """
        super().__init__()
        self.region_id = region_id
        object.__setattr__(self, "representative", representative)
        for attr_name in ("attention_type", "layer_type"):
            if hasattr(layer, attr_name):
                setattr(self, attr_name, getattr(layer, attr_name))

    def forward(self, *args, **kwargs):
        hidden_states = args[0]
        # The following copy operation would be equivalent to:
        # result = self._inner.forward(*args, **kwargs)
        output_template = self.representative._region_output_template
        if output_template is None:
            raise RuntimeError(f"Region {self.region_id} must execute before it can be copied")
        hidden_states = torch.ops.tensor_cast._internal_copy_region_v2(
            hidden_states,
            output_template,
            self.region_id,
        )

        # For CopyLayerWrapper, we need to return the same format as the original layer.
        # Since we're copying a decoder layer, we need to return a tuple.
        # The decoder layer always returns at least (hidden_states,)
        # We'll construct a minimal tuple with just hidden_states and None for other outputs.

        # Check kwargs to determine what outputs are expected
        output_attentions = kwargs.get("output_attentions", False)
        use_cache = kwargs.get("use_cache", False)
        output_router_logits = kwargs.get("output_router_logits", False)

        if self.representative.returns_tuple:
            outputs = (hidden_states,)
            return_length = getattr(self.representative, "return_length", 1)

            if output_attentions:
                outputs += (None,)  # self_attn_weights

            if use_cache:
                outputs += (None,)  # present_key_value

            if output_router_logits:
                outputs += (None,)  # router_logits

            while len(outputs) < return_length:
                outputs += (None,)
        else:
            outputs = hidden_states

        return outputs


def lane_marking_enabled(role: str) -> bool:
    """Whether the shared-expert lane markers should be emitted for ``role``."""
    cfg = config.compilation.multistream_overlap_shared_expert
    return bool(cfg.enable) and cfg.role == role


def mark_lane_begin(x: torch.Tensor, role: str) -> torch.Tensor:
    """Open a multistream lane region around ``x`` when the feature is enabled."""
    if not lane_marking_enabled(role):
        return x
    return torch.ops.tensor_cast._internal_mark_lane_begin(x, role)


def mark_lane_end(x: torch.Tensor, role: str) -> torch.Tensor:
    """Close a multistream lane region around ``x`` when the feature is enabled."""
    if not lane_marking_enabled(role):
        return x
    return torch.ops.tensor_cast._internal_mark_lane_end(x, role)
