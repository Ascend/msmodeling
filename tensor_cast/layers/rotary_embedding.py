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

from typing import Optional, Tuple, Union
from dataclasses import dataclass

import torch

from ..patch_torch import support_autocast_for_meta


@dataclass(frozen=True)
class RotaryCacheLayout:
    """Backend-declared table storage; dimensions count stored values per position."""

    max_positions: int
    rotary_dim: int
    dtype: torch.dtype
    retain_packed: bool = False
    expanded_pair: bool = True

    def buffer_shapes(self):
        if self.max_positions < 1 or self.rotary_dim < 1:
            raise ValueError("RoPE cache dimensions must be positive")
        shapes = {}
        if self.retain_packed:
            shapes["packed"] = (self.max_positions, self.rotary_dim)
        if self.expanded_pair:
            shapes["cos"] = shapes["sin"] = (self.max_positions, self.rotary_dim)
        return shapes

    @property
    def size_bytes(self):
        return sum(a * b for a, b in self.buffer_shapes().values()) * torch.empty((), dtype=self.dtype).element_size()

    def register(self, owner, prefix="_rope_storage"):
        """Make backend-declared tables visible to common resident accounting."""
        for name, shape in self.buffer_shapes().items():
            owner.register_buffer(
                f"{prefix}_{name}", torch.empty(shape, dtype=self.dtype, device="meta"), persistent=False
            )


def _call_rotary_emb(rotary_emb: torch.nn.Module, x: torch.Tensor, position_ids: torch.Tensor, layer_type=None):
    if layer_type is None:
        return rotary_emb(x, position_ids)
    return rotary_emb(x, position_ids, layer_type=layer_type)


class CachingRotaryEmb(torch.nn.Module):
    """
    Cache the position embeddings so that we can do quick index_select without
    computing them again and again in each forward.

    cos and sin are stored separately to align with NPU profiling shapes.
    NPU stores cos/sin as (max_pos, rope_dim) each; previous implementation
    concatenated them into (max_pos, 2*rope_dim) which produced an
    aten.index.Tensor shape that never appears in profiling data.
    """

    def __init__(
        self,
        rotary_emb: torch.nn.Module,
        act_dtype: torch.dtype,
        max_position_embeddings: int,
        expand_to_3d_position_ids: bool = False,
    ):
        super().__init__()
        self.act_dtype = act_dtype
        self.use_3d_position_index = False
        x = torch.empty(max_position_embeddings, device="meta", dtype=act_dtype).unsqueeze(0)
        position_ids = torch.arange(0, max_position_embeddings, device="meta", dtype=torch.long).unsqueeze(0)
        if expand_to_3d_position_ids:
            # Expand to (3, 1, max_position_embeddings) for T/H/W dimensions
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
        if getattr(rotary_emb, "layer_types", None):
            self.cos_cache = None
            self.sin_cache = None
            self.rotary_emb = rotary_emb
            return
        with support_autocast_for_meta():
            position_embeddings = _call_rotary_emb(rotary_emb, x, position_ids)
        self.cos_cache: Optional[torch.Tensor]
        self.sin_cache: Optional[torch.Tensor]
        if isinstance(position_embeddings, (tuple, list)) and len(position_embeddings) == 2:
            cos, sin = position_embeddings
            cos = cos.squeeze()
            sin = sin.squeeze()
            if expand_to_3d_position_ids and cos.ndim == 3:
                self.use_3d_position_index = True
            self.register_buffer("cos_cache", cos, persistent=False)
            self.register_buffer("sin_cache", sin, persistent=False)
            layout = getattr(rotary_emb, "rope_cache_layout", None)
            if layout is not None:
                if not isinstance(layout, RotaryCacheLayout):
                    raise TypeError("rope_cache_layout must be RotaryCacheLayout")
                if (
                    not layout.expanded_pair
                    or cos.shape != (layout.max_positions, layout.rotary_dim)
                    or sin.shape != cos.shape
                    or cos.dtype != layout.dtype
                    or sin.dtype != layout.dtype
                ):
                    raise ValueError("declared RoPE layout disagrees with generated tables")
                if layout.retain_packed:
                    self.register_buffer(
                        "packed_cache",
                        torch.empty(layout.max_positions, layout.rotary_dim, dtype=layout.dtype, device="meta"),
                        persistent=False,
                    )
        else:
            self.cos_cache = None
            self.sin_cache = None
            self.rotary_emb = rotary_emb

    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor, layer_type=None
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        if self.cos_cache is not None and x.dtype == self.act_dtype:
            if self.use_3d_position_index:
                batch_idx = torch.arange(position_ids.size(0), device=position_ids.device)[:, None, None]
                return (
                    self.cos_cache[batch_idx, position_ids],
                    self.sin_cache[batch_idx, position_ids],
                )

            if position_ids.ndim == 3:
                # position_ids is (3, batch, seq_len) for multimodal; use text positions [0]
                position_ids = position_ids[0]
            flat_ids = position_ids.flatten()
            cos = self.cos_cache.index_select(0, flat_ids).reshape(position_ids.size(0), -1, self.cos_cache.size(-1))
            sin = self.sin_cache.index_select(0, flat_ids).reshape(position_ids.size(0), -1, self.sin_cache.size(-1))
            return cos, sin
        else:
            return _call_rotary_emb(self.rotary_emb, x, position_ids, layer_type=layer_type)


class CachingMRotaryEmb(torch.nn.Module):
    """Model M-RoPE generation as one serving-style cache lookup.

    Unlike :class:`CachingRotaryEmb`, this wrapper keeps the model's final
    rotary width in a combined ``[cos | sin]`` table and represents T/H/W
    selection as a single TensorCast op.  This is required for Bailing M-RoPE,
    whose upstream module collapses the three position axes before returning;
    the generic cache wrapper cannot recover that layout from its output.
    """

    def __init__(
        self,
        rotary_emb: torch.nn.Module,
        act_dtype: torch.dtype,
        max_position_embeddings: int,
    ):
        super().__init__()
        self.rotary_emb = rotary_emb
        self.act_dtype = act_dtype

        # Equal T/H/W coordinates reduce the model-specific M-RoPE layout to
        # the canonical one-dimensional table.  Cache construction happens
        # during model adaptation and is therefore outside the simulated
        # request's prefill/decode hot path.
        x = torch.empty((1, max_position_embeddings), device="meta", dtype=act_dtype)
        position_ids = torch.arange(
            max_position_embeddings,
            device="meta",
            dtype=torch.long,
        ).unsqueeze(0)
        with support_autocast_for_meta():
            cos, sin = _call_rotary_emb(rotary_emb, x, position_ids)
        cos = cos.squeeze(0)
        sin = sin.squeeze(0)
        if cos.ndim != 2 or sin.shape != cos.shape:
            raise ValueError(
                "CachingMRotaryEmb expects rotary outputs shaped "
                f"[max_position, rotary_dim], got {tuple(cos.shape)} and {tuple(sin.shape)}"
            )
        self.rotary_dim = cos.shape[-1]
        self.register_buffer("cos_sin_cache", torch.cat((cos, sin), dim=-1), persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dtype != self.act_dtype:
            return _call_rotary_emb(self.rotary_emb, x, position_ids)
        cos_sin = torch.ops.tensor_cast.mrope_cache_lookup(
            self.cos_sin_cache,
            position_ids,
            self.rotary_dim,
        )
        return cos_sin.chunk(2, dim=-1)
