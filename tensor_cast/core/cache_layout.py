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

"""Physical cache layout capabilities supplied by attention backends."""

import inspect
from dataclasses import dataclass
from math import prod

import torch


MXFP8_KV_PAGE_SIZE = 512


def mxfp_cache_shapes(heads, head_dim, page_size, packed):
    """PA_NZ packet sections in physical order: K, K descale, V, V descale."""
    payload = (heads, head_dim // (64 if packed else 32), page_size, 32)
    return (
        payload,
        (heads, page_size // 16, head_dim // 64, 16, 2),
        payload,
        (heads, head_dim // 16, page_size // 64, 16, 2),
    )


def mxfp_cache_views(cache, heads, head_dim, page_size, dtype):
    """Expose four strided views of the base packet allocation to QFA."""
    offset = 0
    packed = dtype == torch.int4
    views = []
    for index, shape in enumerate(mxfp_cache_shapes(heads, head_dim, page_size, packed)):
        view_dtype = torch.float8_e8m0fnu if index % 2 else (torch.uint8 if packed else dtype)
        strides = (cache.stride(0), *(prod(shape[i + 1 :]) for i in range(len(shape))))
        views.append(cache.view(view_dtype).as_strided((cache.size(0), *shape), strides, offset))
        offset += prod(shape)
    return views[0], views[1], views[2], views[3]


@dataclass(frozen=True)
class AttentionCacheLayout:
    main_bytes_per_token: int
    indexer_scale_dtype: torch.dtype
    indexer_scale_width: int = 1
    shard_main_tokens: bool = True
    shard_indexer_tokens: bool = True

    def __post_init__(self):
        if self.main_bytes_per_token < 1 or self.indexer_scale_width < 1:
            raise ValueError("Cache payload and scale widths must be positive")
        if not isinstance(self.indexer_scale_dtype, torch.dtype):
            raise TypeError("Indexer scale dtype must be a torch.dtype")


def owner_local_page_count(lengths, owners, block_size):
    """Interleave=1: allocate whole pages per request on the largest owner.

    Other ownership/interleave policies must declare their own allocation rule.
    """
    if owners < 1 or block_size < 1 or any(s < 0 for s in lengths):
        raise ValueError("invalid cache lengths, owner count or block size")
    return max(1, sum(((s + owners - 1) // owners + block_size - 1) // block_size for s in lengths))


def attention_cache_layout(model, attention_layer=None, dtype=None):
    backend = attention_layer
    if backend is None:
        backend = getattr(getattr(model.model_config, "mla_config", None), "mla_cls", None)
    resolver = getattr(backend, "cache_layout", None)
    if not (inspect.isfunction(resolver) or inspect.ismethod(resolver)):
        return None
    quant = getattr(model.model_config, "quant_config", None)
    attention = getattr(quant, "attention_configs", {}).get(-1)
    if dtype is None:
        dtype = attention.get_quant_dtype() if attention is not None else model.model_config.dtype
    layout = resolver(model.text_config, dtype)
    if layout is not None and not isinstance(layout, AttentionCacheLayout):
        raise TypeError("cache_layout must return AttentionCacheLayout or None")
    return layout
