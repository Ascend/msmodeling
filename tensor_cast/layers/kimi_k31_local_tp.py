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


def exchange_owner_output_shards(inputs, group, *, head_packed=False):
    """Send each head shard to its TP rank, keeping rows grouped by token owner."""
    size = group.world_size
    if head_packed:
        tokens = inputs.shape[1]
        packed = inputs.flatten(2).flatten(0, 1)
    else:
        local = inputs.flatten(0, -2)
        tokens = local.shape[0]
        shard_width = local.shape[-1] // size
        packed = local.reshape(tokens, size, shard_width).transpose(0, 1).flatten(0, 1)
    splits = [tokens] * size
    return group.all_to_all(packed, splits, splits)


def local_output_projection(inputs, projection, *, head_packed=False):
    group = projection.tp_group
    exchanged = exchange_owner_output_shards(inputs, group, head_packed=head_packed)
    return torch.ops.tensor_cast.kimi_k31_mm_reduce_scatter(
        exchanged, projection._inner.weight, group.rank, group.rank_group
    )


class LocalTokenParallelMLP(torch.nn.Module):
    """K3.1 dense FFN: gather tokens once and scatter summed down outputs."""

    def __init__(self, inner, group):
        super().__init__()
        self._inner = inner
        self.group = group
        for name in ("gate_proj", "up_proj", "down_proj"):
            getattr(inner, name).gather_slice_data = False
        inner.down_proj.reduce_output = False

    def forward(self, inputs):
        shape = inputs.shape
        gathered = self.group.all_gather(inputs.flatten(0, -2), dim=0)
        return self.group.reduce_scatter(self._inner(gathered), dim=0).reshape(shape)
