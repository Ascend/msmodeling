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
from typing import List, Optional

import torch

from ..utils import register_tensor_cast_op


@register_tensor_cast_op("kimi_k31_beta_projection")
def _(inputs: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    return torch.nn.functional.linear(inputs, weight, bias)


@register_tensor_cast_op("kimi_k31_gated_rmsnorm_transpose")
def _(core: torch.Tensor, gate: torch.Tensor, weight: Optional[torch.Tensor], eps: float, size: int) -> torch.Tensor:
    if core.shape != gate.shape or core.shape[-2] % size:
        raise ValueError("K3.1 gated norm requires matching shapes and evenly partitioned heads")
    value = core.float()
    value = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        value = value * weight
    value = (value * torch.sigmoid(gate.float())).to(core.dtype)
    return value.reshape(-1, size, core.shape[-2] // size, core.shape[-1]).permute(1, 0, 2, 3).contiguous()


@register_tensor_cast_op("kimi_k31_post_sfa_gate")
def _(attention: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return attention * torch.sigmoid(gate)


@register_tensor_cast_op("kimi_k31_mm_reduce_scatter")
def _(x: torch.Tensor, weight: torch.Tensor, rank: int, ranks: List[int]) -> torch.Tensor:
    if x.shape[0] % len(ranks) or x.shape[-1] != weight.shape[-1]:
        raise ValueError("K3.1 O projection requires equal owner rows and matching local K")
    return x.new_empty(x.shape[0] // len(ranks), weight.shape[0])
