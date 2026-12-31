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

from ..utils import register_tensor_cast_op


@register_tensor_cast_op("bailing_kda_gate")
def _(
    g: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None = None,
) -> torch.Tensor:
    if g.ndim != 4 or a_log.shape != (g.shape[-2],) or dt_bias.numel() != g.shape[-2] * g.shape[-1]:
        raise ValueError("Bailing KDA gate requires per-head A_log and per-channel dt_bias")
    shifted = g.float() + dt_bias.float().view(g.shape[-2:])
    rate = a_log.float().exp().view(-1, 1)
    if lower_bound is None:
        return -rate * torch.nn.functional.softplus(shifted)
    return lower_bound * torch.sigmoid(rate * shifted)


@register_tensor_cast_op("kimi_delta_attention_core", mutates_args=("state",))
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    f: torch.Tensor,
    beta: torch.Tensor,
    gate: torch.Tensor,
    state: torch.Tensor,
    query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    conv_kernel_size: int,
) -> torch.Tensor:
    """Return KDA output metadata while preserving the real op's state mutation schema.

    TensorCast operators are meta-only placeholders. ``mutates_args`` records that
    the real KDA kernel updates its recurrent state; this function does not compute
    or materialize that update.
    """
    del q, k, f, beta, gate, state, query_lens, seq_lens, conv_kernel_size
    return torch.empty_like(v).contiguous()
