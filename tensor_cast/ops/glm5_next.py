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

"""Shape-only GLM5Next semantic blocks; analytic costs are not measured kernels."""

import torch

from ..utils import register_tensor_cast_op


@register_tensor_cast_op("glm5_next_router_linear")
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Model BF16 router inputs and output with FP32 accumulation."""
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("router linear requires [tokens, hidden] and [experts, hidden]")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("router linear requires BF16 activations and weights")
    return torch.empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device)


@register_tensor_cast_op("glm5_next_moe_gating_topk")
def _(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    num_groups: int,
    topk_groups: int,
    normalize: bool,
    route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GLM grouped sigmoid routing; logits and correction bias are FP32."""
    if logits.dtype != torch.float32 or bias.dtype != torch.float32:
        raise ValueError("GLM MoE gating requires FP32 logits and bias")
    if logits.ndim != 2:
        raise ValueError("GLM MoE gating requires 2D logits with shape [tokens, experts]")
    tokens, experts = logits.shape
    if bias.shape not in ((experts,), (tokens, experts)):
        raise ValueError("GLM MoE gating bias must have shape [experts] or [tokens, experts]")
    if num_groups <= 0 or experts % num_groups != 0:
        raise ValueError("GLM MoE gating requires a positive num_groups dividing experts")
    experts_per_group = experts // num_groups
    if topk_groups <= 0 or topk_groups > num_groups:
        raise ValueError("GLM MoE gating topk_groups must be in [1, num_groups]")
    if top_k <= 0 or top_k > topk_groups * experts_per_group:
        raise ValueError("GLM MoE gating top_k exceeds the experts in the selected top-k groups")
    scores = logits.sigmoid()
    choices = scores + bias
    groups = choices.reshape(tokens, num_groups, experts_per_group)
    group_scores = groups.topk(2, dim=-1)[0].sum(dim=-1)
    group_idx = group_scores.topk(topk_groups, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)
    mask = group_mask.unsqueeze(-1).expand_as(groups).reshape_as(choices)
    indices = choices.masked_fill(~mask.bool(), float("-inf")).topk(top_k, dim=-1)[1]
    weights = scores.gather(1, indices)
    if normalize:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return weights * route_scale, indices


@register_tensor_cast_op("glm5_next_kda_conv")
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    conv_weight: torch.Tensor,
    query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    """Depthwise causal convolution over the concatenated Q|K|V streams.

    The reference runs ``causal_conv1d`` on ``cat(q, k, v)`` before the KDA rule,
    so it is a kernel of its own instead of part of the recurrent composite.
    """
    del k, v
    heads, dim = q.shape[-2:]
    if conv_weight.dim() != 3 or int(conv_weight.shape[1]) != heads * dim:
        raise ValueError("KDA conv weight must be [3, heads * head_dim, kernel]")
    if query_lens.numel() != seq_lens.numel():
        raise ValueError("KDA conv requires one query/seq length per request")
    batch, seq = q.shape[:2]
    return torch.empty(batch, seq, 3, heads, dim, dtype=q.dtype, device=q.device)


@register_tensor_cast_op("glm5_next_kda", mutates_args=("state",))
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    forget: torch.Tensor,
    beta: torch.Tensor,
    conv_out: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    is_decode: list[bool],
    lower_bound: float | None,
    num_spec: int = 0,
) -> torch.Tensor:
    """Channel-wise KDA gates and recurrent/chunk rule.

    Projections, the causal convolution and the final gated RMSNorm remain
    outside this composite. ``q``/``k``/``v`` are shape carriers for the
    consumed conv output. State is packed as one uint8 row per request (FP32
    recurrent matrix slots for the ``num_spec + 1`` verification columns plus
    activation-dtype convolution history).
    """
    if conv_out.shape[-3:] != (3, *v.shape[-2:]):
        raise ValueError("KDA conv output must carry the three Q/K/V streams")
    return torch.empty_like(v).contiguous()


@register_tensor_cast_op("glm5_next_chunk_kda_fwd_prepare")
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    forget: torch.Tensor,
    beta: torch.Tensor,
    conv_out: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    is_decode: list[bool],
    lower_bound: float | None,
    num_spec: int,
    previous: torch.Tensor | None,
) -> torch.Tensor:
    if conv_out.shape[-3:] != (3, *v.shape[-2:]):
        raise ValueError("KDA conv output must carry the three Q/K/V streams")
    return v.new_empty((0,))


@register_tensor_cast_op("glm5_next_chunk_kda_recurrence", mutates_args=("state",))
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    forget: torch.Tensor,
    beta: torch.Tensor,
    conv_out: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    is_decode: list[bool],
    lower_bound: float | None,
    num_spec: int,
    previous: torch.Tensor | None,
) -> torch.Tensor:
    if conv_out.shape[-3:] != (3, *v.shape[-2:]):
        raise ValueError("KDA conv output must carry the three Q/K/V streams")
    return torch.empty_like(v).contiguous()


@register_tensor_cast_op("glm5_next_kpool_indexer", mutates_args=("cache",))
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    gates: torch.Tensor,
    weights: torch.Tensor,
    ape: torch.Tensor,
    cache: torch.Tensor,
    query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    pool_size: int,
    topk: int,
    always_select_tail: bool,
) -> torch.Tensor:
    if pool_size <= 0 or topk <= 0 or topk % pool_size:
        raise ValueError("k-pool requires a positive pool size dividing topk")
    # Keep HF's padded upper bound stable under FakeTensor tracing. Invalid
    # candidates remain semantic padding; the estimator uses active lengths.
    width = topk + (pool_size - 1 if always_select_tail else 0)
    return torch.empty((*q.shape[:2], width), dtype=torch.int32, device=q.device)
