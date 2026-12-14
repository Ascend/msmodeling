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

"""Pure-torch fallback ops for the TorchTurbo dispatcher (fake-mode host).

The qwen3_5 zoo models route their KDA short-conv and gated-delta-rule
recurrence through ``torchturbo.ops``. On the simulation host (no fla / no
accelerator) the dispatcher finds only the fla wrappers unavailable, so this
module registers CPU-runnable reference implementations through the public
``register_op`` extension API:

* ``torch_causal_conv1d`` -- left-padded depthwise causal conv1d with the
  optional silu activation, matching fla's ``causal_conv1d`` contract
  ``(x=(B, T, D), weight=(D, W)) -> (y, None)``.
* ``torch_chunk_gated_delta_rule`` -- forwards to the reference
  ``torch_chunk_gated_delta_rule`` shipped in the qwen3_5 modeling module
  (fp32 chunk-64 recurrence with in-kernel qk l2-norm).

Both register at ``priority=-10`` (below the fla wrappers at 0), so on hosts
where fla is importable -- e.g. the NPU anchor containers -- the dispatcher
keeps selecting fla and this fallback stays dormant. Under the fake-tensor
tracker the pure-torch ops produce ordinary aten allocations, which is the
intended naive/reference accounting semantics; the fused-kernel workspace
collapse stays a calibration/attribution-layer concern.

Varlen (``cu_seqlens``) payloads are not supported by the fallbacks: the
driver builds single-sequence payloads and passes ``cu_seqlens=None``.
"""

from __future__ import annotations

import torch.nn.functional as F
from torchturbo.ops.base import OpImpl, OpImplKind
from torchturbo.ops.registry import register_op


@register_op(
    op_name="causal_conv1d",
    impl_name="torch_causal_conv1d",
    kind=OpImplKind.NATIVE,
    priority=-10,
    devices=(),
)
class TorchCausalConv1d(OpImpl):
    def available(self) -> bool:
        return True

    def __call__(
        self,
        x,
        weight,
        bias=None,
        *,
        activation=None,
        initial_state=None,
        output_final_state: bool = False,
        cu_seqlens=None,
        packed_params=None,
        **kwargs,
    ):
        if cu_seqlens is not None or packed_params is not None:
            raise NotImplementedError("torch_causal_conv1d fallback does not support varlen payloads")
        if initial_state is not None:
            raise NotImplementedError("torch_causal_conv1d fallback does not support initial_state")
        # x: (B, T, D); weight: (D, W) [squeezed conv1d weight]; bias: (D,) | None
        if x.dim() != 3 or weight.dim() != 2:
            raise ValueError(
                f"torch_causal_conv1d expects x=(B,T,D) and weight=(D,W), got "
                f"x.shape={tuple(x.shape)}, weight.shape={tuple(weight.shape)}"
            )
        kernel = weight.shape[-1]
        out_channels = weight.shape[0]
        # transpose to (B, D, T) and left-pad the sequence dim (last dim)
        padded = F.pad(x.transpose(1, 2), (kernel - 1, 0))
        y = F.conv1d(
            padded,
            weight.unsqueeze(1),
            bias,
            groups=out_channels,
        ).transpose(1, 2)
        if activation == "silu":
            y = F.silu(y)
        return y, None if not output_final_state else y.new_zeros(1)


@register_op(
    op_name="gated_delta_rule",
    impl_name="torch_chunk_gated_delta_rule",
    kind=OpImplKind.NATIVE,
    priority=-10,
    devices=(),
)
class TorchChunkGatedDeltaRule(OpImpl):
    def available(self) -> bool:
        try:
            from torchturbo.models.qwen3_5.modeling_qwen3_5 import (  # noqa: F401
                torch_chunk_gated_delta_rule,
            )
        except ImportError:
            return False
        return True

    def __call__(
        self,
        q=None,
        k=None,
        v=None,
        g=None,
        beta=None,
        *,
        query=None,
        key=None,
        value=None,
        cu_seqlens=None,
        packed_params=None,
        **reference_options,
    ):
        # Accept both the dispatcher's positional (q, k, v, g, beta) call and
        # the keyword spellings used by the modeling call site.
        q = query if q is None else q
        k = key if k is None else k
        v = value if v is None else v
        if cu_seqlens is not None or packed_params is not None:
            raise NotImplementedError("torch_chunk_gated_delta_rule fallback does not support varlen payloads")
        from torchturbo.models.qwen3_5.modeling_qwen3_5 import (
            torch_chunk_gated_delta_rule,
        )

        # PyTorch autograd manages saved tensors for this reference implementation.
        reference_options.pop("save_backward_intermediates", None)
        # TorchTurbo owns the reference kernel's state and precision options.
        return torch_chunk_gated_delta_rule(q, k, v, g, beta, **reference_options)


__all__ = ["TorchCausalConv1d", "TorchChunkGatedDeltaRule"]
