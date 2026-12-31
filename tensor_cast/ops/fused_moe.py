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

import math
from typing import List, NamedTuple, Optional, Tuple

import torch

from ..core.quantization.datatypes import MXFP8_GROUP_SIZE
from ..utils import DTYPE_FP4, DTYPE_FP8, register_tensor_cast_op


def _local_routing_rows(x, topk_indices, expert_idx_start, local_expert_rows):
    if x.ndim != 2 or topk_indices.ndim != 2:
        raise ValueError("Local MoE requires rank-2 activations and [tokens, top_k] routing")
    if topk_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Local MoE routing indices must be int32 or int64")
    if expert_idx_start < 0 or any(count < 0 for count in local_expert_rows):
        raise ValueError("Local MoE expert range start and modeled row counts must be nonnegative")
    rows = sum(local_expert_rows)
    if rows > topk_indices.numel():
        raise ValueError("Local MoE rows exceed the full token/expert pair budget")
    return rows


@register_tensor_cast_op("moe_local_dispatch")
def _(x: torch.Tensor, topk_indices: torch.Tensor, expert_idx_start: int, local_expert_rows: List[int]) -> torch.Tensor:
    """Model active-range dispatch shape; row counts are an estimate, not routing IDs."""
    rows = _local_routing_rows(x, topk_indices, expert_idx_start, local_expert_rows)
    if x.shape[0] != topk_indices.shape[0]:
        raise ValueError("Local MoE dispatch requires one routing row per full input token")
    return x.new_empty((rows, x.shape[-1]))


@register_tensor_cast_op("moe_local_combine")
def _(
    x: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_idx_start: int,
    local_expert_rows: List[int],
) -> torch.Tensor:
    """Model weighted unpermute to full-token partials; no numerical scatter is executed."""
    rows = _local_routing_rows(x, topk_indices, expert_idx_start, local_expert_rows)
    if x.shape[0] != rows:
        raise ValueError("Local MoE combine requires one expert output per modeled local row")
    if topk_weights.shape != topk_indices.shape or not topk_weights.is_floating_point():
        raise ValueError("Local MoE combine requires one floating weight per routing index")
    return x.new_empty((topk_indices.shape[0], x.shape[-1]))


@register_tensor_cast_op("init_routing_v2")
def _(
    x: torch.Tensor,
    topk_indices: torch.Tensor,
    allow_dispatch_ffn_combine: bool = True,
    *,
    is_mtp_unfused: bool = False,
) -> torch.Tensor:
    """
    Repeat the input tokens top-k times, and rearrange them according to the order of the experts
    selected by the tokens.

    Args:
        x: (bsz, seq_len, hidden_size), the tokens
        topk_indices: (bsz, seq_len, top_k), the top-k experts selected by each token
        allow_dispatch_ffn_combine: Whether the compiler may fuse this MoE region into DFC.

    Returns:
        permuted_x: (bsz * seq_len * top_k, hidden_size)
    """
    num_tokens = topk_indices.numel()
    return torch.empty((num_tokens, x.shape[-1]), dtype=x.dtype, device=x.device)


@register_tensor_cast_op("unpermute_tokens")
def _(
    x: torch.Tensor,
    topk_indices: torch.Tensor,
    probs: Optional[torch.Tensor] = None,
    *,
    is_mtp_unfused: bool = False,
) -> torch.Tensor:
    """
    Rearrange the input tokens (initially sorted by their selected experts) by token indices.

    Args:
        x: (bsz * seq_len * top_k, hidden_size), the tokens
        topk_indices: (bsz, seq_len, top_k), the top-k experts selected by each token

    Returns:
        unpermuted_x: (bsz, seq_len, top_k, hidden_size), or weighted
            (bsz, seq_len, hidden_size) when probs is supplied, preserving x.dtype.
    """
    if probs is not None:
        if probs.shape != topk_indices.shape or x.shape[0] != topk_indices.numel():
            raise ValueError("Weighted unpermute requires one probability per routed token")
        return x.new_empty((*topk_indices.shape[:-1], x.shape[-1]))
    return torch.empty_like(x).view(*topk_indices.shape, x.shape[-1])


@register_tensor_cast_op("dispatch_ffn_combine")
def _(
    x: torch.Tensor,
    expert_indices: torch.Tensor,
    gmm1_w: List[torch.Tensor],
    gmm1_bias: List[Optional[torch.Tensor]],
    gmm2_w: List[torch.Tensor],
    gmm2_bias: List[Optional[torch.Tensor]],
    rank: int,
    rank_group: List[int],
) -> torch.Tensor:
    """Fused MoE FFN: routing + gate_up_proj(SwiGLU) + down_proj + all_to_all.
    BF16 variant. Args carry weights/bias from region (not activations).
    M dimension derived from expert_indices.numel().
    """
    hidden_size = x.shape[-1]
    return torch.empty((*expert_indices.shape, hidden_size), dtype=x.dtype, device=x.device)


@register_tensor_cast_op("dispatch_ffn_combine_quant")
@register_tensor_cast_op("dispatch_ffn_combine_quant_int4")
def _(
    x: torch.Tensor,
    expert_indices: torch.Tensor,
    gmm1_w: List[torch.Tensor],
    gmm1_w_scale: List[torch.Tensor],
    gmm1_w_offset: List[Optional[torch.Tensor]],
    gmm1_bias: List[Optional[torch.Tensor]],
    gmm1_out_dtype: Optional[torch.dtype],
    gmm2_w: List[torch.Tensor],
    gmm2_w_scale: List[torch.Tensor],
    gmm2_w_offset: List[Optional[torch.Tensor]],
    gmm2_bias: List[Optional[torch.Tensor]],
    gmm2_out_dtype: Optional[torch.dtype],
    rank: int,
    rank_group: List[int],
) -> torch.Tensor:
    """Fused MoE FFN: W8A8/W4A8 quant variant.
    Both GMM1 and GMM2 carry only static weight-side args. Activation-side
    quantization for routed input and SwiGLU output is produced inside the
    fused kernel rather than by external graph nodes.
    """
    hidden_size = x.shape[-1]
    return torch.empty((*expert_indices.shape, hidden_size), dtype=x.dtype, device=x.device)


@register_tensor_cast_op("dispatch_ffn_combine_fp8")
def _(
    x: torch.Tensor,
    expert_indices: torch.Tensor,
    gmm1_w: List[torch.Tensor],
    gmm1_w_scale: List[torch.Tensor],
    gmm1_x_scale: List[torch.Tensor],
    gmm1_bias: List[Optional[torch.Tensor]],
    gmm1_out_dtype: Optional[torch.dtype],
    gmm2_w: List[torch.Tensor],
    gmm2_w_scale: List[torch.Tensor],
    gmm2_x_scale: List[torch.Tensor],
    gmm2_bias: List[Optional[torch.Tensor]],
    gmm2_out_dtype: Optional[torch.dtype],
    rank: int,
    rank_group: List[int],
) -> torch.Tensor:
    """Fused MoE FFN: FP8 quant variant.
    GMM weight/scale args mirror grouped_matmul_fp8[_swiglu] sans x.
    """
    hidden_size = x.shape[-1]
    return torch.empty((*expert_indices.shape, hidden_size), dtype=x.dtype, device=x.device)


@register_tensor_cast_op("dispatch_ffn_combine_mxfp4")
def _(
    x: torch.Tensor,
    expert_indices: torch.Tensor,
    gmm1_w: List[torch.Tensor],
    gmm1_w_scale: List[torch.Tensor],
    gmm1_x_scale: List[torch.Tensor],
    gmm1_bias: List[Optional[torch.Tensor]],
    gmm1_out_dtype: Optional[torch.dtype],
    gmm1_group_size: int,
    gmm2_w: List[torch.Tensor],
    gmm2_w_scale: List[torch.Tensor],
    gmm2_x_scale: List[torch.Tensor],
    gmm2_bias: List[Optional[torch.Tensor]],
    gmm2_out_dtype: Optional[torch.dtype],
    rank: int,
    rank_group: List[int],
) -> torch.Tensor:
    """Fused MXFP4 MoE FFN with native GMM1+SwiGLU+MX quant.

    ``gmm1_group_size`` defines the post-SwiGLU E8M0 scale layout.  GMM2
    consumes that payload/scale pair inside the fused kernel.
    """
    hidden_size = x.shape[-1]
    return torch.empty((*expert_indices.shape, hidden_size), dtype=x.dtype, device=x.device)


@register_tensor_cast_op("moe_gating_top_k_softmax")
def _(x: torch.Tensor, top_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fused operation for Mixture of Experts (MoE) gating, combining softmax and top-k selection.

    This function is designed to handle both the softmax operation over the gating logits
    and the top-k selection of experts in one step. It returns the shape of the expected output
    tensors (experts_weights, and experts_indices) without performing any computation.

    Args:
        x (torch.Tensor): A tensor of containing the raw unnormalized logits for each experts.
                          These logits will be used to compute the softmax probabilities and
                          select the top-k experts.
        top_k (int): The number of top experts to select based on their softmax probabilities.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            - topk_weights (torch.Tensor): Corresponding normalized weights (e.g., after softmax),
              with shape `(*x.shape[:-1], top_k)`, dtype and device as input `x`.
            - topk_indices (torch.Tensor): Indices of the selected experts,
              with shape `(*x.shape[:-1], top_k)` and dtype int64, device as input `x`.
    """
    out_shape = (*x.shape[:-1], top_k)
    return (
        torch.empty(out_shape, dtype=x.dtype, device=x.device),
        torch.empty(out_shape, dtype=torch.int64, device=x.device),
    )


@register_tensor_cast_op("moe_gating_top_k_sigmoid")
def _(
    x: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float = 1.0,
    correction_bias: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused MoE gating with sigmoid scoring + top-k selection.

    Matches the NPU profiling operator gate_gatingsigmoid
    (npu_moe_gating_top_k with norm_type=1 / sigmoid scoring).
    Used by MiniMax-M3 which has scoring_func="sigmoid".

    Args:
        x: (num_tokens, num_experts) raw gating logits.
        top_k: number of top experts to select.
        routed_scaling_factor: scaling factor applied to routed expert weights.
        correction_bias: optional (num_experts,) bias added to scores before top-k.

    Returns:
        topk_weights: (*x.shape[:-1], top_k), dtype same as x.
        topk_indices: (*x.shape[:-1], top_k), dtype int64.
    """
    out_shape = (*x.shape[:-1], top_k)
    return (
        torch.empty(out_shape, dtype=x.dtype, device=x.device),
        torch.empty(out_shape, dtype=torch.int64, device=x.device),
    )


@register_tensor_cast_op("moe_gating_top_k_grouped_sigmoid")
def _(
    x: torch.Tensor,
    top_k: int,
    n_group: int,
    topk_group: int,
    routed_scaling_factor: float,
    correction_bias: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 2 or n_group < 1 or x.shape[-1] % n_group:
        raise ValueError("Grouped sigmoid routing requires [tokens, experts] and divisible groups")
    group_width = x.shape[-1] // n_group
    if group_width < 2 or not 1 <= topk_group <= n_group or not 1 <= top_k <= topk_group * group_width:
        raise ValueError("Grouped sigmoid routing has invalid top_k or topk_group")
    if correction_bias.shape != (x.shape[-1],):
        raise ValueError("Grouped sigmoid routing bias must have one value per expert")
    scores = x.float().sigmoid()
    selection = scores + correction_bias.float()
    grouped = selection.reshape(x.shape[0], n_group, group_width)
    group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
    group_ids = group_scores.topk(topk_group, dim=-1, sorted=False).indices
    group_mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter(1, group_ids, True)
    mask = group_mask.unsqueeze(-1).expand(-1, -1, group_width).reshape_as(selection)
    indices = selection.masked_fill(~mask, -torch.inf).topk(top_k, dim=-1).indices
    weights = scores.gather(1, indices)
    if top_k > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return weights * routed_scaling_factor, indices


def _validate_moe_router_linear(x: torch.Tensor, weight: torch.Tensor) -> None:
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("MoE router projection requires token and weight matrices with the same hidden width")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("MoE router projection requires BF16 operands")


@torch.library.custom_op("tensor_cast::moe_router_linear", mutates_args=())
def moe_router_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """BF16 router operands with FP32 logits, including FP32 accumulation."""
    _validate_moe_router_linear(x, weight)
    with torch.autocast(device_type=x.device.type, enabled=False):
        return torch.nn.functional.linear(x.float(), weight.float())


@moe_router_linear.register_fake
def _(x, weight):
    _validate_moe_router_linear(x, weight)
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.float32)


class MegaMoeStage(NamedTuple):
    """Logical operand formats and physical scale layouts for one expert GEMM."""

    activation: str
    weight: str
    activation_scale: str
    weight_scale: str


_MX84 = ("mxfp8_e4m3", "mxfp4")
_MX4 = ("mxfp4", "mxfp4")
_MEGA_MOE_BACKEND_FAMILIES = {"deepgemm": ("deepgemm",), "ascend": ("800", "950")}
# Pair -> device families, MMA mode, peak-table key, and number of MMA passes.
_MEGA_MOE_FORMATS = {
    ("bf16", "bf16"): (("800", "950", "deepgemm"), "bf16", torch.bfloat16, 1),
    ("int8", "int8"): (("800",), "int8", torch.int8, 1),
    ("int8", "int4"): (("800",), "int4_msd", None, 2),
    ("mxfp8_e4m3", "mxfp8_e4m3"): (("950", "deepgemm"), "fp8", DTYPE_FP8, 1),
    ("mxfp8_e5m2", "mxfp8_e5m2"): (("950",), "fp8", DTYPE_FP8, 1),
    _MX84: (("950", "deepgemm"), "fp8", DTYPE_FP8, 1),
    _MX4: (("950",), "fp4", DTYPE_FP4, 1),
}
_PAYLOAD_DTYPES = {
    "bf16": torch.bfloat16,
    "int8": torch.int8,
    "mxfp4": DTYPE_FP4,
    "mxfp8_e4m3": torch.float8_e4m3fn,
    "mxfp8_e5m2": torch.float8_e5m2,
}
# Activation scale, allowed weight scales, and allowed dispatch modes.
_MEGA_MOE_STAGE_POLICY = {
    "bf16": ("none", ("none",), ("unquantized",)),
    "int8": ("token_fp32", ("channel_uint64",), ("internal",)),
    "deepgemm": ("mx_ue8m0_int32", ("mx_ue8m0_int32",), ("prequantized",)),
    "ascend": ("mx_e8m0", ("mx_e8m0", "mx_e8m0_pairs"), ("internal", "prequantized")),
}
# Physical storage for logical scales: dtype, scales per storage unit, trailing axes.
_MEGA_MOE_SCALE_STORAGE = {
    "mx_e8m0": (torch.float8_e8m0fnu, 1, ()),
    "mx_e8m0_pairs": (torch.float8_e8m0fnu, 2, (2,)),
    "mx_ue8m0_int32": (torch.int32, 4, ()),
    "token_fp32": (torch.float32, 0, ()),
    "channel_uint64": (torch.uint64, 0, ()),
}
_MX_ACTIVATION_SCALE_LAYOUTS = {"mx_e8m0", "mx_ue8m0_int32"}
_INT4_PER_INT32 = 8
_INT4_PER_BYTE = 2
_SWIGLU_OPS_PER_ELEMENT = 7
_QUANT_OPS_PER_ELEMENT = 2


def _scale_groups(width):
    return (width + MXFP8_GROUP_SIZE - 1) // MXFP8_GROUP_SIZE


def _scale_metadata(layout, prefix, width):
    dtype, packing, suffix = _MEGA_MOE_SCALE_STORAGE.get(layout, (None, 0, ()))
    if packing:
        blocks = (_scale_groups(width) + packing - 1) // packing
        return (*prefix, blocks, *suffix), dtype
    return (prefix if dtype is not None else ()), dtype


def _mega_moe_stages(args):
    hidden, intermediate = args["hidden"], args["intermediate"]
    return (
        (MegaMoeStage(*args["gemm1"]), 2 * intermediate, hidden),
        (MegaMoeStage(*args["gemm2"]), hidden, intermediate),
    )


def _validate_mega_moe_stage(stage, backend):
    kind = stage.activation if stage.activation in ("bf16", "int8") else backend
    activation_scale, weight_scales, dispatch_modes = _MEGA_MOE_STAGE_POLICY[kind]
    if stage.activation_scale != activation_scale or stage.weight_scale not in weight_scales:
        raise ValueError(f"MegaMoE has incompatible scale layouts for {backend} stage {stage}")
    return dispatch_modes


def _validate_payload(tensor, fmt, prefix, width, device):
    if fmt == "int4":
        (n,) = prefix
        expected = ((n // _INT4_PER_INT32, width), torch.int32) if n % _INT4_PER_INT32 == 0 else None
    elif fmt == "mxfp4" and width % _INT4_PER_BYTE:
        expected = None
    elif fmt == "mxfp4" and tensor.dtype in (torch.int8, torch.uint8):
        expected = (*prefix, width // _INT4_PER_BYTE), tensor.dtype
    else:
        expected = (*prefix, width), _PAYLOAD_DTYPES[fmt]
    if tensor.device != device or (tensor.shape, tensor.dtype) != expected:
        raise ValueError(f"MegaMoE {fmt} payload shape, dtype or packing is inconsistent with its logical dimensions")


def _validate_mega_moe_weights(args, index, dimensions, experts, device):
    stage, n, k = dimensions
    weights, scales, biases = args[f"w{index}"], args[f"w{index}_scale"], args.get(f"w{index}_bias")
    if len(weights) != experts:
        raise ValueError("MegaMoE requires one weight matrix per local expert")
    for tensor in weights:
        _validate_payload(tensor, stage.weight, (n,), k, device)
    has_scales = stage.weight_scale != "none"
    if len(scales) != (experts if has_scales else 0):
        raise ValueError("MegaMoE requires scales only for quantized expert weights")
    scale_metadata = _scale_metadata(stage.weight_scale, (n,), k)
    if any((tensor.shape, tensor.dtype) != scale_metadata or tensor.device != device for tensor in scales):
        raise ValueError("MegaMoE weight scale shape or dtype does not match its scale layout")
    if stage.weight == "int4":
        expected = (n,), torch.float32, device
        if biases is None or len(biases) != experts or any((t.shape, t.dtype, t.device) != expected for t in biases):
            raise ValueError("MegaMoE INT4 MSD requires FP32 compensation bias per output channel and local expert")
    elif biases:
        raise ValueError("MegaMoE compensation bias is only supported for INT4 MSD")


@register_tensor_cast_op(
    "mega_moe.general",
    schema="(Tensor hidden_states, Tensor topk_ids, Tensor topk_weights, Tensor[] w1, Tensor[] w1_scale, "
    "Tensor[] w2, Tensor[] w2_scale, int rank, int[] rank_group, int[] send_splits, int[] recv_splits, "
    "int[] local_expert_rows, int hidden, int intermediate, str backend, (str, str, str, str) gemm1, "
    "(str, str, str, str) gemm2, str dispatch_mode, Tensor? input_scale=None, Tensor[]? w1_bias=None, "
    "Tensor[]? w2_bias=None, *, ScalarType? out_dtype=None, float? gemm1_mma_rate=None, "
    "float? gemm2_mma_rate=None, int expert_tp=1) -> Tensor",
)
def _mega_moe_general_op(*positional, **args) -> torch.Tensor:
    # Torch binds and checks the schema before invoking either kernel.
    args.update(zip(_MEGA_MOE_ARGUMENTS, positional))
    stages = _mega_moe_stages(args)
    gemm1, gemm2 = (stage for stage, _, _ in stages)
    backend = args["backend"]
    first, second = gemm1[:2], gemm2[:2]
    families = _MEGA_MOE_FORMATS.get(first, ((),))[0]
    admitted = any(family in families for family in _MEGA_MOE_BACKEND_FAMILIES.get(backend, ()))
    # A4W4 converts the SwiGLU output to MXFP8 for GEMM2.
    if not admitted or second != (_MX84 if first == _MX4 else first):
        raise ValueError(f"MegaMoE unsupported stage formats for {backend}: {first}, {second}")
    dispatch_modes = _validate_mega_moe_stage(gemm1, backend)
    _validate_mega_moe_stage(gemm2, backend)
    out_dtype = args.get("out_dtype") or torch.bfloat16
    if out_dtype != torch.bfloat16 and not (
        out_dtype == torch.float32 and backend == "deepgemm" and gemm1.activation != "bf16"
    ):
        raise ValueError("MegaMoE output must be BF16, or FP32 for quantized DeepGEMM")
    for name in ("gemm1_mma_rate", "gemm2_mma_rate"):
        if (rate := args.get(name)) is not None and (not math.isfinite(rate) or rate <= 0):
            raise ValueError("MegaMoE explicit MMA rates must be positive and finite")

    hidden_states, topk_ids, topk_weights = (args[name] for name in ("hidden_states", "topk_ids", "topk_weights"))
    prefix = hidden_states.shape[:-1]
    device = hidden_states.device
    if (
        hidden_states.ndim < 2
        or topk_ids.shape[:-1] != prefix
        or topk_ids.shape != topk_weights.shape
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or topk_weights.dtype not in (torch.bfloat16, torch.float32)
        or topk_ids.device != device
        or topk_weights.device != device
    ):
        raise ValueError("MegaMoE requires matching token dimensions and valid top-k tensor metadata")
    hidden = args["hidden"]
    if hidden <= 0 or args["intermediate"] <= 0:
        raise ValueError("MegaMoE requires positive logical expert widths")
    rank, rank_group = args["rank"], args["rank_group"]
    send_splits, recv_splits = args["send_splits"], args["recv_splits"]
    local_expert_rows = args["local_expert_rows"]
    if args.get("expert_tp", 1) < 1:
        raise ValueError("MegaMoE expert_tp must be positive")
    if not local_expert_rows or any(rows < 0 for rows in (*local_expert_rows, *send_splits, *recv_splits)):
        raise ValueError("MegaMoE requires nonnegative row counts for each local expert and EP split")
    if (
        rank not in rank_group
        or len(set(rank_group)) != len(rank_group)
        or not (len(rank_group) == len(send_splits) == len(recv_splits))
        or send_splits[rank_group.index(rank)] != recv_splits[rank_group.index(rank)]
        or sum(send_splits) != topk_ids.numel()
        or sum(recv_splits) != sum(local_expert_rows)
    ):
        raise ValueError("MegaMoE send and receive splits must match routing rows and the EP rank group")

    dispatch_mode = args["dispatch_mode"]
    if dispatch_mode not in dispatch_modes:
        raise ValueError(f"MegaMoE dispatch mode {dispatch_mode!r} is unsupported for {backend} {gemm1.activation}")
    prequantized = dispatch_mode == "prequantized"
    _validate_payload(hidden_states, gemm1.activation if prequantized else "bf16", prefix, hidden, device)
    input_scale = args.get("input_scale")
    if prequantized:
        metadata = _scale_metadata(gemm1.activation_scale, prefix, hidden)
        if input_scale is None or (input_scale.shape, input_scale.dtype) != metadata or input_scale.device != device:
            raise ValueError("MegaMoE prequantized dispatch requires the declared input scale shape and dtype")
    elif input_scale is not None:
        raise ValueError("MegaMoE input scale is only allowed for prequantized dispatch")
    for index, dimensions in enumerate(stages, 1):
        _validate_mega_moe_weights(args, index, dimensions, len(local_expert_rows), device)
    return hidden_states.new_empty((*prefix, hidden), dtype=out_dtype)


_MEGA_MOE_ARGUMENTS = tuple(arg.name for arg in torch.ops.tensor_cast.mega_moe.general._schema.arguments)


def _estimate_mega_moe_exchange(device, op_efficiency, rank, rank_group, send, recv, dispatch_bytes, combine_bytes):
    from ..performance_model.comm_analytic import CommAnalyticModel

    if len(rank_group) <= 1 or not (sum(send) or sum(recv)):
        return 0.0, {}
    model = CommAnalyticModel(device, op_efficiency=op_efficiency)
    latency, message_sizes, traffic = 0.0, {}, {}
    phases = (("dispatch", dispatch_bytes, send, recv), ("combine", combine_bytes, recv, send))
    for phase, row_bytes, source, target in phases:
        # all_to_all derives row width from the sending tensor; its latency is symmetric in send and receive.
        reverse = not sum(source)
        if reverse:
            source, target = target, source
        payload = torch.empty((sum(source), row_bytes), dtype=torch.uint8, device="meta")
        result = model.all_to_all(payload, rank, rank_group, target, source)
        latency += result.execution_time_s
        stats = result.statistics
        message_sizes[f"{phase}_bytes"] = stats["message_size_bytes"]
        sent, received = stats["total_bytes_sent"], stats["total_bytes_received"]
        if reverse:
            sent, received = received, sent
        traffic[f"{phase}_sent_bytes"] = sent
        traffic[f"{phase}_received_bytes"] = received
    return latency, message_sizes | traffic


def _mega_moe_device_supports(device, backend, first_stage):
    name, vendor = device.name.upper(), device.vendor.upper()
    if backend == "deepgemm":
        products = {"SM100", "SM103", "B200", "GB200", "B300", "GB300"}
        name_parts = name.replace("-", "_").replace(" ", "_").split("_")
        return vendor == "NVIDIA" and bool(products.intersection(name_parts))
    families = _MEGA_MOE_FORMATS.get(first_stage, ((),))[0]
    return vendor == "HUAWEI" and (
        (name.startswith(("ATLAS_800_A2_", "ATLAS_800_A3_")) and "800" in families)
        or (name.startswith("ATLAS_950_") and "950" in families)
    )


def _mega_moe_mma_cost(device, backend, pair, mma_ops, efficiency, explicit_rate, gemm):
    if mma_ops == 0:
        return 0, 0.0
    # Ascend converts MXFP4 weights to the activation type; DeepGEMM needs an explicit mixed-mode peak.
    mode, key, passes = ("fp8_fp4", None, 1) if backend == "deepgemm" and pair == _MX84 else _MEGA_MOE_FORMATS[pair][1:]
    ops = mma_ops * passes
    rate = device.mma_ops.get(key, 0) if key is not None else 0
    if explicit_rate is not None:
        rate = explicit_rate
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"MegaMoE missing positive {mode} MMA rate for GEMM{gemm} on {device.name}")
    return ops, ops / (rate * efficiency)


def _mega_moe_quant_ops(layout, rows, width):
    if layout == "none":
        return 0
    groups = _scale_groups(width) if layout in _MX_ACTIVATION_SCALE_LAYOUTS else 1
    return rows * (_QUANT_OPS_PER_ELEMENT * width + groups)


def estimate_general_mega_moe(info, device, *, op_efficiency=None):
    from ..performance_model.base import PerformanceModel
    from ..performance_model.op_invoke_info import get_named_args
    from ..performance_model.utils import bytes_of_elements, bytes_of_tensor

    args = get_named_args(info)
    stages = _mega_moe_stages(args)
    gemm1, gemm2 = (stage for stage, _, _ in stages)
    backend = args["backend"]
    if not _mega_moe_device_supports(device, backend, gemm1[:2]):
        raise ValueError(f"MegaMoE unsupported {backend} format {gemm1[:2]} on {device.name}")
    x, hidden, intermediate = args["hidden_states"], args["hidden"], args["intermediate"]
    rows = args["local_expert_rows"]
    routed_rows = sum(rows)
    expert_tp = args.get("expert_tp", 1)
    compute_rows = sum(((count + expert_tp - 1) // expert_tp) * expert_tp for count in rows)
    input_rows = math.prod(x.shape[:-1])
    efficiency = device.compute_efficiency if op_efficiency is None else op_efficiency.compute_efficiency
    if not math.isfinite(efficiency) or efficiency <= 0:
        raise ValueError("MegaMoE requires positive and finite compute efficiency")
    costs = []
    for gemm, (stage, n, k) in enumerate(stages, 1):
        rate = args.get(f"gemm{gemm}_mma_rate")
        costs.append(_mega_moe_mma_cost(device, backend, stage[:2], 2 * compute_rows * k * n, efficiency, rate, gemm))
    gemm1_ops, gemm1_s = costs[0]
    gemm2_ops, gemm2_s = costs[1]
    dispatch_ops = (
        _mega_moe_quant_ops(gemm1.activation_scale, input_rows, hidden) if args["dispatch_mode"] == "internal" else 0
    )
    post_activation_ops = _mega_moe_quant_ops(gemm2.activation_scale, compute_rows, intermediate)
    gp_ops = _SWIGLU_OPS_PER_ELEMENT * compute_rows * intermediate + dispatch_ops + post_activation_ops
    gp_peak = device.gp_ops.get(torch.bfloat16, 0)
    compute_s = gemm1_s + gemm2_s + (gp_ops / (gp_peak * efficiency) if gp_peak else 0.0)

    active = [i for i, count in enumerate(rows) if count > 0]
    memory_bytes = sum(bytes_of_tensor(args[name]) for name in ("hidden_states", "topk_ids", "topk_weights"))
    if (input_scale := args.get("input_scale")) is not None:
        memory_bytes += bytes_of_tensor(input_scale)
    for name in ("w1", "w1_scale", "w1_bias", "w2", "w2_scale", "w2_bias"):
        if tensors := args.get(name):
            memory_bytes += sum(bytes_of_tensor(tensors[i]) for i in active)
    memory_bytes += (
        bytes_of_tensor(info.out)
        if info.out is not None
        else bytes_of_elements(input_rows * hidden, args.get("out_dtype") or torch.bfloat16)
    )
    dispatch_row_bytes = math.ceil(bytes_of_elements(hidden, _PAYLOAD_DTYPES[gemm1.activation]))
    scale_shape, scale_dtype = _scale_metadata(gemm1.activation_scale, (), hidden)
    if scale_dtype is not None:
        dispatch_row_bytes += int(bytes_of_elements(math.prod(scale_shape), scale_dtype))
    comm_s, comm_stats = _estimate_mega_moe_exchange(
        device,
        op_efficiency,
        args["rank"],
        args["rank_group"],
        args["send_splits"],
        args["recv_splits"],
        dispatch_row_bytes,
        int(bytes_of_elements(hidden, torch.bfloat16)),
    )
    has_work = routed_rows or sum(args["send_splits"])
    memory_efficiency = device.memory_efficiency if op_efficiency is None else op_efficiency.memory_efficiency
    memory_bw = device.memory_bandwidth_bytes_ps * memory_efficiency
    memory_s = memory_bytes / memory_bw if memory_bw else 0.0
    # The collective accounts for its own calibrated link latency.
    includes_launch = (
        op_efficiency is not None
        and getattr(op_efficiency, "includes_static_cost", True)
        and (
            (op_efficiency.compute_source == "override" and compute_s > 0)
            or (op_efficiency.memory_source == "override" and memory_s > 0)
        )
    )
    launch_s = device.static_cost.mma_op_cost_s if has_work and not includes_launch else 0.0
    if op_efficiency is not None:
        op_efficiency.compute_applied |= compute_s > 0
        op_efficiency.memory_applied |= memory_s > 0
    return PerformanceModel.Result(
        execution_time_s=max(compute_s, memory_s) + comm_s + launch_s,
        statistics={
            "overlap_model": "max(expert_compute, memory) + 2*all_to_all + 1 launch (single fused kernel)",
            "memory_bytes": memory_bytes,
            "comm_time_s": comm_s,
            "static_cost_time_s": launch_s,
            "compute_time_s": compute_s,
            "memory_access_time_s": memory_s,
            "is_compute_bound": compute_s > memory_s,
            "routed_tokens": routed_rows,
            "compute_rows": compute_rows,
            "active_experts": len(active),
            "mma_ops": gemm1_ops + gemm2_ops,
            "gemm1_mma_ops": gemm1_ops,
            "gemm2_mma_ops": gemm2_ops,
            "gemm1_mma_time_s": gemm1_s,
            "gemm2_mma_time_s": gemm2_s,
            "dispatch_quant_ops": dispatch_ops,
            "post_activation_quant_ops": post_activation_ops,
            **comm_stats,
        },
    )
