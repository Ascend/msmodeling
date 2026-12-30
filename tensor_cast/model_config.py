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

import dataclasses

try:
    # Native in Python 3.11+
    from enum import StrEnum
except ImportError:
    # Fallback for Python 3.10
    from strenum import StrEnum
from typing import Callable, Dict, Iterable, List, Optional, Type, Union

import torch

from torch._subclasses.fake_tensor import FakeTensor
from transformers import PretrainedConfig
from transformers.utils.quantization_config import QuantizationConfigMixin

from .core.quantization.datatypes import MX_QUANT_TYPES, MXFP8_GROUP_SIZE
from .quantize_utils import (
    AttentionQuantType,
    get_torch_dtype_from_quant_type,
    LinearQuantType,
    QuantGranularity,
    QuantScheme,
    validate_hif8_kv_scale,
)
from .utils import get_modules_to_not_convert


@dataclasses.dataclass
class LinearQuantConfig:
    """
    Quantization configuration for PyTorch Linear op.

    The shape of the scale/offset decides the granularity, i.e.
    per-tensor, per-channel or per-group.

    For symmetric quantization, the offset tensor is None.

    For dynamic quantization, the activation scale/offset is None.
    """

    # weight config
    # The scale and offset are computed according to `weight_quant_granularity`
    # and `weight_quant_scheme` if they are not explicitly provided.
    weight_scale: Optional[torch.Tensor] = None
    weight_offset: Optional[torch.Tensor] = None
    weight_transposed: bool = False
    """
    Weight's shape is always in (N, K) following PyTorch's Linear semantics.
    This field sets the contiguous layout: True: (N, K) contiguous, False: (K, N) contiguous
    """
    weight_int4_pack_dim: int = 1
    """The dim to pack two int4 into an int8"""
    weight_group_size: Optional[int] = None
    """Group size for weight quantization along k-dim. For MX formats, it also implies
    the channel group size for activation quantization. The shape of weight_scale
    should be aligned with this setting."""
    weight_quant_granularity: Optional[QuantGranularity] = None
    """Quantization granularity for weight. If None, it is inferred from the shape
    of weight_scale and weight_offset."""
    weight_quant_scheme: QuantScheme = QuantScheme.SYMMETRIC
    """Quantization scheme for weight. If None, it is inferred from whether
    weight_offset is None or not."""

    quant_type: LinearQuantType = LinearQuantType.W8A16

    # activation config
    dynamic_quant_granularity: Optional[QuantGranularity] = None
    dynamic_quant_scheme: QuantScheme = QuantScheme.SYMMETRIC
    activation_scale: Optional[torch.Tensor] = None
    """Scale for static quantization, None for dynamic quantization"""
    activation_offset: Optional[torch.Tensor] = None
    """Offset for static quantization, None for symmetric quantization or dynamic quantization"""

    # output config
    out_dtype: Optional[torch.dtype] = None
    """We deliberately not support output scales and only support out_dtype as
    high-precision dtype (fp16, bf16, fp32) for simplicity. Use-case for quantized
    output is not common."""

    dynamic_quant_out_dtype: torch.dtype = torch.int8
    """Payload dtype emitted by simulated symmetric activation quantization."""

    def clone_qparams(self):
        """Make the scale and offset buffers private to a materialized Linear."""
        qparams = {
            name: tensor.clone()
            for name in (
                "weight_scale",
                "weight_offset",
                "activation_scale",
                "activation_offset",
            )
            if (tensor := getattr(self, name)) is not None
        }
        return dataclasses.replace(self, **qparams) if qparams else self

    def __post_init__(self):
        if self.quant_type == LinearQuantType.HIF8:
            self._validate_hif8()
            return
        if self.weight_quant_granularity is not None and self.dynamic_quant_granularity is None:
            self.dynamic_quant_granularity = self.weight_quant_granularity
        if self.weight_scale is None and self.weight_offset is not None:
            raise ValueError("weight_offset is provided but weight_scale is None, which is invalid")
        if self.weight_scale is None:
            if self.weight_quant_granularity is None:
                self.weight_quant_granularity = QuantGranularity.PER_TENSOR
            if self.weight_quant_scheme is None:
                self.weight_quant_scheme = QuantScheme.SYMMETRIC
        if (
            self.weight_scale is None
            and self.weight_quant_granularity == QuantGranularity.PER_GROUP
            and self.weight_group_size is None
        ):
            raise ValueError(
                "weight_group_size must be provided when weight_quant_granularity is PER_GROUP and "
                "weight_scale is not provided"
            )
        if self.activation_scale is None:
            if self.dynamic_quant_granularity is None:
                self.dynamic_quant_granularity = QuantGranularity.PER_TENSOR
            if self.dynamic_quant_scheme is None:
                self.dynamic_quant_scheme = QuantScheme.SYMMETRIC
        # Validate FP8 configuration
        if self.quant_type == LinearQuantType.FP8:
            if self.dynamic_quant_scheme is not None and self.dynamic_quant_scheme != QuantScheme.SYMMETRIC:
                raise ValueError("FP8 quantization only supports symmetric scheme for activations")
            if self.activation_scale is not None or self.activation_offset is not None:
                raise ValueError("FP8 quantization does not support static activation quantization")

        if self.quant_type in MX_QUANT_TYPES:
            name = self.quant_type.name
            if self.dynamic_quant_granularity != QuantGranularity.PER_GROUP:
                raise ValueError(f"{name} quantization only supports PER_GROUP granularity")
            if self.dynamic_quant_scheme is not None and self.dynamic_quant_scheme != QuantScheme.SYMMETRIC:
                raise ValueError(f"{name} quantization only supports symmetric scheme")
            if self.activation_scale is not None or self.activation_offset is not None:
                raise ValueError(f"{name} quantization does not support static activation quantization")
        if self.quant_type in (LinearQuantType.MXFP8, LinearQuantType.W4A8_MXFP):
            if self.weight_group_size != MXFP8_GROUP_SIZE:
                raise ValueError(f"{self.quant_type.name} requires weight_group_size={MXFP8_GROUP_SIZE}")
            if (
                self.weight_quant_granularity != QuantGranularity.PER_GROUP
                or self.weight_quant_scheme != QuantScheme.SYMMETRIC
            ):
                raise ValueError(f"{self.quant_type.name} requires symmetric PER_GROUP weight quantization")
            if self.weight_offset is not None:
                raise ValueError(f"{self.quant_type.name} does not support weight_offset")
            if self.weight_scale is not None and self.weight_scale.dtype != torch.float8_e8m0fnu:
                raise ValueError(f"{self.quant_type.name} weight_scale must have E8M0 dtype")

    def _validate_hif8(self):
        if self.weight_quant_granularity is None:
            self.weight_quant_granularity = QuantGranularity.PER_CHANNEL
        if self.dynamic_quant_granularity is None:
            self.dynamic_quant_granularity = QuantGranularity.PER_SAMPLE
        if self.weight_quant_granularity not in (
            QuantGranularity.PER_TENSOR,
            QuantGranularity.PER_CHANNEL,
        ):
            raise ValueError("HIF8 weights support PER_TENSOR or PER_CHANNEL granularity")
        if self.dynamic_quant_granularity not in (
            QuantGranularity.PER_TENSOR,
            QuantGranularity.PER_SAMPLE,
        ):
            raise ValueError("HIF8 activations support PER_TENSOR or PER_SAMPLE granularity")
        if self.weight_quant_scheme != QuantScheme.SYMMETRIC or self.dynamic_quant_scheme != QuantScheme.SYMMETRIC:
            raise ValueError("HIF8 only supports symmetric quantization")
        if self.weight_offset is not None or self.activation_offset is not None:
            raise ValueError("HIF8 does not support offsets")
        if self.weight_group_size is not None:
            raise ValueError("HIF8 is not an MX block format; weight_group_size must be None")
        if self.activation_scale is not None and self.activation_scale.numel() != 1:
            raise ValueError("HIF8 static activation_scale must be scalar")
        for scale in (self.weight_scale, self.activation_scale):
            if scale is not None and scale.dtype != torch.float32:
                raise ValueError("HIF8 scales must use float32")
        if self.out_dtype not in (None, torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("HIF8 output must use float16, bfloat16 or float32")


@dataclasses.dataclass
class AttentionQuantConfig:
    """
    Quantization configuration for an attention layer, specifying
    how KV cache is quantized and how the intermediate activation
    tensors are quantized and computed for attention scoring, normalization
    and aggregation.

    For a normal attention implementation, we would have something like below,
    where Q and KV cache are quantized and quant dtype of Q and attention prob
    is aligned with that of KV:

    `out = dequant(quant(softmax(dequant(Q @ K^T)), attention_prob_scale/offset) @ V)`

    TODO: support dynamic quant of query, kv, attention_prob?
    TODO: support different quant dtype of Q and attention_prob from KV
    TODO: support int4 quant
    """

    quant_type: AttentionQuantType = AttentionQuantType.INT8
    kv_scale: Optional[torch.Tensor] = None
    query_scale: Optional[torch.Tensor] = None
    attention_prob_scale: Optional[torch.Tensor] = None

    query_offset: Optional[torch.Tensor] = None
    kv_offset: Optional[torch.Tensor] = None
    attention_prob_offset: Optional[torch.Tensor] = None

    def __post_init__(self):
        if not self.is_hif8_kv:
            return
        if any(x is not None for x in (self.query_offset, self.kv_offset, self.attention_prob_offset)):
            raise ValueError("HIF8 KV cache supports symmetric quantization without offsets")
        if self.kv_scale is None:
            self.kv_scale = torch.tensor(1.0, dtype=torch.float32)
        validate_hif8_kv_scale(self.kv_scale)
        if not self.kv_scale.is_meta and not isinstance(self.kv_scale, FakeTensor):
            if not bool(torch.isfinite(self.kv_scale).all()) or not bool((self.kv_scale > 0).all()):
                raise ValueError("HIF8 KV cache scale must be positive and finite")

    @property
    def is_hif8_kv(self) -> bool:
        """HIF8 storage with BF16 compute, independent of Linear quantization."""
        return self.quant_type == AttentionQuantType.HIF8

    @property
    def is_mxfp_kv(self) -> bool:
        return self.quant_type in (AttentionQuantType.MXFP8, AttentionQuantType.MXFP4)

    def get_quant_dtype(self) -> torch.dtype:
        return get_torch_dtype_from_quant_type(self.quant_type)


@dataclasses.dataclass
class MultiheadLatentAttentionQuantConfig(AttentionQuantConfig):
    """
    Quantization configuration for multihead latent attention (MLA) layer.

    Similar to `AttentionQuantConfig`, but with additional quant params
    for the kv projection.

    Check `tensor_cast.multihead_latent_attention_quant` op for more details.
    """

    kv_projected_scale: Optional[torch.Tensor] = None
    kv_projected_offset: Optional[torch.Tensor] = None
    qk_scale: Optional[torch.Tensor] = None
    qk_offset: Optional[torch.Tensor] = None
    v_scale: Optional[torch.Tensor] = None
    v_offset: Optional[torch.Tensor] = None
    out_scale: Optional[torch.Tensor] = None
    out_offset: Optional[torch.Tensor] = None


# TODO: Implement a quantizer that is compatible with
#  both open-source ecosystems and Ascend, referencing the quantizer in Transformers.


@dataclasses.dataclass
class QuantConfig:
    linear_configs: Dict[str, LinearQuantConfig] = dataclasses.field(default_factory=dict)
    """Per-layer configs: full module path -> LinearQuantConfig"""

    attention_configs: Dict[int, AttentionQuantConfig] = dataclasses.field(default_factory=dict)
    """Per-layer configs: attn_layer_id -> AttentionQuantConfig"""

    modules_to_not_convert: Optional[List[str]] = None

    # TODO: our quant config should be compatible with multiple scenarios.
    #  Get some attr from the quant config instance from config.json
    ori_quant_config: QuantizationConfigMixin = None

    linear_overrides: Dict[str, Optional[LinearQuantConfig]] = dataclasses.field(default_factory=dict)
    """Exact normalized Linear names imported from JSON; None explicitly disables quantization."""
    linear_overrides_from_description: bool = False
    required_linear_exclusions: List[str] = dataclasses.field(default_factory=list)

    linear_override_representatives: Dict[str, str] = dataclasses.field(default_factory=dict, repr=False, compare=False)
    """Logical JSON target -> original path of its representative."""

    def __post_init__(self):
        if self.modules_to_not_convert is None:
            self.modules_to_not_convert = ["lm_head"]

    def update_modules_to_not_convert(self, quant_config: QuantizationConfigMixin):
        self.modules_to_not_convert = get_modules_to_not_convert(quant_config)


class WordEmbeddingTPMode(StrEnum):
    col = "col"
    row = "row"


class InvalidLocalTPError(ValueError):
    """A requested local TP size is incompatible with the candidate topology."""


@dataclasses.dataclass
class ParallelConfig:
    world_size: int = 1
    rank: int = -1
    tensor_parallel_size: int = 1
    data_parallel_size: Optional[int] = None
    pipeline_parallel_size: int = 1
    source_pipeline_parallel_size: Optional[int] = None
    shared_expert_tp_size: int = 1
    qkv_iproj_tp_size: int = 1
    gproj_tp_size: int = 1
    o_proj_tensor_parallel_size: Optional[int] = None
    o_proj_data_parallel_size: Optional[int] = None
    mlp_tensor_parallel_size: Optional[int] = None
    mlp_data_parallel_size: Optional[int] = None
    lmhead_tensor_parallel_size: Optional[int] = None
    lmhead_data_parallel_size: Optional[int] = None
    embedding_parallel: Optional[WordEmbeddingTPMode] = None
    expert_parallel_size: int = 1
    moe_tensor_parallel_size: Optional[int] = None
    moe_data_parallel_size: int = 1
    ulysses_size: int = 1
    vision_tensor_parallel_size: int = 1
    vision_data_parallel_size: Optional[int] = None
    decode_context_parallel_size: int = 1
    """Decode Context Parallel (DCP) size. Reuses the TP communication domain
    (a contiguous sub-slice of each TP group), so it does NOT expand world_size;
    it only layers sequence-sharding semantics onto the TP partitioning. The KV
    cache is sliced along the sequence dimension so per-device per-sequence KV
    occupancy drops to ``1 / decode_context_parallel_size``."""
    prefill_context_parallel_size: int = 1
    """Prefill Context Parallel (PCP) size. Unlike DCP, PCP expands world_size:
    ``world = PCP × TP × DP × PP``. Each PCP rank holds a full TP/EP weight
    shard; KV cache is replicated (not sliced) across PCP ranks. Token dimension
    is split via head-tail (DualChunkSwap) so each rank processes ~L/PCP tokens
    during prefill. PCP is mutually exclusive with ``enable_sequence_parallel``
    in P0."""
    shared_expert_global_tp: bool = False

    def has_attn_tp(self) -> bool:
        return self.tensor_parallel_size > 1

    def has_dcp(self) -> bool:
        return self.decode_context_parallel_size > 1

    def has_pcp(self) -> bool:
        return self.prefill_context_parallel_size > 1

    def has_o_proj_tp(self) -> bool:
        return self.o_proj_tensor_parallel_size > 1

    def has_mlp_tp(self) -> bool:
        return self.mlp_tensor_parallel_size > 1

    def has_lmhead_tp(self) -> bool:
        return self.lmhead_tensor_parallel_size > 1

    def has_ep(self) -> bool:
        return self.expert_parallel_size > 1

    def has_vision_tp(self) -> bool:
        return self.vision_tensor_parallel_size > 1

    def _resolve_parallel_domain(self, tensor_size, data_size, domain_name):
        """Resolve one TP/DP domain under world = TP × DP × PP × PCP."""
        if tensor_size is None:
            tensor_size = self.tensor_parallel_size
        if data_size is None:
            data_size = (
                self.world_size // tensor_size // self.pipeline_parallel_size // self.prefill_context_parallel_size
            )
        if (
            tensor_size * data_size * self.pipeline_parallel_size * self.prefill_context_parallel_size
            != self.world_size
        ):
            raise ValueError(
                f"{domain_name}: tensor_size ({tensor_size}) * data_size ({data_size}) * "
                f"pipeline_parallel_size ({self.pipeline_parallel_size}) * "
                f"prefill_context_parallel_size ({self.prefill_context_parallel_size}) "
                f"must equal world_size ({self.world_size})"
            )
        return tensor_size, data_size

    def __post_init__(self) -> None:
        if self.vision_tensor_parallel_size < 1:
            raise ValueError(f"vision_tensor_parallel_size must be at least 1, got {self.vision_tensor_parallel_size}")
        if self.vision_tensor_parallel_size > self.world_size:
            raise ValueError(
                f"vision_tensor_parallel_size ({self.vision_tensor_parallel_size}) "
                f"must not exceed world_size ({self.world_size})"
            )
        if self.pipeline_parallel_size < 1:
            raise ValueError(f"pipeline_parallel_size must be at least 1, got {self.pipeline_parallel_size}")
        if self.source_pipeline_parallel_size is None:
            self.source_pipeline_parallel_size = self.pipeline_parallel_size
        if self.source_pipeline_parallel_size < 1:
            raise ValueError(
                f"source_pipeline_parallel_size must be at least 1, got {self.source_pipeline_parallel_size}"
            )
        if self.world_size % self.pipeline_parallel_size != 0:
            raise ValueError(
                f"world_size ({self.world_size}) must be divisible by "
                f"pipeline_parallel_size ({self.pipeline_parallel_size})"
            )

        # PCP expands world_size: world = PCP × TP × DP × PP.
        # Validate divisibility before deriving dp_size.
        if self.prefill_context_parallel_size < 1:
            raise ValueError(f"prefill_context_parallel_size ({self.prefill_context_parallel_size}) must be >= 1")
        if (
            self.world_size
            % (self.tensor_parallel_size * self.pipeline_parallel_size * self.prefill_context_parallel_size)
            != 0
        ):
            raise ValueError(
                f"world_size ({self.world_size}) must be divisible by "
                f"tensor_parallel_size ({self.tensor_parallel_size}) * "
                f"pipeline_parallel_size ({self.pipeline_parallel_size}) * "
                f"prefill_context_parallel_size ({self.prefill_context_parallel_size})"
            )

        self.tensor_parallel_size, self.data_parallel_size = self._resolve_parallel_domain(
            self.tensor_parallel_size,
            self.data_parallel_size,
            "attention",
        )

        # Local TP (shared expert / KDA projections) keeps the attention token
        # domain global, so it requires TP = PP = PCP = DCP = 1 and a DP size
        # that each local TP size divides.
        # MoE EP/MC2 spans DP × PCP × TP on vllm-ascend. PCP therefore
        # remains inside the stage-local MoE token domain; only ordinary DP
        # is divided out when deriving data_parallel_size above.
        for name in ("shared_expert_tp_size", "qkv_iproj_tp_size", "gproj_tp_size"):
            size = getattr(self, name)
            if type(size) is not int or size < 1:
                raise ValueError(f"{name} must be a positive integer")
            if size > 1:
                if self.data_parallel_size % size:
                    raise InvalidLocalTPError(f"{name} ({size}) must divide DP size ({self.data_parallel_size})")
                if (
                    self.tensor_parallel_size != 1
                    or self.source_pipeline_parallel_size != 1
                    or self.pipeline_parallel_size != 1
                    or self.prefill_context_parallel_size != 1
                    or self.ulysses_size != 1
                    or self.decode_context_parallel_size != 1
                ):
                    raise InvalidLocalTPError(f"{name} > 1 requires global TP, PP, PCP and DCP sizes of 1")
        moe_world_size = self.world_size // self.pipeline_parallel_size

        # DCP reuses the TP communication domain, so its group is a contiguous
        # sub-slice of each TP group. This requires tp_size to be a multiple of
        # dcp_size (and at least as large). The GQA-only constraint
        # ``num_key_value_heads >= tp_size / dcp_size`` depends on the concrete
        # model and is validated where the model config is available.
        if self.decode_context_parallel_size < 1:
            raise ValueError(f"decode_context_parallel_size ({self.decode_context_parallel_size}) must be >= 1")
        if self.tensor_parallel_size % self.decode_context_parallel_size != 0:
            raise ValueError(
                f"tensor_parallel_size ({self.tensor_parallel_size}) must be divisible by "
                f"decode_context_parallel_size ({self.decode_context_parallel_size})"
            )

        if self.moe_tensor_parallel_size is None:
            self.moe_tensor_parallel_size = moe_world_size // self.moe_data_parallel_size // self.expert_parallel_size
        if self.moe_data_parallel_size * self.moe_tensor_parallel_size * self.expert_parallel_size != moe_world_size:
            raise ValueError(
                f"moe_tensor_parallel_size ({self.moe_tensor_parallel_size}) * "
                f"moe_data_parallel_size ({self.moe_data_parallel_size}) * "
                f"expert_parallel_size ({self.expert_parallel_size}) "
                f"must equal pipeline stage world_size ({moe_world_size}) "
                f"derived from world_size ({self.world_size}) / pipeline_parallel_size ({self.pipeline_parallel_size})"
            )
        self.o_proj_tensor_parallel_size, self.o_proj_data_parallel_size = self._resolve_parallel_domain(
            self.o_proj_tensor_parallel_size,
            self.o_proj_data_parallel_size,
            "o_proj",
        )

        self.mlp_tensor_parallel_size, self.mlp_data_parallel_size = self._resolve_parallel_domain(
            self.mlp_tensor_parallel_size,
            self.mlp_data_parallel_size,
            "mlp",
        )

        self.lmhead_tensor_parallel_size, self.lmhead_data_parallel_size = self._resolve_parallel_domain(
            self.lmhead_tensor_parallel_size,
            self.lmhead_data_parallel_size,
            "lmhead",
        )

        self.vision_tensor_parallel_size, self.vision_data_parallel_size = self._resolve_parallel_domain(
            self.vision_tensor_parallel_size,
            self.vision_data_parallel_size,
            "vision",
        )

    def _normalize_embedding_parallel(self) -> None:
        if self.embedding_parallel is None or self.embedding_parallel == "":
            self.embedding_parallel = None
            return
        if isinstance(self.embedding_parallel, bool):
            self.embedding_parallel = WordEmbeddingTPMode.col if self.embedding_parallel else None
            return
        try:
            self.embedding_parallel = WordEmbeddingTPMode(self.embedding_parallel)
        except ValueError as err:
            raise ValueError(
                f"embedding_parallel must be one of {{'col', 'row'}} or None, got {self.embedding_parallel!r}."
            ) from err


@dataclasses.dataclass(frozen=True)
class MoEFieldNames:
    gate: str = "gate"
    experts: str = "experts"
    shared_experts: Optional[str] = "shared_experts"
    shared_experts_gate: Optional[str] = "shared_experts_gate"
    top_k: Optional[str] = "top_k"
    norm_topk_prob: Optional[str] = "norm_topk_prob"


@dataclasses.dataclass
class MoEConfig:
    module_name: str
    fused_moe_cls: Optional[Type["FusedMoEBase"]] = None  # noqa: F821
    field_names: MoEFieldNames = MoEFieldNames()
    gate_returns_raw_logits: bool = False
    """whether the gate module returns raw logits or (topk_indices, topk_weights) tuple"""
    gate_router: Optional[Callable[..., tuple[torch.Tensor, torch.Tensor]]] = None
    """optional model-specific router callback returning (topk_indices, topk_weights)"""
    # TODO: add expert-parallel configuration
    enable_redundant_experts: bool = False
    enable_external_shared_experts: bool = False
    host_external_shared_experts: bool = False
    num_experts_key: Union[str, List[str]] = "num_experts"
    route_after_dp_transform: bool = False
    """On the shared-expert global TP path, route() is called after
    _dp_transform_enter() instead of before. Required for models where DP≠EP
    to avoid routing on tokens that will be discarded by DP slicing."""
    dispatch_with_quant: bool = False
    """Ascend V4 W8A8 EP sends per-token scales and INT8 activations separately."""
    swiglu_limit: Optional[float] = None
    """Checkpoint clamp scalar for the fused expert activation, when specified."""
    _expert_capacity_weight: int = 2
    """Weight of the expert capacity estimate relative to the expected maximum."""


@dataclasses.dataclass(frozen=True)
class MlaFieldNames:
    config: str = "config"
    layer_idx: str = "layer_idx"
    num_heads: str = "num_heads"
    q_lora_rank: str = "q_lora_rank"
    qk_nope_head_dim: str = "qk_nope_head_dim"
    qk_rope_head_dim: str = "qk_rope_head_dim"
    qk_head_dim: str = "qk_head_dim"
    kv_lora_rank: str = "kv_lora_rank"
    v_head_dim: str = "v_head_dim"
    q_proj: Optional[str] = "q_proj"
    q_a_proj: Optional[str] = "q_a_proj"
    q_b_proj: Optional[str] = "q_b_proj"
    kv_a_proj_with_mqa: str = "kv_a_proj_with_mqa"
    kv_b_proj: Optional[str] = "kv_b_proj"
    o_proj: str = "o_proj"
    q_a_layernorm: Optional[str] = "q_a_layernorm"
    kv_a_layernorm: str = "kv_a_layernorm"

    def __post_init__(self):
        if self.q_proj is None and (self.q_a_proj is None or self.q_b_proj is None or self.q_a_layernorm is None):
            raise ValueError("Either q_proj or all of q_a_proj/q_b_proj/q_a_layernorm must be specified")


@dataclasses.dataclass
class MlaConfig:
    module_name: str
    mla_cls: Optional[Type["MultiheadLatentAttentionBase"]] = None  # noqa: F821
    field_names: MlaFieldNames = MlaFieldNames()
    enable_dsa_cp: bool = False
    """Keep DSA q_b_proj/kv_b_proj and o_proj replicated for MLA context parallelism."""
    use_paged_kv_cache: bool = False
    """Use the V4 paged-cache and INT8 indexer operator contract."""


@dataclasses.dataclass
class MtpConfig:
    num_mtp_layers: int
    # None for auto mode, we would use the last decoder layer
    # class name as the mtp block module name
    mtp_block_module_name: Optional[str] = None
    num_speculative_tokens: Optional[int] = None
    mtp_attention_layer_type: Optional[str] = None
    """Attention layer type for appended MTP blocks; None keeps the final target layer type."""
    share_target_lm_head: bool = False
    """Bind the target LM head into the draft instead of allocating a second vocab projection."""

    @property
    def speculative_token_count(self) -> int:
        """Return rollout length independently of the checkpoint's block count."""
        if self.num_speculative_tokens is None:
            return self.num_mtp_layers
        count = max(int(self.num_speculative_tokens), 0)
        if count and self.num_mtp_layers <= 0:
            raise ValueError("A positive MTP rollout requires at least one physical layer")
        return count


@dataclasses.dataclass
class DflashConfig:
    """Unified Dflash draft modeling config; see Wiki RFC ``rfc_dflash_support_zh.md``."""

    dflash_block_size: int = 8
    num_draft_layers: int = 6
    dflash_acceptance_length: float = 5.0
    sliding_window: Optional[int] = 2048
    aux_hidden_state_layer_ids: Optional[List[int]] = None
    draft_model_config_path: Optional[str] = None
    # Filled at enable time for modeling shapes / shard.
    context_length: int = 0
    layer_types: Optional[List[str]] = None

    def __post_init__(self):
        if self.dflash_block_size < 2:
            raise ValueError(f"dflash_block_size must be >= 2, got {self.dflash_block_size}")
        if self.num_draft_layers <= 0:
            raise ValueError(f"num_draft_layers must be positive, got {self.num_draft_layers}")
        if self.dflash_acceptance_length is None:
            self.dflash_acceptance_length = 5.0
        max_accept = float(self.dflash_block_size - 1)
        if self.dflash_acceptance_length > max_accept:
            self.dflash_acceptance_length = max_accept
        if self.dflash_acceptance_length < 0:
            raise ValueError(f"dflash_acceptance_length must be non-negative, got {self.dflash_acceptance_length}")
        if self.aux_hidden_state_layer_ids is not None and not self.aux_hidden_state_layer_ids:
            raise ValueError("aux_hidden_state_layer_ids must be non-empty when provided")

    @property
    def num_selected_layers(self) -> int:
        if self.aux_hidden_state_layer_ids:
            return len(self.aux_hidden_state_layer_ids)
        raise ValueError("aux_hidden_state_layer_ids is not set")


@dataclasses.dataclass
class DsparkConfig:
    """DSpark modeling config; see Wiki RFC ``rfc_throughoutput_dflash-dspark_suppport.md``.

    Structural draft fields mirror Dflash; Markov/Confidence are DSpark-only.
    """

    dspark_block_size: int = 8
    adaptive_verification: bool = False
    num_draft_layers: int = 6
    dspark_acceptance_length: float = 5.0
    sliding_window: Optional[int] = 2048
    aux_hidden_state_layer_ids: Optional[List[int]] = None
    draft_model_config_path: Optional[str] = None
    context_length: int = 0
    layer_types: Optional[List[str]] = None
    sample_from_anchor: bool = True
    markov_rank: int = 256
    markov_rank_override: int | None = None
    markov_head_override: str | None = None
    markov_head_type: str = "vanilla"
    enable_confidence_head: bool = True
    confidence_head_with_markov: bool = True

    def __post_init__(self):
        if self.dspark_block_size < 2:
            raise ValueError(f"dspark_block_size must be >= 2, got {self.dspark_block_size}")
        if self.num_draft_layers <= 0:
            raise ValueError(f"num_draft_layers must be positive, got {self.num_draft_layers}")
        if self.dspark_acceptance_length is None:
            self.dspark_acceptance_length = 5.0
        if self.markov_rank < 0:
            raise ValueError(f"markov_rank must be non-negative, got {self.markov_rank}")
        if self.markov_head_type not in ("vanilla", "gated", "rnn"):
            raise ValueError(f"markov_head_type must be one of vanilla/gated/rnn, got {self.markov_head_type!r}")
        # RFC: clamp acceptance to n (= block_size - 1), unified with Dflash.
        max_accept = float(self.dspark_block_size - 1)
        if self.dspark_acceptance_length > max_accept:
            self.dspark_acceptance_length = max_accept
        if self.dspark_acceptance_length < 0:
            raise ValueError(f"dspark_acceptance_length must be non-negative, got {self.dspark_acceptance_length}")
        if self.aux_hidden_state_layer_ids is not None and not self.aux_hidden_state_layer_ids:
            raise ValueError("aux_hidden_state_layer_ids must be non-empty when provided")

    @property
    def num_selected_layers(self) -> int:
        if self.aux_hidden_state_layer_ids:
            return len(self.aux_hidden_state_layer_ids)
        raise ValueError("aux_hidden_state_layer_ids is not set")

    def to_dflash_config(self) -> DflashConfig:
        """Structural DflashConfig for backbone build (acceptance clamped to B-1 for DflashConfig)."""
        accept = min(float(self.dspark_acceptance_length), float(self.dspark_block_size - 1))
        return DflashConfig(
            dflash_block_size=int(self.dspark_block_size),
            num_draft_layers=int(self.num_draft_layers),
            dflash_acceptance_length=accept,
            sliding_window=self.sliding_window,
            aux_hidden_state_layer_ids=(
                list(self.aux_hidden_state_layer_ids) if self.aux_hidden_state_layer_ids else None
            ),
            draft_model_config_path=self.draft_model_config_path,
            context_length=int(self.context_length or 0),
            layer_types=list(self.layer_types) if self.layer_types else None,
        )


class RemoteSource(StrEnum):
    huggingface = "huggingface"
    modelscope = "modelscope"


class AttentionBackend(StrEnum):
    dense = "dense"
    block_sparse_attention = "block_sparse_attention"


DEFAULT_BLOCK_SPARSE_ATTENTION_BLOCK_SIZE = 128


@dataclasses.dataclass
class AttentionRoutePlan:
    backend: AttentionBackend = AttentionBackend.dense
    block_size: int = DEFAULT_BLOCK_SPARSE_ATTENTION_BLOCK_SIZE
    sparsity: float = 0.0

    def __post_init__(self):
        self.backend = AttentionBackend(self.backend)
        if self.block_size <= 0:
            raise ValueError("attention block size must be positive")
        if not 0.0 <= self.sparsity < 1.0:
            raise ValueError("attention sparsity must be in [0.0, 1.0)")
        if self.backend == AttentionBackend.dense:
            if self.sparsity != 0.0:
                raise ValueError("dense attention requires sparsity to be 0.0")
            if self.block_size != DEFAULT_BLOCK_SPARSE_ATTENTION_BLOCK_SIZE:
                raise ValueError(f"dense attention requires block size {DEFAULT_BLOCK_SPARSE_ATTENTION_BLOCK_SIZE}")


@dataclasses.dataclass
class ModelConfig:
    parallel_config: ParallelConfig
    quant_config: QuantConfig
    dtype: torch.dtype = torch.half
    cache_rotary_embedding: bool = True
    moe_config: Optional[MoEConfig] = None
    mla_config: Optional[MlaConfig] = None
    mtp_config: Optional[MtpConfig] = None
    dflash_config: Optional[DflashConfig] = None
    dspark_config: Optional[DsparkConfig] = None
    attention_cls: Optional[Type["AttentionBase"]] = None  # noqa: F821
    quant_linear_cls: Optional[Type["QuantLinearBase"]] = None  # noqa: F821
    hf_config: Optional[PretrainedConfig] = None
    trust_remote_code: bool = True
    remote_source: str = RemoteSource.huggingface

    num_hidden_layers_override: int = 0
    """Override hf_config.num_hidden_layers, useful for speeding up sanity tests
    with small overrides for very large models."""
    enable_repetition: bool = False
    """Transformer models have repetitive patterns. This configuration flag tells TensorCast
    whether to automatically detect and leverage the repetition patterns to reduce the
    performance estimation cost. This is especially helpful for large models."""
    is_compile_enabled: bool = False
    """Whether the model will be compiled after construction. Compiled MTP layers
    must run directly because region replay can lose its begin marker."""
    profile_provider: Optional[Callable[[str], object]] = None
    """Callable returning the ModelProfile for a model_type, injected by the
    caller (ConfigResolver) so this module never imports the model registry."""
    device_name: Optional[str] = None

    def __post_init__(self):
        # TODO: Use Pydantic to add data validation.
        if self.num_hidden_layers_override < 0:
            self.num_hidden_layers_override = 0
        if self.mtp_config is not None and self.dflash_config is not None:
            raise ValueError("Dflash and MTP are mutually exclusive")
        if self.mtp_config is not None and self.dspark_config is not None:
            raise ValueError("DSpark and MTP are mutually exclusive")
        if self.dflash_config is not None and self.dspark_config is not None:
            raise ValueError("DSpark and Dflash are mutually exclusive")

    def has_draft_spec(self) -> bool:
        return self.dflash_config is not None or self.dspark_config is not None

    def draft_num_layers(self) -> int:
        if self.dspark_config is not None:
            return int(self.dspark_config.num_draft_layers)
        if self.dflash_config is not None:
            return int(self.dflash_config.num_draft_layers)
        return 0

    def draft_block_size(self) -> int:
        if self.dspark_config is not None:
            return int(self.dspark_config.dspark_block_size)
        if self.dflash_config is not None:
            return int(self.dflash_config.dflash_block_size)
        return 0

    def _model_profile(self):
        hf_config = self.hf_config
        model_type = getattr(hf_config, "model_type", None) if hf_config is not None else None
        if not model_type or self.profile_provider is None:
            return None
        return self.profile_provider(str(model_type))

    def support(self, features: Union[str, Iterable[str]], mode: str = "isAny") -> Optional[bool]:
        """Return whether the model supports the given capability feature(s).

        ``features`` may be one feature string or several. ``mode`` combines
        multiple results: ``"isAny"`` (default) is True when any feature is
        supported, ``"isAll"`` is True only when every feature is supported.
        Undefined features (not declared on the profile) follow three-valued
        logic: ``isAny`` returns None when no feature is True and some are
        undefined (False only when every feature is explicitly False),
        ``isAll`` returns None only when no feature is False and some are
        undefined.
        """
        if mode not in ("isAny", "isAll"):
            raise ValueError(f"support mode must be 'isAny' or 'isAll', got {mode!r}")
        if isinstance(features, str):
            requested = (features,)
        else:
            requested = tuple(features)
        if not requested:
            return None
        profile = self._model_profile()
        values = [profile.support(feature) if profile is not None else None for feature in requested]
        if mode == "isAny":
            if any(value is True for value in values):
                return True
            if all(value is False for value in values):
                return False
            return None
        if any(value is False for value in values):
            return False
        if all(value is True for value in values):
            return True
        return None

    def support_of(self, category: str, as_text: bool = False):
        """Return the capability declaration for ``category``.

        Returns a ``{feature: bool}`` dict (or None when undeclared). With
        ``as_text=True`` returns a readable text summary instead.
        """
        profile = self._model_profile()
        status = profile.support_of(category) if profile is not None else None
        if not as_text:
            return status
        if status is None:
            return f"{category}: undefined"
        details = ", ".join(f"{feature}={value}" for feature, value in status.items())
        return f"{category}: {details}"

    def unsupported_message(self, what: str) -> str:
        hf_config = self.hf_config
        model_type = str(getattr(hf_config, "model_type", "")) if hf_config is not None else ""
        return f"Model {model_type!r} does not support the {what}."


def config_has_draft_spec(model_config) -> bool:
    """True when DFlash/DSpark is enabled. Safe for ModelConfig and test doubles."""
    checker = getattr(model_config, "has_draft_spec", None)
    if callable(checker):
        return bool(checker())
    return (
        getattr(model_config, "dflash_config", None) is not None
        or getattr(model_config, "dspark_config", None) is not None
    )


@dataclasses.dataclass(frozen=True)
class DiffusersPipelineMetadata:
    pipeline_class: str
    contract_version: str
    vision_num_semantic_tokens: int
    vision_states_dim: int


@dataclasses.dataclass
class DiffusersConfig:
    model_path: Optional[str] = None
    pipeline_metadata: Optional[DiffusersPipelineMetadata] = None
    text_config: Optional[Type["DiffusersTextConfig"]] = None
    transformer_config: Optional[Type["DiffusersTransformerConfig"]] = None
    vae_config: Optional[Type["DiffusersVaeConfig"]] = None
    image_dispatch_validated: bool = False


@dataclasses.dataclass
class DiffusersTextConfig:
    parallel_config: ParallelConfig
    quant_config: QuantConfig
    dtype: torch.dtype = torch.float16
    config_json: Optional[str] = None
    model_config: Optional[dict] = None


@dataclasses.dataclass
class DiffusersTransformerConfig:
    parallel_config: ParallelConfig
    quant_config: QuantConfig
    dtype: torch.dtype = torch.float16
    config_json: Optional[str] = None
    model_config: Optional[dict] = None
    attention_cls: Optional[Type["AttentionBase"]] = None  # noqa: F821
    quant_linear_cls: Optional[Type["QuantLinearBase"]] = None  # noqa: F821


@dataclasses.dataclass
class DiffusersVaeConfig:
    parallel_config: ParallelConfig
    quant_config: QuantConfig
    dtype: torch.dtype = torch.float16
    config_json: Optional[str] = None
    model_config: Optional[dict] = None
