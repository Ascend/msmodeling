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

import logging
import math
from typing import Optional, Union

import torch
from torch import nn
from torch.func import functional_call

from ..parallel_group import ParallelGroup
from ..quantize_utils import LinearQuantType, QuantGranularity
from ..utils import exact_division
from .quant_linear import QuantLinearBase
from .utils import get_partial_sharded, ModelWrapperBase

logger = logging.getLogger(__name__)


class InvalidHeadParallelismError(ValueError):
    """The attention head count is incompatible with tensor parallelism."""


def replace_with_sharded_tensor(
    module: nn.Module,
    attr: str,
    tp_size: int,
    tp_rank: int,
    is_quant: bool = False,
    dim: int = 0,
    head_num: Optional[int] = None,
):
    orig_attr = getattr(module, attr)
    shard_attr = get_partial_sharded(orig_attr, tp_size, tp_rank, dim, head_num).contiguous()

    if not is_quant:
        shard_attr = nn.Parameter(shard_attr, requires_grad=orig_attr.requires_grad)

    setattr(module, attr, shard_attr)


def get_qparam_shard_dim(tensor: torch.Tensor, weight_dim: int) -> int:
    if tensor.ndim <= 1:
        return 0
    if tensor.ndim <= weight_dim:
        return tensor.ndim - 1
    return weight_dim


def get_pcp_o_projection_group_size(linear: QuantLinearBase) -> Optional[int]:
    """Return the logical K block size, or None for replicated weight qparams."""
    if linear.group_size is not None:
        return linear.group_size
    if linear.quant_config.weight_quant_granularity == QuantGranularity.PER_GROUP:
        return linear.quant_config.weight_group_size
    return None


class ParallelLinearBase(ModelWrapperBase):
    """
    A parallel linear layer that replaces a standard torch.nn.Linear layer.
    It handles different tensor parallel types.
    """

    def __init__(self, linear_layer: Union[torch.nn.Linear, QuantLinearBase]):
        super().__init__(linear_layer)
        self.in_features = linear_layer.in_features
        self.out_features = linear_layer.out_features
        if isinstance(linear_layer, QuantLinearBase):
            self.inner_weight_name = "qweight"
            self.is_quant = True
        else:
            self.inner_weight_name = "weight"
            self.is_quant = False

        self.inner_bias_name = "bias"

    def create_weights(self):
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class RowParallelLinear(ParallelLinearBase):
    """Row projection with optional TP×PCP residency and a combined reduction.

    For TP×PCP, pass the combined group as ``tp_group`` and the K-shard index
    in TP-major order as ``pcp_shard_rank``. If ``pcp_input_group`` is set,
    the input is already TP-local and only its PCP coordinate is sliced.
    """

    def __init__(
        self,
        linear_layer: Union[torch.nn.Linear, QuantLinearBase],
        tp_group: ParallelGroup,
        global_tp_group: ParallelGroup,
        head_num: Optional[int] = None,
        slice_input_by_last_dim: bool = False,
        reduce_output: bool = True,
        gather_slice_data: Optional[bool] = None,
        disable_tp: bool = False,
        exchange_owner_tokens: bool = False,
        *,
        pcp_shard_rank: Optional[int] = None,
        pcp_input_group: Optional[ParallelGroup] = None,
    ):
        super().__init__(linear_layer)
        self.tp_group = tp_group
        self.disable_tp = disable_tp
        self.tp_size = 1 if disable_tp else self.tp_group.world_size
        self.pcp_shard_rank = pcp_shard_rank
        self.pcp_input_group = pcp_input_group
        self.tp_rank = 0 if disable_tp else self.tp_group.rank_in_group
        if pcp_shard_rank is not None:
            self.tp_rank = pcp_shard_rank
        if head_num is None:
            self.in_features_per_partition = math.ceil(self.in_features / self.tp_size)
        else:
            if head_num % self.tp_size != 0:
                message = f"RowParallelLinear requires head_num={head_num} to be divisible by tp_size={self.tp_size}"
                logger.warning(message)
                raise InvalidHeadParallelismError(message)
            self.in_features_per_partition = self.in_features // self.tp_size

        self.out_features_per_partition = self.out_features
        self.head_num = head_num
        self.create_weights()
        self.tp_group = tp_group
        self.global_tp_group = global_tp_group
        auto_gather_slice_data = self.tp_size > 1 and self.global_tp_group.world_size != self.tp_size
        self.gather_slice_data = auto_gather_slice_data if gather_slice_data is None else gather_slice_data
        self.slice_input_by_last_dim = slice_input_by_last_dim
        self.reduce_output = reduce_output
        self.exchange_owner_tokens = exchange_owner_tokens

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"tp_size={self.tp_size}, "
            f"disable_tp={self.disable_tp}, reduce_output={self.reduce_output}, "
            f"gather_slice_data={self.gather_slice_data}"
        )

    def create_weights(self, dim: int = 1):
        replace_with_sharded_tensor(
            self._inner,
            self.inner_weight_name,
            self.tp_size,
            self.tp_rank,
            self.is_quant,
            dim=dim,
            head_num=self.head_num,
        )
        if getattr(self._inner, self.inner_bias_name, None) is not None:  # noqa: SIM102
            # need to check
            if self.tp_rank != 0:
                setattr(self._inner, self.inner_bias_name, None)

        # Row TP splits K, while HIF8's 1D scales index output channels N.
        # Every rank therefore retains all N scales for its partial products.
        replicate_hif8_scale = (
            self.is_quant
            and self._inner.quant_config.quant_type == LinearQuantType.HIF8
            and dim == 1
            and self._inner.weight_scale.ndim == 1
        )
        if self.is_quant and self.pcp_shard_rank is not None:
            # Scalar and output-channel qparams apply to every K shard.
            group_size = get_pcp_o_projection_group_size(self._inner)
            if group_size is not None and self.tp_size > 1:
                exact_division(self.in_features_per_partition, group_size)
                groups = exact_division(self.in_features, group_size)
                for name in ("weight_scale", "weight_offset"):
                    qparam = getattr(self._inner, name)
                    if qparam is not None:
                        if qparam.ndim == 0 or qparam.shape[-1] != groups:
                            raise ValueError(f"TP×PCP row projection {name} does not match the K groups")
                        replace_with_sharded_tensor(self._inner, name, self.tp_size, self.tp_rank, True, dim=-1)
        elif (
            self.is_quant
            and not replicate_hif8_scale
            and self._inner.weight_scale.ndim > 0
            and self._inner.weight_scale.shape[0] > 0
        ):
            scale_dim = get_qparam_shard_dim(self._inner.weight_scale, dim)
            replace_with_sharded_tensor(
                self._inner,
                "weight_scale",
                self.tp_size,
                self.tp_rank,
                self.is_quant,
                dim=scale_dim,
            )
            if self._inner.weight_offset is not None:
                offset_dim = get_qparam_shard_dim(self._inner.weight_offset, dim)
                replace_with_sharded_tensor(
                    self._inner,
                    "weight_offset",
                    self.tp_size,
                    self.tp_rank,
                    self.is_quant,
                    dim=offset_dim,
                )

        self._inner.in_features = self.in_features_per_partition

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.exchange_owner_tokens:
            from .kimi_k31_local_tp import exchange_owner_output_shards

            exchanged = exchange_owner_output_shards(x, self.tp_group)
            projected = self._inner(exchanged)
            return self.tp_group.reduce_scatter(projected, dim=0).reshape(*x.shape[:-1], self.out_features)
        if getattr(self, "kimi_k31_local_output", False):
            from .kimi_k31_local_tp import local_output_projection

            return local_output_projection(x, self).reshape(*x.shape[:-1], self.out_features)
        if self.gather_slice_data and x.shape[-1] != self.in_features:
            x = self.global_tp_group.all_gather(x)
            x = x[..., : self.in_features]

        if self.gather_slice_data:
            origin_shape = x.shape
            if len(origin_shape) == 3:
                x = x.view(-1, *origin_shape[2:])
            x = self.global_tp_group.slice(x, dim=0)
            x = self.tp_group.all_gather(x, dim=0)

        if self.pcp_input_group is not None:
            if x.shape[-1] != self.in_features_per_partition * self.pcp_input_group.world_size:
                raise ValueError("TP×PCP row projection requires the full TP-local activation width")
            x = self.pcp_input_group.slice(x, dim=-1)
        elif self.gather_slice_data or self.slice_input_by_last_dim:
            x = get_partial_sharded(x, self.tp_size, self.tp_rank, dim=-1)

        output = self._inner(x)
        if self.reduce_output and self.tp_size > 1:
            output = self.tp_group.all_reduce(output)

        if self.gather_slice_data:
            output = self.tp_group.slice(output, dim=0)
            output = self.global_tp_group.all_gather(output, dim=0)
            if len(origin_shape) == 3:
                output = output.view(*origin_shape[:2], *output.shape[1:])

        return output


class PcpWeightSwitchLinear(ParallelLinearBase):
    """Row-parallel linear whose PCP shard is resident-weight only.

    vllm-ascend shards the full-attention ``o_proj`` weight over the PCP group
    to save resident memory (``enable_pcp_o_proj_weight_sharding``), but a PCP
    rank holds a different token slice, so the sharded weight cannot be paired
    with an activation all_reduce: the partial products belong to different
    tokens and do not combine. The prefill path therefore switches to
    ``FULL_WEIGHT`` -- ``all_gather`` the resident shards, run the projection
    with the full TP-local input width on this rank's own tokens, and reduce
    only over TP.

    The resident weight is ``1 / (TP * PCP)`` of the full matrix, the
    gathered weight is the execution-time temporary (counted as an activation
    by the memory tracker), and the PCP all_gather is billed on the gathered
    matrix size. The TP all_reduce and bias placement follow
    :class:`RowParallelLinear`.
    """

    def __init__(
        self,
        linear_layer: Union[torch.nn.Linear, QuantLinearBase],
        tp_group: ParallelGroup,
        pcp_group: ParallelGroup,
        head_num: Optional[int] = None,
        reduce_output: bool = True,
    ):
        super().__init__(linear_layer)
        self.tp_group = tp_group
        self.pcp_group = pcp_group
        self.tp_size = tp_group.world_size
        self.tp_rank = tp_group.rank_in_group
        self.pcp_size = pcp_group.world_size
        self.pcp_rank = pcp_group.rank_in_group
        self.reduce_output = reduce_output
        if head_num is None:
            self.in_features_per_partition = math.ceil(self.in_features / self.tp_size)
        else:
            if head_num % self.tp_size != 0:
                message = (
                    f"PcpWeightSwitchLinear requires head_num={head_num} to be divisible by tp_size={self.tp_size}"
                )
                logger.warning(message)
                raise InvalidHeadParallelismError(message)
            self.in_features_per_partition = self.in_features // self.tp_size
        self.out_features_per_partition = self.out_features
        self.head_num = head_num
        # (attribute, dim) pairs that only exist to save resident memory and
        # must be gathered back before the projection.
        self.pcp_sharded_attrs: list[tuple[str, int]] = []
        self.create_weights()

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"tp_size={self.tp_size}, pcp_size={self.pcp_size}, "
            f"reduce_output={self.reduce_output}"
        )

    def create_weights(self, dim: int = 1):
        self._shard_weight_attr(self.inner_weight_name, dim, dim, head_num=self.head_num)
        # The bias stays replicated: it is added once after the reductions, so
        # the prefill (TP only) and decode (TP x PCP) strategies can share it.

        # Row TP splits K, while HIF8's 1D scales index output channels N.
        # Every rank therefore retains all N scales for its partial products.
        replicate_hif8_scale = (
            self.is_quant
            and self._inner.quant_config.quant_type == LinearQuantType.HIF8
            and dim == 1
            and self._inner.weight_scale.ndim == 1
        )
        if (
            self.is_quant
            and not replicate_hif8_scale
            and self._inner.weight_scale.ndim > 0
            and self._inner.weight_scale.shape[0] > 0
        ):
            scale_dim = get_qparam_shard_dim(self._inner.weight_scale, dim)
            self._shard_weight_attr("weight_scale", scale_dim, scale_dim)
            if self._inner.weight_offset is not None:
                offset_dim = get_qparam_shard_dim(self._inner.weight_offset, dim)
                self._shard_weight_attr("weight_offset", offset_dim, offset_dim)

        self._inner.in_features = self.in_features_per_partition

    def _shard_weight_attr(self, attr: str, tp_dim: int, pcp_dim: int, head_num: Optional[int] = None):
        """Shard one resident tensor over TP, then over PCP for memory only."""
        tensor = getattr(self._inner, attr, None)
        if tensor is None:
            return
        replace_with_sharded_tensor(
            self._inner, attr, self.tp_size, self.tp_rank, self.is_quant, dim=tp_dim, head_num=head_num
        )
        if self.pcp_size <= 1:
            return
        tp_local = getattr(self._inner, attr)
        # The PCP gather must reconstruct the TP-local tensor exactly; a padded
        # shard would feed a wider weight than the activation it multiplies.
        if tp_local.shape[pcp_dim] % self.pcp_size != 0:
            raise ValueError(
                f"PCP o_proj weight sharding needs {attr} dim {pcp_dim} "
                f"({tp_local.shape[pcp_dim]}) divisible by pcp_size ({self.pcp_size})"
            )
        replace_with_sharded_tensor(self._inner, attr, self.pcp_size, self.pcp_rank, self.is_quant, dim=pcp_dim)
        self.pcp_sharded_attrs.append((attr, pcp_dim))

    def gather_full_weight(self) -> dict:
        """Gather the resident PCP shards back into this invocation's weights.

        The measured PCP SFA layer issues the o_proj weight (and MXFP8 scale)
        all-gathers *before* the attention kernel, then runs the projection with
        the gathered weight after the kernel. ``forward`` accepts the result so
        the gather is billed once, at the measured position.
        """
        return {
            attr: self.pcp_group.all_gather(getattr(self._inner, attr), dim=dim) for attr, dim in self.pcp_sharded_attrs
        }

    def forward(self, x: torch.Tensor, is_prefill: bool = True, full_weight: Optional[dict] = None) -> torch.Tensor:
        """Project ``x`` with the FULL_WEIGHT (prefill) or SHARDED (decode) path.

        Prefill tokens differ across PCP ranks, so the resident shards must be
        gathered back before the projection. Decode tokens are replicated, so
        the ordinary row-parallel path (activation sharded over TP x PCP,
        partial sums reduced) is correct and cheaper.
        """
        overrides = {}
        if full_weight is not None:
            overrides = full_weight
        elif is_prefill or self.pcp_size <= 1:
            overrides = self.gather_full_weight()
        else:
            # ``x`` already carries the TP-local head width; only the extra
            # PCP resident shard has to be taken out of the activation.
            x = get_partial_sharded(x, self.pcp_size, self.pcp_rank, dim=-1)
        bias = getattr(self._inner, self.inner_bias_name, None)
        if bias is not None:
            # Add the bias once after the reductions instead of once per rank.
            overrides[self.inner_bias_name] = None
        # ``functional_call`` substitutes the gathered weight for this one
        # invocation, so the layer keeps no mutable weight state inside the
        # compiled graph (a plain setattr would graph-break under torch.compile).
        output = functional_call(self._inner, overrides, (x,)) if overrides else self._inner(x)
        if self.reduce_output and self.tp_size > 1:
            output = self.tp_group.all_reduce(output)
        if not is_prefill and self.pcp_size > 1:
            output = self.pcp_group.all_reduce(output)
        if bias is not None:
            output = output + bias
        return output


class ColumnParallelLinear(ParallelLinearBase):
    def __init__(
        self,
        linear_layer: Union[torch.nn.Linear, QuantLinearBase],
        tp_group: ParallelGroup,
        global_tp_group: ParallelGroup,
        head_num: Optional[int] = None,
        is_replicable: bool = False,
        gather_output: bool = False,
        dim: int = 0,
        gather_slice_data: Optional[bool] = None,
        disable_tp: bool = False,
        exchange_owner_logits: bool = False,
        section_heads: Optional[tuple[int, ...]] = None,
        section_widths: Optional[tuple[int, ...]] = None,
    ):
        super().__init__(linear_layer)
        self.tp_group = tp_group
        self.disable_tp = disable_tp
        self.tp_size = 1 if disable_tp else self.tp_group.world_size
        self.tp_rank = 0 if disable_tp else self.tp_group.rank_in_group
        self.in_features_per_partition = self.in_features
        self.section_heads = section_heads
        if section_widths is not None and section_heads is None:
            raise ValueError("section_widths requires section_heads")
        if section_heads is not None:
            if head_num is not None or not section_heads or any(n <= 0 for n in section_heads):
                raise ValueError("section_heads requires positive counts and cannot be combined with head_num")
            if any(n % self.tp_size for n in section_heads):
                raise InvalidHeadParallelismError("Each projection section must divide evenly across TP ranks")
            head_num = sum(section_heads)
            if section_widths is None:
                unit = exact_division(self.out_features, head_num)
                section_widths = tuple(count * unit for count in section_heads)
            if len(section_widths) != len(section_heads) or sum(section_widths) != self.out_features:
                raise ValueError("section_widths must cover the output and match section_heads")
            if any(width <= 0 or width % count for width, count in zip(section_widths, section_heads)):
                raise ValueError("Each projection section must contain whole heads")
            self.out_features_per_partition = self.out_features // self.tp_size
        elif head_num is None:
            self.out_features_per_partition = math.ceil(self.out_features / self.tp_size)
        else:
            head_size = exact_division(self.out_features, head_num)
            if is_replicable and head_num < self.tp_size:
                if self.tp_size % head_num != 0:
                    message = (
                        f"ColumnParallelLinear replication requires tp_size={self.tp_size} "
                        f"to be divisible by head_num={head_num}"
                    )
                    logger.warning(message)
                    raise InvalidHeadParallelismError(message)
                self.out_features_per_partition = head_size
            else:
                if head_num % self.tp_size != 0:
                    message = (
                        f"ColumnParallelLinear requires head_num={head_num} to be divisible by tp_size={self.tp_size}"
                    )
                    logger.warning(message)
                    raise InvalidHeadParallelismError(message)
                self.out_features_per_partition = self.out_features // self.tp_size

        self.section_widths = section_widths
        self.head_num = head_num
        self.create_weights(dim=dim)
        self.tp_group = tp_group
        self.global_tp_group = global_tp_group
        auto_gather_slice_data = self.tp_size > 1 and self.global_tp_group.world_size != self.tp_size
        self.gather_slice_data = auto_gather_slice_data if gather_slice_data is None else gather_slice_data
        self.gather_output = gather_output
        self.exchange_owner_logits = exchange_owner_logits

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"tp_size={self.tp_size}, "
            f"disable_tp={self.disable_tp}, gather_output={self.gather_output}, "
            f"gather_slice_data={self.gather_slice_data}"
        )

    def _shard_output_rows(self, dim: int):
        """Keep local rows of each projection and their per-row quantization parameters together."""
        counts = self.section_heads or (self.head_num,)
        widths = self.section_widths or (self.out_features,)
        names = [self.inner_weight_name, self.inner_bias_name]
        if self.is_quant:
            names.extend(("weight_scale", "weight_offset"))
        for name in names:
            tensor = getattr(self._inner, name, None)
            if tensor is None or tensor.ndim == 0:
                continue
            if name in ("weight_scale", "weight_offset") and tensor.numel() == 1:
                continue
            axis = get_qparam_shard_dim(tensor, dim) if name in ("weight_scale", "weight_offset") else dim
            parts = tensor.split(widths, dim=axis)
            local = [
                get_partial_sharded(part, self.tp_size, self.tp_rank, axis, count) for part, count in zip(parts, counts)
            ]
            value = torch.cat(local, dim=axis) if len(local) > 1 else local[0].contiguous()
            if isinstance(tensor, nn.Parameter):
                value = nn.Parameter(value, requires_grad=tensor.requires_grad)
            setattr(self._inner, name, value)
        self._inner.out_features = self.out_features_per_partition

    def create_weights(self, dim: int = 0):
        replicated = self.head_num is not None and self.head_num < self.tp_size
        if self.section_heads or (replicated and self.is_quant):
            # Validate before replacing any tensors. A plain TP slice cannot
            # represent replicated KV rows or non-interleaved packed sections.
            if self.is_quant:
                for name in ("weight_scale", "weight_offset"):
                    param = getattr(self._inner, name)
                    if param is not None and param.numel() != 1 and param.shape[0] != self.out_features:
                        raise ValueError(
                            f"Replicated or packed projection requires scalar or per-output-row {name}, "
                            f"got shape {tuple(param.shape)} for {self.out_features} output rows"
                        )
            self._shard_output_rows(dim)
            return

        replace_with_sharded_tensor(
            self._inner,
            self.inner_weight_name,
            self.tp_size,
            self.tp_rank,
            self.is_quant,
            dim=dim,
            head_num=self.head_num,
        )

        if getattr(self._inner, self.inner_bias_name, None) is not None:
            replace_with_sharded_tensor(
                self._inner,
                self.inner_bias_name,
                self.tp_size,
                self.tp_rank,
                self.is_quant,
                dim=dim,
                head_num=self.head_num,
            )

        if self.is_quant and self._inner.weight_scale.ndim > 0 and self._inner.weight_scale.shape[0] > 0:
            scale_dim = get_qparam_shard_dim(self._inner.weight_scale, dim)
            replace_with_sharded_tensor(
                self._inner,
                "weight_scale",
                self.tp_size,
                self.tp_rank,
                self.is_quant,
                dim=scale_dim,
            )
            if self._inner.weight_offset is not None:
                offset_dim = get_qparam_shard_dim(self._inner.weight_offset, dim)
                replace_with_sharded_tensor(
                    self._inner,
                    "weight_offset",
                    self.tp_size,
                    self.tp_rank,
                    self.is_quant,
                    dim=offset_dim,
                )

        self._inner.out_features = self.out_features_per_partition

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.exchange_owner_logits:
            local = x.reshape(-1, x.shape[-1])
            local_rows = local.shape[0]
            logits = self._inner(self.tp_group.all_gather(local, dim=0))
            splits = [local_rows] * self.tp_size
            exchanged = self.tp_group.all_to_all(logits, splits, splits)
            full_vocab = exchanged.reshape(self.tp_size, local_rows, self.out_features_per_partition)
            full_vocab = full_vocab.transpose(0, 1).reshape(
                *x.shape[:-1], self.tp_size * self.out_features_per_partition
            )
            return full_vocab[..., : self.out_features]

        if self.gather_slice_data:
            origin_shape = x.shape
            if len(origin_shape) == 3:
                x = x.view(-1, *origin_shape[2:])
            x = self.global_tp_group.slice(x, dim=0)
            x = self.tp_group.all_gather(x, dim=0)

        output = self._inner(x)
        if self.gather_slice_data or (self.gather_output and self.tp_size > 1):
            output = self.tp_group.all_gather(output)
            output = output[..., : self.out_features]

        if self.gather_slice_data:
            output = self.tp_group.slice(output, dim=0)
            output = self.global_tp_group.all_gather(output, dim=0)
            if len(origin_shape) == 3:
                output = output.view(*origin_shape[:2], *output.shape[1:])

        return output
