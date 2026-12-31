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

from dataclasses import dataclass
from typing import Optional

import torch

from .. import ops  # noqa: F401
from ..model_config import LinearQuantConfig
from ..utils import HIF8_STORAGE_DTYPE
from ..core.quantization.datatypes import MX_QUANT_TYPES
from ..quantize_utils import (
    LinearQuantType,
    quant_type_to_dynamic_quant_dtype,
    quant_type_to_weight_dtype,
    QuantGranularity,
    QuantScheme,
)
from ..utils import DTYPE_FP4, DTYPE_FP8

# Explicit activation-quant op per MX type. W4A8_MXFP and MXFP8 both emit
# MXFP8 E4M3 activations; MXFP4 quantizes activations to its own payload.
# A new MX type must register here (fail-fast) instead of silently falling
# into the mxfp8 activation path via an inverted default.
_MX_ACTIVATION_QUANT_OPS = {
    LinearQuantType.MXFP4: torch.ops.tensor_cast.dynamic_quantize_mxfp4,
    LinearQuantType.MXFP8: torch.ops.tensor_cast.dynamic_quantize_mxfp8,
    LinearQuantType.W4A8_MXFP: torch.ops.tensor_cast.dynamic_quantize_mxfp8,
}

_MX_LINEAR_OP_NAMES = {
    LinearQuantType.MXFP4: "w4a4_mxfp_linear",
    LinearQuantType.MXFP8: "w8a8_mxfp_linear",
    LinearQuantType.W4A8_MXFP: "w4a8_mxfp_linear",
}


_DEFAULT_PARAMETER = object()


class UnmergeableQuantLinearError(ValueError):
    """Raised when quantized linears cannot share a single merged GEMM."""


@dataclass
class MergedQuantLinearParams:
    """Attribute view over several quantized linears that share one input."""

    quant_config: LinearQuantConfig
    qweight: torch.Tensor
    weight_scale: Optional[torch.Tensor]
    weight_offset: Optional[torch.Tensor]
    bias: Optional[torch.Tensor]
    activation_scale: Optional[torch.Tensor]
    activation_offset: Optional[torch.Tensor]
    weight_dtype: torch.dtype
    group_size: Optional[int]
    in_features: int
    out_features: int


_MERGEABLE_CONFIG_FIELDS = (
    "quant_type",
    "weight_quant_granularity",
    "weight_group_size",
    "weight_quant_scheme",
    "dynamic_quant_granularity",
    "dynamic_quant_scheme",
    "out_dtype",
)


def _qparam_values_agree(tensors) -> bool:
    if all(tensor.device.type == "meta" for tensor in tensors):
        return True
    return all(bool(torch.equal(tensor, tensors[0])) for tensor in tensors[1:])


def _merge_channel_qparam(name: str, tensors, widths):
    if all(tensor is None for tensor in tensors):
        return None
    if any(tensor is None for tensor in tensors):
        raise UnmergeableQuantLinearError(f"{name} is set on only part of the fused projections")
    if all(tensor.ndim == 0 for tensor in tensors):
        if not _qparam_values_agree(tensors):
            raise UnmergeableQuantLinearError(f"{name} differs between the fused projections")
        return tensors[0]
    if all(tensor.ndim in (1, 2) and tensor.shape[0] == width for tensor, width in zip(tensors, widths)):
        if len({tuple(tensor.shape[1:]) for tensor in tensors}) != 1:
            raise UnmergeableQuantLinearError(f"{name} shapes differ after the output axis")
        return torch.cat(tensors, dim=0)
    shapes = [tuple(tensor.shape) for tensor in tensors]
    raise UnmergeableQuantLinearError(f"cannot concatenate {name} with shapes {shapes}")


def _merge_activation_qparam(name: str, tensors):
    if all(tensor is None for tensor in tensors):
        return None
    if any(tensor is None for tensor in tensors):
        raise UnmergeableQuantLinearError(f"{name} is set on only part of the fused projections")
    if len({tuple(tensor.shape) for tensor in tensors}) != 1:
        raise UnmergeableQuantLinearError(f"{name} shapes differ between the fused projections")
    if not _qparam_values_agree(tensors):
        raise UnmergeableQuantLinearError(f"{name} differs between the fused projections")
    return tensors[0]


def _merge_bias(tensors, widths):
    if all(tensor is None for tensor in tensors):
        return None
    if any(tensor is None for tensor in tensors):
        raise UnmergeableQuantLinearError("bias is set on only part of the fused projections")
    if any(tuple(tensor.shape) != (width,) for tensor, width in zip(tensors, widths)):
        raise UnmergeableQuantLinearError("bias must be one vector per projection output channel")
    return torch.cat(tensors, dim=0)


def fuse_quant_linear_params(quant_linears) -> Optional[MergedQuantLinearParams]:
    """Merge N quantized linears fed by the same activation into one GEMM."""
    linears = list(quant_linears)
    if len(linears) < 2:
        return None
    reference = linears[0]
    for linear in linears[1:]:
        same_recipe = all(
            getattr(linear.quant_config, field) == getattr(reference.quant_config, field)
            for field in _MERGEABLE_CONFIG_FIELDS
        )
        if not same_recipe:
            return None
        if getattr(linear, "group_size", None) != getattr(reference, "group_size", None):
            return None
        if linear.weight_dtype != reference.weight_dtype or int(linear.in_features) != int(reference.in_features):
            return None
    widths = [int(linear.qweight.shape[0]) for linear in linears]
    try:
        return MergedQuantLinearParams(
            quant_config=reference.quant_config,
            qweight=torch.cat([linear.qweight for linear in linears], dim=0),
            weight_scale=_merge_channel_qparam("weight_scale", [linear.weight_scale for linear in linears], widths),
            weight_offset=_merge_channel_qparam("weight_offset", [linear.weight_offset for linear in linears], widths),
            bias=_merge_bias([getattr(linear, "bias", None) for linear in linears], widths),
            activation_scale=_merge_activation_qparam(
                "activation_scale", [getattr(linear, "activation_scale", None) for linear in linears]
            ),
            activation_offset=_merge_activation_qparam(
                "activation_offset", [getattr(linear, "activation_offset", None) for linear in linears]
            ),
            weight_dtype=reference.weight_dtype,
            group_size=getattr(reference, "group_size", None),
            in_features=int(reference.in_features),
            out_features=sum(widths),
        )
    except UnmergeableQuantLinearError:
        return None


class QuantLinearBase(torch.nn.Module):
    """
    A quantized linear layer that replaces a standard torch.nn.Linear layer.
    It handles different quantization types for weights and activations.
    """

    def __init__(self, linear_layer: torch.nn.Linear, quant_config: LinearQuantConfig):
        super().__init__()
        # TODO(jgong5): we should use `linear_layer.in_features` and `linear_layer.out_features`
        #               instead but they are not set correctly when the linear layer is sharded.
        self.in_features = linear_layer.weight.shape[1]
        self.out_features = linear_layer.weight.shape[0]
        # Preserve the original floating-point dtype separately from qweight storage.
        self.weight_dtype = linear_layer.weight.dtype
        self.quant_config = quant_config
        self.dynamic_quant_dtype = quant_type_to_dynamic_quant_dtype(quant_config.quant_type)

        # Store bias if it exists
        if linear_layer.bias is not None:
            self.register_buffer("bias", linear_layer.bias.clone())
        else:
            self.register_buffer("bias", None)

        q_weight_dtype = quant_type_to_weight_dtype(quant_config.quant_type)
        if quant_config.quant_type in MX_QUANT_TYPES:
            if quant_config.weight_group_size is None or quant_config.weight_group_size <= 0:
                raise ValueError(f"{quant_config.quant_type.name} requires a positive weight_group_size")

        weight_scale = quant_config.weight_scale
        weight_offset = quant_config.weight_offset
        if quant_config.quant_type == LinearQuantType.HIF8:
            scale_shape = (
                (self.out_features,) if quant_config.weight_quant_granularity == QuantGranularity.PER_CHANNEL else ()
            )
            if weight_scale is None:
                weight_scale = torch.empty(scale_shape, dtype=torch.float32, device=linear_layer.weight.device)
            elif tuple(weight_scale.shape) != scale_shape:
                raise ValueError(
                    "HIF8 weight_scale must match "
                    f"{quant_config.weight_quant_granularity.name}: expected shape {scale_shape}, "
                    f"got {tuple(weight_scale.shape)}"
                )
            else:
                weight_scale = weight_scale.to(device=linear_layer.weight.device)
        elif quant_config.quant_type in (LinearQuantType.MXFP8, LinearQuantType.W4A8_MXFP):
            if weight_scale is None:
                groups = (self.in_features + quant_config.weight_group_size - 1) // quant_config.weight_group_size
                weight_scale = torch.empty(
                    (self.out_features, groups), dtype=torch.float8_e8m0fnu, device=linear_layer.weight.device
                )
            else:
                weight_scale = weight_scale.to(device=linear_layer.weight.device)
        elif quant_config.weight_scale is None:
            weight_scale, weight_offset = self._calculate_dynamic_qparams(
                linear_layer.weight.data,
                q_weight_dtype,
                quant_config.weight_quant_granularity,
                quant_config.weight_quant_scheme,
                quant_config.weight_group_size,
            )
        # Register scales and offsets
        self.register_buffer("weight_scale", weight_scale)
        if weight_offset is not None:
            self.register_buffer("weight_offset", weight_offset)
        else:
            self.register_buffer("weight_offset", None)

        # MX formats store one E8M0 scale per output channel and K block.
        if quant_config.quant_type in MX_QUANT_TYPES:
            name = quant_config.quant_type.name
            if self.weight_scale.ndim != 2 or self.weight_scale.shape[0] != self.out_features:
                raise ValueError(
                    f"{name} weight_scale must have shape (out_features, K_group), got {tuple(self.weight_scale.shape)}"
                )
            expected_k_groups = (
                self.in_features + quant_config.weight_group_size - 1
            ) // quant_config.weight_group_size
            if self.weight_scale.shape[-1] != expected_k_groups:
                raise ValueError(
                    f"{name} weight_scale K-group dimension does not match weight_group_size: "
                    f"expected {expected_k_groups}, got {self.weight_scale.shape[-1]}"
                )
            self.group_size = quant_config.weight_group_size
        else:
            self.group_size = None

        # Quantize the weight
        quantized_weight = self.quantize_weight(
            linear_layer.weight.data,
            self.weight_scale,
            self.weight_offset,
            q_weight_dtype,
        )

        if self.quant_config.quant_type == LinearQuantType.W4A8:
            # Pack two 4-bit values into a single int8
            quantized_weight = self.pack_int4(quantized_weight)

        quantized_weight = quantized_weight.transpose(0, 1).contiguous().transpose(0, 1)
        self.register_buffer("qweight", quantized_weight)

        if quant_config.activation_scale is not None:
            self.register_buffer("activation_scale", quant_config.activation_scale)
        else:
            self.register_buffer("activation_scale", None)

        if quant_config.activation_offset is not None:
            self.register_buffer("activation_offset", quant_config.activation_offset)
        else:
            self.register_buffer("activation_offset", None)

    @property
    def weight(self) -> torch.Tensor:
        """Expose lightweight Linear-compatible weight metadata.

        Some HF model code only inspects ``weight.shape`` or ``weight.dtype``
        after TensorCast replaces a Linear with QuantLinearBase. Returning an
        empty tensor preserves that public contract without dequantizing or
        changing the quantized forward path.
        """
        return torch.empty(
            self.out_features,
            self.in_features,
            dtype=self.weight_dtype,
            device=self.qweight.device,
        )

    def quantize_weight(
        self,
        tensor: torch.Tensor,
        scale: torch.Tensor,
        offset: Optional[torch.Tensor],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Generic quantization function."""
        if self.quant_config.quant_type == LinearQuantType.HIF8:
            return torch.empty_like(tensor, dtype=HIF8_STORAGE_DTYPE)
        if self.quant_config.quant_type in (LinearQuantType.MXFP8, LinearQuantType.W4A8_MXFP):
            return torch.empty_like(tensor, dtype=dtype)
        if offset is not None:
            # Asymmetric quantization
            tensor = tensor / scale + offset
        else:
            # Symmetric quantization
            # Special handling for group-wise quantization (used by MXFP4)
            if self.quant_config.quant_type == LinearQuantType.MXFP4:
                assert self.group_size is not None
                out_features, in_features = tensor.shape
                num_groups = (in_features + self.group_size - 1) // self.group_size

                padded_in_features = num_groups * self.group_size
                if in_features < padded_in_features:
                    pad_size = padded_in_features - in_features
                    tensor = torch.nn.functional.pad(tensor, (0, pad_size))

                tensor_grouped = tensor.reshape(out_features, num_groups, self.group_size)

                expected_shape = (out_features, num_groups)
                if tuple(scale.shape) != expected_shape:
                    raise ValueError(f"MXFP4 weight_scale must have shape {expected_shape}, got {tuple(scale.shape)}")
                scale = scale.reshape(out_features, num_groups, 1)

                quantized_grouped = tensor_grouped / scale
                tensor = quantized_grouped.reshape(out_features, padded_in_features)

                if in_features < padded_in_features:
                    tensor = tensor[:, :in_features]
            else:
                tensor = tensor / scale

        # For FP8, we don't round, just cast. For integer formats, we do.
        if dtype == DTYPE_FP8:
            return tensor.to(dtype)

        # TODO(jgong5): we should use a special conversion for mxfp4 while we treat
        #               it similarly as integer quantization now since we always use
        #               meta tensor for mxfp4 simulation.
        return tensor.round().to(dtype)

    def dequantize_weight(self) -> torch.Tensor:
        """Dequantizes the weight tensor."""
        if self.quant_config.quant_type == LinearQuantType.HIF8:
            if not self.qweight.is_meta:
                raise ValueError("HIF8 numerical dequantization is not implemented; use TensorCastQuantLinear")
            return torch.empty_like(self.qweight, dtype=self.weight_dtype)
        if self.quant_config.quant_type == LinearQuantType.W4A8:
            unpacked_qweight = self.unpack_int4(self.qweight)
        else:
            unpacked_qweight = self.qweight

        weight = unpacked_qweight.to(self.weight_scale.dtype)
        if self.weight_offset is not None:
            return (weight - self.weight_offset) * self.weight_scale
        return weight * self.weight_scale

    def pack_int4(self, tensor: torch.Tensor) -> torch.Tensor:
        """Packs a tensor of int8 values (where each value is in [-8, 7]) into an int8 tensor.

        The packed payload is exposed as ``torch.int8`` to match the vLLM-Ascend
        W4A8 contract (``linear.weight`` is ``torch.int8`` with two int4 values
        per byte), so the profiling database queries see ``INT8`` instead of an
        unmapped dtype.
        """
        # Ensure values are in the correct range for int4
        tensor = tensor.clamp(-8, 7)
        # Shift to be non-negative for bitwise operations
        high_bits = (tensor[:, ::2] + 8).to(torch.uint8)
        low_bits = (tensor[:, 1::2] + 8).to(torch.uint8)
        # Bitwise ops stay in the uint8 domain to avoid sign-extension hazards;
        # view() only relabels the container dtype, keeping the bit pattern.
        return ((high_bits << 4) | low_bits).view(torch.int8)

    def unpack_int4(self, packed_tensor: torch.Tensor) -> torch.Tensor:
        """Unpacks an int8 tensor into two int4 tensors (represented as int8)."""
        # Relabel to uint8 before shifting: an int8 arithmetic right shift would
        # sign-extend (0xF0 as int8 is -16, and (-16) >> 4 == -1, not 15).
        packed_bytes = packed_tensor.view(torch.uint8)
        high_bits = (packed_bytes >> 4).to(torch.int8) - 8
        low_bits = (packed_bytes & 0x0F).to(torch.int8) - 8
        # Interleave the unpacked values
        unpacked = torch.empty(
            self.out_features,
            self.in_features,
            dtype=torch.int8,
            device=packed_tensor.device,
        )
        unpacked[:, ::2] = high_bits
        unpacked[:, 1::2] = low_bits
        return unpacked

    def _calculate_dynamic_qparams(
        self,
        x: torch.Tensor,
        quant_dtype: torch.dtype,
        quant_granularity: QuantGranularity,
        quant_scheme: QuantScheme,
        group_size: int = 0,
        group_dim: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculates scale and offset for dynamic activation quantization."""
        if self.quant_config.quant_type == LinearQuantType.MXFP4 and not x.is_meta:
            raise ValueError(
                "MXFP4 simulation is not supported in QuantLinearBase for non-meta tensors, "
                "use TensorCastQuantLinear instead."
            )
        x = x.reshape(-1, x.shape[-1])

        if quant_dtype == torch.int8:
            q_min, q_max = -128.0, 127.0
        elif quant_dtype == DTYPE_FP8:
            # FP8 uses the full representable range
            q_max = torch.finfo(DTYPE_FP8).max
            q_min = -q_max  # Symmetric range for FP8
        elif quant_dtype == DTYPE_FP4:
            # simulate FP4 with int4, we always use meta tensor for DTYPE_FP4
            # so how to get the scales is not important
            q_max = 7.0
            q_min = -8.0
        else:
            raise ValueError(f"Unsupported dynamic quant dtype: {quant_dtype}")

        # Determine reduction dimensions and calculate min/max based on granularity
        if quant_granularity == QuantGranularity.PER_TENSOR:
            min_val = torch.amin(x)
            max_val = torch.amax(x)
        elif quant_granularity == QuantGranularity.PER_SAMPLE:
            dim = tuple(range(1, x.ndim))  # Reduce over all dims except batch
            min_val = torch.amin(x, dim=dim)
            max_val = torch.amax(x, dim=dim)
        elif quant_granularity == QuantGranularity.PER_GROUP:
            # Group-wise quantization along the specified dimension
            assert group_size > 0, "group_size must be greater than 0 for PER_CHANNEL_GROUP"
            group_dim = x.ndim - 1

            # Get the size of the dimension to group
            dim_size = x.shape[group_dim]
            num_groups = (dim_size + group_size - 1) // group_size

            # Pad the tensor if necessary to make it divisible by group_size
            padded_dim_size = num_groups * group_size
            if dim_size < padded_dim_size:
                pad_size = padded_dim_size - dim_size
                x = torch.nn.functional.pad(x, (0, pad_size))

            # Reshape to expose groups
            x_grouped = x.reshape(*x.shape[:-1], num_groups, group_size)

            # MXFP4 weights use an independent scale for every output channel
            # and K block.  Other group-wise schemes retain their historical
            # shared-scale behavior.
            if self.quant_config.quant_type == LinearQuantType.MXFP4:
                reduce_dim = (x_grouped.ndim - 1,)
            else:
                reduce_dim = tuple(range(0, x_grouped.ndim - 2)) + (x_grouped.ndim - 1,)
            min_val = torch.amin(x_grouped, dim=reduce_dim)
            max_val = torch.amax(x_grouped, dim=reduce_dim)
        else:
            raise ValueError(f"Unknown granularity: {quant_granularity}")

        if quant_scheme == QuantScheme.SYMMETRIC:
            max_abs = torch.maximum(torch.abs(min_val), torch.abs(max_val))
            scale = max_abs / q_max
            scale = torch.where(scale == 0, 1.0, scale)  # Avoid division by zero
            offset = None
        elif quant_scheme == QuantScheme.ASYMMETRIC:
            assert self.dynamic_quant_dtype != DTYPE_FP8, "FP8 only supports symmetric quantization"
            scale = (max_val - min_val) / (q_max - q_min)
            zero_scale = scale == 0
            abs_max = torch.maximum(min_val.abs(), max_val.abs())
            fallback = torch.where(abs_max == 0, 1.0, abs_max)
            scale = torch.where(zero_scale, fallback, scale)  # Avoid division by zero
            offset = torch.where(zero_scale, 0.0, q_min - min_val / scale)
        else:
            raise ValueError(f"Unknown scheme: {quant_scheme}")
        if self.quant_config.quant_type == LinearQuantType.MXFP4:
            # OCP MXFP4 block scales use E8M0 (8-bit exponent, no mantissa).
            scale = scale.to(torch.float8_e8m0fnu)
        return scale, offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass of the quantized linear layer.
        """
        if self.quant_config.quant_type == LinearQuantType.HIF8 and not x.is_meta:
            raise ValueError("HIF8 numerical execution is not implemented; use TensorCastQuantLinear")
        if self.quant_config.quant_type in MX_QUANT_TYPES:
            name = self.quant_config.quant_type.name
            raise ValueError(
                f"{name} simulation is not supported in QuantLinearBase, use TensorCastQuantLinear instead."
            )
        # Dequantize weights
        dequantized_weight = self.dequantize_weight().to(x.dtype)

        # Only quantize activations for W8A8 or W4A8 or FP8 types
        if self.quant_config.quant_type in [
            LinearQuantType.W8A8,
            LinearQuantType.W4A8,
            LinearQuantType.FP8,
        ]:
            # Use pre-computed static parameters if available
            if self.activation_scale is not None:
                act_scale = self.activation_scale
                act_offset = self.activation_offset
            # Otherwise, compute parameters dynamically
            else:
                assert self.quant_config.dynamic_quant_granularity is not None
                assert self.quant_config.dynamic_quant_scheme is not None
                act_scale, act_offset = self._calculate_dynamic_qparams(
                    x,
                    self.dynamic_quant_dtype,
                    self.quant_config.dynamic_quant_granularity,
                    self.quant_config.dynamic_quant_scheme,
                )
            if act_offset is None:
                act_offset = 0.0

            if self.quant_config.quant_type == LinearQuantType.FP8:
                # For FP8, we directly convert to FP8 format without rounding
                x = (x / act_scale).to(DTYPE_FP8)
                # Scale it back for computation
                x = x.to(dequantized_weight.dtype) * act_scale
            else:
                # For integer quantization (W8A8, W4A8)
                q_x = torch.round(x / act_scale + act_offset)
                x = (q_x - act_offset) * act_scale

        # Perform linear operation
        output = torch.nn.functional.linear(x, dequantized_weight, self.bias)

        out_dtype = self.quant_config.out_dtype if self.quant_config is not None else x.dtype
        return output.to(out_dtype)

    def __repr__(self):
        return (
            f"QuantLinear(in_features={self.in_features}, out_features={self.out_features}, "
            f"quant_type={self.quant_config.quant_type})"
        )


class TensorCastQuantLinear(QuantLinearBase):
    def __init__(self, linear_layer: torch.nn.Linear, quant_config: LinearQuantConfig):
        super().__init__(linear_layer, quant_config)

    def forward(
        self,
        x: torch.Tensor,
        external_activation_scale: Optional[torch.Tensor] = None,
        *,
        external_activation_offset: Optional[torch.Tensor] = None,
        qweight_override: Optional[torch.Tensor] = None,
        weight_scale_override: Optional[torch.Tensor] = None,
        weight_offset_override: Optional[torch.Tensor] = None,
        bias_override=_DEFAULT_PARAMETER,
    ) -> torch.Tensor:
        """Run the shared quantized linear path with optional fused overrides."""
        return run_quant_linear(
            self,
            x,
            external_activation_scale=external_activation_scale,
            external_activation_offset=external_activation_offset,
            qweight_override=qweight_override,
            weight_scale_override=weight_scale_override,
            weight_offset_override=weight_offset_override,
            bias_override=bias_override,
        )


def run_quant_linear(
    module,
    x: torch.Tensor,
    external_activation_scale: Optional[torch.Tensor] = None,
    external_activation_offset: Optional[torch.Tensor] = None,
    *,
    qweight_override: Optional[torch.Tensor] = None,
    weight_scale_override: Optional[torch.Tensor] = None,
    weight_offset_override: Optional[torch.Tensor] = None,
    bias_override=_DEFAULT_PARAMETER,
) -> torch.Tensor:
    """Run one quantized GEMM for ``module`` (a layer or merged-parameter view).

    ``module`` only has to expose the quantized buffers that
    :class:`TensorCastQuantLinear` registers, which lets a
    :class:`MergedQuantLinearParams` instance and fused layers with parameter
    overrides reuse this exact op sequence.
    """
    quant_config = module.quant_config
    x_shape = x.shape
    x = x.reshape(-1, x_shape[-1])
    qweight = (module.qweight if qweight_override is None else qweight_override).transpose(0, 1)
    weight_scale = module.weight_scale if weight_scale_override is None else weight_scale_override
    weight_offset = module.weight_offset if weight_offset_override is None else weight_offset_override
    bias = module.bias if bias_override is _DEFAULT_PARAMETER else bias_override
    # A fused activation may supply an already-quantized integer payload.
    # Dequantized matmul output retains the original floating-point dtype,
    # just as it does when this layer performs activation quantization.
    input_dtype = module.weight_dtype if external_activation_scale is not None else x.dtype
    out_dtype = quant_config.out_dtype if quant_config.out_dtype is not None else input_dtype
    if quant_config.quant_type == LinearQuantType.HIF8:
        # Keep the compute format in the operator target, never in uint8 dtype.
        if external_activation_scale is not None:
            if quant_config.out_dtype is None:
                # x is a uint8 payload here; use the original floating-point weight dtype.
                out_dtype = module.weight_dtype
            activation_scale = external_activation_scale
        elif module.activation_scale is not None:
            activation_scale = module.activation_scale
            x = torch.ops.tensor_cast.quantize_hif8(x, activation_scale)
        else:
            x, activation_scale = torch.ops.tensor_cast.dynamic_quantize_hif8(
                x, quant_config.dynamic_quant_granularity == QuantGranularity.PER_SAMPLE
            )
        # Bias is a separate high-precision epilogue. This also supports
        # backends whose HIF8 quantized matmul does not accept bias.
        out = torch.ops.tensor_cast.hif8_linear(x, qweight, activation_scale, weight_scale, None, out_dtype)
        if bias is not None:
            out = out + bias.to(out_dtype)
        return out.reshape(*x_shape[:-1], out.shape[-1])
    if external_activation_scale is not None:
        activation_scale = external_activation_scale
        activation_offset = external_activation_offset
    elif module.activation_scale is None:
        # Dynamic quantization path
        if quant_config.quant_type in MX_QUANT_TYPES:
            if quant_config.dynamic_quant_granularity != QuantGranularity.PER_GROUP:
                raise ValueError(
                    f"MX activation quantization for {quant_config.quant_type} requires PER_GROUP granularity, "
                    f"got {quant_config.dynamic_quant_granularity}"
                )
            dims = []
        elif quant_config.dynamic_quant_granularity == QuantGranularity.PER_TENSOR:
            dims = []
        elif quant_config.dynamic_quant_granularity == QuantGranularity.PER_SAMPLE:
            dims = [-1]
        else:
            raise ValueError(
                f"unsupported dynamic_quant_granularity for {quant_config.quant_type}: "
                f"{quant_config.dynamic_quant_granularity}"
            )

        if quant_config.quant_type in MX_QUANT_TYPES:
            # Explicit activation-quant op per MX type (see _MX_ACTIVATION_QUANT_OPS);
            # MXFP4 resolves to dynamic_quantize_mxfp4 with the layer's group size.
            try:
                quantize_mx = _MX_ACTIVATION_QUANT_OPS[quant_config.quant_type]
            except KeyError as error:
                raise ValueError(f"no MX activation quant op registered for {quant_config.quant_type}") from error
            x, activation_scale = quantize_mx(x, group_size=module.group_size)
            activation_offset = None
        elif quant_config.dynamic_quant_scheme == QuantScheme.SYMMETRIC:
            x, activation_scale = torch.ops.tensor_cast.dynamic_quantize_symmetric(
                x,
                dims=dims,
                scale_dtype=weight_scale.dtype,
                out_dtype=quant_config.dynamic_quant_out_dtype,
            )
            activation_offset = None
        else:
            assert quant_config.dynamic_quant_scheme == QuantScheme.ASYMMETRIC
            x, activation_scale, activation_offset = torch.ops.tensor_cast.dynamic_quantize_asymmetric(
                x,
                dims=dims,
                scale_dtype=weight_scale.dtype,
                out_dtype=quant_config.dynamic_quant_out_dtype,
            )
    else:
        # Static quantization path
        assert quant_config.quant_type != LinearQuantType.FP8, "FP8 does not support static activation quantization"
        activation_scale = module.activation_scale
        activation_offset = module.activation_offset
        x = torch.ops.tensor_cast.quantize(
            x,
            activation_scale,
            activation_offset,
            out_dtype=torch.int8,
        )

    if quant_config.quant_type == LinearQuantType.FP8:
        # Use FP8 linear operation
        out = torch.ops.tensor_cast.fp8_linear(
            x,
            qweight,
            x_scale=activation_scale,
            w_scale=weight_scale,
            bias=bias,
            out_dtype=out_dtype,
        )
    elif quant_config.quant_type in _MX_LINEAR_OP_NAMES:
        mx_linear = getattr(torch.ops.tensor_cast, _MX_LINEAR_OP_NAMES[quant_config.quant_type])
        out = mx_linear(
            x,
            qweight,
            x_scale=activation_scale,
            w_scale=weight_scale,
            bias=bias,
            out_dtype=out_dtype,
        )
    else:
        # Use integer quantization operations
        op = (
            torch.ops.tensor_cast.static_quant_linear_int4
            if quant_config.quant_type == LinearQuantType.W4A8
            else torch.ops.tensor_cast.static_quant_linear
        )
        out = op(
            x,
            qweight,
            weight_scale,
            w_offset=weight_offset,
            x_scale=activation_scale,
            x_offset=activation_offset,
            bias=bias,
            out_dtype=out_dtype,
        )
    return out.reshape(*x_shape[:-1], out.shape[-1]).to(out_dtype)
