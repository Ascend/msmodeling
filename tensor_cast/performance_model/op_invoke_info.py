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
import hashlib
import logging
from functools import cached_property
from typing import Any, Dict, List, Optional

import torch
from torch._subclasses.fake_tensor import is_fake
from torch.utils._cxx_pytree import tree_map

from .. import ops  # noqa: F401
from ..utils import EquivalentKeyManager
from ..utils import PerfDType
from .utils import bytes_of_tensor, is_hif8_op, is_noop_self_copy_op, is_view_op, run_once

logger = logging.getLogger(__name__)
InputExcludeSpec = int | str


class OpInvokeInfo:
    _op_properties_functors = {}

    @dataclasses.dataclass
    class ComputeOps:
        mma_ops: int = 0
        """Number of Matrix-Multiply-Accumulate ops"""
        gp_ops: int = 0
        """Number of General-Purpose ops"""

    @dataclasses.dataclass
    class PerformanceProperties:
        compute_ops: Dict[PerfDType, "OpInvokeInfo.ComputeOps"] = dataclasses.field(default_factory=dict)
        memory_read_bytes: int = 0
        """Read-only bytes"""
        memory_write_bytes: int = 0
        """Write-only bytes"""
        memory_readwrite_bytes: int = 0
        """Read-write bytes"""
        host_to_device_bytes: int = 0
        """Bytes transferred from host-resident memory to device."""
        host_to_device_serial: bool = False
        """Whether H2D transfer precedes device compute/memory work."""
        extra_static_cost_count: int = 0
        """Extra static cost multiplier for decomposed ops (e.g. chunk delta rule kernel launches)"""

        def combine(self, other: "OpInvokeInfo.PerformanceProperties", compute_only=False):
            for dtype, compute_ops in other.compute_ops.items():
                if dtype not in self.compute_ops:
                    self.compute_ops[dtype] = OpInvokeInfo.ComputeOps()
                self.compute_ops[dtype].mma_ops += compute_ops.mma_ops
                self.compute_ops[dtype].gp_ops += compute_ops.gp_ops
            if not compute_only:
                self.memory_read_bytes += other.memory_read_bytes
                self.memory_write_bytes += other.memory_write_bytes
                self.memory_readwrite_bytes += other.memory_readwrite_bytes
                self.host_to_device_bytes += other.host_to_device_bytes
                self.host_to_device_serial = self.host_to_device_serial or other.host_to_device_serial
                self.extra_static_cost_count += other.extra_static_cost_count

    def __init__(self, func, args, kwargs, out, cache_key=None):
        self.func = func
        self.args = args
        self.kwargs = {} if kwargs is None else kwargs
        self.out = out
        self.cache_key = cache_key or self.compute_cache_key()

    @classmethod
    def get_op_properties_functor(cls, op):
        def default_functor(self: OpInvokeInfo) -> OpInvokeInfo.PerformanceProperties:
            """Default functor only counts in the memory accesses"""
            if is_view_op(self.func) or is_noop_self_copy_op(self.func, self.args):
                return OpInvokeInfo.PerformanceProperties()
            run_once(
                self.func,
                logger.warning,
                f"No op properties function defined for {self.func}, assuming it is memory-bandwidth bound.",
            )
            return self.get_memory_access_properties()

        if op not in OpInvokeInfo._op_properties_functors:
            return default_functor
        return OpInvokeInfo._op_properties_functors[op]

    @classmethod
    def register_op_properties(cls, op, override=False):
        def decorator(functor):
            if op in OpInvokeInfo._op_properties_functors:
                if override:
                    logger.warning("Overwriting existing properties functor for op: %s", op)
                else:
                    raise ValueError(f"Op {op} already registered")
            OpInvokeInfo._op_properties_functors[op] = functor
            return functor

        return decorator

    def get_memory_access_properties(
        self,
        exclude_input_ids: Optional[set[InputExcludeSpec]] = None,
        exclude_output_ids: Optional[set] = None,
    ) -> "OpInvokeInfo.PerformanceProperties":
        """Get memory read/write properties"""
        exclude_input_ids = set() if exclude_input_ids is None else exclude_input_ids
        exclude_output_ids = set() if exclude_output_ids is None else exclude_output_ids
        memory_read_bytes = 0
        memory_write_bytes = 0
        memory_readwrite_bytes = 0
        args_schema = self.func._schema.arguments

        def get_schema_arg(index: int, arg_name: str) -> Any:
            if index < len(self.args):
                return self.args[index]
            return self.kwargs.get(arg_name)

        for i, arg_schema in enumerate(args_schema):
            arg_name = arg_schema.name
            if i in exclude_input_ids or arg_name in exclude_input_ids:
                continue
            arg = get_schema_arg(i, arg_name)
            if arg is None:
                continue
            inputs = arg if isinstance(arg, (list, tuple)) else [arg]
            for tensor in inputs:
                if not isinstance(tensor, torch.Tensor):
                    continue
                access_bytes = bytes_of_tensor(tensor)
                if arg_schema.is_out:
                    memory_write_bytes += access_bytes
                elif arg_schema.is_write:
                    memory_readwrite_bytes += access_bytes
                else:
                    memory_read_bytes += access_bytes
        out = self.out if isinstance(self.out, (list, tuple)) else [self.out]
        for i, arg in enumerate(out):
            if isinstance(arg, torch.Tensor) and i not in exclude_output_ids:
                access_bytes = bytes_of_tensor(arg)
                memory_write_bytes += access_bytes
        return OpInvokeInfo.PerformanceProperties(
            memory_read_bytes=memory_read_bytes,
            memory_write_bytes=memory_write_bytes,
            memory_readwrite_bytes=memory_readwrite_bytes,
        )

    def get_perf_properties(self) -> "OpInvokeInfo.PerformanceProperties":
        functor = self.get_op_properties_functor(self.func)
        return functor(self)

    @cached_property
    def indexer_cache_scatter_valid_rows(self) -> int | None:
        indices = get_named_args(self)["indices"]
        if indices.device.type != "cpu" or is_fake(indices):
            return None
        return int((indices >= 0).sum().item())

    def compute_cache_key(self) -> str:
        """
        Compute an efficient cache key based on operation signature and tensor properties.
        This key represents the computational characteristics of the operation.

        Returns:
            A string hash that can be used as a cache key
        """
        key_components = []

        key_components.append(str(self.func))

        def add_tensor_info(t, components):
            if isinstance(t, torch.Tensor):
                components.extend(
                    [
                        str(t.shape),
                        str(t.dtype),
                        str(t.device),
                        str(t.stride()) if not t.is_contiguous() else "contiguous",
                        str(t.requires_grad),
                    ]
                )
            elif isinstance(t, (list, tuple)):
                components.append(type(t).__name__)
                components.append(str(len(t)))
                for item in t:
                    add_tensor_info(item, components)
            elif isinstance(t, dict):
                components.append("dict")
                components.append(str(len(t)))
                for key in sorted(t):
                    components.append(str(key))
                    add_tensor_info(t[key], components)
            else:
                components.append(type(t).__name__)
                components.append(str(t))

        for arg in self.args:
            add_tensor_info(arg, key_components)

        if self.kwargs:
            for k, v in sorted(self.kwargs.items()):
                key_components.append(k)
                add_tensor_info(v, key_components)

        op_name = str(self.func).removeprefix("torch.ops.")
        if op_name == "tensor_cast.indexer_cache_scatter.default":
            valid_rows = self.indexer_cache_scatter_valid_rows
            if valid_rows is not None:
                key_components.extend(("valid_rows", str(valid_rows)))
        elif op_name in {
            "tensor_cast.compressor.default",
            "tensor_cast.quant_lightning_indexer.default",
            "tensor_cast.sparse_attn_sharedkv.default",
        }:
            named = get_named_args(self)
            for name in ("seq_lens", "query_lens"):
                value = named.get(name)
                if isinstance(value, torch.Tensor) and value.device.type == "cpu" and not is_fake(value):
                    key_components.extend((name, str(value.reshape(-1).tolist())))

        # Create hash
        key_string = "|".join(key_components)
        return hashlib.sha256(key_string.encode()).hexdigest()

    def __repr__(self):
        return f"OpInvokeInfo({self.func}, {self.args}, {self.kwargs}, {self.out})"


def get_named_args(op_invoke_info: "OpInvokeInfo", min_args: int = 0) -> dict[str, Any]:
    """Return positional and keyword op arguments keyed by schema name."""
    named = dict(op_invoke_info.kwargs or {})
    schema = op_invoke_info.func._schema
    named.update(
        {
            argument.name: value
            for index, (argument, value) in enumerate(zip(schema.arguments, op_invoke_info.args))
            if index >= min_args
        }
    )
    return named


def is_hif8_op_from_info(info: OpInvokeInfo) -> bool:
    """Recognize HIF8 from a dedicated target or explicit logical-format metadata."""
    if is_hif8_op(info.func):
        return True
    # Profiling adapters may provide a name-only target without a Torch schema.
    # Such calls can still declare their logical format through keyword metadata.
    if getattr(info.func, "_schema", None) is None:
        return (info.kwargs or {}).get("kv_format") == "hif8"
    return get_named_args(info).get("kv_format") == "hif8"


class RegionIdentityRegistry:
    """Identity and alias tables scoped to one Runtime invocation."""

    def __init__(self):
        self.root_region_id_to_reference_count = {}
        self.region_id_to_root_region_id = {}
        self.equivalent_tensor_id_manager = EquivalentKeyManager()


class Region:
    def __init__(
        self,
        mark_begin: Optional[OpInvokeInfo],
        identity_registry: RegionIdentityRegistry,
    ):
        if identity_registry is None:
            raise ValueError("identity_registry is required")
        # Region contains a sequence of op invocations excluding the region markers
        self.mark_begin = mark_begin
        self.mark_end: Optional[OpInvokeInfo] = None
        self.op_invoke_infos: List[OpInvokeInfo] = []
        self.reference_id = 0
        self.real_input_tensor = None
        self.real_output_tensor = None
        self.identity_registry = identity_registry

    def _add_equivalent_info(self):
        manager = self.identity_registry.equivalent_tensor_id_manager
        manager.add_equivalent_keys(
            [
                (id(self.real_input_tensor), 0),
                (id(self.input_tensor), self.reference_id),
            ]
        )
        manager.add_equivalent_keys(
            [
                (id(self.real_output_tensor), 0),
                (id(self.output_tensor), self.reference_id),
            ]
        )

    @staticmethod
    def get_tensor_id(
        tensor,
        region_reference_id=0,
        *,
        identity_registry: RegionIdentityRegistry,
    ):
        if identity_registry is None:
            raise ValueError("identity_registry is required")
        raw_tensor_id = (id(tensor), region_reference_id)
        equivalent_tensor_id = identity_registry.equivalent_tensor_id_manager.get_group_root_key(raw_tensor_id)
        return equivalent_tensor_id if equivalent_tensor_id is not None else raw_tensor_id

    def shallow_copy(self, real_input_tensor, real_output_tensor) -> "Region":
        copied_region = Region(None, self.identity_registry)
        copied_region.mark_begin = self.mark_begin
        copied_region.mark_end = self.mark_end
        copied_region.op_invoke_infos = self.op_invoke_infos
        copied_region.real_input_tensor = real_input_tensor
        copied_region.real_output_tensor = real_output_tensor
        registry = self.identity_registry
        root_id = registry.region_id_to_root_region_id.get(id(self), id(self))

        if root_id not in registry.root_region_id_to_reference_count:
            registry.root_region_id_to_reference_count[root_id] = 0
        registry.root_region_id_to_reference_count[root_id] += 1
        copied_region.reference_id = registry.root_region_id_to_reference_count[root_id]
        registry.region_id_to_root_region_id[id(copied_region)] = root_id
        copied_region._add_equivalent_info()
        return copied_region

    def finalize(self, mark_end: OpInvokeInfo):
        # Patch op_invoke_infos' in/out tensors so that they use the input of mark_begin
        # and output of mark_end so that the region is connected to the full model after
        # removing the markers.
        if self.reference_id != 0:
            raise ValueError("this region is a copied region, cannot finalize")

        def patch_inout(t):
            if not isinstance(t, torch.Tensor):
                return t
            if id(t) == id(self.mark_begin.out):
                return self.mark_begin.args[0]
            if id(t) == id(mark_end.args[0]):
                return mark_end.out
            return t

        self.mark_end = mark_end
        inouts = []
        for op_invoke_info in self.op_invoke_infos:
            inouts.append((op_invoke_info.args, op_invoke_info.kwargs, op_invoke_info.out))
        new_inouts = tree_map(patch_inout, inouts)
        for op_invoke_info, (new_args, new_kwargs, new_out) in zip(self.op_invoke_infos, new_inouts):
            op_invoke_info.args = new_args
            op_invoke_info.kwargs = new_kwargs
            op_invoke_info.out = new_out

        self.real_input_tensor = self.mark_begin.args[0]
        self.real_output_tensor = self.mark_end.out

        self.identity_registry.region_id_to_root_region_id[id(self)] = id(self)
        self.identity_registry.root_region_id_to_reference_count[id(self)] = 0
        self._add_equivalent_info()

    @property
    def input_tensor(self):
        return self.mark_begin.args[0]

    @property
    def output_tensor(self):
        assert self.mark_end is not None, "Region end not finalized"
        return self.mark_end.out
