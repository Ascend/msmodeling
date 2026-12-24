# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodeling is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Operator efficiency configuration, capture, and application statistics."""

import hashlib
import json
import sys
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass
from types import MappingProxyType

STAT_KEY = "op_efficiency"
EFFICIENCY_COMPONENTS = ("compute", "memory", "communication")
OUTSIDE_LAYER_TYPE = "outside_layers"
EfficiencyKey = tuple[str, int] | str


class OpEfficiencyWorkbookError(ValueError):
    """An operator efficiency workbook could not be loaded or saved."""


@dataclass
class OpEfficiencyContext:
    compute_efficiency: float
    memory_efficiency: float
    compute_source: str
    memory_source: str
    compute_applied: bool = False
    memory_applied: bool = False
    communication_override: float | None = None
    communication_default: float | None = None
    includes_static_cost: bool = True

    def communication_efficiency(self, default, payload_bytes):
        if not payload_bytes:
            return default
        self.communication_default = default
        return default if self.communication_override is None else self.communication_override

    @property
    def uses_dynamic_only_override(self):
        return not self.includes_static_cost and (
            (self.compute_applied and self.compute_source == "override")
            or (self.memory_applied and self.memory_source == "override")
            or (self.communication_default is not None and self.communication_override is not None)
        )

    def statistics(self, device_profile):
        resources = (
            (self.compute_efficiency, self.compute_source, device_profile.compute_efficiency, self.compute_applied),
            (self.memory_efficiency, self.memory_source, device_profile.memory_efficiency, self.memory_applied),
            (
                self.communication_default if self.communication_override is None else self.communication_override,
                "device_default" if self.communication_override is None else "override",
                self.communication_default,
                self.communication_default is not None,
            ),
        )
        return {
            component: {
                "value": value if applied else None,
                "source": source if applied else None,
                "default": default if applied else None,
                "applied": applied,
            }
            for component, (value, source, default, applied) in zip(EFFICIENCY_COMPONENTS, resources)
        }


@dataclass(frozen=True)
class OpEfficiencyProfile:
    device: str
    overrides: Mapping[EfficiencyKey, tuple[float | None, float | None, float | None]]
    cells: Mapping[tuple[EfficiencyKey, str], str]
    match: str = "invocation"
    includes_static_cost: bool = True

    def __post_init__(self):
        object.__setattr__(self, "overrides", MappingProxyType(dict(self.overrides)))
        object.__setattr__(self, "cells", MappingProxyType(dict(self.cells)))

    def key_for(self, info):
        if self.match == "operator":
            return str(info.func)
        return getattr(info, "op_efficiency_key", None)

    def resolve(self, key, device_profile):
        compute, memory, communication = self.overrides.get(key, (None, None, None))
        return resolve_efficiencies(
            device_profile, compute, memory, communication, includes_static_cost=self.includes_static_cost
        )


def operator_signature(info):
    import torch

    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, (tuple, list)):
            for item in value:
                yield from tensors(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors(item)

    inputs = list(tensors((info.args, info.kwargs)))
    outputs = list(tensors(info.out))
    return (
        str(info.func),
        str([list(t.shape) for t in inputs]),
        str([list(t.shape) for t in outputs]),
        ",".join(str(t.dtype).removeprefix("torch.") for t in inputs),
        ",".join(str(t.dtype).removeprefix("torch.") for t in outputs),
    )


def layer_signature(layer_type, operators):
    payload = json.dumps((layer_type, operators), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def is_report_operator(info):
    return not str(info.func).startswith("tensor_cast._internal_")


class OpEfficiencySummary:
    """Count imported fields and affected calls without building a timeline."""

    def __init__(self, profile):
        self.profile = profile
        self.matched = set()
        self.applied_fields = set()
        self.applied_calls = 0

    def observe(self, runtime):
        for event in runtime.event_list:
            info = event.op_invoke_info
            result = event.perf_results.get("analytic")
            if result is None or not is_report_operator(info):
                continue
            key = self.profile.key_for(info)
            statistics = result.statistics.get(STAT_KEY, {})
            applied = False
            for component in EFFICIENCY_COMPONENTS:
                field = (key, component)
                if field not in self.profile.cells:
                    continue
                self.matched.add(field)
                if statistics.get(component, {}).get("source") == "override":
                    self.applied_fields.add(field)
                    applied = True
            self.applied_calls += applied

    def counts(self):
        return (
            len(self.profile.cells),
            len(self.applied_fields),
            self.applied_calls,
            self.profile.cells.keys() - self.matched,
            self.matched - self.applied_fields,
        )

    def print_info(self, profile_path, *, candidate=""):
        configured, applied, calls, unmatched, unused = self.counts()
        mode = " [match=operator]" if self.profile.match == "operator" else ""
        print(
            f"Operator efficiency overrides{mode}: {configured} configured, {applied} applied to {calls} calls, "
            f"{len(unmatched)} unmatched, {len(unused)} matched but unused.{candidate}"
        )
        for fields, reason in (
            (unmatched, "not matched"),
            (unused, "matched but not used"),
        ):
            for field in sorted(fields, key=self.profile.cells.__getitem__):
                print(
                    f"{profile_path}: {self.profile.cells[field]}: {reason}",
                    file=sys.stderr,
                )


def layer_invocations(invocations):
    """Yield full layer boundaries over the expanded Runtime replay stream."""
    import torch

    marker = torch.ops.tensor_cast._internal_op_efficiency_layer.default
    layer = None
    entries = []
    for info, reference_id in invocations:
        if info.func != marker:
            if layer is None:
                yield None, None, ((info, reference_id),)
            else:
                entries.append((info, reference_id))
            continue
        _, name, layer_type, entering = info.args
        if entering and layer is None:
            layer = (name, layer_type)
            yield None, None, ((info, reference_id),)
        elif not entering and layer == (name, layer_type):
            yield name, layer_type, entries
            yield None, None, ((info, reference_id),)
            layer, entries = None, []
        else:
            raise OpEfficiencyWorkbookError(f"Unpaired operator efficiency layer marker for {name}")
    if layer is not None:
        raise OpEfficiencyWorkbookError(f"Missing end marker for layer {layer[0]}")


def resolve_efficiencies(device_profile, compute=None, memory=None, communication=None, *, includes_static_cost=True):
    return OpEfficiencyContext(
        device_profile.compute_efficiency if compute is None else compute,
        device_profile.memory_efficiency if memory is None else memory,
        "device_default" if compute is None else "override",
        "device_default" if memory is None else "override",
        communication_override=communication,
        includes_static_cost=includes_static_cost,
    )


def annotate_efficiency_invocations(invocations, scope):
    invocations = list(layer_invocations(invocations))
    outside_signatures = [
        operator_signature(info)
        for name, _, entries in invocations
        if name is None
        for info, _ in entries
        if is_report_operator(info)
    ]
    outside_key = layer_signature(OUTSIDE_LAYER_TYPE + scope, outside_signatures)
    outside_ordinal = 0
    for name, layer_type, entries in invocations:
        layer = (name, layer_type) if name is not None else None
        if layer is not None:
            signatures = [operator_signature(info) for info, _ in entries if is_report_operator(info)]
            signature = layer_signature(layer_type, signatures)
            ordinal = 0
        else:
            signatures, signature, ordinal = outside_signatures, outside_key, outside_ordinal
        for info, reference_id in entries:
            if is_report_operator(info):
                info = copy(info)
                ordinal += 1
                info.op_efficiency_key = (signature, ordinal)
                info.op_efficiency_signature = signatures[ordinal - 1]
                if layer is not None:
                    info.op_efficiency_layer = layer
            yield info, reference_id
        if layer is None:
            outside_ordinal = ordinal
