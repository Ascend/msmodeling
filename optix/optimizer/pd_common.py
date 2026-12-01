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

"""Shared PD phase identifiers and result serialization without runner dependencies."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config.base_config import CONCURRENCYS, REQUESTRATES
from ..config.config import OptimizerConfigField, PdDisaggPhaseConfig, PerformanceIndex, Settings
from ..io_utils import open_file

PREFILL_PHASE = "prefill"
DECODE_PHASE = "decode"
PHASES = (PREFILL_PHASE, DECODE_PHASE)


def benchmark_load_field_names(
    phase: PdDisaggPhaseConfig, benchmark_fields: tuple[OptimizerConfigField, ...] = ()
) -> set[str]:
    """Return case-insensitive names of fields owned by the benchmark."""
    names = (*CONCURRENCYS, *REQUESTRATES, "NUM_PROMPTS", phase.concurrency_field)
    return {name.casefold() for name in names} | {field.name.casefold() for field in benchmark_fields}


def phase_serving_fields(settings: Settings, role: str) -> tuple[OptimizerConfigField, ...]:
    """Resolve configured serving fields without initializing search plugins."""
    phase = getattr(settings.pd_disagg, role)
    benchmark = getattr(settings, phase.benchmark_policy, None)
    benchmark_fields = tuple(getattr(benchmark, "target_field", ()) or ())
    benchmark_names = benchmark_load_field_names(phase, benchmark_fields)
    fields = phase.target_field or settings.vllm.target_field
    return tuple(field for field in fields if field.name.casefold() not in benchmark_names)


@dataclass(frozen=True)
class PhaseResult:
    name: str
    fitness: float
    best_params: dict[str, Any]
    performance_index: PerformanceIndex
    csv_path: str
    qps: float | None = None
    qps_source: str | None = None
    service_params: dict[str, Any] | None = None
    benchmark_params: dict[str, Any] | None = None
    search_context: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "fitness": self.fitness,
            "best_params": self.best_params,
            "performance_index": self.performance_index.model_dump(mode="json"),
            "csv_path": self.csv_path,
            "qps": self.qps,
            "qps_source": self.qps_source,
            "service_params": self.service_params,
            "benchmark_params": self.benchmark_params,
            "search_context": self.search_context,
        }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write PD artifacts, preserving paths and scalar metric values."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o750)
    with open_file(path, "w") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
