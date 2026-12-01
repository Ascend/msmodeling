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

"""Validate and import saved single-side PD search results without running plugins."""

import hashlib
import json
from math import isclose, isfinite
from pathlib import Path

from loguru import logger

from ..config.config import PerformanceIndex, Settings
from ..io_utils import open_file
from .errors import PdDisaggError
from .pd_common import PHASES, PhaseResult, phase_serving_fields

_LEGACY_LOAD_FIELDS = {"CONCURRENCY", "MAXCONCURRENCY", "REQUESTRATE", "NUM_PROMPTS"}


def search_run_directory(path: Path) -> Path:
    """Accept a run directory or the standard summary path, including moved runs."""
    path = path.expanduser().resolve()
    return path.parent if path.name == "pd_disagg_summary.json" else path


def phase_search_context(settings: Settings, role: str, *, legacy: bool = False) -> dict:
    """Fingerprint serving inputs without persisting environment variable values."""
    phase = getattr(settings.pd_disagg, role)
    command = settings.vllm.command.model_dump()
    command.update(phase.simulator_command_overrides)
    command.pop("host", None)
    command.pop("port", None)
    if legacy:
        fields = phase.target_field or settings.vllm.target_field
        serving_fields = tuple(field for field in fields if field.name not in _LEGACY_LOAD_FIELDS)
    else:
        serving_fields = phase_serving_fields(settings, role)
    signature = json.dumps(
        {
            "command": command,
            "env": settings.vllm.env,
            "fields": sorted((field.name, field.config_position) for field in serving_fields),
        },
        sort_keys=True,
        default=str,
    )
    return {
        "model": command.get("model"),
        "served_model_name": command.get("served_model_name"),
        "devices_per_instance": getattr(settings.pd_disagg, f"{role}_devices_per_instance"),
        "serve_config_sha256": hashlib.sha256(signature.encode("utf-8")).hexdigest(),
    }


def _read_json(path: Path) -> dict:
    try:
        with open_file(path, "r") as stream:
            payload = json.load(stream)
        if not isinstance(payload, dict):
            raise ValueError("expected a JSON object")
        return payload
    except (OSError, UnicodeError, ValueError) as error:
        raise PdDisaggError(f"Cannot import P/D search result {path}: {error}") from error


def _load_phase(path: Path, role: str, settings: Settings) -> PhaseResult:
    payload = _read_json(path)
    try:
        if payload.get("name") != role:
            raise ValueError(f"expected phase name {role!r}")
        best = payload["best_params"]
        service = payload.get("service_params")
        if not isinstance(best, dict) or not isinstance(service, dict):
            raise ValueError("best_params and explicit service_params are required")
        allowed = {field.name for field in phase_serving_fields(settings, role)}
        # Older phase results assigned the prompt count to the simulator.
        legacy_prompt_fields = {name: value for name, value in service.items() if name.casefold() == "num_prompts"}
        if service.keys() - legacy_prompt_fields.keys() != allowed:
            raise ValueError(
                "service_params must match current serving fields: missing fields, "
                "load fields or fields absent from the current serving configuration"
            )
        benchmark = payload.get("benchmark_params")
        if benchmark is None:
            benchmark = {name: value for name, value in best.items() if name not in service}
        if not isinstance(benchmark, dict) or service.keys() & benchmark.keys():
            raise ValueError("service_params and benchmark_params must be disjoint objects")
        if {**service, **benchmark} != best:
            raise ValueError("service_params and benchmark_params do not match best_params")
        performance = PerformanceIndex.model_validate(payload["performance_index"])
        throughput = performance.throughput
        qps = float(payload.get("qps") if payload.get("qps") is not None else throughput)
        if not isfinite(qps) or qps <= 0:
            raise ValueError("QPS must be finite and positive")
        if throughput is None or not isclose(qps, throughput, rel_tol=1e-6):
            raise ValueError("QPS must match the measured request throughput")
        fitness = float(payload["fitness"])
        if not isfinite(fitness):
            raise ValueError("fitness must be finite")
        context = payload.get("search_context")
        if context is None:
            logger.warning(
                "Imported {} result has no search context; verify the model, TP/DP, per-instance devices "
                "and workload match the original search before reusing its capacity measurements",
                role,
            )
        else:
            current_context = phase_search_context(settings, role)
            if context != current_context and context != phase_search_context(settings, role, legacy=True):
                raise ValueError(
                    "saved model, serving configuration or devices per instance differ from the current settings"
                )
            context = current_context
        return PhaseResult(
            name=role,
            fitness=fitness,
            best_params=best,
            performance_index=performance,
            csv_path=str(payload.get("csv_path") or ""),
            qps=qps,
            qps_source=payload.get("qps_source") or "benchmark_throughput",
            service_params={name: value for name, value in service.items() if name not in legacy_prompt_fields},
            benchmark_params={**benchmark, **legacy_prompt_fields},
            search_context=context,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise PdDisaggError(f"Invalid imported {role} result {path}: {error}") from error


def load_search_results(path: Path, settings: Settings) -> tuple[dict[str, PhaseResult], dict]:
    """Require both successful phases; an earlier full-service failure is reusable."""
    directory = search_run_directory(path)
    summary_path = directory / "pd_disagg_summary.json"
    summary = _read_json(summary_path)
    for role in PHASES:
        if not isinstance(summary.get(role), dict) or summary[role].get("status") != "success":
            raise PdDisaggError(f"Cannot import {summary_path}: phase '{role}' has not completed successfully")
    results = {role: _load_phase(directory / role / "phase_result.json", role, settings) for role in PHASES}
    return results, {
        "summary": str(summary_path),
        "run_id": summary.get("run_id"),
        "serving_context_verified": all(result.search_context is not None for result in results.values()),
    }
