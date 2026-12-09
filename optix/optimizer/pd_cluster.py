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
"""Cluster domain: [vllm_mix] launcher rendering, run-dir materialization and topology validation."""

import json
import math
import os
import shlex
import uuid
from pathlib import Path
from typing import Any, NamedTuple

from ..config.config import PdDisaggConfig, PdDisaggPhaseConfig
from .errors import PdDisaggError


class Topology(NamedTuple):
    """Resolved unit topology of a phase bound to a machine fleet."""

    tp: int
    dp: int
    dp_size_local: int


def render_launcher_toml(phase: PdDisaggPhaseConfig) -> str:
    """Render a phase's bound machines as the [vllm_mix] TOML the launcher parses (first machine is the node, strings JSON-quoted)."""
    lines = ["[vllm_mix]", f"chips_per_node = {phase.chips_per_node}"]
    if phase.env:
        lines += ["", "[vllm_mix.env]"]
        lines += [
            f"{json.dumps(key, ensure_ascii=False)} = {json.dumps(value, ensure_ascii=False)}"
            for key, value in sorted(phase.env.items())
        ]
    for index, machine in enumerate(phase.machines):
        section = "node" if index == 0 else "workers"
        lines += [
            "",
            f"[[vllm_mix.{section}]]",
            f"host = {json.dumps(machine.host, ensure_ascii=False)}",
            f"ssh_user = {json.dumps(machine.ssh_user, ensure_ascii=False)}",
        ]
        if machine.ssh_port != 22:
            lines.append(f"ssh_port = {machine.ssh_port}")
        if machine.docker_container_id is not None:
            lines.append(f"docker_container_id = {json.dumps(machine.docker_container_id, ensure_ascii=False)}")
        if machine.nic_name is not None:
            lines.append(f"nic_name = {json.dumps(machine.nic_name, ensure_ascii=False)}")
    return "\n".join(lines) + "\n"


def _cluster_file_path(run_dir: Path, role: str) -> Path:
    """Resolve the deterministic launcher file path for a bound phase (written at dispatch time, not during preflight)."""
    return (run_dir / f"cluster_{role}.toml").resolve()


def write_cluster_file(phase: PdDisaggPhaseConfig, role: str, run_dir: Path) -> Path:
    """Write cluster_<role>.toml into run_dir and return its path; idempotent, and a pre-existing file with different content fails loudly."""
    path = _cluster_file_path(run_dir, role)
    content = render_launcher_toml(phase)
    if not path.exists():
        tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp_path.write_text(content, encoding="utf-8")
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
    elif (existing := path.read_text(encoding="utf-8")) != content:
        raise PdDisaggError(
            f"Cluster file {path} exists with different content for PD phase '{role}': "
            f"existing {existing!r}, requested {content!r}. If the existing file is truncated from a "
            "crashed write, delete it and rerun; otherwise the machines changed and a fresh run id is required"
        )
    return path


def validate_cluster_topology(
    role: str, phase: PdDisaggPhaseConfig, per_instance: int | None, shared_others: str = ""
) -> Topology:
    """Validate a bound phase's unit topology against the bound capacity, resolving tp/dp with
    the same precedence the launcher uses: flags in phase ``others``, then the ``TP``/``DP``
    env vars the launcher falls back to, then launcher defaults (dp = node count, tp = 1).
    """
    overrides = phase.simulator_command_overrides
    others = (overrides["others"] if "others" in overrides else shared_others) or ""
    node_count = phase.node_count
    capacity = phase.capacity

    tp_value = _extract_flag_value(others, "--tensor-parallel-size", role=role)
    tp_source = "--tensor-parallel-size flag"
    if tp_value is None:
        tp_source = "TP env var"
        tp_value = (phase.env or {}).get("TP")
    if tp_value is None:
        tp_source = "launcher default"
    dp_value = _extract_flag_value(others, "--data-parallel-size", role=role)
    dp_source = "--data-parallel-size flag"
    if dp_value is None:
        dp_source = "DP env var"
        dp_value = (phase.env or {}).get("DP")
    if dp_value is None:
        dp_source = "launcher default"

    if tp_value is None and dp_value is None:
        # Launcher defaults would start tp=1, dp=node_count — a half-empty fleet on the bound chips.
        raise PdDisaggError(
            f"PD phase '{role}': neither others nor env vars configure the topology, and launcher "
            f"defaults would start tp=1, dp={node_count} on a {node_count} x {phase.chips_per_node} chip "
            "cluster (a half-empty fleet) — write --tensor-parallel-size/--data-parallel-size explicitly "
            "in others, or set the TP/DP env vars"
        )

    tp_size = _parse_topology_int(role, "--tensor-parallel-size", tp_value, others, default=1)
    dp_size = _parse_topology_int(role, "--data-parallel-size", dp_value, others, default=node_count)
    unit_devices = tp_size * dp_size
    if unit_devices != capacity:
        raise PdDisaggError(
            f"PD phase '{role}': unit topology tp x dp ({tp_size}x{dp_size}={unit_devices}) must equal "
            f"the bound capacity ({node_count} node(s) x {phase.chips_per_node} chips = {capacity}) "
            f"[tp from {tp_source}, dp from {dp_source}] — the unit must fill the bound fleet exactly"
        )
    if dp_size % node_count:
        raise PdDisaggError(
            f"PD phase '{role}': data-parallel-size ({dp_size}) must distribute evenly across "
            f"node count ({node_count}) — with the unit occupying the whole fleet "
            f"({node_count} x {phase.chips_per_node} chips), tp must divide the per-node chip count"
        )
    if per_instance and per_instance != capacity:
        raise PdDisaggError(
            f"PD phase '{role}': devices_per_instance ({per_instance}) must equal the bound "
            f"capacity ({node_count} x {phase.chips_per_node} = {capacity}) — "
            f"one instance is one full-unit deployment and the unit's DP is realized across its nodes"
        )
    return Topology(tp=tp_size, dp=dp_size, dp_size_local=dp_size // node_count)


def build_cluster_binding_record(role: str, phase: PdDisaggPhaseConfig, run_dir: Path) -> dict[str, Any]:
    """Assemble one bound phase's provenance record (node_count / chips_per_node / planned launcher file path).

    Pure data assembly: no validation (call ``validate_cluster_topology`` first) and no file writes
    (``prepare_cluster_file`` materializes the file at dispatch time).
    """
    return {
        "node_count": phase.node_count,
        "chips_per_node": phase.chips_per_node,
        "file": str(_cluster_file_path(run_dir, role)),
    }


def prepare_cluster_file(config: PdDisaggConfig, run_dir: Path, phase_name: str) -> Path | None:
    """Return the phase's launcher file path if its machines are bound, writing the file on first dispatch; None for unbound phases (the single-node path injects no cluster file)."""
    phase = getattr(config, phase_name)
    if not phase.machines:
        return None
    return write_cluster_file(phase, phase_name, run_dir)


def ensure_cluster_file_matches(config: PdDisaggConfig, phase_name: str, run_dir: Path) -> None:
    """Require the launcher file to still match the phase's machines after the search finished, so a mid-run redefinition invalidates the phase result instead of being archived."""
    phase = getattr(config, phase_name)
    if not phase.machines:
        return
    path = _cluster_file_path(run_dir, phase_name)
    if not path.exists():
        raise PdDisaggError(
            f"Cluster file {path} is missing after PD phase '{phase_name}' finished; the run directory was "
            "modified during the search and the phase result is not trustworthy; rerun with a fresh run id"
        )
    if path.read_text(encoding="utf-8") != render_launcher_toml(phase):
        raise PdDisaggError(
            f"Cluster file {path} no longer matches the machines of PD phase '{phase_name}': the machines were "
            "redefined while the phase was running; rerun with a fresh run id"
        )


def _extract_flag_value(others: str, flag: str, role: str = "") -> str | None:
    """Extract a flag's value from a vLLM args string, accepting both ``--flag value`` and ``--flag=value`` spellings."""
    try:
        tokens = shlex.split(others)
    except ValueError as error:
        prefix = f"PD phase '{role}': " if role else ""
        raise PdDisaggError(f"{prefix}cannot parse simulator args {others!r}: {error}") from error
    found: list[str] = []
    for index, token in enumerate(tokens):
        if token == flag and index + 1 < len(tokens):
            found.append(tokens[index + 1])
        if token.startswith(flag + "="):
            found.append(token.split("=", 1)[1] or None)
    if len(set(found)) > 1:
        prefix = f"PD phase '{role}': " if role else ""
        raise PdDisaggError(
            f"{prefix}{flag} is set to conflicting values {found}; the preflight keeps the first, vLLM keeps the last"
        )
    return found[0] if found else None


def _parse_topology_int(role: str, flag: str, value: str | None, others: str, *, default: int) -> int:
    """Parse a topology flag into a positive int, rejecting ``$VAR`` placeholders with a dedicated literal-integer error."""
    if value in (None, ""):
        return default
    if "$" in value:
        raise PdDisaggError(
            f"PD phase '{role}': {flag} must be a literal integer for a cluster-bound phase, "
            f"got placeholder '{value}' in {others!r} (placeholders are only resolved by the "
            "plugin at launch time and cannot be checked against the cluster topology)"
        )
    try:
        number = float(value)
    except ValueError as error:
        raise PdDisaggError(f"PD phase '{role}': invalid {flag} '{value}' in {others!r}") from error
    if not math.isfinite(number) or not number.is_integer():
        raise PdDisaggError(f"PD phase '{role}': {flag} must be an integral number, got {value!r} in {others!r}")
    parsed = int(number)
    if parsed <= 0:
        raise PdDisaggError(f"PD phase '{role}': {flag} must be positive, got {parsed}")
    return parsed
