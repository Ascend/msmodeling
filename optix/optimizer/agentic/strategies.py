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
import json
import os
import time
from math import inf, isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from loguru import logger

from ...config.constant import MULTIHOST_INFER_ENGINE

from ...config.config import field_to_param
from ...failure import classification_text
from ..errors import ConcurrencySweepError
from .candidates import Candidate, SearchResult, TrialResult, TrialFailure
from .validation import SWEEP_TRIAL_TYPE, validate_candidate, classify_failure
from .topology import is_multihost_context
from .parameters import resolve_execution_fields

if TYPE_CHECKING:
    from ..scheduler import SweepLevelResult
SWEEP_BEST_METRIC = "generate_speed"
SWEEP_PLATEAU_TOLERANCE = 0.03
MIN_SUCCESSFUL_SWEEP_LEVELS = 2
DEFAULT_SWEEP_LEVEL_COUNT = 5


def default_concurrency_levels(search_space_context: dict | None, count: int = DEFAULT_SWEEP_LEVEL_COUNT) -> list:
    space = (search_space_context or {}).get("search_space", {})
    items = list(space.get("parameters", [])) + list(space.get("constants", []))
    item = next((entry for entry in items if str(entry.get("name", "")).upper() == "CONCURRENCY"), None)
    if item is None:
        raise ValueError("concurrency_sweep without concurrency_levels requires CONCURRENCY in search_space")
    try:
        minimum, maximum = float(item.get("min")), float(item.get("max"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"CONCURRENCY range is not numeric: min={item.get('min')!r}, max={item.get('max')!r}") from exc
    low, high = max(1, int(minimum)), int(maximum)
    if high <= low:
        raise ValueError(f"CONCURRENCY range [{item.get('min')}, {item.get('max')}] leaves no room to sweep")
    if high - low + 1 <= count:
        return list(range(low, high + 1))
    ratio = (high / low) ** (1.0 / (count - 1))
    return sorted({int(round(low * ratio**i)) for i in range(count)})


def select_best_sweep_level(sweep_results: "list[SweepLevelResult]", metric=SWEEP_BEST_METRIC, fitness_evaluator=None):
    usable = []
    for result in sweep_results or ():
        performance = result.get("performance")
        value = getattr(performance, metric, None) if performance is not None else None
        if value:
            usable.append((result, float(value)))
    if not usable:
        return None
    if fitness_evaluator is not None:
        compliant = [
            (result, value)
            for result, value in usable
            if compute_slo_violated(result.get("performance"), fitness_evaluator) is not True
        ]
        if compliant:
            usable = compliant
        else:
            tpot_slo = _active_latency_slo(fitness_evaluator, "tpot")
            ttft_slo = _active_latency_slo(fitness_evaluator, "ttft")

            def latency_key(item):
                perf = item[0].get("performance")
                tpot = getattr(perf, "time_per_output_token", None)
                ttft = getattr(perf, "time_to_first_token", None)
                return (float(tpot) if tpot_slo and tpot else inf, float(ttft) if ttft_slo and ttft else inf)

            return min(usable, key=latency_key)[0]
    best_value = max(value for _, value in usable)
    plateau = [result for result, value in usable if value >= best_value * (1 - SWEEP_PLATEAU_TOLERANCE)]
    return min(plateau, key=lambda result: result["concurrency"])


def _sweep_metadata_entry(result: dict) -> dict:
    entry = {"concurrency": result.get("concurrency")}
    performance = result.get("performance")
    if performance is not None:
        keys = ("generate_speed", "time_to_first_token", "time_per_output_token", "success_rate", "throughput")
        entry["performance"] = {key: getattr(performance, key, None) for key in keys}
        if result.get("measured_concurrency") is not None:
            entry["measured_concurrency"] = result["measured_concurrency"]
    if result.get("error"):
        entry["error"] = result["error"]
    if result.get("skipped"):
        entry["skipped"] = result["skipped"]
    return entry


def _active_latency_slo(fitness_evaluator, metric):
    if getattr(fitness_evaluator, f"{metric}_penalty", 1) == 0:
        return None
    return getattr(fitness_evaluator, f"{metric}_slo", None)


def compute_slo_violated(perf, fitness_evaluator) -> bool | None:
    """Check enabled latency limits, or return None if none apply or performance is absent."""
    if perf is None or fitness_evaluator is None:
        return None
    tpot = getattr(perf, "time_per_output_token", None)
    ttft = getattr(perf, "time_to_first_token", None)
    tpot_slo = _active_latency_slo(fitness_evaluator, "tpot")
    ttft_slo = _active_latency_slo(fitness_evaluator, "ttft")
    if not tpot_slo and not ttft_slo:
        return None
    violated = False
    if tpot is not None and tpot_slo:
        try:
            violated = violated or float(tpot) > float(tpot_slo)
        except (TypeError, ValueError):
            pass
    if ttft is not None and ttft_slo:
        try:
            violated = violated or float(ttft) > float(ttft_slo)
        except (TypeError, ValueError):
            pass
    return violated


def _trial_progress_entry(trial) -> dict:
    """Build a progress-file entry for a completed trial, including per-trial
    metrics (TTFT / TPOT / throughput) so the agent can report them live.
    """
    entry: dict = {
        "candidate_id": trial.candidate_id,
        "status": "done",
        "fitness": trial.fitness,
        "elapsed_s": trial.elapsed_seconds,
        "slo_violated": trial.slo_violated,
    }
    perf = getattr(trial, "performance", None)
    if perf is not None:
        entry["performance"] = {
            "generate_speed": getattr(perf, "generate_speed", None),
            "time_to_first_token": getattr(perf, "time_to_first_token", None),
            "time_per_output_token": getattr(perf, "time_per_output_token", None),
            "success_rate": getattr(perf, "success_rate", None),
            "throughput": getattr(perf, "throughput", None),
        }
    return entry


def _load_elapsed_progress(path: Path, round_index: int) -> float:
    """Restore accounted trial time without treating missing history as zero."""
    if not path.exists():
        if path.with_name(f"results.round-{round_index}.json").exists():
            raise ValueError(f"Missing elapsed-time history: {path}")
        return 0.0
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("round") != round_index:
        raise ValueError(f"Invalid progress round: {path}")

    def seconds(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
            raise ValueError(f"Invalid elapsed time in {path}: {value!r}")
        return value

    # Legacy snapshots contain only the latest attempt. Keep their known time,
    # but never claim that overwritten attempts have been recovered.
    latest = sum(seconds(t["elapsed_s"]) for t in data["trials"] if t.get("status") == "done")
    total = seconds(data.get("cumulative_elapsed_s", latest))
    if total < latest:
        raise ValueError(f"Cumulative elapsed time is smaller than trial time: {path}")
    return total


def _write_progress(path: Path, progress: dict) -> None:
    """Replace the budget snapshot atomically; persistence failure stops execution."""
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(progress, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class AgentCandidateStrategy:
    def __init__(self, run_dir, round_index=1, max_trials=None, time_limit_seconds=None, fitness_evaluator=None):
        self.run_dir = Path(run_dir)
        self.round_index = round_index
        self.max_trials = max_trials
        self.time_limit_seconds = time_limit_seconds
        self.fitness_evaluator = fitness_evaluator

    @property
    def candidates_path(self):
        return self.run_dir / f"candidates.round-{self.round_index}.json"

    @property
    def results_path(self):
        return self.run_dir / f"results.round-{self.round_index}.json"

    def run(self, scheduler, target_field, search_space_context=None):
        context = search_space_context or {}
        multihost = is_multihost_context(context)
        if getattr(scheduler, "engine", None) == MULTIHOST_INFER_ENGINE:
            from .topology import validate_simulator_topology

            validate_simulator_topology(context, scheduler.simulator)
        if getattr(scheduler, "engine", None) == "vllm_pd":
            from .pd import validate_simulator

            validate_simulator(context, scheduler.simulator)
            scheduler.pd_agent_context = context
            scheduler.pd_archive_root = self.run_dir / "pd_deployments"
        candidates = self._load_candidates()
        if multihost or (context).get("deployment", {}).get("type") == "pd":
            archive = self.run_dir / f"context.round-{self.round_index}.json"
            archive.write_text(json.dumps(context, indent=2, ensure_ascii=False), encoding="utf-8")
        validations = [validate_candidate(context, c.to_dict() if hasattr(c, 'to_dict') else c) for c in candidates]
        valid = [v for v in validations if v["valid"]]
        if validations and not valid:
            reasons = "; ".join(f"{v.get('candidate_id')}: {'; '.join(v['errors'])}" for v in validations)
            logger.warning(
                "Round {} runs 0 trials: all {} candidate(s) rejected by validation — {}",
                self.round_index,
                len(validations),
                reasons,
            )
        trials = []
        progress_path = self.run_dir / f"progress.round-{self.round_index}.json"
        previous_elapsed = _load_elapsed_progress(progress_path, self.round_index)

        def _now_iso():
            return time.strftime("%Y-%m-%dT%H:%M:%S")

        def _update_progress(status, stage, completed_trials, valid_candidates):
            completed_ids = {t.candidate_id for t in completed_trials if t is not None}
            all_trials = [_trial_progress_entry(t) for t in completed_trials if t is not None]
            pending_seen = False
            for v in valid_candidates:
                cid = v.get("candidate_id") or (v.get("candidate", {}) or {}).get("candidate_id", "")
                if cid in completed_ids:
                    continue
                if not pending_seen:
                    all_trials.append(
                        {"candidate_id": cid, "status": "running" if stage == "trial_cold_start" else "pending"}
                    )
                    pending_seen = True
                else:
                    all_trials.append({"candidate_id": cid, "status": "pending"})
            running_count = 1 if stage == "trial_cold_start" and len(completed_trials) < len(valid_candidates) else 0
            progress = {
                "round": self.round_index,
                "status": status,
                "stage": stage,
                "total": len(valid_candidates),
                "completed": len(completed_trials),
                "running": running_count,
                "failed": sum(1 for t in completed_trials if t is not None and t.fitness >= float("inf")),
                "trials": all_trials,
                # Base this on the snapshot loaded once per run, not the last
                # update, so repeated progress writes cannot double-count time.
                "cumulative_elapsed_s": previous_elapsed + sum(t.elapsed_seconds for t in completed_trials),
                "timestamps": {"updated": _now_iso()},
            }
            _write_progress(progress_path, progress)

        deadline = None
        if self.time_limit_seconds and self.time_limit_seconds > 0:
            deadline = time.monotonic() + self.time_limit_seconds

        # 首 trial 前即写进度，避免冷启动期无任何信号（issue 2.1）
        _update_progress("starting", "preparing", [], valid[: self.max_trials])

        for validation in valid[: self.max_trials]:
            if deadline and time.monotonic() >= deadline:
                logger.warning("Time limit reached, stopping round {}", self.round_index)
                break
            _update_progress("running", "trial_cold_start", trials, valid[: self.max_trials])
            trial = self._run_trial(validation, scheduler, target_field, context)
            trials.append(trial)
            _update_progress("running", "trial_completed", trials, valid[: self.max_trials])

        # 保留最终状态（不再 unlink），Monitor 可据此区分"完成"与"卡死"
        _update_progress("completed", "round_done", trials, valid[: self.max_trials])

        # Write results with embedded validation
        self._write_results(trials, validations)
        # Hard-constraint preference: pick the best among SLO-compliant trials
        # first; only fall back to the full pool when nothing is compliant.
        compliant = [t for t in trials if t is not None and t.slo_violated is False]
        pool = compliant if compliant else [t for t in trials if t is not None]
        best = min(pool, key=lambda t: t.fitness, default=None)
        best_candidate = None
        if best:
            best_candidate = next((c for c in candidates if c.candidate_id == best.candidate_id), None)
        return SearchResult(
            best_params=best.params if best else {},
            best_fitness=best.fitness if best else inf,
            trials=trials,
            best_candidate=best_candidate,
        )

    def _load_candidates(self):
        if not self.candidates_path.exists():
            raise FileNotFoundError("Candidate file not found: {}".format(self.candidates_path))
        data = json.loads(self.candidates_path.read_text(encoding="utf-8"))
        if data.get("round") != self.round_index:
            raise ValueError(
                "Candidate file {} declares round {} but this is round {} — regenerate the "
                "candidate file for the current round".format(self.candidates_path, data.get("round"), self.round_index)
            )
        return [Candidate.from_dict(item, i) for i, item in enumerate(data.get("candidates", []))]

    def _run_trial(self, validation: dict, scheduler, target_field: list, search_space_context: dict | None = None):
        candidate_dict = validation.get("candidate") or {}
        if str(candidate_dict.get("type") or "").strip().lower() == SWEEP_TRIAL_TYPE:
            return self._run_sweep_trial(validation, scheduler, target_field, search_space_context)
        multihost = is_multihost_context(search_space_context)
        if (search_space_context or {}).get("deployment", {}).get("type") == "pd":
            scheduler.pd_candidate_identity = {"round": self.round_index, "candidate_id": validation["candidate_id"]}
            scheduler.simulate_launch_plan = {}
            scheduler.simulator._optix_pd_launch_plan = {}
        params = validation["params"]
        resolved_field = self._params_to_target_field(params, target_field, search_space_context)
        candidate_id = validation["candidate_id"]
        if resolved_field is None:
            failure = TrialFailure(
                category="constraint",
                sub_category="ratio",
                message="Failed to resolve target field from candidate params",
                suggested_action="fix_ratio",
            )
            return TrialResult(
                params=params,
                fitness=inf,
                candidate_id=candidate_id,
                source="agent",
                error="Failed to resolve target field",
                failure=failure,
                metadata={"round_id": self.round_index},
            )
        position = field_to_param(tuple(resolved_field))
        start = time.monotonic()
        classification_source: object = None
        try:
            # Decision-grade data: disable early exit so every trial produces
            # complete metrics (mirrors PSO _run_complete_evaluation).
            with scheduler.disable_early_exit():
                perf = scheduler.run(position, tuple(resolved_field))
            error_info = scheduler.error_info or "Eval failed"
            classification_source = error_info
            if scheduler.last_outcome and getattr(scheduler.last_outcome, "status", None) == "failed":
                fitness, error = inf, error_info
                slo_violated = None
            else:
                fitness = (
                    self.fitness_evaluator.minimum_algorithm(perf)
                    if self.fitness_evaluator
                    else (getattr(perf, "generate_speed", inf) or inf)
                )
                error = None
                slo_violated = compute_slo_violated(perf, self.fitness_evaluator)
        except Exception as exc:
            logger.error("Trial failed for candidate {}: {}", candidate_id, exc)
            perf = getattr(scheduler, "performance_index", None)
            fitness, error = inf, str(exc)
            slo_violated = None
            classification_source = exc
        elapsed = time.monotonic() - start

        # Classify failure
        failure = None
        if error:
            failure_dict = classify_failure(
                classification_text(classification_source), getattr(scheduler, "last_outcome", None)
            )
            if failure_dict:
                failure = TrialFailure(
                    category=failure_dict["category"],
                    sub_category=failure_dict.get("sub_category", ""),
                    message=failure_dict.get("message", error),
                    evidence_line=failure_dict.get("evidence_line", ""),
                    suggested_action=failure_dict.get("suggested_action", ""),
                    offending_params=dict(params),
                )

        try:
            scheduler.save_result(fitness=fitness, candidate_id=candidate_id, run_dir=str(self.run_dir))
        except Exception as exc:
            logger.warning("Failed to save trial result: {}", exc)
            if (search_space_context or {}).get("deployment", {}).get("type") == "pd":
                fitness, error = inf, str(exc)
                failure = TrialFailure(category="unknown", message=str(exc), suggested_action="inspect_cleanup")
        metadata = {"round_id": self.round_index}
        if multihost or (search_space_context or {}).get("deployment", {}).get("type") == "pd":
            from copy import deepcopy

            metadata["launch_plan"] = deepcopy(getattr(scheduler, "simulate_launch_plan", {}))
            if (search_space_context or {}).get("deployment", {}).get("type") == "pd":
                # Full script evidence is retained in the immutable attempt archive.
                plan = metadata["launch_plan"]
                if plan.get("archive_id"):
                    plan.pop("files", None)
                metadata["deployment_proposal"] = deepcopy(search_space_context["deployment"].get("round_manifest"))
            metadata["requested_params"] = dict(params)
            effective = getattr(scheduler, "simulate_run_info", None)
            if effective:
                params = {field.name: field.value for field in effective}
            metadata["parameter_metadata"] = [
                {"name": field.name, "dtype": field.dtype, "config_position": field.config_position}
                for field in resolved_field
            ]
        return TrialResult(
            params=params,
            fitness=fitness,
            performance=perf,
            candidate_id=candidate_id,
            error=error,
            source="agent",
            elapsed_seconds=elapsed,
            failure=failure,
            metadata=metadata,
            slo_violated=slo_violated,
        )

    def _run_sweep_trial(
        self, validation: dict, scheduler, target_field: list, search_space_context: dict | None = None
    ):
        params = validation["params"]
        candidate_id = validation["candidate_id"]
        candidate_dict = validation.get("candidate") or {}
        resolved_field = self._params_to_target_field(params, target_field, search_space_context)
        if resolved_field is None:
            return TrialResult(
                params=params,
                fitness=inf,
                candidate_id=candidate_id,
                source="agent",
                error="Failed to resolve target field",
                failure=TrialFailure(
                    category="constraint",
                    sub_category="ratio",
                    message="Failed to resolve target field from candidate params",
                    suggested_action="fix_ratio",
                ),
                metadata={"round_id": self.round_index, "trial_kind": SWEEP_TRIAL_TYPE},
            )
        start = time.monotonic()
        error = None
        crashed = False
        sweep_results = []
        classification_source: object = None
        try:
            levels = candidate_dict.get("concurrency_levels") or default_concurrency_levels(search_space_context)
            position = field_to_param(tuple(resolved_field))
            with scheduler.disable_early_exit():
                sweep_results = scheduler.run_concurrency_sweep(
                    position,
                    tuple(resolved_field),
                    levels,
                    candidate_id=candidate_id,
                    early_stop_tpot=_active_latency_slo(self.fitness_evaluator, "tpot"),
                    early_stop_ttft=_active_latency_slo(self.fitness_evaluator, "ttft"),
                )
        except ConcurrencySweepError as exc:
            logger.error("Concurrency sweep aborted for candidate {}: {}", candidate_id, exc)
            crashed = True
            sweep_results = list(exc.sweep_results)
            error = str(exc)
            classification_source = exc
        except Exception as exc:
            logger.error("Sweep trial failed for candidate {}: {}", candidate_id, exc)
            error = str(exc)
            classification_source = exc
        elapsed = time.monotonic() - start

        best = select_best_sweep_level(sweep_results, fitness_evaluator=self.fitness_evaluator)
        attempted = [result for result in sweep_results if not result.get("skipped")]
        succeeded = sum(1 for result in attempted if result.get("performance") is not None)
        cliff_limited = any(result.get("skipped") == "slo_cliff" for result in sweep_results)
        if error is None:
            if best is None:
                error = "concurrency sweep produced no successful level"
            elif succeeded < MIN_SUCCESSFUL_SWEEP_LEVELS and not (cliff_limited and succeeded >= 1):
                error = (
                    f"concurrency sweep: {succeeded} of {len(attempted)} levels succeeded "
                    f"(need >= {MIN_SUCCESSFUL_SWEEP_LEVELS})"
                )

        result_params = dict(params)
        if best is not None:
            result_params["CONCURRENCY"] = best["concurrency"]
        if error is None:
            perf = best["performance"]
            fitness = (
                self.fitness_evaluator.minimum_algorithm(perf)
                if self.fitness_evaluator
                else (getattr(perf, "generate_speed", inf) or inf)
            )
            slo_violated = compute_slo_violated(perf, self.fitness_evaluator)
        else:
            perf = best["performance"] if best is not None else None
            fitness, slo_violated = inf, None

        failure = None
        if error:
            failure_dict = classify_failure(
                classification_text(classification_source if classification_source is not None else error),
                getattr(scheduler, "last_outcome", None),
            )
            if failure_dict:
                failure = TrialFailure(
                    category=failure_dict["category"],
                    sub_category=failure_dict.get("sub_category", ""),
                    message=failure_dict.get("message", error),
                    evidence_line=failure_dict.get("evidence_line", ""),
                    suggested_action=failure_dict.get("suggested_action", ""),
                    offending_params=dict(params),
                )
            elif crashed:
                failure = TrialFailure(
                    category="service",
                    sub_category="crash",
                    message=error,
                    suggested_action="retry_or_skip",
                    offending_params=dict(params),
                )

        if best is not None:
            scheduler.backfill_sweep_best(best["performance"], best["concurrency"])
        try:
            scheduler.save_result(
                fitness=fitness,
                candidate_id=candidate_id,
                run_dir=str(self.run_dir),
            )
        except Exception as exc:
            logger.warning("Failed to save trial result: {}", exc)
        metadata = {
            "round_id": self.round_index,
            "trial_kind": SWEEP_TRIAL_TYPE,
            "sweep": [_sweep_metadata_entry(result) for result in sweep_results],
            "best_concurrency": best["concurrency"] if best is not None else None,
            "best_metric": SWEEP_BEST_METRIC,
        }
        return TrialResult(
            params=result_params,
            fitness=fitness,
            performance=perf,
            candidate_id=candidate_id,
            error=error,
            source="agent",
            elapsed_seconds=elapsed,
            failure=failure,
            metadata=metadata,
            slo_violated=slo_violated,
        )

    def _params_to_target_field(
        self, params: dict, target_field: list, search_space_context: dict | None = None
    ) -> list:
        return resolve_execution_fields(params, target_field, search_space_context)

    def _write_results(self, trials, validations=None):
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "round": self.round_index,
            "trials": [t.to_dict() for t in trials],
        }
        if validations is not None:
            data["validation"] = {
                "valid_count": sum(1 for v in validations if v["valid"]),
                "invalid_count": sum(1 for v in validations if not v["valid"]),
                "candidates": validations,
            }
        self.results_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
