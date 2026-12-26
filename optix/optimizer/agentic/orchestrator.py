# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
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
"""Agent 寻优跨轮编排器。

把跨轮状态逻辑从 CLI 入口 ``_run_optimizer`` 提取为可独立构造与测试的
``AgentOptimizer``：resume 扫描、baseline 检查点、并发/请求率钉死、多轮
收敛双门。单轮候选的生成与实测仍由 :class:`AgentCandidateStrategy` 承担，
本类只负责"轮"的编排与跨轮状态。
"""

import json
import os
from math import isfinite
from pathlib import Path

from loguru import logger

from ...config.constant import MULTIHOST_INFER_ENGINE

from ...config.config import PerformanceIndex
from ...logging import LogStage
from .coverage import search_space_coverage
from .strategies import AgentCandidateStrategy


class AgentOptimizer:
    """跨轮编排：resume / baseline checkpoint / 并发钉死 / 收敛双门。

    ``pso`` 同时充当 fitness evaluator、scheduler 与 target_field 的持有者；
    ``agent_config`` 为 :class:`AgentOptimizerConfig`；``run_dir`` 缺省时按
    ``agent_config`` 解析（显式传入便于测试使用临时目录）。
    """

    def __init__(self, *, pso, agent_config, run_dir=None):
        self.pso = pso
        self.config = agent_config
        if run_dir is not None:
            self.run_dir = Path(run_dir)
        elif agent_config.run_dir:
            self.run_dir = Path(agent_config.run_dir)
        else:
            self.run_dir = Path.cwd() / ".agent_optimizer" / "runs" / agent_config.run_id
        scheduler = getattr(self.pso, "scheduler", None)
        if scheduler is not None:
            scheduler.observability_root = self.run_dir / "observability"
            scheduler.observability_round_index = 0

    @property
    def _max_rounds(self) -> int:
        return max(self.config.max_rounds, 1)

    @property
    def _convergence_rounds(self) -> int:
        return max(self.config.convergence_rounds, 1)

    def run(self) -> str:
        if getattr(self.pso.scheduler, "engine", None) == "vllm_pd":
            from .pd import controller_session

            with controller_session(self.run_dir):
                return self._run()
        else:
            return self._run()

    def _run(self) -> str:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        completed_rounds, global_best_fitness = self._scan_completed_rounds()
        context = self._load_multihost_context()
        if getattr(self.pso.scheduler, "engine", None) == "vllm_pd":
            from .pd import validate_simulator
            from .pd_state import resolve_search_budget

            context = self._load_search_space_context()
            validate_simulator(context, self.pso.scheduler.simulator)
            purpose = context.get("deployment", {}).get("round_manifest", {}).get("purpose", "search")
            if purpose == "search":
                context["pd_budget"] = resolve_search_budget(self.run_dir, self._max_rounds)
            self.pso.scheduler.pd_agent_context = context
            self.pso.scheduler.pd_trial_purpose = "bootstrap" if purpose == "bootstrap" else "baseline"
            self.pso.scheduler.pd_archive_root = self.run_dir / "pd_deployments"
            manifest = context.get("deployment", {}).get("round_manifest", {})
            self.pso.scheduler.pd_candidate_identity = {
                "round": manifest.get("round", 0),
                "candidate_id": manifest.get("candidate_id", "bootstrap") if purpose == "bootstrap" else "baseline",
            }
        # Search space is a precondition: validate it before paying for a full
        # baseline deployment instead of after it.
        if context is None:
            context = self._load_search_space_context()
        self._ensure_baseline()
        if getattr(self.pso.scheduler, "pd_trial_purpose", None) == "bootstrap":
            return "completed"
        if getattr(self.pso.scheduler, "engine", None) == "vllm_pd" and (self.run_dir / "pd_workflow.json").exists():
            from .pd_state import freeze_instance_specs

            baseline_path = self.run_dir / "baseline.json"
            try:
                saved = json.loads(baseline_path.read_text(encoding="utf-8"))
                layout = saved["pd_launch_plan"]["layout"]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"PD workflow baseline checkpoint {baseline_path} is missing or invalid; "
                    "preserve evidence and repair before resuming"
                ) from exc
            freeze_instance_specs(self.run_dir, layout)
        fixed_target = self._pin_concurrency()
        if getattr(self.pso.scheduler, "engine", None) == "vllm_pd":
            self.pso.scheduler.pd_trial_purpose = (
                context.get("deployment", {}).get("round_manifest", {}).get("purpose", "search")
            )
        return self._run_rounds(completed_rounds, global_best_fitness, fixed_target, context)

    def _load_multihost_context(self) -> dict | None:
        """Validate cluster context before baseline startup when required."""
        if getattr(self.pso.scheduler, "engine", None) != MULTIHOST_INFER_ENGINE:
            return None
        from .topology import validate_simulator_topology

        context = self._load_search_space_context()
        validate_simulator_topology(context, self.pso.scheduler.simulator)
        return context

    # ------------------------------------------------------------------ #
    # Resume: scan for prior completed rounds
    # ------------------------------------------------------------------ #
    def _scan_completed_rounds(self):
        """读取各轮 results.round-N.json，识别已成功完成的轮次。

        O5: 仅当本轮存在 >=1 个无 error 且 fitness 有限的 trial 才算"完成轮"；
        全败轮 (error 非空 / fitness=inf) 不得计入 completed_rounds，恢复后自动重跑。
        """
        global_best_fitness = float("inf")
        completed_rounds = set()
        is_pd = getattr(self.pso.scheduler, "engine", None) == "vllm_pd"

        for r in range(1, self._max_rounds + 1):
            results_path = self.run_dir / f"results.round-{r}.json"
            if not results_path.exists():
                continue
            try:
                data = json.loads(results_path.read_text(encoding="utf-8"))
                trials = data.get("trials", [])
                succeeded = [
                    t
                    for t in trials
                    if t.get("error") is None
                    and isinstance((fitness := t.get("fitness")), (int, float))
                    and isfinite(fitness)
                ]
                if succeeded:
                    completed_rounds.add(r)
                    if is_pd:
                        succeeded = [
                            t
                            for t in succeeded
                            if ((t.get("metadata") or {}).get("deployment_proposal") or {}).get("purpose", "search")
                            == "search"
                        ]
                    round_best = min(
                        (t["fitness"] for t in succeeded),
                        default=float("inf"),
                    )
                    if round_best < global_best_fitness:
                        global_best_fitness = round_best
                else:
                    logger.warning(
                        "Round {} found but no successful trial ({} trial(s) in file) — will be re-run on resume",
                        r,
                        len(trials),
                    )
            except Exception as exc:
                logger.warning(
                    "Failed to parse round {} from trials during resume scan: {}",
                    r,
                    exc,
                )

        if completed_rounds:
            logger.info(
                "Resuming: {} round(s) already complete, best_fitness={}, next round={}",
                len(completed_rounds),
                global_best_fitness,
                max(completed_rounds) + 1,
            )
        return completed_rounds, global_best_fitness

    # ------------------------------------------------------------------ #
    # Baseline: load checkpoint if available, otherwise run and save
    # ------------------------------------------------------------------ #
    def _ensure_baseline(self) -> None:
        baseline_path = self.run_dir / "baseline.json"
        pd = getattr(self.pso.scheduler, "engine", None) == "vllm_pd"
        bootstrap = pd and self.pso.scheduler.pd_trial_purpose == "bootstrap"
        if bootstrap:
            self.pso._baseline_from_checkpoint = False
        if baseline_path.exists() and not bootstrap:
            try:
                saved = json.loads(baseline_path.read_text(encoding="utf-8"))
                if pd:
                    self._validate_pd_baseline(saved)
                    if not isinstance(saved.get("pd_launch_plan"), dict) or not isinstance(
                        saved["pd_launch_plan"].get("layout"), dict
                    ):
                        raise ValueError("PD baseline must contain a launch layout")
                self.pso.default_res = PerformanceIndex(**saved.get("performance", {}))
                self.pso.default_fitness = saved.get("fitness", float("inf"))
                logger.info(
                    "Skipping baseline — loaded checkpoint (fitness={})",
                    self.pso.default_fitness,
                )
                # Still need simulator/benchmark data fields set up,
                # but skip the actual baseline run
                self.pso._baseline_from_checkpoint = True
            except Exception as exc:
                logger.warning("Failed to load baseline checkpoint: {}, re-running", exc)
                self.pso._baseline_from_checkpoint = False
                if pd:
                    raise ValueError(
                        "Invalid PD baseline checkpoint; preserve evidence and repair before resuming"
                    ) from exc

        with logger.contextualize(stage=LogStage.BASELINE.value):
            self.pso.prepare_plugin()

        if pd:
            self._validate_pd_baseline(
                {
                    "fitness": self.pso.default_fitness,
                    "performance": self.pso.default_res.model_dump(mode="json") if self.pso.default_res else {},
                    "pd_context": self.pso.scheduler.pd_agent_context,
                }
            )
        if bootstrap:
            return

        # Save baseline checkpoint for future runs
        if not baseline_path.exists() and getattr(self.pso, "default_res", None) is not None:
            try:
                perf = self.pso.default_res
                baseline_path.write_text(
                    json.dumps(
                        {
                            "fitness": getattr(self.pso, "default_fitness", float("inf")),
                            **(
                                {
                                    "pd_context": self.pso.scheduler.pd_agent_context,
                                    "pd_launch_plan": self.pso.scheduler.simulate_launch_plan,
                                    "pd_parameters": {
                                        field.name: field.value for field in self.pso.scheduler.simulate_run_info
                                    },
                                }
                                if getattr(self.pso.scheduler, "engine", None) == "vllm_pd"
                                else {}
                            ),
                            "parameters": {field.name: field.value for field in self.pso.scheduler.simulate_run_info},
                            "performance": {
                                "generate_speed": getattr(perf, "generate_speed", None),
                                "time_to_first_token": getattr(perf, "time_to_first_token", None),
                                "time_per_output_token": getattr(perf, "time_per_output_token", None),
                                "success_rate": getattr(perf, "success_rate", None),
                                "throughput": getattr(perf, "throughput", None),
                            },
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception as exc:
                logger.warning("Failed to write baseline checkpoint {}: {}", baseline_path, exc)
                if pd:
                    raise
        self._write_baseline_results_round0()

    def _write_baseline_results_round0(self) -> None:
        """Mirror the baseline into results.round-0.json for statistics/coverage tools."""
        if getattr(self.pso, "default_res", None) is None:
            return
        results_path = self.run_dir / "results.round-0.json"
        perf = self.pso.default_res
        fields = getattr(self.pso.scheduler, "simulate_run_info", []) or []
        params = {field.name: field.value for field in fields}
        snapshot_params: dict = {}
        if not params:
            # Checkpoint-resumed runs may still have no plugin fields. Fall back to
            # the authoritative snapshot stored in baseline.json, including legacy
            # PD checkpoints that only saved pd_parameters.
            try:
                saved = json.loads((self.run_dir / "baseline.json").read_text(encoding="utf-8"))
                snapshot_params = dict(saved.get("pd_parameters") or saved.get("parameters") or {})
                params = snapshot_params
            except Exception as exc:
                logger.warning("Failed to read baseline parameter snapshot: {}", exc)
        payload = json.dumps(
            {
                "round": 0,
                "trials": [
                    {
                        "candidate_id": "baseline",
                        "params": params,
                        "fitness": getattr(self.pso, "default_fitness", float("inf")),
                        "error": None,
                        "performance": {
                            "generate_speed": getattr(perf, "generate_speed", None),
                            "time_to_first_token": getattr(perf, "time_to_first_token", None),
                            "time_per_output_token": getattr(perf, "time_per_output_token", None),
                            "success_rate": getattr(perf, "success_rate", None),
                            "throughput": getattr(perf, "throughput", None),
                        },
                        "metadata": {
                            "round_id": 0,
                            "trial_type": "optimization",
                            "source": "engine-baseline",
                        },
                    }
                ],
            },
            indent=2,
        )

        if results_path.exists():
            if not snapshot_params:
                return
            try:
                existing = json.loads(results_path.read_text(encoding="utf-8"))
                trial = (existing.get("trials") or [{}])[0]
                if not isinstance(trial, dict) or trial.get("params"):
                    return
            except Exception as exc:
                logger.warning("Failed to inspect baseline mirror {}: {}", results_path, exc)
                return

        tmp_path = results_path.with_name(results_path.name + ".tmp")
        try:
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, results_path)
            logger.info("Baseline mirrored into results.round-0.json for statistics/coverage tools")
        except Exception as exc:
            logger.warning("Failed to mirror baseline into results.round-0.json: {}", exc)
            tmp_path.unlink(missing_ok=True)

    def _validate_pd_baseline(self, saved):
        performance = saved.get("performance", {})
        required = (
            "throughput",
            "time_to_first_token",
            "time_per_output_token",
            "success_rate",
        )
        if not isfinite(float(saved.get("fitness", float("inf")))):
            raise ValueError("PD baseline fitness must be finite")
        if any(
            isinstance(performance.get(k), bool)
            or not isinstance(performance.get(k), (int, float))
            or not isfinite(performance[k])
            for k in required
        ):
            raise ValueError("PD baseline metrics must be finite numbers")
        if performance["throughput"] <= 0 or not 0 < performance["success_rate"] <= 1:
            raise ValueError("PD baseline must contain successful measured requests")
        if any(performance[k] < 0 for k in ("time_to_first_token", "time_per_output_token")):
            raise ValueError("PD baseline latency cannot be negative")
        original = saved.get("pd_context", {})
        current = self.pso.scheduler.pd_agent_context
        for key in ("model", "benchmark", "benchmark_spec", "model_info"):
            if original.get(key) != current.get(key):
                raise ValueError(f"PD baseline {key} differs from experiment")

    # ------------------------------------------------------------------ #
    # Concurrency/request-rate pinning, shared with PSO run_plugin
    # ------------------------------------------------------------------ #
    def _pin_concurrency(self):
        """按运行模式归约搜索空间（复用 PSO ``adapter_target_field``，意见#9 去重）。

        O7: calibration=true 时并发维度被钉死为 max、候选并发值失效，通过回调显式告警。
        """
        from ...optimizer.optimizer import (
            adapter_target_field,
        )  # 延迟 import，避免顶层连带加载 pandas

        with adapter_target_field(self.pso, on_pin_concurrency=self._warn_concurrency_pinned):
            # with 内取引用 = 钉死后的 deepcopy 副本；退出后属性虽恢复，副本仍有效
            return self.pso.target_field

    @staticmethod
    def _warn_concurrency_pinned(field) -> None:
        logger.warning(
            "use_request_rate_calibration=true: field '{}' pinned to max ({}) — candidate "
            "concurrency values are IGNORED in this run; set use_request_rate_calibration=false "
            "to let candidates take effect",
            field.name,
            field.value,
        )

    # ------------------------------------------------------------------ #
    # Search-space context shared across rounds
    # ------------------------------------------------------------------ #
    def _load_search_space_context(self) -> dict:
        context_path = self.run_dir / "context.json"
        if not context_path.exists():
            raise ValueError(
                f"Search-space context not found: {context_path}. Establish the search space "
                "first per the optix-assistant skill workflow (context.json with a "
                "'search_space' section) before running agent-mode optimization."
            )
        context = json.loads(context_path.read_text(encoding="utf-8"))
        search_space = context.get("search_space")
        if search_space is None:
            raise ValueError(
                f"Search-space context {context_path} has no 'search_space' section. Establish "
                "the search space first per the optix-assistant skill workflow."
            )
        if not isinstance(search_space, dict):
            raise ValueError(
                f"Search-space context {context_path}: 'search_space' must be an object, "
                f"got {type(search_space).__name__}. Rebuild it per the optix-assistant "
                "skill workflow."
            )
        return context

    # ------------------------------------------------------------------ #
    # Multi-round loop with dual-gate convergence
    # ------------------------------------------------------------------ #
    def _run_rounds(self, completed_rounds, global_best_fitness, fixed_target, context) -> str:
        no_improvement_streak = 0
        stop_status = "completed"
        stop_rounds_done = 0
        stop_trials_done = 0
        stop_reasons = []

        rounds = range(1, self._max_rounds + 1)
        is_pd = getattr(self.pso.scheduler, "engine", None) == "vllm_pd"
        purpose = "search"
        if is_pd:
            from .pd import positive_integer

            manifest = context.get("deployment", {}).get("round_manifest")
            if manifest:
                if "round" not in manifest:
                    raise ValueError("PD round_manifest is missing required round")
                selected_round = positive_integer(manifest["round"], "PD manifest round")
                purpose = manifest.get("purpose", "search")
                if purpose == "search" and selected_round > self._max_rounds:
                    raise ValueError("PD experiment search round budget exhausted")
                rounds = (selected_round,)
        with logger.contextualize(stage=LogStage.SEARCH.value):
            for round_index in rounds:
                # Skip already-completed rounds
                if round_index in completed_rounds:
                    logger.info("Round {} already complete — skipping", round_index)
                    continue

                candidates_path = self.run_dir / f"candidates.round-{round_index}.json"
                if not candidates_path.exists():
                    coverage = search_space_coverage(
                        self.run_dir, min_rounds=self.config.min_rounds, min_trials=self.config.min_trials
                    )
                    stop_status = "stopped_no_next_candidate" if coverage["ok"] else "incomplete"
                    stop_rounds_done = coverage["rounds_done"]
                    stop_trials_done = coverage["trials_done"]
                    stop_reasons = coverage["reasons"]
                    logger.warning(
                        "Candidate file not found: {}. Stopping at round {}/{}; status={} "
                        "(rounds_done={}, min_rounds={}, trials_done={}, min_trials={}, reasons={})",
                        candidates_path,
                        round_index - 1,
                        self._max_rounds,
                        stop_status,
                        coverage["rounds_done"],
                        self.config.min_rounds,
                        coverage["trials_done"],
                        self.config.min_trials,
                        coverage["reasons"],
                    )
                    break

                self.pso.scheduler.observability_round_index = round_index
                strategy = AgentCandidateStrategy(
                    run_dir=self.run_dir,
                    round_index=round_index,
                    max_trials=self.config.max_trials,
                    time_limit_seconds=self.config.time_limit_minutes * 60
                    if self.config.time_limit_minutes > 0
                    else None,
                    fitness_evaluator=self.pso,
                )
                result = strategy.run(self.pso.scheduler, fixed_target, context)

                round_best = result.best_fitness

                # A round with no successful trials must fail the run on its own:
                # carrying a non-finite round_best forward would let historical
                # global_best and coverage mask the current-round failure.
                if not isfinite(round_best):
                    logger.error("Agent {} round {} failed: no successful trials", purpose, round_index)
                    return "failed"

                logger.info("Round {} complete: best_fitness={}", round_index, round_best)

                if is_pd:
                    # A PD controller owns one frozen deployment; the Skill restarts
                    # OptiX with a new configuration for the next candidate.
                    if purpose != "search":
                        logger.success("PD Agent {} round {} complete: fitness={}", purpose, round_index, round_best)
                        return "completed"
                    # Include the current round in the final search status.
                    global_best_fitness = min(global_best_fitness, round_best)
                    break

                # Convergence check (only counts newly-executed rounds)
                if round_best < float("inf"):
                    improvement = (
                        (global_best_fitness - round_best) / global_best_fitness
                        if global_best_fitness < float("inf")
                        else 1.0
                    )
                    if improvement > 0.01:
                        no_improvement_streak = 0
                        if round_best < global_best_fitness:
                            global_best_fitness = round_best
                    else:
                        no_improvement_streak += 1
                        logger.info(
                            "No significant improvement for {} consecutive rounds",
                            no_improvement_streak,
                        )

                if no_improvement_streak >= self._convergence_rounds:
                    # Dual-gate convergence: trend AND search-space coverage.
                    coverage = search_space_coverage(
                        self.run_dir,
                        min_rounds=self.config.min_rounds,
                        min_trials=self.config.min_trials,
                    )
                    if coverage["ok"]:
                        stop_status = "converged"
                        logger.success(
                            "Convergence detected: no improvement for {} consecutive rounds and "
                            "search-space coverage satisfied (rounds={}, trials={}). Stopping at round {}/{}.",
                            self._convergence_rounds,
                            coverage["rounds_done"],
                            coverage["trials_done"],
                            round_index,
                            self._max_rounds,
                        )
                        break
                    logger.info(
                        "No improvement for {} consecutive rounds, but coverage incomplete — continuing: {}",
                        self._convergence_rounds,
                        "; ".join(coverage["reasons"]),
                    )

        # 自然跑满轮次但 coverage 未达标同样是"未完成"（检视 202107781 同源意见）：
        # agent 多轮口径统一用 coverage["ok"]；PD 单轮 rerun 的 completed 语义是
        # "本轮完成"，不套多轮 coverage 门槛。
        if not is_pd and stop_status == "completed" and global_best_fitness < float("inf"):
            coverage = search_space_coverage(
                self.run_dir, min_rounds=self.config.min_rounds, min_trials=self.config.min_trials
            )
            if not coverage["ok"]:
                stop_status = "incomplete"
                stop_rounds_done = coverage["rounds_done"]
                stop_trials_done = coverage["trials_done"]
                stop_reasons = coverage["reasons"]

        if stop_status == "incomplete":
            logger.error(
                "Agent optimization INCOMPLETE: coverage unmet after {} round(s), {} trial(s) "
                "(status=INCOMPLETE; reasons: {})",
                stop_rounds_done,
                stop_trials_done,
                "; ".join(stop_reasons) or "coverage gates unmet",
            )
        elif global_best_fitness < float("inf"):
            logger.success(
                "Agent optimization complete (status={}): best_fitness={}",
                stop_status,
                global_best_fitness,
            )
        else:
            stop_status = "failed"
            logger.error("Agent optimization failed: no successful trials across all rounds")
        return stop_status
