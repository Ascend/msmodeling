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

import argparse
import copy
import logging
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from functools import partial
import multiprocessing as mp
from multiprocessing.context import BaseContext
import os
from typing import Callable, Iterator, Optional, Type

import pandas as pd
import torch

from tensor_cast import config
from tensor_cast.core.model_runner import ModelRunner
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.performance_model.op_efficiency import OpEfficiencySummary, OpEfficiencyWorkbookError
from tensor_cast.device import DeviceProfile
from serving_cast.service.multimodal import UndeployableCandidateError
from tensor_cast.layers.parallel_linear import InvalidHeadParallelismError
from tensor_cast.model_config import InvalidLocalTPError
from .service.disagg_throughput_optimizer import DisaggThroughputOptimizer
from .service.optimizer_factory import OptimizerFactory
from .service.optimizer_summary import OptimizerSummary
from .service.pd_ratio_throughput_optimizer import PDRatioThroughputOptimizer
from .service.workload_cache import WorkloadCache, WorkloadReuseModelRunner
from .service.utils import (
    DEFAULT_MAX_SEARCH_COMBINATIONS,
    LIMIT_COUNT,
    OptimizerData,
    ParallelSearchCandidate,
    UnsupportedPPConfigurationError,
    build_pp_search_candidates,
    count_search_combinations,
    is_valid_ep_domain,
    load_length_distribution,
    resolve_parallel_search_candidates,
    resolve_search_sizes,
    select_tightest_memory_info,
)


logger = logging.getLogger(__name__)


def _is_structural_candidate_error(exc: BaseException) -> bool:
    """True when the failure is about building this candidate's shapes.

    Type first: ``UndeployableCandidateError`` is the explicit contract for
    "this candidate cannot be served" (image span / encoder budget / cache
    reservation), so a new undeployable check does not need to be added to a
    brittle message list. The historical message fragments stay as a fallback
    for errors that arrive as a plain ``RuntimeError`` through the process
    pool. Everything else keeps propagating.
    """
    from serving_cast.service.multimodal import UndeployableCandidateError

    if isinstance(exc, UndeployableCandidateError):
        return True
    text = str(exc)
    return "split_sizes" in text or "vision_tp" in text


def _is_compile_failure(exc: BaseException) -> bool:
    """True when the exception chain contains a torch.compile backend failure.

    Compile failures (e.g. ``BackendCompilerFailed`` on an invalid shape for
    this TP/EP/MTP layout) are candidate-scoped: other candidates compiled
    fine, so the search should skip the offender instead of aborting. The
    chain is walked because the failure usually arrives wrapped by the
    executor call site. Import lazily: torch may be unimported in light
    test contexts.
    """
    try:
        from torch._dynamo.exc import BackendCompilerFailed, TorchDynamoException
    except ImportError:
        return False

    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, (BackendCompilerFailed, TorchDynamoException)):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


class ParallelRunner:
    def __init__(
        self,
        args: argparse.Namespace,
        executor_class: Optional[Type[Executor]] = None,
        worker_initializer: Optional[Callable] = None,
        workload_cache: WorkloadCache | None = None,
    ) -> None:
        """Initializes the optimizer with device configuration and execution backend.

        This constructor sets up the device profile based on the provided configuration,
        validates that the hardware topology supports the requested number of devices,
        and prepares the parallel execution strategy.

        Args:
            config: The parsed configuration object containing run parameters
                (e.g., device type, number of devices, input/output lengths).
                Usually an argparse.Namespace.
            executor_class: A class reference used to spawn parallel workers.
                Defaults to `concurrent.futures.ProcessPoolExecutor` if not provided.
                Useful for injecting mocks during testing.
            worker_initializer: A function to run at the start of each worker process
                (e.g., for logging setup). Defaults to `self._init_worker`.
                Must be picklable.

        Raises:
            ValueError: If the available communication grid in the device profile
                cannot support the requested number of devices (`num_devices`).
        """
        self.args = args
        self.device_profile = DeviceProfile.all_device_profiles[self.args.device]
        if self.device_profile.comm_grid.grid.nelement() < self.args.num_devices:
            raise ValueError(f"No communication grid found for {self.args.num_devices} devices.")

        self._executor_class = executor_class or ProcessPoolExecutor
        self._worker_initializer = worker_initializer or self._init_worker
        self._workload_cache = workload_cache

        self.summary_result = []
        self._efficiency_replays = []
        max_batched_tokens = getattr(self.args, "max_batched_tokens", None)
        mtp_candidates = getattr(self.args, "num_mtp_token_sizes", None) or [self.args.num_mtp_tokens]
        fixed_num_mtp_tokens = self.args.num_mtp_tokens if len(mtp_candidates) == 1 else 0
        # set input_length to None if length_distribution is provided
        input_length = self.args.input_length
        length_distribution = None
        if isinstance(input_length, str):
            length_distribution = load_length_distribution(input_length)
            input_length = None

        # G1: only populate speculative OptimizerData fields when --speculative-method is set.
        method = getattr(self.args, "speculative_method", None)
        speculative_method = None
        acceptance_length = None
        dflash_block_size = None
        dflash_acceptance_length = None
        dspark_block_size = None
        dspark_acceptance_length = None
        dspark_markov_rank = None
        if method in ("dflash", "dspark", "mtp"):
            from cli.utils import clamp_acceptance_length

            speculative_method = method
            acceptance_length = float(getattr(self.args, "acceptance_length", 5.0))
            if method in ("dflash", "dspark"):
                # Single-N: block/accept already resolved on args by arg_parse.
                # Multi-N: resolved per-iteration in _submit_task.
                resolved_block = int(getattr(self.args, "draft_block_size", 0) or 0)
                if resolved_block >= 2:
                    acceptance_length = clamp_acceptance_length(acceptance_length, resolved_block, method)
                    if method == "dspark":
                        dspark_block_size = resolved_block
                        dspark_acceptance_length = acceptance_length
                        dspark_markov_rank = getattr(self.args, "dspark_markov_rank", None)
                    else:
                        dflash_block_size = resolved_block
                        dflash_acceptance_length = acceptance_length
            elif method == "mtp":
                n = int(getattr(self.args, "num_speculative_tokens", 0) or 0)
                if n >= 1:
                    acceptance_length = clamp_acceptance_length(acceptance_length, n + 1, method)

        self.optimizer_data = OptimizerData(
            input_length=input_length,
            length_distribution=length_distribution,
            output_length=self.args.output_length,
            image_batch_size=self.args.image_batch_size,
            image_height=self.args.image_height,
            image_width=self.args.image_width,
            encoder_budget=getattr(self.args, "encoder_budget", None),
            image_cache_capacity_mib=getattr(self.args, "image_cache_capacity", None),
            ttft_limits=self.args.ttft_limits,
            max_batched_tokens=max_batched_tokens,
            max_concurrency=getattr(self.args, "max_concurrency", None),
            num_devices=self.args.num_devices,
            serving_cost=self.args.serving_cost,
            num_mtp_tokens=fixed_num_mtp_tokens,
            mtp_acceptance_rate=self.args.mtp_acceptance_rate,
            dflash_block_size=dflash_block_size,
            dflash_acceptance_length=dflash_acceptance_length,
            dspark_block_size=dspark_block_size,
            dspark_acceptance_length=dspark_acceptance_length,
            dspark_markov_rank=dspark_markov_rank,
            dspark_adaptive_verification=getattr(self.args, "dspark_adaptive_verification", False),
            dspark_adaptive_max_evaluations=getattr(self.args, "dspark_adaptive_max_evaluations", 32),
            speculative_method=speculative_method,
            acceptance_length=acceptance_length,
            prefill_devices_per_instance=self.args.prefill_devices_per_instance,
            decode_devices_per_instance=self.args.decode_devices_per_instance,
            prefix_cache_hit_rate=self.args.prefix_cache_hit_rate,
            concurrency_search_strategy=self.args.concurrency_search_strategy,
        )

    @contextmanager
    def _vision_tp_override(self) -> Iterator[None]:
        """Restore ``args.vision_tp_size`` after the sweep, however it exits.

        ``vision_tp_size`` has to be written on the runner args because
        ``UserInputConfig.from_args()`` reads the scalar name. A candidate
        without a value must not inherit the previous one, and the caller's args
        object (shared with later device/planning runs) must not stay mutated.
        """
        had_vision_tp = hasattr(self.args, "vision_tp_size")
        original_vision_tp = getattr(self.args, "vision_tp_size", None)
        try:
            yield
        finally:
            if had_vision_tp:
                self.args.vision_tp_size = original_vision_tp
            elif hasattr(self.args, "vision_tp_size"):
                # The attribute only existed because this sweep created it.
                del self.args.vision_tp_size

    def run_agg(self) -> list[OptimizerSummary]:
        logger.info(
            "Run Aggregation with ttft %r ms, tpot %r ms.",
            self.args.ttft_limits,
            self.args.tpot_limits,
        )
        combos = self._multimodal_search_combos()
        with self._vision_tp_override():
            for combo in combos:
                summary_list = self._run_agg_combo(combo)
                if summary_list is None:
                    continue
                self._add_summary_result(summary_list, self._combo_data(combo))
        self._export_best_efficiency_workbook()
        return self.summary_result

    def _combo_data(self, combo: Optional[dict]) -> OptimizerData:
        """``OptimizerData`` for one sweep candidate (also used by the caller)."""
        data = copy.deepcopy(self.optimizer_data)
        data.tpot_limits = self.args.tpot_limits
        if combo is not None:
            if combo.get("encoder_budget") is not None:
                data.encoder_budget = combo["encoder_budget"]
            if combo.get("image_cache_capacity_mib") is not None:
                data.image_cache_capacity_mib = combo["image_cache_capacity_mib"]
        return data

    def _run_agg_combo(self, combo: Optional[dict]) -> Optional[list[OptimizerSummary]]:
        """Run one sweep candidate; skip structural failures, return others."""
        if combo is not None and combo.get("vision_tp_size") is not None:
            # A sweep either sets a degree on every candidate or on none:
            # ``UserInputConfig.vision_tp_size`` is a validated ``int = 1`` and
            # rejects None, so an absent value keeps the caller's.
            self.args.vision_tp_size = combo["vision_tp_size"]
        overwrite_optimizer_data = self._combo_data(combo)
        try:
            summary_list = self._get_df_list(overwrite_optimizer_data)
        except (RuntimeError, ValueError) as exc:
            # A candidate the model cannot build (e.g. a vision tower that
            # cannot shard at this degree) is skipped and counted, exactly
            # like an undeployable encoder budget: one bad point of the
            # sweep must not abort the rest (P1-36).
            if combo is None or not _is_structural_candidate_error(exc):
                raise
            logger.warning(
                "Skipping candidate vision_tp=%r encoder_budget=%r cache=%r: %s",
                combo.get("vision_tp_size"),
                combo.get("encoder_budget"),
                combo.get("image_cache_capacity_mib"),
                exc,
            )
            return None
        if combo is not None:
            # Keep the candidate identity on every row so the sweep is
            # readable without cross-referencing the run order (P1-36).
            for summary in summary_list:
                df = summary.get_summary_df()
                if df is None or df.empty:
                    continue
                df = df.copy()
                df["vision_tp_size"] = combo.get("vision_tp_size")
                df["encoder_budget"] = combo.get("encoder_budget")
                df["image_cache_capacity_mib"] = combo.get("image_cache_capacity_mib")
                summary.set_summary_df(df)
        return summary_list

    def _multimodal_search_combos(self) -> list[Optional[dict]]:
        """Cross product of the multimodal search dimensions (P1-36).

        Returns ``[None]`` when no sweep was requested, so the historical
        single-run path and its result schema stay untouched.
        """
        budgets = getattr(self.args, "encoder_budgets", None)
        capacities = getattr(self.args, "image_cache_capacities", None)
        vision_tps = getattr(self.args, "vision_tp_sizes", None)
        # ``nargs="*"`` turns a bare flag into ``[]``, which means "the user asked
        # for a sweep" and not "no sweep": only ``None`` (flag absent) keeps the
        # historical single-run path.
        if budgets is None and capacities is None and vision_tps is None:
            return [None]
        budgets = list(budgets) if budgets else [getattr(self.args, "encoder_budget", None)]
        capacities = list(capacities) if capacities else [getattr(self.args, "image_cache_capacity", None)]
        # ``vision_tp_size`` lives on UserInputConfig, so None keeps the model's
        # own default (vision TP=1) and the scalar --vision-tp-size wins if set.
        vision_tps = list(vision_tps) if vision_tps else [getattr(self.args, "vision_tp_size", None)]
        combos = [
            {
                "vision_tp_size": vision_tp,
                "encoder_budget": budget,
                "image_cache_capacity_mib": capacity,
            }
            for vision_tp in vision_tps
            for budget in budgets
            for capacity in capacities
        ]
        logger.info(
            "Multimodal search: %d candidate(s) over vision TP %r x encoder budgets %r x cache capacities %r",
            len(combos),
            vision_tps,
            budgets,
            capacities,
        )
        return combos

    def _reject_multimodal_sweep_outside_agg(self) -> None:
        """Fail loudly when a multimodal sweep is asked for on the PD path.

        Only ``run_agg`` expands the cross product; the Prefill/Decode and PD
        ratio paths take the scalar values instead. Silently ignoring the sweep
        would hand back a single-candidate result that looks like a comparison
        of every candidate the caller listed (review: zhenyu_zhang).
        """
        requested = [
            flag
            for flag, attr in (
                ("--vision-tp-sizes", "vision_tp_sizes"),
                ("--encoder-budgets", "encoder_budgets"),
                ("--image-cache-capacities", "image_cache_capacities"),
            )
            if getattr(self.args, attr, None) is not None
        ]
        if requested:
            raise ValueError(
                f"multimodal sweep dimension(s) {', '.join(requested)} are aggregation-only; "
                "the --disagg / PD ratio paths run the scalar values. Drop the sweep flags, "
                "or run without --disagg."
            )

    def run_disagg(self) -> list[OptimizerSummary]:
        # if set pd_ratio, run PD ratio optimization
        # if set ttft_limits, run Prefill; if set tpot_limits, run Decode
        self._reject_multimodal_sweep_outside_agg()
        if self.args.enable_optimize_prefill_decode_ratio:
            return self._run_pd_ratio()

        if self.args.ttft_limits is not None:
            logger.info("Run Prefill with ttft %r ms.", self.args.ttft_limits)
            overwrite_optimizer_data = copy.deepcopy(self.optimizer_data)
            overwrite_optimizer_data.ttft_limits = self.args.ttft_limits or float("inf")
            overwrite_optimizer_data.tpot_limits = None
            overwrite_optimizer_data.num_mtp_tokens = 0
            summary_list = self._get_df_list(overwrite_optimizer_data, is_prefill=True)
            self._add_summary_result(summary_list, overwrite_optimizer_data)

        if self.args.tpot_limits is not None:
            logger.info("Run Decode with tpot %r ms.", self.args.tpot_limits)
            overwrite_optimizer_data = copy.deepcopy(self.optimizer_data)
            overwrite_optimizer_data.tpot_limits = self.args.tpot_limits or float("inf")
            overwrite_optimizer_data.ttft_limits = None
            summary_list = self._get_df_list(overwrite_optimizer_data)
            self._add_summary_result(summary_list, overwrite_optimizer_data)

        self._export_best_efficiency_workbook()
        return self.summary_result

    def _run_pd_ratio(self) -> list[OptimizerSummary]:
        """Run PD ratio optimization.

        This method performs independent optimization for Prefill and Decode,
        then combines the results to find the optimal PD ratio.

        Returns:
            List of OptimizerSummary with PD ratio results.
        """
        p_devices = self.args.prefill_devices_per_instance
        d_devices = self.args.decode_devices_per_instance

        # Phase 1 & 2: Prefill & Decode optimization
        # Each phase uses its own process pool. On Linux, forking one from a
        # worker thread is unsafe when libraries such as filelock are managing
        # descriptors, so use spawn for these nested pools. This preserves
        # Prefill/Decode parallelism and the per-phase --jobs concurrency.
        logger.info("Phase 1 & 2: Running Prefill and Decode optimization in parallel...")
        process_context = mp.get_context("spawn")
        with ThreadPoolExecutor(max_workers=2) as executor:
            p_future = executor.submit(
                self._run_pd_phase,
                devices_per_instance=p_devices,
                is_prefill=True,
                process_context=process_context,
            )
            d_future = executor.submit(
                self._run_pd_phase,
                devices_per_instance=d_devices,
                is_prefill=False,
                process_context=process_context,
            )
            p_df = p_future.result()
            d_df = d_future.result()

        # Phase 3: Combine and calculate PD ratio
        logger.info("Phase 3: Combining results and calculating PD ratio...")
        pd_optimizer = PDRatioThroughputOptimizer(
            output_length=self.args.output_length,
        )
        pd_optimizer.set_p_results(p_df)
        pd_optimizer.set_d_results(d_df)
        result_df = pd_optimizer.optimize()

        # Add result to summary_result using _add_summary_result pattern
        if result_df.empty:
            logger.info("No PD ratio results found.")
        else:
            summary = OptimizerSummary(self.optimizer_data)
            summary.set_summary_df(result_df)
            mem = select_tightest_memory_info((p_df.attrs.get("memory_info"), d_df.attrs.get("memory_info")))
            if mem:
                summary.set_memory_info(mem)
            self._add_summary_result([summary], self.optimizer_data)

        return self.summary_result

    def _add_summary_result(self, summary_list: list[OptimizerSummary], overwrite_data_config: OptimizerData):
        if len(summary_list) == 0:
            logger.info(
                "No results found with ttft %r ms, tpot %r ms",
                overwrite_data_config.ttft_limits,
                overwrite_data_config.tpot_limits,
            )
            return
        merged_df = pd.concat([s.get_summary_df() for s in summary_list], axis=0, ignore_index=True)
        summary = OptimizerSummary(overwrite_data_config)
        summary.set_summary_df(merged_df)
        # Propagate constant memory fields (total_device_memory_gb,
        # reserved_memory_gb) for text output. Per-row memory fields (weight, kv,
        # activation, avail) are already in each row of the DataFrame.
        mem = select_tightest_memory_info(source_summary.get_memory_info() for source_summary in summary_list)
        if mem:
            summary.set_memory_info(mem)
        # Propagate the PP aggregation overlap-approx flag: if any candidate's
        # result used the coarse P/D overlap approximation, the merged result is
        # approximated too. (Task 5 surfaces this as a per-row column.)
        if any(s.get_pp_mixed_pd_overlap_approx() for s in summary_list):
            summary.set_pp_mixed_pd_overlap_approx(True)
        self.summary_result.append(summary)

    def _uses_efficiency_workbook(self, user_input):
        return (
            getattr(user_input, "op_efficiency_profile", None) is not None
            or getattr(user_input, "export_op_efficiency", None) is not None
            or getattr(getattr(self, "args", None), "export_best_op_efficiency", False)
        )

    def _export_best_efficiency_workbook(self):
        if not getattr(self.args, "export_best_op_efficiency", False):
            return
        replays = self._efficiency_replays
        self._efficiency_replays = []
        if replays:
            summary = OptimizerSummary(self.summary_result[0].data_config)
            summary.set_summary_df(
                pd.concat(
                    [entry[0].get_summary_df().assign(_efficiency_replay=i) for i, entry in enumerate(replays)],
                    ignore_index=True,
                )
            )
            best = summary.get_best_result_row()
        else:
            best = None
        if best is None:
            print("No configuration satisfies the current limits. Operator efficiency workbook was not exported.")
            return

        result, user_input, optimizer_data, disagg_mode = replays[int(best["_efficiency_replay"])]
        batch = int(best["batch_size"])
        replay_data = copy.copy(optimizer_data)
        replay_data.max_batched_tokens = result.evaluated_max_batched_tokens
        print(
            f"Exporting operator efficiency workbook for best configuration: {best['parallel']}, batch_per_dp={batch}."
        )
        if self._submit_task(user_input, replay_data, disagg_mode, replay_batch=batch) is None:
            print("The best configuration could not be replayed. Operator efficiency workbook was not exported.")

    def _get_model_runnner(self, user_input: UserInputConfig) -> ModelRunner:
        model_runner = None
        args = getattr(self, "args", None)
        model_id = getattr(user_input, "model_id", None)
        try:
            from template_engine.runner_bridge import create_runner

            if args is None or self._uses_efficiency_workbook(user_input):
                model_runner = ModelRunner(user_input)
            else:
                model_runner = create_runner(
                    user_input,
                    enabled=getattr(args, 'template_graph_optimization', True),
                )
        except OpEfficiencyWorkbookError:
            raise
        except InvalidLocalTPError as exc:
            logger.warning("Skipping unsupported local TP candidate: %s", exc)
            return None
        except InvalidHeadParallelismError:
            # The layer already warned about the incompatible TP candidate.
            return None
        except UndeployableCandidateError as exc:
            # Structurally impossible candidate (image span / encoder budget):
            # skip and count it instead of aborting the whole search, so a
            # search that enumerates encoder budgets or vision TP sizes keeps
            # its feasible points (RFC §3.3.1 / P1-36).
            self._undeployable_candidates = getattr(self, "_undeployable_candidates", 0) + 1
            logger.warning(
                "Skipping undeployable candidate TP %d PP %d (%d skipped so far): %s",
                user_input.tp_size,
                getattr(user_input, "pp_size", 1),
                self._undeployable_candidates,
                exc,
            )
            return None
        except UnsupportedPPConfigurationError as exc:
            pp_size = getattr(user_input, "pp_size", 1)
            if pp_size > 1:
                logger.warning(
                    "Skipping PP=%d candidate for model %r: %s",
                    pp_size,
                    model_id,
                    exc,
                )
            else:
                logger.error("Failed to build model %r", model_id)
        except Exception as exc:
            pp_size = getattr(user_input, "pp_size", 1)
            if pp_size > 1:
                # PP>1 candidates must fail loud on non-PP errors (review P1-3).
                logger.error("Failed to build model %r: %s", model_id, exc)
                raise
            else:
                # PP=1 legacy path preserves the original tolerant behavior:
                # log the error with full traceback and return None so the caller skips this candidate.
                logger.exception("Failed to build model %r", model_id)

        return model_runner

    def _build_model_runner(self, user_input: UserInputConfig) -> ModelRunner | None:
        """Build a runner while preserving the existing workload-cache behavior.

        When the template graph covers this model, the runner is wrapped so
        covered forwards replay template ops through the same Runtime backend
        (per-call legacy fallback keeps the original behaviour as the floor).
        """
        runner = self._build_base_model_runner(user_input)
        if runner is None or self._uses_efficiency_workbook(user_input):
            return runner
        from template_engine.runner_bridge import wrap_registered_runner

        return wrap_registered_runner(runner, enabled=getattr(self.args, 'template_graph_optimization', True))

    def _build_base_model_runner(self, user_input: UserInputConfig) -> ModelRunner | None:
        """Original runner construction, extracted unchanged."""
        if self._uses_efficiency_workbook(user_input):
            return self._get_model_runnner(user_input)
        if self._workload_cache is None or not getattr(self.args, "template_graph_optimization", True):
            return self._get_model_runnner(user_input)
        if getattr(user_input, "enable_decode_kv_offload", False) or getattr(
            user_input, "enable_prefill_kv_offload", False
        ):
            # KV offload accounting is device-specific (the transfer cost uses
            # each device's host link) and must run on every evaluation, so
            # replayed cache metrics would silently drop the offload state.
            logger.warning(
                "KV offload is enabled: bypassing the workload cache so "
                "per-device offload accounting runs on every evaluation "
                "(cache-key replay would drop offload mode/transfer state); "
                "compile-shape search will re-run the model per candidate."
            )
            return self._get_model_runnner(user_input)

        model_key = self._workload_cache.make_model_key(user_input)
        capture_runner = None
        if self._workload_cache.get_template(model_key) is None:
            capture_runner = self._get_model_runnner(user_input)
            if capture_runner is None:
                return None
        return WorkloadReuseModelRunner(
            user_input=user_input,
            workload_cache=self._workload_cache,
            model_key=model_key,
            capture_runner=capture_runner,
        )

    def _create_strategy(self, model_runner: ModelRunner, disagg_mode: bool):
        return OptimizerFactory.create_strategy(model_runner, disagg_mode)

    def _build_static_runner(
        self,
        user_input: UserInputConfig,
        disagg_mode: bool,
    ) -> tuple[ModelRunner | None, object | None]:
        """Build one static-shape runner without calibration forwards."""
        static_input = copy.copy(user_input)
        static_input.dynamic_shapes = False
        self._apply_compilation_config(static_input)
        logger.info("compile_shape_mode selected=static reason=throughput_optimizer_static")
        model_runner = self._build_model_runner(static_input)
        if model_runner is None:
            return None, None
        return model_runner, self._create_strategy(model_runner, disagg_mode)

    def _get_user_config(
        self, num_devices: Optional[int] = None, is_prefill: bool = False
    ) -> Iterator[UserInputConfig]:
        target_devices = num_devices if num_devices is not None else self.args.num_devices

        base_args = copy.copy(self.args)
        base_args.num_devices = target_devices
        base_user_input = UserInputConfig.from_args(base_args)
        base_chrome_trace = getattr(base_args, "chrome_trace", None)

        pp_sizes_raw = getattr(self.args, "pp_sizes", None)
        # Use "is not None" so that an explicit --pp-sizes with no values
        # (nargs="*" 鈫?[]) enters the PP search path instead of silently
        # falling back to legacy PP=1.  build_pp_search_candidates treats []
        # as "search all powers of 2 up to num_devices".
        pp_search_enabled = pp_sizes_raw is not None
        partition_enabled = getattr(self.args, "pp_layer_partitions", None) is not None

        # When PP search is not enabled, or when all requested PP sizes are 1
        # (no actual pipeline parallelism), use the legacy path with full DCP
        # support to preserve upstream DCP functionality.
        pp_all_one = pp_sizes_raw is not None and len(pp_sizes_raw) > 0 and all(pp == 1 for pp in pp_sizes_raw)
        pcp_search_enabled = getattr(self.args, "pcp_sizes", None) is not None
        if (not pp_search_enabled or pp_all_one) and not partition_enabled and not pcp_search_enabled:
            yield from self._get_user_config_legacy(target_devices, base_user_input, base_chrome_trace, is_prefill)
            return

        num_hidden_layers = self._resolve_num_hidden_layers(base_user_input)

        # EP token-domain enforcement (issue #456) applies only to the model
        # path that actually fails on domain-broken EP shapes: sequence
        # parallel / dispatch_ffn_combine. moe_tp > 1 with EP stays a formal
        # contract elsewhere (cli/registry/validators.py), so the filter must
        # not shrink those search spaces.
        enforce_ep_domain = bool(
            getattr(base_user_input, "enable_sequence_parallel", False)
            or getattr(base_user_input, "enable_dispatch_ffn_combine", False)
        )

        def _build_user_input(candidate: ParallelSearchCandidate) -> UserInputConfig:
            tmp_user_input = copy.copy(base_user_input)
            tmp_user_input.tp_size = candidate.tp_size
            tmp_user_input.pp_size = candidate.pp_size
            tmp_user_input.dp_size = candidate.dp_size
            # if the moe_config is None, ep will be set False in update_parallel_config
            # so set it True here, moe models can enable ep parallel correctly
            tmp_user_input.ep_size = candidate.ep_size
            tmp_user_input.moe_dp_size = candidate.moe_dp_size
            tmp_user_input.moe_tp_size = candidate.moe_tp_size
            # Translate the speculative-method search slot: DFlash/DSpark reuse
            # the MTP search slot (candidate.num_mtp_tokens = N), but must NOT
            # set num_mtp_tokens=N on UserInputConfig 鈥?that would make
            # ConfigResolver build MtpConfig alongside DflashConfig (mutually
            # exclusive). MTP keeps N for MtpWrapper construction.
            method = getattr(base_user_input, "speculative_method", None)
            if method in ("dflash", "dspark", "mtp"):
                from cli.utils import clamp_acceptance_length

                # Mirror the legacy translation explicitly (review: keep both
                # paths aligned instead of relying on copy.copy inheritance).
                tmp_user_input.speculative_method = method
                block = int(candidate.num_mtp_tokens) + 1 if int(candidate.num_mtp_tokens) >= 1 else 0
                if block >= 2:
                    tmp_user_input.acceptance_length = clamp_acceptance_length(
                        float(getattr(self.args, "acceptance_length", 5.0)), block, method
                    )
                else:
                    tmp_user_input.acceptance_length = float(getattr(self.args, "acceptance_length", 5.0))
                if method in ("dflash", "dspark"):
                    tmp_user_input.num_speculative_tokens = candidate.num_mtp_tokens
                    tmp_user_input.num_mtp_tokens = 0
                else:  # mtp
                    tmp_user_input.num_mtp_tokens = candidate.num_mtp_tokens
            else:
                tmp_user_input.num_mtp_tokens = candidate.num_mtp_tokens
            if is_prefill:
                # Prefill candidates stay on the standard path: the prefill
                # search slot forces N=0, so an inherited adaptive flag would
                # construct an AcceptanceProfile with draft_block_size()-1 == -1.
                tmp_user_input.dspark_adaptive_verification = False
            tmp_user_input.pp_layer_partition = candidate.layer_partition
            tmp_user_input.parallel_search_candidate = candidate
            tmp_user_input.dcp_size = candidate.dcp_size
            tmp_user_input.pcp_size = candidate.pcp_size
            tmp_user_input.dynamic_shapes = False
            if base_chrome_trace:
                name, ext = os.path.splitext(base_chrome_trace)
                trace_suffix = f"tp{tmp_user_input.tp_size}pp{tmp_user_input.pp_size}dp{tmp_user_input.dp_size}"
                if pcp_search_enabled:
                    trace_suffix += f"pcp{candidate.pcp_size}"
                if candidate.layer_partition is not None:
                    trace_suffix += f"part{'-'.join(str(p) for p in candidate.layer_partition)}"
                trace_suffix += f"mtp{candidate.num_mtp_tokens}"
                tmp_user_input.chrome_trace = f"{name}_{trace_suffix}{ext}"
            return tmp_user_input

        mtp_token_sizes = getattr(self.args, "num_mtp_token_sizes", None)
        num_mtp_tokens_arg = self.args.num_mtp_tokens
        # Prefill keeps the legacy constraint (mtp_list=[0] on the non-PP path):
        # legacy and new-entry MTP must stay off for Prefill so TTFT remains a
        # pure prefill measurement. DFlash/DSpark draft layers DO run during
        # Prefill (aux collection is RFC-defined behavior), so their search
        # slot keeps N.
        if is_prefill and getattr(base_user_input, "speculative_method", None) not in ("dflash", "dspark"):
            mtp_token_sizes = [0]
            num_mtp_tokens_arg = 0
        dcp_sizes_arg = getattr(self.args, "dcp_sizes", None)
        pcp_sizes_arg = getattr(self.args, "pcp_sizes", None)
        # Prefill latency is unchanged by DCP (see is_dcp_decode_batch):
        # collapse the dcp dimension per tp to its largest divisible
        # value. The capacity factor MULTIPLIES per-card KV tokens
        # (MLA: factor == dcp), so the largest searched dcp is the
        # LOOSEST (most optimistic) capacity -- it matches a P
        # instance that actually enables its largest searched DCP
        # (e.g. the GLM-5.2-w4a8 production P YAML enables DCP=8);
        # dcp=1 is the conservative bound and stays visible on the
        # decode side. Per-tp collapse also keeps every tp alive
        # instead of dropping tps that cannot divide a global
        # max(dcp) (PR !984 review round 2 + round 3).
        collapse_dcp = bool(is_prefill and dcp_sizes_arg and len(dcp_sizes_arg) > 1)
        candidates = build_pp_search_candidates(
            num_devices=target_devices,
            tp_sizes=self.args.tp_sizes,
            pp_sizes=getattr(self.args, "pp_sizes", None),
            num_hidden_layers=num_hidden_layers,
            ep_sizes=self.args.ep_sizes,
            moe_dp_sizes=self.args.moe_dp_sizes,
            num_mtp_token_sizes=mtp_token_sizes,
            num_mtp_tokens=num_mtp_tokens_arg,
            pp_layer_partitions=getattr(self.args, "pp_layer_partitions", None),
            # Prefill candidates carry the searched DCP for KV-capacity
            # accounting (production P instances enable DCP); the attention
            # predicate keeps DCP benefit on decode steps (see
            # is_dcp_decode_batch), so prefill latency is unchanged by DCP.
            dcp_sizes=dcp_sizes_arg,
            pcp_sizes=pcp_sizes_arg,
            enforce_ep_domain=enforce_ep_domain,
            collapse_dcp_to_largest=collapse_dcp,
            local_tp_sizes=(
                base_user_input.shared_expert_tp_size,
                base_user_input.qkv_iproj_tp_size,
                base_user_input.gproj_tp_size,
            ),
        )

        total_combinations = len(candidates)
        max_search_combinations = getattr(
            self.args,
            "max_search_combinations",
            DEFAULT_MAX_SEARCH_COMBINATIONS,
        )
        if (
            max_search_combinations
            and total_combinations > max_search_combinations
            and not getattr(self.args, "search_combination_warning_emitted", False)
        ):
            logger.warning(
                "Large number of parallel search combinations (%d), "
                "optimization may take a long time. Consider narrowing --tp-sizes, --pp-sizes, "
                "--ep-sizes, --moe-dp-sizes, or --num-mtp-tokens; or increase --max-search-combinations.",
                total_combinations,
            )

        for candidate in candidates:
            yield _build_user_input(candidate)

    def _get_user_config_legacy(
        self, target_devices: int, base_user_input: UserInputConfig, base_chrome_trace, is_prefill: bool
    ) -> Iterator[UserInputConfig]:
        """Legacy candidate generation without PP search (preserves DCP support)."""

        def _build_user_input(tp: int, ep: int, moe_dp: int, num_mtp_tokens: int, dcp: int) -> UserInputConfig:
            tmp_user_input = copy.copy(base_user_input)
            tmp_user_input.tp_size = tp
            tmp_user_input.dp_size = target_devices // tp
            # if the moe_config is None, ep will be set False in update_parallel_config
            # so set it True here, moe models can enable ep parallel correctly
            tmp_user_input.ep_size = ep
            tmp_user_input.moe_dp_size = moe_dp
            tmp_user_input.moe_tp_size = target_devices // (ep * moe_dp)
            # G2: never enable legacy MTP when a speculative method is on.
            # The num_mtp_tokens parameter is the N candidate (reuses MTP search slot).
            method = getattr(self.args, "speculative_method", None)
            if method in ("dflash", "dspark", "mtp"):
                from cli.utils import clamp_acceptance_length

                tmp_user_input.speculative_method = method
                tmp_user_input.num_speculative_tokens = num_mtp_tokens
                raw_accept = float(getattr(self.args, "acceptance_length", 5.0))
                # Per-candidate clamp: multi-n path keeps args.acceptance_length unclamped;
                # each N must clamp to that candidate's n (= block-1) for fold + labels.
                block = int(num_mtp_tokens) + 1 if int(num_mtp_tokens) >= 1 else 0
                if block >= 2:
                    tmp_user_input.acceptance_length = clamp_acceptance_length(raw_accept, block, method)
                else:
                    tmp_user_input.acceptance_length = raw_accept
                if method == "mtp":
                    # MTP new entry: set num_mtp_tokens for MtpWrapper construction.
                    tmp_user_input.num_mtp_tokens = num_mtp_tokens
                else:
                    tmp_user_input.num_mtp_tokens = 0
            else:
                tmp_user_input.num_mtp_tokens = num_mtp_tokens
                tmp_user_input.speculative_method = None
            if is_prefill:
                # PD-disaggregated Prefill stays on the standard path (no adaptive
                # verification). The Prefill search slot above is forced to N=0 for
                # every method, so a copied adaptive flag would later construct an
                # AcceptanceProfile with draft_block_size() - 1 == -1 and crash the
                # worker. Decode candidates keep the flag and the searched N.
                tmp_user_input.dspark_adaptive_verification = False
            # Give the legacy PP=1 path the same typed candidate context as the
            # PP search path. OptimizerSummary must not infer these columns from
            # display text or from attributes that OptimizerData never owns.
            tmp_user_input.parallel_search_candidate = ParallelSearchCandidate(
                tp_size=tmp_user_input.tp_size,
                pp_size=1,
                ep_size=tmp_user_input.ep_size,
                moe_dp_size=tmp_user_input.moe_dp_size,
                moe_tp_size=tmp_user_input.moe_tp_size,
                dp_size=tmp_user_input.dp_size,
                num_mtp_tokens=tmp_user_input.num_mtp_tokens,
                layer_partition=None,
                dcp_size=dcp,
            )
            tmp_user_input.dynamic_shapes = False
            tmp_user_input.dcp_size = dcp
            if base_chrome_trace:
                name, ext = os.path.splitext(base_chrome_trace)
                draft_suffix = ""
                block = tmp_user_input.draft_block_size()
                if method == "dspark" and block >= 2:
                    draft_suffix = f"dspark{block}"
                elif method == "dflash" and block >= 2:
                    draft_suffix = f"dflash{block}"
                tmp_user_input.chrome_trace = (
                    f"{name}_tp{tmp_user_input.tp_size}dp{tmp_user_input.dp_size}"
                    f"mtp{tmp_user_input.num_mtp_tokens}{draft_suffix}{ext}"
                )
            return tmp_user_input

        tp_list, ep_list, moe_dp_list, mtp_list = resolve_parallel_search_candidates(
            self.args.tp_sizes,
            self.args.ep_sizes,
            self.args.moe_dp_sizes,
            getattr(self.args, "num_mtp_token_sizes", None),
            self.args.num_mtp_tokens,
            target_devices,
            local_tp_sizes=(
                base_user_input.shared_expert_tp_size,
                base_user_input.qkv_iproj_tp_size,
                base_user_input.gproj_tp_size,
            ),
        )
        if is_prefill:
            mtp_list = [0]
        # DCP reuses TP devices (a contiguous sub-slice of the TP group), so it is
        # constrained by ``tp % dcp == 0`` rather than by the device budget. Both
        # phases search the dcp dimension: Prefill uses it for KV-capacity
        # accounting (production P instances enable DCP), while DCP attention
        # benefit stays decode-only (see is_dcp_decode_batch).
        dcp_list = resolve_search_sizes(getattr(self.args, "dcp_sizes", None), target_devices, 1)
        local_tp_sizes = (
            base_user_input.shared_expert_tp_size,
            base_user_input.qkv_iproj_tp_size,
            base_user_input.gproj_tp_size,
        )
        if any(size > 1 for size in local_tp_sizes):
            dcp_list = [dcp for dcp in dcp_list if dcp == 1]
            if not dcp_list:
                raise ValueError("Local TP requires DCP size 1")
        # Prefill latency is unchanged by DCP (see is_dcp_decode_batch), so
        # expanding the dcp dimension would only multiply candidates with
        # identical throughput. Collapse per tp to the largest dcp that tp
        # can carry (dcp=1 fallback keeps every tp alive) at zero
        # candidate blow-up, without silently dropping tps that cannot
        # divide the global max (PR !984 review round 2). The largest
        # dcp is the LOOSEST (most optimistic) per-card KV capacity --
        # it mirrors a P instance running its largest searched DCP.
        collapse_dcp = bool(is_prefill and len(dcp_list) > 1)
        total_combinations = count_search_combinations(tp_list, ep_list, moe_dp_list, mtp_list) * (
            1 if collapse_dcp else len(dcp_list)
        )
        max_search_combinations = getattr(
            self.args,
            "max_search_combinations",
            DEFAULT_MAX_SEARCH_COMBINATIONS,
        )
        if (
            max_search_combinations
            and total_combinations > max_search_combinations
            and not getattr(self.args, "search_combination_warning_emitted", False)
        ):
            spec_label = "Spec" if getattr(self.args, "speculative_method", None) else "MTP"
            logger.warning(
                "Large number of parallel search combinations "
                "(%d = TP:%d x EP:%d x MOE-DP:%d x %s:%d x DCP:%d), "
                "optimization may take a long time. Consider narrowing --tp-sizes, --ep-sizes, "
                "--moe-dp-sizes, --num-mtp-tokens/--num-speculative-tokens, or --dcp-sizes; "
                "or increase --max-search-combinations.",
                total_combinations,
                len(tp_list),
                len(ep_list),
                len(moe_dp_list),
                spec_label,
                len(mtp_list),
                len(dcp_list),
            )
        # EP token-domain enforcement (issue #456) applies only to the model
        # path that actually fails on domain-broken EP shapes: sequence
        # parallel / dispatch_ffn_combine. moe_tp > 1 with EP stays a formal
        # contract elsewhere (cli/registry/validators.py).
        enforce_ep_domain = bool(
            getattr(base_user_input, "enable_sequence_parallel", False)
            or getattr(base_user_input, "enable_dispatch_ffn_combine", False)
        )
        for tp in tp_list:
            if target_devices % tp != 0:
                continue
            dp = target_devices // tp
            # PP=1: tp * dp always equals target_devices; hoisted per review
            # note on PR #894.
            token_domain = target_devices
            if collapse_dcp:
                valid_dcps = [d for d in dcp_list if tp % d == 0]
                dcp_iter = [max(valid_dcps)] if valid_dcps else [1]
            else:
                dcp_iter = dcp_list
            for ep in ep_list:
                if target_devices % ep != 0:
                    continue
                for moe_dp in moe_dp_list:
                    if target_devices % (ep * moe_dp) != 0:
                        continue
                    # EP token-domain conservation (issue #456): same constraint
                    # as the PP-aware builder. With PP=1, tp * dp always equals
                    # target_devices, so EP * MOE-DP must too (vLLM-style
                    # EP = TP * DP); domain-broken combos like TP=2 x EP=4 on 8
                    # devices are skipped instead of crashing torch.compile.
                    # Gated on SP / dispatch_ffn_combine: moe_tp > 1 with EP
                    # stays a formal contract on other model paths.
                    if enforce_ep_domain and not is_valid_ep_domain(ep, moe_dp, tp, dp, token_domain):
                        continue
                    for num_mtp_tokens in mtp_list:
                        for dcp in dcp_iter:
                            if tp % dcp != 0:
                                continue
                            yield _build_user_input(tp=tp, ep=ep, moe_dp=moe_dp, num_mtp_tokens=num_mtp_tokens, dcp=dcp)

    @staticmethod
    def _resolve_num_hidden_layers(base_user_input: UserInputConfig) -> int:
        """Resolve num_hidden_layers for PP validation without loading weights.

        Use override if set; otherwise read the HF config (config-only, no
        weights). Raise on failure 鈥?a silent large fallback would let invalid
        partitions through and break build_pipeline_plan later.
        """
        override = getattr(base_user_input, "num_hidden_layers_override", 0) or 0
        if override > 0:
            return override
        from tensor_cast.core.config_resolver import ConfigResolver

        resolver = ConfigResolver(user_input=base_user_input)
        resolver.update_hf_config(
            enable_repetition=not base_user_input.disable_repetition,
            num_hidden_layers_override=0,
        )
        text_config = resolver.model_config.hf_config.get_text_config()
        return int(text_config.num_hidden_layers)

    def _get_df_list(
        self,
        overwrite_optimizer_data: OptimizerData,
        user_configs: Optional[list] = None,
        disagg_mode: Optional[bool] = None,
        is_prefill: bool = False,
        process_context: Optional[BaseContext] = None,
    ) -> list[OptimizerSummary]:
        """Execute optimization tasks in parallel and return list of OptimizerSummary.

        Keep the historical method name for existing CI test_map entries while
        returning OptimizerSummary objects after memory-info propagation.

        Args:
            overwrite_optimizer_data: Optimizer data for tasks.
            user_configs: Optional list of user configs. If None, use self._get_user_config().
            disagg_mode: Optional override for strategy selection.
            is_prefill: Selects the phase whose candidates are generated; both
                phases search the dcp dimension (Prefill uses DCP for KV-capacity
                accounting only). Ignored when ``user_configs`` is provided.
            process_context: Multiprocessing context for ProcessPoolExecutor.
                When ``None``, ProcessPoolExecutor uses ``mp.get_context("spawn")``.
                Spawn avoids deadlocks when the parent already has threads
                (xdist, leftover resource_sharer, PD-ratio ThreadPool).
                Pass ``mp.get_context("fork")`` explicitly to keep fork.

        Returns:
            List of OptimizerSummary (non-None results only).
        """
        configs = list(user_configs) if user_configs is not None else list(self._get_user_config(is_prefill=is_prefill))

        best_export = getattr(self.args, "export_best_op_efficiency", False)
        if (
            len(configs) != 1
            and not best_export
            and (
                getattr(self.args, "export_op_efficiency", None) is not None
                or (
                    getattr(self.args, "op_efficiency_profile", None) is not None
                    and getattr(self.args, "op_efficiency_match", "invocation") == "invocation"
                )
            )
        ):
            raise OpEfficiencyWorkbookError(f"Expected one fixed parallel configuration, got {len(configs)}.")
        executor_kwargs = {
            "max_workers": self.args.jobs,
            "initializer": self._worker_initializer,
        }
        try:
            use_process_pool = issubclass(self._executor_class, ProcessPoolExecutor)
        except TypeError:
            # Injected executor_class may be a Mock or factory instance, not a type.
            use_process_pool = False
        if use_process_pool:
            executor_kwargs["mp_context"] = process_context or mp.get_context("spawn")

        search_configs = configs
        if best_export:
            search_configs = [copy.copy(user_input) for user_input in configs]
            for user_input in search_configs:
                user_input.export_op_efficiency = None

        with self._executor_class(**executor_kwargs) as executor:
            results = executor.map(
                partial(
                    self._submit_task,
                    overwrite_optimizer_data=overwrite_optimizer_data,
                    disagg_mode=disagg_mode,
                ),
                search_configs,
            )

            try:
                if best_export:
                    replays = [
                        (result, user_input, overwrite_optimizer_data, disagg_mode)
                        for user_input, result in zip(configs, results, strict=True)
                        if result is not None
                    ]
                    self._efficiency_replays.extend(replays)
                    collected = [result for result, *_ in replays]
                else:
                    collected = [r for r in results if r is not None]
            except BrokenProcessPool:
                logger.error(
                    "A worker process crashed unexpectedly during execution. "
                    "Common causes: memory issues, unpicklable objects, or unhandled exceptions in worker."
                )
                logger.error(
                    "Executor: %s, Workers: %s",
                    self._executor_class.__name__,
                    self.args.jobs,
                )
                logger.error("Worker initializer: %s", self._worker_initializer)
                raise

            # Individual candidates may legitimately be skipped (undeployable
            # layouts, per-candidate compile failures); surface the count so a
            # silently thinned search is visible in the log.
            skipped = len(configs) - len(collected)
            if skipped:
                logger.error(
                    "%d of %d optimization candidates were skipped "
                    "(failed or undeployable); see per-candidate warnings above.",
                    skipped,
                    len(configs),
                )
            return collected

    def _init_worker(self) -> None:
        """Initialize logging configuration for worker processes.

        This method is called when each worker process starts in a ProcessPoolExecutor.
        It reconfigures the logging system with the same settings as the main process
        to ensure consistent logging behavior across all processes.

        The logging configuration includes:
        - Log level: Taken from command-line argument (converted to uppercase)
        - Format: Fixed format string showing level, logger name, and message

        Note:
            This is necessary because multiprocessing creates separate processes
            that do not inherit the parent process's logging configuration.
            Each worker must explicitly reconfigure logging.
        """
        log_level_name = self.args.log_level.upper()
        log_level = logging._nameToLevel[log_level_name]

        logging.basicConfig(level=log_level, format="[%(levelname)s] [%(name)s] %(message)s")

    def _apply_compilation_config(self, user_input: UserInputConfig) -> None:
        """Apply compile-time graph rewrite flags in the current process.

        All ``--compilation-config`` options are mapped to fields on
        :class:`UserInputConfig` (set via ``UserInputConfig.from_args``) and
        then copied to the global config here. This avoids state leakage
        between tasks executed in the same process (e.g. in
        ``throughput_optimizer``) because every option is explicitly assigned
        on each call, including resetting to ``False`` when the user did not
        select it.

        Args:
            user_input: User input configuration.
        """
        config.compilation.multistream.enable = bool(user_input.enable_multistream)
        config.compilation.passes.enable_sequence_parallel = bool(user_input.enable_sequence_parallel)
        config.compilation.fusion_patterns.enable_matmul_allreduce = bool(user_input.enable_matmul_allreduce)
        config.compilation.fusion_patterns.enable_dispatch_ffn_combine = bool(user_input.enable_dispatch_ffn_combine)
        config.compilation.fusion_patterns.enable_mlapo = bool(user_input.enable_mlapo)
        config.compilation.multistream_overlap_shared_expert.enable = bool(user_input.multistream_overlap_shared_expert)
        user_input.apply_moe_comm_config()

    def _submit_task(
        self,
        user_input: UserInputConfig,
        overwrite_optimizer_data: OptimizerData,
        disagg_mode: Optional[bool] = None,
        *,
        replay_batch: int | None = None,
    ) -> Optional[OptimizerSummary]:
        """Submit a single optimization task.

        Args:
            user_input: User input configuration.
            overwrite_optimizer_data: Optimizer data for this task.
            disagg_mode: Optional override for strategy selection.
            replay_batch: Evaluate only this batch when exporting the best candidate.

        Returns:
            OptimizerSummary with optimization results or None.
        """
        # 1. get model config
        if self.args.compile:
            torch._dynamo.config.recompile_limit = LIMIT_COUNT
            torch._dynamo.config.accumulated_recompile_limit = LIMIT_COUNT
        torch.compiler.reset()
        self._apply_compilation_config(user_input)

        logger.info("Start processing TP size: %d", user_input.tp_size)

        try:
            task_optimizer_data = copy.deepcopy(overwrite_optimizer_data)
            task_optimizer_data.num_mtp_tokens = user_input.num_mtp_tokens
            task_optimizer_data.parallel_search_candidate = getattr(user_input, "parallel_search_candidate", None)
            draft_block = user_input.draft_block_size()
            # Always persist the (already per-candidate clamped) acceptance for labels/fold.
            clamped_accept = float(user_input.acceptance_length)
            if user_input.speculative_method == "dspark":
                task_optimizer_data.dspark_block_size = draft_block
                task_optimizer_data.dspark_acceptance_length = clamped_accept
                task_optimizer_data.dspark_markov_rank = user_input.dspark_markov_rank
                task_optimizer_data.dflash_block_size = None
                task_optimizer_data.dflash_acceptance_length = None
            elif user_input.speculative_method == "dflash":
                task_optimizer_data.dflash_block_size = draft_block
                task_optimizer_data.dflash_acceptance_length = clamped_accept
                task_optimizer_data.dspark_block_size = None
                task_optimizer_data.dspark_acceptance_length = None
                task_optimizer_data.dspark_markov_rank = None
            elif user_input.speculative_method == "mtp":
                # New MTP entry: speculative_method & acceptance_length from user_input.
                task_optimizer_data.speculative_method = "mtp"
                task_optimizer_data.acceptance_length = clamped_accept
                task_optimizer_data.dflash_block_size = None
                task_optimizer_data.dflash_acceptance_length = None
                task_optimizer_data.dspark_block_size = None
                task_optimizer_data.dspark_acceptance_length = None
                task_optimizer_data.dspark_markov_rank = None
            else:
                # G1: keep fold/shape on the non-draft path when speculative_method is unset.
                task_optimizer_data.dflash_block_size = None
                task_optimizer_data.dflash_acceptance_length = None
                task_optimizer_data.dspark_block_size = None
                task_optimizer_data.dspark_acceptance_length = None
                task_optimizer_data.dspark_markov_rank = None
                task_optimizer_data.speculative_method = None
                task_optimizer_data.acceptance_length = None

            resolved_disagg_mode = self.args.disagg if disagg_mode is None else disagg_mode
            if resolved_disagg_mode:
                user_input = copy.copy(user_input)
                user_input.decode_only = DisaggThroughputOptimizer.is_decode_phase(task_optimizer_data)
                if user_input.decode_only and user_input.speculative_method == "dspark":
                    # The target RequestInfo and draft attention add their own query windows.
                    # Both use the same history, including the generated-output midpoint.
                    user_input.context_length = (
                        task_optimizer_data.get_decode_context_length() + task_optimizer_data.output_length // 2
                    )
            # 2. Build one static-shape runner. Each shape is evaluated once and
            # then served from the latency table, so dynamic calibration only adds
            # expensive forwards for current large-model searches.
            # Build/compile-stage failures are candidate-scoped (the graph of this
            # particular TP/EP/MTP layout, e.g. a BackendCompilerFailed shape
            # error): skip the candidate instead of aborting the whole search,
            # mirroring UndeployableCandidateError below. Execution-stage errors
            # (strategy.run) stay outside this guard and keep propagating.
            try:
                model_runner, strategy = self._build_static_runner(user_input, resolved_disagg_mode)
            except Exception as exc:
                self._failed_candidates = getattr(self, "_failed_candidates", 0) + 1
                logger.error(
                    "Skipping failed candidate TP %d PP %d (%d failed so far): %s: %s",
                    user_input.tp_size,
                    getattr(user_input, "pp_size", 1),
                    self._failed_candidates,
                    type(exc).__name__,
                    exc,
                )
                return None
            if model_runner is None or strategy is None:
                return None
            # 3. get strategy result
            if (
                getattr(user_input, "op_efficiency_profile", None) is not None
                or getattr(user_input, "export_op_efficiency", None) is not None
            ):
                result = self._run_with_efficiency_workbook(
                    model_runner,
                    strategy,
                    task_optimizer_data,
                    user_input,
                    replay_batch=replay_batch,
                )
            else:
                result = strategy.run(task_optimizer_data, self.args.batch_range)

            if not isinstance(result, OptimizerSummary) or len(result.get_summary_df()) == 0:
                logger.warning(
                    "No result found with TP %d and num_mtp_tokens %d for ttft %s ms, tpot %s ms",
                    model_runner.model.model_config.parallel_config.tensor_parallel_size,
                    user_input.num_mtp_tokens,
                    task_optimizer_data.ttft_limits,
                    task_optimizer_data.tpot_limits,
                )
                return None

            logger.info(
                "Finish processing TP size: %d",
                model_runner.model.model_config.parallel_config.tensor_parallel_size,
            )

            return result
        except UndeployableCandidateError as exc:
            # Structurally impossible candidate: skip and count it rather than
            # aborting the search (RFC §3.3.1 / P1-36).
            self._undeployable_candidates = getattr(self, "_undeployable_candidates", 0) + 1
            logger.warning(
                "Skipping undeployable candidate TP %d PP %d (%d skipped so far): %s",
                user_input.tp_size,
                getattr(user_input, "pp_size", 1),
                self._undeployable_candidates,
                exc,
            )
            return None
        except UnsupportedPPConfigurationError as exc:
            logger.warning(
                "Skipping candidate TP %d PP %d: %s",
                user_input.tp_size,
                getattr(user_input, "pp_size", 1),
                exc,
            )
            return None
        except Exception as exc:
            if _is_compile_failure(exc):
                # Compile/graph failures can also surface lazily at execution time
                # (per-batch-shape compilation inside strategy.run). They are
                # candidate-scoped like build-stage ones: skip, don't abort.
                self._failed_candidates = getattr(self, "_failed_candidates", 0) + 1
                logger.error(
                    "Skipping failed candidate TP %d PP %d (%d failed so far): %s: %s",
                    user_input.tp_size,
                    getattr(user_input, "pp_size", 1),
                    self._failed_candidates,
                    type(exc).__name__,
                    exc,
                )
                return None
            # Environment/configuration errors (profile missing, stage
            # inconsistency, ...) fail every candidate: keep propagating. Do NOT
            # re-raise the raw exception: ProcessPool cannot pickle many
            # torch.compile exceptions (module objects inside BackendCompilerFailed).
            raise RuntimeError(
                f"Optimizer worker failed (TP={user_input.tp_size}): {type(exc).__name__}: {exc}"
            ) from None
        finally:
            # Each task starts with a fresh compiler cache. Clear its compiled
            # forward variants on exit as well, so later tasks in this process
            # do not inherit stale guards that exhaust the recompile limit.
            torch.compiler.reset()

    def _run_with_efficiency_workbook(self, model_runner, strategy, optimizer_data, user_input, *, replay_batch):
        from tensor_cast.performance_model.op_efficiency_workbook import OpEfficiencyReport

        analytic = next(model for model in model_runner.perf_models if model.name == "analytic")
        profile = analytic.op_efficiency_profile if replay_batch is None else None
        summaries = (
            {None: OpEfficiencySummary(profile)} if profile is not None and profile.match == "invocation" else {}
        )
        path = user_input.export_op_efficiency
        report = OpEfficiencyReport(analytic.device_profile.name) if path is not None else None

        def observe(runtime):
            if profile is not None:
                batch = optimizer_data.batch_size if profile.match == "operator" else None
                if batch not in summaries:
                    summaries[batch] = OpEfficiencySummary(profile)
                summaries[batch].observe(runtime)
            if report is not None:
                report.observe(runtime)

        model_runner.default_runtime_observer = observe
        try:
            if replay_batch is not None:
                optimizer_data.batch_size = replay_batch
                result = strategy.get_inference_info(optimizer_data)
                if result.check_early_stop_flag():
                    return None
            else:
                result = strategy.run(optimizer_data, self.args.batch_range)
        finally:
            model_runner.default_runtime_observer = None
        for batch, summary in summaries.items():
            candidate = ""
            if batch is not None:
                parallel = model_runner.model.model_config.parallel_config
                candidate = (
                    f" batch_per_dp={batch}, TP={parallel.tensor_parallel_size}, DP={parallel.data_parallel_size}, "
                    f"PP={parallel.pipeline_parallel_size}, EP={parallel.expert_parallel_size}, "
                    f"MoE-DP={parallel.moe_data_parallel_size}, DCP={parallel.decode_context_parallel_size}, "
                    f"vision-TP={parallel.vision_tensor_parallel_size}, MTP={user_input.num_mtp_tokens}."
                )
            summary.print_info(user_input.op_efficiency_profile, candidate=candidate)
        if report is not None and (replay_batch is None or not result.get_summary_df().empty):
            try:
                report.export_xlsx(path, profile=analytic.op_efficiency_profile)
            except ValueError as exc:
                logger.error("Operator efficiency workbook export failed: %s", exc)
            else:
                logger.info("Exported operator efficiency workbook to %s", path)
        return result

    def _run_pd_phase(
        self,
        devices_per_instance: int,
        is_prefill: bool,
        process_context: Optional[BaseContext] = None,
    ) -> pd.DataFrame:
        """Run optimization phase for either Prefill or Decode.

        Args:
            devices_per_instance: Number of devices per instance.
            is_prefill: True for Prefill phase, False for Decode phase.

        Returns:
            DataFrame with optimization results.
        """
        # Create optimizer data for this phase
        overwrite_optimizer_data = copy.deepcopy(self.optimizer_data)
        if is_prefill:
            # ``None`` means there is no TTFT SLO, not that this is a Decode
            # search.  The disaggregated optimizer identifies Prefill from a
            # non-None TTFT limit, so retain the Prefill path with an unbounded
            # limit when PD-ratio mode omits ``--ttft-limits``.
            overwrite_optimizer_data.ttft_limits = self.args.ttft_limits or float("inf")
            overwrite_optimizer_data.tpot_limits = None
            overwrite_optimizer_data.num_mtp_tokens = 0
        else:
            overwrite_optimizer_data.ttft_limits = None
            overwrite_optimizer_data.tpot_limits = self.args.tpot_limits
        overwrite_optimizer_data.num_devices = devices_per_instance

        # Get user configs for the specified device count. Both phases search the
        # dcp dimension (Prefill for KV-capacity accounting; DCP attention benefit
        # stays decode-only).
        user_configs = list(self._get_user_config(num_devices=devices_per_instance, is_prefill=is_prefill))

        if not user_configs:
            phase_name = "Prefill" if is_prefill else "Decode"
            logger.warning(
                "No valid configurations found for %s with %d devices.",
                phase_name,
                devices_per_instance,
            )
            return pd.DataFrame()

        # Run optimization in parallel using _get_df_list
        summary_list = self._get_df_list(
            overwrite_optimizer_data=overwrite_optimizer_data,
            user_configs=user_configs,
            disagg_mode=True,
            process_context=process_context,
        )

        # Concatenate all DataFrames from OptimizerSummary results
        if not summary_list:
            return pd.DataFrame()

        result_df = pd.concat([s.get_summary_df() for s in summary_list], axis=0, ignore_index=True)
        mem = select_tightest_memory_info(summary.get_memory_info() for summary in summary_list)
        if mem:
            result_df.attrs["memory_info"] = mem

        return result_df
