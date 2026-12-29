# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2025-2026 Huawei Technologies Co.,Ltd.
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

from __future__ import annotations

import json
import logging
import sys
import time

from cli.logo import print_logo
from cli.registry.argparse_adapter import build_argparser, parse_module_args
from cli.registry.modules.throughput_optimizer import CLI_SPEC
from serving_cast.service.optimizer_curve_plots import (
    render_cross_hardware_summary,
    run_multi_device_loop,
)
from serving_cast.service.utils import (
    count_search_combinations,
    load_length_distribution,
    resolve_parallel_search_candidates,
    resolve_search_sizes,
)
from tensor_cast import device_profiles  # noqa: F401  (registers device profiles)
from tensor_cast.core.compilation_config import apply_compilation_config

from ..utils import (
    write_html,
    auto_html_path,
    check_device_targets,
    configure_logging,
    draft_method,
    resolve_draft_block_and_acceptance,
    resolve_num_speculative_tokens_to_block,
)


def arg_parse():
    """Build the parser from the parameter registry and run post-parse normalization.

    Parser construction is declarative (cli/registry/modules/throughput_optimizer.py
    via build_argparser); everything below is search-candidate normalization and
    cross-field validation kept from the legacy entry point.
    """
    parser = build_argparser(CLI_SPEC)
    args = parse_module_args(CLI_SPEC, parser)

    if all(x is None for x in (args.tp_sizes, args.ep_sizes, args.moe_dp_sizes)):
        # Backward-compatible default: search TP only with default range.
        args.tp_sizes = []

    def _normalize_mtp_token_values(values: list[int] | None) -> tuple[int, list[int]]:
        if values is None:
            return 0, []

        normalized = []
        for val in values:
            if val not in normalized:
                normalized.append(val)

        if not normalized:
            parser.error("--num-mtp-tokens expects at least one candidate when provided.")

        return normalized[0], normalized

    performance_models = args.performance_model or ["analytic"]
    args.performance_model = performance_models
    if "calibrated" in performance_models and not args.analytic_calibration_profile:
        parser.error("--analytic-calibration-profile is required when using --performance-model calibrated")

    def _normalize_and_validate(values: list[int] | None, arg_name: str, num_devices: int | None) -> list[int] | None:
        if values is None:
            return None
        normalized = []
        for val in values:
            # num_devices is None in capacity-planning auto mode (the device count
            # is an output of the search); the upper-bound check is deferred to
            # CapacityPlanner, which knows the derived budget for each run.
            if num_devices is not None and val > num_devices:
                raise ValueError(
                    f"--{arg_name} contains value {val}, which is larger than --num-devices ({num_devices})."
                )
            if val not in normalized:
                normalized.append(val)
        return normalized

    args.num_mtp_tokens, args.num_mtp_token_sizes = _normalize_mtp_token_values(args.num_mtp_tokens)
    # G2/G3 (draft vs MTP) run as registry validators inside parse_module_args
    # (wants_provided=True). When the draft path is taken, RFC requires MTP
    # disabled for search combinations --clear the candidates here.
    method = draft_method(args)
    if method is not None:
        args.num_mtp_tokens = 0
        args.num_mtp_token_sizes = []

        n_raw = getattr(args, "num_speculative_tokens", None)
        args.num_speculative_tokens_explicit = n_raw is not None

        if isinstance(n_raw, list):
            # Explicit multi-value: dedup + validate non-negative (check_non_negative_integer already rejects < 0).
            n_candidates = []
            for v in n_raw:
                if v not in n_candidates:
                    n_candidates.append(v)
            if not n_candidates:
                parser.error("--num-speculative-tokens expects at least one candidate.")
        elif n_raw is None:
            # Omitted: dflash/dspark ->builtin (C2); mtp requires explicit n.
            if method == "mtp":
                parser.error("--speculative-method mtp requires --num-speculative-tokens")
            builtin_n = 0
            if method == "dspark":
                try:
                    from tensor_cast.transformers.utils import AutoModelConfigLoader

                    model_config = AutoModelConfigLoader().load_config(args.model_id)
                    if getattr(model_config, "model_type", None) == "deepseek_v41":
                        builtin_n = int(getattr(model_config.get_text_config(), "dspark_block_size", 0) or 0)
                except (OSError, ValueError, AttributeError):
                    builtin_n = 0
            if builtin_n <= 0:
                builtin_n, _ = resolve_num_speculative_tokens_to_block(
                    0,
                    draft_model_config_path=getattr(args, "draft_model_config_path", None),
                    explicit=False,
                )
            n_candidates = [builtin_n]
        else:
            n_candidates = [int(n_raw)]

        if any(int(v) == 0 for v in n_candidates):
            parser.error(
                "--speculative-method is set but --num-speculative-tokens contains 0. "
                "Omit --speculative-method for a baseline run, or pass n >= 1."
            )

        args.num_speculative_token_sizes = n_candidates
        args.num_mtp_token_sizes = list(n_candidates)
        # num_mtp_tokens stays 0 for the new entry (forced off); the search
        # uses num_mtp_token_sizes (N candidates) via the MTP search slot.
        args.num_mtp_tokens = 0

        # For single-N (builtin or single explicit), resolve block/acceptance on args.
        # For multi-N, resolution happens per-iteration in ParallelRunner.
        if len(n_candidates) == 1:
            args.num_speculative_tokens = n_candidates[0]
            resolve_draft_block_and_acceptance(args, argv=sys.argv[1:])
        else:
            args.num_speculative_tokens = n_candidates[0]

    args.tp_sizes = _normalize_and_validate(args.tp_sizes, "tp-sizes", args.num_devices)
    args.ep_sizes = _normalize_and_validate(args.ep_sizes, "ep-sizes", args.num_devices)
    args.moe_dp_sizes = _normalize_and_validate(args.moe_dp_sizes, "moe-dp-sizes", args.num_devices)
    # DCP reuses TP devices, so its candidates are bounded by TP (hence num_devices), not
    # by a separate device budget; the per-combination tp % dcp == 0 check happens below.
    args.dcp_sizes = _normalize_and_validate(args.dcp_sizes, "dcp-sizes", args.num_devices)
    args.pcp_sizes = _normalize_and_validate(args.pcp_sizes, "pcp-sizes", args.num_devices)

    # Parse pp_layer_partitions from JSON string to list[list[int]]
    if args.pp_layer_partitions is not None:
        try:
            parsed = json.loads(args.pp_layer_partitions)
        except json.JSONDecodeError as exc:
            parser.error(f"--pp-layer-partitions must be valid JSON: {exc}")
        if not isinstance(parsed, list) or not all(isinstance(p, list) for p in parsed):
            parser.error("--pp-layer-partitions must be a JSON list of lists, e.g. '[[31,30],[16,15,15,15]]'")
        args.pp_layer_partitions = [list(p) for p in parsed]

    # Candidate upper-bound diagnostics all key off a concrete device count. In
    # capacity-planning auto mode num_devices is None (see the
    # targetQpsNumDevicesSemantics validator), so the bound is unknown here and
    # the checks below are deferred to CapacityPlanner, which evaluates them
    # against each derived budget. None of these locals are consumed downstream;
    # ParallelRunner re-resolves the candidate ranges from the actual device count.
    args.search_combination_warning_emitted = False
    args.search_combination_warning = None
    if args.num_devices is not None:
        tp_candidates, ep_candidates, moe_dp_candidates, mtp_candidates = resolve_parallel_search_candidates(
            args.tp_sizes,
            args.ep_sizes,
            args.moe_dp_sizes,
            args.num_mtp_token_sizes,
            args.num_mtp_tokens,
            args.num_devices,
            local_tp_sizes=(
                args.shared_expert_tp_size,
                args.qkv_iproj_tp_size,
                args.gproj_tp_size,
            ),
        )
        dcp_candidates = resolve_search_sizes(args.dcp_sizes, args.num_devices, 1)
        pcp_candidates = resolve_search_sizes(args.pcp_sizes, args.num_devices, 1)
        total_combinations = (
            count_search_combinations(
                tp_candidates,
                ep_candidates,
                moe_dp_candidates,
                mtp_candidates,
            )
            * len(dcp_candidates)
            * len(pcp_candidates)
        )

        has_valid_combination = any(
            args.num_devices % tp == 0
            and args.num_devices % ep == 0
            and args.num_devices % (ep * moe_dp) == 0
            and tp % dcp == 0
            and args.num_devices % (tp * pcp) == 0
            for tp in tp_candidates
            for ep in ep_candidates
            for moe_dp in moe_dp_candidates
            for dcp in dcp_candidates
            for pcp in pcp_candidates
        )
        if not has_valid_combination:
            parser.error(
                "No valid parallel combination is produced by the provided search arguments "
                "under current --num-devices."
            )

        if args.max_search_combinations and total_combinations > args.max_search_combinations:
            args.search_combination_warning_emitted = True
            spec_label = "Spec" if draft_method(args) is not None else "MTP"
            # Store the warning message; main() emits it via logger.warning after
            # logging is configured, so it respects --log-level.
            args.search_combination_warning = (
                "Large number of parallel search combinations "
                f"({total_combinations} = TP:{len(tp_candidates)} x EP:{len(ep_candidates)} "
                f"x MOE-DP:{len(moe_dp_candidates)} x {spec_label}:{len(mtp_candidates)} x DCP:{len(dcp_candidates)} x PCP:{len(pcp_candidates)}). "
                "Optimization may take a long time. Consider narrowing --tp-sizes, --ep-sizes, "
                "--moe-dp-sizes, --num-mtp-tokens/--num-speculative-tokens, --dcp-sizes, or --pcp-sizes; "
                "or increase --max-search-combinations.",
            )

    args.export_best_op_efficiency = _resolve_workbook_export_mode(args, parser)
    return args


def _resolve_workbook_export_mode(args, parser) -> bool:
    if args.op_efficiency_profile is None and args.export_op_efficiency is None:
        return False
    fixed_batch = args.batch_range and len(args.batch_range) == 2 and args.batch_range[0] == args.batch_range[1]
    fixed_parallel = all(
        values is None or len(values) == 1
        for values in (
            args.tp_sizes,
            args.ep_sizes,
            args.moe_dp_sizes,
            args.dcp_sizes,
            args.pcp_sizes,
            args.pp_sizes,
            args.pp_layer_partitions,
            args.vision_tp_sizes,
            args.encoder_budgets,
            args.image_cache_capacities,
            args.num_mtp_token_sizes or [args.num_mtp_tokens],
        )
    )
    if args.op_efficiency_profile is not None and args.op_efficiency_match == "invocation":
        if not fixed_batch:
            parser.error("Invocation matching requires a fixed batch size: --batch-range N N.")
        if not fixed_parallel:
            parser.error("Invocation matching requires single numeric parallelism candidates.")
    return args.export_op_efficiency is not None and not (fixed_batch and fixed_parallel)


def run_capacity_planning(args, start_time: float, logger: logging.Logger) -> int:
    """Execute capacity planning mode when --target-qps is present.

    Returns:
        Process exit code: 0 on completion, 1 when the requested mode is not
        supported by capacity planning.
    """
    from serving_cast.service.capacity_planner import (
        CapacityPlanConfig,
        CapacityPlanner,
        render_capacity_planning_result,
    )

    if args.enable_optimize_prefill_decode_ratio:
        mode = "pd_ratio"
    elif args.disagg:
        # Disaggregation extrapolates from one phase at a time: prefill-only
        # (--ttft-limit) or decode-only (--tpot-limit). Any other combination
        # would fall through to run_agg() and silently simulate a different
        # deployment than the same command without --target-qps.
        if args.ttft_limits is not None and args.tpot_limits is None:
            mode = "disagg_prefill"
        elif args.tpot_limits is not None and args.ttft_limits is None:
            mode = "disagg_decode"
        else:
            logger.error(
                "--disagg capacity planning requires exactly one of --ttft-limit or "
                "--tpot-limit (prefill-only or decode-only). Remove --target-qps to run "
                "disaggregation with other SLO combinations."
            )
            return 1
    else:
        mode = "aggregation"

    p_dev = getattr(args, "prefill_devices_per_instance", None)
    d_dev = getattr(args, "decode_devices_per_instance", None)

    device = args.device[0] if isinstance(args.device, list) else args.device
    if isinstance(args.device, list) and len(args.device) > 1:
        logger.warning(
            "Capacity planning supports a single --device; using %r (ignored: %s).",
            device,
            ", ".join(map(str, args.device[1:])),
        )

    # num_devices is None when the device count was not pinned on the command
    # line (see the targetQpsNumDevicesSemantics validator): the planner then
    # derives the budget range from the device profile's comm_grid.
    config = CapacityPlanConfig(
        target_qps=float(args.target_qps),
        ttft_limit=float(args.ttft_limits) if args.ttft_limits is not None else None,
        tpot_limit=float(args.tpot_limits) if args.tpot_limits is not None else None,
        mode=mode,
        output_length=int(args.output_length),
        num_devices=int(args.num_devices) if args.num_devices is not None else None,
        device=device,
        prefill_devices_per_instance=p_dev,
        decode_devices_per_instance=d_dev,
    )
    planner = CapacityPlanner(config)
    result = planner.run(args)
    render_capacity_planning_result(result, config, logger=logger)

    elapsed_time = time.time() - start_time
    logger.info("Capacity planning completed in %.2f seconds.", elapsed_time)
    return 0


def main():
    start_time = time.time()
    args = arg_parse()
    print_logo()
    # args.log_level is already normalized by parse_module_args (resolve_log_level
    # folds -v/-q into it); configure_logging applies it via force=True so the
    # level is honored even if a library already configured the root logger.
    configure_logging(getattr(args, "log_level", None))
    logger = logging.getLogger(__name__)

    if getattr(args, "search_combination_warning_emitted", False):
        # Emitted via logger.warning after configure_logging so it respects
        # --log-level (default ``error`` suppresses it; pass ``--log-level warning``
        # to see it). ParallelRunner skips its own copy because
        # search_combination_warning_emitted is already True. The message is passed
        # as an argument (not a format string) so an embedded ``%`` is safe, and the
        # ``if message`` guard turns a missing message into a no-op.
        message = getattr(args, "search_combination_warning", None)
        if message:
            logger.warning("%s", message)

    apply_compilation_config(args.compilation_config)

    device_targets = check_device_targets(args, logger)
    if device_targets is None:
        return 1

    if (
        isinstance(args.input_length, str)
        and args.disagg
        and (args.ttft_limits is None or args.tpot_limits is not None)
    ):
        logger.warning(
            "--input-length FILE supports aggregation runs, PD ratio optimization, or "
            "disaggregation prefill-only runs with --ttft-limit and without --tpot-limit."
        )
        return 1

    if isinstance(args.input_length, str):
        try:
            load_length_distribution(args.input_length)
        except ValueError as err:
            logger.error("Failed to load length distribution from %s: %s", args.input_length, err)
            return 1

    mtp_candidates = args.num_mtp_token_sizes or [args.num_mtp_tokens]
    # The acceptance_rate length check only applies to the legacy MTP fold path
    # (sum(rates[:N])+1). New speculative entry (dflash/dspark/--speculative-method mtp)
    # uses accept+1 fold and does not need rates alignment.
    if draft_method(args) is None:
        invalid_num_mtp_tokens = [value for value in mtp_candidates if value > len(args.mtp_acceptance_rate) + 1]
        if invalid_num_mtp_tokens:
            logger.error(
                "num_mtp_tokens candidates %r exceed the supported mtp_acceptance_rate length (%r). Please check.",
                invalid_num_mtp_tokens,
                len(args.mtp_acceptance_rate),
            )
            return 1

    # Validate PD ratio optimization parameters. Use getattr for compatibility
    # with programmatic callers that provide a minimal argparse namespace.
    prefill_devices_per_instance = getattr(args, "prefill_devices_per_instance", None)
    decode_devices_per_instance = getattr(args, "decode_devices_per_instance", None)
    if args.enable_optimize_prefill_decode_ratio:
        if args.disagg:
            logger.error("--enable-optimize-prefill-decode-ratio cannot be used together with --disagg.")
            return 1
        if prefill_devices_per_instance is None and decode_devices_per_instance is None:
            if getattr(args, "target_qps", None) is not None:
                logger.info(
                    "PD ratio mode with --target-qps: per-instance not specified, "
                    "will auto-search (p_dev, d_dev) combinations."
                )
            else:
                logger.error(
                    "Both --prefill-devices-per-instance and --decode-devices-per-instance "
                    "are required when PD ratio optimization is enabled."
                )
                return 1
        elif prefill_devices_per_instance is None or decode_devices_per_instance is None:
            logger.error(
                "Both --prefill-devices-per-instance and --decode-devices-per-instance "
                "must be specified together, or both omitted for auto-search with --target-qps."
            )
            return 1
    elif prefill_devices_per_instance is not None or decode_devices_per_instance is not None:
        logger.error(
            "--prefill-devices-per-instance and --decode-devices-per-instance require "
            "--enable-optimize-prefill-decode-ratio. This mode cannot be used together with --disagg."
        )
        return 1

    # Terminal ASCII curves (plotext) run automatically when structurally allowed.
    plot_curves_allowed = len(device_targets) == 1 and not isinstance(args.input_length, str)

    output = getattr(args, "html_file", None)
    auto_html = output is None and "--html-file" in sys.argv[1:]
    if auto_html:
        output = auto_html_path(args, "device-throughput")
    if output and (not output.lower().endswith(".html") or getattr(args, "target_qps", None) is not None):
        logger.error("--html-file requires an .html path and a sweep without --target-qps.")
        return 1

    # Capacity planning mode: --target-qps present
    if getattr(args, "target_qps", None) is not None:
        return run_capacity_planning(args, start_time, logger)

    logger.info("Starting experiments.")
    hw_rows = run_multi_device_loop(
        args,
        device_targets,
        plot_curves_allowed=plot_curves_allowed,
        logger=logger,
    )
    render_cross_hardware_summary(args, device_targets, hw_rows, logger=logger)
    if output:
        from serving_cast.service.device_comparison import format_command, render_comparison

        phases = ["mixed"]
        if args.enable_optimize_prefill_decode_ratio:
            phases = ["ratio"]
        elif args.disagg:
            phases = []
            if args.ttft_limits is not None:
                phases.append("prefill")
            if args.tpot_limits is not None:
                phases.append("decode")
        try:
            html = render_comparison(
                {
                    "phases": phases,
                    "kind": "optimizer",
                    "model": args.model_id,
                    "devices": device_targets,
                    "command": format_command(["msmodeling", "inference", "throughput-optimizer", *sys.argv[1:]]),
                    "points": hw_rows.scatter,
                    "limits": {"ttft": args.ttft_limits or None, "tpot": args.tpot_limits or None},
                },
            )
            write_html(output, html, auto=auto_html)
        except (OSError, ValueError) as exc:
            logger.error("Failed to write HTML comparison report to %s: %s", output, exc)
            return 1

    end_time = time.time()
    elapsed_time = end_time - start_time
    logger.info("All experiments completed in %.2f seconds.", elapsed_time)


if __name__ == "__main__":
    sys.exit(main() or 0)
