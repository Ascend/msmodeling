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
import logging
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from cli.logo import print_logo
from cli.registry.argparse_adapter import build_argparser, parse_module_args
from cli.registry.datatypes import Param, ValidatorRef
from cli.registry.modules import get_spec
from cli.registry.modules.text_generate import EXPORT_OP_EFFICIENCY, OP_EFFICIENCY_MATCH, OP_EFFICIENCY_PROFILE
from cli.registry.modules.text_generate import STRATEGY_SPEC, separate_batch_model
from cli.registry.validators import pp_layer_partitions
from cli.spec_cli import configure_std_logging
from tensor_cast import config, device_profiles  # noqa: F401
from tensor_cast.core.compilation_config import apply_compilation_config

from ..utils import (
    write_html,
    auto_html_path,
    LOG_FORMAT,
    argv_has_option,
    draft_method,
    resolve_draft_block_and_acceptance,
)

# Supported performance model types
SUPPORTED_PERFORMANCE_MODELS = ["analytic", "calibrated", "profiling"]
_PP_LAYER_PARTITIONS = Param(
    name="pp-layer-partitions",
    data_type="string",
    default=None,
    group="Parallelism",
    cli_metavar="<JSON>",
    cli_help="Explicit PP layer partition as a flat JSON list of positive integers, e.g. '[42, 36]'. "
    "Length must equal --pp-size (>1) and sum to the model's hidden layer count.",
)
_TEXT_GENERATE_SPEC = get_spec("text_generate")
_CLI_SPEC = replace(
    _TEXT_GENERATE_SPEC,
    fields=[
        *_TEXT_GENERATE_SPEC.fields,
        _PP_LAYER_PARTITIONS,
        OP_EFFICIENCY_PROFILE,
        EXPORT_OP_EFFICIENCY,
        OP_EFFICIENCY_MATCH,
    ],
    validators=[
        *_TEXT_GENERATE_SPEC.validators,
        ValidatorRef(name="ppLayerPartitions", fn=pp_layer_partitions),
    ],
)


def arg_parse(argv=None):
    """Parse CLI args and apply draft-spec block resolution.

    Registry validators check draft flags and the CLI-only PP partition.
    Keep the original partition string alongside the planner tuple for CLI callers.
    """
    parser = build_argparser(_CLI_SPEC)
    raw_argv = list(argv) if argv is not None else None
    effective_argv = raw_argv if raw_argv is not None else sys.argv[1:]
    args = parse_module_args(_CLI_SPEC, parser, separate_batch_model(effective_argv))
    if args.pp_layer_partitions is not None:
        args.pp_layer_partition = tuple(json.loads(args.pp_layer_partitions))
    args.num_speculative_tokens_explicit = argv_has_option(effective_argv, "--num-speculative-tokens")
    resolve_draft_block_and_acceptance(args, argv=raw_argv)
    # Bridge --speculative-method mtp --num-speculative-tokens N onto the
    # legacy num_mtp_tokens field so ConfigResolver/MtpWrapper match
    # --num-mtp-tokens N.
    method = draft_method(args)
    if method is not None:
        n = int(getattr(args, "num_speculative_tokens", 0) or 0)
        if n == 0:
            parser.error(
                "--speculative-method is set but --num-speculative-tokens is explicitly 0 "
                "(disabled). Omit --speculative-method for a baseline run, or pass n >= 1."
            )
        if method == "mtp" and int(getattr(args, "num_mtp_tokens", 0) or 0) == 0:
            args.num_mtp_tokens = n
    if args.performance_model is None:
        args.performance_model = ["analytic"]
    if "calibrated" in args.performance_model and not args.analytic_calibration_profile:
        parser.error("--analytic-calibration-profile is required when using --performance-model calibrated")
    if args.export_empirical_metrics_file and "profiling" not in args.performance_model:
        parser.error("--export-empirical-metrics requires --performance-model profiling")
    if args.fusion_plugin and not args.compile:
        parser.error("--fusion-plugin requires --compile (else the fusion never fires)")
    # Validate fusion plugin paths eagerly so an invalid plugin is caught
    # before ModelRunner construction rather than silently falling back.
    if args.fusion_plugin:
        from tensor_cast.plugins.validator import validate_plugin

        for plugin_path in args.fusion_plugin:
            result = validate_plugin(plugin_path)
            if not result:
                parser.error(f"--fusion-plugin {plugin_path}: validation failed at {result.layer}: {result.detail}")
    raw = args.num_queries
    args.num_query_sweep = raw if isinstance(raw, list) else [raw]
    args.num_queries = args.num_query_sweep[0]
    return args


def _scoped_output_path(path: str | None, batch_size: int, multiple: bool, occurrence: int = 1) -> str | None:
    """Keep one output path for a single run, and split files when several batches run."""
    if not path or not multiple:
        return path

    file = Path(path)
    suffix = f"-{occurrence}" if occurrence > 1 else ""
    return str(file.with_name(f"{file.stem}.batch{batch_size}{suffix}{file.suffix}"))


def _export_empirical_metrics(model_runner, path: str | None) -> None:
    """Write the existing profiling metrics JSON. An empty path exports nothing."""
    if not path:
        return

    from tensor_cast.performance_model.empirical import EmpiricalPerformanceModel
    from tensor_cast.performance_model.metrics_collector import MetricsCollector

    for pm in model_runner.perf_models:
        if isinstance(pm, EmpiricalPerformanceModel):
            collector = MetricsCollector()
            collector.collect_from_records(pm.op_records)
            collector.export_hit_miss_report(output_path=Path(path))
            return


def _clear_empirical_metrics(model_runner) -> None:
    """Start each profiling batch with an independent empirical record set."""
    from tensor_cast.performance_model.empirical import EmpiricalPerformanceModel

    for performance_model in model_runner.perf_models:
        if isinstance(performance_model, EmpiricalPerformanceModel):
            performance_model.op_records.clear()


def align_decode_query_length(args, logger=None) -> None:
    """Align decode ``--query-length`` to ``n + 1`` for MTP / DFlash / DSpark.

    Both MTP entries (legacy ``--num-mtp-tokens`` and
    ``--speculative-method mtp --num-speculative-tokens``) use the same window
    so decode simulation shapes stay identical.
    """
    method = draft_method(args)
    n = int(getattr(args, "num_speculative_tokens", 0) or 0)
    if method is None and int(getattr(args, "num_mtp_tokens", 0) or 0) > 0:
        n = int(args.num_mtp_tokens)
        method = "mtp"
    if not args.decode or n < 1:
        return
    decode_query_len = n + 1
    if int(args.query_length) == decode_query_len:
        return
    label = {"dspark": "DSpark", "dflash": "Dflash", "mtp": "MTP"}.get(method, method)
    if logger is not None:
        logger.warning(
            "%s decode sets --query-length to num_speculative_tokens+1 (%d); was %d",
            label,
            decode_query_len,
            args.query_length,
        )
    args.query_length = decode_query_len


def _run_with_op_efficiency(model_runner, generate_inputs_func, *, profile_path, export_path, runtime_observer=None):
    from tensor_cast.performance_model.op_efficiency import OpEfficiencySummary
    from tensor_cast.performance_model.op_efficiency_workbook import OpEfficiencyReport

    analytic_model = next(pm for pm in model_runner.perf_models if pm.name == "analytic")
    profile = analytic_model.op_efficiency_profile
    summary = OpEfficiencySummary(profile) if profile is not None else None
    report = OpEfficiencyReport(analytic_model.device_profile.name) if export_path is not None else None

    def observe(runtime):
        if report is not None:
            report.observe(runtime)
        if summary is not None:
            summary.observe(runtime)
        if runtime_observer is not None:
            runtime_observer(runtime)

    metrics = model_runner.run_inference(generate_inputs_func=generate_inputs_func, runtime_observer=observe)
    metrics.print_info()

    if summary is not None:
        summary.print_info(profile_path)
    if report is not None:
        try:
            report.export_xlsx(export_path, profile=profile)
        except ValueError as exc:
            sys.exit(str(exc))
        logging.getLogger(__name__).info("Exported operator efficiency workbook to %s", export_path)
    return metrics


@dataclass
class _BatchOutputs:
    """Manage the runner's per-batch outputs while keeping its original trace path."""

    runner: Any
    user_input: Any
    multiple: bool
    empirical_path: str | None
    profile_path: str | None
    workbook_path: str | None

    def __enter__(self):
        self.occurrences = Counter()
        self.original_trace = getattr(self.user_input, "chrome_trace", None)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.user_input.chrome_trace = self.original_trace

    def _path(self, path: str | None, batch_size: int) -> str | None:
        return _scoped_output_path(path, batch_size, self.multiple, self.occurrences[batch_size])

    def before_batch(self, batch_size: int) -> None:
        self.occurrences[batch_size] += 1
        self.user_input.chrome_trace = self._path(self.original_trace, batch_size)
        _clear_empirical_metrics(self.runner)

    def after_batch(self, batch_size: int, _metrics) -> None:
        path = self._path(self.empirical_path, batch_size)
        _export_empirical_metrics(self.runner, path)

    def run_workbook_batch(self, batch_size: int, observe):
        from tensor_cast.core.input_generator import generate_inputs

        return _run_with_op_efficiency(
            self.runner,
            generate_inputs,
            profile_path=self.profile_path,
            export_path=self._path(self.workbook_path, batch_size),
            runtime_observer=observe,
        )


def format_text_generate_command(arguments: list[str]) -> str:
    """Render the public text-generate command, one flag group per line."""
    import shlex

    quoted = [shlex.quote(arg) for arg in arguments]
    if not quoted:
        return "msmodeling inference text-generate"
    groups: list[list[str]] = []
    current: list[str] = []
    for token in quoted[1:]:
        if token.startswith("--") and current:
            groups.append(current)
            current = [token]
        else:
            current.append(token)
    if current:
        groups.append(current)
    lines = [f"msmodeling inference text-generate {quoted[0]}"]
    for group in groups:
        lines[-1] += " \\"
        lines.append("  " + " ".join(group))
    return "\n".join(lines)


def _run_strategy_cli(raw_argv):
    from cli.inference.reports.comparison import run_strategy_report

    parser = build_argparser(STRATEGY_SPEC)
    parser.allow_abbrev = False
    if sum(arg.split("=", 1)[0] == "--device" for arg in raw_argv) > 1:
        parser.error("Pass --device once; use throughput-optimizer for multiple devices")
    args = parse_module_args(STRATEGY_SPEC, parser, separate_batch_model(raw_argv))
    return run_strategy_report(args, format_text_generate_command(raw_argv), parser, html_only=True)


def main():
    """
    Main function to parse arguments and run the inference simulation.

    Parser is generated from the declarative parameter registry
    (cli/registry/modules/text_generate.py) via build_argparser(); this
    module only holds the post-parse business logic.
    """
    raw_argv = sys.argv[1:]
    if argv_has_option(raw_argv, "--strategy"):
        return _run_strategy_cli(raw_argv)

    args = arg_parse()
    print_logo()
    configure_std_logging(args, log_format=LOG_FORMAT)
    logger = logging.getLogger(__name__)

    if args.graph_log_url:
        config.compilation.debug.graph_log_url = args.graph_log_url
    apply_compilation_config(args.compilation_config)

    align_decode_query_length(args, logger=logger)

    # import here to make sure the logger level is set
    logger.info("Importing core modules...")
    from tensor_cast.core.input_generator import generate_inputs
    from tensor_cast.core.user_config import UserInputConfig
    from tensor_cast.performance_model.op_efficiency import OpEfficiencyWorkbookError

    logger.debug("Core modules imported")

    logger.info("Initializing user configuration...")
    try:
        user_input = UserInputConfig.from_args(args)
    except (OSError, OpEfficiencyWorkbookError) as exc:
        build_argparser(_CLI_SPEC).error(str(exc))
    logger.debug("User configuration initialized: %s", user_input)
    # Mirror the runtime knobs onto the global config before ModelRunner is
    # built (same contract as serving_cast.parallel_runner._submit_task).
    user_input.apply_moe_comm_config()

    # Load fusion plugin(s) into the global tables before ModelRunner is built,
    # so Phase 3 picks them up at compile time. Additive hook (RFC §3.3a):
    # arg_parse() already validated each plugin path; load_plugin is
    # idempotent so calling it again here is harmless.
    if args.fusion_plugin:
        from tensor_cast.plugins.loader import load_plugin

        for plugin_path in args.fusion_plugin:
            load_plugin(plugin_path)

    logger.info("Initializing ModelRunner")
    from template_engine.runner_bridge import create_runner, wrap_registered_runner

    workbook_enabled = args.op_efficiency_profile is not None or args.export_op_efficiency is not None
    reasons = []
    if args.fusion_plugin:
        reasons.append("fusion_plugin")
    if workbook_enabled:
        reasons.append(
            "op_efficiency_layer_boundaries"
            if user_input.capture_op_efficiency_invocations
            else "op_efficiency_profile"
        )
    incompatible_reason = ",".join(reasons)
    try:
        model_runner = create_runner(
            user_input,
            enabled=args.compile and args.template_graph_optimization,
            incompatible_reason=incompatible_reason,
        )
    except OpEfficiencyWorkbookError as exc:
        sys.exit(str(exc))

    if args.compile:
        model_runner = wrap_registered_runner(
            model_runner,
            enabled=args.template_graph_optimization,
            incompatible_reason=incompatible_reason,
        )
    logger.info("ModelRunner initialization completed: %s", model_runner)

    html_file = getattr(args, "html_file", None)
    auto_html = html_file is None and "--html-file" in raw_argv
    if auto_html:
        html_file = auto_html_path(args, "batch-latency")
    if html_file:
        from cli.inference.reports.latency import render_html
        from cli.inference.reports.sweep import sweep_loaded_runner

        sweep = args.num_query_sweep
        with _BatchOutputs(
            runner=model_runner,
            user_input=user_input,
            multiple=len(sweep) > 1,
            empirical_path=args.export_empirical_metrics_file,
            profile_path=args.op_efficiency_profile,
            workbook_path=args.export_op_efficiency,
        ) as outputs:
            report = sweep_loaded_runner(
                model_runner,
                user_input,
                sweep,
                show_metrics=not workbook_enabled,
                run_batch=outputs.run_workbook_batch if workbook_enabled else None,
                before_batch=outputs.before_batch,
                after_batch=outputs.after_batch,
            )
        report.command = format_text_generate_command(raw_argv)
        try:
            write_html(html_file, render_html(report, download_name=Path(html_file).name), auto=auto_html)
        except (OSError, ValueError) as exc:
            build_argparser(_CLI_SPEC).error(str(exc))
        return 0

    logger.info("Running inference...")
    if workbook_enabled:
        _run_with_op_efficiency(
            model_runner,
            generate_inputs,
            profile_path=args.op_efficiency_profile,
            export_path=args.export_op_efficiency,
        )
    else:
        model_runner.run_inference(generate_inputs_func=generate_inputs).print_info()

    _export_empirical_metrics(model_runner, args.export_empirical_metrics_file)


if __name__ == "__main__":
    main()
