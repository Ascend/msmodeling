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

"""Build fixed-strategy reports from text-generate arguments."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from cli.inference.reports.output import emit_report
from cli.inference.reports.strategy import render_strategy_html
from cli.inference.reports.sweep import StrategySpec, run_strategy_comparison
from cli.utils import auto_html_path, write_html


def _strategy_from_mapping(values: dict, *, default_name: str | None = None) -> StrategySpec:
    aliases = {key: f"{key}_size" for key in ("tp", "pp", "dp", "ep", "dcp")}
    aliases.update(devices="num_devices", mtp="num_mtp_tokens", accept="acceptance_length")
    normalized = {aliases.get(key, key.replace("-", "_")): value for key, value in values.items()}
    name = str(normalized.pop("name", default_name or "")).strip()
    if any(not isinstance(v, (str, int, float)) for v in normalized.values()):
        raise argparse.ArgumentTypeError("strategy values must be numeric")
    tp = int(normalized.get("tp_size", 1))
    pp = int(normalized.get("pp_size", 1))
    dp = int(normalized.get("dp_size", 1))
    ep = int(normalized.get("ep_size", 1))
    dcp = int(normalized.get("dcp_size", 1))
    mtp = int(normalized.get("num_mtp_tokens", 0))
    normalized.setdefault("num_devices", tp * pp * dp)
    if not name:
        parts = [f"TP{tp}"]
        if pp != 1:
            parts.append(f"PP{pp}")
        if dp != 1:
            parts.append(f"DP{dp}")
        if ep != 1:
            parts.append(f"EP{ep}")
        if dcp != 1:
            parts.append(f"DCP{dcp}")
        if mtp:
            parts.append(f"MTP{mtp}")
        name = "-".join(parts)
    allowed = set(aliases.values())
    unknown = sorted(set(normalized) - allowed)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown strategy fields: {', '.join(unknown)}")
    converted = {key: (float(value) if key == "acceptance_length" else int(value)) for key, value in normalized.items()}
    return StrategySpec(name=name, **converted)


def _parse_strategy(text: str) -> StrategySpec:
    if ":" in text:
        name, raw_fields = text.split(":", 1)
    else:
        name, raw_fields = "", text
    values: dict[str, str] = {}
    for item in raw_fields.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"invalid strategy field {item!r}")
        key, value = item.split("=", 1)
        values[key.strip()] = value.strip()
    if not values:
        raise argparse.ArgumentTypeError("empty strategy in --strategy")
    return _strategy_from_mapping(values, default_name=name.strip())


def strategies_from_args(args: argparse.Namespace) -> list[StrategySpec]:
    strategies = [_parse_strategy(item.strip()) for text in args.strategy for item in text.split(";")]
    if not strategies:
        raise argparse.ArgumentTypeError("at least one strategy is required")
    names = [item.name for item in strategies]
    if len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("strategy names must be unique")
    return strategies


def run_strategy_report(
    args: argparse.Namespace, command: str, parser: argparse.ArgumentParser, *, html_only: bool = False
) -> int:
    """Compare fixed strategies on one device profile."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        strategies = strategies_from_args(args)
        return _export(args, command, parser, strategies, html_only=html_only)
    except (OSError, ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))


def _export(args, command, parser, strategies, *, html_only=False):
    report = run_strategy_comparison(
        device=args.device,
        model_id=args.model_id,
        batch_sizes=args.num_queries,
        input_length=args.query_length,
        context_length=args.context_length,
        strategies=strategies,
        quantize_linear=args.quantize_linear.value,
        performance_model=args.performance_model,
        num_hidden_layers=args.num_hidden_layers,
        command=command,
        metrics=["itl" if args.decode else "ttft"],
    )
    if html_only:
        output = args.output or auto_html_path(args, "strategy-latency")
        write_html(output, render_strategy_html(report, download_name=Path(output).name), auto=args.output is None)
    else:
        emit_report(report, args.output, parser)
    return 0
