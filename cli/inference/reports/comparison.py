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
import json
import logging
from pathlib import Path

from cli.inference.reports.output import emit_report
from cli.inference.reports.strategy import comparison_payload
from cli.inference.reports.sweep import StrategySpec, run_strategy_comparison
from cli.utils import check_device_targets
from serving_cast.service.device_comparison import write_comparison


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
    return _strategy_from_mapping(values, default_name=name.strip())


def _load_strategy_file(path: str) -> list[StrategySpec]:
    strategy_path = Path(path)
    text = strategy_path.read_text(encoding="utf-8")
    if strategy_path.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - depends on optional environment
            raise argparse.ArgumentTypeError("YAML strategy files require PyYAML; use JSON instead") from exc
        try:
            payload = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
    raw_items = payload.get("strategies") if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list):
        raise argparse.ArgumentTypeError("strategy file must contain a 'strategies' list")
    if not all(isinstance(item, dict) and all(isinstance(k, str) for k in item) for item in raw_items):
        raise argparse.ArgumentTypeError("each strategy must be an object with string keys")
    return [_strategy_from_mapping(item) for item in raw_items]


def strategies_from_args(args: argparse.Namespace) -> list[StrategySpec]:
    strategies = [_parse_strategy(text) for text in args.strategy]
    if args.strategy_file:
        file_items = _load_strategy_file(args.strategy_file)
        if not file_items:
            raise argparse.ArgumentTypeError("strategy file must contain at least one strategy")
        strategies.extend(file_items)
    if not strategies:
        raise argparse.ArgumentTypeError("at least one strategy is required")
    names = [item.name for item in strategies]
    if len(names) != len(set(names)):
        raise argparse.ArgumentTypeError("strategy names must be unique")
    return strategies


def run_strategy_report(args: argparse.Namespace, command: str, parser: argparse.ArgumentParser) -> int:
    """Compare fixed strategies with the existing single- and multi-device reports."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        strategies = strategies_from_args(args)
        return _export(args, command, parser, strategies)
    except (OSError, ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))


def _export(args, command, parser, strategies):
    devices = list(dict.fromkeys(args.device or ["TEST_DEVICE"]))
    options = dict(
        model_id=args.model_id,
        batch_sizes=args.num_queries,
        input_length=args.input_length,
        strategies=strategies,
        quantize_linear=args.quantize_linear,
        performance_model=args.performance_model,
        num_hidden_layers=args.num_hidden_layers,
        ttft_sla_ms=args.ttft_sla_ms,
        itl_sla_ms=args.itl_sla_ms,
        command=command,
        metrics=[part.strip() for part in args.metrics.split(",") if part.strip()],
    )
    if len(devices) > 1:
        targets = argparse.Namespace(device=devices, num_devices=max(s.num_devices for s in strategies))
        if check_device_targets(targets, logging.getLogger(__name__)) is None:
            parser.error("Invalid device selection for the requested strategies")
        reports = [run_strategy_comparison(device=device, **options) for device in devices]
        write_comparison(args.output, comparison_payload(reports))
        return 0
    report = run_strategy_comparison(device=devices[0], **options)
    emit_report(report, args.output, parser)
    return 0
