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

"""Command line for the TrainCast Dense reference simulation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from cli.registry.argparse_adapter import build_argparser, parse_module_args
from cli.registry.modules import get_spec


def main(argv=None) -> int:
    spec = get_spec("memory_estimate")
    args = parse_module_args(spec, build_argparser(spec), argv)

    from train_cast.drivers import run_training_step

    budget_bytes = args.capacity_budget * 2**30 if args.capacity_budget is not None else None
    try:
        report = run_training_step(
            args.model_id,
            world_size=args.world_size,
            text_tokens=args.text_tokens,
            capacity_budget_bytes=budget_bytes,
        )
        if args.output_json:
            Path(args.output_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"memory-estimate: {exc}", file=sys.stderr)
        return 1
    for name, metric in report["device_view"]["metrics"].items():
        print(f"{name}: {metric['peak_bytes'] / 2**30:.3f} GiB at {metric['peak_phase']}")
    print("Peak composition (bytes):", json.dumps(report["device_view"]["composition_at_logical_peak"]))
    if "capacity_replay" in report:
        print(f"Simulated budget replay: {report['capacity_replay']['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
