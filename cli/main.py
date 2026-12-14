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

"""Unified console entry for the msmodeling package."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import TYPE_CHECKING

from cli.spec_cli import SpecArgumentParser, add_version_option

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


def _dispatch(main_callable: Callable[[], object], remaining: list[str]) -> int:
    sys.argv = [sys.argv[0], *remaining]
    result = main_callable()
    if isinstance(result, int):
        return result
    return 0


def _handle_inference_command(
    args: argparse.Namespace,
    remaining: list[str],
    inference_parser: argparse.ArgumentParser,
) -> int:
    if args.inference_command == "template-graph":
        from cli.inference.template_graph import main as template_main

        return _dispatch(template_main, remaining)
    if args.inference_command == "text-generate":
        from cli.inference.text_generate import main as text_generate_main

        return _dispatch(text_generate_main, remaining)
    if args.inference_command == "throughput-optimizer":
        from cli.inference.throughput_optimizer import main as throughput_optimizer_main

        return _dispatch(throughput_optimizer_main, remaining)
    if args.inference_command == "model-adapter":
        from cli.inference.model_adapter import main as model_adapter_main

        return _dispatch(model_adapter_main, remaining)
    if args.inference_command == "video-generate":
        from cli.inference.video_generate import main as video_generate_main

        return _dispatch(video_generate_main, remaining)
    if args.inference_command == "image-generate":
        from cli.inference.image_generate import main as image_generate_main

        return _dispatch(image_generate_main, remaining)
    if args.inference_command is None:
        inference_parser.print_help()
        return 0
    logger.error("Unknown inference command: %s", args.inference_command)
    inference_parser.print_help()
    return 1


def main() -> int:
    parser = SpecArgumentParser(
        prog="msmodeling",
        description="MindStudio Modeling CLI",
        examples=(
            "# Simulated LLM inference\n"
            "msmodeling inference text-generate MODEL --num-queries 1 --query-length 128 --device DEV\n"
            "# Throughput search\n"
            "msmodeling inference throughput-optimizer MODEL --device DEV --num-devices 8 "
            "--input-length 1024 --output-length 512\n"
            "# Model adapter doctor\n"
            "msmodeling inference model-adapter doctor --model-id MODEL\n"
            "# Video generate\n"
            "msmodeling inference video-generate MODEL --batch-size 1 --seq-len 512\n"
            "# Image generate\n"
            "msmodeling inference image-generate MODEL --batch-size 1\n"
            "# OptiX service parameter optimizer\n"
            "msmodeling optix -e vllm -b ais_bench"
        ),
    )
    add_version_option(parser)
    subparsers = parser.add_subparsers(dest="command", parser_class=SpecArgumentParser)

    subparsers.add_parser("optix", help="Service parameter optimizer", add_help=False)

    inference_parser = subparsers.add_parser(
        "inference",
        help="Inference simulation commands",
        description="Inference simulation commands.",
        examples=(
            "# Simulated LLM inference\n"
            "msmodeling inference text-generate MODEL --num-queries 1 --query-length 128 --device DEV\n"
            "# Throughput search\n"
            "msmodeling inference throughput-optimizer MODEL --device DEV --num-devices 8 "
            "--input-length 1024 --output-length 512\n"
            "# Image generate\n"
            "msmodeling inference image-generate MODEL --batch-size 1"
        ),
    )
    add_version_option(inference_parser)
    inference_sub = inference_parser.add_subparsers(dest="inference_command", parser_class=SpecArgumentParser)
    # Defer -h/--help to each module parser so the full flag list is rendered
    # instead of the empty stub (Usage: ... [-h] only).
    inference_sub.add_parser("template-graph", help="Capture, build and generate model template graphs", add_help=False)
    inference_sub.add_parser("text-generate", help="Run a simulated LLM inference pass", add_help=False)
    inference_sub.add_parser(
        "throughput-optimizer",
        help="Search serving throughput strategies",
        add_help=False,
    )
    inference_sub.add_parser(
        "model-adapter",
        help="Model adaptation doctor and run-through verify",
        add_help=False,
    )
    inference_sub.add_parser("video-generate", help="Run a simulated video generation pass", add_help=False)
    inference_sub.add_parser(
        "image-generate",
        help="Run a simulated image generation pass",
        add_help=False,
    )

    training_parser = subparsers.add_parser("training", help="Training simulation commands")
    training_sub = training_parser.add_subparsers(dest="training_command", parser_class=SpecArgumentParser)
    training_sub.add_parser("memory-estimate", help="Estimate training memory on CPU", add_help=False)

    args, remaining = parser.parse_known_args()

    if args.command == "optix":
        from optix.optimizer.optimizer import main as optix_main

        return _dispatch(optix_main, remaining)

    if args.command == "inference":
        return _handle_inference_command(args, remaining, inference_parser)

    if args.command == "training":
        if args.training_command == "memory-estimate":
            from cli.training.memory_estimate import main as memory_estimate_main

            return _dispatch(memory_estimate_main, remaining)
        training_parser.print_help()
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
