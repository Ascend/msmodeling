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

"""Parameter registry for the Qwen Dense training-memory reference command."""

from cli.registry import shared as S
from cli.registry.datatypes import ModuleSpec, Param

SPEC = ModuleSpec(
    module_id="memory_estimate",
    title="Training Memory Estimate",
    cli_prog="msmodeling training memory-estimate",
    cli_description="Estimate training memory for one Qwen3.5 Dense text CE reference step on CPU.",
    cli_examples="msmodeling training memory-estimate MODEL --world-size 16 --text-tokens 64",
    cli_output_help="Three peak metrics and optional budget replay results.",
    requires_model_id=True,
    fields=[
        S.MODEL_ID.override(group=None, cli_help="Local directory containing a Qwen3.5 Dense config.json."),
        Param(
            name="world-size",
            data_type="integer",
            default=16,
            min=1,
            cli_help="Number of ranks for FSDP2 parameter sharding.",
        ),
        Param(
            name="text-tokens",
            data_type="integer",
            default=64,
            min=1,
            cli_help="Number of tokens in the synthetic text input.",
        ),
        Param(
            name="capacity-budget",
            data_type="integer",
            min=1,
            cli_help="Optional simulated allocator budget in GiB.",
        ),
        Param(
            name="output-json",
            data_type="string",
            cli_help="Write the complete report to a JSON file.",
        ),
    ],
)
