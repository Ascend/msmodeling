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

from cli.registry.argparse_adapter import build_argparser
from cli.registry.modules.text_generate import SPEC as TEXT_GENERATE_SPEC
from cli.registry.modules.throughput_optimizer import SPEC as OPTIMIZER_SPEC


def test_text_generate_registers_pcp_size():
    parser = build_argparser(TEXT_GENERATE_SPEC)
    args = parser.parse_args(["--model-id", "dummy", "--num-queries", "1", "--query-length", "32", "--pcp-size", "4"])
    assert args.pcp_size == 4


def test_optimizer_registers_pcp_sizes():
    parser = build_argparser(OPTIMIZER_SPEC)
    args = parser.parse_args(
        [
            "--model-id",
            "dummy",
            "--num-devices",
            "16",
            "--input-length",
            "32",
            "--output-length",
            "4",
            "--pcp-sizes",
            "2",
            "4",
        ]
    )
    assert args.pcp_sizes == [2, 4]
