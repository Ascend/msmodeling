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

"""Ownership: agent (test). Unit tests for summarize_history.py trend direction.

Loads the skill script via spec_from_file_location, same convention as
test_pd_verification.py; the scripts dir is added to sys.path because the
script imports its sibling module optix_assistant_common.
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = ROOT / ".agents/skills/optix-assistant/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

spec = importlib.util.spec_from_file_location("summarize_history", SCRIPTS / "summarize_history.py")
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_fitness_decreasing_is_improving():
    line = module._build_trend([9.1, 9.0, 8.9], "- best_fitness")
    assert "↓" in line
    assert "改善中" in line
    assert "恶化中" not in line


def test_throughput_increasing_is_improving():
    line = module._build_trend([251.6, 253.0, 255.9], "- best_throughput (tok/s)", higher_is_better=True)
    assert "↑" in line
    assert "改善中" in line
    assert "恶化中" not in line


def test_equal_values_are_flat():
    line = module._build_trend([255.9, 255.9], "- best_throughput (tok/s)", higher_is_better=True)
    assert "持平" in line


def test_single_value_has_no_direction():
    assert module._build_trend([], "- best_fitness") == "- best_fitness: N/A"
    assert module._build_trend([9.1], "- best_fitness") == "- best_fitness: 9.1"


def test_default_direction_still_prefers_smaller():
    line = module._build_trend([251.6, 255.9], "- best_fitness")
    assert "↑" in line
    assert "恶化中" in line
