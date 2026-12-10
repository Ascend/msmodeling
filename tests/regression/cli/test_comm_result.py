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

"""Regression tests for ``comm_bench/comm_result.py``.

The comm result CSV is an on-disk contract shared by the producer
(``generate_comm_microbench``) and the alignment consumer
(``validate_comm_alignment``). These tests pin the column names, the bandwidth
formula and the row assembly, and verify both modules resolve to the same
contract after the consolidation.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tools.perf_data_collection.comm_bench import comm_result


def _generator():
    from tools.perf_data_collection.comm_bench import generate_comm_microbench

    return generate_comm_microbench


def _validator():
    from tools.perf_data_collection.comm_bench import validate_comm_alignment

    return validate_comm_alignment


def test_result_columns_are_pinned():
    """The on-disk header order must not drift without a data migration."""
    assert comm_result.RESULT_COLUMNS == [
        "message_bytes",
        "num_devices",
        "dtype",
        "topology_tier",
        "Duration(us)",
        "bandwidth_gbps",
    ]


def test_column_constants_match_contract():
    assert comm_result.MESSAGE_BYTES == "message_bytes"
    assert comm_result.NUM_DEVICES == "num_devices"
    assert comm_result.DTYPE == "dtype"
    assert comm_result.TOPOLOGY_TIER == "topology_tier"
    assert comm_result.DURATION_US == "Duration(us)"
    assert comm_result.BANDWIDTH_GBPS == "bandwidth_gbps"
    assert comm_result.AVERAGE_DURATION_US == "Average Duration(us)"
    assert comm_result.DEFAULT_DTYPE == "DT_BF16"


def test_compute_bandwidth_matches_bytes_over_time():
    expected = 1048576 / (100.0 * 1e-6) / 1e9
    assert comm_result.compute_bandwidth_gbps(1048576, 100.0) == pytest.approx(expected)


@pytest.mark.parametrize("duration_us", [0.0, -1.0])
def test_compute_bandwidth_non_positive_duration_is_zero(duration_us):
    assert comm_result.compute_bandwidth_gbps(1024, duration_us) == 0.0


def test_build_result_row_uses_contract_keys_and_order():
    row = comm_result.build_result_row(
        message_bytes=1048576,
        num_devices=16,
        dtype="DT_BF16",
        topology_tier=1,
        duration_us=100.123,
    )
    assert list(row) == comm_result.RESULT_COLUMNS


def test_build_result_row_rounds_duration_and_bandwidth():
    message_bytes = 1048576
    duration_us = 100.123
    row = comm_result.build_result_row(
        message_bytes=message_bytes,
        num_devices=16,
        dtype="DT_BF16",
        topology_tier=1,
        duration_us=duration_us,
    )
    assert row["Duration(us)"] == 100.12
    assert row["bandwidth_gbps"] == round(message_bytes / (duration_us * 1e-6) / 1e9, 2)


def test_build_result_row_zero_duration_has_zero_bandwidth():
    row = comm_result.build_result_row(
        message_bytes=1024,
        num_devices=2,
        dtype="DT_FP16",
        topology_tier=0,
        duration_us=0.0,
    )
    assert row["Duration(us)"] == 0.0
    assert row["bandwidth_gbps"] == 0.0


def test_read_duration_prefers_legacy_average_column():
    row = {"Average Duration(us)": "12.5", "Duration(us)": "99.0"}
    assert comm_result.read_duration_us(row) == 12.5


def test_read_duration_falls_back_to_duration_column():
    assert comm_result.read_duration_us({"Duration(us)": "7.5"}) == 7.5


def test_read_duration_missing_columns_raises_keyerror():
    with pytest.raises(KeyError):
        comm_result.read_duration_us({"other": "1"})


def test_read_duration_non_numeric_raises_valueerror():
    with pytest.raises(ValueError):
        comm_result.read_duration_us({"Duration(us)": "n/a"})


def test_generator_header_matches_canonical_columns():
    assert _generator()._CSV_COLUMNS == list(comm_result.RESULT_COLUMNS)


def test_validator_parses_generated_row():
    row = comm_result.build_result_row(
        message_bytes=1048576,
        num_devices=16,
        dtype="DT_BF16",
        topology_tier=1,
        duration_us=100.0,
    )
    parsed = _validator()._parse_row(row, "all_reduce")
    assert parsed is not None
    assert parsed.message_bytes == 1048576
    assert parsed.num_devices == 16
    assert parsed.topology_tier == 1
    assert parsed.measured_us == pytest.approx(100.0)


def test_validator_accepts_legacy_average_column():
    row = {
        "message_bytes": "1024",
        "num_devices": "2",
        "topology_tier": "1",
        "Average Duration(us)": "5.0",
    }
    parsed = _validator()._parse_row(row, "all_gather")
    assert parsed is not None
    assert parsed.measured_us == pytest.approx(5.0)


def test_validator_rejects_row_without_duration():
    row = {"message_bytes": "1", "num_devices": "1", "topology_tier": "1"}
    assert _validator()._parse_row(row, "all_reduce") is None


def test_validator_counts_zero_duration_row_as_fail():
    """A 0.0-duration row would be consumed as a measured FAIL, which is why
    the producer must skip non-positive durations instead of writing them.
    """
    row = comm_result.build_result_row(
        message_bytes=1048576,
        num_devices=16,
        dtype="DT_BF16",
        topology_tier=1,
        duration_us=0.0,
    )
    parsed = _validator()._parse_row(row, "all_reduce")
    assert parsed is not None
    assert parsed.measured_us == pytest.approx(0.0)
    assert parsed.status(tolerance=2.0) == "FAIL"


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="PYTHONSAFEPATH / python -P requires Python 3.11+",
)
@pytest.mark.parametrize("module_getter", [_generator, _validator])
def test_entry_scripts_help_survives_safepath(module_getter):
    """Entries must display help with PYTHONSAFEPATH=1 / python -P.

    With -P, Python does not auto-inject the script directory into sys.path,
    so the shared module can only be imported through the repository-root
    package path (which the entries insert explicitly).
    """
    script = Path(module_getter().__file__).resolve()
    proc = subprocess.run(
        [sys.executable, "-P", str(script), "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage" in proc.stdout.lower()
