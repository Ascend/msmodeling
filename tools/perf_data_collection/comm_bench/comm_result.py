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

"""Single source of truth for the C9 comm microbenchmark result CSV.

The producer (``generate_comm_microbench``) writes this CSV from several code
paths -- the single-op path, the batched profiler path and the per-message
session path -- while the consumer (``validate_comm_alignment``) reads it back.
Historically each path repeated the column names, the bandwidth formula and the
result-row assembly, so a change to one copy could silently drift from the
others. Keeping the on-disk column contract and the row assembly here makes the
producer/consumer agreement explicit and testable.

The header order below is the on-disk contract (S4.7):

    message_bytes,num_devices,dtype,topology_tier,Duration(us),bandwidth_gbps
"""

from __future__ import annotations

MESSAGE_BYTES = "message_bytes"
NUM_DEVICES = "num_devices"
DTYPE = "dtype"
TOPOLOGY_TIER = "topology_tier"
DURATION_US = "Duration(us)"
BANDWIDTH_GBPS = "bandwidth_gbps"

#: Older alignment CSVs may carry the averaged microbench duration column
#: instead of the comm benchmark's ``Duration(us)`` column.
AVERAGE_DURATION_US = "Average Duration(us)"

#: Result CSV header order written by ``generate_comm_microbench`` (S4.7).
RESULT_COLUMNS = [
    MESSAGE_BYTES,
    NUM_DEVICES,
    DTYPE,
    TOPOLOGY_TIER,
    DURATION_US,
    BANDWIDTH_GBPS,
]

#: Fallback dtype when a ``torch.*`` dtype has no ``DT_*`` mapping.
DEFAULT_DTYPE = "DT_BF16"


def compute_bandwidth_gbps(message_bytes: int, duration_us: float) -> float:
    """Return effective bandwidth in GB/s for one measured communication.

    ``message_bytes`` keeps the per-op convention documented by the producer
    (e.g. one rank's output shard size for reduce_scatter). A non-positive
    duration yields ``0.0`` instead of dividing by zero.
    """
    if duration_us <= 0:
        return 0.0
    return message_bytes / (duration_us * 1e-6) / 1e9


def build_result_row(
    *,
    message_bytes: int,
    num_devices: int,
    dtype: str,
    topology_tier: int,
    duration_us: float,
) -> dict:
    """Build one result row using the on-disk column names and rounding.

    ``duration_us`` and the bandwidth derived from the measured duration are
    both rounded to two decimals, matching every historical writer.
    """
    return {
        MESSAGE_BYTES: message_bytes,
        NUM_DEVICES: num_devices,
        DTYPE: dtype,
        TOPOLOGY_TIER: topology_tier,
        DURATION_US: round(duration_us, 2),
        BANDWIDTH_GBPS: round(compute_bandwidth_gbps(message_bytes, duration_us), 2),
    }


def read_duration_us(row: dict) -> float:
    """Read the measured duration from a comm CSV row.

    Prefers the legacy ``Average Duration(us)`` column when present, otherwise
    falls back to the producer's ``Duration(us)`` column. Raises ``KeyError`` if
    neither column exists and ``ValueError`` if the value is not numeric, which
    is the contract ``validate_comm_alignment`` relies on.
    """
    column = AVERAGE_DURATION_US if AVERAGE_DURATION_US in row else DURATION_US
    return float(row[column])
