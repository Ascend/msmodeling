# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You should not use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
"""Regression tests for merged training memory replays."""

from train_cast.report import replay_device_view
from train_cast.tracker.events import AllocEvent, FreeEvent, PhaseBoundary


def test_residents_and_dynamic_requests_share_allocator_segment():
    mib = 2**20
    allocs = [AllocEvent(1, "test", 5 * mib, "forward", (), "external")]
    frees = [FreeEvent(3, 1, 5 * mib, "backward")]
    report = replay_device_view(allocs, frees, 3, per_group_bytes=[(5 * mib, 5 * mib)])

    assert report.logical_live.peak_bytes == 15 * mib
    assert report.allocator_allocated.peak_bytes == 15 * mib
    assert report.allocator_reserved.peak_bytes == 20 * mib
    assert report.live_at_capture_end["bytes"] == 10 * mib
    assert sum(report.composition_at_logical_peak.values()) == 15 * mib


def test_nested_phase_peak_and_cutoff_share_one_event_stream():
    boundaries = [
        PhaseBoundary(1, "enter", "backward", 1),
        PhaseBoundary(2, "enter", "recompute", 1),
        PhaseBoundary(4, "exit", "recompute", 1),
        PhaseBoundary(6, "exit", "backward", 1),
    ]
    allocs = [
        AllocEvent(3, "test", 100, "recompute", (), "external"),
        AllocEvent(7, "after_cutoff", 4096, "init", (), "external"),
    ]
    frees = [FreeEvent(5, 3, 100, "backward")]
    report = replay_device_view(allocs, frees, 5, phase_boundaries=boundaries)

    assert report.allocator_allocated.peak_bytes == 512
    assert report.logical_live.final_bytes == 0
    for phase in ("backward", "recompute"):
        assert report.logical_live.phase_peaks[phase] == 100
        assert report.allocator_allocated.phase_peaks[phase] == 512
    assert "init" not in report.logical_live.phase_peaks
    assert report.live_at_capture_end["count"] == 0
