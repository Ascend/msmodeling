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

import unittest
from dataclasses import replace

import torch
from tensor_cast.device import TEST_DEVICE
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.op_efficiency import OpEfficiencyProfile
from tensor_cast.runtime import Runtime


class CommAnalyticTestCase(unittest.TestCase):
    def test_all_to_all_excludes_local_chunk_from_network_bytes(self):
        x = torch.randn([16, 8], device="meta", dtype=torch.float16)
        perf_model = AnalyticPerformanceModel(TEST_DEVICE)
        with (
            Runtime(perf_model, TEST_DEVICE) as runtime,
            torch.no_grad(),
        ):
            torch.ops.tensor_cast.all_to_all(
                x,
                [4, 4, 4, 4],
                [4, 4, 4, 4],
                0,
                [0, 1, 2, 3],
            )

        stats = runtime.event_list[0].perf_results["analytic"].statistics
        self.assertEqual(stats["total_bytes_sent"], 192)
        self.assertEqual(stats["total_bytes_received"], 192)
        self.assertEqual(stats["message_size_bytes"], 192)

    def test_all_reduce_uses_configured_latency_floor(self):
        """comm_fixed_latency_s floors a collective below the bandwidth model."""
        x = torch.randn([2, 8], device="meta", dtype=torch.float16)
        floor_s = 500e-6
        floored_device = replace(
            TEST_DEVICE,
            name="TEST_DEVICE_COMM_FLOOR",
            static_cost=replace(TEST_DEVICE.static_cost, comm_fixed_latency_s=floor_s),
        )

        def _all_reduce_time(device_profile):
            perf_model = AnalyticPerformanceModel(device_profile)
            with (
                Runtime(perf_model, device_profile) as runtime,
                torch.no_grad(),
            ):
                torch.ops.tensor_cast.all_reduce(x, 0, [0, 1])
            return runtime.event_list[0].perf_results["analytic"].execution_time_s

        baseline_s = _all_reduce_time(TEST_DEVICE)
        floored_s = _all_reduce_time(floored_device)

        self.assertLess(baseline_s, floor_s)
        self.assertAlmostEqual(floored_s, floor_s, places=9)

    def test_latency_floor_is_skipped_with_communication_override(self):
        """A measured communication override already bills the real collective cost."""
        x = torch.randn([2, 8], device="meta", dtype=torch.float16)
        floor_s = 500e-6
        floored_device = replace(
            TEST_DEVICE,
            name="TEST_DEVICE_COMM_FLOOR_OVERRIDE",
            static_cost=replace(TEST_DEVICE.static_cost, comm_fixed_latency_s=floor_s),
        )
        profile = OpEfficiencyProfile(
            device=TEST_DEVICE.name,
            overrides={"tensor_cast.all_reduce.default": (None, None, 0.5)},
            cells={},
            match="operator",
        )

        def _all_reduce_time(device_profile):
            perf_model = AnalyticPerformanceModel(device_profile, op_efficiency_profile=profile)
            with (
                Runtime(perf_model, device_profile) as runtime,
                torch.no_grad(),
            ):
                torch.ops.tensor_cast.all_reduce(x, 0, [0, 1])
            return runtime.event_list[0].perf_results["analytic"].execution_time_s

        baseline_s = _all_reduce_time(TEST_DEVICE)
        floored_s = _all_reduce_time(floored_device)

        self.assertLess(baseline_s, floor_s)
        self.assertAlmostEqual(floored_s, baseline_s, places=12)
