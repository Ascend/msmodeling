# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2025-2026 Huawei Technologies Co.,Ltd.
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
from functools import partial
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from serving_cast.service.disagg_throughput_optimizer import (
    _format_profiling_sources,
    _profiling_result_kind,
    DisaggThroughputOptimizer,
)
from serving_cast.service.optimizer_summary import (
    EARLY_STOP_TTFT_LIMIT,
    OptimizerSummary,
)
from serving_cast.service.utils import (
    BYTES_TO_GB,
    LengthBin,
    LengthDistribution,
    OptimizerData,
)

from tensor_cast.core.model_runner import ModelRunner
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.device import DeviceProfile
from tests.helpers.model_assets import vendored_model_config_path
from tensor_cast.pipeline_parallel import (
    PipelineProfile,
    PipelineStageProfile,
    PipelineTransferProfile,
)

from .test_common import SimpleArgs


def _simple_length_distribution():
    return LengthDistribution(
        bins=[
            LengthBin(min_tokens=0, max_tokens=500, weight=0.6),
            LengthBin(min_tokens=500, max_tokens=1500, weight=0.4),
        ]
    )


class TestDisaggStrategy(unittest.TestCase):
    def test_profiling_result_kind_distinguishes_interpolation(self):
        self.assertEqual(_profiling_result_kind({}), "analytic")
        self.assertEqual(_profiling_result_kind({"analytic": 1.0}), "analytic")
        self.assertEqual(_profiling_result_kind({"measured": 1.0}), "empirical")
        self.assertEqual(
            _profiling_result_kind({"measured": 0.8, "interpolated": 0.2, "analytic": 0.0}),
            "interpolated",
        )
        self.assertEqual(
            _profiling_result_kind({"measured": 0.8, "interpolated": 0.0, "analytic": 0.2}),
            "hybrid",
        )
        self.assertEqual(
            _profiling_result_kind({"measured": 0.8, "analytic": 0.0, "hybrid": 0.2}),
            "hybrid",
        )

    def test_formats_partial_lookup_latency_as_hybrid(self):
        self.assertEqual(
            _format_profiling_sources({"measured": 0.7, "interpolated": 0.1, "analytic": 0.0, "hybrid": 0.2}),
            "Measured 70.00 | Interpolated 10.00 | Analytic 0.00 | Hybrid 20.00",
        )

    def setUp(self):
        """Set up test fixtures before each test method."""
        self.strategy = DisaggThroughputOptimizer()
        self.args = SimpleArgs()
        self.args.model_id = "Qwen/Qwen3-32B"
        self.args.num_devices = 4

        self.device_profiler = DeviceProfile.all_device_profiles[self.args.device]

        self.user_input = UserInputConfig.from_args(self.args)
        self.model_runner = ModelRunner(self.user_input)
        # Initialize strategy
        self.strategy.initialize(self.model_runner)

    def test_name_attribute(self):
        """Test that name attribute is set correctly"""
        self.assertEqual(self.strategy.name, "disaggregation")

    def test_initialize_method(self):
        """Test initialize method sets up backend correctly"""
        self.assertEqual(self.strategy.model_runner, self.model_runner)
        self.assertEqual(self.strategy.dp, 4)
        self.assertEqual(self.strategy.tp, 1)
        self.assertEqual(self.strategy.pp, 1)

    def test_get_inference_info_decode_mode(self):
        """Test get_inference_info method in decode mode"""
        # data config for decode mode
        optimizer_data = OptimizerData(
            ttft_limits=None,  # Decode mode
            tpot_limits=50,
            batch_size=2,
            input_length=512,
            output_length=128,
            max_batched_tokens=2048,
            serving_cost=0,
            num_mtp_tokens=1,
            mtp_acceptance_rate=[0.9],
        )

        result = self.strategy.get_inference_info(optimizer_data)

        # Verify result is a Summary object
        self.assertIsInstance(result, OptimizerSummary)

        # Verify the summary data frame
        summary_df = result.get_summary_df()
        self.assertIsInstance(summary_df, pd.DataFrame)
        self.assertEqual(len(summary_df), 1)

        # Check key columns
        row = summary_df.iloc[0]
        self.assertEqual(row["model_id"], vendored_model_config_path("Qwen/Qwen3-32B"))
        self.assertEqual(row["input_length"], 512)
        self.assertEqual(row["output_length"], 128)
        self.assertIsNone(row["ttft"])
        self.assertEqual(row["concurrency"], 8)  # batch_size * dp * pp = 2 * 4 * 1 = 8
        self.assertEqual(row["device_name"], "TEST_DEVICE")
        self.assertEqual(row["parallel"], "TP=1 | PP=1 | DP=4 | MTP=1")

    def test_get_inference_info_decode_uses_empirical_latency_when_present(self):
        # Regression guard for profiling mode: the decode/single-chunk path must
        # read the "empirical" key and not crash when "analytic" is absent.
        optimizer_data = OptimizerData(
            ttft_limits=None,
            tpot_limits=50,
            batch_size=2,
            input_length=512,
            output_length=128,
            max_batched_tokens=2048,
            serving_cost=3,
            num_mtp_tokens=0,
            mtp_acceptance_rate=[],
        )

        def fake_forward(
            concurrency,
            optimizer_data,
            is_decode,
            *,
            query_len=None,
            seq_len=None,
            forward_image=None,
            image_tokens_included=False,
        ):
            class DummyMetrics:
                execution_time_s = {"empirical": 0.002}
                device_memory_available_gb = 1.0
                breakdowns = {}
                profiling_source_times_s = {
                    "measured": 0.0014,
                    "interpolated": 0.0002,
                    "analytic": 0.0004,
                }
                profiling_miss_reasons = {
                    "outside_axis_boundary": 75,
                    "generic_compute_no_compatible_regime": 3,
                }

            return DummyMetrics()

        with patch.object(self.strategy, "_get_forward_info", side_effect=fake_forward):
            result = self.strategy.get_inference_info(optimizer_data)

        row = result.get_summary_df().iloc[0]
        # latency_ms = empirical (0.002 s -> 2 ms) + serving_cost (3) = 5 ms
        self.assertEqual(row["tpot"], 5.0)
        self.assertEqual(row["profiling_sources"], "Measured 70.00 | Interpolated 10.00 | Analytic 20.00")
        self.assertEqual(row["profiling_source_scope"], "modeled_forward_lookup_latency")
        self.assertEqual(row["profiling_result"], "hybrid")
        self.assertEqual(
            row["profiling_misses"],
            "outside_axis_boundary x75 | generic_compute_no_compatible_regime x3",
        )

    def test_get_inference_info_prefill_mode(self):
        """Test get_inference_info method in prefill mode"""
        # Mock data config for prefill mode
        optimizer_data = OptimizerData(
            ttft_limits=1000,
            tpot_limits=None,
            batch_size=5,
            input_length=1024,
            output_length=50,
            max_batched_tokens=2048,
            serving_cost=0,
        )

        result = self.strategy.get_inference_info(optimizer_data)
        # Verify result is a Summary object
        self.assertIsInstance(result, OptimizerSummary)

        # Check key columns
        summary_df = result.get_summary_df()
        row = summary_df.iloc[0]
        self.assertEqual(row["model_id"], vendored_model_config_path("Qwen/Qwen3-32B"))
        self.assertEqual(row["input_length"], 1024)
        self.assertEqual(row["output_length"], 50)
        self.assertIsNone(row["tpot"])

    def test_unbounded_prefill_models_full_concurrency_without_waves(self):
        optimizer_data = OptimizerData(
            ttft_limits=1000,
            tpot_limits=None,
            batch_size=8,
            input_length=1024,
            output_length=16,
            max_batched_tokens=None,
            serving_cost=0,
        )
        captured_calls = []

        def fake_forward(
            concurrency,
            optimizer_data,
            is_decode,
            *,
            query_len=None,
            seq_len=None,
            forward_image=None,
            image_tokens_included=False,
        ):
            captured_calls.append((concurrency, is_decode, query_len, seq_len))
            return Mock(
                execution_time_s={"analytic": 0.001},
                device_memory_available_gb=1.0,
                breakdowns={},
                total_device_memory_gb=64.0,
                model_weight_size_gb=20.0,
                kv_cache_size_gb=4.0,
                model_activation_size_gb=1.0,
                reserved_memory_gb=10.0,
            )

        with patch.object(self.strategy, "_get_forward_info", side_effect=fake_forward):
            result = self.strategy.get_inference_info(optimizer_data)

        self.assertEqual(captured_calls, [(32, False, None, None)])
        self.assertEqual(result.get_summary_df().iloc[0]["prefill_num_chunks"], 1)

    def test_run_skips_automatic_budget_when_disagg_budget_is_omitted(self):
        optimizer_data = OptimizerData(
            ttft_limits=1000,
            input_length=1024,
            output_length=16,
            max_batched_tokens=None,
        )

        with (
            patch.object(self.strategy, "_run_once", return_value="full-forward") as run_once,
            patch.object(
                self.strategy,
                "_run_with_auto_max_batched_tokens",
            ) as auto_budget,
        ):
            result = self.strategy.run(optimizer_data, [1, 8])

        self.assertEqual(result, "full-forward")
        run_once.assert_called_once_with(optimizer_data, [1, 8])
        auto_budget.assert_not_called()

    def test_run_keeps_automatic_budget_for_decode_without_budget(self):
        optimizer_data = OptimizerData(
            ttft_limits=None,
            tpot_limits=50,
            input_length=1024,
            output_length=16,
            max_batched_tokens=None,
        )

        with (
            patch.object(self.strategy, "_run_once") as run_once,
            patch.object(
                self.strategy,
                "_run_with_auto_max_batched_tokens",
                return_value="auto-budget",
            ) as auto_budget,
        ):
            result = self.strategy.run(optimizer_data, [1, 8])

        self.assertEqual(result, "auto-budget")
        run_once.assert_not_called()
        auto_budget.assert_called_once_with(optimizer_data, [1, 8])

    def test_chunked_prefill_splits_each_chunk_into_per_dp_token_budget_waves(self):
        optimizer_data = OptimizerData(
            ttft_limits=1000,
            tpot_limits=None,
            batch_size=1,
            input_length=10,
            output_length=16,
            max_batched_tokens=4,
            serving_cost=2,
        )
        captured_calls = []

        def fake_forward(
            concurrency,
            optimizer_data,
            is_decode,
            *,
            query_len=None,
            seq_len=None,
            forward_image=None,
            image_tokens_included=False,
        ):
            captured_calls.append((concurrency, query_len, seq_len))

            class DummyMetrics:
                execution_time_s = {"analytic": 0.001}
                total_device_memory_gb = 64.0
                model_weight_size_gb = 20.0
                kv_cache_size_gb = 4.0
                model_activation_size_gb = 1.0
                reserved_memory_gb = 10.0
                device_memory_available_gb = 1.0
                breakdowns = {
                    "stage": {
                        "first": float(len(captured_calls)),
                        "second": float(10 - len(captured_calls)),
                    }
                }
                profiling_source_times_s = {
                    "measured": 0.0008,
                    "interpolated": 0.0,
                    "analytic": 0.0002,
                }
                profiling_miss_reasons = {"outside_axis_boundary": 1}

            return DummyMetrics()

        with patch.object(self.strategy, "_get_forward_info", side_effect=fake_forward):
            result = self.strategy.get_inference_info(optimizer_data)

        row = result.get_summary_df().iloc[0]
        self.assertEqual(
            captured_calls,
            [
                (4, 4, 4),
                (4, 4, 8),
                (4, 2, 10),
            ],
        )
        self.assertTrue(
            all(
                concurrency * query_len <= optimizer_data.max_batched_tokens * self.strategy.dp
                for concurrency, query_len, _ in captured_calls
            )
        )
        self.assertEqual(row["prefill_num_chunks"], 3)
        # Each chunk fits in a single wave (concurrency=4, wave_size=4),
        # so TTFT equals the final chunk's completion time.
        self.assertEqual(row["ttft"], 5.0)
        self.assertEqual(row["prefill_phase_makespan_ms"], 5.0)
        self.assertEqual(row["token/s"], 8000.0)
        self.assertEqual(row["percentage_breakdowns"], "Mem 20.00 | Comm 80.00 | Cube 0.00 | Vec 0.00")
        self.assertEqual(row["profiling_sources"], "Measured 80.00 | Interpolated 0.00 | Analytic 20.00")
        self.assertEqual(row["profiling_result"], "hybrid")
        self.assertEqual(row["profiling_misses"], "outside_axis_boundary x3")

    def test_chunked_prefill_counts_image_budget_once_per_request(self):
        # Review round 3 (zhangzhenyu P1), fixed-length disagg path: the
        # chunk plan already contains the 51-token image budget, so each
        # wave's forward query stays at the planned chunk length ([512, 512,
        # 27] — the old behavior re-added 51 on every chunk, [563, 563, 78]),
        # every chunk key declares image_tokens_included, and only the first
        # chunk's wave carries the image forward inputs (the vision tower
        # runs once per request).
        optimizer_data = OptimizerData(
            ttft_limits=1000,
            tpot_limits=None,
            batch_size=1,
            input_length=1000,
            output_length=16,
            max_batched_tokens=512,
            serving_cost=2,
            image_batch_size=1,
            image_height=224,
            image_width=224,
        )
        captured_calls = []

        def fake_forward(
            concurrency,
            optimizer_data,
            is_decode,
            *,
            query_len=None,
            seq_len=None,
            forward_image=None,
            image_tokens_included=False,
        ):
            captured_calls.append((concurrency, query_len, seq_len, forward_image, image_tokens_included))

            class DummyMetrics:
                execution_time_s = {"analytic": 0.001}
                total_device_memory_gb = 64.0
                model_weight_size_gb = 20.0
                kv_cache_size_gb = 4.0
                model_activation_size_gb = 1.0
                reserved_memory_gb = 10.0
                device_memory_available_gb = 1.0
                breakdowns = {}

            return DummyMetrics()

        with (
            patch.object(self.strategy, "_image_tokens_per_request", return_value=51),
            patch.object(self.strategy, "_get_forward_info", side_effect=fake_forward),
        ):
            result = self.strategy.get_inference_info(optimizer_data)

        # Three chunks, each fitting one wave: query lengths never exceed the
        # 512 budget and sum to 1051 (text 1000 + the image budget once).
        self.assertEqual([call[1] for call in captured_calls], [512, 512, 27])
        self.assertEqual(sum(call[1] for call in captured_calls), 1051)
        self.assertTrue(all(call[1] <= optimizer_data.max_batched_tokens for call in captured_calls))
        # All chunk rows declare the length contract.
        self.assertTrue(all(call[4] for call in captured_calls))
        # The image forward inputs reach only the first chunk's wave.
        self.assertEqual(captured_calls[0][3], (1, 224, 224))
        self.assertEqual(captured_calls[1][3], (None, None, None))
        self.assertEqual(captured_calls[2][3], (None, None, None))
        row = result.get_summary_df().iloc[0]
        self.assertEqual(row["prefill_num_chunks"], 3)
        self.assertAlmostEqual(
            row["token/s"], 1051 * row["concurrency"] * 1000 / row["prefill_phase_makespan_ms"], places=3
        )

    def test_chunked_prefill_ttft_reports_request_weighted_drain_average(self):
        """Multi-wave chunked prefill reports the request-weighted drain average as TTFT.

        The whole candidate batch is modeled as arriving together, so requests
        completed by later waves queue behind earlier ones: each final-chunk
        wave's requests observe the cumulative latency of this and all
        preceding waves (serving_cost included). TTFT therefore grows with
        concurrency, which is what --ttft-limit prunes on (issue #561).
        """
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=3,
            input_length=10,
            output_length=16,
            max_batched_tokens=4,
            serving_cost=2,
        )
        captured_calls = []

        def fake_forward(
            concurrency,
            optimizer_data,
            is_decode,
            *,
            query_len=None,
            seq_len=None,
            forward_image=None,
            image_tokens_included=False,
        ):
            captured_calls.append((concurrency, query_len, seq_len))

            class DummyMetrics:
                # Latency varies with the chunk's query_len: 5ms for query 4, 3ms for query 2.
                execution_time_s = {"analytic": 0.001 + 0.001 * (query_len or 0)}
                device_memory_available_gb = 1.0
                breakdowns = {}

            return DummyMetrics()

        with patch.object(self.strategy, "_get_forward_info", side_effect=fake_forward):
            result = self.strategy.get_inference_info(optimizer_data)

        row = result.get_summary_df().iloc[0]
        # dp=4, concurrency=12, chunks (4,4) (4,8) (2,10): chunks 0-1 have
        # wave_size=4 -> three 4-request waves each; the final chunk (query 2)
        # has wave_size=8 -> waves of 8+4. The 8 requests of the first final
        # chunk wave complete at serving(2)+5+5+5+5+5+5+3=35ms, the remaining 4
        # at 38ms: TTFT = (8*35 + 4*38) / 12 = 36.0.
        self.assertEqual(row["ttft"], 36.0)
        self.assertEqual(row["prefill_phase_makespan_ms"], 38.0)
        self.assertAlmostEqual(row["token/s"], 12 * 10 / 0.038, places=3)
        self.assertAlmostEqual(row["token/s/device"], 3 * 10 / 0.038, places=3)
        self.assertEqual(row["prefill_num_chunks"], 3)
        # Waves reuse the latency record of their chunk's first wave: one unique
        # forward per distinct (wave_concurrency, query_len, seq_len) shape.
        self.assertEqual(
            captured_calls,
            [(4, 4, 4), (4, 4, 8), (8, 2, 10), (4, 2, 10)],
        )

    def test_ttft_limit_early_stop_fires_on_queued_drain_average(self):
        """--ttft-limit prunes on the queued TTFT, which grows with concurrency.

        Issue #561: a TTFT that stays flat in concurrency can never bound the
        concurrency search — the exponential search then burns every doubling
        iteration and the reported concurrency reaches millions. The early stop
        must therefore evaluate the request-weighted drain average (36.0 here),
        not any per-wave first-cohort value (15.0 here).
        """
        optimizer_data = OptimizerData(
            # 15.0 (first-cohort chain) < 20 < 36.0 (drain average): only the
            # queued view exceeds the limit.
            ttft_limits=20,
            tpot_limits=None,
            batch_size=3,
            input_length=10,
            output_length=16,
            max_batched_tokens=4,
            serving_cost=2,
        )

        def fake_forward(
            concurrency,
            optimizer_data,
            is_decode,
            *,
            query_len=None,
            seq_len=None,
            forward_image=None,
            image_tokens_included=False,
        ):
            class DummyMetrics:
                # Same latency profile as the drain-average test: 5ms for
                # query 4, 3ms for query 2.
                execution_time_s = {"analytic": 0.001 + 0.001 * (query_len or 0)}
                device_memory_available_gb = 1.0
                breakdowns = {}

            return DummyMetrics()

        with patch.object(self.strategy, "_get_forward_info", side_effect=fake_forward):
            result = self.strategy.get_inference_info(optimizer_data)

        self.assertTrue(result.check_early_stop_flag())
        self.assertEqual(result.get_early_stop_reason(), EARLY_STOP_TTFT_LIMIT)
        self.assertEqual(result.get_summary_df().iloc[0]["ttft"], 36.0)

    def test_ttft_limit_bounds_concurrency_search(self):
        """The exponential concurrency search terminates inside the TTFT SLO.

        Issue #561: with a TTFT flat in concurrency the early stop never fires,
        the exponential search burns every doubling iteration and the reported
        concurrency reaches millions. With the request-weighted drain average
        the search stops at the largest batch whose queued TTFT fits the limit.
        """
        optimizer_data = OptimizerData(
            # ttft(batch) grows ~linearly: b1=15, b2=25, b3=36 -> limit 30
            # admits batch<=2 (concurrency 8) and rejects batch>=3.
            ttft_limits=30,
            tpot_limits=None,
            batch_size=1,
            input_length=10,
            output_length=16,
            max_batched_tokens=4,
            serving_cost=2,
        )

        def fake_forward(
            concurrency,
            optimizer_data,
            is_decode,
            *,
            query_len=None,
            seq_len=None,
            forward_image=None,
            image_tokens_included=False,
        ):
            class DummyMetrics:
                execution_time_s = {"analytic": 0.001 + 0.001 * (query_len or 0)}
                device_memory_available_gb = 1.0
                breakdowns = {}

            return DummyMetrics()

        with patch.object(self.strategy, "_get_forward_info", side_effect=fake_forward):
            result = self.strategy.run(optimizer_data, [])

        self.assertIsNotNone(result)
        summary_df = result.get_summary_df()
        self.assertFalse(summary_df.empty)
        # Without the drain-average TTFT the search would collect every batch up
        # to DEFAULT_MAX_BATCH_SIZE doublings (concurrency 2048 at batch 512).
        self.assertLessEqual(int(summary_df["concurrency"].max()), 8)
        self.assertTrue((summary_df["ttft"] <= 30).all())

    def test_chunked_prefill_passes_prefill_phase_to_every_forward(self):
        optimizer_data = OptimizerData(
            ttft_limits=1000,
            tpot_limits=None,
            batch_size=1,
            input_length=8192,
            output_length=1,
            max_batched_tokens=4096,
            serving_cost=0,
        )
        captured_requests = []

        def fake_run_inference(requests, generate_inputs_func=None):
            captured_requests.extend(requests)
            return Mock(
                execution_time_s={"analytic": 0.001},
                device_memory_available_gb=1.0,
                breakdowns={},
            )

        with patch.object(self.strategy.model_runner, "run_inference", side_effect=fake_run_inference):
            self.strategy.get_inference_info(optimizer_data)

        self.assertEqual(
            [
                (request.query_len, request.seq_len, request.is_decode, request.concurrency)
                for request in captured_requests
            ],
            [
                (4096, 4096, False, 4),
                (4096, 8192, False, 4),
            ],
        )

    def test_single_chunk_prefill_uses_the_token_budget_on_every_dp_replica(self):
        optimizer_data = OptimizerData(
            ttft_limits=1000,
            tpot_limits=None,
            batch_size=1,
            input_length=4,
            output_length=16,
            max_batched_tokens=8,
            serving_cost=0,
        )
        captured_calls = []

        def fake_forward(
            concurrency,
            optimizer_data,
            is_decode,
            *,
            query_len=None,
            seq_len=None,
            forward_image=None,
            image_tokens_included=False,
        ):
            captured_calls.append((concurrency, query_len, seq_len))

            class DummyMetrics:
                execution_time_s = {"analytic": 0.001}
                total_device_memory_gb = 64.0
                model_weight_size_gb = 20.0
                kv_cache_size_gb = 4.0
                model_activation_size_gb = 1.0
                reserved_memory_gb = 10.0
                device_memory_available_gb = 1.0
                breakdowns = {}

            return DummyMetrics()

        with patch.object(self.strategy, "_get_forward_info", side_effect=fake_forward):
            result = self.strategy.get_inference_info(optimizer_data)

        row = result.get_summary_df().iloc[0]
        self.assertEqual(captured_calls, [(4, None, None)])
        self.assertEqual(row["prefill_num_chunks"], 1)
        # Restore the TTFT assertion: the single forward's latency is
        # _select_latency_s({"analytic": 0.001}) * 1000 + serving_cost(0) = 1.0 ms.
        self.assertEqual(row["ttft"], 1.0)

    def test_chunked_prefill_stops_when_any_record_memory_is_negative(self):
        optimizer_data = OptimizerData(
            ttft_limits=1000,
            tpot_limits=None,
            batch_size=1,
            input_length=10,
            output_length=16,
            max_batched_tokens=4,
            serving_cost=2,
        )
        captured_calls = []

        def fake_forward(
            concurrency,
            optimizer_data,
            is_decode,
            *,
            query_len=None,
            seq_len=None,
            forward_image=None,
            image_tokens_included=False,
        ):
            captured_calls.append((concurrency, query_len, seq_len))
            if seq_len == 10:
                raise AssertionError("chunk after negative memory should not be computed")

            class DummyMetrics:
                execution_time_s = {"analytic": 0.001}
                device_memory_available_gb = -1.0 if seq_len == 8 else 1.0
                breakdowns = {}

            return DummyMetrics()

        with patch.object(self.strategy, "_get_forward_info", side_effect=fake_forward):
            result = self.strategy.get_inference_info(optimizer_data)

        row = result.get_summary_df().iloc[0]
        self.assertEqual(captured_calls, [(4, 4, 4), (4, 4, 8)])
        self.assertTrue(result.check_early_stop_flag())
        self.assertLess(row["ttft"], 12.0)
        self.assertEqual(row["token/s"], 0.0)
        self.assertEqual(row["token/s/device"], 0.0)

    def test_prefix_cache_changes_prefill_shape_but_not_decode_shape(self):
        optimizer_data = OptimizerData(
            batch_size=2,
            input_length=200,
            output_length=32,
            max_batched_tokens=2048,
            prefix_cache_hit_rate=0.5,
            serving_cost=0,
            num_mtp_tokens=0,
            mtp_acceptance_rate=[],
        )

        captured = []

        def fake_forward(concurrency, optimizer_data, is_decode):
            captured.append((is_decode, optimizer_data.get_effective_input_length(is_decode)))

            class DummyMetrics:
                total_device_memory_gb = 64.0
                model_weight_size_gb = 20.0
                kv_cache_size_gb = 4.0
                model_activation_size_gb = 1.0
                reserved_memory_gb = 10.0
                execution_time_s = {"analytic": 0.001}
                device_memory_available_gb = 1.0
                breakdowns = {}

            return DummyMetrics()

        with patch.object(self.strategy, "_get_forward_info", side_effect=fake_forward):
            optimizer_data.ttft_limits = 1000
            optimizer_data.tpot_limits = None
            self.strategy.get_inference_info(optimizer_data)
            optimizer_data.ttft_limits = None
            optimizer_data.tpot_limits = 1000
            self.strategy.get_inference_info(optimizer_data)

        self.assertEqual(captured[0], (False, 100))
        self.assertEqual(captured[1], (True, 200))

    def test_get_inference_info_prefill_acc_search_records_search_info(self):
        optimizer_data = OptimizerData(
            ttft_limits=1000,
            tpot_limits=None,
            batch_size=16,
            input_length=100,
            output_length=10,
            max_batched_tokens=8192,
            serving_cost=0,
            concurrency_search_strategy="linear_exponential",
        )

        class DummyMetrics:
            total_device_memory_gb = 64.0
            model_weight_size_gb = 20.0
            kv_cache_size_gb = 4.0
            model_activation_size_gb = 1.0
            reserved_memory_gb = 10.0
            execution_time_s = {"analytic": 0.005}
            device_memory_available_gb = 2.0
            breakdowns = {}

        self.strategy.model_runner.total_device_memory_gb = 64.0
        self.strategy.model_runner.model_weight_size_gb = 20.0
        self.strategy.model_runner.user_input.reserved_memory_gb = 10.0

        captured = []

        def fake_forward(concurrency, optimizer_data, is_decode):
            captured.append((concurrency, is_decode))
            return DummyMetrics()

        with patch.object(self.strategy, "_get_forward_info", side_effect=fake_forward):
            result = self.strategy.get_inference_info(optimizer_data)

        search_info = result.get_search_info()
        self.assertEqual(captured, [(64, False)])
        self.assertAlmostEqual(search_info["per_request_memory_gb"], 2.0)
        self.assertEqual(search_info["device_memory_available_gb"], 2.0)
        self.assertEqual(search_info["ttft"], 5.0)
        self.assertIsNone(search_info["tpot"])

    def test_get_inference_info_decode_acc_search_records_search_info(self):
        optimizer_data = OptimizerData(
            ttft_limits=None,
            tpot_limits=100,
            batch_size=16,
            input_length=100,
            output_length=10,
            serving_cost=0,
            num_mtp_tokens=2,
            mtp_acceptance_rate=[0.5, 0.3],
            concurrency_search_strategy="linear_exponential",
        )

        class DummyMetrics:
            total_device_memory_gb = 64.0
            model_weight_size_gb = 20.0
            kv_cache_size_gb = 4.0
            model_activation_size_gb = 1.0
            reserved_memory_gb = 10.0
            execution_time_s = {"analytic": 0.009}
            device_memory_available_gb = 2.0
            breakdowns = {}

        self.strategy.model_runner.total_device_memory_gb = 64.0
        self.strategy.model_runner.model_weight_size_gb = 20.0
        self.strategy.model_runner.user_input.reserved_memory_gb = 10.0

        captured = []

        def fake_forward(concurrency, optimizer_data, is_decode):
            captured.append((concurrency, is_decode))
            return DummyMetrics()

        with patch.object(self.strategy, "_get_forward_info", side_effect=fake_forward):
            result = self.strategy.get_inference_info(optimizer_data)

        search_info = result.get_search_info()
        self.assertEqual(captured, [(64, True)])
        self.assertAlmostEqual(search_info["per_request_memory_gb"], 2.0)
        self.assertEqual(search_info["device_memory_available_gb"], 2.0)
        self.assertIsNone(search_info["ttft"])
        self.assertAlmostEqual(search_info["tpot"], 5.0)


class TestDisaggStrategyHermetic(unittest.TestCase):
    def test_decode_only_summary_hides_prefill_distribution_metadata(self):
        strategy = DisaggThroughputOptimizer()
        strategy.dp = 4
        strategy.tp = 1
        strategy.pp = 1
        strategy.is_moe_model = False
        strategy.num_mtp_tokens = 0
        strategy.model_runner = Mock()
        strategy.model_runner.user_input.device = "TEST_DEVICE"
        strategy.model_runner.user_input.model_id = "test-model"
        strategy.model_runner.user_input.quantize_linear_action = "DISABLED"
        strategy.model_runner.user_input.quantize_attention_action = "DISABLED"
        strategy.model_runner.model.model_config.parallel_config = Mock(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=4,
            decode_context_parallel_size=1,
        )

        optimizer_data = OptimizerData(
            ttft_limits=None,
            tpot_limits=50.0,
            batch_size=2,
            input_length=512,
            output_length=128,
            serving_cost=0,
            num_mtp_tokens=0,
            mtp_acceptance_rate=[],
        )

        class DummyMetrics:
            execution_time_s = {"analytic": 0.004}
            device_memory_available_gb = 1.0
            breakdowns = {}

        with patch.object(strategy, "_get_forward_info", return_value=DummyMetrics()):
            result = strategy.get_inference_info(optimizer_data)

        row = result.get_summary_df().iloc[0]
        self.assertIsNone(row["ttft"])
        self.assertIsNone(row.get("input_length_mode"))
        self.assertIsNotNone(row["tpot"])

    def test_distribution_prefill_path_keeps_input_length_empty_in_base_row(self):
        strategy = DisaggThroughputOptimizer()
        strategy.dp = 4
        strategy.tp = 1
        strategy.pp = 1
        strategy.is_moe_model = False
        strategy.num_mtp_tokens = 0
        strategy.model_runner = Mock()
        strategy.model_runner.user_input.device = "TEST_DEVICE"
        strategy.model_runner.user_input.model_id = "test-model"
        strategy.model_runner.user_input.quantize_linear_action = "DISABLED"
        strategy.model_runner.user_input.quantize_attention_action = "DISABLED"
        strategy.model_runner.model.model_config.parallel_config = Mock(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=4,
            decode_context_parallel_size=1,
        )

        optimizer_data = OptimizerData(
            ttft_limits=1000,
            tpot_limits=None,
            batch_size=5,
            length_distribution=_simple_length_distribution(),
            output_length=50,
            serving_cost=0,
            max_batched_tokens=8192,
        )

        batch_result = Mock(
            execution_time_s={"analytic": 0.001},
            device_memory_available_gb=1.0,
            breakdowns={},
        )
        composition_rows = [
            {
                "num_input_tokens": 250,
                "query_len": 250,
                "request_ratio": 0.6,
                "samples": 3,
            },
            {
                "num_input_tokens": 1000,
                "query_len": 1000,
                "request_ratio": 0.4,
                "samples": 2,
            },
        ]

        with patch.object(
            strategy,
            "_get_batched_forward_info",
            return_value=([(batch_result, 5)], composition_rows),
        ):
            result = strategy.get_inference_info(optimizer_data)

        row = result.get_summary_df().iloc[0]
        self.assertTrue(pd.isna(row["input_length"]))
        self.assertIsNone(row["tpot"])

    def test_distribution_early_stop_uses_aggregated_ttft_not_p95(self):
        strategy = DisaggThroughputOptimizer()
        strategy.dp = 4
        strategy.tp = 1
        strategy.pp = 1
        strategy.is_moe_model = False
        strategy.num_mtp_tokens = 0
        strategy.model_runner = Mock()
        strategy.model_runner.user_input.device = "TEST_DEVICE"
        strategy.model_runner.user_input.model_id = "test-model"
        strategy.model_runner.user_input.quantize_linear_action = "DISABLED"
        strategy.model_runner.user_input.quantize_attention_action = "DISABLED"
        strategy.model_runner.model.model_config.parallel_config = Mock(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=4,
            decode_context_parallel_size=1,
        )

        optimizer_data = OptimizerData(
            ttft_limits=130.0,
            tpot_limits=None,
            batch_size=5,
            length_distribution=_simple_length_distribution(),
            output_length=50,
            serving_cost=7,
            max_batched_tokens=8192,
        )
        composition_rows = [
            {
                "num_input_tokens": 250,
                "query_len": 250,
                "request_ratio": 0.6,
                "samples": 3,
            },
            {
                "num_input_tokens": 1000,
                "query_len": 1000,
                "request_ratio": 0.4,
                "samples": 2,
            },
        ]

        with (
            patch.object(
                strategy,
                "_get_batched_forward_info",
                return_value=(
                    [
                        (
                            Mock(
                                execution_time_s={"analytic": 0.123},
                                device_memory_available_gb=2.0,
                                breakdowns={"prefill": {"Mem": 1.0}},
                            ),
                            5,
                        )
                    ],
                    composition_rows,
                ),
            ),
            patch.object(strategy, "_get_forward_info") as mock_forward,
        ):
            result = strategy.get_inference_info(optimizer_data)

        mock_forward.assert_not_called()
        self.assertFalse(result.check_early_stop_flag())

    def test_distribution_prefill_throughput_uses_global_tokens_instead_of_per_rank_tokens(
        self,
    ):
        strategy = DisaggThroughputOptimizer()
        strategy.dp = 4
        strategy.tp = 1
        strategy.pp = 1
        strategy.is_moe_model = False
        strategy.num_mtp_tokens = 0
        strategy.model_runner = Mock()
        strategy.model_runner.user_input.device = "TEST_DEVICE"
        strategy.model_runner.user_input.model_id = "test-model"
        strategy.model_runner.user_input.quantize_linear_action = "DISABLED"
        strategy.model_runner.user_input.quantize_attention_action = "DISABLED"
        strategy.model_runner.model.model_config.parallel_config = Mock(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=4,
            decode_context_parallel_size=1,
        )

        optimizer_data = OptimizerData(
            ttft_limits=1000,
            tpot_limits=None,
            batch_size=5,
            length_distribution=_simple_length_distribution(),
            output_length=50,
            serving_cost=0,
            max_batched_tokens=8192,
        )

        batch_result = Mock(
            execution_time_s={"analytic": 0.001},
            device_memory_available_gb=1.0,
            breakdowns={},
        )
        composition_rows = [
            {
                "num_input_tokens": 250,
                "query_len": 250,
                "request_ratio": 0.6,
                "samples": 3,
            },
            {
                "num_input_tokens": 1000,
                "query_len": 1000,
                "request_ratio": 0.4,
                "samples": 2,
            },
        ]

        with patch.object(
            strategy,
            "_get_batched_forward_info",
            return_value=([(batch_result, 5)], composition_rows),
        ):
            result = strategy.get_inference_info(optimizer_data)

        row = result.get_summary_df().iloc[0]
        self.assertEqual(row["concurrency"], 20)
        self.assertEqual(row["token/s"], 11000000.0)

    def test_distribution_chunked_prefill_uses_request_weighted_ttft(self):
        strategy = DisaggThroughputOptimizer()
        strategy.dp = 4
        strategy.tp = 1
        strategy.pp = 1
        strategy.is_moe_model = False
        strategy.num_mtp_tokens = 0
        strategy.model_runner = Mock()
        strategy.model_runner.user_input.device = "TEST_DEVICE"
        strategy.model_runner.user_input.model_id = "test-model"
        strategy.model_runner.user_input.quantize_linear_action = "DISABLED"
        strategy.model_runner.user_input.quantize_attention_action = "DISABLED"
        strategy.model_runner.model.model_config.parallel_config = Mock(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=4,
            decode_context_parallel_size=1,
        )

        optimizer_data = OptimizerData(
            ttft_limits=1000,
            tpot_limits=None,
            batch_size=5,
            length_distribution=_simple_length_distribution(),
            output_length=50,
            serving_cost=7,
            max_batched_tokens=200,
        )
        composition_rows = [
            {
                "num_input_tokens": 250,
                "query_len": 250,
                "request_ratio": 0.6,
                "samples": 3,
            },
            {
                "num_input_tokens": 1000,
                "query_len": 1000,
                "request_ratio": 0.4,
                "samples": 2,
            },
        ]
        first_chunk = Mock(
            execution_time_s={"analytic": 0.010},
            device_memory_available_gb=3.0,
            breakdowns={"prefill": {"Cube": 3.0, "Mem": 1.0}},
        )
        second_chunk = Mock(
            execution_time_s={"analytic": 0.020},
            device_memory_available_gb=2.0,
            breakdowns={"prefill": {"Cube": 1.0, "Mem": 1.0}},
        )

        with patch.object(
            strategy,
            "_get_batched_forward_info",
            return_value=([(first_chunk, 3), (second_chunk, 2)], composition_rows),
        ) as mock_get_batched:
            result = strategy.get_inference_info(optimizer_data)

        chunk_plan = mock_get_batched.call_args.args[2]
        self.assertGreater(len(chunk_plan), 1)
        row = result.get_summary_df().iloc[0]
        # Model-only completion times are 10 ms and 30 ms; serving cost is added once.
        self.assertEqual(row["ttft"], 25.0)
        self.assertEqual(row["prefill_phase_makespan_ms"], 37.0)
        # All 11,000 input tokens finish after both chunks and one serving overhead.
        self.assertAlmostEqual(row["token/s"], 11000 / 0.037, places=3)
        self.assertEqual(row["avail_GB"], 2.0)


def _pp_stage_profile(
    stage_id: int,
    *,
    compute_s: float,
    comm_s: float,
    payload_bytes: int = 4096,
    weight_bytes: int = 1_000,
    runtime_peak_bytes: int = 2_000,
    kv_cache_bytes: int = 0,
) -> PipelineStageProfile:
    return PipelineStageProfile(
        stage_id=stage_id,
        layer_start=stage_id,
        layer_end=stage_id + 1,
        compute_time_s_by_model={"analytic": compute_s},
        outgoing_comm_time_s_by_model={"analytic": comm_s},
        weight_bytes=weight_bytes,
        activation_bytes=0,
        kv_cache_bytes=kv_cache_bytes,
        kv_cache_per_token_bytes=0.0,
        indexer_cache_bytes=0,
        indexer_cache_per_token_bytes=0.0,
        runtime_peak_bytes=runtime_peak_bytes,
        outgoing_payload_bytes=payload_bytes if comm_s > 0 else 0,
    )


def _pp_profile(
    compute_times: tuple[float, ...],
    *,
    comm_times: tuple[float, ...] | None = None,
    payload_bytes: int = 4096,
    weight_bytes: int = 1_000,
    runtime_peak_bytes: int = 2_000,
    kv_cache_bytes: int = 0,
    include_transfers: bool = True,
) -> PipelineProfile:
    if comm_times is None:
        comm_times = (0.0,) * (len(compute_times) - 1)
    stages = tuple(
        _pp_stage_profile(
            stage_id,
            compute_s=compute,
            comm_s=comm_times[stage_id] if stage_id < len(comm_times) else 0.0,
            payload_bytes=payload_bytes,
            weight_bytes=weight_bytes,
            runtime_peak_bytes=runtime_peak_bytes,
            kv_cache_bytes=kv_cache_bytes,
        )
        for stage_id, compute in enumerate(compute_times)
    )
    transfers = (
        tuple(
            PipelineTransferProfile(
                source_stage_id=i,
                target_stage_id=i + 1,
                payload_bytes=payload_bytes,
                time_s_by_model={"analytic": comm_times[i]},
                bandwidth_bytes_ps=1.0e9,
                latency_s=0.0,
            )
            for i in range(len(comm_times))
        )
        if include_transfers
        else ()
    )
    return PipelineProfile(
        pp_size=len(compute_times),
        layer_partition=tuple(1 for _ in compute_times),
        stages=stages,
        transfers=transfers,
    )


class _PPMetrics:
    def __init__(
        self,
        profile: PipelineProfile,
        *,
        execution_time_s=None,
        device_memory_available_gb=10.0,
        profiling_source_times_s=None,
        profiling_miss_reasons=None,
    ):
        self.pipeline_profile = profile
        self.execution_time_s = execution_time_s or {"analytic": 0.0}
        self.device_memory_available_gb = device_memory_available_gb
        self.breakdowns = {}
        self.profiling_source_times_s = profiling_source_times_s or {}
        self.profiling_miss_reasons = profiling_miss_reasons or {}


def _make_pp_strategy(
    strategy_type,
    *,
    dp: int,
    pp: int,
    tp: int,
    microbatch_size: int = 1,
):
    from types import SimpleNamespace

    strategy = strategy_type()
    strategy.dp = dp
    strategy.tp = tp
    strategy.pp = pp
    strategy.is_moe_model = False
    strategy.num_mtp_tokens = 0
    strategy.model_runner = Mock()
    strategy.model_runner.perf_models = [SimpleNamespace(name="analytic")]
    strategy.model_runner.user_input.device = "TEST_DEVICE"
    strategy.model_runner.user_input.model_id = "test-model"
    strategy.model_runner.user_input.quantize_linear_action = "DISABLED"
    strategy.model_runner.user_input.quantize_attention_action = "DISABLED"
    strategy.model_runner.user_input.microbatch_size = microbatch_size
    strategy.model_runner.user_input.reserved_memory_gb = 0.0
    strategy.model_runner.total_device_memory_gb = 64.0
    strategy.model_runner.model_weight_size_gb = 0.0
    strategy.model_runner.model.model_config.parallel_config = Mock(
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
        data_parallel_size=dp,
        decode_context_parallel_size=1,
        expert_parallel_size=1,
        moe_tensor_parallel_size=1,
        moe_data_parallel_size=1,
    )
    return strategy


_PP_SCALING_MATRIX = (
    # concurrency = batch_size * dp (PP does not add request replicas)
    ("single-replica", 1, 2, 1, 2, 2),
    ("dp-replicated", 2, 2, 2, 2, 4),
)


def _pp_prefill_validation_cases(*, disaggregated: bool):
    """Cases that must still raise UnsupportedPPConfigurationError."""
    phase_kwargs = {"ttft_limits": 1000, "tpot_limits": None} if disaggregated else {}
    case_specs = (
        (
            "variable",
            {
                "batch_size": 2,
                "input_length": None,
                "length_distribution": _simple_length_distribution(),
                "max_batched_tokens": 2048,
            },
            "variable-length",
        ),
    )
    return tuple(
        (
            name,
            OptimizerData(output_length=8, **phase_kwargs, **optimizer_kwargs),
            expected,
        )
        for name, optimizer_kwargs, expected in case_specs
    )


def _run_pp_scaling_case(
    strategy_type,
    *,
    dp: int,
    pp: int,
    tp: int,
    batch_size: int,
):
    strategy = _make_pp_strategy(strategy_type, dp=dp, pp=pp, tp=tp)
    optimizer_kwargs = {
        "input_length": 4,
        "output_length": 8,
        "batch_size": batch_size,
        "max_batched_tokens": batch_size * 4,
        "serving_cost": 0,
        "num_mtp_tokens": 0,
        "mtp_acceptance_rate": [],
    }
    if strategy_type is DisaggThroughputOptimizer:
        optimizer_kwargs.update(ttft_limits=100000, tpot_limits=None)
    optimizer_data = OptimizerData(**optimizer_kwargs)
    profile = _pp_profile((2.0, 2.0), include_transfers=False)
    with patch.object(strategy, "_get_forward_info", return_value=_PPMetrics(profile)):
        summary = strategy.get_inference_info(optimizer_data)
    return summary, summary.get_summary_df().iloc[0]


def _pp_schedule_estimates(
    *,
    makespan_s: float,
    interval_s: float,
    worst_tpot_s: float,
    steady_completions_s: tuple[float, ...] | None = None,
    steady_start_s: float = 0.0,
):
    from serving_cast.service.pipeline_schedule import (
        PipelineScheduleEstimate,
        RepeatedPipelineEstimate,
    )

    first_wave = PipelineScheduleEstimate(
        makespan_s=makespan_s,
        first_completion_s=makespan_s / 2,
        warmup_s=0.0,
        steady_s=makespan_s,
        cooldown_s=0.0,
        aggregate_bubble_s=0.0,
        bubble_ratio=0.0,
        bottleneck_stage_id=0,
        stage_busy_s=(makespan_s, makespan_s),
        stage_idle_s=(0.0, 0.0),
        microbatch_completion_s=(makespan_s / 2, makespan_s),
        stage_compute_intervals_s=((), ()),
        stage_outgoing_transfer_intervals_s=((), ()),
        stage_incoming_transfer_intervals_s=((), ()),
        stage_incoming_payload_bytes_s=(0, 0),
        stage_outgoing_payload_bytes_s=(0, 0),
        stage_communication_buffer_bytes_s=(0, 0),
    )
    steady = steady_completions_s if steady_completions_s is not None else (makespan_s / 2, makespan_s)
    repeated = RepeatedPipelineEstimate(
        first_wave=first_wave,
        repeated_makespan_s=makespan_s + interval_s,
        same_slot_period_s=(worst_tpot_s, worst_tpot_s),
        worst_tpot_s=worst_tpot_s,
        completed_tokens=2,
        measured_interval_s=interval_s,
        steady_wave_completions_s=steady,
        steady_wave_start_s=steady_start_s,
    )
    return first_wave, repeated


_make_pp_disagg_strategy = partial(_make_pp_strategy, DisaggThroughputOptimizer)


class TestDisaggPipelineParallel(unittest.TestCase):
    def test_pp_summary_preserves_profiling_lookup_evidence(self):
        strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        metrics = _PPMetrics(
            profile,
            profiling_source_times_s={"measured": 0.008, "analytic": 0.002},
            profiling_miss_reasons={"outside_axis_boundary": 3},
        )
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=1,
            input_length=4,
            output_length=8,
            max_batched_tokens=4,
            serving_cost=0,
        )

        with patch.object(strategy, "_get_forward_info", return_value=metrics):
            row = strategy.get_inference_info(optimizer_data).get_summary_df().iloc[0]

        self.assertEqual(row["profiling_sources"], "Measured 80.00 | Analytic 20.00")
        self.assertEqual(row["profiling_source_scope"], "modeled_forward_lookup_latency")
        self.assertEqual(row["profiling_result"], "hybrid")
        self.assertEqual(row["profiling_misses"], "outside_axis_boundary x3")

    def test_prefill_formula_uses_steady_request_mean_and_serving_cost(self):
        strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=2,
            input_length=4,
            output_length=8,
            max_batched_tokens=8,
            serving_cost=5,
            num_mtp_tokens=0,
            mtp_acceptance_rate=[],
        )
        with patch.object(strategy, "_get_forward_info", return_value=_PPMetrics(profile)):
            row = strategy.get_inference_info(optimizer_data).get_summary_df().iloc[0]

        # Real scheduler, bs=2 -> 2 microbatches x 2 stages (2.0s each, no
        # transfers): wave-1 final-chunk completions (4, 6) — the no-queue
        # anchor; request-level TTFT = mean + serving cost, NOT the wave-1
        # makespan (6000 + 5). Throughput pairs one wave's tokens with the
        # steady period (K*b = 4.0s) plus serving cost.
        self.assertEqual(row["ttft"], 5005.0)
        self.assertIsNone(row["tpot"])
        self.assertAlmostEqual(row["token/s"], 2 * 4 / (4.0 + 0.005), places=3)

    def test_prefill_request_mean_weights_uneven_microbatches(self):
        strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1, microbatch_size=2)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=3,
            input_length=4,
            output_length=8,
            max_batched_tokens=12,
            serving_cost=0,
            num_mtp_tokens=0,
            mtp_acceptance_rate=[],
        )
        with patch.object(strategy, "_get_forward_info", return_value=_PPMetrics(profile)):
            row = strategy.get_inference_info(optimizer_data).get_summary_df().iloc[0]

        # split_batch_size(3, 2) == (2, 1): microbatch sizes are uneven, so
        # the request-weighted mean (2*4.0 + 1*6.0) / 3 = 4.667s must replace
        # the naive per-microbatch mean (5.0s). (Summary rows round to 3
        # decimals.)
        self.assertAlmostEqual(row["ttft"], (2 * 4.0 + 1 * 6.0) / 3 * 1000.0, places=3)

    def test_prefill_request_mean_uses_only_final_chunk_completions(self):
        strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        # input_length=8 > max_batched_tokens=5 -> chunks (q=5, seq=5) and
        # (q=3, seq=8); with batch_size=2 the chunk-major schedule carries
        # [c0mb0, c0mb1, c1mb0, c1mb1]: 4 microbatches x 2 stages.
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=2,
            input_length=8,
            output_length=8,
            max_batched_tokens=5,
            serving_cost=0,
            num_mtp_tokens=0,
            mtp_acceptance_rate=[],
        )
        with patch.object(strategy, "_get_forward_info", return_value=_PPMetrics(profile)):
            row = strategy.get_inference_info(optimizer_data).get_summary_df().iloc[0]

        # Wave-1 final-chunk completions are the last 2 of (4, 6, 8, 10) ->
        # the no-queue anchor reads (8.0, 10.0), mean 9.0s. Averaging all 4
        # slots (7.0s) or taking the makespan (10.0s) is wrong.
        self.assertEqual(row["ttft"], 9000.0)
        self.assertAlmostEqual(row["token/s"], 2 * 8 / 8.0, places=3)

    def test_prefill_request_mean_anchors_on_wave1_not_steady_wave(self):
        """Skewed stages split the wave-1 and steady-wave anchors: TTFT uses wave 1.

        Production injects batches continuously into a pipeline that never
        drains and has no inter-batch barrier, so a batch's requests do not
        queue behind a whole previous batch; the steady-wave (wave-2, or
        saturated closed batch) offsets over-state TTFT. Chaining waves on
        the real scheduler converges exactly at wave 2, so the wave-1 vs
        wave-2 difference is a permanent orbit gap and the anchor choice is
        pinned explicitly here.
        """
        strategy = _make_pp_disagg_strategy(dp=1, pp=4, tp=1)
        heavy = _pp_profile((0.30, 0.40, 0.55, 0.42), include_transfers=False)
        light = _pp_profile((0.95, 0.85, 0.70, 0.83), include_transfers=False)

        def fake_forward(concurrency, optimizer_data, is_decode, **kwargs):
            return _PPMetrics(heavy if kwargs.get("query_len") == 5 else light)

        # input_length=8 > max_batched_tokens=5 -> chunks (q=5, seq=5) and
        # (q=3, seq=8); batch_size=2 -> chunk-major profiles [H, H, L, L].
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=2,
            input_length=8,
            output_length=8,
            max_batched_tokens=5,
            serving_cost=0,
            num_mtp_tokens=0,
            mtp_acceptance_rate=[],
        )
        with patch.object(strategy, "_get_forward_info", side_effect=fake_forward):
            row = strategy.get_inference_info(optimizer_data).get_summary_df().iloc[0]

        # Wave-1 final-chunk completions (3.93, 4.88) -> 4405.0ms. The
        # steady-wave offsets for the same profiles read (4.18, 5.01) ->
        # 4595.0ms; the 190ms orbit gap is exactly what the anchor must NOT
        # include. Throughput still uses the steady period (2.5s).
        self.assertEqual(row["ttft"], 4405.0)
        self.assertNotEqual(row["ttft"], 4595.0)
        self.assertAlmostEqual(row["token/s"], 2 * 8 / 2.5, places=3)

    def test_prefill_cached_prefix_keeps_full_seq_len_and_token_basis(self):
        """PP>1 prefill with a cache hit keeps full input_length as seq_len and throughput basis.

        Regression for the PP>1 explicit-override path: ``seq_len=None`` must let the
        base resolver rebuild ``cached_prefix + query_len == input_length`` instead of
        shrinking attention/KV context to the cache-miss length. The throughput
        numerator still counts the complete prompt (``batch_size * dp * input_length``),
        matching the PP=1 ``concurrency * input_length`` basis.
        """
        strategy = _make_pp_disagg_strategy(dp=2, pp=2, tp=1)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        captured = []

        def fake_forward(concurrency, optimizer_data, is_decode, **kwargs):
            captured.append((concurrency, is_decode, kwargs["query_len"], kwargs["seq_len"]))
            return _PPMetrics(profile)

        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=2,
            input_length=200,
            output_length=8,
            prefix_cache_hit_rate=0.5,
            max_batched_tokens=400,
            serving_cost=5,
        )
        with patch.object(strategy, "_get_forward_info", side_effect=fake_forward):
            row = strategy.get_inference_info(optimizer_data).get_summary_df().iloc[0]

        # query_len is the cache-miss length (100); seq_len stays the full input_length
        # (200) so attention/KV still attends to the retained cached prefix.
        self.assertEqual(captured, [(2, False, 100, 200)])
        # Steady-state throughput: numerator is the full prompt basis
        # (batch_size * dp * input_length), denominator is the steady wave
        # period (measured_interval_s = K*b = 4.0s) plus serving cost.
        self.assertAlmostEqual(row["token/s"], 2 * 200 * 2 / (4.0 + 0.005), places=3)

    def test_prefill_cached_prefix_qps_matches_request_rate_across_consumers(self):
        """PP>1 prefix-cache rows: every consumer derives QPS = concurrency / steady interval.

        The producer's steady token/s keeps the full-prompt numerator
        (``batch_size * dp * input_length``), so the request-level QPS derived
        by the summary helper, the PD-ratio optimizer and the capacity
        planner must all equal ``concurrency / (steady interval + serving
        cost)``. Dividing by the cache-miss length (``effective_input_length``)
        would over-state request QPS by the prefix-cache factor (review P1 on
        Issue #543).
        """
        from serving_cast.service.capacity_planner import CapacityPlanConfig, CapacityPlanner
        from serving_cast.service.optimizer_summary import _compute_disagg_request_qps
        from serving_cast.service.pd_ratio_throughput_optimizer import PDRatioThroughputOptimizer
        from serving_cast.service.utils import ParallelSearchCandidate

        strategy = _make_pp_disagg_strategy(dp=2, pp=2, tp=1)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)

        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=2,
            input_length=200,
            output_length=8,
            prefix_cache_hit_rate=0.5,
            max_batched_tokens=400,
            serving_cost=5,
            num_devices=4,
        )
        # The PP search path stamps the candidate on the optimizer data, which
        # is what makes _add_pp_result_columns publish the real pp_size/dp_size
        # instead of the PP=1 defaults; attach one so this row matches the
        # production chain end to end.
        optimizer_data.parallel_search_candidate = ParallelSearchCandidate(
            tp_size=1,
            pp_size=2,
            dp_size=2,
            ep_size=1,
            moe_dp_size=1,
            moe_tp_size=1,
            num_mtp_tokens=0,
            layer_partition=(1, 1),
        )
        with patch.object(strategy, "_get_forward_info", return_value=_PPMetrics(profile)):
            row = strategy.get_inference_info(optimizer_data).get_summary_df().iloc[0]

        steady_interval_s = 4.0 + 0.005
        expected_qps = row["concurrency"] / steady_interval_s
        # The producer keeps the full-prompt token basis under 50% cache.
        self.assertAlmostEqual(row["token/s"], 2 * 200 * 2 / steady_interval_s, places=3)

        # The token/s column is rounded to 3 decimals by the summary frame,
        # so derived QPS assertions use 4 places; dividing by the cache-miss
        # length instead would read ~1.9975 here (2x over-statement).
        # Summary helper: request QPS = token/s / full input_length.
        self.assertAlmostEqual(_compute_disagg_request_qps(row, None), expected_qps, places=4)

        # PD ratio: p_qps uses the same shared derivation.
        d_row = {
            "ttft": 0.0,
            "tpot": 10.0,
            "concurrency": 4,
            "parallel": "tp1pp2dp2",
            "batch_size": 2,
            "num_devices": 4,
        }
        pd_optimizer = PDRatioThroughputOptimizer(output_length=8)
        pd_optimizer.set_p_results(pd.DataFrame([row.to_dict()]))
        pd_optimizer.set_d_results(pd.DataFrame([d_row]))
        merged = pd_optimizer.optimize()
        self.assertAlmostEqual(merged.iloc[0]["p_qps"], expected_qps, places=4)

        # Capacity planner: per-DP-replica QPS scales the request rate by dp.
        planner = CapacityPlanner(CapacityPlanConfig(target_qps=1.0, mode="aggregation"))
        plan_rows = planner._extrapolate_agg_disagg(pd.DataFrame([row.to_dict()]), output_length=8)
        self.assertAlmostEqual(plan_rows[0]["per_replica_qps"], expected_qps / row["dp_size"], places=4)

    def test_decode_formula_separates_worst_tpot_and_measured_interval(self):
        strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        _, repeated = _pp_schedule_estimates(
            makespan_s=10.0,
            interval_s=6.0,
            worst_tpot_s=8.0,
        )
        optimizer_data = OptimizerData(
            ttft_limits=None,
            tpot_limits=10000,
            batch_size=2,
            input_length=512,
            output_length=128,
            max_batched_tokens=2048,
            serving_cost=2,
            num_mtp_tokens=0,
            mtp_acceptance_rate=[],
        )
        with (
            patch.object(strategy, "_get_forward_info", return_value=_PPMetrics(profile)),
            patch(
                "serving_cast.service.base_throughput_optimizer.estimate_repeated_pipeline",
                return_value=repeated,
            ),
        ):
            row = strategy.get_inference_info(optimizer_data).get_summary_df().iloc[0]

        self.assertIsNone(row["ttft"])
        self.assertEqual(row["tpot"], 8002.0)
        self.assertAlmostEqual(row["token/s"], 2.0 / 6.002, places=3)

    def test_pp_decode_applies_mtp_fold(self):
        """PP>1 decode TPOT and throughput are folded by (accept+1) when MTP is enabled."""
        strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        _, repeated = _pp_schedule_estimates(
            makespan_s=10.0,
            interval_s=6.0,
            worst_tpot_s=8.0,
        )
        optimizer_data = OptimizerData(
            ttft_limits=None,
            tpot_limits=10000,
            batch_size=2,
            input_length=512,
            output_length=128,
            max_batched_tokens=2048,
            serving_cost=200,
            num_mtp_tokens=2,
            speculative_method="mtp",
            acceptance_length=1.5,
            mtp_acceptance_rate=[],
        )
        with (
            patch.object(strategy, "_get_forward_info", return_value=_PPMetrics(profile)),
            patch(
                "serving_cast.service.base_throughput_optimizer.estimate_repeated_pipeline",
                return_value=repeated,
            ),
        ):
            row = strategy.get_inference_info(optimizer_data).get_summary_df().iloc[0]

        # fold = clamp(1.5, 0, 2) + 1 = 2.5
        fold = 2.5
        expected_tpot = 8000.0 / fold + 200.0
        expected_interval_s = 6.0 + 0.2
        self.assertIsNone(row["ttft"])
        self.assertAlmostEqual(row["tpot"], expected_tpot, places=2)
        self.assertAlmostEqual(row["token/s"], 2.0 * fold / expected_interval_s, places=3)

    def test_dp_scaling_uses_shared_matrix(self):
        for name, dp, pp, tp, batch_size, expected_concurrency in _PP_SCALING_MATRIX:
            with self.subTest(name=name):
                summary, row = _run_pp_scaling_case(
                    DisaggThroughputOptimizer,
                    dp=dp,
                    pp=pp,
                    tp=tp,
                    batch_size=batch_size,
                )

                self.assertEqual(row["concurrency"], expected_concurrency)
                self.assertLessEqual(
                    abs(row["token/s/device"] - row["token/s"] / (dp * pp * tp)),
                    0.001 + 1e-12,
                )
                self.assertFalse(summary.check_early_stop_flag())

    def test_microbatch_profile_scales_concurrency_by_dp(self):
        strategy = _make_pp_disagg_strategy(dp=4, pp=2, tp=1, microbatch_size=2)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        captured = []

        def fake_forward(concurrency, optimizer_data, is_decode, **kwargs):
            captured.append(concurrency)
            return _PPMetrics(profile)

        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=2,
            input_length=4,
            output_length=8,
            max_batched_tokens=8,
            serving_cost=0,
        )
        with patch.object(strategy, "_get_forward_info", side_effect=fake_forward):
            strategy.get_inference_info(optimizer_data)

        self.assertEqual(captured, [2 * 4])

    def test_memory_gate_preserves_exact_oom_threshold(self):
        profile = _pp_profile((2.0, 2.0), runtime_peak_bytes=2000, include_transfers=False)
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=1,
            input_length=4,
            output_length=8,
            max_batched_tokens=4,
            serving_cost=0,
        )
        for budget_bytes, expected_oom in ((2000, False), (1999, True)):
            with self.subTest(budget_bytes=budget_bytes):
                strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1)
                strategy.model_runner.total_device_memory_gb = budget_bytes / BYTES_TO_GB
                with patch.object(strategy, "_get_forward_info", return_value=_PPMetrics(profile)):
                    summary = strategy.get_inference_info(optimizer_data)
                self.assertEqual(summary.check_early_stop_flag(), expected_oom)
                self.assertEqual(summary.get_summary_df().iloc[0]["token/s"] == 0, expected_oom)

    def test_prefill_validation_matrix(self):
        from serving_cast.service.utils import UnsupportedPPConfigurationError

        strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        for name, optimizer_data, expected in _pp_prefill_validation_cases(disaggregated=True):
            with self.subTest(name=name):
                with patch.object(strategy, "_get_forward_info", return_value=_PPMetrics(profile)):
                    with self.assertRaises(UnsupportedPPConfigurationError) as ctx:
                        strategy.get_inference_info(optimizer_data)
                self.assertIn(expected, str(ctx.exception))

    def test_prefill_budget_is_scoped_per_dp_replica(self):
        strategy = _make_pp_disagg_strategy(dp=2, pp=2, tp=1)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=2,
            input_length=1024,
            output_length=8,
            max_batched_tokens=2048,
            serving_cost=0,
        )
        with patch.object(strategy, "_get_forward_info", return_value=_PPMetrics(profile)):
            summary = strategy.get_inference_info(optimizer_data)

        self.assertFalse(summary.check_early_stop_flag())
        # concurrency = batch_size * dp (PP does not add request replicas)
        self.assertEqual(summary.get_summary_df().iloc[0]["concurrency"], 4)

    def test_chunked_prefill_is_supported_for_pp(self):
        """PP>1 + chunked prefill is supported: each chunk is a pipeline microbatch."""
        strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        # input_length=10 > max_batched_tokens=4 → 3 chunks (4,4,2)
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=1,
            input_length=10,
            output_length=8,
            max_batched_tokens=4,
            serving_cost=0,
        )
        with patch.object(strategy, "_get_forward_info", return_value=_PPMetrics(profile)):
            summary = strategy.get_inference_info(optimizer_data)
        # Should not raise; chunked prefill is now supported
        self.assertFalse(summary.check_early_stop_flag())
        # Confirm each chunk actually participated in the pipeline schedule:
        # input_length=10 split by max_batched_tokens=4 yields 3 microbatches.
        self.assertEqual(summary.get_summary_df().iloc[0]["prefill_num_chunks"], 3)

    def test_chunked_prefill_rejects_oversized_chunk_query(self):
        """The per-microbatch budget contract is executable: an oversized chunk raises."""
        from serving_cast.service.utils import PrefillChunk, UnsupportedPPConfigurationError

        strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1)
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=2,
            input_length=8,
            output_length=8,
            max_batched_tokens=4,
            serving_cost=0,
            num_mtp_tokens=0,
            mtp_acceptance_rate=[],
        )
        oversized_plan = [PrefillChunk(index=0, query_len=5, seq_len=5, is_last_chunk=False)]
        with self.assertRaises(UnsupportedPPConfigurationError) as ctx:
            strategy._validate_pp_prefill_wave(optimizer_data, oversized_plan)
        self.assertIn("exceeds", str(ctx.exception))

    def test_batch_budget_groups_requests_without_capping_concurrency(self):
        """The token budget limits each microbatch, while SLO controls concurrency."""
        strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1, microbatch_size=4)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        # Four requests exceed the per-group budget, so they form two groups of two.
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=4,
            input_length=1024,
            output_length=8,
            max_batched_tokens=2048,
            serving_cost=0,
        )
        calls = []

        def fake_forward(concurrency, *args, **kwargs):
            calls.append((concurrency, kwargs.get("query_len")))
            return _PPMetrics(profile)

        with patch.object(strategy, "_get_forward_info", side_effect=fake_forward):
            summary = strategy.get_inference_info(optimizer_data)
        self.assertFalse(summary.check_early_stop_flag())
        self.assertEqual(summary.get_summary_df().iloc[0]["concurrency"], 4)
        self.assertEqual(calls, [(2, 1024)])
        self.assertEqual(len(getattr(optimizer_data, "pipeline_schedule_estimate").microbatch_completion_s), 2)

    def test_cached_prefix_uses_effective_query_length_for_group_budget(self):
        strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1, microbatch_size=4)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=3,
            input_length=100,
            output_length=8,
            prefix_cache_hit_rate=0.9,
            max_batched_tokens=20,
            serving_cost=0,
        )
        calls = []

        def fake_forward(concurrency, *args, **kwargs):
            calls.append((concurrency, kwargs.get("query_len")))
            return _PPMetrics(profile)

        with patch.object(strategy, "_get_forward_info", side_effect=fake_forward):
            summary = strategy.get_inference_info(optimizer_data)
        self.assertFalse(summary.check_early_stop_flag())
        self.assertEqual(calls, [(2, 10), (1, 10)])

    def test_chunked_prefill_groups_each_chunk_under_its_own_token_budget(self):
        strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1, microbatch_size=4)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=3,
            input_length=7,
            output_length=8,
            max_batched_tokens=5,
            serving_cost=0,
        )
        calls = []

        def fake_forward(concurrency, *args, **kwargs):
            calls.append((concurrency, kwargs.get("query_len")))
            return _PPMetrics(profile)

        with patch.object(strategy, "_get_forward_info", side_effect=fake_forward):
            summary = strategy.get_inference_info(optimizer_data)
        self.assertFalse(summary.check_early_stop_flag())
        self.assertEqual(calls, [(1, 5), (2, 2), (1, 2)])
        self.assertEqual(len(getattr(optimizer_data, "pipeline_schedule_estimate").microbatch_completion_s), 5)

    def test_pp_prefill_without_budget_uses_configured_microbatch_size(self):
        strategy = _make_pp_disagg_strategy(dp=1, pp=2, tp=1, microbatch_size=4)
        profile = _pp_profile((2.0, 2.0), include_transfers=False)
        optimizer_data = OptimizerData(
            ttft_limits=100000,
            tpot_limits=None,
            batch_size=4,
            input_length=1024,
            output_length=8,
            max_batched_tokens=None,
            serving_cost=0,
        )
        calls = []

        def fake_forward(concurrency, *args, **kwargs):
            calls.append(concurrency)
            return _PPMetrics(profile)

        with patch.object(strategy, "_get_forward_info", side_effect=fake_forward):
            summary = strategy.get_inference_info(optimizer_data)
        self.assertFalse(summary.check_early_stop_flag())
        self.assertEqual(calls, [4])


if __name__ == "__main__":
    unittest.main()


class TestDecodeWithLengthDistribution(unittest.TestCase):
    """A decode step with a length distribution must not use the chunk loop.

    Regression: the variable-input branch ran the chunked-prefill loop for
    decode as well, which contributed no chunks, so TPOT collapsed to
    ``serving_cost`` (0) and the PD-ratio join dropped every D row.
    """

    def test_decode_branch_skips_chunk_loop_for_distributions(self):
        """A decode step with a distribution must not enter the chunk loop.

        Behaviour, not source text (review: hanxinlong1999): the chunked-prefill
        branch has no prefill chunks to replay on decode, so it used to leave
        ``tpot`` at ``serving_cost`` (0), and the PD join's ``tpot > 0`` filter
        then dropped every D row.
        """
        strategy = DisaggThroughputOptimizer()
        strategy.dp = 1
        strategy.tp = 1
        strategy.pp = 1
        strategy.is_moe_model = False
        strategy.num_mtp_tokens = 0
        strategy.model_runner = Mock()
        strategy.model_runner.user_input.device = "TEST_DEVICE"
        strategy.model_runner.user_input.model_id = "test-model"
        strategy.model_runner.user_input.quantize_linear_action = "DISABLED"
        strategy.model_runner.user_input.quantize_attention_action = "DISABLED"
        strategy.model_runner.model.model_config.parallel_config = Mock(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
        )

        # ``ttft_limits is None`` marks the decode phase.
        optimizer_data = OptimizerData(
            ttft_limits=None,
            tpot_limits=100,
            batch_size=2,
            length_distribution=_simple_length_distribution(),
            output_length=50,
            serving_cost=0,
            max_batched_tokens=8192,
        )

        batch_result = Mock(
            execution_time_s={"analytic": 0.0125},
            device_memory_available_gb=1.0,
            breakdowns={},
            offload_mode="none",
            offload_transfer_time_ms=0.0,
        )
        with (
            patch.object(
                strategy,
                "_get_batched_forward_info",
                side_effect=AssertionError("decode entered the chunked-prefill loop"),
            ),
            patch.object(strategy, "_get_forward_info", return_value=batch_result),
        ):
            result = strategy.get_inference_info(optimizer_data)

        row = result.get_summary_df().iloc[0]
        # Decode latency is the decode step itself, not a collapsed 0.
        self.assertEqual(row["tpot"], 12.5)
        self.assertGreater(row["tpot"], 0)


def test_pp4_pcp8_prefill_normalizes_throughput_by_physical_cards():
    strategy = _make_pp_disagg_strategy(dp=1, pp=4, tp=1, microbatch_size=1)
    strategy.pcp = 8
    profile = _pp_profile((2.0, 2.0, 2.0, 2.0), include_transfers=False)
    data = OptimizerData(
        ttft_limits=100000,
        tpot_limits=None,
        batch_size=4,
        input_length=1024,
        output_length=8,
        max_batched_tokens=None,
        serving_cost=0,
    )
    with patch.object(strategy, "_get_forward_info", return_value=_PPMetrics(profile)):
        summary = strategy.get_inference_info(data)
    row = summary.get_summary_df().iloc[0]
    assert not summary.check_early_stop_flag()
    assert abs(row["token/s/device"] - row["token/s"] / 32) <= 0.001


def _run_pp_prefill_breakdown_case(breakdowns):
    """Evaluate one dp=2, pp=2, batch=3, input=8 PP>1 prefill candidate."""
    strategy = _make_pp_disagg_strategy(dp=2, pp=2, tp=1)
    profile = _pp_profile((2.0, 2.0), include_transfers=False)
    metrics = _PPMetrics(profile)
    metrics.breakdowns = breakdowns
    data = OptimizerData(
        ttft_limits=100000,
        tpot_limits=None,
        batch_size=3,
        input_length=8,
        output_length=8,
        max_batched_tokens=4,
        serving_cost=0,
    )
    with patch.object(strategy, "_get_forward_info", return_value=metrics):
        return strategy.get_inference_info(data).get_summary_df().iloc[0]


def test_pp_prefill_exports_raw_bound_attribution_and_consistent_rate():
    """PP>1 prefill exposes per-wave raw OpBound attribution and explicit timings.

    Scenario: dp=2, pp=2, batch_size=3, input_length=8, max_batched_tokens=4,
    stage compute times (2.0s, 2.0s). The chunked prefill produces a 12.0s
    steady pipeline interval and a 12000ms wave-1 weighted TTFT; with dp=2 the
    completed-token basis is batch_size * input_length * dp = 48, so
    throughput is 48 / 12.0 = 4.0 token/s. The mocked forward returns one
    analytic_OpBound breakdown with 40% memory and 60% MMA compute, which must
    aggregate to ``Mem 40.00 | Comm 0.00 | Cube 60.00 | Vec 0.00``. TTFT and
    throughput are asserted against their separate anchors instead of a
    product identity that only happens to hold for this configuration.
    """
    row = _run_pp_prefill_breakdown_case({"analytic_OpBound": {"memory_bound": 0.4, "compute_bound_mma": 0.6}})
    assert row["percentage_breakdowns"] == "Mem 40.00 | Comm 0.00 | Cube 60.00 | Vec 0.00"
    assert row["ttft"] == 12000.0
    assert row["token/s"] == pytest.approx(3 * 8 * 2 / 12.0, rel=1e-3)


def test_pp_prefill_exports_pipeline_parallel_without_opbound():
    """A pipeline_parallel-only breakdown keeps its PP attribution.

    Scenario: the microbatch breakdown has only analytic_pipeline_parallel
    (compute 0.5, communication 0.2, bubble 0.3) and no analytic_OpBound.
    Aggregation must not fabricate an OpBound bucket that would reduce the
    pipeline record to communication-only and drop PP compute/bubble; the
    percentage_breakdowns must include the PP Compute/Comm/Bubble fields.
    """
    row = _run_pp_prefill_breakdown_case(
        {"analytic_pipeline_parallel": {"compute": 0.5, "communication": 0.2, "bubble": 0.3}}
    )
    assert row["percentage_breakdowns"] == (
        "Mem 0.00 | Comm 0.00 | Cube 0.00 | Vec 0.00 | PP Compute 50.00 | PP Comm 20.00 | PP Bubble 30.00"
    )


def test_pp_prefill_merges_pipeline_parallel_comm_into_existing_opbound():
    """Pipeline-parallel communication folds into an existing OpBound bucket.

    Scenario: the same forward records both analytic_OpBound (40% memory,
    60% MMA compute) and analytic_pipeline_parallel (communication 0.2 with
    compute 0.5 and bubble 0.3). Communication must be added to the existing
    OpBound communication_bound before percentage normalization, giving
    Mem 33.33 | Comm 16.67 | Cube 50.00 | Vec 0.00.
    """
    row = _run_pp_prefill_breakdown_case(
        {
            "analytic_OpBound": {"memory_bound": 0.4, "compute_bound_mma": 0.6},
            "analytic_pipeline_parallel": {"compute": 0.5, "communication": 0.2, "bubble": 0.3},
        }
    )
    assert row["percentage_breakdowns"] == "Mem 33.33 | Comm 16.67 | Cube 50.00 | Vec 0.00"


def test_pp_prefill_without_breakdowns_keeps_empty_attribution():
    """No raw breakdown data must keep the legacy empty percentage_breakdowns.

    Scenario: the mocked PP metrics carry an empty breakdowns mapping. The
    disagg PP row must leave percentage_breakdowns as the empty string rather
    than formatting a misleading all-zero attribution string.
    """
    row = _run_pp_prefill_breakdown_case({})
    assert row["percentage_breakdowns"] == ""


def test_pp_prefill_aggregates_distinct_microbatch_attribution_and_separate_timing():
    """Distinct chunk records accumulate in attribution; TTFT and throughput stay separate.

    Scenario: dp=1, pp=4, batch_size=2, input_length=8, max_batched_tokens=5.
    Chunk 1 (query_len=5, seq_len=5) uses the heavy stage profile and
    analytic_OpBound memory 1; chunk 2 (query_len=3, seq_len=8) uses the light
    stage profile with analytic_OpBound compute 2 and
    analytic_pipeline_parallel communication 1. Each chunk contributes two
    microbatches, so the aggregate counters are Mem=2, Comm=2, Cube=4,
    Vec=0 -> 25% / 25% / 50% / 0%. Wave-1 weighted TTFT is 4405ms while the
    steady pipeline period is 2.5s, so throughput is independently
    2 * 8 * 1 / 2.5 = 6.4 token/s; the product with TTFT does not equal the
    completed token count and must not be used as the assertion.
    """
    strategy = _make_pp_disagg_strategy(dp=1, pp=4, tp=1)
    heavy = _pp_profile((0.30, 0.40, 0.55, 0.42), include_transfers=False)
    light = _pp_profile((0.95, 0.85, 0.70, 0.83), include_transfers=False)

    def fake_forward(concurrency, optimizer_data, is_decode, **kwargs):
        if kwargs.get("query_len") == 5:
            metrics = _PPMetrics(heavy)
            metrics.breakdowns = {"analytic_OpBound": {"memory_bound": 1.0}}
            return metrics
        metrics = _PPMetrics(light)
        metrics.breakdowns = {
            "analytic_OpBound": {"compute_bound_mma": 2.0},
            "analytic_pipeline_parallel": {"compute": 0.0, "communication": 1.0, "bubble": 0.0},
        }
        return metrics

    data = OptimizerData(
        ttft_limits=100000,
        tpot_limits=None,
        batch_size=2,
        input_length=8,
        output_length=8,
        max_batched_tokens=5,
        serving_cost=0,
        num_mtp_tokens=0,
        mtp_acceptance_rate=[],
    )
    with patch.object(strategy, "_get_forward_info", side_effect=fake_forward):
        row = strategy.get_inference_info(data).get_summary_df().iloc[0]

    assert row["percentage_breakdowns"] == "Mem 25.00 | Comm 25.00 | Cube 50.00 | Vec 0.00"
    assert row["ttft"] == 4405.0
    assert row["token/s"] == pytest.approx(2 * 8 * 1 / 2.5, rel=1e-3)
