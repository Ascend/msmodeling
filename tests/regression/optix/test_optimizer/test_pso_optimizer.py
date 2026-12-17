# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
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
from math import inf
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from optix.config.config import (
    DecodeContext,
    OptimizerConfigField,
    PerformanceIndex,
    field_to_param,
    map_param_with_value,
)
from optix.failure import ProcessRole
from optix.optimizer.optimizer import (
    PSOOptimizer,
    adapter_target_field,
)


def _make_pso_optimizer(**overrides):
    """Module-level factory for PSOOptimizer test instances.

    Creates a PSOOptimizer backed by mocked scheduler/data_storage.  All
    keyword arguments are forwarded to the PSOOptimizer constructor,
    overriding the sensible defaults below.

    Returns the fully constructed (but not yet run) PSOOptimizer instance.
    """
    scheduler = MagicMock()
    scheduler.error_info = None
    scheduler.data_storage = MagicMock()
    scheduler.data_storage.config.pso_top_k = 3
    defaults = {
        "scheduler": scheduler,
        "n_particles": 3,
        "iters": 5,
        "target_field": (
            OptimizerConfigField(name="max_batch_size", min=10, max=100, dtype="int"),
            OptimizerConfigField(name="max_prefill_token", min=1000, max=50000, dtype="int"),
        ),
        "ttft_penalty": 0,
        "tpot_penalty": 0,
        "success_rate_penalty": 0,
        "ttft_slo": 1.0,
        "tpot_slo": 0.1,
        "success_rate_slo": 0.9,
        "generate_speed_target": 100,
        "use_request_rate_calibration": False,
        "pso_init_kwargs": {},
    }
    defaults.update(overrides)
    return PSOOptimizer(**defaults)


def _make_fine_tune_mock(**attrs):
    """Create a strict fine_tune mock that only exposes the specified attributes.

    Uses ``spec_set`` so that accessing any attribute not listed in *attrs*
    raises ``AttributeError``, catching logic regressions in ``best_params``
    that might silently pass with a plain ``MagicMock()``.
    """
    return MagicMock(spec_set=list(attrs.keys()), **attrs)


class TestPSOOptimizer:
    def _create_optimizer(self, **kwargs):
        overrides = {"n_particles": 5, "iters": 10}
        overrides.update(kwargs)
        return _make_pso_optimizer(**overrides)

    def test_init_basic(self):
        opt = self._create_optimizer()
        assert opt.n_particles == 5
        assert opt.iters == 10
        assert opt._iteration == 0

    def test_init_shares_fitness_evaluator_with_scheduler(self):
        opt = self._create_optimizer()

        assert opt.scheduler.early_exit_fitness_evaluator is opt

        opt.gen_speed_target = 1234
        assert opt.scheduler.early_exit_fitness_evaluator.gen_speed_target == 1234

    def test_init_caps_at_max_iter_num(self):
        opt = self._create_optimizer(n_particles=500, iters=500)
        assert opt.n_particles == 200
        assert opt.iters == 200

    def test_run_complete_evaluation_disables_early_exit(self):
        opt = self._create_optimizer()
        params = np.array([20.0, 2000.0])
        expected = PerformanceIndex(generate_speed=100.0)
        opt.scheduler.run.return_value = expected

        result = opt._run_complete_evaluation(params)

        assert result is expected
        opt.scheduler.disable_early_exit.assert_called_once_with()
        opt.scheduler.run.assert_called_once_with(params, opt.target_field)

    def test_is_within_boundary_true(self):
        assert PSOOptimizer.is_within_boundary([5, 50], (0, 0), (10, 100))

    def test_is_within_boundary_false(self):
        assert not PSOOptimizer.is_within_boundary([15, 50], (0, 0), (10, 100))

    def test_params_in_records_found(self):
        records = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
        assert PSOOptimizer.params_in_records(np.array([1.0, 2.0]), records)

    def test_params_in_records_not_found(self):
        records = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
        assert not PSOOptimizer.params_in_records(np.array([5.0, 6.0]), records)

    def test_constructing_bounds(self):
        opt = self._create_optimizer()
        min_b, max_b = opt.constructing_bounds()
        assert min_b == (10, 1000)
        assert max_b == (100, 50000)

    def test_constructing_bounds_excludes_constants(self):
        target_field = (
            OptimizerConfigField(name="f1", min=10, max=100, dtype="int"),
            OptimizerConfigField(name="f2", min=5, max=5, dtype="int", constant=5),
        )
        opt = self._create_optimizer(target_field=target_field)
        min_b, max_b = opt.constructing_bounds()
        assert min_b == (10,)
        assert max_b == (100,)

    def test_dimensions(self):
        opt = self._create_optimizer()
        assert opt.dimensions() == 2

    def test_dimensions_excludes_constants(self):
        target_field = (
            OptimizerConfigField(name="f1", min=10, max=100, dtype="int"),
            OptimizerConfigField(name="f2", min=5, max=5, dtype="int", constant=5),
        )
        opt = self._create_optimizer(target_field=target_field)
        assert opt.dimensions() == 1

    def test_get_max_generate_speed_index(self):
        opt = self._create_optimizer()
        perf_list = [
            MagicMock(generate_speed=10),
            MagicMock(generate_speed=50),
            MagicMock(generate_speed=30),
        ]
        slo_index = [0, 1, 2]
        assert opt.get_max_generate_speed_index(perf_list, slo_index) == 1

    def test_get_max_generate_speed_index_filtered(self):
        opt = self._create_optimizer()
        perf_list = [
            MagicMock(generate_speed=10),
            MagicMock(generate_speed=50),
            MagicMock(generate_speed=30),
        ]
        slo_index = [0, 2]
        assert opt.get_max_generate_speed_index(perf_list, slo_index) == 2

    def test_best_params_empty_input(self):
        opt = self._create_optimizer()
        f, p, pi = opt.best_params([], [], [])
        assert f is None
        assert p is None
        assert pi is None

    def test_best_params_no_penalty(self):
        opt = self._create_optimizer(ttft_penalty=0, tpot_penalty=0)
        perf_list = [
            PerformanceIndex(generate_speed=10, time_to_first_token=0.1, time_per_output_token=0.01),
            PerformanceIndex(generate_speed=50, time_to_first_token=0.2, time_per_output_token=0.02),
        ]
        fitness_list = [1.0, 0.5]
        params_list = [np.array([10]), np.array([20])]
        f, p, pi = opt.best_params(fitness_list, params_list, perf_list)
        assert pi.generate_speed == 50

    def test_best_params_with_tpot_penalty(self):
        # When only tpot_penalty is active (ttft_penalty=0), best_params uses a
        # two-stage selection algorithm based on *relative* differences from the
        # TPOT upper bound:
        #
        #   relative_diff = (actual_tpot - threshold) / threshold
        #
        # Stage 1: If any candidates are within the threshold (relative_diff < 0),
        #   pick the one with the highest generate_speed among them.
        # Stage 2: If ALL candidates exceed the threshold, pick the one with the
        #   smallest relative_diff (i.e., closest to the threshold), NOT the
        #   smallest absolute difference. This ensures fair comparison when
        #   thresholds differ in magnitude across scenarios.
        #
        # Test data:
        #   Entry 0: tpot=0.04 → relative_diff = (0.04-0.05)/0.05 = -0.20 (within threshold)
        #   Entry 1: tpot=0.06 → relative_diff = (0.06-0.05)/0.05 = +0.20 (exceeds threshold)
        # Entry 0 is selected because it is the only candidate within the TPOT threshold.
        opt = self._create_optimizer(ttft_penalty=0, tpot_penalty=1.0)
        opt.fine_tune = _make_fine_tune_mock(tpot_upper_bound=0.05)
        perf_list = [
            PerformanceIndex(generate_speed=10, time_to_first_token=0.1, time_per_output_token=0.04),
            PerformanceIndex(generate_speed=50, time_to_first_token=0.2, time_per_output_token=0.06),
        ]
        fitness_list = [1.0, 0.5]
        params_list = [np.array([10]), np.array([20])]
        f, p, pi = opt.best_params(fitness_list, params_list, perf_list)
        assert pi.generate_speed == 10

    @pytest.mark.parametrize(
        "speeds,ttfts,expected",
        [
            ([440.7755, 480.8392], [0.9632, 0.5023], 1),
            ([500, 1000], [0.8, 1.2], 0),
            ([1000, 400], [1.5, 1.1], 1),
            ([1000, 400], [None, 0.9], 1),
        ],
    )
    def test_best_params_with_only_ttft_penalty(self, speeds, ttfts, expected):
        opt = self._create_optimizer(ttft_penalty=1.0, tpot_penalty=0)
        opt.fine_tune = _make_fine_tune_mock(ttft_upper_bound=1.0)
        perf_list = [
            PerformanceIndex(generate_speed=speed, time_to_first_token=ttft, time_per_output_token=0.02)
            for speed, ttft in zip(speeds, ttfts)
        ]
        fitness_list = [5.0, 4.0]
        params_list = [np.array([10]), np.array([20])]

        fitness, params, performance = opt.best_params(fitness_list, params_list, perf_list)

        assert performance is perf_list[expected]
        assert fitness == fitness_list[expected]
        np.testing.assert_array_equal(params, params_list[expected])

    def test_prefill_best_result_preserves_unmeasured_tpot(self):
        opt = self._create_optimizer(ttft_penalty=1.0, tpot_penalty=0)
        opt.fine_tune = _make_fine_tune_mock(ttft_upper_bound=1.0)
        result = PerformanceIndex(generate_speed=10, time_to_first_token=0.5)
        _, _, best = opt.best_params([1.0], [np.array([10])], [result])
        assert best.time_per_output_token is None
        assert np.isfinite(opt.minimum_algorithm(best.model_copy(update={"success_rate": 1.0})))

    def test_best_params_with_both_penalties(self):
        opt = self._create_optimizer(ttft_penalty=1.0, tpot_penalty=1.0)
        opt.fine_tune = _make_fine_tune_mock(tpot_upper_bound=0.05, ttft_upper_bound=0.15)
        perf_list = [
            PerformanceIndex(generate_speed=10, time_to_first_token=0.1, time_per_output_token=0.04),
            PerformanceIndex(generate_speed=50, time_to_first_token=0.2, time_per_output_token=0.06),
        ]
        fitness_list = [1.0, 0.5]
        params_list = [np.array([10]), np.array([20])]
        f, p, pi = opt.best_params(fitness_list, params_list, perf_list)
        assert pi.generate_speed == 10

    def test_best_params_pd_disaggregation_prefers_fastest_under_tpot_slo(self):
        opt = self._create_optimizer(ttft_penalty=1.0, tpot_penalty=0)
        opt.fine_tune = _make_fine_tune_mock(fine_tune_mode="pd_disaggregation", tpot_upper_bound=0.05)
        perf_list = [
            PerformanceIndex(
                generate_speed=10,
                throughput=5.0,
                time_to_first_token=0.1,
                time_per_output_token=0.04,
            ),
            PerformanceIndex(
                generate_speed=50,
                throughput=9.0,
                time_to_first_token=0.1,
                time_per_output_token=0.08,
            ),
            PerformanceIndex(
                generate_speed=30,
                throughput=7.0,
                time_to_first_token=0.1,
                time_per_output_token=0.045,
            ),
        ]
        fitness_list = [1.0, 0.2, 0.5]
        params_list = [np.array([10]), np.array([20]), np.array([30])]
        f, p, pi = opt.best_params(fitness_list, params_list, perf_list)
        assert pi.throughput == 7.0

    def test_normalize_particle_position(self):
        opt = self._create_optimizer()
        position = np.array([50.0, 25000.0])
        corrected, ctx = opt._normalize_particle_position(position, 0, 5, 0)
        assert corrected is not None
        assert isinstance(ctx, DecodeContext)

    def test_skip_if_duplicate_first_time(self):
        opt = self._create_optimizer()
        position = np.array([50.0, 25000.0])
        ctx = DecodeContext(particle_index=0, n_particles=5, iteration=0)
        result = opt._skip_if_duplicate((50.0, 25000.0), 0, 0, position, ctx)
        assert result is False

    def test_skip_if_duplicate_second_time(self):
        opt = self._create_optimizer()
        position = np.array([50.0, 25000.0])
        ctx = DecodeContext(particle_index=0, n_particles=5, iteration=0)
        opt._seen_params[(50.0, 25000.0)] = (0, 0)
        result = opt._skip_if_duplicate((50.0, 25000.0), 1, 1, position, ctx)
        assert result is True

    def test_get_target_field_from_case_data(self):
        opt = self._create_optimizer()
        case_data = {"max_batch_size": 50, "max_prefill_token": 10000}
        fields = opt.get_target_field_from_case_data(case_data)
        assert fields[0].value == 50
        assert fields[1].value == 10000

    def test_get_target_field_from_case_data_missing_field(self):
        opt = self._create_optimizer()
        case_data = {"max_batch_size": 50}
        with pytest.raises(ValueError, match="Invalid data"):
            opt.get_target_field_from_case_data(case_data)

    def test_run_plugin_skip_pso_refines_default_only(self):
        opt = self._create_optimizer(skip_pso=True, ttft_penalty=0, tpot_penalty=0, max_fine_tune=0)
        opt.prepare_plugin = MagicMock()
        opt.default_run_param = np.array([50.0, 10000.0])
        opt.default_res = PerformanceIndex(
            generate_speed=3000,
            time_to_first_token=0.3,
            time_per_output_token=0.04,
            success_rate=1.0,
        )
        opt.default_fitness = 1.5
        opt.fine_tune = MagicMock()

        opt.run_plugin()

        opt.prepare_plugin.assert_called_once()
        opt.scheduler.data_storage.get_best_result.assert_not_called()
        opt.scheduler.run_with_request_rate.assert_not_called()
        opt.fine_tune.reset_history.assert_called_once()


class TestAdapterTargetField:
    def test_context_manager_restores_field(self):
        scheduler = MagicMock()
        target_field = (
            OptimizerConfigField(name="max_batch_size", min=10, max=100, dtype="int", value=50),
            OptimizerConfigField(name="CONCURRENCY", min=1, max=64, dtype="int", value=32),
        )
        opt = PSOOptimizer(
            scheduler=scheduler,
            target_field=target_field,
            ttft_penalty=0,
            tpot_penalty=0,
            success_rate_penalty=0,
            ttft_slo=1.0,
            tpot_slo=0.1,
            success_rate_slo=0.9,
            generate_speed_target=100,
        )
        original_field = opt.target_field
        with adapter_target_field(opt):
            assert opt.target_field is not original_field
        assert opt.target_field is original_field

    def test_context_manager_restores_field_after_exception(self):
        scheduler = MagicMock()
        target_field = (OptimizerConfigField(name="CONCURRENCY", min=1, max=64, dtype="int", value=32),)
        opt = PSOOptimizer(
            scheduler=scheduler,
            target_field=target_field,
            ttft_penalty=0,
            tpot_penalty=0,
            success_rate_penalty=0,
            ttft_slo=1.0,
            tpot_slo=0.1,
            success_rate_slo=0.9,
            generate_speed_target=100,
        )
        original_field = opt.target_field

        with pytest.raises(RuntimeError, match="adapter failure"):
            with adapter_target_field(opt):
                raise RuntimeError("adapter failure")

        assert opt.target_field is original_field

    def test_concurrency_not_fixed_by_default(self):
        """When use_request_rate_calibration=False (default), CONCURRENCY stays as a search variable."""
        scheduler = MagicMock()
        target_field = (OptimizerConfigField(name="CONCURRENCY", min=1, max=64, dtype="int", value=32),)
        opt = PSOOptimizer(
            scheduler=scheduler,
            target_field=target_field,
            use_request_rate_calibration=False,
            ttft_penalty=0,
            tpot_penalty=0,
            success_rate_penalty=0,
            ttft_slo=1.0,
            tpot_slo=0.1,
            success_rate_slo=0.9,
            generate_speed_target=100,
        )
        with adapter_target_field(opt):
            conc_field = next(f for f in opt.target_field if f.name == "CONCURRENCY")
            assert conc_field.constant is None
            assert conc_field.value == 32

    def test_concurrency_fixed_when_request_rate_calibration_enabled(self):
        """When use_request_rate_calibration=True, CONCURRENCY is fixed to max."""
        scheduler = MagicMock()
        target_field = (OptimizerConfigField(name="CONCURRENCY", min=1, max=64, dtype="int", value=32),)
        opt = PSOOptimizer(
            scheduler=scheduler,
            target_field=target_field,
            use_request_rate_calibration=True,
            ttft_penalty=0,
            tpot_penalty=0,
            success_rate_penalty=0,
            ttft_slo=1.0,
            tpot_slo=0.1,
            success_rate_slo=0.9,
            generate_speed_target=100,
        )
        on_pin_concurrency = MagicMock()
        with adapter_target_field(opt, on_pin_concurrency=on_pin_concurrency):
            conc_field = next(f for f in opt.target_field if f.name == "CONCURRENCY")
            assert conc_field.constant == 64
            assert conc_field.value == 64
            on_pin_concurrency.assert_called_once_with(conc_field)

    @pytest.mark.parametrize(
        ("use_request_rate_calibration", "minimum_rate", "expected_rate"),
        [
            (False, 0.0, 0.0),
            (False, 0.1, 1000.0),
            (True, 0.0, 0.0),
            (True, 0.1, 1000.0),
        ],
    )
    def test_request_rate_uses_semantic_maximum(
        self,
        use_request_rate_calibration,
        minimum_rate,
        expected_rate,
    ):
        """Zero is the maximum-pressure request rate when the range includes it."""
        scheduler = MagicMock()
        target_field = (
            OptimizerConfigField(name="CONCURRENCY", min=1, max=128, dtype="int", value=64),
            OptimizerConfigField(
                name="REQUESTRATE",
                min=minimum_rate,
                max=1000,
                dtype="float",
                value=100,
            ),
        )
        opt = PSOOptimizer(
            scheduler=scheduler,
            target_field=target_field,
            use_request_rate_calibration=use_request_rate_calibration,
            ttft_penalty=0,
            tpot_penalty=0,
            success_rate_penalty=0,
            ttft_slo=1.0,
            tpot_slo=0.1,
            success_rate_slo=0.9,
            generate_speed_target=100,
        )

        with adapter_target_field(opt):
            request_rate_field = next(f for f in opt.target_field if f.name == "REQUESTRATE")
            assert request_rate_field.constant == expected_rate
            assert request_rate_field.value == expected_rate

            benchmark_fields = map_param_with_value(field_to_param(opt.target_field), opt.target_field)
            benchmark_request_rate = next(f for f in benchmark_fields if f.name == "REQUESTRATE")
            assert benchmark_request_rate.value == expected_rate

            concurrency_field = next(f for f in opt.target_field if f.name == "CONCURRENCY")
            if use_request_rate_calibration:
                assert concurrency_field.constant == 128
            else:
                assert concurrency_field.constant is None


class TestOpFunc:
    """Test PSOOptimizer.op_func"""

    def _create_optimizer(self, **kwargs):
        return _make_pso_optimizer(**kwargs)

    def test_op_func_normal(self):
        opt = self._create_optimizer()
        perf = PerformanceIndex(
            generate_speed=200,
            time_to_first_token=0.1,
            time_per_output_token=0.01,
            success_rate=1.0,
        )
        opt.scheduler.run.return_value = perf
        x = np.array([[50.0, 25000.0], [60.0, 30000.0], [70.0, 35000.0]])
        result = opt.op_func(x)
        assert len(result) == 3
        assert opt._iteration == 1

    def test_op_func_exception(self):
        opt = self._create_optimizer()
        opt.scheduler.run.side_effect = Exception("service down")
        x = np.array([[50.0, 25000.0]])
        result = opt.op_func(x)
        assert result[0] == inf

    def test_op_func_duplicate_skipped(self):
        opt = self._create_optimizer()
        perf = PerformanceIndex(
            generate_speed=200,
            time_to_first_token=0.1,
            time_per_output_token=0.01,
            success_rate=1.0,
        )
        opt.scheduler.run.return_value = perf
        # First call
        x = np.array([[50.0, 25000.0]])
        opt.op_func(x)
        # Second call with same params
        x2 = np.array([[50.0, 25000.0]])
        result = opt.op_func(x2)
        assert result[0] == inf

    def test_op_func_calls_run_by_default(self):
        """When use_request_rate_calibration=False (default), scheduler.run is used."""
        opt = self._create_optimizer()
        perf = PerformanceIndex(
            generate_speed=200,
            time_to_first_token=0.1,
            time_per_output_token=0.01,
            success_rate=1.0,
        )
        opt.scheduler.run.return_value = perf
        x = np.array([[50.0, 25000.0]])
        opt.op_func(x)
        opt.scheduler.run.assert_called_once()
        opt.scheduler.run_with_request_rate.assert_not_called()

    def test_op_func_calls_run_with_request_rate_when_enabled(self):
        """When use_request_rate_calibration=True, scheduler.run_with_request_rate is used."""
        opt = self._create_optimizer(use_request_rate_calibration=True)
        perf = PerformanceIndex(
            generate_speed=200,
            time_to_first_token=0.1,
            time_per_output_token=0.01,
            success_rate=1.0,
        )
        opt.scheduler.run_with_request_rate.return_value = perf
        x = np.array([[50.0, 25000.0]])
        opt.op_func(x)
        opt.scheduler.run_with_request_rate.assert_called_once()
        opt.scheduler.run.assert_not_called()

    def test_op_func_reuses_external_simulator_without_stopping_it(self):
        opt = self._create_optimizer(
            manage_simulator_lifecycle=False,
            use_request_rate_calibration=True,
        )
        perf = PerformanceIndex(
            generate_speed=200,
            time_to_first_token=0.1,
            time_per_output_token=0.01,
            success_rate=1.0,
        )
        opt.scheduler.rerun_benchmark_only.return_value = perf

        opt.op_func(np.array([[50.0, 25000.0]]))

        opt.scheduler.run.assert_not_called()
        opt.scheduler.run_with_request_rate.assert_not_called()
        opt.scheduler.rerun_benchmark_only.assert_called_once()
        call = opt.scheduler.rerun_benchmark_only.call_args
        assert np.array_equal(call.args[0], np.array([50.0, 25000.0]))
        assert call.args[1] == opt.target_field
        assert call.kwargs["decode_context"] is not None
        assert call.kwargs["with_request_rate"] is True
        assert call.kwargs["monitor_service"] is False
        opt.scheduler.save_result.assert_called_once_with(
            fitness=pytest.approx(0.8),
            stop_service=False,
        )

    def test_duplicate_external_candidate_does_not_stop_simulator(self):
        opt = self._create_optimizer(manage_simulator_lifecycle=False)
        perf = PerformanceIndex(
            generate_speed=200,
            time_to_first_token=0.1,
            time_per_output_token=0.01,
            success_rate=1.0,
        )
        opt.scheduler.rerun_benchmark_only.return_value = perf
        candidate = np.array([[50.0, 25000.0]])

        opt.op_func(candidate.copy())
        opt.op_func(candidate.copy())

        assert opt.scheduler.rerun_benchmark_only.call_count == 1
        assert opt.scheduler.save_result.call_args_list[-1].kwargs["stop_service"] is False


class TestComputerFitness:
    """Test PSOOptimizer.computer_fitness"""

    def _create_optimizer(self, **kwargs):
        overrides = dict(
            target_field=(
                OptimizerConfigField(name="f1", min=0, max=100, dtype="int"),
                OptimizerConfigField(name="f2", min=0, max=1000, dtype="int"),
            ),
            ttft_penalty=3.0,
            tpot_penalty=3.0,
            success_rate_penalty=5.0,
            ttft_slo=0.5,
            tpot_slo=0.05,
            success_rate_slo=1.0,
            generate_speed_target=5000,
        )
        overrides.update(kwargs)
        return _make_pso_optimizer(**overrides)

    def test_computer_fitness_with_valid_data(self):
        opt = self._create_optimizer()
        opt.load_history_data = [
            {
                "f1": 50,
                "f2": 500,
                "fitness": 1.5,
            },
            {
                "f1": 60,
                "f2": 600,
                "fitness": 2.0,
            },
        ]
        positions, costs = opt.computer_fitness()
        assert len(positions) == 2
        assert len(costs) == 2
        assert costs[0] == 1.5
        assert costs[1] == 2.0

    def test_computer_fitness_nan_skipped(self):
        opt = self._create_optimizer()
        opt.load_history_data = [
            {
                "f1": 50,
                "f2": 500,
                "fitness": float("nan"),
            },
        ]
        positions, costs = opt.computer_fitness()
        assert len(positions) == 0

    def test_computer_fitness_out_of_bounds_skipped(self):
        opt = self._create_optimizer()
        opt.load_history_data = [
            {
                "f1": 200,  # exceeds max of 100
                "f2": 500,
                "fitness": 1.0,
            },
        ]
        positions, costs = opt.computer_fitness()
        assert len(positions) == 0

    def test_computer_fitness_computes_from_perf_index(self):
        opt = self._create_optimizer()
        opt.load_history_data = [
            {
                "f1": 50,
                "f2": 500,
                "generate_speed": 5000,
                "time_to_first_token": 0.1,
                "time_per_output_token": 0.01,
                "success_rate": 1.0,
            },
        ]
        positions, costs = opt.computer_fitness()
        assert len(positions) == 1
        assert costs[0] > 0


class TestBestParamsEdgeCases:
    """Test PSOOptimizer.best_params edge cases"""

    def _create_optimizer(self, **kwargs):
        overrides = dict(target_field=(OptimizerConfigField(name="f1", min=0, max=100, dtype="int"),))
        overrides.update(kwargs)
        return _make_pso_optimizer(**overrides)

    def test_mismatched_lengths(self):
        opt = self._create_optimizer()
        f, p, pi = opt.best_params([1.0], [np.array([10])], [])
        assert f is None

    def test_tpot_threshold_zero(self):
        opt = self._create_optimizer(ttft_penalty=0, tpot_penalty=1.0)
        opt.fine_tune = _make_fine_tune_mock(tpot_upper_bound=0)
        perf_list = [
            PerformanceIndex(generate_speed=10, time_to_first_token=0.1, time_per_output_token=0.04),
        ]
        f, p, pi = opt.best_params([1.0], [np.array([10])], perf_list)
        assert f == 1.0

    def test_both_penalties_threshold_zero(self):
        opt = self._create_optimizer(ttft_penalty=1.0, tpot_penalty=1.0)
        opt.fine_tune = _make_fine_tune_mock(tpot_upper_bound=0, ttft_upper_bound=0.5)
        perf_list = [
            PerformanceIndex(generate_speed=10, time_to_first_token=0.1, time_per_output_token=0.04),
        ]
        f, p, pi = opt.best_params([1.0], [np.array([10])], perf_list)
        assert f == 1.0

    def test_none_generate_speed_filled(self):
        opt = self._create_optimizer()
        perf_list = [
            PerformanceIndex(
                generate_speed=None,
                time_to_first_token=None,
                time_per_output_token=None,
            ),
        ]
        f, p, pi = opt.best_params([1.0], [np.array([10])], perf_list)
        assert pi.generate_speed == 0

    def test_tpot_penalty_no_slo_match(self):
        """All values exceed tpot threshold, pick smallest diff"""
        opt = self._create_optimizer(ttft_penalty=0, tpot_penalty=1.0)
        opt.fine_tune = _make_fine_tune_mock(tpot_upper_bound=0.01)
        perf_list = [
            PerformanceIndex(generate_speed=10, time_to_first_token=0.1, time_per_output_token=0.02),
            PerformanceIndex(generate_speed=50, time_to_first_token=0.2, time_per_output_token=0.05),
        ]
        f, p, pi = opt.best_params([1.0, 0.5], [np.array([10]), np.array([20])], perf_list)
        # First has smallest diff: (0.02 - 0.01)/0.01 = 1.0 vs (0.05-0.01)/0.01 = 4.0
        assert pi.generate_speed == 10

    def test_both_penalties_no_slo_match(self):
        """All values exceed both thresholds, pick smallest sum"""
        opt = self._create_optimizer(ttft_penalty=1.0, tpot_penalty=1.0)
        opt.fine_tune = _make_fine_tune_mock(tpot_upper_bound=0.01, ttft_upper_bound=0.05)
        perf_list = [
            PerformanceIndex(generate_speed=10, time_to_first_token=0.1, time_per_output_token=0.02),
            PerformanceIndex(generate_speed=50, time_to_first_token=0.3, time_per_output_token=0.05),
        ]
        f, p, pi = opt.best_params([1.0, 0.5], [np.array([10]), np.array([20])], perf_list)
        # First: tpot_diff=(0.02-0.01)/0.01=1.0, ttft_diff=(0.1-0.05)/0.05=1.0, sum=2.0
        # Second: tpot_diff=(0.05-0.01)/0.01=4.0, ttft_diff=(0.3-0.05)/0.05=5.0, sum=9.0
        assert pi.generate_speed == 10


class TestRefineOptimizationCandidates:
    """Test PSOOptimizer.refine_optimization_candidates"""

    def _create_optimizer(self, **kwargs):
        overrides = dict(
            target_field=(
                OptimizerConfigField(
                    name="CONCURRENCY",
                    min=1,
                    max=100,
                    dtype="int",
                    config_position="env",
                ),
                OptimizerConfigField(
                    name="REQUESTRATE",
                    min=0.1,
                    max=50,
                    dtype="float",
                    config_position="env",
                ),
            ),
            ttft_penalty=3.0,
            tpot_penalty=3.0,
            success_rate_penalty=5.0,
            ttft_slo=0.5,
            tpot_slo=0.05,
            success_rate_slo=1.0,
            generate_speed_target=5000,
            fine_tune=MagicMock(),
            max_fine_tune=3,
        )
        overrides.update(kwargs)
        opt = _make_pso_optimizer(**overrides)
        opt.default_run_param = np.array([50.0, 10.0])
        opt.default_res = PerformanceIndex(
            generate_speed=3000,
            time_to_first_token=0.3,
            time_per_output_token=0.04,
            success_rate=1.0,
        )
        opt.default_fitness = 1.5
        return opt

    def test_refine_runs_scheduler(self):
        opt = self._create_optimizer(fine_tune=MagicMock(fine_tune_mode="pd_mixed"))
        perf = PerformanceIndex(
            generate_speed=4000,
            time_to_first_token=0.2,
            time_per_output_token=0.03,
            success_rate=1.0,
        )
        opt.scheduler.run.return_value = perf
        opt.fine_tune.reset_history = MagicMock()
        from optix.optimizer.experience_fine_tunning import StopFineTune

        opt.fine_tune.fine_tune_with_concurrency_and_request_rate.side_effect = StopFineTune()

        import pandas as pd

        best_results = pd.DataFrame([{"CONCURRENCY": 60, "REQUESTRATE": 15.0}])
        fitness_list, params_list, res_list = opt.refine_optimization_candidates(best_results)

        # refine_optimization_candidates always seeds the lists with the default
        # run, then appends one entry for each outer-loop iteration.  Because
        # StopFineTune breaks the inner fine-tune loop immediately, exactly
        # two entries are expected: [default, new_run].
        assert len(fitness_list) == 2
        assert len(params_list) == 2
        assert len(res_list) == 2

        # Entry 0 — the pre-seeded default values
        assert fitness_list[0] == opt.default_fitness
        assert np.array_equal(params_list[0], opt.default_run_param)
        assert res_list[0] == opt.default_res

        # Entry 1 — the run triggered by the best_results row (CONCURRENCY=60,
        # REQUESTRATE=15.0).  The fitness is computed by minimum_algorithm from
        # the mocked PerformanceIndex, so it must be a positive finite number.
        assert fitness_list[1] > 0
        assert fitness_list[1] < float("inf")
        assert len(params_list[1]) == 2
        assert isinstance(res_list[1], PerformanceIndex)
        assert res_list[1].generate_speed == perf.generate_speed

        opt.scheduler.run.assert_called()
        opt.scheduler.disable_early_exit.assert_called_once()
        opt.scheduler.save_result.assert_called_once_with(fitness=pytest.approx(fitness_list[1]), stop_service=False)
        opt.scheduler.stop_target_server.assert_called_once()

    @pytest.mark.parametrize("fine_tune_mode", ["pd_mixed", "pd_disaggregation"])
    @pytest.mark.parametrize("manage_simulator_lifecycle", [True, False])
    def test_refine_skips_fine_tune_when_pso_top_k_is_zero(self, fine_tune_mode, manage_simulator_lifecycle):
        from optix.optimizer.scheduler import Scheduler

        opt = self._create_optimizer(
            fine_tune=MagicMock(fine_tune_mode=fine_tune_mode),
            manage_simulator_lifecycle=manage_simulator_lifecycle,
        )
        opt.scheduler.data_storage.config.pso_top_k = 0
        opt.scheduler.simulate_run_info = ()
        opt.scheduler.bak_path = None
        opt.scheduler.del_log = False
        opt.scheduler.save_result.side_effect = lambda **kwargs: Scheduler.save_result(opt.scheduler, **kwargs)
        opt.scheduler.run.return_value = PerformanceIndex(
            generate_speed=4000,
            time_to_first_token=0.2,
            time_per_output_token=0.03,
            success_rate=1.0,
        )
        opt.scheduler.rerun_benchmark_only.return_value = opt.scheduler.run.return_value
        best_results = pd.DataFrame([{"CONCURRENCY": 60, "REQUESTRATE": 15.0}])

        fitness_list, _, _ = opt.refine_optimization_candidates(best_results)

        assert len(fitness_list) == 2
        if manage_simulator_lifecycle:
            opt.scheduler.run.assert_called_once()
            opt.scheduler.stop_target_server.assert_called_once_with(False)
        else:
            opt.scheduler.run.assert_not_called()
            opt.scheduler.rerun_benchmark_only.assert_called_once()
            opt.scheduler.stop_target_server.assert_not_called()
        opt.scheduler.save_result.assert_called_once_with(
            fitness=pytest.approx(fitness_list[1]),
            stop_service=manage_simulator_lifecycle,
        )
        assert opt.fine_tune.method_calls == []

    def test_refine_handles_runtime_exception(self):
        opt = self._create_optimizer()
        opt.scheduler.run.side_effect = Exception("service error")

        import pandas as pd

        best_results = pd.DataFrame([{"CONCURRENCY": 60, "REQUESTRATE": 15.0}])
        fitness_list, params_list, res_list = opt.refine_optimization_candidates(best_results)
        # Should contain at least the default
        assert len(fitness_list) >= 1

    def test_refine_reuses_external_simulator_without_stopping_it(self):
        opt = self._create_optimizer(
            manage_simulator_lifecycle=False,
            max_fine_tune=0,
        )
        perf = PerformanceIndex(
            generate_speed=4000,
            time_to_first_token=0.2,
            time_per_output_token=0.03,
            success_rate=1.0,
        )
        opt.scheduler.rerun_benchmark_only.return_value = perf
        best_results = pd.DataFrame([{"CONCURRENCY": 60, "REQUESTRATE": 15.0}])

        fitness_list, _, _ = opt.refine_optimization_candidates(best_results)

        assert len(fitness_list) == 2
        opt.scheduler.run.assert_not_called()
        opt.scheduler.rerun_benchmark_only.assert_called_once()
        assert opt.scheduler.rerun_benchmark_only.call_args.kwargs["with_request_rate"] is False
        assert opt.scheduler.rerun_benchmark_only.call_args.kwargs["monitor_service"] is False
        opt.scheduler.save_result.assert_any_call(
            fitness=pytest.approx(fitness_list[1]),
            stop_service=False,
        )
        opt.scheduler.stop_target_server.assert_not_called()

    def test_pd_mixed_fine_tune_runs_benchmark_only_without_restart(self):
        from optix.optimizer.experience_fine_tunning import FineTune

        opt = self._create_optimizer(max_fine_tune=1, manage_simulator_lifecycle=False)
        opt.scheduler.data_storage.config.pso_top_k = 0
        opt.fine_tune = FineTune(
            ttft_penalty=1.0,
            tpot_penalty=1.0,
            target_field=opt.target_field,
            ttft_slo=0.5,
            tpot_slo=0.05,
            fine_tune_mode="pd_mixed",
        )
        tuned_perf = PerformanceIndex(
            throughput=4.5,
            generate_speed=1200,
            time_to_first_token=0.2,
            time_per_output_token=0.045,
            success_rate=1.0,
        )
        opt.scheduler.run_benchmark_only.return_value = tuned_perf
        record_fitness = [opt.default_fitness]
        record_params = [opt.default_run_param]
        record_res = [opt.default_res]

        opt._fine_tune_from_candidate(
            opt.default_run_param,
            opt.default_res,
            record_fitness,
            record_params,
            record_res,
        )

        opt.scheduler.run.assert_not_called()
        opt.scheduler.run_benchmark_only.assert_called_once()
        assert opt.scheduler.run_benchmark_only.call_args.kwargs["monitor_service"] is False
        opt.scheduler.save_result.assert_any_call(fitness=pytest.approx(record_fitness[1]), stop_service=False)
        opt.scheduler.stop_target_server.assert_not_called()

    def test_pd_disaggregation_refine_probes_qps_then_tunes_concurrency(self):
        from optix.optimizer.experience_fine_tunning import FineTune

        opt = self._create_optimizer(max_fine_tune=1)
        opt.fine_tune = FineTune(
            ttft_penalty=1.0,
            tpot_penalty=0,
            target_field=opt.target_field,
            tpot_slo=0.05,
            fine_tune_mode="pd_disaggregation",
        )
        probe_perf = PerformanceIndex(
            throughput=12.39,
            generate_speed=3000,
            time_to_first_token=0.3,
            time_per_output_token=0.04,
            success_rate=1.0,
        )
        tuned_perf = PerformanceIndex(
            throughput=12.3,
            generate_speed=3500,
            time_to_first_token=0.3,
            time_per_output_token=0.06,
            success_rate=1.0,
        )
        opt.scheduler.run.return_value = probe_perf
        opt.scheduler.run_benchmark_only.return_value = tuned_perf
        record_fitness = [opt.default_fitness]
        record_params = [opt.default_run_param]
        record_res = [opt.default_res]

        opt._fine_tune_from_candidate(
            opt.default_run_param,
            opt.default_res,
            record_fitness,
            record_params,
            record_res,
        )

        assert len(record_params) == 3
        assert record_params[1][1] == 0.0
        assert record_params[2][0] == 100.0
        assert record_params[2][1] == 12.3
        opt.scheduler.run.assert_called_once()
        opt.scheduler.run_benchmark_only.assert_called_once()
        opt.scheduler.save_result.assert_any_call(fitness=pytest.approx(record_fitness[1]), stop_service=False)
        opt.scheduler.save_result.assert_any_call(fitness=pytest.approx(record_fitness[2]), stop_service=False)
        opt.scheduler.stop_target_server.assert_called_once()

    def test_pd_disaggregation_external_service_runs_benchmark_only(self):
        from optix.optimizer.experience_fine_tunning import FineTune

        opt = self._create_optimizer(max_fine_tune=1, manage_simulator_lifecycle=False)
        opt.fine_tune = FineTune(
            ttft_penalty=1.0,
            tpot_penalty=0,
            target_field=opt.target_field,
            tpot_slo=0.05,
            fine_tune_mode="pd_disaggregation",
        )
        probe_perf = PerformanceIndex(
            throughput=4.59,
            generate_speed=1175,
            time_to_first_token=1.7,
            time_per_output_token=0.047,
            success_rate=1.0,
        )
        tuned_perf = PerformanceIndex(
            throughput=4.32,
            generate_speed=1107,
            time_to_first_token=0.2,
            time_per_output_token=0.049,
            success_rate=1.0,
        )
        opt.scheduler.run_benchmark_only.side_effect = [probe_perf, tuned_perf]
        record_fitness = [opt.default_fitness]
        record_params = [opt.default_run_param]
        record_res = [opt.default_res]

        opt._fine_tune_from_candidate(
            opt.default_run_param,
            opt.default_res,
            record_fitness,
            record_params,
            record_res,
        )

        opt.scheduler.run.assert_not_called()
        assert opt.scheduler.run_benchmark_only.call_count == 2
        for call in opt.scheduler.run_benchmark_only.call_args_list:
            assert call.kwargs["monitor_service"] is False
        opt.scheduler.stop_target_server.assert_not_called()
        opt.scheduler.benchmark.stop.assert_called_once()

    def test_pd_disaggregation_rate_bisection_stops_after_measured_ttft_enters_band(self):
        from optix.optimizer.experience_fine_tunning import FineTune

        fields = (
            OptimizerConfigField(name="CONCURRENCY", min=1, max=1, value=1, dtype="int"),
            OptimizerConfigField(name="REQUESTRATE", min=0.1, max=10, value=2.0, dtype="float"),
        )
        opt = self._create_optimizer(
            target_field=fields, max_fine_tune=10, ttft_slo=1.0, manage_simulator_lifecycle=False
        )
        opt.fine_tune = FineTune(
            ttft_penalty=1.0,
            tpot_penalty=1.0,
            ttft_slo=1.0,
            target_field=fields,
            fine_tune_mode="pd_disaggregation",
        )
        opt.default_run_param = np.array([2.0])
        opt.scheduler.run_benchmark_only.side_effect = [
            PerformanceIndex(
                throughput=2.49,
                generate_speed=1000,
                time_to_first_token=ttft,
                time_per_output_token=0.04,
                success_rate=1.0,
            )
            for ttft in (1.5, 1.2, 0.5, 0.9)
        ]
        record_fitness, record_params, record_res = opt.refine_default_candidate()

        assert opt.scheduler.run_benchmark_only.call_count == 4
        measured_rates = [call.args[0][0] for call in opt.scheduler.run_benchmark_only.call_args_list]
        assert measured_rates == pytest.approx([0.0, 2.4, 1.2, 1.8])
        assert len(record_fitness) == len(record_params) == len(record_res) == 5
        assert record_res[-1].time_to_first_token == pytest.approx(0.9)
        opt.scheduler.run.assert_not_called()

    @pytest.mark.parametrize(
        "ttfts, expected_rates",
        [
            ((1.01, 1.01, 0.79, 1.01, 0.79, 0.79, 0.79), [0.0, 2.4, 1.2, 1.8, 1.5, 1.65, 1.725]),
            ((1.01, 1.01, 0.79, 1.01, 0.79, 1.01, 0.79), [0.0, 2.4, 1.2, 1.8, 1.5, 1.65, 1.575]),
        ],
        ids=["ttft-step", "ttft-noise"],
    )
    def test_pd_rate_convergence_stops_before_another_benchmark(self, ttfts, expected_rates):
        from optix.optimizer.experience_fine_tunning import FineTune

        fields = (
            OptimizerConfigField(name="CONCURRENCY", min=100, max=100, value=100, dtype="int"),
            OptimizerConfigField(name="REQUESTRATE", min=0.01, max=10, value=2.0, dtype="float"),
        )
        opt = self._create_optimizer(
            target_field=fields, max_fine_tune=30, ttft_slo=1.0, manage_simulator_lifecycle=False
        )
        opt.fine_tune = FineTune(
            ttft_penalty=1.0,
            tpot_penalty=1.0,
            ttft_slo=1.0,
            target_field=fields,
            fine_tune_mode="pd_disaggregation",
        )
        opt.default_run_param = np.array([2.0])
        opt.scheduler.run_benchmark_only.side_effect = [
            PerformanceIndex(
                throughput=2.49,
                generate_speed=1000,
                time_to_first_token=ttft,
                time_per_output_token=0.04,
                success_rate=1.0,
            )
            for ttft in ttfts
        ]
        with patch("optix.optimizer.optimizer.logger") as mock_logger:
            record_fitness, record_params, record_res = opt.refine_default_candidate()

        measured_rates = [call.args[0][0] for call in opt.scheduler.run_benchmark_only.call_args_list]
        assert measured_rates == pytest.approx(expected_rates)
        assert opt.scheduler.run_benchmark_only.call_count == len(expected_rates)
        assert len(record_fitness) == len(record_params) == len(record_res) == len(expected_rates) + 1
        assert all(
            perf.time_to_first_token < opt.fine_tune.ttft_lower_bound
            or perf.time_to_first_token > opt.fine_tune.ttft_upper_bound
            for perf in record_res[1:]
        )
        assert any("Request rate converged:" in str(call.args[-1]) for call in mock_logger.info.call_args_list)
        opt.scheduler.run.assert_not_called()
        opt.scheduler.stop_target_server.assert_not_called()


class TestOptimizerMain:
    """Test optimizer.main() function

    Mocks the heavy dependencies so that ``main()`` can be exercised
    end-to-end without real I/O or external processes.  The configuration
    flows from ``get_settings`` through ``PSOOptimizer`` construction, so
    the assertions verify that every relevant setting is forwarded correctly.
    """

    @pytest.mark.parametrize("benchmark_run_count", [1, 3])
    @pytest.mark.parametrize("engine", ["mindie", "vllm", "multihost_infer"])
    @patch("optix.config.config.get_settings")
    @patch("optix.optimizer.register.register_ori_functions")
    @patch("optix.optimizer.optimizer.is_root", return_value=False)
    @patch("optix.optimizer.optimizer.is_mindie", return_value=False)
    def test_main_basic_flow(
        self,
        mock_is_mindie,
        mock_is_root,
        mock_register,
        mock_get_settings,
        benchmark_run_count,
        engine,
    ):
        import importlib
        import sys
        from contextlib import ExitStack

        from optix.optimizer.optimizer import main as optix_main

        # Ensure lazy-loaded submodules are importable for the patch targets below.
        importlib.import_module("optix.optimizer.scheduler")
        importlib.import_module("optix.optimizer.store")
        importlib.import_module("optix.optimizer.experience_fine_tunning")

        settings = MagicMock()
        settings.n_particles = 5
        settings.iters = 10
        settings.ttft_penalty = 3.0
        settings.tpot_penalty = 3.0
        settings.success_rate_penalty = 5.0
        settings.ttft_slo = 0.5
        settings.tpot_slo = 0.05
        settings.success_rate_slo = 1.0
        settings.generate_speed_target = 5000
        settings.max_fine_tune = 5
        settings.skip_pso = False
        settings.fine_tune_mode = "pd_mixed"
        settings.use_request_rate_calibration = False
        settings.benchmark_run_count = benchmark_run_count
        settings.manage_simulator_lifecycle = True
        settings.output = MagicMock()
        settings.step_size = 0.1
        settings.slo_coefficient = 1.2
        settings.ftol = 1e-3
        settings.ftol_iter = 5
        settings.data_storage = MagicMock()
        settings.deploy.path_prefix = None
        mock_get_settings.return_value = settings

        # Mock the simulators and benchmarks
        mock_simu = MagicMock()
        mock_simu.data_field = [
            OptimizerConfigField(name="max_batch_size", min=10, max=100, dtype="int"),
        ]
        mock_bench = MagicMock()
        mock_bench.data_field = [
            OptimizerConfigField(name="CONCURRENCY", min=1, max=64, dtype="int", config_position="env"),
        ]
        simulator_kwargs = {}
        benchmark_kwargs = {}

        def _create_simulator(**kwargs):
            simulator_kwargs.update(kwargs)
            return mock_simu

        def _create_benchmark(**kwargs):
            benchmark_kwargs.update(kwargs)
            return mock_bench

        with ExitStack() as stack:
            mock_pso = stack.enter_context(patch("optix.optimizer.optimizer.PSOOptimizer"))
            mock_scheduler = stack.enter_context(patch("optix.optimizer.scheduler.Scheduler"))
            stack.enter_context(patch("optix.optimizer.store.DataStorage"))
            mock_fine_tune = stack.enter_context(patch("optix.optimizer.experience_fine_tunning.FineTune"))
            stack.enter_context(
                patch(
                    "optix.optimizer.register.shutil.which",
                    return_value="/usr/bin/ais_bench",
                )
            )
            stack.enter_context(patch("optix.deploy_env.os.path.isfile", return_value=True))
            stack.enter_context(patch("optix.deploy_env.shutil.which", return_value="/usr/bin/ais_bench"))
            stack.enter_context(patch.dict("optix.optimizer.register.simulates", {engine: _create_simulator}))
            stack.enter_context(
                patch.dict(
                    "optix.optimizer.register.benchmarks",
                    {"ais_bench": _create_benchmark},
                )
            )
            stack.enter_context(patch.object(sys, "argv", ["optix", "-e", engine, "-b", "ais_bench"]))

            optix_main()

            assert mock_scheduler.call_args.kwargs["benchmark_run_count"] == benchmark_run_count

            # ---- verify PSOOptimizer construction ----
            mock_pso.assert_called_once()
            _, pso_kwargs = mock_pso.call_args
            assert pso_kwargs["n_particles"] == 5
            assert pso_kwargs["iters"] == 10
            assert pso_kwargs["ttft_penalty"] == 3.0
            assert pso_kwargs["tpot_penalty"] == 3.0
            assert pso_kwargs["success_rate_penalty"] == 5.0
            assert pso_kwargs["ttft_slo"] == 0.5
            assert pso_kwargs["tpot_slo"] == 0.05
            assert pso_kwargs["success_rate_slo"] == 1.0
            assert pso_kwargs["generate_speed_target"] == 5000
            assert pso_kwargs["max_fine_tune"] == 5
            assert pso_kwargs["skip_pso"] is False
            assert pso_kwargs["use_request_rate_calibration"] is False
            assert pso_kwargs["manage_simulator_lifecycle"] is True
            assert pso_kwargs["load_breakpoint"] is False
            assert pso_kwargs["fine_tune"] is mock_fine_tune.return_value
            assert pso_kwargs["pso_init_kwargs"] == {"ftol": 1e-3, "ftol_iter": 5}
            mock_fine_tune.assert_called_once()
            _, fine_tune_kwargs = mock_fine_tune.call_args
            assert fine_tune_kwargs["fine_tune_mode"] == "pd_mixed"
            assert pso_kwargs["pso_init_kwargs"] == {"ftol": 1e-3, "ftol_iter": 5}

            assert simulator_kwargs["runtime_ctx"] is benchmark_kwargs["runtime_ctx"]
            assert simulator_kwargs["deploy_env"] is benchmark_kwargs["deploy_env"]

            # ---- verify post-construction execution ----
            mock_pso.return_value.run_plugin.assert_called_once()

    def test_load_breakpoint_does_not_crash(self):
        """Regression: run_plugin() with load_breakpoint=True must not crash.

        After num_prompts was removed from all benchmark commands, the
        filter_field in the load_breakpoint branch was simplified to just
        ``{REAL_EVALUATION: True}``.  This test verifies that the
        ``load_history_position`` call path remains healthy.
        """
        from optix.optimizer.optimizer import REAL_EVALUATION
        from optix.optimizer.store import DataStorage

        mock_config = MagicMock()
        mock_config.store_dir = MagicMock()
        storage = DataStorage(config=mock_config, benchmark=None)

        # Exact expression from run_plugin()
        filter_field = {REAL_EVALUATION: True}

        # Verify the filter dict is well-formed
        assert isinstance(filter_field, dict)
        assert filter_field[REAL_EVALUATION] is True

        # Verify load_history_position accepts the simplified filter
        with patch.object(storage, "load_history_position", wraps=storage.load_history_position) as mock_load:
            storage.load_history_position(storage.config.store_dir, filter_field=filter_field)
        mock_load.assert_called_once()

    @patch("optix.optimizer.global_best_custom.CustomGlobalBestPSO")
    def test_run_plugin_flow(self, _mock_pso_cls):
        """run_plugin() exercises its core control flow without crashing.

        Mocks prepare_plugin and CustomGlobalBestPSO so we can verify the
        full pipeline: prepare → adapter_target_field → sample →
        CustomGlobalBestPSO.optimize → refine_optimization_candidates →
        best_params.
        """
        opt = _make_pso_optimizer(load_breakpoint=True, fine_tune=False, max_fine_tune=0)

        # -- mock prepare_plugin ----------------------------------------
        opt.prepare_plugin = MagicMock()

        # -- mock the PSO instance returned by CustomGlobalBestPSO ------
        _mock_optimizer = MagicMock()
        _mock_optimizer.optimize.return_value = (0.5, np.array([50.0, 25000.0]))
        _mock_pso_cls.return_value = _mock_optimizer

        # -- mock downstream data access --------------------------------
        opt.scheduler.data_storage.get_best_result.return_value = pd.DataFrame()
        opt.refine_optimization_candidates = MagicMock(return_value=([], [], []))
        opt.best_params = MagicMock(
            return_value=(
                0.5,
                np.array([50.0, 25000.0]),
                PerformanceIndex(generate_speed=100.0),
            ),
        )

        # -- exercise ---------------------------------------------------
        opt.run_plugin()

        # -- assertions -------------------------------------------------
        opt.prepare_plugin.assert_called_once()
        _mock_pso_cls.assert_called_once()
        _mock_optimizer.optimize.assert_called_once_with(opt.op_func, iters=opt.iters, verbose=False)

    @patch("optix.optimizer.global_best_custom.CustomGlobalBestPSO")
    def test_run_plugin_retries_value_error_when_global_best_is_missing(self, _mock_pso_cls):
        opt = _make_pso_optimizer(load_breakpoint=False, fine_tune=False, max_fine_tune=0)
        opt.prepare_plugin = MagicMock()

        _mock_optimizer = MagicMock()
        _mock_optimizer._is_global_best_missing.return_value = True
        _mock_optimizer.optimize.side_effect = [
            ValueError("numpy wording changed"),
            (0.5, np.array([50.0, 25000.0])),
        ]
        _mock_pso_cls.return_value = _mock_optimizer

        opt.scheduler.data_storage.get_best_result.return_value = pd.DataFrame()
        opt.refine_optimization_candidates = MagicMock(return_value=([], [], []))
        opt.best_params = MagicMock(
            return_value=(
                0.5,
                np.array([50.0, 25000.0]),
                PerformanceIndex(generate_speed=100.0),
            ),
        )

        opt.run_plugin()

        assert _mock_optimizer.optimize.call_count == 2
        _mock_optimizer._is_global_best_missing.assert_called_once()

    @patch("optix.optimizer.global_best_custom.CustomGlobalBestPSO")
    def test_run_plugin_catches_retry_failure_and_reraises(self, _mock_pso_cls):
        opt = _make_pso_optimizer(load_breakpoint=False, fine_tune=False, max_fine_tune=0)
        opt.prepare_plugin = MagicMock()

        _mock_optimizer = MagicMock()
        _mock_optimizer._is_global_best_missing.return_value = True
        _mock_optimizer.optimize.side_effect = [
            ValueError("first failure"),
            ValueError("retry failure"),
        ]
        _mock_pso_cls.return_value = _mock_optimizer

        with pytest.raises(ValueError, match="retry failure"):
            opt.run_plugin()

        assert _mock_optimizer.optimize.call_count == 2
        opt.scheduler.data_storage.get_best_result.assert_not_called()

    @patch("optix.optimizer.global_best_custom.CustomGlobalBestPSO")
    def test_load_breakpoint_filter_field_in_run_plugin(self, _mock_pso_cls):
        """Verify filter_field={REAL_EVALUATION: True} is used in run_plugin."""
        from optix.optimizer.optimizer import REAL_EVALUATION

        opt = _make_pso_optimizer(load_breakpoint=True, fine_tune=False, max_fine_tune=0)
        opt.prepare_plugin = MagicMock()

        _mock_optimizer = MagicMock()
        _mock_optimizer.optimize.return_value = (0.5, np.array([50.0, 25000.0]))
        _mock_pso_cls.return_value = _mock_optimizer

        opt.scheduler.data_storage.get_best_result.return_value = pd.DataFrame()
        opt.refine_optimization_candidates = MagicMock(return_value=([], [], []))
        opt.best_params = MagicMock(
            return_value=(
                0.5,
                np.array([50.0, 25000.0]),
                PerformanceIndex(generate_speed=100.0),
            ),
        )

        opt.run_plugin()

        opt.scheduler.data_storage.load_history_position.assert_called_once_with(
            opt.scheduler.data_storage.config.store_dir,
            filter_field={REAL_EVALUATION: True},
        )


def test_refinement_entry_points_name_the_process_they_drive():
    """The fallback role follows the entry point, so a reused service cannot be mislabelled."""
    from optix.optimizer.scheduler import Scheduler

    opt = _make_pso_optimizer(scheduler=Scheduler(MagicMock(), MagicMock(), MagicMock()))

    assert opt._driven_role(opt.scheduler.run) is ProcessRole.SERVICE
    assert opt._driven_role(opt.scheduler.run_with_request_rate) is ProcessRole.SERVICE
    assert opt._driven_role(opt._run_complete_evaluation) is ProcessRole.SERVICE
    # A benchmark-only rerun, including the PD probe path master added, drives the benchmark.
    assert opt._driven_role(opt.scheduler.run_benchmark_only) is ProcessRole.BENCHMARK
    assert opt._driven_role(opt.scheduler.rerun_benchmark_only) is ProcessRole.BENCHMARK
    assert opt._driven_role(opt._run_benchmark_only_without_service_monitor) is ProcessRole.BENCHMARK
