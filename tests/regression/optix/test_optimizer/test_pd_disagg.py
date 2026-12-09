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

"""Tests for the built-in PD disaggregation tuning workflow."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from optix.config.config import (
    ClusterMachine,
    OptimizerConfigField,
    PdDisaggConfig,
    PdDisaggPhaseConfig,
    PerformanceIndex,
    Settings,
)
from optix.optimizer.errors import PdDisaggError
from optix.optimizer.outcome import OptimizationResult
from optix.optimizer.pd_disagg import (
    DECODE_PHASE,
    PREFILL_PHASE,
    OptixPhaseRunner,
    PdDisaggOrchestrator,
    allocate_instances,
    calculate_pd_ratio,
    calculate_phase_qps,
)


def _machines(count: int = 2) -> list[ClusterMachine]:
    return [ClusterMachine(host=f"192.0.2.{10 + index}", ssh_user="worker") for index in range(count)]


def _optimization_result(
    *,
    concurrency: float,
    throughput: float | None = None,
    ttft: float = 0.4,
    tpot: float = 0.2,
) -> OptimizationResult:
    return OptimizationResult(
        fitness=1.0,
        params={"CONCURRENCY": concurrency},
        performance_index=PerformanceIndex(
            generate_speed=throughput or 1.0,
            throughput=throughput,
            time_to_first_token=ttft,
            time_per_output_token=tpot,
            success_rate=1.0,
        ),
    )


class _FakePhaseRunner:
    def __init__(self, *, fail_phase: str | None = None) -> None:
        self.fail_phase = fail_phase
        self.calls = []

    def run(self, phase_name, phase_config, phase_output_dir, *, cluster_file=None):
        self.calls.append(phase_name)
        if phase_name == self.fail_phase:
            raise RuntimeError(f"{phase_name} failed")
        phase_output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = phase_output_dir / "data_storage_test.csv"
        if phase_name == PREFILL_PHASE:
            csv_path.write_text(
                "fitness,throughput,time_to_first_token,time_per_output_token\n1,10,0.4,0.2\n2,8,0.5,0.2\n",
                encoding="utf-8",
            )
            result = _optimization_result(concurrency=4, throughput=10)
            result.params.clear()
            return result, csv_path
        if phase_name == DECODE_PHASE:
            csv_path.write_text(
                "fitness,throughput,time_to_first_token,time_per_output_token\n1,15,0.4,0.2\n2,12,0.4,0.2\n",
                encoding="utf-8",
            )
            result = _optimization_result(concurrency=3, throughput=15, tpot=0.2)
            result.params.clear()
            return result, csv_path
        raise AssertionError(f"unexpected phase: {phase_name}")


class TestPdDisaggConfig:
    def test_default_mode_contains_only_prefill_and_decode_phases(self):
        config = PdDisaggConfig()

        assert not hasattr(config, "enabled")
        assert config.prefill.fine_tune_mode == "pd_mixed"
        assert config.decode.fine_tune_mode == "pd_disaggregation"
        assert config.prefill.engine == "vllm"
        assert config.decode.engine == "vllm"
        assert config.prefill.benchmark_policy == "vllm_benchmark"
        assert config.decode.benchmark_policy == "vllm_benchmark"
        assert not hasattr(config, "resume_phase")
        assert not hasattr(config, "resume_run_id")
        assert not hasattr(config, "final_benchmark")
        assert not hasattr(config.prefill, "search_scope")
        assert config.prefill.n_particles is None
        assert config.prefill.iters is None
        assert config.decode.n_particles is None
        assert config.decode.iters is None
        assert config.prefill.benchmark_run_count == 1
        assert config.decode.benchmark_run_count == 1

    def test_benchmark_run_count_must_be_positive(self):
        with pytest.raises(ValidationError, match="benchmark_run_count"):
            PdDisaggPhaseConfig(benchmark_run_count=0)

    def test_request_rate_calibration_rejects_repeated_phase_benchmarks(self, tmp_path):
        pd_disagg = PdDisaggConfig(
            prefill=PdDisaggPhaseConfig(benchmark_run_count=2),
            decode=PdDisaggPhaseConfig(benchmark_run_count=3),
        )

        with pytest.raises(
            ValidationError,
            match=r"benchmark_run_count > 1 requires use_request_rate_calibration=false.*prefill, decode",
        ):
            Settings(output=tmp_path, use_request_rate_calibration=True, pd_disagg=pd_disagg)

    def test_repeated_phase_benchmarks_are_allowed_without_request_rate_calibration(self, tmp_path):
        settings = Settings(
            output=tmp_path,
            use_request_rate_calibration=False,
            pd_disagg=PdDisaggConfig(decode=PdDisaggPhaseConfig(benchmark_run_count=2)),
        )

        assert settings.pd_disagg.decode.benchmark_run_count == 2

    def test_top_k_zero_disables_phase_fine_tune(self):
        assert PdDisaggConfig(top_k=0).top_k == 0

    def test_negative_top_k_is_rejected(self):
        with pytest.raises(ValidationError, match="top_k"):
            PdDisaggConfig(top_k=-1)

    def test_prefill_and_decode_accept_independent_search_budgets(self):
        config = PdDisaggConfig(
            prefill=PdDisaggPhaseConfig(n_particles=8, iters=4),
            decode=PdDisaggPhaseConfig(n_particles=12, iters=6),
        )

        assert (config.prefill.n_particles, config.prefill.iters) == (8, 4)
        assert (config.decode.n_particles, config.decode.iters) == (12, 6)

    def test_partial_device_configuration_is_rejected(self):
        with pytest.raises(ValidationError, match="must be configured together"):
            PdDisaggConfig(total_devices=16, prefill_devices_per_instance=4)

    def test_non_vllm_phase_engine_is_rejected(self):
        with pytest.raises(ValidationError, match="engine must be one of"):
            PdDisaggConfig(prefill=PdDisaggPhaseConfig(engine="mindie"))

    def test_cluster_engine_pairing_is_bidirectional(self):
        PdDisaggPhaseConfig(engine="multihost_infer", machines=_machines(), chips_per_node=8)  # accepted pairing
        with pytest.raises(ValidationError, match="machines pair only with engine='multihost_infer'"):
            PdDisaggPhaseConfig(engine="vllm", machines=_machines(), chips_per_node=8)
        with pytest.raises(ValidationError, match="engine='multihost_infer' requires machines"):
            PdDisaggPhaseConfig(engine="multihost_infer")

    def test_bound_machines_require_chips_per_node(self):
        with pytest.raises(ValidationError, match="bound machines require chips_per_node"):
            PdDisaggPhaseConfig(engine="multihost_infer", machines=_machines())

    def test_cluster_machine_and_shape_validation(self):
        with pytest.raises(ValidationError, match="plain host/user/container/nic tokens"):
            ClusterMachine(host="192.0.2.1", ssh_user=" ")
        with pytest.raises(ValidationError, match="greater than or equal to 1"):
            PdDisaggPhaseConfig(engine="multihost_infer", chips_per_node=0, machines=_machines())

    def test_cluster_machine_rejects_shell_metacharacters(self):
        """Values reach the launcher's shell scripts inside double quotes — $(...) and backticks
        would still expand there, so the charset is closed outright, not whitespace-only.
        """
        for bad in ("192.0.2.1$(touch /tmp/x)", "host`id`", "a;b", "a|b", "$HOST", "a b"):
            with pytest.raises(ValidationError, match="plain host/user/container/nic tokens"):
                ClusterMachine(host=bad, ssh_user="optix")
        ClusterMachine(host="host-1.example", ssh_user="optix")  # legal hostname
        ClusterMachine(host="abc", ssh_user="optix", docker_container_id="prefill/worker-0")  # container names allow /

    def test_cluster_env_keys_are_safe_shell_identifiers(self):
        PdDisaggPhaseConfig(env={"OMP_NUM_THREADS": "1"})
        for bad_key in ("OMP_NUM_THREADS;touch /tmp/x", "KEY$X", "KEY`id`", "KEY X", "1KEY"):
            with pytest.raises(ValidationError, match="must be a shell identifier"):
                PdDisaggPhaseConfig(env={bad_key: "1"})
        with pytest.raises(ValidationError, match="must not contain line breaks"):
            PdDisaggPhaseConfig(env={"KEY": "1\nid"})

    def test_full_service_rejects_cluster_binding_and_engine_override(self):
        from optix.config.config import PdFullServiceConfig

        with pytest.raises(ValidationError, match="full_service deploys from the \\[vllm_pd\\] nodes"):
            PdFullServiceConfig(enabled=True, machines=_machines(), chips_per_node=8)
        with pytest.raises(ValidationError, match="Input should be 'vllm_pd'"):
            PdFullServiceConfig(enabled=True, engine="multihost_infer")  # Literal locks the deployment engine

    @pytest.mark.parametrize(
        ("field_name", "value"),
        (
            ("enabled", True),
            ("resume_phase", "decode"),
            ("resume_run_id", "run123"),
            ("final_benchmark", {}),
        ),
    )
    def test_removed_orchestration_fields_are_rejected(self, field_name, value):
        with pytest.raises(ValidationError) as error_info:
            PdDisaggConfig(**{field_name: value})

        assert any(
            error["loc"] == (field_name,) and error["type"] == "extra_forbidden" for error in error_info.value.errors()
        )

    @pytest.mark.parametrize("field_name", ("search_scope", "reuse_service"))
    def test_removed_phase_fields_are_rejected(self, field_name):
        with pytest.raises(ValidationError) as error_info:
            PdDisaggPhaseConfig(**{field_name: "benchmark" if field_name == "search_scope" else True})

        assert any(
            error["loc"] == (field_name,) and error["type"] == "extra_forbidden" for error in error_info.value.errors()
        )


class TestPdRatioCalculation:
    def test_prefill_uses_benchmark_throughput_without_concurrency(self):
        result = _optimization_result(concurrency=4, throughput=12.5, ttft=0.4)
        result.params.clear()

        qps, source = calculate_phase_qps(PREFILL_PHASE, PdDisaggPhaseConfig(), result)

        assert qps == 12.5
        assert source == "benchmark_throughput"

    def test_prefill_missing_throughput_fails_instead_of_using_ttft(self):
        result = _optimization_result(concurrency=4, throughput=None, ttft=0.4)

        with pytest.raises(PdDisaggError, match="prefill throughput is missing or invalid"):
            calculate_phase_qps(PREFILL_PHASE, PdDisaggPhaseConfig(), result)

    def test_decode_uses_benchmark_throughput_without_concurrency(self):
        result = _optimization_result(concurrency=3, throughput=15, tpot=0.2)
        result.params.clear()

        qps, source = calculate_phase_qps(DECODE_PHASE, PdDisaggPhaseConfig(), result)

        assert qps == 15
        assert source == "benchmark_throughput"
        assert calculate_pd_ratio(10, qps) == 1.5

    @pytest.mark.parametrize("throughput", (None, 0, float("nan"), float("inf")))
    def test_decode_invalid_throughput_fails_instead_of_using_concurrency_or_tpot(self, throughput):
        result = _optimization_result(concurrency=3, throughput=throughput, tpot=0.2)

        with pytest.raises(PdDisaggError, match="decode throughput"):
            calculate_phase_qps(DECODE_PHASE, PdDisaggPhaseConfig(), result)


class TestInstanceAllocation:
    def test_rfc_example_selects_three_prefill_and_two_decode_instances(self):
        candidates = allocate_instances(
            total_devices=16,
            prefill_devices_per_instance=4,
            decode_devices_per_instance=2,
            pd_ratio=1.5,
            prefill_qps=10,
            decode_qps=15,
            use_full_device=True,
            top_k=3,
        )

        assert (candidates[0].prefill, candidates[0].decode) == (3, 2)
        assert candidates[0].remaining_devices == 0
        assert candidates[0].balanced_qps == 30

    def test_no_feasible_full_device_allocation_returns_empty_list(self):
        candidates = allocate_instances(
            total_devices=3,
            prefill_devices_per_instance=2,
            decode_devices_per_instance=2,
            pd_ratio=1,
            prefill_qps=10,
            decode_qps=10,
            use_full_device=True,
            top_k=3,
        )

        assert candidates == []

    def test_resource_limit_can_force_one_prefill_and_one_decode_instance(self):
        candidates = allocate_instances(
            total_devices=16,
            prefill_devices_per_instance=8,
            decode_devices_per_instance=8,
            pd_ratio=0.15,
            prefill_qps=7.5,
            decode_qps=1.125,
            use_full_device=True,
            top_k=3,
        )

        assert len(candidates) == 1
        assert (candidates[0].prefill, candidates[0].decode) == (1, 1)
        assert candidates[0].actual_ratio == 1
        assert candidates[0].ratio_error == pytest.approx(0.85)
        assert candidates[0].balanced_qps == 1.125


class TestPhaseHardwareBinding:
    """The runner only forwards the materialized path; pairing is config-construction work."""

    def _runner(self, tmp_path: Path) -> OptixPhaseRunner:
        runner = OptixPhaseRunner.__new__(OptixPhaseRunner)
        runner.settings = Settings(output=tmp_path, pd_disagg=PdDisaggConfig())
        runner.runtime_ctx = MagicMock()
        runner.deploy_env = {}
        runner.bak_path = None
        runner.load_breakpoint = False
        runner.top_k = 0
        return runner

    def _run_with_recording_simulator(self, tmp_path: Path, cluster_file: Path | None):
        captured: dict[str, object] = {}

        class _RecordingSimulator:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        runner = self._runner(tmp_path)
        target_fields = (OptimizerConfigField(name="CONCURRENCY", min=1, max=8, dtype="int", value=4),)
        with (
            patch.object(runner, "_resolve_and_validate_plugins", return_value=(_RecordingSimulator, MagicMock)),
            patch.object(runner, "_apply_simulator_command_overrides"),
            patch.object(runner, "_configure_phase_hook"),
            patch.object(runner, "_resolve_target_fields", return_value=target_fields),
            patch.object(
                runner,
                "optimize_phase",
                return_value=(_optimization_result(concurrency=4, throughput=10), tmp_path / "recorded.csv"),
            ),
        ):
            runner.run("prefill", PdDisaggPhaseConfig(), tmp_path / "phase_out", cluster_file=cluster_file)
        return captured

    @pytest.mark.parametrize("bind_cluster", [True, False])
    def test_run_forwards_cluster_file_to_simulator(self, tmp_path, bind_cluster):
        cluster_file = None
        if bind_cluster:
            cluster_file = tmp_path / "cluster_prefill.toml"
            cluster_file.write_text("[vllm_mix]\nchips_per_node = 8\n", encoding="utf-8")

        captured = self._run_with_recording_simulator(tmp_path, cluster_file)

        if bind_cluster:
            assert captured["cluster_config_path"] == str(cluster_file)
        else:
            assert "cluster_config_path" not in captured

    def _run_with_binding_benchmark(self, tmp_path: Path, optimize_raises: bool):
        benchmark_instance = MagicMock()

        class _EndpointSimulator:
            base_url = "http://192.0.2.10:8001/health"

            def __init__(self, **kwargs):
                pass

        runner = self._runner(tmp_path)
        target_fields = (OptimizerConfigField(name="CONCURRENCY", min=1, max=8, dtype="int", value=4),)
        optimize = (
            MagicMock(side_effect=PdDisaggError("boom"))
            if optimize_raises
            else MagicMock(return_value=(_optimization_result(concurrency=4, throughput=10), tmp_path / "recorded.csv"))
        )
        cluster_file = tmp_path / "cluster_prefill.toml"
        cluster_file.write_text("[vllm_mix]\nchips_per_node = 8\n", encoding="utf-8")
        with (
            patch.object(
                runner,
                "_resolve_and_validate_plugins",
                return_value=(_EndpointSimulator, MagicMock(return_value=benchmark_instance)),
            ),
            patch.object(runner, "_apply_simulator_command_overrides"),
            patch.object(runner, "_configure_phase_hook"),
            patch.object(runner, "_resolve_target_fields", return_value=target_fields),
            patch.object(runner, "optimize_phase", optimize),
        ):
            if optimize_raises:
                with pytest.raises(PdDisaggError, match="boom"):
                    runner.run("prefill", PdDisaggPhaseConfig(), tmp_path / "phase_out", cluster_file=cluster_file)
            else:
                runner.run("prefill", PdDisaggPhaseConfig(), tmp_path / "phase_out", cluster_file=cluster_file)
        return benchmark_instance

    @pytest.mark.parametrize("optimize_raises", [False, True])
    def test_run_restores_self_binding_benchmark_after_the_search(self, tmp_path, optimize_raises):
        benchmark_instance = self._run_with_binding_benchmark(tmp_path, optimize_raises)

        benchmark_instance.bind_service_endpoint.assert_called_once_with(host="192.0.2.10", port=8001, model="")
        benchmark_instance.restore_service_endpoint.assert_called_once()

    def test_run_restores_self_binding_benchmark_when_field_validation_fails(self, tmp_path):
        """The bind must be undone even when the run aborts before the search starts."""

        class _EndpointSimulator:
            base_url = "http://192.0.2.10:8001/health"

            def __init__(self, **kwargs):
                pass

        runner = self._runner(tmp_path)
        cluster_file = tmp_path / "cluster_prefill.toml"
        cluster_file.write_text("[vllm_mix]\nchips_per_node = 8\n", encoding="utf-8")
        benchmark_instance = MagicMock()
        with (
            patch.object(
                runner,
                "_resolve_and_validate_plugins",
                return_value=(_EndpointSimulator, MagicMock(return_value=benchmark_instance)),
            ),
            patch.object(runner, "_apply_simulator_command_overrides"),
            patch.object(runner, "_configure_phase_hook"),
            patch.object(runner, "_resolve_target_fields", return_value=()),
        ):
            with pytest.raises(PdDisaggError, match="has no optimization fields"):
                runner.run("prefill", PdDisaggPhaseConfig(), tmp_path / "phase_out", cluster_file=cluster_file)

        benchmark_instance.bind_service_endpoint.assert_called_once_with(host="192.0.2.10", port=8001, model="")
        benchmark_instance.restore_service_endpoint.assert_called_once()


class TestBenchmarkEndpointBinding:
    """Cluster-bound phases aim the benchmark at their own fleet's first node, down to the rendered argv cache."""

    @staticmethod
    def _benchmark(config):
        class _Benchmark:
            def __init__(self, config):
                self.config = config
                self.env = {}
                self.work_path = Path(".")

            def update_command(self):
                from optix.config.custom_command import VllmBenchmarkCommand

                self.command = VllmBenchmarkCommand(self.config.command).command

        return _Benchmark(config)

    @staticmethod
    def _argv_value(command_list, flag):
        return command_list[command_list.index(flag) + 1]

    def test_bind_points_the_benchmark_at_the_fleet_first_node(self):
        from types import SimpleNamespace

        from optix.config.custom_command import VllmBenchmarkCommandConfig
        from optix.optimizer.pd_disagg import OptixPhaseRunner

        benchmark = self._benchmark(SimpleNamespace(command=VllmBenchmarkCommandConfig(host="127.0.0.1", port="8000")))
        simulator = SimpleNamespace(base_url="http://192.0.2.10:8001/health")

        OptixPhaseRunner._bind_benchmark_endpoint(benchmark, simulator, PdDisaggPhaseConfig())

        assert benchmark.config.command.host == "192.0.2.10"
        assert benchmark.config.command.port == "8001"
        assert self._argv_value(benchmark.command, "--host") == "192.0.2.10"
        assert self._argv_value(benchmark.command, "--port") == "8001"

    def test_bind_wraps_an_unbracketed_ipv6_host(self):
        from types import SimpleNamespace

        from optix.optimizer.pd_disagg import OptixPhaseRunner

        class _SelfBindingBenchmark:
            def __init__(self):
                self.bound = None

            def bind_service_endpoint(self, **kwargs):
                self.bound = kwargs

            def restore_service_endpoint(self):
                pass

        node = SimpleNamespace(host="2001:db8::10")
        simulator = SimpleNamespace(
            base_url="http://2001:db8::10:8001/health",
            remote_executor=SimpleNamespace(config=SimpleNamespace(node=node)),
        )
        benchmark = _SelfBindingBenchmark()

        OptixPhaseRunner._bind_benchmark_endpoint(benchmark, simulator, PdDisaggPhaseConfig())

        assert benchmark.bound == {"host": "2001:db8::10", "port": 8001, "model": ""}

    def test_bind_wraps_endpoint_parse_failures(self):
        from types import SimpleNamespace

        from optix.optimizer.pd_disagg import OptixPhaseRunner

        simulator = SimpleNamespace(base_url="http://[bad:8000/health")

        with pytest.raises(PdDisaggError, match="cannot parse endpoint"):
            OptixPhaseRunner._bind_benchmark_endpoint(simulator, simulator, PdDisaggPhaseConfig())

    def test_explicit_host_override_wins_while_port_binds(self):
        from types import SimpleNamespace

        from optix.config.custom_command import VllmBenchmarkCommandConfig
        from optix.optimizer.pd_disagg import OptixPhaseRunner

        benchmark = self._benchmark(SimpleNamespace(command=VllmBenchmarkCommandConfig(host="127.0.0.1", port="8000")))
        simulator = SimpleNamespace(base_url="http://192.0.2.10:8001/health")
        phase = PdDisaggPhaseConfig(benchmark_command_overrides={"host": "10.9.9.9"})

        OptixPhaseRunner._apply_benchmark_command_overrides(benchmark, "prefill", phase)
        OptixPhaseRunner._bind_benchmark_endpoint(benchmark, simulator, phase)

        assert benchmark.config.command.host == "10.9.9.9"
        assert benchmark.config.command.port == "8001"
        assert self._argv_value(benchmark.command, "--host") == "10.9.9.9"

    def test_heterogeneous_fleets_bind_independently_without_leaking(self):
        from types import SimpleNamespace

        from optix.config.custom_command import VllmBenchmarkCommandConfig
        from optix.optimizer.pd_disagg import OptixPhaseRunner

        shared = SimpleNamespace(command=VllmBenchmarkCommandConfig(host="127.0.0.1", port="8000"))
        prefill = self._benchmark(shared)
        decode = self._benchmark(shared)

        OptixPhaseRunner._bind_benchmark_endpoint(
            prefill, SimpleNamespace(base_url="http://192.0.2.10:8001/health"), PdDisaggPhaseConfig()
        )
        OptixPhaseRunner._bind_benchmark_endpoint(
            decode, SimpleNamespace(base_url="http://192.0.2.20:8002/health"), PdDisaggPhaseConfig()
        )

        assert prefill.config.command.host == "192.0.2.10"
        assert decode.config.command.host == "192.0.2.20"
        assert prefill.config.command is not shared.command and decode.config.command is not shared.command
        assert shared.command.host == "127.0.0.1"
        assert self._argv_value(prefill.command, "--host") == "192.0.2.10"
        assert self._argv_value(decode.command, "--host") == "192.0.2.20"

    def test_benchmarks_without_binding_capability_fail_closed(self):
        from types import SimpleNamespace

        import pytest

        from optix.config.custom_command import AisBenchCommandConfig
        from optix.optimizer.errors import PdDisaggError
        from optix.optimizer.pd_disagg import OptixPhaseRunner

        config = SimpleNamespace(command=AisBenchCommandConfig(models="m"))
        benchmark = self._benchmark(config)
        simulator = SimpleNamespace(base_url="http://192.0.2.10:8001/health")

        with pytest.raises(PdDisaggError, match="neither command host/port fields nor bind_service_endpoint"):
            OptixPhaseRunner._bind_benchmark_endpoint(benchmark, simulator, PdDisaggPhaseConfig())

        assert benchmark.config is config
        assert not hasattr(benchmark, "command")

    def test_plugins_with_bind_service_endpoint_are_bound_and_reported(self):
        from types import SimpleNamespace

        from optix.optimizer.pd_disagg import OptixPhaseRunner

        class _SelfBindingBenchmark:
            def __init__(self):
                self.bound = None
                self.restored = False

            def bind_service_endpoint(self, **kwargs):
                self.bound = kwargs

            def restore_service_endpoint(self):
                self.restored = True

        prefill = _SelfBindingBenchmark()
        decode = _SelfBindingBenchmark()

        restore = OptixPhaseRunner._bind_benchmark_endpoint(
            prefill,
            SimpleNamespace(
                base_url="http://192.0.2.10:8001/health",
                config=SimpleNamespace(command=SimpleNamespace(served_model_name="served-model", model="raw")),
            ),
            PdDisaggPhaseConfig(),
        )

        assert callable(restore)
        assert prefill.bound == {"host": "192.0.2.10", "port": 8001, "model": "served-model"}
        assert not prefill.restored  # the undo action runs in the caller's finally block

        # Heterogeneous fleets: prefill and decode each bind to their own first node.
        assert callable(
            OptixPhaseRunner._bind_benchmark_endpoint(
                decode,
                SimpleNamespace(
                    base_url="http://192.0.2.20:8002/health",
                    config=SimpleNamespace(command=SimpleNamespace(served_model_name="", model="raw-model")),
                ),
                PdDisaggPhaseConfig(),
            )
        )
        assert decode.bound == {"host": "192.0.2.20", "port": 8002, "model": "raw-model"}

    def test_bind_undo_puts_the_original_config_back(self):
        from types import SimpleNamespace

        from optix.config.custom_command import VllmBenchmarkCommandConfig
        from optix.optimizer.pd_disagg import OptixPhaseRunner

        config = SimpleNamespace(command=VllmBenchmarkCommandConfig(host="127.0.0.1", port="8000"))
        benchmark = self._benchmark(config)
        simulator = SimpleNamespace(base_url="http://192.0.2.10:8001/health")

        restore = OptixPhaseRunner._bind_benchmark_endpoint(benchmark, simulator, PdDisaggPhaseConfig())

        assert restore is not None
        assert benchmark.config is not config
        assert benchmark.config.command.host == "192.0.2.10"

        restore()

        assert benchmark.config is config
        assert benchmark.config.command.host == "127.0.0.1"
        assert benchmark.config.command.port == "8000"
        assert self._argv_value(benchmark.command, "--host") == "127.0.0.1"

    def test_plugins_that_bind_without_restore_fail_closed(self):
        from types import SimpleNamespace

        import pytest

        from optix.optimizer.errors import PdDisaggError
        from optix.optimizer.pd_disagg import OptixPhaseRunner

        class _BindOnlyBenchmark:
            def bind_service_endpoint(self, **kwargs):
                self.bound = kwargs

        benchmark = _BindOnlyBenchmark()
        simulator = SimpleNamespace(base_url="http://192.0.2.10:8001/health")

        with pytest.raises(PdDisaggError, match="without restore_service_endpoint"):
            OptixPhaseRunner._bind_benchmark_endpoint(benchmark, simulator, PdDisaggPhaseConfig())

        assert not hasattr(benchmark, "bound")  # nothing bound before the failure


class TestClusterBindingValidation:
    def _orchestrator(self, tmp_path: Path, **phase_overrides) -> PdDisaggOrchestrator:
        settings = Settings(
            output=tmp_path,
            pd_disagg=PdDisaggConfig(
                total_devices=16,
                prefill_devices_per_instance=16,
                decode_devices_per_instance=16,
                prefill=PdDisaggPhaseConfig(**phase_overrides),
                decode=PdDisaggPhaseConfig(**phase_overrides),
            ),
        )
        orchestrator = PdDisaggOrchestrator.__new__(PdDisaggOrchestrator)
        orchestrator.settings = settings
        orchestrator.config = settings.pd_disagg
        orchestrator.run_dir = tmp_path
        return orchestrator

    def _binding_overrides(self, others: str, machines: int = 2, chips: int = 8) -> dict[str, object]:
        return {
            "engine": "multihost_infer",
            "machines": _machines(machines),
            "chips_per_node": chips,
            "simulator_command_overrides": {"others": others},
        }

    def _bound_phase(self, others: str, machines: int = 2, chips: int = 8) -> PdDisaggPhaseConfig:
        return PdDisaggPhaseConfig(
            engine="multihost_infer",
            machines=_machines(machines),
            chips_per_node=chips,
            simulator_command_overrides={"others": others},
        )

    @pytest.mark.parametrize(
        ("machines", "chips", "tp", "dp", "per_instance"),
        ((2, 8, 8, 2, None), (2, 8, 4, 4, None), (2, 4, 4, 2, 8), (1, 16, 16, 1, None)),
    )
    def test_binding_passes_when_unit_fills_cluster(self, tmp_path, machines, chips, tp, dp, per_instance):
        orchestrator = self._orchestrator(
            tmp_path,
            **self._binding_overrides(
                f"--tensor-parallel-size {tp} --data-parallel-size {dp} --trust-remote-code",
                machines=machines,
                chips=chips,
            ),
        )
        if per_instance is not None:
            orchestrator.config.prefill_devices_per_instance = per_instance
            orchestrator.config.decode_devices_per_instance = per_instance

        from optix.optimizer.pd_cluster import build_cluster_binding_record, validate_cluster_topology

        # unit = machines x chips == per-instance; per-instance dispatch mirrors the orchestrator's
        bindings = {}
        for role in (PREFILL_PHASE, DECODE_PHASE):
            phase = getattr(orchestrator.config, role)
            validate_cluster_topology(role, phase, per_instance, shared_others="")
            bindings[role] = build_cluster_binding_record(role, phase, orchestrator.run_dir)

        assert set(bindings) == {"prefill", "decode"}
        assert bindings["prefill"]["node_count"] == machines
        assert bindings["prefill"]["chips_per_node"] == chips
        assert bindings["prefill"]["file"] == str((tmp_path / "cluster_prefill.toml").resolve())
        # validation and record assembly are read-only: launcher files are written at dispatch time
        assert not (tmp_path / "cluster_prefill.toml").exists()
        assert not (tmp_path / "cluster_decode.toml").exists()

    def test_preflight_defers_files_to_dispatch(self, tmp_path):
        """Binding records hold planned paths only; each phase's launcher file appears at its first dispatch."""
        orchestrator = self._orchestrator(
            tmp_path,
            **self._binding_overrides(
                "--tensor-parallel-size 8 --data-parallel-size 2 --trust-remote-code", machines=2, chips=8
            ),
        )

        from optix.optimizer.pd_cluster import (
            build_cluster_binding_record,
            prepare_cluster_file,
            validate_cluster_topology,
        )

        # mirror the orchestrator: validate first, then assemble the records
        per_instance = orchestrator.config.prefill_devices_per_instance
        for role in (PREFILL_PHASE, DECODE_PHASE):
            validate_cluster_topology(role, getattr(orchestrator.config, role), per_instance, shared_others="")
        bindings = {
            role: build_cluster_binding_record(role, getattr(orchestrator.config, role), orchestrator.run_dir)
            for role in (PREFILL_PHASE, DECODE_PHASE)
        }

        prefill_file = tmp_path / "cluster_prefill.toml"
        decode_file = tmp_path / "cluster_decode.toml"
        assert not prefill_file.exists()
        assert not decode_file.exists()
        assert bindings["prefill"]["file"] == str(prefill_file.resolve())
        assert bindings["decode"]["file"] == str(decode_file.resolve())

        assert prepare_cluster_file(orchestrator.config, orchestrator.run_dir, PREFILL_PHASE) == prefill_file.resolve()
        assert prefill_file.is_file()
        assert not decode_file.exists()

        assert prepare_cluster_file(orchestrator.config, orchestrator.run_dir, DECODE_PHASE) == decode_file.resolve()
        assert decode_file.is_file()

    @pytest.mark.parametrize(
        ("machines", "chips", "tp", "dp", "per_instance", "reason"),
        (
            (2, 8, 8, 2, 8, "must equal the bound capacity"),
            (3, 8, 3, 8, 3, "distribute evenly"),
            (2, 8, 4, 2, 4, "must equal the bound capacity"),
        ),
    )
    def test_binding_fails_on_topology_mismatch(self, tmp_path, machines, chips, tp, dp, per_instance, reason):
        orchestrator = self._orchestrator(
            tmp_path,
            **self._binding_overrides(
                f"--tensor-parallel-size {tp} --data-parallel-size {dp}", machines=machines, chips=chips
            ),
        )
        orchestrator.config.prefill_devices_per_instance = per_instance
        orchestrator.config.decode_devices_per_instance = per_instance

        from optix.optimizer.pd_cluster import validate_cluster_topology

        with pytest.raises(PdDisaggError, match=reason):
            for role in (PREFILL_PHASE, DECODE_PHASE):
                validate_cluster_topology(
                    role,
                    getattr(orchestrator.config, role),
                    orchestrator.config.prefill_devices_per_instance if role == PREFILL_PHASE else None,
                    shared_others="",
                )

    def test_unit_topology_defaults_dp_to_node_count_like_the_launcher(self):
        from optix.optimizer.pd_cluster import validate_cluster_topology

        topology = validate_cluster_topology("prefill", self._bound_phase("--tensor-parallel-size 8"), None)

        assert (topology.tp, topology.dp, topology.dp_size_local) == (8, 2, 1)

    def test_unit_topology_rejects_placeholder_values_with_dedicated_error(self):
        from optix.optimizer.pd_cluster import validate_cluster_topology

        with pytest.raises(PdDisaggError, match="literal integer"):
            validate_cluster_topology(
                "prefill", self._bound_phase("--tensor-parallel-size $TP --trust-remote-code"), None
            )

    def test_unit_topology_accepts_equals_spelling_like_the_launcher(self):
        """The launcher passes --flag=value tokens through to vLLM, so the preflight must parse them too."""
        from optix.optimizer.pd_cluster import validate_cluster_topology

        topology = validate_cluster_topology(
            "prefill", self._bound_phase("--tensor-parallel-size=4 --data-parallel-size=4"), None
        )

        assert (topology.tp, topology.dp, topology.dp_size_local) == (4, 4, 2)

    def test_unit_topology_accepts_integral_float_strings_like_the_launcher(self):
        from optix.optimizer.pd_cluster import validate_cluster_topology

        topology = validate_cluster_topology(
            "prefill", self._bound_phase("--tensor-parallel-size 8.0 --data-parallel-size 2"), None
        )

        assert (topology.tp, topology.dp, topology.dp_size_local) == (8, 2, 1)

    def test_unit_topology_rejects_non_integral_float_strings(self):
        from optix.optimizer.pd_cluster import validate_cluster_topology

        with pytest.raises(PdDisaggError, match="must be an integral number"):
            validate_cluster_topology(
                "prefill", self._bound_phase("--tensor-parallel-size 8.9 --data-parallel-size 2"), None
            )

    def test_extract_flag_value_wraps_shlex_errors_with_phase_context(self):
        from optix.optimizer.pd_cluster import _extract_flag_value

        with pytest.raises(PdDisaggError, match="PD phase 'prefill'"):
            _extract_flag_value("--tp 'unclosed", "--tensor-parallel-size", role="prefill")

    def test_extract_flag_value_rejects_conflicting_duplicate_flags(self):
        from optix.optimizer.pd_cluster import _extract_flag_value

        with pytest.raises(PdDisaggError, match="conflicting values"):
            _extract_flag_value(
                "--tensor-parallel-size 8 --data-parallel-size 2 --tensor-parallel-size 4",
                "--tensor-parallel-size",
                role="prefill",
            )

    def test_unit_topology_equals_placeholder_hits_the_dedicated_error(self):
        from optix.optimizer.pd_cluster import validate_cluster_topology

        with pytest.raises(PdDisaggError, match="literal integer"):
            validate_cluster_topology("prefill", self._bound_phase("--tensor-parallel-size=$TP"), None)

    def test_unit_topology_equals_empty_value_falls_back_to_the_default(self):
        from optix.optimizer.pd_cluster import validate_cluster_topology

        topology = validate_cluster_topology(
            "prefill", self._bound_phase("--tensor-parallel-size 8 --data-parallel-size="), None
        )

        assert (topology.tp, topology.dp, topology.dp_size_local) == (8, 2, 1)

    def test_binding_resolves_topology_from_tp_dp_env_vars(self):
        """The launcher falls back to the TP/DP env vars when others omits the flags; the
        preflight must resolve the same values or it rejects configs the launcher runs fine.
        """
        from optix.optimizer.pd_cluster import validate_cluster_topology

        phase = self._bound_phase("--data-parallel-size 2 --trust-remote-code")
        phase.env = {"TP": "8"}  # launcher: tp from TP env (8) x dp 2 = 16 = capacity

        topology = validate_cluster_topology("prefill", phase, 16, shared_others="")

        assert (topology.tp, topology.dp, topology.dp_size_local) == (8, 2, 1)

    def test_binding_rejects_fully_default_topology_with_guidance(self):
        """No tp/dp in others or env: launcher defaults would start tp=1, dp=node_count — a
        half-empty fleet. Rejected up front with repair guidance instead of a cryptic mismatch.
        """
        from optix.optimizer.pd_cluster import validate_cluster_topology

        phase = self._bound_phase("--trust-remote-code")

        with pytest.raises(PdDisaggError, match="half-empty fleet"):
            validate_cluster_topology("prefill", phase, 16, shared_others="")

    def test_binding_error_reports_topology_source(self):
        """A capacity mismatch names where each value came from, so a tp=1 resolved from the
        launcher default is not mistaken for the user's own configuration.
        """
        from optix.optimizer.pd_cluster import validate_cluster_topology

        phase = self._bound_phase("--data-parallel-size 2")  # no TP anywhere → tp = launcher default 1

        with pytest.raises(PdDisaggError, match=r"tp from launcher default, dp from --data-parallel-size flag"):
            validate_cluster_topology("prefill", phase, 16, shared_others="")

    def test_unit_topology_ignores_dict_override_keys(self):
        """The simulator whitelist accepts no topology keys, so dict keys never reach a running phase
        — the topology ends up unconfigured and the dedicated default-topology error fires.
        """
        from optix.optimizer.pd_cluster import validate_cluster_topology

        phase = PdDisaggPhaseConfig(
            engine="multihost_infer",
            machines=_machines(),
            chips_per_node=8,
            simulator_command_overrides={"tensor_parallel_size": "8"},
        )
        with pytest.raises(PdDisaggError, match="neither others nor env vars configure the topology"):
            validate_cluster_topology("prefill", phase, None)

    def test_topology_falls_back_to_shared_others_when_the_phase_does_not_override(self, tmp_path):
        """A port-only override must inherit the shared [vllm.command].others topology."""
        from optix.optimizer.pd_cluster import validate_cluster_topology

        orchestrator = self._orchestrator(
            tmp_path,
            **{
                "engine": "multihost_infer",
                "machines": _machines(),
                "chips_per_node": 8,
                "simulator_command_overrides": {"port": "8001"},
            },
        )

        # the phase overrides only the port, so topology must come from shared_others (TP4xDP4 = 16 = capacity)
        for role in (PREFILL_PHASE, DECODE_PHASE):
            topology = validate_cluster_topology(
                role,
                getattr(orchestrator.config, role),
                orchestrator.config.prefill_devices_per_instance,
                shared_others="--tensor-parallel-size 4 --data-parallel-size 4",
            )
            assert (topology.tp, topology.dp) == (4, 4)

    def test_explicit_empty_others_replaces_the_shared_value(self):
        """An empty phase-local others is a wholesale replacement: the shared topology flags are
        wiped too, so the topology ends up unconfigured and the dedicated error fires.
        """
        from optix.optimizer.pd_cluster import validate_cluster_topology

        phase = self._bound_phase("")

        with pytest.raises(PdDisaggError, match="neither others nor env vars configure the topology"):
            validate_cluster_topology(
                "prefill", phase, None, shared_others="--tensor-parallel-size 4 --data-parallel-size 4"
            )

    def test_phase_others_win_over_the_shared_value(self):
        """The phase-local others replaces the shared one even when both carry topology flags."""
        from optix.optimizer.pd_cluster import validate_cluster_topology

        phase = self._bound_phase("--tensor-parallel-size 2 --data-parallel-size 8")

        topology = validate_cluster_topology(
            "prefill", phase, None, shared_others="--tensor-parallel-size 3 --data-parallel-size 5"
        )

        assert (topology.tp, topology.dp) == (2, 8)


class TestClusterRendering:
    """The rendered launcher file is the multihost plugin's [vllm_mix] contract."""

    def _rendered(self, phase: PdDisaggPhaseConfig) -> dict:
        import tomllib

        from optix.optimizer.pd_cluster import render_launcher_toml

        return tomllib.loads(render_launcher_toml(phase))

    def test_render_orders_machines_and_round_trips_optional_fields(self):
        phase = PdDisaggPhaseConfig(
            engine="multihost_infer",
            chips_per_node=8,
            machines=[
                ClusterMachine(host="192.0.2.10", ssh_user="worker", nic_name="enp194s0f0"),
                ClusterMachine(host="192.0.2.11", ssh_user="worker", ssh_port=2222, docker_container_id="npu-0"),
            ],
            env={"HCCL_WHITELIST_FILE": "/etc/hccld.json", "RUN_LABEL": "🚀"},
        )

        mix = self._rendered(phase)["vllm_mix"]

        assert mix["node"] == [{"host": "192.0.2.10", "ssh_user": "worker", "nic_name": "enp194s0f0"}]
        assert mix["workers"][0]["host"] == "192.0.2.11"
        assert mix["workers"][0]["ssh_port"] == 2222
        assert mix["workers"][0]["docker_container_id"] == "npu-0"
        assert "nic_name" not in mix["workers"][0]
        assert mix["chips_per_node"] == 8
        assert mix["env"] == {"HCCL_WHITELIST_FILE": "/etc/hccld.json", "RUN_LABEL": "🚀"}

    def test_write_cluster_file_writes_once_and_archives_the_definition(self, tmp_path):
        from optix.optimizer.pd_cluster import write_cluster_file, render_launcher_toml

        phase = self._rendered_phase()

        first = write_cluster_file(phase, "prefill", tmp_path)
        second = write_cluster_file(phase, "prefill", tmp_path)

        assert first == second == tmp_path / "cluster_prefill.toml"
        assert first.read_text(encoding="utf-8") == render_launcher_toml(phase)
        assert list(tmp_path.glob("*.tmp")) == []

    def test_write_cluster_file_rejects_a_redefined_cluster(self, tmp_path):
        from optix.optimizer.pd_cluster import write_cluster_file

        write_cluster_file(self._rendered_phase(), "prefill", tmp_path)

        with pytest.raises(PdDisaggError, match="different content"):
            write_cluster_file(self._rendered_phase(machines=3), "prefill", tmp_path)

    def test_write_cluster_file_error_identifies_a_possible_truncated_file(self, tmp_path):
        from optix.optimizer.pd_cluster import write_cluster_file

        path = tmp_path / "cluster_prefill.toml"
        path.write_text("[vllm_mix]\nchips_per_node =", encoding="utf-8")

        with pytest.raises(PdDisaggError, match="truncated from a crashed write"):
            write_cluster_file(self._rendered_phase(), "prefill", tmp_path)

    @staticmethod
    def _rendered_phase(machines: int = 2) -> PdDisaggPhaseConfig:
        return PdDisaggPhaseConfig(
            engine="multihost_infer",
            chips_per_node=8,
            machines=_machines(machines),
            simulator_command_overrides={"others": "--tensor-parallel-size 8 --data-parallel-size 2"},
        )


class TestPdDisaggOrchestrator:
    def _settings(self, tmp_path: Path) -> Settings:
        return Settings(
            output=tmp_path,
            pd_disagg=PdDisaggConfig(
                total_devices=16,
                prefill_devices_per_instance=4,
                decode_devices_per_instance=2,
            ),
        )

    @pytest.mark.parametrize("with_units", [False, True])
    def test_service_search_stops_after_ratio_recommendation(self, tmp_path, with_units):
        runner = _FakePhaseRunner()
        if with_units:
            original_run = runner.run

            def run_with_units(*args, **kwargs):
                result, csv_path = original_run(*args, **kwargs)
                contents = csv_path.read_text(encoding="utf-8")
                contents = contents.replace(
                    "fitness,throughput,time_to_first_token,time_per_output_token",
                    "fitness,throughput(requests/s),time_to_first_token(s),time_per_output_token(s)",
                )
                csv_path.write_text(contents, encoding="utf-8")
                return result, csv_path

            runner.run = run_with_units
        orchestrator = PdDisaggOrchestrator(self._settings(tmp_path), "run123", runner)

        summary = orchestrator.run()

        assert runner.calls == [PREFILL_PHASE, DECODE_PHASE]
        assert summary["status"] == "service_search_completed"
        assert summary["run_id"] == "run123"
        assert summary["pd_ratio"] == 1.5
        assert summary["decode"]["qps"] == 15
        assert summary["decode"]["qps_source"] == "benchmark_throughput"
        assert summary["instances"]["prefill"] == 3
        assert "next_step" not in summary
        summary_path = tmp_path / "pd_disagg" / "run123" / "pd_disagg_summary.json"
        assert json.loads(summary_path.read_text(encoding="utf-8"))["status"] == "service_search_completed"
        assert (summary_path.parent / "pd_ratio_candidates.csv").is_file()
        # Raw bytes keep the csv \r\r\n quirk on Windows; splitlines surfaces blanks, DictReader parses both.
        candidate_lines = [
            line
            for line in (summary_path.parent / "pd_ratio_candidates.csv").read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert len(candidate_lines) == 5  # header plus two P x two D combinations

    def test_phase_run_rejects_machines_redefined_during_the_search(self, tmp_path):
        """The cluster file is re-checked after the phase finishes: machines redefined while the
        search ran invalidate the result instead of being archived.
        """
        runner = _FakePhaseRunner()
        original_run = runner.run

        def run_with_redefined_machines(*args, **kwargs):
            args[1].machines = _machines(1)
            return original_run(*args, **kwargs)

        runner.run = run_with_redefined_machines
        bound = PdDisaggPhaseConfig(
            engine="multihost_infer",
            chips_per_node=8,
            machines=_machines(2),
            simulator_command_overrides={"others": "--tensor-parallel-size 8 --data-parallel-size 2"},
        )
        settings = Settings(
            output=tmp_path,
            pd_disagg=PdDisaggConfig(
                total_devices=16,
                prefill_devices_per_instance=16,
                decode_devices_per_instance=16,
                prefill=bound,
                decode=bound,
            ),
        )
        orchestrator = PdDisaggOrchestrator(settings, "run123", runner)

        with pytest.raises(PdDisaggError, match="redefined while the phase was running"):
            orchestrator._run_phase(PREFILL_PHASE)

    def test_orchestrator_feeds_the_shared_others_into_the_cluster_preflight(self, tmp_path):
        """The orchestrator's binding preflight must hand [vllm.command].others to validate_cluster_topology."""
        settings = self._settings(tmp_path)
        settings.vllm.command.others = "--tensor-parallel-size 2 --data-parallel-size 8"
        settings.pd_disagg.prefill_devices_per_instance = 16
        settings.pd_disagg.decode_devices_per_instance = 16
        bound = PdDisaggPhaseConfig(
            engine="multihost_infer",
            machines=_machines(),
            chips_per_node=8,
            simulator_command_overrides={"port": "8001"},
        )
        settings.pd_disagg.prefill = bound
        settings.pd_disagg.decode = bound.model_copy(deep=True)

        orchestrator = PdDisaggOrchestrator(settings, "run123", _FakePhaseRunner())

        summary = orchestrator.run()

        # Without the wiring the preflight reads an empty shared value and rejects the binding.
        assert summary["cluster_bindings"]["prefill"]["node_count"] == 2
        assert summary["cluster_bindings"]["decode"]["node_count"] == 2

    def test_top_k_zero_still_outputs_selected_ratio_and_instance_recommendation(self, tmp_path):
        settings = self._settings(tmp_path)
        settings.pd_disagg.top_k = 0
        orchestrator = PdDisaggOrchestrator(settings, "run123", _FakePhaseRunner())

        summary = orchestrator.run()

        assert summary["status"] == "service_search_completed"
        assert summary["instances"] is not None
        candidates_path = tmp_path / "pd_disagg" / "run123" / "pd_ratio_candidates.csv"
        candidate_lines = [line for line in candidates_path.read_text(encoding="utf-8").splitlines() if line]
        assert len(candidate_lines) == 2

    def test_phase_artifact_separates_service_and_benchmark_params(self, tmp_path):
        phase_runner = MagicMock()
        csv_path = tmp_path / "phase.csv"
        phase_runner.run.return_value = (
            OptimizationResult(
                fitness=1.0,
                params={"SERVICE": 7, "CONCURRENCY": 4},
                performance_index=PerformanceIndex(throughput=12.5),
                service_param_names=("SERVICE",),
                benchmark_param_names=("CONCURRENCY",),
            ),
            csv_path,
        )
        orchestrator = PdDisaggOrchestrator(self._settings(tmp_path), "run123", phase_runner)

        result = orchestrator._run_phase(PREFILL_PHASE)

        assert result.service_params == {"SERVICE": 7}
        assert result.benchmark_params == {"CONCURRENCY": 4}
        artifact = json.loads(orchestrator._phase_result_path(PREFILL_PHASE).read_text(encoding="utf-8"))
        assert artifact["service_params"] == {"SERVICE": 7}
        assert artifact["benchmark_params"] == {"CONCURRENCY": 4}

    def test_decode_failure_preserves_prefill_artifacts_and_failed_summary(self, tmp_path):
        runner = _FakePhaseRunner(fail_phase=DECODE_PHASE)
        orchestrator = PdDisaggOrchestrator(self._settings(tmp_path), "run123", runner)

        with pytest.raises(PdDisaggError, match="decode"):
            orchestrator.run()

        run_dir = tmp_path / "pd_disagg" / "run123"
        assert (run_dir / PREFILL_PHASE / "phase_result.json").is_file()
        summary = json.loads((run_dir / "pd_disagg_summary.json").read_text(encoding="utf-8"))
        assert summary["status"] == "failed"
        assert summary["failed_phase"] == DECODE_PHASE
        assert summary[PREFILL_PHASE]["status"] == "success"


class _BenchmarkPlugin:
    def __init__(self, **kwargs):
        self.data_field = (
            OptimizerConfigField(name="CONCURRENCY", config_position="env", min=1, max=8, dtype="int", value=4),
        )

    def stop(self, del_log=True):
        del del_log


class _SimulatorPlugin:
    def __init__(self, **kwargs):
        self.data_field = (OptimizerConfigField(name="SERVICE", min=1, max=2, value=1),)


class TestOptixPhaseRunner:
    @pytest.mark.parametrize(
        ("global_others", "phase_others", "should_warn"),
        [
            ("--datasets decode_data", None, True),
            ("--datasets decode_data --summarizer stable_stage", None, False),
            ("--datasets decode_data", "--datasets decode_data --summarizer stable_stage", False),
            ("--datasets decode_data --summarizer stable_stage", "--datasets decode_data", True),
        ],
    )
    def test_decode_aisbench_stable_stage_warning(self, tmp_path, global_others, phase_others, should_warn):
        settings = Settings(output=tmp_path)
        settings.ais_bench.command.others = global_others
        runner = OptixPhaseRunner(
            settings,
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )
        phase = PdDisaggPhaseConfig(
            benchmark_policy="ais_bench",
            benchmark_command_overrides={} if phase_others is None else {"others": phase_others},
        )
        with patch("optix.optimizer.pd_disagg.logger.warning") as warning:
            runner._warn_if_decode_aisbench_not_stable(PdDisaggConfig(decode=phase))

        assert warning.called is should_warn

    def test_decode_aisbench_warning_does_not_apply_to_other_benchmarks(self, tmp_path):
        settings = Settings(output=tmp_path)
        settings.ais_bench.command.others = "--datasets decode_data"
        runner = OptixPhaseRunner(
            settings,
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )
        with patch("optix.optimizer.pd_disagg.logger.warning") as warning:
            runner._warn_if_decode_aisbench_not_stable(PdDisaggConfig())

        warning.assert_not_called()

    def test_preflight_checks_decode_aisbench_summary_mode(self, tmp_path):
        settings = Settings(output=tmp_path)
        runner = OptixPhaseRunner(
            settings,
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )
        config = PdDisaggConfig()
        with (
            patch.object(runner, "_resolve_and_validate_plugins"),
            patch.object(runner, "_warn_if_decode_aisbench_not_stable") as warn,
        ):
            runner.preflight(config)

        warn.assert_called_once_with(config)

    def test_resolve_and_validate_plugins_returns_registered_classes(self, tmp_path):
        runtime_ctx = MagicMock()
        deploy_env = {"PATH": "/usr/bin"}
        runner = OptixPhaseRunner(
            Settings(output=tmp_path),
            runtime_ctx=runtime_ctx,
            deploy_env=deploy_env,
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )
        phase = PdDisaggPhaseConfig(engine="pd_plugin", benchmark_policy="pd_benchmark")

        with (
            patch.dict("optix.optimizer.register.simulates", {"pd_plugin": _SimulatorPlugin}),
            patch.dict("optix.optimizer.register.benchmarks", {"pd_benchmark": _BenchmarkPlugin}),
            patch("optix.optimizer.register.validate_simulator_policy") as validate_simulator,
            patch("optix.optimizer.register.validate_benchmark_policy") as validate_benchmark,
            patch("optix.deploy_env.validate_deploy_stack") as validate_stack,
        ):
            simulator_cls, benchmark_cls = runner._resolve_and_validate_plugins(PREFILL_PHASE, phase)

        assert simulator_cls is _SimulatorPlugin
        assert benchmark_cls is _BenchmarkPlugin
        validate_simulator.assert_called_once_with("pd_plugin")
        validate_benchmark.assert_called_once_with("pd_benchmark")
        validate_stack.assert_called_once_with(
            engine="pd_plugin",
            benchmark="pd_benchmark",
            env=deploy_env,
            ctx=runtime_ctx,
        )

    def test_run_rejects_disabled_simulator_lifecycle(self, tmp_path):
        settings = Settings(
            output=tmp_path,
            skip_pso=True,
            n_particles=0,
            iters=0,
            manage_simulator_lifecycle=False,
        )
        runner = OptixPhaseRunner(
            settings,
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=0,
        )

        with pytest.raises(PdDisaggError, match="requires manage_simulator_lifecycle=true"):
            runner.run(PREFILL_PHASE, PdDisaggPhaseConfig(), tmp_path / PREFILL_PHASE)

    def test_preflight_rejects_missing_plugin_before_search(self, tmp_path):
        runner = OptixPhaseRunner(
            Settings(output=tmp_path),
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )

        with (
            patch.dict("optix.optimizer.register.simulates", {}, clear=True),
            patch.dict("optix.optimizer.register.benchmarks", {}, clear=True),
            pytest.raises(PdDisaggError, match="is not registered"),
        ):
            runner.preflight(PdDisaggConfig())

    def test_explicit_target_fields_replace_config_backed_plugin_fields(self, tmp_path):
        runner = OptixPhaseRunner(
            Settings(output=tmp_path),
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )
        service = OptimizerConfigField(name="SERVICE", min=1, max=2, value=1)
        ignored_service = OptimizerConfigField(name="OTHER_SERVICE", min=1, max=2, value=1)
        concurrency = OptimizerConfigField(name="CONCURRENCY", min=1, max=8, value=4)

        class ConfigBackedPlugin:
            def __init__(self, fields):
                self.config = SimpleNamespace(target_field=list(fields))

            @property
            def data_field(self):
                return tuple(self.config.target_field)

        simulator = ConfigBackedPlugin([service, ignored_service])
        benchmark = ConfigBackedPlugin([concurrency])
        phase = PdDisaggPhaseConfig(target_field=[service, concurrency])

        resolved = runner._resolve_target_fields(simulator, benchmark, phase)

        assert [field.name for field in resolved] == ["SERVICE", "CONCURRENCY"]
        assert [field.name for field in simulator.config.target_field] == ["SERVICE"]
        assert [field.name for field in benchmark.config.target_field] == ["CONCURRENCY"]

    def test_native_load_fields_are_owned_by_benchmark_without_mutating_shared_config(self, tmp_path):
        runner = OptixPhaseRunner(
            Settings(output=tmp_path),
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )

        class ConfigBackedPlugin:
            def __init__(self, fields):
                self.config = SimpleNamespace(target_field=list(fields))

            @property
            def data_field(self):
                return tuple(self.config.target_field)

        service = OptimizerConfigField(name="SERVICE", min=1, max=2, value=1)
        concurrency = OptimizerConfigField(name="CONCURRENCY", min=1, max=8, value=4)
        request_rate = OptimizerConfigField(name="REQUESTRATE", min=1, max=8, value=4)
        simulator = ConfigBackedPlugin([service, concurrency, request_rate])
        benchmark = ConfigBackedPlugin([])
        shared_simulator_config = simulator.config

        resolved = runner._resolve_target_fields(simulator, benchmark, PdDisaggPhaseConfig())

        assert [field.name for field in resolved] == ["SERVICE", "CONCURRENCY", "REQUESTRATE"]
        assert [field.name for field in simulator.data_field] == ["SERVICE"]
        assert [field.name for field in benchmark.data_field] == ["CONCURRENCY", "REQUESTRATE"]
        assert [field.name for field in shared_simulator_config.target_field] == [
            "SERVICE",
            "CONCURRENCY",
            "REQUESTRATE",
        ]

    def test_phase_local_benchmark_command_override_does_not_mutate_shared_config(self, tmp_path):
        runner = OptixPhaseRunner(
            Settings(output=tmp_path),
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )
        shared_config = SimpleNamespace(
            command=SimpleNamespace(others="--random-output-len 256"),
            target_field=[],
        )
        benchmark = SimpleNamespace(config=shared_config, update_command=MagicMock())
        phase = PdDisaggPhaseConfig(benchmark_command_overrides={"others": "--random-output-len 1"})

        runner._apply_benchmark_command_overrides(benchmark, PREFILL_PHASE, phase)

        assert shared_config.command.others == "--random-output-len 256"
        assert benchmark.config.command.others == "--random-output-len 1"
        benchmark.update_command.assert_called_once_with()

    def test_prefill_and_decode_have_independent_simulator_commands_and_search_fields(self, tmp_path):
        runner = OptixPhaseRunner(
            Settings(output=tmp_path),
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )
        shared_config = SimpleNamespace(command=SimpleNamespace(others="--common"), target_field=[])
        prefill_simulator = SimpleNamespace(config=shared_config, update_command=MagicMock())
        decode_simulator = SimpleNamespace(config=shared_config, update_command=MagicMock())
        prefill_field = OptimizerConfigField(name="P_SERVICE", min=1, max=2, value=1)
        decode_field = OptimizerConfigField(name="D_SERVICE", min=3, max=4, value=3)
        prefill = PdDisaggPhaseConfig(
            simulator_command_overrides={"others": "--tensor-parallel-size 4"},
            target_field=[prefill_field],
        )
        decode = PdDisaggPhaseConfig(
            simulator_command_overrides={"others": "--tensor-parallel-size 2"},
            target_field=[decode_field],
        )

        runner._apply_simulator_command_overrides(prefill_simulator, PREFILL_PHASE, prefill)
        runner._apply_simulator_command_overrides(decode_simulator, DECODE_PHASE, decode)

        assert shared_config.command.others == "--common"
        assert prefill_simulator.config.command.others == "--tensor-parallel-size 4"
        assert decode_simulator.config.command.others == "--tensor-parallel-size 2"
        assert [field.name for field in prefill.target_field] == ["P_SERVICE"]
        assert [field.name for field in decode.target_field] == ["D_SERVICE"]
        prefill_simulator.update_command.assert_called_once_with()
        decode_simulator.update_command.assert_called_once_with()

    def test_unknown_benchmark_command_override_is_rejected(self, tmp_path):
        runner = OptixPhaseRunner(
            Settings(output=tmp_path),
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )
        benchmark = SimpleNamespace(config=SimpleNamespace(command=SimpleNamespace(others=""), target_field=[]))
        phase = PdDisaggPhaseConfig(benchmark_command_overrides={"unknown": "value"})

        with pytest.raises(PdDisaggError, match="has no fields"):
            runner._apply_benchmark_command_overrides(benchmark, PREFILL_PHASE, phase)

    def test_unknown_simulator_command_override_is_rejected(self, tmp_path):
        runner = OptixPhaseRunner(
            Settings(output=tmp_path),
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )
        simulator = SimpleNamespace(config=SimpleNamespace(command=SimpleNamespace(others=""), target_field=[]))
        phase = PdDisaggPhaseConfig(simulator_command_overrides={"unknown": "value"})

        with pytest.raises(PdDisaggError, match="simulator command has no fields"):
            runner._apply_simulator_command_overrides(simulator, PREFILL_PHASE, phase)

    def test_decode_rejects_fixed_request_rate_before_search(self, tmp_path):
        runner = OptixPhaseRunner(
            Settings(output=tmp_path),
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )
        phase = PdDisaggPhaseConfig(
            engine="pd_plugin",
            benchmark_policy="pd_benchmark",
            fine_tune_mode="pd_disaggregation",
            target_field=[
                OptimizerConfigField(name="SERVICE", min=1, max=2, value=1),
                OptimizerConfigField(name="CONCURRENCY", min=1, max=8, value=4),
                OptimizerConfigField(name="REQUESTRATE", min=0, max=0, value=0),
            ],
        )

        with (
            patch.dict("optix.optimizer.register.simulates", {"pd_plugin": _SimulatorPlugin}),
            patch.dict("optix.optimizer.register.benchmarks", {"pd_benchmark": _BenchmarkPlugin}),
            patch("optix.optimizer.register.validate_simulator_policy"),
            patch("optix.optimizer.register.validate_benchmark_policy"),
            patch("optix.deploy_env.validate_deploy_stack"),
            pytest.raises(PdDisaggError, match="configurable REQUESTRATE range"),
        ):
            runner.run(DECODE_PHASE, phase, tmp_path / DECODE_PHASE)

    def test_top_k_zero_skips_decode_fine_tune_field_validation(self, tmp_path):
        runner = OptixPhaseRunner(
            Settings(output=tmp_path),
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=0,
        )
        phase = PdDisaggPhaseConfig(
            engine="pd_plugin",
            benchmark_policy="pd_benchmark",
            fine_tune_mode="pd_disaggregation",
            target_field=[
                OptimizerConfigField(name="SERVICE", min=1, max=2, value=1),
                OptimizerConfigField(name="CONCURRENCY", min=1, max=8, value=4),
                OptimizerConfigField(name="REQUESTRATE", min=0, max=0, value=0),
            ],
        )
        storage = MagicMock(save_file=tmp_path / "data.csv")
        optimizer = MagicMock()
        optimizer.run_plugin.return_value = _optimization_result(concurrency=4, throughput=20)

        with (
            patch.dict("optix.optimizer.register.simulates", {"pd_plugin": _SimulatorPlugin}),
            patch.dict("optix.optimizer.register.benchmarks", {"pd_benchmark": _BenchmarkPlugin}),
            patch("optix.optimizer.register.validate_simulator_policy"),
            patch("optix.optimizer.register.validate_benchmark_policy"),
            patch("optix.deploy_env.validate_deploy_stack"),
            patch("optix.optimizer.store.DataStorage", return_value=storage) as storage_cls,
            patch("optix.optimizer.scheduler.Scheduler"),
            patch("optix.optimizer.experience_fine_tunning.FineTune"),
            patch("optix.optimizer.optimizer.PSOOptimizer", return_value=optimizer),
        ):
            runner.run(DECODE_PHASE, phase, tmp_path / DECODE_PHASE)

        storage_config = storage_cls.call_args.args[0]
        assert storage_config.pso_top_k == 0
        optimizer.run_plugin.assert_called_once_with()

    def test_prefill_and_decode_use_independent_search_budgets(self, tmp_path):
        settings = Settings(
            output=tmp_path,
            n_particles=5,
            iters=10,
            use_request_rate_calibration=False,
        )
        runner = OptixPhaseRunner(
            settings,
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )
        storage = MagicMock(save_file=tmp_path / "data.csv")
        optimizer = MagicMock()
        optimizer.run_plugin.return_value = _optimization_result(concurrency=4, throughput=20)
        phases = (
            (
                PREFILL_PHASE,
                PdDisaggPhaseConfig(
                    engine="pd_plugin",
                    benchmark_policy="pd_benchmark",
                    benchmark_run_count=1,
                    n_particles=8,
                    iters=4,
                ),
            ),
            (
                DECODE_PHASE,
                PdDisaggPhaseConfig(
                    engine="pd_plugin",
                    benchmark_policy="pd_benchmark",
                    benchmark_run_count=2,
                    n_particles=12,
                    iters=6,
                ),
            ),
        )
        with (
            patch.dict("optix.optimizer.register.simulates", {"pd_plugin": _SimulatorPlugin}),
            patch.dict("optix.optimizer.register.benchmarks", {"pd_benchmark": _BenchmarkPlugin}),
            patch("optix.optimizer.register.validate_simulator_policy"),
            patch("optix.optimizer.register.validate_benchmark_policy"),
            patch("optix.deploy_env.validate_deploy_stack"),
            patch("optix.optimizer.store.DataStorage", return_value=storage),
            patch("optix.optimizer.scheduler.Scheduler") as scheduler_cls,
            patch("optix.optimizer.experience_fine_tunning.FineTune"),
            patch("optix.optimizer.optimizer.PSOOptimizer", return_value=optimizer) as pso_cls,
        ):
            for phase_name, phase_config in phases:
                runner.run(phase_name, phase_config, tmp_path / phase_name)

        assert [(call.kwargs["n_particles"], call.kwargs["iters"]) for call in pso_cls.call_args_list] == [
            (8, 4),
            (12, 6),
        ]
        assert all(call.kwargs["skip_pso"] is False for call in pso_cls.call_args_list)
        assert all(call.kwargs["manage_simulator_lifecycle"] is True for call in pso_cls.call_args_list)
        assert [call.kwargs["benchmark_run_count"] for call in scheduler_cls.call_args_list] == [1, 2]

    def test_request_rate_calibration_rejects_runtime_phase_benchmark_run_count(self, tmp_path):
        settings = Settings(output=tmp_path, use_request_rate_calibration=True)
        runner = OptixPhaseRunner(
            settings,
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=0,
        )
        phase = PdDisaggPhaseConfig(
            engine="pd_plugin",
            benchmark_policy="pd_benchmark",
            benchmark_run_count=2,
            target_field=[OptimizerConfigField(name="SERVICE", min=1, max=2, value=1)],
        )
        storage = MagicMock(save_file=tmp_path / "data.csv")
        optimizer = MagicMock()
        optimizer.run_plugin.return_value = _optimization_result(concurrency=4, throughput=20)

        with (
            patch.dict("optix.optimizer.register.simulates", {"pd_plugin": _SimulatorPlugin}),
            patch.dict("optix.optimizer.register.benchmarks", {"pd_benchmark": _BenchmarkPlugin}),
            patch("optix.optimizer.register.validate_simulator_policy"),
            patch("optix.optimizer.register.validate_benchmark_policy"),
            patch("optix.deploy_env.validate_deploy_stack"),
            patch("optix.optimizer.store.DataStorage", return_value=storage),
            patch("optix.optimizer.scheduler.Scheduler") as scheduler_cls,
            patch("optix.optimizer.experience_fine_tunning.FineTune"),
            patch("optix.optimizer.optimizer.PSOOptimizer", return_value=optimizer),
        ):
            with pytest.raises(
                PdDisaggError,
                match="benchmark_run_count=2 requires use_request_rate_calibration=false",
            ):
                runner.run(PREFILL_PHASE, phase, tmp_path / PREFILL_PHASE)

        scheduler_cls.assert_not_called()

    def test_phase_search_budget_falls_back_to_top_level_settings(self, tmp_path):
        runner = OptixPhaseRunner(
            Settings(output=tmp_path, n_particles=5, iters=10),
            runtime_ctx=MagicMock(),
            deploy_env={},
            bak_path=None,
            load_breakpoint=False,
            top_k=3,
        )

        assert runner._resolve_search_budget(PdDisaggPhaseConfig()) == (5, 10)
