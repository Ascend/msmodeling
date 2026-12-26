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
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from optix.optimizer.interfaces.benchmark import BenchmarkInterface
from optix.optimizer.observability import capture, listener
from optix.optimizer.observability.capture import ObservationManager, RemoteTarget
from optix.optimizer.plugins.benchmark import VllmBenchMark


class TestObservationManager(unittest.TestCase):
    def test_prepare_trial_sets_environment_and_isolates_service_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {}
            manager = ObservationManager(Path(tmp), env, "run", round_index=2)
            manager.prepare_trial("case_1")
            first_prom = Path(env["PROMETHEUS_MULTIPROC_DIR"])
            manager.prepare_trial("case_1")
            second_prom = Path(env["PROMETHEUS_MULTIPROC_DIR"])
            self.assertTrue(first_prom.is_dir())
            self.assertTrue(second_prom.is_dir())
            self.assertNotEqual(first_prom, second_prom)
            self.assertEqual(first_prom.name, "prometheus_multiproc_01")
            self.assertEqual(first_prom.parent.name, "metrics_data")
            self.assertEqual(first_prom.parent.parent.name, "bench-001")

    def test_service_environment_exposes_remote_prometheus_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = ObservationManager(Path(tmp), {}, "run", round_index=1)
            manager.prepare_trial("case_1")
            environment = manager.service_environment()
            self.assertEqual(environment, {"prometheus_root": "/tmp/optix_observability/run/prometheus"})

    def test_existing_service_reuses_prometheus_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {}
            manager = ObservationManager(Path(tmp), env, "run", round_index=1)
            manager.prepare_trial("case_1")
            prom_dir = Path(env["PROMETHEUS_MULTIPROC_DIR"])
            manager.prepare_trial("case_2", new_service=False)
            self.assertEqual(Path(env["PROMETHEUS_MULTIPROC_DIR"]), prom_dir)

    @patch.object(capture, "SETTLE_SECONDS", 0)
    def test_begin_and_finish_bench_writes_manifest_and_separate_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {}
            manager = ObservationManager(Path(tmp), env, "run", round_index=1)
            manager.prepare_trial("case_1")
            with (
                patch.object(manager, "_start_listener"),
                patch.object(capture, "_wait_for_first_snapshot"),
            ):
                first = manager.begin_bench(
                    metrics_url="http://127.0.0.1:8000/metrics",
                    phase="evaluation",
                    command=["vllm", "bench"],
                )
                manager.finish_bench(first, return_code=0, status="completed")
                second = manager.begin_bench(
                    metrics_url="http://127.0.0.1:8000/metrics",
                    phase="evaluation",
                    command=["vllm", "bench"],
                )
                manager.finish_bench(second, return_code=0, status="completed")
            self.assertNotEqual(first.directory, second.directory)
            manifest = json.loads((second.directory / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                set(manifest),
                {
                    "run_id",
                    "round",
                    "case_id",
                    "metrics_url",
                    "window",
                    "command",
                    "raw_path",
                },
            )
            self.assertEqual(manifest["window"]["start_ns"] <= manifest["window"]["end_ns"], True)
            self.assertGreater(manifest["window"]["start_ns"], 0)
            self.assertTrue(manifest["window"]["start_iso"])
            self.assertFalse((second.directory / "raw_prom" / "capture_index.csv").exists())
            self.assertEqual(second.directory.name, "metrics_data")
            self.assertTrue((second.directory / "raw_prom").is_dir())
            self.assertTrue((second.directory / "prometheus_multiproc_01").is_dir())
            self.assertTrue((second.directory / "manifest.json").exists())
            self.assertIn("bench_start", (second.directory / "bench_start_end.log").read_text(encoding="utf-8"))
            self.assertIn("bench_end", (second.directory / "bench_start_end.log").read_text(encoding="utf-8"))

    def test_start_listener_uses_session_raw_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "bench-001" / "metrics_data"
            (directory / "raw_prom").mkdir(parents=True)
            session = capture.BenchSession(
                directory=directory,
                metrics_url="http://127.0.0.1:8000/metrics",
                round_index=1,
                case_id="case_1",
                sequence=1,
                phase="evaluation",
                command=[],
                start_ns=0,
                start_iso="",
            )
            manager = ObservationManager(Path(tmp), {}, "run", round_index=1)
            with patch.object(capture.subprocess, "Popen") as popen:
                manager._start_listener(session)  # pylint: disable=protected-access
            command = popen.call_args.args[0]
            self.assertIn(str(directory / "raw_prom"), command)
            session.listener_log.close()

    @patch.object(capture, "SETTLE_SECONDS", 0)
    def test_begin_failure_returns_none_without_raising(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = ObservationManager(Path(tmp), {}, "run", round_index=1)
            manager.prepare_trial("case_1")
            with patch.object(manager, "_start_listener", side_effect=RuntimeError("boom")):
                session = manager.begin_bench(
                    metrics_url="http://127.0.0.1:8000/metrics",
                    phase="evaluation",
                    command=[],
                )
            self.assertIsNone(session)

    def test_prepare_trial_respects_external_prometheus_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            external = Path(tmp) / "external"
            external.mkdir()
            env = {"PROMETHEUS_MULTIPROC_DIR": str(external)}
            manager = ObservationManager(Path(tmp) / "out", env, "run", round_index=1)
            manager.prepare_trial("case_1")
            self.assertEqual(Path(env["PROMETHEUS_MULTIPROC_DIR"]), external)

    def test_begin_bench_without_prepared_trial_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = ObservationManager(Path(tmp), {}, "run", round_index=1)
            session = manager.begin_bench(
                metrics_url="http://127.0.0.1:8000/metrics",
                phase="evaluation",
                command=[],
            )
            self.assertIsNone(session)

    def test_finish_bench_survives_cleanup_and_manifest_write_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = ObservationManager(Path(tmp), {}, "run", round_index=1)
            manager.prepare_trial("case_1")
            directory = Path(tmp) / "round-1" / "case_1" / "bench-001" / "metrics_data"
            directory.mkdir(parents=True, exist_ok=True)
            listener_log = MagicMock()
            listener_log.close.side_effect = OSError("close failed")
            session = capture.BenchSession(
                directory=directory,
                metrics_url="http://127.0.0.1:8000/metrics",
                round_index=1,
                case_id="case_1",
                sequence=1,
                phase="evaluation",
                command=[],
                start_ns=1,
                start_iso="now",
                listener_log=listener_log,
            )
            with (
                patch.object(manager, "_stop_listener", side_effect=RuntimeError("stop failed")),
                patch.object(Path, "write_text", side_effect=OSError("disk full")),
            ):
                manager.finish_bench(session, return_code=1, status="failed")
            listener_log.close.assert_called_once()

    def test_link_prometheus_skips_external_and_warns_on_symlink_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            external = Path(tmp) / "external"
            external.mkdir()
            external_manager = ObservationManager(
                Path(tmp) / "out", {"PROMETHEUS_MULTIPROC_DIR": str(external)}, "run", round_index=1
            )
            external_manager._link_prometheus(Path(tmp))  # pylint: disable=protected-access
            manager = ObservationManager(Path(tmp) / "out2", {}, "run", round_index=1)
            manager.prepare_trial("case_1")
            metrics_dir = Path(tmp) / "metrics"
            metrics_dir.mkdir()
            with patch.object(Path, "symlink_to", side_effect=OSError("no link")):
                manager._link_prometheus(metrics_dir)  # pylint: disable=protected-access

    def test_stop_listener_terminates_and_kills_stuck_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            process = MagicMock()
            process.wait.side_effect = subprocess.TimeoutExpired(cmd="listener", timeout=1)
            session = capture.BenchSession(
                directory=directory,
                metrics_url="http://127.0.0.1:8000/metrics",
                round_index=1,
                case_id="case_1",
                sequence=1,
                phase="evaluation",
                command=[],
                start_ns=0,
                start_iso="",
                listener=process,
            )
            ObservationManager._stop_listener(session)  # pylint: disable=protected-access
            self.assertTrue((directory / "STOP_CAPTURE").exists())
            process.terminate.assert_called_once()
            process.kill.assert_called_once()
            self.assertIsNone(session.listener)
            idle_session = capture.BenchSession(
                directory=directory,
                metrics_url="http://127.0.0.1:8000/metrics",
                round_index=1,
                case_id="case_1",
                sequence=2,
                phase="evaluation",
                command=[],
                start_ns=0,
                start_iso="",
                listener=None,
            )
            ObservationManager._stop_listener(idle_session)  # pylint: disable=protected-access

    def test_wait_for_first_snapshot_returns_when_snapshot_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            (raw_dir / "metrics_1.prom").write_text("# sample\n", encoding="utf-8")
            capture._wait_for_first_snapshot(raw_dir)  # pylint: disable=protected-access

    def test_wait_for_first_snapshot_warns_after_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            with (
                patch.object(capture, "FIRST_SAMPLE_TIMEOUT_SECONDS", 10.0),
                patch.object(capture.time, "monotonic", side_effect=[0.0, 1.0, 11.0]),
                patch.object(capture.time, "sleep"),
            ):
                capture._wait_for_first_snapshot(raw_dir)  # pylint: disable=protected-access


class TestListener(unittest.TestCase):
    def test_parent_alive_handles_pid_states(self):
        self.assertTrue(listener._parent_alive(0))  # pylint: disable=protected-access
        with patch.object(listener.os, "kill", return_value=None):
            self.assertTrue(listener._parent_alive(123))  # pylint: disable=protected-access
        with patch.object(listener.os, "kill", side_effect=ProcessLookupError):
            self.assertFalse(listener._parent_alive(123))  # pylint: disable=protected-access
        with patch.object(listener.os, "kill", side_effect=PermissionError):
            self.assertTrue(listener._parent_alive(123))  # pylint: disable=protected-access

    def test_capture_once_writes_snapshot_and_ignores_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp)
            response = MagicMock()
            response.__enter__.return_value = response
            response.read.return_value = b"vllm:num_requests_running 1\n"
            with patch.object(listener.urllib.request, "urlopen", return_value=response):
                listener._capture_once("http://127.0.0.1:8000/metrics", raw_dir, 1.0)  # pylint: disable=protected-access
            snapshots = list(raw_dir.glob("metrics_*.prom"))
            self.assertEqual(len(snapshots), 1)
            self.assertEqual(snapshots[0].read_bytes(), b"vllm:num_requests_running 1\n")
            with patch.object(listener.urllib.request, "urlopen", side_effect=OSError("down")):
                listener._capture_once("http://127.0.0.1:8000/metrics", raw_dir, 1.0)  # pylint: disable=protected-access
            self.assertEqual(list(raw_dir.glob("*")), snapshots)

    def test_main_stops_immediately_when_stop_file_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw_prom"
            stop_file = Path(tmp) / "STOP_CAPTURE"
            stop_file.write_text("", encoding="utf-8")
            argv = [
                "listener.py",
                "--url",
                "http://127.0.0.1:8000/metrics",
                "--raw-dir",
                str(raw_dir),
                "--stop-file",
                str(stop_file),
            ]
            with patch.object(sys, "argv", argv):
                self.assertEqual(listener.main(), 0)
            self.assertTrue(raw_dir.is_dir())

    def test_main_captures_until_stop_file_appears(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw_prom"
            stop_file = Path(tmp) / "STOP_CAPTURE"
            argv = [
                "listener.py",
                "--url",
                "http://127.0.0.1:8000/metrics",
                "--raw-dir",
                str(raw_dir),
                "--stop-file",
                str(stop_file),
            ]

            def stop_after_sleep(_seconds):
                stop_file.write_text("", encoding="utf-8")

            with (
                patch.object(sys, "argv", argv),
                patch.object(listener, "_capture_once") as capture_once,
                patch.object(listener.time, "sleep", side_effect=stop_after_sleep),
            ):
                self.assertEqual(listener.main(), 0)
            capture_once.assert_called_once_with("http://127.0.0.1:8000/metrics", raw_dir, 5.0)


class TestBenchmarkMetricsUrl(unittest.TestCase):
    def test_interface_default_metrics_url_is_none(self):
        class _MinimalBenchmark(BenchmarkInterface):
            def update_command(self):
                pass

            def get_performance_index(self):
                return None

        benchmark = object.__new__(_MinimalBenchmark)
        self.assertIsNone(benchmark.metrics_url)

    def test_vllm_benchmark_metrics_url_normalizes_and_validates_port(self):
        benchmark = object.__new__(VllmBenchMark)
        benchmark.config = SimpleNamespace(command=SimpleNamespace(host="0.0.0.0", port=" 8000 "))
        self.assertEqual(benchmark.metrics_url, "http://127.0.0.1:8000/metrics")
        benchmark.config.command.host = "127.0.0.1"
        benchmark.config.command.port = "bad"
        self.assertIsNone(benchmark.metrics_url)


class TestSchedulerObservation(unittest.TestCase):
    def _scheduler(self):
        from optix.optimizer.scheduler import Scheduler

        simulator = MagicMock()
        benchmark = MagicMock()
        benchmark.process.poll.return_value = 0
        scheduler = Scheduler(simulator, benchmark, MagicMock(), engine="vllm")
        scheduler.simulate_run_info = ()
        scheduler._observation = MagicMock()
        scheduler._observation.begin_bench.return_value = MagicMock()
        return scheduler

    def test_observation_uses_data_storage_run_id(self):
        from optix.optimizer.scheduler import Scheduler

        benchmark = MagicMock()
        benchmark.metrics_url = "http://127.0.0.1:8000/metrics"
        simulator = MagicMock()
        simulator.env = {}
        storage = SimpleNamespace(optimization_run_id="run-from-storage")
        with tempfile.TemporaryDirectory() as tmp:
            scheduler = Scheduler(simulator, benchmark, storage, engine="vllm")
            scheduler.observability_root = Path(tmp)
            manager = scheduler._ensure_observation()
        self.assertEqual(manager.run_id, "run-from-storage")

    def test_observation_run_id_fallback_is_stable(self):
        from optix.optimizer.scheduler import Scheduler

        benchmark = MagicMock()
        benchmark.metrics_url = "http://127.0.0.1:8000/metrics"
        simulator = MagicMock()
        simulator.env = {}
        with tempfile.TemporaryDirectory() as tmp:
            scheduler = Scheduler(simulator, benchmark, MagicMock(), engine="vllm")
            scheduler.observability_root = Path(tmp)
            manager = scheduler._ensure_observation()
            self.assertRegex(manager.run_id, r"^[0-9a-f]{8}$")
            scheduler._observation = None
            replacement = scheduler._ensure_observation()
        self.assertEqual(replacement.run_id, manager.run_id)

    def test_observation_is_enabled(self):
        from optix.optimizer.scheduler import Scheduler

        benchmark = MagicMock()
        benchmark.metrics_url = "http://127.0.0.1:8000/metrics"
        simulator = MagicMock()
        simulator.env = {}
        scheduler = Scheduler(simulator, benchmark, MagicMock(), engine="vllm")
        self.assertIsNotNone(scheduler._ensure_observation())
        self.assertFalse(scheduler._observation_disabled)

    @patch("optix.optimizer.scheduler.time.sleep", return_value=None)
    def test_benchmark_pass_starts_and_finishes_observation(self, _):
        scheduler = self._scheduler()
        with patch.object(scheduler, "monitoring_status"):
            scheduler._run_benchmark_pass()
        scheduler._observation.begin_bench.assert_called_once()
        scheduler._observation.finish_bench.assert_called_once()
        args, kwargs = scheduler._observation.finish_bench.call_args
        self.assertEqual(kwargs["return_code"], 0)
        self.assertEqual(kwargs["status"], "completed")


if __name__ == "__main__":
    unittest.main()


class _FakeRemoteExecutor:
    def __init__(self, archive_source: Path):
        self.archive_source = archive_source
        self.commands = []
        self.uploaded = []

    def run(self, command, **_kwargs):
        self.commands.append(command)
        if "find " in command:
            return SimpleNamespace(returncode=0, failed=False, stdout="metrics_1.prom\n", stderr="")
        if command.endswith("echo $!"):
            return SimpleNamespace(returncode=0, failed=False, stdout="12345\n", stderr="")
        return SimpleNamespace(returncode=0, failed=False, stdout="", stderr="")

    def put(self, local_path, remote_path):
        self.uploaded.append((local_path, remote_path))

    def get(self, remote_path, local_path):
        Path(local_path).write_bytes(self.archive_source.read_bytes())


class TestRemoteObservation(unittest.TestCase):
    @patch.object(capture, "SETTLE_SECONDS", 0)
    @patch.object(capture, "STOP_TIMEOUT_SECONDS", 0)
    def test_remote_target_is_started_captured_and_manifested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "payload"
            (source / "raw_prom").mkdir(parents=True)
            (source / "raw_prom" / "metrics_1.prom").write_text("# sample\n", encoding="utf-8")
            archive = root / "payload.tar.gz"
            import tarfile

            with tarfile.open(archive, "w:gz") as bundle:
                bundle.add(source / "raw_prom", arcname="raw_prom")
            executor = _FakeRemoteExecutor(archive)
            manager = ObservationManager(Path(tmp) / "out", {}, "run", round_index=1)
            manager.set_remote_targets(
                [
                    RemoteTarget(
                        label="D-node",
                        role="decode",
                        metrics_url="http://192.0.2.10:8000/metrics",
                        executor=executor,
                        service_pid=4321,
                    )
                ]
            )
            manager.prepare_trial("case_1")
            with (
                patch.object(manager, "_start_listener"),
                patch.object(capture, "_wait_for_first_snapshot"),
            ):
                session = manager.begin_bench(
                    metrics_url="http://127.0.0.1:8000/metrics",
                    phase="evaluation",
                    command=["vllm", "bench"],
                )
                manager.finish_bench(session, return_code=0, status="completed")
            manifest = json.loads((session.directory / "manifest.json").read_text(encoding="utf-8"))
            target = manifest["targets"][0]
            self.assertEqual(target["label"], "D-node")
            self.assertEqual(target["status"], "completed")
            self.assertEqual(target["samples"], 1)
            self.assertTrue((session.directory / "D-node" / "raw_prom" / "metrics_1.prom").exists())
            self.assertFalse((session.directory / "raw_prom").exists())
            self.assertTrue(any(remote.endswith("/listener.py") for _, remote in executor.uploaded))
            self.assertTrue(any("STOP_CAPTURE" in command for command in executor.commands))
            self.assertTrue(any("--parent-pid 4321" in command for command in executor.commands))
            self.assertTrue(any(command.startswith("kill ") for command in executor.commands))

    @patch.object(capture, "SETTLE_SECONDS", 0)
    def test_multiple_remote_targets_share_benchmark_start_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "payload"
            (source / "raw_prom").mkdir(parents=True)
            (source / "raw_prom" / "metrics_1.prom").write_text("# sample\n", encoding="utf-8")
            archive = root / "payload.tar.gz"
            import tarfile

            with tarfile.open(archive, "w:gz") as bundle:
                bundle.add(source / "raw_prom", arcname="raw_prom")
            manager = ObservationManager(Path(tmp) / "out", {}, "run", round_index=1)
            manager.set_remote_targets(
                [
                    RemoteTarget(
                        label="P-node",
                        role="prefill",
                        metrics_url="http://192.0.2.10:8000/metrics",
                        executor=_FakeRemoteExecutor(archive),
                    ),
                    RemoteTarget(
                        label="D-node",
                        role="decode",
                        metrics_url="http://192.0.2.11:8000/metrics",
                        executor=_FakeRemoteExecutor(archive),
                    ),
                ]
            )
            manager.prepare_trial("case_1")
            with patch.object(capture, "_now", side_effect=[(123456, "start"), (123999, "end")]) as now:
                session = manager.begin_bench(metrics_url="", phase="evaluation", command=[])
                self.assertEqual(now.call_count, 1)
                self.assertEqual(session.start_ns, 123456)
                self.assertEqual([remote.start_ns for remote in session.remote], [123456, 123456])
                self.assertEqual([remote.start_iso for remote in session.remote], ["start", "start"])
                manager.finish_bench(session, return_code=0, status="completed")

    def test_remote_start_failure_and_setup_failed_finish(self):
        with tempfile.TemporaryDirectory() as tmp:
            executor = MagicMock()
            executor.run.side_effect = RuntimeError("ssh down")
            manager = ObservationManager(Path(tmp), {}, "run", round_index=1)
            manager.set_remote_targets(
                [RemoteTarget(label="P-node", metrics_url="http://192.0.2.10:8000/metrics", executor=executor)]
            )
            manager.prepare_trial("case_1")
            session = manager.begin_bench(metrics_url="", phase="evaluation", command=[])
            self.assertEqual(session.remote[0].status, "setup_failed")
            manager.finish_bench(session, return_code=0, status="completed")

    def test_remote_setup_failed_finish_stops_residual_listener(self):
        with tempfile.TemporaryDirectory() as tmp:
            executor = MagicMock()
            executor.run.return_value = SimpleNamespace(returncode=0, failed=False, stdout="", stderr="")
            manager = ObservationManager(Path(tmp), {}, "run", round_index=1)
            target = RemoteTarget(label="P-node", metrics_url="http://192.0.2.10:8000/metrics", executor=executor)
            directory = Path(tmp) / "P-node"
            state = capture.RemoteBenchState(
                target=target,
                directory=directory,
                remote_dir="/tmp/remote",
                status="setup_failed",
                listener_pid=123,
            )
            with patch.object(manager, "_stop_remote_listener", side_effect=RuntimeError("stop failed")):
                manager._finish_remote(state, return_code=0, status="failed")  # pylint: disable=protected-access
            self.assertEqual(state.status, "setup_failed")

    def test_stop_remote_listener_handles_missing_pid_and_forced_kill(self):
        with tempfile.TemporaryDirectory() as tmp:
            executor = MagicMock()
            executor.run.return_value = SimpleNamespace(returncode=0, failed=False, stdout="", stderr="")
            manager = ObservationManager(Path(tmp), {}, "run", round_index=1)
            target = RemoteTarget(label="P-node", metrics_url="http://192.0.2.10:8000/metrics", executor=executor)
            state = capture.RemoteBenchState(
                target=target,
                directory=Path(tmp) / "P-node",
                remote_dir="/tmp/remote",
                listener_pid=None,
            )
            manager._stop_remote_listener(state)  # pylint: disable=protected-access
            self.assertEqual(executor.run.call_count, 1)
            state.listener_pid = 123

            def run_side_effect(command, **_kwargs):
                if command.startswith("kill -0"):
                    return SimpleNamespace(returncode=0, failed=False, stdout="", stderr="")
                if command.startswith("kill "):
                    return SimpleNamespace(returncode=1, failed=True, stdout="", stderr="failed")
                return SimpleNamespace(returncode=0, failed=False, stdout="", stderr="")

            executor.run.side_effect = run_side_effect
            with (
                patch.object(capture, "STOP_TIMEOUT_SECONDS", 10.0),
                patch.object(capture.time, "monotonic", side_effect=[0.0, 1.0, 11.0]),
                patch.object(capture.time, "sleep"),
            ):
                manager._stop_remote_listener(state)  # pylint: disable=protected-access
            commands = [call.args[0] for call in executor.run.call_args_list]
            self.assertTrue(any(command.startswith("kill 123") for command in commands))

    def test_remote_finish_failure_marks_target_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            executor = MagicMock()
            executor.run.return_value = SimpleNamespace(returncode=0, failed=False, stdout="", stderr="")
            executor.get.side_effect = OSError("copy failed")
            manager = ObservationManager(Path(tmp), {}, "run", round_index=1)
            target = RemoteTarget(label="P-node", metrics_url="http://192.0.2.10:8000/metrics", executor=executor)
            directory = Path(tmp) / "P-node"
            state = capture.RemoteBenchState(
                target=target,
                directory=directory,
                remote_dir="/tmp/remote",
                status="running",
                listener_pid=None,
            )
            manager._finish_remote(state, return_code=0, status="completed")  # pylint: disable=protected-access
            self.assertEqual(state.status, "failed")
            self.assertIn("copy failed", state.error)

    def test_remote_run_failure_includes_detail_or_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            executor = MagicMock()
            executor.run.return_value = SimpleNamespace(returncode=1, failed=True, stdout="", stderr="")
            manager = ObservationManager(Path(tmp), {}, "run", round_index=1)
            target = RemoteTarget(label="P-node", metrics_url="http://192.0.2.10:8000/metrics", executor=executor)
            with self.assertRaisesRegex(RuntimeError, "remote command failed"):
                manager._remote_run(target, "false")  # pylint: disable=protected-access
            executor.run.return_value = SimpleNamespace(returncode=1, failed=True, stdout="", stderr="detail")
            with self.assertRaisesRegex(RuntimeError, "detail"):
                manager._remote_run(target, "false")  # pylint: disable=protected-access

    def test_wait_for_remote_snapshot_warns_after_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            executor = MagicMock()
            executor.run.return_value = SimpleNamespace(returncode=0, failed=False, stdout="", stderr="")
            manager = ObservationManager(Path(tmp), {}, "run", round_index=1)
            target = RemoteTarget(label="P-node", metrics_url="http://192.0.2.10:8000/metrics", executor=executor)
            with (
                patch.object(capture, "FIRST_SAMPLE_TIMEOUT_SECONDS", 10.0),
                patch.object(capture.time, "monotonic", side_effect=[0.0, 1.0, 11.0]),
                patch.object(capture.time, "sleep"),
            ):
                manager._wait_for_remote_snapshot(target, "/tmp/remote")  # pylint: disable=protected-access
            executor.run.assert_called_once()
