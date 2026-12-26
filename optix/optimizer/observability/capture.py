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

"""Per-benchmark Prometheus capture used by the optix scheduler."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess  # nosec B404
import sys
import tarfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence, TextIO

from loguru import logger

SETTLE_SECONDS = 2.5
SAMPLE_INTERVAL_SECONDS = 1.0
FIRST_SAMPLE_TIMEOUT_SECONDS = 10.0
REMOTE_COMMAND_TIMEOUT_SECONDS = 10.0
STOP_TIMEOUT_SECONDS = 5.0

_PROMETHEUS_ENV = "PROMETHEUS_MULTIPROC_DIR"
_REMOTE_OBSERVABILITY_ROOT = "/tmp/optix_observability"  # nosec B108


@dataclass
class RemoteTarget:
    """A service endpoint and the transport used to capture it on another node."""

    label: str
    metrics_url: str
    executor: object
    role: str = ""
    python: str = "python3"
    service_pid: Optional[int] = None


@dataclass
class RemoteBenchState:
    """State of one remote capture target during a benchmark window."""

    target: RemoteTarget
    directory: Path
    remote_dir: str
    status: str = "started"
    error: str = ""
    samples: int = 0
    start_ns: int = 0
    start_iso: str = ""
    listener_pid: Optional[int] = None


@dataclass
class BenchSession:
    """State of one benchmark capture window."""

    directory: Path
    metrics_url: str
    round_index: int
    case_id: str
    sequence: int
    phase: str
    command: list[str]
    start_ns: int
    start_iso: str
    local_enabled: bool = True
    listener: Optional[subprocess.Popen] = None
    listener_log: Optional[TextIO] = field(default=None, repr=False)
    remote: list[RemoteBenchState] = field(default_factory=list)


class ObservationManager:
    """Own the per-trial environment and per-benchmark listener lifecycle."""

    def __init__(
        self,
        root: Path,
        env: dict[str, str],
        run_id: str,
        round_index: int = 1,
        remote_targets: Optional[Sequence[RemoteTarget]] = None,
    ):
        self.root = Path(root)
        self.env = env
        self.run_id = _safe_name(run_id)
        self.round_index = round_index
        self.remote_targets = list(remote_targets or [])
        self._sequence = 0
        self._case_id = ""
        self._prepared_round: Optional[int] = None
        self._case_dir: Optional[Path] = None
        self._prom_external = bool(env.get(_PROMETHEUS_ENV))
        self._prom_dir: Optional[Path] = None
        self._prom_name: Optional[str] = None
        self._service_sequence = 0

    def set_remote_targets(self, targets: Sequence[RemoteTarget]) -> None:
        """Replace the remote targets used by subsequent benchmark passes."""

        self.remote_targets = list(targets)

    def service_environment(self) -> dict[str, str]:
        """Return values that multi-node service launchers must inject before startup."""

        return {"prometheus_root": f"{_REMOTE_OBSERVABILITY_ROOT}/{self.run_id}/prometheus"}

    def prepare_trial(self, case_id: str, *, new_service: bool = True) -> None:
        """Create trial directories and optionally prepare a new service process."""

        case_id = _safe_name(case_id or "trial")
        if self._case_id != case_id or self._prepared_round != self.round_index:
            self._sequence = 0
            self._case_id = case_id
            self._prepared_round = self.round_index
            self._case_dir = self.root / f"round-{self.round_index}" / case_id
            self._case_dir.mkdir(parents=True, exist_ok=True)
        metrics_dir = self._next_bench_dir() / "metrics_data"
        if self._prom_external:
            self._prom_dir = Path(self.env[_PROMETHEUS_ENV])
        elif new_service or self._prom_dir is None:
            self._service_sequence += 1
            self._prom_name = f"prometheus_multiproc_{self._service_sequence:02d}"
            self._prom_dir = metrics_dir / self._prom_name
            self.env[_PROMETHEUS_ENV] = str(self._prom_dir)
        self._prom_dir.mkdir(parents=True, exist_ok=True)

    def _next_bench_dir(self) -> Path:
        case_dir = self._case_dir or self.root
        return case_dir / f"bench-{self._sequence + 1:03d}"

    def begin_bench(self, *, metrics_url: str, phase: str, command: Optional[list[str]]) -> Optional[BenchSession]:
        """Start the listener and return the session, or ``None`` on setup failure."""

        if self._case_dir is None:
            return None
        self._sequence += 1
        directory = self._case_dir / f"bench-{self._sequence:03d}" / "metrics_data"
        local_enabled = not self.remote_targets
        if local_enabled:
            (directory / "raw_prom").mkdir(parents=True, exist_ok=True)
            self._link_prometheus(directory)
        session = BenchSession(
            directory=directory,
            metrics_url=metrics_url if local_enabled else "",
            round_index=self.round_index,
            case_id=self._case_id,
            sequence=self._sequence,
            phase=phase,
            command=[str(item) for item in (command or [])],
            start_ns=0,
            start_iso="",
            local_enabled=local_enabled,
        )
        try:
            if local_enabled:
                self._start_listener(session)
                _wait_for_first_snapshot(session.directory / "raw_prom")
                time.sleep(SETTLE_SECONDS)
            for target in self.remote_targets:
                session.remote.append(self._start_remote(session, target))
            session.start_ns, session.start_iso = _now()
            for remote in session.remote:
                if remote.status == "running":
                    remote.start_ns, remote.start_iso = session.start_ns, session.start_iso
            _append_timeline(
                session.directory / "bench_start_end.log", f"bench_start {session.start_iso} {session.start_ns}"
            )
            logger.info(
                "[observability] bench_start case={} bench={} phase={} url={} dir={}",
                session.case_id,
                session.sequence,
                session.phase,
                session.metrics_url,
                session.directory,
            )
            return session
        except Exception as error:
            logger.warning("[observability] failed to start benchmark capture: {}", error)
            self.finish_bench(session, return_code=None, status="setup_failed")
            return None

    def finish_bench(self, session: BenchSession, *, return_code: Optional[int], status: str) -> None:
        """Stop the listener and persist the benchmark manifest."""

        end_ns, end_iso = _now()
        if session.local_enabled:
            try:
                self._stop_listener(session)
            except Exception as error:  # pragma: no cover - defensive cleanup path
                logger.warning("[observability] failed to stop benchmark capture: {}", error)
            (session.directory / "STOP_CAPTURE").unlink(missing_ok=True)
            if session.listener_log is not None:
                try:
                    session.listener_log.close()
                except OSError:
                    pass
        for remote in session.remote:
            self._finish_remote(remote, return_code=return_code, status=status)
        _append_timeline(session.directory / "bench_start_end.log", f"bench_end {end_iso} {end_ns} status={status}")
        manifest = {
            "run_id": self.run_id,
            "round": session.round_index,
            "case_id": session.case_id,
            "metrics_url": session.metrics_url if session.local_enabled else "",
            "window": {
                "start_ns": session.start_ns,
                "end_ns": end_ns,
                "start_iso": session.start_iso,
                "end_iso": end_iso,
            },
            "command": session.command,
            "raw_path": str(session.directory / "raw_prom") if session.local_enabled else "",
        }
        if session.remote:
            manifest["targets"] = [
                {
                    "label": remote.target.label,
                    "role": remote.target.role,
                    "metrics_url": remote.target.metrics_url,
                    "remote_dir": remote.remote_dir,
                    "raw_path": str(remote.directory / "raw_prom"),
                    "status": remote.status,
                    "error": remote.error,
                    "samples": remote.samples,
                    "window": {
                        "start_ns": remote.start_ns,
                        "end_ns": end_ns,
                        "start_iso": remote.start_iso,
                        "end_iso": end_iso,
                    },
                }
                for remote in session.remote
            ]
        manifest_path = session.directory / "manifest.json"
        try:
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as error:
            logger.warning("[observability] failed to write manifest {}: {}", manifest_path, error)
        samples = _count_samples(session.directory / "raw_prom") if session.local_enabled else 0
        if session.local_enabled and status == "completed" and samples == 0:
            logger.warning(
                "[observability] no metrics samples captured for case={} bench={}", session.case_id, session.sequence
            )
        logger.info(
            "[observability] bench_end case={} bench={} status={} rc={} samples={} dir={}",
            session.case_id,
            session.sequence,
            status,
            return_code,
            samples,
            session.directory,
        )

    def _start_remote(self, session: BenchSession, target: RemoteTarget) -> RemoteBenchState:
        """Start one listener inside the target node/container."""

        label = _safe_name(target.label)
        remote_dir = (
            f"{_REMOTE_OBSERVABILITY_ROOT}/{self.run_id}/round-{session.round_index}/"
            f"{_safe_name(session.case_id)}/bench-{session.sequence:03d}/{label}"
        )
        local_dir = session.directory / label
        (local_dir / "raw_prom").mkdir(parents=True, exist_ok=True)
        state = RemoteBenchState(target=target, directory=local_dir, remote_dir=remote_dir)
        try:
            self._remote_run(target, f"mkdir -p {shlex.quote(remote_dir + '/raw_prom')}")
            listener = Path(__file__).with_name("listener.py")
            target.executor.put(str(listener), f"{remote_dir}/listener.py")
            parent_pid = ""
            if isinstance(target.service_pid, int) and target.service_pid > 0:
                parent_pid = f"--parent-pid {target.service_pid} "
            command = (
                f"nohup setsid {shlex.quote(target.python)} {shlex.quote(remote_dir + '/listener.py')} "
                f"--url {shlex.quote(target.metrics_url)} "
                f"--raw-dir {shlex.quote(remote_dir + '/raw_prom')} "
                f"--stop-file {shlex.quote(remote_dir + '/STOP_CAPTURE')} "
                f"--interval {SAMPLE_INTERVAL_SECONDS} "
                f"{parent_pid}"
                f"< /dev/null > {shlex.quote(remote_dir + '/listener.log')} 2>&1 & echo $!"
            )
            result = self._remote_run(target, command)
            output = str(getattr(result, "stdout", "") or "").strip()
            state.listener_pid = int(output.splitlines()[-1]) if output.isdigit() else None
            self._wait_for_remote_snapshot(target, remote_dir)
            time.sleep(SETTLE_SECONDS)
            state.status = "running"
            logger.info(
                "[observability] remote bench_start target={} url={} dir={}",
                target.label,
                target.metrics_url,
                remote_dir,
            )
        except Exception as error:
            state.status = "setup_failed"
            state.error = str(error)
            logger.warning("[observability] failed to start remote target {}: {}", target.label, error)
        return state

    def _stop_remote_listener(self, state: RemoteBenchState) -> None:
        """Ask the remote listener to stop and force termination after the timeout."""

        self._remote_run(
            state.target,
            f"touch {shlex.quote(state.remote_dir + '/STOP_CAPTURE')}",
        )
        if state.listener_pid is None:
            return
        deadline = time.monotonic() + STOP_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            result = self._remote_run(state.target, f"kill -0 {int(state.listener_pid)}", check=False)
            if getattr(result, "failed", False) or getattr(result, "returncode", 0) != 0:
                return
            time.sleep(0.2)
        result = self._remote_run(state.target, f"kill {int(state.listener_pid)}", check=False)
        if getattr(result, "failed", False) or getattr(result, "returncode", 0) != 0:
            logger.warning("[observability] failed to terminate remote listener for target={}", state.target.label)

    def _finish_remote(self, state: RemoteBenchState, *, return_code: Optional[int], status: str) -> None:
        """Stop one remote listener, copy its snapshots back, and clean up."""

        if state.status == "setup_failed":
            if state.listener_pid is not None:
                try:
                    self._stop_remote_listener(state)
                except Exception as error:
                    logger.warning(
                        "[observability] failed to stop remote listener for target={}: {}", state.target.label, error
                    )
            self._remote_cleanup(state)
            return
        try:
            self._stop_remote_listener(state)
            archive = f"{state.remote_dir}/raw_prom.tar.gz"
            self._remote_run(
                state.target,
                f"tar -czf {shlex.quote(archive)} -C {shlex.quote(state.remote_dir)} raw_prom",
            )
            local_archive = state.directory / "raw_prom.tar.gz"
            state.target.executor.get(archive, str(local_archive))
            with tarfile.open(local_archive, "r:gz") as bundle:
                _extract_tar(bundle, state.directory)
            local_archive.unlink(missing_ok=True)
            state.samples = _count_samples(state.directory / "raw_prom")
            state.status = status
            if state.status == "completed" and state.samples == 0:
                logger.warning("[observability] no remote samples captured for target={}", state.target.label)
        except Exception as error:
            state.status = "failed"
            state.error = str(error)
            logger.warning("[observability] failed to finish remote target {}: {}", state.target.label, error)
        finally:
            self._remote_cleanup(state)
            logger.info(
                "[observability] remote bench_end target={} status={} rc={} samples={} dir={}",
                state.target.label,
                state.status,
                return_code,
                state.samples,
                state.directory,
            )

    def _remote_run(self, target: RemoteTarget, command: str, *, check: bool = True):
        result = target.executor.run(command, hide=True, warn=True, timeout=REMOTE_COMMAND_TIMEOUT_SECONDS)
        if check and (getattr(result, "failed", False) or getattr(result, "returncode", 0) != 0):
            detail = (getattr(result, "stderr", "") or getattr(result, "stdout", "") or "").strip()
            raise RuntimeError(detail or f"remote command failed: {command}")
        return result

    def _wait_for_remote_snapshot(self, target: RemoteTarget, remote_dir: str) -> None:
        raw_dir = shlex.quote(remote_dir + "/raw_prom")
        deadline = time.monotonic() + FIRST_SAMPLE_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            result = self._remote_run(target, f"find {raw_dir} -type f -name 'metrics_*.prom' -print -quit")
            if str(getattr(result, "stdout", "") or "").strip():
                return
            time.sleep(0.2)
        logger.warning(
            "[observability] no remote snapshot from target={} within {}s", target.label, FIRST_SAMPLE_TIMEOUT_SECONDS
        )

    def _remote_cleanup(self, state: RemoteBenchState) -> None:
        try:
            self._remote_run(state.target, f"rm -rf {shlex.quote(state.remote_dir)}", check=False)
        except Exception as error:  # pragma: no cover - best-effort cleanup
            logger.debug("[observability] remote cleanup failed for {}: {}", state.target.label, error)

    def _link_prometheus(self, metrics_dir: Path) -> None:
        """Expose the service Prometheus directory inside every bench capture."""

        if self._prom_external or self._prom_dir is None or self._prom_name is None:
            return
        link = metrics_dir / self._prom_name
        if link.exists() or link.is_symlink():
            return
        try:
            link.symlink_to(os.path.relpath(self._prom_dir, metrics_dir), target_is_directory=True)
        except OSError as error:
            logger.warning("[observability] failed to link prometheus directory {}: {}", link, error)

    def _start_listener(self, session: BenchSession) -> None:
        session.listener_log = (session.directory / "listener.log").open("w", encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "optix.optimizer.observability.listener",
            "--url",
            session.metrics_url,
            "--raw-dir",
            str(session.directory / "raw_prom"),
            "--stop-file",
            str(session.directory / "STOP_CAPTURE"),
            "--interval",
            str(SAMPLE_INTERVAL_SECONDS),
            "--parent-pid",
            str(os.getpid()),
        ]
        session.listener = subprocess.Popen(  # nosec B603
            command,
            env=dict(self.env),
            stdout=session.listener_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    @staticmethod
    def _stop_listener(session: BenchSession) -> None:
        (session.directory / "STOP_CAPTURE").touch(exist_ok=True)
        process = session.listener
        if process is None:
            return
        try:
            process.wait(timeout=STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=STOP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
        session.listener = None


def _extract_tar(bundle: tarfile.TarFile, destination: Path) -> None:
    if sys.version_info >= (3, 12):
        bundle.extractall(destination, filter="data")
        return
    for member in bundle.getmembers():
        if member.name.startswith("/") or ".." in Path(member.name).parts:
            raise ValueError(f"unsafe tar member: {member.name}")
    bundle.extractall(destination)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "run"


def _now() -> tuple[int, str]:
    timestamp_ns = time.time_ns()
    return timestamp_ns, datetime.now().astimezone().isoformat(timespec="seconds")


def _append_timeline(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"{line}\n")


def _count_samples(raw_dir: Path) -> int:
    return sum(1 for _ in raw_dir.glob("metrics_*.prom"))


def _wait_for_first_snapshot(raw_dir: Path) -> None:
    deadline = time.monotonic() + FIRST_SAMPLE_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if any(raw_dir.glob("metrics_*.prom")):
            return
        time.sleep(0.2)
    logger.warning("[observability] no Prometheus snapshot received within {}s", FIRST_SAMPLE_TIMEOUT_SECONDS)
