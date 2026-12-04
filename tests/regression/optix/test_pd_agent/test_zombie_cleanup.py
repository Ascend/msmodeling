# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2.
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "contrib/optix/vllm_pd_simulator/vllm_pd_simulator/scripts/pd/check_pd_process.sh"
)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires Linux process states")
def test_real_zombie_is_ignored_by_both_shell_checks(tmp_path):
    pid = getattr(os, "fork")()
    if pid == 0:
        import ctypes

        ctypes.CDLL(None).prctl(15, b"VLLM::test", 0, 0, 0)
        os._exit(0)
    try:
        for _ in range(200):
            status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
            if "State:\tZ" in status:
                break
            time.sleep(0.01)
        else:
            pytest.fail("child did not become a zombie")
        direct = subprocess.run(["bash", str(SCRIPT), str(pid)], capture_output=True, text=True, check=False)
        assert direct.returncode == 1 and "zombie" in direct.stdout

        # Exercise the actual matching functions with this PID, without scanning
        # or interfering with other processes on the host.
        script_text = SCRIPT.read_text(encoding="utf-8")
        functions = script_text[script_text.index("_is_zombie() {") : script_text.index("# <pid> 路径")]
        command = "PROCESS_PATTERN='VLLM::'; EXCLUDE_PATTERN='simulator|optimizer|stop_pd_process|check_pd_process'\n"
        target = subprocess.run(["bash", "-c", command + functions + f'\n_is_target {pid}'], check=False)
        assert target.returncode == 1

        # Inject a synthetic npu-smi table to exercise the complete --gpus path.
        npu_smi = tmp_path / "npu-smi"
        npu_smi.write_text(
            "#!/bin/sh\n"
            "printf '%s\\n' '| 0 Ascend | info |' '| 0 | info |' "
            f"'| NPU Chip | Process id |' '| 0 0 | {pid} |'\n",
            encoding="utf-8",
        )
        npu_smi.chmod(0o755)
        env = os.environ.copy()
        env["PATH"] = f"{tmp_path}:{env['PATH']}"
        scan = subprocess.run(
            ["bash", str(SCRIPT), "--gpus", "0"], env=env, capture_output=True, text=True, check=False
        )
        assert scan.returncode == 0, scan.stderr
        assert "no process on specified" in scan.stderr
        assert "parsed 0 cards" not in scan.stderr

        live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "VLLM::test"])
        try:
            npu_smi.write_text(
                npu_smi.read_text(encoding="utf-8").replace(f"| {pid} |", f"| {live.pid} |"), encoding="utf-8"
            )
            scan = subprocess.run(
                ["bash", str(SCRIPT), "--gpus", "0"], env=env, capture_output=True, text=True, check=False
            )
            assert scan.returncode == 1, scan.stderr
            assert f"PID={live.pid}" in scan.stdout
        finally:
            live.terminate()
            live.wait(timeout=5)

        from types import SimpleNamespace
        from optix.optimizer.pd_adapter import verify_shutdown

        class LocalExecutor:
            def run(self, command, **kwargs):
                result = subprocess.run(command, shell=True, capture_output=True, text=True, check=False)
                return SimpleNamespace(ok=result.returncode == 0, stdout=result.stdout, stderr=result.stderr)

            def close(self):
                pass

        plan = {"nodes": [{"pid": pid, "port": 65534, "label": "test", "node_config": {}}]}
        verify_shutdown(plan, lambda node: LocalExecutor())
        assert plan["cleanup_confirmed"]
    finally:
        os.waitpid(pid, 0)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires Linux process states")
def test_direct_check_retains_live_and_absent_pid_semantics():
    process = subprocess.Popen(["sleep", "30"])
    try:
        live = subprocess.run(["bash", str(SCRIPT), str(process.pid)], capture_output=True, text=True, check=False)
        assert live.returncode == 0
    finally:
        process.terminate()
        process.wait(timeout=5)
    absent = subprocess.run(["bash", str(SCRIPT), str(process.pid)], capture_output=True, text=True, check=False)
    assert absent.returncode == 1
