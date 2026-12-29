# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodeling is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Ownership: agent. Keep each benchmark and its workers in one owned process group."""

import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager


def _signal_group(process, kill_group, sig):
    process.poll()  # Reap the leader even when the wrapper leaves workers behind.
    try:
        kill_group(process.pid, sig)
    except ProcessLookupError:
        return False
    return True


def _cleanup_group(process, kill_group):
    for sig in (signal.SIGTERM, signal.Signals["SIGKILL"]):
        if not _signal_group(process, kill_group, sig):
            return
        deadline = time.monotonic() + 3
        while _signal_group(process, kill_group, 0):
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        else:
            return
    raise RuntimeError(f"Could not confirm benchmark group {process.pid} exited")


@contextmanager
def _windows_job(command, output):
    # Gate the launcher on stdin until it belongs to the job. Even a very short-lived
    # wrapper cannot spawn a worker outside the job before assignment.
    import ctypes
    from ctypes import wintypes

    loader = getattr(ctypes, "WinDLL", None)
    win_error = getattr(ctypes, "WinError", None)
    if loader is None or win_error is None:
        raise RuntimeError("Windows Job Objects are unavailable")
    kernel = loader("kernel32")
    handle = wintypes.HANDLE
    kernel.CreateJobObjectW.restype = handle
    kernel.OpenProcess.restype = handle

    def check(result):
        if not result:
            raise win_error()
        return result

    class Accounting(ctypes.Structure):
        _fields_ = [
            ("times", ctypes.c_longlong * 4),
            ("page_faults", wintypes.DWORD),
            ("total", wintypes.DWORD),
            ("active", wintypes.DWORD),
            ("terminated", wintypes.DWORD),
        ]

    launcher = (
        "import subprocess,sys\n"
        "if sys.stdin.buffer.read(1) != b'1': sys.exit(1)\n"
        "sys.exit(subprocess.call(sys.argv[1:], stdin=subprocess.DEVNULL))"
    )
    job = handle(check(kernel.CreateJobObjectW(None, None)))
    try:
        with subprocess.Popen(
            [sys.executable, "-I", "-c", launcher, *command],
            stdin=subprocess.PIPE,
            stdout=output,
            stderr=subprocess.STDOUT,
        ) as process:
            try:
                # PROCESS_SET_QUOTA | PROCESS_TERMINATE are required for assignment.
                child = handle(check(kernel.OpenProcess(0x0101, False, process.pid)))
                try:
                    check(kernel.AssignProcessToJobObject(job, child))
                finally:
                    kernel.CloseHandle(child)
                process.stdin.write(b"1")
                process.stdin.close()
                yield process
            finally:
                process.stdin.close()
                check(kernel.TerminateJobObject(job, 1))
                counters = Accounting()
                deadline = time.monotonic() + 3
                while True:
                    check(
                        kernel.QueryInformationJobObject(job, 1, ctypes.byref(counters), ctypes.sizeof(counters), None)
                    )
                    if not counters.active:
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Could not confirm benchmark job exited")
                    time.sleep(0.05)
    finally:
        kernel.CloseHandle(job)


@contextmanager
def benchmark_process(command, output):
    if os.name == "nt":
        with _windows_job(command, output) as process:
            yield process
        return
    kill_group = getattr(os, "killpg", None)
    if kill_group is None:
        raise RuntimeError("Benchmark process groups are unavailable on this platform")
    process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        yield process
    finally:
        _cleanup_group(process, kill_group)
