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

import os
import re
import subprocess
import tempfile
import time
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from math import isinf, isnan
from pathlib import Path
from typing import Any, Optional

import psutil
from loguru import logger

from ...config.base_config import (
    CUSTOM_OUTPUT,
    MODEL_EVAL_STATE_CONFIG_PATH,
    ms_serviceparam_optimizer_config_path,
)
from ...deploy_env import RuntimeContext, materialize_command, resolve_deploy_context
from ...io_utils import open_file
from ...logging import SubprocessRole, format_subprocess_ready, format_subprocess_start
from ..utils import backup, close_file_fp, kill_children, kill_process, remove_file

# Mapping from field name to CLI flag name(s), used to remove CLI flags when removing
# name the same tuning quantity differently (vLLM: --request-rate, evalscope perf: --rate).
FIELD_TO_CLI_FLAGS = {
    "REQUESTRATE": ("--request-rate", "--rate"),
}

# Fields whose values are non-positive (<=0) should be considered invalid and CLI params removed.
# Dropping `--rate 0` is safe for evalscope: evalscope's default value for `--rate` is also 0
# (= unlimited traffic), so removing the explicit `--rate 0` leaves the same unlimited behaviour.
# Note: non-positive filtering is a semantic constraint for specific fields, not a universal behavior
NON_POSITIVE_INVALID_FIELDS = frozenset(FIELD_TO_CLI_FLAGS.keys())

SENSITIVE_ENV_PATTERNS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


@contextmanager
def _run_log_fd_lifecycle(prefix: str = "ms_serviceparam_optimizer_") -> Iterator[tuple[int, str]]:
    """Allocate a tempfile FD; close it only when setup raises before Popen takes ownership."""
    fd, path = tempfile.mkstemp(prefix=prefix)
    try:
        yield fd, path
    except Exception:
        close_file_fp(fd)
        raise


class CustomProcess:
    from ...config.config import OptimizerConfigField

    def __init__(
        self,
        bak_path: Optional[Path] = None,
        command: Optional[list[str]] = None,
        work_path: Optional[Path] = None,
        print_log: bool = False,
        process_name: str = "",
        runtime_ctx: Optional[RuntimeContext] = None,
        deploy_env: Optional[Mapping[str, str]] = None,
        subprocess_role: SubprocessRole = SubprocessRole.SERVICE,
    ):
        self.command = command
        self.bak_path = bak_path
        self.work_path = work_path or os.getcwd()
        self.run_log = None
        self.run_log_offset = None
        self.run_log_fp = None
        self.process = None
        self.print_log = print_log
        self.process_name = process_name
        # SubprocessRole.SERVICE | SubprocessRole.BENCHMARK — controls start/ready log wording
        self.subprocess_role = subprocess_role
        if (runtime_ctx is None) != (deploy_env is None):
            raise ValueError("runtime_ctx and deploy_env must be provided together")
        if runtime_ctx is None:
            self._runtime_ctx, self.env = resolve_deploy_context()
        else:
            self._runtime_ctx = runtime_ctx
            self.env = dict(deploy_env)
        from ...config.constant import ProcessState, Stage

        self._process_stage = ProcessState(stage=Stage.stop)

    @property
    def process_stage(self):
        return self._process_stage

    @process_stage.setter
    def process_stage(self, value):
        if value.stage == self._process_stage.stage:
            return
        self._process_stage = value

    @staticmethod
    def kill_residual_process(process_name):
        """
        Check environment, see if there are residual tasks and clean them up
        """
        _residual_process = []
        _all_process_name = process_name.split(",")
        for proc in psutil.process_iter(["pid", "name"]):
            if not hasattr(proc, "info"):
                continue
            _proc_flag = []
            for p in _all_process_name:
                if p not in proc.info["name"]:
                    _proc_flag.append(True)
                else:
                    _proc_flag.append(False)
            if all(_proc_flag):
                continue
            _residual_process.append(proc)
        if _residual_process:
            for _p_name in _all_process_name:
                try:
                    kill_process(_p_name)
                except Exception as e:
                    logger.error(f"Failed to kill process. {e}")
        time.sleep(1)

    def _split_merged_args(self):
        """
        Split merged args into independent parts.
        For example: '--compilation-config \'{"cudagraph_mode": "FULL_DECODE_ONLY"}\''
        Splits into: '--compilation-config' and '{"cudagraph_mode": "FULL_DECODE_ONLY"}'

        This resolves the issue where vllm's argument parser converts underscores in JSON keys to hyphens.
        Compatible with all JSON-like parameter input forms: bare JSON/quoted JSON/escaped JSON/fullwidth symbol JSON.
        Does not rely on hardcoded JSON parameter lists; auto-detects whether to split based on value format.
        """
        import json
        import re

        def clean_json_string(json_str):
            """
            Generic JSON string cleaning: based on syntax only, not coupled to any parameter names
            Handles: escape chars, outer quotes (single/double/fullwidth), fullwidth symbols, extra spaces
            """
            # 1. Restore escaped characters (\\" -> ", \\\\ -> \)
            json_str = json_str.replace('\\"', '"').replace("\\\\", "\\")
            # 2. Remove leading/trailing quotes of all types and extra spaces
            json_str = (
                json_str.strip().strip("'").strip('"').strip("\u2018").strip("\u2019").strip("\u201c").strip("\u201d")
            )
            # 3. Convert fullwidth symbols to halfwidth
            json_str = (
                json_str.replace("\uff0c", ",").replace("\uff1a", ":").replace("\uff08", "(").replace("\uff09", ")")
            )
            return json_str

        def is_json_like(value):
            """
            Determine if string is JSON format (based on syntax features only, no parameter coupling)
            Feature: contains {} and can be parsed as JSON (or can be parsed after cleaning)
            """
            cleaned = clean_json_string(value)
            try:
                parsed = json.loads(cleaned)
                return isinstance(parsed, (dict, list))
            except (json.JSONDecodeError, ValueError, TypeError):
                return False

        new_command = []
        i = 0
        while i < len(self.command):
            cmd_element = self.command[i]
            if not isinstance(cmd_element, str):
                new_command.append(cmd_element)
                i += 1
                continue

            # Match pattern: --param_name space quote...quote
            # Use \S+ to match param name (including dots and other chars)
            match = re.match(r"^(-\S+)\s+", cmd_element)
            if not match:
                new_command.append(cmd_element)
                i += 1
                continue

            param_name = match.group(1)
            rest = cmd_element[match.end() :]

            if not rest:
                new_command.append(cmd_element)
                i += 1
                continue

            # Check if it's JSON format (doesn't depend on hardcoded parameter list)
            if not is_json_like(rest):
                # Non-JSON format, keep as-is
                new_command.append(cmd_element)
                i += 1
                continue

            # Find the first quote
            first_char = rest[0]
            if first_char not in ('"', "'"):
                # No quotes, try to split directly
                cleaned_value = clean_json_string(rest)
                if is_json_like(rest):
                    new_command.append(param_name)
                    new_command.append(cleaned_value)
                else:
                    new_command.append(cmd_element)
                i += 1
                continue

            # Find the last matching quote
            last_idx = rest.rfind(first_char)
            if last_idx <= 0:
                new_command.append(cmd_element)
                i += 1
                continue

            json_value = rest[1:last_idx]

            # Clean the JSON string
            cleaned_value = clean_json_string(json_value)

            # Try to split, let vllm handle it even if it's not standard JSON
            new_command.append(param_name)
            new_command.append(cleaned_value)
            if not is_json_like(json_value):
                logger.warning(f"[FIX] Non-standard JSON param (vllm may parse it): {param_name} = {cleaned_value}")
            i += 1

        self.command = new_command

    def backup(self):
        # Backup operation, default to backing up log
        backup(self.run_log, self.bak_path, self.__class__.__name__)

    def before_run(self, run_params: Optional[tuple[OptimizerConfigField, ...]] = None):
        """
        Preparation work before running command
        Args:
            run_params: tuning parameter list, a tuple, each element defined by value and config_position
        """
        with _run_log_fd_lifecycle() as (fd, path):
            self.run_log_fp = fd
            self.run_log = path
            self.run_log_offset = 0
            self._prepare_run_params(run_params)

    def _prepare_run_params(self, run_params: Optional[tuple[OptimizerConfigField, ...]] = None):
        from ...config.config import get_settings

        if not run_params:
            if CUSTOM_OUTPUT not in self.env:
                self.env[CUSTOM_OUTPUT] = str(get_settings().output)
            if MODEL_EVAL_STATE_CONFIG_PATH not in self.env:
                self.env[MODEL_EVAL_STATE_CONFIG_PATH] = str(ms_serviceparam_optimizer_config_path)
            if self.command:
                self.command = materialize_command(
                    self.command,
                    self.env,
                    self._runtime_ctx,
                    cwd=getattr(self, "work_path", None),
                )
            return
        for k in run_params:
            if k.config_position == "env":
                # env type data, set environment variables and update variable references in command, all uppercase when setting
                _env_name = k.name.upper().strip()
                _var_name = f"${_env_name}"

                # Check if value is empty/invalid
                if isinstance(k.value, str):
                    value_flag = k.value is None or not k.value.strip()
                else:
                    value_flag = k.value is None or isnan(k.value) or isinf(k.value)

                if value_flag:
                    # When value is empty, delete from environment, do not set empty value
                    if _env_name in self.env:
                        del self.env[_env_name]
                        logger.debug(f"Removed empty env var: {_env_name}")
                else:
                    # When value is valid, set environment variable
                    self.env[_env_name] = str(k.value)

                # Handle variable references in the command line
                if _var_name not in self.command:
                    continue
                _i = self.command.index(_var_name)
                _cli_flags = FIELD_TO_CLI_FLAGS.get(_env_name, ())
                # Specific fields (e.g. REQUESTRATE) with non-positive values are considered invalid, to avoid causing assertion errors in benchmark
                if not value_flag and isinstance(k.value, (int, float)) and k.value <= 0:
                    if _env_name in NON_POSITIVE_INVALID_FIELDS:
                        value_flag = True
                if value_flag:
                    self.command.pop(_i)
                    if _i > 0 and self.command[_i - 1] in _cli_flags:
                        self.command.pop(_i - 1)
                else:
                    self.command[_i] = str(k.value)

        # Replace custom variables in the others fields
        # Supports using $VAR_NAME format custom variables in others parameters
        # For example: --speculative-config '{"num_speculative_tokens": $NUM_VAR,"method":"deepseek_mtp"}'
        # Note: this handles all parameters (including config_position="env" ones), because the original code's exact match replacement
        # cannot handle variables nested inside strings (like variables inside JSON format parameters)
        for k in run_params:
            _var_name = f"${k.name.upper().strip()}"
            # Handle string values, don't call isnan/isinf on strings
            if isinstance(k.value, str):
                value_flag = k.value is None or not k.value.strip()
            else:
                value_flag = k.value is None or isnan(k.value) or isinf(k.value)
            if value_flag:
                continue
            # Replace variables in each element of the command (including variables in others fields)
            # Use while loop to ensure all occurrences are replaced (a variable may appear multiple times in one element)
            pattern = re.compile(rf"(?<![A-Z0-9_]){re.escape(_var_name)}(?![A-Z0-9_])")
            for i, cmd_element in enumerate(self.command):
                if isinstance(cmd_element, str):
                    self.command[i] = pattern.sub(str(k.value), cmd_element)

        # Fix: split merged args into independent parts
        # For example: '--compilation-config \'{"cudagraph_mode": "FULL_DECODE_ONLY"}\''
        # Splits into: '--compilation-config' and '{"cudagraph_mode": "FULL_DECODE_ONLY"}'
        self._split_merged_args()

        if CUSTOM_OUTPUT not in self.env:
            # Set output directory
            self.env[CUSTOM_OUTPUT] = str(get_settings().output)
        # Set the json file to read
        if MODEL_EVAL_STATE_CONFIG_PATH not in self.env:
            self.env[MODEL_EVAL_STATE_CONFIG_PATH] = str(ms_serviceparam_optimizer_config_path)

        if self.command:
            self.command = materialize_command(
                self.command,
                self.env,
                self._runtime_ctx,
                cwd=getattr(self, "work_path", None),
            )

    def _flush_run_log(self) -> None:
        if self.run_log_fp is None:
            return
        try:
            os.fsync(self.run_log_fp)
        except OSError:
            pass

    def _read_log_tail_from_fd(self, number: int) -> str | None:
        if self.run_log_fp is None:
            return None
        try:
            with os.fdopen(os.dup(self.run_log_fp), "rb") as handle:
                handle.seek(0)
                raw_lines = deque(handle, maxlen=number)
        except OSError:
            return None
        if not raw_lines:
            return None
        text = b"".join(raw_lines).decode("utf-8", errors="replace").rstrip("\n")
        return text or None

    def run(self, run_params: Optional[tuple[OptimizerConfigField, ...]] = None, **kwargs):
        # Start the test
        if self.process_name:
            try:
                self.kill_residual_process(self.process_name)
            except Exception as e:
                logger.error(f"Failed to kill residual process. {e}")
        self.before_run(run_params)

        for i, v in enumerate(self.command):
            if not v.strip():
                continue
            if "-" not in v and "--" not in v:
                continue
            if v in self.command[:i]:
                logger.warning("{} field appears multiple times in the command. please confirm.", v)
        for k, v in self.env.items():
            if isinstance(k, str) and isinstance(v, str):
                continue
            else:
                logger.error(
                    f"Possible Problem with Environment Variable Type. "
                    f"env: {k}={v}, k type: {type(k)}, v type: {type(v)}"
                )
        from ...config.constant import ProcessState, Stage

        logger.debug("subprocess Popen cwd={} env_keys={}", self.work_path, len(self.env))
        self.env.setdefault("PYTHONUNBUFFERED", "1")
        try:
            phase_launch = getattr(self, "_optix_phase_launch", None)
            command = phase_launch.prepare(self.command) if phase_launch else self.command
            self.process = subprocess.Popen(
                command,
                env=self.env,
                stdout=self.run_log_fp,
                stderr=subprocess.STDOUT,
                cwd=self.work_path,
                **({"start_new_session": True} if phase_launch else {}),
            )
            if phase_launch:
                phase_launch.started(self.process)
            self.process_stage = ProcessState(stage=Stage.start)
        except OSError as e:
            close_file_fp(self.run_log_fp)
            self.run_log_fp = None
            logger.debug("subprocess Popen failed command={} error={}", self.command, e)
            raise e
        role = self.subprocess_role
        # Full command only at DEBUG. Service INFO ready is emitted after health
        # check (scheduler.wait_simulate); benchmark is ready once Popen succeeds.
        logger.debug(
            "{}",
            format_subprocess_start(
                self.command,
                self.run_log,
                pid=self.process.pid,
                role=role,
            ),
        )
        if role == SubprocessRole.BENCHMARK:
            logger.info("{}", format_subprocess_ready(role=role, pid=self.process.pid))

        try:
            if self.bak_path:
                save_dir = os.path.join(self.bak_path, "Reproduce")
                os.makedirs(save_dir, exist_ok=True, mode=0o750)
                script_name = f"{self._get_caller_type()}.py"
                self.save_as_python_reproducer(os.path.join(save_dir, script_name))
        except Exception as e:
            logger.error(f"Failed to save reproducer. error {e}")

    def get_log(self):
        output = None
        if not self.run_log:
            return output
        run_log_path = Path(self.run_log)
        logger.debug("reading subprocess log path={} offset={}", run_log_path, self.run_log_offset)
        if run_log_path.exists():
            try:
                with open_file(run_log_path, "r", encoding="utf-8", errors="ignore") as f:
                    f.seek(self.run_log_offset)
                    output = f.read()
                    self.run_log_offset = f.tell()
                logger.debug("read subprocess log bytes={} new_offset={}", len(output or ""), self.run_log_offset)
            except (UnicodeError, OSError) as e:
                logger.debug("failed reading subprocess log path={} error={}", run_log_path, e)
        return output

    def _get_caller_type(self) -> str:
        for cls in type(self).__mro__:
            if cls.__name__ == "SimulatorInterface":
                return "simulator"
            if cls.__name__ == "BenchmarkInterface":
                return "benchmark"
        return "custom_process"

    def save_as_python_reproducer(self, script_path):
        """Save command and environment as a reproducible Python script, with pretty-printed env and pre-execution logging."""

        # Format env as a multi-line dict literal
        def format_env(env_dict):
            if not env_dict:
                return "{}"
            lines = ["{"]
            for k, v in sorted(env_dict.items()):
                if any(p in k.upper() for p in SENSITIVE_ENV_PATTERNS):
                    lines.append(f"    {repr(k)}: '***REDACTED***',")
                else:
                    lines.append(f"    {repr(k)}: {repr(v)},")
            lines.append("}")
            return "\n".join(lines)

        with open(script_path, 'w', encoding='utf-8') as f:
            f.write('#!/usr/bin/env python3\n')
            f.write('# ---------------------------------------------------------------------------\n')
            f.write('# DISCLAIMER: This script is auto-generated to help reproduce a subprocess\n')
            f.write('# call for debugging purposes. It is provided "as is", without warranty of\n')
            f.write('# any kind. The captured command, environment, and working directory may no\n')
            f.write('# longer be valid, and the script may not run in your current environment.\n')
            f.write('# Review it before running, and run it at your own risk.\n')
            f.write('# ---------------------------------------------------------------------------\n')
            f.write('import subprocess\n')
            f.write('import sys\n')
            f.write('import pprint\n\n')

            f.write('# Original command\n')
            f.write(f'command = {repr(self.command)}\n\n')

            f.write('# Environment variables (pretty printed)\n')
            f.write(f'env = {format_env(self.env)}\n\n')

            f.write('# Working directory\n')
            work_path_literal = repr(os.fspath(self.work_path) if self.work_path is not None else None)
            f.write(f'work_path = {work_path_literal}\n\n')

            f.write('if __name__ == "__main__":\n')
            f.write('    print("=" * 60)\n')
            f.write('    print("Reproducing subprocess.Popen call")\n')
            f.write('    print("=" * 60)\n\n')

            f.write('    print(f"Working directory: {work_path}")\n')
            f.write('    print(f"Command: {command}")\n\n')

            f.write('    print("Environment variables:")\n')
            f.write('    pprint.pprint(env, indent=2, width=100)\n')
            f.write('    print("=" * 60)\n\n')

            f.write('    # Optional: ask for confirmation before running\n')
            f.write('    # reply = input("Proceed? (y/n): ").strip().lower()\n')
            f.write('    # if reply != "y":\n')
            f.write('    #     sys.exit(0)\n\n')

            f.write('    process = subprocess.Popen(\n')
            f.write('        command,\n')
            f.write('        env=env,\n')
            f.write('        cwd=work_path\n')
            f.write('    )\n')
            f.write('    print(f"Process started, PID: {process.pid}")\n')
            f.write('    return_code = process.wait()\n')
            f.write('    print(f"Process exited with return code: {return_code}")\n')

        os.chmod(script_path, 0o755)

    def health(self):
        from ...config.constant import ProcessState, Stage

        """
        Check if the task ran successfully
        Returns: returns bool value, check if the program started successfully
        """
        if self.print_log:
            self.get_log()
        if self.process.poll() is None:
            return ProcessState(stage=Stage.running)
        elif self.process.poll() == 0:
            return ProcessState(stage=Stage.stop)
        else:
            return ProcessState(
                stage=Stage.error,
                info=f"exit_code={self.process.returncode} log={self.run_log}",
            )

    def stop(self, del_log: bool = True):
        from ...config.constant import ProcessState, Stage

        logger.debug("stopping subprocess pid={} del_log={}", getattr(self.process, "pid", None), del_log)
        self.run_log_offset = 0
        if self.process and self.process.poll() is None:
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        self._flush_run_log()
        close_file_fp(self.run_log_fp)
        if del_log and self.run_log:
            remove_file(Path(self.run_log))
        if not self.process:
            return
        _process_state = self.process.poll()
        if _process_state is not None:
            self.process_stage = ProcessState(stage=Stage.stop)
            # Normal exit is noisy at INFO; keep for DEBUG only.
            logger.debug("The program has exited. exit_code: {}", _process_state)
            return
        try:
            children = psutil.Process(self.process.pid).children(recursive=True)
            self.process.kill()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.send_signal(9)
            if self.process.poll() is not None:
                logger.debug(f"The {self.process.pid} process has been shut down.")
            else:
                logger.error(f"The {self.process.pid} process shutdown failed.")
            kill_children(children)
            self.process_stage = ProcessState(stage=Stage.stop)
        except Exception as e:
            logger.error(f"Failed to stop simulator process. {e}")
            self.process_stage = ProcessState(stage=Stage.error, info=f"Failed to stop simulator process. {e}")

    def get_last_log(self, number: int = 5, *, retry: bool = True):
        if not self.run_log:
            return None
        from ...logging import read_log_tail

        run_log_path = Path(self.run_log)
        max_attempts = 5 if retry else 1
        for attempt in range(max_attempts):
            self._flush_run_log()
            logger.debug("reading subprocess tail log path={} lines={}", run_log_path, number)
            tail = self._read_log_tail_from_fd(number)
            if not tail:
                tail = read_log_tail(run_log_path, lines=number)
            if tail:
                return tail
            if not retry:
                return None
            process = self.process
            if process is None:
                break
            if process.poll() is not None:
                if attempt + 1 < max_attempts:
                    time.sleep(0.5)
                continue
            if attempt + 1 < max_attempts:
                time.sleep(0.25)
        return None


class BaseDataField:
    from ...config.config import OptimizerConfigField

    def __init__(self, config: Optional[Any] = None):
        from ...config.config import get_settings

        if config:
            self.config = config
        else:
            settings = get_settings()
            self.config = settings.ais_bench

    @property
    def data_field(self) -> tuple[OptimizerConfigField, ...]:
        """
        Get data field property
        """
        if hasattr(self.config, "target_field") and self.config.target_field:
            return tuple(self.config.target_field)
        return ()

    @data_field.setter
    def data_field(self, value: tuple[OptimizerConfigField] = ()) -> None:
        """
        Provide new data, update and replace data field properties.
        """
        _default_name = []
        if hasattr(self.config, "target_field") and self.config.target_field:
            _default_name = [_f.name for _f in self.config.target_field]
        for _field in value:
            if _field.name not in _default_name:
                continue
            _index = _default_name.index(_field.name)
            self.config.target_field[_index] = _field
