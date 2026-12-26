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
import glob
import json
import re
import subprocess
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger

from ...config.base_config import MINDIE_BENCHMARK_PERF_COLUMNS
from ...config.config import (
    AisBenchConfig,
    OptimizerConfigField,
    PerformanceIndex,
    VllmBenchmarkConfig,
    get_settings,
)
from ...config.custom_command import AisBenchCommand, VllmBenchmarkCommand
from ...deploy_env import materialize_command
from ...io_utils import open_file, walk_files
from ...logging import SubprocessRole
from ...optimizer.errors import BenchmarkResultError
from ...optimizer.interfaces.benchmark import BenchmarkInterface
from ...optimizer.utils import backup, remove_file


def _require_unique_csv(output_path: Path) -> list[str]:
    """Return the single AISBench performance CSV path or raise BenchmarkResultError.

    Fails fast when zero or multiple ``*/performances/*/*.csv`` files exist so callers
    never fall through to ambiguous metric lookups.
    """
    csv_files = glob.glob(f"{output_path}/*/performances/*/*.csv")
    logger.debug("benchmark csv glob output_path={} matches={}", output_path, len(csv_files))
    if len(csv_files) != 1:
        raise BenchmarkResultError(
            f"AISBench performance CSV files are not unique: expected exactly 1, found {len(csv_files)} under "
            f"'{output_path}/*/performances/*/*.csv'. files={csv_files}. "
            f"Clean the output directory so each evaluation leaves a single CSV."
        )
    return csv_files


MS_TO_S = 10**3
US_TO_S = 10**6


def _get_aisbench_summary_value(data, metric):
    """Read total results, falling back to stable results for steady-state runs."""
    try:
        values = data[metric]
    except KeyError as exc:
        raise ValueError(f"AISBench result is missing metric {metric!r}") from exc

    if "total" in values:
        return values["total"]
    if "stable" in values:
        return values["stable"]
    raise ValueError(f"AISBench metric {metric!r} has neither 'total' nor 'stable' result")


def parse_result(res):
    if isinstance(res, str):
        _res = res.strip().split()
        if len(_res) > 1:
            if _res[1].strip().lower() == "ms":
                return float(_res[0]) / MS_TO_S
            elif _res[1].strip().lower() == "us":
                return float(_res[0]) / US_TO_S
            else:
                return float(_res[0])
        return float(res)
    return res


class AisBench(BenchmarkInterface):
    required_executable = "ais_bench"

    # Matches a literal ``ignore_eos`` assignment (``=`` or ``:`` separator, optionally
    # quoted keys) with a True/False/None value, word-bounded so ``my_ignore_eos`` and
    # ``ignore_eos_field`` are excluded.
    _IGNORE_EOS_ASSIGN_RE = re.compile(
        r"(?P<prefix>(?<![\w'\"])(?:['\"]ignore_eos['\"]|ignore_eos)(?![\w])\s*[:=]\s*)(?:True|False|None)"
    )

    def __init__(self, *args, config: Optional[AisBenchConfig] = None, **kwargs):
        if config:
            self.config = config
        else:
            settings = get_settings()
            self.config = settings.ais_bench
        super().__init__(*args, subprocess_role=SubprocessRole.BENCHMARK, **kwargs)
        self.work_path = self.config.work_path
        self.update_command()
        self._load_model_config()
        self.mindie_benchmark_perf_columns = [k.lower().strip() for k in MINDIE_BENCHMARK_PERF_COLUMNS]

    def _load_model_config(self):
        self.model_config_path = self.get_models_config_path()
        with open_file(self.model_config_path, "r", encoding="utf-8") as f:
            self.default_data = f.read()

    def bind_service_endpoint(self, *, host, port, model):
        """Bind this benchmark to an automatically deployed PD Proxy."""
        from ..aisbench_endpoint import bind_endpoint

        endpoint = {"host": host, "port": port, "model": model}
        self._endpoint_original = self.model_config_path.read_bytes()
        bind_endpoint(self._endpoint_original.decode("utf-8"), **endpoint)
        self._service_endpoint = endpoint

    def restore_service_endpoint(self):
        """Restore the shared AISBench model config after full-service refinement."""
        original = getattr(self, "_endpoint_original", None)
        if original is not None:
            self.model_config_path.write_bytes(original)
            self._endpoint_original = None
        self._service_endpoint = None

    def configure_pd_phase(self, *, phase_name, phase_config):
        """Refresh AISBench's derived model path after a phase-local command override."""

        del phase_name
        if phase_config.benchmark_command_overrides:
            self._load_model_config()

    def update_command(self):
        self.command = AisBenchCommand(self.config.command).command
        self.command = materialize_command(self.command, self.env, self._runtime_ctx, cwd=self.work_path)

    def get_models_config_path(self):
        cmd = [self.command[0], "--models", self.config.command.models, "--search"]
        res = subprocess.run(cmd, text=True, capture_output=True, env=self.env)
        if res.returncode != 0:
            raise ValueError(f"The command {cmd} execution failed, with an exit code of {res.returncode}")
        _output = res.stdout
        if not _output:
            _output = res.stderr
        for _line in _output.split("\n"):
            if "--models" not in _line:
                continue
            _lines = _line.strip().split()
            if len(_lines) != 7:
                raise ValueError(
                    f"The expected data format is Task Type │ Task Name │ Config File Path. But get data is {_lines}"
                )
            config_path = Path(_lines[-2].strip())
            return config_path
        raise ValueError(
            f"The expected data format is Task Type │ Task Name │ Config File Path. But get data is {_output}"
        )

    def backup(self):
        """Back up the run log and the metric result files.

        The whole ``output_path`` is intentionally not copied: AISBench keeps per-request
        results and logs there, whose size scales with request count and output length.
        Copying it per trial would quickly exceed the backup size limit and disable
        backups for the rest of the run.
        """
        super().backup()
        self._backup_result_files()

    def _backup_result_files(self):
        """Copy the unique ``performances`` CSV and its sibling JSON consumed by the metrics reader."""
        if not self.bak_path:
            return
        output_path = Path(self.config.output_path)
        try:
            csv_files = _require_unique_csv(output_path)
        except BenchmarkResultError as exc:
            logger.warning("ais_bench result backup skipped: {}", exc)
            return
        Path(self.bak_path).mkdir(parents=True, exist_ok=True, mode=0o750)
        for csv_file in csv_files:
            csv_path = Path(csv_file)
            backup(csv_path, self.bak_path, self.__class__.__name__)
            json_path = csv_path.with_suffix(".json")
            if json_path.exists():
                backup(json_path, self.bak_path, self.__class__.__name__)
            else:
                logger.debug("ais_bench result json missing, skip: {}", json_path)

    def get_performance_metric(self, metric_name: str, algorithm: str = "average", *, required: bool = True):
        output_path = Path(self.config.output_path)
        result_files = _require_unique_csv(output_path)
        metric_name = metric_name.lower().strip()
        algorithm = algorithm.strip().lower()
        if algorithm not in self.mindie_benchmark_perf_columns:
            raise ValueError(
                f"The {algorithm} does not support it; only {self.mindie_benchmark_perf_columns} are supported."
            )
        for file in result_files:
            df = pd.read_csv(file)
            _all_metrics = [k.strip().lower() for k in df["Performance Parameters"].tolist()]
            if metric_name not in _all_metrics:
                continue
            _i = _all_metrics.index(metric_name)
            _columns = [k.lower().strip() for k in df.columns]
            _col_index = _columns.index(algorithm)
            _res = df.iloc[_i, _col_index]
            if not _res:
                continue
            return parse_result(_res)
        if required:
            raise ValueError(
                f"Metric not found in AISBench CSV. metric_name {metric_name}, algorithm={algorithm!r}, "
                f"csv_files={result_files}"
            )
        return None

    def get_best_concurrency(self):
        output_path = Path(self.config.output_path)
        csv_files = _require_unique_csv(output_path)
        csv_path = Path(csv_files[0])
        json_file = csv_path.with_suffix(".json")

        with open_file(json_file, "r") as f:
            try:
                data = json.load(f)
            except json.decoder.JSONDecodeError as e:
                raise ValueError(
                    f"JSON file format error, cannot find concurrency value. File path: {json_file}"
                ) from e
        _concurrency = float(_get_aisbench_summary_value(data, "Concurrency"))
        _concurrency *= self.config.best_concurrency_coefficient
        _max_concurrency = float(_get_aisbench_summary_value(data, "Max Concurrency"))
        if _concurrency < self.config.best_concurrency_threshold:
            best_concurrency = self.config.best_concurrency_threshold
        else:
            best_concurrency = int(min(_concurrency, _max_concurrency))
        return best_concurrency

    def get_performance_index(self):
        output_path = Path(self.config.output_path)
        performance_index = PerformanceIndex()
        if not output_path.exists():
            raise BenchmarkResultError(
                f"AISBench output directory not found: {output_path}. "
                f"Check that the benchmark ran successfully and wrote results under this path."
            )
        performance_index.time_to_first_token = self.get_performance_metric(
            self.config.performance_config.time_to_first_token.metric,
            self.config.performance_config.time_to_first_token.algorithm,
        )
        performance_index.time_per_output_token = self.get_performance_metric(
            self.config.performance_config.time_per_output_token.metric,
            self.config.performance_config.time_per_output_token.algorithm,
            # Single-token Prefill results omit TPOT when it cannot be measured.
            required=get_settings().tpot_penalty != 0,
        )
        if performance_index.time_per_output_token is None:
            logger.debug("TPOT missing but tpot_penalty=0; accepting AISBench result without TPOT.")
        csv_files = _require_unique_csv(output_path)
        csv_path = Path(csv_files[0])
        json_file = csv_path.with_suffix(".json")

        with open_file(json_file, "r") as f:
            try:
                data = json.load(f)
            except json.decoder.JSONDecodeError as e:
                raise ValueError(
                    f"JSON file format error, cannot find total number of requests. File path: {json_file}"
                ) from e
        total_requests = _get_aisbench_summary_value(data, "Total Requests")
        success_req = _get_aisbench_summary_value(data, "Success Requests")
        performance_index.throughput = float(_get_aisbench_summary_value(data, "Request Throughput").split()[0])
        if total_requests != 0:
            performance_index.success_rate = success_req / total_requests
            output_average = _get_aisbench_summary_value(data, "Output Token Throughput")
            performance_index.generate_speed = float(output_average.split()[0])
            try:
                input_average = _get_aisbench_summary_value(data, "Input Token Throughput")
            except ValueError as exc:
                logger.debug(
                    "AISBench Input Token Throughput is unavailable; leaving input_token_throughput unset: {}", exc
                )
            else:
                performance_index.input_token_throughput = float(input_average.split()[0])
        return performance_index

    def get_measured_concurrency(self):
        csv_files = _require_unique_csv(Path(self.config.output_path))
        json_file = Path(csv_files[0]).with_suffix(".json")
        with open_file(json_file, "r") as f:
            return float(_get_aisbench_summary_value(json.load(f), "Concurrency"))

    def before_run(self, run_params: Optional[tuple[OptimizerConfigField]] = None):
        remove_file(Path(self.config.output_path))
        super().before_run(run_params)
        # Start the test
        concurrency = rate = None
        for k in run_params:
            try:
                if k.name == "CONCURRENCY" and k.value:
                    concurrency = int(k.value)
                if k.name == "REQUESTRATE" and k.value:
                    rate = k.value
            except ValueError:
                logger.warning(f"the {k.name} is not number; please check: {k.value}")
                concurrency = rate = None
        with open_file(self.model_config_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        if getattr(self, "_service_endpoint", None):
            from ..aisbench_endpoint import bind_endpoint

            lines = bind_endpoint("".join(lines), **self._service_endpoint).splitlines(keepends=True)
        _request_rate_pattern = re.compile(r"(request_rate\s*=\s*)\d{1,10}(?:\.\d{1,30})?\s*,")
        _batch_size_pattern = re.compile(r"(batch_size\s*=\s*)\d{1,10}(?:\.\d{1,30})?\s*,")
        # Modify request_rate and batch_size
        for i, line in enumerate(lines):
            if "request_rate" in line:
                _res = _request_rate_pattern.search(lines[i])
                if _res:
                    if rate is None:
                        rate = 0
                    lines[i] = lines[i].replace(_res.group(), f"request_rate = {rate},")
            if "batch_size" in line:
                _res = _batch_size_pattern.search(lines[i])
                if _res:
                    if concurrency is None:
                        concurrency = 1000
                    lines[i] = lines[i].replace(_res.group(), f"batch_size = {concurrency},")

        # Force ignore_eos=True: otherwise generation stops at EOS early, making the actual
        # output length shorter than max_out_len and TPOT/throughput incomparable across candidates
        text = "".join(lines)
        text, flipped = self._IGNORE_EOS_ASSIGN_RE.subn(r"\g<prefix>True", text)
        if flipped == 0:
            # No assignment yet: insert into every generation_kwargs literal
            # (dict(...) takes a keyword, a {} literal takes a string key).
            before = text
            text = re.sub(r"(generation_kwargs\s*=\s*dict\()", r"\g<1>ignore_eos=True, ", text)
            text = re.sub(r"(generation_kwargs\s*=\s*\{)", r'\g<1>"ignore_eos": True, ', text)
            if text == before:
                raise ValueError(
                    f"{self.model_config_path}: cannot force ignore_eos=True; "
                    "no rewritable generation_kwargs literal or ignore_eos assignment found"
                )
        lines = text.splitlines(keepends=True)

        # Write the modified content back to the file
        with open_file(self.model_config_path, "w", encoding="utf-8") as f:
            f.writelines(lines)


class VllmBenchMark(BenchmarkInterface):
    required_executable = "vllm"

    def __init__(self, config: Optional[VllmBenchmarkConfig] = None, *args, **kwargs):
        if config:
            self.config = config
        else:
            settings = get_settings()
            self.config = settings.vllm_benchmark
        super().__init__(*args, subprocess_role=SubprocessRole.BENCHMARK, **kwargs)
        self.update_command()

    @property
    def metrics_url(self) -> str | None:
        host = (self.config.command.host or "127.0.0.1").strip()
        if host in {"0.0.0.0", "::"}:
            host = "127.0.0.1"
        port = (self.config.command.port or "").strip()
        if not port.isdigit():
            return None
        return f"http://{host}:{port}/metrics"

    def update_command(self):
        self.command = VllmBenchmarkCommand(self.config.command).command
        self.command = materialize_command(self.command, self.env, self._runtime_ctx, cwd=self.work_path)

    def stop(self, del_log: bool = True):
        # Delete output files
        output_path = Path(self.config.command.result_dir)
        remove_file(output_path)
        super().stop(del_log)

    def before_run(self, run_params: Optional[tuple[OptimizerConfigField, ...]] = None):  # Delete output files
        # Clean output directory before start because get_performance_index only retrieves one record,
        # to avoid getting wrong data
        output_path = Path(self.config.command.result_dir)
        remove_file(output_path)
        super().before_run(run_params)

    def get_performance_index(self):
        output_path = Path(self.config.command.result_dir)
        performance_index = PerformanceIndex()
        for file in walk_files(output_path):
            file = Path(file)
            if not file.name.endswith(".json"):
                continue
            with open_file(file, mode="r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    logger.error(f"Failed in parse vllm benchmark result. file: {file}")
                    continue

            performance_index = PerformanceIndex()
            performance_index.generate_speed = data.get("output_throughput", 0)
            if "total_token_throughput" in data:
                performance_index.input_token_throughput = (
                    data["total_token_throughput"] - performance_index.generate_speed
                )
            performance_index.time_to_first_token = data.get("mean_ttft_ms", 0) / MS_TO_S
            performance_index.time_per_output_token = data.get("mean_tpot_ms", 0) / MS_TO_S
            num_prompts = data.get("num_prompts", 1)
            completed = data.get("completed", 0)
            performance_index.success_rate = 0
            if num_prompts > 0:
                performance_index.success_rate = completed / num_prompts
            performance_index.throughput = float(data.get("request_throughput", 3.0))
        return performance_index
