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
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, mock_open, patch

import pytest

from optix.config.config import PerformanceIndex, get_settings
from optix.deploy_env import RuntimeContext
from optix.io_utils import open_file as _patch_open_file
from optix.optimizer.plugins.benchmark import (
    AisBench,
    VllmBenchMark,
    parse_result,
)

settings = get_settings()


class TestParseResult(unittest.TestCase):
    def test_string_with_ms(self):
        # Test input is a string with unit 'ms'
        self.assertAlmostEqual(parse_result("123 ms"), 0.123)

    def test_string_with_us(self):
        # Test input is a string with unit 'us'
        self.assertAlmostEqual(parse_result("456 us"), 0.000456)

    def test_string_with_other_unit(self):
        # Test input is a string with unit other than ms or us
        self.assertAlmostEqual(parse_result("789 s"), 789.0)

    def test_string_without_unit(self):
        # Test input is a string without unit
        self.assertAlmostEqual(parse_result("1010"), 1010.0)


@pytest.fixture
def results_per_request_file(tmpdir):
    file_path = Path(tmpdir).joinpath("results_per_request_202507181613.json")
    data = {
        "1": {
            "input_len": 1735,
            "output_len": 1,
            "prefill_bsz": 4,
            "decode_bsz": [],
            "req_latency": 13058.372889645398,
            "latency": [13058.23168065399],
            "queue_latency": [12598012],
            "input_data": "",
            "output": "",
        },
        "2": {
            "prefill_bsz": 4,
            "decode_bsz": [],
            "req_latency": 15173.639830201864,
            "latency": [15173.517209477723],
            "queue_latency": [14708480],
            "input_data": "",
            "output": "",
        },
        "3": {
            "input_len": 1777,
            "output_len": 3,
            "prefill_bsz": 4,
            "decode_bsz": [157, 157],
            "req_latency": 15456.984990276396,
            "latency": [15178.787489421666, 208.4683496505022, 69.54238004982471],
            "queue_latency": [14711475, 127888, 3709],
            "input_data": "",
            "output": "\t\tif (",
        },
        "4": {
            "input_len": 1770,
            "output_len": 3,
            "prefill_bsz": 4,
            "decode_bsz": [157, 157],
            "req_latency": 15481.421849690378,
            "latency": [14745.695400051773, 670.0493693351746, 64.66158013790846],
            "queue_latency": [14280800, 584221, 3686],
            "input_data": "",
            "output": "Passage ",
        },
    }
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return file_path


class TestBenchMarkGetPerformanceIndex(unittest.TestCase):
    @patch("optix.deploy_env.shutil.which")
    def setUp(self, mock_which):
        # Create a mock benchmark_config object with proper command attributes
        self.mock_benchmark_config = MagicMock()
        self.mock_benchmark_config.command.host = "127.0.0.1"
        self.mock_benchmark_config.command.port = "8000"
        self.mock_benchmark_config.command.model = "test-model"
        self.mock_benchmark_config.command.served_model_name = "test-model"
        self.mock_benchmark_config.command.dataset_name = "test-dataset"
        self.mock_benchmark_config.command.result_dir = "test_dir"
        self.mock_benchmark_config.command.others = ""
        mock_which.return_value = "/usr/local/bin/vllm"
        # Create test object and pass benchmark_config
        self.benchmark = VllmBenchMark(self.mock_benchmark_config)

        self.test_dir = Path(tempfile.mkdtemp(prefix="test_dir_"))
        self.benchmark.config.command.result_dir = self.test_dir
        self.json_path = self.test_dir / "result.json"
        json_data = {
            "output_throughput": 2000.0,
            "total_token_throughput": 3000.0,
            "mean_ttft_ms": 600.0,
            "mean_tpot_ms": 140.0,
            "num_prompts": 10,
            "completed": 10,
            "request_throughput": 4.0,
        }
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f)

    def tearDown(self):
        # Clean up temporary directory
        shutil.rmtree(self.test_dir)

    def test_get_performance_index_normal(self):
        """Test the get_performance_index method in normal case"""
        # Call the method
        result = self.benchmark.get_performance_index()

        # Verify the result
        self.assertIsInstance(result, PerformanceIndex)
        self.assertEqual(result.generate_speed, 2000.0)
        self.assertEqual(result.input_token_throughput, 1000.0)
        self.assertEqual(result.time_to_first_token, 0.6)
        self.assertEqual(result.time_per_output_token, 0.14)
        self.assertEqual(result.success_rate, 1.0)
        self.assertEqual(result.throughput, 4.0)

    def test_missing_total_token_throughput_remains_none(self):
        data = json.loads(self.json_path.read_text(encoding="utf-8"))
        del data["total_token_throughput"]
        self.json_path.write_text(json.dumps(data), encoding="utf-8")

        result = self.benchmark.get_performance_index()
        self.assertIsNone(result.input_token_throughput)

    def test_missing_input_throughput_does_not_reuse_previous_result(self):
        data = json.loads(self.json_path.read_text(encoding="utf-8"))
        del data["total_token_throughput"]
        data["output_throughput"] = 1000.0
        missing_path = self.test_dir / "missing_total.json"
        missing_path.write_text(json.dumps(data), encoding="utf-8")

        with patch("optix.optimizer.plugins.benchmark.walk_files", return_value=[self.json_path, missing_path]):
            result = self.benchmark.get_performance_index()

        self.assertEqual(result.generate_speed, 1000.0)
        self.assertIsNone(result.input_token_throughput)


class TestVllmBenchMarkExtended(unittest.TestCase):
    @patch("optix.deploy_env.shutil.which")
    def setUp(self, mock_which):
        self.mock_benchmark_config = MagicMock()
        self.mock_benchmark_config.command.host = "127.0.0.1"
        self.mock_benchmark_config.command.port = "8000"
        self.mock_benchmark_config.command.model = "test-model"
        self.mock_benchmark_config.command.served_model_name = "test-model"
        self.mock_benchmark_config.command.dataset_name = "test-dataset"
        self.mock_benchmark_config.command.result_dir = "test_dir_ext"
        self.mock_benchmark_config.command.others = ""
        mock_which.return_value = "/usr/local/bin/vllm"
        self.benchmark = VllmBenchMark(self.mock_benchmark_config)

    @patch("optix.deploy_env.shutil.which")
    def test_update_command(self, mock_which):
        mock_which.return_value = "/usr/local/bin/vllm"
        self.benchmark.update_command()
        assert self.benchmark.command is not None

    def test_stop_removes_output(self):
        import tempfile

        tmp_dir = tempfile.mkdtemp()
        self.benchmark.config.command.result_dir = tmp_dir
        Path(tmp_dir).joinpath("test_file.json").write_text("{}", encoding="utf-8")
        self.benchmark.process = None
        self.benchmark.run_log_fp = None
        self.benchmark.run_log = None
        self.benchmark.stop(del_log=False)

    def test_before_run(self):
        import tempfile

        from optix.config.config import OptimizerConfigField

        tmp_dir = tempfile.mkdtemp()
        self.benchmark.config.command.result_dir = tmp_dir
        params = (
            OptimizerConfigField(
                name="CONCURRENCY",
                config_position="env",
                value=10,
                min=1,
                max=100,
                dtype="int",
            ),
        )
        self.benchmark.command = ["vllm", "bench", "$CONCURRENCY"]
        with patch("optix.deploy_env.shutil.which", return_value="/usr/local/bin/vllm"):
            self.benchmark.before_run(params)


class TestParseResultEdgeCases(unittest.TestCase):
    def test_numeric_input(self):
        assert parse_result(42.5) == 42.5

    def test_single_number_string(self):
        assert parse_result("100") == 100.0

    def test_none_input(self):
        assert parse_result(None) is None

    def test_integer_input(self):
        assert parse_result(100) == 100


class TestAisBenchInit(unittest.TestCase):
    """Test AisBench initialization and methods"""

    @patch("optix.optimizer.plugins.benchmark.subprocess.run")
    @patch("optix.optimizer.plugins.benchmark.open_file")
    @patch("optix.deploy_env.shutil.which")
    def test_init_with_config(self, mock_which, mock_open_file, mock_run):
        from optix.optimizer.plugins.benchmark import AisBench

        mock_which.return_value = "/usr/bin/ais_bench"
        mock_config = MagicMock()
        mock_config.work_path = "/work"
        mock_config.command.models = "model1"
        mock_config.command.mode = "perf"
        mock_config.command.work_dir = "/work"
        mock_config.command.others = ""
        mock_config.output_path = "/output"

        # Mock get_models_config_path subprocess.run
        # Format: 7 items after split(), containing "--models"
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="Type │ --models │ /path/config.py │ extra\n",
            stderr="",
        )
        # Mock open_file for reading the config
        mock_open_file.return_value.__enter__ = MagicMock(return_value=MagicMock(read=MagicMock(return_value="data")))
        mock_open_file.return_value.__exit__ = MagicMock(return_value=False)

        bench = AisBench(config=mock_config)
        assert bench.work_path == "/work"

    def test_pd_phase_command_override_refreshes_model_config(self):
        from optix.optimizer.plugins.benchmark import AisBench

        bench = AisBench.__new__(AisBench)
        bench._load_model_config = MagicMock()
        phase_config = MagicMock(benchmark_command_overrides={"models": "prefill_models"})

        bench.configure_pd_phase(phase_name="prefill", phase_config=phase_config)

        bench._load_model_config.assert_called_once_with()

    @patch("optix.optimizer.plugins.benchmark.subprocess.run")
    @patch("optix.deploy_env.shutil.which")
    def test_get_models_config_path_failure(self, mock_which, mock_run):
        from optix.optimizer.plugins.benchmark import AisBench

        mock_which.return_value = "/usr/bin/ais_bench"
        mock_config = MagicMock()
        mock_config.work_path = "/work"
        mock_config.command.models = "model1"
        mock_config.command.mode = "perf"
        mock_config.command.work_dir = "/work"
        mock_config.command.others = ""

        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="error")
        with pytest.raises(ValueError, match="execution failed"):
            AisBench(config=mock_config)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # Existing value is flipped to True
        ("generation_kwargs=dict(ignore_eos=False, temperature=0.5)", "ignore_eos=True"),
        # Missing key is inserted for dict(...), including multi-line form
        ("generation_kwargs=dict(\n    temperature=0.5,\n)", "ignore_eos=True"),
        # Empty dict
        ("generation_kwargs=dict()", "ignore_eos=True"),
        # Dict literal uses a string key
        ('generation_kwargs={"temperature": 0.5}', '"ignore_eos": True'),
        # Dict literal with existing False is flipped too (quoted key + colon separator)
        ('generation_kwargs={"ignore_eos": False, "temperature": 0.5}', '"ignore_eos": True'),
    ],
)
def test_ais_bench_before_run_forces_ignore_eos(tmp_path, source, expected):
    model_file = tmp_path / "model.py"
    model_file.write_text(f"models = [dict({source})]\n", encoding="utf-8")
    bench = object.__new__(AisBench)
    bench.config = SimpleNamespace(output_path=str(tmp_path / "out"))
    bench.model_config_path = model_file
    bench.env = {}
    bench.command = []
    bench.work_path = tmp_path
    bench._runtime_ctx = None
    bench.before_run(())
    text = model_file.read_text(encoding="utf-8")
    assert expected in text
    assert "ignore_eos=False" not in text
    assert '"ignore_eos": False' not in text
    compile(text, "<models>", "exec")


def _run_before_run(tmp_path, source):
    model_file = tmp_path / "model.py"
    model_file.write_text(source, encoding="utf-8")
    bench = object.__new__(AisBench)
    bench.config = SimpleNamespace(output_path=str(tmp_path / "out"))
    bench.model_config_path = model_file
    bench.env = {}
    bench.command = []
    bench.work_path = tmp_path
    bench._runtime_ctx = None
    bench.before_run(())
    return model_file.read_text(encoding="utf-8")


def test_ignore_eos_ignores_similar_names(tmp_path):
    # my_ignore_eos must not be treated as an ignore_eos assignment; the real
    # generation_kwargs still receives an inserted ignore_eos=True.
    text = _run_before_run(
        tmp_path,
        "my_ignore_eos = False\nmodels = [dict(generation_kwargs=dict(temperature=0.5))]\n",
    )
    assert "my_ignore_eos = False" in text  # untouched
    assert "ignore_eos=True" in text  # inserted into generation_kwargs
    compile(text, "<models>", "exec")


def test_ignore_eos_raises_when_not_rewritable(tmp_path):
    # No generation_kwargs and no ignore_eos assignment: cannot guarantee True,
    # so fail loudly instead of silently running with EOS truncation.
    with pytest.raises(ValueError):
        _run_before_run(tmp_path, "models = [dict(type=object)]\n")


class TestAisBenchGetPerformanceMetric(unittest.TestCase):
    """Test AisBench.get_performance_metric"""

    def setUp(self):
        self.bench = MagicMock()
        self.bench.mindie_benchmark_perf_columns = ["average", "max", "min", "p99"]

    @patch("optix.optimizer.plugins.benchmark.glob.glob")
    @patch("optix.optimizer.plugins.benchmark.pd.read_csv")
    def test_get_performance_metric_success(self, mock_read_csv, mock_glob):
        from optix.optimizer.plugins.benchmark import AisBench

        mock_glob.return_value = ["/output/run1/performances/task1/result.csv"]
        df = MagicMock()
        df.__getitem__ = MagicMock(return_value=MagicMock(tolist=MagicMock(return_value=["TTFT", "TPOT"])))
        df.columns = ["Performance Parameters", "Average", "Max"]
        df.iloc.__getitem__ = MagicMock(return_value="123 ms")
        mock_read_csv.return_value = df

        # Call via unbound method to test logic
        bench = MagicMock()
        bench.config.output_path = "/output"
        bench.mindie_benchmark_perf_columns = ["average", "max", "min"]
        result = AisBench.get_performance_metric(bench, "ttft", "average")
        assert result is not None

    @patch("optix.optimizer.plugins.benchmark.glob.glob")
    def test_get_performance_metric_no_csv(self, mock_glob):
        from optix.optimizer.errors import BenchmarkResultError
        from optix.optimizer.plugins.benchmark import AisBench

        mock_glob.return_value = []
        bench = MagicMock()
        bench.config.output_path = "/output"
        bench.mindie_benchmark_perf_columns = ["average"]
        with pytest.raises(BenchmarkResultError, match="not unique"):
            AisBench.get_performance_metric(bench, "ttft", "average")


class TestAisBenchGetBestConcurrency(unittest.TestCase):
    """Test AisBench.get_best_concurrency"""

    def test_get_best_concurrency_normal(self, tmp_path=None):
        import os
        import tempfile

        from optix.optimizer.plugins.benchmark import AisBench

        tmp_dir = tempfile.mkdtemp()
        perf_dir = os.path.join(tmp_dir, "run1", "performances", "task1")
        os.makedirs(perf_dir)

        # Create CSV file
        csv_path = os.path.join(perf_dir, "result.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("Performance Parameters,Average\nTTFT,100 ms\n")

        # Create JSON file
        json_path = os.path.join(perf_dir, "result.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "Concurrency": {"total": "20"},
                    "Max Concurrency": {"total": "100"},
                },
                f,
            )

        bench = MagicMock()
        bench.config.output_path = tmp_dir
        bench.config.best_concurrency_coefficient = 1.5
        bench.config.best_concurrency_threshold = 10

        with (
            patch(
                "optix.optimizer.plugins.benchmark.glob.glob",
                return_value=[csv_path],
            ),
            patch(
                "optix.optimizer.plugins.benchmark.open_file",
                side_effect=_patch_open_file,
            ),
        ):
            result = AisBench.get_best_concurrency(bench)
        assert result == 30  # 20 * 1.5 = 30

    def test_get_best_concurrency_below_threshold(self):
        import os
        import tempfile

        from optix.optimizer.plugins.benchmark import AisBench

        tmp_dir = tempfile.mkdtemp()
        perf_dir = os.path.join(tmp_dir, "run1", "performances", "task1")
        os.makedirs(perf_dir)
        csv_path = os.path.join(perf_dir, "result.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("Performance Parameters,Average\nTTFT,100 ms\n")
        json_path = os.path.join(perf_dir, "result.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "Concurrency": {"total": "2"},
                    "Max Concurrency": {"total": "100"},
                },
                f,
            )

        bench = MagicMock()
        bench.config.output_path = tmp_dir
        bench.config.best_concurrency_coefficient = 1.0
        bench.config.best_concurrency_threshold = 10

        with (
            patch(
                "optix.optimizer.plugins.benchmark.glob.glob",
                return_value=[csv_path],
            ),
            patch(
                "optix.optimizer.plugins.benchmark.open_file",
                side_effect=_patch_open_file,
            ),
        ):
            result = AisBench.get_best_concurrency(bench)
        assert result == 10  # Below threshold, use threshold

    def test_get_best_concurrency_non_unique_csv_raises(self):
        from optix.optimizer.errors import BenchmarkResultError, OptimizerError
        from optix.optimizer.plugins.benchmark import AisBench

        assert issubclass(BenchmarkResultError, OptimizerError)

        bench = MagicMock()
        bench.config.output_path = "/output"
        with patch("optix.optimizer.plugins.benchmark.glob.glob", return_value=["/a.csv", "/b.csv"]):
            with pytest.raises(BenchmarkResultError, match="not unique"):
                AisBench.get_best_concurrency(bench)


class TestAisBenchGetPerformanceIndex(unittest.TestCase):
    """Test AisBench.get_performance_index"""

    def test_get_performance_index_success(self):
        import os
        import tempfile

        from optix.optimizer.plugins.benchmark import AisBench

        tmp_dir = tempfile.mkdtemp()
        perf_dir = os.path.join(tmp_dir, "run1", "performances", "task1")
        os.makedirs(perf_dir)
        csv_path = os.path.join(perf_dir, "result.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("Performance Parameters,Average\nTTFT,100 ms\nTPOT,50 ms\n")
        json_path = os.path.join(perf_dir, "result.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "Total Requests": {"total": 100},
                    "Success Requests": {"total": 95},
                    "Request Throughput": {"total": "4.5 req/s"},
                    "Output Token Throughput": {"total": "2000 tokens/s"},
                    "Input Token Throughput": {"total": "4000 tokens/s"},
                },
                f,
            )

        bench = MagicMock()
        bench.config.output_path = tmp_dir
        bench.config.performance_config.time_to_first_token.metric = "ttft"
        bench.config.performance_config.time_to_first_token.algorithm = "average"
        bench.config.performance_config.time_per_output_token.metric = "tpot"
        bench.config.performance_config.time_per_output_token.algorithm = "average"
        bench.get_performance_metric = MagicMock(side_effect=[0.1, 0.05])

        with (
            patch(
                "optix.optimizer.plugins.benchmark.glob.glob",
                return_value=[csv_path],
            ),
            patch(
                "optix.optimizer.plugins.benchmark.open_file",
                side_effect=_patch_open_file,
            ),
        ):
            result = AisBench.get_performance_index(bench)
        assert result.throughput == 4.5
        assert result.success_rate == 0.95
        assert result.generate_speed == 2000.0
        assert result.input_token_throughput == 4000.0


@pytest.mark.parametrize("summary_keys", [("total",), ("stable",), ("total", "stable")])
@pytest.mark.parametrize("concurrency, expected", [(71.1558, 100), (20, 30), (0, 10)])
def test_aisbench_summary_concurrency(summary_keys, concurrency, expected):
    data = {
        "Concurrency": {key: concurrency if i == 0 else 99 for i, key in enumerate(summary_keys)},
        "Max Concurrency": {key: 100 if i == 0 else 200 for i, key in enumerate(summary_keys)},
    }
    bench = MagicMock()
    bench.config.output_path = "/output"
    bench.config.best_concurrency_coefficient = 1.5
    bench.config.best_concurrency_threshold = 10
    with (
        patch("optix.optimizer.plugins.benchmark.glob.glob", return_value=["/output/result.csv"]),
        patch("optix.optimizer.plugins.benchmark.open_file", mock_open(read_data=json.dumps(data))),
    ):
        assert AisBench.get_best_concurrency(bench) == expected


def test_aisbench_reports_missing_output_directory(tmp_path):
    from optix.optimizer.errors import BenchmarkResultError

    missing = tmp_path / "missing-results"
    bench = SimpleNamespace(config=SimpleNamespace(output_path=str(missing)))

    with pytest.raises(BenchmarkResultError, match="output directory not found") as exc:
        AisBench.get_performance_index(bench)

    assert str(missing) in str(exc.value)


@pytest.mark.parametrize("summary_keys", [("total",), ("stable",), ("total", "stable")])
@pytest.mark.parametrize("total_requests, success_requests", [(34, 34), (34, 30), (0, 0)])
@pytest.mark.parametrize("input_throughput", [0.0, 1024.5])
def test_aisbench_summary_performance(tmp_path, summary_keys, total_requests, success_requests, input_throughput):
    values = {
        "Total Requests": (total_requests, 100),
        "Success Requests": (success_requests, 50),
        "Request Throughput": ("3.357 req/s", "10 req/s"),
        "Output Token Throughput": ("1570.7643 token/s", "2000 token/s"),
        "Input Token Throughput": (f"{input_throughput} token/s", "4096 token/s"),
    }
    data = {metric: dict(zip(summary_keys, results)) for metric, results in values.items()}
    bench = MagicMock()
    bench.config.output_path = str(tmp_path)
    bench.get_performance_metric.side_effect = [0.1, 0.05]
    with (
        patch("optix.optimizer.plugins.benchmark.glob.glob", return_value=["/output/result.csv"]),
        patch("optix.optimizer.plugins.benchmark.open_file", mock_open(read_data=json.dumps(data))),
    ):
        result = AisBench.get_performance_index(bench)
    assert result.throughput == 3.357
    assert result.time_to_first_token == 0.1
    assert result.time_per_output_token == 0.05
    if total_requests:
        assert result.success_rate == pytest.approx(success_requests / total_requests)
        assert result.generate_speed == 1570.7643
        assert result.input_token_throughput == input_throughput
    else:
        assert result.success_rate is None
        assert result.generate_speed is None
        assert result.input_token_throughput is None


@pytest.mark.parametrize("summary_keys", [("total",), ("stable",), ("total", "stable")])
@pytest.mark.parametrize("input_summary", [None, {}], ids=["missing_metric", "missing_summary"])
def test_aisbench_allows_missing_input_throughput(tmp_path, summary_keys, input_summary):
    values = {
        "Total Requests": 10,
        "Success Requests": 9,
        "Request Throughput": "3.0 req/s",
        "Output Token Throughput": "1500.0 token/s",
    }
    data = {metric: dict.fromkeys(summary_keys, value) for metric, value in values.items()}
    if input_summary is not None:
        data["Input Token Throughput"] = input_summary
    bench = MagicMock()
    bench.config.output_path = str(tmp_path)
    bench.get_performance_metric.side_effect = [0.1, 0.05]
    with (
        patch("optix.optimizer.plugins.benchmark.glob.glob", return_value=["/output/result.csv"]),
        patch("optix.optimizer.plugins.benchmark.open_file", mock_open(read_data=json.dumps(data))),
        patch("optix.optimizer.plugins.benchmark.logger.debug") as debug,
    ):
        result = AisBench.get_performance_index(bench)

    assert result.input_token_throughput is None
    assert result.generate_speed == 1500.0
    assert result.throughput == 3.0
    assert result.success_rate == 0.9
    assert result.time_to_first_token == 0.1
    assert result.time_per_output_token == 0.05
    assert any("Input Token Throughput" in call.args[0] for call in debug.call_args_list)


@pytest.mark.parametrize(
    ("data", "metric", "message"),
    [
        ({}, "Concurrency", "missing metric 'Concurrency'"),
        ({"Concurrency": {}}, "Concurrency", "metric 'Concurrency' has neither 'total' nor 'stable'"),
    ],
)
def test_aisbench_summary_value_reports_invalid_structure(data, metric, message):
    from optix.optimizer.plugins.benchmark import _get_aisbench_summary_value

    with pytest.raises(ValueError, match=message):
        _get_aisbench_summary_value(data, metric)


class TestAisBenchBeforeRun(unittest.TestCase):
    """Test AisBench.before_run"""

    def test_before_run_modifies_config(self):
        import os
        import tempfile

        from optix.config.config import OptimizerConfigField
        from optix.optimizer.plugins.benchmark import AisBench

        tmp_dir = tempfile.mkdtemp()
        config_file = os.path.join(tmp_dir, "config.py")
        with open(config_file, "w", encoding="utf-8") as f:
            # generation_kwargs is required by before_run's forced ignore_eos logic
            f.write("request_rate = 10,\nbatch_size = 100,\nmodels = [dict(generation_kwargs=dict(temperature=0.5))]\n")

        # Create a proper AisBench mock by patching __init__
        with patch.object(AisBench, "__init__", lambda self, **kwargs: None):
            bench = AisBench()
            bench.config = MagicMock()
            bench.config.output_path = tmp_dir
            bench.model_config_path = Path(config_file)
            bench.command = ["ais_bench", "--models", "model1", "$CONCURRENCY"]
            bench.env = {}
            bench._runtime_ctx = RuntimeContext(
                in_virtualenv=False,
                virtualenv_root=None,
                python_executable=Path("/usr/bin/python"),
            )
            bench.run_log_fp = None
            bench.run_log = None
            bench.run_log_offset = 0

            params = (
                OptimizerConfigField(
                    name="CONCURRENCY",
                    config_position="env",
                    value=64,
                    min=1,
                    max=100,
                    dtype="int",
                ),
                OptimizerConfigField(
                    name="REQUESTRATE",
                    config_position="env",
                    value=5.0,
                    min=0.1,
                    max=100,
                    dtype="float",
                ),
            )

            with (
                patch("optix.deploy_env.shutil.which", return_value="/usr/bin/ais_bench"),
                patch("optix.optimizer.plugins.benchmark.remove_file"),
                patch(
                    "optix.optimizer.plugins.benchmark.open_file",
                    side_effect=_patch_open_file,
                ),
            ):
                bench.before_run(params)

        with open(config_file, encoding="utf-8") as f:
            content = f.read()
        assert "batch_size = 64," in content
        assert "request_rate = 5.0," in content
        assert "ignore_eos=True" in content
        compile(content, str(config_file), "exec")


class TestAisBenchBackup(unittest.TestCase):
    """AisBench.backup backs up the run log and only the metric CSV/JSON files."""

    @staticmethod
    def _make_bench(output_path, bak_path):
        import types

        bench = AisBench.__new__(AisBench)
        bench.config = MagicMock(output_path=str(output_path))
        bench.bak_path = bak_path
        bench.run_log = None
        bench.backup = types.MethodType(AisBench.backup, bench)
        return bench

    def test_backup_copies_csv_and_json_only(self):
        import tempfile
        from pathlib import Path

        tmp_dir = Path(tempfile.mkdtemp())
        perf_dir = tmp_dir / "out" / "run1" / "performances" / "task1"
        perf_dir.mkdir(parents=True)
        (perf_dir / "result.csv").write_text("Performance Parameters,Average\nTTFT,10 ms\n", encoding="utf-8")
        (perf_dir / "result.json").write_text('{"Concurrency": {"total": 10}}', encoding="utf-8")
        # Non-metric output files must not be copied.
        logs_dir = tmp_dir / "out" / "run1" / "logs"
        logs_dir.mkdir(parents=True)
        (logs_dir / "infer.log").write_text("noise", encoding="utf-8")

        bench = self._make_bench(tmp_dir / "out", tmp_dir / "bak")
        bench.backup()

        copied = sorted(p.name for p in (tmp_dir / "bak" / "AisBench").iterdir())
        assert copied == ["result.csv", "result.json"]

    def test_backup_skips_without_unique_csv(self):
        import tempfile
        from pathlib import Path

        tmp_dir = Path(tempfile.mkdtemp())
        (tmp_dir / "out").mkdir()

        bench = self._make_bench(tmp_dir / "out", tmp_dir / "bak")
        bench.backup()

        assert not (tmp_dir / "bak" / "AisBench").exists()

    def test_backup_skips_without_bak_path(self):
        import tempfile
        from pathlib import Path

        tmp_dir = Path(tempfile.mkdtemp())
        perf_dir = tmp_dir / "out" / "run1" / "performances" / "task1"
        perf_dir.mkdir(parents=True)
        (perf_dir / "result.csv").write_text("Performance Parameters,Average\nTTFT,10 ms\n", encoding="utf-8")

        bench = self._make_bench(tmp_dir / "out", None)
        bench.backup()

        assert not (tmp_dir / "bak").exists()


class TestVllmBenchMarkBeforeRun(unittest.TestCase):
    """Test VllmBenchMark.before_run"""

    @patch("optix.deploy_env.shutil.which")
    def test_before_run_cleans_output(self, mock_which):
        mock_which.return_value = "/usr/bin/vllm"
        from optix.config.config import OptimizerConfigField

        mock_config = MagicMock()
        mock_config.command.host = "127.0.0.1"
        mock_config.command.port = "8000"
        mock_config.command.model = "test"
        mock_config.command.served_model_name = "test"
        mock_config.command.dataset_name = "ds"
        mock_config.command.result_dir = "/tmp/vllm_results"
        mock_config.command.others = ""
        bench = VllmBenchMark(mock_config)

        params = (
            OptimizerConfigField(
                name="CONCURRENCY",
                config_position="env",
                value=32,
                min=1,
                max=100,
                dtype="int",
            ),
        )
        bench.command = ["vllm", "bench", "$CONCURRENCY", "$REQUESTRATE"]
        with patch("optix.optimizer.plugins.benchmark.remove_file") as mock_rm:
            bench.before_run(params)
            mock_rm.assert_called_once()


class TestVllmBenchMarkGetPerformanceIndexNoJson(unittest.TestCase):
    """Test VllmBenchMark.get_performance_index with invalid json"""

    @patch("optix.deploy_env.shutil.which")
    def test_get_performance_index_json_decode_error(self, mock_which):
        import os
        import tempfile

        mock_which.return_value = "/usr/bin/vllm"
        mock_config = MagicMock()
        mock_config.command.host = "127.0.0.1"
        mock_config.command.port = "8000"
        mock_config.command.model = "test"
        mock_config.command.served_model_name = "test"
        mock_config.command.dataset_name = "ds"
        mock_config.command.others = ""

        tmp_dir = tempfile.mkdtemp()
        mock_config.command.result_dir = tmp_dir
        # Write invalid JSON file
        json_path = os.path.join(tmp_dir, "result.json")
        with open(json_path, "w", encoding="utf-8") as f:
            f.write("{invalid json}")

        bench = VllmBenchMark(mock_config)
        result = bench.get_performance_index()
        # Should not crash, returns empty PerformanceIndex
        assert result is not None

    @patch("optix.deploy_env.shutil.which")
    def test_get_performance_index_zero_prompts(self, mock_which):
        import os
        import tempfile

        mock_which.return_value = "/usr/bin/vllm"
        mock_config = MagicMock()
        mock_config.command.host = "127.0.0.1"
        mock_config.command.port = "8000"
        mock_config.command.model = "test"
        mock_config.command.served_model_name = "test"
        mock_config.command.dataset_name = "ds"
        mock_config.command.others = ""

        tmp_dir = tempfile.mkdtemp()
        mock_config.command.result_dir = tmp_dir
        json_path = os.path.join(tmp_dir, "result.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "output_throughput": 0.0,
                    "total_token_throughput": 0.0,
                    "mean_ttft_ms": 0.0,
                    "mean_tpot_ms": 0.0,
                    "num_prompts": 0,
                    "completed": 0,
                    "request_throughput": 0.0,
                },
                f,
            )

        bench = VllmBenchMark(mock_config)
        result = bench.get_performance_index()
        assert result.success_rate == 0
        assert result.generate_speed == 0
        assert result.input_token_throughput == 0
