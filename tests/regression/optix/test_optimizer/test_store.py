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
import csv
import unittest
from types import SimpleNamespace

import pytest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from optix.config.config import (
    OptimizerConfigField,
    PerformanceIndex,
)
from optix.optimizer.store import DataStorage


class TestDataStorage(unittest.TestCase):
    def test_init_when_store_directory_is_created_concurrently(self):
        with TemporaryDirectory() as tmp_dir:
            store_dir = Path(tmp_dir) / "store"
            config = MagicMock(store_dir=store_dir)
            original_mkdir = Path.mkdir

            def concurrent_mkdir(path, *args, **kwargs):
                if path == store_dir:
                    original_mkdir(path, parents=True, exist_ok=True)
                return original_mkdir(path, *args, **kwargs)

            with patch.object(Path, "mkdir", concurrent_mkdir):
                storage = DataStorage(config)

            self.assertTrue(store_dir.is_dir())
            self.assertEqual(storage.save_file.parent, store_dir)

    def test_init_rejects_store_path_that_is_a_file(self):
        with TemporaryDirectory() as tmp_dir:
            store_path = Path(tmp_dir) / "store"
            store_path.write_text("existing file", encoding="utf-8")
            config = MagicMock(store_dir=store_path)

            with self.assertRaises(FileExistsError):
                DataStorage(config)

    @patch("optix.optimizer.store.open_file")
    @patch("optix.optimizer.store.csv")
    @patch("optix.optimizer.store.sanitize_csv_value", side_effect=lambda value: value)
    def test_save_existing_file(self, mock_sanitize_csv_value, mock_csv, mock_open_file):
        mock_file = MagicMock()
        mock_open_file.return_value.__enter__.return_value = mock_file
        mock_writer = MagicMock()
        mock_csv.writer.return_value = mock_writer

        config = MagicMock()
        tmp_dir = TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        config.store_dir = Path(tmp_dir.name) / "store"
        with patch("optix.optimizer.store.get_settings") as settings:
            settings.return_value.benchmark_early_exit.enabled = True
            storage = DataStorage(config, MagicMock(), MagicMock())
        storage.save_file = MagicMock()
        storage.save_file.exists.return_value = True

        performance_index = PerformanceIndex()
        params = (
            OptimizerConfigField(name="param1", value=1),
            OptimizerConfigField(name="param2", value=2),
        )
        kwargs = {"key1": "value1", "key2": "value2"}
        header = [*PerformanceIndex.model_fields, "param2", "param1", "key2", "key1"]
        mock_csv.reader.return_value = iter([header])

        storage.save(performance_index, params, **kwargs)

        mock_open_file.assert_called_once_with(storage.save_file, "a+", newline="")
        mock_csv.writer.assert_called_once_with(mock_file)
        mock_writer.writerow.assert_called_once()
        written_row = mock_writer.writerow.call_args[0][0]
        assert written_row[-4:] == [2, 1, "value2", "value1"]
        assert mock_sanitize_csv_value.call_count == len(written_row)

    def test_save_strips_leading_double_dash_before_sanitize(self):
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock()
        config.store_dir = tmp_dir
        storage = DataStorage(config)
        performance_index = PerformanceIndex()
        params = (OptimizerConfigField(name="cmd", value="--max-batch-size=32"),)
        storage.save(performance_index, params)
        content = storage.save_file.read_text(encoding="utf-8")
        assert "--max-batch-size" not in content
        assert "max-batch-size=32" in content

    def test_save_strips_embedded_double_dash(self):
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock()
        config.store_dir = tmp_dir
        storage = DataStorage(config)
        performance_index = PerformanceIndex()
        params = (OptimizerConfigField(name="cmd", value="foo--bar"),)
        storage.save(performance_index, params)
        content = storage.save_file.read_text(encoding="utf-8")
        assert "foo--bar" not in content
        assert "foobar" in content

    def test_save_metrics_sample_creates_joinable_trace_csv(self):
        import csv
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock()
        config.store_dir = tmp_dir
        storage = DataStorage(config)
        case_id = storage.next_case_id()

        storage.save_metrics_sample(
            {"timestamp": 10.0, "running_requests": 52, "warmup_end_reason": "load_ready"},
            case_id=case_id,
            benchmark_phase="evaluation",
            benchmark_pass=1,
        )

        with storage.metrics_save_file.open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(case_id, "case_000001")
        self.assertEqual(rows[0]["case_id"], case_id)
        self.assertEqual(rows[0]["running_requests"], "52")
        self.assertEqual(rows[0]["warmup_end_reason"], "load_ready")

    @patch("optix.optimizer.store.Path")
    def test_load_history_position_dir_not_exist(self, mock_path):
        mock_path.exists.return_value = False
        with self.assertRaises(FileNotFoundError):
            DataStorage.load_history_position(mock_path)

    @patch("optix.optimizer.store.Path")
    def test_load_history_position_not_a_dir(self, mock_path):
        mock_path.exists.return_value = True
        mock_path.is_dir.return_value = False
        with self.assertRaises(ValueError):
            DataStorage.load_history_position(mock_path)

    @patch("optix.optimizer.store.Path")
    @patch("optix.optimizer.store.read_csv_s")
    def test_load_history_position_no_data(self, mock_read_csv_s, mock_path):
        mock_path.exists.return_value = True
        mock_path.is_dir.return_value = True
        mock_path.iterdir.return_value = []
        result = DataStorage.load_history_position(mock_path)
        self.assertIsNone(result)

    @patch("optix.optimizer.store.Path")
    @patch("optix.optimizer.store.read_csv_s")
    def test_load_history_position_with_data(self, mock_read_csv_s, mock_path):
        mock_path.exists.return_value = True
        mock_path.is_dir.return_value = True
        mock_file = MagicMock()
        mock_file.name.startswith.return_value = True
        mock_file.suffix = ".csv"
        mock_path.iterdir.return_value = [mock_file]
        mock_read_csv_s.return_value.to_dict.return_value = [{"data": "value"}]

        result = DataStorage.load_history_position(mock_path)
        self.assertEqual(result, [{"data": "value"}])

    def test_filter_data_no_filter_field(self):
        data_rows = [{"data": "value"}, {"data": "value2"}]
        result = DataStorage.filter_data(data_rows)
        self.assertEqual(result, data_rows)

    def test_filter_data_with_filter_field(self):
        data_rows = [
            {"data": "value", "filter": "field1"},
            {"data": "value2", "filter": "field2"},
            {"data": "value3", "filter": "field1"},
        ]
        filter_field = {"filter": "field1"}
        result = DataStorage.filter_data(data_rows, filter_field)
        self.assertEqual(
            result,
            [
                {"data": "value", "filter": "field1"},
                {"data": "value3", "filter": "field1"},
            ],
        )

    def test_filter_data_with_non_matching_filter_field(self):
        data_rows = [
            {"data": "value", "filter": "field1"},
            {"data": "value2", "filter": "field2"},
            {"data": "value3", "filter": "field1"},
        ]
        filter_field = {"filter": "field3"}
        result = DataStorage.filter_data(data_rows, filter_field)
        self.assertEqual(result, [])

    def test_filter_data_with_int_values(self):
        data_rows = [
            {"name": "a", "count": 10},
            {"name": "b", "count": 20},
        ]
        filter_field = {"count": 10}
        result = DataStorage.filter_data(data_rows, filter_field)
        self.assertEqual(result, [{"name": "a", "count": 10}])

    def test_filter_data_with_float_values(self):
        data_rows = [
            {"name": "a", "score": 3.14},
            {"name": "b", "score": 2.71},
        ]
        filter_field = {"score": 3.14}
        result = DataStorage.filter_data(data_rows, filter_field)
        self.assertEqual(result, [{"name": "a", "score": 3.14}])

    def test_filter_data_key_not_in_record(self):
        data_rows = [{"name": "a"}, {"name": "b", "extra": "val"}]
        filter_field = {"extra": "val"}
        result = DataStorage.filter_data(data_rows, filter_field)
        self.assertEqual(result, [{"name": "b", "extra": "val"}])

    def test_save_creates_new_file(self, tmp_path=None):
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock()
        config.store_dir = tmp_dir
        storage = DataStorage(config)
        performance_index = PerformanceIndex()
        params = (OptimizerConfigField(name="p1", value=42),)
        storage.save(performance_index, params, extra_key="extra_val")
        assert storage.save_file.exists()

    def test_save_units_preserves_values_and_result_selection(self):
        import csv
        import tempfile

        with tempfile.TemporaryDirectory() as tmp_dir:
            config = MagicMock(store_dir=Path(tmp_dir), pso_top_k=1)
            storage = DataStorage(config)
            performance = PerformanceIndex(
                generate_speed=2000,
                time_to_first_token=0.3,
                time_per_output_token=0.04,
                success_rate=0.95,
                throughput=4,
                input_token_throughput=4000,
            )
            params = (OptimizerConfigField(name="REQUESTRATE", value=5),)
            storage.save(performance, params, fitness=0.5, duration=10)
            storage.save(performance, params, fitness=0.6, duration=11)

            with storage.save_file.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["generate_speed(tokens/s)"], "2000.0")
            self.assertEqual(rows[0]["time_to_first_token(s)"], "0.3")
            self.assertEqual(rows[0]["time_per_output_token(s)"], "0.04")
            self.assertEqual(rows[0]["throughput(requests/s)"], "4.0")
            self.assertEqual(rows[0]["input_token_throughput(tokens/s)"], "4000.0")
            self.assertEqual(rows[0]["REQUESTRATE(requests/s)"], "5")
            self.assertEqual(rows[0]["duration(s)"], "10")
            self.assertEqual(rows[0]["success_rate"], "0.95")
            self.assertIn("fitness", rows[0])
            with patch("optix.optimizer.store.get_settings") as settings:
                settings.return_value.ttft_penalty = 3
                settings.return_value.tpot_penalty = 3
                settings.return_value.ttft_slo = 0.5
                settings.return_value.tpot_slo = 0.05
                settings.return_value.slo_coefficient = 0.1
                best = storage.get_best_result()
            self.assertEqual(best.iloc[0]["generate_speed"], 2000)
            self.assertEqual(best.iloc[0]["input_token_throughput"], 4000)
            history = DataStorage.load_history_position(config.store_dir, {"REQUESTRATE": 5})
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0]["input_token_throughput"], 4000)
            self.assertEqual(history[0]["time_to_first_token"], 0.3)

    def test_input_throughput_distinguishes_missing_from_zero(self):
        import csv
        import tempfile

        import pandas as pd

        from optix.common import read_csv_s

        with tempfile.TemporaryDirectory() as tmp_dir:
            storage = DataStorage(MagicMock(store_dir=Path(tmp_dir)))
            storage.save(PerformanceIndex(), ())
            storage.save(PerformanceIndex(input_token_throughput=0), ())

            with storage.save_file.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows[0]["input_token_throughput(tokens/s)"], "")
            self.assertEqual(rows[1]["input_token_throughput(tokens/s)"], "0.0")

            loaded = read_csv_s(storage.save_file)
            self.assertTrue(pd.isna(loaded.iloc[0]["input_token_throughput"]))
            self.assertEqual(loaded.iloc[1]["input_token_throughput"], 0)

    def test_save_appends_to_existing_file(self):
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock()
        config.store_dir = tmp_dir
        storage = DataStorage(config)
        performance_index = PerformanceIndex()
        params = (OptimizerConfigField(name="p1", value=1),)
        storage.save(performance_index, params)
        storage.save(performance_index, params)
        lines = [line for line in storage.save_file.read_text().splitlines() if line]
        # Header + 2 data rows
        assert len(lines) == 3

    @patch("optix.optimizer.store.logger")
    def test_save_logs_csv_path_for_every_case(self, mock_logger):
        import tempfile

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp_dir:
            config = MagicMock()
            config.store_dir = Path(tmp_dir).resolve().relative_to(Path.cwd().resolve())
            storage = DataStorage(config)
            performance_index = PerformanceIndex()
            params = (OptimizerConfigField(name="p1", value=1),)

            storage.save(performance_index, params)
            storage.save(performance_index, params)

            assert mock_logger.info.call_count == 2
            mock_logger.info.assert_called_with(
                "Save result with DataStorage. File path: {!r}",
                storage.save_file.resolve(),
            )
            assert not storage.save_file.is_absolute()

    def test_filter_data_with_bool_values(self):
        data_rows = [
            {"name": "a", "enabled": True},
            {"name": "b", "enabled": False},
        ]
        filter_field = {"enabled": True}
        result = DataStorage.filter_data(data_rows, filter_field)
        self.assertEqual(result, [{"name": "a", "enabled": True}])

    def test_get_best_result_with_both_penalties(self):
        """Test get_best_result filters by both ttft and tpot SLOs"""
        import csv
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock()
        config.store_dir = tmp_dir
        config.pso_top_k = 3
        mock_benchmark = MagicMock()
        mock_benchmark.config.command.num_prompts = 10
        storage = DataStorage(config, benchmark=mock_benchmark)

        # Create a CSV file with test data
        save_file = tmp_dir / "data.csv"
        storage.save_file = save_file
        with open(save_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "fitness",
                    "generate_speed",
                    "time_to_first_token",
                    "time_per_output_token",
                    "success_rate",
                    "throughput",
                    "num_prompts",
                ]
            )
            writer.writerow([0.5, 2000, 0.3, 0.04, 1.0, 4.0, 10])
            writer.writerow([0.8, 1500, 0.4, 0.03, 1.0, 3.5, 10])
            writer.writerow([0.3, 2500, 0.2, 0.02, 1.0, 5.0, 10])

        with patch("optix.optimizer.store.get_settings") as mock_settings:
            mock_settings.return_value.ttft_penalty = 3.0
            mock_settings.return_value.tpot_penalty = 3.0
            mock_settings.return_value.ttft_slo = 0.5
            mock_settings.return_value.tpot_slo = 0.05
            mock_settings.return_value.slo_coefficient = 0.1
            result = storage.get_best_result()
        assert len(result) > 0

    def test_get_best_result_skips_num_prompts_filter_when_csv_column_is_missing(self):
        """A fixed benchmark num_prompts must not require it to be a search-result column."""
        import csv
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock(store_dir=tmp_dir, pso_top_k=1)
        benchmark = MagicMock()
        benchmark.config.command.num_prompts = "64"
        storage = DataStorage(config, benchmark=benchmark)
        storage.save_file = tmp_dir / "data.csv"
        with open(storage.save_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "fitness",
                    "generate_speed",
                    "time_to_first_token",
                    "time_per_output_token",
                ]
            )
            writer.writerow([0.5, 2000, 0.3, 0.04])

        with patch("optix.optimizer.store.get_settings") as mock_settings:
            mock_settings.return_value.ttft_penalty = 0
            mock_settings.return_value.tpot_penalty = 0
            result = storage.get_best_result()

        self.assertEqual(len(result), 1)

    def test_get_best_result_filters_num_prompts_across_string_and_numeric_types(self):
        """TOML string values must match numeric num_prompts values loaded from CSV."""
        import csv
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock(store_dir=tmp_dir, pso_top_k=1)
        benchmark = MagicMock()
        benchmark.config.command.num_prompts = "64"
        storage = DataStorage(config, benchmark=benchmark)
        storage.save_file = tmp_dir / "data.csv"
        with open(storage.save_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "fitness",
                    "generate_speed",
                    "time_to_first_token",
                    "time_per_output_token",
                    "num_prompts",
                ]
            )
            writer.writerow([0.5, 2000, 0.3, 0.04, 64])
            writer.writerow([0.1, 3000, 0.2, 0.03, 128])

        with patch("optix.optimizer.store.get_settings") as mock_settings:
            mock_settings.return_value.ttft_penalty = 0
            mock_settings.return_value.tpot_penalty = 0
            result = storage.get_best_result()

        self.assertEqual(result["num_prompts"].tolist(), [64])

    def test_get_best_result_tpot_only(self):
        """Test get_best_result filters by tpot penalty only"""
        import csv
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock()
        config.store_dir = tmp_dir
        config.pso_top_k = 3
        storage = DataStorage(config, benchmark=None)

        save_file = tmp_dir / "data.csv"
        storage.save_file = save_file
        with open(save_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "fitness",
                    "generate_speed",
                    "time_to_first_token",
                    "time_per_output_token",
                    "success_rate",
                    "throughput",
                ]
            )
            writer.writerow([0.5, 2000, 0.3, 0.04, 1.0, 4.0])
            writer.writerow([0.3, 2500, 0.2, 0.02, 1.0, 5.0])

        with patch("optix.optimizer.store.get_settings") as mock_settings:
            mock_settings.return_value.ttft_penalty = 0
            mock_settings.return_value.tpot_penalty = 3.0
            mock_settings.return_value.tpot_slo = 0.05
            mock_settings.return_value.slo_coefficient = 0.1
            result = storage.get_best_result()
        assert len(result) > 0

    def test_get_best_result_no_penalty(self):
        """Test get_best_result with no penalty"""
        import csv
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock()
        config.store_dir = tmp_dir
        config.pso_top_k = 3
        storage = DataStorage(config, benchmark=None)

        save_file = tmp_dir / "data.csv"
        storage.save_file = save_file
        with open(save_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "fitness",
                    "generate_speed",
                    "time_to_first_token",
                    "time_per_output_token",
                    "success_rate",
                    "throughput",
                ]
            )
            writer.writerow([0.5, 2000, 0.3, 0.04, 1.0, 4.0])
            writer.writerow([0.3, 2500, 0.2, 0.02, 1.0, 5.0])

        with patch("optix.optimizer.store.get_settings") as mock_settings:
            mock_settings.return_value.ttft_penalty = 0
            mock_settings.return_value.tpot_penalty = 0
            result = storage.get_best_result()
        assert len(result) > 0

    def test_get_best_result_keeps_best_candidate_when_pso_top_k_is_zero(self):
        """Disabling FineTune must not discard the best PSO result."""
        import csv
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock(store_dir=tmp_dir, pso_top_k=0)
        storage = DataStorage(config, benchmark=None)
        storage.save_file = tmp_dir / "data.csv"
        with open(storage.save_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "fitness",
                    "generate_speed",
                    "time_to_first_token",
                    "time_per_output_token",
                    "success_rate",
                    "throughput",
                    "candidate_id",
                ]
            )
            writer.writerow([0.5, 2000, 0.3, 0.04, 1.0, 4.0, "other"])
            writer.writerow([0.3, 2500, 0.2, 0.02, 1.0, 5.0, "best"])

        with patch("optix.optimizer.store.get_settings") as mock_settings:
            mock_settings.return_value.ttft_penalty = 0
            mock_settings.return_value.tpot_penalty = 0
            result = storage.get_best_result()

        assert result["candidate_id"].tolist() == ["best"]

    def test_get_best_result_prefill_keeps_zero_tpot(self):
        """Prefill does not require TPOT when the TPOT penalty is disabled."""
        import csv
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock(store_dir=tmp_dir, pso_top_k=3)
        storage = DataStorage(config, benchmark=None)
        storage.save_file = tmp_dir / "data.csv"
        with open(storage.save_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "fitness",
                    "generate_speed",
                    "time_to_first_token",
                    "time_per_output_token",
                    "success_rate",
                    "throughput",
                    "candidate_id",
                ]
            )
            writer.writerow([0.3, 2500, 0.2, 0, 1.0, 5.0, "prefill"])

        with patch("optix.optimizer.store.get_settings") as mock_settings:
            mock_settings.return_value.ttft_penalty = 1.0
            mock_settings.return_value.tpot_penalty = 0
            mock_settings.return_value.ttft_slo = 0.5
            mock_settings.return_value.slo_coefficient = 0.1
            result = storage.get_best_result()

        assert result["candidate_id"].tolist() == ["prefill"]

    def test_get_best_result_decode_rejects_zero_tpot(self):
        """Decode still requires a positive TPOT when the TPOT penalty is enabled."""
        import csv
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock(store_dir=tmp_dir, pso_top_k=3)
        storage = DataStorage(config, benchmark=None)
        storage.save_file = tmp_dir / "data.csv"
        with open(storage.save_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "fitness",
                    "generate_speed",
                    "time_to_first_token",
                    "time_per_output_token",
                    "success_rate",
                    "throughput",
                    "candidate_id",
                ]
            )
            writer.writerow([0.1, 3000, 0, 0, 1.0, 6.0, "invalid_decode"])
            writer.writerow([0.3, 2500, 0, 0.02, 1.0, 5.0, "decode"])

        with patch("optix.optimizer.store.get_settings") as mock_settings:
            mock_settings.return_value.ttft_penalty = 0
            mock_settings.return_value.tpot_penalty = 1.0
            mock_settings.return_value.tpot_slo = 0.05
            mock_settings.return_value.slo_coefficient = 0.1
            result = storage.get_best_result()

        assert result["candidate_id"].tolist() == ["decode"]

    def test_get_best_result_excludes_early_exit_and_unusable_rows(self):
        import csv
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock()
        config.store_dir = tmp_dir
        config.pso_top_k = 3
        storage = DataStorage(config, benchmark=None)

        save_file = tmp_dir / "data.csv"
        storage.save_file = save_file
        with open(save_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "fitness",
                    "generate_speed",
                    "time_to_first_token",
                    "time_per_output_token",
                    "success_rate",
                    "throughput",
                    "early_exit",
                    "usable_as_best",
                    "candidate_id",
                ]
            )
            writer.writerow([0.1, 3000, 0.2, 0.02, 1.0, 6.0, True, False, "early"])
            writer.writerow([0.2, 2500, 0.3, 0.03, 1.0, 5.0, False, False, "unusable"])
            writer.writerow([0.5, 2000, 0.4, 0.04, 1.0, 4.0, False, True, "complete"])

        with patch("optix.optimizer.store.get_settings") as mock_settings:
            mock_settings.return_value.ttft_penalty = 0
            mock_settings.return_value.tpot_penalty = 0
            result = storage.get_best_result()

        assert result["candidate_id"].tolist() == ["complete"]

    def test_get_reference_performance_index_is_independent_of_pso_top_k(self):
        import csv
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock()
        config.store_dir = tmp_dir
        config.pso_top_k = 0
        storage = DataStorage(config, benchmark=None)

        save_file = tmp_dir / "data.csv"
        storage.save_file = save_file
        with open(save_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "fitness",
                    "generate_speed",
                    "time_to_first_token",
                    "time_per_output_token",
                    "success_rate",
                    "throughput",
                    "early_exit",
                    "usable_as_best",
                    "metrics_window_generate_speed",
                    "metrics_window_time_to_first_token",
                    "metrics_window_time_per_output_token",
                    "metrics_window_success_rate",
                ]
            )
            writer.writerow([0.1, 3000, 0.2, 0.02, 1.0, 6.0, True, False, 2900, 0.21, 0.021, 1.0])
            writer.writerow([0.8, 1500, 0.5, 0.05, 1.0, 3.0, False, True, 1400, 0.55, 0.055, 0.97])
            writer.writerow([0.5, 2000, 0.4, 0.04, 1.0, 4.0, False, True, 1800, 0.45, 0.045, 0.98])

        with patch("optix.optimizer.store.get_settings") as mock_settings:
            mock_settings.return_value.ttft_penalty = 0
            mock_settings.return_value.tpot_penalty = 0
            reference = storage.get_reference_performance_index()

        assert reference is not None
        assert reference.generate_speed == 1800
        assert reference.time_to_first_token == 0.45
        assert reference.time_per_output_token == 0.045
        assert reference.success_rate == 0.98

    def test_get_reference_performance_index_does_not_fallback_to_benchmark_metrics(self):
        import csv
        import tempfile

        tmp_dir = Path(tempfile.mkdtemp())
        config = MagicMock()
        config.store_dir = tmp_dir
        config.pso_top_k = 3
        storage = DataStorage(config, benchmark=None)
        storage.save_file = tmp_dir / "data.csv"
        with open(storage.save_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "fitness",
                    "generate_speed",
                    "time_to_first_token",
                    "time_per_output_token",
                    "success_rate",
                    "throughput",
                    "early_exit",
                    "usable_as_best",
                ]
            )
            writer.writerow([0.5, 2000, 0.4, 0.04, 1.0, 4.0, False, True])

        with patch("optix.optimizer.store.get_settings") as mock_settings:
            mock_settings.return_value.ttft_penalty = 0
            mock_settings.return_value.tpot_penalty = 0
            reference = storage.get_reference_performance_index()

        assert reference is None


@pytest.mark.parametrize("enabled", [False, True])
def test_early_exit_csv_columns_follow_run_switch(tmp_path, enabled):
    from optix.config.config import DataStorageConfig
    from optix.optimizer.store import EARLY_EXIT_CSV_FIELDS

    settings = SimpleNamespace(benchmark_early_exit=SimpleNamespace(enabled=enabled))
    with patch("optix.optimizer.store.get_settings", return_value=settings):
        storage = DataStorage(DataStorageConfig(store_dir=tmp_path))
        performance = PerformanceIndex(case_id="first", generate_speed=10, early_exit_reason="test")
        storage.save(performance, (OptimizerConfigField(name="CONCURRENCY", value=8),), fitness=1)
        # The global switch is snapshotted once; later settings changes do not change this run's schema.
        settings.benchmark_early_exit.enabled = not enabled
        storage.save(PerformanceIndex(case_id="second", generate_speed=20), (), fitness=0.5)
    with storage.save_file.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    from optix.common import CSV_HEADER_FIELDS

    columns = {CSV_HEADER_FIELDS.get(column, column) for column in rows[0]}
    assert len(EARLY_EXIT_CSV_FIELDS) == 34
    assert (columns & EARLY_EXIT_CSV_FIELDS) == (EARLY_EXIT_CSV_FIELDS if enabled else set())
    assert {"case_id", "generate_speed", "result_source", "usable_as_best", "slo_violations", "fitness"} <= columns
    assert rows[0]["CONCURRENCY"] == "8"
    assert rows[1]["case_id"] == "second"
    assert len(rows) == 2
    assert performance.early_exit_reason == "test"
    if not enabled:
        with patch("optix.optimizer.store.get_settings", return_value=SimpleNamespace(ttft_penalty=0, tpot_penalty=0)):
            assert storage._get_eligible_results().iloc[0]["case_id"] == "first"


@pytest.mark.parametrize("old_enabled", [False, True])
def test_different_early_exit_schema_starts_new_csv_without_changing_history(tmp_path, old_enabled):
    from optix.config.config import DataStorageConfig

    config = DataStorageConfig(store_dir=tmp_path)
    settings = SimpleNamespace(benchmark_early_exit=SimpleNamespace(enabled=old_enabled))
    with patch("optix.optimizer.store.get_settings", return_value=settings):
        old = DataStorage(config)
        old.save(PerformanceIndex(case_id="old"), (), fitness=1)
        original = old.save_file.read_bytes()
        settings.benchmark_early_exit.enabled = not old_enabled
        current = DataStorage(config)
        current.save(PerformanceIndex(case_id="new"), (), fitness=2)
    assert current.save_file != old.save_file
    assert old.save_file.read_bytes() == original
    with current.save_file.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["case_id"] == "new"
