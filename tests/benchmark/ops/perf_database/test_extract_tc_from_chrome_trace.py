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

"""Regression tests for extract_tc_from_chrome_trace (generate_op_comparison.py).

- Bug 1: Composite sub-kernel duration split (equal-split → sub_kernel_durations)
- Bug 2: hcom_allReduce_ zeroing (MC2 fused vs standalone)
- Bug 4: DynamicQuant must not be remapped to AscendQuantV2
- Bug 6: MISS ops with analytic duration should be labeled, not mixed
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[4] / "tools" / "perf_data_analysis"),
)
from generate_op_comparison import extract_tc_from_chrome_trace

# Minimal op_mapping for tests
OP_MAPPING = {
    "operator_mappings": {
        "tensor_cast.multihead_latent_attention.default": {
            "composite": True,
            "decomposer": True,
        },
        "tensor_cast.static_quant_linear_all_reduce.default": {
            "composite": True,
            "sub_kernels": ["QuantBatchMatmulV3", "hcom_allReduce_"],
        },
        "aten.view.default": {"zero_cost": True},
        "tensor_cast.all_reduce.default": {
            "kernel_type": "hcom_allReduce_",
        },
    }
}


def _make_trace(tmp_path, events):
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": events}))
    return str(path)


def _x_event(
    name,
    dur,
    kernel_type=None,
    source="MEASURED",
    composite=False,
    sub_kernel_durations=None,
    pid=0,
):
    """Helper to create a chrome trace X event."""
    args = {}
    if source:
        args["source"] = source
    if kernel_type:
        args["kernel_type"] = kernel_type
    if composite:
        args["composite"] = "True"
    if sub_kernel_durations is not None:
        args["sub_kernel_durations"] = str(sub_kernel_durations)
    return {
        "name": name,
        "ph": "X",
        "ts": 0,
        "dur": dur,
        "pid": pid,
        "tid": 0,
        "args": args,
    }


class TestCompositeSubKernelDurations:
    """Bug 1: Composite ops should use sub_kernel_durations, not equal-split."""

    def test_decomposed_composite_uses_sub_kernel_durations(self, tmp_path):
        """MLA composite with sub_kernel_durations should split by actual ratio."""
        trace = _make_trace(
            tmp_path,
            [
                {
                    "name": "tensor_cast.multihead_latent_attention.default",
                    "ph": "X",
                    "ts": 0,
                    "dur": 77,
                    "pid": 0,
                    "tid": 0,
                    "args": {
                        "source": "MEASURED",
                        "kernel_type": "BatchMatMulV2,FusedInferAttentionScore,TransposeBatchMatMul",
                        "composite": "True",
                        "sub_kernel_durations": str(
                            [
                                ("BatchMatMulV2", 9.0),
                                ("FusedInferAttentionScore", 55.0),
                                ("TransposeBatchMatMul", 13.0),
                            ]
                        ),
                    },
                },
            ],
        )
        stats = extract_tc_from_chrome_trace(trace, OP_MAPPING)

        # Should use actual durations, not 77/3 = 25.67 each
        assert abs(stats["FusedInferAttentionScore"]["total_us"] - 55.0) < 0.1
        assert abs(stats["BatchMatMulV2"]["total_us"] - 9.0) < 0.1
        assert abs(stats["TransposeBatchMatMul"]["total_us"] - 13.0) < 0.1

    def test_mc2_composite_uses_sub_kernel_durations(self, tmp_path):
        """MC2 composite with sub_kernel_durations should split correctly."""
        trace = _make_trace(
            tmp_path,
            [
                {
                    "name": "tensor_cast.static_quant_linear_all_reduce.default",
                    "ph": "X",
                    "ts": 0,
                    "dur": 31,
                    "pid": 0,
                    "tid": 0,
                    "args": {
                        "source": "MEASURED",
                        "kernel_type": "QuantBatchMatmulV3",
                        "composite": "True",
                        "sub_kernel_durations": str(
                            [
                                ("QuantBatchMatmulV3", 22.77),
                                ("hcom_allReduce_", 8.29),
                            ]
                        ),
                    },
                },
            ],
        )
        stats = extract_tc_from_chrome_trace(trace, OP_MAPPING)

        assert abs(stats["QuantBatchMatmulV3"]["total_us"] - 22.77) < 0.1
        assert abs(stats["hcom_allReduce_"]["total_us"] - 8.29) < 0.1


class TestHcomAllReduceZeroing:
    """Bug 2: hcom_allReduce_ should not be zeroed for standalone ops."""

    def test_standalone_allreduce_preserves_duration(self, tmp_path):
        """A standalone allReduce (not MC2) should keep its duration."""
        trace = _make_trace(
            tmp_path,
            [
                # One standalone allReduce
                _x_event("tensor_cast.all_reduce.default", 8, kernel_type="hcom_allReduce_"),
            ],
        )
        stats = extract_tc_from_chrome_trace(trace, OP_MAPPING)

        assert stats["hcom_allReduce_"]["total_us"] == pytest.approx(8.0)

    def test_mc2_plus_standalone_allreduce(self, tmp_path):
        """MC2 fused allReduce (dur=0) + standalone allReduce (dur=8)."""
        trace = _make_trace(
            tmp_path,
            [
                # MC2 with sub_kernel_durations
                {
                    "name": "tensor_cast.static_quant_linear_all_reduce.default",
                    "ph": "X",
                    "ts": 0,
                    "dur": 31,
                    "pid": 0,
                    "tid": 0,
                    "args": {
                        "source": "MEASURED",
                        "kernel_type": "QuantBatchMatmulV3",
                        "composite": "True",
                        "sub_kernel_durations": str(
                            [
                                ("QuantBatchMatmulV3", 22.77),
                                ("hcom_allReduce_", 8.29),
                            ]
                        ),
                    },
                },
                # Standalone allReduce
                _x_event("tensor_cast.all_reduce.default", 8, kernel_type="hcom_allReduce_"),
            ],
        )
        stats = extract_tc_from_chrome_trace(trace, OP_MAPPING)

        # hcom_allReduce_ should have MC2 portion (8.29) + standalone (8) = 16.29
        assert stats["hcom_allReduce_"]["total_us"] == pytest.approx(16.29, abs=0.1)


class TestMissOpsLabeling:
    """Bug 6: MISS ops should be clearly labeled."""

    def test_miss_ops_have_miss_status(self, tmp_path):
        """Ops with no source (analytic fallback) should have MISS status."""
        trace = _make_trace(
            tmp_path,
            [
                # MISS op: no source, no kernel_type
                _x_event("aten.add.Tensor", 2, source=""),
            ],
        )
        stats = extract_tc_from_chrome_trace(trace, OP_MAPPING)

        # Should exist under op name (no op_mapping entry) and be marked MISS
        assert "aten.add.Tensor" in stats
        assert stats["aten.add.Tensor"]["miss_count"] > 0


class TestDynamicQuantNoRemap:
    """Bug 4: DynamicQuant should not be remapped to AscendQuantV2."""

    def test_dynamicquant_preserved(self, tmp_path):
        """quantize.default matching DynamicQuant should keep that kernel name."""
        trace = _make_trace(
            tmp_path,
            [
                _x_event("tensor_cast.quantize.default", 4, kernel_type="DynamicQuant"),
            ],
        )
        stats = extract_tc_from_chrome_trace(trace, OP_MAPPING)

        assert "DynamicQuant" in stats
        assert stats["DynamicQuant"]["total_us"] == pytest.approx(4.0)
        # Should NOT be remapped to AscendQuantV2
        assert "AscendQuantV2" not in stats or stats["AscendQuantV2"]["total_us"] == 0


class TestMalformedSubKernelDurations:
    """Malformed sub_kernel_durations should fall back to equal-split."""

    def test_flat_list_falls_back(self, tmp_path):
        """A flat list (not list of pairs) should be rejected."""
        trace = _make_trace(
            tmp_path,
            [
                {
                    "name": "tensor_cast.multihead_latent_attention.default",
                    "ph": "X",
                    "ts": 0,
                    "dur": 90,
                    "pid": 0,
                    "tid": 0,
                    "args": {
                        "source": "MEASURED",
                        "kernel_type": "A,B,C",
                        "composite": "True",
                        "sub_kernel_durations": "[10, 20, 60]",
                    },
                },
            ],
        )
        stats = extract_tc_from_chrome_trace(trace, OP_MAPPING)
        # Falls back to equal-split: 90/3 = 30 each
        assert abs(stats["A"]["total_us"] - 30.0) < 0.1
        assert abs(stats["B"]["total_us"] - 30.0) < 0.1

    def test_non_numeric_duration_falls_back(self, tmp_path):
        """Non-parseable sub_kernel_durations should fall back."""
        trace = _make_trace(
            tmp_path,
            [
                {
                    "name": "tensor_cast.multihead_latent_attention.default",
                    "ph": "X",
                    "ts": 0,
                    "dur": 60,
                    "pid": 0,
                    "tid": 0,
                    "args": {
                        "source": "MEASURED",
                        "kernel_type": "X,Y",
                        "composite": "True",
                        "sub_kernel_durations": "garbage",
                    },
                },
            ],
        )
        stats = extract_tc_from_chrome_trace(trace, OP_MAPPING)
        assert abs(stats["X"]["total_us"] - 30.0) < 0.1


class TestParseProfilingByType:
    @pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
    @pytest.mark.parametrize("type_first", [True, False])
    def test_csv_encoding_preserves_counts_and_hcom_dedup(self, tmp_path, encoding, type_first):
        from generate_op_comparison import parse_profiling_by_type

        rows = [
            ("MatMulV2", "20", "1000"),
            ("hcom_allReduce_", "10", "2000.1"),
            ("hcom_allReduce_", "30", "2000.9"),
            ("allgatherAicpuKernel", "100", "3000"),
        ]
        header = "Type,Duration(us),Start Time(us)" if type_first else "Duration(us),Type,Start Time(us)"
        lines = [",".join(row if type_first else (row[1], row[0], row[2])) for row in rows]
        csv_path = tmp_path / "prof.csv"
        csv_path.write_text("\n".join([header, *lines]) + "\n", encoding=encoding)

        assert parse_profiling_by_type(str(csv_path)) == {
            "MatMulV2": {"total_us": 20.0, "count": 1},
            "hcom_allReduce_": {"total_us": 30.0, "count": 1},
        }

    def test_basic_counting(self, tmp_path):
        csv_path = tmp_path / "prof.csv"
        csv_path.write_text(
            "Type,Duration(us),Start Time(us),Input Shapes\n"
            'MatMulV2,50.0,1000.0,""\n'
            'MatMulV2,30.0,2000.0,""\n'
            'RmsNorm,10.0,3000.0,""\n'
        )
        from generate_op_comparison import parse_profiling_by_type

        stats = parse_profiling_by_type(str(csv_path))
        assert stats["MatMulV2"]["total_us"] == pytest.approx(80.0)
        assert stats["MatMulV2"]["count"] == 2
        assert stats["RmsNorm"]["total_us"] == pytest.approx(10.0)
        assert stats["RmsNorm"]["count"] == 1

    def test_empty_duration_cell_skips_row_without_counting(self, tmp_path):
        """空 Duration(us) 不中断解析，但也不得当成 0μs 样本计入 count。"""
        csv_path = tmp_path / "prof.csv"
        csv_path.write_text(
            "Type,Duration(us),Start Time(us),Input Shapes"
            + chr(10)
            + 'MatMulV2,2.5,1000.0,""'
            + chr(10)
            + 'Add,,1500.0,""'
            + chr(10)
            + 'hcom_allReduce_,,2000.0,""'
            + chr(10),
        )
        from generate_op_comparison import parse_profiling_by_type

        stats = parse_profiling_by_type(str(csv_path))
        assert stats["MatMulV2"]["total_us"] == pytest.approx(2.5)
        assert stats["MatMulV2"]["count"] == 1
        # 缺测行被跳过，不会以 0μs 的形式出现在统计里
        assert "Add" not in stats
        assert "hcom_allReduce_" not in stats

    def test_missing_duration_column_skips_rows(self, tmp_path):
        """整列缺失时不中断，但也不产出伪造的 0μs 样本。"""
        csv_path = tmp_path / "prof.csv"
        csv_path.write_text("Type,Start Time(us)" + chr(10) + "MatMulV2,1000.0" + chr(10))
        from generate_op_comparison import parse_profiling_by_type

        stats = parse_profiling_by_type(str(csv_path))
        assert stats == {}

    def test_non_numeric_duration_warns_and_skips_row(self, tmp_path, caplog):
        """非空但非数值的 Duration(us) 应告警并跳过该行，而不是静默归零计数。"""
        csv_path = tmp_path / "prof.csv"
        csv_path.write_text(
            "Type,Duration(us),Start Time(us)"
            + chr(10)
            + 'MatMulV2,"12.5 us",1000.0'
            + chr(10)
            + "RmsNorm,10.0,2000.0"
            + chr(10)
        )
        from generate_op_comparison import parse_profiling_by_type

        with caplog.at_level("WARNING", logger="generate_op_comparison"):
            stats = parse_profiling_by_type(str(csv_path))

        assert "MatMulV2 x1" in caplog.text
        assert "Skipped 1 row(s)" in caplog.text
        assert "MatMulV2" not in stats
        assert stats["RmsNorm"]["total_us"] == pytest.approx(10.0)

    @pytest.mark.parametrize("bad_value", ["nan", "inf", "-5"])
    def test_non_finite_or_negative_duration_skips_row(self, tmp_path, bad_value, caplog):
        """nan/inf/负数时长同样不能当成有效样本。"""
        csv_path = tmp_path / "prof.csv"
        csv_path.write_text(
            "Type,Duration(us),Start Time(us)"
            + chr(10)
            + f"MatMulV2,{bad_value},1000.0"
            + chr(10)
            + "RmsNorm,10.0,2000.0"
            + chr(10)
        )
        from generate_op_comparison import parse_profiling_by_type

        with caplog.at_level("WARNING", logger="generate_op_comparison"):
            stats = parse_profiling_by_type(str(csv_path))

        assert "MatMulV2 x1" in caplog.text
        assert "MatMulV2" not in stats
        assert stats["RmsNorm"]["count"] == 1

    def test_partially_missing_kernel_warns_once_with_skip_count(self, tmp_path, caplog):
        """同一算子部分记录缺耗时：只统计有效行，并按算子聚合告警（不逐行刷屏）。"""
        csv_path = tmp_path / "prof.csv"
        csv_path.write_text(
            "Type,Duration(us),Start Time(us)"
            + chr(10)
            + "MatMulV2,20,1000.0"
            + chr(10)
            + "MatMulV2,,2000.0"
            + chr(10)
            + "RmsNorm,10.0,3000.0"
            + chr(10)
        )
        from generate_op_comparison import parse_profiling_by_type

        with caplog.at_level("WARNING", logger="generate_op_comparison"):
            stats = parse_profiling_by_type(str(csv_path))

        # 只统计有效行：缺测行既不计次数也不按 0μs 参与均值
        assert stats["MatMulV2"]["total_us"] == pytest.approx(20.0)
        assert stats["MatMulV2"]["count"] == 1
        assert stats["RmsNorm"]["count"] == 1
        # 按算子聚合，一条告警说明缺了几行
        assert "MatMulV2 x1" in caplog.text
        assert "Skipped 1 row(s)" in caplog.text
        assert len([r for r in caplog.records if "MatMulV2 x1" in r.getMessage()]) == 1

    def test_main_in_process_marks_missing_sample_as_dash(self, tmp_path, monkeypatch, capsys):
        """CLI 入口：算子在 profiling 里没有样本时，误差列应显示 "-" 而不是 0.0%。"""
        (tmp_path / "results").mkdir()
        (tmp_path / "results" / "qwen3_prefill_m6.json").write_text('{"n_forward_passes":1}', encoding="utf-8")
        (tmp_path / "results" / "qwen3_pf_trace.json").write_text(
            json.dumps({"traceEvents": [_x_event("aten.mm", 20, kernel_type="MatMulV2", pid=0)]}),
            encoding="utf-8",
        )
        (tmp_path / "traces").mkdir()
        # 只有表头：该算子在 CSV 里没有实测样本
        (tmp_path / "traces" / "qwen3-32b_pf_4112tok.csv").write_text(
            "Type,Duration(us),Start Time(us)" + chr(10), encoding="utf-8"
        )
        out = tmp_path / "out.json"
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "generate_op_comparison.py",
                "--trace-dir",
                "traces",
                "--data-dir",
                "database",
                "--output",
                str(out),
            ],
        )
        from generate_op_comparison import main

        main()

        printed = capsys.readouterr().out
        rows = json.loads(out.read_text(encoding="utf-8"))["Qwen3 PF"]
        assert rows[0]["kernel_type"] == "MatMulV2"
        assert rows[0]["error_pct"] is None
        assert "MatMulV2" in printed
        assert "-" in printed

    def test_aicpu_skipped(self, tmp_path):
        csv_path = tmp_path / "prof.csv"
        csv_path.write_text(
            "Type,Duration(us),Start Time(us),Input Shapes\n"
            'allgatherAicpuKernel,200.0,1000.0,""\n'
            'MatMulV2,50.0,2000.0,""\n'
        )
        from generate_op_comparison import parse_profiling_by_type

        stats = parse_profiling_by_type(str(csv_path))
        assert "allgatherAicpuKernel" not in stats
        assert "MatMulV2" in stats


class TestResolveKernelType:
    def test_resolve_via_op_mapping(self):
        import yaml
        from generate_op_comparison import resolve_kernel_type

        mapping = yaml.safe_load("aten.mm: {kernel_type: MatMulV2}")
        assert resolve_kernel_type("aten.mm", mapping) == "MatMulV2"
        assert resolve_kernel_type("unknown.op", mapping) is None


class TestIsZeroCost:
    def test_zero_cost_op(self):
        import yaml
        from generate_op_comparison import is_zero_cost

        mapping = yaml.safe_load("aten.view: {zero_cost: true}\naten.add: {}")
        assert is_zero_cost("aten.view", mapping) is True
        assert is_zero_cost("aten.add", mapping) is False
        assert is_zero_cost("unknown", mapping) is False


class TestLoadOpMapping:
    def test_missing_file_returns_empty(self, tmp_path):
        from generate_op_comparison import load_op_mapping

        result = load_op_mapping(str(tmp_path / "nonexistent"))
        assert result == {}


class TestExtractTcEdgeCases:
    def test_partial_status(self, tmp_path):
        trace = _make_trace(
            tmp_path,
            [
                _x_event("aten.mm.default", 20, kernel_type="MatMulV2", source="MEASURED"),
            ],
        )
        stats = extract_tc_from_chrome_trace(trace, OP_MAPPING)
        assert "MatMulV2" in stats
        assert stats["MatMulV2"]["hit_count"] == 1

    def test_miss_only_status(self, tmp_path):
        trace = _make_trace(
            tmp_path,
            [
                _x_event("aten.add.Tensor", 5, source=""),
                _x_event("aten.add.Tensor", 3, source=""),
            ],
        )
        stats = extract_tc_from_chrome_trace(trace, OP_MAPPING)
        assert "aten.add.Tensor" in stats
        assert stats["aten.add.Tensor"]["miss_count"] == 2
        assert stats["aten.add.Tensor"]["hit_count"] == 0

    def test_non_x_events_ignored(self, tmp_path):
        trace = _make_trace(
            tmp_path,
            [
                {
                    "name": "process_name",
                    "ph": "M",
                    "pid": 1,
                    "args": {"name": "profiling"},
                },
                _x_event("aten.mm", 20, kernel_type="MatMulV2", source="MEASURED", pid=1),
            ],
        )
        stats = extract_tc_from_chrome_trace(trace, OP_MAPPING)
        assert stats["MatMulV2"]["count"] == 1


class TestBuildComparison:
    @pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
    def test_cli_csv_encoding_preserves_profiling_data(self, tmp_path, encoding):
        results = tmp_path / "results"
        results.mkdir()
        (results / "qwen3_prefill_m6.json").write_text('{"n_forward_passes":1}', encoding="utf-8")
        (results / "qwen3_pf_trace.json").write_text(
            json.dumps({"traceEvents": [_x_event("aten.mm", 20, kernel_type="MatMulV2", pid=0)]}),
            encoding="utf-8",
        )
        traces = tmp_path / "traces"
        traces.mkdir()
        (traces / "qwen3-32b_pf_4112tok.csv").write_text(
            "Type,Duration(us),Start Time(us)\nMatMulV2,20,1000\n", encoding=encoding
        )
        script = Path(__file__).resolve().parents[4] / "tools/perf_data_analysis/generate_op_comparison.py"
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run(
            [sys.executable, str(script), "--trace-dir", "traces", "--data-dir", "database", "--output", "out.json"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        rows = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["Qwen3 PF"]
        assert len(rows) == 1
        assert rows[0]["prof_per_fwd_us"] == 20.0
        assert rows[0]["prof_count"] == 1
        assert rows[0]["tc_total_us"] == 20.0
        assert rows[0]["error_pct"] == 0.0

    def test_basic(self, tmp_path):
        from generate_op_comparison import build_comparison

        m6_path = tmp_path / "m6.json"
        m6_path.write_text(json.dumps({"m6_ratio": 0.95}))

        tc_path = tmp_path / "tc.json"
        tc_path.write_text(
            json.dumps(
                {
                    "traceEvents": [
                        _x_event("aten.mm", 20, kernel_type="MatMulV2", source="MEASURED"),
                    ]
                }
            )
        )

        prof_path = tmp_path / "prof.csv"
        prof_path.write_text(
            "Type,Duration(us),Start Time(us),Input Shapes\nMatMulV2,50.0,1000.0,\"\"\nRmsNorm,10.0,2000.0,\"\"\n"
        )

        scenario = {
            "name": "test",
            "m6": str(m6_path),
            "tc_trace": str(tc_path),
            "trace_csv": str(prof_path),
        }
        rows = build_comparison(scenario, OP_MAPPING)
        assert len(rows) >= 2
        mm_row = next(r for r in rows if r["kernel_type"] == "MatMulV2")
        assert mm_row["tc_total_us"] == pytest.approx(20.0)
        assert mm_row["prof_per_fwd_us"] == pytest.approx(50.0)

    def test_kernel_without_profiling_sample_is_not_reported_as_zero_error(self, tmp_path):
        """某类 kernel 的 Duration 全部为空时，不能输出 0% 误差，应标记为无 prof 样本。"""
        from generate_op_comparison import NO_PROF_SAMPLE_STATUS, build_comparison

        m6_path = tmp_path / "m6.json"
        m6_path.write_text(json.dumps({"m6_ratio": 0.95}))
        tc_path = tmp_path / "tc.json"
        tc_path.write_text(
            json.dumps(
                {
                    "traceEvents": [
                        _x_event("aten.mm", 20, kernel_type="MatMulV2", source="MEASURED"),
                        _x_event("aten.add", 5, kernel_type="Add", source="MEASURED"),
                    ]
                }
            )
        )
        prof_path = tmp_path / "prof.csv"
        prof_path.write_text(
            "Type,Duration(us),Start Time(us)" + chr(10) + "MatMulV2,50.0,1000.0" + chr(10) + "Add,,2000.0" + chr(10)
        )
        rows = build_comparison(
            {
                "name": "test",
                "m6": str(m6_path),
                "tc_trace": str(tc_path),
                "trace_csv": str(prof_path),
            },
            OP_MAPPING,
        )
        add_row = next(r for r in rows if r["kernel_type"] == "Add")
        assert add_row["prof_count"] == 0
        assert add_row["error_pct"] is None
        assert add_row["count_error_pct"] is None
        assert add_row["status"] == NO_PROF_SAMPLE_STATUS

    def test_zero_duration_sample_is_still_a_sample(self, tmp_path):
        """显式 Duration(us)=0.0 是「测到 0」而非「未测到」：prof_count 应保留，状态不能是无 prof 样本。"""
        from generate_op_comparison import NO_PROF_SAMPLE_STATUS, build_comparison

        m6_path = tmp_path / "m6.json"
        m6_path.write_text(json.dumps({"m6_ratio": 0.95}))
        tc_path = tmp_path / "tc.json"
        tc_path.write_text(
            json.dumps(
                {
                    "traceEvents": [
                        _x_event("aten.mm", 20, kernel_type="MatMulV2", source="MEASURED"),
                    ]
                }
            )
        )
        prof_path = tmp_path / "prof.csv"
        prof_path.write_text("Type,Duration(us),Start Time(us)" + chr(10) + "MatMulV2,0.0,1000.0" + chr(10))
        rows = build_comparison(
            {
                "name": "test",
                "m6": str(m6_path),
                "tc_trace": str(tc_path),
                "trace_csv": str(prof_path),
            },
            OP_MAPPING,
        )
        row = next(r for r in rows if r["kernel_type"] == "MatMulV2")
        assert row["prof_count"] == 1
        assert row["prof_per_fwd_us"] == 0.0
        assert row["error_pct"] is None
        assert row["count_error_pct"] == pytest.approx((1 - 1) / 1 * 100)
        assert row["status"] != NO_PROF_SAMPLE_STATUS
