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

"""Multi-device HTML reports reuse existing sweep metrics."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from serving_cast.service.device_comparison import render_comparison
from serving_cast.service.optimizer_curve_plots import _scatter_rows


@pytest.mark.parametrize("phase,latency", [("prefill", 15), ("decode", 3), ("mixed", 3)])
def test_scatter_keeps_returned_samples_and_excludes_oom(phase, latency):
    args = SimpleNamespace(enable_optimize_prefill_decode_ratio=False, disagg=phase != "mixed")
    config = SimpleNamespace(
        ttft_limits=10 if phase == "prefill" else None, tpot_limits=2 if phase == "decode" else None
    )
    frame = pd.DataFrame(
        {
            "parallel": ["TP2"] * 3,
            "concurrency": [2, 4, 8],
            "memory_left_gb": [1, -1, 1],
            "ttft": [15] * 3,
            "tpot": [3] * 3,
            "token/s": [99, 100, float("inf")],
        }
    )
    result = SimpleNamespace(get_summary_df=lambda: frame, data_config=config)
    assert list(_scatter_rows([result], args, "A")) == [
        dict(device="A", phase=phase, strategy="TP2", batch=2, latency=latency, throughput=99)
    ]


def test_scatter_ratio_reuses_decode_curve():
    frame = pd.DataFrame({"parallel_d": ["TP2"] * 2, "concurrency_d": [4, 4], "tpot_d": [8, 8]})
    args = SimpleNamespace(enable_optimize_prefill_decode_ratio=True)
    assert list(_scatter_rows([SimpleNamespace(get_summary_df=lambda: frame)], args, "B")) == [
        dict(device="B", phase="ratio", strategy="TP2", batch=4, latency=8, throughput=500)
    ]


def test_report_embeds_untrusted_text_as_data():
    injected = "</script><script>alert(1)</script>"
    html = render_comparison({"model": injected})
    assert injected not in html
    assert "__REPORT__" not in html
    assert "<script src" not in html
    assert json.loads(html.split('id="report-data">', 1)[1].split("</script>", 1)[0])["model"] == injected


def test_optimizer_line_control_preserves_sparse_samples():
    points = [
        dict(device="A", phase="decode", strategy="TP2", batch=b, latency=ms, throughput=tps)
        for b, ms, tps in [(2, 5, 400), (8, 4, 2000)]
    ]
    payload = dict(
        kind="optimizer",
        model="Qwen",
        devices=["A"],
        points=points,
        phases=["decode"],
        limits={"tpot": 5},
        command="msmodeling inference throughput-optimizer Qwen",
    )
    page = render_comparison(payload)
    assert 'type="checkbox" id="connect" checked' in page
    assert "显示连线" in page
    embedded = page.split('id="report-data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded) == payload


def test_disagg_skips_missing_config_and_bad_summary(caplog):
    args = SimpleNamespace(enable_optimize_prefill_decode_ratio=False, disagg=True)
    frame = pd.DataFrame([dict(parallel="TP1", concurrency=2, tpot=5, **{"token/s": 400, "memory_left_gb": 1})])
    config = SimpleNamespace(ttft_limits=None, tpot_limits=10)
    results = [
        SimpleNamespace(get_summary_df=lambda: frame),
        SimpleNamespace(get_summary_df=lambda: frame.drop(columns="parallel"), data_config=config),
        SimpleNamespace(get_summary_df=lambda: frame, data_config=config),
    ]
    assert list(_scatter_rows(results, args, "A")) == [
        dict(device="A", phase="decode", strategy="TP1", batch=2, latency=5, throughput=400)
    ]
    assert "Skipping scatter data for A" in caplog.text


def test_throughput_optimizer_with_blocked_html_parent_exits_one_and_reports_path(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    config = json.loads(Path("tests/assets/model_config/qwen3_dense_0_6b/config.json").read_text(encoding="utf-8"))
    (model / "config.json").write_text(json.dumps(dict(config, num_hidden_layers=1)), encoding="utf-8")
    blocked = tmp_path / "file"
    blocked.write_text("not a directory", encoding="utf-8")
    output = blocked / "report.html"
    cmd = [sys.executable, "-m", "cli.main", "inference", "throughput-optimizer", str(model)]
    cmd.extend("--device TEST_DEVICE ATLAS_950_486T_96G --num-devices 1 --tp-sizes 1 --pp-sizes 1".split())
    cmd.extend("--input-length 16 --output-length 1 --disagg --ttft-limit 200 --batch-range 1 1 --jobs 1".split())
    result = subprocess.run(
        [*cmd, "--html-file", str(output)],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    expected = f"Failed to write HTML comparison report to {output}"
    assert result.returncode == 1, f"expected exit 1, got {result.returncode}: {result.stderr}"
    assert expected in result.stderr, f"expected {expected!r}, got {result.stderr!r}"


def test_write_comparison_round_trip(tmp_path):
    from serving_cast.service.device_comparison import write_comparison

    output = tmp_path / "report" / "comparison.html"
    command = ["msmodeling", "inference", "throughput-optimizer", "model path", "--device", "A", "B", "--disagg"]
    payload = {"command": command, "points": [{"device": "A", "batch": 8, "throughput": 123.4}]}
    write_comparison(str(output), payload)
    saved = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    html = output.read_text(encoding="utf-8")
    assert saved == json.loads(html.split('id="report-data">', 1)[1].split("</script>", 1)[0])
    assert saved["points"] == payload["points"]
    assert saved["command"].splitlines() == [
        "msmodeling inference throughput-optimizer 'model path' \\",
        "  --device A B \\",
        "  --disagg",
    ]
    assert payload["command"] is command
    with pytest.raises(ValueError, match="Expected .html"):
        write_comparison(str(output.with_suffix(".txt")), payload)


@pytest.mark.parametrize("phase", ["mixed", "decode"])
def test_report_checks_both_limits_and_worst_request(phase):
    args = SimpleNamespace(
        enable_optimize_prefill_decode_ratio=False,
        disagg=phase == "decode",
        ttft_limits=10,
        tpot_limits=4,
    )
    frame = pd.DataFrame(
        {
            "parallel": ["TP1"] * 4,
            "concurrency": [1, 2, 3, 4],
            "token/s": [90] * 4,
            "memory_left_gb": [1] * 4,
            "ttft": [11, 10, 11, 10],
            "tpot": [3] * 4,
            "max_request_tpot_ms": [4, 5, float("nan"), 4],
        }
    )
    config = SimpleNamespace(ttft_limits=None, tpot_limits=4)
    rows = list(
        _scatter_rows(
            [SimpleNamespace(get_summary_df=lambda: frame, data_config=config)],
            args,
            "A",
        )
    )
    first = ["TTFT"] if phase == "mixed" else []
    assert [r["sla_failures"] for r in rows] == [first, ["TPOT"], first + ["TPOT"], []]
    assert all(r["latency"] == 3 for r in rows)
    assert "sla_failures" not in frame
