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

"""Fixed-strategy TTFT/ITL trend tests."""

from serving_cast.service.device_comparison import format_command
from cli.inference.reports.latency import BoundShare, LatencyReport, SweepPoint
from cli.inference.reports.strategy import render_strategy_html, strategy_payload
from cli.inference.reports.sweep import (
    StrategyLatencyPoint,
    StrategyLatencyReport,
    StrategySpec,
    run_strategy_comparison,
)


def test_strategy_command_is_formatted_by_option_group() -> None:
    command = format_command(
        [
            "msmodeling",
            "inference",
            "text-generate",
            "MODEL",
            "--num-queries",
            "1",
            "8",
            "--strategy",
            "tp-size=1",
            "--html-file",
            "report.html",
        ]
    )
    assert command.startswith("msmodeling inference text-generate MODEL \\\n")
    assert "  --num-queries 1 8 \\\n  --strategy tp-size=1 \\\n" in command


def test_strategy_comparison_uses_global_batch_and_two_phases(monkeypatch) -> None:
    calls = []

    def fake_phase_report(**kwargs):
        calls.append((kwargs["strategy"].name, kwargs["phase"], list(kwargs["batches_per_rank"])))
        phase = kwargs["phase"]
        return LatencyReport(
            model_id="MODEL",
            device="TEST_DEVICE",
            phase=phase,
            query_length=1 if phase == "decode" else 4096,
            context_length=4096 if phase == "decode" else 0,
            tp_size=kwargs["strategy"].tp_size,
            quantize_linear="DISABLED",
            performance_model="analytic",
            points=[
                SweepPoint(
                    batch_size=batch,
                    latency_s=batch * (0.002 if phase == "decode" else 0.010),
                    classified=BoundShare(memory_s=1),
                    components=BoundShare(memory_s=1),
                    memory_available_gb=10.0,
                )
                for batch in kwargs["batches_per_rank"]
            ],
        )

    monkeypatch.setattr("cli.inference.reports.sweep._strategy_phase_report", fake_phase_report)
    report = run_strategy_comparison(
        model_id="MODEL",
        batch_sizes=[1, 2, 4],
        input_length=4096,
        strategies=[StrategySpec("DP2", num_devices=2, dp_size=2)],
    )
    assert calls == [("DP2", "prefill", [1, 2]), ("DP2", "decode", [1, 2])]
    by_batch = {point.batch_size: point for point in report.points}
    assert by_batch[1].batch_per_dp_rank is None
    assert "not divisible" in by_batch[1].error
    assert by_batch[2].ttft_s == 0.010
    assert by_batch[2].itl_s == 0.002
    assert by_batch[4].batch_per_dp_rank == 2
    page = render_strategy_html(report)
    assert "Global Batch ÷ DP" in page
    assert "not divisible" in page
    assert ">Per-DP Batch</th>" in page


def test_mtp_itl_folds_full_decode_step_by_average_tokens(monkeypatch) -> None:
    def fake_phase_report(**kwargs):
        phase = kwargs["phase"]
        return LatencyReport(
            model_id="MODEL",
            device="TEST_DEVICE",
            phase=phase,
            query_length=3 if phase == "decode" else 4096,
            context_length=4096,
            tp_size=4,
            quantize_linear="DISABLED",
            performance_model="analytic",
            points=[
                SweepPoint(
                    batch_size=1, latency_s=0.030, classified=BoundShare(memory_s=1), components=BoundShare(memory_s=1)
                )
            ],
        )

    monkeypatch.setattr("cli.inference.reports.sweep._strategy_phase_report", fake_phase_report)
    report = run_strategy_comparison(
        model_id="MODEL",
        batch_sizes=[1],
        input_length=4096,
        strategies=[StrategySpec("TP4-MTP2", num_devices=4, tp_size=4, num_mtp_tokens=2, acceptance_length=1.5)],
    )
    point = report.points[0]
    assert point.decode_step_s == 0.030
    assert point.average_tokens_per_step == 2.5
    assert point.itl_s == 0.012
    page = render_strategy_html(report)
    assert "Decode step ms" in page
    assert "Token/step" in page


def test_strategy_report_contains_ttft_itl_curves_and_filters(monkeypatch) -> None:
    def fake_phase_report(**kwargs):
        phase = kwargs["phase"]
        return LatencyReport(
            model_id="MODEL",
            device="TEST_DEVICE",
            phase=phase,
            query_length=1,
            context_length=4096,
            tp_size=1,
            quantize_linear="DISABLED",
            performance_model="analytic",
            points=[
                SweepPoint(
                    batch_size=batch,
                    latency_s=0.001 * batch,
                    classified=BoundShare(memory_s=1),
                    components=BoundShare(memory_s=1),
                )
                for batch in kwargs["batches_per_rank"]
            ],
        )

    monkeypatch.setattr("cli.inference.reports.sweep._strategy_phase_report", fake_phase_report)
    report = run_strategy_comparison(
        model_id="MODEL",
        batch_sizes=[1, 2],
        input_length=4096,
        strategies=[StrategySpec("TP1"), StrategySpec("TP2", num_devices=2, tp_size=2)],
        command="msmodeling inference text-generate MODEL --strategy tp=1",
    )
    page = render_strategy_html(report)
    payload = strategy_payload(report)
    assert page.count("<svg") == 1
    assert "Prefill · TTFT" in page and "Decode · ITL" in page
    assert "id='metric-y'" in page and "id='best'" in page
    assert "id='as-table'" in page and "id='lines'" in page
    assert page.count("class='strategy-filters'") == 1
    assert "<script src" not in page
    assert "data-strategy='TP1'" in page
    assert "data-strategy='TP2'" in page
    assert payload["batch_scope"] == "global"
    assert payload["points"][0]["ttft_ms"] == 1.0
    assert "id='copy-command'" in page
    assert "<details class='command-block' open>" in page
    assert page.index("id='command-text'") < page.index("id='phases'")
    assert "--strategy tp=1" in page
    assert payload["command"].startswith("msmodeling inference text-generate")
    assert "text-generate" in page
    assert '"PingFang SC"' in page
    assert "Token/step" not in page
    assert "Decode step ms" not in page
    assert ">Per-DP Batch</th>" not in page
    assert "id='metric-x'" in page and "E2E Normalized Interactivity" in page
    assert "<details class='strategy-details'>" in page
    assert page.count("scope='colgroup'") == 2
    assert page.count("scope='row'") == len(report.batch_sizes)
    assert "Prefill 阶段从请求开始到首个 Token" in page


def test_strategy_report_marks_sla_timeout_region(monkeypatch) -> None:
    def fake_phase_report(**kwargs):
        phase = kwargs["phase"]
        latency = 0.080 if phase == "decode" else 12.0
        return LatencyReport(
            model_id="MODEL",
            device="TEST_DEVICE",
            phase=phase,
            query_length=1,
            context_length=4096,
            tp_size=1,
            quantize_linear="DISABLED",
            performance_model="analytic",
            points=[
                SweepPoint(
                    batch_size=1,
                    latency_s=latency,
                    classified=BoundShare(memory_s=1),
                    components=BoundShare(memory_s=1),
                )
            ],
        )

    monkeypatch.setattr("cli.inference.reports.sweep._strategy_phase_report", fake_phase_report)
    report = run_strategy_comparison(
        model_id="MODEL",
        batch_sizes=[1],
        input_length=4096,
        strategies=[StrategySpec("TP1")],
        ttft_sla_ms=10000,
        itl_sla_ms=50,
    )
    page = render_strategy_html(report)
    assert "sla-timeout-region" in page and "id='extent'" in page
    assert report.ttft_sla_ms == 10000 and report.itl_sla_ms == 50
    assert page.count("<svg") == 1
    assert "TTFT 超时" in page
    assert "ITL 超时" in page


def test_metrics_can_select_prefill_or_decode_only(monkeypatch) -> None:
    calls = []

    def fake_phase_report(**kwargs):
        calls.append(kwargs["phase"])
        return LatencyReport(
            model_id="MODEL",
            device="TEST_DEVICE",
            phase=kwargs["phase"],
            query_length=1,
            context_length=4096,
            tp_size=1,
            quantize_linear="DISABLED",
            performance_model="analytic",
            points=[
                SweepPoint(
                    batch_size=1, latency_s=0.01, classified=BoundShare(memory_s=1), components=BoundShare(memory_s=1)
                )
            ],
        )

    monkeypatch.setattr("cli.inference.reports.sweep._strategy_phase_report", fake_phase_report)
    report = run_strategy_comparison(
        model_id="MODEL",
        batch_sizes=[1],
        input_length=4096,
        strategies=[StrategySpec("TP1")],
        metrics=["ttft"],
    )
    page = render_strategy_html(report)
    assert calls == ["prefill"]
    assert page.count("<svg") == 1
    assert "Prefill · TTFT" in page
    assert "Decode · ITL" not in page
    assert "id='metric-x'" in page
    assert ">ITL</th>" not in page


def test_large_strategy_table_collapses_and_keeps_every_latency() -> None:
    batches = list(range(1, 9))
    specs = [StrategySpec(f"TP{i}", num_devices=i, tp_size=i) for i in (1, 2, 4, 8)]
    points = [
        StrategyLatencyPoint(spec.name, b, b, ttft_s=0.1, itl_s=0.002, decode_oom=(b == 8))
        for b in batches
        for spec in specs
    ]
    report = StrategyLatencyReport("MODEL", "TEST_DEVICE", 4096, batches, specs, points)
    page = render_strategy_html(report)
    assert "<details class='strategy-details'>" in page
    table = page.split("<table class='strategy-matrix'", 1)[1].split("</table>", 1)[0]
    assert table.count("scope='row'") == len(batches)
    assert table.count("scope='colgroup'") == len(specs)
    assert table.count(">100.000</td>") == len(points)
    assert table.count(">2.000") == len(points)
    assert table.count("<small class='bad'>OOM</small>") == len(specs)


def test_strategy_export_from_inline_and_file(monkeypatch, tmp_path):
    import argparse
    import json
    import pytest

    from cli.inference.reports import comparison

    source = tmp_path / "strategies.json"
    source.write_text('[{"tp": 2, "ep": 2}]', encoding="utf-8")
    output = tmp_path / "nested" / "report.html"
    args = argparse.Namespace(
        strategy=["tp=1"],
        strategy_file=str(source),
        device=["TEST_DEVICE"],
        model_id="model",
        num_queries=[1],
        input_length=128,
        quantize_linear="DISABLED",
        performance_model="analytic",
        num_hidden_layers=1,
        ttft_sla_ms=None,
        itl_sla_ms=None,
        metrics="ttft,itl",
        output=str(output),
    )

    def collect(**options):
        options.pop("num_hidden_layers")
        return StrategyLatencyReport(points=[], **options)

    monkeypatch.setattr(comparison, "run_strategy_comparison", collect)
    assert comparison.run_strategy_report(args, "example", argparse.ArgumentParser()) == 0
    data = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert [s["tp_size"] for s in data["strategies"]] == [1, 2]
    assert "TP2" in output.read_text(encoding="utf-8")

    args.output = str(source / "blocked.html")
    with pytest.raises(SystemExit) as error:
        comparison.run_strategy_report(args, "example", argparse.ArgumentParser())
    assert error.value.code == 2
    args.output = str(output)
    args.device = ["A", "B"]
    monkeypatch.setattr(comparison, "check_device_targets", lambda targets, logger: targets.device)
    assert comparison.run_strategy_report(args, "example", argparse.ArgumentParser()) == 0
    assert json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))["devices"] == args.device
    for name, content in [("bad.json", "[null]"), ("bad.yaml", "strategies: [")]:
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        args.strategy_file = str(path)
        with pytest.raises(SystemExit) as error:
            comparison.run_strategy_report(args, "example", argparse.ArgumentParser())
        assert error.value.code == 2


def test_no_per_rank_batch_omits_command():
    report = run_strategy_comparison(
        model_id="MODEL", input_length=128, batch_sizes=[1], strategies=[StrategySpec("DP2", num_devices=2, dp_size=2)]
    )
    assert "not divisible" in report.points[0].error
    assert "--num-queries" not in render_strategy_html(report)
