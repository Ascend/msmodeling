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

"""Latency trend aggregation and HTML report."""

from __future__ import annotations


from tensor_cast.performance_model.bound_analyzer import COMPUTE_BOUND_MMA, MEMORY_BOUND

from cli.inference.reports.latency import (
    BoundShare,
    LatencyReport,
    OperatorSample,
    SweepPoint,
    render_html,
    report_from_payload,
    report_payload,
)


def _sample(name: str, latency_s: float, memory_s: float, mma_s: float) -> OperatorSample:
    return OperatorSample(name, latency_s, 2, BoundShare(memory_s=memory_s, mma_s=mma_s))


def _point(batch: int, memory_s: float, mma_s: float) -> SweepPoint:
    share = BoundShare(memory_s=memory_s, mma_s=mma_s)
    return SweepPoint(
        batch_size=batch,
        latency_s=memory_s + mma_s,
        classified=share,
        components=share,
        operators=(
            _sample("aten.mm", mma_s, 0.0, mma_s),
            _sample("aten.add", memory_s, memory_s, 0.0),
        ),
    )


def _report() -> LatencyReport:
    return LatencyReport(
        model_id="Qwen/Qwen3-0.6B",
        device="TEST_DEVICE",
        phase="decode",
        query_length=1,
        context_length=4096,
        tp_size=1,
        quantize_linear="DISABLED",
        performance_model="analytic",
        points=[_point(1, 0.004, 0.001), _point(8, 0.001, 0.006)],
        top_k=10,
    )


def test_network_chart_keeps_oom_points_and_single_boundary():
    from cli.inference.reports.latency import _latency_chart

    chart = _latency_chart(
        "A<B",
        [1, 2, 4],
        [1.2, 2.5, 4.7],
        [MEMORY_BOUND] * 3,
        width=960,
        height=400,
        oom=[False, True, True],
        available_gb=[2.0, -0.5, -1.0],
    )
    assert chart.count("oom-point") == 2
    assert chart.count("first-oom-label") == chart.count("oom-boundary") == 1
    assert "可用显存 -0.50 GB" in chart
    assert "A&lt;B" in chart
    assert "oom-boundary" not in _latency_chart("单点", [1], [0], [MEMORY_BOUND], width=960, height=400)
    assert "没有数据" in _latency_chart("空", [], [], [], width=960, height=400)


def test_network_table_tracks_only_valid_bound_changes():
    from cli.inference.reports.latency import _legend, _network_table

    report = _report()
    failed = _point(2, 0, 0)
    failed.oom = True
    failed.memory_available_gb = -1.25
    report.points[1:1] = [failed, _point(4, 1, 0)]
    table = _network_table(report)
    assert table.count("切换") == 1
    assert "OOM" in table and "-1.25" in table
    assert "访存" in _legend()


def test_network_table_uses_the_same_breakdown_as_dominant_bound():
    from cli.inference.reports.latency import _network_table

    report = _report()
    current, legacy = report.points
    current.classified = BoundShare(communication_s=0.020)
    current.components = BoundShare(memory_s=0.003, mma_s=0.005, gp_s=0.002)
    legacy.classified = BoundShare(memory_s=0.009, communication_s=0.001)
    legacy.components = BoundShare()

    table = _network_table(report)
    assert current.bound == COMPUTE_BOUND_MMA
    assert "<td>30.0%</td><td>0.0%</td><td>50.0%</td><td>20.0%</td>" in table
    assert legacy.bound == MEMORY_BOUND
    assert "<td>90.0%</td><td>10.0%</td><td>0.0%</td><td>0.0%</td>" in table
    assert table.count("切换") == 1


def test_operator_chart_retains_singletons_and_escapes_names():
    from cli.inference.reports.latency import _top_latency_table, _top_trend_chart

    report = _report()
    sample = _sample("aten.mm.default [B, <8>]", 0.003, 0.003, 0)
    report.points[0].operators += (sample,)
    chart = _top_trend_chart(report)
    table = _top_latency_table(report)
    assert chart.count("class='op-series'") == table.count("class='op-row'") == 3
    assert chart.count("class='dot'") == 5
    for fragment in (chart, table):
        assert "&lt;8&gt;" in fragment and "<8>" not in fragment
        assert "shape 1" in fragment and "shape 2" in fragment
    assert "120.0%" in table
    report.points = []
    assert "没有算子数据" in _top_trend_chart(report)


def test_frontier_is_self_contained():
    from cli.inference.reports.frontier import FRONTIER_PANEL, FRONTIER_SCRIPT, FRONTIER_STYLE

    assert 'id="pf-plot"' in FRONTIER_PANEL
    assert "#frontier" in FRONTIER_STYLE
    assert 'getElementById("report-data")' in FRONTIER_SCRIPT
    assert "https://" not in FRONTIER_PANEL + FRONTIER_STYLE + FRONTIER_SCRIPT


def test_report_round_trip_preserves_overlapping_components_and_top_k():
    import json

    from cli.inference.reports.latency import report_from_payload, report_payload

    report = _report()
    report.top_k = 1
    point = report.points[0]
    point.classified = BoundShare(memory_s=0.006)
    point.components = BoundShare(memory_s=0.007, mma_s=0.003)
    sample = point.operators[1]
    sample.name = "aten.add [B, 4]"
    sample.input_shapes = "[B, 4]"
    sample.op_name = "aten.add"
    sample.share = BoundShare(memory_s=0.009, mma_s=0.002)
    data = json.loads(json.dumps(report_payload(report)))
    assert len(data["top_operators"]) > report.top_k
    restored = report_from_payload(data)
    assert restored == report
    assert report_payload(restored) == data


def test_legacy_report_uses_total_operator_latency():
    from cli.inference.reports.latency import report_from_payload, report_payload

    data = report_payload(_report())
    del data["top_k"]
    sample = data["points"][0]["operators"][0]
    del sample["components_s"], sample["op_name"]
    sample.update(name="aten.mm [B, 4]", input_shapes="[B, 4]")
    restored = report_from_payload(data)
    op = restored.points[0].operators[0]
    assert op.op_name == "aten.mm"
    assert op.input_shapes == "[B, 4]"
    assert op.calls == 2
    assert op.share.total_s() == op.total_s
    assert restored.top_k == len(data["top_operators"])


def test_matmul_and_grouped_curves_follow_weight_across_batches():
    from cli.inference.reports.latency import canonical_input_shapes

    report = _report()
    for point in report.points:
        batch = point.batch_size
        mm = canonical_input_shapes(f"[{batch}, 4], [4, 8]", batch, "aten.mm")
        assert mm == "[B, 4], [4, 8]"
        addmm = canonical_input_shapes(f"[8], [{batch}, 8], [8, 8]", batch, "aten.addmm.default")
        assert addmm == "[8], [B, 8], [8, 8]"
        shapes = f"{batch}x[{batch}, 4], {batch}x[4, 8]"
        point.operators = (
            OperatorSample("aten.mm", 0.001, 1, BoundShare(), f"[{batch}, 4], [4, 8]", "aten.mm"),
            OperatorSample("grouped", 0.002, 1, BoundShare(), shapes, "grouped"),
            OperatorSample("aten.mm", 0.003, 1, BoundShare(), f"[{batch}, 4], [4, 16]", "aten.mm"),
        )
    assert set(report.top_operators()) == {
        "aten.mm [B, 4], [4, 8]",
        "aten.mm [B, 4], [4, 16]",
        "grouped nx[tokens, 4], nx[4, 8]",
    }


def test_bound_follows_is_compute_bound() -> None:
    tied = BoundShare(memory_s=0.004, mma_s=0.004, communication_s=0.010)
    compute = BoundShare(memory_s=0.004, mma_s=0.005, communication_s=0.020)
    gp = BoundShare(memory_s=0.001, mma_s=0.002, gp_s=0.003)

    assert tied.dominant() == MEMORY_BOUND
    assert compute.dominant() == COMPUTE_BOUND_MMA
    assert gp.dominant() == COMPUTE_BOUND_MMA
    point = SweepPoint(
        batch_size=1,
        latency_s=0.029,
        classified=BoundShare(communication_s=0.020),
        components=compute,
    )
    assert point.bound == COMPUTE_BOUND_MMA


def test_network_bound_switches_from_memory_to_compute() -> None:
    report = _report()

    assert report.points[0].bound == MEMORY_BOUND
    assert report.points[1].bound == COMPUTE_BOUND_MMA
    transitions = report.network_transitions()
    assert len(transitions) == 1
    assert transitions[0].batch_size == 8
    assert transitions[0].previous == MEMORY_BOUND
    assert transitions[0].current == COMPUTE_BOUND_MMA
    assert report.top_operators() == ["aten.mm", "aten.add"]


def test_operator_selection_keeps_ten_percent_share_or_top_ten() -> None:
    def point(values: tuple[tuple[str, float], ...]) -> SweepPoint:
        operators = tuple(OperatorSample(name, latency, 1, BoundShare(memory_s=latency)) for name, latency in values)
        return SweepPoint(
            batch_size=1,
            latency_s=1.0,
            classified=BoundShare(memory_s=1.0),
            components=BoundShare(memory_s=1.0),
            operators=operators,
        )

    report = _report()
    report.points = [point(tuple((f"op{index}", 0.10) for index in range(12)))]
    assert len(report.top_operators()) == 12

    mixed = (("a", 0.20), ("b", 0.20), ("c", 0.20)) + tuple((f"t{index}", 0.01) for index in range(10))
    report.points = [point(mixed)]
    selected = report.top_operators()
    assert selected[:3] == ["a", "b", "c"]
    assert len(selected) == 10

    # A shape can be 10% of a small batch and still sit outside the total ranking.
    report.points = [
        point((("heavy", 0.50),) + tuple((f"t{index}", 0.04) for index in range(12))),
        SweepPoint(
            batch_size=2,
            latency_s=0.10,
            classified=BoundShare(memory_s=0.10),
            components=BoundShare(memory_s=0.10),
            operators=(OperatorSample("spike", 0.02, 1, BoundShare(memory_s=0.02)),),
        ),
    ]
    selected = report.top_operators()
    assert "spike" in selected
    assert len(selected) >= 10


def test_html_includes_full_operator_shape():
    report = _report()
    report.points[0].operators = (_sample("aten.add [8, 4]", 0.009, 0.009, 0),)
    assert "aten.add [8, 4]" in render_html(report)


def test_network_chart_marks_out_of_memory() -> None:
    report = _report()
    report.points.append(_point(16, 0.002, 0.002))
    report.points[-1].oom = True
    report.points[-1].memory_available_gb = -1.5

    page = render_html(report)

    assert "class='oom-region'" in page
    assert "class='oom-boundary'" in page
    assert "class='point network-point oom-point'" in page
    assert "class='oom first-oom-label'>OOM</text>" in page
    assert "batch 16 显存不足" in page
    assert "可用显存 -1.50 GB" in page


def test_frontier_preserves_device_count_and_speculative_step_metadata() -> None:
    report = _report()
    original = report_payload(report)
    assert report_from_payload(original).num_devices is None
    report.num_devices = 8
    report.average_tokens_per_step = 2.5
    payload = report_payload(report)
    assert payload["points"] == original["points"]
    restored = report_from_payload(payload)
    assert restored.num_devices == 8
    assert restored.average_tokens_per_step == 2.5
    page = render_html(restored)
    assert page.index('id="frontier"') < page.index("id='network-readout'")
    assert 'id="pf-x"' in page and 'id="pf-y"' in page
    assert "<script src" not in page


def test_html_marks_the_bound_change_and_top_operators() -> None:
    page = render_html(_report())

    assert "从 batch 8 起转为计算 compute" in page
    assert "算子时延" in page
    assert "id='op-tags'" in page
    assert "data-op='*'" in page
    assert "data-op='aten.mm'" in page
    assert "id='point-readout'" in page
    assert "class='point'" in page
    assert "占整网" in page
    assert "id='download-report'" in page
    report = _report()
    report.command = "msmodeling inference text-generate MODEL \\\n  --num-queries 1 2 4 8"
    page_with_command = render_html(report)
    assert "id='copy-command'" in page_with_command
    assert "id='command-text'" in page_with_command
    assert "--num-queries 1 2 4 8" in page_with_command
    assert page.count("<polyline") >= 2
    assert "<strong>横轴</strong> Batch size" in page
    assert "<strong>纵轴</strong> 算子 analytic avg（ms）" in page
    assert "aten.mm" in page
    assert "memory →" not in page or "访存 memory → 计算 compute" in page
    assert "Qwen/Qwen3-0.6B" in page


def test_text_generate_command_groups_each_flag() -> None:
    from cli.inference.text_generate import format_text_generate_command

    command = format_text_generate_command(
        [
            "MODEL",
            "--num-queries",
            "1",
            "2",
            "4",
            "8",
            "--query-length",
            "1",
            "--context-length",
            "4096",
            "--decode",
            "--device",
            "TEST_DEVICE",
            "--dump-op-bound-results",
            "--html-file",
            "latency-trend.html",
            "--html-port",
            "8771",
        ]
    )

    assert command.splitlines() == [
        "msmodeling inference text-generate MODEL \\",
        "  --num-queries 1 2 4 8 \\",
        "  --query-length 1 \\",
        "  --context-length 4096 \\",
        "  --decode \\",
        "  --device TEST_DEVICE \\",
        "  --dump-op-bound-results \\",
        "  --html-file latency-trend.html \\",
        "  --html-port 8771",
    ]


def test_output_paths_stay_unchanged_for_one_batch() -> None:
    from cli.inference.text_generate import _scoped_output_path

    assert _scoped_output_path("trace.json", 4, False) == "trace.json"
    assert _scoped_output_path(None, 4, True) is None
    assert _scoped_output_path("", 4, True) == ""
    assert _scoped_output_path("trace.json", 4, True) == "trace.batch4.json"
    assert _scoped_output_path("dir/metrics.json", 32, True) == "dir/metrics.batch32.json"


def test_html_server_binds_localhost_and_serves_the_file(tmp_path) -> None:
    import threading
    import urllib.request

    from cli.inference.text_generate import _html_server

    page = tmp_path / "report.html"
    page.write_text("latency-report", encoding="utf-8")
    httpd = _html_server(tmp_path, "127.0.0.1", 0)
    host, port = httpd.server_address[:2]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        assert host == "127.0.0.1"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/report.html", timeout=5) as response:
            assert response.read() == b"latency-report"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_aggregate_runtime_shapes_and_components():
    from types import SimpleNamespace

    import torch

    from cli.inference.reports.latency import aggregate_operators
    from tensor_cast.performance_model.base import PerformanceModel

    def event(name, *args):
        result = PerformanceModel.Result(0.002, {"memory_access_time_s": 0.002})
        info = SimpleNamespace(func=name, args=args)
        return SimpleNamespace(perf_results={"analytic": result}, op_invoke_info=info)

    cache = torch.empty(8, 2, 1, 4)
    attention = event("attention", torch.empty(6, 4), cache, cache, torch.empty(3))
    experts = event("grouped", [torch.empty(2, 4), torch.empty(3, 4)])
    samples = aggregate_operators([attention, experts, attention], "analytic", batch_size=2)
    assert len(samples) == 2
    first, second = samples[0], samples[1]
    assert first.input_shapes == "[B*3, 4], [cache, 2, 1, 4], [cache, 2, 1, 4], [B]"
    assert first.calls == 2
    assert first.latency_s == 0.002
    assert first.share == BoundShare.from_mapping({MEMORY_BOUND: 0.004})
    assert second.input_shapes == "2x[tokens, 4]"
    assert second.calls == 1


def test_preview_reports_bound_port_and_closes_on_interrupt(monkeypatch, tmp_path, capsys):
    from unittest.mock import Mock

    from cli.inference import text_generate

    server = Mock(server_address=("0.0.0.0", 8123))
    server.serve_forever.side_effect = KeyboardInterrupt
    factory = Mock(return_value=server)
    monkeypatch.setattr(text_generate, "_html_server", factory)
    text_generate._serve_html_directory(tmp_path, "0.0.0.0", 0, "report.html")
    factory.assert_called_once_with(tmp_path, "0.0.0.0", 0)
    server.serve_forever.assert_called_once_with()
    server.server_close.assert_called_once_with()
    output = capsys.readouterr().out
    assert "http://localhost:8123/report.html" in output
    assert "Stopped HTML server" in output


def test_network_summary_skips_oom_without_dropping_samples():
    from cli.inference.reports.latency import report_payload

    report = _report()
    failed = _point(8, 0, 0)
    failed.oom = True
    report.points = [_point(4, 1, 0), failed, _point(16, 1, 0)]
    data = report_payload(report)
    assert data["points"][1]["oom"]
    assert data["transitions"] == []
    report.points = [failed, report.points[-1]]
    assert report_payload(report)["network_summary"] == data["network_summary"]
    report.points = [failed]
    assert report_payload(report)["transitions"] == []
