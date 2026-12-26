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
