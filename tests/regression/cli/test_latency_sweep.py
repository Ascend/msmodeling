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

"""Exercise batch collection without importing the HTML page or its CLI entry point."""

from types import SimpleNamespace

import pytest

from tensor_cast.performance_model.base import PerformanceModel
from tensor_cast.performance_model.bound_analyzer import COMPUTE_BOUND_MMA, MEMORY_BOUND

from cli.inference.reports.latency import LatencyReport
from cli.inference.reports.strategy import _strategy_filters, _table, comparison_payload
from cli.inference.reports.sweep import StrategySpec, point_from_runtime, run_strategy_comparison, sweep_loaded_runner
from cli.registry import validators


def test_same_shape_uses_analytic_average() -> None:
    import torch

    slow = PerformanceModel.Result(0.004, {"memory_access_time_s": 0.004})
    fast = PerformanceModel.Result(0.002, {"memory_access_time_s": 0.002})
    other = PerformanceModel.Result(0.009, {"memory_access_time_s": 0.009})
    narrow = torch.empty(2, 4)
    wide = torch.empty(8, 4)
    events = [
        SimpleNamespace(
            is_spill=False,
            perf_results={"analytic": slow},
            op_invoke_info=SimpleNamespace(func="aten.add", args=(narrow,)),
        ),
        SimpleNamespace(
            is_spill=False,
            perf_results={"analytic": fast},
            op_invoke_info=SimpleNamespace(func="aten.add", args=(narrow,)),
        ),
        SimpleNamespace(
            is_spill=False,
            perf_results={"analytic": other},
            op_invoke_info=SimpleNamespace(func="aten.add", args=(wide,)),
        ),
    ]

    point = point_from_runtime(4, 0.015, {}, events, "analytic")

    by_shape = {sample.input_shapes: sample for sample in point.operators}
    assert by_shape["[2, 4]"].latency_s == 0.003
    assert by_shape["[2, 4]"].calls == 2
    assert by_shape["[8, 4]"].latency_s == 0.009
    assert by_shape["[8, 4]"].calls == 1
    assert by_shape["[8, 4]"].name == "aten.add [8, 4]"


def test_batch_dimension_keeps_one_operator_series() -> None:
    import torch

    result = PerformanceModel.Result(0.002, {"memory_access_time_s": 0.002})
    points = []
    for batch in (2, 8):
        tensor = torch.empty(batch, 4)
        points.append(
            point_from_runtime(
                batch,
                0.002,
                {},
                [
                    SimpleNamespace(
                        is_spill=False,
                        perf_results={"analytic": result},
                        op_invoke_info=SimpleNamespace(func="aten.add", args=(tensor,)),
                    )
                ],
                "analytic",
            )
        )

    assert points[0].operators[0].name == "aten.add [B, 4]"
    assert points[1].operators[0].name == "aten.add [B, 4]"
    assert points[0].operators[0].latency_s == 0.002


def _attention_events(batch: int, blocks: int, max_blocks: int, query_tokens: int | None = None):
    import torch

    tokens = batch if query_tokens is None else query_tokens
    result = PerformanceModel.Result(0.004, {"memory_access_time_s": 0.004})
    args = (
        torch.empty(tokens, 2048),
        torch.empty(blocks, 128, 8, 128),
        torch.empty(blocks, 128, 8, 128),
        torch.empty(batch, max_blocks),
        torch.empty(batch + 1),
        torch.empty(batch),
        torch.empty(batch),
    )
    return [
        SimpleNamespace(
            is_spill=False,
            perf_results={"analytic": result},
            op_invoke_info=SimpleNamespace(func="tensor_cast.attention.default", args=args),
        )
    ]


def test_attention_cache_capacity_stays_one_shape() -> None:
    short = point_from_runtime(16, 0.02, {}, _attention_events(16, 513, 33), "analytic")
    long = point_from_runtime(128, 0.08, {}, _attention_events(128, 4098, 33), "analytic")
    other_seq = point_from_runtime(16, 0.02, {}, _attention_events(16, 1026, 65), "analytic")
    prefill_small = point_from_runtime(4, 0.02, {}, _attention_events(4, 17, 4, query_tokens=4 * 512), "analytic")
    prefill_large = point_from_runtime(16, 0.04, {}, _attention_events(16, 65, 4, query_tokens=16 * 512), "analytic")

    expected = (
        "tensor_cast.attention.default [B, 2048], [cache, 128, 8, 128], [cache, 128, 8, 128], [B, 33], [B], [B], [B]"
    )
    assert short.operators[0].name == expected
    assert long.operators[0].name == expected
    assert "[B, 65]" in other_seq.operators[0].name
    assert prefill_small.operators[0].name == prefill_large.operators[0].name
    assert "[B*512, 2048]" in prefill_small.operators[0].name


def _matmul_events(batch: int, rows: int, weight: tuple[int, int]):
    import torch

    result = PerformanceModel.Result(0.004, {"mma_ops_time_s": 0.004, "compute_time_s": 0.004})
    activation = torch.empty(rows, weight[0])
    matrix = torch.empty(*weight)
    return [
        SimpleNamespace(
            is_spill=False,
            perf_results={"analytic": result},
            op_invoke_info=SimpleNamespace(func="aten.mm.default", args=(activation, matrix)),
        )
    ]


def test_prefill_matmul_keeps_one_curve_per_weight() -> None:
    small = point_from_runtime(4, 0.02, {}, _matmul_events(4, 4 * 512, (5120, 25600)), "analytic")
    large = point_from_runtime(32, 0.08, {}, _matmul_events(32, 32 * 512, (5120, 25600)), "analytic")
    other = point_from_runtime(32, 0.08, {}, _matmul_events(32, 32 * 512, (5120, 8192)), "analytic")
    decode = point_from_runtime(32, 0.02, {}, _matmul_events(32, 32, (1024, 3072)), "analytic")

    expected = "aten.mm.default [B*512, 5120], [5120, 25600]"
    assert small.operators[0].name == expected
    assert large.operators[0].name == expected
    assert other.operators[0].name == "aten.mm.default [B*512, 5120], [5120, 8192]"
    assert decode.operators[0].name == "aten.mm.default [B, 1024], [1024, 3072]"


def test_routed_matmul_merges_by_weight_for_any_model() -> None:
    routed = [
        point_from_runtime(1, 0.01, {}, _matmul_events(1, 1, (2048, 768)), "analytic"),
        point_from_runtime(8, 0.02, {}, _matmul_events(8, 1, (2048, 768)), "analytic"),
        point_from_runtime(128, 0.08, {}, _matmul_events(128, 8, (2048, 768)), "analytic"),
    ]
    dense = [
        point_from_runtime(8, 0.01, {}, _matmul_events(8, 8, (1024, 3072)), "analytic"),
        point_from_runtime(32, 0.04, {}, _matmul_events(32, 32, (1024, 3072)), "analytic"),
    ]
    other = point_from_runtime(128, 0.08, {}, _matmul_events(128, 8, (768, 2048)), "analytic")
    routed[-1].operators = (*routed[-1].operators, *other.operators)

    routed_report = LatencyReport(
        model_id="moe",
        device="TEST_DEVICE",
        phase="decode",
        query_length=1,
        context_length=4096,
        tp_size=1,
        quantize_linear="DISABLED",
        performance_model="analytic",
        points=routed,
    )
    dense_report = LatencyReport(
        model_id="dense",
        device="TEST_DEVICE",
        phase="decode",
        query_length=1,
        context_length=4096,
        tp_size=1,
        quantize_linear="DISABLED",
        performance_model="analytic",
        points=dense,
    )

    routed_name = "aten.mm.default [tokens, 2048], [2048, 768]"
    down_name = "aten.mm.default [tokens, 768], [768, 2048]"
    assert routed_name in routed_report.top_operators()
    assert down_name in routed_report.top_operators()
    assert {sample.name for point in routed for sample in point.operators} == {routed_name, down_name}
    assert dense_report.top_operators() == ["aten.mm.default [B, 1024], [1024, 3072]"]


def test_point_from_runtime_sums_operator_components() -> None:
    memory = PerformanceModel.Result(0.002, {"memory_access_time_s": 0.002})
    compute = PerformanceModel.Result(0.005, {"mma_ops_time_s": 0.005, "compute_time_s": 0.005})
    events = [
        SimpleNamespace(
            is_spill=False,
            perf_results={"analytic": memory},
            op_invoke_info=SimpleNamespace(func="aten.add"),
        ),
        SimpleNamespace(
            is_spill=False,
            perf_results={"analytic": compute},
            op_invoke_info=SimpleNamespace(func="aten.mm"),
        ),
        SimpleNamespace(
            is_spill=True,
            perf_results={"analytic": compute},
            op_invoke_info=SimpleNamespace(func="spill"),
        ),
    ]

    point = point_from_runtime(
        4,
        0.006,
        {"analytic_OpBound": {MEMORY_BOUND: 0.002, COMPUTE_BOUND_MMA: 0.005}},
        events,
        "analytic",
    )

    assert point.bound == COMPUTE_BOUND_MMA
    assert [sample.name for sample in point.operators] == ["aten.mm", "aten.add"]
    assert point.operators[0].calls == 1
    assert point.operators[0].bound == COMPUTE_BOUND_MMA


def test_sweep_propagates_failures_without_mutating_input() -> None:
    class FailingRunner:
        request_info_default = None

        def run_inference(self, **_kwargs):
            raise RuntimeError("operator failed")

    user_input = SimpleNamespace(num_queries=3, chrome_trace=None, get_request_info=lambda: object())
    with pytest.raises(RuntimeError, match="operator failed"):
        sweep_loaded_runner(FailingRunner(), user_input, [1, 8])
    assert user_input.num_queries == 3


def test_global_batches_mtp_and_report_units(monkeypatch):
    from tensor_cast.core import model_runner

    built = []
    batches = []

    class Runner:
        request_info_default = None

        def __init__(self, config):
            built.append((config.decode, config.query_len, config.context_length, config.dp_size))
            self.decode = config.decode

        def run_inference(self, *, runtime_observer, **_kwargs):
            batches.append(self.request_info_default[0].concurrency)
            runtime_observer(SimpleNamespace(event_list=[]))
            return SimpleNamespace(
                perf_model_name="analytic",
                execution_time_s={"analytic": 0.006 if self.decode else 0.1},
                breakdowns={},
                device_memory_available_gb=-1 if self.decode else 2,
            )

    monkeypatch.setattr(model_runner, "ModelRunner", Runner)
    spec = StrategySpec("DP<2>", num_devices=2, dp_size=2, num_mtp_tokens=3, acceptance_length=2)
    report = run_strategy_comparison(
        model_id="tests/assets/model_config/qwen3_dense_0_6b",
        input_length=128,
        batch_sizes=[1, 4, 8],
        strategies=[spec],
        ttft_sla_ms=90,
        itl_sla_ms=2,
    )
    assert batches == [2, 4, 2, 4]
    assert built == [(False, 128, 0, 2), (True, 4, 128, 2)]
    assert [p.batch_per_dp_rank for p in report.points] == [None, 2, 4]
    assert "not divisible" in report.points[0].error
    payload = comparison_payload([report])
    assert [p["latency"] for p in payload["points"]] == [None, None, 100, 2, 100, 2]
    assert payload["points"][1]["tokens"] is None
    assert payload["points"][3]["tokens"] == 3
    assert payload["points"][3]["step"] == 6
    assert payload["points"][3]["oom"]
    assert payload["reports"][0]["points"][1]["itl_ms"] == 2
    table = _table(report)
    assert "TTFT 超时" in table and "ITL 超时" not in table
    report.points[1].itl_s = report.points[1].decode_step_s = None
    report.points[1].average_tokens_per_step = 1.0
    report.points[1].error = "decode failed"
    assert ">1.00</td>" not in _table(report)
    assert "OOM" in table and "DP&lt;2&gt;" in _strategy_filters(report)


def test_batch_and_strategy_validation():
    params = {"strategy": ["tp=1"], "num-queries": [1, 4], "html-file": "out.html"}
    assert validators.strategy_report(params) is None
    assert validators.text_generate_batch_report(params) is None
    assert ".html" in validators.html_output_path("out.json")
    assert "--html-file" in validators.text_generate_batch_report({"num-queries": [1, 2]})
    with pytest.raises(ValueError, match="world_size"):
        StrategySpec("wrong", dp_size=2)


@pytest.mark.parametrize("missing", ["analytic", "device_memory_available_gb"])
def test_missing_metrics_are_not_zero_samples(missing):
    metrics = SimpleNamespace(
        perf_model_name="analytic", execution_time_s={"analytic": 0.1}, device_memory_available_gb=0, breakdowns={}
    )
    if missing == "analytic":
        metrics.execution_time_s.clear()
    else:
        del metrics.device_memory_available_gb

    def run_batch(_batch, observe):
        observe(SimpleNamespace(event_list=[]))
        return metrics

    config = SimpleNamespace(get_request_info=lambda: object())
    with pytest.raises(ValueError, match=missing):
        sweep_loaded_runner(SimpleNamespace(), config, [1], run_batch=run_batch)


def test_dp_callback_matches_builtin_batch():
    from tensor_cast.core.input_generator import generate_inputs
    from tensor_cast.core.model_runner import ModelRunner
    from tensor_cast.core.user_config import UserInputConfig

    model = "tests/assets/model_config/qwen3_dense_0_6b"
    config = UserInputConfig(model_id=model, query_len=1, dp_size=2, world_size=2, num_hidden_layers_override=1)
    runner = ModelRunner(config)

    def callback(batch, observe):
        assert runner.request_info_default[0].concurrency == batch * 2
        return runner.run_inference(generate_inputs_func=generate_inputs, runtime_observer=observe)

    builtin = sweep_loaded_runner(runner, config, [2, 4], batches_are_per_rank=True)
    custom = sweep_loaded_runner(runner, config, [2, 4], batches_are_per_rank=True, run_batch=callback)
    assert [p.latency_s for p in custom.points] == [p.latency_s for p in builtin.points]
