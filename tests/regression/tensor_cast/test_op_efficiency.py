# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodeling is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from pathlib import Path

import pytest
import torch
from openpyxl import load_workbook

from cli.inference import text_generate, throughput_optimizer
from tensor_cast import config as tensor_cast_config
from tensor_cast.device import TEST_DEVICE
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.bound_analyzer import StatsKey
from tensor_cast.performance_model.op_efficiency import (
    STAT_KEY,
    OpEfficiencyProfile,
    OpEfficiencySummary,
    OpEfficiencyWorkbookError,
)
from tensor_cast.performance_model.op_efficiency_workbook import (
    FULL_SHEET,
    OUTSIDE_SHEET,
    OpEfficiencyReport,
    load_op_efficiency_profile,
)
from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo
from tensor_cast.runtime import Runtime


def run_forward(profile=None, *, size=16, record=True):
    model = AnalyticPerformanceModel(TEST_DEVICE, op_efficiency_profile=profile, record_op_efficiency=record)
    x = torch.empty((size, size), dtype=torch.bfloat16, device="meta")
    mark = torch.ops.tensor_cast._internal_op_efficiency_layer.default
    with Runtime(model, TEST_DEVICE) as runtime:
        for layer in ("decoder.0", "decoder.1"):
            value = mark(x, layer, "decoder:Example", True)
            value = torch.ops.aten.view.default(value, [size, size])
            for _ in range(2):
                value = torch.ops.aten.mm.default(value, x)
            mark(value, layer, "decoder:Example", False)
        torch.ops.tensor_cast.all_reduce.default(x, 0, [0, 1])
    return runtime


def export(runtime, path):
    report = OpEfficiencyReport(TEST_DEVICE.name)
    report.observe(runtime)
    report.export_xlsx(path)


@pytest.fixture
def baseline(tmp_path):
    path = tmp_path / "baseline.xlsx"
    export(run_forward(), path)
    return path


def test_dynamic_only_workbook_preserves_launch_overhead(baseline):
    with_workbook = load_workbook(baseline)
    with_workbook["01_decoder"]["J5"] = 0.4
    with_workbook.save(baseline)
    with_workbook.close()

    def first_matmul_time():
        runtime = run_forward(load_op_efficiency_profile(baseline, TEST_DEVICE.name))
        return next(
            event.perf_results["analytic"].execution_time_s
            for event in runtime.event_list
            if event.op_invoke_info.func == torch.ops.aten.mm.default
        )

    metadata = baseline.with_suffix(".xlsx.json")
    metadata.unlink(missing_ok=True)
    inclusive_time = first_matmul_time()
    metadata.write_text('{"includes_static_cost": true}', encoding="utf-8")
    assert first_matmul_time() == inclusive_time
    metadata.write_text('{"includes_static_cost": false}', encoding="utf-8")
    assert first_matmul_time() == pytest.approx(inclusive_time + TEST_DEVICE.static_cost.mma_op_cost_s)


@pytest.mark.parametrize("blocked_name", ["report.xlsx", "report.xlsx.json"])
def test_export_cleans_up_temporary_files_on_replace_failure(tmp_path, blocked_name):
    target = tmp_path / "report.xlsx"
    blocked = tmp_path / blocked_name
    blocked.mkdir()
    with pytest.raises(ValueError, match="cannot write workbook or sidecar"):
        export(run_forward(), target)
    assert blocked.is_dir()
    assert set(tmp_path.iterdir()) == {blocked, target}


@pytest.mark.parametrize("value", ['"false"', "0", "1", "null"])
def test_profile_requires_boolean_static_cost_metadata(baseline, value):
    baseline.with_suffix(".xlsx.json").write_text(f'{{"includes_static_cost": {value}}}', encoding="utf-8")
    with pytest.raises(OpEfficiencyWorkbookError, match="expected boolean includes_static_cost"):
        load_op_efficiency_profile(baseline, TEST_DEVICE.name)


def test_malformed_static_cost_metadata_reports_sidecar_and_coordinates(baseline):
    metadata = baseline.with_suffix(".xlsx.json")
    metadata.write_text('{\n  "includes_static_cost": }', encoding="utf-8")
    with pytest.raises(OpEfficiencyWorkbookError) as error:
        load_op_efficiency_profile(baseline, TEST_DEVICE.name)
    assert str(metadata) in str(error.value)
    assert "line 2 column 27" in str(error.value)


def test_layer_roundtrip_and_per_call_cache(baseline, tmp_path):
    workbook = load_workbook(baseline)
    assert workbook.sheetnames == ["01_decoder", OUTSIDE_SHEET, FULL_SHEET]
    sheet, outside, full = workbook.worksheets
    assert [sheet["A5"].value, sheet["A6"].value] == [2, 3]
    assert sheet["B5"].value == sheet["B6"].value == "aten.mm.default"
    assert all(row[5] > 0 for row in list(full.values)[1:])
    assert [outside["O5"].value, outside["O6"].value] == [1, 4]
    assert outside["P5"].hyperlink.location == "'01_decoder'!A4"
    default = sheet["G5"].value
    assert sheet["J5"].value is None
    assert sheet["M5"].value > TEST_DEVICE.static_cost.mma_op_cost_s * 1e6
    sheet["J5"] = default / 2
    sheet["K6"] = 0.4
    outside["L7"] = 0.1
    outside.move_range("A7:S7", rows=2)
    workbook.move_sheet(full, offset=1 - len(workbook.worksheets))  # The full sheet is presentation-only.
    workbook.save(baseline)
    workbook.close()

    profile = load_op_efficiency_profile(baseline, TEST_DEVICE.name)
    tuned = run_forward(profile)
    entries = [
        event.perf_results["analytic"].statistics[STAT_KEY]
        for event in tuned.event_list
        if event.op_invoke_info.func in (torch.ops.aten.mm.default, torch.ops.tensor_cast.all_reduce.default)
    ]
    assert [row["compute"]["value"] for row in entries[:-1]] == [default / 2, default] * 2
    assert entries[-1]["communication"]["value"] == 0.1
    mm_results = [
        event.perf_results["analytic"]
        for event in tuned.event_list
        if event.op_invoke_info.func == torch.ops.aten.mm.default
    ]
    assert entries[1]["memory"]["value"] == 0.4
    for result in mm_results:
        assert result.statistics["static_cost_time_s"] == 0.0
        assert result.execution_time_s == max(
            result.statistics[StatsKey.COMPUTE], result.statistics[StatsKey.MEMORY_ACCESS]
        )
    result = tmp_path / "result.xlsx"
    export(tuned, result)
    workbook = load_workbook(result, read_only=True)
    try:
        assert workbook.worksheets[0]["G5"].value == default
        assert workbook.worksheets[0]["J5"].value == default / 2
        assert workbook[OUTSIDE_SHEET]["L7"].value == 0.1
    finally:
        workbook.close()


def test_repeated_forward_shares_editable_outside_rows(tmp_path):
    report = OpEfficiencyReport(TEST_DEVICE.name)
    runtime = run_forward()
    report.observe(runtime)
    report.observe(runtime)
    path = tmp_path / "repeated.xlsx"
    report.export_xlsx(path)
    workbook = load_workbook(path)
    cells = [row[11] for row in workbook[OUTSIDE_SHEET].iter_rows(min_row=5) if not row[11].protection.locked]
    assert len(cells) == 1
    cells[0].value = 0.1
    workbook.save(path)
    workbook.close()
    assert len(load_op_efficiency_profile(path, TEST_DEVICE.name).cells) == 1


@pytest.mark.parametrize(
    ("sheet_name", "cell", "value", "error"),
    [
        ("01_decoder", "J4", "changed", "unexpected column headers"),
        ("01_decoder", "J5", "=0.8", "expected an Excel number"),
        ("01_decoder", "J5", 0, "expected an Excel number"),
        ("01_decoder", "J5", 1.01, "expected an Excel number"),
        ("01_decoder", "B5", "changed", "layer rows or layer identity have changed"),
        (OUTSIDE_SHEET, "B7", "changed", "operator row no longer matches"),
        (OUTSIDE_SHEET, "L7", 0.1, "outside-layer operator rows are missing"),
    ],
)
def test_invalid_workbook_edits(baseline, sheet_name, cell, value, error):
    workbook = load_workbook(baseline)
    sheet = workbook[sheet_name]
    sheet[cell] = value
    if cell == "L7":
        sheet.delete_rows(7)
    workbook.save(baseline)
    workbook.close()
    with pytest.raises(OpEfficiencyWorkbookError, match=error):
        load_op_efficiency_profile(baseline, TEST_DEVICE.name)


def test_wrong_device(baseline):
    with pytest.raises(OpEfficiencyWorkbookError, match="expected device"):
        load_op_efficiency_profile(baseline, "other-device")


@pytest.mark.parametrize("flags", [(), ("--compile",), ("--num-devices", "2", "--pp-size", "2")])
def test_cli_workbook_lifecycle(tmp_path, monkeypatch, capsys, flags):
    model = Path(__file__).resolve().parents[2] / "assets/model_config/qwen3_dense_4b"
    args = [
        "text_generate",
        str(model),
        "--device",
        TEST_DEVICE.name,
        "--prefill",
        "--num-queries",
        "2",
        "--query-length",
        "16",
        "--num-hidden-layers-override",
        "2",
        *flags,
    ]
    baseline = tmp_path / "baseline.xlsx"
    result = tmp_path / "result.xlsx"

    def run(*options):
        monkeypatch.setattr("sys.argv", [*args, *options])
        text_generate.main()
        return next(line for line in capsys.readouterr().out.splitlines() if "[analytic] Execution time:" in line)

    run("--export-op-efficiency", str(baseline))
    workbook = load_workbook(baseline)
    outside = workbook[OUTSIDE_SHEET]
    row = max((row for row in outside.iter_rows(min_row=5) if row[7].value), key=lambda row: row[12].value)
    row[10].value = row[7].value / 2
    workbook.remove(workbook[FULL_SHEET])  # A workbook from the core PR has editable sheets only.
    workbook.save(baseline)
    workbook.close()
    baseline.with_suffix(".xlsx.json").write_text('{"includes_static_cost": false}', encoding="utf-8")
    options = ("--op-efficiency-profile", str(baseline))
    run(*options)
    assert not result.exists()
    tuned_time = run(*options, "--export-op-efficiency", str(result))
    profile = load_op_efficiency_profile(result, TEST_DEVICE.name)
    assert len(profile.cells) == 1
    assert profile.includes_static_cost is False
    assert run("--op-efficiency-profile", str(result)) == tuned_time
    # Reusing the output path must not retain the previous false sidecar.
    run("--export-op-efficiency", str(result))
    assert load_op_efficiency_profile(result, TEST_DEVICE.name).includes_static_cost is True


def test_optimizer_winner_roundtrips_dynamic_only_profile(tmp_path, monkeypatch, capsys, caplog):
    model = Path(__file__).resolve().parents[2] / "assets/model_config/qwen3_dense_0_6b"
    args = [
        "throughput_optimizer",
        str(model),
        "--device",
        TEST_DEVICE.name,
        "--num-devices",
        "2",
        "--tp-sizes",
        "1",
        "2",
        "--batch-range",
        "1",
        "2",
        "--input-length",
        "16",
        "--output-length",
        "4",
        "--disagg",
        "--ttft-limit",
        "1000",
    ]

    def run(output, *options):
        caplog.clear()
        monkeypatch.setattr("sys.argv", [*args, "--export-op-efficiency", str(output), *options])
        throughput_optimizer.main()
        stdout = capsys.readouterr().out
        assert "Exporting operator efficiency workbook for best configuration" in caplog.text + stdout

    baseline = tmp_path / "baseline.xlsx"
    result = tmp_path / "winner.xlsx"
    replay = tmp_path / "replay.xlsx"
    run(baseline)
    workbook = load_workbook(baseline)
    workbook[OUTSIDE_SHEET]["K5"] = 0.3
    workbook.save(baseline)
    workbook.close()
    baseline.with_suffix(".xlsx.json").write_text('{"includes_static_cost": false}', encoding="utf-8")
    run(result, "--op-efficiency-profile", str(baseline), "--op-efficiency-match", "operator")
    profile = load_op_efficiency_profile(result, TEST_DEVICE.name, match="operator")
    assert profile.includes_static_cost is False
    assert profile.overrides["aten.embedding.default"] == (None, 0.3, None)
    run(replay, "--op-efficiency-profile", str(result), "--op-efficiency-match", "operator")
    original = load_workbook(result, read_only=True)
    reloaded = load_workbook(replay, read_only=True)
    try:
        assert list(reloaded[FULL_SHEET].values) == list(original[FULL_SHEET].values)
    finally:
        original.close()
        reloaded.close()


def test_operator_name_matches_across_shapes_and_rejects_conflicts(baseline):
    workbook = load_workbook(baseline)
    layer = workbook["01_decoder"]
    layer["J5"] = layer["J6"] = 0.25
    layer["K6"] = 0.4
    workbook.save(baseline)
    profile = load_op_efficiency_profile(baseline, TEST_DEVICE.name, match="operator")
    assert profile.overrides["aten.mm.default"] == (0.25, 0.4, None)
    summary = OpEfficiencySummary(profile)
    summary.observe(run_forward(profile, size=32, record=False))
    assert summary.counts() == (2, 2, 4, set(), set())

    layer["J6"] = 0.5
    workbook.save(baseline)
    workbook.close()
    with pytest.raises(OpEfficiencyWorkbookError, match=r"01_decoder!J6 conflicts with 01_decoder!J5"):
        load_op_efficiency_profile(baseline, TEST_DEVICE.name, match="operator")


@pytest.mark.parametrize(("replay_batch", "early_stop"), [(None, False), (1, False), (1, True)])
@pytest.mark.parametrize("blocked", [False, True])
def test_optimizer_workbook_replay(baseline, tmp_path, replay_batch, early_stop, blocked):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from serving_cast.parallel_runner import ParallelRunner
    from tensor_cast.model_config import ParallelConfig

    profile = load_op_efficiency_profile(baseline, TEST_DEVICE.name, match="operator")
    runner = ParallelRunner.__new__(ParallelRunner)
    runner.args = SimpleNamespace(batch_range=[1, 2])
    model = Mock(perf_models=[AnalyticPerformanceModel(TEST_DEVICE, op_efficiency_profile=profile)])
    model.model.model_config.parallel_config = ParallelConfig()
    output = tmp_path / "winner.xlsx"
    if blocked:
        output.mkdir()
    user_input = SimpleNamespace(export_op_efficiency=output, num_mtp_tokens=0, op_efficiency_profile=baseline)
    result = Mock()
    result.check_early_stop_flag.return_value = early_stop
    result.get_summary_df.return_value = SimpleNamespace(empty=False)

    def evaluate(*_):
        model.default_runtime_observer(run_forward(profile))
        return result

    strategy = SimpleNamespace(run=evaluate, get_inference_info=evaluate)
    data = SimpleNamespace(batch_size=1)
    assert runner._run_with_efficiency_workbook(model, strategy, data, user_input, replay_batch=replay_batch) is (
        None if early_stop else result
    )
    assert output.is_file() == (not early_stop and not blocked)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        (
            (
                "--performance-model",
                "profiling",
                "--profiling-database-path",
                "profiling-db",
                "--export-op-efficiency",
                "report.xlsx",
            ),
            "require --performance-model analytic",
        ),
        (("--op-efficiency-profile", "same.xlsx", "--export-op-efficiency", "./same.xlsx"), "must be different files"),
        (("--op-efficiency-match", "operator"), "requires --op-efficiency-profile"),
    ],
)
def test_cli_rejects_invalid_workbook_options(monkeypatch, capsys, options, error):
    monkeypatch.setattr(
        "sys.argv", ["text_generate", "local-model", "--num-queries", "1", "--query-length", "8", *options]
    )
    with pytest.raises(SystemExit) as result:
        text_generate.main()
    assert result.value.code == 2
    assert error in capsys.readouterr().err


@pytest.mark.parametrize(
    ("name", "resource", "stat"),
    [
        ("dynamic_quantize_symmetric", "memory", StatsKey.MEMORY_ACCESS),
        ("matmul_all_reduce", "communication", "all_reduce_time_s"),
        ("dispatch_ffn_combine", "compute", StatsKey.COMPUTE),
        ("dispatch_ffn_combine_quant", "compute", StatsKey.COMPUTE),
        ("dispatch_ffn_combine_quant_int4", "compute", StatsKey.COMPUTE),
        ("dispatch_ffn_combine_fp8", "compute", StatsKey.COMPUTE),
        ("dispatch_ffn_combine_mxfp4", "compute", StatsKey.COMPUTE),
        ("static_quant_linear_all_reduce", "communication", "all_reduce_time_s"),
        ("static_quant_linear_int4_all_reduce", "communication", "all_reduce_time_s"),
        ("fp8_linear_all_reduce", "communication", "all_reduce_time_s"),
        ("w8a8_mxfp_linear_all_reduce", "communication", "all_reduce_time_s"),
        ("pipeline_send_recv", "communication", None),
        ("all_reduce", "communication", None),
        ("moe_allgather_comm", "communication", None),
    ],
)
def test_specialized_estimator_consumes_override(name, resource, stat, monkeypatch):
    x = torch.empty((4, 32), device="meta", dtype=torch.bfloat16)
    kwargs = {}
    if name == "dynamic_quantize_symmetric":
        args = (x, [-1])
        kwargs = {"scale_dtype": torch.float32, "out_dtype": torch.int8}
    elif name == "matmul_all_reduce":
        weight = torch.empty((32, 16), dtype=x.dtype, device="meta")
        args = (x, weight, None, 0, [0, 1])
    elif name.endswith("_all_reduce"):
        scale = torch.empty((1,), device="meta")
        if name.startswith("static_quant"):
            dtype = torch.uint8 if "int4" in name else torch.int8
            weight = torch.empty((16 if "int4" in name else 32, 16), dtype=dtype, device="meta")
            args = (x.to(torch.int8), weight, scale, None, scale, None, None, x.dtype, 0, [0, 1])
        else:
            mx = name.startswith("w8a8")
            dtype = torch.float8_e4m3fn if mx else torch.float8_e5m2
            scale_dtype = torch.float8_e8m0fnu if mx else torch.float32
            weights = torch.empty((32, 16), dtype=dtype, device="meta")
            x_scale = torch.empty((4, 1), dtype=scale_dtype, device="meta")
            w_scale = torch.empty((16, 1), dtype=scale_dtype, device="meta")
            args = (x.to(dtype), weights, x_scale, w_scale, None, x.dtype, 0, [0, 1])
    elif name.startswith("dispatch_ffn_combine"):
        suffix = name.removeprefix("dispatch_ffn_combine")
        dtypes = {
            "": x.dtype,
            "_quant": torch.int8,
            "_quant_int4": torch.uint8,
            "_fp8": torch.float8_e5m2,
            "_mxfp4": torch.int4,
        }
        experts = torch.empty((1, 4, 2), dtype=torch.int64, device="meta")

        def weights(width):
            payload = [torch.empty((16 if suffix == "_quant_int4" else 32, width), dtype=dtypes[suffix], device="meta")]
            if not suffix:
                return payload, [None]
            if suffix == "_mxfp4":
                scale = [torch.empty((width, 1), dtype=torch.float8_e8m0fnu, device="meta")]
                extra = [torch.empty((8, 1), dtype=torch.float8_e8m0fnu, device="meta")]
            else:
                scale = [torch.empty((width,), device="meta")]
                extra = [torch.empty((), device="meta") if suffix == "_fp8" else None]
            return payload, scale, extra, [None], x.dtype

        gate = weights(64) + ((32,) if suffix == "_mxfp4" else ())
        args = (x.unsqueeze(0), experts, *gate, *weights(32), 0, [0, 1])
    elif name == "pipeline_send_recv":
        args = (x, 0, 1, 0, 1)
    elif name == "all_reduce":
        args = (x, 0, [0, 1])
    else:
        args = (x, x, x.shape[0], 0, [0, 1])

    op = getattr(torch.ops.tensor_cast, name).default
    invoke = OpInvokeInfo(op, args, kwargs, op(*args, **kwargs))
    values = tuple(0.1 if key == resource else None for key in ("compute", "memory", "communication"))
    profile = OpEfficiencyProfile(TEST_DEVICE.name, {str(op): values}, {}, match="operator")
    baseline = AnalyticPerformanceModel(TEST_DEVICE).process_op(invoke)
    tuned = AnalyticPerformanceModel(TEST_DEVICE, op_efficiency_profile=profile).process_op(invoke)
    unmatched = OpEfficiencyProfile(TEST_DEVICE.name, {}, {}, match="operator", includes_static_cost=False)
    assert (
        AnalyticPerformanceModel(TEST_DEVICE, op_efficiency_profile=unmatched).process_op(invoke).execution_time_s
        == baseline.execution_time_s
    )

    assert tuned.statistics[STAT_KEY][resource]["source"] == "override"
    if resource == "communication":
        prefix = "all_reduce." if stat else ("moe_allgather." if name == "moe_allgather_comm" else "")
        assert tuned.statistics[prefix + "latency_s"] == 0.0
        assert tuned.statistics[prefix + "bandwidth_bytes_ps"] < baseline.statistics[prefix + "bandwidth_bytes_ps"]
        # At the default efficiency, the difference is scheduling cost plus link latency.
        default = tuned.statistics[STAT_KEY]["communication"]["default"]
        profile = OpEfficiencyProfile(TEST_DEVICE.name, {str(op): (None, None, default)}, {}, match="operator")
        monkeypatch.setattr(TEST_DEVICE.static_cost, "comm_op_cost_s", 10e-6)
        baseline = AnalyticPerformanceModel(TEST_DEVICE).process_op(invoke)
        tuned = AnalyticPerformanceModel(TEST_DEVICE, op_efficiency_profile=profile).process_op(invoke)
        latency = baseline.statistics[prefix + "latency_s"]
        assert latency > 0
        dynamic_profile = OpEfficiencyProfile(
            TEST_DEVICE.name, profile.overrides, {}, match="operator", includes_static_cost=False
        )
        dynamic = AnalyticPerformanceModel(TEST_DEVICE, op_efficiency_profile=dynamic_profile).process_op(invoke)
        expected = 10e-6 + (2 if stat or name == "all_reduce" else 1) * latency
        if stat is None:
            assert baseline.execution_time_s - tuned.execution_time_s == pytest.approx(expected)
            assert dynamic.execution_time_s == pytest.approx(baseline.execution_time_s)
        else:
            assert baseline.statistics[stat] - tuned.statistics[stat] == pytest.approx(expected)
            network_time = tuned.statistics[stat] + 2 * latency
            linear_name = name.removesuffix("_all_reduce")
            if name.startswith("w8a8_"):
                linear_name = "w8a8_mxfp_linear"
            compute_time = tuned.statistics[f"{linear_name}_time_s"]
            launch = TEST_DEVICE.static_cost.mma_op_cost_s
            assert dynamic.statistics[stat] == pytest.approx(network_time)
            assert dynamic.execution_time_s == pytest.approx(max(compute_time - launch, network_time) + launch)
            for key in baseline.statistics:
                if isinstance(key, str) and key.endswith(".static_cost_time_s"):
                    assert tuned.statistics[key] == baseline.statistics[key]
    else:
        assert tuned.statistics[stat] > baseline.statistics[stat]
        if name.startswith("dispatch_ffn_combine"):
            monkeypatch.setattr(TEST_DEVICE.static_cost, "comm_op_cost_s", 10e-6)
            dynamic_profile = OpEfficiencyProfile(
                TEST_DEVICE.name, profile.overrides, {}, match="operator", includes_static_cost=False
            )
            for threshold, mode in [(0, "all_to_all"), (x.shape[0], "moe_allgather")]:
                monkeypatch.setattr(tensor_cast_config.moe_comm, "allgather_token_threshold", threshold)
                tuned = AnalyticPerformanceModel(TEST_DEVICE, op_efficiency_profile=profile).process_op(invoke)
                dynamic = AnalyticPerformanceModel(TEST_DEVICE, op_efficiency_profile=dynamic_profile).process_op(
                    invoke
                )
                assert dynamic.statistics["comm_mode"] == mode
                assert dynamic.execution_time_s == pytest.approx(
                    tuned.execution_time_s - 2 * 10e-6 + TEST_DEVICE.static_cost.mma_op_cost_s
                )
