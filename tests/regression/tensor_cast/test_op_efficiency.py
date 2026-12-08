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

from cli.inference import text_generate
from tensor_cast.device import TEST_DEVICE
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.op_efficiency import STAT_KEY, OpEfficiencyWorkbookError
from tensor_cast.performance_model.op_efficiency_workbook import (
    OUTSIDE_SHEET,
    OpEfficiencyReport,
    load_op_efficiency_profile,
)
from tensor_cast.runtime import Runtime


def run_forward(profile=None):
    model = AnalyticPerformanceModel(TEST_DEVICE, op_efficiency_profile=profile, record_op_efficiency=True)
    x = torch.empty((16, 16), dtype=torch.bfloat16, device="meta")
    mark = torch.ops.tensor_cast._internal_op_efficiency_layer.default
    with Runtime(model, TEST_DEVICE) as runtime:
        for layer in ("decoder.0", "decoder.1"):
            value = mark(x, layer, "decoder:Example", True)
            value = torch.ops.aten.view.default(value, [16, 16])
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


def test_layer_roundtrip_and_per_call_cache(baseline, tmp_path):
    workbook = load_workbook(baseline)
    assert workbook.sheetnames == ["01_decoder", OUTSIDE_SHEET]
    sheet, outside = workbook.worksheets
    assert [sheet["A5"].value, sheet["A6"].value] == [2, 3]
    assert sheet["B5"].value == sheet["B6"].value == "aten.mm.default"
    assert [outside["O5"].value, outside["O6"].value] == [1, 4]
    assert outside["P5"].hyperlink.location == "'01_decoder'!A4"
    default = sheet["G5"].value
    assert sheet["J5"].value is None
    sheet["J5"] = default / 2
    outside["L7"] = 0.1
    outside.move_range("A7:S7", rows=2)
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
    result = tmp_path / "result.xlsx"
    export(tuned, result)
    workbook = load_workbook(result, read_only=True)
    try:
        assert workbook.worksheets[0]["G5"].value == default
        assert workbook.worksheets[0]["J5"].value == default / 2
        assert workbook[OUTSIDE_SHEET]["L7"].value == 0.1
    finally:
        workbook.close()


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
        assert "[analytic] Execution time:" in capsys.readouterr().out

    run("--export-op-efficiency", str(baseline))
    workbook = load_workbook(baseline)
    outside = workbook[OUTSIDE_SHEET]
    row = max((row for row in outside.iter_rows(min_row=5) if row[7].value), key=lambda row: row[12].value)
    row[10].value = row[7].value / 2
    workbook.save(baseline)
    workbook.close()
    options = ("--op-efficiency-profile", str(baseline))
    run(*options)
    assert not result.exists()
    run(*options, "--export-op-efficiency", str(result))
    assert len(load_op_efficiency_profile(result, TEST_DEVICE.name).cells) == 1


@pytest.mark.parametrize(
    ("options", "error"),
    [
        (
            ("--performance-model", "profiling", "--export-op-efficiency", "report.xlsx"),
            "require --performance-model analytic",
        ),
        (("--op-efficiency-profile", "same.xlsx", "--export-op-efficiency", "./same.xlsx"), "must be different files"),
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
