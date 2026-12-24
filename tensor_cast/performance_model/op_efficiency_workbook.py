# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodeling is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Excel input and reports for operator efficiency calibration."""

from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .op_efficiency import (
    EFFICIENCY_COMPONENTS,
    OUTSIDE_LAYER_TYPE,
    STAT_KEY,
    OpEfficiencyProfile,
    OpEfficiencyWorkbookError,
    is_report_operator,
    layer_signature,
)

FULL_SHEET = "全量算子"
OUTSIDE_SHEET = "层外算子"
LAYER_HEADERS = ("层内序号", "算子", "Input Shapes", "Output Shapes", "Input Data Types", "Output Data Types")
OUTSIDE_HEADERS = ("层外序号", *LAYER_HEADERS[1:])
PROFILE_HEADERS = (
    "Stream ID",
    "Task ID",
    "Name",
    "Type",
    "Start Time(us)",
    "Duration(us)",
    "Input Shapes",
    "Output Shapes",
    "Category",
    "Full Name",
    "Input Data Types",
    "Output Data Types",
    "Layer",
    "Layer Type",
)
DEFAULT_HEADERS = ("默认计算利用率", "默认 HBM 利用率", "默认通信利用率")
OVERRIDE_HEADERS = ("新计算利用率", "新 HBM 利用率", "新通信利用率")
EFFICIENCY_HEADERS = DEFAULT_HEADERS + OVERRIDE_HEADERS
OUTSIDE_LINK_HEADERS = ("层占位", "Task ID", "代表层页", "结构标识", "位置", "行标识")
LAYER_COLUMNS = LAYER_HEADERS + EFFICIENCY_HEADERS + ("Duration(us)",)
OUTSIDE_COLUMNS = OUTSIDE_HEADERS + EFFICIENCY_HEADERS + ("Duration(us)",) + OUTSIDE_LINK_HEADERS


def _xlsx_path(path):
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        raise OpEfficiencyWorkbookError(f"{path}: expected an .xlsx workbook")
    return path


def _metadata_path(path):
    return path.with_name(f"{path.name}.json")


def validate_workbook_options(input_path, output_path, performance_models, match="invocation"):
    if match == "operator" and input_path is None:
        raise OpEfficiencyWorkbookError("--op-efficiency-match operator requires --op-efficiency-profile")
    if "analytic" not in performance_models:
        raise OpEfficiencyWorkbookError(
            "--op-efficiency-profile and --export-op-efficiency require --performance-model analytic"
        )
    source = _xlsx_path(input_path) if input_path is not None else None
    target = _xlsx_path(output_path) if output_path is not None else None
    if (
        source is not None
        and target is not None
        and (source.resolve() == target.resolve() or (source.exists() and target.exists() and source.samefile(target)))
    ):
        raise OpEfficiencyWorkbookError("Input and output operator efficiency workbooks must be different files")


def _read_overrides(path, sheet, key, override_cells, locations):
    for component, cell in zip(EFFICIENCY_COMPONENTS, override_cells):
        if cell.value is None:
            continue
        location = f"{sheet.title}!{cell.coordinate}"
        if cell.data_type != "n" or type(cell.value) not in (int, float) or not 0 < cell.value <= 1:
            raise ValueError(f"{path}: {location}: expected an Excel number in (0, 1]")
        locations[key, component] = location
    return tuple(cell.value for cell in override_cells)


def load_op_efficiency_profile(path, device, *, match="invocation"):
    from zipfile import BadZipFile

    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException

    path = _xlsx_path(path)
    try:
        workbook = load_workbook(path, read_only=True, keep_links=False)
        try:
            properties = workbook.custom_doc_props
            if "RooflineDevice" not in properties.names or properties["RooflineDevice"].value != device:
                raise ValueError(f"expected device {device!r}")
            if OUTSIDE_SHEET not in workbook.sheetnames:
                raise ValueError(f"missing {OUTSIDE_SHEET!r} worksheet")
            profile = (
                _read_operator_profile(workbook, path, device)
                if match == "operator"
                else _read_layer_profile(workbook, path, device)
            )
            metadata_path = _metadata_path(path)
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return profile
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise OpEfficiencyWorkbookError(f"{metadata_path}: {exc}") from exc
            if not isinstance(metadata, dict) or not isinstance(metadata.get("includes_static_cost"), bool):
                raise OpEfficiencyWorkbookError(f"{metadata_path}: expected boolean includes_static_cost")
            return replace(profile, includes_static_cost=metadata["includes_static_cost"])
        finally:
            workbook.close()
    except OpEfficiencyWorkbookError:
        raise
    except (OSError, BadZipFile, InvalidFileException, ValueError, KeyError, SyntaxError) as exc:
        raise OpEfficiencyWorkbookError(f"{path}: {exc}") from exc


def _data_rows(sheet, path, columns):
    rows = sheet.iter_rows(min_row=4, max_col=len(columns))
    if tuple(cell.value for cell in next(rows, ())) != columns:
        raise ValueError(f"{path}: {sheet.title}!4: unexpected column headers")
    return rows


def _read_operator_profile(workbook, path, device):
    overrides, cells = {}, {}
    for sheet in workbook.worksheets:
        if sheet.title == FULL_SHEET:
            continue
        outside = sheet.title == OUTSIDE_SHEET
        for row in _data_rows(sheet, path, OUTSIDE_COLUMNS if outside else LAYER_COLUMNS):
            if outside and row[13].value is not None:
                continue
            override_cells = row[9:12]
            if all(cell.value is None for cell in override_cells):
                continue
            name_cell = row[1]
            name = name_cell.value
            if name_cell.data_type != "s" or not name:
                raise ValueError(f"{sheet.title}!{name_cell.coordinate}: expected an operator name")
            row_locations = {}
            row_values = _read_overrides(path, sheet, name, override_cells, row_locations)
            values = overrides.setdefault(name, [None] * len(EFFICIENCY_COMPONENTS))
            for index, (component, value) in enumerate(zip(EFFICIENCY_COMPONENTS, row_values)):
                if value is None:
                    continue
                field = (name, component)
                location = row_locations[field]
                if values[index] is not None and values[index] != value:
                    raise ValueError(f"{location} conflicts with {cells[field]} for {name} {component} efficiency")
                values[index] = value
                cells.setdefault(field, location)
    return OpEfficiencyProfile(
        device, {name: tuple(values) for name, values in overrides.items()}, cells, match="operator"
    )


def _read_layer_profile(workbook, path, device):
    omitted = json.loads(workbook.custom_doc_props["RooflineOmittedOperators"].value)
    overrides, cells, seen = {}, {}, set()
    for sheet in workbook.worksheets:
        if sheet.title == FULL_SHEET:
            continue
        if sheet.title == OUTSIDE_SHEET:
            _read_outside_profile(sheet, path, overrides, cells)
            continue
        layer_type = sheet["B1"].value
        expected_signature = sheet["B2"].value
        if not isinstance(layer_type, str) or not isinstance(expected_signature, str):
            raise OpEfficiencyWorkbookError(f"{path}: {sheet.title}!B1:B2: missing layer identity")
        signatures = {ordinal: tuple(signature) for ordinal, signature in omitted.get(expected_signature, [])}
        for row in _data_rows(sheet, path, LAYER_COLUMNS):
            ordinal_cell, metadata, overrides_row = row[0], row[1:6], row[9:12]
            if all(cell.value is None for cell in row):
                continue
            ordinal = ordinal_cell.value
            if type(ordinal) is not int or ordinal < 1 or ordinal in signatures:
                raise ValueError(f"{path}: {sheet.title}: invalid or duplicate layer ordinal {ordinal!r}")
            if any(cell.value is not None and cell.data_type != "s" for cell in metadata):
                raise ValueError(f"{path}: {sheet.title}!{ordinal_cell.coordinate}: expected text operator metadata")
            signatures[ordinal] = tuple(cell.value or "" for cell in metadata)
            key = (expected_signature, ordinal)
            overrides[key] = _read_overrides(path, sheet, key, overrides_row, cells)
        ordered = range(1, len(signatures) + 1)
        if (
            set(signatures) != set(ordered)
            or layer_signature(layer_type, [signatures[i] for i in ordered]) != expected_signature
            or expected_signature in seen
        ):
            raise ValueError(f"{path}: {sheet.title}: layer rows or layer identity have changed")
        seen.add(expected_signature)
    if seen != omitted.keys():
        raise ValueError(f"{path}: missing or unexpected representative layer worksheet")
    return OpEfficiencyProfile(device, overrides, cells)


def _read_outside_profile(sheet, path, overrides, cells):
    if sheet["B1"].value != OUTSIDE_LAYER_TYPE:
        raise ValueError(f"{path}: {sheet.title}!B1: invalid outside-layer identity")
    identities = []
    for row_number, row in enumerate(_data_rows(sheet, path, OUTSIDE_COLUMNS), start=5):
        if row[13].value is not None or all(cell.value is None for cell in row):
            continue
        signature, ordinal, identity = (cell.value for cell in row[16:19])
        if not isinstance(signature, str) or type(ordinal) is not int or ordinal < 1:
            raise ValueError(f"{path}: {sheet.title}: missing outside-layer operator identity")
        key = (signature, ordinal)
        if key in overrides:
            raise ValueError(f"{path}: {sheet.title}: repeated outside-layer operator identity")
        metadata = tuple(cell.value if cell.value is not None else "" for cell in row[1:6])
        if identity != _outside_row_identity(key, row[0].value, metadata):
            raise ValueError(f"{path}: {sheet.title}!A{row_number}: operator row no longer matches its identity")
        overrides[key] = _read_overrides(path, sheet, key, row[9:12], cells)
        identities.append(identity)
    expected = sheet.parent.custom_doc_props["RooflineOutsideRows"].value
    if layer_signature(OUTSIDE_LAYER_TYPE, sorted(identities)) != expected:
        raise ValueError(f"{path}: {sheet.title}: outside-layer operator rows are missing or changed")


def _outside_row_identity(key, ordinal, metadata):
    return layer_signature(OUTSIDE_LAYER_TYPE, (key, ordinal, metadata))


def _write_efficiency_cells(sheet, statistics):
    from openpyxl.styles import PatternFill, Protection

    row = sheet.max_row
    columns = ((7, 10), (8, 11), (9, 12))
    for component, (default_column, override_column) in zip(EFFICIENCY_COMPONENTS, columns):
        entry = statistics[component]
        override = entry["value"] if entry["source"] == "override" else None
        sheet.cell(row, default_column, entry["default"]).number_format = "0.00%"
        cell = sheet.cell(row, override_column, override)
        cell.number_format = "0.00%"
        if entry["applied"]:
            cell.protection = Protection(locked=False)
            cell.fill = PatternFill("solid", fgColor="E2F0D9")


class OpEfficiencyReport:
    def __init__(self, device):
        self.device = device
        self._layers = {}
        self._outside = []
        self._outside_keys = set()
        self._full_rows = []
        self._offset_us = 0.0

    def observe(self, runtime):
        """Collect the timeline from a Runtime with analytic efficiency recording enabled."""
        total_s, timings = runtime.event_timing("analytic")
        for event, (start_s, duration_s) in zip(runtime.event_list, timings):
            info = event.op_invoke_info
            if not is_report_operator(info):
                continue
            result = event.perf_results["analytic"]
            key = info.op_efficiency_key
            layer, layer_type = getattr(info, "op_efficiency_layer", (None, None))
            signature = info.op_efficiency_signature
            name, *shapes_and_dtypes = signature
            start = self._offset_us + start_s * 1e6
            duration = duration_s * 1e6
            task_id = len(self._full_rows)
            row = (event.stream_id, task_id, name, name.split(".")[0], start, duration)
            self._full_rows.append(
                (*row, *shapes_and_dtypes[:2], "analytic", name, *shapes_and_dtypes[2:], layer, layer_type)
            )
            statistics = result.statistics[STAT_KEY]
            if layer is not None:
                layer_key, ordinal = key
                if layer_key not in self._layers:
                    self._layers[layer_key] = (layer, layer_type, [])
                if len(self._layers[layer_key][2]) < ordinal:
                    self._layers[layer_key][2].append((ordinal, signature, duration, statistics))
                if ordinal == 1:
                    self._outside.append((None, layer, layer_key, None, None, None))
                # The full sheet omits zero-duration calls, so link to the first visible task.
                if duration != 0 and self._outside[-1][0] is None:
                    self._outside[-1] = (task_id, layer, layer_key, None, None, None)
            elif duration != 0 and key not in self._outside_keys:
                self._outside_keys.add(key)
                self._outside.append((task_id, None, key, signature, duration, statistics))
        self._offset_us += total_s * 1e6

    def export_xlsx(self, path, *, profile: OpEfficiencyProfile | None = None):
        from openpyxl import Workbook
        from openpyxl.packaging.custom import StringProperty

        path = _xlsx_path(path)
        workbook = Workbook()
        workbook.remove(workbook.active)
        workbook.custom_doc_props.append(StringProperty(name="RooflineDevice", value=self.device))
        omitted = {
            key: [(ordinal, signature) for ordinal, signature, duration, _ in rows if duration == 0]
            for key, (_, _, rows) in self._layers.items()
        }
        workbook.custom_doc_props.append(
            StringProperty(name="RooflineOmittedOperators", value=json.dumps(omitted, ensure_ascii=False))
        )
        layer_sheets = {}
        for index, (key, (layer, layer_type, rows)) in enumerate(self._layers.items(), 1):
            label = layer_type.split(":")[0]
            sheet = workbook.create_sheet(f"{index:02d}_{label}")
            layer_sheets[key] = sheet.title
            sheet.append(("层类型", layer_type))
            sheet.append(("结构标识", key))
            sheet.append(("代表层", layer))
            sheet.append(LAYER_COLUMNS)
            for ordinal, signature, duration, statistics in rows:
                if duration == 0:
                    continue
                sheet.append((ordinal, *signature, *(None,) * 6, duration))
                _write_efficiency_cells(sheet, statistics)
                for column in range(2, 7):
                    sheet.cell(sheet.max_row, column).data_type = "s"
            _format_editable_sheet(sheet)
        identities = self._write_outside_sheet(workbook, layer_sheets)
        workbook.custom_doc_props.append(
            StringProperty(name="RooflineOutsideRows", value=layer_signature(OUTSIDE_LAYER_TYPE, sorted(identities)))
        )
        full = workbook.create_sheet(FULL_SHEET)
        full.append(PROFILE_HEADERS)
        for row_number, row in enumerate((row for row in self._full_rows if row[5] != 0), start=2):
            full.append(row)
            for column in (3, 4, 7, 8, 9, 10, 11, 12, 13, 14):
                cell = full.cell(row_number, column)
                if cell.value is not None:
                    cell.data_type = "s"
        full.freeze_panes = "C2"
        full.auto_filter.ref = full.dimensions
        _format_headers(full[1], {3, 7, 8, 10, 14})
        _save_workbook(workbook, path, includes_static_cost=profile is None or profile.includes_static_cost)

    def _write_outside_sheet(self, workbook, layer_sheets):
        from openpyxl.styles import Font, PatternFill
        from openpyxl.worksheet.hyperlink import Hyperlink

        sheet = workbook.create_sheet(OUTSIDE_SHEET)
        sheet.append(("类型", OUTSIDE_LAYER_TYPE))
        sheet.append(("顺序", "按全量算子 Task ID 排列。"))
        sheet.append(("编辑方式", "绿色利用率单元格可编辑，留空继承默认值。层占位请到对应代表层页调整。"))
        sheet.append(OUTSIDE_COLUMNS)
        identities = []
        ordinal = 0
        for task_id, layer, layer_key, signature, duration, statistics in self._outside:
            if layer is not None:
                sheet.append((None, layer, *(None,) * 11, layer, task_id, layer_sheets[layer_key]))
                for cell in sheet[sheet.max_row]:
                    cell.fill = PatternFill("solid", fgColor="E7EAF0")
                cell = sheet.cell(sheet.max_row, 16)
                cell.hyperlink = Hyperlink(ref=cell.coordinate, location=f"'{layer_sheets[layer_key]}'!A4")
                cell.font = Font(color="0563C1", underline="single")
                continue
            ordinal += 1
            identity = _outside_row_identity(layer_key, ordinal, signature)
            identities.append(identity)
            sheet.append((ordinal, *signature, *(None,) * 6, duration, None, task_id, None, *layer_key, identity))
            _write_efficiency_cells(sheet, statistics)
            for column in range(2, 7):
                sheet.cell(sheet.max_row, column).data_type = "s"
        for column in ("Q", "R", "S"):
            sheet.column_dimensions[column].hidden = True
        _format_editable_sheet(sheet)
        return identities


def _format_headers(cells, wide_columns):
    from openpyxl.styles import Font

    for cell in cells:
        cell.font = Font(bold=True)
        cell.parent.column_dimensions[cell.column_letter].width = 48 if cell.column in wide_columns else 19


def _format_editable_sheet(sheet):
    from openpyxl.worksheet.datavalidation import DataValidation

    sheet.freeze_panes = "C5"
    sheet.auto_filter.ref = f"A4:{sheet[4][-1].column_letter}{sheet.max_row}"
    sheet.protection.sheet = True
    sheet.protection.autoFilter = False
    _format_headers(sheet[4], range(2, 7))
    validation = DataValidation(
        type="custom", formula1="AND(ISNUMBER(J5),J5>0,J5<=1)", allow_blank=True, showErrorMessage=True
    )
    sheet.add_data_validation(validation)
    validation.add(f"J5:L{max(5, sheet.max_row)}")


def _save_workbook(workbook, path, *, includes_static_cost):
    temporary = []
    metadata_path = _metadata_path(path)
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as handle:
            workbook_tmp = Path(handle.name)
            temporary.append(workbook_tmp)
        workbook.save(workbook_tmp)
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", suffix=".json", delete=False) as handle:
            metadata_tmp = Path(handle.name)
            temporary.append(metadata_tmp)
            json.dump({"includes_static_cost": includes_static_cost}, handle)
            handle.write("\n")
        os.replace(workbook_tmp, path)
        os.replace(metadata_tmp, metadata_path)
    except OSError as exc:
        raise ValueError(
            f"{path}: cannot write workbook or sidecar; close the target if it is open in Excel: {exc}"
        ) from exc
    finally:
        workbook.close()
        for file in temporary:
            file.unlink(missing_ok=True)
