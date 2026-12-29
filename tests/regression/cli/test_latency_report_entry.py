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

"""Regression checks for text-generate reports and the offline wheel."""

import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from cli.inference import text_generate
from cli.inference.reports.comparison import strategies_from_args
from cli.main import main
from cli.registry.argparse_adapter import build_argparser
from cli.registry.modules.text_generate import SPEC, STRATEGY_SPEC
from cli.registry.modules.throughput_optimizer import CLI_SPEC
from tests.helpers.cli_runner import run_cli_main

PREFILL_BATCHES = tuple("--device TEST_DEVICE --prefill --query-length 16 --num-queries 1 2".split())
REMOVED_OPTIONS = (
    ("--metrics", "itl"),
    ("--devices", "TEST_DEVICE"),
    ("--input-length", "16"),
    ("--batch-sizes", "1,2"),
    ("--output", "x.html"),
    ("--quantize-linear", "FP8"),
    ("--num-hidden-layers", "2"),
    ("--strategy-file", "a.yaml"),
    ("--ttft-limit", "200"),
    ("--tpot-limit", "12"),
    ("--ttft-sla-ms", "200"),
    ("--itl-sla-ms", "12"),
)
MODEL = "tests/assets/model_config/qwen3_dense_0_6b"


@pytest.mark.parametrize(
    "spec, kind", [(SPEC, "batch-latency"), (STRATEGY_SPEC, "strategy-latency"), (CLI_SPEC, "device-throughput")]
)
def test_report_help_with_optional_filename_shows_timestamp_pattern(spec, kind):
    help_text = build_argparser(spec).format_help()
    for expected in ("--html-file [FILE]", f"{kind}-YYYYMMDD-HHMMSS.html"):
        assert expected in help_text, f"expected {expected!r} in {spec.cli_prog} help, got {help_text!r}"


def check_output(field, actual, expected):
    assert actual == expected, f"{field}: expected {expected!r}, got {actual!r}"


def run_report(path, *options):
    argv = ["inference", "text-generate", MODEL, "--html-file", str(path), "--num-hidden-layers-override", "1"]
    sibling = path.with_suffix(".json")
    before = sibling.read_bytes() if sibling.exists() else None
    result = run_cli_main(main, [*argv, *options], prog="msmodeling")
    assert result.returncode == 0, f"expected CLI exit 0, got {result.returncode}: {result.stderr}"
    assert f"msmodeling inference text-generate {MODEL}" not in result.stdout, (
        f"expected no command echo, got {result.stdout[:240]!r}"
    )
    assert "HTML report saved to " not in result.stdout, (
        f"expected no report path on stdout, got {result.stdout[-240:]!r}"
    )
    after = sibling.read_bytes() if sibling.exists() else None
    assert after == before, f"{sibling}: expected {before!r}, got {after!r}"
    html = path.read_text(encoding="utf-8")
    match = re.search(r"""id=["']report-data["']>(.*?)</script>""", html, re.DOTALL)
    assert match is not None, f"expected embedded report-data in {path}, got {html[:120]!r}"
    return json.loads(match.group(1))


@pytest.mark.parametrize(
    "model_args", ["MODEL --num-queries 1 2", "--num-queries 1 2 MODEL", "--num-queries 1 2 --model-id MODEL"]
)
def test_arg_parse_with_model_before_or_after_batches_preserves_model_and_batch_order(model_args):
    args = text_generate.arg_parse(["--query-length", "1", *model_args.split(), "--html-file", "report.html"])
    check_output("model and batches", (args.model_id, args.num_query_sweep), ("MODEL", [1, 2]))


@pytest.mark.parametrize(
    "options, message",
    [
        (("--strategy", "tp=1;;tp=2"), "empty strategy"),
        (("--strategy", "tp=2; "), "empty strategy"),
        (("--strategy", "tp=1", "--strategy", "tp=2;tp=1"), "unique"),
        (("--strategy", "tp=1;tp=0"), "positive"),
        (("--strategy", "tp=1;bad=1"), "unknown strategy fields"),
        (("--strategy", "tp=1;tp=2,ep=3"), "expert_parallel_size"),
        (("--strategy", "tp=1;tp=4,pp=4,ep=16"), "pipeline stage world_size (4)"),
        (("--strategy", "tp=4,dcp=3"), "decode_context_parallel_size"),
        (("--strategy", "tp=1", "--prefill", "--decode"), "--prefill"),
        (("--strategy", "tp=1", "--device", "TEST_DEVICE", "ATLAS_950_486T_96G"), "ATLAS_950_486T_96G"),
        (("--strategy", "tp=1", "--device", "TEST_DEVICE", "--device", "TEST_DEVICE"), "--device"),
        (("--strategy", "tp=1", "--num-queries", "0"), "--num-queries"),
        (("--strategy", "tp=1", "--context-length", "-1"), "--context-length"),
        (("--strategy", "tp=1", "--query-length", "0"), "--query-length"),
        *[(("--strategy", "tp=1", flag, value), flag) for flag, value in REMOVED_OPTIONS],
        (("--num-queries", "1", "abc"), "--num-queries"),
        (("--num-queries", "0"), "--num-queries"),
        (("--num-queries", "-2"), "--num-queries"),
        (("--num-queries", "1", "2"), "--html-file"),
        (("--num-queries", "1", "--html-file", "bad.json"), ".html"),
    ],
)
def test_text_generate_with_invalid_report_options_exits_two_and_names_argument(options, message):
    result = run_cli_main(main, ["inference", "text-generate", MODEL, "--query-length", "1", *options])
    assert result.returncode == 2, f"expected usage error 2, got {result.returncode}: {result.stderr}"
    assert message in result.stderr.rstrip().rpartition("\n")[2], (
        f"expected {message} in CLI error, got {result.stderr!r}"
    )


@pytest.mark.parametrize(("phase", "query", "context"), [("prefill", 16, 0), ("decode", 1, 64)])
def test_text_generate_with_batch_sweep_exports_phase_lengths_and_batches(tmp_path, phase, query, context):
    options = f"--num-queries 1 2 --device TEST_DEVICE --{phase} --query-length {query} --context-length {context}"
    report = run_report(tmp_path / "trend.html", *options.split())
    actual = report["phase"], report["query_length"], report["context_length"]
    check_output("phase and lengths", actual, (phase, query, context))
    check_output("batch order", [point["batch_size"] for point in report["points"]], [1, 2])


def test_arg_parse_with_single_batch_keeps_scalar_and_disables_export_by_default():
    args = text_generate.arg_parse([MODEL, "--num-queries", "4", "--query-length", "8"])
    check_output("single batch defaults", (args.num_queries, args.num_query_sweep, args.html_file), (4, [4], None))


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (("--strategy", "A:tp=1", "--strategy", "B:tp=2,devices=2"), [("A", 1, 0, None), ("B", 2, 0, None)]),
        (("--strategy", "A:tp=1; B:tp=2,ep=2"), [("A", 1, 0, None), ("B", 2, 0, None)]),
        (
            ("--strategy", "tp=1;tp=2", "--strategy", "tp=4"),
            [("TP1", 1, 0, None), ("TP2", 2, 0, None), ("TP4", 4, 0, None)],
        ),
        (("--strategy", "A:tp=4,pp=4,ep=4"), [("A", 16, 0, None)]),
        (("--strategy", "B:tp=4,dp=4,ep=16"), [("B", 16, 0, None)]),
        (("--strategy", "tp-size=4,ep-size=2"), [("TP4-EP2", 4, 0, None)]),
        (("--strategy", "tp=4,mtp=2,accept=1.8"), [("TP4-MTP2", 4, 2, 1.8)]),
    ],
)
def test_strategies_from_args_with_named_or_implicit_strategy_returns_only_requested_configs(options, expected):
    args = build_argparser(STRATEGY_SPEC).parse_args([MODEL, "--query-length", "1", *options])
    specs = strategies_from_args(args)
    actual = [(s.name, s.num_devices, s.num_mtp_tokens, s.acceptance_length) for s in specs]
    check_output("strategy settings", actual, expected)


@pytest.mark.parametrize("flags, expected", [((), "ttft"), (("--prefill",), "ttft"), (("--decode",), "itl")])
def test_text_generate_with_strategy_exports_only_requested_phases_and_batches(tmp_path, flags, expected):
    options = "--strategy tp=1 --num-queries 1 2 --query-length 16 --context-length 32".split()
    payload = run_report(tmp_path / "strategy.html", *options, *flags)
    check_output("query and context", (payload["input_length"], payload["context_length"]), (16, 32))
    check_output("reported phases", payload["metrics"], [expected])
    for point in payload["points"]:
        actual = [key for key in ("ttft", "itl") if point[key + "_ms"] is not None]
        check_output("measured phases", actual, [expected])
    check_output("no SLA", (payload["ttft_sla_ms"], payload["itl_sla_ms"]), (None, None))
    points = [(p["strategy_name"], p["batch_size"], p["error"]) for p in payload["points"]]
    check_output("strategy batches", points, [("TP1", 1, None), ("TP1", 2, None)])


def test_text_generate_with_two_batches_writes_separate_operator_workbooks(tmp_path):
    from openpyxl import load_workbook

    run_report(tmp_path / "report.html", *PREFILL_BATCHES, "--export-op-efficiency", str(tmp_path / "ops.xlsx"))
    check_output("workbooks", sorted(p.name for p in tmp_path.glob("*.xlsx")), ["ops.batch1.xlsx", "ops.batch2.xlsx"])
    for batch in (1, 2):
        workbook = load_workbook(tmp_path / f"ops.batch{batch}.xlsx", read_only=True)
        try:
            rows = iter(workbook["全量算子"].values)
            header = next(rows)
            check_output(f"batch {batch} columns", header[5:8], ("Duration(us)", "Input Shapes", "Output Shapes"))
            durations = [row[5] for row in rows]
            assert sum(durations) > 0, f"batch {batch}: expected positive total duration, got {sum(durations)}"
        finally:
            workbook.close()


def test_text_generate_with_sweep_exports_one_trace_per_batch(tmp_path):
    run_report(tmp_path / "report.html", *PREFILL_BATCHES, "--chrome-trace-file", str(tmp_path / "trace.json"))
    check_output(
        "traces", sorted(p.name for p in tmp_path.glob("trace*.json")), ["trace.batch1.json", "trace.batch2.json"]
    )


def test_wheel_outside_source_tree_generates_decode_report(tmp_path, monkeypatch):
    build = pytest.importorskip("hatchling.build")
    monkeypatch.chdir(Path(__file__).resolve().parents[3])
    wheel = tmp_path / build.build_wheel(str(tmp_path))
    installed = tmp_path / "installed"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(installed)
    check = "import sys; sys.path.insert(0, sys.argv.pop(1)); from cli.main import main; sys.exit(main())"
    cmd = [sys.executable, "-I", "-c", check, str(installed), "inference", "text-generate", str(Path(MODEL).resolve())]
    cmd.extend("--device TEST_DEVICE --num-hidden-layers-override 1 --num-queries 1".split())
    cmd.extend("--query-length 1 --context-length 32 --html-file --decode".split())
    result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, f"expected exit 0, got {result.returncode}: {result.stderr}"
    files = list(tmp_path.glob("*.html"))
    check_output("report count", len(files), 1)
    assert re.fullmatch(r"qwen3_dense_0_6b-decode-batch-latency-\d{8}-\d{6}\.html", files[0].name), (
        f"expected timestamp, got {files[0]}"
    )
    assert f"HTML report saved to {files[0].absolute()}" in result.stderr, (
        f"expected log for {files[0]}, got {result.stderr!r}"
    )
    html = files[0].read_text(encoding="utf-8")
    assert "整网执行时延" in html, f"expected 整网执行时延 in wheel output, got {html[:160]!r}"


def test_auto_html_path_skips_existing_reports(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = text_generate.arg_parse([MODEL, "--query-length", "1", "--num-queries", "1", "--decode"])
    with patch.object(Path, "exists", side_effect=[True, True, False]):
        path = Path(text_generate.auto_html_path(args, "batch-latency"))
    assert path.parent == tmp_path
    assert re.fullmatch(r"qwen3_dense_0_6b-decode-batch-latency-\d{8}-\d{6}-2\.html", path.name)


@pytest.mark.parametrize("template", [False, True], ids=["native", "template"])
def test_sweep_executes_each_batch_and_prints_its_tps(template, monkeypatch, capsys):
    import torch

    from cli.inference.reports.sweep import sweep_loaded_runner
    from template_engine import template_graph
    from template_engine.capture_ops import CapturedOp
    from template_engine.runner_bridge import TemplateBackedModelRunner
    from tensor_cast.core import input_generator
    from tensor_cast.core.model_runner import ModelRunner
    from tensor_cast.core.user_config import UserInputConfig

    args = text_generate.arg_parse(
        [
            MODEL,
            "--device",
            "TEST_DEVICE",
            "--num-queries",
            "1",
            "4",
            "--query-length",
            "1",
            "--num-hidden-layers-override",
            "1",
            "--prefill",
            "--html-file",
        ]
    )
    config = UserInputConfig.from_args(args)
    runner = ModelRunner(config)
    original = runner.request_info_default
    generated = []
    received = []
    generate_inputs = input_generator.generate_inputs

    def record_inputs(model, requests, **kwargs):
        received.append(requests[0].concurrency)
        return generate_inputs(model, requests, **kwargs)

    def generate(_graph, params, *, return_ops):
        generated.append(params["B"])
        x = torch.empty((params["B"], 4096), device="meta")
        return {"ops": [CapturedOp("aten.neg.default", (x,), {}, torch.empty_like(x))], "source": "template_graph"}

    monkeypatch.setattr(input_generator, "generate_inputs", record_inputs)
    if template:
        runner = TemplateBackedModelRunner(runner)
        monkeypatch.setattr(runner, "_get_graph", lambda: {})
        monkeypatch.setattr(template_graph, "generate", generate)

    report = sweep_loaded_runner(runner, config, args.num_query_sweep, show_metrics=True)
    stdout = capsys.readouterr().out
    assert received == [1, 4]
    assert generated == ([1, 4] if template else [])
    assert re.findall(r"Number of Queries per DP rank: (\d+)", stdout) == ["1", "4"]
    expected = [f"{batch / point.latency_s:.4g}" for batch, point in zip((1, 4), report.points, strict=True)]
    assert re.findall(r"\[analytic\] TPS/Device: (\S+)", stdout) == expected
    assert runner.user_input.num_queries == 1
    assert runner.request_info_default is original


def test_sweep_restores_runner_after_failed_inference():
    from types import SimpleNamespace

    from cli.inference.reports.sweep import sweep_loaded_runner

    config = SimpleNamespace(num_queries=1, get_request_info=lambda: object())
    original = [object()]

    def fail(**kwargs):
        assert config.num_queries == 4
        assert kwargs["requests"] is runner.request_info_default
        raise RuntimeError("failed batch")

    runner = SimpleNamespace(user_input=config, request_info_default=original, run_inference=fail)
    with pytest.raises(RuntimeError, match="failed batch"):
        sweep_loaded_runner(runner, config, [4])
    assert config.num_queries == 1
    assert runner.request_info_default is original


@pytest.mark.parametrize(("metric", "decode"), [("ttft", False), ("itl", True)], ids=["prefill", "decode"])
def test_strategy_dp2_splits_global_batch_once(metric, decode, monkeypatch):
    from cli.inference.reports.sweep import StrategySpec, run_strategy_comparison
    from tensor_cast.core import input_generator
    from tensor_cast.core.model_runner import ModelRunner

    inputs = []
    metrics = []
    generate_inputs = input_generator.generate_inputs
    run_inference = ModelRunner.run_inference

    def record_inputs(model, requests, **kwargs):
        data = generate_inputs(model, requests, **kwargs)
        # One token per request, so the token count is the local batch.
        inputs.append((requests[0].is_decode, requests[0].concurrency, data["input_ids"].numel()))
        return data

    def record_metrics(self, **kwargs):
        result = run_inference(self, **kwargs)
        metrics.append((self.user_input.num_queries, result.batch_size))
        return result

    monkeypatch.setattr(input_generator, "generate_inputs", record_inputs)
    monkeypatch.setattr(ModelRunner, "run_inference", record_metrics)
    report = run_strategy_comparison(
        model_id=MODEL,
        batch_sizes=[4, 8],
        input_length=1,
        context_length=32 if decode else 0,
        strategies=[StrategySpec("DP2", num_devices=2, dp_size=2)],
        metrics=[metric],
        num_hidden_layers=1,
    )
    assert all(point.error is None for point in report.points), report.points
    assert inputs == [(decode, 4, 2), (decode, 8, 4)]
    assert metrics == [(4, 2), (8, 4)]
    assert [(point.batch_size, point.batch_per_dp_rank) for point in report.points] == [(4, 2), (8, 4)]
    assert all((point.itl_s if decode else point.ttft_s) > 0 for point in report.points)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_strategy_replay_preserves_global_batch_and_latency(tmp_path, phase):
    import html
    import shlex

    options = f"--strategy DP2:tp=1,dp=2 --num-queries 3 4 8 --query-length 1 --{phase}".split()
    path = tmp_path / "strategy.html"
    report = run_report(path, *options)
    commands = path.read_text(encoding="utf-8").split("class='base-commands'", 1)[1]
    argv = shlex.split(html.unescape(commands.split("<pre>", 1)[1].split("</pre>", 1)[0]))
    args = text_generate.arg_parse(argv[3:])
    assert args.num_query_sweep == [4, 8]
    assert args.dp_size == 2
    replay = tmp_path / "replay.html"
    argv[argv.index("--html-file") + 1] = str(replay)
    result = run_cli_main(main, argv[1:], prog="msmodeling")
    assert result.returncode == 0, result.stderr
    payload = re.search(r"""id=["']report-data["']>(.*?)</script>""", replay.read_text(encoding="utf-8"), re.DOTALL)
    points = json.loads(payload[1])["points"]
    metric = "ttft_ms" if phase == "prefill" else "itl_ms"
    expected = [(p["batch_size"], p[metric]) for p in report["points"] if not p["error"]]
    assert [(p["batch_size"], p["latency_ms"]) for p in points] == expected


def test_repeated_batch_keeps_all_exports(tmp_path):
    options = "--device TEST_DEVICE --prefill --query-length 16 --num-queries 1 4 1 1".split()
    for flag, filename in [("--chrome-trace-file", "trace.json"), ("--export-op-efficiency", "ops.xlsx")]:
        options.extend([flag, str(tmp_path / filename)])
    report = run_report(tmp_path / "repeat.html", *options)
    assert [p["batch_size"] for p in report["points"]] == [1, 4, 1, 1]
    for label in ("1", "4", "1-2", "1-3"):
        for name in (f"trace.batch{label}.json", f"ops.batch{label}.xlsx", f"ops.batch{label}.xlsx.json"):
            assert (tmp_path / name).stat().st_size > 0


@pytest.mark.parametrize("override", [None, "DISABLED"])
@pytest.mark.parametrize("decode", [False, True], ids=["prefill", "decode"])
def test_strategy_matches_network_quantization_and_latency(tmp_path, override, decode):
    options = (
        "--device TEST_DEVICE --decode --query-length 1 --context-length 32 --num-queries 1 2".split()
        if decode
        else list(PREFILL_BATCHES)
    )
    if override:
        options.extend(["--quantize-linear-action", override])
    network = run_report(tmp_path / "network.html", *options)
    strategy = run_report(tmp_path / "strategy.html", *options, "--strategy", "tp=1")
    assert strategy["quantize_linear"] == network["quantize_linear"] == (override or "W8A8_DYNAMIC")
    metric = "itl_ms" if decode else "ttft_ms"
    assert [p[metric] for p in strategy["points"]] == [p["latency_ms"] for p in network["points"]]


def test_repeated_batch_metrics_use_same_suffix_as_trace():
    from types import SimpleNamespace

    runner = SimpleNamespace(perf_models=[])
    config = SimpleNamespace(chrome_trace="trace.json")
    with patch.object(text_generate, "_export_empirical_metrics") as export:
        with text_generate._BatchOutputs(runner, config, True, "metrics.json", None, None) as outputs:
            for batch, label in [(1, "1"), (4, "4"), (1, "1-2")]:
                outputs.before_batch(batch)
                outputs.after_batch(batch, None)
                assert config.chrome_trace == f"trace.batch{label}.json"
                export.assert_called_with(runner, f"metrics.batch{label}.json")
    assert config.chrome_trace == "trace.json"


def test_pipeline_operator_calls_match_both_trace_stages(tmp_path):
    trace = tmp_path / "stages.json"
    opts = "--num-queries 1 --query-length 8 --num-devices 2 --pp-size 2 --num-hidden-layers-override 2".split()
    report = run_report(tmp_path / "pp2.html", *opts, "--chrome-trace-file", str(trace))
    events = json.loads(trace.read_text(encoding="utf-8"))["traceEvents"]
    calls = [e for e in events if e["ph"] == "X" and "static_quant_linear" in e["name"]]
    assert {e["tid"] for e in calls} == {0, 1}
    ops = report["points"][0]["operators"]
    assert sum(op["calls"] for op in ops if "static_quant_linear" in op["name"]) == len(calls)


def test_concurrent_auto_reports_keep_both_contents(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = str(tmp_path / "report.html")
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(text_generate.write_html, path, value, auto=True) for value in ("first", "second")]
        for job in jobs:
            job.result()
    assert {p.read_text(encoding="utf-8") for p in tmp_path.glob("*.html")} == {"first", "second"}
