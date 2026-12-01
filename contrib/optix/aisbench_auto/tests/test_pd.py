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
"""Exercise PD routing, native subprocesses, refinement and endpoint restoration."""

import ast
import json
import os
import py_compile
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from aisbench_auto.benchmark import AisBenchAuto
from aisbench_auto.config import AisBenchAutoConfig, AisBenchAutoSettings
from aisbench_auto.endpoint import bind_endpoint

import optix.config.config as config_module
from optix.config.config import OptimizerConfigField, PdFullServiceConfig, map_param_with_value
from optix.deploy_env import RuntimeContext
from optix.optimizer.errors import BenchmarkResultError
from optix.optimizer.pd_disagg import OptixPhaseRunner
from optix.optimizer.pd_full_service import OptixFullServiceRunner
from optix.optimizer.scheduler import Scheduler

TOOL_CONFIG = (
    b"# Keep tool settings and comments.\r\n"
    b"HOST_IP = '127.0.0.1'  # Endpoint\r\n"
    b"HOST_PORT: str = '9715'\r\n"
    b"MODEL_NAME = 'old-model'\r\n"
    b"MODEL_PATH = '/weights/model'\r\n"
    b"URL = ''\r\n"
    b"POD_INFO = ['192.0.2.20:9000']\r\n"
)

TOOL_SCRIPT = """import argparse, json
from pathlib import Path
import config
p = argparse.ArgumentParser()
p.add_argument('--concurrency', type=int)
p.add_argument('--request_rate', type=float)
p.add_argument('--output_len', type=int, default=32)
p.add_argument('--fail', action='store_true')
a, _ = p.parse_known_args()
record = dict(host=config.HOST_IP, port=config.HOST_PORT, model=config.MODEL_NAME,
              concurrency=a.concurrency, rate=a.request_rate, output_len=a.output_len)
with Path('calls.jsonl').open('a') as f:
    f.write(json.dumps(record) + '\\n')
if a.fail:
    raise SystemExit(17)
out = Path('out/run/performances/model')
out.mkdir(parents=True)
# The first trial fails TTFT; later trials allow refinement to find a better load.
first = len(Path('calls.jsonl').read_text().splitlines()) == 1
ttft, tpot = (700, 80) if first else (120, 2.5)
csv = f'Performance Parameters,Average\\nTTFT,{ttft} ms\\n'
if a.output_len > 1:
    csv += f'TPOT,{tpot} ms\\n'
(out / 'result.csv').write_text(csv)
(out / 'result.json').write_text(json.dumps({
    'Total Requests': {'total': 8}, 'Success Requests': {'total': 8},
    'Request Throughput': {'total': '4 req/s'},
    'Output Token Throughput': {'total': '200 token/s'},
    'Concurrency': {'total': a.concurrency}, 'Max Concurrency': {'total': 16}}))
"""


def load_fields():
    return [
        OptimizerConfigField(name="CONCURRENCY", config_position="env", dtype="int", min=1, max=16, value=8),
        OptimizerConfigField(name="REQUESTRATE", config_position="env", dtype="float", min=0, max=16, value=0),
    ]


@pytest.fixture
def case(tmp_path, monkeypatch):
    tool = tmp_path / "tool"
    tool.mkdir()
    script = tool / "aisbench_test.py"
    script.write_text(TOOL_SCRIPT, encoding="utf-8")
    config = tool / "config.py"
    config.write_bytes(TOOL_CONFIG)
    configured = AisBenchAutoSettings(
        output=tmp_path / "optix",
        use_request_rate_calibration=False,
        skip_pso=True,
        max_fine_tune=2,
        aisbench_auto=AisBenchAutoConfig(
            work_path=tmp_path,
            output_path="out",
            command={"executable": sys.executable, "script": "tool/aisbench_test.py"},
            target_field=load_fields(),
        ),
    )
    for phase in (configured.pd_disagg.prefill, configured.pd_disagg.decode):
        phase.benchmark_policy = "aisbench_auto"
        phase.target_field = load_fields()
    monkeypatch.setattr(config_module, "settings", configured)
    context = RuntimeContext(False, None, Path(sys.executable))
    runner = OptixPhaseRunner(
        configured, runtime_ctx=context, deploy_env=dict(os.environ), bak_path=None, load_breakpoint=False, top_k=1
    )
    benchmarks = []

    def benchmark(**kwargs):
        result = AisBenchAuto(config=configured.aisbench_auto, **kwargs)
        benchmarks.append(result)
        return result

    simulator = MagicMock(data_field=())
    simulator.config.target_field = []
    monkeypatch.setattr(runner, "_resolve_and_validate_plugins", lambda *args: (lambda **kwargs: simulator, benchmark))
    yield SimpleNamespace(
        runner=runner, config=config, simulator=simulator, benchmarks=benchmarks, root=tmp_path, settings=configured
    )
    for result in benchmarks:
        result.stop()
        result.restore_service_endpoint()


def native_trial(scheduler, params, fields, **kwargs):
    scheduler.simulate_run_info = map_param_with_value(params, fields)
    scheduler.benchmark.run(scheduler.simulate_run_info)
    assert scheduler.benchmark.process.wait(timeout=10) in (0, 17)
    return scheduler.benchmark.get_performance_index()


@pytest.mark.parametrize("phase_name", ["prefill", "decode"])
def test_single_side_search_and_refinement_use_native_tool(case, phase_name):
    phase = getattr(case.settings.pd_disagg, phase_name)
    phase.benchmark_command_overrides = {"others": f"--output_len {1 if phase_name == 'prefill' else 32}"}
    phase_dir = case.root / "optix" / phase_name
    phase_dir.mkdir(parents=True)
    with (
        patch.object(Scheduler, "run", autospec=True, side_effect=native_trial),
        patch.object(Scheduler, "run_benchmark_only", autospec=True, side_effect=native_trial) as refine,
        patch.object(Scheduler, "save_result"),
    ):
        result, _ = case.runner.run(phase_name, phase, phase_dir)
    calls = [json.loads(line) for line in (case.root / "calls.jsonl").read_text().splitlines()]
    assert len(calls) >= 2
    assert refine.call_count >= 1
    assert all(call["output_len"] == (1 if phase_name == "prefill" else 32) for call in calls)
    assert result.performance_index.throughput == 4
    assert (result.performance_index.time_per_output_token is None) == (phase_name == "prefill")
    assert case.config.read_bytes() == TOOL_CONFIG
    assert case.settings.aisbench_auto.command.others == ""


@pytest.mark.parametrize("fail", [False, True])
def test_full_service_binds_proxy_for_all_trials_and_restores_config(case, fail):
    phase = PdFullServiceConfig(
        enabled=True,
        benchmark_policy="aisbench_auto",
        benchmark_run_count=1,
        ttft_slo=0.5,
        target_field=load_fields(),
        benchmark_command_overrides={"others": "--fail" if fail else "--output_len 32"},
    )
    case.settings.pd_disagg.full_service = phase
    runner = OptixFullServiceRunner(case.runner)
    runner.cluster_config = SimpleNamespace(nodes=[])
    proxy = SimpleNamespace(bind_ip="192.0.2.10", service_port=8000)
    case.simulator.config = SimpleNamespace(proxy=proxy, target_field=[], model_dump=lambda **kwargs: {})
    plans = {role: {"model": "/weights/model", "served_model_name": "pd-model"} for role in ("prefill", "decode")}
    with (
        patch.object(runner, "_plans", return_value=plans),
        patch.object(Scheduler, "run", autospec=True, side_effect=lambda s, p, f: start_service(s, p, f)),
        patch.object(Scheduler, "run_benchmark_only", autospec=True, side_effect=native_trial) as refine,
        patch.object(Scheduler, "save_result"),
    ):
        if fail:
            with pytest.raises(BenchmarkResultError):
                runner.run({}, {"prefill_devices": 1, "decode_devices": 1}, case.root / "full_service")
        else:
            result = runner.run({}, {"prefill_devices": 1, "decode_devices": 1}, case.root / "full_service")
            assert result["slo_met"]
            assert refine.call_count >= 1
    calls = [json.loads(line) for line in (case.root / "calls.jsonl").read_text().splitlines()]
    assert all((call["host"], call["port"], call["model"]) == ("192.0.2.10", "8000", "pd-model") for call in calls)
    case.simulator.run.assert_called_once()
    case.simulator.stop.assert_called()
    assert case.config.read_bytes() == TOOL_CONFIG


def start_service(scheduler, params, fields):
    scheduler.simulator.run(fields)
    return native_trial(scheduler, params, fields)


@pytest.mark.parametrize("url", ["", "https://old:9715/v1/chat/completions?q=1"])
def test_binding_preserves_unrelated_settings_and_url_path(url):
    source = TOOL_CONFIG.replace(b"URL = ''", f"URL = {url!r}".encode())
    bound = bind_endpoint(source, host="2001:db8::1", port=8000, model="new-model")
    values = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(bound).body
        if isinstance(node, ast.Assign)
    }
    assert values["HOST_IP"] == "2001:db8::1"
    assert values["MODEL_NAME"] == "new-model"
    assert values["URL"] == ("http://[2001:db8::1]:8000/v1/chat/completions?q=1" if url else "")
    assert b"MODEL_PATH = '/weights/model'\r\n" in bound
    assert b"POD_INFO = ['192.0.2.20:9000']\r\n" in bound
    assert b"# Endpoint\r\n" in bound


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        (b"HOST_PORT = 9715", b"HOST_PORT = 8000"),
        (b"HOST_PORT: int = 9715", b"HOST_PORT: int = 8000"),
        (b"HOST_PORT: str = '9715'", b"HOST_PORT: str = '8000'"),
    ],
)
def test_binding_preserves_the_port_literal_type(original, expected):
    source = TOOL_CONFIG.replace(b"HOST_PORT: str = '9715'", original)
    bound = bind_endpoint(source, host="192.0.2.10", port=8000, model="pd-model")
    assert expected + b"\r\n" in bound


@pytest.mark.parametrize(
    "source",
    [
        b"HOST_IP = 'old'\nHOST_PORT = '1'\n",
        TOOL_CONFIG + b"HOST_IP = 'duplicate'\n",
        TOOL_CONFIG.replace(b"HOST_IP =", b"HOST_IP = OTHER ="),
        TOOL_CONFIG.replace(b"URL = ''", b"URL = build_url()"),
    ],
)
def test_binding_rejects_ambiguous_config_without_changing_file(case, source):
    case.config.write_bytes(source)
    benchmark = case.runner._resolve_and_validate_plugins()[1](
        runtime_ctx=case.runner.runtime_ctx, deploy_env=case.runner.deploy_env
    )
    with pytest.raises(ValueError):
        benchmark.bind_service_endpoint(host="192.0.2.10", port=8000, model="pd-model")
    assert case.config.read_bytes() == source


def test_binding_invalidates_cached_config_and_restores_original(case):
    py_compile.compile(str(case.config), doraise=True)
    benchmark = case.runner._resolve_and_validate_plugins()[1](
        runtime_ctx=case.runner.runtime_ctx, deploy_env=case.runner.deploy_env
    )
    benchmark.bind_service_endpoint(host="192.0.2.10", port=8000, model="pd-model")
    assert not list((case.config.parent / "__pycache__").glob("config.*.pyc"))
    benchmark.run(load_fields())
    assert benchmark.process.wait(timeout=10) == 0
    benchmark.restore_service_endpoint()
    assert not list((case.config.parent / "__pycache__").glob("config.*.pyc"))
    assert case.config.read_bytes() == TOOL_CONFIG


def test_binding_uses_script_path_independently_of_command_arguments(case):
    benchmark = case.runner._resolve_and_validate_plugins()[1](
        runtime_ctx=case.runner.runtime_ctx, deploy_env=case.runner.deploy_env
    )
    benchmark.command.insert(1, "-u")
    try:
        benchmark.bind_service_endpoint(host="192.0.2.10", port=8000, model="pd-model")
        assert b"192.0.2.10" in case.config.read_bytes()
    finally:
        benchmark.restore_service_endpoint()


def test_binding_does_not_execute_config(case):
    original = TOOL_CONFIG + b"\nraise RuntimeError('must not import config in the controller')\n"
    case.config.write_bytes(original)
    benchmark = case.runner._resolve_and_validate_plugins()[1](
        runtime_ctx=case.runner.runtime_ctx, deploy_env=case.runner.deploy_env
    )
    benchmark.bind_service_endpoint(host="192.0.2.10", port=8000, model="pd-model")
    benchmark.restore_service_endpoint()
    assert case.config.read_bytes() == original


def test_rebinding_restores_original_instead_of_previous_proxy(case):
    benchmark = case.runner._resolve_and_validate_plugins()[1](
        runtime_ctx=case.runner.runtime_ctx, deploy_env=case.runner.deploy_env
    )
    benchmark.bind_service_endpoint(host="192.0.2.10", port=8000, model="first-model")
    benchmark.bind_service_endpoint(host="192.0.2.11", port=8001, model="second-model")
    assert b"192.0.2.11" in case.config.read_bytes()
    benchmark.restore_service_endpoint()
    benchmark.restore_service_endpoint()
    assert case.config.read_bytes() == TOOL_CONFIG


def test_full_service_setup_failure_restores_bound_config(case):
    case.settings.pd_disagg.full_service = PdFullServiceConfig(
        enabled=True, benchmark_policy="aisbench_auto", target_field=load_fields()
    )
    runner = OptixFullServiceRunner(case.runner)
    case.simulator.config.proxy = SimpleNamespace(bind_ip="192.0.2.10", service_port=8000)
    benchmark_cls = case.runner._resolve_and_validate_plugins()[1]
    plans = {"decode": {"served_model_name": "pd-model"}}
    with (
        patch.object(case.runner, "_set_data_fields", side_effect=RuntimeError("invalid load fields")),
        pytest.raises(RuntimeError, match="invalid load fields"),
    ):
        runner._benchmark(benchmark_cls, case.simulator, plans)
    assert case.config.read_bytes() == TOOL_CONFIG


def test_binding_preserves_non_ascii_source_offsets():
    original = TOOL_CONFIG.replace(b"HOST_IP = '127.0.0.1'", "label = '测试'; HOST_IP = '127.0.0.1'".encode())
    bound = bind_endpoint(original, host="192.0.2.10", port=8000, model="pd-model")
    assert "label = '测试'; HOST_IP = '192.0.2.10'".encode() in bound
