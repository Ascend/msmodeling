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

"""Reuse real search artifacts while mocking hardware and full-service execution."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from pydantic_settings import SettingsConfigDict

from optix.config.config import OptimizerConfigField, PdDisaggConfig, PdFullServiceConfig, PerformanceIndex, Settings
from optix.optimizer.errors import PdDisaggError
from optix.optimizer.outcome import OptimizationResult
from optix.optimizer.pd_common import PHASES
from optix.optimizer.pd_disagg import OptixPhaseRunner, PdDisaggOrchestrator
from optix.optimizer.pd_results import load_search_results, phase_search_context
from optix.optimizer.plugins.benchmark import AisBench
from optix.optimizer.plugins.simulate import VllmSimulator


def make_settings(output):
    settings = Settings(
        output=output,
        use_request_rate_calibration=False,
        pd_disagg=PdDisaggConfig(
            total_devices=12, prefill_devices_per_instance=4, decode_devices_per_instance=4, top_k=0
        ),
    )
    settings.vllm.command.model = "/models/demo"
    settings.vllm.command.served_model_name = "demo"
    for role in ("prefill", "decode"):
        getattr(settings.pd_disagg, role).target_field = [
            OptimizerConfigField(name="MAX_NUM_SEQS", config_position="run", dtype="int", min=1, max=64, value=16),
            OptimizerConfigField(name="CONCURRENCY", config_position="env", dtype="int", min=1, max=32, value=4),
        ]
    return settings


@pytest.fixture
def source_run(tmp_path):
    settings = make_settings(tmp_path / "source")

    def search(role, _config, output, *, cluster_file=None):
        return OptimizationResult(
            fitness=1,
            params={"MAX_NUM_SEQS": 16 if role == "prefill" else 32, "CONCURRENCY": 4},
            performance_index=PerformanceIndex(
                throughput=2 if role == "prefill" else 1,
                generate_speed=100,
                time_to_first_token=0.3,
                time_per_output_token=None if role == "prefill" else 0.04,
                success_rate=1,
            ),
            service_param_names=("MAX_NUM_SEQS",),
            benchmark_param_names=("CONCURRENCY",),
        ), output / "optional.csv"

    runner = SimpleNamespace(preflight=MagicMock(), run=MagicMock(side_effect=search))
    orchestrator = PdDisaggOrchestrator(settings, "original", runner)
    orchestrator.run()
    return orchestrator.run_dir


def full_service_settings(tmp_path, source):
    settings = make_settings(tmp_path / "new")
    settings.pd_disagg.full_service = PdFullServiceConfig(
        enabled=True,
        search_result_path=source,
        target_field=[
            OptimizerConfigField(name=name, config_position="env", dtype="int", min=1, max=32, value=4)
            for name in ("CONCURRENCY", "REQUESTRATE")
        ],
    )
    return settings


def forbidden_search_runner():
    return SimpleNamespace(
        preflight=MagicMock(side_effect=AssertionError("P/D plugin preflight must be skipped")),
        run=MagicMock(side_effect=AssertionError("P/D search must be skipped")),
    )


def rewrite(path, update):
    data = json.loads(path.read_text(encoding="utf-8"))
    update(data)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("concurrency_name", ["CONCURRENCY", "CUSTOM_CONCURRENCY"])
def test_example_search_artifacts_import_with_load_fields(tmp_path, legacy, concurrency_name):
    template = (
        Path(__file__).resolve().parents[4] / "docs/zh/use_cases/examples/optix_pd_disaggregation/full_pipeline.toml"
    )

    class TemplateSettings(Settings):
        model_config = SettingsConfigDict(**{**Settings.model_config, "toml_file": [template], "extra": "allow"})

    configured = TemplateSettings(output=tmp_path / "source")
    configured.pd_disagg.full_service.enabled = False
    for role in PHASES:
        phase = getattr(configured.pd_disagg, role)
        phase.concurrency_field = concurrency_name
        concurrency = next(field for field in phase.target_field if field.name == "CONCURRENCY")
        concurrency.name = concurrency_name
        prompts = next(field for field in phase.target_field if field.name == "NUM_PROMPTS")
        prompts.dtype_param["target_name"] = concurrency_name

    runner = OptixPhaseRunner(
        configured, runtime_ctx=None, deploy_env=None, bak_path=None, load_breakpoint=False, top_k=0
    )

    def evaluate(_phase, phase_dir, simulator, benchmark, fields):
        return OptimizationResult(
            fitness=1,
            params={field.name: field.value for field in fields},
            performance_index=PerformanceIndex(throughput=10),
            service_param_names=tuple(field.name for field in simulator.data_field),
            benchmark_param_names=tuple(field.name for field in benchmark.data_field),
        ), phase_dir / "data.csv"

    source = PdDisaggOrchestrator(configured, "source", runner)
    with (
        patch.object(runner, "_resolve_and_validate_plugins", return_value=(VllmSimulator, AisBench)),
        patch("optix.optimizer.plugins.simulate.get_settings", return_value=configured),
        patch("optix.optimizer.plugins.benchmark.get_settings", return_value=configured),
        patch.object(VllmSimulator, "update_command"),
        patch.object(AisBench, "update_command"),
        patch.object(AisBench, "_load_model_config"),
        patch.object(runner, "optimize_phase", side_effect=evaluate),
    ):
        source.run()

    def make_legacy(data):
        data["service_params"]["NUM_PROMPTS"] = data["benchmark_params"].pop("NUM_PROMPTS")
        data["search_context"] = phase_search_context(configured, data["name"], legacy=True)

    expected = {}
    for role in PHASES:
        result_path = source.run_dir / role / "phase_result.json"
        data = json.loads(result_path.read_text(encoding="utf-8"))
        assert set(data["service_params"]) == {"MAX_NUM_BATCHED_TOKENS", "MAX_NUM_SEQS"}
        assert set(data["benchmark_params"]) == {concurrency_name, "REQUESTRATE", "NUM_PROMPTS"}
        expected[role] = data
        if legacy:
            rewrite(result_path, make_legacy)

    configured.output = tmp_path / "import"
    configured.pd_disagg.full_service.enabled = True
    configured.pd_disagg.full_service.search_result_path = source.run_dir
    import_runner = forbidden_search_runner()
    with patch("optix.optimizer.pd_full_service.OptixFullServiceRunner") as full:
        full.return_value.run.return_value = {"status": "success", "slo_met": True}
        summary = PdDisaggOrchestrator(configured, "import", import_runner).run()
    assert summary["status"] == "completed"
    assert summary["search_results_import"]["serving_context_verified"]
    import_runner.run.assert_not_called()
    results = full.return_value.run.call_args.args[0]
    for role in PHASES:
        assert results[role].service_params == expected[role]["service_params"]
        assert results[role].benchmark_params == expected[role]["benchmark_params"]
        assert results[role].search_context == expected[role]["search_context"]


@pytest.mark.parametrize("summary_file", [False, True])
def test_import_goes_directly_to_full_service_and_replans_budget(tmp_path, source_run, summary_file):
    snapshot = {path: path.read_bytes() for path in source_run.rglob("*") if path.is_file()}
    source = source_run / "pd_disagg_summary.json" if summary_file else source_run
    settings = full_service_settings(tmp_path, source)
    settings.pd_disagg.total_devices = 16
    settings.pd_disagg.top_k = 3
    settings.pd_disagg.prefill.benchmark_policy = "uninstalled_search_only_plugin"
    settings.pd_disagg.prefill.benchmark_run_count = 3
    runner = forbidden_search_runner()
    orchestrator = PdDisaggOrchestrator(settings, "imported", runner)
    with patch("optix.optimizer.pd_full_service.OptixFullServiceRunner") as full:
        full.return_value.run.return_value = {"status": "success", "slo_met": False}
        summary = orchestrator.run()
    runner.preflight.assert_not_called()
    runner.run.assert_not_called()
    full.return_value.preflight.assert_called_once()
    results, allocation, output = full.return_value.run.call_args.args
    assert results["prefill"].service_params == {"MAX_NUM_SEQS": 16}
    assert results["decode"].service_params == {"MAX_NUM_SEQS": 32}
    assert results["prefill"].performance_index.time_per_output_token is None
    assert allocation["used_devices"] == 16 and allocation["decode"] == 3
    assert output == orchestrator.run_dir / "full_service"
    assert summary["status"] == "completed" and summary["search_results_import"]["serving_context_verified"]
    assert summary["search_results_import"]["run_id"] == "original"
    for role in ("prefill", "decode"):
        saved = json.loads((orchestrator.run_dir / role / "phase_result.json").read_text(encoding="utf-8"))
        assert saved["service_params"] == results[role].service_params
    report = Path(summary["artifacts"]["final_report"]).read_text(encoding="utf-8")
    assert "导入运行 original，本轮未重新执行单侧搜索" in report
    assert "每个候选压测轮数：3" not in report
    assert all(path.read_bytes() == data for path, data in snapshot.items())


def test_full_service_failure_can_be_imported_again_without_search(tmp_path, source_run):
    settings = full_service_settings(tmp_path, source_run)
    runner = forbidden_search_runner()
    failed = PdDisaggOrchestrator(settings, "failed", runner)
    with patch("optix.optimizer.pd_full_service.OptixFullServiceRunner") as full:
        full.return_value.run.side_effect = RuntimeError("deployment failed")
        with pytest.raises(PdDisaggError, match="deployment failed"):
            failed.run()
        source_summary = failed.summary_path.read_bytes()
        saved = json.loads(source_summary)
        assert saved["prefill"]["status"] == saved["decode"]["status"] == "success"
        assert saved["failed_phase"] == "full_service"
        settings.pd_disagg.full_service.search_result_path = failed.summary_path
        full.return_value.run.side_effect = None
        full.return_value.run.return_value = {"status": "success", "slo_met": True}
        summary = PdDisaggOrchestrator(settings, "retried", runner).run()
    assert summary["status"] == "completed"
    assert summary["search_results_import"]["run_id"] == "failed"
    assert failed.summary_path.read_bytes() == source_summary
    runner.run.assert_not_called()


def test_import_supports_legacy_artifacts_without_search_context(tmp_path, source_run):
    for role in ("prefill", "decode"):
        rewrite(source_run / role / "phase_result.json", lambda data: data.pop("search_context"))
    settings = full_service_settings(tmp_path, source_run)
    with patch("optix.optimizer.pd_results.logger.warning") as warning:
        results, provenance = load_search_results(source_run, settings)
    assert warning.call_count == 2
    assert not provenance["serving_context_verified"]
    assert results["decode"].qps == 1


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_import_rejects_incomplete_phase_before_full_service(tmp_path, source_run, role):
    rewrite(source_run / "pd_disagg_summary.json", lambda data: data[role].update(status="failed"))
    settings = full_service_settings(tmp_path, source_run)
    orchestrator = PdDisaggOrchestrator(settings, "invalid", forbidden_search_runner())
    with patch("optix.optimizer.pd_full_service.OptixFullServiceRunner") as full:
        with pytest.raises(PdDisaggError, match="not completed successfully"):
            orchestrator.run()
    full.assert_not_called()
    summary = json.loads(orchestrator.summary_path.read_text(encoding="utf-8"))
    assert summary["failed_phase"] == "search_result_import"


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"name": "prefill"}, "phase name"),
        ({"service_params": None}, "explicit service_params"),
        ({"service_params": {}}, "missing fields"),
        ({"service_params": {"CONCURRENCY": 4}}, "load fields"),
        ({"service_params": {"UNKNOWN": 4}}, "absent from"),
        ({"service_params": {"MAX_NUM_SEQS": 1}}, "do not match best_params"),
        ({"benchmark_params": {"MAX_NUM_SEQS": 32}}, "disjoint"),
        ({"qps": 0}, "finite and positive"),
        ({"qps": float("inf")}, "finite and positive"),
        ({"qps": 2}, "match the measured"),
        ({"fitness": float("nan")}, "fitness must be finite"),
        ({"fitness": "inf"}, "fitness must be finite"),
        ({"fitness": "-inf"}, "fitness must be finite"),
        ({"performance_index": {}}, "match the measured"),
    ],
)
def test_import_rejects_invalid_saved_parameters_and_metrics(tmp_path, source_run, updates, message):
    rewrite(source_run / "decode/phase_result.json", lambda data: data.update(updates))
    with pytest.raises(PdDisaggError, match=message):
        load_search_results(source_run, full_service_settings(tmp_path, source_run))


@pytest.mark.parametrize("corruption", ["missing", "invalid_json", "array"])
def test_import_rejects_unreadable_phase_artifact(tmp_path, source_run, corruption):
    path = source_run / "decode/phase_result.json"
    if corruption == "missing":
        path.unlink()
    else:
        path.write_text("[" if corruption == "invalid_json" else "[]", encoding="utf-8")
    with pytest.raises(PdDisaggError, match="Cannot import P/D search result"):
        load_search_results(source_run, full_service_settings(tmp_path, source_run))


@pytest.mark.parametrize("change", ["model", "parallel", "devices", "env", "fields"])
def test_import_rejects_changed_serving_context(tmp_path, source_run, change):
    settings = full_service_settings(tmp_path, source_run)
    if change == "model":
        settings.vllm.command.model = "/models/other"
    elif change == "parallel":
        settings.pd_disagg.decode.simulator_command_overrides["others"] = "--tensor-parallel-size 2"
    elif change == "devices":
        settings.pd_disagg.decode_devices_per_instance = 8
    elif change == "env":
        settings.vllm.env["VLLM_CHANGED"] = "1"
    else:
        settings.pd_disagg.decode.target_field[0].config_position = "env"
    with pytest.raises(PdDisaggError, match="differ from the current settings"):
        load_search_results(source_run, settings)


def test_import_supports_moved_runs_and_changed_local_endpoint(tmp_path, source_run):
    moved = tmp_path / "copied"
    shutil.copytree(source_run, moved)
    settings = full_service_settings(tmp_path, moved)
    settings.vllm.command.host = "192.0.2.123"
    settings.vllm.command.port = "9999"
    results, _ = load_search_results(moved / "pd_disagg_summary.json", settings)
    assert results["prefill"].qps == 2


def test_import_refuses_to_overwrite_the_source_run(tmp_path, source_run):
    settings = full_service_settings(tmp_path, source_run)
    settings.output = source_run.parent.parent
    original = (source_run / "pd_disagg_summary.json").read_bytes()
    with pytest.raises(PdDisaggError, match="different run directories"):
        PdDisaggOrchestrator(settings, "original", forbidden_search_runner()).run()
    assert (source_run / "pd_disagg_summary.json").read_bytes() == original


def test_disabled_full_service_retains_import_path_without_using_it(tmp_path):
    settings = full_service_settings(tmp_path, tmp_path / "not-present")
    settings.pd_disagg.full_service.enabled = False
    runner = SimpleNamespace(preflight=MagicMock(), run=MagicMock(side_effect=RuntimeError("new search")))
    with pytest.raises(PdDisaggError, match="new search"):
        PdDisaggOrchestrator(settings, "new-search", runner).run()
    runner.preflight.assert_called_once()
    assert runner.run.call_args.args[0] == "prefill"


def test_import_rejects_missing_summary(tmp_path, source_run):
    (source_run / "pd_disagg_summary.json").unlink()
    with pytest.raises(PdDisaggError, match="pd_disagg_summary.json"):
        load_search_results(source_run, full_service_settings(tmp_path, source_run))


def test_import_path_is_optional_and_accepts_string_paths():
    assert PdFullServiceConfig().search_result_path is None
    phase = PdFullServiceConfig(search_result_path="previous run/pd_disagg_summary.json")
    assert phase.search_result_path == Path("previous run/pd_disagg_summary.json")
