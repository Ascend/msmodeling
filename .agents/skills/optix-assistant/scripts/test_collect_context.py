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

"""Ownership: shared-precheck (test). Unit tests for collect_context.py.

验证 Round 0 的环境事实与确认负载采集契约，不生成搜索空间。
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("collect_context.py")


def load_module():
    spec = importlib.util.spec_from_file_location("collect_context", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("engine", ["vllm", "mindie"])
def test_collect_facts_without_planning_or_recommendation_artifacts(tmp_path, engine):
    config = tmp_path / "config.toml"
    config.write_text(
        f'optimizer_strategy = "agent"\n[{engine}]\n'
        f'[[{engine}.target_field]]\nname="tp"\ndtype="int"\nmin=1\nmax=8\nvalue=8\nconfig_position="run"\n'
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "model_type": "qwen3_moe",
                    "num_experts": 64,
                    "num_hidden_layers": 48,
                    "num_nextn_predict_layers": 1,
                }
            }
        )
    )
    run = tmp_path / "run"
    before = config.read_bytes()
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run-dir",
            str(run),
            "--config-toml",
            str(config),
            "--engine",
            engine,
            "--world-size",
            "8",
            "--model-path",
            str(model),
            "--input-len",
            "1024",
            "--output-len",
            "256",
            "--num-requests",
            "100",
            "--concurrency-min",
            "1",
            "--concurrency-max",
            "8",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    context = json.loads((run / "context.json").read_text())
    assert not {"search_space", "knowledge", "planning", "config_handoff"} & context.keys()
    assert context["source"]["config_toml"] == str(config.resolve())
    assert context["model_info"]["is_moe"] is True
    assert context["model_info"]["mtp_num_hidden_layers"] == 1
    assert context["benchmark_spec_confirmed"] is True
    assert context["benchmark_spec"]["concurrency_range"] == [1, 8]
    assert config.read_bytes() == before
    assert {p.name for p in run.iterdir()} == {"context.json"}
    from check_search_space import check_parameters

    assert not [issue for issue in check_parameters(context) if issue["level"] == "error"]
    assert "search_space" not in context


def test_vendor_preset_written_when_model_matches(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(
        'optimizer_strategy = "pso"\n[vllm]\n'
        '[[vllm.target_field]]\nname="tp"\ndtype="int"\nmin=1\nmax=8\nvalue=8\nconfig_position="run"\n'
    )
    run = tmp_path / "run"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run-dir",
            str(run),
            "--config-toml",
            str(config),
            "--engine",
            "vllm",
            "--world-size",
            "8",
            "--model-name",
            "MiniMax-M2",
            "--input-len",
            "3500",
            "--output-len",
            "1500",
            "--num-requests",
            "100",
            "--concurrency",
            "8",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    context = json.loads((run / "context.json").read_text())
    vendor_preset = context["knowledge"]["vendor_preset"]
    assert vendor_preset["model"] == "MiniMax-M2"
    assert vendor_preset["scenario_id"]
    for key in ("params", "env", "additional_config"):
        assert isinstance(vendor_preset[key], dict) and vendor_preset[key]
    assert vendor_preset["hardware"]["actual_world_size"] == 8
    assert "search_space" not in context


def test_missing_config_fails_without_writing_context(tmp_path):
    run = tmp_path / "run"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run-dir",
            str(run),
            "--engine",
            "vllm",
            "--world-size",
            "8",
            "--config-toml",
            str(tmp_path / "missing.toml"),
        ],
        capture_output=True,
    )
    assert result.returncode != 0
    assert not (run / "context.json").exists()


def test_recollection_keeps_search_space_and_constraint_expressions(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(
        'optimizer_strategy = "agent"\n[vllm]\n'
        '[[vllm.target_field]]\nname="tp"\ndtype="int"\nmin=1\nmax=8\nvalue=8\nconfig_position="run"\n'
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    run = tmp_path / "run"
    args = [
        sys.executable,
        str(SCRIPT),
        "--run-dir",
        str(run),
        "--config-toml",
        str(config),
        "--engine",
        "vllm",
        "--world-size",
        "8",
        "--model-path",
        str(model),
        "--input-len",
        "1024",
        "--output-len",
        "256",
        "--num-requests",
        "100",
        "--concurrency",
        "8",
    ]
    first = subprocess.run(args, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    built = json.loads((run / "context.json").read_text())
    built["search_space"] = {
        "parameters": [
            {"name": "MAX_NUM_SEQS", "config_position": "run", "dtype": "int", "min": 1, "max": 128, "default": 32},
            {"name": "CONCURRENCY", "config_position": "env", "dtype": "int", "min": 8, "max": 8, "default": 8},
        ],
        "constants": [],
    }
    built["constraints"]["expressions"] = ["MAX_NUM_SEQS * CONCURRENCY <= 1024"]
    (run / "context.json").write_text(json.dumps(built))

    second = subprocess.run(args, capture_output=True, text=True)
    assert second.returncode == 0, second.stderr
    recollected = json.loads((run / "context.json").read_text())
    assert recollected["search_space"] == built["search_space"]
    assert recollected["constraints"]["expressions"] == ["MAX_NUM_SEQS * CONCURRENCY <= 1024"]
    assert recollected["constraints"]["world_size"] == 8


def test_recollection_with_changed_facts_requires_new_run(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(
        'optimizer_strategy = "agent"\n[vllm]\n'
        '[[vllm.target_field]]\nname="tp"\ndtype="int"\nmin=1\nmax=8\nvalue=8\nconfig_position="run"\n'
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    run = tmp_path / "run"
    first = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run-dir",
            str(run),
            "--config-toml",
            str(config),
            "--engine",
            "vllm",
            "--world-size",
            "8",
            "--model-path",
            str(model),
            "--input-len",
            "1024",
            "--output-len",
            "256",
            "--num-requests",
            "100",
            "--concurrency",
            "8",
        ],
        capture_output=True,
        text=True,
    )
    assert first.returncode == 0, first.stderr
    built = json.loads((run / "context.json").read_text())
    built["search_space"] = {"parameters": [], "constants": []}
    built["constraints"]["expressions"] = ["MAX_NUM_SEQS * CONCURRENCY <= 1024"]
    (run / "context.json").write_text(json.dumps(built))

    changed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run-dir",
            str(run),
            "--config-toml",
            str(config),
            "--engine",
            "vllm",
            "--world-size",
            "4",
            "--model-path",
            str(model),
            "--input-len",
            "1024",
            "--output-len",
            "256",
            "--num-requests",
            "100",
            "--concurrency",
            "8",
        ],
        capture_output=True,
        text=True,
    )
    assert changed.returncode != 0
    assert "(hardware)" in changed.stderr
    assert "start a separate run" in changed.stderr
    survived = json.loads((run / "context.json").read_text())
    assert survived["search_space"] == built["search_space"]
    assert survived["constraints"]["expressions"] == ["MAX_NUM_SEQS * CONCURRENCY <= 1024"]


def test_recollection_with_changed_workload_keeps_search_space(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(
        'optimizer_strategy = "agent"\n[vllm]\n'
        '[[vllm.target_field]]\nname="tp"\ndtype="int"\nmin=1\nmax=8\nvalue=8\nconfig_position="run"\n'
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    run = tmp_path / "run"

    def collect(input_len, concurrency):
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--run-dir",
                str(run),
                "--config-toml",
                str(config),
                "--engine",
                "vllm",
                "--world-size",
                "8",
                "--model-path",
                str(model),
                "--input-len",
                str(input_len),
                "--output-len",
                "256",
                "--num-requests",
                "100",
                "--concurrency",
                str(concurrency),
            ],
            capture_output=True,
            text=True,
        )

    first = collect(1024, 8)
    assert first.returncode == 0, first.stderr
    built = json.loads((run / "context.json").read_text())
    built["search_space"] = {
        "parameters": [
            {"name": "MAX_NUM_SEQS", "config_position": "run", "dtype": "int", "min": 1, "max": 128, "default": 32},
            {"name": "CONCURRENCY", "config_position": "env", "dtype": "int", "min": 8, "max": 8, "default": 8},
        ],
        "constants": [],
    }
    built["constraints"]["expressions"] = ["MAX_NUM_SEQS * CONCURRENCY <= 1024"]
    (run / "context.json").write_text(json.dumps(built))

    second = collect(2048, 8)
    assert second.returncode == 0, second.stderr
    recollected = json.loads((run / "context.json").read_text())
    assert recollected["search_space"] == built["search_space"]
    assert recollected["constraints"]["expressions"] == ["MAX_NUM_SEQS * CONCURRENCY <= 1024"]
    assert recollected["benchmark_spec"]["input_len_avg"] == 2048
    assert recollected["benchmark_spec"]["concurrency"] == 8
    assert "WARNING: benchmark_spec changed" in second.stderr


@pytest.mark.parametrize(
    "payload",
    ['{"run_id": "run", "sear', b"\xff\xfe\x00garbage", b"[]", '["search_space"]'],
    ids=["truncated-json", "binary-garbage", "json-array-empty", "json-array-elem"],
)
def test_recollection_with_corrupted_context_requires_actionable_error(tmp_path, payload):
    config = tmp_path / "config.toml"
    config.write_text(
        'optimizer_strategy = "agent"\n[vllm]\n'
        '[[vllm.target_field]]\nname="tp"\ndtype="int"\nmin=1\nmax=8\nvalue=8\nconfig_position="run"\n'
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    run = tmp_path / "run"
    first = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run-dir",
            str(run),
            "--config-toml",
            str(config),
            "--engine",
            "vllm",
            "--world-size",
            "8",
            "--model-path",
            str(model),
            "--input-len",
            "1024",
            "--output-len",
            "256",
            "--num-requests",
            "100",
            "--concurrency",
            "8",
        ],
        capture_output=True,
        text=True,
    )
    assert first.returncode == 0, first.stderr
    if isinstance(payload, bytes):
        (run / "context.json").write_bytes(payload)
    else:
        (run / "context.json").write_text(payload)

    corrupted = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--run-dir",
            str(run),
            "--config-toml",
            str(config),
            "--engine",
            "vllm",
            "--world-size",
            "8",
            "--model-path",
            str(model),
            "--input-len",
            "1024",
            "--output-len",
            "256",
            "--num-requests",
            "100",
            "--concurrency",
            "8",
        ],
        capture_output=True,
        text=True,
    )
    assert corrupted.returncode != 0
    assert str(run / "context.json") in corrupted.stderr
    assert "back up, repair or remove it, then re-collect" in corrupted.stderr
    assert (run / "context.json").read_bytes() == (payload if isinstance(payload, bytes) else payload.encode())


def test_draft_path_is_not_reclassified_as_eagle(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_config": {"speculative_model": "draft"}}))
    info = load_module()._read_model_info(tmp_path)
    assert info["speculative_model_path"] == "draft"
    assert not info["eagle_head_path"]


def _recollection_env(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(
        'optimizer_strategy = "agent"\n[vllm]\n'
        '[[vllm.target_field]]\nname="tp"\ndtype="int"\nmin=1\nmax=8\nvalue=8\nconfig_position="run"\n'
    )
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    run = tmp_path / "run"
    return config, model, run


def _collect_args(run, config, model, concurrency):
    return [
        sys.executable,
        str(SCRIPT),
        "--run-dir",
        str(run),
        "--config-toml",
        str(config),
        "--engine",
        "vllm",
        "--world-size",
        "8",
        "--model-path",
        str(model),
        "--input-len",
        "1024",
        "--output-len",
        "256",
        "--num-requests",
        "100",
        "--concurrency",
        str(concurrency),
    ]


def _seed_space(run):
    built = json.loads((run / "context.json").read_text())
    built["search_space"] = {
        "parameters": [
            {"name": "MAX_NUM_SEQS", "config_position": "run", "dtype": "int", "min": 1, "max": 128, "default": 32},
            {"name": "CONCURRENCY", "config_position": "env", "dtype": "int", "min": 8, "max": 8, "default": 8},
        ],
        "constants": [],
    }
    built["constraints"]["expressions"] = ["MAX_NUM_SEQS * CONCURRENCY <= 1024"]
    (run / "context.json").write_text(json.dumps(built))
    return built


def test_recollection_ignores_non_space_config_changes(tmp_path):
    """hepeixian #1275: budget-only config edits must not force a new run."""
    config, model, run = _recollection_env(tmp_path)
    first = subprocess.run(_collect_args(run, config, model, 8), capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    built = _seed_space(run)

    config.write_text(
        'optimizer_strategy = "agent"\n\n'
        "[agent_optimizer]\nmax_rounds = 16\n\n"
        '[vllm]\n'
        '[[vllm.target_field]]\nname="tp"\ndtype="int"\nmin=1\nmax=8\nvalue=8\nconfig_position="run"\n'
    )
    second = subprocess.run(_collect_args(run, config, model, 8), capture_output=True, text=True)
    assert second.returncode == 0, second.stderr
    recollected = json.loads((run / "context.json").read_text())
    assert recollected["search_space"] == built["search_space"]
    assert recollected["constraints"]["expressions"] == ["MAX_NUM_SEQS * CONCURRENCY <= 1024"]
    assert recollected["budgets"]["max_rounds"] == 16
    assert recollected["search_space_sha256"] == built["search_space_sha256"]


def test_recollection_with_changed_target_fields_requires_new_run(tmp_path):
    """hepeixian #1275: changed space-building inputs still gate the carry-over."""
    config, model, run = _recollection_env(tmp_path)
    first = subprocess.run(_collect_args(run, config, model, 8), capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    built = _seed_space(run)

    config.write_text(
        'optimizer_strategy = "agent"\n[vllm]\n'
        '[[vllm.target_field]]\nname="tp"\ndtype="int"\nmin=1\nmax=16\nvalue=8\nconfig_position="run"\n'
    )
    second = subprocess.run(_collect_args(run, config, model, 8), capture_output=True, text=True)
    assert second.returncode != 0
    assert "search_space_sha256" in second.stderr
    assert "start a separate run" in second.stderr
    survived = json.loads((run / "context.json").read_text())
    assert survived["search_space"] == built["search_space"]
    assert survived["constraints"]["expressions"] == ["MAX_NUM_SEQS * CONCURRENCY <= 1024"]


def test_recollection_with_fixed_concurrency_conflict_requires_alignment(tmp_path):
    """hepeixian #1275: inherited space pinned to the old concurrency must fail fast."""
    config, model, run = _recollection_env(tmp_path)
    first = subprocess.run(_collect_args(run, config, model, 8), capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    _seed_space(run)

    second = subprocess.run(_collect_args(run, config, model, 16), capture_output=True, text=True)
    assert second.returncode != 0
    assert "inherited search_space conflicts with benchmark_spec" in second.stderr
    assert "benchmark_spec.concurrency=16" in second.stderr
    survived = json.loads((run / "context.json").read_text())
    assert survived["benchmark_spec"]["concurrency"] == 8
