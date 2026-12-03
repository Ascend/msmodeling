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


import importlib.util
import json
from pathlib import Path
from copy import deepcopy
import pytest
from optix.optimizer.agentic.pd_execution import file_sha256


ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location(
    "pd_summary", ROOT / ".agents/skills/optix-assistant/scripts/summarize_pd_search.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def facts():
    expected = {
        "config_sha256": "hash",
        "params": {"x": 1},
        "benchmark_spec": {"requests": 100},
        "purpose": "verification_winner",
    }
    record = {
        "reference": "results.round-3.json#trials[0]",
        "context": {"benchmark_spec": {"requests": 100}},
        "trial": {
            "params": {"x": 1},
            "fitness": 2.0,
            "slo_violated": False,
            "metadata": {
                "launch_plan": {"config_sha256": "hash"},
                "deployment_proposal": {"purpose": "verification_winner"},
            },
            "performance": {"throughput": 10},
        },
    }
    return expected, record


def archive_repetition(root, round_no):
    expected, record = facts()
    config = root / f"config.round-{round_no}.toml"
    settings = {"ttft_penalty": 0.0, "tpot_penalty": 0.0, "ttft_slo": 0.5, "tpot_slo": 0.05}
    config.write_text("".join(f"{key} = {value}\n" for key, value in settings.items()), encoding="utf-8")
    config_sha256 = file_sha256(config)
    manifest = {"round": round_no, "attempt": 1, "candidate_id": f"repeat-{round_no}", "purpose": expected["purpose"]}
    execution_path = root / f"execution.round-{round_no}.attempt-1.json"
    context = record["context"]
    context.update(
        source={"config_toml": str(config)},
        deployment={"execution_record": str(execution_path), "round_manifest": manifest},
    )
    snapshot = root / f"context.round-{round_no}.attempt-1.json"
    snapshot.write_text(json.dumps(context), encoding="utf-8")
    candidate = root / f"candidates.round-{round_no}.json"
    candidate.write_text(
        json.dumps({"round": round_no, "candidates": [{"candidate_id": manifest["candidate_id"]}]}), encoding="utf-8"
    )
    execution = {**manifest, "effective_settings": settings}
    for key, path in (("config", config), ("context", snapshot), ("candidate", candidate)):
        execution[key] = {"path": str(path), "sha256": file_sha256(path)}
    execution_path.write_text(json.dumps(execution), encoding="utf-8")
    expected["config_sha256"] = config_sha256
    record["reference"] = f"results.round-{round_no}.json#trials[0]"
    trial = record["trial"]
    trial.update(candidate_id=manifest["candidate_id"], slo_violated=None)
    trial["metadata"] = {"launch_plan": {"config_sha256": config_sha256}, "deployment_proposal": deepcopy(manifest)}
    return expected, record, execution_path


def test_repetitions_report_median_and_range():
    expected, first = facts()
    second = deepcopy(first)
    second["reference"] = "results.round-4.json#trials[0]"
    second["trial"]["fitness"] = 4.0
    result = module.repetition_summary([first, second], expected, 2)
    assert result["status"] == "verified"
    assert result["median_fitness"] == 3.0
    assert result["fitness_range"] == [2.0, 4.0]


def test_insufficient_repetitions_stay_pending():
    expected, first = facts()
    assert module.repetition_summary([first], expected, 2)["status"] == "pending"


def test_verified_repetitions_with_both_latency_gates_disabled(tmp_path):
    expected, first, _ = archive_repetition(tmp_path, 3)
    _, second, _ = archive_repetition(tmp_path, 4)
    result = module.repetition_summary([first, second], expected, 2)
    assert result["status"] == "verified"
    assert result["observed_repetitions"] == 2


@pytest.mark.parametrize("change", ["record_missing", "penalty_missing", "active_gate", "config", "wrong_candidate"])
def test_null_slo_requires_bound_disabled_gates(tmp_path, change):
    expected, record, execution_path = archive_repetition(tmp_path, 3)
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    if change == "record_missing":
        execution_path.unlink()
    elif change == "config":
        Path(execution["config"]["path"]).write_text("tpot_penalty = 1\n", encoding="utf-8")
    elif change == "wrong_candidate":
        record["trial"]["candidate_id"] = "other"
    else:
        if change == "penalty_missing":
            del execution["effective_settings"]["tpot_penalty"]
        else:
            execution["effective_settings"]["tpot_penalty"] = 1.0
        execution_path.write_text(json.dumps(execution), encoding="utf-8")
    with pytest.raises(ValueError, match="PD (latency SLO gates|repetition)"):
        module.repetition_summary([record], expected, 2)


@pytest.mark.parametrize("change", ["missing_slo", "missing_performance", "slo_violation", "failed", "early_exit"])
def test_disabled_gate_evidence_does_not_override_invalid_repetition(tmp_path, change):
    expected, record, _ = archive_repetition(tmp_path, 3)
    trial = record["trial"]
    if change == "missing_slo":
        del trial["slo_violated"]
    elif change == "missing_performance":
        del trial["performance"]
    elif change == "slo_violation":
        trial["slo_violated"] = True
    elif change == "failed":
        trial["error"] = "benchmark failed"
    else:
        trial["early_exit"] = True
    with pytest.raises(ValueError, match="SLO-compliant|Early-exit"):
        module.repetition_summary([record], expected, 2)


@pytest.mark.parametrize("change", ["config", "params", "load", "purpose", "slo", "early"])
def test_incomparable_or_search_measurements_rejected(change):
    expected, first = facts()
    if change == "config":
        first["trial"]["metadata"]["launch_plan"]["config_sha256"] = "other"
    elif change == "params":
        first["trial"]["params"] = {"x": 2}
    elif change == "load":
        first["context"]["benchmark_spec"] = {"requests": 200}
    elif change == "purpose":
        first["trial"]["metadata"]["deployment_proposal"]["purpose"] = "search"
    elif change == "slo":
        first["trial"]["slo_violated"] = True
    else:
        first["trial"]["early_exit"] = True
    with pytest.raises(ValueError):
        module.repetition_summary([first], expected, 2)


def test_duplicate_evidence_rejected():
    expected, first = facts()
    with pytest.raises(ValueError, match="distinct"):
        module.repetition_summary([first, first], expected, 2)


def test_diagnosis_does_not_count_as_verification():
    expected, record = facts()
    record["trial"]["metadata"]["trial_type"] = "diagnosis"
    with pytest.raises(ValueError, match="Diagnosis"):
        module.repetition_summary([record], expected, 2)
