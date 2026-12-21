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

"""Tests for the SQLite analytic calibration artifact."""

from contextlib import closing
import sqlite3
from unittest.mock import MagicMock

import pytest
import torch

from tensor_cast.performance_model.base import PerformanceModel
from tensor_cast.performance_model.calibration.profile import ProfileCalibrationDataSource
from tensor_cast.performance_model.calibration.signature import build_calibration_signature
import tensor_cast.performance_model.calibration.sqlite_profile as sm
from tensor_cast.performance_model.calibration.sqlite_profile import (
    SQLiteCalibrationProfile,
    load_sqlite_document,
    write_sqlite_profile,
)
from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo


def _profile_document():
    return {
        "version": 3,
        "id": "test-sqlite",
        "device": "TEST_DEVICE",
        "software_stack": "cann8.5",
        "source": {"database": "test", "database_digest": "abc", "audit": "test.audit.yaml", "audit_sha256": "def"},
        "mm_models": [],
        "gmm_models": [],
        "communication_models": [],
        "attention_models": [
            {
                "id": "sfa",
                "kernel_type": "SparseFlashAttention",
                "tc_ops": ["tensor_cast.attention.default"],
                "dtype": "bfloat16",
                "curves": [
                    {"features": {"q_tokens": 1, "head_dim": 128}, "latency_us": 4.0},
                    {"features": {"q_tokens": 1, "head_dim": 128}, "latency_us": 8.0},
                    {"features": {"q_tokens": 2, "head_dim": 128}, "latency_us": 12.0},
                ],
            }
        ],
    }


def _signature(q_tokens: int):
    query = torch.empty(q_tokens, 1, 128, device="meta", dtype=torch.bfloat16)
    key = torch.empty(4, 1, 128, device="meta", dtype=torch.bfloat16)
    return build_calibration_signature(
        OpInvokeInfo(torch.ops.tensor_cast.attention.default, (query, key, key), {"phase": "decode"}, query),
        PerformanceModel.Result(execution_time_s=1e-6),
        device_name="TEST_DEVICE",
    )


def test_sqlite_profile_aggregates_duplicate_attention_keys_and_uses_indexed_lookup(tmp_path):
    profile = tmp_path / "profile.sqlite"
    report = write_sqlite_profile(_profile_document(), profile)

    source = ProfileCalibrationDataSource(str(profile), device_name="TEST_DEVICE", software_stack="cann8.5")
    rule = source.lookup(_signature(1))

    assert report == {"attention_duplicate_groups": 1, "attention_duplicate_rows": 1}
    assert rule is not None
    assert rule.latency_us == pytest.approx(6.0)
    assert rule.details["sample_count"] == 2
    assert source.lookup(_signature(3)) is None

    with sqlite3.connect(profile) as connection:
        indexes = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'attention_point'"
            )
        }
    assert "attention_point_lookup" not in indexes


def test_runtime_rejects_non_sqlite_profile(tmp_path):
    profile = tmp_path / "obsolete.yaml"
    profile.write_text("version: 3\n", encoding="utf-8")

    with pytest.raises(ValueError, match="SQLite"):
        ProfileCalibrationDataSource(str(profile), device_name="TEST_DEVICE")


def test_sqlite_profile_preserves_family_calibration_sources(tmp_path):
    profile = tmp_path / "profile.sqlite"
    document = _profile_document()
    document["mm_source"] = {"database": "mm-db", "audit": "mm.audit.yaml"}
    document["attention_source"] = {"database": "attention-db", "audit": "attention.audit.yaml"}
    document["calibration_sources"] = {
        "mm": document["mm_source"],
        "attention": document["attention_source"],
    }

    write_sqlite_profile(document, profile)
    loaded = load_sqlite_document(profile)

    assert loaded["calibration_sources"] == document["calibration_sources"]
    assert loaded["mm_source"] == document["mm_source"]
    assert loaded["attention_source"] == document["attention_source"]


def test_runtime_does_not_match_attention_for_wrong_device_or_stack(tmp_path):
    profile = tmp_path / "profile.sqlite"
    write_sqlite_profile(_profile_document(), profile)
    signature = _signature(1)

    wrong_device = ProfileCalibrationDataSource(str(profile), device_name="OTHER_DEVICE", software_stack="cann8.5")
    wrong_stack = ProfileCalibrationDataSource(str(profile), device_name="TEST_DEVICE", software_stack="cann9.2")

    assert wrong_device.lookup(signature) is None
    assert wrong_stack.lookup(signature) is None


def test_sqlite_lazy_cache_lru_staleness_tie_break_and_guards(tmp_path, monkeypatch):
    def attn(p, q, dt="bfloat16", op="tensor_cast.attention.default"):
        return p.lookup_attention(tc_op=op, dtype=dt, features={"q_tokens": q, "head_dim": 128})

    doc, path = _profile_document(), tmp_path / "profile.sqlite"
    base = doc["attention_models"][0]
    c3 = [*base["curves"], {"features": {"q_tokens": 3, "head_dim": 128}, "latency_us": 18.0}]
    tie = [{"features": {"q_tokens": 1, "head_dim": 128}, "latency_us": 25.0}]
    doc["attention_models"] = [{**base, "id": "sfa-first", "curves": c3}, {**base, "id": "sfa-second", "curves": tie}]
    doc["mm_models"] = [{"kind": "dense", "compute_dtype": "bfloat16", "domain": {}, "curves": []}]
    write_sqlite_profile(doc, path)
    monkeypatch.setattr(sm, "_ATTENTION_CACHE_MAX_SIZE", 2)
    src = ProfileCalibrationDataSource(str(path), device_name="TEST_DEVICE", software_stack="cann8.5")
    r, qs = src._sqlite_profile, []
    assert r and r._attention_models is None and r._attention_index is None
    assert not ({"gmm", "communication"} & src._loaded_families)
    r._connection.set_trace_callback(lambda sql: qs.append(sql) if "attention_point" in sql else None)
    with closing(SQLiteCalibrationProfile(path)) as r2:
        r2._connection.execute("PRAGMA reverse_unordered_selects = ON")
        m1 = attn(r, 1)
        assert m1 and r._attention_index and m1.rule_id == "sfa-first-exact" and m1.latency_us == pytest.approx(6.0)
        assert attn(r2, 1) == m1
    spy = MagicMock(wraps=sm.json.loads)
    monkeypatch.setattr(sm.json, "loads", spy)
    assert src.lookup(_signature(1)).latency_us == pytest.approx(6.0)
    assert attn(r, True) is None and attn(r, 1.0) is None and len(qs) == 5 and spy.call_count == 0
    assert all(attn(r, q) is None for q in (101, 102, 103))
    n = len(qs)
    assert attn(r, 103) is None and attn(r, 1).latency_us == pytest.approx(6.0) and len(qs) == n
    assert attn(r, 2) and attn(r, 1) and attn(r, 3) and len(qs) == n + 2
    assert attn(r, 1) and len(qs) == n + 2 and attn(r, 2) and len(qs) == n + 3 and attn(r, 99) is None
    with sqlite3.connect(path) as w:
        sid = w.execute("SELECT id FROM attention_schema WHERE model_row_id = 1 LIMIT 1").fetchone()[0]
        w.execute("UPDATE attention_point SET latency_us=42.0 WHERE schema_id=? AND feature_values='[128,1]'", (sid,))
        w.execute("INSERT INTO attention_point VALUES (?, '[128,99]', 77.5, 1)", (sid,))
    assert attn(r, 1).latency_us == pytest.approx(42.0) and attn(r, 99).latency_us == pytest.approx(77.5)
    loaded = r.load_family("mm")
    loaded[0]["kind"] = "corrupted"
    loaded.clear()
    assert r.load_family("mm")[0]["kind"] == "dense" and attn(r, 999) is None
    assert r.document(include_attention=False)["mm_models"][0]["kind"] == "dense"
    r.close()
    r.close()
    ops = [(1, "bfloat16"), (999, "bfloat16"), (2, "bfloat16"), (1, None)]
    for fn in [*(lambda q=q, dt=dt: attn(r, q, dt) for q, dt in ops), lambda: r.load_family("mm"), r.document]:
        with pytest.raises(sqlite3.ProgrammingError, match="closed calibration profile"):
            fn()
    for sql, match in (
        ("UPDATE metadata SET value='99' WHERE key='schema_version'", "unsupported"),
        ("UPDATE metadata SET value='3' WHERE key='schema_version'; DROP TABLE attention_model", "attention_model"),
    ):
        with sqlite3.connect(path) as conn:
            conn.executescript(sql)
        with pytest.raises(ValueError, match=match):
            SQLiteCalibrationProfile(path)


def test_load_family_stays_consistent_with_pinned_connection_after_file_replacement(tmp_path):
    path = tmp_path / "profile.sqlite"
    v1_doc = _profile_document()
    v1_doc["id"] = "profile-v1"
    v1_doc["communication_models"] = [{"id": "comm-v1"}]
    write_sqlite_profile(v1_doc, path)

    with closing(SQLiteCalibrationProfile(path)) as profile:
        v2_doc = _profile_document()
        v2_doc["id"] = "profile-v2"
        v2_doc["communication_models"] = [{"id": "comm-v2"}]
        v2_doc["attention_models"][0]["curves"] = [{"features": {"q_tokens": 1, "head_dim": 128}, "latency_us": 99.0}]
        write_sqlite_profile(v2_doc, path)

        assert profile.id == "profile-v1"
        assert profile.load_family("communication") == [{"id": "comm-v1"}]
        match = profile.lookup_attention(
            tc_op="tensor_cast.attention.default", dtype="bfloat16", features={"q_tokens": 1, "head_dim": 128}
        )
        assert match is not None and match.latency_us == pytest.approx(6.0)
