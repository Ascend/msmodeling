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

"""Tests for ci_gate.test_map_query."""

from __future__ import annotations

from pathlib import Path

from scripts.helpers._paths import REPO_ROOT
from scripts.helpers.ci_gate.gate_policy import load_gate_policy
from scripts.helpers.ci_gate.test_map_query import (
    build_test_map_index,
    classify_touched_paths,
    has_unmapped_existing_source,
    is_source_file_mapped,
    is_symbol_mapped,
    node_sources,
    prune_deleted_sources,
    select_resync_targets,
    source_watchers,
    symbol_watchers,
    symbols_mapped_for_source,
)


def test_symbol_watchers_matches_canonical_symbol() -> None:
    test_map = {
        "tests/regression/cli/test_run.py::test_run": {
            "cli/main.py": ["Widget::run"],
        },
    }
    assert symbol_watchers(test_map, "cli/main.py", "Widget::run") == frozenset(
        {"tests/regression/cli/test_run.py::test_run"}
    )


def test_is_symbol_mapped_false_for_unrelated_symbol() -> None:
    test_map = {
        "tests/regression/cli/test_run.py::test_run": {
            "cli/main.py": ["Widget::run"],
        },
    }
    assert is_symbol_mapped(test_map, "cli/main.py", "Widget::stop") is False


def test_is_source_file_mapped_true_when_any_symbol_present() -> None:
    test_map = {
        "tests/regression/cli/test_run.py::test_run": {
            "cli/main.py": ["Widget::run"],
        },
    }
    assert is_source_file_mapped(test_map, "cli/main.py") is True
    assert is_source_file_mapped(test_map, "tensor_cast/ops.py") is False


def test_symbols_mapped_for_source_collects_unique_symbols() -> None:
    test_map = {
        "tests/regression/cli/test_run.py::test_run": {
            "cli/main.py": ["Widget::run", "Widget::stop"],
        },
        "tests/regression/cli/test_other.py::test_x": {
            "cli/main.py": ["Widget::run"],
            "tensor_cast/ops.py": ["add"],
        },
    }
    assert symbols_mapped_for_source(test_map, "cli/main.py") == frozenset({"Widget::run", "Widget::stop"})
    assert symbols_mapped_for_source(test_map, "missing.py") == frozenset()


def test_build_test_map_index_matches_scan_helpers() -> None:
    test_map = {
        "tests/regression/cli/test_run.py::test_run": {
            "cli/main.py": ["Widget::run", "Widget::stop"],
            "tensor_cast/ops.py": ["add"],
        },
        "tests/regression/tensor_cast/test_ops.py::test_add": {
            "tensor_cast/ops.py": ["add"],
        },
    }
    index = build_test_map_index(test_map)
    assert symbol_watchers(test_map, "cli/main.py", "Widget::run", index=index) == symbol_watchers(
        test_map,
        "cli/main.py",
        "Widget::run",
    )
    assert source_watchers(test_map, "tensor_cast/ops.py", index=index) == source_watchers(
        test_map,
        "tensor_cast/ops.py",
    )


def test_prune_deleted_sources_drops_deleted_paths() -> None:
    test_map = {
        "tests/a.py::test_x": {
            "keep.py": ["fn"],
            "drop.py": ["fn"],
        },
    }
    pruned = prune_deleted_sources(test_map, ("drop.py",))
    assert pruned == {"tests/a.py::test_x": {"keep.py": ["fn"]}}


def test_classify_touched_paths_uses_gate_policy() -> None:
    touched = classify_touched_paths(
        ("tests/smoke/test_a.py", "cli/main.py", "uv.lock", "README.md"),
        load_gate_policy(REPO_ROOT),
    )
    assert touched.tests == frozenset({"tests/smoke/test_a.py"})
    assert touched.sources == frozenset({"cli/main.py"})
    assert touched.configs == frozenset({"uv.lock"})


def test_select_resync_targets_combines_test_files_and_source_watchers(tmp_path: Path) -> None:
    test_file = "tests/smoke/test_a.py"
    source_file = "cli/main.py"
    for relative in (test_file, source_file):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    test_map = {
        "tests/regression/cli/test_run.py::test_run": {source_file: ["run"]},
    }
    touched = classify_touched_paths((test_file, source_file), load_gate_policy(REPO_ROOT))
    assert select_resync_targets(test_map, touched, repo_root=tmp_path) == (
        "tests/regression/cli/test_run.py::test_run",
        test_file,
    )


def test_unmapped_existing_source_requires_full_rebuild(tmp_path: Path) -> None:
    source_file = "cli/new.py"
    path = tmp_path / source_file
    path.parent.mkdir(parents=True)
    path.touch()
    touched = classify_touched_paths((source_file,), load_gate_policy(REPO_ROOT))
    assert has_unmapped_existing_source({}, touched, repo_root=tmp_path) is True
    path.unlink()
    assert has_unmapped_existing_source({}, touched, repo_root=tmp_path) is False


def test_node_sources_matches_json_and_sqlite(tmp_path: Path) -> None:
    from scripts.helpers.common.test_map_sqlite import SQLiteTestMap, write_sqlite_test_map

    node = "tests/a.py::TestRunner::test_run"
    missing = "tests/a.py::TestRunner::test_missing"
    sources = {"cli/main.py": ["Runner::run"], "cli/config.py": []}
    mapping = {node: sources, "tests/a.py::test_other": {"cli/main.py": ["other"]}}
    path = tmp_path / "test_map.sqlite"
    write_sqlite_test_map(path, mapping, built_from_commit="abc123")

    assert node_sources(mapping, node) == sources
    assert node_sources(mapping, missing) == {}
    with SQLiteTestMap(path).session() as store:
        assert node_sources(store, node) == sources
        assert node_sources(store, missing) == {}


def test_sqlite_matches_json_index_without_scanning(tmp_path, monkeypatch) -> None:
    from scripts.helpers.ci_gate import test_map_query as query
    from scripts.helpers.common import test_map_sqlite as storage

    mapping = {
        "tests/a.py::test_a": {"cli/a.py": ["foo", "foo", "Bar::method"]},
        "tests/b.py::test_b": {"cli/a.py": [], "cli/b.py": ["foo"]},
    }
    path = tmp_path / "map.sqlite"
    storage.write_sqlite_test_map(path, mapping, built_from_commit="abc")
    expected = query.build_test_map_index(mapping)

    def fail(*args):
        raise AssertionError("unexpected full scan")

    monkeypatch.setattr(query, "build_test_map_index", fail)
    monkeypatch.setattr(storage, "_read_mapping", fail)
    monkeypatch.setattr(storage, "_quick_check", fail, raising=False)
    monkeypatch.setattr(storage, "_check", fail)
    with storage.SQLiteTestMap(path).session() as db:
        assert query.watcher_index(db) is db
        for source in ("cli/a.py", "cli/b.py", "cli/missing.py"):
            assert query.source_watchers(db, source) == expected.source_watchers(source)
            for symbol in ("foo", "Bar::method", "missing"):
                assert query.symbol_watchers(db, source, symbol) == expected.symbol_watchers(source, symbol)


def test_sqlite_single_query_per_file_and_deleted_coverage(tmp_path: Path) -> None:
    from scripts.helpers.ci_gate.models import ChangeSet
    from scripts.helpers.ci_gate.rules import gate_deleted_source, gate_deleted_tests
    from scripts.helpers.common.test_map_sqlite import SQLiteTestMap, write_sqlite_test_map

    path = tmp_path / "map.sqlite"
    source = "cli/a'b.py"
    mapping = {
        "tests/a.py::test_a": {source: ["run", "run", "shared"], "cli/b.py": ["other"]},
        "tests/b.py::test_b": {source: ["shared"]},
        "tests/c.py::test_c": {source: []},
    }
    write_sqlite_test_map(path, mapping, built_from_commit="old")
    with SQLiteTestMap(path).session() as store:
        assert is_source_file_mapped(store, source)
        assert is_symbol_mapped(store, source, "run")
        assert not is_symbol_mapped(store, source, "missing")
        assert not is_source_file_mapped(store, "cli/missing.py")
        statements: list[str] = []
        assert store._session is not None
        store._session.set_trace_callback(statements.append)
        assert symbols_mapped_for_source(store, source) == {"run", "shared"}
        assert len(statements) == 1
        for deleted in ((), ("tests/b.py",), ("tests/a.py", "tests/b.py")):
            changes = ChangeSet.build(del_source=(source,), del_test=deleted)
            statements.clear()
            expected = gate_deleted_source(changes, mapping, ("cli/",))
            assert gate_deleted_source(changes, store, ("cli/",)) == expected
            assert len(statements) == 1
        for removed in ((), (source,)):
            changes = ChangeSet.build(del_test=("tests/a.py",), del_source=removed)
            statements.clear()
            assert gate_deleted_tests(changes, store) == gate_deleted_tests(changes, mapping)
            assert len(statements) == 1
