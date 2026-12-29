# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# -------------------------------------------------------------------------

import hashlib
import json
import os
import sqlite3
import stat
import sys
from contextlib import ExitStack, closing
from pathlib import Path

import pytest

from scripts.helpers._config import Config, ConfigError
from scripts.helpers._paths import REPO_ROOT
from scripts.helpers.build.test_map_fetch import MapFetchError, _validate_test_map_file
from scripts.helpers.ci_gate import compare_test_maps
from scripts.helpers.ci_gate.sync import _try_load_existing_map, apply_incremental_test_map_update
from scripts.helpers.common import test_map_sqlite as storage
from scripts.helpers.common.build_test_map import write_test_map
from scripts.helpers.common.test_map_loader import load_baseline, load_test_map_with_commit
from scripts.helpers.common.test_map_sqlite import SQLiteTestMap, write_sqlite_test_map


def test_sqlite_round_trip_and_indexed_queries(tmp_path: Path) -> None:
    path = tmp_path / "test_map.sqlite"
    mapping = {
        "tests/a.py::test_one": {
            "pkg/a.py": ["@module", "Runner::run"],
            "pkg/b.py": ["build"],
        },
        "tests/b.py::test_two": {"pkg/a.py": ["Runner::run"]},
    }

    write_sqlite_test_map(path, mapping, built_from_commit="abc123")
    store = SQLiteTestMap(path)

    assert store.built_from_commit == "abc123"
    assert store.to_dict() == mapping
    assert store.source_watchers("pkg/a.py") == {
        "tests/a.py::test_one",
        "tests/b.py::test_two",
    }
    assert store.symbol_watchers("pkg/a.py", "Runner::run") == {
        "tests/a.py::test_one",
        "tests/b.py::test_two",
    }
    assert store.nodes_for_test_file("tests/a.py") == {"tests/a.py::test_one"}
    assert store.symbols_for("tests/a.py::test_one", "pkg/a.py") == (
        "@module",
        "Runner::run",
    )
    assert store.symbols_for("tests/a.py::test_one", "pkg/missing.py") == ()
    assert store.sources_for("tests/a.py::test_one") == mapping["tests/a.py::test_one"]
    assert store.sources_for("tests/a.py::missing") == {}


def test_sqlite_write_atomically_replaces_existing_database(tmp_path: Path) -> None:
    path = tmp_path / "test_map.sqlite"
    write_sqlite_test_map(path, {"tests/a.py::test_old": {"pkg/a.py": ["old"]}}, built_from_commit="old")
    write_sqlite_test_map(path, {"tests/a.py::test_new": {"pkg/a.py": ["new"]}}, built_from_commit="new")

    store = SQLiteTestMap(path)
    assert store.built_from_commit == "new"
    assert set(store.to_dict()) == {"tests/a.py::test_new"}


@pytest.mark.parametrize("version", [4, 99])
def test_sqlite_rejects_unknown_user_version(tmp_path: Path, version: int) -> None:
    path = tmp_path / "test_map.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute(f"PRAGMA user_version={version}")

    with pytest.raises(ConfigError, match="unsupported SQLite user_version"):
        SQLiteTestMap(path)


@pytest.fixture
def source_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(storage, "REPO_ROOT", tmp_path)
    for name in ("pkg/a.py", "pkg/b.py", "pkg/new.py", "pkg/keep.py", "tests/a.py", "cli/a.py"):
        source = tmp_path / name
        source.parent.mkdir(exist_ok=True)
        source.touch()


def test_incremental_prunes_missing_sources_like_json(tmp_path: Path) -> None:
    path = tmp_path / "map.sqlite"
    keep = "scripts/helpers/common/test_map_sqlite.py"
    missing = "scripts/missing_test_map_source.py"
    original = {"tests/a.py::test_a": {missing: ["old"], keep: []}, "tests/b.py::test_b": {missing: []}}
    touched = frozenset({"scripts/other.py"})
    write_sqlite_test_map(path, original, built_from_commit="old")
    store = SQLiteTestMap(path)
    store.apply_incremental_update({}, touched, built_from_commit="new")
    expected = apply_incremental_test_map_update(original, {}, touched)
    assert expected == {"tests/a.py::test_a": {keep: []}}
    assert store.to_dict() == expected
    assert not store.source_watchers(missing)
    assert not store.nodes_for_test_file("tests/b.py")


@pytest.mark.usefixtures("source_tree")
def test_sqlite_incremental_update_replaces_only_touched_rows(tmp_path: Path) -> None:
    path = tmp_path / "test_map.sqlite"
    original = {
        "tests/a.py::test_one": {"pkg/a.py": ["old"], "pkg/keep.py": ["keep"]},
        "tests/b.py::test_two": {"pkg/a.py": ["old"], "pkg/keep.py": ["keep"]},
    }
    write_sqlite_test_map(path, original, built_from_commit="old")
    inode = path.stat().st_ino

    store = SQLiteTestMap(path)
    store.apply_incremental_update(
        {
            "tests/a.py::test_one": {"pkg/new.py": ["new"]},
            "tests/b.py::test_two": {
                "pkg/a.py": ["updated"],
                "pkg/ignored.py": ["ignored"],
            },
        },
        frozenset({"tests/a.py", "pkg/a.py"}),
        built_from_commit="new",
    )

    assert path.stat().st_ino == inode
    assert store.built_from_commit == "new"
    assert store.to_dict() == {
        "tests/a.py::test_one": {"pkg/new.py": ["new"]},
        "tests/b.py::test_two": {"pkg/a.py": ["updated"], "pkg/keep.py": ["keep"]},
    }


def test_sqlite_metadata_advance_does_not_rewrite_edges(tmp_path: Path) -> None:
    path = tmp_path / "test_map.sqlite"
    mapping = {"tests/a.py::test_one": {"pkg/a.py": ["run"]}}
    write_sqlite_test_map(path, mapping, built_from_commit="old")

    store = SQLiteTestMap(path)
    store.advance_built_from_commit("new")

    assert store.built_from_commit == "new"
    assert store.to_dict() == mapping


def test_sqlite_entry_points_support_encoded_path_and_validate_map(
    tmp_path: Path,
) -> None:
    path = tmp_path / "branch#with%chars" / "test_map.sqlite"
    mapping = {"tests/a.py::test_one": {"pkg/a.py": ["Runner::run"]}}

    write_test_map(path, mapping, built_from_commit="abc123")
    loaded, commit = load_test_map_with_commit(Config(test_map_path=str(path)), roots=("pkg/",))

    assert loaded == mapping
    assert commit == "abc123"


def test_sqlite_loader_rejects_source_outside_roots(tmp_path: Path) -> None:
    path = tmp_path / "test_map.sqlite"
    write_sqlite_test_map(
        path,
        {"tests/a.py::test_one": {"outside/a.py": ["Runner::run"]}},
        built_from_commit="abc123",
    )

    with pytest.raises(ConfigError, match="product root"):
        load_test_map_with_commit(Config(test_map_path=str(path)), roots=("pkg/",))


@pytest.mark.usefixtures("source_tree")
def test_sqlite_keeps_file_only_dependencies_and_updates_both_path_roles(tmp_path: Path) -> None:
    path = tmp_path / "test_map.sqlite"
    helper = "tests/a.py"
    node = "tests/b.py::test_two"
    write_sqlite_test_map(path, {node: {helper: ["old"]}}, built_from_commit="old")

    store = SQLiteTestMap(path)
    store.apply_incremental_update({node: {helper: []}}, frozenset({helper}), built_from_commit="new")

    assert store.source_watchers(helper) == {node}
    assert store.symbol_watchers(helper, "old") == frozenset()
    assert store.to_dict() == {node: {helper: []}}


@pytest.mark.usefixtures("source_tree")
def test_incremental_sqlite_changes_only_target_rows(tmp_path: Path) -> None:
    path = tmp_path / "map.sqlite"
    node = "tests/a.py::test_a"
    original = {node: {"pkg/a.py": ["old"], "pkg/b.py": ["keep"]}}
    write_sqlite_test_map(path, original, built_from_commit="old")
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE audit (op TEXT, src INTEGER);
            CREATE TRIGGER audit_insert AFTER INSERT ON edge BEGIN INSERT INTO audit VALUES ('I', new.source_id); END;
            CREATE TRIGGER audit_delete AFTER DELETE ON edge BEGIN INSERT INTO audit VALUES ('D', old.source_id); END;
        """)
        target = db.execute("SELECT id FROM source WHERE name='pkg/a.py'").fetchone()[0]
    store = SQLiteTestMap(path)
    stale = SQLiteTestMap(path)
    store.apply_incremental_update({node: {"pkg/a.py": ["new"]}}, frozenset({"pkg/a.py"}), built_from_commit="next")
    with pytest.raises(ConfigError, match="baseline changed"):
        stale.advance_built_from_commit("unexpected")
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT * FROM audit").fetchall() == [("D", target), ("I", target)]
    assert store.to_dict() == {node: {"pkg/a.py": ["new"], "pkg/b.py": ["keep"]}}


@pytest.mark.parametrize(
    ("node", "source", "symbol"),
    [
        ("other/a.py::test_a", "cli/a.py", "run"),
        ("tests/a.py::test_a", "outside/a.py", "run"),
        ("tests/a.py::test_a", "cli/../outside/a.py", "run"),
        ("tests/a.py::test_a", "cli/a.py", "Runner.run"),
    ],
)
def test_invalid_names_rejected_before_indexed_queries(tmp_path: Path, node: str, source: str, symbol: str) -> None:
    path = tmp_path / "map.sqlite"
    write_sqlite_test_map(path, {node: {source: [symbol]}}, built_from_commit="old")
    cfg = Config(test_map_path=str(path))
    with pytest.raises(ConfigError):
        load_test_map_with_commit(cfg)
    with ExitStack() as stack, pytest.raises(ConfigError):
        load_baseline(REPO_ROOT, cfg, stack)
    assert _try_load_existing_map(cfg) == (None, None)
    with pytest.raises(MapFetchError, match="SQLite validation failed"):
        _validate_test_map_file(path, as_sqlite=True, source="fixture", thorough=True)


@pytest.mark.parametrize("incremental", [False, True])
def test_ignored_metadata_update_rolls_back(tmp_path: Path, incremental: bool) -> None:
    path = tmp_path / "map.sqlite"
    node = "tests/a.py::test_a"
    original = {node: {"cli/a.py": ["old"]}}
    write_sqlite_test_map(path, original, built_from_commit="old")
    store = SQLiteTestMap(path)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TRIGGER skip BEFORE UPDATE ON metadata BEGIN SELECT RAISE(IGNORE); END")
    with pytest.raises(ConfigError, match="built_from_commit"):
        if incremental:
            store.apply_incremental_update({node: {"cli/a.py": []}}, frozenset({"cli/a.py"}), built_from_commit="new")
        else:
            store.advance_built_from_commit("new")
    assert store.built_from_commit == "old"
    assert storage.read_sqlite_snapshot(path) == (original, "old")


@pytest.mark.skipif(os.name == "nt", reason="Windows may prevent replacing an open file")
def test_loader_reads_one_snapshot_during_replacement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, replacement = tmp_path / "map.sqlite", tmp_path / "new.sqlite"
    old = {"tests/a.py::test_a": {"cli/a.py": []}}
    new = {"tests/b.py::test_b": {"cli/b.py": ["new"]}}
    write_sqlite_test_map(path, old, built_from_commit="old")
    write_sqlite_test_map(replacement, new, built_from_commit="new")
    cfg = Config(test_map_path=str(path))
    check = storage._check

    def publish(db: sqlite3.Connection) -> None:
        check(db)
        replacement.replace(path)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_check", publish)
        assert load_test_map_with_commit(cfg) == (old, "old")
    assert load_test_map_with_commit(cfg) == (new, "new")


def test_quick_check_failure_preserves_existing_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "map.sqlite"
    write_sqlite_test_map(path, {}, built_from_commit="old")
    connect = sqlite3.connect

    class FailedCheck(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if sql == "PRAGMA quick_check":
                return super().execute("SELECT 'corrupt'")
            return super().execute(sql, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, **kw, factory=FailedCheck))
        with pytest.raises(ConfigError, match="quick_check"):
            write_sqlite_test_map(path, {}, built_from_commit="new")
    assert storage.read_sqlite_snapshot(path) == ({}, "old")
    assert not list(tmp_path.glob("*.tmp"))


def test_unsupported_suffix_never_overwrites_or_loads_map(tmp_path: Path) -> None:
    path = tmp_path / "test_map.db"
    path.write_bytes(b"original")
    with pytest.raises(ConfigError, match="must end in"):
        write_test_map(path, {}, built_from_commit="new")
    with pytest.raises(ConfigError, match="must end in"):
        write_sqlite_test_map(path, {}, built_from_commit="new")
    with pytest.raises(ConfigError, match="must end in"):
        load_test_map_with_commit(Config(test_map_path=str(path)), roots=("cli/",))
    assert path.read_bytes() == b"original"


def test_read_session_guards_and_stale_reader(tmp_path: Path) -> None:
    path = tmp_path / "map.sqlite"
    write_sqlite_test_map(path, {"tests/a.py::test_a": {"cli/a.py": []}}, built_from_commit="old")
    store = SQLiteTestMap(path)
    with store.session():
        assert store._session is not None
        assert store._session.execute("PRAGMA query_only").fetchone() == (1,)
        assert store._session.execute("PRAGMA trusted_schema").fetchone() == (0,)
        with pytest.raises(ConfigError, match="already active"), store.session():
            pytest.fail("read snapshot was replaced")
        with pytest.raises(ConfigError, match="read session"):
            store.advance_built_from_commit("unexpected")
        assert store.has_watchers("cli/a.py")
        assert not store.symbols_for_source("cli/a.py")
    SQLiteTestMap(path).advance_built_from_commit("new")
    with pytest.raises(ConfigError, match="baseline changed"):
        store.source_watchers("cli/a.py")


def test_missing_watcher_index_rejected(tmp_path: Path) -> None:
    path = tmp_path / "map.sqlite"
    write_sqlite_test_map(path, {}, built_from_commit="old")
    with closing(sqlite3.connect(path)) as db:
        db.execute("DROP INDEX watcher")
    with pytest.raises(ConfigError, match="watcher index"):
        SQLiteTestMap(path)


def test_partial_watcher_index_rejected(tmp_path: Path) -> None:
    path = tmp_path / "map.sqlite"
    write_sqlite_test_map(path, {}, built_from_commit="old")
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            DROP INDEX watcher;
            CREATE INDEX watcher ON edge(source_id, symbol_id, node_id) WHERE symbol_id IS NOT NULL;
        """)
    with pytest.raises(ConfigError, match="watcher index"):
        SQLiteTestMap(path)


def test_session_rechecks_commit_and_roots_after_replacement(tmp_path: Path) -> None:
    path = tmp_path / "map.sqlite"
    write_sqlite_test_map(path, {}, built_from_commit="old")
    store = SQLiteTestMap(path, roots=("cli/",))
    write_sqlite_test_map(path, {}, built_from_commit="new")
    with store.session():
        assert store.built_from_commit == "new"
    write_sqlite_test_map(path, {"tests/a.py::test_a": {"outside/a.py": []}}, built_from_commit="old")
    with pytest.raises(ConfigError, match="product root"), store.session():
        pytest.fail("invalid source accepted")


@pytest.mark.parametrize("table", ["edge", "symbol"])
def test_lost_rows_block_queries_and_request_rebuild(tmp_path: Path, table: str) -> None:
    path = tmp_path / "map.sqlite"
    write_test_map(path, {"tests/a.py::test_a": {"cli/a.py": ["run"]}}, built_from_commit="old")
    with closing(sqlite3.connect(path)) as db:
        db.execute("DELETE FROM edge" if table == "edge" else "DELETE FROM symbol")
        db.commit()
    with pytest.raises(ConfigError, match="row counts"):
        SQLiteTestMap(path)
    with pytest.raises(MapFetchError, match="row counts"):
        _validate_test_map_file(path, as_sqlite=True, source="cache")
    assert _try_load_existing_map(Config(test_map_path=str(path))) == (None, None)


def test_pinned_database_rejects_equal_size_replacement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "map.sqlite"
    write_test_map(path, {"tests/a.py::test_a": {"cli/a.py": ["old"]}}, built_from_commit="a")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setenv("MSMODELING_TEST_MAP_SQLITE_SHA256", digest)
    store = SQLiteTestMap(path)
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE symbol SET name='new'")
        db.commit()
    with pytest.raises(ConfigError, match="SHA-256"), store.session():
        pytest.fail("untrusted replacement was accepted")
    with pytest.raises(MapFetchError, match="SHA-256"):
        _validate_test_map_file(path, as_sqlite=True, source="cache", thorough=True)


@pytest.mark.usefixtures("source_tree")
def test_locked_commit_rolls_back_before_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "map.sqlite"
    node = "tests/a.py::test_a"
    original = {node: {"cli/a.py": ["old"]}}
    fresh = {node: {"cli/a.py": []}}
    write_test_map(path, original, built_from_commit="old")
    writer = SQLiteTestMap(path)
    monkeypatch.setattr(storage, "_BUSY_TIMEOUT", 0.01)
    monkeypatch.setattr(storage, "_BACKOFF", (0.001,))
    with SQLiteTestMap(path).session() as reader:
        with pytest.raises(storage.MapBusyError):
            writer.apply_incremental_update(fresh, frozenset({"cli/a.py"}), built_from_commit="new")
        assert writer.built_from_commit == "old"
        assert reader.to_dict() == original
    assert storage.read_sqlite_snapshot(path) == (original, "old")
    with ExitStack() as lock:
        lock.enter_context(SQLiteTestMap(path).session())
        monkeypatch.setattr(storage.time, "sleep", lambda _: lock.close())
        writer.apply_incremental_update(fresh, frozenset({"cli/a.py"}), built_from_commit="new")
    assert storage.read_sqlite_snapshot(path) == (fresh, "new")


def test_busy_baseline_never_triggers_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "map.sqlite"
    write_test_map(path, {}, built_from_commit="old")
    monkeypatch.setattr(storage, "_BUSY_TIMEOUT", 0.01)
    monkeypatch.setattr(storage, "_BACKOFF", ())
    with closing(sqlite3.connect(path)) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        with pytest.raises(storage.MapBusyError):
            _try_load_existing_map(Config(test_map_path=str(path)))


def test_compare_maps_cli_creates_and_verifies_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "test_map.json"
    database = tmp_path / "test_map.sqlite"
    mapping = {"tests/a.py::test_a": {"cli/a.py": ["run"]}}
    write_test_map(source, mapping, built_from_commit="abc123")
    monkeypatch.setattr(sys, "argv", ["compare_test_maps", str(source), str(database), "--base-ref", "HEAD"])
    compare_test_maps.main()
    report = json.loads(capsys.readouterr().out)
    assert report["commit"] == "abc123"
    assert report["nodes"] == report["sources"] == report["symbol_keys"] == 1
    assert report["selected_targets"] == 0
    assert SQLiteTestMap(database).to_dict() == mapping

    original = database.read_bytes()
    write_test_map(source, mapping, built_from_commit="def456")
    with pytest.raises(ValueError, match="commit or node mappings differ"):
        compare_test_maps.compare(source, database, ("cli",))
    assert database.read_bytes() == original


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permissions")
@pytest.mark.usefixtures("source_tree")
def test_sqlite_mode_after_replace_and_incremental_update(tmp_path: Path) -> None:
    path = tmp_path / "test_map.sqlite"
    mapping = {"tests/a.py::test_a": {"cli/a.py": ["run"]}}
    write_sqlite_test_map(path, mapping, built_from_commit="old")
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    path.chmod(0o600)
    write_sqlite_test_map(path, mapping, built_from_commit="new")
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    store = SQLiteTestMap(path)
    store.apply_incremental_update(mapping, frozenset({"cli/a.py"}), built_from_commit="next")
    store.advance_built_from_commit("latest")
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert store.to_dict() == mapping
