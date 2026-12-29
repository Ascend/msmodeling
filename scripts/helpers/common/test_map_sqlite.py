# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# -------------------------------------------------------------------------

"""SQLite persistence and indexed queries for the CI test map."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Iterator, TypeVar

from scripts.helpers._errors import ConfigError
from scripts.helpers._paths import REPO_ROOT

# Version 6 records the expected dictionary and edge counts in the same transaction.
TEST_MAP_SQLITE_VERSION = 6
_BUSY_TIMEOUT = 2.0
_BACKOFF = (0.1, 0.2, 0.4)


_T = TypeVar("_T")
TEST_MAP_CONTENT_VERSION = 1
TestMap = dict[str, dict[str, list[str]]]


class MapBusyError(ConfigError):
    """Temporary contention, never a reason to discard the baseline."""


def _is_busy(exc: sqlite3.Error) -> bool:
    code = getattr(exc, "sqlite_errorcode", None)
    if code is not None:
        return (code & 0xFF) in (5, 6)  # SQLITE_BUSY, SQLITE_LOCKED
    return str(exc).lower().startswith(("database is locked", "database table is locked", "database is busy"))


def _retry(operation: Callable[[], _T]) -> _T:
    for delay in _BACKOFF:
        try:
            return operation()
        except MapBusyError:
            time.sleep(delay)
    return operation()


_SCHEMA = """
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE test_file (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE node (
    id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL REFERENCES test_file,
    name TEXT NOT NULL, UNIQUE(file_id, name)
);
CREATE TABLE source (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE symbol (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
CREATE TABLE edge (
    node_id INTEGER NOT NULL REFERENCES node,
    source_id INTEGER NOT NULL REFERENCES source,
    ordinal INTEGER NOT NULL,
    symbol_id INTEGER REFERENCES symbol,
    PRIMARY KEY (node_id, source_id, ordinal)
) WITHOUT ROWID;
CREATE INDEX watcher ON edge(source_id, symbol_id, node_id);
"""
_SELECT = """
SELECT f.name || '::' || n.name, s.name, y.name
FROM edge e JOIN node n ON n.id=e.node_id JOIN test_file f ON f.id=n.file_id
JOIN source s ON s.id=e.source_id LEFT JOIN symbol y ON y.id=e.symbol_id
"""
_SOURCE_FILTER = "source_id=(SELECT id FROM source WHERE name=?)"
_SYMBOL_FILTER = _SOURCE_FILTER + " AND symbol_id=(SELECT id FROM symbol WHERE name=?)"
# Deduplicate integer IDs before constructing potentially long pytest IDs.
_WATCHERS = """
SELECT f.name || '::' || n.name
FROM (SELECT DISTINCT node_id FROM edge WHERE {}) e
JOIN node n ON n.id=e.node_id JOIN test_file f ON f.id=n.file_id
"""
# Existence checks must resolve the same node and test file as full lookups.
_HAS_WATCHER = """
SELECT 1 FROM edge e JOIN node n ON n.id=e.node_id JOIN test_file f ON f.id=n.file_id
WHERE {} LIMIT 1
"""
_HAS_SOURCE = _HAS_WATCHER.format(_SOURCE_FILTER)
_HAS_SYMBOL = _HAS_WATCHER.format(_SYMBOL_FILTER)
_SOURCE_WATCHERS = _WATCHERS.format(_SOURCE_FILTER)
_SYMBOL_WATCHERS = _WATCHERS.format(_SYMBOL_FILTER)


@contextmanager
def _connect(path: Path, *, readonly: bool = False) -> Iterator[sqlite3.Connection]:
    mode = "ro" if readonly else "rw"
    try:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode={mode}", uri=True, timeout=_BUSY_TIMEOUT)
        try:
            with connection:
                connection.execute("PRAGMA trusted_schema=OFF")
                if readonly:
                    connection.execute("PRAGMA query_only=ON")
                connection.execute("PRAGMA foreign_keys=ON")
                connection.execute("BEGIN" if readonly else "BEGIN IMMEDIATE")
                yield connection
        finally:
            connection.close()
    except sqlite3.Error as exc:
        if _is_busy(exc):
            raise MapBusyError(f"test_map: database is locked: {path}") from exc
        raise ConfigError(f"test_map: invalid SQLite database at {path}: {exc}") from exc


def _intern(connection: sqlite3.Connection, table: str, names: set[str]) -> dict[str, int]:
    # Only the names in the incoming delta need dictionary lookups.
    if table not in {"test_file", "source", "symbol"}:
        raise ValueError(table)
    result = {}
    for name in sorted(names):
        connection.execute(f"INSERT OR IGNORE INTO {table}(name) VALUES (?)", (name,))
        result[name] = connection.execute(f"SELECT id FROM {table} WHERE name=?", (name,)).fetchone()[0]
    return result


def _insert_edges(connection: sqlite3.Connection, mapping: TestMap) -> None:
    files = _intern(connection, "test_file", {node.split("::", 1)[0] for node in mapping})
    sources = _intern(connection, "source", {src for deps in mapping.values() for src in deps})
    symbols = _intern(
        connection, "symbol", {sym for deps in mapping.values() for names in deps.values() for sym in names}
    )
    for node, deps in mapping.items():
        path, sep, name = node.partition("::")
        if not sep:
            raise ConfigError(f"test_map: invalid pytest node id: {node!r}")
        key = (files[path], name)
        connection.execute("INSERT OR IGNORE INTO node(file_id, name) VALUES (?, ?)", key)
        node_id = connection.execute("SELECT id FROM node WHERE file_id=? AND name=?", key).fetchone()[0]
        # NULL represents a file-only dependency. Empty strings remain real symbols.
        connection.executemany(
            "INSERT INTO edge(node_id, source_id, ordinal, symbol_id) VALUES (?, ?, ?, ?)",
            (
                (node_id, sources[src], i, None if sym is None else symbols[sym])
                for src, names in deps.items()
                for i, sym in enumerate(names or [None])
            ),
        )


def _counts(db: sqlite3.Connection) -> str:
    # COUNT(*) without a WHERE clause uses SQLite's B-tree count, not a Python row scan.
    row = db.execute(
        """SELECT (SELECT count(*) FROM test_file), (SELECT count(*) FROM node),
                  (SELECT count(*) FROM source), (SELECT count(*) FROM symbol),
                  (SELECT count(*) FROM edge)"""
    ).fetchone()
    return ",".join(map(str, row))


def _record_counts(db: sqlite3.Connection) -> None:
    db.execute("INSERT OR REPLACE INTO metadata VALUES ('row_counts', ?)", (_counts(db),))


def _check(connection: sqlite3.Connection) -> None:
    if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
        raise ConfigError("test_map: SQLite quick_check failed")
    if connection.execute("PRAGMA foreign_key_check").fetchone():
        raise ConfigError("test_map: dangling SQLite reference")


def write_sqlite_test_map(path: Path, mapping: TestMap, *, built_from_commit: str) -> None:
    if path.suffix != ".sqlite":
        raise ConfigError("SQLite test_map output must end in .sqlite")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temp = Path(tmp)
    try:
        with _connect(temp) as db:
            db.executescript("PRAGMA journal_mode=DELETE; BEGIN IMMEDIATE;" + _SCHEMA)
            db.execute(f"PRAGMA user_version={TEST_MAP_SQLITE_VERSION}")
            db.executemany(
                "INSERT INTO metadata VALUES (?, ?)",
                (("map_schema_version", str(TEST_MAP_CONTENT_VERSION)), ("built_from_commit", built_from_commit)),
            )
            _insert_edges(db, mapping)
            _record_counts(db)
            db.commit()
            db.execute("VACUUM")
            _check(db)
        # Keep the temporary database private until validation succeeds.
        if os.name == "posix":
            temp.chmod(0o640)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _header(db: sqlite3.Connection) -> str:
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version != TEST_MAP_SQLITE_VERSION:
        raise ConfigError(f"test_map: unsupported SQLite user_version {version!r}")
    columns = tuple(row[2] for row in db.execute("PRAGMA index_info(watcher)"))
    full_index = any(row[1] == "watcher" and not row[4] for row in db.execute("PRAGMA index_list(edge)"))
    if not full_index or columns != ("source_id", "symbol_id", "node_id"):
        raise ConfigError("test_map: missing or invalid watcher index")
    metadata = dict(
        db.execute(
            "SELECT key, value FROM metadata WHERE key IN ('map_schema_version', 'built_from_commit', 'row_counts')"
        )
    )
    if metadata.get("map_schema_version") != str(TEST_MAP_CONTENT_VERSION):
        raise ConfigError("test_map: unsupported map_schema_version")
    commit = metadata.get("built_from_commit")
    if not isinstance(commit, str) or not commit.strip():
        raise ConfigError("test_map: missing SQLite metadata 'built_from_commit'")
    if metadata.get("row_counts") != _counts(db):
        raise ConfigError("test_map: SQLite row counts differ from the recorded baseline")
    db.execute(_SELECT + " LIMIT 0")
    return commit


def _read_mapping(db: sqlite3.Connection, where: str = "", values: tuple = ()) -> TestMap:
    result: TestMap = {}
    for node, source, symbol in db.execute(_SELECT + where + " ORDER BY e.node_id,e.source_id,e.ordinal", values):
        names = result.setdefault(node, {}).setdefault(source, [])
        if symbol is not None:
            names.append(symbol)
    return result


def _validate_names(db: sqlite3.Connection, roots: tuple[str, ...]) -> None:
    """Check the compact dictionaries without materializing the dependency graph."""
    for (source,) in db.execute("SELECT name FROM source"):
        if not isinstance(source, str) or not source.startswith(roots) or ".." in source.split("/"):
            raise ConfigError(f"test_map: source file must be under a product root: {source!r}")
    invalid_node = db.execute(
        """SELECT 1 FROM test_file
           WHERE typeof(name) != 'text' OR substr(name, 1, 6) != 'tests/' OR instr(name, '..')
           UNION ALL SELECT 1 FROM node WHERE typeof(name) != 'text' OR instr(name, '..')
           LIMIT 1"""
    ).fetchone()
    if invalid_node:
        raise ConfigError("test_map: invalid pytest node id under tests/")
    invalid_symbol = db.execute(
        """SELECT 1 FROM symbol WHERE typeof(name) != 'text'
           OR (instr(name, '.') AND NOT instr(name, '::') AND NOT instr(name, '@')) LIMIT 1"""
    ).fetchone()
    if invalid_symbol:
        raise ConfigError("test_map: symbol must use canonical Class::method form")


def _file_identity(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _verify_pin(path: Path) -> tuple[int, ...] | None:
    """Use only a digest provisioned outside the downloaded artifact."""
    expected = os.environ.get("MSMODELING_TEST_MAP_SQLITE_SHA256")
    if expected is None:
        return None
    identity = _file_identity(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if identity != _file_identity(path):
        raise MapBusyError("test_map: artifact changed during digest verification")
    if digest.hexdigest() != expected.strip().lower():
        raise ConfigError("test_map: SQLite SHA-256 mismatch")
    return identity


@contextmanager
def _snapshot(
    path: Path, *, roots: tuple[str, ...] | None = None, check: bool = False, previous: str | None = None
) -> Iterator[tuple[sqlite3.Connection, str]]:
    # Retry only opening and validation. Never replay the caller's queries.
    def acquire() -> tuple[ExitStack, sqlite3.Connection, str]:
        nonlocal previous
        try:
            with ExitStack() as stack:
                identity = _verify_pin(path)
                db = stack.enter_context(_connect(path, readonly=True))
                commit = _header(db)
                if identity is not None:
                    if identity != _file_identity(path):
                        raise MapBusyError("test_map: artifact changed while opening")
                    if db.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
                        raise ConfigError("test_map: pinned SQLite requires a standalone database")
                if previous is not None and previous != commit:
                    # Reopen from scratch; the next transaction supplies both
                    # the commit and its edges, even if publishers keep rotating.
                    previous = None
                    raise MapBusyError("test_map: baseline changed before read session")
                if roots is not None:
                    _validate_names(db, roots)
                if check:
                    _check(db)
                return stack.pop_all(), db, commit
        except OSError as exc:
            raise ConfigError(f"test_map: cannot read SQLite artifact: {exc}") from exc

    stack, db, commit = _retry(acquire)
    with stack:
        yield db, commit


def read_sqlite_snapshot(path: Path) -> tuple[TestMap, str]:
    with _snapshot(path, check=True) as (db, commit):
        return _read_mapping(db), commit


class SQLiteTestMap:
    """Use a single read snapshot for an entire CI gate; standalone queries also work."""

    def __init__(
        self, path: Path, *, check: bool = False, roots: tuple[str, ...] | None = None, stack: ExitStack | None = None
    ) -> None:
        self.path = path
        self._roots = roots
        self._session: sqlite3.Connection | None = None
        self._check = check
        snapshot = _snapshot(path, roots=roots, check=check)
        if stack is not None:
            # The gate can open once and retain this exact validated transaction.
            self._session, self.built_from_commit = stack.enter_context(snapshot)
            stack.callback(setattr, self, "_session", None)
        else:
            with snapshot as (_, commit):
                self.built_from_commit = commit

    @contextmanager
    def session(self, *, roots: tuple[str, ...] | None = None) -> Iterator[SQLiteTestMap]:
        if self._session is not None:
            raise ConfigError("test_map: read session is already active")
        roots = self._roots if roots is None else roots
        with _snapshot(self.path, roots=roots, check=self._check, previous=self.built_from_commit) as (db, commit):
            self.built_from_commit = commit
            self._session = db
            try:
                yield self
            finally:
                self._session = None

    @contextmanager
    def _reader(self) -> Iterator[sqlite3.Connection]:
        if self._session is not None:
            yield self._session
        else:
            with _snapshot(self.path, roots=self._roots) as (db, commit):
                if commit != self.built_from_commit:
                    raise ConfigError("test_map: baseline changed during query; reopen the map")
                yield db

    def source_watchers(self, source_file: str) -> frozenset[str]:
        with self._reader() as db:
            return frozenset(row[0] for row in db.execute(_SOURCE_WATCHERS, (source_file,)))

    def symbol_watchers(self, source_file: str, symbol: str) -> frozenset[str]:
        with self._reader() as db:
            return frozenset(row[0] for row in db.execute(_SYMBOL_WATCHERS, (source_file, symbol)))

    def has_watchers(self, source_file: str, symbol: str | None = None) -> bool:
        with self._reader() as db:
            if symbol is None:
                return db.execute(_HAS_SOURCE, (source_file,)).fetchone() is not None
            return db.execute(_HAS_SYMBOL, (source_file, symbol)).fetchone() is not None

    def symbols_for_source(self, source_file: str) -> frozenset[str]:
        sql = """SELECT name FROM symbol WHERE id IN
                 (SELECT DISTINCT symbol_id FROM edge WHERE source_id=(SELECT id FROM source WHERE name=?))"""
        with self._reader() as db:
            return frozenset(row[0] for row in db.execute(sql, (source_file,)))

    def source_dependencies(self, source_file: str) -> Iterator[tuple[str, str | None]]:
        """Stream one file's edges, including file-only references."""
        with self._reader() as db:
            yield from db.execute(
                """SELECT f.name || '::' || n.name, y.name FROM edge e
                   JOIN node n ON n.id=e.node_id JOIN test_file f ON f.id=n.file_id
                   LEFT JOIN symbol y ON y.id=e.symbol_id
                   WHERE e.source_id=(SELECT id FROM source WHERE name=?)""",
                (source_file,),
            )

    def sole_dependencies(self, test_file: str) -> frozenset[tuple[str, str]]:
        """Return source/symbol pairs covered only by one node in the given file."""
        with self._reader() as db:
            rows = db.execute(
                """SELECT s.name, y.name FROM node n
                   JOIN edge e ON e.node_id=n.id JOIN source s ON s.id=e.source_id
                   JOIN symbol y ON y.id=e.symbol_id
                   WHERE n.file_id=(SELECT id FROM test_file WHERE name=?)
                     AND NOT EXISTS (SELECT 1 FROM edge other
                         WHERE other.source_id=e.source_id AND other.symbol_id=e.symbol_id
                           AND other.node_id!=e.node_id)""",
                (test_file,),
            )
            return frozenset(rows)

    def nodes_for_test_file(self, test_file: str) -> frozenset[str]:
        with self._reader() as db:
            rows = db.execute(
                """SELECT n.name FROM node n WHERE file_id=(SELECT id FROM test_file WHERE name=?)
                   AND EXISTS (SELECT 1 FROM edge WHERE node_id=n.id)""",
                (test_file,),
            )
            return frozenset(f"{test_file}::{row[0]}" for row in rows)

    def symbols_for(self, test_node: str, source_file: str) -> tuple[str, ...]:
        with self._reader() as db:
            mapping = _read_mapping(
                db, " WHERE f.name=? AND n.name=? AND s.name=?", (*test_node.split("::", 1), source_file)
            )
            return tuple(mapping.get(test_node, {}).get(source_file, ()))

    def sources_for(self, test_node: str) -> dict[str, list[str]]:
        with self._reader() as db:
            return _read_mapping(db, " WHERE f.name=? AND n.name=?", tuple(test_node.split("::", 1))).get(test_node, {})

    def _update(self, target: str, edit: Callable[[sqlite3.Connection], None] | None = None) -> None:
        if self._session is not None:
            raise ConfigError("test_map: cannot update during a read session")

        def transaction() -> None:
            with _connect(self.path) as db:
                if _header(db) != self.built_from_commit:
                    raise ConfigError("test_map: baseline changed during sync; retry")
                if edit is not None:
                    edit(db)
                    _record_counts(db)
                cursor = db.execute("UPDATE metadata SET value=? WHERE key='built_from_commit'", (target,))
                if cursor.rowcount != 1:
                    raise ConfigError("test_map: missing built_from_commit")

        _retry(transaction)
        self.built_from_commit = target

    def advance_built_from_commit(self, built_from_commit: str) -> None:
        self._update(built_from_commit)

    def apply_incremental_update(
        self, fresh_map: TestMap, touched_paths: frozenset[str], *, built_from_commit: str
    ) -> None:
        replacement: TestMap = {}
        for node, dependencies in fresh_map.items():
            if node.split("::", 1)[0] in touched_paths:
                replacement[node] = dependencies
            else:
                kept = {src: names for src, names in dependencies.items() if src in touched_paths}
                if kept:
                    replacement[node] = kept

        def edit(db: sqlite3.Connection) -> None:
            db.executemany(
                """DELETE FROM edge WHERE node_id IN
                   (SELECT id FROM node WHERE file_id=(SELECT id FROM test_file WHERE name=?))""",
                ((path,) for path in touched_paths),
            )
            db.executemany(
                "DELETE FROM edge WHERE source_id=(SELECT id FROM source WHERE name=?)",
                ((path,) for path in touched_paths),
            )
            _insert_edges(db, replacement)
            # Match JSON pruning, including missing files outside this diff.
            missing = [
                (source_id,)
                for source_id, name in db.execute("SELECT id, name FROM source")
                if not (REPO_ROOT / name).is_file()
            ]
            db.executemany("DELETE FROM edge WHERE source_id=?", missing)
            db.executemany("DELETE FROM source WHERE id=?", missing)

        self._update(built_from_commit, edit)

    def to_dict(self) -> TestMap:
        with self._reader() as db:
            return _read_mapping(db)
