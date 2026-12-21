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

"""SQLite storage for analytic calibration profiles.

The profile is a derived, runtime-facing artifact.  It deliberately stores
numeric calibration tables separately from their YAML audits, so a large set
of measured attention points does not become a large YAML rule list.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import functools
import json
from pathlib import Path
import sqlite3
import statistics
import threading
from typing import Any, Mapping


SCHEMA_VERSION = 3
_ATTENTION_CACHE_MAX_SIZE = 16384
_SCHEMA_VALIDATION_QUERIES = (
    ("family_document", "SELECT family, document FROM family_document LIMIT 0"),
    ("attention_model", "SELECT id, model_id, kernel_type, tc_ops, dtype FROM attention_model LIMIT 0"),
    ("attention_schema", "SELECT id, model_row_id, feature_names, specificity FROM attention_schema LIMIT 0"),
    ("attention_point", "SELECT schema_id, feature_values, latency_us, sample_count FROM attention_point LIMIT 0"),
)


def _json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _attention_cache_key(schema_id: int, values: list[Any]) -> tuple[Any, ...]:
    if all(type(v) in (int, str, bool) or v is None for v in values):
        return (schema_id, tuple((type(v), v) for v in values))
    return (schema_id, "json", _json(values))


def _mapping(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{location} must be a mapping")
    return value


def _synchronized(method: Any) -> Any:
    @functools.wraps(method)
    def _wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)

    return _wrapper


@dataclass(frozen=True)
class AttentionMatch:
    profile_id: str
    rule_id: str
    kernel_type: str
    latency_us: float
    confidence: str
    sample_count: int
    feature_names: tuple[str, ...]


class SQLiteCalibrationProfile:
    """Read and query one calibration profile."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise ValueError(f"Analytic calibration profile does not exist: {self.path}")
        self._closed, self._point_cursor = False, None
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
        try:
            self._connection.row_factory = sqlite3.Row
            metadata = dict(self._connection.execute("SELECT key, value FROM metadata"))
            if metadata.get("schema_version") != str(SCHEMA_VERSION):
                raise ValueError(f"unsupported calibration SQLite schema: {metadata.get('schema_version')!r}")
            for table_name, query in _SCHEMA_VALIDATION_QUERIES:
                try:
                    self._connection.execute(query)
                except sqlite3.DatabaseError as error:
                    raise ValueError(
                        f"invalid calibration SQLite schema in {self.path} (table {table_name}): {error}"
                    ) from error
            self.id, self.device, self.software_stack = metadata["id"], metadata["device"], metadata["software_stack"]
            self._data_version = int(self._connection.execute("PRAGMA data_version").fetchone()[0])
        except Exception:
            self.close()
            raise
        self._attention_models = self._attention_schemas = self._attention_index = None
        self._attention_point_cache: OrderedDict[Any, AttentionMatch] = OrderedDict()
        self._attention_miss_cache: OrderedDict[Any, None] = OrderedDict()

    def _require_open(self) -> None:
        if self._closed:
            raise sqlite3.ProgrammingError("Cannot operate on a closed calibration profile")

    def _refresh_attention_caches_if_stale(self) -> None:
        current = int(self._connection.execute("PRAGMA data_version").fetchone()[0])
        if current != self._data_version:
            self._attention_models = self._attention_schemas = self._attention_index = None
            self._attention_point_cache.clear()
            self._attention_miss_cache.clear()
            self._data_version = current

    def _cache_store(self, key: tuple[Any, ...], value: AttentionMatch | None) -> None:
        target: OrderedDict[Any, Any] = self._attention_miss_cache if value is None else self._attention_point_cache
        target[key] = value
        target.move_to_end(key)
        while len(target) > _ATTENTION_CACHE_MAX_SIZE:
            target.popitem(last=False)

    @_synchronized
    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._point_cursor is not None:
                self._point_cursor.close()
                self._point_cursor = None
            self._connection.close()

    @_synchronized
    def load_family(self, family: str) -> list[Any]:
        """Read and parse one non-attention family document from SQLite."""
        self._require_open()
        row = self._connection.execute("SELECT document FROM family_document WHERE family = ?", (family,)).fetchone()
        return json.loads(row[0]) if row is not None else []

    def _ensure_attention_metadata(self) -> tuple[list[sqlite3.Row], dict[int, tuple[int, tuple[str, ...], int]]]:
        if self._attention_models is None or self._attention_schemas is None:
            self._attention_models = list(self._connection.execute("SELECT * FROM attention_model"))
            rows = self._connection.execute("SELECT id, model_row_id, feature_names, specificity FROM attention_schema")
            self._attention_schemas = {
                int(r["id"]): (int(r["model_row_id"]), tuple(json.loads(r["feature_names"])), int(r["specificity"]))
                for r in rows
            }
        return self._attention_models, self._attention_schemas

    def _ensure_attention_index(self) -> dict[tuple[str, str], tuple[tuple[Any, ...], ...]]:
        if self._attention_index is None:
            models, schemas = self._ensure_attention_metadata()
            by_model: dict[int, list[tuple[int, tuple[str, ...], int]]] = {}
            for sid, (mid, names, spec) in schemas.items():
                by_model.setdefault(mid, []).append((sid, names, spec))
            grouped: dict[tuple[str, str], list[tuple[Any, ...]]] = {}
            for m in models:
                mid, rid, kt = int(m["id"]), f"{m['model_id']}-exact", str(m["kernel_type"])
                for op in dict.fromkeys(json.loads(m["tc_ops"])) if mid in by_model else ():
                    bucket = grouped.setdefault((str(op), str(m["dtype"])), [])
                    bucket.extend((-spec, mid, sid, rid, kt, names) for sid, names, spec in by_model[mid])
            self._attention_index = {k: tuple(sorted(v)) for k, v in grouped.items()}
        return self._attention_index

    @_synchronized
    def document(self, *, include_attention: bool = True) -> dict[str, Any]:
        """Return the compact model document for incremental builders.

        MM/GMM/communication are stored as compact JSON family documents.
        Attention is normalized into lookup tables at write time, so this
        method reconstructs the builder-facing attention model shape when a
        later attention build wants to append another kernel family without
        dropping the existing points.
        """
        self._require_open()
        families = {
            row["family"]: json.loads(row["document"])
            for row in self._connection.execute("SELECT family, document FROM family_document")
        }
        attention_models: list[dict[str, Any]] = []
        if include_attention:
            self._refresh_attention_caches_if_stale()
        models, schemas = self._ensure_attention_metadata() if include_attention else ([], {})
        for model in models:
            curves: list[dict[str, Any]] = []
            for schema_id, (model_row_id, names, _specificity) in schemas.items():
                if model_row_id != int(model["id"]):
                    continue
                for point in self._connection.execute(
                    "SELECT feature_values, latency_us, sample_count FROM attention_point WHERE schema_id = ?",
                    (schema_id,),
                ):
                    values = json.loads(point["feature_values"])
                    confidence = "aggregated" if int(point["sample_count"]) > 1 else "measured"
                    curves.append(
                        {
                            "features": dict(zip(names, values)),
                            "latency_us": float(point["latency_us"]),
                            "confidence": confidence,
                            "sample_count": int(point["sample_count"]),
                        }
                    )
            attention_models.append(
                {
                    "id": model["model_id"],
                    "kernel_type": model["kernel_type"],
                    "tc_ops": json.loads(model["tc_ops"]),
                    "dtype": model["dtype"],
                    "curves": curves,
                }
            )
        return {
            "version": SCHEMA_VERSION,
            "id": self.id,
            "device": self.device,
            "software_stack": self.software_stack,
            **json.loads(
                dict(self._connection.execute("SELECT key, value FROM metadata")).get("document_metadata", "{}")
            ),
            "mm_models": families.get("mm", []),
            "gmm_models": families.get("gmm", []),
            "communication_models": families.get("communication", []),
            "attention_models": attention_models,
        }

    @_synchronized
    def lookup_attention(self, *, tc_op: str, dtype: str | None, features: Mapping[str, Any]) -> AttentionMatch | None:
        self._require_open()
        if dtype is None:
            return None
        self._refresh_attention_caches_if_stale()
        feature_count = len(features)
        entries = self._ensure_attention_index().get((tc_op, dtype), ())
        for _neg_spec, _mid, schema_id, rule_id, kernel_type, names in entries:
            if feature_count < len(names):
                continue
            try:
                values = [features[name] for name in names]
            except KeyError:
                continue
            cache_key = _attention_cache_key(schema_id, values)
            hit = self._attention_point_cache.get(cache_key)
            if hit is not None:
                self._attention_point_cache.move_to_end(cache_key)
                return hit
            if cache_key in self._attention_miss_cache:
                self._attention_miss_cache.move_to_end(cache_key)
                continue
            json_key = cache_key[2] if len(cache_key) == 3 else _json(values)
            if self._point_cursor is None:
                self._point_cursor = self._connection.cursor()
                self._point_cursor.row_factory = None
            row = self._point_cursor.execute(
                "SELECT latency_us, sample_count FROM attention_point WHERE schema_id = ? AND feature_values = ?",
                (schema_id, json_key),
            ).fetchone()
            if row is None:
                self._cache_store(cache_key, None)
                continue
            cnt = int(row[1])
            conf = "aggregated" if cnt > 1 else "measured"
            match = AttentionMatch(self.id, rule_id, kernel_type, float(row[0]), conf, cnt, names)
            self._cache_store(cache_key, match)
            return match
        return None


def load_sqlite_document(path: str | Path) -> dict[str, Any]:
    """Load builder model documents for the next builder."""
    profile = SQLiteCalibrationProfile(path)
    try:
        return profile.document()
    finally:
        profile.close()


def _read_attention_artifact(path: Path) -> tuple[list[sqlite3.Row], list[sqlite3.Row], list[sqlite3.Row]]:
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        return (
            list(
                connection.execute("SELECT id, model_id, kernel_type, tc_ops, dtype FROM attention_model ORDER BY id")
            ),
            list(
                connection.execute(
                    "SELECT id, model_row_id, feature_names, specificity FROM attention_schema ORDER BY id"
                )
            ),
            list(
                connection.execute(
                    "SELECT schema_id, feature_values, latency_us, sample_count FROM attention_point ORDER BY schema_id, feature_values"
                )
            ),
        )
    finally:
        connection.close()


def write_sqlite_profile(
    document: Mapping[str, Any],
    path: str | Path,
    *,
    base_profile: str | Path | None = None,
) -> dict[str, int]:
    """Create or replace a profile from builder model documents.

    MM/GMM/communication documents stay compact JSON in SQLite because they
    already contain compressed curves.  Attention points are normalized and
    indexed by their feature-mask plus ordered feature values.
    """
    document = _mapping(document, "calibration profile")
    if document.get("version") != SCHEMA_VERSION:
        raise ValueError(f"calibration profile version must be {SCHEMA_VERSION}")
    for key in ("id", "device", "software_stack"):
        if not isinstance(document.get(key), str) or not document[key]:
            raise ValueError(f"calibration profile {key} must be a non-empty string")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    attention_artifact = Path(base_profile) if base_profile is not None else output
    attention_models: list[sqlite3.Row] = []
    attention_schemas: list[sqlite3.Row] = []
    attention_points: list[sqlite3.Row] = []
    if attention_artifact.is_file():
        attention_models, attention_schemas, attention_points = _read_attention_artifact(attention_artifact)
    if output.exists():
        output.unlink()
    connection = sqlite3.connect(output)
    try:
        connection.executescript(
            """
            PRAGMA journal_mode=OFF;
            CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE family_document (family TEXT PRIMARY KEY, document TEXT NOT NULL);
            CREATE TABLE attention_model (
                id INTEGER PRIMARY KEY, model_id TEXT NOT NULL UNIQUE, kernel_type TEXT NOT NULL,
                tc_ops TEXT NOT NULL, dtype TEXT NOT NULL
            );
            CREATE TABLE attention_schema (
                id INTEGER PRIMARY KEY, model_row_id INTEGER NOT NULL, feature_names TEXT NOT NULL, specificity INTEGER NOT NULL
            );
            CREATE TABLE attention_point (
                schema_id INTEGER NOT NULL, feature_values TEXT NOT NULL, latency_us REAL NOT NULL,
                sample_count INTEGER NOT NULL, PRIMARY KEY(schema_id, feature_values)
            );
            """
        )
        metadata = {
            "schema_version": str(SCHEMA_VERSION),
            "id": document["id"],
            "device": document["device"],
            "software_stack": document["software_stack"],
            "source": _json(document.get("source", {})),
            "calibration_sources": _json(document.get("calibration_sources", {})),
            "document_metadata": _json(
                {
                    key: document[key]
                    for key in (
                        "source",
                        "mm_source",
                        "gmm_source",
                        "communication_source",
                        "attention_source",
                        "calibration_sources",
                    )
                    if key in document
                }
            ),
        }
        connection.executemany("INSERT INTO metadata VALUES (?, ?)", metadata.items())
        for family, key in (("mm", "mm_models"), ("gmm", "gmm_models"), ("communication", "communication_models")):
            connection.execute("INSERT INTO family_document VALUES (?, ?)", (family, _json(document.get(key, []))))

        if attention_models and not document.get("attention_models"):
            connection.executemany(
                "INSERT INTO attention_model VALUES (?, ?, ?, ?, ?)",
                [tuple(row) for row in attention_models],
            )
            connection.executemany(
                "INSERT INTO attention_schema VALUES (?, ?, ?, ?)",
                [tuple(row) for row in attention_schemas],
            )
            connection.executemany(
                "INSERT INTO attention_point VALUES (?, ?, ?, ?)",
                [tuple(row) for row in attention_points],
            )

        duplicate_groups = 0
        duplicate_rows = 0
        for model_index, value in enumerate(document.get("attention_models", []), start=1):
            model = _mapping(value, f"attention model {model_index}")
            required = ("id", "kernel_type", "tc_ops", "dtype", "curves")
            if any(key not in model for key in required):
                raise ValueError(f"attention model {model_index} is incomplete")
            connection.execute(
                "INSERT INTO attention_model VALUES (?, ?, ?, ?, ?)",
                (model_index, model["id"], model["kernel_type"], _json(model["tc_ops"]), model["dtype"]),
            )
            grouped: dict[tuple[tuple[str, ...], str], list[float]] = {}
            for curve_index, curve_value in enumerate(model["curves"]):
                curve = _mapping(curve_value, f"attention model {model_index} curve {curve_index}")
                features = _mapping(curve.get("features"), "attention curve features")
                names = tuple(sorted(features))
                if not names:
                    raise ValueError("attention curve needs at least one semantic feature")
                latency = curve.get("latency_us")
                if not isinstance(latency, (int, float)) or latency <= 0:
                    raise ValueError("attention curve latency_us must be positive")
                values = _json([features[name] for name in names])
                grouped.setdefault((names, values), []).append(float(latency))
            schemas: dict[tuple[str, ...], int] = {}
            for schema_offset, names in enumerate(sorted({names for names, _ in grouped}), start=1):
                schema_id = model_index * 1_000_000 + schema_offset
                schemas[names] = schema_id
                connection.execute(
                    "INSERT INTO attention_schema VALUES (?, ?, ?, ?)",
                    (schema_id, model_index, _json(names), len(names)),
                )
            for (names, values), latencies in grouped.items():
                if len(latencies) > 1:
                    duplicate_groups += 1
                    duplicate_rows += len(latencies) - 1
                connection.execute(
                    "INSERT INTO attention_point VALUES (?, ?, ?, ?)",
                    (schemas[names], values, statistics.median(latencies), len(latencies)),
                )
        connection.commit()
        connection.execute("VACUUM")
    finally:
        connection.close()
    return {"attention_duplicate_groups": duplicate_groups, "attention_duplicate_rows": duplicate_rows}
