# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# MindStudio is licensed under Mulan PSL v2.
"""Compare an existing JSON baseline and SQLite artifact against identical changes."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path
from statistics import median
from time import perf_counter

from scripts.helpers._config import Config
from scripts.helpers._paths import REPO_ROOT
from scripts.helpers.ci_gate.classifier import classify_changes
from scripts.helpers.ci_gate.diff import fetch_diff
from scripts.helpers.ci_gate.main import build_ci_gate_plan, compute_execution_plan
from scripts.helpers.ci_gate.models import Baseline
from scripts.helpers.ci_gate.policy import load_gate_policy
from scripts.helpers.ci_gate.test_map_query import build_test_map_index
from scripts.helpers.common.test_map_loader import load_test_map_with_commit
from scripts.helpers.common.test_map_sqlite import SQLiteTestMap, write_sqlite_test_map


def compare(json_path: Path, database: Path, roots: tuple[str, ...]) -> dict:
    """Create a missing database only. Existing artifacts must match exactly."""
    if json_path.suffix != ".json" or database.suffix != ".sqlite":
        raise ValueError("expected a .json input and a .sqlite database")
    cfg = Config(test_map_path=str(json_path))
    mapping, commit = load_test_map_with_commit(cfg, roots=roots)
    if not commit:
        raise ValueError("JSON baseline requires built_from_commit")
    if not database.exists():
        write_sqlite_test_map(database, mapping, built_from_commit=commit)
    index = build_test_map_index(mapping)
    sources = {src for deps in mapping.values() for src in deps}
    keys = {(src, name) for deps in mapping.values() for src, names in deps.items() for name in names}
    with SQLiteTestMap(database, check=True).session(roots=roots) as store:
        if store.built_from_commit != commit or store.to_dict() != mapping:
            raise ValueError("commit or node mappings differ")
        for src in sources:
            if store.source_watchers(src) != index.source_watchers(src):
                raise ValueError(f"source watchers differ: {src}")
        for src, name in keys:
            if store.symbol_watchers(src, name) != index.symbol_watchers(src, name):
                raise ValueError(f"symbol watchers differ: {src}::{name}")

    json_times, db_times = [], []
    for _ in range(5):
        start = perf_counter()
        build_test_map_index(load_test_map_with_commit(cfg, roots=roots)[0])
        json_times.append((perf_counter() - start) * 1000)
        start = perf_counter()
        with ExitStack() as stack:
            SQLiteTestMap(database, roots=roots, stack=stack)
            db_times.append((perf_counter() - start) * 1000)
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT count(*) FROM edge").fetchone()[0]
    return {
        "commit": commit,
        "nodes": len(mapping),
        "sources": len(sources),
        "symbol_keys": len(keys),
        "file_dependencies": sum(len(deps) for deps in mapping.values()),
        "json_bytes": json_path.stat().st_size,
        "json_lines": len(json_path.read_bytes().splitlines()),
        "sqlite_bytes": database.stat().st_size,
        "sqlite_edge_rows": rows,
        "json_load_index_ms_median": round(median(json_times), 3),
        "sqlite_open_ms_median": round(median(db_times), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_path", type=Path)
    parser.add_argument("database", type=Path)
    parser.add_argument("--base-ref", help="Compare the current PR selection against this merge base")
    args = parser.parse_args()
    policy = load_gate_policy(REPO_ROOT)
    report = compare(args.json_path, args.database, policy.roots)
    if args.base_ref:
        diff = fetch_diff(REPO_ROOT, args.base_ref)
        changes = classify_changes(diff, policy)
        mapping, _ = load_test_map_with_commit(Config(test_map_path=str(args.json_path)), roots=policy.roots)
        plans = []
        with SQLiteTestMap(args.database).session(roots=policy.roots) as store:
            for data in (mapping, store):
                plan = build_ci_gate_plan(REPO_ROOT, changes, Baseline(data, policy))
                plans.append(compute_execution_plan(plan, policy.test_exemptions))
        if plans[0] != plans[1]:
            raise ValueError("execution plans differ")
        report["selected_targets"] = sum(len(wave.targets) for wave in plans[0].waves)
        report["full_suite"] = plans[0].full_suite
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
