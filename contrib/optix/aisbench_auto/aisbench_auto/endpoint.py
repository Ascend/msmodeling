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
"""Bind the external tool's config.py without importing or executing it."""

import ast
from io import BytesIO
from tokenize import detect_encoding
from typing import NamedTuple
from urllib.parse import urlsplit, urlunsplit


class _EndpointAssignment(NamedTuple):
    node: ast.expr | None
    target_count: int


def bind_endpoint(source: bytes, *, host: str, port: int, model: str) -> bytes:
    """Replace endpoint assignments while preserving unrelated tool settings."""
    encoding, _ = detect_encoding(BytesIO(source).readline)
    text = source.decode(encoding)
    tree = ast.parse(text)
    assignments = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AnnAssign):
            targets = [statement.target]
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                assignment = _EndpointAssignment(node=statement.value, target_count=len(targets))
                assignments.setdefault(target.id, []).append(assignment)

    values: dict[str, str | int] = {"HOST_IP": host, "HOST_PORT": str(port), "MODEL_NAME": model}
    missing = sorted(set(values) - assignments.keys())
    if missing:
        raise ValueError(f"AISBench Auto config.py must declare endpoint fields: {', '.join(missing)}")

    nodes = {}
    for name in (*values, "URL"):
        entries = assignments.get(name, [])
        if not entries:
            continue
        entry = entries[0]
        node = entry.node
        if len(entries) != 1 or entry.target_count != 1 or node is None:
            raise ValueError(f"AISBench Auto {name} must have one independent assignment")
        nodes[name] = node
        if name == "HOST_PORT" and isinstance(node, ast.Constant) and type(node.value) is int:
            values[name] = port
        if name == "URL":
            if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                raise ValueError("AISBench Auto URL must be a string literal for automatic endpoint binding")
            if node.value:
                url = urlsplit(node.value)
                address = f"[{host}]" if ":" in host and not host.startswith("[") else host
                values[name] = urlunsplit(("http", f"{address}:{port}", url.path, url.query, url.fragment))

    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    changes = []
    for name, value in values.items():
        node = nodes[name]
        # AST columns count UTF-8 bytes, including for non-ASCII source text.
        start = offsets[node.lineno - 1] + len(lines[node.lineno - 1].encode()[: node.col_offset].decode())
        end = offsets[node.end_lineno - 1] + len(lines[node.end_lineno - 1].encode()[: node.end_col_offset].decode())
        changes.append((start, end, repr(value)))
    for start, end, value in sorted(changes, reverse=True):
        text = text[:start] + value + text[end:]
    return text.encode(encoding)
