# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodeling is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Ownership: agent. Validate external trial inputs without loading engine plugins."""

import hashlib
import math
import shutil
from pathlib import Path

from validate_candidates import SKILL_ROOT, resolve_skill_file


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def harness_snapshot(spec):
    """Pin executables, script arguments and any extra immutable inputs declared by the Agent."""
    files = spec.get("harness_files", [])
    if not isinstance(files, list) or any(not isinstance(x, str) or not Path(x).is_absolute() for x in files):
        raise ValueError("harness_files must be a list of absolute paths")
    paths = {str(Path(name)): Path(name) for name in files}
    client = spec["ais_command"] if spec["workload"]["client"] == "ais_bench" else ["vllm"]
    for role, argv in (("verify", spec["verify"]), ("client", client)):
        binary = shutil.which(argv[0])
        if not binary:
            raise ValueError(f"Missing {role} executable: {argv[0]}")
        paths[role] = Path(binary)
        for i, arg in enumerate(argv[1:], 1):
            if arg.lower().endswith((".py", ".sh", ".bash", ".ps1", ".cmd", ".bat")) and not arg.startswith("-"):
                paths[f"{role}:{i}"] = Path(arg)
    result = {}
    for name, path in paths.items():
        target = path.resolve(strict=True)
        if not target.is_file():
            raise ValueError(f"Invalid measurement input: {path}")
        result[name] = {"path": str(target), "sha256": digest(target)}
    return result


def check_harness(meta):
    if "harness" not in meta:
        raise ValueError("Legacy run without pinned measurement inputs. Start a new run to measure")
    if meta["harness"] != harness_snapshot(meta["spec"]):
        raise ValueError("Measurement inputs changed. Start a new run")


def knowledge_hashes(spec, refs):
    root = Path(spec.get("knowledge_root", SKILL_ROOT / "knowledge"))
    if not root.is_absolute():
        raise ValueError("Expected absolute knowledge_root")
    hashes = {}
    for ref in refs:
        rel = ref.removeprefix("knowledge/")
        path = Path(rel)
        if path.anchor or ".." in path.parts or path.suffix != ".md" or path.as_posix() != rel:
            raise ValueError(f"Expected relative knowledge card: {ref}")
        hashes[ref] = digest(resolve_skill_file(root, rel))
    return hashes


def check_limits(spec, params):
    limits = spec.get("param_limits", {})
    if not isinstance(limits, dict) or not limits.keys() <= params.keys():
        raise ValueError("Expected param_limits for declared parameters only")
    for key, rule in limits.items():
        if not isinstance(rule, dict) or not rule or rule.keys() - {"min", "max", "choices"}:
            raise ValueError(f"Expected min, max or choices for {key}")
        value = params[key]
        if "choices" in rule:
            choices = rule["choices"]
            if (
                not isinstance(choices, list)
                or any(type(x) is not type(value) for x in choices)
                or value not in choices
            ):
                raise ValueError(f"Outside approved choices for {key}")
        for bound in ("min", "max"):
            if bound not in rule:
                continue
            limit = rule[bound]
            if (
                type(value) not in (int, float)
                or type(limit) not in (int, float)
                or (isinstance(limit, float) and not math.isfinite(limit))
            ):
                raise ValueError(f"Invalid numeric limit for {key}")
            if (bound == "min" and value < limit) or (bound == "max" and value > limit):
                raise ValueError(f"Outside approved range for {key}")
