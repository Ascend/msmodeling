# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodeling is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Ownership: agent. Run reproducible trials against services deployed by the Agent."""

import argparse
import difflib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import stdev

import trial_deployment as deployment
from trial_inputs import check_harness, check_limits, digest, harness_snapshot, knowledge_hashes
from trial_bench import check_url, measure, validate_workload
from trial_metrics import rank, validate_goal

TRIAL = re.compile(r"r(0|[1-9]\d*)-a([12])")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as temp:
        temp.write(text)
    os.replace(temp.name, path)


@contextmanager
def publish(path):
    if path.exists():
        raise ValueError(f"Destination exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        yield Path(staging)
        Path(staging).rename(path)


@contextmanager
def writer(run):
    # Hold the OS lock through subprocess completion. A crashed owner releases it automatically.
    with (run / ".writer.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another trial operation is active") from exc
        yield


def snapshot_hashes(folder, files):
    actual = {}
    pending = [folder]
    while pending:
        path = pending.pop()
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Unexpected link in snapshot: {path.name}")
        if stat.S_ISDIR(info.st_mode):
            pending.extend(path.iterdir())
        elif stat.S_ISREG(info.st_mode):
            name = path.relative_to(folder).as_posix()
            if name not in files:
                raise ValueError(f"Unexpected snapshot file: {name}")
            actual[name] = digest(path)
        else:
            raise ValueError(f"Expected a regular snapshot file: {path.name}")
    if set(actual) != set(files):
        raise ValueError("Snapshot file list changed")
    return actual


def verify_snapshot(run, trial):
    source = run / "trials" / trial["id"] / "scripts"
    if snapshot_hashes(source, trial["files"]) != trial["files"]:
        raise ValueError(f"Snapshot changed for {trial['id']}")
    return source


def validate_params(spec, params):
    direct = "baseline_params" in spec
    definitions = spec["baseline_params"] if direct else spec["bindings"]
    if set(params) != set(definitions):
        raise ValueError("Unknown or missing parameter")
    for name, value in params.items():
        if direct:
            initial = definitions[name]
            if not name.strip() or type(value) is not type(initial) or type(value) not in (int, float, bool, str):
                raise ValueError(f"Expected a scalar with the baseline type for {name}")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"Expected a finite value for {name}")
            if name in spec.get("forbidden", []) and value != initial:
                raise ValueError(f"Frozen parameter: {name}")
        elif not any(type(value) is type(choice) and value == choice for choice in definitions[name]["choices"]):
            raise ValueError(f"Value outside approved choices for {name}")
    check_limits(spec, params)
    for rule in spec.get("invalid_combinations", []):
        if not rule or not rule.keys() <= params.keys():
            raise ValueError("Invalid forbidden combination definition")
        if all(params[key] == value for key, value in rule.items()):
            raise ValueError(f"Forbidden combination: {rule}")


def check_script(path):
    if path.suffix == ".sh" and os.name == "posix":
        bash = shutil.which("bash")
        if not bash:
            raise ValueError("bash is required to validate shell snapshots")
        subprocess.run([bash, "-n", str(path)], check=True, timeout=10)


def file_diff(file, original, text):
    lines = difflib.unified_diff(
        original.splitlines(True), text.splitlines(True), fromfile=f"parent/{file}", tofile=f"candidate/{file}"
    )
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)


def render(folder, spec, previous, params):
    """Render the original template-based workflow."""
    validate_params(spec, params)
    diffs = []
    for file in spec["files"]:
        path = folder / file
        bindings = {k: v for k, v in spec["bindings"].items() if v["file"] == file}
        if bindings:
            original = path.read_bytes().decode("utf-8")
            edits = []
            for name, binding in bindings.items():
                template = binding["template"]
                old = template.replace("{value}", str(previous[name]))
                new = template.replace("{value}", str(params[name]))
                matches = list(re.finditer(r"(?<![\w.-])" + re.escape(old) + r"(?![\w.-])", original))
                if len(matches) != 1:
                    raise ValueError(f"Expected one exact match for {name} in {file}")
                edits.append((*matches[0].span(), new))
            text = original
            boundary = len(text)
            for start, end, replacement in sorted(edits, reverse=True):
                if end > boundary:
                    raise ValueError(f"Overlapping bindings in {file}")
                text = text[:start] + replacement + text[end:]
                boundary = start
            path.write_bytes(text.encode("utf-8"))
            diffs.append(file_diff(file, original, text))
        check_script(path)
    return "".join(diffs)


def draft_base(parent):
    return {"parent": parent["id"], "run_sha256": parent["run_sha256"], "files": parent["files"]}


def create_draft(run, meta, records, out):
    if "baseline_params" not in meta["spec"]:
        raise ValueError("Drafts require baseline_params instead of bindings")
    if out.is_relative_to(run):
        raise ValueError("Keep the editable draft outside the run directory")
    parent = best_of(records)
    state = plan(meta, records)
    if not parent or state["action"] != "prepare":
        raise ValueError(f"No candidate due, current plan: {state}")
    source = verify_snapshot(run, parent)
    with publish(out) as folder:
        shutil.copytree(source, folder / "scripts")
        save(folder / "base.json", draft_base(parent))
    return {"parent": parent["id"], "trial": state["trial"], "params": parent["params"], "out": str(out)}


def draft_hashes(draft, parent):
    if not draft or not parent or read(draft / "base.json") != draft_base(parent):
        raise ValueError("Expected --draft from the current best snapshot")
    return snapshot_hashes(draft / "scripts", parent["files"])


def apply_draft(folder, spec, parent, params, draft):
    """Import only text changes, retaining the parent snapshot's execution permissions."""
    validate_params(spec, params)
    diffs = []
    if parent:
        hashes = draft_hashes(draft, parent)
        changed = {name for name, value in hashes.items() if value != parent["files"][name]}
        if not changed.issubset(spec["editable_files"]):
            raise ValueError("Draft modified a file outside editable_files")
        if bool(changed) != (params != parent["params"]):
            raise ValueError("File edits and expected parameter changes must be submitted together")
        for name in sorted(changed):
            path = folder / name
            original = path.read_bytes().decode("utf-8")
            data = (draft / "scripts" / name).read_bytes()
            text = data.decode("utf-8")
            if "\x00" in text or "\x00" in original:
                raise ValueError(f"Expected UTF-8 text: {name}")
            diffs.append(file_diff(name, original, text))
            path.write_bytes(data)
        if snapshot_hashes(folder, spec["files"]) != hashes:
            raise ValueError("Draft changed during import")
    for name in spec["files"]:
        path = folder / name
        check_script(path)
        if path.suffix == ".json" and name in spec["editable_files"]:
            read(path)
    return "".join(diffs)


def prepare(run, spec, trial_id, changes, parent=None, draft=None):
    source = verify_snapshot(run, parent) if parent else run / "source"
    direct = "baseline_params" in spec
    if draft and (not direct or not parent):
        raise ValueError("Only direct-edit candidates accept --draft")
    previous = parent["params"] if parent else spec.get("baseline_params")
    if previous is None:
        previous = {k: v["default"] for k, v in spec["bindings"].items()}
    unsupported = changes.keys() - {"params", "reason", "expected_effect", "risk", "knowledge_refs", "trial_type"}
    if unsupported or changes.get("trial_type", "optimization") not in ("optimization", "diagnosis"):
        raise ValueError("Unsupported changes or trial_type, specify expected values in params")
    params = {**previous, **changes.get("params", {})}
    if parent:
        for key in ("reason", "expected_effect", "risk"):
            if not isinstance(changes.get(key), str) or not changes[key].strip():
                raise ValueError(f"Missing {key} in changes")
        if (
            not changes.get("knowledge_refs")
            or not isinstance(changes["knowledge_refs"], list)
            or not all(isinstance(ref, str) and ref.strip() for ref in changes["knowledge_refs"])
        ):
            raise ValueError("Provide the method card references in knowledge_refs")
    with publish(run / "trials" / trial_id) as folder:
        scripts = folder / "scripts"
        shutil.copytree(source, scripts)
        if direct:
            diff = apply_draft(scripts, spec, parent, params, draft)
        else:
            diff = render(scripts, spec, previous, params)
        (folder / "diff.patch").write_bytes(diff.encode("utf-8"))
        trial = {
            "id": trial_id,
            "parent": parent["id"] if parent else None,
            "params": params,
            "changes": changes,
            "files": snapshot_hashes(scripts, spec["files"]),
            "run_sha256": digest(run / "run.json"),
        }
        if parent:
            trial["knowledge_sha256"] = knowledge_hashes(spec, changes["knowledge_refs"])
        save(folder / "trial.json", trial)
    return trial


def init(run, path):
    path = path.resolve(strict=True)
    spec = read(path)
    validate_goal(spec["goal"])
    validate_workload(spec)
    files = spec["files"]
    if not isinstance(files, list) or not all(isinstance(name, str) and name.strip() for name in files):
        raise ValueError("Expected a list of deployment file paths")
    if not spec["model"] or len(set(files)) != len(files):
        raise ValueError("Provide a model name and distinct deployment files")
    for key in ("max_rounds", "max_seconds"):
        value = spec["budget"][key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if "baseline_params" in spec:
        baseline = spec["baseline_params"]
        editable = spec.get("editable_files")
        if "bindings" in spec or not isinstance(baseline, dict) or not baseline:
            raise ValueError("Provide non-empty baseline_params without bindings")
        if not isinstance(editable, list) or not editable or not set(editable).issubset(spec["files"]):
            raise ValueError("Declare editable_files from the deployment files")
        frozen = spec.get("forbidden", [])
        if not isinstance(frozen, list) or not set(frozen).issubset(baseline):
            raise ValueError("Include frozen parameters in baseline_params for live verification")
    elif "editable_files" in spec:
        raise ValueError("editable_files requires baseline_params")
    elif not isinstance(spec.get("bindings"), dict):
        raise ValueError("Provide baseline_params and editable_files, or bindings")
    elif set(spec.get("forbidden", [])) & spec["bindings"].keys():
        raise ValueError("Forbidden parameters must not have editable bindings")
    for name, binding in spec.get("bindings", {}).items():
        if binding["file"] not in spec["files"] or binding["template"].count("{value}") != 1:
            raise ValueError(f"Invalid binding for {name}")
        if not isinstance(binding["choices"], list) or not all(
            type(v) in (int, float, str) and re.fullmatch(r"[\w.-]+", str(v)) for v in binding["choices"]
        ):
            raise ValueError(f"Expected scalar choices for {name}")
    with publish(run) as staging:
        (staging / "source").mkdir()
        for file in spec["files"]:
            relative = Path(file)
            if relative.anchor or ".." in relative.parts or relative.as_posix() != file:
                raise ValueError(f"Expected a relative file path: {file}")
            source = (path.parent / relative).resolve(strict=True)
            if not source.is_relative_to(path.parent) or not source.is_file():
                raise ValueError(f"Invalid source file: {file}")
            target = staging / "source" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        save(
            staging / "run.json",
            {
                "version": 2,
                "harness": harness_snapshot(spec),
                "deadline": time.time() + spec["budget"]["max_seconds"],
                "spec": spec,
                "files": snapshot_hashes(staging / "source", spec["files"]),
            },
        )
        trial = prepare(staging, spec, "r0-a1", {})
    return trial


def history(run):
    run_hash = digest(run / "run.json")
    records = []
    for folder in (run / "trials").iterdir():
        match = TRIAL.fullmatch(folder.name)
        if not match:
            continue
        trial = read(folder / "trial.json")
        if trial["id"] != folder.name or trial["run_sha256"] != run_hash:
            raise ValueError(f"Conflicting trial or run identity: {folder.name}")
        result_path = folder / "result.json"
        if result_path.exists():
            result = read(result_path)
            if result["id"] != trial["id"] or result["trial_sha256"] != digest(folder / "trial.json"):
                raise ValueError("Result belongs to a different trial")
        else:
            result = {"status": "started" if (folder / "started.json").exists() else "prepared"}
        records.append({**trial, "result": result, "round": int(match[1]), "attempt": int(match[2])})
    return sorted(records, key=lambda row: (row["round"], row["attempt"]))


def best_of(records):
    valid = [
        row
        for row in records
        if row["result"]["status"] == "measured" and row["changes"].get("trial_type", "optimization") == "optimization"
    ]
    return min(valid, key=lambda row: rank(row["result"]), default=None)


def plan(meta, records):
    if not records:
        raise ValueError("Run has no trial records")
    last = records[-1]
    status = last["result"]["status"]
    best = best_of(records)
    seconds = max(0, meta["deadline"] - time.time())
    state = {"remaining_seconds": seconds, "best": best["id"] if best else None, "last": last["id"], "status": status}
    if status == "started":
        return {**state, "action": "inspect", "trial": last["id"]}
    if meta.get("version") == 1:
        return {**state, "action": "stop", "reason": "legacy_run"}
    if not seconds:
        return {**state, "action": "stop", "reason": "deadline"}
    if status == "prepared":
        needs_deployment = meta.get("version") == 2 and meta["spec"]["files"]
        return {**state, "action": "deploy" if needs_deployment else "measure", "trial": last["id"]}
    if status != "measured":
        if last["attempt"] >= 2:
            return {**state, "action": "pause", "reason": "retry_exhausted"}
        return {**state, "action": "prepare", "trial": f"r{last['round']}-a2"}
    if meta["spec"].get("files") == []:
        return {**state, "action": "stop", "reason": "endpoint_only"}
    if last["round"] >= meta["spec"]["budget"]["max_rounds"]:
        return {**state, "action": "stop", "reason": "round_budget"}
    return {**state, "action": "prepare", "trial": f"r{last['round'] + 1}-a1"}


def check_inputs(meta, trial):
    check_harness(meta)
    if "knowledge_sha256" in trial:
        if knowledge_hashes(meta["spec"], trial["changes"]["knowledge_refs"]) != trial["knowledge_sha256"]:
            raise ValueError("Knowledge reference changed after preparation")


def start_measurement(meta, trial, folder, args, result):
    check_inputs(meta, trial)
    started = {"endpoint": result["endpoint"], "time": time.time()}
    if meta["spec"]["files"]:
        receipt = deployment.attach(folder, result["trial_sha256"], args, read, save)
        started["deployment"] = receipt
        result["receipt"] = receipt
    elif args.action == "recheck":
        folder.mkdir(parents=True)
    save(folder / "started.json", started)


def _measure_result(run, spec, trial, folder, result, deadline):
    """Classify measurement errors identically for search and independent rechecks."""
    started = time.monotonic()
    try:
        observation = measure(
            spec, result["endpoint"], trial["params"], folder, deadline, result.get("receipt", {}).get("instance_id")
        )
        check_inputs(read(run / "run.json"), trial)
        verify_snapshot(run, trial)
        if (
            digest(run / "trials" / trial["id"] / "trial.json") != result["trial_sha256"]
            or digest(run / "run.json") != trial["run_sha256"]
        ):
            raise ValueError("Trial input changed during measurement")
        result.update(status="measured", **observation)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        result.update(status="invalid", error=str(exc))
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        result.update(status="failed", error=str(exc))
    result["elapsed_seconds"] = time.monotonic() - started
    save(folder / "result.json", result)
    return result


def execute(run, meta, trial, args):
    folder = run / "trials" / trial["id"]
    status = trial["result"]["status"]
    if status not in ("prepared", "started"):
        if args.action == "measure" and trial["result"].get("endpoint") == check_url(args.endpoint):
            return trial["result"]
        if args.action == "fail" and "endpoint" not in trial["result"] and trial["result"].get("error") == args.reason:
            return trial["result"]
        raise ValueError("Conflicting submission for a completed trial")
    trial_hash = digest(folder / "trial.json")
    result = {"id": trial["id"], "trial_sha256": trial_hash}
    if args.action == "fail":
        result.update(status="failed", error=args.reason)
        save(folder / "result.json", result)
        return result
    if status == "started":
        raise ValueError("Interrupted attempt: inspect owned processes and record failure before retrying")
    endpoint = check_url(args.endpoint)
    seconds = meta["deadline"] - time.time()
    if seconds <= 0:
        raise ValueError("Run budget exhausted")
    deadline = time.monotonic() + seconds
    verify_snapshot(run, trial)
    result["endpoint"] = endpoint
    start_measurement(meta, trial, folder, args, result)
    return _measure_result(run, meta["spec"], trial, folder, result, deadline)


def check_recheck(records, trial):
    best = best_of(records)
    if not best or records[-1]["result"]["status"] in ("prepared", "started"):
        raise ValueError("Finish the current search trial before rechecking")
    if trial["result"]["status"] != "measured" or (trial["round"] and trial != best):
        raise ValueError("Recheck only the measured baseline or current best")


def recheck(run, meta, records, trial, args):
    """Measure a search snapshot again without adding acceptance samples to the search."""
    check_recheck(records, trial)
    endpoint = check_url(args.endpoint)
    verify_snapshot(run, trial)
    folder = run / "rechecks" / records[-1]["id"] / trial["id"]
    if (folder / "result.json").exists():
        result = read(folder / "result.json")
        # Older successful rechecks only stored the endpoint under deployment.
        recorded = result["endpoint"] if "endpoint" in result else result["deployment"]["endpoint"]
        if recorded != endpoint:
            raise ValueError("Conflicting endpoint for a completed recheck")
        return result
    seconds = meta["deadline"] - time.time()
    if seconds <= 0:
        raise ValueError("Run budget exhausted")
    spec = meta["spec"]
    workload = spec["workload"]
    spec = {**spec, "workload": {**workload, "passes": max(3, workload.get("passes", 1))}}
    if folder.exists() and ((folder / "started.json").exists() or not (folder / "deployment.json").is_file()):
        raise ValueError("Incomplete recheck: inspect and use abandon-recheck before retrying")
    result = {"id": trial["id"], "endpoint": endpoint, "trial_sha256": trial["result"]["trial_sha256"]}
    start_measurement(meta, trial, folder, args, result)
    return _measure_result(run, spec, trial, folder, result, time.monotonic() + seconds)


def confirmation(run, records, best):
    """Compare independently measured medians against the observed two-sigma noise band."""
    if not best["round"]:
        return {"verdict": "baseline_only"}
    baseline = next((r for r in records if not r["round"] and r["result"]["status"] == "measured"), None)
    if not baseline:
        raise ValueError("Missing measured baseline")
    results = {}
    for row in (baseline, best):
        path = run / "rechecks" / records[-1]["id"] / row["id"] / "result.json"
        if not path.is_file():
            return {"verdict": "unverified"}
        result = read(path)
        if result["trial_sha256"] != row["result"]["trial_sha256"]:
            raise ValueError("Recheck belongs to a different trial")
        if result.get("status", "measured") != "measured":
            return {"verdict": "unverified"}
        results[row["id"]] = result
    reference, candidate = results.values()
    primary = candidate["evaluation"]["primary"]
    metric = primary["metric"]
    delta = primary["value"] - reference["metrics"][metric]
    gain = delta if primary["direction"] == "max" else -delta
    sigma = max(stdev(sample[metric] for sample in result["samples"]) for result in results.values())
    if not best["result"]["evaluation"]["compliant"] or not candidate["evaluation"]["compliant"]:
        verdict = "constraints_failed"
    elif gain <= 0:
        verdict = "no_gain"
    else:
        verdict = "within_noise" if gain <= 2 * sigma else "real_gain"
    return {"verdict": verdict, "metric": metric, "gain": gain, "sigma": sigma, "results": results}


def export(run, records, out):
    if any(out.is_relative_to(run / name) for name in ("trials", "source", "rechecks", "abandoned")):
        raise ValueError("Export outside trial snapshots")
    best = best_of(records)
    if not best:
        raise ValueError("No valid measurements to export")
    scripts = verify_snapshot(run, best)
    acceptance = confirmation(run, records, best)
    with publish(out) as folder:
        shutil.copytree(scripts, folder / "scripts")
        save(folder / "best_result.json", {**best, "result_format": "external-agent-v1", "confirmation": acceptance})
        save(folder / "run.json", read(run / "run.json"))
        save(folder / "history.json", records)
        lines = [
            "# External Agent tuning",
            "",
            "External Agent ranking under run.json goals. This is not a core OptiX PerformanceIndex.",
            "",
            f"Search candidate — {best['id']}",
            f"Independent recheck — {acceptance['verdict']}. Only real_gain supports a gain claim.",
            "",
            "| Trial | Purpose | Status | Compliant | Objective | Worst violation |",
            "|---|---|---|---|---|---|",
        ]
        for row in records:
            result = row["result"]
            score = result.get("evaluation", {})
            primary = score.get("primary", {})
            purpose = row["changes"].get("trial_type", "optimization") if row["round"] else "baseline"
            lines.append(
                f"| {row['id']} | {purpose} | {result['status']} | {score.get('compliant', '-')} | "
                f"{primary.get('metric', '')} {primary.get('value', '-')} | {score.get('max_violation', '-')} |"
            )
        if "results" in acceptance:
            metric = acceptance["metric"]
            lines.extend(["", f"Independent {metric} medians (noise band ±{2 * acceptance['sigma']:.6g})", ""])
            for name, sample in acceptance["results"].items():
                lines.append(f"- {name} — {sample['metrics'][metric]:.6g} (n={len(sample['samples'])})")
        (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "result_format": "external-agent-v1",
        "best": best["id"],
        "out": str(out),
        "compliant": best["result"]["evaluation"]["compliant"],
        "confirmation": acceptance["verdict"],
    }


def manage_deployment(run, meta, records, trial, args):
    folder = run / "trials" / trial["id"]
    trial_hash = digest(folder / "trial.json")
    is_recheck = args.action == "abandon-recheck" or args.recheck
    if is_recheck:
        folder = run / "rechecks" / records[-1]["id"] / trial["id"]
    if args.action != "register":
        return deployment.reconcile(run, folder, trial_hash, args, read, save)
    deployment.require_idle(run)
    if not meta["spec"]["files"] or time.time() >= meta["deadline"]:
        raise ValueError("No deployment for endpoint-only or expired runs")
    if is_recheck:
        check_recheck(records, trial)
        if folder.exists():
            raise ValueError("Recheck already exists")
    elif trial != records[-1] or trial["result"]["status"] != "prepared":
        raise ValueError("Register only the current prepared trial")
    verify_snapshot(run, trial)
    check_inputs(meta, trial)
    receipt = deployment.register_deployment(folder, trial_hash, read(args.receipt))
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / "deployment.json", receipt)
    return receipt


def dispatch(args):
    run = args.run_dir.resolve()
    if args.action == "init":
        checkout = next((p for p in Path(__file__).resolve().parents if (p / ".git").exists()), None)
        if checkout and run.is_relative_to(checkout):
            raise ValueError("Place the external run outside the source checkout")
        return init(run, args.spec)
    if args.action == "status":
        state = plan(read(run / "run.json"), history(run))
        progress = run / "trials" / state["last"] / "progress.json"
        if state["status"] == "started" and progress.is_file():
            state["progress"] = read(progress)
        return deployment.deployment_status(run, state, read)
    if not (run / "run.json").is_file():
        raise ValueError("Expected an external Agent run directory")
    with writer(run):
        meta = read(run / "run.json")
        records = history(run)
        if args.action == "export":
            return export(run, records, args.out.resolve())
        if args.action == "draft":
            deployment.require_idle(run)
            return create_draft(run, meta, records, args.out.resolve())
        if args.action == "prepare":
            changes = read(args.changes) if args.changes else {}
            if not isinstance(changes, dict) or not isinstance(changes.get("params", {}), dict):
                raise ValueError("Expected changes and params to be JSON objects")
            existing = next((r for r in records if r["id"] == args.trial), None)
            if existing:
                if json.dumps(existing["changes"], sort_keys=True) != json.dumps(changes, sort_keys=True):
                    raise ValueError("Conflicting changes for an existing trial")
                if existing["parent"] and "baseline_params" in meta["spec"]:
                    parent = next((r for r in records if r["id"] == existing["parent"]), None)
                    if draft_hashes(args.draft, parent) != existing["files"]:
                        raise ValueError("Conflicting draft for an existing trial")
                elif args.draft:
                    raise ValueError("Only direct-edit candidates accept --draft")
                verify_snapshot(run, existing)
                return read(run / "trials" / args.trial / "trial.json")
            deployment.require_idle(run)
            check_harness(meta)
            state = plan(meta, records)
            if state["action"] != "prepare" or state["trial"] != args.trial:
                raise ValueError(f"Unexpected trial, current plan: {state}")
            parent = best_of(records)
            if not parent:
                if changes or snapshot_hashes(run / "source", meta["files"]) != meta["files"]:
                    raise ValueError("Baseline retry must use the original files and parameters")
            return prepare(run, meta["spec"], args.trial, changes, parent, args.draft)
        trial = next((r for r in records if r["id"] == args.trial), None)
        if not trial:
            raise ValueError("Unknown trial")
        if args.action in ("register", "release", "abandon-recheck"):
            return manage_deployment(run, meta, records, trial, args)
        if args.action == "recheck":
            return recheck(run, meta, records, trial, args)
        return execute(run, meta, trial, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("init").add_argument("--spec", type=Path, required=True)
    commands.add_parser("status")
    commands.add_parser("draft", help="Copy the best snapshot for direct editing").add_argument(
        "--out", required=True, type=Path
    )
    commands.add_parser("export").add_argument("--out", required=True, type=Path)
    prepare_cmd = commands.add_parser("prepare")
    prepare_cmd.add_argument("--changes", type=Path)
    prepare_cmd.add_argument("--draft", type=Path, help="Edited draft directory including base.json and scripts/")
    measure_cmd = commands.add_parser("measure")
    recheck_cmd = commands.add_parser("recheck")
    for command in (measure_cmd, recheck_cmd):
        command.add_argument("--endpoint", required=True)
        command.add_argument("--handle")
        command.add_argument("--instance-id")
    register = commands.add_parser("register")
    register.add_argument("--receipt", type=Path, required=True)
    release = commands.add_parser("release")
    abandon = commands.add_parser("abandon-recheck")
    for command in (register, release):
        command.add_argument("--recheck", action="store_true")
    for command in (release, abandon):
        command.add_argument("--handle")
        command.add_argument("--evidence", required=True)
        command.add_argument("--confirm-cleanup", action="store_true")
    fail_cmd = commands.add_parser("fail")
    fail_cmd.add_argument("--reason", required=True)
    for command in (prepare_cmd, measure_cmd, recheck_cmd, fail_cmd, register, release, abandon):
        command.add_argument("--trial", required=True)
    try:
        result = dispatch(parser.parse_args())
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 3 if result.get("status") in ("failed", "invalid") and "action" not in result else 0


if __name__ == "__main__":
    sys.exit(main())
