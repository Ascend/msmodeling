# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodeling is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Ownership: agent. Journal external deployments without executing service commands."""

import time
from uuid import uuid4

from trial_bench import check_url


def pending(run):
    # An unfinished recheck may predate deployment receipts.
    for folder in run.glob("rechecks/*/*"):
        if folder.is_dir() and not (folder / "result.json").exists():
            return folder
    for pattern in ("trials/*/deployment.json", "rechecks/*/*/deployment.json"):
        for path in run.glob(pattern):
            if not (path.parent / "release.json").exists():
                return path.parent
    return None


def deployment_status(run, state, read):
    folder = pending(run)
    if not folder:
        return state
    receipt = folder / "deployment.json"
    done = (folder / "result.json").exists()
    active = read(receipt) if receipt.is_file() else {}
    action = "release" if done else "inspect"
    if active and not done and state["remaining_seconds"] and not (folder / "started.json").exists():
        action = "recheck" if folder.parent.parent == run / "rechecks" else "measure"
    return {
        **state,
        "action": action,
        "trial": folder.name,
        "folder": folder.relative_to(run).as_posix(),
        "deployment": active,
    }


def require_idle(run):
    if pending(run):
        raise ValueError("Inspect and reconcile the previous deployment or interrupted recheck first")


def register_deployment(folder, trial_hash, details):
    """Record a unique launch handle before calling the external platform."""
    fields = {"ownership", "handle", "resources", "stop_method"}
    if (
        not isinstance(details, dict)
        or set(details) != fields
        or not all(isinstance(v, str) and v.strip() for v in details.values())
    ):
        raise ValueError("Provide ownership, handle, resources and stop_method as non-empty strings")
    if details["ownership"] not in ("owned", "borrowed", "reused"):
        raise ValueError("Expected owned, borrowed or reused deployment")
    return {**details, "trial": folder.name, "trial_sha256": trial_hash, "registered_at": time.time()}


def receipt_for(folder, trial_hash, read):
    path = folder / "deployment.json"
    if not path.is_file() or (folder / "release.json").exists():
        raise ValueError("Register the deployment before launching a service")
    receipt = read(path)
    if receipt["trial_sha256"] != trial_hash or receipt["trial"] != folder.name:
        raise ValueError("Deployment belongs to a different trial")
    return receipt


def reconcile(run, folder, trial_hash, args, read, save):
    """Require an external acknowledgement. Never run a user-supplied stop instruction."""
    if not args.evidence.strip() or not args.confirm_cleanup:
        raise ValueError("Confirm cleanup and provide evidence")
    if not folder.is_dir() or pending(run) != folder:
        raise ValueError("No matching pending deployment or recheck")
    completed = (folder / "result.json").is_file()
    if (args.action == "release") != completed:
        raise ValueError("Finish or fail a trial before release. Use abandon-recheck only for interrupted rechecks")
    evidence = {"time": time.time(), "evidence": args.evidence, "trial_sha256": trial_hash}
    if (folder / "deployment.json").exists():
        receipt = receipt_for(folder, trial_hash, read)
        if receipt["handle"] != args.handle:
            raise ValueError("Deployment handle mismatch")
        evidence.update(handle=args.handle, disposition="stopped" if receipt["ownership"] == "owned" else "returned")
    if args.action == "release":
        save(folder / "release.json", evidence)
        return evidence
    archive = run / "abandoned" / folder.parent.name / (folder.name + "-" + uuid4().hex)
    archive.parent.mkdir(exist_ok=True, parents=True)
    evidence["archive"] = archive.relative_to(run).as_posix()
    save(folder / "abandon.json", evidence)
    folder.rename(archive)
    return evidence


def attach(folder, trial_hash, args, read, save):
    receipt = receipt_for(folder, trial_hash, read)
    if receipt["handle"] != args.handle or not args.instance_id or not args.instance_id.strip():
        raise ValueError("Supply the registered handle and live instance identity")
    updated = {**receipt, "instance_id": args.instance_id, "endpoint": check_url(args.endpoint)}
    if "instance_id" in receipt and updated != receipt:
        raise ValueError("Cannot replace a registered instance")
    save(folder / "deployment.json", updated)
    return updated
