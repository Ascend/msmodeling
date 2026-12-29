# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodeling is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Ownership: agent. Goal-driven ranking and strict raw-result readers for external trials."""

import csv
import json
import math
import operator
import re
from pathlib import Path

OPS = {"<=": operator.le, "<": operator.lt, ">=": operator.ge, ">": operator.gt, "==": operator.eq}
METRIC = re.compile(r"(?:qps|output_throughput|success_rate|(?:ttft|tpot)_(?:avg|p[1-9]\d?))")


def number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Missing or invalid {label}: {value!r}")
    return value


def validate_goal(goal):
    primary = goal["primary_objective"]
    if primary["direction"] not in ("min", "max"):
        raise ValueError("primary_objective.direction must be min or max")
    for item in [primary, *goal.get("hard_constraints", [])]:
        if not METRIC.fullmatch(item["metric"]):
            raise ValueError(f"Unsupported metric: {item['metric']}")
    for item in goal.get("hard_constraints", []):
        if item["op"] not in OPS or not number(item["value"], item["metric"]):
            raise ValueError("Expected comparison operator and positive threshold")
        if item["metric"] == "success_rate" and item["value"] > 1:
            raise ValueError("success_rate must be a fraction")


def evaluate(metrics, goal):
    """Prefer feasibility, then smallest worst relative violation, then the primary objective."""
    primary = goal["primary_objective"]
    value = number(metrics.get(primary["metric"]), primary["metric"])
    constraints = []
    for item in goal.get("hard_constraints", []):
        actual = number(metrics.get(item["metric"]), item["metric"])
        threshold = item["value"]
        passed = OPS[item["op"]](actual, threshold)
        violation = 0.0 if passed else abs(actual - threshold) / threshold
        constraints.append({**item, "actual": actual, "passed": passed, "violation": violation})
    return {
        "constraints": constraints,
        "compliant": all(item["passed"] for item in constraints),
        "max_violation": max((item["violation"] for item in constraints), default=0.0),
        "primary": {**primary, "value": value},
    }


def rank(result):
    score = result["evaluation"]
    primary = score["primary"]
    objective = primary["value"] if primary["direction"] == "min" else -primary["value"]
    return not score["compliant"], score["max_violation"], objective


def _rates(total, completed, expected, qps, tokens):
    if (
        type(total) is not int
        or total <= 0
        or total != expected
        or type(completed) is not int
        or not 0 <= completed <= total
    ):
        raise ValueError(f"Request count mismatch: {completed}/{total}, expected {expected}")
    metrics = {"success_rate": completed / total}
    for key, value in (("qps", qps), ("output_throughput", tokens)):
        if value is not None:
            metrics[key] = number(value, key)
    return metrics


def parse_vllm(path: Path, expected: int):
    data = json.loads(path.read_text(encoding="utf-8"))
    count = data.get("completed")
    if "failed" in data and (type(data["failed"]) is not int or count != expected - data["failed"]):
        raise ValueError("Inconsistent completed/failed counts")
    total = data.get("num_prompts")
    if total is None and type(count) is int:
        total = count + data.get("failed", 0)
    metrics = _rates(total, count, expected, data.get("request_throughput"), data.get("output_throughput"))
    if not count:
        return metrics  # No latency samples, even if the client writes zero placeholders.
    for key, value in data.items():
        match = re.fullmatch(r"(mean|p[1-9]\d?)_(ttft|tpot)_ms", key)
        if match and value is not None:
            stat, metric = match.groups()
            suffix = "avg" if stat == "mean" else stat
            metrics[f"{metric}_{suffix}"] = number(value, key) / 1000
    return metrics


def parse_aisbench(directory: Path, expected: int):
    """Read the native paired AISBench CSV + JSON for exactly one measured task."""
    files = list(directory.glob("*/performances/*/*.csv"))
    if len(files) != 1:
        raise ValueError(f"Expected one AISBench result pair, found {len(files)}")
    path = files[0]
    data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    stage = "total" if "total" in data["Total Requests"] else "stable"

    def rate(key):
        value = data.get(key, {}).get(stage)
        return float(str(value).split()[0]) if value is not None else None

    metrics = _rates(
        data["Total Requests"][stage],
        data["Success Requests"][stage],
        expected,
        rate("Request Throughput"),
        rate("Output Token Throughput"),
    )
    if not metrics["success_rate"]:
        return metrics
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["Performance Parameters"].strip().lower()
            if name not in ("ttft", "tpot") or row.get("Stage", stage).strip().lower() != stage:
                continue
            for key, text in row.items():
                suffix = key.strip().lower().replace("average", "avg")
                metric = f"{name}_{suffix}"
                if not METRIC.fullmatch(metric) or not text.strip() or text.strip() in ("-", "N/A"):
                    continue
                parts = text.lower().split()
                if len(parts) != 2 or parts[1] not in ("s", "ms", "us"):
                    raise ValueError(f"Expected explicit AISBench latency unit (s, ms, us) for {metric}")
                unit = parts[1]
                if metric in metrics:
                    raise ValueError(f"Invalid or duplicate AISBench value for {metric}")
                metrics[metric] = number(float(parts[0]), metric) / {"s": 1, "ms": 1000, "us": 1000000}[unit]
    return metrics
