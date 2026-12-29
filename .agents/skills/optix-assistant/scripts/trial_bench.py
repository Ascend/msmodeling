# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodeling is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Ownership: agent. Measure an already deployed OpenAI-compatible service."""

import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from http.client import HTTPException
from statistics import median
from urllib.parse import urlsplit

from trial_process import benchmark_process
from trial_metrics import evaluate, number, parse_aisbench, parse_vllm


def validate_workload(spec):
    workload = spec["workload"]
    for key in ("input_len", "output_len", "num_requests", "concurrency", "passes"):
        value = workload.get(key, 1 if key == "passes" else None)
        if type(value) is not int or value < 1:
            raise ValueError(f"Expected a positive integer for {key}")
    if workload["concurrency"] > workload["num_requests"]:
        raise ValueError("Concurrency exceeds request count")
    if type(workload.get("seed", 0)) is not int or type(workload.get("warmup", False)) is not bool:
        raise ValueError("Expected integer seed and boolean warmup")
    if workload["client"] not in ("vllm", "ais_bench"):
        raise ValueError("Unknown benchmark client")
    fields = {
        "client",
        "input_len",
        "output_len",
        "num_requests",
        "concurrency",
        "seed",
        "passes",
        "warmup",
        "probe_seconds",
        "stall_seconds",
        "timeout_seconds",
    }
    if workload["client"] == "vllm" and workload.keys() - fields:
        raise ValueError(f"Unsupported vLLM workload fields: {sorted(workload.keys() - fields)}")
    for url in spec.get("metrics", {}).values():
        check_url(url)
    for key in ("probe_seconds", "stall_seconds", "timeout_seconds"):
        if not number(workload.get(key, 1), key):
            raise ValueError(f"{key} must be positive")
    commands = ["verify"]
    if workload["client"] == "ais_bench":
        commands.append("ais_command")
    for key in commands:
        args = spec[key]
        if not isinstance(args, list) or not args or not all(isinstance(arg, str) and arg for arg in args):
            raise ValueError(f"{key} must be an argv list")
    if "ais_command" in commands and not {"{endpoint}", "{model}", "{workload}", "{output}"} <= set(
        spec["ais_command"]
    ):
        raise ValueError("ais_command needs separate {endpoint}, {model}, {workload}, {output} arguments")


def check_url(url):
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Expected HTTP(S) endpoint without credentials, query or fragment")
    return url.rstrip("/")


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("Measurement deadline exceeded")
    return seconds


def authorized_request(url, key_name, **kwargs):
    request = urllib.request.Request(url, **kwargs)
    key = os.environ.get(key_name)
    if key:
        if not key.isascii() or not key.isprintable():
            raise ValueError(f"Invalid credential in {key_name}")
        # Never copy the bearer token to another URL on redirect.
        request.add_unredirected_header("Authorization", f"Bearer {key}")
    return request


def probe(endpoint, model, timeout):
    payload = {"model": model, "messages": [{"role": "user", "content": "Reply OK"}], "max_tokens": 4, "stream": False}
    request = authorized_request(
        endpoint + "/v1/chat/completions",
        "OPENAI_API_KEY",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read(65536))
    except HTTPException as exc:
        raise RuntimeError(f"Probe failed: {exc}") from exc
    if body.get("model") != model or not body.get("choices") or not body["choices"][0].get("finish_reason"):
        raise ValueError("Probe did not complete a generation for the requested model")
    return {"model": model, "finish_reason": body["choices"][0]["finish_reason"]}


def observe(spec, endpoint, params, deadline, directory, stage):
    args = [endpoint if arg == "{endpoint}" else arg for arg in spec["verify"]]
    with (directory / f"{stage}.log").open("wb") as log:
        proc = subprocess.run(
            args, stdout=subprocess.PIPE, stderr=log, timeout=min(30, remaining(deadline)), check=True
        )
    data = json.loads(proc.stdout)
    identity = {key: data[key] for key in ("instance_id", "endpoint", "model", "effective_params")}
    actual = identity["effective_params"]
    if not isinstance(actual, dict):
        raise ValueError("Expected effective_params from the live service")
    identity["effective_params"] = {key: actual.get(key) for key in params}
    (directory / f"{stage}.json").write_text(json.dumps(identity), encoding="utf-8")
    if not identity["instance_id"] or identity["endpoint"] != endpoint or identity["model"] != spec["model"]:
        raise ValueError("Deployment endpoint, model or instance does not match")
    if any(type(actual.get(k)) is not type(v) or actual[k] != v for k, v in params.items()):
        raise ValueError("Observed parameters do not match prepared candidate")
    return identity


def sample_roles(targets, path, stop):
    """Slow or unavailable diagnostic endpoints must never hold up the watchdog."""
    with path.open("w", encoding="utf-8") as stream:
        while not stop.is_set():
            for role, url in targets.items():
                if stop.is_set():
                    return
                sample = {"time": time.time(), "role": role}
                try:
                    request = authorized_request(url, "OPTIX_METRICS_API_KEY")
                    with urllib.request.urlopen(request, timeout=2) as response:
                        sample["text"] = response.read(2**20).decode(errors="replace")
                except (OSError, ValueError, HTTPException) as exc:
                    sample["error"] = type(exc).__name__
                stream.write(json.dumps(sample) + "\n")
                stream.flush()
            stop.wait(5)


class Progress:
    """Track only the current benchmark's counters, never log activity or unrelated service traffic."""

    def __init__(self, total):
        self.total = total
        self.completed = -1
        self.tokens = 0
        self.last_change = None
        self.tail = b""

    def update(self, chunk, now):
        data = self.tail + chunk
        self.tail = data[-96:]
        for count, total in re.findall(rb"(?<!\d)(\d+)/(\d+)(?=[ \t]+\[)", data):
            if int(total) == self.total and self.completed < int(count) <= self.total:
                self.completed = int(count)
                self.last_change = now
        for tokens in re.findall(rb"OPTIX_GENERATED_TOKENS=(\d+)\s", data):
            if self.last_change is None or int(tokens) > self.tokens:
                self.tokens = int(tokens)
                self.last_change = now


def run_client(command, directory, workload, deadline):
    progress = Progress(workload["num_requests"])
    timeout = workload.get("stall_seconds", 900)
    path = directory / "client.log"
    remaining(deadline)
    with path.open("wb") as output, path.open("rb") as reader:
        progress_file = directory.parent / "progress.json"
        pending = progress_file.with_suffix(".tmp")
        last_published = None
        with benchmark_process(command, output) as process:
            while process.poll() is None:
                now = time.monotonic()
                progress.update(reader.read(256 * 1024), now)
                counters = (progress.completed, progress.tokens)
                if last_published != counters:
                    event = {
                        "pass": directory.name,
                        "pid": process.pid,
                        "observed_at": time.time(),
                        "completed": progress.completed if progress.completed >= 0 else None,
                        "total": progress.total,
                        "generated_tokens": progress.tokens,
                        "stall_monitor": progress.last_change is not None,
                    }
                    pending.write_text(json.dumps(event), encoding="utf-8")
                    os.replace(pending, progress_file)
                    last_published = counters
                if progress.last_change is not None and now - progress.last_change >= timeout:
                    raise TimeoutError(
                        f"Benchmark stalled {timeout}s, completed={progress.completed}, tokens={progress.tokens}"
                    )
                time.sleep(min(1, remaining(deadline), timeout / 4))
            if process.returncode:
                raise RuntimeError(f"Benchmark exited with code {process.returncode}")


def command_for(spec, endpoint, directory):
    workload = spec["workload"]
    if workload["client"] == "ais_bench":
        values = {
            "{endpoint}": endpoint,
            "{model}": spec["model"],
            "{workload}": str(directory / "workload.json"),
            "{output}": str(directory),
        }
        return [values.get(arg, arg) for arg in spec["ais_command"]]
    percentiles = sorted({int(n) for n in re.findall(r"_p(\d+)", json.dumps(spec["goal"]))})
    args = [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "openai-chat",
        "--base-url",
        endpoint,
        "--endpoint",
        "/v1/chat/completions",
        "--model",
        spec.get("model_path", spec["model"]),
        "--served-model-name",
        spec["model"],
        "--dataset-name",
        "random",
        "--ignore-eos",
        "--random-input-len",
        str(workload["input_len"]),
        "--random-output-len",
        str(workload["output_len"]),
        "--num-prompts",
        str(workload["num_requests"]),
        "--max-concurrency",
        str(workload["concurrency"]),
        "--seed",
        str(workload.get("seed", 0)),
        "--save-result",
        "--result-dir",
        str(directory),
        "--result-filename",
        "benchmark.json",
    ]
    if percentiles:
        args.extend(["--metric-percentiles", ",".join(map(str, percentiles))])
    return args


def measure(spec, endpoint, params, directory, deadline, expected_instance=None):
    workload = spec["workload"]
    goal = spec["goal"]
    endpoint = check_url(endpoint)
    identity = observe(spec, endpoint, params, deadline, directory, "before")
    if expected_instance is not None and identity["instance_id"] != expected_instance:
        raise ValueError("Observed instance does not match registered deployment")
    smoke = probe(endpoint, spec["model"], min(remaining(deadline), workload.get("probe_seconds", 90)))
    (directory / "probe.json").write_text(json.dumps(smoke), encoding="utf-8")
    samples = []
    start = 0 if workload.get("warmup") else 1
    for index in range(start, workload.get("passes", 1) + 1):
        folder = directory / (f"pass-{index}" if index else "warmup")
        folder.mkdir()
        (folder / "workload.json").write_text(json.dumps(workload), encoding="utf-8")
        command = command_for(spec, endpoint, folder)
        (folder / "command.json").write_text(json.dumps(command), encoding="utf-8")
        stop = threading.Event()
        targets = {role: check_url(url) for role, url in spec.get("metrics", {}).items()}
        if targets:
            thread = threading.Thread(target=sample_roles, args=(targets, folder / "metrics.jsonl", stop), daemon=True)
            thread.start()
        try:
            run_client(
                command, folder, workload, min(deadline, time.monotonic() + workload.get("timeout_seconds", 3600))
            )
        finally:
            stop.set()
            if targets:
                thread.join(timeout=3)
        count = workload["num_requests"]
        if workload["client"] == "vllm":
            metrics = parse_vllm(folder / "benchmark.json", count)
        else:
            metrics = parse_aisbench(folder, count)
        if index:
            evaluate(metrics, goal)
            samples.append(metrics)
    if observe(spec, endpoint, params, deadline, directory, "after") != identity:
        raise ValueError("Service instance changed during measurement")
    remaining(deadline)
    metrics = {key: median(row[key] for row in samples) for key in sorted(set.intersection(*map(set, samples)))}
    return {"deployment": identity, "samples": samples, "metrics": metrics, "evaluation": evaluate(metrics, goal)}
