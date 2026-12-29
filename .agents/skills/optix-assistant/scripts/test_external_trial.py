# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodeling is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Ownership: agent (test). Exercise external trials without an OptiX installation or NPU."""

import json
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import external_trial as trial
import trial_bench as bench
from trial_metrics import evaluate, parse_aisbench, parse_vllm, rank

SCRIPT = Path(trial.__file__)
GOAL = {
    "primary_objective": {"metric": "qps", "direction": "max"},
    "hard_constraints": [{"metric": "ttft_p99", "op": "<=", "value": 0.5}],
}


@pytest.fixture
def service():
    state = {"model": "qwen", "instance_id": "first", "effective_params": {"batch": 8192}}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["metrics_auth"] = self.headers.get("Authorization")
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"requests 8")

        def do_POST(self):
            if state.get("auth") and self.headers.get("Authorization") != state["auth"]:
                self.send_error(401)
                return
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["model"] == "qwen"
            self.send_response(200)
            self.end_headers()
            data = {"model": "qwen", "choices": [{"finish_reason": "stop"}]}
            self.wfile.write(json.dumps({"ok": True} if state.get("broken") else data).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        state["endpoint"] = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def setup(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "card.md").write_text("Batch tuning", encoding="utf-8")
    spec = {
        "knowledge_root": str(knowledge),
        "files": ["launch.sh"],
        "bindings": {
            "batch": {"file": "launch.sh", "template": "--batch {value}", "default": 8192, "choices": [8192, 6144]}
        },
        "model": "qwen",
        "verify": [sys.executable, "-c", "import sys;print(open(sys.argv[1]).read())", str(tmp_path / "live.json")],
        "workload": {
            "client": "ais_bench",
            "input_len": 16,
            "output_len": 4,
            "num_requests": 8,
            "concurrency": 4,
        },
        "ais_command": [sys.executable, str(tmp_path / "client.py"), "{endpoint}", "{model}", "{workload}", "{output}"],
        "goal": GOAL,
        "budget": {"max_rounds": 2, "max_seconds": 180},
    }
    (tmp_path / "launch.sh").write_text("serve --batch 8192\n", encoding="utf-8")
    (tmp_path / "client.py").write_text(
        """import json, sys
from pathlib import Path
if Path(__file__).with_name("client-fail").exists():
    raise SystemExit(1)
endpoint, model, workload, out = sys.argv[1:]
assert endpoint.startswith('http://127.0.0.1:') and model == 'qwen'
assert json.loads(Path(workload).read_text())['num_requests'] == 8
base = Path(out) / 'run' / 'performances' / 'model'
base.mkdir(parents=True)
(base/'test.csv').write_text('Performance Parameters,Stage,P99\\nTTFT,total,400 ms\\n')
qps = 4 if Path(out).parent.name == 'r1-a1' else 3
(base/'test.json').write_text(json.dumps({'Total Requests':{'total':8},'Success Requests':{'total':8},
                                          'Request Throughput':{'total':str(qps)+' req/s'}}))
""",
        encoding="utf-8",
    )
    trial.save(
        tmp_path / "changes.json",
        {
            "params": {"batch": 6144},
            "knowledge_refs": ["card.md"],
            "reason": "queue",
            "expected_effect": "lower TTFT",
            "risk": "lower throughput",
        },
    )
    return spec


def cli(root, *args, code=0):
    run = root / "run"
    process = subprocess.run(
        [sys.executable, "-B", str(SCRIPT), "--run-dir", str(run), *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )
    assert process.returncode == code, (process.stdout, process.stderr)
    return json.loads(process.stdout) if code != 2 else process.stderr


def register(root, trial_id="r0-a1", *scope, ownership="owned"):
    details = {
        "ownership": ownership,
        "handle": "job-" + trial_id,
        "resources": "device0",
        "stop_method": "cancel job" if ownership == "owned" else "return to owner",
    }
    trial.save(root / "receipt.json", details)
    return cli(root, "register", "--trial", trial_id, "--receipt", root / "receipt.json", *scope)


def deployed(root, *args, code=0):
    trial_id = args[2]
    scope = ["--recheck"] if args[0] == "recheck" else []
    receipt = register(root, trial_id, *scope)
    handle = ["--handle", receipt["handle"]]
    instance = trial.read(root / "live.json")["instance_id"]
    result = cli(root, *args, *handle, "--instance-id", instance, code=code)
    cli(root, "release", "--trial", trial_id, *scope, *handle, "--confirm-cleanup", "--evidence", "job gone")
    return result


def test_script_to_export_and_replay(tmp_path, setup, service):
    setup["workload"].update(warmup=True, passes=2)
    trial.save(tmp_path / "spec.json", setup)
    trial.save(tmp_path / "live.json", service)
    cli(tmp_path, "init", "--spec", tmp_path / "spec.json")
    baseline = ("measure", "--trial", "r0-a1", "--endpoint", service["endpoint"])
    first = deployed(tmp_path, *baseline)
    assert len(first["samples"]) == 2
    assert first["metrics"]["ttft_p99"] == 0.4
    assert (tmp_path / "run/trials/r0-a1/warmup/client.log").exists()
    cmd = ("prepare", "--trial", "r1-a1", "--changes", tmp_path / "changes.json")
    assert cli(tmp_path, *cmd) == cli(tmp_path, *cmd)
    assert cli(tmp_path, "status")["trial"] == "r1-a1"
    service.update(instance_id="second", effective_params={"batch": 6144})
    trial.save(tmp_path / "live.json", service)
    deployed(tmp_path, "measure", "--trial", "r1-a1", "--endpoint", service["endpoint"])
    assert cli(tmp_path, *baseline) == first
    assert cli(tmp_path, "status")["best"] == "r1-a1"
    assert "Conflicting" in cli(tmp_path, *baseline[:-1], "http://localhost:9999", code=2)
    out = tmp_path / "winner"
    assert cli(tmp_path, "export", "--out", out)["confirmation"] == "unverified"
    assert "6144" in (out / "scripts/launch.sh").read_text()
    assert "8192" in (tmp_path / "launch.sh").read_text()
    assert trial.read(out / "best_result.json")["result"]["deployment"]["instance_id"] == "second"
    assert "+serve --batch 6144" in (tmp_path / "run/trials/r1-a1/diff.patch").read_text()
    path = tmp_path / "run/trials/r1-a1/result.json"
    trial.save(path, first)
    assert "different trial" in cli(tmp_path, "status", code=2)


@pytest.fixture
def direct(tmp_path, setup):
    setup.pop("bindings")
    setup.update(
        files=["launch.sh", "conf/server.json", "wrapper.sh"],
        editable_files=["launch.sh", "conf/server.json"],
        baseline_params={"batch": 8192, "cache": False, "tp": 1},
        forbidden=["tp"],
        invalid_combinations=[{"batch": 2048, "cache": True}],
    )
    (tmp_path / "launch.sh").write_bytes(b'export BATCH=8192\nexec serve --config conf/server.json\n')
    (tmp_path / "wrapper.sh").write_bytes(b'exec bash launch.sh\n')
    (tmp_path / "conf").mkdir()
    (tmp_path / "conf/server.json").write_bytes(b'{"cache": false}')
    trial.save(tmp_path / "spec.json", setup)
    return setup


def test_direct_edits_to_export(tmp_path, direct, service):
    service["effective_params"] = direct["baseline_params"]
    trial.save(tmp_path / "live.json", service)
    cli(tmp_path, "init", "--spec", tmp_path / "spec.json")
    deployed(tmp_path, "measure", "--trial", "r0-a1", "--endpoint", service["endpoint"])
    draft = tmp_path / "draft"
    info = cli(tmp_path, "draft", "--out", draft)
    assert info["parent"] == "r0-a1" and info["params"] == service["effective_params"]
    scripts = draft / "scripts"
    (scripts / "launch.sh").write_bytes(b'export BATCH=5120\nexec serve --config conf/server.json\n')
    (scripts / "conf/server.json").write_bytes(b'{"cache": true}')
    path = tmp_path / "changes.json"
    trial.save(path, {**trial.read(path), "params": {"batch": 5120, "cache": True}})
    cmd = ("prepare", "--trial", "r1-a1", "--draft", draft, "--changes", path)
    row = cli(tmp_path, *cmd)
    assert row == cli(tmp_path, *cmd)
    assert row["params"] == {"batch": 5120, "cache": True, "tp": 1}
    run = tmp_path / "run"
    diff = (run / "trials/r1-a1/diff.patch").read_text()
    assert "+export BATCH=5120" in diff and '+{"cache": true}' in diff
    assert "wrapper.sh" not in diff and "No newline at end of file" in diff
    (scripts / "launch.sh").write_text("different\n")
    assert "Conflicting draft" in cli(tmp_path, *cmd, code=2)
    service.update(instance_id="second", effective_params=row["params"])
    trial.save(tmp_path / "live.json", service)
    deployed(tmp_path, "measure", "--trial", "r1-a1", "--endpoint", service["endpoint"])
    out = tmp_path / "winner"
    assert cli(tmp_path, "export", "--out", out)["best"] == "r1-a1"
    assert trial.read(out / "best_result.json")["result_format"] == "external-agent-v1"
    assert trial.snapshot_hashes(out / "scripts", direct["files"]) == row["files"]
    assert trial.read(out / "scripts/conf/server.json") == {"cache": True}
    assert (tmp_path / "conf/server.json").read_bytes() == b'{"cache": false}'
    assert (run / "trials/r0-a1/scripts/launch.sh").read_bytes() == (tmp_path / "launch.sh").read_bytes()
    assert "current best" in cli(tmp_path, "prepare", "--trial", "r2-a1", *cmd[3:], code=2)
    assert cli(tmp_path, "draft", "--out", tmp_path / "next")["parent"] == "r1-a1"


def test_draft_guards_and_live_mismatch(tmp_path, direct, service):
    run = tmp_path / "run"
    trial.init(run, tmp_path / "spec.json")
    meta = trial.read(run / "run.json")
    service["effective_params"] = direct["baseline_params"]
    trial.save(tmp_path / "live.json", service)
    deployed(tmp_path, "measure", "--trial", "r0-a1", "--endpoint", service["endpoint"])
    parent = trial.best_of(trial.history(run))
    draft = tmp_path / "draft"
    trial.create_draft(run, meta, [parent], draft)
    scripts = draft / "scripts"
    changes = trial.read(tmp_path / "changes.json")

    with pytest.raises(ValueError, match="--draft"):
        trial.prepare(run, direct, "r1-a1", changes, parent)

    def submit():
        return trial.prepare(run, direct, "r1-a1", changes, parent, draft)

    with pytest.raises(ValueError, match="together"):
        submit()
    (scripts / "unexpected").touch()
    with pytest.raises(ValueError, match="Unexpected snapshot"):
        submit()
    (scripts / "unexpected").unlink()
    (scripts / "wrapper.sh").write_text("echo unexpected")
    with pytest.raises(ValueError, match="editable_files"):
        submit()
    (scripts / "wrapper.sh").write_bytes((tmp_path / "wrapper.sh").read_bytes())
    (scripts / "conf/server.json").write_text("{")
    with pytest.raises(json.JSONDecodeError):
        submit()
    (scripts / "conf/server.json").unlink()
    with pytest.raises(ValueError, match="list changed"):
        submit()
    assert not (run / "trials/r1-a1").exists()
    (scripts / "conf/server.json").write_bytes((tmp_path / "conf/server.json").read_bytes())
    (scripts / "launch.sh").write_text("export BATCH=6144\n")
    row = submit()
    service["effective_params"] = {**row["params"], "tp": 2}
    trial.save(tmp_path / "live.json", service)
    result = deployed(tmp_path, "measure", "--trial", "r1-a1", "--endpoint", service["endpoint"], code=3)
    assert result["status"] == "invalid" and "parameters" in result["error"]
    assert not (run / "trials/r1-a1/pass-1").exists()
    retry = tmp_path / "retry"
    info = cli(tmp_path, "draft", "--out", retry)
    assert info["parent"] == "r0-a1" and info["trial"] == "r1-a2"
    assert trial.snapshot_hashes(retry / "scripts", direct["files"]) == parent["files"]


def test_direct_baseline_retry_uses_original_snapshot(tmp_path, direct):
    before = cli(tmp_path, "init", "--spec", tmp_path / "spec.json")
    cli(tmp_path, "fail", "--trial", "r0-a1", "--reason", "deployment failed", code=3)
    assert "No candidate due" in cli(tmp_path, "draft", "--out", tmp_path / "draft", code=2)
    (tmp_path / "launch.sh").write_text("changed after init")
    after = cli(tmp_path, "prepare", "--trial", "r0-a2")
    assert after["params"] == direct["baseline_params"] and after["files"] == before["files"]


def test_direct_constraints_and_mode_separation(tmp_path, direct):
    for overrides in ({"tp": 2}, {"extra": 10}, {"cache": 1}, {"batch": 2048, "cache": True}):
        with pytest.raises(ValueError):
            trial.validate_params(direct, {**direct["baseline_params"], **overrides})
    for overrides in ({"bindings": {}}, {"editable_files": ["../bad"]}, {"forbidden": ["unverified"]}):
        trial.save(tmp_path / "spec.json", {**direct, **overrides})
        with pytest.raises(ValueError):
            trial.init(tmp_path / "run", tmp_path / "spec.json")
    with pytest.raises(ValueError, match="baseline_params"):
        trial.create_draft(tmp_path, {"spec": {"bindings": {}}}, [], tmp_path / "draft")


def test_probe_and_evidence_are_mandatory(tmp_path, setup, service):
    trial.save(tmp_path / "spec.json", setup)
    cli(tmp_path, "init", "--spec", tmp_path / "spec.json")
    trial.save(tmp_path / "live.json", service)
    service["broken"] = True
    result = deployed(tmp_path, "measure", "--trial", "r0-a1", "--endpoint", service["endpoint"], code=3)
    assert "generation" in result["error"]
    assert not (tmp_path / "run/trials/r0-a1/pass-1").exists()
    assert cli(tmp_path, "status")["trial"] == "r0-a2"
    cli(tmp_path, "prepare", "--trial", "r0-a2")
    service.update(broken=False, effective_params={"batch": 6144})
    trial.save(tmp_path / "live.json", service)
    result = deployed(tmp_path, "measure", "--trial", "r0-a2", "--endpoint", service["endpoint"], code=3)
    assert "parameters" in result["error"]
    assert cli(tmp_path, "status")["action"] == "pause"
    assert "No valid" in cli(tmp_path, "export", "--out", tmp_path / "best", code=2)


def test_interruption_and_atomic_recovery(tmp_path, setup):
    trial.save(tmp_path / "spec.json", setup)
    run = tmp_path / "run"
    cli(tmp_path, "init", "--spec", tmp_path / "spec.json")
    with trial.writer(run):
        assert "active" in cli(tmp_path, "fail", "--trial", "r0-a1", "--reason", "oops", code=2)
    trial.save(run / "trials/r0-a1/started.json", {})
    assert cli(tmp_path, "status")["action"] == "inspect"
    assert "Interrupted" in cli(tmp_path, "measure", "--trial", "r0-a1", "--endpoint", "http://localhost", code=2)
    cli(tmp_path, "fail", "--trial", "r0-a1", "--reason", "lost process", code=3)
    assert cli(tmp_path, "status")["trial"] == "r0-a2"
    assert "Unexpected" in cli(tmp_path, "prepare", "--trial", "r1-a1", code=2)
    assert trial.plan({"deadline": 0}, trial.history(run))["reason"] == "deadline"


def test_snapshot_guard_and_bindings(tmp_path, setup):
    with pytest.raises(ValueError, match="outside"):
        trial.validate_params(setup, {"batch": 42})
    with pytest.raises(ValueError, match="Forbidden"):
        trial.validate_params({**setup, "invalid_combinations": [{"batch": 6144}]}, {"batch": 6144})
    for text in ("--batch 81920", "--batch 8192 --batch 8192"):
        (tmp_path / "launch.sh").write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="one exact match"):
            trial.render(tmp_path, setup, {"batch": 8192}, {"batch": 6144})
    for name in ("../outside", "/bad"):
        trial.save(tmp_path / "spec.json", {**setup, "bindings": {}, "files": [name]})
        with pytest.raises(ValueError, match="relative"):
            trial.init(tmp_path / "run", tmp_path / "spec.json")
        assert not (tmp_path / "run").exists()


def test_vllm_goal_and_missing_metrics(tmp_path, setup):
    spec = setup
    spec["workload"]["client"] = "vllm"
    args = bench.command_for(spec, "http://localhost:8100", tmp_path)
    assert args[args.index("--base-url") + 1] == "http://localhost:8100"
    assert args[args.index("--metric-percentiles") + 1] == "99"
    path = tmp_path / "benchmark.json"
    raw = {"completed": 8, "failed": 0, "request_throughput": 7, "mean_ttft_ms": 100}
    trial.save(path, raw)
    with pytest.raises(ValueError, match="ttft_p99"):
        evaluate(parse_vllm(path, 8), GOAL)
    trial.save(path, {**raw, "p99_ttft_ms": 300})
    assert evaluate(parse_vllm(path, 8), GOAL)["compliant"]
    with pytest.raises(ValueError, match="count"):
        parse_vllm(path, 16)
    with pytest.raises(ValueError, match="one AISBench"):
        parse_aisbench(tmp_path, 8)


def test_constraints_precede_primary():
    def key(ttft, qps):
        return rank({"evaluation": evaluate({"ttft_p99": ttft, "qps": qps}, GOAL)})

    assert key(0.5, 3) < key(0.4, 2) < key(0.51, 7) < key(0.6, 10)
    for value in (float("nan"), float("inf"), False, -1):
        with pytest.raises(ValueError):
            key(value, 8)


def test_diagnostic_cannot_win_or_consume_retry():
    def sample(rate, purpose):
        return {
            "id": f"r{rate}-a1",
            "round": rate,
            "attempt": 1,
            "changes": {"trial_type": purpose},
            "result": {"status": "measured", "evaluation": evaluate({"ttft_p99": 0.3, "qps": rate}, GOAL)},
        }

    rows = [sample(1, "optimization"), sample(2, "diagnosis")]
    assert trial.best_of(rows)["id"] == "r1-a1"
    state = trial.plan({"deadline": time.time() + 60, "spec": {"budget": {"max_rounds": 3}}}, rows)
    assert state["trial"] == "r3-a1"


def test_vllm_live_identity_change_and_raw_output(tmp_path, setup, service, monkeypatch):
    setup["workload"].update(client="vllm", warmup=False)
    trial.save(tmp_path / "live.json", service)

    def client(command, folder, workload, deadline):
        assert command[command.index("--served-model-name") + 1] == service["model"]
        trial.save(
            folder / "benchmark.json", {"completed": 8, "num_prompts": 8, "p99_ttft_ms": 400, "request_throughput": 5}
        )
        trial.save(tmp_path / "live.json", {**service, "instance_id": "restarted"})

    monkeypatch.setattr(bench, "run_client", client)
    with pytest.raises(ValueError, match="instance changed"):
        bench.measure(setup, service["endpoint"], {"batch": 8192}, tmp_path, time.monotonic() + 10)
    assert (tmp_path / "pass-1/benchmark.json").is_file()
    assert trial.read(tmp_path / "before.json")["instance_id"] == "first"
    assert trial.read(tmp_path / "after.json")["instance_id"] == "restarted"


def test_endpoint_only_authenticated_baseline(tmp_path, setup, service, monkeypatch):
    setup.update(files=[], bindings={}, metrics={"engine": service["endpoint"] + "/metrics"})
    trial.save(tmp_path / "spec.json", setup)
    trial.save(tmp_path / "live.json", service)
    service["auth"] = "Bearer inference"
    monkeypatch.setenv("OPENAI_API_KEY", "inference")
    monkeypatch.setenv("OPTIX_METRICS_API_KEY", "monitoring")
    assert cli(tmp_path, "init", "--spec", tmp_path / "spec.json")["files"] == {}
    result = cli(tmp_path, "measure", "--trial", "r0-a1", "--endpoint", service["endpoint"])
    assert result["status"] == "measured"
    assert service["metrics_auth"] == "Bearer monitoring"
    assert cli(tmp_path, "status")["reason"] == "endpoint_only"
    assert cli(tmp_path, "export", "--out", tmp_path / "out")["confirmation"] == "baseline_only"
    for file in (tmp_path / "run").rglob("*"):
        if file.is_file():
            assert b"Bearer " not in file.read_bytes()


def test_empty_history_cli_error(tmp_path, setup):
    trial.save(tmp_path / "spec.json", setup)
    cli(tmp_path, "init", "--spec", tmp_path / "spec.json")
    (tmp_path / "run/trials/r0-a1").rename(tmp_path / "missing")
    error = cli(tmp_path, "status", code=2)
    assert "no trial records" in error and "Traceback" not in error


def test_all_failed_and_explicit_units(tmp_path):
    path = tmp_path / "run/performances/model/result.csv"
    path.parent.mkdir(parents=True)
    path.write_text("Performance Parameters,Stage,P99\nTTFT,total,400\n", encoding="utf-8")
    data = {
        "Total Requests": {"total": 8},
        "Success Requests": {"total": 8},
        "Request Throughput": {"total": "0 req/s"},
    }
    trial.save(path.with_suffix(".json"), data)
    with pytest.raises(ValueError, match="explicit"):
        parse_aisbench(tmp_path, 8)
    data["Success Requests"]["total"] = 0
    trial.save(path.with_suffix(".json"), data)
    raw = tmp_path / "benchmark.json"
    trial.save(raw, {"completed": 0, "failed": 8, "request_throughput": 0, "mean_ttft_ms": 0})
    goal = {**GOAL, "hard_constraints": [{"metric": "success_rate", "op": ">=", "value": 1}]}
    for metrics in (parse_vllm(raw, 8), parse_aisbench(tmp_path, 8)):
        assert metrics == {"success_rate": 0, "qps": 0}
        assert evaluate(metrics, goal)["max_violation"] == 1
        with pytest.raises(ValueError, match="ttft_p99"):
            evaluate(metrics, GOAL)


@pytest.mark.parametrize("exit_code", [0, 1])
def test_cleanup_after_wrapper_exits(tmp_path, exit_code):
    worker = tmp_path / "worker.py"
    worker.write_text(
        """import signal, socket, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    sock.listen()
    Path(sys.argv[1]).write_text(str(sock.getsockname()[1]))
    time.sleep(30)
""",
        encoding="utf-8",
    )
    wrapper = """import subprocess, sys, time
from pathlib import Path
subprocess.Popen([sys.executable, *sys.argv[1:3]])
while not Path(sys.argv[2]).exists():
    time.sleep(0.01)
sys.exit(int(sys.argv[3]))
"""
    port_file = tmp_path / "port"
    command = [sys.executable, "-c", wrapper, str(worker), str(port_file), str(exit_code)]
    if exit_code:
        with pytest.raises(RuntimeError, match="exited with code"):
            bench.run_client(command, tmp_path, {"num_requests": 8}, time.monotonic() + 15)
    else:
        bench.run_client(command, tmp_path, {"num_requests": 8}, time.monotonic() + 15)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", int(port_file.read_text())))


@pytest.mark.parametrize("status", ["failed", "invalid"])
def test_recheck_failure_is_recorded(tmp_path, setup, service, status):
    trial.save(tmp_path / "spec.json", setup)
    cli(tmp_path, "init", "--spec", tmp_path / "spec.json")
    endpoint = service["endpoint"]
    trial.save(tmp_path / "live.json", service)
    deployed(tmp_path, "measure", "--trial", "r0-a1", "--endpoint", endpoint)
    cli(tmp_path, "prepare", "--trial", "r1-a1", "--changes", tmp_path / "changes.json")
    service.update(instance_id="second", effective_params={"batch": 6144})
    trial.save(tmp_path / "live.json", service)
    candidate = deployed(tmp_path, "measure", "--trial", "r1-a1", "--endpoint", endpoint)
    service.update(instance_id="baseline-recheck", effective_params={"batch": 8192})
    trial.save(tmp_path / "live.json", service)
    deployed(tmp_path, "recheck", "--trial", "r0-a1", "--endpoint", endpoint)
    service.update(instance_id="candidate-recheck", effective_params={"batch": 6144})
    if status == "failed":
        (tmp_path / "client-fail").touch()
    else:
        service["effective_params"]["batch"] = 8192
    trial.save(tmp_path / "live.json", service)
    command = ("recheck", "--trial", "r1-a1", "--endpoint", endpoint)
    result = deployed(tmp_path, *command, code=3)
    assert result["status"] == status and result["error"]
    assert result["trial_sha256"] == candidate["trial_sha256"]
    assert trial.read(tmp_path / "run/rechecks/r1-a1/r1-a1/result.json") == result
    assert cli(tmp_path, *command, code=3) == result
    assert "Conflicting endpoint" in cli(tmp_path, *command[:-1], endpoint + "/other", code=2)
    assert trial.read(tmp_path / "run/trials/r1-a1/result.json") == candidate
    assert cli(tmp_path, "export", "--out", tmp_path / "out")["confirmation"] == "unverified"


def test_independent_rechecks(tmp_path, setup, service):
    trial.save(tmp_path / "spec.json", setup)
    cli(tmp_path, "init", "--spec", tmp_path / "spec.json")
    for action in ("measure", "recheck"):
        for index, batch in enumerate((8192, 6144)):
            name = f"r{index}-a1"
            if index and action == "measure":
                cli(tmp_path, "prepare", "--trial", name, "--changes", tmp_path / "changes.json")
            service.update(instance_id=name, effective_params={"batch": batch})
            trial.save(tmp_path / "live.json", service)
            command = (action, "--trial", name, "--endpoint", service["endpoint"])
            result = deployed(tmp_path, *command)
            if action == "recheck":
                assert len(result["samples"]) == 3
                assert cli(tmp_path, *command) == result
    out = tmp_path / "confirmed"
    assert cli(tmp_path, "export", "--out", out)["confirmation"] == "real_gain"
    assert len(trial.read(out / "history.json")) == 2
    assert trial.read(out / "best_result.json")["confirmation"]["gain"] == 1
    samples = tmp_path / "run/rechecks/r1-a1/r1-a1/result.json"
    stats = trial.read(samples)
    # Successful rechecks from older runs have no top-level status or endpoint.
    assert stats.pop("status") == "measured"
    assert stats.pop("endpoint") == service["endpoint"]
    trial.save(samples, stats)
    assert cli(tmp_path, "recheck", "--trial", "r1-a1", "--endpoint", service["endpoint"]) == stats
    stats["samples"][0]["qps"] = 6
    trial.save(samples, stats)
    assert cli(tmp_path, "export", "--out", tmp_path / "noise")["confirmation"] == "within_noise"


def test_deployment_identity_and_cleanup_gate(tmp_path, setup, service):
    trial.save(tmp_path / "spec.json", setup)
    trial.save(tmp_path / "live.json", service)
    trial.init(tmp_path / "run", tmp_path / "spec.json")
    folder = tmp_path / "run/trials/r0-a1"
    cmd = ("measure", "--trial", "r0-a1", "--endpoint", service["endpoint"])
    assert "Register" in cli(tmp_path, *cmd, code=2)
    receipt = register(tmp_path)
    assert receipt["trial_sha256"] == trial.digest(folder / "trial.json")
    assert cli(tmp_path, "status")["deployment"] == receipt
    assert "handle" in cli(tmp_path, *cmd, "--handle", "other", "--instance-id", "old", code=2)
    result = cli(tmp_path, *cmd, "--handle", receipt["handle"], "--instance-id", "new", code=3)
    assert result["status"] == "invalid" and "instance" in result["error"]
    assert not (folder / "probe.json").exists()
    assert trial.read(folder / "started.json")["deployment"]["instance_id"] == "new"
    assert cli(tmp_path, "status")["action"] == "release"
    assert "reconcile" in cli(tmp_path, "prepare", "--trial", "r0-a2", code=2)
    release = ("release", "--trial", "r0-a1", "--evidence", "job gone")
    assert "Confirm" in cli(tmp_path, *release, "--handle", receipt["handle"], code=2)
    assert "mismatch" in cli(tmp_path, *release, "--handle", "other", "--confirm-cleanup", code=2)
    assert cli(tmp_path, *release, "--handle", receipt["handle"], "--confirm-cleanup")["disposition"] == "stopped"
    cli(tmp_path, "prepare", "--trial", "r0-a2")


@pytest.mark.parametrize("ownership", ["borrowed", "reused"])
def test_fail_does_not_release_shared_service(tmp_path, setup, ownership):
    trial.save(tmp_path / "spec.json", setup)
    trial.init(tmp_path / "run", tmp_path / "spec.json")
    receipt = register(tmp_path, ownership=ownership)
    release = (
        "release",
        "--trial",
        "r0-a1",
        "--handle",
        receipt["handle"],
        "--confirm-cleanup",
        "--evidence",
        "returned",
    )
    assert "fail" in cli(tmp_path, *release, code=2)
    cli(tmp_path, "fail", "--trial", "r0-a1", "--reason", "unavailable", code=3)
    assert "reconcile" in cli(tmp_path, "prepare", "--trial", "r0-a2", code=2)
    assert cli(tmp_path, *release)["disposition"] == "returned"
    assert cli(tmp_path, "status")["trial"] == "r0-a2"


def test_interrupted_recheck_archives_before_retry(tmp_path, setup, service):
    trial.save(tmp_path / "spec.json", setup)
    trial.save(tmp_path / "live.json", service)
    run = tmp_path / "run"
    trial.init(run, tmp_path / "spec.json")
    target = ("--trial", "r0-a1", "--endpoint", service["endpoint"])
    deployed(tmp_path, "measure", *target)
    history = trial.history(run)
    folder = run / "rechecks/r0-a1/r0-a1"
    folder.mkdir(parents=True)
    abandon = ("abandon-recheck", "--trial", "r0-a1", "--evidence", "no job")
    assert cli(tmp_path, "status")["action"] == "inspect"
    assert "Confirm" in cli(tmp_path, *abandon, code=2)
    cli(tmp_path, *abandon, "--confirm-cleanup")
    receipt = register(tmp_path, "r0-a1", "--recheck")
    trial.save(folder / "started.json", {"deployment": receipt})
    assert "Incomplete" in cli(tmp_path, "recheck", *target, code=2)
    assert "abandon" in cli(
        tmp_path, "release", "--recheck", "--trial", "r0-a1", "--confirm-cleanup", "--evidence", "no job", code=2
    )
    archive = cli(tmp_path, *abandon, "--handle", receipt["handle"], "--confirm-cleanup")
    assert (run / archive["archive"] / "started.json").exists()
    assert not folder.exists()
    assert deployed(tmp_path, "recheck", *target)["status"] == "measured"
    assert (folder / "started.json").exists() and trial.history(run) == history
    assert "No matching" in cli(tmp_path, *abandon, "--confirm-cleanup", code=2)


@pytest.mark.parametrize("file", ["verify.py", "client.py", "ais.yaml"])
def test_changed_measurement_inputs(tmp_path, setup, service, file):
    for name in ("verify.py", "ais.yaml"):
        (tmp_path / name).touch()
    setup.update(verify=[sys.executable, str(tmp_path / "verify.py")], harness_files=[str(tmp_path / "ais.yaml")])
    trial.save(tmp_path / "spec.json", setup)
    trial.init(tmp_path / "run", tmp_path / "spec.json")
    register(tmp_path)
    (tmp_path / file).write_text("changed", encoding="utf-8")
    assert "inputs changed" in cli(
        tmp_path,
        "measure",
        "--trial",
        "r0-a1",
        "--endpoint",
        service["endpoint"],
        "--handle",
        "job-r0-a1",
        "--instance-id",
        "first",
        code=2,
    )
    assert not (tmp_path / "run/trials/r0-a1/started.json").exists()


def test_knowledge_and_limits(tmp_path, direct, service):
    direct["param_limits"] = {"batch": {"min": 6144, "max": 8192}, "cache": {"choices": [False]}}
    for bad in ({"batch": 5120}, {"batch": 9000}, {"cache": True}):
        with pytest.raises(ValueError, match="Outside approved"):
            trial.validate_params(direct, {**direct["baseline_params"], **bad})
    service["effective_params"] = direct["baseline_params"]
    trial.save(tmp_path / "spec.json", direct)
    trial.save(tmp_path / "live.json", service)
    run = tmp_path / "run"
    trial.init(run, tmp_path / "spec.json")
    deployed(tmp_path, "measure", "--trial", "r0-a1", "--endpoint", service["endpoint"])
    draft = tmp_path / "draft"
    cli(tmp_path, "draft", "--out", draft)
    (draft / "scripts/launch.sh").write_text("serve --batch 6144", encoding="utf-8")
    cmd = ("prepare", "--trial", "r1-a1", "--draft", draft, "--changes", tmp_path / "changes.json")
    card = tmp_path / "knowledge/card.md"
    card.unlink()
    cli(tmp_path, *cmd, code=2)
    assert not (run / "trials/r1-a1").exists()
    card.write_text("v1", encoding="utf-8")
    assert cli(tmp_path, *cmd)["knowledge_sha256"]["card.md"] == trial.digest(card)
    register(tmp_path, "r1-a1")
    card.write_text("v2", encoding="utf-8")
    assert "Knowledge reference changed" in cli(
        tmp_path, "measure", "--trial", "r1-a1", "--endpoint", service["endpoint"], code=2
    )


def test_recheck_revalidates_harness(tmp_path, setup, service):
    trial.save(tmp_path / "spec.json", setup)
    trial.save(tmp_path / "live.json", service)
    run = tmp_path / "run"
    trial.init(run, tmp_path / "spec.json")
    target = ("--trial", "r0-a1", "--endpoint", service["endpoint"])
    completed = deployed(tmp_path, "measure", *target)
    receipt = register(tmp_path, "r0-a1", "--recheck")
    (tmp_path / "client.py").write_text("changed", encoding="utf-8")
    assert "inputs changed" in cli(
        tmp_path, "recheck", *target, "--handle", receipt["handle"], "--instance-id", service["instance_id"], code=2
    )
    assert not (run / "rechecks/r0-a1/r0-a1/started.json").exists()
    assert cli(tmp_path, "measure", *target) == completed


def test_old_runs_require_a_new_baseline(tmp_path, setup):
    trial.save(tmp_path / "spec.json", setup)
    run = tmp_path / "run"
    trial.init(run, tmp_path / "spec.json")
    meta = trial.read(run / "run.json")
    meta.pop("harness")
    meta["version"] = 1
    assert trial.plan(meta, trial.history(run))["reason"] == "legacy_run"
    with pytest.raises(ValueError, match="Legacy run"):
        trial.check_harness(meta)


@pytest.mark.parametrize("ref", ["../outside.md", "knowledge/../outside.md", "knowledge/", "/tmp/card.md"])
def test_card_paths_stay_under_knowledge_root(tmp_path, setup, ref):
    (tmp_path / "outside.md").touch()
    with pytest.raises(ValueError, match="relative knowledge card"):
        trial.knowledge_hashes(setup, [ref])
