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
"""ASGI instrumentation tests; do not require real P/D services or an NPU."""

import asyncio
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def metrics_module(monkeypatch):
    scripts = Path(__file__).resolve().parents[4] / "contrib/optix/vllm_pd_simulator/vllm_pd_simulator/scripts/pd"
    monkeypatch.syspath_prepend(str(scripts))
    return importlib.import_module("optix_proxy_metrics")


def test_fragmented_sse_exact_usage_not_chunks(metrics_module):
    state = metrics_module.RequestMetrics(clock=iter([0, 1, 3]).__next__)
    payload = (
        b'data: {"choices":[{"delta":{"content":"one"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"two"}}]}\n\n'
        b'data: {"choices":[],"usage":{"completion_tokens":17}}\n\n'
        b'data: [DONE]\n\n'
    )
    for byte in payload:
        state.feed(bytes([byte]), True)
    assert state.tokens == 17 and state.done and not state.invalid
    assert state.first == 1 and state.last == 3


@pytest.mark.parametrize(
    "event",
    [
        b'{"usage":{"completion_tokens":-1}}',
        b'{"usage":{"completion_tokens":true}}',
        b'{"choices":[{"stop_reason":"recomputed"}]}',
        b'not json',
    ],
)
def test_invalid_usage_or_recompute_is_not_a_reference(metrics_module, event):
    state = metrics_module.RequestMetrics()
    state.event(event)
    assert state.invalid


def test_wrapper_injects_usage_and_preserves_wire_bytes(metrics_module):
    wire = (
        b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
        b'data: {"usage":{"completion_tokens":8},"choices":[]}\n\n'
        b'data: [DONE]\n\n'
    )
    received = []
    sent = []

    async def upstream(scope, receive, send):
        received.append(json.loads((await receive())["body"]))
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": wire})

    async def receive():
        return {"type": "http.request", "body": b'{"stream":true}', "more_body": False}

    async def send(message):
        sent.append(message)

    app = metrics_module.ProxyMetricsApp(upstream)
    asyncio.run(app({"type": "http", "method": "POST", "path": "/v1/chat/completions"}, receive, send))
    assert received[0]["stream_options"]["include_usage"] is True
    assert sent[1]["body"] == wire
    assert app.counters["output_tokens_total"] == 8
    assert app.counters["completed_requests_total"] == 1
    assert not app.active


@pytest.mark.parametrize("reasoning_field", ["reasoning_content", "reasoning"])
def test_reasoning_only_stream_records_latency_and_exact_usage(metrics_module, reasoning_field):
    wire = (
        b"".join(
            b"data: " + json.dumps(event).encode() + b"\n\n"
            for event in [
                {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
                {"choices": [{"delta": {reasoning_field: "thinking"}}]},
                {"choices": [{"delta": {reasoning_field: "more"}}]},
                {"choices": [], "usage": {"completion_tokens": 32}},
            ]
        )
        + b"data: [DONE]\n\n"
    )

    async def upstream(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": wire})

    async def receive():
        return {"type": "http.request", "body": b'{"stream":true}'}

    async def send(message):
        pass

    app = metrics_module.ProxyMetricsApp(upstream, clock=iter([0, 0.5, 1.5]).__next__)
    asyncio.run(app({"type": "http", "method": "POST", "path": "/v1/chat/completions"}, receive, send))
    assert app.counters["completed_requests_total"] == 1
    assert app.counters["output_tokens_total"] == 32
    assert app.counters["metrics_incomplete_requests_total"] == 0
    assert app.counters["fine_grained_ttft_seconds_count"] == 1
    assert app.counters["fine_grained_ttft_seconds_sum"] == 0.5
    assert app.counters["fine_grained_tpot_seconds_count"] == 1
    assert app.counters["fine_grained_tpot_seconds_sum"] == pytest.approx(1 / 31)


@pytest.mark.parametrize("usage", [None, {"completion_tokens": 3}])
def test_missing_usage_and_duplicate_usage_fail_open(metrics_module, usage):
    state = metrics_module.RequestMetrics()
    state.event(b'{"choices":[{"delta":{"content":"x"}}]}')
    if usage:
        payload = json.dumps({"usage": usage}).encode()
        state.event(payload)
        state.event(payload)
        assert state.invalid
    else:
        assert state.tokens is None


def test_cancel_marker_requires_auth_and_only_marks_current_requests(metrics_module):
    async def upstream(*_):
        pass

    async def receive():
        return {"type": "http.request", "body": b""}

    messages = []

    async def send(message):
        messages.append(message)

    app = metrics_module.ProxyMetricsApp(upstream, token="test-control-token")
    app.active[1] = object()
    scope = {"type": "http", "method": "POST", "path": "/_optix/early-exit", "headers": []}
    asyncio.run(app(scope, receive, send))
    assert messages[0]["status"] == 403
    assert not app.cancelled_by_early_exit
    scope["headers"] = [(b"authorization", b"Bearer test-control-token")]
    asyncio.run(app(scope, receive, send))
    assert app.cancelled_by_early_exit == {1}


@pytest.mark.parametrize("marked", [True, False])
def test_cancelled_request_releases_gauge_and_classifies_reason(metrics_module, marked):
    app = None

    async def upstream(*_):
        if marked:
            app.cancelled_by_early_exit.update(app.active)
        raise asyncio.CancelledError()

    async def receive():
        return {"type": "http.request", "body": b'{"stream":true}'}

    async def send(_):
        pass

    app = metrics_module.ProxyMetricsApp(upstream)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(app({"type": "http", "method": "POST", "path": "/v1/completions"}, receive, send))
    assert not app.active and not app.cancelled_by_early_exit
    assert app.counters["cancelled_requests_total"] == 1
    assert app.counters["failed_requests_total"] == (0 if marked else 1)


@pytest.mark.parametrize("ordinary", [False, True])
def test_runner_retains_original_app_and_initialization(metrics_module, monkeypatch, tmp_path, ordinary):
    runner = importlib.import_module("optix_proxy_runner")
    source = (
        "from types import SimpleNamespace\n"
        "app = object()\n"
        "calls = []\n"
        "def parse_args(): return SimpleNamespace(host='localhost', port=8000, workers=1, log_level='info')\n"
    )
    if ordinary:
        source += (
            "def setup_logging(level): calls.append('logging')\n"
            "def bootstrap_parent_process(args): calls.append('bootstrap')\n"
            "def cleanup_manager_config(port): calls.append('cleanup')\n"
        )
    upstream = tmp_path / ("ordinary_example.py" if ordinary else "layerwise_example.py")
    upstream.write_text(source, encoding="utf-8")
    run = MagicMock()
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=run))
    monkeypatch.setattr(sys, "argv", ["runner", str(upstream)])
    runner.main()
    loaded = sys.modules[upstream.stem]
    assert run.call_args.args[0].app is loaded.app
    assert loaded.calls == (["logging", "bootstrap", "cleanup"] if ordinary else [])


@pytest.mark.parametrize("tail", [b"data: [DONE]", b'data: {"usage":{"completion_tokens":8}}'])
def test_complete_stream_flushes_unterminated_tail(metrics_module, tail):
    async def upstream(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200})
        prefix = b'data: {"choices":[{"delta":{"content":"x"}}]}\n'
        if tail == b"data: [DONE]":
            prefix += b'data: {"usage":{"completion_tokens":8}}\n'
        else:
            prefix += b'data: [DONE]\n'
        await send({"type": "http.response.body", "body": prefix + tail})

    async def receive():
        return {"type": "http.request", "body": b'{"stream":true}'}

    async def send(message):
        pass

    app = metrics_module.ProxyMetricsApp(upstream)
    asyncio.run(app({"type": "http", "method": "POST", "path": "/v1/completions"}, receive, send))
    assert app.counters["completed_requests_total"] == 1
    assert app.counters["failed_requests_total"] == 0
    assert app.counters["output_tokens_total"] == 8


@pytest.mark.parametrize(
    "token,auth,status",
    [(None, b"Bearer test", 403), ("test", b"", 403), ("test", b"Bearer wrong", 403), ("test", b"Bearer test", 200)],
)
def test_metrics_requires_auth(metrics_module, token, auth, status):
    messages = []

    async def unused(*args):
        raise AssertionError("Metrics must not reach upstream")

    async def send(message):
        messages.append(message)

    app = metrics_module.ProxyMetricsApp(unused, token=token)
    asyncio.run(
        app({"type": "http", "method": "GET", "path": "/metrics", "headers": [(b"authorization", auth)]}, unused, send)
    )
    assert messages[0]["status"] == status


def test_flush_does_not_parse_partial_chunks(metrics_module):
    state = metrics_module.RequestMetrics()
    state.feed(b'data: {"usage":', True)
    assert not state.invalid
    state.feed(b'{"completion_tokens":8}}', True)
    assert state.tokens is None
    state.flush(True)
    assert state.tokens == 8


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE"])
def test_non_get_metrics_delegates_to_upstream(metrics_module, method):
    calls, sent = [], []

    async def upstream(scope, receive, send):
        calls.append(scope["method"])
        await send({"type": "http.response.start", "status": 405})

    async def receive():
        return {"type": "http.request"}

    async def send(message):
        sent.append(message)

    app = metrics_module.ProxyMetricsApp(upstream, token="secret")
    asyncio.run(app({"type": "http", "method": method, "path": "/metrics"}, receive, send))
    assert calls == [method]
    assert sent[0]["status"] == 405


@pytest.mark.parametrize(
    "choice",
    [
        {"delta": {"content": "hello"}},
        {"delta": {"reasoning": "thinking"}},
        {"delta": {"reasoning_content": "thinking"}},
        {"text": "hello"},
    ],
)
def test_finish_frame_does_not_extend_token_latency(metrics_module, choice):
    state = metrics_module.RequestMetrics(clock=iter([0, 0.5, 2]).__next__)
    state.event(json.dumps({"choices": [choice]}).encode())
    state.event(json.dumps({"choices": [choice]}).encode())
    state.event(b'{"choices":[{"delta":{},"finish_reason":"stop"}]}')
    state.event(b'{"usage":{"completion_tokens":4},"choices":[]}')
    assert state.first == 0.5
    assert state.last == 2
    assert (state.last - state.first) / (state.tokens - 1) == 0.5


def test_finish_only_stream_has_no_observed_token_latency(metrics_module):
    state = metrics_module.RequestMetrics(clock=lambda: 0)
    state.event(b'{"choices":[{"delta":{},"finish_reason":"stop"}]}')
    state.event(b'{"usage":{"completion_tokens":4},"choices":[]}')
    assert state.tokens == 4
    assert state.first is None and state.last is None
