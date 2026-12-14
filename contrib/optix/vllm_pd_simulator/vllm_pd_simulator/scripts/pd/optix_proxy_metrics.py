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
"""Single-process ASGI instrumentation around the downloaded PD Proxy app.

No network forwarding hop and no edits to upstream files. Only exact final
usage contributes tokens. Invalid, recomputed or incomplete streams invalidate
the early-exit observation instead of estimating tokens from chunks.
"""

import asyncio
import json
import secrets
import time
from collections import defaultdict


class RequestMetrics:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.started = clock()
        self.first = self.last = None
        self.tokens = None
        self.done = False
        self.invalid = False
        self.buffer = b""

    def event(self, payload):
        if payload == b"[DONE]":
            self.done = True
            return
        try:
            value = json.loads(payload)
            if not isinstance(value, dict):
                raise ValueError("Expected object")
            if value.get("error"):
                self.invalid = True
            usage = value.get("usage")
            if usage is not None:
                count = usage.get("completion_tokens") if isinstance(usage, dict) else None
                if type(count) is not int or count < 0 or self.tokens is not None:
                    self.invalid = True
                else:
                    self.tokens = count
            for choice in value.get("choices", []):
                if choice.get("stop_reason") == "recomputed":
                    self.invalid = True
                delta = choice.get("delta") or {}
                content = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                    or choice.get("text")
                )
                if content:
                    now = self.clock()
                    self.first = now if self.first is None else self.first
                    self.last = now
        except (ValueError, TypeError, AttributeError):
            self.invalid = True

    def feed(self, chunk, streaming):
        self.buffer += chunk
        if len(self.buffer) > 1024 * 1024:
            self.buffer = b""
            self.invalid = True
            return
        if streaming:
            while b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                line = line.strip()
                if line.startswith(b"data:"):
                    self.event(line[5:].strip())

    def flush(self, streaming):
        """Consume a final unterminated line only after a complete response."""
        remaining, self.buffer = self.buffer, b""
        if streaming:
            line = remaining.strip()
            if line.startswith(b"data:"):
                self.event(line[5:].strip())
        else:
            self.event(remaining)


class ProxyMetricsApp:
    def __init__(self, app, token=None, clock=time.monotonic):
        self.app, self.token, self.clock = app, token, clock
        self.counters = defaultdict(float)
        self.active = {}
        self.cancelled_by_early_exit = set()

    def metrics(self):
        values = {
            "output_tokens_total": 0,
            "completed_requests_total": 0,
            "failed_requests_total": 0,
            "cancelled_requests_total": 0,
            "cancelled_by_early_exit_total": 0,
            "metrics_incomplete_requests_total": 0,
            "fine_grained_ttft_seconds_sum": 0,
            "fine_grained_ttft_seconds_count": 0,
            "fine_grained_tpot_seconds_sum": 0,
            "fine_grained_tpot_seconds_count": 0,
            **self.counters,
            "num_requests_running": len(self.active),
            # All accepted requests are immediately delegated to the upstream app.
            # This is not a claim about P/D engine queues.
            "num_requests_waiting": 0,
        }
        return "".join(f"{key} {value}\n" for key, value in values.items()).encode()

    @staticmethod
    async def reply(send, status, body, content_type=b"text/plain; charset=utf-8"):
        await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", content_type)]})
        await send({"type": "http.response.body", "body": body})

    def _authorized(self, scope):
        auth = dict(scope.get("headers", [])).get(b"authorization", b"")
        expected = ("Bearer " + self.token).encode() if self.token else b""
        return bool(expected) and secrets.compare_digest(auth, expected)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]
        if path == "/metrics" and scope["method"] == "GET":
            if not self._authorized(scope):
                return await self.reply(send, 403, b"Forbidden")
            return await self.reply(send, 200, self.metrics())
        if path == "/_optix/early-exit" and scope["method"] == "POST":
            if not self._authorized(scope):
                return await self.reply(send, 403, b"Forbidden")
            # Mark only currently active requests on this dedicated benchmark Proxy.
            self.cancelled_by_early_exit.update(self.active)
            return await self.reply(send, 200, b"ok")
        if scope["method"] != "POST" or path not in {"/v1/completions", "/v1/chat/completions"}:
            return await self.app(scope, receive, send)
        body = b""
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body += message.get("body", b"")
            if not message.get("more_body", False):
                break
        try:
            request = json.loads(body)
            streaming = request.get("stream") is True
            if streaming:
                request["stream_options"] = {**(request.get("stream_options") or {}), "include_usage": True}
                body = json.dumps(request, ensure_ascii=False).encode()
        except (ValueError, TypeError, AttributeError):
            return await self.reply(send, 400, b"Invalid JSON request")
        scope = dict(scope)
        scope["headers"] = [(k, v) for k, v in scope.get("headers", []) if k.lower() != b"content-length"]
        scope["headers"].append((b"content-length", str(len(body)).encode()))
        consumed = False
        disconnected = False
        state = RequestMetrics(self.clock)
        key = id(state)
        self.active[key] = state
        status = 500
        response_complete = False

        async def receive_request():
            nonlocal consumed, disconnected
            if not consumed:
                consumed = True
                return {"type": "http.request", "body": body, "more_body": False}
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected = True
            return message

        async def observe_send(message):
            nonlocal status, response_complete
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message["type"] == "http.response.body":
                state.feed(message.get("body", b""), streaming)
                if not message.get("more_body", False):
                    response_complete = True
            await send(message)

        cancelled = False
        failed = False
        try:
            await self.app(scope, receive_request, observe_send)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception:
            failed = True
            raise
        finally:
            if response_complete:
                state.flush(streaming)
            if cancelled or (disconnected and not response_complete):
                self.counters["cancelled_requests_total"] += 1
                if key in self.cancelled_by_early_exit:
                    self.counters["cancelled_by_early_exit_total"] += 1
                else:
                    self.counters["failed_requests_total"] += 1
            elif failed or status >= 400 or not response_complete or (streaming and not state.done):
                self.counters["failed_requests_total"] += 1
            else:
                self.counters["completed_requests_total"] += 1
                if state.invalid or state.tokens is None:
                    self.counters["metrics_incomplete_requests_total"] += 1
                else:
                    self.counters["output_tokens_total"] += state.tokens
                    if not streaming or state.first is None or (state.tokens > 1 and state.last <= state.first):
                        self.counters["metrics_incomplete_requests_total"] += 1
                    else:
                        self.counters["fine_grained_ttft_seconds_sum"] += state.first - state.started
                        self.counters["fine_grained_ttft_seconds_count"] += 1
                        if state.tokens > 1 and state.last > state.first:
                            self.counters["fine_grained_tpot_seconds_sum"] += (state.last - state.first) / (
                                state.tokens - 1
                            )
                            self.counters["fine_grained_tpot_seconds_count"] += 1
            self.active.pop(key, None)
            self.cancelled_by_early_exit.discard(key)
