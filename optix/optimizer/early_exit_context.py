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
"""vLLM-family endpoint discovery and run-local reference signatures."""

import hashlib
import json
from urllib.parse import urlsplit, urlunsplit


SUPPORTED_ENGINES = frozenset({"vllm", "multihost_infer", "vllm_pd"})


def metrics_endpoint(engine, configured_url, simulator, benchmark):
    """Resolve only known service endpoints; never scan hosts or guess a worker."""
    if engine not in SUPPORTED_ENGINES:
        return None, None
    if configured_url:
        parsed = urlsplit(configured_url)
        _ = parsed.port
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("metrics_url must be a valid HTTP or HTTPS URL")
        return configured_url, "explicit_config"
    endpoint = getattr(benchmark, "_service_endpoint", None)
    if not isinstance(endpoint, dict) and engine == "vllm_pd":
        command = getattr(getattr(benchmark, "config", None), "command", None)
        host, port = getattr(command, "host", None), getattr(command, "port", None)
        if isinstance(host, str) and host and isinstance(port, (str, int)) and str(port):
            endpoint = {"host": host, "port": port}
    if isinstance(endpoint, dict) and endpoint.get("host"):
        host = str(endpoint["host"])
        host = f"[{host}]" if ":" in host and not host.startswith("[") else host
        base = f"http://{host}:{endpoint['port']}"
    else:
        base = getattr(simulator, "base_url", None)
    if not isinstance(base, str):
        return None, None
    parsed = urlsplit(base)
    _ = parsed.port
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None, None
    source = {
        "vllm": "derived_single_vllm",
        "multihost_infer": "derived_multihost_master",
        "vllm_pd": "derived_pd_proxy",
    }
    return urlunsplit((parsed.scheme, parsed.netloc, "/metrics", "", "")), source[engine]


def safe_metrics_url(url):
    """Do not persist URL credentials, query secrets or fragments in logs/CSV."""
    if not url:
        return None
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    port = f":{parsed.port}" if parsed.port else ""
    return urlunsplit((parsed.scheme, host + port, parsed.path, "", ""))


def reference_scope(engine, simulator, benchmark, fields, evaluator, schema):
    """Include fixed workload/resources/SLOs, but omit searched values and load knobs."""
    excluded = {"concurrency", "maxconcurrency", "max_concurrency", "request_rate", "requestrate", "target_field"}
    for item in fields or ():
        excluded.add(item.name.lower().replace("-", "_"))
        target = getattr(item, "config_position", None)
        if isinstance(target, str):
            excluded.add(target.split(".")[-1].lower().replace("-", "_"))

    def normalize(value):
        if hasattr(value, "model_dump"):
            value = value.model_dump(mode="json")
        if isinstance(value, dict):
            return {str(k): normalize(v) for k, v in value.items() if str(k).lower().replace("-", "_") not in excluded}
        if isinstance(value, (list, tuple)):
            return [normalize(v) for v in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return type(value).__qualname__

    payload = {
        "engine": engine,
        "schema": schema,
        "simulator": normalize(getattr(simulator, "config", None)),
        "benchmark": normalize(getattr(benchmark, "config", None)),
        "benchmark_type": f"{type(benchmark).__module__}.{type(benchmark).__qualname__}",
        "fitness": normalize(
            {
                k: v
                for k, v in vars(evaluator).items()
                if k
                in {
                    "ttft_penalty",
                    "tpot_penalty",
                    "success_rate_penalty",
                    "ttft_slo",
                    "tpot_slo",
                    "success_rate_slo",
                    "w_ttft",
                    "w_tpot",
                    "w_succ",
                    "generate_speed_target",
                }
            }
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
