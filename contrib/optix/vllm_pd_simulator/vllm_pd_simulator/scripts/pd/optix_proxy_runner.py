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
"""Run the current downloaded Proxy with in-process metrics, preserving its lifespan."""

import hashlib
import importlib.util
import logging
import os
import sys
from pathlib import Path

from optix_proxy_metrics import ProxyMetricsApp


def main():
    path = Path(sys.argv[1]).resolve()
    name = path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.argv = [str(path), *sys.argv[2:]]
    spec.loader.exec_module(module)
    for required in ("parse_args", "app"):
        if not hasattr(module, required):
            raise RuntimeError(f"Downloaded Proxy lacks required interface: {required}")
    args = module.parse_args()
    if getattr(args, "workers", 1) != 1:
        raise ValueError("OptiX Proxy metrics require one API worker; multiple P/D backends are supported")
    module.global_args = args
    logging.getLogger(__name__).warning(
        "OptiX Proxy source=%s sha256=%s", path.name, hashlib.sha256(path.read_bytes()).hexdigest()
    )
    # Current ordinary Proxy initializes scheduler state in the parent; layerwise
    # initializes ProxyState in the original FastAPI lifespan.
    bootstrap = getattr(module, "bootstrap_parent_process", None)
    if callable(bootstrap):
        module.setup_logging(args.log_level)
        bootstrap(args)
    import uvicorn

    try:
        uvicorn.run(
            ProxyMetricsApp(module.app, token=os.environ.get("OPTIX_PROXY_CONTROL_TOKEN", "")),
            host=args.host,
            port=args.port,
        )
    finally:
        cleanup = getattr(module, "cleanup_manager_config", None)
        if callable(cleanup):
            cleanup(args.port)


if __name__ == "__main__":
    main()
