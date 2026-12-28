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

"""Smoke guard for ModelRunner compile + inference nightly regressions.

Uses local tiny model configs so PR CI stays fast. Nightly tests add full
model IDs, specific table-result op assertions, and multi-shape sweeps.

Nightly coverage mapping
------------------------
test_model_runner_compile_deepseek       -> TestTextGenerateNightly (test_with_compilation,
                                            test_with_compilation_and_graph_break)
                                            PerfAnalysisNightlyTestCase (test_model / test_deepseek)
test_model_runner_compile_quant_deepseek -> TestTextGenerateNightly (test_qwen2_5_with_compile)
                                            MatmulAllReducePassTestCase (proxy)
                                            TestDeepseekV32ModelNightly (proxy)
                                            TestQuantLinearNightly (proxy)
"""

import json

import pytest

from cli.main import main
from tensor_cast.compilation.passes.shared_expert_lane_pass import SharedExpertLanePass
from tensor_cast.core.compilation_config import apply_compilation_config
from tensor_cast.core.input_generator import generate_inputs
from tensor_cast.core.model_runner import ModelRunner, ModelRunnerMetrics
from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
from tensor_cast.core.user_config import UserInputConfig
from tests.helpers.cli_runner import run_cli_main

_DATA_DIR = "tests/assets/model_config"


def test_model_runner_compile_deepseek():
    """ModelRunner compile + inference round-trip; guards text-generate / perf-analysis nightly."""
    user_config = UserInputConfig(
        model_id=f"{_DATA_DIR}/deepseek_new",
        num_queries=1,
        query_len=32,
        context_length=0,
        do_compile=True,
        num_hidden_layers_override=1,
        quantize_linear_action=QuantizeLinearAction.DISABLED,
    )
    runner = ModelRunner(user_config)
    result = runner.run_inference(generate_inputs_func=generate_inputs)
    assert result is not None
    if isinstance(result, ModelRunnerMetrics):
        assert result.table_result is not None


def test_model_runner_compile_quant_deepseek():
    """ModelRunner W8A8-dynamic compile + inference; guards compile+quant nightly regressions."""
    user_config = UserInputConfig(
        model_id=f"{_DATA_DIR}/deepseek_new",
        num_queries=1,
        query_len=32,
        context_length=0,
        do_compile=True,
        num_hidden_layers_override=1,
        quantize_linear_action=QuantizeLinearAction.W8A8_DYNAMIC,
    )
    runner = ModelRunner(user_config)
    result = runner.run_inference(generate_inputs_func=generate_inputs)
    assert result is not None
    if isinstance(result, ModelRunnerMetrics):
        assert result.table_result is not None


@pytest.mark.parametrize(
    ("local_tp", "workload", "linear", "owner_tokens", "fallback"),
    [
        pytest.param(
            2, ["--decode", "--query-length=1", "--context-length=1024"], "W8A8_DYNAMIC", 4, False, id="local-tp-decode"
        ),
        pytest.param(
            2, ["--decode", "--query-length=1", "--context-length=1024"], "W8A8_DYNAMIC", 4, True, id="whole-fallback"
        ),
        pytest.param(2, ["--prefill", "--query-length=16"], "DISABLED", 64, False, id="local-tp-prefill"),
        pytest.param(
            1, ["--decode", "--query-length=1", "--context-length=1024"], "W8A8_DYNAMIC", 4, False, id="tp1-decode"
        ),
    ],
)
def test_text_generate_shared_expert_shapes_and_trace(
    tmp_path, monkeypatch, local_tp, workload, linear, owner_tokens, fallback
):
    if fallback:
        # Simulate a new MLP layout that the staged planner cannot classify.
        monkeypatch.setattr(SharedExpertLanePass, "_split_stages", lambda self, region: ())
    trace_file = tmp_path / "shared-expert.json"
    try:
        result = run_cli_main(
            main,
            [
                "inference",
                "text-generate",
                f"{_DATA_DIR}/deepseek_v31",
                "--device=ATLAS_800_A3_560T_128G_DIE",
                "--num-devices=16",
                "--num-queries=64",
                "--tp-size=1",
                "--dp-size=16",
                "--moe-tp-size=4",
                "--moe-dp-size=1",
                "--ep-size=4",
                f"--shared-expert-tp-size={local_tp}",
                "--num-hidden-layers-override=4",
                f"--quantize-linear-action={linear}",
                f"--quantize-attention-action={'INT8' if linear == 'W8A8_DYNAMIC' else 'DISABLED'}",
                "--compile",
                "--compile-allow-graph-break",
                "--compilation-config=multistream_overlap_shared_expert",
                "--no-repetition",
                "--dump-input-shapes",
                f"--chrome-trace-file={trace_file}",
                "--log-level=info",
                *workload,
            ],
        )
    finally:
        apply_compilation_config(None)

    assert result.returncode == 0, result.stderr
    assert "Input Shapes" in result.stdout
    events = json.loads(trace_file.read_text(encoding="utf-8"))["traceEvents"]
    lane = next(e for e in events if e["name"] == "thread_name" and e["args"]["name"] == "Stream 2 (shared_expert)")
    ops = [e for e in events if e["ph"] == "X" and e["pid"] == lane["pid"]]
    lane_ops = [e for e in ops if e["tid"] == lane["tid"]]
    if fallback:
        assert not any(e["name"].startswith("shared_expert.spill") for e in ops)
    gemm = "tensor_cast.static_quant_linear.default" if linear == "W8A8_DYNAMIC" else "aten.mm.default"
    gate_up, down = [e for e in lane_ops if e["name"] == gemm]
    assert json.loads(gate_up["args"]["simulation_shapes"])[0] == [owner_tokens * local_tp, 7168]

    gathers = [e for e in lane_ops if e["name"] == "tensor_cast.all_gather.default"]
    scatters = [e for e in lane_ops if e["name"] == "tensor_cast.reduce_scatter.default"]
    if local_tp == 1:
        assert not (gathers or scatters)
        return

    (gather,) = gathers
    (scatter,) = scatters
    assert json.loads(gather["args"]["simulation_shapes"]) == [[owner_tokens, 7168]]
    assert json.loads(scatter["args"]["simulation_shapes"]) == [[owner_tokens * local_tp, 7168]]

    routed_comms = [e for e in ops if e["tid"] == 0 and e["name"] == "tensor_cast.all_to_all.default"]
    assert gather["ts"] < routed_comms[-1]["ts"]
    join = next(e for e in ops[ops.index(scatter) + 1 :] if e["tid"] == 0 and e["name"] == "aten.add.Tensor")
    for producer, consumer in ((gather, gate_up), (down, scatter), (scatter, join)):
        assert consumer["ts"] + 1e-8 >= producer["ts"] + producer["dur"]
