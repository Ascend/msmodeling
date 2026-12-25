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

import operator
import unittest

import pytest
import torch
import torch.fx as fx
from parameterized import parameterized
import tensor_cast.config as tc_config
from tensor_cast.compilation import get_backend
from tensor_cast.compilation.freezing_passes.grouped_matmul_swiglu_pass import (
    GroupedMatmulSwigluPass,
)
from tensor_cast.compilation.freezing_passes.sink_split_pass import SinkSplitPass
from tensor_cast.core.config_resolver import ConfigResolver
from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.device import TEST_DEVICE
from tensor_cast.layers.attention import AttentionTensorCast
from tensor_cast.layers.sampler import SamplingMetadata
from tensor_cast.model_config import ModelConfig
from tensor_cast.patch_torch import patch_torch
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.memory_tracker import MemoryTracker
from tensor_cast.runtime import Runtime
from tensor_cast.transformers.model import TransformerModel
from tests.helpers.model_cache import user_config_build_cache_key

from .test_common import (
    count_events,
    create_mla_metadata_and_kv_cache,
    get_cached_build_model,
)

# Core SwiGLU fusion-entry assertions were moved to the unified entry in test_ops.py.


def _build_grouped_matmul_swiglu_graph(split_target, split_args):
    graph = fx.Graph()
    x = graph.placeholder("x")
    w = graph.placeholder("w")
    bias = graph.placeholder("bias")
    gmm = graph.call_function(torch.ops.tensor_cast.grouped_matmul.default, args=([x], [w], [bias]))
    split = graph.call_function(split_target, args=(gmm, *split_args))
    gate = graph.call_function(operator.getitem, args=(split, 0))
    up = graph.call_function(operator.getitem, args=(split, 1))
    swiglu = graph.call_function(torch.ops.tensor_cast.swiglu.default, args=(gate, up))
    graph.output(swiglu)
    return fx.GraphModule({}, graph)


def test_grouped_matmul_swiglu_pass_fuses_valid_graphs():
    graph_module = _build_grouped_matmul_swiglu_graph(torch.ops.aten.split.Tensor, (2, -1))

    result = GroupedMatmulSwigluPass()(graph_module)

    targets = [node.target for node in result.graph.nodes if node.op == "call_function"]
    assert torch.ops.tensor_cast.grouped_matmul_swiglu.default in targets
    assert torch.ops.tensor_cast.swiglu.default not in targets


def test_grouped_matmul_swiglu_pass_rejects_unsafe_shapes_and_users():
    pass_ = GroupedMatmulSwigluPass()
    invalid = _build_grouped_matmul_swiglu_graph(torch.ops.aten.split.Tensor, (2, 0))
    assert pass_(invalid) is invalid
    assert any(node.target == torch.ops.tensor_cast.swiglu.default for node in invalid.graph.nodes)

    split_sizes = _build_grouped_matmul_swiglu_graph(torch.ops.aten.split_with_sizes.default, ([2, 2], -1))
    assert pass_(split_sizes) is split_sizes
    assert not any(node.target == torch.ops.tensor_cast.swiglu.default for node in split_sizes.graph.nodes)


def test_grouped_matmul_clamped_swiglu_keeps_gate_up_order():
    """Clamped SwiGLU with swapped gate/up operands must not be folded.

    Scenario: grouped_matmul feeds a clamped_swiglu built from split(..., (2, -1))
    whose gate/up operands are intentionally reversed. That order does not
    match the fused kernel contract, so the pass must leave clamped_swiglu in
    the graph instead of emitting grouped_matmul_swiglu.
    """
    gm = _build_grouped_matmul_swiglu_graph(torch.ops.aten.split.Tensor, (2, -1))
    activation = next(node for node in gm.graph.nodes if node.target == torch.ops.tensor_cast.swiglu.default)
    gate, up = activation.args
    activation.target = torch.ops.tensor_cast.clamped_swiglu.default
    activation.args = (up, gate, 7.0)
    GroupedMatmulSwigluPass()(gm)
    assert any(node.target == torch.ops.tensor_cast.clamped_swiglu.default for node in gm.graph.nodes)
    assert not any(node.target == torch.ops.tensor_cast.grouped_matmul_swiglu.default for node in gm.graph.nodes)


@pytest.mark.parametrize("quant_format", ["mxfp4", "mxfp8", "w4a8_mxfp"])
@pytest.mark.parametrize("matching_format", [True, False])
def test_grouped_mx_swiglu_pass_fuses_matching_post_activation_quantization(quant_format, matching_format):
    if matching_format:
        # W4A8_MXFP activations are MXFP8, so its matching post quant is mxfp8.
        post_format = "mxfp8" if quant_format == "w4a8_mxfp" else quant_format
    else:
        post_format = "mxfp4" if quant_format != "mxfp4" else "mxfp8"
    grouped_op = getattr(torch.ops.tensor_cast, f"grouped_matmul_{quant_format}").default
    quant_op = getattr(torch.ops.tensor_cast, f"dynamic_quantize_{post_format}").default
    fused_op = getattr(torch.ops.tensor_cast, f"grouped_matmul_{quant_format}_swiglu_quant").default
    graph = fx.Graph()
    x = graph.placeholder("x")
    w = graph.placeholder("w")
    w_scale = graph.placeholder("w_scale")
    x_scale = graph.placeholder("x_scale")
    bias = graph.placeholder("bias")
    gmm = graph.call_function(
        grouped_op,
        args=([x], [w], [w_scale], [x_scale], [bias], torch.bfloat16),
    )
    gmm.meta["val"] = torch.empty((3, 68), dtype=torch.bfloat16, device="meta")
    split = graph.call_function(torch.ops.aten.split.Tensor, args=(gmm, 34, -1))
    gate = graph.call_function(operator.getitem, args=(split, 0))
    up = graph.call_function(operator.getitem, args=(split, 1))
    swiglu = graph.call_function(torch.ops.tensor_cast.swiglu.default, args=(gate, up))
    quant = graph.call_function(
        quant_op,
        args=(swiglu,),
        kwargs={"group_size": 32},
    )
    payload = graph.call_function(operator.getitem, args=(quant, 0))
    scale = graph.call_function(operator.getitem, args=(quant, 1))
    graph.output((payload, scale))
    graph_module = fx.GraphModule({}, graph)

    result = GroupedMatmulSwigluPass()(graph_module)

    targets = [node.target for node in result.graph.nodes if node.op == "call_function"]
    assert (fused_op in targets) is matching_format
    assert (quant_op not in targets) is matching_format
    if quant_format == "mxfp8" and matching_format:
        activation = torch.empty((3, 64), dtype=torch.float8_e4m3fn, device="meta")
        weight = torch.empty((64, 68), dtype=torch.float8_e4m3fn, device="meta")
        weight_scale = torch.empty((68, 2), dtype=torch.float8_e8m0fnu, device="meta")
        activation_scale = torch.empty((3, 2), dtype=torch.float8_e8m0fnu, device="meta")
        payload, scale = result(activation, weight, weight_scale, activation_scale, None)
        assert payload.shape == (3, 34)
        assert payload.dtype == torch.float8_e4m3fn
        assert scale.shape == (3, 2)
        assert scale.dtype == torch.float8_e8m0fnu
    if quant_format == "w4a8_mxfp" and matching_format:
        # W4A8_MXFP: FP4 weight payloads, MXFP8 activations, FP8 MMA + FP8 output.
        activation = torch.empty((3, 64), dtype=torch.float8_e4m3fn, device="meta")
        weight = torch.empty((64, 68), dtype=torch.int4, device="meta")
        weight_scale = torch.empty((68, 2), dtype=torch.float8_e8m0fnu, device="meta")
        activation_scale = torch.empty((3, 2), dtype=torch.float8_e8m0fnu, device="meta")
        payload, scale = result(activation, weight, weight_scale, activation_scale, None)
        assert payload.shape == (3, 34)
        assert payload.dtype == torch.float8_e4m3fn
        assert scale.shape == (3, 2)
        assert scale.dtype == torch.float8_e8m0fnu


def test_w4a8_mxfp_grouped_matmul_swiglu_direct_fusion():
    """Plain GMM+SwiGLU (no post quant) fuses to grouped_matmul_w4a8_mxfp_swiglu."""
    graph = fx.Graph()
    x = graph.placeholder("x")
    w = graph.placeholder("w")
    w_scale = graph.placeholder("w_scale")
    x_scale = graph.placeholder("x_scale")
    bias = graph.placeholder("bias")
    gmm = graph.call_function(
        torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp.default,
        args=([x], [w], [w_scale], [x_scale], [bias], torch.bfloat16),
    )
    gmm.meta["val"] = torch.empty((3, 68), dtype=torch.bfloat16, device="meta")
    split = graph.call_function(torch.ops.aten.split.Tensor, args=(gmm, 34, -1))
    gate = graph.call_function(operator.getitem, args=(split, 0))
    up = graph.call_function(operator.getitem, args=(split, 1))
    swiglu = graph.call_function(torch.ops.tensor_cast.swiglu.default, args=(gate, up))
    graph.output(swiglu)
    graph_module = fx.GraphModule({}, graph)

    result = GroupedMatmulSwigluPass()(graph_module)

    targets = [node.target for node in result.graph.nodes if node.op == "call_function"]
    assert torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp_swiglu.default in targets
    assert torch.ops.tensor_cast.swiglu.default not in targets
    activation = torch.empty((3, 64), dtype=torch.float8_e4m3fn, device="meta")
    weight = torch.empty((64, 68), dtype=torch.int4, device="meta")
    weight_scale = torch.empty((68, 2), dtype=torch.float8_e8m0fnu, device="meta")
    activation_scale = torch.empty((3, 2), dtype=torch.float8_e8m0fnu, device="meta")
    out = result(activation, weight, weight_scale, activation_scale, None)
    assert out.shape == (3, 34)
    assert out.dtype == torch.bfloat16


def test_sink_split_w4a8_mxfp_linear_keeps_scale_roles():
    """W4A8 GMM takes (w_scale, x_scale) while the linear op takes (x_scale, w_scale).

    The generic positional builder would swap the token and channel scales;
    the rewrite must reorder like the HIF8 path so the activation scale
    (tokens x groups) lands in the x_scale slot and the weight scale
    (channels x groups) in the w_scale slot.
    """
    graph = fx.Graph()
    hidden_states = graph.placeholder("hidden_states")
    hidden_states.meta["val"] = torch.empty((4, 8), dtype=torch.float8_e4m3fn, device="meta")
    expert_inputs = graph.call_function(
        torch.ops.aten.split_with_sizes.default,
        args=(hidden_states, [2, 2], 0),
    )
    expert_inputs.meta["val"] = (
        torch.empty((2, 8), dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((2, 8), dtype=torch.float8_e4m3fn, device="meta"),
    )
    act_scales = graph.placeholder("act_scales")
    act_scales.meta["val"] = torch.empty((2, 2, 4), dtype=torch.float8_e8m0fnu, device="meta")
    expert_scales = graph.call_function(
        torch.ops.aten.split_with_sizes.default,
        args=(act_scales, [1, 1], 0),
    )
    expert_scales.meta["val"] = (
        torch.empty((2, 4), dtype=torch.float8_e8m0fnu, device="meta"),
        torch.empty((2, 4), dtype=torch.float8_e8m0fnu, device="meta"),
    )

    outputs = []
    for expert_index in range(2):
        weight = graph.placeholder(f"weight_{expert_index}")
        weight.meta["val"] = torch.empty((8, 8), dtype=torch.int4, device="meta")
        weight_scale = graph.placeholder(f"weight_scale_{expert_index}")
        weight_scale.meta["val"] = torch.empty((8, 4), dtype=torch.float8_e8m0fnu, device="meta")
        expert_input = graph.call_function(operator.getitem, args=(expert_inputs, expert_index))
        expert_input.meta["val"] = expert_inputs.meta["val"][expert_index]
        expert_scale = graph.call_function(operator.getitem, args=(expert_scales, expert_index))
        expert_scale.meta["val"] = expert_scales.meta["val"][expert_index]
        output = graph.call_function(
            torch.ops.tensor_cast.w4a8_mxfp_linear.default,
            args=(
                expert_input,
                weight,
                expert_scale,
                weight_scale,
                None,
                torch.bfloat16,
            ),
        )
        output.meta["val"] = torch.empty((2, 8), dtype=torch.bfloat16, device="meta")
        outputs.append(output)
    graph.output(outputs)

    graph_module = fx.GraphModule({}, graph)
    result = SinkSplitPass()(graph_module)

    fused = [
        node
        for node in result.graph.nodes
        if node.op == "call_function" and node.target == torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp.default
    ]
    assert fused, "SinkSplitPass did not fuse w4a8_mxfp_linear into the grouped GMM"
    node = fused[0]
    w_scales, x_scales = node.args[2], node.args[3]
    # The weight-scale slot carries the (channels, groups) weight scales.
    assert tuple(w_scales[0].meta["val"].shape) == (8, 4)
    # The x-scale slot carries the per-expert (tokens, groups) activation scales.
    assert tuple(x_scales[0].meta["val"].shape) == (2, 4)
    assert all(
        node.target != torch.ops.tensor_cast.w4a8_mxfp_linear.default
        for node in result.graph.nodes
        if node.op == "call_function"
    )


def test_sink_split_fuses_tuple_returning_dynamic_quant_before_quantized_gmm():
    graph = fx.Graph()
    hidden_states = graph.placeholder("hidden_states")
    hidden_states.meta["val"] = torch.empty((4, 8), device="meta")
    expert_inputs = graph.call_function(
        torch.ops.aten.split_with_sizes.default,
        args=(hidden_states, [2, 2], 0),
    )
    expert_inputs.meta["val"] = (
        torch.empty((2, 8), device="meta"),
        torch.empty((2, 8), device="meta"),
    )
    outputs = []
    for expert_index in range(2):
        weight = graph.placeholder(f"weight_{expert_index}")
        weight.meta["val"] = torch.empty((8, 8), device="meta")
        weight_scale = graph.placeholder(f"weight_scale_{expert_index}")
        weight_scale.meta["val"] = torch.empty((8,), device="meta")
        expert_input = graph.call_function(operator.getitem, args=(expert_inputs, expert_index))
        expert_input.meta["val"] = torch.empty((2, 8), device="meta")
        quantized = graph.call_function(
            torch.ops.tensor_cast.dynamic_quantize_symmetric.default,
            args=(expert_input, [-1]),
            kwargs={"scale_dtype": torch.float32, "out_dtype": torch.int8},
        )
        quantized.meta["val"] = (
            torch.empty((2, 8), dtype=torch.int8, device="meta"),
            torch.empty((2, 1), dtype=torch.float32, device="meta"),
        )
        quantized_input = graph.call_function(operator.getitem, args=(quantized, 0))
        quantized_input.meta["val"] = quantized.meta["val"][0]
        activation_scale = graph.call_function(operator.getitem, args=(quantized, 1))
        activation_scale.meta["val"] = quantized.meta["val"][1]
        output = graph.call_function(
            torch.ops.tensor_cast.static_quant_linear.default,
            args=(
                quantized_input,
                weight,
                weight_scale,
                None,
                activation_scale,
                None,
                None,
                torch.bfloat16,
            ),
        )
        output.meta["val"] = torch.empty((2, 8), dtype=torch.bfloat16, device="meta")
        outputs.append(output)
    graph.output(outputs)

    graph_module = fx.GraphModule({}, graph)
    result = SinkSplitPass()(graph_module)
    targets = [node.target for node in result.graph.nodes if node.op == "call_function"]

    assert targets.count(torch.ops.tensor_cast.dynamic_quantize_symmetric.default) == 1
    assert torch.ops.tensor_cast.grouped_matmul_quant.default in targets
    assert torch.ops.tensor_cast.static_quant_linear.default not in targets


@pytest.mark.parametrize("limits", [None, (7.0, 7.0), (7.0, 8.0)])
def test_sink_split_exposes_quantized_gmm_swiglu_pattern(limits):
    """Sink per-expert splits so the GMM-SwiGLU pass can fuse the quantized pattern.

    Parametrized scenarios for per-expert SwiGLU clamps:
    - limits=None: plain SwiGLU fuses into grouped_matmul_quant_swiglu with no
      swiglu_limit.
    - limits=(7.0, 7.0): equal clamps fuse with swiglu_limit=7.0.
    - limits=(7.0, 8.0): different clamps cannot be represented by one fused
      op, so both clamped_swiglu nodes must remain unfolded.
    """
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((4, 8), dtype=torch.int8, device="meta")
    weight = graph.placeholder("weight")
    weight.meta["val"] = torch.empty((8, 8), dtype=torch.int8, device="meta")
    weight_scale = graph.placeholder("weight_scale")
    weight_scale.meta["val"] = torch.empty((8,), device="meta")
    activation_scale = graph.placeholder("activation_scale")
    activation_scale.meta["val"] = torch.empty((4, 1), device="meta")
    gmm = graph.call_function(
        torch.ops.tensor_cast.grouped_matmul_quant.default,
        args=(
            [x],
            [weight],
            [weight_scale],
            [None],
            [activation_scale],
            [None],
            [None],
            torch.bfloat16,
        ),
    )
    gmm.meta["val"] = torch.empty((4, 8), dtype=torch.bfloat16, device="meta")
    expert_split = graph.call_function(torch.ops.aten.split_with_sizes.default, args=(gmm, [2, 2], 0))
    expert_split.meta["val"] = (
        torch.empty((2, 8), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 8), dtype=torch.bfloat16, device="meta"),
    )
    outputs = []
    for expert_index in range(2):
        expert_hidden = graph.call_function(operator.getitem, args=(expert_split, expert_index))
        expert_hidden.meta["val"] = expert_split.meta["val"][expert_index]
        hidden_split = graph.call_function(torch.ops.aten.split_with_sizes.default, args=(expert_hidden, [4, 4], 1))
        hidden_split.meta["val"] = (
            torch.empty((2, 4), dtype=torch.bfloat16, device="meta"),
            torch.empty((2, 4), dtype=torch.bfloat16, device="meta"),
        )
        expert_gate = graph.call_function(operator.getitem, args=(hidden_split, 0))
        expert_gate.meta["val"] = hidden_split.meta["val"][0]
        expert_up = graph.call_function(operator.getitem, args=(hidden_split, 1))
        expert_up.meta["val"] = hidden_split.meta["val"][1]
        activation = (
            torch.ops.tensor_cast.swiglu.default if limits is None else torch.ops.tensor_cast.clamped_swiglu.default
        )
        args = (expert_gate, expert_up) if limits is None else (expert_gate, expert_up, limits[expert_index])
        output = graph.call_function(activation, args=args)
        output.meta["val"] = torch.empty((2, 4), dtype=torch.bfloat16, device="meta")
        outputs.append(output)
    graph.output(outputs)

    graph_module = SinkSplitPass()(fx.GraphModule({}, graph))
    result = GroupedMatmulSwigluPass()(graph_module)
    targets = [node.target for node in result.graph.nodes if node.op == "call_function"]

    if limits == (7.0, 8.0):
        assert torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default not in targets
        assert targets.count(torch.ops.tensor_cast.clamped_swiglu.default) == 2
    else:
        fused = [n for n in result.graph.nodes if n.target == torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default]
        assert len(fused) == 1
        assert fused[0].kwargs.get("swiglu_limit") == (None if limits is None else 7.0)
        assert torch.ops.tensor_cast.swiglu.default not in targets
        assert torch.ops.tensor_cast.clamped_swiglu.default not in targets


@pytest.mark.parametrize("keyword_first", [False, True])
def test_sink_split_matches_equivalent_clamped_swiglu_arg_forms(keyword_first):
    """Equal clamps sink when experts bind the limit positionally or by keyword.

    Scenario: two quantized GMM experts use clamped_swiglu with the same
    clamp limit 7.0, but one expert passes it positionally
    (clamped_swiglu(gate, up, 7.0)) and the other as a keyword
    (clamped_swiglu(gate, up, limit=7.0)). The two forms have identical clamp
    semantics, so sink-split must accept the group and the following
    GMM+SwiGLU pass must fuse it with swiglu_limit=7.0.
    """
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty((4, 8), dtype=torch.int8, device="meta")
    weight = graph.placeholder("weight")
    weight.meta["val"] = torch.empty((8, 8), dtype=torch.int8, device="meta")
    weight_scale = graph.placeholder("weight_scale")
    weight_scale.meta["val"] = torch.empty((8,), device="meta")
    activation_scale = graph.placeholder("activation_scale")
    activation_scale.meta["val"] = torch.empty((4, 1), device="meta")
    gmm = graph.call_function(
        torch.ops.tensor_cast.grouped_matmul_quant.default,
        args=(
            [x],
            [weight],
            [weight_scale],
            [None],
            [activation_scale],
            [None],
            [None],
            torch.bfloat16,
        ),
    )
    gmm.meta["val"] = torch.empty((4, 8), dtype=torch.bfloat16, device="meta")
    expert_split = graph.call_function(torch.ops.aten.split_with_sizes.default, args=(gmm, [2, 2], 0))
    expert_split.meta["val"] = (
        torch.empty((2, 8), dtype=torch.bfloat16, device="meta"),
        torch.empty((2, 8), dtype=torch.bfloat16, device="meta"),
    )
    outputs = []
    for expert_index in range(2):
        expert_hidden = graph.call_function(operator.getitem, args=(expert_split, expert_index))
        expert_hidden.meta["val"] = expert_split.meta["val"][expert_index]
        hidden_split = graph.call_function(torch.ops.aten.split_with_sizes.default, args=(expert_hidden, [4, 4], 1))
        hidden_split.meta["val"] = (
            torch.empty((2, 4), dtype=torch.bfloat16, device="meta"),
            torch.empty((2, 4), dtype=torch.bfloat16, device="meta"),
        )
        expert_gate = graph.call_function(operator.getitem, args=(hidden_split, 0))
        expert_gate.meta["val"] = hidden_split.meta["val"][0]
        expert_up = graph.call_function(operator.getitem, args=(hidden_split, 1))
        expert_up.meta["val"] = hidden_split.meta["val"][1]
        if expert_index == int(keyword_first):
            output = graph.call_function(
                torch.ops.tensor_cast.clamped_swiglu.default,
                args=(expert_gate, expert_up),
                kwargs={"limit": 7.0},
            )
        else:
            output = graph.call_function(
                torch.ops.tensor_cast.clamped_swiglu.default,
                args=(expert_gate, expert_up, 7.0),
            )
        output.meta["val"] = torch.empty((2, 4), dtype=torch.bfloat16, device="meta")
        outputs.append(output)
    graph.output(outputs)

    graph_module = SinkSplitPass()(fx.GraphModule({}, graph))
    result = GroupedMatmulSwigluPass()(graph_module)
    targets = [node.target for node in result.graph.nodes if node.op == "call_function"]
    fused = [
        node for node in result.graph.nodes if node.target == torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default
    ]

    assert len(fused) == 1
    assert fused[0].kwargs.get("swiglu_limit") == 7.0
    assert torch.ops.tensor_cast.clamped_swiglu.default not in targets
    assert torch.ops.tensor_cast.swiglu.default not in targets


class SwiGLUFusionPassTestMixin:
    """Unified, parameterized test verifying SwiGLU fusion presence.

    Simulates cli.inference.text_generate via ModelRunner, compiles models,
    and asserts the fused op `tensor_cast.swiglu` appears in
    runtime table results.
    """

    @classmethod
    def setUpClass(cls):
        cls._model_cache = {}

    def setUp(self):
        pass

    @classmethod
    def _get_compiled_qwen_swiglu_model(
        cls,
        model_id: str,
        linear_act: QuantizeLinearAction,
    ) -> TransformerModel:
        key = ("compiled_qwen_swiglu", model_id, linear_act)
        if key not in cls._model_cache:
            user_input = UserInputConfig(
                model_id=model_id,
                do_compile=True,
                quantize_linear_action=linear_act,
            )
            config_resolver = ConfigResolver(user_input=user_input)
            model_config = config_resolver.resolve()
            model = TransformerModel(model_id, model_config)
            cls._model_cache[key] = torch.compile(model, backend=get_backend(), fullgraph=True)
        return cls._model_cache[key]

    @classmethod
    def _get_compiled_gmm_model(cls, user_input: UserInputConfig) -> TransformerModel:
        key = ("compiled_gmm", user_config_build_cache_key(user_input))
        if key not in cls._model_cache:
            config_resolver = ConfigResolver(user_input=user_input)
            model_config = config_resolver.resolve()
            model = TransformerModel(user_input.model_id, model_config)
            cls._model_cache[key] = torch.compile(model, backend=get_backend(), fullgraph=True)
        return cls._model_cache[key]

    @classmethod
    def _get_model(cls, user_config: UserInputConfig) -> TransformerModel:
        return get_cached_build_model(cls._model_cache, user_config)


class SwiGLUFusionPassTestCase(SwiGLUFusionPassTestMixin, unittest.TestCase):
    @parameterized.expand(
        [
            ("Qwen/Qwen3-32B", QuantizeLinearAction.DISABLED),
            ("Qwen/Qwen3-32B", QuantizeLinearAction.W8A8_STATIC),
            ("Qwen/Qwen3-32B", QuantizeLinearAction.W4A8_DYNAMIC),
        ]
    )
    def test_swiglu_fused_op_present(self, model_id: str, linear_act: QuantizeLinearAction):
        num_tokens = 100
        model = self._get_compiled_qwen_swiglu_model(model_id, linear_act)
        inputs = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            outputs = model.forward(inputs, position_ids)
            self.assertEqual(outputs.shape, (1, num_tokens, model.vocab_size))

        self.assertEqual(
            count_events(runtime, torch.ops.tensor_cast.swiglu.default),
            64,
        )


@pytest.mark.nightly
class SwiGLUFusionPassNightlyTestCase(SwiGLUFusionPassTestMixin, unittest.TestCase):
    def setUp(self):
        torch.compiler.reset()
        self._orig_dfc = tc_config.compilation.fusion_patterns.enable_dispatch_ffn_combine
        tc_config.compilation.fusion_patterns.enable_dispatch_ffn_combine = False
        self.addCleanup(self._restore_dfc)

    def _restore_dfc(self):
        tc_config.compilation.fusion_patterns.enable_dispatch_ffn_combine = self._orig_dfc

    @parameterized.expand(
        [
            ("Qwen/Qwen3-235B-A22B", QuantizeLinearAction.DISABLED),
            ("Qwen/Qwen3-235B-A22B", QuantizeLinearAction.W8A8_STATIC),
            ("Qwen/Qwen3-235B-A22B", QuantizeLinearAction.W4A8_DYNAMIC),
        ]
    )
    def test_gmm_swiglu_fused_op_present(self, model_id: str, linear_act: QuantizeLinearAction):
        user_input = UserInputConfig(
            model_id=model_id,
            do_compile=True,
            num_hidden_layers_override=1,
            quantize_linear_action=linear_act,
        )
        model = self._get_compiled_gmm_model(user_input)

        num_tokens = 100
        inputs = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
        ):
            outputs = model.forward(inputs, position_ids)
            self.assertEqual(outputs.shape, (1, num_tokens, model.vocab_size))
        self.assertEqual(
            count_events(runtime, torch.ops.tensor_cast.grouped_matmul_swiglu.default)
            + count_events(runtime, torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default)
            + count_events(runtime, torch.ops.tensor_cast.grouped_matmul_quant_int4_swiglu.default)
            + count_events(runtime, torch.ops.tensor_cast.grouped_matmul_fp8_swiglu.default)
            + count_events(runtime, torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu.default),
            1,
        )

    @parameterized.expand(
        [
            ("deepseek-ai/DeepSeek-V3.1", QuantizeLinearAction.W4A8_DYNAMIC),
            ("deepseek-ai/DeepSeek-V3.1", QuantizeLinearAction.DISABLED),
        ]
    )
    def test_swiglu_fused_op_present_deepseek(self, model_id: str, linear_act: QuantizeLinearAction):
        num_tokens = 100

        user_config = UserInputConfig(
            model_id=model_id,
            num_queries=1,
            query_len=num_tokens,
            context_length=1000,
            do_compile=True,
            quantize_linear_action=linear_act,
            num_mtp_tokens=0,
        )

        model = self._get_model(user_config)
        model_config = ModelConfig(
            user_config.get_parallel_config(),
            user_config.get_quant_config(),
            attention_cls=AttentionTensorCast,
        )

        attn_meta, kv_cache_by_layers, actual_num_tokens = create_mla_metadata_and_kv_cache(model, model_config)
        inputs = torch.empty([1, actual_num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, actual_num_tokens], dtype=torch.long, device="meta")

        device_profile = TEST_DEVICE
        perf_model = AnalyticPerformanceModel(device_profile)
        with (
            Runtime(perf_model, device_profile, memory_tracker=MemoryTracker(device_profile)) as runtime,
            torch.no_grad(),
            patch_torch(),
        ):
            outputs = model.forward(
                inputs,
                position_ids,
                attention_meta=attn_meta,
                kv_cache_by_layers=kv_cache_by_layers,
                sampling_metadata=SamplingMetadata(
                    query_start_loc=attn_meta.query_start_loc,
                    selected_token_indices=attn_meta.query_start_loc[1:] - 1,
                ),
            )
            num_sequences = attn_meta.query_start_loc.shape[0] - 1
            self.assertEqual(
                outputs.shape,
                (1, num_sequences, model.model_config.hf_config.vocab_size),
            )

        self.assertGreaterEqual(
            count_events(runtime, torch.ops.tensor_cast.swiglu.default),
            1,
        )


if __name__ == "__main__":
    unittest.main()
