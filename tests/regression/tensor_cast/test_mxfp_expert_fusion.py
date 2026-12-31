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

import pytest
import torch
import torch.fx as fx
from torch.fx.experimental.proxy_tensor import make_fx

from tensor_cast.compilation.passes.merge_linear_pass import MergeLinearPass
from tensor_cast.compilation.freezing_passes.sink_split_pass import SinkSplitPass
from tensor_cast.compilation.freezing_passes.grouped_matmul_swiglu_pass import GroupedMatmulSwigluPass
from tensor_cast.performance_model import OpInvokeInfo
from torch._inductor.compile_fx import fake_tensor_prop


@pytest.mark.parametrize("rows, linear_beta", [((2, 4), 10.0), ((2, 4), None), ((0, 6), 10.0)])
def test_mx_expert_chain_groups_both_payload_and_scale(rows, linear_beta):
    weights = [torch.empty(64, 32, dtype=torch.int4, device="meta") for _ in range(4)]
    scales = [torch.empty(32, 2, dtype=torch.float8_e8m0fnu, device="meta") for _ in weights]
    down = [torch.empty(32, 64, dtype=torch.int4, device="meta") for _ in rows]
    down_scales = [torch.empty(64, 1, dtype=torch.float8_e8m0fnu, device="meta") for _ in rows]

    def forward(hidden):
        outputs = []
        for i, tokens in enumerate(hidden.split(rows, 0)):
            if rows[i] == 0:
                continue
            payload, scale = torch.ops.tensor_cast.dynamic_quantize_mxfp8(tokens, 32)
            gate, up = [
                torch.ops.tensor_cast.w4a8_mxfp_linear(
                    payload, weights[2 * i + j], scale, scales[2 * i + j], None, torch.bfloat16
                )
                for j in range(2)
            ]
            activated = torch.ops.tensor_cast.situ(gate, up, 5.0, linear_beta)
            payload, scale = torch.ops.tensor_cast.dynamic_quantize_mxfp8(activated, 32)
            outputs.append(
                torch.ops.tensor_cast.w4a8_mxfp_linear(payload, down[i], scale, down_scales[i], None, torch.bfloat16)
            )
        return torch.cat(outputs, dim=0)

    hidden = torch.empty(sum(rows), 64, dtype=torch.bfloat16, device="meta")
    graph = make_fx(forward)(hidden)
    graph = MergeLinearPass()(graph)
    fake_tensor_prop(graph, [hidden], force_allow_non_fake_inputs=True)
    graph = SinkSplitPass()(graph)
    fake_tensor_prop(graph, [hidden], force_allow_non_fake_inputs=True)
    graph = GroupedMatmulSwigluPass()(graph)
    result = graph(hidden)
    assert result.shape == (sum(rows), 64)
    assert result.dtype == torch.bfloat16
    if all(rows):
        fused = [
            n
            for n in graph.graph.nodes
            if n.target == torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp_situ_quant.default
        ]
        assert len(fused) == 1
        assert sum(n.target == torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp.default for n in graph.graph.nodes) == 1
        assert [x.meta["val"].shape[0] for x in fused[0].args[0]] == list(rows)
        assert [s.meta["val"].shape[0] for s in fused[0].args[3]] == list(rows)
        assert fused[0].args[-2:] == (5.0, linear_beta)
        assert not any(n.target == torch.ops.tensor_cast.w4a8_mxfp_linear.default for n in graph.graph.nodes)


@pytest.mark.parametrize("quant_format", ["w4a8_mxfp", "mxfp8"])
@pytest.mark.parametrize("extra_user", [None, "activation", "grouped"])
def test_situ_fusion_requires_exact_mx_format_and_exclusive_activation(quant_format, extra_user):
    graph = fx.Graph()
    x, w, ws, xs = [graph.placeholder(n) for n in ("x", "w", "ws", "xs")]
    grouped = graph.call_function(
        getattr(torch.ops.tensor_cast, "grouped_matmul_" + quant_format).default,
        args=([x], [w], [ws], [xs], [None], torch.bfloat16),
    )
    grouped.meta["val"] = torch.empty(6, 64, device="meta")
    split = graph.call_function(torch.ops.aten.split_with_sizes.default, args=(grouped, [32, 32], -1))
    gate, up = [graph.call_function(operator.getitem, args=(split, i)) for i in (0, 1)]
    activation = graph.call_function(torch.ops.tensor_cast.situ.default, args=(gate, up, 5.0, None))
    quant = graph.call_function(torch.ops.tensor_cast.dynamic_quantize_mxfp8.default, args=(activation, 32))
    additional_output = {"activation": activation, "grouped": grouped}.get(extra_user)
    graph.output(quant if additional_output is None else (quant, additional_output))
    result = GroupedMatmulSwigluPass()(fx.GraphModule({}, graph))
    targets = [n.target for n in result.graph.nodes]
    assert (torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp_situ_quant.default in targets) == (
        quant_format == "w4a8_mxfp" and not extra_user
    )


def test_fused_situ_mx_properties_charge_only_final_payload_and_scales():
    x = torch.empty(6, 64, dtype=torch.float8_e4m3fn, device="meta")
    w = torch.empty(64, 64, dtype=torch.int4, device="meta")
    ws = torch.empty(64, 2, dtype=torch.float8_e8m0fnu, device="meta")
    xs = torch.empty(6, 2, dtype=torch.float8_e8m0fnu, device="meta")
    op = torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp_situ_quant.default
    args = ([x], [w], [ws], [xs], [None], torch.bfloat16, 32, 5.0, 10.0)
    out = op(*args)
    assert out[0].shape == (6, 32) and out[0].dtype == torch.float8_e4m3fn
    assert out[1].shape == (6, 1) and out[1].dtype == torch.float8_e8m0fnu
    properties = OpInvokeInfo(op, args, {}, out).get_perf_properties()
    assert properties.memory_write_bytes == 6 * 32 + 6
    assert properties.compute_ops[torch.float8_e4m3fn].mma_ops == 2 * 6 * 64 * 64
    assert properties.compute_ops[torch.float32].gp_ops == 18 * 6 * 32


def test_mx_grouped_experts_remain_cube_anchors_for_shared_lane_spills():
    from tensor_cast.compilation.passes.shared_expert_lane_pass import SharedExpertLanePass

    graph = fx.Graph()
    for target in (
        torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp.default,
        torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp_situ_quant.default,
    ):
        node = graph.call_function(target)
        assert SharedExpertLanePass._unit_of_node(node) == "cube"


def test_mx_feature_splits_do_not_reuse_token_split_rewrite():
    def forward(hidden):
        return tuple(torch.ops.tensor_cast.dynamic_quantize_mxfp8(part, 32) for part in hidden.split([32, 32], dim=1))

    hidden = torch.empty(4, 64, dtype=torch.bfloat16, device="meta")
    graph = SinkSplitPass()(make_fx(forward)(hidden))
    assert sum(n.target == torch.ops.tensor_cast.dynamic_quantize_mxfp8.default for n in graph.graph.nodes) == 2
    for payload, scale in graph(hidden):
        assert payload.shape == (4, 32)
        assert scale.shape == (4, 1)
