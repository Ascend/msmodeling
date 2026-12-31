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

from types import SimpleNamespace

import pytest
import torch

from tensor_cast.compilation.compile_backend import CompilerBackend
from tensor_cast.layers.internal import CopyLayerWrapper, RegionMarkerWrapper
from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo
from tensor_cast.transformers.builtin_model.bailing_v3 import BailingV3MultiheadLatentAttentionTensorCast
from tensor_cast.transformers.transformations import maybe_reuse_layers


def _gate_adapter(mode, dtype=torch.float32, rank=0):
    adapter = BailingV3MultiheadLatentAttentionTensorCast.__new__(BailingV3MultiheadLatentAttentionTensorCast)
    torch.nn.Module.__init__(adapter)
    adapter.mla_config = SimpleNamespace(field_names=SimpleNamespace())
    attention = torch.nn.Module()
    attention.gated_attention_proj_granularity_type = mode
    width = 2 if mode == "head_wise" else 6
    attention.g_proj = torch.nn.Linear(4, width, bias=False, dtype=dtype) if mode is not None else None
    if attention.g_proj is not None:
        with torch.no_grad():
            attention.g_proj.weight.fill_(0.125 * (rank + 1))
    adapter._inner = attention
    adapter._num_heads_per_rank = 2
    adapter.v_head_dim = 3
    adapter.tp_group = SimpleNamespace(world_size=2, rank_in_group=rank)
    return adapter


@pytest.mark.parametrize("mode", ["head_wise", "element_wise", None])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rank", [0, 1])
def test_mla_output_gate_matches_reference(mode, dtype, rank):
    adapter = _gate_adapter(mode, dtype, rank)
    hidden = torch.arange(24, dtype=dtype).reshape(2, 3, 4) / 8
    output = torch.arange(36, dtype=dtype).reshape(2, 3, 6) / 16
    expected = output
    if mode is not None:
        gate = adapter._inner.g_proj(hidden).float().sigmoid().to(dtype)
        gate = gate.unsqueeze(-1) if mode == "head_wise" else gate.reshape(2, 3, 2, 3)
        expected = (output.reshape(2, 3, 2, 3) * gate).reshape_as(output)
    actual = adapter._postprocess_attention_output(output, hidden)
    torch.testing.assert_close(actual, expected)


def test_mla_output_gate_rejects_unknown_mode():
    adapter = _gate_adapter("element_wise")
    adapter._inner.gated_attention_proj_granularity_type = "unknown"
    with pytest.raises(ValueError, match="gate"):
        adapter._postprocess_attention_output(torch.empty(1, 6), torch.empty(1, 4))


def test_layer_reuse_distinguishes_per_layer_clamp_limits(monkeypatch):
    class Layer(torch.nn.Module):
        def __init__(self, limit):
            super().__init__()
            self.mlp = torch.nn.Linear(4, 4)
            self.mlp.swiglu_limit = limit

    limits = [None] * 34 + [5.0] * 6 + [7.0] * 2
    layers = torch.nn.ModuleList([Layer(limit) for limit in limits])
    model = SimpleNamespace(
        model_config=SimpleNamespace(enable_repetition=True),
        is_vl_model=False,
        _inner=None,
        unwrap=lambda: SimpleNamespace(layers=layers),
    )
    monkeypatch.setattr("tensor_cast.transformers.transformations.get_visual_layers", lambda _model: None)
    maybe_reuse_layers(model)
    assert isinstance(layers[0], RegionMarkerWrapper)
    assert isinstance(layers[33], CopyLayerWrapper)
    assert isinstance(layers[34], RegionMarkerWrapper)
    assert isinstance(layers[35], CopyLayerWrapper)
    assert isinstance(layers[40], RegionMarkerWrapper)
    assert layers[34].repeat_count == 6
    assert layers[40].repeat_count == 2


@pytest.mark.parametrize("mode", ["head_wise", "element_wise"])
def test_mla_output_gate_has_explicit_sigmoid_multiply_and_tensor_io(mode):
    output = torch.empty(3, 2, 4, dtype=torch.bfloat16, device="meta")
    gate = torch.empty(3, 2, dtype=output.dtype, device="meta") if mode == "head_wise" else torch.empty_like(output)
    op = torch.ops.tensor_cast.bailing_mla_output_gate.default
    out = op(output=output, gate=gate)
    properties = OpInvokeInfo(op, (), {"output": output, "gate": gate}, out).get_perf_properties()
    assert properties.compute_ops[output.dtype].gp_ops == output.numel()
    assert properties.compute_ops[torch.float32].gp_ops > gate.numel()
    assert properties.memory_read_bytes == (output.numel() + gate.numel()) * 2
    assert properties.memory_write_bytes == output.numel() * 2


@pytest.mark.parametrize("shape,dtype", [((3, 3), torch.bfloat16), ((3, 2), torch.int8)])
def test_mla_output_gate_rejects_wrong_shape_or_dtype(shape, dtype):
    with pytest.raises(ValueError, match="gate"):
        torch.ops.tensor_cast.bailing_mla_output_gate(
            torch.empty(3, 2, 4, dtype=torch.bfloat16), torch.empty(shape, dtype=dtype)
        )


@pytest.mark.parametrize("limit", [4.0, 5.0, 7.0])
def test_bailing_clamp_stays_after_silu_in_compiler_graph(bailing_vl_mlp_class, limit):
    from torch.fx.experimental.proxy_tensor import make_fx

    mlp = bailing_vl_mlp_class(
        SimpleNamespace(hidden_size=4, hidden_act="silu"), intermediate_size=4, swiglu_limit=limit
    )
    with torch.no_grad():
        for projection in (mlp.gate_proj, mlp.up_proj, mlp.down_proj):
            projection.weight.copy_(torch.eye(4))
    x = torch.tensor([[-20.0, -limit, limit, 20.0]])
    expected = torch.nn.functional.silu(x).clamp(max=limit) * x.clamp(min=-limit, max=limit)
    torch.testing.assert_close(mlp(x), expected)
    # The pre-activation clipping used by some other models is not Bailing's equation.
    assert not torch.allclose(expected, torch.nn.functional.silu(x.clamp(max=limit)) * x.clamp(-limit, limit))
    graph = make_fx(mlp)(x)
    calls = [node for node in graph.graph.nodes if node.op == "call_function"]
    clamps = [node for node in calls if node.target == torch.ops.aten.clamp.default]
    assert len(clamps) == 2
    assert clamps[0].args[0].target == torch.ops.aten.silu.default
    torch.testing.assert_close(graph(x), expected)


@pytest.mark.usefixtures("isolated_compiler_cache")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.int64])
@pytest.mark.parametrize("bounds", [(None, 5), (-5, None), (-5, 5)])
def test_compiled_clamp_preserves_operator_dtype_and_shared_decomposition_table(dtype, bounds, monkeypatch):
    from torch._inductor.decomposition import select_decomp_table

    table = select_decomp_table()
    original_table = dict(table)
    monkeypatch.setattr("tensor_cast.compilation.compile_backend.select_decomp_table", lambda: table)
    backend = CompilerBackend()
    graphs = []
    rewrite = backend.rewrite_after_freezing

    def capture(graph, inputs):
        result = rewrite(graph, inputs)
        graphs.append(result)
        return result

    monkeypatch.setattr(backend, "rewrite_after_freezing", capture)

    def clamp(value):
        return value.clamp(*bounds)

    compiled = torch.compile(clamp, backend=backend, fullgraph=True)
    x = torch.tensor([-20, -5, -1, 0, 5, 20], dtype=dtype)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x), clamp(x))
        if x.is_floating_point():
            special = torch.tensor([float("nan"), float("inf"), -float("inf"), -5, 0, 5], dtype=dtype)
            torch.testing.assert_close(compiled(special), clamp(special), equal_nan=True)
    assert table == original_table
    calls = [node for graph in graphs for node in graph.graph.nodes if node.op == "call_function"]
    clamps = [node for node in calls if node.target == torch.ops.aten.clamp.default]
    assert len(clamps) == 1
    assert clamps[0].meta["val"].dtype == dtype
    assert not any(
        node.target in (torch.ops.aten.clamp_min.default, torch.ops.aten.clamp_max.default) for node in calls
    )
