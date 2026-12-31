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
from unittest.mock import patch

import pytest
import torch

from tensor_cast.layers.glm5_next import (
    _build_fused_kda_projection,
    _fused_kda_projections,
    prepare_fused_kda_projection,
    prepare_glm5_next_mhc_weights,
)


class _QuantProjection(torch.nn.Module):
    """ColumnParallelLinear shape: a TP wrapper around a quantized inner layer."""

    is_quant = True
    gather_slice_data = False

    def __init__(self, inner):
        super().__init__()
        self._inner = inner

    def forward(self, hidden_states):
        return self._inner(hidden_states)


def _quant_linear(out_features, *, in_features=4, activation_scale=1.0):
    from tensor_cast.layers.quant_linear import TensorCastQuantLinear
    from tensor_cast.model_config import LinearQuantConfig
    from tensor_cast.quantize_utils import LinearQuantType, QuantGranularity

    config = LinearQuantConfig(
        quant_type=LinearQuantType.W8A8,
        weight_scale=torch.tensor(1.0),
        weight_quant_granularity=QuantGranularity.PER_TENSOR,
        activation_scale=torch.tensor(activation_scale),
    )
    with torch.device("meta"):
        linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)
    return TensorCastQuantLinear(linear, config)


def _kda_module(parts, *, wrap=True, bare=()):
    built = {
        name: (_QuantProjection(module) if wrap and name not in bare else module) for name, module in parts.items()
    }
    return SimpleNamespace(
        q_proj=built["q"],
        k_proj=built["k"],
        v_proj=built["v"],
        b_proj=built["b"],
        forget_gate=SimpleNamespace(f_a_proj=built["f_a"]),
        g_a_proj=built["g_a"],
    )


def _quant_parts(widths=(3, 3, 3, 1, 1, 2), **kwargs):
    return {name: _quant_linear(width, **kwargs) for name, width in zip(("q", "k", "v", "b", "f_a", "g_a"), widths)}


def test_glm5_next_kda_fuses_qkvbfg_into_one_projection_gemm():
    """The six KDA input projections cost one GEMM launch, not six."""
    modeling_glm5_next = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from tensor_cast.core.input_generator import glm5_next_kda_state_shape
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.layers.glm5_next import glm5_next_kda_forward
    from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
    from tensor_cast.runtime import Runtime

    cfg = Glm5NextTextConfig(hidden_size=32, linear_num_heads=4, linear_head_dim=8)
    with torch.device("meta"):
        module = modeling_glm5_next.Glm5NextTextLinearAttention(cfg, 0).to(torch.bfloat16)
    module.tensor_cast_tp_size = 1
    module.tensor_cast_tp_rank = 0
    metadata = SimpleNamespace(query_lens=torch.tensor([1]), seq_lens=torch.tensor([8]), is_decode_values=[True])
    state = torch.empty(glm5_next_kda_state_shape(cfg, torch.bfloat16, 1, 1), device="meta", dtype=torch.uint8)
    hidden = torch.empty((1, 1, 32), device="meta", dtype=torch.bfloat16)

    def _gemm_count():
        with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
            output = glm5_next_kda_forward(module, hidden, attention_meta=metadata, kv_cache_by_layers={0: state})
        assert output.shape == hidden.shape
        return sum(str(event.op_invoke_info.func) == "aten.mm.default" for event in runtime.event_list)

    with patch("tensor_cast.layers.glm5_next._build_fused_kda_projection", return_value=None):
        unfused_gemms = _gemm_count()
    module.__dict__.pop("_tensor_cast_fused_kda_projection", None)
    fused_gemms = _gemm_count()
    assert unfused_gemms == 9
    assert fused_gemms == 4
    groups = module._tensor_cast_fused_kda_projection
    assert len(groups) == 1
    kind, weight, widths, indices = groups[0]
    assert kind == "float"
    assert weight.shape[1] == 32
    assert len(widths) == 6
    assert indices == list(range(6))
    assert sum(widths) == weight.shape[0]


def test_glm5_next_kda_fuses_quantized_projections_into_one_gemm():
    """W8A8 KDA projections cost one quantized GEMM and one activation quantize."""
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
    from tensor_cast.runtime import Runtime

    module = _kda_module(_quant_parts(), bare=("f_a", "g_a"))
    built = _build_fused_kda_projection(module)
    assert built is not None
    assert len(built) == 1
    kind, params, widths, indices = built[0]
    assert kind == "quant"
    assert widths == (3, 3, 3, 1, 1, 2)
    assert indices == list(range(6))
    assert params.qweight.shape == (13, 4)
    assert params.out_features == 13
    assert params.in_features == 4
    assert params.activation_scale is module.q_proj._inner.activation_scale

    hidden = torch.empty((1, 1, 4), device="meta", dtype=torch.bfloat16)
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        parts = _fused_kda_projections(module, hidden)
    assert [tuple(part.shape) for part in parts] == [
        (1, 1, 3),
        (1, 1, 3),
        (1, 1, 3),
        (1, 1, 1),
        (1, 1, 1),
        (1, 1, 2),
    ]
    ops = [str(event.op_invoke_info.func) for event in runtime.event_list]
    assert ops.count("tensor_cast.static_quant_linear.default") == 1
    assert ops.count("tensor_cast.quantize.default") == 1


def test_glm5_next_kda_prepares_fused_projection_before_the_timed_run():
    """The weight concat is a load-time step, never a per-iteration cost."""
    from tensor_cast.device import TEST_DEVICE
    from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
    from tensor_cast.runtime import Runtime

    module = _kda_module(_quant_parts(), bare=("f_a", "g_a"))
    prepare_fused_kda_projection(module)
    cached = module._tensor_cast_fused_kda_projection
    assert cached is not None and cached[0][0] == "quant"

    hidden = torch.empty((1, 1, 4), device="meta", dtype=torch.bfloat16)
    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        _fused_kda_projections(module, hidden)
    ops = [str(event.op_invoke_info.func) for event in runtime.event_list]
    assert "aten.cat.default" not in ops
    prepare_fused_kda_projection(module)
    assert module._tensor_cast_fused_kda_projection is cached


def test_glm5_next_kda_quant_fusion_requires_one_activation_grid():
    """A projection with its own activation grid keeps per-projection GEMMs."""
    parts = _quant_parts()
    module = _kda_module(parts, bare=("f_a", "g_a"))
    assert _build_fused_kda_projection(module) is not None
    parts["g_a"].activation_scale = torch.tensor(2.0)
    assert _build_fused_kda_projection(module) is None
    parts["g_a"] = torch.nn.Linear(4, 2, bias=False, device="meta", dtype=torch.bfloat16)
    module.g_a_proj = parts["g_a"]
    built = _build_fused_kda_projection(module)
    assert built is not None and [group[0] for group in built] == ["quant"]


def test_glm5_next_kda_fuses_mixed_float_and_quant_groups():
    """Real W8A8 scope: Q/K/V stay BF16 while B/F_a/G_a are quantized."""
    parts = _quant_parts()
    module = _kda_module(parts, bare=("f_a", "g_a"))
    float_projection = torch.nn.Linear(4, 3, bias=False, device="meta", dtype=torch.bfloat16)
    module.q_proj = module.k_proj = module.v_proj = float_projection
    groups = _build_fused_kda_projection(module)
    assert groups is not None
    assert sorted(group[0] for group in groups) == ["float", "quant"]
    assert next(group for group in groups if group[0] == "float")[3] == [0, 1, 2]
    assert next(group for group in groups if group[0] == "quant")[3] == [3, 4, 5]

    hidden = torch.empty((1, 1, 4), device="meta", dtype=torch.bfloat16)
    parts = _fused_kda_projections(module, hidden)
    assert [tuple(part.shape) for part in parts] == [
        (1, 1, 3),
        (1, 1, 3),
        (1, 1, 3),
        (1, 1, 1),
        (1, 1, 1),
        (1, 1, 2),
    ]


def test_glm5_next_kda_quant_fusion_requires_one_weight_recipe():
    """Per-tensor weight grids that differ or a different quant type fall back."""
    parts = _quant_parts()
    module = _kda_module(parts, bare=("f_a", "g_a"))
    assert _build_fused_kda_projection(module) is not None
    parts["b"].quant_config.quant_type = None
    assert _build_fused_kda_projection(module) is None

    # Same quant type but different per-tensor weight scales must not merge.
    parts = _quant_parts()
    module = _kda_module(parts, bare=("f_a", "g_a"))
    parts["b"].weight_scale = torch.tensor(2.0)
    assert _build_fused_kda_projection(module) is None

    # Different weight granularity is also a distinct recipe.
    from tensor_cast.quantize_utils import QuantGranularity

    parts = _quant_parts()
    module = _kda_module(parts, bare=("f_a", "g_a"))
    parts["b"].quant_config.weight_quant_granularity = QuantGranularity.PER_CHANNEL
    assert _build_fused_kda_projection(module) is None


def test_glm5_next_kda_quant_fusion_keeps_per_channel_weight_scales():
    """Per-channel scales are concatenated along the merged output axis."""
    from tensor_cast.quantize_utils import QuantGranularity

    widths = (3, 3, 3, 1, 1, 2)
    parts = _quant_parts(widths)
    for part, width in zip(parts.values(), widths):
        part.quant_config.weight_quant_granularity = QuantGranularity.PER_CHANNEL
        part.weight_scale = torch.empty((width, 1), dtype=torch.float32)
    module = _kda_module(parts, bare=("f_a", "g_a"))
    built = _build_fused_kda_projection(module)
    assert built is not None and len(built) == 1
    kind, params, merged_widths, indices = built[0]
    assert kind == "quant"
    assert indices == list(range(6))
    assert merged_widths == widths
    assert params.weight_scale.shape == (sum(widths), 1)


def test_glm5_next_kda_float_fusion_skips_mixed_layouts():
    """Float fusion needs one input width and dtype, and no cross-group gather."""

    class _Inner(torch.nn.Module):
        def __init__(self, out_features, in_features=4, dtype=torch.bfloat16):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(out_features, in_features, device="meta", dtype=dtype))

    class _Projection(torch.nn.Module):
        is_quant = False
        gather_slice_data = False

        def __init__(self, out_features, **kwargs):
            super().__init__()
            self._inner = _Inner(out_features, **kwargs)

    parts = {name: _Projection(width) for name, width in zip(("q", "k", "v", "b", "f_a", "g_a"), (3, 3, 3, 1, 1, 2))}
    module = _kda_module(parts, wrap=False)
    groups = _build_fused_kda_projection(module)
    assert len(groups) == 1
    kind, weight, widths, indices = groups[0]
    assert kind == "float"
    assert widths == (3, 3, 3, 1, 1, 2)
    assert indices == list(range(6))
    assert weight.shape == (13, 4)
    parts["b"]._inner = _Inner(1, dtype=torch.float16)
    assert _build_fused_kda_projection(module) is None
    parts["b"]._inner = _Inner(1, in_features=8)
    assert _build_fused_kda_projection(module) is None
    parts["b"]._inner = _Inner(1)
    parts["b"].gather_slice_data = True
    assert _build_fused_kda_projection(module) is None


def test_glm5_next_kda_float_fusion_rejects_biased_projection():
    parts = {
        name: torch.nn.Linear(4, width, bias=name == "b", device="meta", dtype=torch.bfloat16)
        for name, width in zip(("q", "k", "v", "b", "f_a", "g_a"), (3, 3, 3, 1, 1, 2))
    }
    module = _kda_module(parts, wrap=False)
    assert _build_fused_kda_projection(module) is None


def test_glm5_next_kda_quant_fusion_rejects_incompatible_qparam_shapes():
    widths = (3, 3, 3, 1, 1, 2)
    parts = _quant_parts(widths)
    for part, width in zip(parts.values(), widths):
        part.weight_scale = torch.empty((width,), dtype=torch.float32)
    parts["b"].weight_scale = torch.empty((1, 1), dtype=torch.float32)
    module = _kda_module(parts, bare=("f_a", "g_a"))
    assert _build_fused_kda_projection(module) is None


def test_glm5_next_kda_prepare_skips_fusion_for_qkv_owner_group():
    module = _kda_module(_quant_parts(), bare=("f_a", "g_a"))
    module.tensor_cast_qkv_iproj_group = SimpleNamespace(world_size=2)
    prepare_fused_kda_projection(module)
    assert module._tensor_cast_fused_kda_projection is None


def test_prepare_glm5_next_mhc_weights_casts_parameters_to_fp32():
    """mHC projection and mixing parameters are materialised in FP32."""
    module = SimpleNamespace(
        fn=torch.nn.Parameter(torch.ones(2, 2, dtype=torch.bfloat16)),
        scale=torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16)),
        base=torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16)),
    )
    prepare_glm5_next_mhc_weights(module)
    assert all(parameter.dtype == torch.float32 for parameter in (module.fn, module.scale, module.base))


def test_model_builder_prepares_modules_before_the_timed_run():
    """The model builder invokes the load-time prepare hook exactly once."""
    from tensor_cast.core.model_builder import _prepare_derived_weights

    class _Module(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def prepare_tensor_cast_weights(self):
            self.calls += 1

    module = _Module()
    _prepare_derived_weights(module)
    assert module.calls == 1
