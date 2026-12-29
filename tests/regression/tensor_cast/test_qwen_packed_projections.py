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

from tensor_cast.core.model_builder import build_model
from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.layers.moe_layer import FusedMoETensorCast
from tensor_cast.layers.parallel_linear import ColumnParallelLinear
from tensor_cast.transformers.builtin_model.qwen_packed_projections import _pack, pack_qwen_projections
from tests.helpers.model_assets import vendored_model_config_path


@pytest.mark.parametrize("size", ["27B", "397B-A17B"])
@pytest.mark.parametrize("tp", [1, 2, 8])
def test_qwen_local_projections(size, tp):
    moe = size != "27B"
    config = UserInputConfig(
        model_id=vendored_model_config_path("Qwen/Qwen3.5-" + size),
        tp_size=tp,
        world_size=tp,
        ep_size=tp if moe else 1,
        do_compile=False,
        num_hidden_layers_override=4,
        quantize_linear_action=QuantizeLinearAction.DISABLED,
    )
    model = build_model(config)
    layers = model.unwrap().language_model.layers
    gdn = layers[0].linear_attn
    attn = layers[3].self_attn
    mlp = layers[0].mlp.fused_moe.shared_experts if moe else layers[0].mlp
    hidden = model.hidden_size
    v = gdn.num_v_heads // tp
    k = gdn.num_k_heads // tp
    q = attn.config.num_attention_heads // tp
    kv = max(1, attn.config.num_key_value_heads // tp)
    expected = {
        gdn.in_proj_qkvz: 2 * (k * gdn.head_k_dim + v * gdn.head_v_dim),
        gdn.in_proj_ba: 2 * v,
        attn.qkv_proj: 2 * (q + kv) * attn.head_dim,
        mlp.gate_up_proj: 2 * mlp.intermediate_size // tp,
    }
    pack_qwen_projections(model)
    x = torch.empty(1, 3, hidden, device="meta")
    for projection, width in expected.items():
        assert projection(x).shape == (1, 3, width)
        assert sum(p.numel() for p in projection.parameters()) == width * hidden
    assert not hasattr(attn, "q_proj")
    assert not hasattr(mlp, "gate_proj")
    if moe:
        assert mlp(x).shape == x.shape
        assert layers[0].mlp.fused_moe.shared_experts_gate(x).shape == (1, 3, 1)
    else:
        with patch.object(torch.ops.tensor_cast, "swiglu", wraps=torch.ops.tensor_cast.swiglu) as swiglu:
            assert mlp(x).shape == x.shape
            swiglu.assert_called_once()


@pytest.mark.parametrize("rank", range(4))
def test_qwen_pack_local_query_and_replicated_kv(rank):
    group = SimpleNamespace(world_size=4, rank_in_group=rank)

    def project(width, heads):
        linear = torch.nn.Linear(1, width)
        with torch.no_grad():
            linear.weight[:, 0] = torch.arange(width)
            linear.bias.copy_(torch.arange(width))
        return ColumnParallelLinear(linear, group, group, head_num=heads, is_replicable=True)

    module = torch.nn.Module()
    module.q_proj = project(16, 4)
    module.k_proj = project(4, 2)
    module.v_proj = project(4, 2)
    assert _pack(module, "qkv_proj", ("q_proj", "k_proj", "v_proj"), (4, 2, 2))
    start = rank // 2 * 2
    assert module.qkv_proj._inner.bias.tolist() == [*range(rank * 4, rank * 4 + 4), start, start + 1, start, start + 1]


@pytest.mark.parametrize("action, tp", [(QuantizeLinearAction.W8A8_STATIC, 8), (QuantizeLinearAction.W8A8_MXFP, 2)])
def test_qwen_quantized_gdn(action, tp):
    model = build_model(
        UserInputConfig(
            model_id=vendored_model_config_path("Qwen/Qwen3.5-27B"),
            tp_size=tp,
            world_size=tp,
            do_compile=False,
            num_hidden_layers_override=4,
            quantize_linear_action=action,
        )
    )
    layers = model.unwrap().language_model.layers
    gdn = layers[0].linear_attn
    assert {name for name in gdn._modules if name.startswith("in_proj")} == {"in_proj_qkvz", "in_proj_ba"}
    for proj in (gdn.in_proj_qkvz, gdn.in_proj_ba, layers[3].self_attn.qkv_proj):
        assert proj._inner.weight_scale.shape[0] == proj._inner.qweight.shape[0]
    x = torch.empty(1, 3, model.hidden_size, device="meta")
    assert gdn(x).shape == x.shape


def test_qwen_attention_and_unsharded_shared_expert_match_split_outputs():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeMLP

    config = SimpleNamespace(
        hidden_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_dropout=0.0,
        attention_bias=True,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        _attn_implementation="eager",
    )
    root = torch.nn.Module()
    root.self_attn = Qwen3_5Attention(config, 0)
    root.shared_experts = Qwen3_5MoeMLP(config, 32)
    root.shared_experts_gate = torch.nn.Linear(16, 1, bias=False)
    model = SimpleNamespace(_inner=root)
    x = torch.randn(2, 3, 16)
    positions = (torch.ones(2, 3, 4), torch.zeros(2, 3, 4))
    expected = root.self_attn(x, positions, None)[0]
    shared = root.shared_experts(x)
    gated = torch.sigmoid(root.shared_experts_gate(x)) * shared
    count = sum(p.numel() for p in root.parameters())
    pack_qwen_projections(model)
    pack_qwen_projections(model)
    assert sum(p.numel() for p in root.parameters()) == count
    assert root.shared_experts.gate_up_proj.weight.shape == (64, 16)
    assert root.self_attn.qkv_proj.weight.shape == (48, 16)
    torch.testing.assert_close(root.self_attn(x, positions, None)[0], expected)
    torch.testing.assert_close(root.shared_experts(x), shared)
    torch.testing.assert_close(FusedMoETensorCast._run_shared_experts(root, x), gated)


def test_qwen_mixed_quantization_preserves_split_projections():
    from tensor_cast.layers.quant_linear import TensorCastQuantLinear
    from tensor_cast.model_config import LinearQuantConfig
    from tensor_cast.quantize_utils import LinearQuantType

    module = torch.nn.Module()
    module.in_proj_b = torch.nn.Linear(16, 4, bias=False)
    module.in_proj_a = TensorCastQuantLinear(
        torch.nn.Linear(16, 4, bias=False),
        LinearQuantConfig(quant_type=LinearQuantType.W8A8, weight_scale=torch.tensor(1.0)),
    )
    original = tuple(module.children())
    assert not _pack(module, "in_proj_ba", ("in_proj_b", "in_proj_a"), (4, 4))
    assert tuple(module.children()) == original
    assert not hasattr(module, "in_proj_ba")


@pytest.mark.parametrize("requires_grad", [False, True])
def test_pack_preserves_scalar_parameters(requires_grad):
    from tensor_cast.layers.quant_linear import TensorCastQuantLinear
    from tensor_cast.model_config import LinearQuantConfig
    from tensor_cast.quantize_utils import LinearQuantType

    config = LinearQuantConfig(quant_type=LinearQuantType.W8A8, weight_scale=torch.tensor(1.0))
    module = torch.nn.Module()
    for name, width, value in (("left", 2, 1.0), ("right", 3, 2.0)):
        layer = TensorCastQuantLinear(torch.nn.Linear(4, width, bias=False), config)
        layer.weight_scale = torch.nn.Parameter(torch.tensor(value), requires_grad=requires_grad)
        layer.weight_offset = torch.nn.Parameter(torch.tensor(value + 10), requires_grad=requires_grad)
        setattr(module, name, layer)
    assert _pack(module, "packed", ("left", "right"), (2, 3))
    parameters = dict(module.packed.named_parameters())
    for field, offset in (("weight_scale", 0), ("weight_offset", 10)):
        param = parameters[field]
        assert param.requires_grad == requires_grad
        torch.testing.assert_close(param, torch.tensor([1.0, 1.0, 2.0, 2.0, 2.0]) + offset)
    assert module.packed.qweight.shape[0] == 5


def test_qwen_pack_debug_summary_distinguishes_reuse_and_fallback(caplog):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeMLP

    config = SimpleNamespace(hidden_size=8, hidden_act="silu")
    good = Qwen3_5MoeMLP(config, 16)
    incompatible = Qwen3_5MoeMLP(config, 16)
    incompatible.up_proj = torch.nn.Linear(8, 12, bias=False)
    model = SimpleNamespace(_inner=torch.nn.ModuleList([good, incompatible]))
    with caplog.at_level("DEBUG", logger=pack_qwen_projections.__module__):
        pack_qwen_projections(model)
        pack_qwen_projections(model)
    summaries = [m for m in caplog.messages if m.startswith("Qwen projection packing")]
    assert len(summaries) == 2
    assert "Qwen3_5MoeMLP.gate_up_proj packed=1" in summaries[0]
    assert "Qwen3_5MoeMLP.gate_up_proj already_packed=1" in summaries[1]
    assert all("Qwen3_5MoeMLP.gate_up_proj fallback=1" in message for message in summaries)
    assert hasattr(incompatible, "up_proj")
