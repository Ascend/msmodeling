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

"""Regression coverage for importing and applying per-weight quantization."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from transformers import LlamaConfig
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

from cli.inference.text_generate import arg_parse
from template_engine.runner_bridge import create_runner, wrap_registered_runner
from tensor_cast.core.model_runner import ModelRunner
from tensor_cast.core.quantization.config import load_quantization_json
from tensor_cast.core.quantization.datatypes import linear_name
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.layers.internal import CopyLayerWrapper
from tensor_cast.layers.quant_linear import TensorCastQuantLinear
from tensor_cast.model_config import QuantConfig
from tensor_cast.quantize_utils import get_linear_module_config, LinearQuantType, quantize_linear_modules
from tensor_cast.transformers.builtin_model.minimax_m3 import MiniMaxM3DenseMLPWrapper
from tensor_cast.transformers.transformations import maybe_reuse_layers, validate_applied_overrides
from tensor_cast.utils import DTYPE_FP8


@pytest.fixture(scope="module")
def llama_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("quant_llama")
    LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        dtype="bfloat16",
    ).save_pretrained(path)
    return str(path)


@pytest.fixture
def input_config(tmp_path, llama_path):
    def make(entries, model_id=llama_path, **kwargs):
        path = tmp_path / "quant.json"
        path.write_text(json.dumps(entries), encoding="utf-8")
        return UserInputConfig(
            model_id=model_id,
            quantization_config=str(path),
            device="TEST_DEVICE",
            num_queries=1,
            query_len=4,
            **kwargs,
        )

    return make


@pytest.mark.parametrize(
    "text, message",
    [
        ("[]", "must be an object"),
        ('{"a.weight":"FP8","a.weight":"FLOAT"}', "Duplicate"),
        ('{"layers.*.x.weight":"FP8"}', "exact parameter"),
        ('{"a.weight":{}}', "Unsupported quantization action"),
        ('{"a.weight":"W4A8_MXFP"}', "Unsupported quantization action"),
        ('{"mtp.layers.0.attn.wq_a.weight":"FP8"}', "requires MTP"),
        ('{"model_quant_type":"FP8","vision.x.weight":"FLOAT"}', "no supported text weight"),
        ('{"model_quant_type":"MXFP8","group_size":64,"layers.0.mlp.up_proj.weight":"MXFP8"}', "group_size must"),
    ],
)
def test_invalid_json(tmp_path, text, message):
    path = tmp_path / "quant.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_quantization_json(str(path))


@pytest.mark.parametrize(
    "model, prefix, source, target",
    [
        ("kimi_k3", "language_model.model", "block_sparse_moe.experts.0.w1", "block_sparse_moe.experts.0.w1"),
        ("minimax_m3_vl", "language_model.model", "block_sparse_moe.experts.0.w3", "mlp.experts.0.up_proj"),
        ("minimax_m3_vl", "model.language_model", "self_attn.index_q_proj", "self_attn.indexer.q_proj"),
        ("qwen3_5_moe_text", "model.language_model", "mlp.shared_expert_gate", "mlp.shared_experts_gate"),
    ],
)
def test_checkpoint_aliases(input_config, model, prefix, source, target):
    weight = f"{prefix}.layers.0.{source}"
    user = input_config(
        {
            "model_quant_type": "FP8",
            weight + ".weight": "FP8",
            weight + ".weight_scale": "FP8",
            "model.visual.blocks.0.attn.qkv.weight": "FLOAT",
        }
    )
    assert list(user.get_quant_config(model).linear_overrides) == [f"layers.0.{target}"]


def test_glm_mxfp8_and_appended_mtp(input_config):
    entries = {"model_quant_type": "W8A8_MXFP8", "group_size": 32, "model.layers.78.eh_proj.weight": "FLOAT"}
    for index in (0, 78):
        entries[f"model.layers.{index}.self_attn.q_b_proj.weight"] = "W8A8_MXFP8"
    user = input_config(entries)
    assert list(user.get_quant_config("glm_moe_dsa").linear_overrides) == ["layers.0.self_attn.q_b_proj"]
    user.num_mtp_tokens = 1
    recipe = user.get_quant_config("glm_moe_dsa").linear_overrides["mtp.0.self_attn.q_b_proj"]
    assert (recipe.quant_type, recipe.weight_group_size) == (LinearQuantType.MXFP8, 32)


def test_description_mtp_filter_uses_physical_layer_count(input_config):
    """MTP description filtering follows physical blocks, not rollout depth.

    Scenario: a checkpoint has three physical MTP blocks while the user
    requests one MTP token. Passing the resolved physical count keeps
    ``mtp.0`` to ``mtp.2`` overrides, while the request count drops them.
    """
    entries = {"model_quant_type": "W8A8_DYNAMIC"}
    for index in range(4):
        entries[f"mtp.{index}.self_attn.q_a_proj.weight"] = "W8A8_DYNAMIC"
    user = input_config(entries, num_mtp_tokens=1)

    requested = user.get_quant_config("glm5_next")
    assert list(requested.linear_overrides) == ["mtp.0.self_attn.q_a_proj"]
    physical = user.get_quant_config("glm5_next", num_mtp_layers=3)
    assert list(physical.linear_overrides) == [
        "mtp.0.self_attn.q_a_proj",
        "mtp.1.self_attn.q_a_proj",
        "mtp.2.self_attn.q_a_proj",
    ]


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"model.layers.0.mlp.up_proj.weight": "FP8"}, "Multiple"),
        ({"layers.9.mlp.up_proj.weight": "FP8"}, "must resolve to one Linear"),
        ({"layers.0.input_layernorm.weight": "FP8"}, "must resolve to one Linear"),
    ],
)
def test_exact_map_validates_targets(input_config, patch, message):
    with pytest.raises(ValueError, match=message):
        ModelRunner(input_config({"layers.0.mlp.up_proj.weight": "FP8", **patch}))


@pytest.mark.parametrize(
    "entries",
    [
        {"layers.999.self_attn.q_norm.weight": "FLOAT"},
        {"layers.0.attn.q_norm.weight": "FLOAT"},
        {"model_quant_type": "FP8", "layers.999.attn.compressor.wkv.weight": "FLOAT"},
    ],
)
def test_deepseek_invalid_float_targets(input_config, entries):
    with pytest.raises(ValueError, match="must resolve to one Linear"):
        ModelRunner(input_config(entries, model_id="deepseek-ai/DeepSeek-V4-Flash", num_hidden_layers_override=3))


def assert_repetition_matches(runner, user):
    actual = runner.run_inference(with_sampler=False)
    user.disable_repetition = True
    expected = ModelRunner(user).run_inference(with_sampler=False)
    expected_calls = {e["name"]: e["call_times"] for e in expected.runtime_event_list}
    assert {e["name"]: e["call_times"] for e in actual.runtime_event_list} == expected_calls
    assert actual.execution_time_s == pytest.approx(expected.execution_time_s)
    assert actual.model_weight_size_gb == expected.model_weight_size_gb


@pytest.mark.parametrize("decode", [False, True], ids=["prefill", "decode"])
def test_mixed_recipes_preserve_repetition_and_template_isolation(input_config, decode):
    target = "self_attn.q_proj.weight"
    user = input_config(
        {f"layers.{i}.{target}": action for i, action in enumerate(("FLOAT", "W4A8_DYNAMIC", "FLOAT", "W4A8_DYNAMIC"))},
        quantize_linear_action="W8A8_STATIC",
        decode=decode,
        context_length=16 if decode else 0,
    )
    runner = create_runner(user)
    assert wrap_registered_runner(runner) is runner
    layers = runner.model.unwrap().layers
    assert isinstance(layers[3], CopyLayerWrapper) and layers[1].repeat_count == 2
    assert isinstance(layers[0]._inner.self_attn.q_proj._inner, torch.nn.Linear)
    assert_repetition_matches(runner, user)


@pytest.mark.parametrize("from_json", [False, True], ids=["cli", "json"])
def test_fp8_payload(llama_path, tmp_path, from_json):
    quant_arg = "--quantize-linear-action=FP8"
    if from_json:
        path = tmp_path / "quant.json"
        path.write_text('{"layers.1.mlp.up_proj.weight": "FP8"}', encoding="utf-8")
        quant_arg = f"--quantize-config={path}"
    args = arg_parse(
        [
            llama_path,
            quant_arg,
            "--device=TEST_DEVICE",
            "--num-queries=1",
            "--query-length=4",
            "--compile",
        ]
    )
    runner = ModelRunner(UserInputConfig.from_args(args))
    events = []
    runner.run_inference(with_sampler=False, runtime_observer=lambda rt: events.extend(rt.event_list))
    op = next(
        event.op_invoke_info for event in events if str(event.op_invoke_info.func) == "tensor_cast.fp8_linear.default"
    )
    assert op.args[0].dtype == op.args[1].dtype == DTYPE_FP8


@pytest.mark.parametrize("action,swiglu", [("HIF8", "m3_swiglu"), ("W8A8_DYNAMIC", "m3_swiglu_quant")])
def test_minimax_down_projection(input_config, action, swiglu):
    config = input_config({"down_proj.weight": action}).get_quant_config("minimax_m3_vl")
    with torch.device("meta"):
        mlp = MiniMaxM3DenseMLPWrapper(
            SimpleNamespace(
                gate_up_proj=torch.nn.Linear(32, 64),
                down_proj=torch.nn.Linear(32, 32),
                swiglu_alpha=1.702,
                swiglu_limit=7.0,
            )
        )
        quantize_linear_modules(mlp, TensorCastQuantLinear, config, None, None)
        nodes = make_fx(mlp)(torch.empty(2, 32)).graph.nodes
    assert getattr(torch.ops.tensor_cast, swiglu).default in {node.target for node in nodes}


def test_deepseek_checkpoint_and_mixed_experts(input_config):
    user = input_config(
        {
            "model_quant_type": "W8A8_DYNAMIC",
            "head.weight": "FLOAT",
            "mtp.0.attn.wq_a.weight": "W4A8_DYNAMIC",
            "layers.2.attn.indexer.compressor.wgate.weight": "FLOAT",
            "layers.2.attn.q_norm.weight": "FLOAT",
            "layers.0.ffn.experts.0.w2.weight": "W4A8_DYNAMIC",
            "layers.1.ffn.experts.0.w2.weight": "W4A8_DYNAMIC",
            "layers.2.ffn.gate.weight": "FLOAT",
        },
        model_id="deepseek-ai/DeepSeek-V4-Flash",
        decode=True,
        speculative_method="mtp",
        num_speculative_tokens=1,
        num_hidden_layers_override=3,
        enable_dispatch_ffn_combine=True,
    )
    runner = ModelRunner(user)
    cfg = runner.model.model_config.quant_config
    assert len(cfg.linear_overrides) == 4
    assert cfg.linear_overrides["mtp.0.self_attn.q_a_proj"].quant_type == LinearQuantType.W4A8
    assert isinstance(runner.model.unwrap().layers[1], CopyLayerWrapper)
    assert not runner.model.unwrap().layers[0]._inner.mlp.fused_moe.allow_dispatch_ffn_combine
    assert_repetition_matches(runner, user)


@pytest.mark.parametrize("model_type", ["deepseek_v41", "deepseek_v41_text"])
def test_v41_compressor_accepts_only_float_overrides(input_config, model_type):
    key = "layers.2.attn.compressor"
    user = input_config(
        {"model_quant_type": "W8A8_DYNAMIC", f"{key}.wkv.weight": "FLOAT", f"{key}.wgate.weight": "FLOAT"}
    )
    assert user.get_quant_config(model_type).linear_overrides == {
        "layers.2.self_attn.compressor.wkv": None,
        "layers.2.self_attn.compressor.wgate": None,
    }
    user = input_config({f"{key}.wkv.weight": "W8A8_DYNAMIC"})
    with pytest.raises(ValueError, match=r"compressor\.wkv\.weight.*cannot be quantized"):
        user.get_quant_config(model_type)


def test_qwen_packed_expert_overrides(input_config, tmp_path):
    user = input_config(
        {
            "model_quant_type": "W4A4_MXFP4",
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": "W4A4_MXFP4",
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": "W4A8_DYNAMIC",
            "model.language_model.layers.0.mlp.experts.1.gate_proj.weight": "FLOAT",
        },
        model_id=str(tmp_path),
    )
    Qwen3_5MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
    ).save_pretrained(tmp_path)
    modules = {linear_name(name): module for name, module in ModelRunner(user).model._inner.named_modules()}
    assert modules["layers.0.mlp.shared_experts.gate_proj"].quant_config.quant_type == LinearQuantType.MXFP4
    assert modules["layers.0.mlp.experts.0.gate_proj"].quant_config.quant_type == LinearQuantType.W4A8
    assert isinstance(modules["layers.0.mlp.experts.1.gate_proj"], torch.nn.Linear)


def test_reuse_without_hf_config_and_custom_linear_config():
    root = torch.nn.Module()
    root.layers = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(4, 4)) for _ in range(2)])
    recipe = SimpleNamespace()
    config = QuantConfig(linear_configs={"?": recipe}, linear_overrides={"layers.0.0": None})
    model = SimpleNamespace(
        _inner=root,
        hf_config=None,
        is_vl_model=False,
        unwrap=lambda: root,
        model_config=SimpleNamespace(quant_config=config, enable_repetition=True),
    )
    maybe_reuse_layers(model)
    assert isinstance(root.layers[1], CopyLayerWrapper)
    received = []

    def convert(layer, cfg):
        received.append(cfg)
        return layer

    quantize_linear_modules(torch.nn.Sequential(torch.nn.Linear(4, 4)), convert, config, None, None)
    assert received == [recipe]

    config.modules_to_not_convert.append("0")
    assert get_linear_module_config("0", config) is None
    config.linear_overrides["0"] = recipe
    assert get_linear_module_config("model.0", config) is recipe
    config.required_linear_exclusions.append("0")
    with pytest.raises(ValueError, match="must remain floating point"):
        get_linear_module_config("model.0", config)


def test_post_quantization_collision_is_reported():
    root = torch.nn.ModuleDict(
        {prefix: torch.nn.Sequential(torch.nn.Linear(4, 4)) for prefix in ("model", "language_model")}
    )
    with pytest.raises(ValueError, match=r"matches both model\.0 and language_model\.0"):
        validate_applied_overrides(root, QuantConfig(linear_overrides={"0": None}))
