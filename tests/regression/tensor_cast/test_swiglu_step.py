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
import sys
from dis import COMPILER_FLAG_NAMES
from types import FunctionType, MethodType, ModuleType, SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from tensor_cast import config
from tensor_cast.compilation.compile_backend import CompilerBackend
from tensor_cast.compilation.freezing_passes.sink_split_pass import SinkSplitPass
from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo
from tensor_cast.transformers.builtin_model.bailing_v3_vl import (
    BailingV3SwigluStepMLP,
    _replace_bailing_v3_vl_swiglu_step_mlps,
)

_ROUNDING_CASES = [(torch.bfloat16, -8.1875, -8.125), (torch.float16, -8.1484375, -8.15625)]


def _expert_pipeline(hidden, first_0, first_1, second_0, second_1, *, limits, token_splits):
    outputs = []
    active_chunks = [chunk for chunk, size in zip(hidden.split(token_splits, dim=0), token_splits) if size != 0]
    for chunk, first, second, limit in zip(active_chunks, (first_0, first_1), (second_0, second_1), limits):
        gate, up = (chunk @ first).split([3, 3], dim=-1)
        if limit is None:
            activation = torch.ops.tensor_cast.swiglu.default(gate, up)
        else:
            activation = torch.ops.tensor_cast.swiglu_step.default(gate, up, limit)
        outputs.append(activation @ second)
    return torch.cat(outputs, dim=0)


def _expert_inputs():
    return tuple(torch.empty(shape, device="meta") for shape in ((4, 2), (2, 6), (2, 6), (3, 2), (3, 2)))


def _expert_graph(inputs, *, limits=(4.0, 4.0), token_splits=(1, 3)):
    gm = make_fx(lambda *xs: _expert_pipeline(*xs, limits=limits, token_splits=token_splits))(*inputs)
    # The real freezing path already drops unused zero-token getitems.
    gm.graph.eliminate_dead_code()
    gm.recompile()
    return gm


def _calls(gm, target):
    return list(gm.graph.find_nodes(op="call_function", target=target))


@pytest.mark.parametrize(
    ("dtype", "native_value", "fused_value"),
    _ROUNDING_CASES,
)
def test_freezing_does_not_change_unknown_low_precision_swiglu(dtype, native_value, fused_value):
    def native(gate, up):
        return torch.nn.functional.silu(gate).clamp(max=4.0) * up.clamp(-4.0, 4.0)

    inputs = (torch.full((1, 16), 2.3125, dtype=dtype), torch.full((1, 16), -3.875, dtype=dtype))
    assert torch.all(native(*inputs) == native_value)
    assert torch.all(torch.ops.tensor_cast.swiglu_step.default(*inputs, 4.0) == fused_value)
    gm = make_fx(native)(*inputs)
    CompilerBackend().apply_freezing_passes(gm, inputs)
    torch.testing.assert_close(gm(*inputs), native(*inputs), rtol=0, atol=0)
    assert not _calls(gm, torch.ops.tensor_cast.swiglu_step.default)


def _clipped_mlp(mlp_class, *, width=16, dtype=torch.bfloat16, limit=4.0, hidden_act="silu"):
    original = mlp_class(SimpleNamespace(hidden_size=1, hidden_act=hidden_act), width, limit).to(dtype)
    with torch.no_grad():
        original.gate_proj.weight.fill_(2.3125)
        original.up_proj.weight.fill_(-3.875)
        original.down_proj.weight.zero_()
        original.down_proj.weight[0, 0] = 1
    return original.eval()


def _routed_block(mlp_class, *, expert=None):
    modeling = sys.modules[mlp_class.__module__]
    settings = SimpleNamespace(
        hidden_size=1,
        hidden_act="silu",
        num_experts=1,
        num_experts_per_tok=1,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
        moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=16,
        num_shared_experts=1,
        expert_swiglu_limit_list=[4.0],
        share_expert_swiglu_limit_list=[4.0],
    )
    block = modeling.BailingMoeV3SparseMoeBlock(settings).eval()
    if expert is not None:
        block.experts[0] = expert
    return block


def _assert_custom_routed_forward_is_kept(block, original):
    inputs = torch.ones((2, 1), dtype=torch.bfloat16)
    _replace_bailing_v3_vl_swiglu_step_mlps(block)
    assert block.experts[0] is original
    torch.testing.assert_close(block.experts[0](inputs), torch.full_like(inputs, 18), rtol=0, atol=0)


def _other_forward(self, inputs):
    return inputs + 17


def _assert_native_expert_kept(block, original, *args, check_state=False, **kwargs):
    with torch.no_grad():
        expected = original(*args, **kwargs)
        keys = list(block.state_dict()) if check_state else None
        _replace_bailing_v3_vl_swiglu_step_mlps(block)
        assert block.experts[0] is original
        if keys is not None:
            assert list(block.state_dict()) == keys
        torch.testing.assert_close(block.experts[0](*args, **kwargs), expected, rtol=0, atol=0)


@pytest.mark.parametrize("variant", ["subclass", "unrelated", "instance"])
def test_bailing_vl_adapter_keeps_custom_forward(bailing_vl_mlp_class, variant):
    original = _clipped_mlp(bailing_vl_mlp_class)
    if variant == "instance":
        original.forward = MethodType(_other_forward, original)
        _assert_custom_routed_forward_is_kept(_routed_block(bailing_vl_mlp_class, expert=original), original)
        return
    other_type = type(
        "BailingMoeV3MLP",
        (torch.nn.Module if variant == "unrelated" else bailing_vl_mlp_class,),
        {"forward": _other_forward},
    )
    other = other_type.__new__(other_type)
    torch.nn.Module.__init__(other)
    for name in (
        "config",
        "hidden_size",
        "intermediate_size",
        "swiglu_limit",
        "gate_proj",
        "up_proj",
        "down_proj",
        "act_fn",
    ):
        setattr(other, name, getattr(original, name))
    block = _routed_block(bailing_vl_mlp_class, expert=other)
    _assert_custom_routed_forward_is_kept(block, other)


def test_bailing_vl_adapter_keeps_alternate_provider_forward(bailing_vl_mlp_class, monkeypatch):
    provider_name = "alternate_bailing_v3_provider"
    provider = ModuleType(provider_name)
    native_block = type(_routed_block(bailing_vl_mlp_class))
    other_mlp = type(
        "BailingMoeV3MLP",
        (bailing_vl_mlp_class,),
        {"__module__": provider_name, "forward": _other_forward},
    )
    other_block = type("BailingMoeV3SparseMoeBlock", (native_block,), {"__module__": provider_name})
    vars(provider).update(BailingMoeV3MLP=other_mlp, BailingMoeV3SparseMoeBlock=other_block)
    monkeypatch.setitem(sys.modules, provider_name, provider)
    original = _clipped_mlp(other_mlp)
    block = _routed_block(other_mlp, expert=original)
    _assert_custom_routed_forward_is_kept(block, original)


@pytest.mark.parametrize("variant", ["renamed", "varargs", "varkwargs"])
def test_bailing_vl_adapter_keeps_noncanonical_forward_signatures(bailing_vl_mlp_class, monkeypatch, variant):
    # Reuse the native instructions; vary only the Python binding contract.
    # The original gate local is overwritten on entry, so it can also hold
    # the ignored extra args/kwargs without changing the numerical formula.
    native = bailing_vl_mlp_class.forward
    code = native.__code__
    inputs = torch.ones((2, 1), dtype=torch.bfloat16)
    if variant == "renamed":
        code = code.replace(co_varnames=("self", "hidden_states", *code.co_varnames[2:]))
        args, kwargs = (), {"hidden_states": inputs}
    else:
        assert code.co_varnames[:3] == ("self", "x", "gate")
        flag_name = "VARARGS" if variant == "varargs" else "VARKEYWORDS"
        flag = next(flag for flag, name in COMPILER_FLAG_NAMES.items() if name == flag_name)
        code = code.replace(co_flags=code.co_flags | flag)
        args, kwargs = ((inputs, None), {}) if variant == "varargs" else ((), {"x": inputs, "unused": None})
    forward = FunctionType(code, native.__globals__)
    monkeypatch.setattr(bailing_vl_mlp_class, "forward", forward)
    original = _clipped_mlp(bailing_vl_mlp_class)
    block = _routed_block(bailing_vl_mlp_class, expert=original)
    _assert_native_expert_kept(block, original, *args, **kwargs)


@pytest.mark.parametrize(
    "variant",
    [
        "custom-activation",
        "inplace-silu",
        "linear-subclass",
        "mixed-projection-bias",
        "activation-forward",
        "projection-forward",
        "expert-pre-hook",
        "projection-hook",
        "expert-class-call",
        "expert-instance-call",
        "expert-call-impl",
        "expert-compiled-call",
    ],
)
def test_bailing_vl_adapter_keeps_nonstandard_module_calls(bailing_vl_mlp_class, monkeypatch, variant):
    class OtherActivation(torch.nn.Module):
        def forward(self, inputs):
            return inputs + 1

    class OtherLinear(torch.nn.Linear):
        def forward(self, inputs):
            return super().forward(inputs) + 1

    def other_call(self, inputs):
        return inputs + 1

    original = _clipped_mlp(bailing_vl_mlp_class)
    if variant == "custom-activation":
        original.act_fn = OtherActivation()
    elif variant == "inplace-silu":
        original.act_fn = torch.nn.SiLU(inplace=True)
    elif variant == "linear-subclass":
        projection = OtherLinear(1, 16, bias=False, dtype=torch.bfloat16)
        projection.load_state_dict(original.gate_proj.state_dict())
        original.gate_proj = projection
    elif variant == "mixed-projection-bias":
        original.gate_proj.bias = torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    elif variant == "activation-forward":
        original.act_fn.forward = MethodType(other_call, original.act_fn)
    elif variant == "projection-forward":
        original.down_proj.forward = MethodType(other_call, original.down_proj)
    elif variant == "expert-pre-hook":
        original.register_forward_pre_hook(lambda _module, inputs: (inputs[0] + 1,))
    elif variant == "projection-hook":
        original.up_proj.register_forward_hook(lambda _module, _inputs, output: output + 1)
    elif variant == "expert-class-call":
        monkeypatch.setattr(type(original), "__call__", other_call)
    elif variant == "expert-instance-call":
        # Special method lookup ignores this for `original(inputs)`, but an
        # explicit `original.__call__` still observes the instance override.
        original.__call__ = MethodType(other_call, original)
    elif variant == "expert-call-impl":
        original._call_impl = MethodType(other_call, original)
    else:
        assert variant == "expert-compiled-call"
        original._compiled_call_impl = lambda inputs: inputs + 1

    block = _routed_block(bailing_vl_mlp_class, expert=original)
    inputs = torch.ones((2, 1), dtype=torch.bfloat16)
    _assert_native_expert_kept(block, original, inputs)


@pytest.mark.parametrize("variant", ["buffer", "parameter", "child", "state-dict-hook", "load-hook", "extra-state"])
def test_bailing_vl_adapter_keeps_expert_owned_state(bailing_vl_mlp_class, monkeypatch, variant):
    def state_dict_hook(module, state, prefix, local_metadata):
        state[prefix + "native_marker"] = torch.tensor(1)

    original = _clipped_mlp(bailing_vl_mlp_class)
    if variant == "buffer":
        original.register_buffer("native_marker", torch.ones(1))
    elif variant == "parameter":
        original.native_marker = torch.nn.Parameter(torch.ones(1))
    elif variant == "child":
        original.native_marker = torch.nn.Linear(1, 1)
    elif variant == "state-dict-hook":
        original.register_state_dict_post_hook(state_dict_hook)
    elif variant == "load-hook":
        original.register_load_state_dict_post_hook(lambda *_: None)
    else:
        assert variant == "extra-state"
        monkeypatch.setattr(type(original), "get_extra_state", lambda self: 1)

    block = _routed_block(bailing_vl_mlp_class, expert=original)
    inputs = torch.ones((2, 1), dtype=torch.bfloat16)
    _assert_native_expert_kept(block, original, inputs, check_state=True)


@pytest.mark.parametrize(("dtype", "native_value"), [(dtype, native) for dtype, native, _ in _ROUNDING_CASES])
def test_bailing_vl_adapter_keeps_real_shared_expert_native(bailing_vl_mlp_class, dtype, native_value):
    block = _routed_block(bailing_vl_mlp_class)
    original = block.shared_experts = _clipped_mlp(bailing_vl_mlp_class, dtype=dtype)
    inputs = torch.ones((2, 1), dtype=dtype)
    _replace_bailing_v3_vl_swiglu_step_mlps(block)
    assert block.shared_experts is original
    with torch.no_grad():
        eager = block.shared_experts(inputs)
        # The simulator's ordinary SiLU op has no CPU numeric implementation.
        # Use the eager backend for rounding; full-depth checks cover simulator IR.
        compiled = torch.compile(block.shared_experts, backend="eager", fullgraph=True)(inputs)
    for output in (eager, compiled):
        torch.testing.assert_close(output, torch.full_like(inputs, native_value), rtol=0, atol=0)


def test_bailing_vl_adapter_preserves_projection_and_parameter_paths(bailing_vl_mlp_class):
    root = _routed_block(bailing_vl_mlp_class)
    original = root.experts[0]
    unrelated = root.unrelated = _clipped_mlp(bailing_vl_mlp_class)
    original.act_fn.train()  # An explicitly different child mode must survive the replacement.
    state = root.state_dict()
    parameters = dict(root.named_parameters())
    _replace_bailing_v3_vl_swiglu_step_mlps(root)
    adapter = root.experts[0]
    assert isinstance(adapter, BailingV3SwigluStepMLP)
    assert root.unrelated is unrelated
    _replace_bailing_v3_vl_swiglu_step_mlps(root)
    assert root.experts[0] is adapter
    assert adapter.config is original.config and adapter.act_fn is original.act_fn
    assert adapter.training == original.training is False and adapter.act_fn.training
    for name in ("gate_proj", "up_proj", "down_proj"):
        assert getattr(adapter, name) is getattr(original, name)
    for name in ("hidden_size", "intermediate_size", "swiglu_limit"):
        assert getattr(adapter, name) == getattr(original, name)
    assert list(root.state_dict()) == list(state)
    assert [name for name in state if name.startswith("experts.")] == [
        "experts.0.gate_proj.weight",
        "experts.0.up_proj.weight",
        "experts.0.down_proj.weight",
    ]
    assert all(parameter is parameters[name] for name, parameter in root.named_parameters())


@pytest.mark.parametrize(
    ("limit", "hidden_act"),
    [(None, "silu"), (0.0, "silu"), (-4.0, "silu"), (float("nan"), "silu"), (float("inf"), "silu"), (4.0, "gelu")],
)
def test_bailing_vl_adapter_keeps_unsupported_modules_as_is(bailing_vl_mlp_class, limit, hidden_act):
    original = _clipped_mlp(bailing_vl_mlp_class, limit=limit, hidden_act=hidden_act)
    root = _routed_block(bailing_vl_mlp_class, expert=original)
    _replace_bailing_v3_vl_swiglu_step_mlps(root)
    assert root.experts[0] is original


@pytest.mark.parametrize(
    "unsupported_context",
    [
        "unknown-module",
        "missing-module",
        "missing-block-type",
        "missing-mlp-type",
        "non-module-list",
        "module-list-subclass",
        "non-exact-block",
    ],
)
def test_bailing_vl_adapter_fails_closed(bailing_vl_mlp_class, monkeypatch, unsupported_context):
    block = root = _routed_block(bailing_vl_mlp_class)
    original = block.experts[0]
    modeling = sys.modules[bailing_vl_mlp_class.__module__]
    if unsupported_context == "unknown-module":
        root = torch.nn.Sequential(block)
    elif unsupported_context == "missing-module":
        monkeypatch.delitem(sys.modules, modeling.__name__)
    elif unsupported_context == "missing-block-type":
        monkeypatch.delattr(modeling, "BailingMoeV3SparseMoeBlock")
    elif unsupported_context == "missing-mlp-type":
        monkeypatch.delattr(modeling, "BailingMoeV3MLP")
    elif unsupported_context == "non-module-list":
        block.experts = torch.nn.Sequential(original)
    elif unsupported_context == "module-list-subclass":

        class CustomModuleList(torch.nn.ModuleList):
            pass

        block.experts = CustomModuleList([original])
    else:
        # Resolve the real provider from root, but never accept a same-name
        # subclass of its SparseMoeBlock as the owner of a routed list.
        block_type = type(block)
        subclass = type(block_type.__name__, (block_type,), {})
        block = root.other_block = subclass(block.config)
        original = block.experts[0]

    _replace_bailing_v3_vl_swiglu_step_mlps(root)
    assert block.experts[0] is original


@pytest.mark.parametrize(("dtype", "fused_value"), [(dtype, fused) for dtype, _, fused in _ROUNDING_CASES])
@pytest.mark.parametrize("torch_activation", [False, True], ids=["transformers-silu", "torch-silu"])
def test_bailing_vl_adapter_compiles_aligned_low_precision_to_explicit_step(
    bailing_vl_mlp_class, dtype, fused_value, torch_activation
):
    original = _clipped_mlp(bailing_vl_mlp_class, dtype=dtype)
    if torch_activation:
        original.act_fn = torch.nn.SiLU()
    root = _routed_block(bailing_vl_mlp_class, expert=original)
    inputs = torch.ones((2, 1), dtype=dtype)
    with torch.no_grad():
        native = original(inputs)
        _replace_bailing_v3_vl_swiglu_step_mlps(root)
        expert = root.experts[0]
        assert expert is not original
        torch.testing.assert_close(expert(inputs), native, rtol=0, atol=0)
        torch.testing.assert_close(expert(x=inputs), original(x=inputs), rtol=0, atol=0)
        compiled = torch.compile(expert, backend=CompilerBackend(), fullgraph=True)(x=inputs)
    torch.testing.assert_close(compiled, torch.full_like(native, fused_value), rtol=0, atol=0)


@pytest.mark.parametrize(
    "scope,kind,timing",
    [
        (scope, kind, timing)
        for scope in ("global", "activation")
        for kind in ("pre", "post")
        for timing in ("before-adaptation", "after-adaptation", "after-compile-recapture")
    ]
    + [("global-expert", "post", "before-adaptation")],
)
def test_bailing_vl_adapter_preserves_activation_hooks(bailing_vl_mlp_class, monkeypatch, scope, kind, timing):
    torch._dynamo.reset()
    monkeypatch.setattr(config.compilation.fusion_patterns, "enable_swiglu", True)
    monkeypatch.setattr(config.compilation.passes, "enable_merge_linear", True)
    original = _clipped_mlp(bailing_vl_mlp_class)
    root = _routed_block(bailing_vl_mlp_class, expert=original)
    activation = original.act_fn
    target = original if scope == "global-expert" else activation
    inputs = torch.ones((2, 1), dtype=torch.bfloat16)

    def before(module, args):
        return (torch.zeros_like(args[0]),) if module is target else None

    def after(module, _args, output):
        return torch.zeros_like(output) if module is target else None

    def install():
        if scope != "activation":
            registry = torch.nn.modules.module
            return (
                registry.register_module_forward_pre_hook(before)
                if kind == "pre"
                else registry.register_module_forward_hook(after)
            )
        return (
            activation.register_forward_pre_hook(before) if kind == "pre" else activation.register_forward_hook(after)
        )

    handle = None
    try:
        if timing == "before-adaptation":
            handle = install()
        _replace_bailing_v3_vl_swiglu_step_mlps(root)
        expert = root.experts[0]
        if scope == "global-expert":
            assert expert is original
        # The cost-model backend may replace arithmetic with shape-only ops.
        compiled = torch.compile(expert, backend="eager", fullgraph=True)
        with torch.no_grad():
            if timing == "after-compile-recapture":
                torch.testing.assert_close(compiled(inputs), torch.full_like(inputs, -8.125), rtol=0, atol=0)
            if handle is None:
                handle = install()
            if timing == "after-compile-recapture":
                # Native PyTorch also skips empty-hook guards by default.
                # Explicitly recapture after changing callback registration.
                torch._dynamo.reset()
            expected = original(inputs)
            torch.testing.assert_close(expected, torch.zeros_like(inputs), rtol=0, atol=0)
            torch.testing.assert_close(expert(inputs), expected, rtol=0, atol=0)
            torch.testing.assert_close(compiled(inputs), expected, rtol=0, atol=0)
            handle.remove()
            handle = None
            restored = original(inputs) if expert is original else torch.full_like(inputs, -8.125)
            torch.testing.assert_close(compiled(inputs), restored, rtol=0, atol=0)
    finally:
        if handle is not None:
            handle.remove()
        torch._dynamo.reset()


@pytest.mark.parametrize("fallback", ["fusion-disabled", "merge-disabled", "unaligned", "fp32"])
def test_bailing_vl_adapter_compiles_unsupported_paths_to_native(bailing_vl_mlp_class, monkeypatch, fallback):
    dtype = torch.float32 if fallback == "fp32" else torch.bfloat16
    native = _clipped_mlp(bailing_vl_mlp_class, dtype=dtype)
    root = _routed_block(bailing_vl_mlp_class, expert=native)
    inputs = torch.ones((2, 1), dtype=dtype)
    if fallback == "fusion-disabled":
        monkeypatch.setattr(config.compilation.fusion_patterns, "enable_swiglu", False)
    if fallback == "merge-disabled":
        monkeypatch.setattr(config.compilation.passes, "enable_merge_linear", False)
    captured = []

    def backend(gm, _):
        captured.append(gm)
        return gm

    with torch.no_grad():
        _replace_bailing_v3_vl_swiglu_step_mlps(root)
        expert = root.experts[0]
        if fallback == "unaligned":
            # The real TP pass replaces projections after installation. The
            # old config width stays aligned but the live projection width does not.
            native = _clipped_mlp(bailing_vl_mlp_class, dtype=dtype, width=15)
            native.down_proj.weight[0, 0] = 2
            for name in ("gate_proj", "up_proj", "down_proj"):
                setattr(expert, name, getattr(native, name))
        expected = native(inputs)
        actual = torch.compile(expert, backend=backend, fullgraph=True)(inputs)
    assert len(captured) == 1
    graph = captured[0]
    step = torch.ops.tensor_cast.swiglu_step
    assert not _calls(graph, step) and not _calls(graph, step.default)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("token_splits", [(1, 3), (0, 1, 0, 3, 0)], ids=["unequal", "zero-token-experts"])
def test_clipped_expert_activation_is_batched_between_two_grouped_matmuls(token_splits):
    class NumericalGroupedMatmul(torch.fx.Interpreter):
        def call_function(self, target, args, kwargs):
            if target == torch.ops.tensor_cast.grouped_matmul.default:
                xs, weights, biases = args
                assert all(bias is None for bias in biases)
                return torch.cat([x @ w for x, w in zip(xs, weights, strict=True)])
            return super().call_function(target, args, kwargs)

    inputs = _expert_inputs()
    gm = _expert_graph(inputs, token_splits=token_splits)
    # Reuse the same graph to check both fusion structure and numerical pairing.
    generator = torch.Generator().manual_seed(1055)
    cpu_inputs = tuple(torch.randn(value.shape, generator=generator) for value in inputs)
    expected_output = gm(*cpu_inputs)
    CompilerBackend().apply_freezing_passes(gm, inputs)

    expected = [
        "tensor_cast.grouped_matmul.default",
        "tensor_cast.swiglu_step.default",
        "tensor_cast.grouped_matmul.default",
    ]
    actual = [
        target
        for node in gm.graph.nodes
        if node.op == "call_function"
        and (target := str(node.target)).startswith(("tensor_cast.grouped_matmul", "tensor_cast.swiglu_step"))
    ]
    assert actual == expected, str(gm.graph)
    first, second = _calls(gm, torch.ops.tensor_cast.grouped_matmul.default)
    _, first_0, first_1, second_0, second_1 = list(gm.graph.find_nodes(op="placeholder"))
    assert list(first.args[1]) == [first_0, first_1]
    assert list(second.args[1]) == [second_0, second_1]
    clip = _calls(gm, torch.ops.tensor_cast.swiglu_step.default)[0]
    assert clip.args[2] == 4.0
    assert all(arg.target == operator.getitem and arg.args[0].args[0] is first for arg in clip.args[:2])
    chunks = list(second.args[0])
    assert chunks[0].args[0] is chunks[1].args[0]
    assert chunks[0].args[0].args[:2] == (clip, list(token_splits))
    assert [chunk.args[1] for chunk in chunks] == [index for index, size in enumerate(token_splits) if size]
    assert not _calls(gm, torch.ops.aten.clamp.default)
    assert not _calls(gm, torch.ops.aten.silu.default)
    assert gm(*inputs).shape == (4, 2)
    # TensorCast grouped matmul is Meta-only; evaluate that node's documented
    # per-expert operation with ordinary CPU matmul for numerical graph parity.
    torch.testing.assert_close(NumericalGroupedMatmul(gm).run(*cpu_inputs), expected_output, rtol=0, atol=0)


@pytest.mark.parametrize("limit", [2.3, 4.0, 5.0, 7.0])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_swiglu_step_fp32_contract_on_noncontiguous_inputs(dtype, limit):
    gate = torch.tensor([[limit, -3, 0], [20, 1.625, -0.75]], dtype=dtype).T
    up = torch.tensor([[15, -20, 2], [-15, 1.25, 0.625]], dtype=dtype).T
    assert not gate.is_contiguous() and not up.is_contiguous()
    fused = torch.ops.tensor_cast.swiglu_step.default(gate, up, limit)
    g = gate.float()
    expected = ((g * g.sigmoid()).clamp(max=limit) * up.float().clamp(-limit, limit)).to(dtype)
    torch.testing.assert_close(fused, expected)
    assert fused.dtype == dtype and fused.shape == gate.shape and fused.is_contiguous()
    wrong_order = torch.nn.functional.silu(g.clamp(max=limit)) * up.float().clamp(-limit, limit)
    assert not torch.allclose(fused.float(), wrong_order)
    props = OpInvokeInfo(torch.ops.tensor_cast.swiglu_step.default, (gate, up, limit), {}, fused).get_perf_properties()
    assert props.memory_read_bytes == 2 * gate.numel() * gate.element_size()
    assert props.memory_write_bytes == gate.numel() * gate.element_size()
    assert props.memory_readwrite_bytes == 0
    assert props.compute_ops == {torch.float32: OpInvokeInfo.ComputeOps(gp_ops=gate.numel() * (6 + 3 + 1))}


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_swiglu_step_zero_rows(device):
    gate = torch.empty((0, 3), dtype=torch.bfloat16, device=device)
    result = torch.ops.tensor_cast.swiglu_step.default(gate, gate, 2.3)
    assert result.shape == gate.shape and result.dtype == gate.dtype and result.device == gate.device


@pytest.mark.parametrize("limit", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
def test_swiglu_step_rejects_invalid_limits(limit):
    x = torch.empty((2, 3))
    with pytest.raises(ValueError, match="finite and strictly positive"):
        torch.ops.tensor_cast.swiglu_step.default(x, x, limit)


def test_swiglu_step_rejects_mismatched_inputs_and_unsupported_dtype():
    op = torch.ops.tensor_cast.swiglu_step.default
    x = torch.empty((2, 3))
    with pytest.raises(RuntimeError, match="Shape mismatch"):
        op(x, x[:1], 4.0)
    with pytest.raises(RuntimeError, match="requires matching"):
        op(x, x.half(), 4.0)
    with pytest.raises(RuntimeError, match="requires matching"):
        op(x.double(), x.double(), 4.0)


@pytest.mark.parametrize(
    ("limits", "expected_limits", "ordinary_gmm_swiglu"),
    [((4.0, 5.0), [4.0, 5.0], 0), ((4.0, None), [4.0], 0), ((None, None), [], 1)],
)
def test_expert_sinking_keeps_different_limits_and_unclipped_experts(limits, expected_limits, ordinary_gmm_swiglu):
    inputs = _expert_inputs()
    gm = _expert_graph(inputs, limits=limits)
    CompilerBackend().apply_freezing_passes(gm, inputs)
    assert [node.args[2] for node in _calls(gm, torch.ops.tensor_cast.swiglu_step.default)] == expected_limits
    assert len(_calls(gm, torch.ops.tensor_cast.grouped_matmul_swiglu.default)) == ordinary_gmm_swiglu
    assert gm(*inputs).shape == (4, 2)


@pytest.mark.parametrize("step_first", [False, True])
def test_split_sinking_keeps_step_and_pre_activation_clamp_distinct(step_first):
    step = torch.ops.tensor_cast.swiglu_step.default
    clamped = torch.ops.tensor_cast.clamped_swiglu.default
    activations = (step, clamped) if step_first else (clamped, step)

    def kernel(gate, up):
        gates, ups = gate.split([2, 2]), up.split([2, 2])
        return torch.cat([activation(gates[i], ups[i], 4.0) for i, activation in enumerate(activations)])

    gate = torch.arange(16, dtype=torch.float32).reshape(4, 4) - 5
    up = gate.flip((0, 1)) * 0.5
    gm = make_fx(kernel)(gate, up)
    expected = gm(gate, up)
    SinkSplitPass()(gm)
    assert len(_calls(gm, step)) == len(_calls(gm, clamped)) == 1
    torch.testing.assert_close(gm(gate, up), expected)


@pytest.mark.parametrize(
    ("pair", "split_dim", "keyword_dim", "expected_count"),
    [((0, 1), 0, False, 1), ((1, 0), 0, False, 2), ((0, 1), 1, False, 2), ((0, 1), 0, True, 2)],
)
def test_split_sinking_rejects_permuted_or_noncanonical_token_partitions(pair, split_dim, keyword_dim, expected_count):
    def kernel(gate, up):
        gates = gate.split([2, 2], split_dim)
        ups = up.split([2, 2], split_dim)
        return torch.cat([torch.ops.tensor_cast.swiglu_step(gates[i], ups[j], 4.0) for i, j in enumerate(pair)])

    gate = torch.arange(16, dtype=torch.float32).reshape(4, 4) - 5
    up = gate.flip((0, 1)) * 0.5
    gm = make_fx(kernel)(gate, up)
    if keyword_dim:
        for split in _calls(gm, torch.ops.aten.split_with_sizes.default):
            split.args = split.args[:2]
            split.kwargs = {"dim": split_dim}
        gm.recompile()
    expected = gm(gate, up)
    SinkSplitPass()(gm)
    assert len(_calls(gm, torch.ops.tensor_cast.swiglu_step.default)) == expected_count
    torch.testing.assert_close(gm(gate, up), expected)


@pytest.mark.parametrize(
    ("splits", "selected", "reverse_users", "expected_count"),
    [
        ((0, 1, 0, 3), (1, 3), True, 1),
        ((0, 1, 0, 3), (0, 1, 2, 3), False, 4),
        ((1, 1, 2), (0, 2), False, 2),
    ],
    ids=["omitted-empty-reversed-users", "explicit-empty", "omitted-nonempty"],
)
def test_split_sinking_preserves_sparse_partition_indices(splits, selected, reverse_users, expected_count):
    def kernel(gate, up):
        gates, ups = gate.split(splits, 0), up.split(splits, 0)
        return torch.cat([torch.ops.tensor_cast.swiglu_step(gates[index], ups[index], 4.0) for index in selected])

    gate = torch.arange(16, dtype=torch.float32).reshape(4, 4) - 5
    up = gate.flip((0, 1)) * 0.5
    gm = make_fx(kernel)(gate, up)
    gm.graph.eliminate_dead_code()
    if reverse_users:
        for split in _calls(gm, torch.ops.aten.split_with_sizes.default):
            # Recreate split users in reverse expert order, independently of
            # the logical split index and concatenation order.
            original_users = sorted(split.users, key=lambda node: node.args[1], reverse=True)
            for old in original_users:
                with gm.graph.inserting_after(split):
                    new = gm.graph.call_function(operator.getitem, old.args)
                new.meta = dict(old.meta)
                old.replace_all_uses_with(new)
                gm.graph.erase_node(old)
            assert list(split.users) == sorted(split.users, key=lambda node: node.args[1], reverse=True)
    gm.recompile()
    expected = gm(gate, up)
    SinkSplitPass()(gm)
    assert len(_calls(gm, torch.ops.tensor_cast.swiglu_step.default)) == expected_count
    torch.testing.assert_close(gm(gate, up), expected)
