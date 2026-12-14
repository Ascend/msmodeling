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

"""CPU checks for the base FSDP2 ledger and the Qwen Dense reference CLI."""

import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from cli.main import main as cli_main
from cli.training.memory_estimate import main
from train_cast.drivers import native
from train_cast.drivers.fsdp2 import FSDP2Semantics
from train_cast.tracker import TrackingMode

CONFIG = Path(__file__).parents[2] / "assets" / "model_config" / "qwen3_5_6l"


def test_fsdp2_shards_along_dimension_zero_per_parameter():
    mode = TrackingMode()
    fsdp = FSDP2Semantics(mode, world_size=4)
    model = torch.nn.Linear(7, 5, bias=False)
    ledger = fsdp.attach(model)
    assert fsdp.group_param_bytes(0, 4) == 28
    assert fsdp.group_grad_bytes(0, 4) == 28
    group = ledger.groups[0]
    param = group.params[0]
    assert param.rank_local_param_bytes(4) == 28
    assert param.rank_padding_elements(4, 2) == 7
    assert param.rank_valid_elements(4, 3) == 0
    assert fsdp.group_padded_full_bytes(0, 4) == 112
    assert fsdp.group_member_temp_bytes(0, 4, 0) == 28
    assert group.total_static_bytes() == 112
    assert ledger.totals() == {
        "world_size": 4,
        "num_groups": 1,
        "sharded_params_bytes": 28,
        "sharded_grads_bytes": 28,
        "optimizer_states_bytes": 56,
    }
    ranks = fsdp.rank_local_view([0, 2, 3], 4)
    assert [row["optimizer_state_bytes_total"] for row in ranks] == [56, 28, 0]
    assert [row["grad_backing_bytes_total"] for row in ranks] == [28, 28, 28]


def test_fsdp2_records_reached_grads_before_releasing_full_references():
    mode = TrackingMode()
    fsdp = FSDP2Semantics(mode, world_size=2, reference_rank=1, source_dtype_bytes=4)
    model = torch.nn.Linear(2, 3, bias=False)
    group = fsdp.attach(model).groups[0]
    model.weight.grad = torch.ones_like(model.weight)
    full_grad = model.weight.grad
    fsdp.release_group_full_grads(group)
    assert model.weight.grad is None
    torch.testing.assert_close(full_grad, torch.ones_like(model.weight))
    assert fsdp.member_actual_grad_bytes(0, 0) == 8
    # codex §26 (review zhenghaojie, !1274): the [3,2] member's rank-1 padded
    # backing is 16 B fp32 (source), never 8 B bf16 (compute) -- the RS output
    # casts back to the parameter's original dtype.
    assert fsdp.reached_grad_bytes(0, 2) == 16
    model.weight.grad = full_grad
    fsdp.record_backward_reduce(group)
    assert fsdp.reached_optimizer_bytes(2) == 16


def test_fsdp2_kept_gradient_is_whole_and_accumulates_in_place():
    model = torch.nn.Linear(2, 3, bias=False)
    mode = TrackingMode()
    fsdp = FSDP2Semantics(mode, world_size=2, source_dtype_bytes=4, no_shard_param_ids={id(model.weight)})
    ledger = fsdp.attach(model)
    for _ in range(2):
        model(torch.ones(1, 2)).sum().backward()
    grads = [event.size_bytes for event in mode.alloc_events if event.op == "fsdp2.kept_grad"]
    assert grads == [24]
    assert ledger.totals()["sharded_grads_bytes"] == 0
    torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, 2))


def test_memory_estimate_rejects_unsupported_config(tmp_path, capsys):
    (tmp_path / "config.json").write_text('{"model_type": "unsupported"}', encoding="utf-8")
    assert main([str(tmp_path)]) == 1
    assert "supports Qwen3.5 Dense" in capsys.readouterr().err


def test_memory_estimate_help(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "--text-tokens" in capsys.readouterr().out


class TinyDense(torch.nn.Module):
    """Small text model with layer and root parameters for the FSDP2 hooks."""

    built_with_dtype = None

    def __init__(self, config):
        super().__init__()
        vocab_size = config.text_config.vocab_size
        self.embed = torch.nn.Embedding(vocab_size, 7)
        self.layers = torch.nn.ModuleList(torch.nn.Linear(7, 7) for _ in range(3))
        self.lm_head = torch.nn.Linear(7, vocab_size, bias=False)

    @classmethod
    def _from_config(cls, config, dtype=None, **kwargs):
        # Mirrors the PreTrainedModel classmethod contract the driver uses
        # (review: minghang_c, !1274): build with the requested compute
        # dtype so the accounting and the execution share one precision.
        default = torch.get_default_dtype()
        torch.set_default_dtype(dtype if dtype is not None else default)
        try:
            model = cls(config)
        finally:
            torch.set_default_dtype(default)
        cls.built_with_dtype = model.lm_head.weight.dtype
        return model

    def forward(self, input_ids, position_ids):
        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = layer(hidden).relu()
        return SimpleNamespace(logits=self.lm_head(hidden))


@pytest.mark.parametrize("text_tokens", [8, 48, 65])
def test_training_cli_captures_dense_step_without_torchturbo(monkeypatch, tmp_path, text_tokens):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    config = SimpleNamespace(
        text_config=SimpleNamespace(max_position_embeddings=128, dtype=torch.float32, vocab_size=17),
    )
    monkeypatch.setattr(native, "_load_qwen", lambda _path: (config, TinyDense))
    outfile = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "msmodeling",
            "training",
            "memory-estimate",
            str(model_dir),
            "--world-size",
            "4",
            "--text-tokens",
            str(text_tokens),
            "--capacity-budget",
            "1",
            "--output-json",
            str(outfile),
        ],
    )

    assert cli_main() == 0
    report = json.loads(outfile.read_text(encoding="utf-8"))
    assert report["logits_shape"] == [1, text_tokens, 17]
    assert report["world_size"] == 4
    assert report["accounting"]["capture_scope"] == "after_backward"
    view = report["device_view"]
    metrics = view["metrics"]
    logical = metrics["logical_live"]["peak_bytes"]
    assert metrics["allocator_reserved"]["peak_bytes"] >= metrics["allocator_allocated"]["peak_bytes"] >= logical > 0
    assert logical == sum(view["composition_at_logical_peak"].values())
    assert view["live_at_capture_end"]["closes"]
    # Root embedding + head each shard five rows, and each layer shards
    # two weight rows and two bias elements. Resident Adam has two moments.
    shard_elements = 2 * 5 * 7 + 3 * (2 * 7 + 2)
    assert view["live_at_capture_end"]["resident_bytes"] == shard_elements * 4 * 3
    assert report["capacity_replay"]["budget_bytes"] == 2**30
    assert report["capacity_replay"]["verdict"] == "feasible"


def test_qwen_dense_cli_writes_three_peak_metrics(tmp_path):
    pytest.importorskip("torchturbo.models.qwen3_5.model")
    outfile = tmp_path / "report.json"
    result = main(
        [
            str(CONFIG),
            "--world-size",
            "16",
            "--text-tokens",
            "64",
            "--capacity-budget",
            "64",
            "--output-json",
            str(outfile),
        ]
    )
    assert result == 0
    report = json.loads(outfile.read_text(encoding="utf-8"))
    assert report["logits_shape"] == [1, 64, 248320]
    view = report["device_view"]
    metrics = view["metrics"]
    assert metrics["allocator_reserved"]["peak_bytes"] >= metrics["allocator_allocated"]["peak_bytes"]
    assert metrics["logical_live"]["peak_bytes"] == sum(view["composition_at_logical_peak"].values())
    assert view["live_at_capture_end"]["closes"]
    assert report["capacity_replay"]["verdict"] == "feasible"


@pytest.fixture
def torchturbo_contract(monkeypatch):
    """Supply the optional dependency's boundary; execute our actual CPU ops."""

    class OpImpl:
        spec = None

        @classmethod
        def op_spec(cls):
            return cls.spec

    def register_op(**options):
        def register(implementation):
            implementation.spec = SimpleNamespace(**options)
            return implementation

        return register

    qwen = "torchturbo.models.qwen3_5"
    config = SimpleNamespace(text_config=SimpleNamespace())
    model_class = Mock()
    from_pretrained = Mock(return_value=config)
    reference = Mock(return_value="reference result")
    dispatcher = SimpleNamespace(_impl_classes={}, _unresolved_ops={"causal_conv1d": True, "gated_delta_rule": True})
    dependencies = {
        f"{qwen}.configuration_qwen3_5": SimpleNamespace(
            Qwen3_5Config=SimpleNamespace(from_pretrained=from_pretrained),
        ),
        f"{qwen}.model": SimpleNamespace(TurboQwen3_5ForConditionalGeneration=model_class),
        f"{qwen}.modeling_qwen3_5": SimpleNamespace(torch_chunk_gated_delta_rule=reference),
        "torchturbo.ops.base": SimpleNamespace(
            OpImpl=OpImpl, OpImplKind=SimpleNamespace(NATIVE="native"), OpPolicy=SimpleNamespace(AUTO="auto")
        ),
        "torchturbo.ops.registry": SimpleNamespace(register_op=register_op),
        "torchturbo.ops.ops": SimpleNamespace(get_or_create_ops=lambda **_: dispatcher),
        "torchturbo.runtime": SimpleNamespace(get_device_runtime=lambda: "cpu"),
    }
    for module_name, dependency in dependencies.items():
        monkeypatch.setitem(sys.modules, module_name, dependency)

    # Isolate the adapter loaded with the contract double from any other
    # test that imports it using the installed TorchTurbo implementation.
    name = "train_cast.drivers.qwen_ops_fallback"
    spec = spec_from_file_location(name, Path(native.__file__).with_name("qwen_ops_fallback.py"))
    adapter = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, adapter)
    spec.loader.exec_module(adapter)
    return SimpleNamespace(adapter=adapter, dispatcher=dispatcher, reference=reference, loader=from_pretrained)


def test_qwen_loader_installs_fallbacks_and_selects_eager_attention(torchturbo_contract):
    contract = torchturbo_contract
    config, model_class = native._load_qwen(CONFIG / "config.json")
    contract.loader.assert_called_once_with(CONFIG, local_files_only=True)
    assert config._attn_implementation == config.text_config._attn_implementation == "eager"
    assert model_class is sys.modules["torchturbo.models.qwen3_5.model"].TurboQwen3_5ForConditionalGeneration
    assert contract.dispatcher._impl_classes == {
        "torch_causal_conv1d": contract.adapter.TorchCausalConv1d,
        "torch_chunk_gated_delta_rule": contract.adapter.TorchChunkGatedDeltaRule,
    }
    assert contract.dispatcher._unresolved_ops == {}


def test_qwen_short_conv_is_left_padded_and_depthwise(torchturbo_contract):
    op = torchturbo_contract.adapter.TorchCausalConv1d()
    assert op.available()
    x = torch.tensor([[[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]])
    weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    expected = torch.tensor([[[2.0, 16.0], [5.0, 32.0], [8.0, 39.0]]])
    output, final_state = op(x, weight)
    torch.testing.assert_close(output, expected)
    assert final_state is None
    with pytest.raises(NotImplementedError, match="varlen"):
        op(x, weight, cu_seqlens=torch.tensor([0, 3]))


def test_qwen_gated_delta_fallback_forwards_reference_options(torchturbo_contract):
    contract = torchturbo_contract
    op = contract.adapter.TorchChunkGatedDeltaRule()
    assert op.available()
    result = op(
        query="q",
        key="k",
        value="v",
        g="g",
        beta="beta",
        chunk_size=8,
        output_final_state=True,
        packed_params=None,
        save_backward_intermediates=True,
    )
    assert result == "reference result"
    contract.reference.assert_called_once_with("q", "k", "v", "g", "beta", chunk_size=8, output_final_state=True)

    with pytest.raises(NotImplementedError, match="varlen"):
        op(packed_params=object())


def test_dense_step_builds_model_with_compute_dtype_and_keeps_process_default(monkeypatch, tmp_path):
    """review minghang_c, !1274 (compute dtype): the driver must build the
    model with the config's source dtype as the COMPUTE dtype (the bare
    constructor left unspecified-dtype layers such as lm_head on the
    process default) while the process default dtype stays untouched.
    """
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    config = SimpleNamespace(
        text_config=SimpleNamespace(max_position_embeddings=128, dtype=torch.float32, vocab_size=17),
    )
    monkeypatch.setattr(native, "_load_qwen", lambda _path: (config, TinyDense))
    default_before = torch.get_default_dtype()
    result = native.run_training_step(model_dir, world_size=4, text_tokens=8)
    assert result["logits_shape"] == (1, 8, 17)
    assert TinyDense.built_with_dtype is torch.float32
    assert torch.get_default_dtype() == default_before


def test_causal_eager_attention_patch_injects_causal_mask_and_restores(monkeypatch):
    """review minghang_c, !1274 (causal mask): the eager full-attention
    patch passes an ADDITIVE causal mask (0 on and below the diagonal,
    -inf strictly above) shaped [1, 1, T, T] in the query's dtype, and
    restores the reference module's function afterwards. Runs against the
    installed TorchTurbo module (skipped where the optional dependency is
    absent -- the capture-level check below covers the same contract).
    """
    modeling = pytest.importorskip("torchturbo.models.qwen3_5.modeling_qwen3_5")
    received = []

    def fake_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        received.append(attention_mask)
        return "output", "weights"

    monkeypatch.setattr(modeling, "eager_attention_forward", fake_eager)

    restore = native._causal_eager_attention_patch()
    try:
        # A REAL query (outside any fake mode): the mask carries values we
        # can assert -- zeros on the causal band, -inf strictly above.
        query = torch.zeros(1, 8, 4, 16, dtype=torch.bfloat16)
        out = modeling.eager_attention_forward(object(), query, "k", "v", None, 0.125)
        assert out == ("output", "weights")
        mask = received[0]
        assert mask.shape == (1, 1, 4, 4)
        assert mask.dtype is torch.bfloat16
        assert mask[0, 0, 0, 0] == 0  # attends to itself
        assert mask[0, 0, 3, 0] == 0  # attends to the past
        assert mask[0, 0, 0, 3] == float("-inf")  # future is blocked
        assert mask[0, 0, 2, 2] == 0  # the diagonal itself is open
    finally:
        restore()
    assert modeling.eager_attention_forward is fake_eager
    assert received[1:] == []


def test_qwen_dense_causal_mask_request_enters_capture():
    """review minghang_c, !1274 (causal mask): with the fixed TorchTurbo
    the [1, 1, T, T] causal mask and the [B, H, T, T] masked scores must
    appear as FakeTensor allocation requests in the capture. The mask is
    built inside the mode, so a long sequence never materializes the
    quadratic CPU tensor (the 512-token variant would hold 24 x 512 x 512
    x 2 B of real scores alone if it did).
    """
    pytest.importorskip("torchturbo.models.qwen3_5.model")
    native._ensure_ops_dispatcher()
    from torchturbo.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from torchturbo.models.qwen3_5.model import TurboQwen3_5ForConditionalGeneration

    for text_tokens in (64, 512):
        config = Qwen3_5Config.from_pretrained(CONFIG, local_files_only=True)
        config._attn_implementation = "eager"
        config.text_config._attn_implementation = "eager"
        mode = TrackingMode()
        mode.cache_enabled = False
        restore = native._causal_eager_attention_patch()
        try:
            with torch.device("cpu"), mode:
                with mode.phase_as("forward"):
                    model = TurboQwen3_5ForConditionalGeneration._from_config(config, dtype=torch.bfloat16)
                    input_ids = torch.full((1, text_tokens), 5, dtype=torch.long)
                    position_ids = torch.arange(text_tokens, dtype=torch.long).unsqueeze(0)
                    model(input_ids=input_ids, position_ids=position_ids)
        finally:
            restore()
        shapes = {tuple(event.shape) for event in mode.alloc_events}
        assert (1, 1, text_tokens, text_tokens) in shapes, "causal mask request missing from the capture"
        assert (1, 24, text_tokens, text_tokens) in shapes, "masked score request missing from the capture"
        assert mode.current_bytes > 0
