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

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from parameterized import parameterized
from tensor_cast.core.input_generator import RequestInfo, generate_inputs_varlen
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.layers.deepseek_v4 import HyperConnectedMultiTokenPredictorLayer
from tensor_cast.layers.mtp import (
    BailingV3MultiTokenPredictorLayer,
    HcStreamMultiTokenPredictorLayer,
    MtpWrapper,
    MultiTokenPredictorLayer,
    Qwen4ExpMultiTokenPredictorLayer,
    _build_position_embeddings,
    _find_text_rotary_emb,
    _resolve_mtp_layer_cls,
    _rotary_emb_accepts_dtype,
)
from tensor_cast.layers.sampler import SamplingMetadata
from tensor_cast.model_config import MtpConfig
from tensor_cast.patch_torch import patch_torch
from tensor_cast.transformers.custom_model_registry import get_mtp_block_module_name
from tensor_cast.transformers.model import CausalLmWrapper

from .test_common import (
    create_attn_metadata_and_kv_cache,
    create_mla_metadata_and_kv_cache,
    get_cached_build_model,
    has_submodule_with_cls_name,
)

# Core MTP configuration assertions were moved to the unified entry in test_layers.py.


class TestResolveMtpLayerCls(unittest.TestCase):
    def test_v3_style_returns_base_layer(self):
        # Real namespaces, not MagicMock: auto-generated mock
        # attributes would poison the hc_mult fallback chain
        # (int(mock) == 0).
        hf_config = SimpleNamespace(hc_mult=1)
        mtp_block = SimpleNamespace(hc_mult=None)
        assert _resolve_mtp_layer_cls(hf_config, mtp_block) is MultiTokenPredictorLayer

    def test_v4_hc_mult_returns_hyper_connected_layer(self):
        mtp_block = SimpleNamespace(hc_mult=4)
        assert _resolve_mtp_layer_cls(SimpleNamespace(), mtp_block) is HyperConnectedMultiTokenPredictorLayer

    def test_block_with_own_hc_sublayers_returns_hc_stream_layer(self):
        class _HcSublayer(torch.nn.Module):
            def __init__(self, mult):
                super().__init__()
                self.hc_mult = mult

        class _Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attn_hc = _HcSublayer(4)
                self.ffn_hc = _HcSublayer(4)

        mtp_block = _Block()
        assert _resolve_mtp_layer_cls(MagicMock(hc_mult=4), mtp_block) is HcStreamMultiTokenPredictorLayer

    def test_hc_stream_layer_expands_entry_and_reduces_exit(self):
        class _HcSublayer(torch.nn.Module):
            def __init__(self, mult):
                super().__init__()
                self.hc_mult = mult

        class _Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attn_hc = _HcSublayer(4)
                self.ffn_hc = _HcSublayer(4)
                self.seen_shape = None

            def forward(self, hidden_states, **kwargs):
                self.seen_shape = tuple(hidden_states.shape)
                return hidden_states

        block = _Block()
        hf_config = SimpleNamespace(hidden_size=8, rms_norm_eps=1e-5)
        layer = HcStreamMultiTokenPredictorLayer(hf_config, block)
        assert layer.hc_mult == 4

        hidden_states = torch.randn(2, 3, 8)
        output = layer(hidden_states, torch.zeros(2, 3, dtype=torch.long), hidden_states)

        # Block receives HC-expanded streams; the layer returns the
        # parameter-free mhc_head reduction back to [B, S, D].
        assert block.seen_shape == (2, 3, 4, 8)
        assert tuple(output.shape) == (2, 3, 8)

    def test_hc_stream_layer_falls_back_to_block_and_config_mult(self):
        # HC submodules without an exposed hc_mult must not silently
        # degrade the layer's mult: the fallback chain mirrors
        # _resolve_mtp_layer_cls (block attrs, then HF config).
        class _Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attn_hc = torch.nn.Module()
                self.ffn_hc = torch.nn.Module()
                self.hc_mult = None

        hf_config = SimpleNamespace(hidden_size=8, rms_norm_eps=1e-5, hc_mult=4)

        assert HcStreamMultiTokenPredictorLayer(hf_config, _Block()).hc_mult == 4

    def test_resolve_routes_on_submodule_mult_when_block_and_config_lack_it(self):
        # A model may declare the multiplier only on its HC
        # submodules: the routing decision must read the same
        # source chain as HcStreamMultiTokenPredictorLayer.__init__
        # (PR !1000 review), otherwise the block is routed to the
        # base layer and receives unexpanded [B,S,D] streams.
        class _HcSublayer(torch.nn.Module):
            def __init__(self, mult):
                super().__init__()
                self.hc_mult = mult

        class _Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attn_hc = _HcSublayer(4)
                self.ffn_hc = _HcSublayer(1)

        mtp_block = _Block()
        assert _resolve_mtp_layer_cls(SimpleNamespace(), mtp_block) is HcStreamMultiTokenPredictorLayer
        # The routed layer reports the same mult it routed on.
        layer = HcStreamMultiTokenPredictorLayer(SimpleNamespace(hidden_size=8, rms_norm_eps=1e-5), mtp_block)
        assert layer.hc_mult == 4

    def test_qwen4_hc_count_routes_to_qwen4_exp_layer(self):
        # qwen4_exp MTP blocks expose the flattened HC stream count on their
        # attn_hyper_connection mixer; hc_count > 1 requires the dedicated
        # layer that expands/reduces [B,S,hc*D] bundles.
        pytest.importorskip("transformers", minversion="5.16")
        pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
        mtp_block = SimpleNamespace(attn_hyper_connection=SimpleNamespace(hc_count=4))
        assert _resolve_mtp_layer_cls(SimpleNamespace(), mtp_block) is Qwen4ExpMultiTokenPredictorLayer

        plain_block = SimpleNamespace(attn_hyper_connection=SimpleNamespace(hc_count=1))
        assert _resolve_mtp_layer_cls(SimpleNamespace(), plain_block) is MultiTokenPredictorLayer


class TestQwen4ExpMultiTokenPredictorLayer(unittest.TestCase):
    def _make_layer(self, block):
        pytest.importorskip("transformers", minversion="5.16")
        pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
        hf_config = SimpleNamespace(
            hidden_size=8,
            rms_norm_eps=1e-5,
            hc_count=4,
            hc_lowrank=2,
        )
        return Qwen4ExpMultiTokenPredictorLayer(hf_config, block)

    def test_expands_streams_and_reduces_with_hc_mixer(self):
        class _Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.seen_shape = None

            def forward(self, hidden_states, **kwargs):
                self.seen_shape = tuple(hidden_states.shape)
                return hidden_states

        block = _Block()
        layer = self._make_layer(block)
        assert layer.hc_count == 4

        hidden_states = torch.randn(2, 3, 8)
        output = layer(hidden_states, torch.zeros(2, 3, dtype=torch.long), hidden_states)

        # The block consumes the flattened HC stream bundle
        # [B, S, hc_count * D]; the layer reduces it back to [B, S, D]
        # with its own hyper_connection_mixer.
        assert block.seen_shape == (2, 3, 32)
        assert tuple(output.shape) == (2, 3, 8)

    def test_unwraps_tuple_block_output(self):
        class _Block(torch.nn.Module):
            def forward(self, hidden_states, **kwargs):
                return (hidden_states, None)

        layer = self._make_layer(_Block())
        hidden_states = torch.randn(1, 2, 8)
        output = layer(hidden_states, torch.zeros(1, 2, dtype=torch.long), hidden_states)

        assert tuple(output.shape) == (1, 2, 8)


class TestRotaryEmbeddingSignature(unittest.TestCase):
    def test_two_argument_rotary_embedding_does_not_accept_dtype(self):
        class RotaryEmbedding(torch.nn.Module):
            def forward(self, hidden_states, position_ids):
                return hidden_states, position_ids

        assert not _rotary_emb_accepts_dtype(RotaryEmbedding())

    def test_minimax_m3_style_rotary_embedding_accepts_dtype(self):
        class RotaryEmbedding(torch.nn.Module):
            def forward(self, hidden_states, position_ids, dtype):
                return hidden_states.to(dtype), position_ids

        assert _rotary_emb_accepts_dtype(RotaryEmbedding())

    def test_two_argument_rotary_embedding_call_is_preserved(self):
        class RotaryEmbedding(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.call_arg_count = 0

            def forward(self, hidden_states, position_ids):
                self.call_arg_count = 2
                return hidden_states, position_ids

        rotary_emb = RotaryEmbedding()
        hidden_states = torch.empty(1, 2, dtype=torch.float16)
        position_ids = torch.empty(1, 2, dtype=torch.long)

        _build_position_embeddings(rotary_emb, False, hidden_states, position_ids)

        assert rotary_emb.call_arg_count == 2

    def test_dtype_rotary_embedding_receives_hidden_state_dtype(self):
        class RotaryEmbedding(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.received_dtype = None

            def forward(self, hidden_states, position_ids, dtype):
                self.received_dtype = dtype
                return hidden_states.to(dtype), position_ids

        rotary_emb = RotaryEmbedding()
        hidden_states = torch.empty(1, 2, dtype=torch.bfloat16)
        position_ids = torch.empty(1, 2, dtype=torch.long)

        _build_position_embeddings(rotary_emb, True, hidden_states, position_ids)

        assert rotary_emb.received_dtype is torch.bfloat16

    def test_vl_mtp_prefers_language_rotary_embedding(self):
        class RotaryEmbedding(torch.nn.Module):
            pass

        class VlModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.vision_tower = torch.nn.Module()
                self.vision_tower.rotary_emb = RotaryEmbedding()
                self.language_model = torch.nn.Module()
                self.language_model.rotary_emb = RotaryEmbedding()

        model = VlModel()

        assert _find_text_rotary_emb(model) is model.language_model.rotary_emb


class _ProposalBlock(torch.nn.Module):
    def __init__(self, hf_config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx

    def forward(self, hidden_states, *, spec_step_idx, **kwargs):
        states = torch.zeros_like(hidden_states)
        states[..., (self.layer_idx + spec_step_idx // 2) % 3] = 1
        if spec_step_idx == 0:
            return states, torch.tensor([[7, 3]])
        return states


class _ProposalRotaryEmbedding(torch.nn.Module):
    def forward(self, hidden_states, position_ids):
        return None


class _ProposalTarget(torch.nn.Module):
    def __init__(self, hf_config):
        super().__init__()
        self.block = _ProposalBlock(hf_config, 0)
        self.layer = torch.nn.Module()
        self.layer.rotary_emb = _ProposalRotaryEmbedding()

    def forward(self, input_ids, position_ids, inputs_embeds, **kwargs):
        states = torch.tensor([[[1.0, 0.0, 0.0]]])
        return states, states


@pytest.mark.parametrize(
    "queries, offsets",
    [
        ([(2, True)], [0, 2]),
        ([(5, True)], [0, 5]),
        ([(5, True), (3, True)], [0, 5, 8]),
        ([(3, False), (5, True)], [0, 3, 8]),
        ([(5, True), (3, False)], [0, 5, 8]),
        ([(1, True)], [0, 1]),
    ],
)
def test_zero_step_mtp_projects_request_tails(queries, offsets):
    class PackedTarget(_ProposalTarget):
        def forward(self, input_ids, **kwargs):
            return (torch.eye(8)[input_ids],)

    config = SimpleNamespace(
        model_type="deepseek_v3", num_hidden_layers=1, hidden_size=8, vocab_size=8, rms_norm_eps=1e-6
    )
    mtp = MtpConfig(2, "_ProposalBlock", 0)
    model = SimpleNamespace(
        is_vl_model=False,
        num_hidden_layers=0,
        model_config=SimpleNamespace(
            mtp_config=mtp,
            hf_config=config,
            mla_config=None,
            parallel_config=SimpleNamespace(
                data_parallel_size=1, tensor_parallel_size=1, decode_context_parallel_size=1
            ),
        ),
    )
    requests = [RequestInfo(q, 16, is_decode=decode) for q, decode in queries]
    metadata = generate_inputs_varlen(model, requests, block_size=128)["sampling_metadata"]
    assert metadata.query_start_loc.tolist() == offsets
    assert metadata.spec_decode_metadata is None
    expected = torch.tensor(offsets[1:]) - 1
    assert metadata.selected_token_indices.numel() == len(requests)
    torch.testing.assert_close(metadata.selected_token_indices, expected)

    target = CausalLmWrapper(config, PackedTarget(config))
    with torch.no_grad():
        target.lm_head.weight.copy_(torch.eye(8))
    projected = []
    target.lm_head.register_forward_pre_hook(lambda _, args: projected.append(args[0].shape))
    wrapper = MtpWrapper(mtp, config, target)
    for layer in wrapper.mtp.layers:
        layer.register_forward_pre_hook(lambda *_: pytest.fail("zero steps must not run proposals"))
    ids = torch.arange(offsets[-1]).unsqueeze(0)
    output = wrapper(ids, ids, sampling_metadata=metadata)
    assert projected == [(1, len(requests), 8)]
    assert output.shape == (len(requests), 1)
    torch.testing.assert_close(output[:, 0], expected)


@pytest.fixture
def proposal_wrapper():
    hf_config = SimpleNamespace(num_hidden_layers=1, hidden_size=3, vocab_size=3, rms_norm_eps=1e-6)
    wrapper = MtpWrapper(MtpConfig(2, "_ProposalBlock", 4), hf_config, _ProposalTarget(hf_config))
    with torch.no_grad():
        wrapper.mtp.lm_head.weight.copy_(torch.eye(3))
    return wrapper


@pytest.mark.parametrize(
    "layer_cls",
    [
        MultiTokenPredictorLayer,
        BailingV3MultiTokenPredictorLayer,
        HcStreamMultiTokenPredictorLayer,
        Qwen4ExpMultiTokenPredictorLayer,
        HyperConnectedMultiTokenPredictorLayer,
    ],
)
def test_mtp_capture_stops_at_layer_and_preserves_reduction(proposal_wrapper, layer_cls):
    if layer_cls is Qwen4ExpMultiTokenPredictorLayer:
        pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")

    class StrictBlock(torch.nn.Module):
        def forward(
            self,
            hidden,
            previous=None,
            *,
            position_ids,
            position_embeddings,
            spec_step_idx,
            sampling_metadata,
            input_ids=None,
        ):
            if spec_step_idx == 0:
                return hidden, torch.tensor([[7, 3]])
            if spec_step_idx == 1:
                return hidden, torch.zeros(1, 2)
            return hidden

    config = SimpleNamespace(hidden_size=3, rms_norm_eps=1e-5, hc_mult=2, hc_count=2, hc_lowrank=2)
    mtp = proposal_wrapper.mtp
    mtp.layers[0] = layer_cls(config, StrictBlock())
    ids = torch.zeros((1, 1), dtype=torch.long)
    args = (ids, ids, torch.zeros(1, 1, 3))
    kwargs = {"sampling_metadata": SamplingMetadata()}
    logits, states = mtp(*args, **kwargs)
    captured_logits, captured_states, indices = mtp(*args, capture_topk_indices=True, **kwargs)
    assert captured_states.shape == states.shape == (1, 1, 3)
    assert captured_logits.shape == logits.shape
    torch.testing.assert_close(indices, torch.tensor([[7, 3]]))
    for step in (1, 2):
        assert mtp(*args, spec_step_idx=step, physical_layer_idx=0, capture_topk_indices=True, **kwargs)[2] is None


def test_mtp_positive_rollout_requires_physical_layer():
    with pytest.raises(ValueError, match="physical"):
        _ = MtpConfig(0, num_speculative_tokens=1).speculative_token_count


def test_mtp_wrapper_cycles_physical_layers_without_resetting_proposal_step(proposal_wrapper):
    input_ids = torch.zeros((1, 1), dtype=torch.long)
    assert proposal_wrapper(input_ids, input_ids, sampling_metadata=SamplingMetadata()).tolist() == [[0, 1, 2, 2, 0]]


def test_multi_token_predictor_topk_is_optional_and_direct_indices_stay_strict(proposal_wrapper):
    input_ids = torch.zeros((1, 1), dtype=torch.long)
    args = (input_ids, input_ids, torch.zeros(1, 1, 3))
    kwargs = {"sampling_metadata": SamplingMetadata()}
    mtp = proposal_wrapper.mtp

    logits, states = mtp(*args, **kwargs)
    captured_logits, captured_states, indices = mtp(*args, capture_topk_indices=True, **kwargs)
    torch.testing.assert_close(captured_logits, logits)
    torch.testing.assert_close(captured_states, states)
    torch.testing.assert_close(indices, torch.tensor([[7, 3]]))
    assert mtp(*args, spec_step_idx=1, capture_topk_indices=True, **kwargs)[2] is None
    with pytest.raises(IndexError):
        mtp(*args, spec_step_idx=2, **kwargs)


def test_mtp_draft_step_rows_and_metadata(monkeypatch):
    """Draft steps consume one token per request and rewrite metadata accordingly.

    Scenario: a two-request decode batch has verify query lengths [3, 1] over
    four packed tokens with mixed context lengths (so no shared absolute
    ``start_pos``). The last token row of each request is [2, 3]; only those
    rows feed later draft steps. Single-token batches, non-decode batches and
    non-allowlisted models keep the whole verify window.
    """
    from tensor_cast import config

    stub = SimpleNamespace(hf_config=SimpleNamespace(model_type="glm5_next_text"))
    root_stub = SimpleNamespace(hf_config=SimpleNamespace(model_type="glm5_next"))
    meta = SimpleNamespace(
        query_lens=torch.tensor([3, 1]),
        query_lens_values=[3, 1],
        is_decode_values=[True, True],
        query_start_loc=torch.tensor([0, 3, 4]),
        seq_lens=torch.tensor([10, 11]),
        seq_lens_values=[10, 11],
        slot_mapping=torch.arange(4),
        start_pos=None,
        max_total_seq_len=11,
    )
    rows = MtpWrapper._draft_step_rows(stub, {"attention_meta": meta})
    assert rows.tolist() == [2, 3]
    assert MtpWrapper._draft_step_rows(root_stub, {"attention_meta": meta}).tolist() == [2, 3]
    assert (
        MtpWrapper._draft_step_rows(
            stub, {"attention_meta": SimpleNamespace(query_lens=meta.query_lens, query_lens_values=[1, 1])}
        )
        is None
    )
    assert (
        MtpWrapper._draft_step_rows(
            stub,
            {
                "attention_meta": SimpleNamespace(
                    query_lens=meta.query_lens, query_lens_values=[3, 1], is_decode_values=[False, True]
                )
            },
        )
        is None
    )
    assert (
        MtpWrapper._draft_step_rows(
            SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v3")), {"attention_meta": meta}
        )
        is None
    )
    monkeypatch.setattr(config.performance_model, "mtp_draft_single_token", False)
    assert not config.performance_model.is_mtp_draft_single_token("glm5_next_text")
    assert MtpWrapper._draft_step_rows(stub, {"attention_meta": meta}) is None
    monkeypatch.setattr(config.performance_model, "mtp_draft_single_token", True)
    assert config.performance_model.is_mtp_draft_single_token("glm5_next_text")
    monkeypatch.setattr(config.performance_model, "mtp_draft_single_token_models", ())
    assert not config.performance_model.is_mtp_draft_single_token("glm5_next_text")
    assert MtpWrapper._draft_step_rows(stub, {"attention_meta": meta}) is None
    monkeypatch.setattr(config.performance_model, "mtp_draft_single_token_models", ("glm5_next", "glm5_next_text"))

    packed = torch.arange(8).reshape(1, 4, 2)
    selected = MtpWrapper._select_draft_rows(packed, rows)
    assert selected.shape == (1, 2, 2)
    torch.testing.assert_close(selected, torch.tensor([[[4, 5], [6, 7]]]))
    already_selected = torch.arange(6).reshape(1, 2, 3)
    assert MtpWrapper._select_draft_rows(already_selected, rows) is already_selected
    assert MtpWrapper._select_draft_rows(torch.arange(4), rows).tolist() == [2, 3]

    # Explicit batch layout: two requests of three rows. Selecting their last
    # rows must produce one token per request, not re-expand into [B, B, ...].
    explicit_rows = torch.tensor([2, 5])
    explicit = torch.arange(12).reshape(2, 3, 2)
    selected_explicit = MtpWrapper._select_draft_rows(explicit, explicit_rows)
    assert selected_explicit.shape == (2, 1, 2)
    torch.testing.assert_close(selected_explicit, torch.tensor([[[4, 5]], [[10, 11]]]))
    explicit_2d = torch.arange(6).reshape(2, 3)
    selected_explicit_2d = MtpWrapper._select_draft_rows(explicit_2d, explicit_rows)
    assert selected_explicit_2d.shape == (2, 1)
    torch.testing.assert_close(selected_explicit_2d, torch.tensor([[2], [5]]))
    packed_batch = torch.arange(12).reshape(1, 6, 2)
    selected_packed_batch = MtpWrapper._select_draft_rows(packed_batch, explicit_rows)
    assert selected_packed_batch.shape == (1, 2, 2)
    torch.testing.assert_close(selected_packed_batch, torch.tensor([[[4, 5], [10, 11]]]))

    draft_meta = MtpWrapper._build_draft_metadata(stub, meta, rows)
    assert draft_meta.query_lens.tolist() == [1, 1]
    assert draft_meta.query_lens_values == [1, 1]
    assert draft_meta.query_start_loc.tolist() == [0, 1, 2]
    assert draft_meta.is_decode_values == [True, True]
    assert draft_meta.seq_lens.tolist() == [11, 12]
    assert draft_meta.seq_lens_values == [11, 12]
    assert draft_meta.slot_mapping.tolist() == [2, 3]
    # Mixed context lengths have different start positions after the rewrite.
    assert draft_meta.start_pos is None
    assert draft_meta.max_total_seq_len == 12

    # Five speculative tokens advance four later draft steps: seq_lens grows
    # 39, 40, 41, 42 from an initial 38 and start_pos follows seq_lens - 1.
    uniform_meta = SimpleNamespace(
        query_lens=torch.tensor([6, 6]),
        query_lens_values=[6, 6],
        is_decode_values=[True, True],
        query_start_loc=torch.tensor([0, 6, 12]),
        seq_lens=torch.tensor([38, 38]),
        seq_lens_values=[38, 38],
        slot_mapping=torch.arange(12),
        start_pos=32,
        max_total_seq_len=38,
    )
    uniform_rows = torch.tensor([5, 11])
    for step, expected_seq_len in enumerate((39, 40, 41, 42), start=1):
        step_meta = MtpWrapper._build_draft_metadata(stub, uniform_meta, uniform_rows, step_idx=step)
        assert step_meta.seq_lens.tolist() == [expected_seq_len, expected_seq_len]
        assert step_meta.seq_lens_values == [expected_seq_len, expected_seq_len]
        assert step_meta.start_pos == expected_seq_len - 1
        assert step_meta.max_total_seq_len == expected_seq_len

    sampling = SamplingMetadata(
        query_start_loc=torch.tensor([0, 3, 4]),
        selected_token_indices=torch.tensor([1, 2]),
        spec_decode_metadata=object(),
    )
    draft_sampling = MtpWrapper._build_draft_sampling_metadata(stub, sampling, rows)
    assert draft_sampling is not sampling
    assert draft_sampling.query_start_loc.tolist() == [0, 1, 2]
    assert draft_sampling.selected_token_indices is None
    assert draft_sampling.spec_decode_metadata is None
    # The verify-window metadata stays intact for the target/first draft pass.
    assert sampling.query_start_loc.tolist() == [0, 3, 4]
    assert sampling.selected_token_indices.tolist() == [1, 2]
    assert sampling.spec_decode_metadata is not None


def test_mtp_shared_target_lm_head_binding(monkeypatch):
    """Binding the target LM head unregisters the draft head and reuses the target.

    Scenario: the checkpoint omits an MTP-owned vocab head. Direct binding
    removes ``lm_head`` from the predictor's modules; a fresh predictor bound
    through the wrapper hook must stay untouched when sharing is disabled and
    switch to the target model's LM head when the profile requests sharing.
    """
    from tensor_cast.layers.mtp import MultiTokenPredictor
    from tensor_cast.layers.utils import ModelWrapperBase

    hf_config = SimpleNamespace(hidden_size=4, vocab_size=8, rms_norm_eps=1e-5, num_hidden_layers=1)
    direct = MultiTokenPredictor(hf_config, 1, lambda _idx: torch.nn.Identity())
    direct_head = torch.nn.Linear(4, 8, bias=False)
    assert "lm_head" in direct._modules
    direct.bind_shared_lm_head(direct_head)
    assert "lm_head" not in direct._modules
    assert direct._shared_lm_head is direct_head

    predictor = MultiTokenPredictor(hf_config, 1, lambda _idx: torch.nn.Identity())
    target_head = torch.nn.Linear(4, 8, bias=False)
    target = SimpleNamespace(embed_tokens=torch.nn.Embedding(8, 4), lm_head=target_head)
    wrapper = SimpleNamespace(
        _inner=target,
        mtp=predictor,
        mtp_config=SimpleNamespace(share_target_lm_head=False),
    )
    wrapper.bind_shared_lm_head = lambda: MtpWrapper.bind_shared_lm_head(wrapper)
    assert "lm_head" in predictor._modules
    assert predictor._shared_lm_head is None
    MtpWrapper.bind_shared_lm_head_if_needed(wrapper)
    assert "lm_head" in predictor._modules
    assert predictor._shared_lm_head is None
    wrapper.mtp_config.share_target_lm_head = True
    MtpWrapper.bind_shared_lm_head_if_needed(wrapper)
    assert "lm_head" not in predictor._modules
    assert predictor._shared_lm_head is target_head
    ModelWrapperBase(torch.nn.Identity()).bind_shared_lm_head_if_needed()


class MtpTestMixin:
    @classmethod
    def setUpClass(cls):
        cls._model_cache = {}

    @classmethod
    def _get_model(cls, user_config: UserInputConfig):
        return get_cached_build_model(cls._model_cache, user_config)

    def setUp(self):
        torch.compiler.reset()


class MtpTestCase(MtpTestMixin, unittest.TestCase):
    def _run_test_deepseek_prefill_without_kvcache(self, model_id, do_compile):
        num_mtp_layers = 3
        user_config = UserInputConfig(model_id=model_id, num_mtp_tokens=num_mtp_layers, do_compile=do_compile)
        num_tokens = 100
        model = self._get_model(user_config)
        mtp_block_module_name = get_mtp_block_module_name(model.model_config.hf_config.model_type)
        self.assertIsNotNone(mtp_block_module_name)

        # make sure all original attention modules have been replaced
        self.assertTrue(has_submodule_with_cls_name(model, "MultiheadLatentAttentionTensorCast"))
        inputs = torch.empty([2, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([2, num_tokens], dtype=torch.long, device="meta")
        with torch.no_grad(), patch_torch():
            outputs = model.forward(inputs, position_ids, sampling_metadata=SamplingMetadata())
            self.assertEqual(outputs.shape, (2, num_mtp_layers + 1))

    def _run_test_deepseek_prefill_with_kvcache(self, model_id, do_compile):
        num_mtp_layers = 3
        user_config = UserInputConfig(model_id=model_id, num_mtp_tokens=num_mtp_layers, do_compile=do_compile)
        model = self._get_model(user_config)
        mtp_block_module_name = get_mtp_block_module_name(model.model_config.hf_config.model_type)
        self.assertIsNotNone(mtp_block_module_name)

        attn_meta, kv_cache_by_layers, num_tokens = create_mla_metadata_and_kv_cache(model, model.model_config)
        # make sure all original attention modules have been replaced
        self.assertTrue(has_submodule_with_cls_name(model, "MultiheadLatentAttentionTensorCast"))
        inputs = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        with torch.no_grad(), patch_torch():
            outputs = model.forward(
                inputs,
                position_ids,
                attention_meta=attn_meta,
                kv_cache_by_layers=kv_cache_by_layers,
                sampling_metadata=SamplingMetadata(query_start_loc=attn_meta.query_start_loc),
            )
            self.assertEqual(outputs.shape, (2, num_mtp_layers + 1))

    def _run_test_deepseek_decode_with_kvcache(self, model_id, do_compile):
        num_mtp_layers = 3
        user_config = UserInputConfig(model_id=model_id, num_mtp_tokens=num_mtp_layers, do_compile=do_compile)
        model = self._get_model(user_config)
        mtp_block_module_name = get_mtp_block_module_name(model.model_config.hf_config.model_type)
        self.assertIsNotNone(mtp_block_module_name)
        attn_meta, kv_cache_by_layers, num_tokens = create_mla_metadata_and_kv_cache(
            model,
            model.model_config,
            query_len_1=num_mtp_layers + 1,
            query_len_2=num_mtp_layers + 1,
        )
        # make sure all original attention modules have been replaced
        self.assertTrue(has_submodule_with_cls_name(model, "MultiheadLatentAttentionTensorCast"))
        inputs = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        with torch.no_grad(), patch_torch():
            outputs = model.forward(
                inputs,
                position_ids,
                attention_meta=attn_meta,
                kv_cache_by_layers=kv_cache_by_layers,
                sampling_metadata=SamplingMetadata(
                    query_start_loc=attn_meta.query_start_loc,
                    selected_token_indices=None,
                ),
            )
            self.assertEqual(outputs.shape, (2, num_mtp_layers + 1))

    def _run_test_automatic_mtp_mode(self, model_id, do_compile):
        num_mtp_layers = 3
        user_config = UserInputConfig(model_id=model_id, num_mtp_tokens=num_mtp_layers, do_compile=do_compile)
        model = self._get_model(user_config)

        attn_meta, kv_cache_by_layers, num_tokens = create_attn_metadata_and_kv_cache(model, model.model_config)
        inputs = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        position_ids = torch.empty([1, num_tokens], dtype=torch.long, device="meta")
        with torch.no_grad(), patch_torch():
            outputs = model.forward(
                inputs,
                position_ids,
                attention_meta=attn_meta,
                kv_cache_by_layers=kv_cache_by_layers,
                sampling_metadata=SamplingMetadata(
                    query_start_loc=attn_meta.query_start_loc,
                    selected_token_indices=None,
                ),
            )
            self.assertEqual(outputs.shape, (2, num_mtp_layers + 1))

    @parameterized.expand(
        [
            ["deepseek-ai/DeepSeek-V3.1", False],
        ]
    )
    def test_deepseek_prefill_without_kvcache(self, model_id, do_compile):
        self._run_test_deepseek_prefill_without_kvcache(model_id, do_compile)

    @parameterized.expand(
        [
            ["deepseek-ai/DeepSeek-V3.1", False],
        ]
    )
    def test_deepseek_prefill_with_kvcache(self, model_id, do_compile):
        self._run_test_deepseek_prefill_with_kvcache(model_id, do_compile)

    @parameterized.expand(
        [
            ["deepseek-ai/DeepSeek-V3.1", False],
        ]
    )
    def test_deepseek_decode_with_kvcache(self, model_id, do_compile):
        self._run_test_deepseek_decode_with_kvcache(model_id, do_compile)

    @parameterized.expand(
        [
            ["Qwen/Qwen3-32B", False],
            ["Qwen/Qwen3-235B-A22B", False],
            ["Qwen/Qwen3.5-27B", False],
            ["zai-org/GLM-4.5", False],
        ]
    )
    def test_automatic_mtp_mode(self, model_id, do_compile):
        self._run_test_automatic_mtp_mode(model_id, do_compile)


@pytest.mark.nightly
class MtpNightlyTestCase(MtpTestMixin, unittest.TestCase):
    @parameterized.expand(
        [
            ["deepseek-ai/DeepSeek-V3.1", True],
            ["moonshotai/Kimi-K2-Base", False],
            ["moonshotai/Kimi-K2-Base", True],
        ]
    )
    def test_deepseek_prefill_without_kvcache(self, model_id, do_compile):
        MtpTestCase._run_test_deepseek_prefill_without_kvcache(self, model_id, do_compile)

    @parameterized.expand(
        [
            ["deepseek-ai/DeepSeek-V3.1", True],
            ["moonshotai/Kimi-K2-Base", False],
            ["moonshotai/Kimi-K2-Base", True],
        ]
    )
    def test_deepseek_prefill_with_kvcache(self, model_id, do_compile):
        MtpTestCase._run_test_deepseek_prefill_with_kvcache(self, model_id, do_compile)

    @parameterized.expand(
        [
            ["deepseek-ai/DeepSeek-V3.1", True],
            ["moonshotai/Kimi-K2-Base", False],
            ["moonshotai/Kimi-K2-Base", True],
        ]
    )
    def test_deepseek_decode_with_kvcache(self, model_id, do_compile):
        MtpTestCase._run_test_deepseek_decode_with_kvcache(self, model_id, do_compile)

    @parameterized.expand(
        [
            ["Qwen/Qwen3-32B", True],
            ["Qwen/Qwen3.5-27B", True],
        ]
    )
    def test_automatic_mtp_mode(self, model_id, do_compile):
        MtpTestCase._run_test_automatic_mtp_mode(self, model_id, do_compile)
