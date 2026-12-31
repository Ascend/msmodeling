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
from unittest.mock import MagicMock, patch

import pytest
import torch

from tensor_cast.core.input_generator import (
    RequestInfo,
    _is_v4_model,
    _layer_uses_sparse_attention_indexer,
    _load_preprocessor_pixel_limits,
    _resolve_decoder_attention_layer,
    _resolve_decoder_layers,
    _resolve_draft_kv_cache_num_blocks,
    _resolve_dspark_kv_cache_num_blocks,
    _resolve_indexer_cache_dtype,
    _resolve_main_kv_cache_format,
    _resolve_sparse_attention_indexer_cache_width,
    _resolve_sparse_attention_kv_cache_width,
    _resolve_v4_kv_cache_size,
    _shard_kv_heads,
    generate_image_inputs,
    generate_inputs,
    generate_inputs_varlen,
    get_kv_cache_info,
    get_sparse_attention_indexer_cache_info,
    kv_cache_excluded_layer_indices,
    resize_image,
)
from tensor_cast.layers.deepseek_v4 import DeepseekV4SparseAttention
from tensor_cast.layers.glm5 import Glm5SparseAttention
from tensor_cast.layers.utils import ModelWrapperBase
from tensor_cast.layers.sampler import Sampler
from tensor_cast.model_config import MtpConfig
from tensor_cast.device import TEST_DEVICE
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.utils import bytes_of_tensor
from tensor_cast.pipeline_parallel import (
    PipelineStageSpec,
    UnsupportedPPConfigurationError,
    _slice_layer_cache,
)
from tensor_cast.runtime import Runtime
from tensor_cast.transformers.model import TransformerModel


def test_shard_kv_heads_partitions_heads_across_tp_ranks():
    assert _shard_kv_heads(total_kv_heads=8, tensor_parallel_size=2) == 4


def test_shard_kv_heads_replicates_head_across_tp_ranks():
    assert _shard_kv_heads(total_kv_heads=4, tensor_parallel_size=8) == 1


@pytest.mark.parametrize(
    ("total_kv_heads", "tensor_parallel_size", "message"),
    [
        (6, 4, "total_kv_heads 6 is not divisible by tensor_parallel_size 4"),
        (4, 6, "tensor_parallel_size 6 is not divisible by total_kv_heads 4"),
    ],
)
def test_shard_kv_heads_rejects_non_divisible_layout(total_kv_heads, tensor_parallel_size, message):
    with pytest.raises(ValueError, match=message):
        _shard_kv_heads(total_kv_heads, tensor_parallel_size)


def _fake_mtp_input_model(num_mtp_tokens=2):
    return SimpleNamespace(
        is_vl_model=False,
        num_hidden_layers=0,
        model_config=SimpleNamespace(
            mtp_config=MtpConfig(
                num_mtp_layers=num_mtp_tokens,
                mtp_block_module_name="DeepseekV3DecoderLayer",
            ),
            parallel_config=SimpleNamespace(
                data_parallel_size=1, tensor_parallel_size=1, decode_context_parallel_size=1
            ),
            mla_config=None,
            hf_config=SimpleNamespace(model_type="deepseek_v3"),
        ),
    )


def _fake_minimax_m3_indexer_cache_model():
    attention = SimpleNamespace(
        is_sparse_layer=True,
        indexer_head_dim=128,
    )
    layer = SimpleNamespace(self_attn=attention)
    unwrapped = SimpleNamespace(layers=[layer])
    return SimpleNamespace(
        unwrap=lambda: unwrapped,
        num_hidden_layers=1,
        text_config=SimpleNamespace(index_head_dim=128),
        model_config=SimpleNamespace(
            mla_config=None,
            dtype=torch.float16,
            hf_config=SimpleNamespace(model_type="minimax_m3_vl"),
        ),
    )


def test_resolve_decoder_layers_from_language_model_layout():
    layers = [SimpleNamespace()]
    model = SimpleNamespace(
        unwrap=lambda: SimpleNamespace(
            language_model=SimpleNamespace(layers=layers),
        )
    )

    assert _resolve_decoder_layers(model) is layers


def test_resolve_decoder_attention_layer_supports_attention_fallback():
    attention = torch.nn.Identity()

    assert _resolve_decoder_attention_layer(SimpleNamespace(attention=attention)) is attention


def test_resolve_decoder_attention_layer_prefers_self_attn():
    self_attn = torch.nn.Identity()
    attention = torch.nn.Linear(1, 1)

    assert _resolve_decoder_attention_layer(SimpleNamespace(self_attn=self_attn, attention=attention)) is self_attn


def test_resolve_decoder_attention_layer_unwraps_model_wrapper():
    attention = torch.nn.Identity()
    wrapper = ModelWrapperBase(attention)

    assert _resolve_decoder_attention_layer(SimpleNamespace(attention=wrapper)) is attention


@patch(
    "tensor_cast.core.input_generator._resolve_indexer_cache_dtype",
    return_value=torch.float16,
)
def test_minimax_m3_allocates_indexer_cache_without_mla(_mock_cache_dtype):
    cache_info = get_sparse_attention_indexer_cache_info(
        _fake_minimax_m3_indexer_cache_model(),
        num_blocks=34,
        block_size=128,
        batch_size=1,
        total_kv_tokens=4334,
    )

    assert cache_info["indexer_cache_by_layers"][0].shape == (34, 128, 128)
    assert cache_info["indexer_cache_per_token"] == 128 * torch.float16.itemsize


def _proposal_indices(spec_metadata):
    spec_window = spec_metadata.num_speculative_tokens + 1
    return spec_metadata.logits_indices.view(spec_metadata.num_active_requests, spec_window)[:, -1]


@pytest.mark.parametrize("is_decode", [True, False])
def test_selected_token_indices_for_lmhead(qwen3_32b_lmhead_attention_transformer: TransformerModel, is_decode):
    model = qwen3_32b_lmhead_attention_transformer
    query_len = 100
    batch_size = 2
    inputs = generate_inputs(
        model,
        [
            RequestInfo(
                query_len=query_len,
                seq_len=query_len,
                concurrency=batch_size,
                is_decode=is_decode,
            )
        ],
    )
    if is_decode:
        output_shape = (1, batch_size * query_len, model.vocab_size)
    else:
        output_shape = (1, batch_size, model.vocab_size)

    machine_config = TEST_DEVICE
    perf_model = AnalyticPerformanceModel(machine_config)
    with Runtime(perf_model, machine_config), torch.no_grad():
        outputs = model.forward(**inputs)
    assert outputs.shape == output_shape


@pytest.mark.parametrize("generate", [generate_inputs, generate_inputs_varlen])
@pytest.mark.parametrize("steps", [0, 1, 4])
def test_mtp_explicit_verification_window(generate, steps):
    model = _fake_mtp_input_model()
    model.model_config.mtp_config.num_speculative_tokens = steps
    inputs = generate(model, [RequestInfo(5, 16, is_decode=True)], block_size=128)
    spec = inputs["sampling_metadata"].spec_decode_metadata
    if steps == 0:
        assert spec is None
        if generate is generate_inputs:
            assert inputs["sampling_metadata"].selected_token_indices is None
    else:
        assert spec.num_speculative_tokens == steps
        assert spec.logits_indices.tolist() == list(range(4 - steps, 5))


def test_varlen_zero_step_mtp_samples_once_per_request():
    model = _fake_mtp_input_model()
    model.model_config.mtp_config.num_speculative_tokens = 0
    requests = [RequestInfo(5, 16, is_decode=True), RequestInfo(3, 12, is_decode=True)]
    metadata = generate_inputs_varlen(model, requests, block_size=128)["sampling_metadata"]
    logits = torch.empty(1, 8, 8, device="meta")
    assert Sampler()(logits, metadata).shape == (2, 1)


def test_zero_step_mtp_preserves_prefill_selection():
    model = _fake_mtp_input_model()
    model.model_config.mtp_config.num_speculative_tokens = 0
    requests = [RequestInfo(3, 3, is_decode=False), RequestInfo(5, 5, is_decode=False)]
    metadata = generate_inputs_varlen(model, requests, block_size=128)["sampling_metadata"]
    assert metadata.spec_decode_metadata is None
    assert metadata.selected_token_indices.numel() == 2


@pytest.mark.parametrize("mtp", [None, SimpleNamespace(num_mtp_layers=0), MtpConfig(0)])
def test_varlen_ordinary_decode_keeps_all_rows(mtp):
    model = _fake_mtp_input_model()
    model.model_config.mtp_config = mtp
    requests = [RequestInfo(3, 3, is_decode=False), RequestInfo(5, 16, is_decode=True)]
    metadata = generate_inputs_varlen(model, requests, block_size=128)["sampling_metadata"]
    assert metadata.spec_decode_metadata is None
    assert metadata.selected_token_indices.numel() == 6


def test_mtp_explicit_mixed_window_requires_all_decode_rows():
    model = _fake_mtp_input_model()
    model.model_config.mtp_config.num_speculative_tokens = 4
    requests = [RequestInfo(3, 3, is_decode=False), RequestInfo(5, 16, is_decode=True)]
    inputs = generate_inputs_varlen(model, requests, block_size=128)
    spec = inputs["sampling_metadata"].spec_decode_metadata
    assert spec.verification_lens == (1, 5)
    assert spec.logits_indices.tolist() == [2, 3, 4, 5, 6, 7]
    requests[1] = RequestInfo(3, 16, is_decode=True)
    with pytest.raises(ValueError, match="full verification window"):
        generate_inputs_varlen(model, requests, block_size=128)


def test_generate_inputs_mtp_decode_does_not_select_all_packed_rows_for_target_lm_head():
    inputs = generate_inputs(
        _fake_mtp_input_model(),
        [RequestInfo(query_len=5, seq_len=16, concurrency=2, is_decode=True)],
    )

    spec_metadata = inputs["sampling_metadata"].spec_decode_metadata

    assert spec_metadata.logits_indices.tolist() != list(range(10))
    assert spec_metadata.logits_indices.tolist() == [2, 3, 4, 7, 8, 9]
    assert _proposal_indices(spec_metadata).tolist() == [4, 9]
    assert spec_metadata.num_active_requests == 2
    assert spec_metadata.num_speculative_tokens == 2
    assert inputs["sampling_metadata"].selected_token_indices is None


def test_generate_inputs_varlen_mtp_decode_does_not_reuse_padded_prefix_rows():
    inputs = generate_inputs_varlen(
        _fake_mtp_input_model(),
        [
            RequestInfo(query_len=5, seq_len=16, is_decode=True),
            RequestInfo(query_len=3, seq_len=12, is_decode=True),
        ],
        block_size=128,
    )

    spec_metadata = inputs["sampling_metadata"].spec_decode_metadata

    assert spec_metadata.logits_indices.tolist() != list(range(8))
    assert spec_metadata.logits_indices.tolist() == [2, 3, 4, 5, 6, 7]
    assert _proposal_indices(spec_metadata).tolist() == [4, 7]
    assert spec_metadata.num_active_requests == 2
    assert spec_metadata.num_speculative_tokens == 2
    assert inputs["sampling_metadata"].selected_token_indices is None


def test_generate_inputs_varlen_mtp_mixed_uses_one_prefill_row_and_decode_window():
    from tensor_cast.layers.sampler import select_lm_head_hidden_states

    inputs = generate_inputs_varlen(
        _fake_mtp_input_model(),
        [RequestInfo(5, 5, is_decode=False), RequestInfo(3, 16, is_decode=True)],
        block_size=128,
    )
    metadata = inputs["sampling_metadata"]
    assert metadata.spec_decode_metadata.verification_lens == (1, 3)
    assert metadata.spec_decode_metadata.logits_indices.tolist() == [4, 5, 6, 7]
    hidden = torch.zeros(1, 8, 4, device="meta")
    assert select_lm_head_hidden_states(hidden, metadata).shape == (4, 4)
    assert select_lm_head_hidden_states(hidden, metadata, mode="proposal").shape == (2, 4)
    assert Sampler()(torch.empty(4, 8, device="meta"), metadata).shape == (2, 3)


def test_generate_inputs_varlen_mtp_decode_uses_ordinary_selection_for_short_query_window():
    inputs = generate_inputs_varlen(
        _fake_mtp_input_model(),
        [
            RequestInfo(query_len=3, seq_len=16, is_decode=True),
            RequestInfo(query_len=2, seq_len=12, is_decode=True),
        ],
        block_size=128,
    )

    sampling_metadata = inputs["sampling_metadata"]
    next_tokens = Sampler()(torch.empty(1, 5, 8, device="meta"), sampling_metadata)

    assert sampling_metadata.spec_decode_metadata is None
    assert sampling_metadata.selected_token_indices is None
    assert next_tokens.shape == (2, 1)


@pytest.mark.parametrize("is_decode", [True, False])
def test_varlen_selected_token_indices_for_lmhead(qwen3_32b_lmhead_attention_transformer: TransformerModel, is_decode):
    model = qwen3_32b_lmhead_attention_transformer
    query_len = [90, 110]
    batch_size = len(query_len)
    request_infos = []
    for i in range(batch_size):
        request_infos.append(
            RequestInfo(
                query_len=query_len[i],
                seq_len=query_len[i],
                is_decode=is_decode,
            )
        )
    inputs = generate_inputs_varlen(model, request_infos, 128)
    if is_decode:
        output_shape = (1, sum(query_len), model.vocab_size)
    else:
        output_shape = (1, batch_size, model.vocab_size)

    machine_config = TEST_DEVICE
    perf_model = AnalyticPerformanceModel(machine_config)
    with Runtime(perf_model, machine_config), torch.no_grad():
        outputs = model.forward(**inputs)
    assert outputs.shape == output_shape


@patch(
    "tensor_cast.core.input_generator.get_sparse_attention_indexer_cache_info",
    return_value={},
)
@patch("tensor_cast.core.input_generator._get_kv_cache_info", return_value=({}, 0))
def test_varlen_qwen3_5_cache_position_starts_at_context(_mock_kv_cache, _mock_sparse_cache):
    model = SimpleNamespace(
        is_vl_model=False,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3_5"),
            mtp_config=None,
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        ),
    )
    requests = [
        RequestInfo(query_len=1, seq_len=2199, is_decode=True, context_length=2198),
        RequestInfo(query_len=2, seq_len=12, is_decode=True, context_length=10),
    ]

    inputs = generate_inputs_varlen(model, requests, 128)

    assert torch.equal(inputs["cache_position"], torch.tensor([2198, 10, 11], dtype=torch.long))
    assert inputs["cache_position"].tensor_cast_query_lens == (1, 2)
    assert inputs["cache_position"].tensor_cast_is_decode == (True, True)
    assert inputs["cache_position"].tensor_cast_has_previous_state


@patch(
    "tensor_cast.core.input_generator.get_sparse_attention_indexer_cache_info",
    return_value={},
)
@patch("tensor_cast.core.input_generator._get_kv_cache_info", return_value=({}, 0))
def test_qwen3_5_decode_mtp_cache_position_metadata(_mock_kv_cache, _mock_sparse_cache):
    model = SimpleNamespace(
        is_vl_model=False,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3_5"),
            mtp_config=SimpleNamespace(num_mtp_layers=3),
            parallel_config=SimpleNamespace(data_parallel_size=1, decode_context_parallel_size=1),
        ),
    )

    inputs = generate_inputs(
        model,
        [
            RequestInfo(
                query_len=4,
                seq_len=2202,
                concurrency=21,
                is_decode=True,
                context_length=2198,
            )
        ],
    )

    cache_position = inputs["cache_position"]
    assert torch.equal(cache_position, torch.arange(2198, 2198 + 84, dtype=torch.long))
    assert cache_position.tensor_cast_query_lens == (4,) * 21
    assert cache_position.tensor_cast_is_decode == (True,) * 21
    assert cache_position.tensor_cast_has_previous_state
    assert cache_position.tensor_cast_base_decode_query_len == 1
    assert cache_position.tensor_cast_num_mtp_tokens == 3
    assert cache_position.tensor_cast_effective_decode_steps == 4


@patch(
    "tensor_cast.core.input_generator.get_sparse_attention_indexer_cache_info",
    return_value={},
)
@patch("tensor_cast.core.input_generator._get_kv_cache_info", return_value=({}, 0))
def test_varlen_qwen3_5_moe_text_cache_position_starts_at_context(_mock_kv_cache, _mock_sparse_cache):
    model = SimpleNamespace(
        is_vl_model=False,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="qwen3_5_moe_text"),
            mtp_config=None,
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        ),
    )
    requests = [
        RequestInfo(query_len=1, seq_len=2199, is_decode=True, context_length=2198),
        RequestInfo(query_len=2, seq_len=12, is_decode=True, context_length=10),
    ]

    inputs = generate_inputs_varlen(model, requests, 128)

    assert torch.equal(inputs["cache_position"], torch.tensor([2198, 10, 11], dtype=torch.long))
    assert inputs["cache_position"].tensor_cast_query_lens == (1, 2)
    assert inputs["cache_position"].tensor_cast_is_decode == (True, True)
    assert inputs["cache_position"].tensor_cast_has_previous_state


def test_kv_cache_excluded_layer_indices_qwen3_5():
    """Qwen3.5 returns the indices of linear_attention placeholder layers."""
    model = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5")),
        text_config=SimpleNamespace(
            layer_types=["attention", "linear_attention", "attention", "linear_attention"],
        ),
    )
    assert kv_cache_excluded_layer_indices(model) == {1, 3}


def test_kv_cache_excluded_layer_indices_qwen3_5_moe():
    """qwen3_5_moe is covered by the same exclusion rule."""
    model = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5_moe")),
        text_config=SimpleNamespace(layer_types=["linear_attention", "attention"]),
    )
    assert kv_cache_excluded_layer_indices(model) == {0}


def test_kv_cache_excluded_layer_indices_qwen3_5_moe_text():
    """qwen3_5_moe_text (Qwen3.8 text MoE) is covered by the same exclusion rule.

    Counting the linear_attention placeholder KV inflates kv_cache_per_token
    (root cause of device_memory_available_gb == 0). Regression for review
    feedback: the model_type must be in the exclusion list.
    """
    model = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5_moe_text")),
        text_config=SimpleNamespace(layer_types=["linear_attention", "attention", "linear_attention"]),
    )
    assert kv_cache_excluded_layer_indices(model) == {0, 2}


def test_kv_cache_excluded_layer_indices_qwen4_exp():
    """qwen4_exp (Qwen3.8-Flash-Next) is covered by the same exclusion rule.

    The 48-layer hybrid stack [GDN x3, QSA x1] x 12 marks its GDN layers as
    "linear_attention"; counting their placeholder KV inflates
    kv_cache_per_token (root cause of device_memory_available_gb == 0).
    Regression for review feedback: the model_type must be in the exclusion
    list so these indices stay out of kv_cache_per_token.
    """
    model = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen4_exp")),
        text_config=SimpleNamespace(
            layer_types=["linear_attention", "linear_attention", "linear_attention", "qwen_sparse_attention"],
        ),
    )
    assert kv_cache_excluded_layer_indices(model) == {0, 1, 2}


def test_kv_cache_excluded_layer_indices_non_qwen3_5_returns_empty():
    """Non-Qwen3.5 models keep the full accounting scope (empty exclusion set)."""
    model = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_next")),
        text_config=SimpleNamespace(layer_types=["attention", "linear_attention"]),
    )
    assert kv_cache_excluded_layer_indices(model) == set()


def test_kv_cache_excluded_layer_indices_missing_layer_types_returns_empty():
    """Defensive branch: missing or non-list layer_types yields an empty set."""
    model_missing = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5")),
        text_config=SimpleNamespace(),
    )
    assert kv_cache_excluded_layer_indices(model_missing) == set()
    model_non_list = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_5")),
        text_config=SimpleNamespace(layer_types="attention"),
    )
    assert kv_cache_excluded_layer_indices(model_non_list) == set()


def test_slice_layer_cache_excludes_linear_attention_placeholders():
    """PP-stage KV cache accounting excludes linear_attention placeholders.

    Regression for Qwen3.5 + PP: ``selected_bytes`` / ``total_bytes`` must use
    the same scope as the (already excluded) global ``kv_cache_per_token``;
    otherwise the stage's ``kv_cache_bytes`` is inflated and
    ``device_memory_available_gb`` collapses to 0. The placeholder still stays
    in ``local_cache`` for layer-indexed forward.
    """
    real = torch.empty([2, 2], dtype=torch.float32)  # 16 bytes
    placeholder = torch.empty([2, 2], dtype=torch.float32)  # 16 bytes, excluded
    per_layer = bytes_of_tensor(real)
    input_kwargs = {
        "kv_cache_by_layers": {0: real, 1: placeholder, 2: real, 3: real},
        # global per-token already excludes the placeholder (see _get_kv_cache_info)
        "kv_cache_per_token": 6.0,
    }
    stage_spec = PipelineStageSpec(stage_id=0, pp_size=1, layer_start=0, layer_end=2, is_first=True, is_last=False)

    # With exclusion: stage [0, 2) covers layer 0 (real) + layer 1 (placeholder).
    local_cache, selected_bytes, per_token = _slice_layer_cache(
        input_kwargs,
        stage_spec,
        cache_key="kv_cache_by_layers",
        metric_key="kv_cache_per_token",
        excluded_layers=frozenset({1}),
    )
    assert set(local_cache.keys()) == {0, 1}  # placeholder kept for forward
    assert selected_bytes == per_layer  # only layer 0 counts
    assert per_token == pytest.approx(6.0 * per_layer / (3 * per_layer))

    # Without exclusion (legacy scope): both bytes and per-token are inflated.
    _, selected_bytes_full, per_token_full = _slice_layer_cache(
        input_kwargs,
        stage_spec,
        cache_key="kv_cache_by_layers",
        metric_key="kv_cache_per_token",
        excluded_layers=frozenset(),
    )
    assert selected_bytes_full == 2 * per_layer
    assert per_token_full == pytest.approx(6.0 * (2 * per_layer) / (4 * per_layer))


@patch("tensor_cast.core.input_generator.get_sparse_attention_indexer_cache_info", return_value={})
@patch("tensor_cast.core.input_generator._get_kv_cache_info", return_value=({}, 0))
def test_generate_inputs_sets_max_total_seq_len(_mock_kv_cache, _mock_sparse_cache):
    model = SimpleNamespace(
        is_vl_model=False,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v4"),
            mtp_config=None,
            parallel_config=SimpleNamespace(data_parallel_size=1, decode_context_parallel_size=1),
        ),
    )

    inputs = generate_inputs(
        model,
        [
            RequestInfo(
                query_len=102400,
                context_length=921600,
                seq_len=1024000,
                concurrency=1,
                is_decode=False,
            )
        ],
    )

    attention_meta = inputs["attention_meta"]
    assert attention_meta.max_total_seq_len == 1024000
    assert int(attention_meta.seq_lens.max().item()) == attention_meta.max_total_seq_len


@patch("tensor_cast.core.input_generator.get_sparse_attention_indexer_cache_info", return_value={})
@patch("tensor_cast.core.input_generator._get_kv_cache_info", return_value=({}, 0))
def test_generate_inputs_varlen_sets_max_total_seq_len(_mock_kv_cache, _mock_sparse_cache):
    model = SimpleNamespace(
        is_vl_model=False,
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v4"),
            mtp_config=None,
            parallel_config=SimpleNamespace(data_parallel_size=1, decode_context_parallel_size=1),
        ),
    )
    requests = [
        RequestInfo(query_len=102400, context_length=921600, seq_len=1024000, is_decode=False),
        RequestInfo(query_len=8192, context_length=253952, seq_len=262144, is_decode=False),
    ]

    inputs = generate_inputs_varlen(model, requests, 128)

    attention_meta = inputs["attention_meta"]
    assert attention_meta.max_total_seq_len == 1024000
    assert int(attention_meta.seq_lens.max().item()) == attention_meta.max_total_seq_len


def test_resize_image_uses_local_preprocessor_config(tmp_path):
    _load_preprocessor_pixel_limits.cache_clear()
    (tmp_path / "preprocessor_config.json").write_text(
        '{"size": {"shortest_edge": 65536, "longest_edge": 16777216}}',
        encoding="utf-8",
    )

    resized_height, resized_width = resize_image(
        str(tmp_path),
        "qwen3_5",
        1080,
        1920,
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
    )

    _load_preprocessor_pixel_limits.cache_clear()
    assert (resized_height, resized_width) == (1088, 1920)


def test_glm4v_dense_and_moe_use_the_same_glm_resize() -> None:
    resize_kwargs = {
        "model_id": "",
        "image_height": 32,
        "image_width": 32,
        "patch_size": 14,
        "merge_size": 2,
        "temporal_patch_size": 2,
    }

    dense_size = resize_image(model_type="glm4v", **resize_kwargs)
    moe_size = resize_image(model_type="glm4v_moe", **resize_kwargs)
    qwen_size = resize_image(model_type="qwen3_vl", **resize_kwargs)

    assert dense_size == moe_size
    assert dense_size != qwen_size


def test_read_preprocessor_config_invalid_json_returns_none(tmp_path):
    _load_preprocessor_pixel_limits.cache_clear()
    (tmp_path / "preprocessor_config.json").write_text("not valid json", encoding="utf-8")

    with patch("tensor_cast.core.input_generator.logger") as mock_logger:
        from tensor_cast.core.input_generator import _read_preprocessor_config

        result = _read_preprocessor_config(tmp_path / "preprocessor_config.json")
        mock_logger.debug.assert_called_once()

    assert result is None


def test_read_preprocessor_config_missing_file_returns_none(tmp_path):
    _load_preprocessor_pixel_limits.cache_clear()

    from tensor_cast.core.input_generator import _read_preprocessor_config

    result = _read_preprocessor_config(tmp_path / "nonexistent.json")
    assert result is None


def test_resolve_local_preprocessor_config_non_dir_returns_none():
    _load_preprocessor_pixel_limits.cache_clear()

    from tensor_cast.core.input_generator import _resolve_local_preprocessor_config

    result = _resolve_local_preprocessor_config("not/a/real/path")
    assert result is None


def test_load_preprocessor_pixel_limits_no_config_json_returns_none(tmp_path):
    _load_preprocessor_pixel_limits.cache_clear()

    # Directory exists but has no preprocessor_config.json
    min_px, max_px = _load_preprocessor_pixel_limits(str(tmp_path))
    assert min_px is None
    assert max_px is None


def _total_kv_cache_bytes(inputs) -> int:
    return sum(bytes_of_tensor(t) for t in inputs["kv_cache_by_layers"].values())


@pytest.mark.parametrize("generate_fn", [generate_inputs, generate_inputs_varlen])
def test_dcp_does_not_shrink_gqa_kv_cache_when_kv_heads_cover_tp(qwen3_32b_lmhead_attention_transformer, generate_fn):
    """A GQA model with ``h_kv >= tp`` gets NO per-card KV footprint saving from DCP.

    DCP moves a rank from ``h_kv/tp`` heads over ``S`` to ``h_kv*dcp/tp`` heads over
    ``S/dcp``, so per-card KV bytes ``(h_kv*dcp/tp) * D * (S/dcp) == (h_kv/tp) * D * S``
    are invariant -- the head growth cancels the sequence shrink. This fixture is
    Qwen3-32B (``h_kv=8``) at ``tp=1``, so TP replicates nothing and the factor is 1.

    Regression: this used to assert ``bytes / dcp_size``, which fabricated a
    ``dcp``-fold footprint saving that no GQA deployment has. See
    ``dcp_kv_token_capacity_factor``; the MLA case (a real ``dcp`` saving) and the
    ``h_kv < tp`` de-duplication case are covered in ``test_dcp_modeling.py``.

    Both the fixed-batch (``generate_inputs``) and varlen entry points are checked,
    since ``text_generate`` uses the former and serving uses the latter.
    """
    model = qwen3_32b_lmhead_attention_transformer
    parallel_config = model.model_config.parallel_config
    block_size = 128
    request = RequestInfo(query_len=1, seq_len=8192, concurrency=2, is_decode=True)

    def _bytes_for(dcp):
        original = parallel_config.decode_context_parallel_size
        parallel_config.decode_context_parallel_size = dcp
        try:
            if generate_fn is generate_inputs:
                inputs = generate_inputs(model, [request], block_size=block_size)
            else:
                varlen_reqs = [RequestInfo(query_len=1, seq_len=8192, is_decode=True) for _ in range(2)]
                inputs = generate_inputs_varlen(model, varlen_reqs, block_size)
            return _total_kv_cache_bytes(inputs)
        finally:
            parallel_config.decode_context_parallel_size = original

    bytes_dcp1 = _bytes_for(1)
    assert bytes_dcp1 > 0
    # Exactly equal, not approximately: the factor is 1, so nothing divides num_blocks.
    for dcp in (2, 4, 8):
        assert _bytes_for(dcp) == bytes_dcp1, dcp


_DSA_INDEXER_CACHE_QUERY_LEN = 32
_DSA_INDEXER_CACHE_NUM_MTP_TOKENS = 2
_DSA_INDEXER_CACHE_BLOCK_SIZE = 128
_DSA_INDEXER_CACHE_NUM_BLOCKS = (
    _DSA_INDEXER_CACHE_QUERY_LEN + _DSA_INDEXER_CACHE_NUM_MTP_TOKENS + 1 + _DSA_INDEXER_CACHE_BLOCK_SIZE - 1
) // _DSA_INDEXER_CACHE_BLOCK_SIZE


def test_dsa_indexer_cache_dtype_follows_attention_quant_config(
    deepseek_v32_build_model_int8,
):
    model = deepseek_v32_build_model_int8
    cache_info = get_sparse_attention_indexer_cache_info(
        model,
        num_blocks=_DSA_INDEXER_CACHE_NUM_BLOCKS,
        block_size=_DSA_INDEXER_CACHE_BLOCK_SIZE,
    )

    assert cache_info["indexer_cache_by_layers"][0].dtype == torch.int8


def test_dsa_indexer_cache_dtype_uses_fp8_when_attention_quant_is_fp8(
    deepseek_v32_build_model_fp8,
):
    model = deepseek_v32_build_model_fp8
    cache_info = get_sparse_attention_indexer_cache_info(
        model,
        num_blocks=_DSA_INDEXER_CACHE_NUM_BLOCKS,
        block_size=_DSA_INDEXER_CACHE_BLOCK_SIZE,
    )

    assert cache_info["indexer_cache_by_layers"][0].dtype == torch.float8_e4m3fn


def test_qwen3_vl_1080p_resize_to_1088x1920(tmp_path):
    _load_preprocessor_pixel_limits.cache_clear()
    (tmp_path / "preprocessor_config.json").write_text(
        '{"size": {"shortest_edge": 65536, "longest_edge": 16777216}}',
        encoding="utf-8",
    )
    model = SimpleNamespace(
        model_id=str(tmp_path),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            parallel_config=SimpleNamespace(data_parallel_size=1),
            hf_config=SimpleNamespace(
                model_type="qwen3_vl",
                vision_config=SimpleNamespace(
                    patch_size=16,
                    spatial_merge_size=2,
                    temporal_patch_size=2,
                    in_channels=3,
                ),
            ),
        ),
    )

    image_kwargs = generate_image_inputs(
        model=model,
        image_batch_size=1,
        image_height=1080,
        image_width=1920,
        concurrency=1,
    )

    # grid_h=68, grid_w=120 -> resized height/width = 1088x1920
    assert torch.equal(image_kwargs["image_grid_thw"], torch.tensor([[1, 68, 120]]))


class TestSparseAttentionCacheHelpers:
    def test_resolve_kv_cache_width_from_attention_head_dim(self):
        model = MagicMock()
        model.text_config.kv_lora_rank = 512
        model.text_config.qk_rope_head_dim = 64
        attention = MagicMock(head_dim=480, _head_dim=None)
        assert _resolve_sparse_attention_kv_cache_width(model, attention) == 480

    def test_resolve_kv_cache_width_fallback_without_layer(self):
        model = MagicMock()
        model.text_config.kv_lora_rank = 512
        model.text_config.qk_rope_head_dim = 64
        assert _resolve_sparse_attention_kv_cache_width(model, None) == 576

    def test_resolve_indexer_cache_width_prefers_index_head_dim(self):
        model = MagicMock()
        model.text_config.index_head_dim = 999
        attention = MagicMock(_index_head_dim=128, indexer=None)
        assert _resolve_sparse_attention_indexer_cache_width(model, attention) == 128

    def test_resolve_indexer_cache_width_from_indexer_module(self):
        model = MagicMock()
        model.text_config.index_head_dim = None
        attention = MagicMock(_index_head_dim=None, indexer=MagicMock(head_dim=64))
        assert _resolve_sparse_attention_indexer_cache_width(model, attention) == 64

    def test_layer_uses_sparse_attention_indexer(self):
        assert _layer_uses_sparse_attention_indexer(MagicMock(use_indexer=True))
        assert not _layer_uses_sparse_attention_indexer(MagicMock(use_indexer=False, indexer=None))
        assert _layer_uses_sparse_attention_indexer(MagicMock(use_indexer=None, indexer=object()))

    def test_resolve_decoder_layers_direct_layout(self):
        layers = [MagicMock(), MagicMock()]
        model = MagicMock()
        model.unwrap.return_value = SimpleNamespace(layers=layers)
        assert _resolve_decoder_layers(model) is layers

    def test_resolve_decoder_layers_nested_causal_lm_layout(self):
        nested_layers = [MagicMock()]
        model = MagicMock()
        model.unwrap.return_value = SimpleNamespace(model=SimpleNamespace(layers=nested_layers))
        assert _resolve_decoder_layers(model) is nested_layers

    def test_resolve_decoder_layers_with_pp_and_mtp(self):
        """PP+MTP: decoder layers resolved, MTP indices stay None (no AttributeError)."""
        stage0_layers = [MagicMock(), MagicMock(), MagicMock()]
        stage0_model = MagicMock()
        stage0_model.unwrap.return_value = SimpleNamespace(layers=stage0_layers)
        stage0 = SimpleNamespace(
            stage_spec=SimpleNamespace(layer_start=0),
            model=stage0_model,
        )
        stage1_layers = [MagicMock(), MagicMock()]
        stage1_model = MagicMock()
        stage1_model.unwrap.return_value = SimpleNamespace(layers=stage1_layers)
        stage1 = SimpleNamespace(
            stage_spec=SimpleNamespace(layer_start=3),
            model=stage1_model,
        )
        # num_hidden_layers=7 (5 decoder + 2 MTP), plan.num_hidden_layers=5 (decoder only)
        plan = SimpleNamespace(num_hidden_layers=5)
        inner = SimpleNamespace(
            stages=[stage0, stage1],
            num_hidden_layers=7,
            plan=plan,
        )
        model = MagicMock()
        model.unwrap.return_value = inner

        result = _resolve_decoder_layers(model)

        assert len(result) == 7
        assert result[0] is stage0_layers[0]
        assert result[2] is stage0_layers[2]
        assert result[3] is stage1_layers[0]
        assert result[4] is stage1_layers[1]
        assert result[5] is None  # MTP layer 0
        assert result[6] is None  # MTP layer 1

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_get_sparse_attention_indexer_cache_info_v4_layers(self, _mock_attn_quant):
        model = MagicMock()
        model.num_hidden_layers = 2
        model.model_config.mla_config = MagicMock(mla_cls=DeepseekV4SparseAttention)
        model.model_config.dtype = torch.bfloat16
        model.unwrap.return_value = MagicMock(
            layers=[
                MagicMock(self_attn=MagicMock(use_indexer=False, indexer=None)),
                MagicMock(
                    self_attn=MagicMock(
                        use_indexer=True,
                        _index_head_dim=128,
                        indexer=None,
                    )
                ),
            ]
        )

        info = get_sparse_attention_indexer_cache_info(model, num_blocks=4, block_size=16)

        assert 1 in info["indexer_cache_by_layers"]
        assert info["indexer_cache_by_layers"][1].shape == (4, 16, 128)
        assert info["indexer_scale_cache_by_layers"] == {}
        assert info["indexer_cache_per_token"] == 128 * torch.bfloat16.itemsize

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_get_sparse_attention_indexer_cache_info_v41_counts_scale(self, _mock_attn_quant):
        model = MagicMock()
        model.num_hidden_layers = 1
        model.model_config.mla_config = MagicMock(mla_cls=DeepseekV4SparseAttention)
        model.model_config.dtype = torch.bfloat16
        model.model_config.hf_config = SimpleNamespace(model_type="deepseek_v41")
        model.text_config = SimpleNamespace(
            model_type="deepseek_v41_text",
            compress_ratios=[1],
            kv_source_layer_ids=[0],
            index_source_layer_ids=[0],
        )
        model.unwrap.return_value = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=MagicMock(use_indexer=True, _index_head_dim=128, indexer=None))]
        )

        info = get_sparse_attention_indexer_cache_info(model, num_blocks=4, block_size=16)

        assert info["indexer_scale_cache_by_layers"][0].shape == (4, 16, 4)
        assert info["indexer_cache_per_token"] == (
            bytes_of_tensor(info["indexer_cache_by_layers"][0])
            + bytes_of_tensor(info["indexer_scale_cache_by_layers"][0])
        ) / (4 * 16)


class TestBailingV3KvCacheHelpers:
    @pytest.mark.parametrize("model_dtype", [torch.float16, torch.bfloat16, torch.float32])
    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_kda_cache_is_fixed_per_request_state(self, _mock_attn_quant, model_dtype):
        attention_type = type("BailingMoeV3KimiDeltaAttention", (torch.nn.Module,), {})
        attention = attention_type()
        attention.num_heads = 8
        attention.head_dim = 4
        attention.conv_size = 3
        model = MagicMock()
        model.num_hidden_layers = 1
        model.model_config = SimpleNamespace(
            mla_config=SimpleNamespace(),
            dtype=model_dtype,
            hf_config=None,
            parallel_config=SimpleNamespace(tensor_parallel_size=2),
            has_draft_spec=lambda: False,
        )
        model.text_config = SimpleNamespace(model_type="bailing_hybrid")
        model.unwrap.return_value = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=attention)],
        )

        cache_by_layers, cache_per_token = get_kv_cache_info(
            model,
            num_blocks=4,
            block_size=16,
            batch_size=3,
        )

        recurrent_state_bytes = 3 * 4 * 4 * 4 * torch.empty((), dtype=torch.float32).element_size()
        conv_state_bytes = 3 * 3 * 4 * 4 * 3 * torch.empty((), dtype=model_dtype).element_size()
        assert cache_by_layers[0].numel() == recurrent_state_bytes + conv_state_bytes
        assert cache_per_token == 0


class TestDeepseekV4KvCacheHelpers:
    @pytest.mark.parametrize(
        ("hf_model_type", "text_model_type", "expected"),
        [
            ("deepseek_v4", None, True),
            (None, "deepseek_v4", True),
            ("deepseek_v32", "deepseek_v32", False),
            (None, None, False),
        ],
    )
    def test_is_v4_model(self, hf_model_type, text_model_type, expected):
        model = MagicMock()
        model.model_config.hf_config = MagicMock(model_type=hf_model_type) if hf_model_type is not None else None
        model.text_config = MagicMock(model_type=text_model_type) if text_model_type is not None else None
        assert _is_v4_model(model) is expected

    @patch("tensor_cast.core.input_generator.get_attention_quant_config")
    def test_resolve_main_kv_cache_format_uses_attention_quant(self, mock_get_attn_quant):
        model = MagicMock()
        model.model_config.dtype = torch.bfloat16
        model.text_config = None

        for model_type, quant_dtype in (("deepseek_v4", torch.int8), ("deepseek_v32", torch.float8_e4m3fn)):
            model.model_config.hf_config = MagicMock(model_type=model_type)
            mock_get_attn_quant.return_value = MagicMock(
                get_quant_dtype=lambda dtype=quant_dtype: dtype, is_mxfp_kv=False
            )
            assert _resolve_main_kv_cache_format(model, 0) == (quant_dtype, False)

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_resolve_main_kv_cache_format_non_v4_fallback_to_model_dtype(self, _mock_get_attn_quant):
        model = MagicMock()
        model.model_config.dtype = torch.bfloat16
        model.model_config.hf_config = MagicMock(model_type="deepseek_v32")
        model.text_config = None

        assert _resolve_main_kv_cache_format(model, 0) == (torch.bfloat16, False)

    @patch("tensor_cast.core.input_generator.get_attention_quant_config")
    def test_resolve_indexer_cache_dtype_uses_attention_quant(self, mock_get_attn_quant):
        mock_get_attn_quant.return_value = MagicMock(get_quant_dtype=lambda: torch.int8, is_hif8_kv=False)
        model = MagicMock()
        model.model_config.dtype = torch.bfloat16

        assert _resolve_indexer_cache_dtype(model, 0) == torch.int8

    @patch(
        "tensor_cast.core.input_generator._resolve_sparse_attention_kv_cache_width",
        return_value=576,
    )
    def test_resolve_v4_kv_cache_size_compressed_sparse_layer(self, _mock_head_dim):
        model = MagicMock()
        model.text_config.sliding_window = 128
        model.text_config.kv_lora_rank = 512
        model.text_config.qk_rope_head_dim = 64
        attention_layer = MagicMock(compress_ratio=4, head_dim=576)

        shape = _resolve_v4_kv_cache_size(
            model,
            attention_layer=attention_layer,
            num_blocks=100,
            block_size=128,
            batch_size=2,
            total_kv_tokens=8192,
        )

        # window_slots=256, compressed_slots=2048 -> total_slots=2304 -> 18 blocks
        assert shape == [18, 128, 576]

    @patch(
        "tensor_cast.core.input_generator._resolve_sparse_attention_kv_cache_width",
        return_value=480,
    )
    def test_resolve_v4_kv_cache_size_fallback_without_batch_info(self, _mock_head_dim):
        model = MagicMock()
        model.text_config.sliding_window = 128
        attention_layer = MagicMock(compress_ratio=4)

        shape = _resolve_v4_kv_cache_size(
            model,
            attention_layer=attention_layer,
            num_blocks=42,
            block_size=128,
        )

        assert shape == [42, 128, 480]

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_v4_indexer_cache_compression_only_for_v4_model(self, _mock_attn_quant):
        model = MagicMock()
        model.num_hidden_layers = 1
        model.model_config.mla_config = MagicMock(mla_cls=DeepseekV4SparseAttention)
        model.model_config.dtype = torch.bfloat16
        model.model_config.hf_config = MagicMock(model_type="deepseek_v32")
        model.text_config = None
        model.unwrap.return_value = MagicMock(
            layers=[
                MagicMock(
                    self_attn=MagicMock(
                        use_indexer=True,
                        _index_head_dim=128,
                        indexer=None,
                        compress_ratio=4,
                    )
                )
            ]
        )

        info = get_sparse_attention_indexer_cache_info(
            model,
            num_blocks=100,
            block_size=128,
            batch_size=2,
            total_kv_tokens=8192,
        )

        # Non-V4 models must keep the full paged pool even when compress_ratio is set.
        assert info["indexer_cache_by_layers"][0].shape[0] == 100

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_glm5_indexshare_allocates_only_full_indexer_caches(self, _mock_attn_quant):
        model = MagicMock()
        model.num_hidden_layers = 6
        model.model_config.mla_config = MagicMock(mla_cls=Glm5SparseAttention)
        model.model_config.dtype = torch.bfloat16
        model.model_config.hf_config = SimpleNamespace(
            model_type="glm_moe_dsa",
            indexer_types=["full", "shared", "shared", "shared", "full", "shared"],
        )
        model.text_config = None
        model.unwrap.return_value = SimpleNamespace(
            layers=[
                SimpleNamespace(self_attn=MagicMock(use_indexer=True, _index_head_dim=128, indexer=None))
                for _ in range(6)
            ]
        )

        info = get_sparse_attention_indexer_cache_info(model, num_blocks=4, block_size=16)

        assert set(info["indexer_cache_by_layers"]) == {0, 4}
        assert info["indexer_cache_by_layers"][0].shape == (4, 16, 128)
        assert info["indexer_cache_by_layers"][4].shape == (4, 16, 128)
        assert info["indexer_cache_per_token"] == 2 * 128 * torch.bfloat16.itemsize

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_glm5_indexshare_skips_draft_layers(self, _mock_attn_quant):
        model = MagicMock()
        model.num_hidden_layers = 9
        model.model_config = SimpleNamespace(
            mla_config=SimpleNamespace(mla_cls=Glm5SparseAttention),
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(
                model_type="glm_moe_dsa",
                indexer_types=["full", "shared", "shared", "shared", "full", "shared"],
            ),
            has_draft_spec=lambda: True,
            draft_num_layers=lambda: 3,
        )
        model.text_config = None
        model.unwrap.return_value = SimpleNamespace(
            layers=[
                SimpleNamespace(self_attn=MagicMock(use_indexer=True, _index_head_dim=128, indexer=None))
                for _ in range(6)
            ]
        )

        info = get_sparse_attention_indexer_cache_info(model, num_blocks=4, block_size=16)

        assert set(info["indexer_cache_by_layers"]) == {0, 4}
        assert 6 not in info["indexer_cache_by_layers"]
        assert 7 not in info["indexer_cache_by_layers"]
        assert 8 not in info["indexer_cache_by_layers"]
        assert info["indexer_cache_per_token"] == 2 * 128 * torch.bfloat16.itemsize

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_glm5_without_indexshare_preserves_per_layer_cache_allocation(self, _mock_attn_quant):
        model = MagicMock()
        model.num_hidden_layers = 3
        model.model_config.mla_config = MagicMock(mla_cls=Glm5SparseAttention)
        model.model_config.dtype = torch.bfloat16
        model.model_config.hf_config = SimpleNamespace(
            model_type="glm_moe_dsa",
            indexer_types=["full", "full", "full"],
        )
        model.text_config = None
        model.unwrap.return_value = SimpleNamespace(
            layers=[
                SimpleNamespace(self_attn=MagicMock(use_indexer=True, _index_head_dim=128, indexer=None))
                for _ in range(3)
            ]
        )

        info = get_sparse_attention_indexer_cache_info(model, num_blocks=4, block_size=16)

        assert set(info["indexer_cache_by_layers"]) == {0, 1, 2}

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_glm5_shared_indexer_without_full_source_is_rejected(self, _mock_attn_quant):
        model = MagicMock()
        model.num_hidden_layers = 1
        model.model_config.mla_config = MagicMock(mla_cls=Glm5SparseAttention)
        model.model_config.dtype = torch.bfloat16
        model.model_config.hf_config = SimpleNamespace(model_type="glm_moe_dsa", indexer_types=["shared"])
        model.text_config = None
        model.unwrap.return_value = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=MagicMock(use_indexer=True, _index_head_dim=128, indexer=None))]
        )

        with pytest.raises(ValueError, match="Invalid GLM5 indexer_types for layer 0/1"):
            get_sparse_attention_indexer_cache_info(model, num_blocks=4, block_size=16)

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_glm5_indexshare_uses_mtp_extended_config(self, _mock_attn_quant):
        model = MagicMock()
        model.num_hidden_layers = 5
        model.model_config.mla_config = MagicMock(mla_cls=Glm5SparseAttention)
        model.model_config.dtype = torch.bfloat16
        model.model_config.hf_config = SimpleNamespace(
            model_type="glm_moe_dsa",
            indexer_types=["full", "shared"],
        )
        model._inner = SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="glm_moe_dsa",
                indexer_types=["full", "shared", "shared", "shared", "full"],
            )
        )
        model.text_config = None
        model.unwrap.return_value = SimpleNamespace(
            layers=[
                SimpleNamespace(self_attn=MagicMock(use_indexer=True, _index_head_dim=128, indexer=None))
                for _ in range(5)
            ]
        )

        info = get_sparse_attention_indexer_cache_info(model, num_blocks=4, block_size=16)

        assert set(info["indexer_cache_by_layers"]) == {0, 4}

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_glm5_pipeline_global_config_extends_indexers_for_mtp(self, _mock_attn_quant):
        model = MagicMock()
        model.num_hidden_layers = 7
        target_indexers = ["full", "shared", "shared", "shared"]
        model.model_config = SimpleNamespace(
            mla_config=SimpleNamespace(mla_cls=Glm5SparseAttention),
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(model_type="glm_moe_dsa", indexer_types=target_indexers),
            mtp_config=SimpleNamespace(num_mtp_layers=3),
            has_draft_spec=lambda: False,
        )
        model._inner = None
        model.text_config = None
        model.unwrap.return_value = SimpleNamespace(
            layers=[
                SimpleNamespace(self_attn=MagicMock(use_indexer=True, _index_head_dim=128, indexer=None))
                for _ in range(7)
            ]
        )

        info = get_sparse_attention_indexer_cache_info(model, num_blocks=4, block_size=16)

        assert set(info["indexer_cache_by_layers"]) == {0, 4, 5, 6}
        assert target_indexers == ["full", "shared", "shared", "shared"]


class TestDsparkKvCacheHelpers:
    def test_non_dspark_cache_keeps_original_block_count(self):
        model = SimpleNamespace(model_config=SimpleNamespace(dspark_config=None))
        assert _resolve_dspark_kv_cache_num_blocks(model, 32, 64, 2, 2000) == 32

    def _make_model(self, sliding_window=128):
        draft_config = SimpleNamespace(
            sliding_window=sliding_window,
            num_key_value_heads=8,
            head_dim=64,
            hidden_size=512,
            num_attention_heads=8,
        )
        model_config = SimpleNamespace(
            dtype=torch.float16,
            mla_config=None,
            hf_config=SimpleNamespace(model_type="qwen3"),
            parallel_config=SimpleNamespace(tensor_parallel_size=8),
            dspark_config=SimpleNamespace(sliding_window=sliding_window),
            has_draft_spec=lambda: True,
            draft_num_layers=lambda: 1,
        )
        return SimpleNamespace(
            num_hidden_layers=1,
            head_dim=64,
            text_config=SimpleNamespace(num_key_value_heads=8),
            model_config=model_config,
            _inner=SimpleNamespace(draft_hf_config=draft_config),
        )

    def test_dspark_draft_cache_uses_sliding_window_blocks(self):
        model = self._make_model(sliding_window=128)

        blocks = _resolve_dspark_kv_cache_num_blocks(
            model,
            num_blocks=32,
            block_size=64,
            batch_size=2,
            total_kv_tokens=2000,
        )

        assert blocks == 4  # ceil(2 requests * 128 tokens / 64)

    def test_draft_window_blocks_round_each_request(self):
        model = self._make_model(sliding_window=130)

        blocks = _resolve_draft_kv_cache_num_blocks(
            model,
            draft_layer_idx=0,
            num_blocks=3,
            block_size=128,
            batch_size=2,
            total_kv_tokens=260,
            request_seq_lens=[130, 130],
        )

        # Each request needs ceil(130 / 128) pages; pages cannot be shared.
        assert blocks == 4

    def test_draft_window_blocks_keep_tail_after_sliding_window(self):
        model = self._make_model(sliding_window=2048)

        blocks = _resolve_draft_kv_cache_num_blocks(
            model,
            draft_layer_idx=0,
            num_blocks=32,
            block_size=128,
            batch_size=2,
            total_kv_tokens=2 * (2048 + 8),
            request_seq_lens=[2048, 2048],
            draft_tail_tokens=8,
        )

        # The ring holds 2048 context slots plus 8 draft slots per request.
        assert blocks == 34

    def test_draft_config_can_use_slots(self):
        class SlotConfig:
            __slots__ = ("dspark_config", "dflash_config")

            def __init__(self):
                self.dspark_config = SimpleNamespace(sliding_window=128)
                self.dflash_config = None

        model = SimpleNamespace(model_config=SlotConfig())

        assert _resolve_draft_kv_cache_num_blocks(model, 0, 32, 64, 2, 2000) == 4

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_dspark_cache_shape_and_per_token_cost_use_window(self, _mock_attn_quant):
        model = self._make_model(sliding_window=128)

        cache_by_layers, cache_per_token = get_kv_cache_info(
            model,
            num_blocks=32,
            block_size=64,
            batch_size=2,
            total_kv_tokens=2000,
        )

        assert tuple(cache_by_layers[0].shape) == (2, 4, 64, 1, 64)
        assert cache_per_token == 2 * 1 * 64 * 2

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_native_deepseek_v41_dspark_uses_single_fp8_latent_window(self, _mock_attn_quant):
        model_config = SimpleNamespace(
            dtype=torch.bfloat16,
            mla_config=None,
            hf_config=SimpleNamespace(model_type="deepseek_v41"),
            parallel_config=SimpleNamespace(tensor_parallel_size=8),
            dspark_config=SimpleNamespace(sliding_window=128, num_draft_layers=3),
            dflash_config=None,
            has_draft_spec=lambda: True,
            draft_num_layers=lambda: 3,
        )
        model = SimpleNamespace(
            num_hidden_layers=3,
            head_dim=512,
            text_config=SimpleNamespace(num_key_value_heads=1),
            model_config=model_config,
            _inner=SimpleNamespace(
                draft_hf_config=None,
                draft=SimpleNamespace(native_dspark=True),
            ),
        )

        cache_by_layers, cache_per_token = get_kv_cache_info(
            model,
            num_blocks=65,
            block_size=128,
            batch_size=1,
            total_kv_tokens=4096,
        )

        assert all(tuple(cache.shape) == (1, 128, 512) for cache in cache_by_layers.values())
        assert all(cache.dtype == torch.float8_e4m3fn for cache in cache_by_layers.values())
        assert cache_per_token == 3 * 512

    def test_dflash_mixed_layer_types_use_per_layer_blocks(self):
        draft_hf = SimpleNamespace(num_key_value_heads=8, head_dim=64, hidden_size=512, num_attention_heads=8)
        model_config = SimpleNamespace(
            dtype=torch.float16,
            mla_config=None,
            hf_config=SimpleNamespace(model_type="qwen3"),
            parallel_config=SimpleNamespace(tensor_parallel_size=8),
            dflash_config=SimpleNamespace(sliding_window=128, layer_types=["sliding_attention", "full_attention"]),
            has_draft_spec=lambda: True,
            draft_num_layers=lambda: 2,
        )
        model = SimpleNamespace(
            num_hidden_layers=2,
            head_dim=64,
            text_config=SimpleNamespace(num_key_value_heads=8),
            model_config=model_config,
            _inner=SimpleNamespace(draft_hf_config=draft_hf),
        )

        assert _resolve_draft_kv_cache_num_blocks(model, 0, 32, 64, 2, 2000) == 4
        assert _resolve_draft_kv_cache_num_blocks(model, 1, 32, 64, 2, 2000) == 32

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_dflash_mixed_layer_cache_shapes(self, _mock_attn_quant):
        draft_hf = SimpleNamespace(num_key_value_heads=8, head_dim=64, hidden_size=512, num_attention_heads=8)
        model_config = SimpleNamespace(
            dtype=torch.float16,
            mla_config=None,
            hf_config=SimpleNamespace(model_type="qwen3"),
            parallel_config=SimpleNamespace(tensor_parallel_size=8),
            dflash_config=SimpleNamespace(sliding_window=128, layer_types=["sliding_attention", "full_attention"]),
            has_draft_spec=lambda: True,
            draft_num_layers=lambda: 2,
        )
        model = SimpleNamespace(
            num_hidden_layers=2,
            head_dim=64,
            text_config=SimpleNamespace(num_key_value_heads=8),
            model_config=model_config,
            _inner=SimpleNamespace(draft_hf_config=draft_hf),
        )

        cache_by_layers, _cache_per_token = get_kv_cache_info(
            model, num_blocks=32, block_size=64, batch_size=2, total_kv_tokens=2000
        )

        assert tuple(cache_by_layers[0].shape) == (2, 4, 64, 1, 64)
        assert tuple(cache_by_layers[1].shape) == (2, 32, 64, 1, 64)

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_dflash_mixed_layer_cache_keeps_tail_and_ignores_target_dcp_shard(self, _mock_attn_quant):
        draft_hf = SimpleNamespace(num_key_value_heads=8, head_dim=64, hidden_size=512, num_attention_heads=8)
        model_config = SimpleNamespace(
            dtype=torch.float16,
            mla_config=SimpleNamespace(),
            hf_config=SimpleNamespace(model_type="qwen3"),
            parallel_config=SimpleNamespace(tensor_parallel_size=8, decode_context_parallel_size=8),
            dflash_config=SimpleNamespace(
                sliding_window=2048,
                layer_types=["sliding_attention", "full_attention"],
            ),
            has_draft_spec=lambda: True,
            draft_num_layers=lambda: 2,
        )
        model = SimpleNamespace(
            num_hidden_layers=2,
            head_dim=64,
            text_config=SimpleNamespace(num_key_value_heads=8),
            model_config=model_config,
            _inner=SimpleNamespace(draft_hf_config=draft_hf),
        )

        cache_by_layers, _cache_per_token = get_kv_cache_info(
            model,
            num_blocks=65,
            block_size=128,
            batch_size=1,
            total_kv_tokens=65544,
            request_seq_lens=[65536],
            draft_tail_tokens=8,
            unsharded_num_blocks=513,
        )

        # The sliding layer keeps its 2048-slot window plus draft block, while
        # the full layer must not inherit the target MLA DCP=8 shard (65 pages).
        assert tuple(cache_by_layers[0].shape) == (2, 17, 128, 1, 64)
        assert tuple(cache_by_layers[1].shape) == (2, 513, 128, 1, 64)


class TestPPDraftKvCacheLayout:
    """PP draft KV cache must follow the draft (Qwen3 GQA) layout, not the target's.

    PipelineModel exposes draft_hf_config from its last stage's speculative
    wrapper; falling back to the target layout silently would mis-size draft
    KV bytes whenever target and draft head configs differ.
    """

    @staticmethod
    def _make_pp_model(draft_cfg=None):
        # 5 target layers (kv_heads=4, head_dim=4) + 2 draft layers (kv_heads=1, head_dim=3)
        model = SimpleNamespace(
            num_hidden_layers=7,
            head_dim=4,
            text_config=SimpleNamespace(num_key_value_heads=4, num_attention_heads=4, hidden_size=16),
        )
        model.model_config = SimpleNamespace(
            mla_config=None,
            dtype=torch.float16,
            hf_config=SimpleNamespace(model_type="fake_decoder"),
            parallel_config=SimpleNamespace(tensor_parallel_size=2),
            dflash_config=SimpleNamespace(),
            draft_num_layers=lambda: 2,
        )
        if draft_cfg is not None:
            # PipelineModel.draft_hf_config surface (resolved from the last stage)
            model.draft_hf_config = draft_cfg
        return model

    @patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=None)
    def test_draft_layers_use_draft_gqa_layout_from_last_stage(self, _mock_quant):
        draft_cfg = SimpleNamespace(
            num_key_value_heads=1,
            num_attention_heads=2,
            hidden_size=8,
            head_dim=3,
        )
        model = self._make_pp_model(draft_cfg)

        cache_by_layers, cache_per_token = get_kv_cache_info(model, num_blocks=4, block_size=16)

        # Target layers keep the target GQA layout: [2, blocks, block, 4/tp=2, head_dim=4]
        assert cache_by_layers[0].shape == (2, 4, 16, 2, 4)
        # Draft layers must use the draft config, NOT the target layout
        assert cache_by_layers[5].shape == (2, 4, 16, 1, 3)
        assert cache_by_layers[6].shape == (2, 4, 16, 1, 3)

        elem = torch.empty((), dtype=torch.float16).element_size()
        target_bytes = 5 * (2 * 4 * 16 * 2 * 4) * elem
        draft_bytes = 2 * (2 * 4 * 16 * 1 * 3) * elem
        assert cache_per_token == (target_bytes + draft_bytes) / (4 * 16)

    def test_unreachable_draft_config_refuses_target_layout_fallback(self):
        model = self._make_pp_model(draft_cfg=None)

        with pytest.raises(UnsupportedPPConfigurationError, match="refusing to allocate draft KV cache"):
            get_kv_cache_info(model, num_blocks=4, block_size=16)


@pytest.mark.parametrize("quantized,expected_bytes", [(False, 1024), (True, 576)])
@pytest.mark.parametrize("ratio", [0, 4, 128])
def test_v4_main_cache_allocation_mixed_bytes(quantized, expected_bytes, ratio):
    from tensor_cast.core.input_generator import get_kv_cache_info

    model = MagicMock()
    model.num_hidden_layers = 1
    model.model_config.mla_config = SimpleNamespace()
    model.model_config.dtype = torch.bfloat16
    model.model_config.hf_config = SimpleNamespace(model_type="deepseek_v4")
    model.model_config.has_draft_spec.return_value = False
    model.text_config = SimpleNamespace(model_type="deepseek_v4", qk_rope_head_dim=64, sliding_window=128)
    model.unwrap.return_value = SimpleNamespace(
        layers=[SimpleNamespace(self_attn=SimpleNamespace(compress_ratio=ratio))]
    )
    quant = MagicMock(get_quant_dtype=lambda: torch.float8_e4m3fn) if quantized else None
    with (
        patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=quant),
        patch("tensor_cast.core.input_generator.kv_cache_excluded_layer_indices", return_value=set()),
        patch("tensor_cast.core.input_generator._resolve_sparse_attention_kv_cache_width", return_value=512),
    ):
        caches, per_token = get_kv_cache_info(model, 256, 16, batch_size=1, total_kv_tokens=4096)
    slots = 128 + (4096 // ratio if ratio else 0)
    slots = (slots + 15) // 16 * 16
    assert caches[0].numel() * caches[0].element_size() == slots * expected_bytes
    assert per_token == slots * expected_bytes / 4096


def _deepseek_v41_vl_model(dp_size=1):
    """DeepSeek V4.1 VL model double for the planner/generator parity tests.

    The vision config carries only the V4.1-specific fields (downsample_ratio
    and its own resize rules) — no spatial_merge_size/temporal_patch_size, so
    the generic Qwen-style budget formula cannot resolve it (PR-1 review
    round 6, zhangzhenyu).
    """
    return SimpleNamespace(
        is_vl_model=True,
        model_id="deepseek-ai/DeepSeek-V4.1",
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v41",
                vision_config=SimpleNamespace(
                    patch_size=22,
                    downsample_ratio=2,
                    in_channels=3,
                    max_wh_ratio=None,
                    min_pixels=0,
                    max_image_tokens=1024,
                ),
            ),
            dtype=torch.bfloat16,
            mtp_config=None,
            parallel_config=SimpleNamespace(data_parallel_size=dp_size, decode_context_parallel_size=1),
        ),
        text_config=SimpleNamespace(model_type="deepseek_v41_text"),
    )


def test_deepseek_v41_planner_budget_matches_dedicated_generator():
    # 544x544 with patch=22, ratio=2: vit 25x25, llm 13x13, span = 13*(13+1)+2
    # = 184 — the reviewer's probe value. The planner budget must reuse the
    # dedicated V4.1 grid/span formula instead of the generic Qwen-style one
    # (which cannot resolve the V4.1 vision config at all).
    from tensor_cast.core.input_generator import (
        generate_image_inputs,
        resolve_multimodal_token_budget,
    )

    model = _deepseek_v41_vl_model()
    generated = generate_image_inputs(model, 1, 544, 544, concurrency=1)
    assert generated["num_image_tokens"] == 184
    assert resolve_multimodal_token_budget(model, 1, 544, 544) == 184
    assert resolve_multimodal_token_budget(model, 2, 544, 544) == 368


@patch("tensor_cast.core.input_generator._get_deepseek_v41_cache_ownership", return_value=None)
@patch("tensor_cast.core.input_generator._get_deepseek_v41_compressed_cache_info", return_value=({}, {}, 0))
@patch("tensor_cast.core.input_generator.get_sparse_attention_indexer_cache_info", return_value={})
@patch("tensor_cast.core.input_generator._get_kv_cache_info", return_value=({}, 0))
def test_varlen_deepseek_v41_keeps_per_rank_images_and_metadata(_mock_kv, _mock_sparse, _mock_comp, _mock_own):
    # DP=2 with two per-rank image requests: the dedicated helper used to
    # divide the already-per-rank concurrency again (1 image instead of 2)
    # and the varlen path omitted the image_token_types/image_token_mask/
    # engram_token_mask contract keys that prepare_multimodal_embeddings
    # requires (PR-1 review round 6, zhangzhenyu).
    from tensor_cast.core.input_generator import RequestInfo, generate_inputs_varlen

    model = _deepseek_v41_vl_model(dp_size=2)
    requests = [
        RequestInfo(
            query_len=64,
            seq_len=64,
            is_decode=False,
            image_batch_size=1,
            image_height=544,
            image_width=544,
        ),
        RequestInfo(
            query_len=64,
            seq_len=64,
            is_decode=False,
            image_batch_size=1,
            image_height=544,
            image_width=544,
        ),
    ]

    inputs = generate_inputs_varlen(model, requests, 128)

    # Two per-rank requests keep two images (25x25 patches each).
    assert inputs["pixel_values"].shape[0] == 2
    assert tuple(inputs["pixel_values"].shape[1:]) == (25 * 25, 3, 22, 22)
    # V4.1 multimodal contract metadata present with matching shapes.
    assert inputs["image_token_types"].shape == inputs["input_ids"].shape
    assert inputs["image_token_mask"].shape == inputs["input_ids"].shape
    assert inputs["engram_token_mask"].shape == inputs["input_ids"].shape
    # Each request's query grows by its own 184 image tokens.
    assert inputs["attention_meta"].query_lens_values == [64 + 184, 64 + 184]


def _fake_heterogeneous_vl_model():
    """Minimal VL model with a Qwen3-VL style vision config for geometry tests."""
    return SimpleNamespace(
        is_vl_model=True,
        model_id="stub-qwen3-vl",
        num_hidden_layers=0,
        unwrap=lambda: SimpleNamespace(layers=[]),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            mtp_config=None,
            parallel_config=SimpleNamespace(
                data_parallel_size=1, tensor_parallel_size=1, decode_context_parallel_size=1
            ),
            mla_config=None,
            hf_config=SimpleNamespace(
                model_type="qwen3_vl",
                vision_config=SimpleNamespace(
                    patch_size=16,
                    spatial_merge_size=2,
                    temporal_patch_size=2,
                    in_channels=3,
                ),
            ),
        ),
    )


def test_heterogeneous_image_inputs_mix_sizes_and_counts():
    from tensor_cast.core.input_generator import generate_image_inputs_for_specs, reset_image_template_cache
    from tensor_cast.core.vision_geometry import ImageSpec

    reset_image_template_cache()
    model = _fake_heterogeneous_vl_model()
    groups = [
        (ImageSpec(1080, 1920),),
        (ImageSpec(720, 1280), ImageSpec(1080, 1920)),
        (),
    ]
    kwargs = generate_image_inputs_for_specs(model, groups, concurrency=2)

    # 1080p -> 8160 patches / 2042 tokens, 720p -> 3520 patches / 882 tokens.
    assert kwargs["image_grid_thw"].tolist() == [[1, 68, 120], [1, 44, 80], [1, 68, 120]]
    assert kwargs["pixel_values"].shape[0] == 8160 + 3520 + 8160
    assert kwargs["num_image_tokens"] == 2042 + (882 + 2042)
    # Per-request totals drive each row's own length growth.
    assert kwargs["per_request_image_tokens"] == [2042, 882 + 2042, 0]


def test_heterogeneous_image_inputs_report_per_image_offsets():
    from tensor_cast.core.input_generator import generate_image_inputs_for_specs, reset_image_template_cache
    from tensor_cast.core.vision_geometry import ImageSpec

    reset_image_template_cache()
    model = _fake_heterogeneous_vl_model()
    kwargs = generate_image_inputs_for_specs(model, [(ImageSpec(720, 1280), ImageSpec(1080, 1920))], concurrency=1)
    per_image = kwargs["per_image"]
    assert [entry["grid_thw"] for entry in per_image] == [[1, 44, 80], [1, 68, 120]]
    assert per_image[0]["text_offset"] == 0
    assert per_image[1]["text_offset"] == per_image[0]["placeholder_len"]


def test_heterogeneous_image_inputs_match_the_uniform_path_for_one_size():
    from tensor_cast.core.input_generator import (
        generate_image_inputs,
        generate_image_inputs_for_specs,
        reset_image_template_cache,
    )
    from tensor_cast.core.vision_geometry import ImageSpec

    reset_image_template_cache()
    model = _fake_heterogeneous_vl_model()
    uniform = generate_image_inputs(model, 2, 1080, 1920, 1)
    hetero = generate_image_inputs_for_specs(model, [(ImageSpec(1080, 1920), ImageSpec(1080, 1920))], concurrency=1)
    assert uniform["num_image_tokens"] == hetero["num_image_tokens"]
    assert uniform["pixel_values"].shape == hetero["pixel_values"].shape
    assert uniform["image_grid_thw"].tolist() == hetero["image_grid_thw"].tolist()


def test_heterogeneous_image_inputs_reject_deepseek_v41():
    from tensor_cast.core.input_generator import generate_image_inputs_for_specs
    from tensor_cast.core.vision_geometry import ImageSpec

    model = _fake_heterogeneous_vl_model()
    model.model_config.hf_config.model_type = "deepseek_v41"
    with pytest.raises(ValueError, match="deepseek_v41"):
        generate_image_inputs_for_specs(model, [(ImageSpec(1080, 1920),)], concurrency=1)


def test_specs_from_scalars_contract():
    from tensor_cast.core.vision_geometry import specs_from_scalars

    assert specs_from_scalars(None, None, None) == ()
    assert specs_from_scalars(0, None, None) == ()
    assert len(specs_from_scalars(3, 1080, 1920)) == 3
    with pytest.raises(ValueError, match="partial image geometry"):
        specs_from_scalars(1, None, 1920)


def test_specs_path_replicates_the_template_for_every_request():
    """F2: one group per request; a 3-request forward needs 3x the images."""
    from tensor_cast.core.input_generator import (
        generate_inputs,
        reset_image_template_cache,
    )
    from tensor_cast.core.vision_geometry import ImageSpec

    reset_image_template_cache()
    model = _fake_heterogeneous_vl_model()
    request = RequestInfo(
        query_len=8,
        seq_len=8,
        num_input_tokens=8,
        num_output_tokens=2,
        is_decode=False,
        images=(ImageSpec(1080, 1920), ImageSpec(720, 1280)),
        concurrency=3,
    )
    kwargs = generate_inputs(model, [request] * 3, block_size=128)

    # 3 requests x 2 images = 6 grid rows, matching the replicated scalar path.
    assert len(kwargs["image_grid_thw"]) == 6
    assert kwargs["pixel_values"].shape[0] == 3 * (8160 + 3520)
    # The language side must grow by ONE request's image tokens (1080p 2042 +
    # 720p 882), not by the whole-batch total (review: stormchasingg).
    meta = kwargs["attention_meta"]
    assert meta.seq_lens_values == [8 + 2042 + 882] * 3
    assert meta.query_lens_values == [8 + 2042 + 882] * 3


def test_image_groups_follow_per_rank_requests_under_data_parallelism():
    """DP>1: the image groups must match this rank's language requests (F2)."""
    from tensor_cast.core.input_generator import (
        generate_inputs,
        reset_image_template_cache,
    )
    from tensor_cast.core.vision_geometry import ImageSpec

    reset_image_template_cache()
    model = _fake_heterogeneous_vl_model()
    try:
        for dp, expected_requests, expected_rows in ((1, 3, 6), (2, 2, 4)):
            model.model_config.parallel_config.data_parallel_size = dp
            request = RequestInfo(
                query_len=8,
                seq_len=8,
                num_input_tokens=8,
                num_output_tokens=2,
                is_decode=False,
                images=(ImageSpec(1080, 1920), ImageSpec(720, 1280)),
                concurrency=3,
            )
            kwargs = generate_inputs(model, [request] * 3, block_size=128)
            meta = kwargs["attention_meta"]
            assert len(meta.seq_lens_values) == expected_requests
            assert len(kwargs["image_grid_thw"]) == expected_rows
    finally:
        model.model_config.parallel_config.data_parallel_size = 1


@pytest.mark.parametrize("generate_fn", [generate_inputs, generate_inputs_varlen])
def test_kimi_pcp_short_prefill_pads_physical_length_only(
    qwen3_32b_lmhead_attention_transformer, generate_fn, monkeypatch
):
    model = qwen3_32b_lmhead_attention_transformer
    monkeypatch.setattr(model.model_config.hf_config, "model_type", "kimi_k31")
    monkeypatch.setattr(model.model_config.parallel_config, "prefill_context_parallel_size", 8)
    monkeypatch.setattr(model.parallel_group_manager, "pcp_group", SimpleNamespace(world_size=8))
    request = RequestInfo(query_len=1, seq_len=128, context_length=127, concurrency=1, is_decode=False)
    inputs = generate_fn(model, [request], block_size=128)
    meta = inputs["attention_meta"]
    assert meta.query_lens_values == [2]
    assert meta.seq_lens_values == [129]
    assert meta.max_total_seq_len == 129
    assert meta.block_table_tensor.size(-1) == 2
    assert meta.pcp_layout.query_lens == (1,)
    assert meta.pcp_layout.seq_lens == (128,)
    assert meta.pcp_global_seq_lens.tolist() == [128]


@pytest.mark.parametrize(
    "generate_fn,query_len,mixed",
    [
        (generate_inputs, 1, False),
        (generate_inputs, 4, False),
        (generate_inputs_varlen, 1, False),
        (generate_inputs_varlen, 4, False),
        (generate_inputs_varlen, 1, True),
    ],
)
def test_kimi_pcp_rejects_decode_requests(
    qwen3_32b_lmhead_attention_transformer, generate_fn, query_len, mixed, monkeypatch
):
    from tensor_cast.core.pcp import UnsupportedPCPConfigurationError

    model = qwen3_32b_lmhead_attention_transformer
    monkeypatch.setattr(model.model_config.hf_config, "model_type", "kimi_k31")
    monkeypatch.setattr(model.model_config.parallel_config, "prefill_context_parallel_size", 8)
    if query_len == 4:
        monkeypatch.setattr("tensor_cast.core.input_generator._mtp_token_count", lambda _: 3)
    requests = [RequestInfo(query_len=query_len, seq_len=128, concurrency=1, is_decode=True)]
    if mixed:
        requests.insert(0, RequestInfo(query_len=16, seq_len=16, concurrency=1, is_decode=False))
    with pytest.raises(UnsupportedPCPConfigurationError, match="supports pure Prefill only"):
        generate_fn(model, requests, block_size=128)


@pytest.mark.parametrize("working_dtype", [torch.bfloat16, torch.float16])
def test_pp_fp8_target_preserves_generic_gqa_draft_cache_dtype(working_dtype):
    draft_cfg = SimpleNamespace(num_key_value_heads=1, num_attention_heads=2, hidden_size=8, head_dim=3)
    model = TestPPDraftKvCacheLayout._make_pp_model(draft_cfg)
    model.model_config.dtype = working_dtype
    fp8_config = SimpleNamespace(get_quant_dtype=lambda: torch.float8_e4m3fn, is_mxfp_kv=False)
    with patch("tensor_cast.core.input_generator.get_attention_quant_config", return_value=fp8_config):
        caches, per_token = get_kv_cache_info(model, num_blocks=4, block_size=16)
    assert all(caches[i].dtype == torch.float8_e4m3fn for i in range(5))
    assert all(caches[i].dtype == working_dtype for i in (5, 6))
    assert per_token == sum(t.numel() * t.element_size() for t in caches.values()) / (4 * 16)
