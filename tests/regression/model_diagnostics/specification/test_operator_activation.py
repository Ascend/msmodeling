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

"""Semantic operator activation policy tests."""

from dataclasses import replace

import pytest

from tools.model_diagnostics.domain import (
    ExecutionPhase,
    ModelRunContext,
    ParallelContext,
    TheoryOperatorSpec,
)
from tools.model_diagnostics.specification.builtin_activation import (
    DsaEnabledActivation,
    DsaExpandedActivation,
    DsaExpandedCompiledActivation,
    DsaExpandedEagerActivation,
    ExplicitMoeGateActivation,
    KimiNonTextPrefillActivation,
    KimiTextPrefillActivation,
    LmHeadTokenSelectionActivation,
    MlaPrefillKvProjectionActivation,
    MlapoDisabledCompiledActivation,
    MlapoDisabledEagerActivation,
    MtpEnabledActivation,
    NonMtpLmHeadActivation,
    Qwen35DenseFfnActivation,
    Qwen35LinearGdnActivation,
    Qwen35MoeFfnActivation,
    Qwen35MergedSharedGateActivation,
    Qwen35SeparateSharedGateActivation,
    VisionPrefillActivation,
)
from tools.model_diagnostics.specification.errors import SpecificationLoadError
from tools.model_diagnostics.specification.mtp_window import parse_num_mtp_tokens
from tools.model_diagnostics.specification.operator_activation import (
    OperatorActivationRegistry,
    OperatorActivationRequest,
)


def _request(
    *,
    phase: ExecutionPhase,
    query_length: int,
    num_mtp_tokens: object,
    model_config: dict[str, object] | None = None,
    parallel: ParallelContext | None = None,
) -> OperatorActivationRequest:
    context = ModelRunContext(
        model_name="test",
        entrypoint="text_generate",
        phase=phase,
        batch_size=1,
        query_length=query_length,
        context_length=None,
        parallel=parallel or ParallelContext(),
        model_config={"num_mtp_tokens": num_mtp_tokens, **(model_config or {})},
        quantization_config={},
    )
    return OperatorActivationRequest(
        spec_id="test_v1",
        model_category="test",
        region_id="output",
        stage_id="lm_head",
        operator=TheoryOperatorSpec(operator_name="selection"),
        context=context,
    )


@pytest.mark.parametrize(
    ("phase", "query_length", "num_mtp_tokens", "expected"),
    (
        (ExecutionPhase.PREFILL, 4, 0, True),
        (ExecutionPhase.DECODE, 1, 0, False),
        (ExecutionPhase.DECODE, 3, 2, False),
        (ExecutionPhase.DECODE, 2, 2, False),
    ),
)
def test_lm_head_token_selection_activation(
    phase: ExecutionPhase,
    query_length: int,
    num_mtp_tokens: int,
    expected: bool,
) -> None:
    assert (
        LmHeadTokenSelectionActivation().is_active(
            _request(
                phase=phase,
                query_length=query_length,
                num_mtp_tokens=num_mtp_tokens,
            )
        )
        is expected
    )


@pytest.mark.parametrize(
    ("phase", "query_length", "num_mtp_tokens", "expected"),
    (
        (ExecutionPhase.PREFILL, 4, 2, False),
        (ExecutionPhase.DECODE, 1, 0, False),
        (ExecutionPhase.DECODE, 3, 2, True),
        (ExecutionPhase.DECODE, 2, 2, False),
    ),
)
def test_mtp_enabled_activation(
    phase: ExecutionPhase,
    query_length: int,
    num_mtp_tokens: int,
    expected: bool,
) -> None:
    assert (
        MtpEnabledActivation().is_active(
            _request(
                phase=phase,
                query_length=query_length,
                num_mtp_tokens=num_mtp_tokens,
            )
        )
        is expected
    )


@pytest.mark.parametrize(
    ("phase", "query_length", "num_mtp_tokens", "expected"),
    (
        (ExecutionPhase.PREFILL, 4, 2, True),
        (ExecutionPhase.DECODE, 1, 0, True),
        (ExecutionPhase.DECODE, 3, 2, False),
    ),
)
def test_non_mtp_lm_head_activation(
    phase: ExecutionPhase,
    query_length: int,
    num_mtp_tokens: int,
    expected: bool,
) -> None:
    assert (
        NonMtpLmHeadActivation().is_active(
            _request(
                phase=phase,
                query_length=query_length,
                num_mtp_tokens=num_mtp_tokens,
            )
        )
        is expected
    )


@pytest.mark.parametrize(
    ("phase", "image_config", "expected"),
    (
        (
            ExecutionPhase.PREFILL,
            {"image_batch_size": 1, "image_height": 224, "image_width": 224},
            True,
        ),
        (ExecutionPhase.DECODE, {"image_batch_size": 1, "image_height": 224, "image_width": 224}, False),
        (ExecutionPhase.PREFILL, {"image_batch_size": 1}, False),
        (ExecutionPhase.PREFILL, {"image_batch_size": 1, "image_height": 224}, False),
    ),
)
def test_vision_prefill_requires_complete_image_dimensions(
    phase: ExecutionPhase,
    image_config: dict[str, object],
    expected: bool,
) -> None:
    request = _request(
        phase=phase,
        query_length=30,
        num_mtp_tokens=0,
        model_config=image_config,
    )

    assert VisionPrefillActivation().is_active(request) is expected


@pytest.mark.parametrize(
    ("phase", "image_config", "text_prefill", "non_text_prefill"),
    (
        (ExecutionPhase.PREFILL, {}, True, False),
        (
            ExecutionPhase.PREFILL,
            {"image_batch_size": 1, "image_height": 224, "image_width": 224},
            False,
            True,
        ),
        (ExecutionPhase.DECODE, {}, False, True),
    ),
)
def test_kimi_lm_head_path_activation(
    phase: ExecutionPhase,
    image_config: dict[str, object],
    text_prefill: bool,
    non_text_prefill: bool,
) -> None:
    request = _request(
        phase=phase,
        query_length=2,
        num_mtp_tokens=0,
        model_config={"model_type": "kimi_k25", **image_config},
    )

    assert KimiTextPrefillActivation().is_active(request) is text_prefill
    assert KimiNonTextPrefillActivation().is_active(request) is non_text_prefill


@pytest.mark.parametrize(("index_topk", "expected"), ((None, False), (2048, True)))
def test_dsa_enabled_activation(index_topk: int | None, expected: bool) -> None:
    request = _request(
        phase=ExecutionPhase.PREFILL,
        query_length=2,
        num_mtp_tokens=0,
        model_config={} if index_topk is None else {"index_topk": index_topk},
    )

    assert DsaEnabledActivation().is_active(request) is expected


@pytest.mark.parametrize(
    ("model_config", "expected"),
    (
        ({"model_type": "glm_moe_dsa", "torch_dtype": "bfloat16"}, False),
        ({"model_type": "glm_moe_dsa", "torch_dtype": "bfloat16", "index_topk": 2048}, True),
        ({"model_type": "glm_moe_dsa", "dsa_indexer_cache_dtype": "float8_e4m3fn", "index_topk": 2048}, True),
        ({"model_type": "deepseek_v3", "torch_dtype": "bfloat16", "index_topk": 2048}, False),
    ),
)
def test_dsa_expanded_requires_dsa_topk(model_config: dict[str, object], expected: bool) -> None:
    request = _request(
        phase=ExecutionPhase.PREFILL,
        query_length=2,
        num_mtp_tokens=0,
        model_config=model_config,
    )

    assert DsaExpandedActivation().is_active(request) is expected


@pytest.mark.parametrize(
    ("phase", "expected"),
    ((ExecutionPhase.PREFILL, True), (ExecutionPhase.DECODE, False)),
)
def test_mla_prefill_kv_projection_activation(phase: ExecutionPhase, expected: bool) -> None:
    request = _request(phase=phase, query_length=2, num_mtp_tokens=0)

    assert MlaPrefillKvProjectionActivation().is_active(request) is expected


@pytest.mark.parametrize(("model_type", "expected"), (("kimi_k2", False), ("deepseek_v3", True)))
def test_explicit_moe_gate_activation(model_type: str, expected: bool) -> None:
    request = _request(
        phase=ExecutionPhase.PREFILL,
        query_length=2,
        num_mtp_tokens=0,
        model_config={"model_type": model_type},
    )

    assert ExplicitMoeGateActivation().is_active(request) is expected


@pytest.mark.parametrize(
    ("model_type", "dense_ffn", "moe_ffn"),
    (
        ("qwen3_5_text", True, False),
        ("qwen3_5_moe_text", False, True),
        ("qwen3_next", False, True),
        ("qwen3", False, False),
    ),
)
def test_qwen35_ffn_stage_activation(
    model_type: str,
    dense_ffn: bool,
    moe_ffn: bool,
) -> None:
    request = _request(
        phase=ExecutionPhase.PREFILL,
        query_length=2,
        num_mtp_tokens=0,
        model_config={"model_type": model_type},
    )

    assert Qwen35DenseFfnActivation().is_active(request) is dense_ffn
    assert Qwen35MoeFfnActivation().is_active(request) is moe_ffn


@pytest.mark.parametrize(
    ("model_type", "gdn"),
    (
        ("qwen3_5_text", True),
        ("qwen3_5_moe_text", True),
        ("qwen3_next", True),
    ),
)
def test_qwen35_linear_stage_activation(
    model_type: str,
    gdn: bool,
) -> None:
    request = _request(
        phase=ExecutionPhase.PREFILL,
        query_length=2,
        num_mtp_tokens=0,
        model_config={"model_type": model_type},
    )

    assert Qwen35LinearGdnActivation().is_active(request) is gdn


@pytest.mark.parametrize("model_type", ("qwen3_5_moe_text", "qwen3_next", "qwen3_moe"))
@pytest.mark.parametrize("shared_global_tp", (False, True))
@pytest.mark.parametrize("compiled", (False, True))
@pytest.mark.parametrize("action", ("DISABLED", "W8A8_DYNAMIC"))
def test_qwen_shared_gate_activation(model_type, shared_global_tp, compiled, action) -> None:
    request = _request(
        phase=ExecutionPhase.PREFILL,
        query_length=3,
        num_mtp_tokens=0,
        model_config={
            "model_type": model_type,
            "shared_expert_global_tp": shared_global_tp,
            "features": ("compiled",) if compiled else (),
        },
    )
    request = replace(request, context=replace(request.context, quantization_config={"action": action}))
    merged = model_type in {"qwen3_5_moe_text", "qwen3_next"} and shared_global_tp and compiled and action == "DISABLED"
    assert Qwen35MergedSharedGateActivation().is_active(request) is merged
    assert Qwen35SeparateSharedGateActivation().is_active(request) is not merged


@pytest.mark.parametrize("invalid", (-1, True, "2"))
def test_mtp_helpers_reject_invalid_mtp_count(invalid: object) -> None:
    context = _request(
        phase=ExecutionPhase.DECODE,
        query_length=3,
        num_mtp_tokens=invalid,
    ).context
    with pytest.raises(SpecificationLoadError, match="num_mtp_tokens"):
        parse_num_mtp_tokens(context)


def test_activation_registry_rejects_duplicate_and_unknown_ids() -> None:
    registry = OperatorActivationRegistry()
    policy = LmHeadTokenSelectionActivation()
    registry.register(policy)

    assert registry.resolve(policy.policy_id) is policy
    with pytest.raises(ValueError, match="duplicate"):
        registry.register(policy)
    with pytest.raises(KeyError, match="unregistered"):
        registry.resolve("missing")


@pytest.mark.parametrize(
    ("compiled", "enabled"),
    ((False, False), (True, False), (False, True), (True, True)),
)
def test_mlapo_local_merge_activation_is_compile_specific(compiled: bool, enabled: bool) -> None:
    request = _request(
        phase=ExecutionPhase.PREFILL,
        query_length=2,
        num_mtp_tokens=0,
        model_config={"enable_mlapo": enabled, "features": ("compiled",) if compiled else ()},
    )
    assert MlapoDisabledCompiledActivation().is_active(request) is (compiled and not enabled)
    assert MlapoDisabledEagerActivation().is_active(request) is (not compiled and not enabled)


@pytest.mark.parametrize("compiled", [False, True])
def test_dsa_expanded_projection_layout_follows_compile_mode(compiled: bool) -> None:
    request = _request(
        phase=ExecutionPhase.PREFILL,
        query_length=2,
        num_mtp_tokens=0,
        model_config={
            "model_type": "glm_moe_dsa",
            "index_topk": 2048,
            "features": ("compiled",) if compiled else (),
        },
    )
    assert DsaExpandedCompiledActivation().is_active(request) is compiled
    assert DsaExpandedEagerActivation().is_active(request) is not compiled
