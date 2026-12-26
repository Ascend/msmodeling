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

"""Cross-field validators for CLI/WebUI parameter registry.

Validators check relationships between multiple parameters.
Return None on success, str (error message) on failure.
"""

import json
import logging
import math
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def prefill_decode_mutex(params: dict[str, Any], provided: set[str]) -> str | None:
    """--prefill and --decode are mutually exclusive.

    When neither is set, prefill is assumed (backward compatible).
    An info-level log is emitted to encourage explicit phase specification,
    but this is NOT an error — it's the documented default path.

    Note: CLI uses store_true flags (presence in ``provided`` is sufficient).
    Web UI may have default values (e.g., prefill=True by default), so we also
    check actual param values to catch cases where both end up True even if
    only one was explicitly touched (prevents validation bypass in Web UI).

    Args:
        params: Dict keyed by kebab-case param names.
        provided: Set of explicitly passed kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    # Check actual values (catches Web UI defaults + explicit touches)
    prefill_val = params.get("prefill")
    decode_val = params.get("decode")
    prefill_on = prefill_val is True or ("prefill" in provided and bool(prefill_val))
    decode_on = decode_val is True or ("decode" in provided and bool(decode_val))

    if prefill_on and decode_on:
        return "--prefill and --decode are mutually exclusive; pass exactly one"
    if not prefill_on and not decode_on:
        # Info-level: this is the backward-compatible default path, not an error.
        # All existing scripts/CI that omit both flags will see this message.
        logger.warning(
            "Neither --prefill nor --decode specified; defaulting to prefill phase. "
            "Consider passing --prefill or --decode explicitly for clarity."
        )
    return None


def product_eq_num_devices(params: dict[str, Any]) -> str | None:
    """tp_size × dp_size × pp_size × pcp_size == num_devices.

    PCP expands the world size (``world = PCP × TP × DP × PP``), so it must be
    part of the product. It defaults to 1 and is absent from modules that do
    not expose the flag.

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    num_devices = params.get("num-devices")
    if not num_devices or not isinstance(num_devices, (int, float)):
        return None

    tp = params.get("tp-size")
    if not tp or not isinstance(tp, (int, float)):
        return None

    pp = params.get("pp-size") or 1
    pcp = params.get("pcp-size") or 1
    dp = params.get("dp-size")

    # dp is optional: if not provided, derive it
    if dp is None or dp == "":
        dp = num_devices // (tp * pp * pcp)

    if tp * dp * pp * pcp == num_devices:
        return None
    return f"tp_size({tp}) × dp_size({dp}) × pp_size({pp}) × pcp_size({pcp}) must equal num_devices({num_devices})"


def pp_layer_partitions(params: dict[str, Any]) -> str | None:
    """Validate the flat text-generation CLI partition; the planner checks the layer sum."""
    raw = params.get("pp-layer-partitions")
    if raw is None:
        return None
    try:
        counts = json.loads(raw)
    except json.JSONDecodeError as exc:
        return f"--pp-layer-partitions must be valid JSON: {exc}"
    if not isinstance(counts, list) or not counts or any(type(n) is not int or n <= 0 for n in counts):
        return "--pp-layer-partitions must be a flat JSON list of positive integers, e.g. '[42, 36]'"
    pp_size = params.get("pp-size") or 1
    if pp_size <= 1 or len(counts) != pp_size:
        return "--pp-layer-partitions length must equal --pp-size, which must be greater than 1"
    return None


def moe_product_eq_num_devices(params: dict[str, Any]) -> str | None:
    """MoE parallel groups partition the token domain of each pipeline stage.

    The MoE token domain is ``DP × PCP × TP``: PCP ranks produce distinct
    prefill tokens and therefore take part in expert dispatch, so PCP stays
    inside the stage domain (matching vllm-ascend MC2/EP). It is not divided
    out the way ordinary data parallelism is.
    """
    num_devices = params.get("num-devices")
    if not num_devices or not isinstance(num_devices, (int, float)):
        return None

    pp = params.get("pp-size") or 1
    if num_devices % pp:
        return f"num_devices({num_devices}) must be divisible by pp_size({pp})"
    stage_devices = num_devices // pp
    ep = params.get("ep-size") or 1
    moe_dp = params.get("moe-dp-size")
    moe_tp = params.get("moe-tp-size")

    # moe_dp is optional: if not provided, default to 1
    if moe_dp is None or moe_dp == "":
        moe_dp = 1

    # moe_tp is optional: if not provided, derive it
    if moe_tp is None or moe_tp == "":
        moe_tp = stage_devices // (ep * moe_dp)

    if moe_tp * moe_dp * ep == stage_devices:
        return None
    return (
        f"moe_tp({moe_tp}) × moe_dp({moe_dp}) × ep({ep}) must equal "
        f"num_devices({num_devices}) / pp_size({pp}) = {stage_devices}"
    )


def per_layer_product_eq_num_devices(params: dict[str, Any]) -> str | None:
    """Per-layer TP×DP==num_devices/(PP×PCP) for o_proj/mlp/lmhead.

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    num_devices = params.get("num-devices")
    if not num_devices or not isinstance(num_devices, (int, float)):
        return None

    pp = params.get("pp-size") or 1
    pcp = params.get("pcp-size") or 1
    if num_devices % (pp * pcp):
        return f"num_devices({num_devices}) must be divisible by pp_size({pp}) × pcp_size({pcp})"
    domain_devices = num_devices // (pp * pcp)
    groups = [
        ("o-proj-tp-size", "o-proj-dp-size", "o_proj"),
        ("mlp-tp-size", "mlp-dp-size", "mlp"),
        ("lmhead-tp-size", "lmhead-dp-size", "lmhead"),
    ]

    for tp_field, dp_field, name in groups:
        tp_raw = params.get(tp_field)
        dp_raw = params.get(dp_field)

        # Skip if both are null/empty
        if (tp_raw is None or tp_raw == "") and (dp_raw is None or dp_raw == ""):
            continue

        tp = (params.get("tp-size") or 1) if (tp_raw is None or tp_raw == "") else tp_raw
        dp = (domain_devices // tp) if (dp_raw is None or dp_raw == "") else dp_raw

        if tp * dp != domain_devices:
            return (
                f"{name}: {tp_field}({tp}) × {dp_field}({dp}) must equal "
                f"num_devices({num_devices}) / (pp_size({pp}) × pcp_size({pcp})) = {domain_devices}"
            )

    return None


def effective_len_ge1(params: dict[str, Any]) -> str | None:
    """length - floor(length × prefix_cache_hit_rate) ≥ 1.

    Mirrors UserInputConfig.get_request_info: the cached prefix is floored
    first, then subtracted from the full length. Decode phase ignores the
    hit rate (get_effective_prefix_cache_hit_rate returns 0.0 for decode).

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    # Try query_length first (text_generate), then input_length (throughput)
    # Use explicit None check to handle falsy values (0, 0.0) correctly
    length = params.get("query-length")
    if length is None:
        length = params.get("input-length")
    if not length or not isinstance(length, (int, float)):
        return None

    rate = params.get("prefix-cache-hit-rate")
    if rate is None:
        rate = 0
    if params.get("decode") is True:
        rate = 0
    effective = length - math.floor(length * rate)

    if effective >= 1:
        return None
    return f"effective length must be ≥ 1 (got {effective}); lower prefix_cache_hit_rate or raise length"


def shared_expert_mutex(params: dict[str, Any]) -> str | None:
    """Check external shared experts against DP-axis local TP."""
    if (params.get("shared-expert-tp-size") or 1) > 1 and (
        params.get("host-external-shared-experts") or params.get("enable-external-shared-experts")
    ):
        return "Shared expert local TP is incompatible with external shared experts"
    return None


def _expert_placement_requires_ep(params: dict[str, Any], flag: str, message: str) -> str | None:
    """Return *message* when boolean *flag* is set without expert parallelism."""
    if params.get(flag) is True:
        ep_size = params.get("ep-size")
        if not ep_size or ep_size <= 1:
            return message
    return None


def redundant_experts_require_ep(params: dict[str, Any]) -> str | None:
    """enable_redundant_experts needs EP>1 (redundant experts pad an EP group).

    Kept as its own validator so the Web UI highlights the flag that actually
    failed: VALIDATOR_UI maps one validator name to its own field list.

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    return _expert_placement_requires_ep(
        params,
        "enable-redundant-experts",
        "enable_redundant_experts requires ep_size > 1 (redundant experts pad an expert-parallel group)",
    )


def external_shared_experts_require_ep(params: dict[str, Any]) -> str | None:
    """enable_external_shared_experts needs EP>1 (it reserves ranks in the group).

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    return _expert_placement_requires_ep(
        params,
        "enable-external-shared-experts",
        "enable_external_shared_experts requires ep_size > 1 "
        "(external shared experts reserve ranks inside the EP group)",
    )


def lte_num_devices(params: dict[str, Any], field_name: str) -> str | None:
    """Field-level: value ≤ num_devices.

    Args:
        params: Dict keyed by kebab-case param names.
        field_name: The field to check.

    Returns:
        None if valid, error message string if invalid.
    """
    num_devices = params.get("num-devices") or 0
    value = params.get(field_name)

    if value is None or value == "":
        return None

    # Normalize to list
    if isinstance(value, (int, float)):
        values = [value]
    elif isinstance(value, str):
        values = [v for v in value.replace(",", " ").split() if v]
    else:
        values = value

    # Check all values ≤ num_devices
    for v in values:
        if float(v) > num_devices:
            return f"{field_name} must be ≤ num_devices({num_devices}), got {v}"

    return None


def divides_num_devices(params: dict[str, Any], field_name: str) -> str | None:
    """Field-level: num_devices % value == 0.

    Args:
        params: Dict keyed by kebab-case param names.
        field_name: The field to check.

    Returns:
        None if valid, error message string if invalid.
    """
    num_devices = params.get("num-devices")
    value = params.get(field_name)

    if not num_devices or not value:
        return None

    if float(value) == 0:
        return f"{field_name} cannot be 0"

    if num_devices % float(value) != 0:
        return f"num_devices({num_devices}) must be divisible by {field_name}({value})"

    return None


def positive_integer_if_provided(params: dict[str, Any], field_name: str) -> str | None:
    """Field-level: null/empty allowed, else a positive integer.

    Args:
        params: Dict keyed by kebab-case param names.
        field_name: The field to check.

    Returns:
        None if valid, error message string if invalid.
    """
    value = params.get(field_name)

    if value is None or value == "":
        return None

    try:
        n = int(value)
        if n <= 0:
            return f"{field_name} must be a positive integer, got {value}"
    except (ValueError, TypeError):
        return f"{field_name} must be a positive integer, got {value}"

    return None


# ── throughput_optimizer validators ───────────────────────────────────


def valid_parallel_combo(params: dict[str, Any]) -> str | None:
    """At least one (tp, ep, moe_dp) combo valid under num_devices.

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    num_devices = params.get("num-devices")
    if not num_devices or num_devices <= 0:
        return None

    def _as_list(v: Any) -> list:
        if v is None or v == "":
            return []
        if isinstance(v, (list, tuple)):
            return list(v)
        if isinstance(v, str):
            return [x for x in v.replace(",", " ").split() if x]
        return [v]

    tp_sizes = _as_list(params.get("tp-sizes"))
    ep_sizes = _as_list(params.get("ep-sizes"))
    moe_dp_sizes = _as_list(params.get("moe-dp-sizes"))

    if not tp_sizes and not ep_sizes and not moe_dp_sizes:
        return None

    for tp in tp_sizes or [1]:
        for ep in ep_sizes or [1]:
            for moe_dp in moe_dp_sizes or [1]:
                try:
                    num_tp = int(tp)
                    num_ep = int(ep)
                    num_moe_dp = int(moe_dp)
                except (ValueError, TypeError):
                    continue
                if num_tp == 0 or num_ep == 0:
                    continue
                valid_tp = num_devices % num_tp == 0
                valid_ep = num_devices % num_ep == 0
                valid_moe_dp = num_moe_dp == 0 or num_devices % (num_ep * num_moe_dp) == 0
                if valid_tp and valid_ep and valid_moe_dp:
                    return None
    return (
        f"no valid parallel combination under num_devices({num_devices}): "
        "every (tp, ep, moe_dp) candidate is invalid; adjust tp_sizes/ep_sizes/"
        "moe_dp_sizes or num_devices"
    )


def effective_len_ge1_to(params: dict[str, Any]) -> str | None:
    """input_length - floor(input_length × prefix_cache_hit_rate) ≥ 1 (throughput variant).

    Mirrors OptimizerData.get_effective_input_length: floor the cached prefix
    first, then subtract. input_length is the prefill-side length, so the hit
    rate always applies (no decode phase flag in throughput_optimizer).

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    length = params.get("input-length")
    if not length:
        return None
    # Use explicit None check to handle falsy values (0.0) correctly
    rate = params.get("prefix-cache-hit-rate")
    if rate is None:
        rate = 0
    try:
        # input-length may be a YAML distribution path (string); int() raises
        # and the check is skipped for that case.
        length_int = int(length)
        effective = length_int - math.floor(length_int * float(rate))
    except (ValueError, TypeError):
        return None
    if effective >= 1:
        return None
    return f"effective input length must be ≥ 1 (got {effective}); lower prefix_cache_hit_rate or raise input_length"


def pd_ratio_mutex_disagg(params: dict[str, Any]) -> str | None:
    """enable_optimize_prefill_decode_ratio XOR disagg.

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    if params.get("enable-optimize-prefill-decode-ratio") is True and params.get("disagg") is True:
        return "PD-ratio optimization cannot be used together with disagg"
    return None


def mtp_tokens_vs_acceptance_rate(params: dict[str, Any]) -> str | None:
    """num_mtp_tokens ≤ len(mtp_acceptance_rate) + 1.

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    n = params.get("num-mtp-tokens")
    if not n:
        return None
    # Normalize to list (argparse nargs="+" always gives a list)
    if isinstance(n, (list, tuple)):
        values = [int(x) for x in n if x]
    else:
        values = [int(n)]
    if not values:
        return None
    raw = params.get("mtp-acceptance-rates")
    if isinstance(raw, (list, tuple)):
        items = list(raw)
    elif isinstance(raw, str):
        items = [x for x in raw.replace(",", " ").split() if x]
    else:
        items = []
    max_n = max(values)
    if max_n <= len(items) + 1:
        return None
    return f"num_mtp_tokens({max_n}) must be ≤ len(mtp_acceptance_rate)+1 ({len(items) + 1})"


# ── video_generate validators ──────────────────────────────────────────


def cfg_parallel_requires_world_size_2(params: dict[str, Any]) -> str | None:
    """use_cfg && cfg_parallel requires world_size ≥ 2.

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    use_cfg = params.get("use-cfg") is True
    cfg_parallel = params.get("cfg-parallel") is True
    world_size = params.get("num-devices")
    if use_cfg and cfg_parallel and (not world_size or int(world_size) < 2):
        return "cfg_parallel requires world_size ≥ 2"
    return None


def cfg_parallel_requires_use_cfg(params: dict[str, Any]) -> str | None:
    """cfg_parallel=True requires use_cfg=True.

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    cfg_parallel = params.get("cfg-parallel") is True
    use_cfg = params.get("use-cfg") is True
    if cfg_parallel and not use_cfg:
        return "cfg-parallel requires use-cfg to be enabled"
    return None


def num_devices_matches_ulysses_size(params: dict[str, Any]) -> str | None:
    """num_devices == ulysses_size, or 2 * ulysses_size with cfg_parallel.

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    num_devices = params.get("num-devices")
    ulysses_size = params.get("ulysses-size")
    cfg_parallel = params.get("cfg-parallel") is True
    if not num_devices or not ulysses_size:
        return None
    n, u = int(num_devices), int(ulysses_size)
    if cfg_parallel:
        if n != 2 * u:
            return f"num-devices ({n}) must equal 2 * ulysses-size ({u}) = {2 * u} when cfg-parallel is enabled"
    else:
        if n != u:
            return f"num-devices ({n}) must equal ulysses-size ({u})"
    return None


def block_sparse_attention_rejects_attention_quantization(params: dict[str, Any]) -> str | None:
    """attention-backend=block_sparse_attention requires quantize-attention-action=DISABLED.

    Single source of truth for this constraint (block sparse attention does
    not support attention quantization in the first version). Enforced at CLI
    parse time and per-case in the web UI via SPEC.validators; direct Python
    callers of run_inference are covered by the engine-level guard in
    tensor_cast/diffusers/diffusers_attention.py:use_custom_sdpa.

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    backend = params.get("attention-backend")
    quant = params.get("quantize-attention-action")
    if backend is None or quant is None:
        return None
    # Values arrive as plain strings (web form), StrEnum members (CLI path),
    # or kebab-case spellings — normalize before comparing.
    backend_norm = str(backend).lower().replace("-", "_")
    quant_norm = str(quant).upper().replace("-", "_")
    if backend_norm == "block_sparse_attention" and quant_norm != "DISABLED":
        return (
            "attention-backend=block_sparse_attention does not support attention "
            f"quantization in the first version (got quantize-attention-action={quant}); "
            "set quantize-attention-action to DISABLED"
        )
    return None


def _transformer_spatial_patch(patch_size) -> tuple:
    """Return the (height, width) spatial patch size of a diffusers transformer config."""
    if isinstance(patch_size, (list, tuple)):
        spatial = [int(value) for value in patch_size[-2:]]
        if len(spatial) == 1:
            spatial = spatial * 2
        return spatial[0], spatial[1]
    patch = int(patch_size)
    return patch, patch


def _extract_transformer_model_config(model_config: Any) -> dict[str, Any] | None:
    """Return the diffusers transformer config dict from a loaded model_config.

    Accepts the runtime model_config object (``model_config.transformer_config.model_config``),
    a plain dict wrapper with a ``transformer_config`` key, or a bare transformer config dict.
    Returns None when no usable config is available so parse-time/Web UI validation can skip.
    """
    if model_config is None:
        return None
    if isinstance(model_config, dict):
        if "transformer_config" in model_config:
            transformer_config = model_config["transformer_config"]
            if isinstance(transformer_config, dict):
                nested = transformer_config.get("model_config", transformer_config)
                return nested if isinstance(nested, dict) else None
            nested = getattr(transformer_config, "model_config", None)
            return nested if isinstance(nested, dict) else None
        return model_config

    transformer_config = getattr(model_config, "transformer_config", None)
    if transformer_config is None:
        return None
    if isinstance(transformer_config, dict):
        nested = transformer_config.get("model_config", transformer_config)
        return nested if isinstance(nested, dict) else None
    nested = getattr(transformer_config, "model_config", None)
    return nested if isinstance(nested, dict) else None


def validate_min_spatial_size(params: dict[str, Any], provided: set[str] | None = None) -> str | None:
    """Reject height/width whose latent grid is smaller than one transformer spatial patch.

    A latent grid smaller than one spatial patch yields zero transformer tokens,
    which used to surface much later as an opaque "reshape tensor of 0 elements"
    crash inside the model. This validator runs at CLI parse time / per-case in the
    Web UI when ``model_config`` is supplied in ``params``; when it is absent
    (plain CLI parse or Web UI case params) the check is skipped without any
    network access. ``run_inference`` invokes this same validator after loading
    ``model_config`` so direct Python callers still fail fast with the same message.

    Args:
        params: Dict keyed by kebab-case param names (``height``, ``width``, optional
            ``model_config`` holding an already loaded diffusers model config).
        provided: Unused; accepted for signature compatibility with other validators.

    Returns:
        None if valid (or when inputs/config are unavailable), error message string if invalid.
    """
    model_config = params.get("model_config")
    transformer_model_config = _extract_transformer_model_config(model_config)
    if transformer_model_config is None:
        return None

    height = params.get("height")
    width = params.get("width")
    if height is None or width is None:
        return None
    try:
        height = int(height)
        width = int(width)
    except (TypeError, ValueError):
        return None

    from tensor_cast.diffusers.diffusers_utils import model_class_to_vae_stride

    vae_stride = model_class_to_vae_stride(transformer_model_config.get("_class_name"))
    spatial_stride = vae_stride[1]
    latent_height = height // spatial_stride
    latent_width = width // spatial_stride
    patch_height, patch_width = _transformer_spatial_patch(transformer_model_config.get("patch_size", 1))
    if latent_height < patch_height or latent_width < patch_width:
        return (
            f"height={height} and width={width} produce a {latent_height}x{latent_width} latent grid, "
            f"which is smaller than the transformer spatial patch {patch_height}x{patch_width}; "
            f"--height must be >= {patch_height * spatial_stride} and "
            f"--width must be >= {patch_width * spatial_stride} for this model."
        )
    return None


# ── Unified speculative decoding G2/G3 validators ──────────────────────
# wants_provided=True: distinguish "explicitly passed default" from "not passed"

_DRAFT_METHODS = ("dflash", "dspark")

#: Draft-dependent options requiring --speculative-method (G3).
_DRAFT_DEPENDENT_FIELDS = (
    "num-speculative-tokens",
    "acceptance-length",
    "num-draft-layers",
    "draft-model-config-path",
)

#: dspark-only options requiring method == dspark (G3).
_DSPARK_ONLY_FIELDS = (
    "dspark-markov-rank",
    "dspark-markov-head",
)


def draft_dependents_require_method(params: dict[str, Any], provided: set[str]) -> str | None:
    """G3: draft-dependent options require --speculative-method.

    Args:
        params: Dict keyed by kebab-case param names.
        provided: Set of explicitly passed kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    method = params.get("speculative-method")
    if method is None:
        passed = [f for f in _DRAFT_DEPENDENT_FIELDS if f in provided]
        if passed:
            return (
                "--num-speculative-tokens / --acceptance-length / "
                "--num-draft-layers / --draft-model-config-path require --speculative-method"
            )
    if method != "dspark":
        passed = [f for f in _DSPARK_ONLY_FIELDS if f in provided]
        if passed:
            return "--dspark-markov-rank / --dspark-markov-head require --speculative-method dspark"
    return None


def draft_mtp_mutex(params: dict[str, Any], provided: set[str]) -> str | None:
    """G2: draft speculative decoding and MTP are mutually exclusive.

    Args:
        params: Dict keyed by kebab-case param names.
        provided: Set of explicitly passed kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    method = params.get("speculative-method")
    if method not in _DRAFT_METHODS:
        return None
    n = params.get("num-mtp-tokens")
    if isinstance(n, (list, tuple)):
        mtp_on = any(int(x) > 0 for x in n if x)
    else:
        mtp_on = bool(n) and int(n) > 0
    if not mtp_on:
        sizes = params.get("num-mtp-token-sizes")
        if isinstance(sizes, (list, tuple)):
            mtp_on = any(int(x) > 0 for x in sizes if x)
    if mtp_on:
        label = "DSpark" if method == "dspark" else "Dflash"
        return f"{label} and MTP are mutually exclusive"
    return None


def draft_legacy_mtp_mutex(params: dict[str, Any], provided: set[str]) -> str | None:
    """Unified speculative decoding: cannot mix with legacy --num-mtp-tokens.

    When using --speculative-method (dflash/dspark/mtp), the legacy --num-mtp-tokens
    flag cannot be used, even if set to 0.

    Args:
        params: Dict keyed by kebab-case param names.
        provided: Set of explicitly passed kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    method = params.get("speculative-method")
    if method is None:
        return None
    if "num-mtp-tokens" in provided:
        return f"--speculative-method={method} cannot be used with legacy --num-mtp-tokens"
    return None


def mtp_requires_num_speculative_tokens(params: dict[str, Any], provided: set[str]) -> str | None:
    """MTP method requires --num-speculative-tokens.

    Args:
        params: Dict keyed by kebab-case param names.
        provided: Set of explicitly passed kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    method = params.get("speculative-method")
    if method != "mtp":
        return None
    n = params.get("num-speculative-tokens")
    if n is None or (isinstance(n, (list, tuple)) and not n):
        return "--speculative-method=mtp requires --num-speculative-tokens"
    return None


def mtp_no_draft_layers(params: dict[str, Any]) -> str | None:
    """MTP method cannot use draft layers (draft-specific option).

    Args:
        params: Dict keyed by kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    method = params.get("speculative-method")
    if method != "mtp":
        return None
    draft_layers = params.get("num-draft-layers")
    if draft_layers is not None and draft_layers != "" and draft_layers != 0:
        return "--speculative-method=mtp cannot use --num-draft-layers (draft-specific option)"
    return None


def speculative_tokens_positive(params: dict[str, Any], provided: set[str]) -> str | None:
    """When using --speculative-method, --num-speculative-tokens must be > 0.

    Args:
        params: Dict keyed by kebab-case param names.
        provided: Set of explicitly passed kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    method = params.get("speculative-method")
    if method is None:
        return None
    if "num-speculative-tokens" not in provided:
        return None
    n = params.get("num-speculative-tokens")
    if n is None:
        return None
    # Check if all values are 0
    if isinstance(n, (list, tuple)):
        all_zero = all(int(x) == 0 for x in n if x)
    else:
        all_zero = int(n) == 0
    if all_zero:
        return f"--speculative-method={method} requires --num-speculative-tokens > 0"
    return None


def mtp_no_legacy_acceptance_rate(params: dict[str, Any], provided: set[str]) -> str | None:
    """MTP method cannot use legacy --mtp-acceptance-rate(s).

    Args:
        params: Dict keyed by kebab-case param names.
        provided: Set of explicitly passed kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    method = params.get("speculative-method")
    if method != "mtp":
        return None
    if "mtp-acceptance-rates" in provided:
        return "--speculative-method=mtp cannot use legacy --mtp-acceptance-rate(s)"
    return None


def legacy_mtp_no_acceptance_length(params: dict[str, Any], provided: set[str]) -> str | None:
    """Legacy --num-mtp-tokens cannot use --acceptance-length.

    Args:
        params: Dict keyed by kebab-case param names.
        provided: Set of explicitly passed kebab-case param names.

    Returns:
        None if valid, error message string if invalid.
    """
    # Only applies when NOT using --speculative-method (legacy mode)
    method = params.get("speculative-method")
    if method is not None:
        return None
    if "num-mtp-tokens" in provided and "acceptance-length" in provided:
        return "legacy --num-mtp-tokens cannot use --acceptance-length"
    return None


def target_qps_num_devices_semantics(params: dict[str, Any], provided: set[str]) -> str | None:
    """Capacity planning: --num-devices becomes an output, not an input.

    With ``--target-qps`` the device count is searched rather than given, so
    ``--num-devices`` is optional and only pins the TP/PP search width. Its
    Param default is ``1``, which is indistinguishable from an explicit
    ``--num-devices 1``; the parser's ``provided`` set is what tells the two
    apart. When ``--target-qps`` is set and ``--num-devices`` was not passed,
    clear it to ``None`` so that:

    * the candidate upper-bound checks in ``arg_parse()`` are deferred to
      ``CapacityPlanner`` (otherwise the placeholder ``1`` rejects every
      legitimate ``--tp-sizes``/``--ep-sizes`` candidate), and
    * ``CapacityPlanner`` derives the budget range from the device profile's
      ``comm_grid``.

    Must be declared before the parallel-combination validators so they observe
    the cleared value.

    Args:
        params: Dict keyed by kebab-case param names.
        provided: Set of explicitly passed kebab-case param names.

    Returns:
        None always; adjusts ``num-devices`` in ``params`` (applied back to the
        parsed namespace by ``parse_module_args``).
    """
    if params.get("target-qps") is not None and "num-devices" not in provided:
        params["num-devices"] = None
    return None


def linear_quant_mma(params: dict[str, Any]) -> str | None:
    """Require the corresponding MMA capability for FP8 and MX linear quantization."""
    from tensor_cast.device import DeviceProfile, require_linear_quant_mma

    devices = params.get("device") or []
    if isinstance(devices, str):
        devices = [devices]
    actions = tuple(
        str(params.get(name, "")).upper().replace("-", "_")
        for name in ("quantize-linear-action", "quantize-non-expert-linear-action")
    )
    for device in devices:
        profile = DeviceProfile.all_device_profiles.get(device)
        if profile is None:
            continue
        try:
            require_linear_quant_mma(profile, *actions)
        except ValueError as exc:
            return str(exc)
    return None


def _parse_probability_list(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        items = list(raw)
    elif isinstance(raw, str):
        items = [token for token in raw.replace(",", " ").split() if token]
    else:
        return None
    if not items:
        return []
    rates: list[float] = []
    for item in items:
        if isinstance(item, bool):
            return None
        try:
            value = float(item)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            return None
        rates.append(value)
    return rates


def dspark_adaptive_verification(params: dict[str, Any], provided: set[str]) -> str | None:
    """Validate adaptive DSpark verification options for throughput_optimizer."""
    adaptive = params.get("dspark-adaptive-verification", False)
    extras = {"dspark-acceptance-rates", "dspark-adaptive-max-evaluations"} & provided
    if not adaptive:
        return "DSpark adaptive options require --dspark-adaptive-verification" if extras else None
    if params.get("speculative-method") != "dspark":
        return "--dspark-adaptive-verification requires --speculative-method dspark"
    rates = _parse_probability_list(params.get("dspark-acceptance-rates"))
    if rates is None or not rates:
        return "--dspark-adaptive-verification requires --dspark-acceptance-rates with finite values in [0, 1]"
    if "acceptance-length" in provided:
        return "--acceptance-length conflicts with adaptive verification; use --dspark-acceptance-rates"
    ns = params.get("num-speculative-tokens")
    if isinstance(ns, list):
        if len(ns) != 1:
            return "Adaptive verification requires a single --num-speculative-tokens value"
        n_value = ns[0]
    else:
        n_value = ns
    if isinstance(n_value, bool) or n_value is None or (isinstance(n_value, float) and not n_value.is_integer()):
        return "Adaptive verification requires one positive integer --num-speculative-tokens"
    try:
        n_value = int(n_value)
    except (TypeError, ValueError):
        return "Adaptive verification requires one positive integer --num-speculative-tokens"
    if n_value <= 0 or len(rates) != n_value:
        return f"--dspark-acceptance-rates length ({len(rates)}) must match --num-speculative-tokens ({n_value})"
    if params.get("pp-sizes") not in (None, [1]):
        return "Adaptive verification currently requires PP=1"
    input_length = params.get("input-length")
    if (
        isinstance(input_length, list)
        or isinstance(params.get("output-length"), list)
        or (isinstance(input_length, str) and not input_length.isdecimal())
        or any(params.get(k) for k in ("image-batch-size", "image-height", "image-width"))
    ):
        return "Adaptive verification currently requires scalar text lengths"
    if params.get("enable-decode-kv-offload") or params.get("enable-prefill-kv-offload"):
        return "Adaptive verification currently excludes KV offload"
    if not params.get("batch-range") and params.get("max-concurrency") is None:
        return "Adaptive verification requires --batch-range or --max-concurrency"
    return None


def validate_op_efficiency_options(params: dict[str, Any], provided: set[str] | None = None) -> str | None:
    source, target = params.get("op-efficiency-profile"), params.get("export-op-efficiency")
    match = params.get("op-efficiency-match", "invocation")
    if source is None and target is None and match == "invocation":
        return None
    from tensor_cast.performance_model.op_efficiency_workbook import validate_workbook_options

    try:
        validate_workbook_options(source, target, params.get("performance-model") or ["analytic"], match)
    except (OSError, ValueError) as exc:
        return str(exc)
    if params.get("target-qps") is not None or params.get("enable-optimize-prefill-decode-ratio"):
        return "Operator efficiency workbooks require a fixed deployment, without capacity or PD-ratio search."
    if params.get("disagg") and (params.get("ttft-limit") is None) == (params.get("tpot-limit") is None):
        return "Operator efficiency workbooks with --disagg require one phase: --ttft-limit or --tpot-limit."
    if isinstance(params.get("device"), list) and len(params["device"]) != 1:
        return "Operator efficiency workbooks require a single --device."
    return None


def validate_profiling_database(params: dict[str, Any], provided: set[str] | None = None) -> str | None:
    """--performance-model profiling requires --profiling-database-path.

    Args:
        params: Dict keyed by kebab-case param names.
        provided: Unused; accepted for signature compatibility with other validators.

    Returns:
        None if valid (or profiling is not selected), error message string if invalid.
    """
    performance_models = params.get("performance-model") or []
    if isinstance(performance_models, str):
        performance_models = [performance_models]
    if "profiling" in performance_models and not params.get("profiling-database-path"):
        return "--profiling-database-path is required when using --performance-model profiling"
    return None


def validate_pp_layer_partitions(params: dict[str, Any], provided: set[str] | None = None) -> str | None:
    """Validate --pp-layer-partitions against --pp-sizes and the model layer count.

    Structural JSON errors stay in the CLI arg_parse so they keep their usage
    message; this validator checks the cross-field semantics: --pp-sizes must be
    provided, the resolved PP sizes must be valid, and every partition must be
    feasible for the model's num_hidden_layers (via resolve_pp_layer_partitions).

    Args:
        params: Dict keyed by kebab-case param names.
        provided: Unused; accepted for signature compatibility with other validators.

    Returns:
        None if valid (or not enough information to validate), error message string if invalid.
    """
    raw_partitions = params.get("pp-layer-partitions")
    if raw_partitions is None:
        return None
    if isinstance(raw_partitions, str):
        try:
            parsed = json.loads(raw_partitions)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, list) or not all(isinstance(p, list) for p in parsed):
            return None
        pp_layer_partitions = [list(p) for p in parsed]
    elif isinstance(raw_partitions, list):
        pp_layer_partitions = [list(p) for p in raw_partitions]
    else:
        return None

    pp_sizes = params.get("pp-sizes")
    if pp_sizes is None:
        return "--pp-layer-partitions requires --pp-sizes to be provided"

    from serving_cast.service.utils import resolve_pp_layer_partitions, resolve_pp_sizes

    num_devices = params.get("num-devices")
    if num_devices is not None:
        try:
            resolved_pp_sizes = resolve_pp_sizes(pp_sizes, num_devices)
        except ValueError as exc:
            return f"--pp-sizes: {exc}"
    elif pp_sizes:
        resolved_pp_sizes = pp_sizes
    else:
        # Capacity-planning auto mode derives num_devices (and default PP sizes)
        # later, so there is no concrete device count to resolve against here.
        return None

    try:
        from tensor_cast.transformers.utils import AutoModelConfigLoader

        loaded_config = AutoModelConfigLoader().load_config(params.get("model-id"))
        text_config = loaded_config.get_text_config() if hasattr(loaded_config, "get_text_config") else loaded_config
        num_hidden_layers = getattr(text_config, "num_hidden_layers", None)
    except (OSError, ValueError, AttributeError):
        num_hidden_layers = None
    if not isinstance(num_hidden_layers, int):
        return None
    try:
        resolve_pp_layer_partitions(pp_layer_partitions, resolved_pp_sizes, num_hidden_layers)
    except ValueError as exc:
        return f"--pp-layer-partitions: {exc}"
    return None


def parse_latency_batches(raw: str) -> list[int]:
    """Parse the original comma-separated --batch-sizes option."""
    if not isinstance(raw, str):
        raise ValueError("batch sizes must be a comma-separated string")
    try:
        sizes = [int(part) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"invalid batch size in {raw!r}") from exc
    if not sizes:
        raise ValueError("at least one batch size is required")
    if any(size <= 0 for size in sizes):
        raise ValueError("batch sizes must be positive")
    return sizes


def strategy_report(params: dict[str, Any]) -> str | None:
    """Validate the legacy batch option and cross-field constraints of fixed-strategy reports."""
    if not (params.get("strategy") or params.get("strategy-file")):
        return "Expected --strategy or --strategy-file"
    if params.get("num-queries") is None:
        try:
            params["num-queries"] = parse_latency_batches(params.get("batch-sizes", ""))
        except ValueError as exc:
            return str(exc)
    return html_output_path(params.get("html-file"))


def html_output_path(output: str | None) -> str | None:
    if output is not None and Path(output).suffix.lower() != ".html":
        return f"HTML report path must end with .html: {output}"
    return None


def text_generate_batch_report(params: dict[str, Any]) -> str | None:
    """Validate the relationship between a batch sweep and its HTML output."""
    sizes = params.get("num-queries")
    sizes = sizes if isinstance(sizes, list) else [sizes] if sizes is not None else []
    html_file = params.get("html-file")
    if len(sizes) > 1 and not html_file:
        return "--num-queries has more than one batch; pass --html-file FILE"
    if params.get("html-port") and not html_file:
        return "--html-port requires --html-file"
    return html_output_path(html_file)
