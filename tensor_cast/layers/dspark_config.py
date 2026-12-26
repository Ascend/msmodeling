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


"""Normalize DSpark attention geometry independently of checkpoint identity."""

from .draft_registry import register_draft_attention_parser, register_draft_config_parser, register_dspark_family


def normalize_mla_draft(source: dict) -> dict:
    """Validate the supported MLA checkpoint; never infer MLA from head_dim."""
    if source.get("attention_type") not in (None, "mla"):
        raise ValueError("Draft attention_type conflicts with MLA geometry")
    if not source.get("disable_mlapo", True):
        raise ValueError("DSpark MLA currently supports the unfused projection backend only")
    required = (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "qk_rope_head_dim",
        "v_head_dim",
    )
    for key in required:
        if int(source.get(key, 0)) <= 0:
            raise ValueError(f"MLA draft requires positive {key}")
    ids = source.get("target_layer_ids")
    if not ids or len(set(ids)) != len(ids) or min(ids) < 0:
        raise ValueError("MLA draft requires unique non-negative target_layer_ids")
    depth = int(source["num_hidden_layers"])
    if source.get("layer_types") != ["full_attention"] * depth:
        raise ValueError("MLA draft currently supports full_attention layers only")
    if not source.get("full_attention_causal", True) or not source.get("dflash_config", {}).get("causal", True):
        raise ValueError("MLA draft currently requires causal full attention")
    if source.get("draft_vocab_size", source["vocab_size"]) != source["vocab_size"]:
        raise ValueError("MLA draft requires the target vocabulary without a draft-vocab remap")
    if source.get("markov_head_type", "vanilla") != "vanilla":
        raise ValueError("MLA draft currently supports vanilla Markov heads only")
    if int(source.get("markov_rank", 256)) < 0:
        raise ValueError("MLA draft markov_rank must be non-negative")
    if source.get("torch_dtype", "bfloat16") != "bfloat16":
        raise ValueError("MLA draft currently supports BF16 weights only")
    if source.get("quantization_config"):
        raise ValueError("MLA draft quantized checkpoints are not supported")
    if source.get("hidden_act", "silu") != "silu":
        raise ValueError("MLA draft currently supports SiLU FFN only")
    rope = dict(source.get("rope_parameters") or {})
    # attn_factor changes numerical score scaling, not analytic operator shapes.
    rope.pop("attn_factor", None)
    return {
        **source,
        "attention_type": "mla",
        "tensor_cast_draft_family": "mla",
        "tensor_cast_dspark_head_config": True,
        "tensor_cast_strict_target_layers": True,
        "tensor_cast_require_matching_target": True,
        "tensor_cast_latent_cache_width": source["kv_lora_rank"] + source["qk_rope_head_dim"],
        "tensor_cast_draft_dcp": True,
        "qk_head_dim": source["qk_nope_head_dim"] + source["qk_rope_head_dim"],
        "draft_position_from_context": True,
        "disable_mlapo": bool(source.get("disable_mlapo", True)),
        "rope_interleave": bool(source.get("rope_interleave", True)),
        "rope_parameters": rope,
        "dflash_config": {
            **source.get("dflash_config", {}),
            "target_layer_ids": list(ids),
        },
    }


def normalize_k3_dspark(source: dict) -> dict:
    """Checkpoint-specific backend default; geometry validation is shared."""
    return normalize_mla_draft({"disable_mlapo": True, "sample_from_anchor": True, **source})


def normalize_dspark_gqa(source: dict) -> dict:
    """Use checkpoint head settings for Speculators' GQA draft format."""
    if source.get("attention_type") not in (None, "gqa") or any(
        source.get(key) is not None
        for key in ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
    ):
        raise ValueError("DSparkDraftModel requires GQA attention geometry")
    return {**source, "tensor_cast_dspark_head_config": True}


register_draft_attention_parser("mla", normalize_mla_draft)
register_draft_config_parser("K3DSparkModel", normalize_k3_dspark)
register_draft_config_parser("DSparkDraftModel", normalize_dspark_gqa)
register_dspark_family(
    "mla",
    "tensor_cast.layers.dspark_mla:DsparkMLADraft",
    "tensor_cast.layers.dspark:DsparkWrapper",
)
