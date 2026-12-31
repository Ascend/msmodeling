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

# _*_coding:utf-8_*_
"""
datatypes of quantization
"""

import re
from enum import auto, Enum


try:
    # Native in Python 3.11+
    from enum import StrEnum
except ImportError:
    # Fallback for Python 3.10
    from strenum import StrEnum


class LinearQuantType(Enum):
    W8A16 = auto()  # Weight in int8, activation in bfloat16 or half
    W8A8 = auto()  # Weight in int8, activation in int8
    W4A8 = auto()  # Weight in int4, activation in int8
    FP8 = auto()  # Weight in float8, activation in float8
    W4A8_MXFP = auto()  # MXFP4 weights and MXFP8 E4M3 activations
    MXFP4 = auto()  # both weight and activation in MXFP4
    HIF8 = auto()  # HiFloat8 W8A8; uint8 is only its payload carrier
    MXFP8 = auto()  # Float8 payload with E8M0 block scales


MX_QUANT_TYPES = (LinearQuantType.MXFP4, LinearQuantType.MXFP8, LinearQuantType.W4A8_MXFP)
MXFP8_GROUP_SIZE = 32


class QuantizeLinearAction(StrEnum):
    DISABLED = "DISABLED"
    W8A16_STATIC = "W8A16_STATIC"
    W8A8_STATIC = "W8A8_STATIC"
    W4A8_STATIC = "W4A8_STATIC"
    W8A16_DYNAMIC = "W8A16_DYNAMIC"
    W8A8_DYNAMIC = "W8A8_DYNAMIC"
    W4A8_DYNAMIC = "W4A8_DYNAMIC"
    FP8 = "FP8"
    W4A4_MXFP = "W4A4_MXFP"
    W4A8_MXFP = "W4A8_MXFP"
    W8A8_MXFP = "W8A8_MXFP"
    HIF8 = "HIF8"


# Pre-rename CLI spellings, still accepted for backward compatibility (see
# cli.spec_cli.make_enum_type): saved configs and scripts that pass these
# values are transparently upgraded to the current members. Attached after
# the class body because StrEnum treats in-body dict literals as member
# aliases.
QuantizeLinearAction.CLI_ALIASES = {
    "MXFP4": "W4A4_MXFP",
    "MXFP8": "W8A8_MXFP",
}


class QuantizeAttentionAction(StrEnum):
    # TODO(jgong5): support FP8 quantization
    DISABLED = "DISABLED"
    INT8 = "INT8"
    FP8 = "FP8"
    HIF8 = "HIF8"
    MXFP8 = "MXFP8"
    MXFP4 = "MXFP4"


def parse_quant_action(enum_cls, value):
    """Coerce a command-file string into a quantization action enum member.

    Mirrors cli.spec_cli.make_enum_type for the replay path: accepts member
    names and kebab-case spellings case-insensitively plus CLI_ALIASES, and
    rejects unknown values instead of leaking a plain str downstream.
    """
    if isinstance(value, enum_cls):
        return value

    def _kebab(text):
        return text.strip().replace("_", "-").lower()

    candidates = {_kebab(member.value): member for member in enum_cls}
    candidates.update(
        {
            _kebab(alias): candidates[_kebab(target)]
            for alias, target in getattr(enum_cls, "CLI_ALIASES", {}).items()
            if _kebab(target) in candidates
        }
    )
    member = candidates.get(_kebab(value))
    if member is None:
        allowed = ", ".join(member.value for member in enum_cls)
        raise ValueError(f"Unsupported {enum_cls.__name__} value: {value!r}. Choose from: {allowed}")
    return member


_MTP_BLOCK = re.compile(r"^mtp\.layers\.(\d+)\.(?:mtp_block\.)?")
_DEEPSEEK_TYPES = {"deepseek_v2", "deepseek_v3", "deepseek_v32", "deepseek_v4", "deepseek_v41", "deepseek_v41_text"}
_FFN_NAMES = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
_ATTENTION_NAMES = {
    "wq": "q_proj",
    "wq_a": "q_a_proj",
    "wq_b": "q_b_proj",
    "wkv": "kv_a_proj_with_mqa",
    "wo": "o_proj",
    "wo_b": "o_proj",
}
_MINIMAX_INDEXER_NAMES = {
    "index_q_proj": "indexer.q_proj",
    "index_k_proj": "indexer.k_proj",
    "index_q_norm": "indexer.q_norm",
    "index_k_norm": "indexer.k_norm",
}


def linear_name(name: str, model_type: str | None = None) -> str:
    """Use the same Linear name for checkpoint keys and wrapped model paths."""
    parts = [part for part in name.removesuffix(".weight").split(".") if part not in {"_inner", "fused_moe"}]
    first = next((index for index, part in enumerate(parts) if part not in {"model", "language_model"}), len(parts))
    name = ".".join(parts[first:]).replace(".experts.experts.", ".experts.")
    name = _MTP_BLOCK.sub(r"mtp.\1.", name)
    prefix, _, leaf = name.rpartition(".")
    # MiniMax's attention wrapper moves these projections out of the upstream indexer.
    if prefix.endswith(".self_attn") and leaf == "index_query_linear":
        return f"{prefix}.indexer.q_proj"
    if prefix.endswith(".self_attn") and leaf == "index_key_linear":
        return f"{prefix}.indexer.k_proj"
    if model_type in _DEEPSEEK_TYPES:
        if name == "head":
            return "lm_head"
        name = name.replace(".ffn.", ".mlp.").replace(".attn.", ".self_attn.")
        prefix, _, leaf = name.rpartition(".")
        if ".mlp" in prefix:
            leaf = _FFN_NAMES.get(leaf, leaf)
        elif prefix.endswith(".self_attn"):
            leaf = _ATTENTION_NAMES.get(leaf, leaf)
        name = f"{prefix}.{leaf}" if prefix else leaf
    if model_type in {"minimax_m3_vl", "minimax_m3_vl_text"}:
        name = name.replace(".block_sparse_moe.", ".mlp.")
        prefix, _, leaf = name.rpartition(".")
        if ".mlp.experts." in name:
            name = f"{prefix}.{_FFN_NAMES.get(leaf, leaf)}"
        elif prefix.endswith(".self_attn") and leaf in _MINIMAX_INDEXER_NAMES:
            name = f"{prefix}.{_MINIMAX_INDEXER_NAMES[leaf]}"
    return re.sub(r"(?<=\.mlp\.)shared_expert(?=\.|_gate$)", "shared_experts", name)
