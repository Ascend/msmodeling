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

"""Draft plugin contracts, independent of concrete model implementations.

Only trusted registration code supplies implementation paths. Config files
select registered family keys and never supply Python import paths.
"""

from collections.abc import Callable, Mapping
from importlib import import_module

_CONFIG_PARSERS: dict[str, Callable[[dict], dict]] = {}
_ATTENTION_PARSERS: dict[str, Callable[[dict], dict]] = {}
_DSPARK_FAMILIES: dict[str, tuple[str, str]] = {}


def register_draft_config_parser(architecture: str, parser: Callable[[dict], dict]) -> None:
    previous = _CONFIG_PARSERS.get(architecture)
    if previous is not None and previous is not parser:
        raise ValueError(f"Draft config parser already registered: {architecture}")
    _CONFIG_PARSERS[architecture] = parser


def register_draft_attention_parser(attention_type: str, parser: Callable[[dict], dict]) -> None:
    """Register geometry normalization without importing a concrete draft adapter."""
    previous = _ATTENTION_PARSERS.get(attention_type)
    if previous is not None and previous is not parser:
        raise ValueError(f"Draft attention parser already registered: {attention_type}")
    _ATTENTION_PARSERS[attention_type] = parser


def register_dspark_family(family: str, draft_type: str, wrapper_type: str) -> None:
    implementation = (draft_type, wrapper_type)
    previous = _DSPARK_FAMILIES.get(family)
    if previous is not None and previous != implementation:
        raise ValueError(f"DSpark family already registered: {family}")
    _DSPARK_FAMILIES[family] = implementation


def normalize_draft_config(source: dict) -> dict:
    # Speculators checkpoints wrap the transformer geometry separately from
    # DSpark's heads/window metadata. Keep flat profiles authoritative when
    # both representations are present, without modifying the caller's dict.
    is_nested = "transformer_layer_config" in source
    if is_nested:
        transformer = source["transformer_layer_config"]
        if not isinstance(transformer, Mapping):
            raise ValueError("Draft transformer_layer_config must be an object")
        source = {**transformer, **source}
        source.pop("transformer_layer_config")
    if not source.get("target_layer_ids") and source.get("aux_hidden_state_layer_ids"):
        source = {**source, "target_layer_ids": list(source["aux_hidden_state_layer_ids"])}
    parsers = [_CONFIG_PARSERS[name] for name in source.get("architectures", []) if name in _CONFIG_PARSERS]
    if not parsers:
        mla_fields = ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
        attention = source.get("attention_type")
        has_mla = any(source.get(key) is not None for key in mla_fields)
        if attention == "mla" or has_mla:
            if attention not in (None, "mla"):
                raise ValueError("Draft attention_type conflicts with MLA geometry")
            parser = _ATTENTION_PARSERS.get("mla")
            if parser is None:
                raise ValueError("No draft attention parser registered for MLA")
            return parser(source)
        if attention not in (None, "gqa"):
            raise ValueError(f"Unsupported draft attention_type: {attention}")
        return source
    if any(parser is not parsers[0] for parser in parsers[1:]):
        raise ValueError("Draft config matches multiple architecture parsers")
    normalized = parsers[0](source)
    if is_nested and "DSparkDraftModel" in source.get("architectures", []):
        # Nested checkpoints require exact target taps. Legacy flat profiles
        # can still adapt their taps to the visible pipeline stage depth.
        normalized["tensor_cast_strict_target_layers"] = True
    return normalized


def _resolve_type(path: str) -> type:
    module, name = path.split(":", maxsplit=1)
    implementation = getattr(import_module(module), name)
    if not isinstance(implementation, type):
        raise TypeError(f"Registered draft implementation is not a class: {path}")
    return implementation


def get_dspark_family(family: str | None, *, default: tuple[type, type]) -> tuple[type, type]:
    if family is None:
        return default
    try:
        draft_type, wrapper_type = _DSPARK_FAMILIES[family]
    except KeyError as exc:
        raise ValueError(f"Unregistered DSpark draft family: {family}") from exc
    return _resolve_type(draft_type), _resolve_type(wrapper_type)
