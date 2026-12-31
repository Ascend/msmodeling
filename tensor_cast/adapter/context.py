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

import dataclasses
import shlex
from pathlib import Path
from typing import Any, Dict, Iterable, List, Union


_BOOL_OPTIONS = {
    "allow_graph_break",
    "compile",
    "compile_allow_graph_break",
    "decode",
    "disable_repetition",
    "dump_input_shapes",
    "enable_dispatch_ffn_combine",
    "enable_external_shared_experts",
    "enable_redundant_experts",
    "enable_sequence_parallel",
    "host_external_shared_experts",
    "quantize_lmhead",
}

_INT_OPTIONS = {
    "block_size",
    "context_length",
    "dp_size",
    "ep_size",
    "image_batch_size",
    "image_height",
    "image_width",
    "lmhead_dp_size",
    "lmhead_tp_size",
    "mlp_dp_size",
    "mlp_tp_size",
    "moe_dp_size",
    "moe_tp_size",
    "mxfp4_group_size",
    "num_devices",
    "num_hidden_layers_override",
    "num_mtp_tokens",
    "num_queries",
    "o_proj_dp_size",
    "o_proj_tp_size",
    "pp_size",
    "query_length",
    "shared_expert_tp_size",
    "qkv_iproj_tp_size",
    "gproj_tp_size",
    "tp_size",
    "vision_tp_size",
}

_FLOAT_OPTIONS = {
    "prefix_cache_hit_rate",
    "reserved_memory_gb",
}


def _quant_action_options():
    # Lazy import: keep this module importable without the tensor_cast core
    # stack; the enums are only needed when such an option actually appears.
    from ..core.quantization.datatypes import (
        QuantizeAttentionAction,
        QuantizeLinearAction,
        parse_quant_action,
    )

    return {
        "quantize_attention_action": lambda value: parse_quant_action(QuantizeAttentionAction, value),
        "quantize_linear_action": lambda value: parse_quant_action(QuantizeLinearAction, value),
        "quantize_non_expert_linear_action": lambda value: parse_quant_action(QuantizeLinearAction, value),
    }


_REPEAT_OPTIONS = {
    "performance_model",
}


@dataclasses.dataclass(frozen=True)
class AdaptationContext:
    model_id: str
    raw_command: str
    normalized_args: Dict[str, Any]
    artifacts: Dict[str, str] = dataclasses.field(default_factory=dict)
    version: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "model_id": self.model_id,
            "raw_command": self.raw_command,
            "normalized_args": dict(self.normalized_args),
            "artifacts": dict(self.artifacts),
        }


def _normalize_key(option: str) -> str:
    return option.lstrip("-").replace("-", "_")


def _coerce_value(key: str, value: str) -> Any:
    if key in _INT_OPTIONS:
        return int(value)
    if key in _FLOAT_OPTIONS:
        return float(value)
    action_parsers = _quant_action_options()
    if key in action_parsers:
        return action_parsers[key](value)
    return value


def _find_model_id(tokens: List[str]) -> str:
    for index, token in enumerate(tokens):
        if token in {"cli.inference.text_generate", "cli.inference.video_generate"}:
            if index + 1 < len(tokens):
                return tokens[index + 1]
        if token.endswith("text_generate.py") or token.endswith("video_generate.py"):
            if index + 1 < len(tokens):
                return tokens[index + 1]
    raise ValueError("Could not find model id in simulation command.")


def _iter_option_tokens(tokens: List[str], model_id: str) -> Iterable[str]:
    try:
        start = tokens.index(model_id) + 1
    except ValueError:
        start = 0
    return tokens[start:]


def parse_simulation_command(command: str) -> AdaptationContext:
    raw_command = " ".join(line.strip().rstrip("\\") for line in command.strip().splitlines() if line.strip())
    tokens = shlex.split(raw_command)
    if not tokens:
        raise ValueError("Simulation command is empty.")

    model_id = _find_model_id(tokens)
    normalized_args: Dict[str, Any] = {}
    option_tokens = list(_iter_option_tokens(tokens, model_id))
    index = 0
    while index < len(option_tokens):
        token = option_tokens[index]
        if not token.startswith("--"):
            index += 1
            continue
        if "=" in token:
            option, raw_value = token.split("=", maxsplit=1)
            key = _normalize_key(option)
            value = _coerce_value(key, raw_value)
            index += 1
        else:
            key = _normalize_key(token)
            if key in _BOOL_OPTIONS:
                value = True
                index += 1
            elif index + 1 < len(option_tokens) and not option_tokens[index + 1].startswith("--"):
                value = _coerce_value(key, option_tokens[index + 1])
                index += 2
            elif key in _INT_OPTIONS:
                raise ValueError(f"Option --{key.replace('_', '-')} requires an integer value.")
            else:
                value = True
                index += 1
        if key == "enable_shared_expert_tp":
            raise ValueError("--enable-shared-expert-tp was removed; specify --shared-expert-tp-size explicitly.")
        if key in _REPEAT_OPTIONS:
            normalized_args.setdefault(key, []).append(value)
        else:
            normalized_args[key] = value

    return AdaptationContext(
        model_id=model_id,
        raw_command=raw_command,
        normalized_args=normalized_args,
    )


def load_command_text(path: Union[str, Path]) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_context_from_command_file(command_file: Union[str, Path]) -> AdaptationContext:
    return parse_simulation_command(load_command_text(command_file))


def apply_context_to_namespace(args: Any, context: AdaptationContext) -> None:
    args.model_id = context.model_id
    for key, value in context.normalized_args.items():
        setattr(args, key, value)


def user_input_to_case_dict(user_input: Any) -> Dict[str, Any]:
    """Serialize a UserInputConfig into a regression-case compatible dict.

    Only fields that differ from their defaults are kept, values are
    JSON-friendly (enums as names, tuples as lists), and every emitted key is
    a valid ``UserInputConfig`` constructor kwarg so the dict can round-trip
    through the benchmark regression case loader.
    """
    import dataclasses
    import enum

    defaults = type(user_input)()
    data: Dict[str, Any] = {}
    for field in dataclasses.fields(user_input):
        value = getattr(user_input, field.name)
        if value is None or value == getattr(defaults, field.name):
            continue
        if isinstance(value, enum.Enum):
            value = value.name
        elif isinstance(value, tuple):
            value = [item.name if isinstance(item, enum.Enum) else item for item in value]
        elif isinstance(value, list):
            value = [item.name if isinstance(item, enum.Enum) else item for item in value]
        data[field.name] = value
    return data
