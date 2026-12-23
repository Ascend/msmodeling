# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2024 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import contextlib
import importlib
import logging
import os
from pathlib import Path
import torch

from typing import List, Optional, Tuple
from transformers import AutoModelForCausalLM, PretrainedConfig, PreTrainedModel
from transformers.quantizers.auto import AutoQuantizationConfig
from transformers.utils.quantization_config import (
    CompressedTensorsConfig,
    FineGrainedFP8Config,
    QuantizationConfigMixin,
)

from .custom_model_registry import get_model_profile
from ..core.model_source_security import normalize_model_source
from ..layers.mla import MultiheadLatentAttentionBase
from ..model_config import AttentionQuantConfig, ModelConfig, RemoteSource
from ..model_hub import (
    MODELSCOPE_WEIGHT_IGNORE_PATTERNS as _MODELSCOPE_WEIGHT_IGNORE_PATTERNS,  # noqa: F401
    snapshot_modelscope_without_weights,
)

logger = logging.getLogger(__name__)


def has_previous_linear_attention_state(cache_params, cache_position, layer_idx) -> bool:
    """Return whether a linear-attention cache already contains recurrent state."""
    if cache_position is not None and hasattr(cache_position, "numel") and cache_position.numel() > 0:
        has_previous_state = getattr(cache_position, "tensor_cast_has_previous_state", None)
        if has_previous_state is not None:
            return bool(has_previous_state)
        is_meta = hasattr(cache_position, "is_meta") and cache_position.is_meta
        if not is_meta:
            try:
                return cache_position[0].item() > 0
            except RuntimeError:
                return False

    if cache_params is None or torch.compiler.is_compiling():
        return False
    try:
        return bool(cache_params.has_previous_state(layer_idx))
    except TypeError:
        try:
            return bool(cache_params.has_previous_state())
        except (AttributeError, RuntimeError):
            return False
    except (AttributeError, RuntimeError):
        return False


def is_recurrent_linear_attention_decode_batch(seq_len: int, cache_position) -> bool:
    """Identify single-token (or MTP) decode batches that use the recurrent rule."""
    if seq_len == 1:
        return True

    query_lens = getattr(cache_position, "tensor_cast_query_lens", None)
    is_decode = getattr(cache_position, "tensor_cast_is_decode", None)
    if query_lens is None or is_decode is None:
        logger.debug(
            "Missing metadata for recurrent decode detection: query_lens=%s, is_decode=%s. Falling back to chunk path.",
            query_lens,
            is_decode,
        )
        return False
    if sum(query_lens) != seq_len or not all(is_decode):
        return False

    num_mtp_tokens = int(getattr(cache_position, "tensor_cast_num_mtp_tokens", 0) or 0)
    recurrent_query_lens = {1}
    if num_mtp_tokens > 0:
        recurrent_query_lens.add(1 + num_mtp_tokens)
    return all(query_len in recurrent_query_lens for query_len in query_lens)


def _modelscope_snapshot_config_only(model_id: str) -> str:
    """
    Materialize a local Hub directory with config and code files only (no weight tensors).

    ModelScope ``AutoConfig.from_pretrained`` may otherwise sync the full repository.
    """
    return snapshot_modelscope_without_weights(model_id)


def replace_module(model, name: str, new_module: torch.nn.Module):
    path = name.split(".")
    parent_name = ".".join(path[:-1])
    child_name = path[-1]
    parent_module = model
    if parent_name:
        parent_module = model.get_submodule(parent_name)
    setattr(parent_module, child_name, new_module)


def strip_module_name(name: str) -> str:
    """Strip `_inner` module name from the given module path name"""
    stripped = name.removeprefix("_inner.")
    stripped_before = name
    while stripped != stripped_before:
        stripped_before = stripped
        stripped = stripped_before.removeprefix("_inner.")
    stripped = stripped.replace("._inner.", ".")
    stripped_before = stripped
    stripped = stripped_before.removesuffix("._inner")
    while stripped != stripped_before:
        stripped_before = stripped
        stripped = stripped_before.removesuffix("._inner")
    return stripped


def _get_attention_quant_config_from_model_config(model, layer_idx) -> Optional[AttentionQuantConfig]:
    quant_config = getattr(getattr(model, "model_config", None), "quant_config", None)
    attention_configs = getattr(quant_config, "attention_configs", None)
    if not attention_configs:
        return None
    return attention_configs.get(layer_idx, attention_configs.get(-1))


def _is_draft_attention_layer(model, layer_idx: int) -> bool:
    """Return True if *layer_idx* is a DFlash/DSpark draft attention index.

    ``quantize_attention()`` (transformations.py) explicitly skips draft
    attention layers, leaving ``quant_config = None``.  Without this check,
    ``get_attention_quant_config`` falls back to the model-level default
    config (e.g. FP8) for those layers, allocating an FP8 KV cache that
    mismatches the unquantized draft key/value tensors.

    The draft indices are stored on ``model._inner.draft._draft_attn_layer_indices``
    (populated in ``DflashDraftModel.__init__``), so no layer-index arithmetic
    is needed here.
    """
    inner = getattr(model, "_inner", None)
    if inner is None:
        return False
    draft = getattr(inner, "draft", None)
    if draft is None:
        return False
    idxs = getattr(draft, "_draft_attn_layer_indices", None)
    if not idxs:
        return False
    return int(layer_idx) in {int(i) for i in idxs}


def get_attention_quant_config(model, layer_idx) -> Optional[AttentionQuantConfig]:
    model_config = getattr(model, "model_config", None)
    if (
        getattr(model_config, "mla_config", None) is not None
        and (inner_model := getattr(model, "_inner", None)) is not None
    ):
        for _, module in inner_model.named_modules():
            if (
                isinstance(module, MultiheadLatentAttentionBase)
                and hasattr(module, "layer_idx")
                and module.layer_idx == layer_idx
                and (attn_quant_config := module.quant_config) is not None
            ):
                return attn_quant_config
    if hasattr(model, "attention_by_layers") and layer_idx in model.attention_by_layers:
        if (attention_config := model.attention_by_layers[layer_idx].quant_config) is not None:
            return attention_config
    # Draft attention layers are explicitly excluded from quantization by
    # quantize_attention() (draft indices are skipped). Return None here
    # instead of falling back to the model-level default, so that KV cache
    # allocation uses the model working dtype (e.g. float16) for draft layers.
    if _is_draft_attention_layer(model, layer_idx):
        return None
    # PipelineModel is a PP container: it keeps model_config but does not own the
    # ordinary TransformerModel _inner / attention_by_layers module structure.
    return _get_attention_quant_config_from_model_config(model, layer_idx)


_INIT_ON_DEVICE_FACTORY_NAMES = (
    "empty",
    "zeros",
    "ones",
    "arange",
    "randn",
    "rand",
    "randint",
)


def _make_factory_use_device(factory, device: torch.device):
    def factory_with_device(*args, **kwargs):
        kwargs["device"] = device
        return factory(*args, **kwargs)

    return factory_with_device


def _move_registered_parameter(module: torch.nn.Module, name: str, device: torch.device) -> None:
    parameter = module._parameters.get(name)
    if parameter is None:
        return

    parameter_type = type(parameter)
    parameter_data = parameter.to(device)
    attributes = dict(getattr(parameter, "__dict__", {}))
    try:
        moved_parameter = parameter_type(parameter_data, requires_grad=parameter.requires_grad)
    except TypeError:
        attributes["requires_grad"] = parameter.requires_grad
        moved_parameter = parameter_type(parameter_data, **attributes)
    else:
        moved_parameter.__dict__.update(attributes)
    module._parameters[name] = moved_parameter


@contextlib.contextmanager
def init_on_device_without_buffers(device: torch.device):
    """Initialize newly registered parameters on ``device`` while leaving buffers unhooked."""

    target_device = torch.device(device)
    original_register_parameter = torch.nn.Module.register_parameter
    original_factories = {}

    def register_parameter_on_device(module, name, parameter):
        original_register_parameter(module, name, parameter)
        _move_registered_parameter(module, name, target_device)

    try:
        torch.nn.Module.register_parameter = register_parameter_on_device
        for factory_name in _INIT_ON_DEVICE_FACTORY_NAMES:
            original_factory = getattr(torch, factory_name)
            original_factories[factory_name] = original_factory
            setattr(torch, factory_name, _make_factory_use_device(original_factory, target_device))
        yield
    finally:
        torch.nn.Module.register_parameter = original_register_parameter
        for factory_name, original_factory in original_factories.items():
            setattr(torch, factory_name, original_factory)


@contextlib.contextmanager
def patch_find_packed_sequence_indices_for_meta():
    """
    This function tells the model which tokens belong to the same sentence
    when multiple sentences are packed into one batch.
    But during performance modeling (e.g., estimating memory or compute),
    we don’t care about how sequences are packed—we only need the model’s structure (like top_k=2, num_experts=64).
    Returning None simply means “assume no packing,” which is a safe and reasonable default for modeling.
    Even if real inference uses packing, it doesn’t change the model’s architecture, parameters,
    or compute graph—so performance estimates remain accurate.
    """
    from transformers import masking_utils

    original_func = masking_utils.find_packed_sequence_indices

    def safe_find_packed_sequence_indices(position_ids: torch.Tensor):
        if position_ids.device.type == "meta":
            return None
        return original_func(position_ids)

    masking_utils.find_packed_sequence_indices = safe_find_packed_sequence_indices
    try:
        yield
    finally:
        masking_utils.find_packed_sequence_indices = original_func


def validate_num_hidden_layers_override(hf_config: PretrainedConfig, override: int) -> None:
    """Reject a layer-count override larger than the model checkpoint's layer count.

    The override exists to shorten very large models for quick sanity runs; it
    replaces ``num_hidden_layers`` on the config while per-layer metadata (for
    example Qwen3's ``layer_types``) keeps the checkpoint length. Growing the
    model past the checkpoint therefore fails later inside transformers with an
    ``IndexError`` that does not mention the option.
    """
    if not override:
        return
    text_config = hf_config.get_text_config() if hasattr(hf_config, "get_text_config") else hf_config
    original = getattr(text_config, "num_hidden_layers", None)
    if isinstance(original, int) and override > original:
        raise ValueError(
            f"num_hidden_layers_override ({override}) must not exceed the model's num_hidden_layers ({original})"
        )


class AutoModelConfigLoader:
    modules_to_not_convert_map = {
        # The list of modules to not quantize, useful for quantizing models that explicitly require to have
        #   some modules left in their original precision.
        "fp8": "modules_to_not_convert",
        "fp_quant": "modules_to_not_convert",
        # layer names or types to not quantize, supports regex prefixed by 're:'
        "compressed-tensors": "ignore",
    }

    def __init__(self):
        self.is_transformers_natively_supported: bool = False
        self.resolved_model_id: Optional[str] = None

    @staticmethod
    def is_model_type_different(config: PretrainedConfig) -> Tuple[bool, str]:
        """
        Check whether the model type has changed.
        for example: kimi_k2's real model_type is deepseek_v3

        Args:
            config: hf_config.

        Returns:
            tuple: (is_different, type)
                - (False, original_type) if the types are the same
                - (True, current_type) if the types are different
        """
        # Some model config instances do not have a model_type, for example, mimo_v2_flash
        maybe_real_type = config.to_dict()["model_type"]
        if maybe_real_type and config.model_type != maybe_real_type:
            return True, maybe_real_type
        return False, config.model_type

    @staticmethod
    def check_model_path(path):
        """
        Check whether a config.json file and Python files starting with 'configuration' exist in the specified path.

        Args:
            path (str): The directory path to check.

        Returns:
            dict: A dictionary containing the check results:
                - has_config_json (bool): Whether config.json exists.
                - has_configuration_py (bool): Whether any Python file starting with 'configuration' exists.
                - configuration_py_files (list[str]): List of Python files starting with 'configuration'.
        """

        result = {
            "has_config_json": False,
            "has_configuration_py": False,
            "configuration_py_files": [],
        }

        if not os.path.exists(path) or not os.path.isdir(path):
            return result

        for file in os.listdir(path):
            if file == "config.json":
                result["has_config_json"] = True
            elif file.startswith("configuration") and file.endswith(".py"):
                result["has_configuration_py"] = True
                result["configuration_py_files"].append(file)

        return result

    def load_config(self, model_id: str, remote_source: str = RemoteSource.huggingface) -> Optional[PretrainedConfig]:
        """
        load config
        """
        source_info = normalize_model_source(model_id, remote_source)
        model_id = source_info.model_id
        self.resolved_model_id = model_id

        from .custom_model_registry import load_registered_config

        registered = load_registered_config(source_info)
        if registered is not None:
            self.is_transformers_natively_supported = False
            return registered

        # DeepSeek V4.1 is not present in Transformers 5.13.1.  Detect a local
        # checkpoint config before probing AutoConfig so the built-in parser is
        # selected deterministically and remote-code loading is never required.
        if remote_source == RemoteSource.huggingface:
            builtin_v41 = self._load_local_builtin_deepseek_v41_config(model_id)
            if builtin_v41 is not None:
                self.is_transformers_natively_supported = False
                return builtin_v41

        if remote_source == RemoteSource.modelscope:
            from modelscope import AutoConfig
        else:
            from transformers import AutoConfig

        if remote_source == RemoteSource.modelscope and not source_info.is_local_path:
            resolved = _modelscope_snapshot_config_only(model_id)
            logger.info(
                "ModelScope Hub id %s resolved to config-only snapshot at %s",
                model_id,
                resolved,
            )
            model_id = resolved
            self.resolved_model_id = resolved

        check_model_path_res = self.check_model_path(model_id)
        if check_model_path_res["has_config_json"] and not check_model_path_res["has_configuration_py"]:
            model_id = os.path.join(
                model_id, "config.json"
            )  # When there's only one configuration file, you should pass the path to the configuration file itself.

        # First, probe whether the model is natively supported by Transformers.
        # We pass trust_remote_code=False explicitly (rather than None) so the
        # probe never enters the interactive prompt branch — it returns
        # immediately if the config requires remote code, letting the except
        # branch fall back to trust_remote_code=True.  Passing None would
        # trigger transformers' interactive y/N prompt (or signal.SIGALRM on
        # platforms that support it), which blocks headless simulation runs.
        try:
            hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
        except Exception:
            # Transformers 5.13.1 raises for the V4.1 model type before it can
            # construct a config object.  Inspect the raw config dictionary
            # and route it through the builtin parser instead of loading
            # untrusted remote Python code.
            builtin_v41 = self._load_builtin_deepseek_v41_from_config_dict(AutoConfig, model_id)
            if builtin_v41 is not None:
                self.is_transformers_natively_supported = False
                return builtin_v41
            hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)

            # TODO: Maybe add a config for user to set model_type
            is_diff, real_type = self.is_model_type_different(hf_config)
            if is_diff:
                # Using the real config class to load again
                # for example: use native deepseek_v3 to load kimi-k2`s config.json
                logger.warning("Using a model of type %s to instantiate again.", real_type)
                hf_config = AutoConfig.for_model(real_type).from_dict(hf_config.to_dict())
                self.is_transformers_natively_supported = True
        else:
            self.is_transformers_natively_supported = True
            if getattr(hf_config, "model_type", None) == "kimi_k25":
                hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
                self.is_transformers_natively_supported = False
            elif getattr(hf_config, "model_type", None) == "mimo_v2_flash":
                from .builtin_model.mimo_v2_flash_hf.configuration_mimo_v2_flash import MiMoV2FlashConfig

                hf_config = MiMoV2FlashConfig.from_dict(hf_config.to_dict())
            elif getattr(hf_config, "model_type", None) == "deepseek_v4":
                hf_config = self._load_builtin_deepseek_v4_config(hf_config)

        logger.info(
            "is_transformers_natively_supported = %s",
            self.is_transformers_natively_supported,
        )
        return hf_config

    @staticmethod
    def _load_builtin_deepseek_v4_config(hf_config: PretrainedConfig) -> PretrainedConfig:
        try:
            module = importlib.import_module(".builtin_model.deepseek_v4", package=__package__)
            deepseek_v4_config_cls = getattr(module, "DeepseekV4Config")
        except (ImportError, AttributeError) as error:
            message = (
                "DeepSeek V4 native config was detected, but TensorCast builtin DeepseekV4Config "
                "could not be imported. This usually indicates an incomplete checkout or an "
                "inconsistent builtin model path; refusing to silently fall back to remote code."
            )
            logger.error(message)
            raise ImportError(message) from error
        logger.info("Converting Transformers deepseek_v4 config to TensorCast builtin DeepseekV4Config.")
        return deepseek_v4_config_cls.from_dict(hf_config.to_dict())

    @staticmethod
    def _load_local_builtin_deepseek_v41_config(model_id: str) -> Optional[PretrainedConfig]:
        path = os.fspath(model_id)
        config_path = Path(path) / "config.json" if os.path.isdir(path) else Path(path)
        if not config_path.is_file():
            return None
        try:
            import json

            with config_path.open(encoding="utf-8") as config_file:
                config_dict = json.load(config_file)
        except (OSError, ValueError):
            return None
        if not isinstance(config_dict, dict) or config_dict.get("model_type") != "deepseek_v41":
            return None
        return AutoModelConfigLoader._load_builtin_deepseek_v41_from_dict(config_dict, config_path.parent)

    @staticmethod
    def _load_builtin_deepseek_v41_from_config_dict(auto_config, model_id: str) -> Optional[PretrainedConfig]:
        try:
            config_reader = getattr(auto_config, "get_config_dict", PretrainedConfig.get_config_dict)
            config_dict, _ = config_reader(model_id)
        except Exception:
            return None
        if not isinstance(config_dict, dict) or config_dict.get("model_type") != "deepseek_v41":
            return None
        return AutoModelConfigLoader._load_builtin_deepseek_v41_from_dict(config_dict, None)

    @staticmethod
    def _load_builtin_deepseek_v41_from_dict(config_dict: dict, config_root: Optional[Path]) -> PretrainedConfig:
        try:
            module = importlib.import_module(".builtin_model.deepseek_v41", package=__package__)
            config_cls = getattr(module, "DeepseekV41Config")
        except (ImportError, AttributeError) as error:
            raise ImportError(
                "DeepSeek V4.1 config was detected, but TensorCast builtin DeepseekV41Config could not be imported."
            ) from error
        if config_root is not None:
            logger.info("Loading local DeepSeek V4.1 config through TensorCast builtin parser: %s", config_root)
            config_dict = dict(config_dict)
            config_dict["_name_or_path"] = str(config_root)
        else:
            logger.info("Loading DeepSeek V4.1 config through TensorCast builtin parser")
        return config_cls.from_dict(config_dict)

    def _apply_hf_config_patches(self, hf_config: PretrainedConfig, model_id: str):
        model_type = getattr(hf_config, "model_type", None)
        if model_type is None:
            return
        profile = get_model_profile(model_type)
        if profile is not None and profile.hf_config_patch_method is not None:
            try:
                profile.hf_config_patch_method(hf_config, model_id)
            except Exception as e:
                logger.warning(f"Failed to apply HF config patches for {model_type}: {e}")

    def load_model(
        self,
        hf_config: PretrainedConfig,
        dtype: torch.dtype,
        remote_source: str = RemoteSource.huggingface,
        **kwargs,
    ) -> Optional[PreTrainedModel]:
        trust_remote_code = not self.is_transformers_natively_supported
        if "trust_remote_code" in kwargs:
            trust_remote_code = kwargs.pop("trust_remote_code")

        profile = get_model_profile(getattr(hf_config, "model_type", None))
        code_revision = getattr(profile, "remote_code_revision", None)
        if trust_remote_code and code_revision:
            # AutoModel may cache a remote class as an explicit local mapping.
            # Passing code_revision on later PP stages then leaks it into the
            # model constructor. Resolve/register the reviewed class first and
            # never forward Hub-only kwargs to a model's __init__.
            from transformers import AutoModel
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            mappings = getattr(hf_config, "auto_map", {})
            key = "AutoModel" if "AutoModel" in mappings else "AutoModelForCausalLM"
            reference = mappings[key]
            repository, reference = (
                reference.split("--", 1) if "--" in reference else (hf_config.name_or_path, reference)
            )
            model_class = get_class_from_dynamic_module(reference, repository, code_revision=code_revision)
            auto_class = AutoModel if key == "AutoModel" else AutoModelForCausalLM
            auto_class.register(type(hf_config), model_class, exist_ok=True)
            return auto_class.from_config(hf_config, dtype=dtype, trust_remote_code=True)
        return self.try_to_load_model(
            hf_config,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            remote_source=remote_source,
        )

    @staticmethod
    def load_quant_config(hf_config: PretrainedConfig) -> QuantizationConfigMixin:
        quant_config = AutoQuantizationConfig.from_dict(hf_config.quantization_config)
        return quant_config

    @staticmethod
    def get_modules_to_not_convert(quant_config) -> List[Optional[str]]:
        modules_to_not_convert = []
        if isinstance(quant_config, FineGrainedFP8Config):
            modules_to_not_convert = quant_config.modules_to_not_convert
        elif isinstance(quant_config, CompressedTensorsConfig):
            modules_to_not_convert = quant_config.quantization_config.ignore
        return modules_to_not_convert

    def auto_load_model_and_config(
        self, model_id: str, model_config: ModelConfig
    ) -> Tuple[PretrainedConfig, PreTrainedModel]:
        """
        Load the model and config using model_id and model_config.
        """
        hf_config = self.load_config(model_id, remote_source=model_config.remote_source)
        model_id = self.resolved_model_id or model_id
        if model_config.num_hidden_layers_override:
            validate_num_hidden_layers_override(hf_config, model_config.num_hidden_layers_override)
            hf_config.num_hidden_layers = model_config.num_hidden_layers_override

        # Apply patches for specific models before loading them
        self._apply_hf_config_patches(hf_config, model_id)

        hf_model = self.load_model(hf_config, model_config.dtype, remote_source=model_config.remote_source)
        return hf_config, hf_model

    @staticmethod
    def try_to_load_model(*args, remote_source: str = RemoteSource.huggingface, **kwarg):
        if remote_source == RemoteSource.modelscope:
            from modelscope import AutoModel
        else:
            from transformers import AutoModel
        try:
            hf_model = AutoModel.from_config(*args, **kwarg)
        except Exception:
            hf_model = AutoModelForCausalLM.from_config(*args, **kwarg)
        return hf_model
