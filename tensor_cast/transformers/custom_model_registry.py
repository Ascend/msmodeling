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
import contextlib
import fnmatch
import importlib
import logging
import operator
import os
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Type,
    TYPE_CHECKING,
    Union,
)

import torch

from ..adapter.profile import normalize_profile, validate_profile
from ..layers.mla import MultiheadLatentAttentionTensorCast
from ..model_config import MlaConfig, MlaFieldNames, MoEConfig, MoEFieldNames, MtpConfig

if TYPE_CHECKING:
    from ..layers.utils import ModelWrapperBase
    from .model import TransformerModel


logger = logging.getLogger(__name__)


_CUSTOM_MODEL_REGISTRY: Dict[str, Callable] = {}
_USER_CUSTOM_MODEL_LOADED = False


"""
This dictionary defines the access paths for model components and their
structural mapping during weight conversion or parallelization.

Key Descriptions:
visual:
    - Meaning: Retrieves the Vision Encoder instance.
    - Purpose: Points to the root module responsible for image feature extraction.

language_model:
    - Meaning: Retrieves the Language Model (LLM) instance.
    - Purpose: Points to the core LLM responsible for text processing and multi-modal fusion.

visual.layers:
    - Meaning: Points to the list of layers (Transformer Layers) within the vision module.
    - Distinction: This is an [Object Accessor]. It tells the program how to retrieve the
      actual Layer objects from the model instance.
    - Mapping: Internally usually corresponds to `visual.blocks` (e.g., Qwen2-VL or GLM).

path.visual.layers:
    - Meaning: The [String Path Representation] of vision layers inside the model.
    - Distinction: This is a [Path Mapping]. It returns a string "visual.blocks" rather than an object.
    - Purpose: Used for distributed strategies or logging to identify weight namespaces in state_dict.

path.language_model.layers:
    - Meaning: The [String Path Representation] of language model layers.
    - Purpose: Same as above, mapping to "language_model.layers".

visual_merger_linear:
    - Meaning: Configuration for linear layers in the vision feature fusion layer (Merger/Projector).
    - Purpose: Targets linear mapping layers that merge or transform multiple visual tokens.
      Returning an empty dict typically indicates using the default parallel strategy.

visual_mlp_linear:
    - Meaning: Configuration for linear layers within the MLP blocks of the vision module.
    - Purpose: Points to the Feed-Forward Network (FFN) inside each Vision Transformer layer.
"""
COMMON_VISUAL_CONFIG = {
    "visual_module_path": "visual",
    "language_module_path": "language_model",
    "visual_layers_module_path": "visual.blocks",
    "visual_layers_path_str": "visual.blocks",
    "language_layers_path_str": "language_model.layers",
    "visual_merger_linear_mapping": {},
    "visual_mlp_linear_mapping": {},
}


def resolve_visual_config(
    custom_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Resolve visual configuration by merging custom config with common defaults.
    Used to generate arguments for ModelProfile's visual configuration fields.
    """
    config = COMMON_VISUAL_CONFIG.copy()
    if custom_config:
        config.update(custom_config)
    return config


class MoeExpertMLP(torch.nn.Module):
    def __init__(self, original_experts_module: torch.nn.Module, expert_idx: int):
        super().__init__()
        self.expert_idx = expert_idx
        self.hidden_size = original_experts_module.hidden_dim
        self.intermediate_size = original_experts_module.intermediate_dim
        self.act_fn = original_experts_module.act_fn

        intermediate_dim = original_experts_module.intermediate_dim
        hidden_dim = original_experts_module.hidden_dim

        self.gate_proj = torch.nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = torch.nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = torch.nn.Linear(intermediate_dim, hidden_dim, bias=False)

        with torch.no_grad():
            gate_up_weight = original_experts_module.gate_up_proj.data[expert_idx]
            gate_weight, up_weight = gate_up_weight.chunk(2, dim=0)
            self.gate_proj.weight.copy_(gate_weight)
            self.up_proj.weight.copy_(up_weight)
            self.down_proj.weight.copy_(original_experts_module.down_proj.data[expert_idx])

    def forward(self, hidden_states):
        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)
        hidden_states = self.down_proj(up * self.act_fn(gate))
        return hidden_states


@dataclasses.dataclass
class ModelProfile:
    """Model Profile containing static metadata and factory methods to build runtime configurations.

    Supported configurations:
    - MoE (Mixture-of-Experts)
    - MTP (Multi-Task Processing)
    - MLA (Multihead Latent Attention)
    - Custom expert module
    - Model family mapping
    - Visual language model patching

    Model families group related model types for unified processing.
    """

    # Corresponds to the `model_type` field in the model's `config.json` (HuggingFace/ModelScope).
    # Used as the primary key for model identification.
    # Example: "llama", "qwen2", "deepseek_v3"
    model_type: str

    # --- MoE (Mixture-of-Experts) Configuration ---

    # Fully-qualified class name of the MoE module defined in `modeling_{model_type}.py`.
    # Typically follows the naming pattern `{ModelType}SparseMoeBlock` or `{ModelType}MoE`.
    # Leave as None for dense (non-MoE) models.
    moe_module_name: Optional[str] = None

    # The key in `config.json` that specifies the total number of experts.
    # Example: If config has {"num_local_experts": 64}, set this to "num_local_experts".
    moe_num_experts_key: Union[str, List[str]] = "num_experts"

    # Control the calling sequence of route() and _dp_transform_enter() in the shared-expert-tp branch
    # By default, route() runs before the token-domain transform.
    moe_route_after_dp_transform: bool = False

    # Indicates if the MoE gate/router returns *raw, unprocessed logits*.
    #
    # Logic for setting this field:
    # 1. [Default/False] If the gate class (in modeling_{model_type}.py) internally performs
    #    softmax/sigmoid AND top-k selection (e.g., Ernie4_5_MoeTopKRouter), leave this as False
    #    (or omit it). The framework expects ready-to-use weights.
    # 2. [True] Only set to True if the gate returns raw logits (e.g., output of a Linear layer)
    #    without any probability conversion or token routing. The framework will then handle softmax.
    moe_gate_returns_raw_logits: bool = False

    # Configuration object to map standard MoE attribute names to the model's specific variable names.
    #
    # 【What is this class?】
    # It defines the standard variable names (fields) that the framework expects to find in the MoE module.
    # - gate: The router/gate network.
    # - experts: The list of routed experts.
    # - shared_experts: The shared expert layer.
    # - shared_experts_gate: The gate for shared experts.
    #
    # 【How to locate the MoE Class?】
    # 1. Open `transformers/models/{model_type}/modeling_{model_type}.py`.
    # 2. Search for a class named `{ModelType}SparseMoeBlock` or `{ModelType}MoE`.
    #    - This class acts as the "container" that holds the gate, experts, and shared experts.
    #    - Example: `Qwen3NextSparseMoeBlock`, `MixtralSparseMoeBlock`.
    # 3. Inspect its `__init__` method to find the specific attribute names (e.g., `self.shared_expert`).
    #
    # 【Filling Rule】
    # - The field name (e.g., `shared_experts`) represents the Standard Name.
    # - The value you assign (e.g., `"shared_expert"`) represents the Model's Actual Name.
    # - **Only override fields where the names differ.** If the model uses the standard name, ignore it.
    #
    # 【Example: Qwen3Next】
    # Source code: `self.shared_expert = Qwen3NextMLP(...)` (Note the singular 'expert')
    # Assignment:   moe_field_names_override=MoEFieldNames(shared_experts="shared_expert")
    moe_field_names_override: Optional[Dict[str, Any]] = None

    # --- MTP (Multi-Token Prediction) Configuration ---
    # Class name implementing the Multi-Token Prediction (or Speculative Decoding) logic.
    # Used to identify blocks responsible for predicting future tokens (e.g., DeepSeekV3DecoderLayer).
    # Leave as None if the model does not support MTP.
    mtp_block_module_name: Optional[str] = None
    mtp_attention_layer_type: Optional[str] = None
    """Attention layer type used for appended MTP blocks; None keeps the final target layer type."""
    mtp_share_target_lm_head: bool = False
    """Reuse the target model's LM head for MTP instead of allocating another vocab projection."""
    mtp_use_native_block_count: bool = False
    """Resolve physical MTP blocks from checkpoint num_nextn_predict_layers instead of rollout depth."""

    # --- MLA (Multi-head Latent Attention) Configuration ---

    # Fully-qualified class name implementing the MLA mechanism.
    # Used to apply specific MLA optimizations (e.g., FlashMLA, KV cache compression).
    # Example: "transformers.models.deepseek_v3.modeling_deepseek.DeepseekV3Attention"
    mla_module_name: Optional[str] = None

    # Callback invoked with ``(hf_config, model_id)`` BEFORE model loading.
    # Used to patch the HuggingFace config and/or monkey-patch remote model
    # classes (e.g., fixing incompatible attributes, bridging parameter names,
    # downgrading flash_attention, restoring removed utilities).
    hf_config_patch_method: Optional[Callable] = None

    # Dictionary to map standard MLA field names to the model's specific attribute names.
    # Used when the model's internal naming for MLA components (like compressed KV projections)
    # differs from the standard.
    # Example: {"q_proj": "q_a_proj", "kv_a_proj_with_mqa": "kv_a_layernorm"}
    mla_field_names_override: Optional[Dict[str, Any]] = None

    # Python class type used for the MLA module implementation.
    # Defaults to the built-in tensor casting class. Override only for custom MLA implementations.
    mla_module_class_type: Optional[Type["torch.nn.Module"]] = MultiheadLatentAttentionTensorCast

    # Python type used to dynamically instantiate a custom expert module.
    # Use this if the standard MLP structure does not fit the model's expert architecture.
    custom_expert_module_type: Optional[Type["torch.nn.Module"]] = MoeExpertMLP

    # Identifier for the model family, grouping related architectures for unified processing.
    # Example: "llama" family might include "llama", "baichuan", "yi".
    model_family: Optional[str] = None

    # Callable method for dynamic model patching during loading.
    # Used to structurally modify the model (e.g., operator replacement) at runtime.
    patch_method: Optional[Callable] = None

    # Callable method to resolve model-specific quantization config adjustments.
    # Signature: (quant_config, *, hf_config=None) -> QuantConfig | None.
    # Legacy one-argument callbacks remain supported. May fill native fallback
    # metadata; it must preserve the user's existing CLI linear/attention rules.
    quant_config_resolver: Optional[Callable] = None

    # Optional model-owned layout/resident transform after common EP/TP sharding.
    post_shard_method: Optional[Callable] = None

    # Optional model policies: (hf_config) -> MLA class, (model) -> bool,
    # (stage_model_config, stage_spec) -> None. Defaults preserve common paths.
    mla_class_resolver: Optional[Callable] = None
    reuse_mlp_only: Optional[Callable] = None
    pipeline_stage_config: Optional[Callable] = None

    # Reviewed remote Python implementation revision; local model sources are unaffected.
    remote_code_revision: Optional[str] = None

    # Optional model-specific MoE gate router callback.
    # Keeps common MoE routing free of model-specific gate semantics.
    moe_gate_router: Optional[Callable] = None

    # Attribute path to the Vision Encoder instance within the root model.
    # Example: "model.vision_tower"
    visual_module_path: Optional[str] = None

    # Attribute path to the Language Model (LLM) instance within the root model.
    # Example: "model.language_model"
    language_module_path: Optional[str] = None

    # Python module path where vision layer classes are defined.
    # Used for dynamic imports during model parsing.
    # Example: "transformers.models.clip.modeling_clip"
    visual_layers_module_path: Optional[str] = None

    # Dot-separated attribute path to access vision transformer layers in the model instance.
    # Example: "vision_model.encoder.layers"
    visual_layers_path_str: Optional[str] = None

    # Dot-separated attribute path to access language model layers.
    # Example: "language_model.layers"
    language_layers_path_str: Optional[str] = None

    # Whether the vision tower can attend over images with different patch
    # counts inside one forward. Models whose attention splits per image and
    # concatenates (e.g. the upstream Qwen3.5 vision tower) require every
    # image in a forward to share one geometry; variable-length attention
    # models (Bailing V3 VL) accept mixed sizes.
    supports_heterogeneous_vision: bool = False

    # Whether the model derives its image-placeholder count from the
    # ``input_ids`` length of the forward (Bailing V3 VL scatters
    # ``mask.sum()`` positions). Such a model requires the whole per-request
    # image span to land inside one prefill chunk, otherwise the placeholder
    # count and the vision embedding rows disagree. Models that size the
    # scatter from the image budget instead (Qwen3.5 VL) leave this off.
    requires_image_span_in_chunk: bool = False

    # Optional module path for models whose token embedding is not named
    # ``embed_tokens``.  When word-embedding TP is enabled, this path is added
    # to the generic embedding sharding plan.
    # Example: Bailing V3 uses ``model.word_embeddings``.
    embedding_module_path: Optional[str] = None

    # Additional multimodal module or parameter paths omitted together with the
    # visual tower in language-model-only deployments. The construction hook
    # identifies whether each path is registered as a module or parameter.
    language_model_only_extra_paths: tuple[str, ...] = ()

    # Mapping for linear layers in the visual feature merger/projector.
    # Defines how visual features are projected to the language space.
    visual_merger_linear_mapping: Optional[Dict[str, Any]] = dataclasses.field(default_factory=dict)

    # Mapping for linear layers (MLP/FFN) inside the vision encoder blocks.
    # Used to locate specific weights like fc1/fc2 within vision transformer layers.
    visual_mlp_linear_mapping: Optional[Dict[str, Any]] = dataclasses.field(default_factory=dict)

    # Declared model capabilities: category -> feature -> bool. Names come from
    # ``tensor_cast.model_capabilities``. Missing entries mean "not declared"
    # (``support()`` returns None); False means explicitly unsupported.
    capabilities: Optional[Dict[str, Dict[str, bool]]] = None

    def support(self, feature: str) -> Optional[bool]:
        """Return the declared support state for ``feature``.

        True: declared supported. False: declared unsupported.
        None: not declared on this profile.
        """
        if not self.capabilities:
            return None
        for features in self.capabilities.values():
            if isinstance(features, dict) and feature in features:
                return features[feature]
        return None

    def support_of(self, category: str) -> Optional[Dict[str, bool]]:
        """Return the declared support map for ``category`` as a dict, or None."""
        if not self.capabilities:
            return None
        features = self.capabilities.get(category)
        return dict(features) if isinstance(features, dict) else None

    def _build_field_names(self, base_class: Type, override_dict: Optional[Dict[str, Any]]) -> Any:
        if not override_dict:
            return base_class()
        if isinstance(override_dict, base_class):
            return override_dict

        existing_fields = {f.name: getattr(base_class(), f.name) for f in dataclasses.fields(base_class())}
        existing_fields.update(override_dict)
        return base_class(**existing_fields)

    def build_moe_config(
        self,
        enable_redundant: bool = False,
        enable_external_shared: bool = False,
        host_external_shared: bool = False,
        fused_moe_cls: Optional[Type] = None,
    ) -> Optional[MoEConfig]:
        if not self.moe_module_name:
            return None

        return MoEConfig(
            module_name=self.moe_module_name,
            fused_moe_cls=fused_moe_cls,
            field_names=self._build_field_names(MoEFieldNames, self.moe_field_names_override),
            gate_returns_raw_logits=self.moe_gate_returns_raw_logits,
            gate_router=self.moe_gate_router,
            enable_redundant_experts=enable_redundant,
            enable_external_shared_experts=enable_external_shared,
            host_external_shared_experts=host_external_shared,
            num_experts_key=self.moe_num_experts_key,
            route_after_dp_transform=self.moe_route_after_dp_transform,
        )

    def build_mtp_config(self, num_mtp_layers: int) -> Optional[MtpConfig]:
        if not self.mtp_block_module_name or num_mtp_layers <= 0:
            return None

        return MtpConfig(
            num_mtp_layers=num_mtp_layers,
            mtp_block_module_name=self.mtp_block_module_name,
            num_speculative_tokens=num_mtp_layers,
            mtp_attention_layer_type=self.mtp_attention_layer_type,
            share_target_lm_head=self.mtp_share_target_lm_head,
        )

    def build_mla_config(self) -> Optional[MlaConfig]:
        if not self.mla_module_name:
            return None

        field_names = self._build_field_names(MlaFieldNames, self.mla_field_names_override)

        return MlaConfig(
            module_name=self.mla_module_name,
            mla_cls=self.mla_module_class_type,
            field_names=field_names,
        )


def get_model_family(model_type: str) -> Optional[str]:
    profile = get_model_profile(model_type)
    if profile is None:
        return None
    return profile.model_family


def get_mla_module(model_type: str) -> Type["torch.nn.Module"]:
    profile = get_model_profile(model_type)
    if profile is None:
        return MultiheadLatentAttentionTensorCast
    return profile.mla_module_class_type


_MODEL_PROFILE_REGISTRY: Dict[str, ModelProfile] = {}


def register_model_profile(profile: ModelProfile):
    """
    Registers a ModelProfile instance.
    Should be used as a decorator or called directly after defining the profile.
    """
    profile = normalize_profile(profile)
    validate_profile(profile).raise_for_errors()
    if profile.model_type in _MODEL_PROFILE_REGISTRY:
        raise ValueError(f"ModelProfile for '{profile.model_type}' is already registered.")

    _MODEL_PROFILE_REGISTRY[profile.model_type] = profile
    return profile


_CONFIG_LOADERS: Dict[str, Callable] = {}


def register_config_loader(name: str, loader: Callable):
    """Register a config-only adapter: (normalized_source) -> config or None.

    A loader returns None for unowned sources; errors for an owned source must
    propagate rather than silently select a different model implementation.
    """
    _CONFIG_LOADERS[name] = loader


def load_registered_config(source):
    for loader in _CONFIG_LOADERS.values():
        loaded = loader(source)
        if loaded is not None:
            return loaded
    return None


def get_model_profile(model_type: str) -> Optional[ModelProfile]:
    """
    Retrieves the ModelProfile for a given model type.
    Returns None if the model type is not registered.
    """
    return _MODEL_PROFILE_REGISTRY.get(model_type)


@contextlib.contextmanager
def ignore_model_profiles(model_types: Iterable[str]):
    removed_profiles = {}
    for model_type in model_types:
        if model_type in _MODEL_PROFILE_REGISTRY:
            removed_profiles[model_type] = _MODEL_PROFILE_REGISTRY.pop(model_type)
    try:
        yield
    finally:
        _MODEL_PROFILE_REGISTRY.update(removed_profiles)


def get_moe_config(model_type: str = "") -> Optional[MoEConfig]:
    if not model_type:
        return None

    profile = get_model_profile(model_type)
    if profile is None:
        return None

    return profile.build_moe_config(
        enable_redundant=False,
        enable_external_shared=False,
        host_external_shared=False,
        fused_moe_cls=None,
    )


def get_vl_model_module(model: "ModelWrapperBase", profile_attr: str, default_key: str):
    profile = get_model_profile(model.hf_config.model_type)
    path = getattr(profile, profile_attr, None)
    if not path and profile and profile.model_family == "default":
        path = COMMON_VISUAL_CONFIG[default_key]
    return operator.attrgetter(path)(model.unwrap()) if path else None


def get_visual(model: "ModelWrapperBase"):
    return get_vl_model_module(model, "visual_module_path", "visual_module_path")


def get_vl_language_model(model: "ModelWrapperBase"):
    return get_vl_model_module(model, "language_module_path", "language_module_path")


def get_visual_layers(model: "ModelWrapperBase"):
    return get_vl_model_module(model, "visual_layers_module_path", "visual_layers_module_path")


def get_vl_model_profile_attr(model_type: str, profile_attr: str, default_key: str, fallback_value=None):
    profile = get_model_profile(model_type)
    if profile and getattr(profile, profile_attr, None):
        return getattr(profile, profile_attr)

    if profile and profile.model_family == "default":
        return COMMON_VISUAL_CONFIG[default_key]
    return fallback_value


def get_visual_merger_linear(model_type: str):
    return get_vl_model_profile_attr(model_type, "visual_merger_linear_mapping", "visual_merger_linear_mapping", {})


def get_visual_mlp_linear(model_type: str):
    return get_vl_model_profile_attr(model_type, "visual_mlp_linear_mapping", "visual_mlp_linear_mapping", {})


def get_visual_layers_path(model_type: str) -> Optional[str]:
    return get_vl_model_profile_attr(model_type, "visual_layers_path_str", "visual_layers_path_str", None)


def get_language_layers(model_type: str) -> str:
    return get_vl_model_profile_attr(model_type, "language_layers_path_str", "language_layers_path_str", "layers")


def get_mla_module_name(model_type: str = "") -> str:
    if not model_type:
        return None
    profile = get_model_profile(model_type)
    return profile.mla_module_name if profile else None


def get_mtp_block_module_name(model_type: str = "") -> str:
    if not model_type:
        return None
    profile = get_model_profile(model_type)
    return profile.mtp_block_module_name if profile else None


def find_matching_key(registry: Dict[str, Any], key: str) -> Optional[str]:
    if not key:
        return None
    for pattern in registry.keys():
        if fnmatch.fnmatchcase(key, pattern) or fnmatch.fnmatch(key, pattern):
            return pattern
    return None


def register_custom_model(model_type: str):
    def decorator(
        fn: Callable[["TransformerModel"], "TransformerModel"],
    ) -> Callable[["TransformerModel"], "TransformerModel"]:
        _CUSTOM_MODEL_REGISTRY[model_type] = fn
        return fn

    return decorator


def get_custom_model(model_type: str) -> Optional[Callable]:
    if not _USER_CUSTOM_MODEL_LOADED:
        import_custom_model_modules()

    match_key = find_matching_key(_CUSTOM_MODEL_REGISTRY, model_type)
    return _CUSTOM_MODEL_REGISTRY.get(match_key) if match_key else None


def import_custom_model_modules():
    global _USER_CUSTOM_MODEL_LOADED
    if _USER_CUSTOM_MODEL_LOADED:
        return

    _PACKAGE_ROOT = os.path.dirname(importlib.util.find_spec("tensor_cast").origin)
    custom_model_path = os.path.join(_PACKAGE_ROOT, "custom_model")
    if not os.path.exists(custom_model_path):
        return
    from tensor_cast import custom_model  # noqa: F401

    _USER_CUSTOM_MODEL_LOADED = True
