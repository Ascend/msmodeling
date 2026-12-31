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

import copy
import dataclasses
import fnmatch
import logging
import math
import operator
import typing
from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Optional, Union

import torch

if TYPE_CHECKING:
    from .model import ModelWrapperBase

from .. import config
from ..core.quantization.config import create_linear_quant_config
from ..core.quantization.datatypes import linear_name, MX_QUANT_TYPES, QuantizeLinearAction
from ..layers import (
    COLWISE_LINEAR,
    PARALLEL_EMBEDDING,
    PARALLEL_MODULE_CLS,
    PCP_WEIGHT_SWITCH_LINEAR,
    ROWWISE_LINEAR,
)
from ..layers.glm5 import (
    Glm5SparseAttention,
    extend_glm5_indexer_types_for_mtp,
    get_glm5_indexer_flow_flags,
    get_glm5_indexer_types,
    glm5_uses_indexshare,
    resolve_glm5_indexer_source_layer,
)
from ..layers.internal import CopyLayerWrapper, RegionMarkerWrapper
from ..layers.kda_projection_tp import FusedKimiQKVProjection, PaddedKimiBetaProjection
from ..layers.mla import MultiheadLatentAttentionBase, tp_plan_module_path, tp_plan_nested_module_path
from ..layers.moe_layer import is_3d_tensor_experts, MoELayer, ParallelMoELayer
from ..layers.parallel_linear import RowParallelLinear
from ..layers.quant_linear import QuantLinearBase
from ..layers.rotary_embedding import CachingRotaryEmb
from ..model_config import LinearQuantConfig, QuantConfig, config_has_draft_spec
from ..quantize_utils import get_linear_module_config, QuantGranularity, quantize_linear_modules
from .custom_model_registry import (
    get_language_layers,
    get_model_family,
    get_model_profile,
    get_visual,
    get_visual_layers,
    get_visual_layers_path,
    get_visual_merger_linear,
    get_visual_mlp_linear,
    get_vl_language_model,
)
from .utils import init_on_device_without_buffers, strip_module_name
from ..adapter.patch_report import PatchReport, attach_patch_report

logger = logging.getLogger(__name__)


def wrap_model(model: "ModelWrapperBase") -> "ModelWrapperBase":
    """
    Normalize the forward interface so that we don't have to adapt to transformers specifics outside:
    1. We already return torch.Tensor or a tuple of tensors when intermediates are needed
    2. We don't need to pass transformers specific args like `use_cache` or `return_dict` etc. outside.
    This makes other wrappers' life simpler.
    """
    from ..diffusers.diffusers_model import DiffusersTransformerModel

    if isinstance(model, DiffusersTransformerModel):
        model._inner.set_attention_backend("tensor_cast")
    else:
        if not model._inner.get_output_embeddings():
            if model.is_vl_model:
                from .model import VLModelWrapper

                model._inner = VLModelWrapper(
                    hf_config=model.hf_config,
                    model=model._inner,
                )
            else:
                from .model import CausalLmWrapper

                model._inner = CausalLmWrapper(
                    hf_config=model.hf_config,
                    model=model._inner,
                )
        else:
            from .model import ModelWrapper

            model._inner = ModelWrapper(model._inner)
    return model


def _resolve_target_decoder_layers(model: "ModelWrapperBase") -> Optional[torch.nn.ModuleList]:
    """Locate target text decoder ModuleList (CausalLM / VL nested layouts)."""
    unwrapped = model.unwrap()
    candidates = []
    if hasattr(unwrapped, "layers"):
        candidates.append(unwrapped.layers)
    nested = getattr(unwrapped, "model", None)
    if nested is not None and hasattr(nested, "layers"):
        candidates.append(nested.layers)
    language_model = get_vl_language_model(model)
    if language_model is not None:
        if hasattr(language_model, "layers"):
            candidates.append(language_model.layers)
        lm_nested = getattr(language_model, "model", None)
        if lm_nested is not None and hasattr(lm_nested, "layers"):
            candidates.append(lm_nested.layers)
    model_type = getattr(getattr(model, "hf_config", None), "model_type", None)
    if model_type:
        try:
            path = get_language_layers(model_type)
            if path:
                candidates.append(operator.attrgetter(path)(unwrapped))
        except (AttributeError, TypeError, ValueError):
            pass
    for layers in candidates:
        if layers is not None and len(layers) > 0:
            return layers
    return None


def apply_pcp_mtp_layer_types(hf_config, num_mtp_layers: int, pcp_size: int) -> None:
    """Make the GLM-5.3-Flash MTP blocks full-attention layers under PCP.

    The checkpoint config lists only the 45 main layers, so the caller appends
    the final main layer type for each MTP block. The measured PCP MTP step runs
    MLA, not KDA, so the appended entries are replaced when PCP is enabled. The
    correction remains for PCP configs whose profile does not declare an explicit
    MTP attention layer type.
    """
    layer_types = getattr(hf_config, "layer_types", None)
    if pcp_size <= 1 or not isinstance(layer_types, list) or not layer_types or num_mtp_layers <= 0:
        return
    if getattr(hf_config, "model_type", None) not in ("glm5_next", "glm5_next_text"):
        return
    layer_types[-num_mtp_layers:] = ["deepseek_sparse_attention"] * num_mtp_layers


def maybe_enable_mtp(model: "ModelWrapperBase") -> "ModelWrapperBase":
    if not model.model_config.mtp_config:
        return model

    mtp_config = copy.deepcopy(model.model_config.mtp_config)
    if model.is_vl_model:
        hf_config_source = model.text_config
        if hf_config_source is None:
            raise ValueError("VL model detected but text_config is None; cannot enable MTP")
    else:
        hf_config_source = model.hf_config
    hf_config = copy.deepcopy(hf_config_source)

    if mtp_config.mtp_block_module_name is None:
        layers = _resolve_target_decoder_layers(model)
        if layers is not None:
            mtp_config.mtp_block_module_name = type(layers[-1]).__name__

    if hasattr(hf_config, "layer_types") and isinstance(hf_config.layer_types, list) and hf_config.layer_types:
        mtp_layer_type = mtp_config.mtp_attention_layer_type or hf_config.layer_types[-1]
        hf_config.layer_types.extend([mtp_layer_type] * mtp_config.num_mtp_layers)
        # GLM-5.3-Flash keeps a full-attention MTP block: the measured PCP MTP
        # step runs MLA on [7680, 64, 512]. The checkpoint config only lists the
        # 45 main layers, so appending the last main layer's type would make the
        # block a KDA layer instead. The PCP correction keeps legacy configs
        # aligned even when no explicit MTP attention layer type is declared.
        parallel_config = getattr(model.model_config, "parallel_config", None)
        pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1) if parallel_config is not None else 1
        apply_pcp_mtp_layer_types(
            hf_config, mtp_config.num_mtp_layers, int(pcp_size) if isinstance(pcp_size, int) else 1
        )
    if (
        hasattr(hf_config, "mlp_layer_types")
        and isinstance(hf_config.mlp_layer_types, list)
        and hf_config.mlp_layer_types
    ):
        hf_config.mlp_layer_types.extend([hf_config.mlp_layer_types[-1]] * mtp_config.num_mtp_layers)
    if hasattr(hf_config, "indexer_types") and isinstance(hf_config.indexer_types, list) and hf_config.indexer_types:
        if getattr(hf_config, "model_type", None) == "glm_moe_dsa" and glm5_uses_indexshare(hf_config):
            extend_glm5_indexer_types_for_mtp(hf_config.indexer_types, mtp_config.num_mtp_layers)
        else:
            hf_config.indexer_types.extend([hf_config.indexer_types[-1]] * mtp_config.num_mtp_layers)

    orig_dtype = torch.get_default_dtype()
    torch.set_default_dtype(model.model_config.dtype)
    try:
        from tensor_cast.layers.mtp import MtpWrapper

        model._inner = MtpWrapper(mtp_config, hf_config, model._inner)
    finally:
        torch.set_default_dtype(orig_dtype)
    return model


def maybe_enable_dflash(model: "ModelWrapperBase") -> "ModelWrapperBase":
    """Attach unified DflashWrapper (Qwen3 draft + TC attention + KV injection)."""
    if not model.model_config.dflash_config:
        return model
    if model.model_config.mtp_config:
        raise ValueError("Dflash and MTP are mutually exclusive")
    if model.model_config.dspark_config:
        raise ValueError("DSpark and Dflash are mutually exclusive")

    dcfg = copy.deepcopy(model.model_config.dflash_config)
    if model.is_vl_model:
        hf_config_source = model.text_config
        if hf_config_source is None:
            raise ValueError("VL model detected but text_config is None; cannot enable Dflash")
    else:
        hf_config_source = model.hf_config
    hf_config = copy.deepcopy(hf_config_source)

    layers = _resolve_target_decoder_layers(model)
    if layers is None:
        raise ValueError(f"Unable to resolve decoder layers for Dflash from {model}")

    num_hidden_layers = int(getattr(hf_config, "num_hidden_layers", len(layers)))
    target_hidden_size = int(getattr(hf_config, "hidden_size"))
    target_vocab_size = int(getattr(hf_config, "vocab_size"))
    target_max_pos = getattr(hf_config, "max_position_embeddings", None)

    orig_dtype = torch.get_default_dtype()
    torch.set_default_dtype(model.model_config.dtype)
    try:
        from tensor_cast.layers.dflash import build_dflash_draft_and_wrapper

        model._inner = build_dflash_draft_and_wrapper(
            model,
            dcfg,
            hf_config,
            num_target_hidden_layers=num_hidden_layers,
            target_hidden_size=target_hidden_size,
            target_vocab_size=target_vocab_size,
            target_max_position_embeddings=int(target_max_pos) if target_max_pos is not None else None,
            dtype=model.model_config.dtype,
            target_layers=layers,
        )
        model.model_config.dflash_config = dcfg
    finally:
        torch.set_default_dtype(orig_dtype)
    return model


def maybe_enable_dspark(model: "ModelWrapperBase") -> "ModelWrapperBase":
    """Attach DsparkWrapper (DFlash backbone + Markov/Confidence) from dspark.py."""
    if not model.model_config.dspark_config:
        return model
    if model.model_config.mtp_config:
        raise ValueError("DSpark and MTP are mutually exclusive")
    if model.model_config.dflash_config:
        raise ValueError("DSpark and Dflash are mutually exclusive")

    scfg = copy.deepcopy(model.model_config.dspark_config)
    if model.is_vl_model:
        hf_config_source = model.text_config
        if hf_config_source is None:
            raise ValueError("VL model detected but text_config is None; cannot enable DSpark")
    else:
        hf_config_source = model.hf_config
    hf_config = copy.deepcopy(hf_config_source)

    if getattr(hf_config, "model_type", None) in ("deepseek_v41", "deepseek_v41_text"):
        from tensor_cast.layers.deepseek_v41_dspark import build_deepseek_v41_native_dspark

        model._inner = build_deepseek_v41_native_dspark(model, scfg, hf_config)
        model.model_config.dspark_config = scfg
        return model

    layers = _resolve_target_decoder_layers(model)
    if layers is None:
        raise ValueError(f"Unable to resolve decoder layers for DSpark from {model}")

    num_hidden_layers = int(getattr(hf_config, "num_hidden_layers", len(layers)))
    target_hidden_size = int(getattr(hf_config, "hidden_size"))
    target_vocab_size = int(getattr(hf_config, "vocab_size"))
    target_max_pos = getattr(hf_config, "max_position_embeddings", None)

    orig_dtype = torch.get_default_dtype()
    torch.set_default_dtype(model.model_config.dtype)
    try:
        from tensor_cast.layers.dspark import build_dspark_draft_and_wrapper

        model._inner = build_dspark_draft_and_wrapper(
            model,
            scfg,
            hf_config,
            num_target_hidden_layers=num_hidden_layers,
            target_hidden_size=target_hidden_size,
            target_vocab_size=target_vocab_size,
            target_max_position_embeddings=int(target_max_pos) if target_max_pos is not None else None,
            dtype=model.model_config.dtype,
            target_layers=layers,
        )
        model.model_config.dspark_config = scfg
    finally:
        torch.set_default_dtype(orig_dtype)
    return model


def quantization_signature(config: LinearQuantConfig | None) -> tuple:
    """Compare performance metadata, never tensor values or per-layer weight values."""
    if config is None:
        return ()
    if not isinstance(config, LinearQuantConfig):
        return type(config), id(config)
    result = [type(config)]
    for field in dataclasses.fields(config):
        value = getattr(config, field.name)
        if isinstance(value, torch.Tensor):
            value = (tuple(value.shape), value.dtype)
        result.append(value)
    return tuple(result)


def iter_logical_linears(root: torch.nn.Module, model_type: str | None):
    """Inspect packed expert names using one meta adapter per expert container.

    patch_moe expands the surviving representatives later. Creating only a
    schema probe here avoids expanding every expert in every original layer.
    """
    profile = get_model_profile(model_type)
    adapter = profile.custom_expert_module_type if profile else None
    for name, module in root.named_modules(remove_duplicate=False):
        if isinstance(module, torch.nn.Linear):
            yield name, module
        elif model_type == "minimax_m3_vl" and type(module).__name__ == "MiniMaxM3VLDenseMLP":
            # The MiniMax patch splits the fused projection after repetition.
            weight = module.gate_up_proj.weight
            with init_on_device_without_buffers("meta"):
                projection = torch.nn.Linear(weight.shape[1], weight.shape[0] // 2, bias=False, dtype=weight.dtype)
            yield f"{name}.gate_proj", projection
            yield f"{name}.up_proj", projection
        elif adapter is not None:
            count = getattr(module, "num_experts", 0)
            if isinstance(count, int) and count > 0 and is_3d_tensor_experts(module, count):
                # Reuse the model builder's factory context. torch.device()
                # caches factory identities and is unsafe while they are patched.
                with init_on_device_without_buffers("meta"):
                    probe = adapter(module, 0)
                projections = [(n, m) for n, m in probe.named_modules() if isinstance(m, torch.nn.Linear)]
                for index in range(count):
                    for projection_name, projection in projections:
                        yield f"{name}.{index}.{projection_name}", projection


def validate_linear_overrides(root: torch.nn.Module, quant_config: QuantConfig, model_type: str | None) -> None:
    """Validate every logical target before repetition hides copied submodules."""
    overrides = quant_config.linear_overrides
    candidates = defaultdict(list)
    for name, module in iter_logical_linears(root, model_type):
        name = linear_name(name)
        if name in overrides:
            candidates[name].append(module)
    from_description = quant_config.linear_overrides_from_description
    if from_description:
        for path, module in root.named_modules():
            name = linear_name(path)
            if model_type == "deepseek_v4" and name.endswith((".self_attn.compressor", ".self_attn.indexer")):
                # The fused compressor has checkpoint weights but no standalone Linear.
                parent = f"{name}.compressor" if name.endswith(".indexer") else name
                for projection in ("wkv", "wgate"):
                    key = f"{parent}.{projection}"
                    if key not in candidates and overrides.get(key) is None:
                        overrides.pop(key, None)
            if (
                name in overrides
                and name not in candidates
                and overrides[name] is None
                and isinstance(getattr(module, "weight", None), torch.Tensor)
            ):
                # A full description also lists floating-point norms and routers.
                del overrides[name]
        if not overrides:
            raise ValueError("Quantization description contains no matching Linear weights")
    unresolved = [name for name in overrides if len(candidates.get(name, ())) != 1]
    if unresolved:
        name = next((name for name in unresolved if overrides[name] is not None), unresolved[0])
        raise ValueError(
            f"Quantization JSON target {name}.weight must resolve to one Linear, found {len(candidates.get(name, ()))}"
            f" ({len(unresolved)} unresolved targets)"
        )
    references = Counter(id(parameter) for _, parameter in root.named_parameters(remove_duplicate=False))
    for name, matches in candidates.items():
        if references[id(matches[0].weight)] > 1 and not (from_description and overrides[name] is None):
            raise ValueError(
                f"Quantization JSON target {name}.weight shares a parameter; per-alias overrides are unsupported"
            )
    quant_config.linear_override_representatives.clear()


def validate_applied_overrides(root: torch.nn.Module, quant_config: QuantConfig) -> None:
    """Check representative modules while accounting for all logical copy members."""
    paths = quant_config.linear_override_representatives
    representatives = {name: linear_name(paths.get(name, name)) for name in quant_config.linear_overrides}
    targets = set(representatives.values())
    modules = {}
    for path, module in root.named_modules():
        if isinstance(module, (torch.nn.Linear, QuantLinearBase)) and (key := linear_name(path)) in targets:
            if key in modules:
                raise ValueError(f"Quantization JSON target {key}.weight matches both {modules[key][0]} and {path}")
            modules[key] = (path, module)
    for name, requested in quant_config.linear_overrides.items():
        representative = representatives[name]
        _, module = modules.get(representative, (None, None))
        actual = module.quant_config if isinstance(module, QuantLinearBase) else None
        if module is None or (
            actual is not requested and quantization_signature(actual) != quantization_signature(requested)
        ):
            raise ValueError(
                f"Quantization JSON target {name}.weight was not applied (representative: {representative})"
            )


def _strip_linear_wrappers(name: str) -> str:
    return name.replace("_inner.", "")


def maybe_reuse_layers(model: "ModelWrapperBase") -> "ModelWrapperBase":
    quant_config = getattr(model.model_config, "quant_config", None)
    root = getattr(model, "_inner", None)
    hf_config = getattr(model, "hf_config", None)
    outer_model_type = getattr(hf_config, "model_type", None)
    effective_hf_config = getattr(root, "hf_config", None) or hf_config or getattr(root, "config", None)
    model_type = getattr(effective_hf_config, "model_type", None)
    has_overrides = bool(quant_config is not None and quant_config.linear_overrides)
    if has_overrides:
        # MTP blocks have been attached by now, and the logical layers are still present.
        validate_linear_overrides(model._inner, quant_config, model_type)
    if not model.model_config.enable_repetition:
        return model

    is_deepseek_v41 = model_type in ("deepseek_v41", "deepseek_v41_text")

    glm5_indexer_types = (
        get_glm5_indexer_types(effective_hf_config)
        if effective_hf_config is not None and glm5_uses_indexshare(effective_hf_config)
        else None
    )
    is_glm5_dsa = model_type == "glm_moe_dsa"
    profile = get_model_profile(outer_model_type)
    profile_mlp_only = profile.reuse_mlp_only(model) if profile and profile.reuse_mlp_only else False

    reuse_stateful_mlp_only = (
        is_deepseek_v41
        or model_type in ("glm5_next", "glm5_next_text")
        or glm5_indexer_types is not None
        or (is_glm5_dsa and config.compilation.passes.enable_sequence_parallel)
        or profile_mlp_only
    )
    processed_module_lists: set[int] = set()
    original_names = {id(module): name for name, module in model._inner.named_modules()} if has_overrides else {}
    quant_signatures = {}
    logical_linears = {}
    late_exclusions = outer_model_type == "kimi_k3"

    def get_logical_linears(module):
        if id(module) not in logical_linears:
            logical_linears[id(module)] = tuple(iter_logical_linears(module, model_type))
        return logical_linears[id(module)]

    def get_submodule_structure_key(module: torch.nn.Module) -> str | tuple:
        submodule_types = []
        self_attn = getattr(module, "self_attn", None)
        if self_attn is not None:
            # RoPE and NoPE attention can share module structure but execute different ops.
            if hasattr(self_attn, "use_rope"):
                submodule_types.append(f"attention_use_rope:{bool(self_attn.use_rope)}")
            layer_idx = getattr(self_attn, "layer_idx", None)
            skip_topk = getattr(self_attn, "skip_topk", False)
            next_skip_topk = getattr(self_attn, "next_skip_topk", False)
            if glm5_indexer_types is not None and isinstance(layer_idx, int):
                skip_topk, next_skip_topk = get_glm5_indexer_flow_flags(glm5_indexer_types, layer_idx)
            if skip_topk or next_skip_topk:
                submodule_types.append(f"glm5_indexer_flow:{layer_idx if layer_idx is not None else id(module)}")
        for name, sub_module in module.named_modules():
            submodule_types.append(name)
            submodule_types.append(".".join([type(sub_module).__module__, type(sub_module).__name__]))
            if hasattr(sub_module, "swiglu_limit"):
                # Equal module types can still execute different activation paths.
                submodule_types.append(f"swiglu_limit:{sub_module.swiglu_limit!r}")
            submodule_types.extend(
                f"buffer:{buffer_name}" for buffer_name, _ in sub_module.named_buffers(recurse=False)
            )
        if has_overrides:
            prefix = original_names[id(module)]
            for name, sub_module in get_logical_linears(module):
                full_name = f"{prefix}.{name}" if prefix else name
                cfg = get_linear_module_config(full_name, quant_config, strip_module_fn=_strip_linear_wrappers)
                # Kimi adds its default exclusions after repetition.
                if late_exclusions and quant_config.linear_overrides.get(linear_name(full_name)) is not None:
                    submodule_types.append(("explicit_quantization", name))
                if id(cfg) not in quant_signatures:
                    quant_signatures[id(cfg)] = quantization_signature(cfg)
                submodule_types.append(
                    (name, tuple(sub_module.weight.shape), sub_module.weight.dtype, quant_signatures[id(cfg)])
                )
            return tuple(submodule_types)
        return ",".join(submodule_types)

    def reuse_modules(modules):
        """Wrap structurally repeated modules with region replay wrappers."""
        seen_keys: dict[str | tuple, RegionMarkerWrapper] = {}
        for i, module in enumerate(modules):
            if isinstance(module, (RegionMarkerWrapper, CopyLayerWrapper)):
                continue
            key = get_submodule_structure_key(module)
            if key not in seen_keys:
                modules[i] = RegionMarkerWrapper(region_id=id(module), layer=module)
                seen_keys[key] = modules[i]
            else:
                region_wrapper = seen_keys[key]
                if has_overrides:
                    paths = quant_config.linear_override_representatives
                    source_prefix = original_names[id(module)]
                    representative_prefix = original_names[id(region_wrapper._inner)]
                    for relative_name, _ in get_logical_linears(module):
                        source_name = linear_name(f"{source_prefix}.{relative_name}")
                        if source_name in quant_config.linear_overrides:
                            paths[source_name] = f"{representative_prefix}.{relative_name}"
                region_wrapper.repeat_count += 1
                modules[i] = CopyLayerWrapper(
                    region_id=region_wrapper.region_id,
                    layer=module,
                    representative=region_wrapper,
                )

    def reuse_layers(layers):
        # We analyze the structure of sub-modules of each layer to detect repetition patterns.
        # For the first layer of the repetition, we wrap it with RegionMarkerWrapper and then
        # wrap the rest layers of the same pattern with CopyLayerWrapper. CopyLayerWrapper is a
        # synthetic module with no children, so later transformations only process representative layers.
        if id(layers) in processed_module_lists:
            return
        processed_module_lists.add(id(layers))
        reuse_modules(layers)

    def reuse_glm5_stateless_submodules(layers):
        """Reuse GLM MLPs while keeping decoder-level data flow real.

        IndexShare models need the real decoder chain to propagate auxiliary
        ``topk_indices``. All GLM DSA models also need it while sequence
        parallel is enabled so local-token residual state can flow between
        layers. GLM5Next additionally carries learned mHC streams and per-layer
        KDA/k-pool state. Copying a complete decoder would collapse those chains
        into a representative graph. MLPs remain safe replay boundaries.
        """
        if id(layers) in processed_module_lists:
            return
        mlps = []
        mlp_names = []
        for layer in layers:
            mlp_name = "block_sparse_moe" if hasattr(layer, "block_sparse_moe") else "mlp"
            mlp = getattr(layer, mlp_name, None)
            if mlp is None:
                # Keep the generic behavior for synthetic or unsupported layer
                # containers that do not expose the standard decoder MLP.
                reuse_layers(layers)
                return
            mlps.append(mlp)
            mlp_names.append(mlp_name)

        processed_module_lists.add(id(layers))
        reuse_modules(mlps)
        for layer, name, mlp in zip(layers, mlp_names, mlps):
            setattr(layer, name, mlp)

    unwrapped = model.unwrap()
    if hasattr(unwrapped, "layers"):
        if reuse_stateful_mlp_only:
            reuse_glm5_stateless_submodules(unwrapped.layers)
        else:
            reuse_layers(unwrapped.layers)

    visual_layers = get_visual_layers(model) if outer_model_type else None
    if visual_layers is not None:
        reuse_layers(visual_layers)

    if model.is_vl_model:
        # Some VL models run text-only simulations where the visual module is
        # absent or disabled, but their reusable decoder layers still live
        # under a language path such as language_model.layers.
        language_layers_path = get_language_layers(outer_model_type)
        try:
            language_layers = operator.attrgetter(language_layers_path)(model.unwrap())
            if reuse_stateful_mlp_only:
                reuse_glm5_stateless_submodules(language_layers)
            else:
                reuse_layers(language_layers)
        except AttributeError:
            logger.debug(
                f"Could not access language layers via path '{language_layers_path}' "
                f"for model type '{outer_model_type}'. Skipping layer reuse."
            )
    from tensor_cast.layers.mtp import MtpWrapper

    # Compiled MTP graphs can discard the region-begin marker while retaining
    # region-end, so replay fails when Runtime pairs the recorded markers.
    # MTP depth is small; execute its layers directly in compiled models.
    parallel_config = getattr(model.model_config, "parallel_config", None)
    pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1) if parallel_config is not None else 1
    if not isinstance(pcp_size, int):
        pcp_size = 1
    if isinstance(model._inner, MtpWrapper) and not model.model_config.is_compile_enabled and pcp_size == 1:
        # PCP MTP steps do not share a token shape: the first step owns the
        # gathered prompt and the rest own one replicated token. Region replay
        # would bill the prefill shape for every step, so the block must run for
        # real under PCP even without torch.compile.
        #
        # Single-token draft replay and physical block cycling have the same
        # property: later steps see fewer tokens or re-run the same block. A
        # region marker cannot be entered twice in one Runtime, so keep the MTP
        # layers unwrapped whenever either condition applies.
        mtp_config = getattr(model.model_config, "mtp_config", None)
        mtp_cycles_blocks = bool(
            mtp_config is not None and mtp_config.speculative_token_count > mtp_config.num_mtp_layers
        )
        from tensor_cast import config as tensor_cast_config

        draft_model_type = getattr(effective_hf_config, "model_type", None) or outer_model_type
        draft_single_token = tensor_cast_config.performance_model.is_mtp_draft_single_token(draft_model_type)
        if not mtp_cycles_blocks and not draft_single_token:
            reuse_layers(model._inner.mtp.layers)
    # DFlash/DSpark draft: do NOT wrap with RegionMarker/CopyLayer.
    # Under torch.compile, draft mark_region_begin / copy_region are frequently DCE'd
    # (identity custom ops) while mark_region_end remains — breaking Runtime pairing and
    # silently dropping draft-layer FLOPs. Draft depth is small (typically ≤6); run real
    # layers. Target-side enable_repetition is unchanged.
    return model


def patch_model(model: "ModelWrapperBase"):
    profile = get_model_profile(model.hf_config.model_type)
    if profile and profile.patch_method:
        profile.patch_method(model)


def patch_rotary_emb(model: "ModelWrapperBase") -> "ModelWrapperBase":
    unwrapped = model.unwrap()
    vl_language_model = get_vl_language_model(model)
    if vl_language_model is not None:
        unwrapped = vl_language_model
    if model.model_config.cache_rotary_embedding and hasattr(unwrapped, "rotary_emb"):
        unwrapped.rotary_emb = CachingRotaryEmb(
            unwrapped.rotary_emb,
            act_dtype=model.model_config.dtype,
            max_position_embeddings=model.text_config.max_position_embeddings,
            expand_to_3d_position_ids=vl_language_model is not None,
        )

    # Cache draft-owned rotary for Dflash/DSpark (never share target RoPE).
    inner = getattr(model, "_inner", None)
    if (
        config_has_draft_spec(model.model_config)
        and model.model_config.cache_rotary_embedding
        and inner is not None
        and hasattr(inner, "rotary_emb")
        and getattr(inner, "rotary_emb", None) is not None
    ):
        from tensor_cast.layers.dflash import DflashWrapper

        if isinstance(inner, DflashWrapper):
            inner.rotary_emb = CachingRotaryEmb(
                inner.rotary_emb,
                act_dtype=model.model_config.dtype,
                max_position_embeddings=getattr(
                    inner.draft_hf_config, "max_position_embeddings", model.text_config.max_position_embeddings
                ),
                expand_to_3d_position_ids=False,
            )
            inner.draft.rotary_emb = inner.rotary_emb
    return model


def _validate_gqa_dcp_kv_heads(model: "ModelWrapperBase", dcp_group) -> None:
    """Enforce the GQA-only DCP constraint ``num_key_value_heads >= tp / dcp``.

    DCP re-partitions KV heads across the TP domain, so each dcp rank holds
    ``h_kv * dcp / tp`` KV heads; this must be >= 1, otherwise the rank has no KV
    head to read and the configuration is illegal on vllm-ascend. We raise here so
    such a config errors at model-build time instead of being silently modeled with
    a degenerate single KV head and reported as optimal. No-op when DCP is disabled
    or when the model uses MLA, whose shared latent KV is not split into
    GQA heads. MLA configs may still expose a nominal num_key_value_heads.
    """
    dcp_size = getattr(dcp_group, "world_size", 1) or 1
    if dcp_size <= 1:
        return
    if getattr(model.model_config, "mla_config", None) is not None:
        return
    parallel_config = model.model_config.parallel_config
    tp_size = parallel_config.tensor_parallel_size
    text_config = getattr(model, "text_config", None)
    num_kv_heads = getattr(text_config, "num_key_value_heads", None)
    if num_kv_heads is None:
        return
    # tp % dcp == 0 is already guaranteed by ParallelConfig, so tp / dcp is exact.
    min_kv_heads = tp_size // dcp_size
    if num_kv_heads < min_kv_heads:
        raise ValueError(
            f"Illegal GQA + DCP configuration: num_key_value_heads ({num_kv_heads}) must be >= "
            f"tensor_parallel_size / decode_context_parallel_size ({tp_size} / {dcp_size} = "
            f"{min_kv_heads}); otherwise a DCP rank holds no KV head."
        )


def patch_attention(model: "ModelWrapperBase") -> "ModelWrapperBase":
    # Assign a depth_layer_idx to each attention layer in the vision model
    # and append them sequentially to attention_by_layers.
    # This allows:
    # 1) vision attention and text attention to use the same attention_by_layers registry
    # 2) each vision attention layer to have a corresponding index
    # 3) during the subsequent flash_attention_forward invocation,
    #    the corresponding attention instance can be retrieved via depth_layer_idx
    if model.model_config.attention_cls is None:
        return model

    # DCP reuses the TP communication domain; attach the DCP group so the text
    # attention layers can gather Q / shard the KV context on the decode path.
    # Vision attention layers below intentionally keep the default no-op group.
    dcp_group = getattr(getattr(model, "parallel_group_manager", None), "dcp_group", None)

    # GQA-only DCP constraint (rfc_context_parallel_dcp §2.1.3): each dcp rank holds
    # ``h_kv * dcp / tp`` KV heads, which must be >= 1, i.e. ``h_kv >= tp / dcp``.
    # This depends on the concrete model's ``num_key_value_heads`` and so is validated
    # here -- after ModelConfig is loaded and before any GQA attention layer runs --
    # rather than in the model-agnostic ParallelConfig. MLA models use ``patch_mla``
    # and are exempt (latent KV is not partitioned across TP heads).
    _validate_gqa_dcp_kv_heads(model, dcp_group)

    model.attention_by_layers = {}
    for i in range(model.num_hidden_layers):
        attention_layer = model.model_config.attention_cls()
        if dcp_group is not None:
            attention_layer.dcp_group = dcp_group
        model.attention_by_layers[i] = attention_layer

    visual_model = get_visual(model)
    if visual_model is not None:
        pattern = "layers.*.self_attn" if model.hf_config.model_type == "minimax_m3_vl" else "blocks.*.attn"
        depth_layer_idx = len(model.attention_by_layers)
        for name, module in visual_model.named_modules():
            if fnmatch.fnmatchcase(strip_module_name(name), pattern):
                module._tensor_cast_context = {
                    "attention_by_layers": model.attention_by_layers,
                    "depth_layer_idx": depth_layer_idx,
                }
                model.attention_by_layers[depth_layer_idx] = model.model_config.attention_cls()
                depth_layer_idx += 1
    return model


def _missing_required_fields(module: torch.nn.Module, field_names) -> tuple[str, ...]:
    """Return required configured attributes that are absent from module."""

    def is_optional(annotation):
        if typing.get_origin(annotation) is Union:
            return type(None) in typing.get_args(annotation)
        return False

    if not dataclasses.is_dataclass(field_names):
        if hasattr(field_names, "__dataclass_fields__"):
            fields_obj = field_names
        else:
            return tuple()
    else:
        fields_obj = field_names

    missing = []
    for field in dataclasses.fields(fields_obj):
        field_name = field.name
        target_attr = getattr(fields_obj, field_name, field_name)
        if target_attr is None or is_optional(type(fields_obj).__annotations__.get(field_name)):
            continue
        if not hasattr(module, target_attr):
            missing.append(target_attr)
    return tuple(missing)


def _all_required_fields_exist(module: torch.nn.Module, field_names) -> bool:
    """Helper for MLA/MoE checks."""
    return not _missing_required_fields(module, field_names)


def _candidate_aliases(module: torch.nn.Module, missing_fields: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    fields = set(vars(module).keys())
    fields.update(getattr(module, "_modules", {}).keys())
    fields.update(getattr(module, "_parameters", {}).keys())
    fields.update(getattr(module, "_buffers", {}).keys())
    fields = sorted(fields)
    aliases = {}
    for missing in missing_fields:
        compact_missing = missing.replace("_", "")
        matches = []
        for field in fields:
            compact_field = field.replace("_", "")
            if missing in field or compact_missing in compact_field or compact_field in compact_missing:
                matches.append(field)
        aliases[missing] = tuple(matches)
    return aliases


def _expected_replacements_from_layers(model: "ModelWrapperBase") -> int | None:
    num_layers = getattr(model, "num_hidden_layers", None)
    if num_layers is None:
        return None
    # Draft layers are Qwen3 GQA and are skipped by MLA/MoE patches.
    if config_has_draft_spec(model.model_config):
        num_layers = num_layers - int(model.model_config.draft_num_layers())
    return num_layers


def patch_mla(
    model: "ModelWrapperBase",
    report: PatchReport | None = None,
    strict: bool = False,
) -> "ModelWrapperBase":
    mla_config = model.model_config.mla_config
    if mla_config is None:
        return model

    report = report or PatchReport(
        pass_name="MLA",  # nosec B106
        target_module_name=mla_config.module_name,
        expected_replacements=_expected_replacements_from_layers(model),
    )

    # Pass `parallel_group_manager` only to MLA classes whose __init__ accepts
    # it. V4 (Flash/Pro) needs it to pick up `o_proj_tp_group`; V3/V3.2 don't
    # declare the parameter and should receive the legacy 3-arg call.
    extra_kwargs = {}
    mla_cls = mla_config.mla_cls
    if mla_cls is not None and getattr(mla_cls, "supports_parallel_group_manager", False) is True:
        extra_kwargs["parallel_group_manager"] = model.parallel_group_manager

    named_modules = list(model._inner.named_modules())
    for name, module in named_modules:
        # Draft families own their attention modules; never apply target MLA patches under draft.*.
        if config_has_draft_spec(model.model_config) and (name == "draft" or name.startswith("draft.")):
            continue
        if type(module).__name__ == mla_config.module_name:
            report.matched_modules.append(name)
            missing_fields = _missing_required_fields(module, mla_config.field_names)
            if missing_fields:
                report.add_skip(
                    name,
                    type(module).__name__,
                    "missing_required_fields",
                    missing_fields,
                    _candidate_aliases(module, missing_fields),
                )
                continue
            mla_tp_group = model.parallel_group_manager.tp_group
            if mla_config.enable_dsa_cp:
                mla_tp_group = copy.copy(mla_tp_group)
                mla_tp_group.rank_group = [mla_tp_group.rank]
                mla_tp_group.rank_in_group = 0
                mla_tp_group.world_size = 1
            mla = mla_config.mla_cls(
                mla_config,
                module,
                mla_tp_group,
                **extra_kwargs,
            )
            effective_hf_config = getattr(model._inner, "hf_config", model.hf_config)
            if isinstance(mla, Glm5SparseAttention) and glm5_uses_indexshare(effective_hf_config):
                indexer_types = get_glm5_indexer_types(effective_hf_config)
                layer_idx = mla.layer_idx
                mla.indexer_source_layer_idx = resolve_glm5_indexer_source_layer(indexer_types, layer_idx)
                mla.indexer_type = indexer_types[layer_idx]
                mla.skip_topk, mla.next_skip_topk = get_glm5_indexer_flow_flags(indexer_types, layer_idx)
            old_type = type(module).__name__
            model._replace_module(name, mla)
            report.add_replacement(name, old_type, type(mla).__name__)
    attach_patch_report(model, report)
    report.validate(strict=strict)
    return model


def _patch_moe_expert_helper(model: "ModelWrapperBase", module):
    """Helper for MoE patching."""
    profile = get_model_profile(model.hf_config.model_type)
    if not profile or not profile.custom_expert_module_type:
        return

    experts = module.experts
    expert_num = len(experts) if isinstance(experts, torch.nn.ModuleList) else getattr(experts, "num_experts", 0)
    assert isinstance(expert_num, int) and expert_num > 0

    adapter = profile.custom_expert_module_type
    packed = is_3d_tensor_experts(experts, expert_num)
    module.experts = torch.nn.ModuleList(
        [adapter(experts, i) if packed else adapter(experts) for i in range(expert_num)]
    )


def patch_moe(
    model: "ModelWrapperBase",
    custom_moe_layer=None,
    report: PatchReport | None = None,
    strict: bool = False,
) -> "ModelWrapperBase":
    # replace the vanilla mixture-of-expert (MOE) module with the fused one
    # so that it can be "meta" and torch.compile traced and easily optimized
    # by the backend.
    #
    # NOTE: Why we have to replace the vanilla moe module with the fused one:
    # 1. MOE is data-dependent and the vanilla MOE module usually uses the
    #    data-dependent ops like torch.nonzero or torch.where to route the
    #    experts. This makes it impossible to trace with the "meta" device and
    #    torch.compile based on which we conduct the analysis and graph optimizations.
    # 2. The vanilla MOE usually uses a naive python-based for-loop to distribute
    #    the tokens to the experts, which is slow.
    # 3. The vanilla MOE is not written in a way that can be easily scaled up/out
    #    with expert-parallelism (EP).
    moe_config = model.model_config.moe_config
    if not moe_config:
        return model

    report = report or PatchReport(
        pass_name="MoE",  # nosec B106
        target_module_name=moe_config.module_name,
        expected_replacements=_expected_replacements_from_layers(model),
    )
    reset_moe_metadata = False
    native_dspark = bool(getattr(getattr(model._inner, "draft", None), "native_dspark", False))
    for name, module in model._inner.named_modules():
        # Generic Dflash/DSpark uses a dense Qwen3 draft. DeepSeek V4.1 native
        # DSpark instead owns a 128-expert MoE and must be patched for meta/EP.
        if (
            config_has_draft_spec(model.model_config)
            and not native_dspark
            and (name == "draft" or name.startswith("draft."))
        ):
            continue
        if type(module).__name__ == moe_config.module_name:
            if not reset_moe_metadata:
                model.top_k = None
                model.num_routing_experts = None
                reset_moe_metadata = True
            report.matched_modules.append(name)
            missing_fields = _missing_required_fields(module, moe_config.field_names)
            if missing_fields:
                report.add_skip(
                    name,
                    type(module).__name__,
                    "missing_required_fields",
                    missing_fields,
                    _candidate_aliases(module, missing_fields),
                )
                continue
            _patch_moe_expert_helper(model, module)
            if custom_moe_layer is not None:
                moe_layer = custom_moe_layer(moe_config, module)
            else:
                moe_layer = MoELayer(moe_config, module)
            if getattr(module, "tensor_cast_disable_dispatch_ffn_combine", False):
                moe_layer.fused_moe.allow_dispatch_ffn_combine = False

            expert_num = moe_layer.fused_moe.experts.num_experts
            if model.top_k is None:
                model.top_k = moe_layer.top_k
                model.num_routing_experts = expert_num

            old_type = type(module).__name__
            model._replace_module(name, moe_layer)
            report.add_replacement(name, old_type, type(moe_layer).__name__)
    attach_patch_report(model, report)
    report.validate(strict=strict)
    return model


def _shard_model_visual_by_tp_helper(model: "ModelWrapperBase"):
    """Helper for visual sharding."""
    vision_tp_group = getattr(model.parallel_group_manager, "vision_tp_group", model.parallel_group_manager.tp_group)
    tp_size = vision_tp_group.world_size
    visual_layers_path = get_visual_layers_path(model.hf_config.model_type)
    if tp_size <= 1 or visual_layers_path is None:
        return
    pattern = f"{visual_layers_path}.*.attn"
    for name, module in model._inner.named_modules():
        if fnmatch.fnmatchcase(strip_module_name(name), pattern) and (
            hasattr(module, "qkv") or hasattr(module, "wqkv")
        ):
            if module.num_heads % tp_size != 0:
                raise ValueError(
                    "Vision attention TP requires vision_tp_size to divide num_heads exactly, "
                    f"but got module={strip_module_name(name)}, num_heads={module.num_heads}, "
                    f"vision_tp_size={tp_size}."
                )
            module.num_heads = module.num_heads // tp_size


def _get_shared_expert_tp_group(parallel_config, group_manager):
    """Use global TP by default and the DP-axis group for explicit local TP."""
    if parallel_config.shared_expert_tp_size > 1:
        return group_manager.shared_expert_tp_group
    return group_manager.tp_group


def _add_kda_pcp_shard_plan(tp_plan, root, tp_group, pcp_group, tp_pcp_group):
    modules = dict(root.named_modules())
    for name, module in modules.items():
        projections = getattr(module, "tensor_cast_kda_head_projections", ())
        if not projections:
            continue
        if tp_pcp_group is None:
            raise ValueError("KDA PCP TP plan requires the linearized TP x PCP group.")
        prefix = f"{name}." if name else ""
        col = {"tp_group": tp_pcp_group, "global_tp_group": tp_pcp_group, "head_num": module.num_heads}
        for projection in projections:
            path = f"{prefix}{projection}"
            if path in modules:
                tp_plan[strip_module_name(path)] = (COLWISE_LINEAR, dict(col))
        tp_plan[strip_module_name(f"{prefix}o_proj")] = (ROWWISE_LINEAR, {**col, "reduce_output": False})
        module.tensor_cast_tp_group = tp_group
        module.tensor_cast_pcp_group = pcp_group


def shard_model_by_tp(
    model: "ModelWrapperBase",
    report: PatchReport | None = None,
) -> "ModelWrapperBase":
    """
    Replaces all nn.Linear and nn.Embedding modules with Parallel modules based on the
    parallel configuration stored in self.model_config.
    """

    def get_shard_plan(self):
        tp_group = self.parallel_group_manager.tp_group
        # PCP groups are optional: stub managers in unit tests only declare the
        # TP-side groups, in which case every PCP branch below stays inactive.
        pcp_group = getattr(self.parallel_group_manager, "pcp_group", None)
        tp_pcp_group = getattr(self.parallel_group_manager, "tp_pcp_group", None)
        pcp_enabled = pcp_group is not None and pcp_group.world_size > 1
        o_proj_tp_group = self.parallel_group_manager.o_proj_tp_group
        mlp_tp_group = self.parallel_group_manager.mlp_tp_group
        lmhead_tp_group = self.parallel_group_manager.lmhead_tp_group
        vision_tp_group = self.parallel_group_manager.vision_tp_group
        moe_tp_group = self.parallel_group_manager.moe_tp_group
        is_pipeline_stage_local = (
            self.model_config.parallel_config.pipeline_parallel_size == 1
            and self.model_config.parallel_config.source_pipeline_parallel_size > 1
        )

        def get_tp_plan():
            # TODO:
            # 1. the name of modules should be configured;
            # 2. we can define a class to represent the data with clearer semantics
            tp_plan = {}

            embedding_parallel = self.model_config.parallel_config.embedding_parallel
            if embedding_parallel:
                params = {
                    # Vocabulary shards follow the linearized TP x PCP grid when
                    # PCP is on, mirroring vllm-ascend's PCP_X_TP mode.
                    "tp_group": tp_pcp_group if pcp_enabled else tp_group,
                    "shard_mode": embedding_parallel,
                }
                embedding_paths = ["embed_tokens"]
                model_profile = get_model_profile(self.hf_config.model_type)
                if model_profile is not None and model_profile.embedding_module_path:
                    embedding_paths.append(model_profile.embedding_module_path)
                tp_plan.update({path: (PARALLEL_EMBEDDING, params) for path in embedding_paths})

            params = {
                "tp_group": tp_group,
                "global_tp_group": tp_group,
            }
            config_info = self.hf_config if not self.is_vl_model else self.text_config
            language_layers = get_language_layers(self.hf_config.model_type)
            layer_prefixes = [f"{language_layers}"]
            if self.model_config.mtp_config is not None:
                layer_prefixes.append("mtp.layers.*.mtp_block")
            # Dflash/DSpark draft uses a separate Qwen3 GQA plan (never MLA prefixes).
            if self.model_config.mla_config:
                params.update({"head_num": config_info.num_attention_heads})
                mla_cls = self.model_config.mla_config.mla_cls
                enable_dsa_cp = self.model_config.mla_config.enable_dsa_cp
                for prefix in layer_prefixes:
                    q_b_kv_b_params = dict(params)
                    if enable_dsa_cp:
                        q_b_kv_b_params["disable_tp"] = True
                    tp_plan.update(
                        {
                            tp_plan_module_path(prefix, "self_attn.q_proj"): (COLWISE_LINEAR, params),
                            tp_plan_module_path(prefix, "self_attn.q_b_proj"): (COLWISE_LINEAR, q_b_kv_b_params),
                            tp_plan_module_path(prefix, "self_attn.kv_b_proj"): (COLWISE_LINEAR, q_b_kv_b_params),
                        }
                    )
                    tp_plan.update(mla_cls.build_tp_plan_extras(prefix, params, config_info))
            else:
                params.update({"head_num": config_info.num_attention_heads})
                tp_plan.update({f"{language_layers}.*.q_proj": (COLWISE_LINEAR, params)})
                if self.model_config.mtp_config is not None:
                    tp_plan.update(
                        {
                            tp_plan_nested_module_path("mtp.layers.*.mtp_block", "q_proj"): (
                                COLWISE_LINEAR,
                                params,
                            ),
                        }
                    )
                params = params.copy()
                params.update(
                    {
                        "head_num": config_info.num_key_value_heads,
                        "is_replicable": True,
                    }
                )
                tp_plan.update(
                    {
                        f"{language_layers}.*.k_proj": (
                            COLWISE_LINEAR,
                            params,
                        ),
                        f"{language_layers}.*.v_proj": (
                            COLWISE_LINEAR,
                            params,
                        ),
                    }
                )
                if self.model_config.mtp_config is not None:
                    tp_plan.update(
                        {
                            tp_plan_nested_module_path("mtp.layers.*.mtp_block", "k_proj"): (
                                COLWISE_LINEAR,
                                params,
                            ),
                            tp_plan_nested_module_path("mtp.layers.*.mtp_block", "v_proj"): (
                                COLWISE_LINEAR,
                                params,
                            ),
                        }
                    )

            params = {
                "tp_group": o_proj_tp_group,
                "global_tp_group": tp_group,
                "head_num": config_info.num_attention_heads,
            }
            mla_cls = self.model_config.mla_config.mla_cls if self.model_config.mla_config else None
            if self.model_config.mla_config is not None and self.model_config.mla_config.enable_dsa_cp:
                params["disable_tp"] = True
            for prefix in layer_prefixes:
                tp_plan.update({tp_plan_nested_module_path(prefix, "o_proj"): (ROWWISE_LINEAR, params)})
                if mla_cls is not None:
                    tp_plan.update(mla_cls.build_o_proj_tp_plan_extras(prefix, params, config_info))

            model_profile = get_model_profile(self.hf_config.model_type)
            if model_profile is not None and model_profile.model_family in {"qwen3_5", "qwen3_next"}:
                model_name = "Qwen3-Next" if model_profile.model_family == "qwen3_next" else "Qwen3.5"
                linear_num_key_heads = getattr(config_info, "linear_num_key_heads", None)
                linear_num_value_heads = getattr(config_info, "linear_num_value_heads", None)
                linear_key_head_dim = getattr(config_info, "linear_key_head_dim", None)
                linear_value_head_dim = getattr(config_info, "linear_value_head_dim", None)
                if None in (
                    linear_num_key_heads,
                    linear_num_value_heads,
                    linear_key_head_dim,
                    linear_value_head_dim,
                ):
                    raise ValueError(f"{model_name} linear attention TP plan requires linear attention config fields.")
                if model_profile.model_family == "qwen3_next" and linear_key_head_dim != linear_value_head_dim:
                    raise ValueError(
                        f"{model_name} linear attention TP plan requires linear_key_head_dim to equal "
                        f"linear_value_head_dim, but got {linear_key_head_dim} and {linear_value_head_dim}."
                    )
                if linear_num_key_heads % tp_group.world_size != 0:
                    raise ValueError(
                        f"{model_name} linear attention TP plan requires tp_size to divide "
                        f"linear_num_key_heads, but got {linear_num_key_heads} and {tp_group.world_size}."
                    )
                if linear_num_value_heads % tp_group.world_size != 0:
                    raise ValueError(
                        f"{model_name} linear attention TP plan requires tp_size to divide "
                        f"linear_num_value_heads, but got {linear_num_value_heads} and {tp_group.world_size}."
                    )

                linear_attn_col_params = {
                    "tp_group": tp_group,
                    "global_tp_group": tp_group,
                }
                key_width = linear_num_key_heads * linear_key_head_dim
                value_width = linear_num_value_heads * linear_value_head_dim
                qkv_section_heads = (linear_num_key_heads, linear_num_key_heads, linear_num_value_heads)
                for prefix in layer_prefixes:
                    if model_profile.model_family == "qwen3_next":
                        tp_plan.update(
                            {
                                tp_plan_module_path(prefix, "linear_attn.in_proj_qkvz"): (
                                    COLWISE_LINEAR,
                                    {
                                        **linear_attn_col_params,
                                        "head_num": 2 * linear_num_key_heads + 2 * linear_num_value_heads,
                                    },
                                ),
                                tp_plan_module_path(prefix, "linear_attn.in_proj_ba"): (
                                    COLWISE_LINEAR,
                                    {**linear_attn_col_params, "head_num": 2 * linear_num_value_heads},
                                ),
                                tp_plan_module_path(prefix, "linear_attn.out_proj"): (
                                    ROWWISE_LINEAR,
                                    {
                                        "tp_group": o_proj_tp_group,
                                        "global_tp_group": tp_group,
                                        "head_num": linear_num_value_heads,
                                        "reduce_output": True,
                                    },
                                ),
                            }
                        )
                    else:
                        tp_plan.update(
                            {
                                tp_plan_module_path(prefix, "linear_attn.in_proj_qkv"): (
                                    COLWISE_LINEAR,
                                    {
                                        **linear_attn_col_params,
                                        "section_heads": qkv_section_heads,
                                        "section_widths": (key_width, key_width, value_width),
                                    },
                                ),
                                tp_plan_module_path(prefix, "linear_attn.in_proj_z"): (
                                    COLWISE_LINEAR,
                                    {**linear_attn_col_params, "head_num": linear_num_value_heads},
                                ),
                                tp_plan_module_path(prefix, "linear_attn.in_proj_b"): (
                                    COLWISE_LINEAR,
                                    {**linear_attn_col_params, "head_num": linear_num_value_heads},
                                ),
                                tp_plan_module_path(prefix, "linear_attn.in_proj_a"): (
                                    COLWISE_LINEAR,
                                    {**linear_attn_col_params, "head_num": linear_num_value_heads},
                                ),
                                tp_plan_module_path(prefix, "linear_attn.out_proj"): (
                                    ROWWISE_LINEAR,
                                    {
                                        "tp_group": o_proj_tp_group,
                                        "global_tp_group": tp_group,
                                        "head_num": linear_num_value_heads,
                                        "reduce_output": True,
                                    },
                                ),
                            }
                        )

            params = {
                "tp_group": mlp_tp_group,
                "global_tp_group": tp_group,
            }
            for prefix in layer_prefixes:
                tp_plan.update(
                    {
                        tp_plan_module_path(prefix, "mlp.gate_proj"): (COLWISE_LINEAR, params),
                        tp_plan_module_path(prefix, "mlp.up_proj"): (COLWISE_LINEAR, params),
                        tp_plan_module_path(prefix, "mlp.down_proj"): (ROWWISE_LINEAR, params),
                    }
                )
                if model_profile is not None and model_profile.model_family == "glm4v":
                    # Dense GLM-4V fuses gate/up into one 2F projection. The
                    # paired down projection is row-sharded, so gate_up_proj
                    # must be column-sharded by the same MLP TP group.
                    width = config_info.intermediate_size
                    tp_plan[tp_plan_module_path(prefix, "mlp.gate_up_proj")] = (
                        COLWISE_LINEAR,
                        {**params, "section_heads": (width, width)},
                    )
            visual_layers_path = get_visual_layers_path(self.hf_config.model_type)
            if visual_layers_path is not None and vision_tp_group.world_size > 1:
                params = {
                    "tp_group": vision_tp_group,
                    "global_tp_group": vision_tp_group,
                }
                tp_plan.update(
                    {
                        f"{visual_layers_path}.*.attn.qkv": (COLWISE_LINEAR, params),
                        f"{visual_layers_path}.*.attn.proj": (ROWWISE_LINEAR, params),
                        f"{visual_layers_path}.*.attn.wqkv": (COLWISE_LINEAR, params),
                        f"{visual_layers_path}.*.attn.wo": (ROWWISE_LINEAR, params),
                    }
                )
                visual_merger_linear = get_visual_merger_linear(self.hf_config.model_type)
                for key, parallel_type in visual_merger_linear.items():
                    tp_plan[key] = (parallel_type, params)

                params = {
                    "tp_group": vision_tp_group,
                    "global_tp_group": vision_tp_group,
                }
                visual_mlp_linear = get_visual_mlp_linear(self.hf_config.model_type)
                for key, parallel_type in visual_mlp_linear.items():
                    tp_plan[key] = (parallel_type, params)
            if not self.model_config.parallel_config.has_ep():
                params = {
                    "tp_group": moe_tp_group,
                    "global_tp_group": moe_tp_group,
                }
                for prefix in layer_prefixes:
                    tp_plan.update(
                        {
                            f"{prefix}.*.experts.*.gate_proj": (COLWISE_LINEAR, params),
                            f"{prefix}.*.experts.*.up_proj": (COLWISE_LINEAR, params),
                            f"{prefix}.*.experts.*.down_proj": (ROWWISE_LINEAR, params),
                        }
                    )
            else:
                params = {
                    "tp_group": moe_tp_group,
                    "global_tp_group": tp_group,
                }
                if is_pipeline_stage_local:
                    params["gather_slice_data"] = False
                for prefix in layer_prefixes:
                    tp_plan.update(
                        {
                            f"{prefix}.*.experts.*.gate_proj": (COLWISE_LINEAR, params),
                            f"{prefix}.*.experts.*.up_proj": (COLWISE_LINEAR, params),
                            f"{prefix}.*.experts.*.down_proj": (ROWWISE_LINEAR, params),
                        }
                    )

                if self.model_config.moe_config and (
                    self.model_config.moe_config.enable_external_shared_experts
                    or self.model_config.moe_config.host_external_shared_experts
                ):
                    for prefix in layer_prefixes:
                        for projection, kind in (
                            ("gate_proj", COLWISE_LINEAR),
                            ("up_proj", COLWISE_LINEAR),
                            ("down_proj", ROWWISE_LINEAR),
                        ):
                            tp_plan[f"{prefix}.*.shared_expert.*.{projection}"] = (kind, params)

            params = {
                "tp_group": lmhead_tp_group,
                "global_tp_group": tp_group,
                "gather_output": True,
            }
            tp_plan.update({"lm_head": (COLWISE_LINEAR, params)})
            if pcp_enabled:
                # vllm-ascend shards the LM head vocabulary over the linearized
                # TP x PCP grid by default and all-gathers the PCP shards back
                # before sampling (``_get_logits_pcp_weight_sharding``).
                tp_plan["lm_head"] = (
                    COLWISE_LINEAR,
                    {
                        "tp_group": tp_pcp_group,
                        "global_tp_group": tp_pcp_group,
                        "gather_output": True,
                    },
                )
            if self.model_config.mtp_config is not None:
                tp_plan.update({"mtp.lm_head": (COLWISE_LINEAR, params)})

            # Draft-owned attention/FFN plans; shared lm_head/embed follow the target plan only.
            # DSparkWrapper subclasses DflashWrapper, so isinstance covers both.
            draft_enabled = config_has_draft_spec(self.model_config)
            if draft_enabled:
                from tensor_cast.layers.dflash import DflashWrapper

                draft_hf = (
                    getattr(self._inner, "draft_hf_config", None) if isinstance(self._inner, DflashWrapper) else None
                )
                if draft_hf is not None:
                    draft_prefix = "draft.layers.*.dflash_block"
                    q_params = {
                        "tp_group": tp_group,
                        "global_tp_group": tp_group,
                        "head_num": draft_hf.num_attention_heads,
                    }
                    kv_params = {
                        "tp_group": tp_group,
                        "global_tp_group": tp_group,
                        "head_num": draft_hf.num_key_value_heads,
                        "is_replicable": True,
                    }
                    o_params = {
                        "tp_group": o_proj_tp_group,
                        "global_tp_group": tp_group,
                        "head_num": draft_hf.num_attention_heads,
                    }
                    from tensor_cast.layers.dspark import DsparkWrapper

                    kimi_gqa_local_tp = (
                        self.hf_config.model_type == "kimi_k31"
                        and isinstance(self._inner, DsparkWrapper)
                        and tp_group.world_size == 1
                    )
                    exchange_owner_logits = kimi_gqa_local_tp and not pcp_enabled and lmhead_tp_group.world_size > 1
                    if exchange_owner_logits:
                        lmhead_params = {**params, "exchange_owner_logits": True}
                        tp_plan["lm_head"] = (COLWISE_LINEAR, lmhead_params)
                        tp_plan["language_model.lm_head"] = (COLWISE_LINEAR, lmhead_params)
                    if kimi_gqa_local_tp and o_proj_tp_group.world_size > 1:
                        o_params["exchange_owner_tokens"] = True
                    mlp_params = {
                        "tp_group": tp_group if kimi_gqa_local_tp else mlp_tp_group,
                        "global_tp_group": tp_group,
                    }
                    draft = self._inner.draft
                    if callable(getattr(draft, "build_tp_plan", None)):
                        tp_plan.update(draft.build_tp_plan(self.parallel_group_manager))
                    else:
                        tp_plan.update(
                            {
                                # Head-major fused context KV; same head_num as k/v_proj.
                                "draft.context_kv_proj": (COLWISE_LINEAR, kv_params),
                                f"{draft_prefix}.self_attn.q_proj": (COLWISE_LINEAR, q_params),
                                f"{draft_prefix}.self_attn.k_proj": (COLWISE_LINEAR, kv_params),
                                f"{draft_prefix}.self_attn.v_proj": (COLWISE_LINEAR, kv_params),
                                f"{draft_prefix}.self_attn.o_proj": (ROWWISE_LINEAR, o_params),
                                f"{draft_prefix}.mlp.gate_proj": (COLWISE_LINEAR, mlp_params),
                                f"{draft_prefix}.mlp.up_proj": (COLWISE_LINEAR, mlp_params),
                                f"{draft_prefix}.mlp.down_proj": (ROWWISE_LINEAR, mlp_params),
                            }
                        )
                    # Owner-token logits require a replicated Markov projection.
                    if not exchange_owner_logits and getattr(draft, "markov_head", None) is not None:
                        tp_plan.update(
                            {
                                "draft.markov_head.markov_bias": (COLWISE_LINEAR, params),
                            }
                        )
                elif getattr(getattr(self._inner, "draft", None), "native_dspark", False):
                    # Native V4.1 DSpark uses V4.1 MLA/mHC/MoE blocks rather
                    # than the generic Qwen3 DFlash draft backbone.
                    draft_prefix = "draft.layers"
                    q_params = {
                        "tp_group": tp_group,
                        "global_tp_group": tp_group,
                        "head_num": config_info.num_attention_heads,
                    }
                    o_params = {
                        "tp_group": o_proj_tp_group,
                        "global_tp_group": tp_group,
                        "head_num": config_info.num_attention_heads,
                    }
                    native_draft_plan = {
                        f"{draft_prefix}.*.attn.q_b_proj": (COLWISE_LINEAR, q_params),
                        f"{draft_prefix}.*.attn.kv_a_proj_with_mqa": (
                            COLWISE_LINEAR,
                            {**q_params, "head_num": 1, "is_replicable": True},
                        ),
                        f"{draft_prefix}.*.attn.wo_a": (
                            COLWISE_LINEAR,
                            {**q_params, "head_num": int(config_info.o_groups)},
                        ),
                        f"{draft_prefix}.*.attn.o_proj": (ROWWISE_LINEAR, o_params),
                    }
                    # ``--dspark-markov-rank 0`` leaves no markov_bias to shard; keep
                    # the plan aligned with the generic DSpark branch above.
                    draft_module = getattr(self._inner, "draft", None)
                    if getattr(draft_module, "markov_head", None) is not None:
                        native_draft_plan["draft.markov_head.markov_bias"] = (COLWISE_LINEAR, params)
                    tp_plan.update(native_draft_plan)
                    # The draft lm_head may alias the local V/TP inner weight; record the
                    # lm_head gather group so proposal sampling can rebuild full-vocab
                    # logits with or without a Markov head.
                    if draft_module is not None:
                        draft_module.lm_head_tp_group = params.get("tp_group")
                    draft_moe_params = {
                        "tp_group": moe_tp_group,
                        "global_tp_group": moe_tp_group if not self.model_config.parallel_config.has_ep() else tp_group,
                    }
                    tp_plan.update(
                        {
                            f"{draft_prefix}.*.mlp.experts.*.gate_proj": (COLWISE_LINEAR, draft_moe_params),
                            f"{draft_prefix}.*.mlp.experts.*.up_proj": (COLWISE_LINEAR, draft_moe_params),
                            f"{draft_prefix}.*.mlp.experts.*.down_proj": (ROWWISE_LINEAR, draft_moe_params),
                            f"{draft_prefix}.*.mlp.fused_moe.experts.experts.*.gate_proj": (
                                COLWISE_LINEAR,
                                draft_moe_params,
                            ),
                            f"{draft_prefix}.*.mlp.fused_moe.experts.experts.*.up_proj": (
                                COLWISE_LINEAR,
                                draft_moe_params,
                            ),
                            f"{draft_prefix}.*.mlp.fused_moe.experts.experts.*.down_proj": (
                                ROWWISE_LINEAR,
                                draft_moe_params,
                            ),
                        }
                    )

            # GLM5Next full-attention layers keep Q/KV heads TP-local (replicated over
            # PCP) but shard their own output projection over PCP
            # (vllm-ascend ``enable_pcp_o_proj_weight_sharding``, default on).
            # These entries come last so they win over the broad TP-plan globs
            # that also cover the KDA projection names.
            if get_model_family(self.hf_config.model_type) == "glm5_next" and pcp_enabled:
                linear_layer_types = getattr(config_info, "layer_types", None)
                if linear_layer_types is None:
                    raise ValueError("GLM5Next PCP TP plan requires layer_types.")
                if o_proj_tp_group.world_size != tp_group.world_size:
                    raise ValueError(
                        "PCP o_proj weight sharding requires the o_proj TP degree to match TP, "
                        f"got o_proj TP {o_proj_tp_group.world_size} and TP {tp_group.world_size}."
                    )
                attn_o_params = {
                    "tp_group": tp_group,
                    "pcp_group": pcp_group,
                    "head_num": config_info.num_attention_heads,
                }
                for layer_idx, block_type in enumerate(linear_layer_types):
                    attn_prefix = f"{language_layers}.{layer_idx}.self_attn"
                    if block_type != "linear_attention":
                        tp_plan[f"{attn_prefix}.o_proj"] = (PCP_WEIGHT_SWITCH_LINEAR, dict(attn_o_params))

            if pcp_enabled:
                _add_kda_pcp_shard_plan(tp_plan, self._inner, tp_group, pcp_group, tp_pcp_group)
            return tp_plan

        return {"tp_plan": get_tp_plan()}

    shard_plan = get_shard_plan(model)
    tp_plan = shard_plan["tp_plan"]

    parallel_config = model.model_config.parallel_config
    group_manager = model.parallel_group_manager
    projection_overrides = {}
    qkv_size = parallel_config.qkv_iproj_tp_size
    gate_size = parallel_config.gproj_tp_size
    if qkv_size > 1 or gate_size > 1:
        model_type = model.hf_config.model_type
        qkv_group = group_manager.qkv_iproj_tp_group
        gate_group = group_manager.gproj_tp_group
        found_kda = False
        for module in model._inner.modules():
            is_kda = (model_type in ("kimi_k31", "kimi_k3") and {"q_conv1d", "b_proj"} <= module._modules.keys()) or (
                model_type == "glm5_next" and {"forget_gate", "b_proj"} <= module._modules.keys()
            )
            is_dsa_gate = "g_proj" in module._modules and getattr(module, "use_output_gate", False)
            if is_kda:
                found_kda = True
                if qkv_size > 1:
                    module.tensor_cast_qkv_iproj_group = qkv_group
                    for projection, heads in (
                        (module.q_proj, getattr(module, "num_k_heads", module.num_heads)),
                        (module.k_proj, getattr(module, "num_k_heads", module.num_heads)),
                        (module.v_proj, module.num_heads),
                        (module.b_proj, module.num_heads),
                    ):
                        projection_overrides[id(projection)] = (qkv_group, heads)
            if gate_size > 1 and (is_kda or is_dsa_gate):
                gate = getattr(module, "g_proj", None)
                if gate is None:
                    raise ValueError("G projection local TP requires a full-rank output gate")
                module.tensor_cast_gproj_group = gate_group
                projection_overrides[id(gate)] = (gate_group, None)
        if not found_kda:
            raise ValueError("Projection local TP requires a supported KDA layer")

    shared_overrides = {}
    shared_local_tp = parallel_config.shared_expert_tp_size > 1
    parallel_config.shared_expert_global_tp = False
    for moe in model._inner.modules():
        if not isinstance(moe, ParallelMoELayer):
            continue
        shared = moe._inner.fused_moe.shared_experts
        if shared is None or moe.num_external_shared_experts:
            continue
        linears = tuple(getattr(shared, name, None) for name in ("gate_proj", "up_proj", "down_proj"))
        group = moe.shared_expert_tp_group
        if group.world_size == 1:
            continue
        if not all(isinstance(projection, (torch.nn.Linear, QuantLinearBase)) for projection in linears):
            if shared_local_tp:
                raise ValueError("Shared expert local TP requires gate_proj, up_proj and down_proj linears")
            moe.shared_expert_tp_enabled = False
            continue
        if shared_local_tp and linears[2].in_features % group.world_size:
            raise ValueError("Shared expert intermediate size must be divisible by shared_expert_tp_size")
        if shared_local_tp:
            _validate_shared_expert_mx_tp_shard(linears[2], group.world_size)
        for projection, kind in zip(linears, (COLWISE_LINEAR, COLWISE_LINEAR, ROWWISE_LINEAR)):
            shared_overrides[id(projection)] = (group, kind)
    if shared_local_tp and not shared_overrides:
        raise ValueError("shared_expert_tp_size > 1 requires a model with shared experts")
    if shared_overrides and not shared_local_tp:
        parallel_config.shared_expert_global_tp = True

    modules = {}
    module_stripped_to_names = {}
    for name, module in model._inner.named_modules():
        if isinstance(module, (torch.nn.Embedding, torch.nn.Linear, QuantLinearBase)):
            modules[name] = module
            module_stripped_to_names[strip_module_name(name)] = name

    report = report or PatchReport(pass_name="Shard", target_module_name="tp_plan")  # nosec B106
    # Last matching entry wins: specific plans (PCP, draft) are appended after
    # the broad TP globs so they can override them. Wrapping sequentially would
    # shard an already-sharded inner module twice (the first wrapper mutates the
    # module in place), so resolve the winner per module before wrapping.
    module_plan = {}
    for pattern, tp_config in tp_plan.items():
        matches = fnmatch.filter(module_stripped_to_names.keys(), pattern)
        if not matches:
            report.unmatched_patterns.append(pattern)
        for stripped_name in matches:
            module_plan[stripped_name] = (pattern, tp_config)
    for stripped_name, (pattern, tp_config) in module_plan.items():
        name = module_stripped_to_names[stripped_name]
        module = modules[name]
        if id(module) in projection_overrides or id(module) in shared_overrides:
            continue
        parallel_module = PARALLEL_MODULE_CLS[tp_config[0]](module, **tp_config[1])
        model._replace_module(name, parallel_module)
        report.add_replacement(name, type(module).__name__, type(parallel_module).__name__, {"pattern": pattern})

    for name, module in modules.items():
        if id(module) in projection_overrides:
            group, heads = projection_overrides[id(module)]
            parallel_module = PARALLEL_MODULE_CLS[COLWISE_LINEAR](
                module, tp_group=group, global_tp_group=group, head_num=heads, gather_slice_data=False
            )
        elif id(module) in shared_overrides:
            group, kind = shared_overrides[id(module)]
            params = {"tp_group": group, "global_tp_group": group, "gather_slice_data": False}
            if kind == ROWWISE_LINEAR:
                params["reduce_output"] = False
            parallel_module = PARALLEL_MODULE_CLS[kind](module, **params)
        else:
            continue
        model._replace_module(name, parallel_module)
        report.add_replacement(name, type(module).__name__, type(parallel_module).__name__, {"pattern": name})

    if qkv_size > 1 and model.hf_config.model_type in ("kimi_k31", "kimi_k3"):
        for module in model._inner.modules():
            if getattr(module, "tensor_cast_qkv_iproj_group", None) is None:
                continue
            fused_projection = FusedKimiQKVProjection.from_projections((module.q_proj, module.k_proj, module.v_proj))
            if fused_projection is None:
                raise ValueError("Kimi QKV local TP requires compatible Q, K and V projection quantization")
            object.__setattr__(module, "tensor_cast_fused_qkv_projection", fused_projection)
            if model.hf_config.model_type == "kimi_k31":
                object.__setattr__(
                    module, "tensor_cast_padded_beta_projection", PaddedKimiBetaProjection(module.b_proj)
                )

    if model.hf_config.model_type == "kimi_k31":
        local_o_group = group_manager.o_proj_tp_group
        use_local_o = parallel_config.tensor_parallel_size == 1 and local_o_group.world_size > 1
        if use_local_o or gate_size > 1:
            for name, module in model._inner.named_modules():
                if ".draft." in f".{name}." or "vision" in name:
                    continue
                if (
                    use_local_o
                    and isinstance(module, RowParallelLinear)
                    and name.endswith(".o_proj")
                    and module.tp_group is local_o_group
                ):
                    module.kimi_k31_local_output = True
                if gate_size > 1 and getattr(module, "use_output_gate", False):
                    module.tensor_cast_k31_fused_gate = True

    _shard_model_visual_by_tp_helper(model)
    attach_patch_report(model, report)
    return model


def _find_dflash_wrapper(model: "ModelWrapperBase"):
    """Return nested ``DflashWrapper`` / ``DsparkWrapper`` if present."""
    from tensor_cast.layers.dflash import DflashWrapper

    node = getattr(model, "_inner", model)
    seen: set[int] = set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        if isinstance(node, DflashWrapper):
            return node
        node = getattr(node, "_inner", None)
    return None


def _validate_shared_expert_mx_tp_shard(down_proj, tp_size: int) -> None:
    if not isinstance(down_proj, QuantLinearBase) or down_proj.quant_config.quant_type not in MX_QUANT_TYPES:
        return
    if tp_size <= 0:
        raise ValueError("Shared expert down_proj local TP size must be positive")
    if down_proj.in_features <= 0 or down_proj.in_features % tp_size:
        raise ValueError("Shared expert down_proj K must be positive and divisible by the local TP size")
    local_k = down_proj.in_features // tp_size
    if down_proj.group_size <= 0 or local_k <= 0 or local_k % down_proj.group_size:
        raise ValueError("Shared expert down_proj Local TP shards must align with MX weight groups")


def _independent_bf16_head(head):
    """Create an independent meta BF16 head without copying quantized storage.

    TP wrappers already own sharded dimensions: replace only their local Linear
    and preserve the original group objects and gather/slice policy.
    """
    from ..layers.parallel_linear import ParallelLinearBase

    inner = head._inner if isinstance(head, ParallelLinearBase) else head
    if not isinstance(inner, (torch.nn.Linear, QuantLinearBase)):
        raise TypeError("Independent draft head requires a Linear or parallel Linear")
    dense = torch.nn.Linear(
        inner.in_features, inner.out_features, bias=inner.bias is not None, device="meta", dtype=torch.bfloat16
    )
    if isinstance(head, ParallelLinearBase):
        result = copy.copy(head)
        result._modules = dict(head._modules)
        result._parameters = dict(head._parameters)
        result._buffers = dict(head._buffers)
        result._inner = dense
        result.is_quant = False
        result.inner_weight_name = "weight"
        return result
    return dense


def _draft_head_layout(head):
    """Shape and communication policy, excluding quantization/storage identity."""
    from ..layers.parallel_linear import ParallelLinearBase

    inner = head._inner if isinstance(head, ParallelLinearBase) else head
    return (
        inner.in_features,
        inner.out_features,
        inner.bias is not None,
        type(head),
        getattr(head, "in_features", None),
        getattr(head, "out_features", None),
        tuple(getattr(getattr(head, "tp_group", None), "rank_group", ())),
        tuple(getattr(getattr(head, "global_tp_group", None), "rank_group", ())),
        getattr(head, "gather_output", None),
        getattr(head, "gather_slice_data", None),
        getattr(head, "exchange_owner_logits", False),
    )


def _configure_independent_draft_head(draft, target_head):
    layout = _draft_head_layout(target_head)
    if not getattr(draft, "_independent_lm_head", False) or getattr(draft, "_lm_head_layout", None) != layout:
        draft.lm_head = _independent_bf16_head(target_head)
        draft._independent_lm_head = True
        draft._lm_head_layout = layout


def _resync_dflash_shared_vocab(model: "ModelWrapperBase") -> None:
    """Share target embedding and configure an independent BF16 draft head after TP.

    ``draft.set_shared`` runs before ``shard_model``. Replacing ``embed_tokens`` /
    ``lm_head`` with ParallelEmbedding / ColumnParallelLinear leaves draft aliases
    on the raw modules: draft ``lm_head`` then emits local ``V/TP`` logits (no
    gather) while ``markov_bias`` may still be full ``V``, breaking
    ``logits + bias`` under DSpark.
    """
    from tensor_cast.layers.dflash import resolve_target_embed_and_lm_head
    from tensor_cast.layers.utils import ModelWrapperBase

    wrapper = _find_dflash_wrapper(model)
    if wrapper is None or not getattr(wrapper.draft, "_shared_vocab", False):
        return

    embed = None
    lm_head = None
    if isinstance(model, ModelWrapperBase):
        try:
            embed, lm_head = resolve_target_embed_and_lm_head(model)
        except ValueError:
            embed, lm_head = None, None
    if embed is None or lm_head is None:
        unwrapped = model.unwrap() if callable(getattr(model, "unwrap", None)) else None
        if unwrapped is None:
            _unify_dspark_markov_tp_with_lm_head(model)
            return
        embed = getattr(unwrapped, "embed_tokens", None)
        if embed is None and hasattr(unwrapped, "get_input_embeddings"):
            embed = unwrapped.get_input_embeddings()
        lm_head = getattr(unwrapped, "lm_head", None)
        if lm_head is None and hasattr(unwrapped, "get_output_embeddings"):
            lm_head = unwrapped.get_output_embeddings()
    if embed is not None and lm_head is not None:
        _configure_independent_draft_head(wrapper.draft, lm_head)
        wrapper.draft.embed_tokens = embed
    _unify_dspark_markov_tp_with_lm_head(model)


def _unify_dspark_markov_tp_with_lm_head(model: "ModelWrapperBase") -> None:
    """Align DSpark ``markov_bias`` ColumnParallel policy with draft ``lm_head``.

    Main/DFlash ``lm_head`` is ColumnParallel (``gather_output=True`` → full V).
    If draft still aliases the sharded inner Linear (local ``V/TP``), Markov must
    also emit local logits — not full-V bias — so ``logits + bias`` is valid.
    """
    from tensor_cast.layers.parallel_linear import ColumnParallelLinear

    wrapper = _find_dflash_wrapper(model)
    if wrapper is None:
        return
    draft = getattr(wrapper, "draft", None)
    markov = getattr(draft, "markov_head", None) if draft is not None else None
    if markov is None:
        return

    lm_head = draft.lm_head
    if getattr(lm_head, "exchange_owner_logits", False):
        return
    markov_bias = markov.markov_bias

    if isinstance(lm_head, ColumnParallelLinear):
        gather = bool(lm_head.gather_output)
        if isinstance(markov_bias, ColumnParallelLinear):
            markov_bias.gather_output = gather
            return
        if isinstance(markov_bias, (torch.nn.Linear, QuantLinearBase)):
            markov.markov_bias = ColumnParallelLinear(
                markov_bias,
                tp_group=lm_head.tp_group,
                global_tp_group=lm_head.global_tp_group,
                gather_output=gather,
            )
        return

    # draft.lm_head is not the parallel wrapper (local V/TP weights). Keep Markov local.
    if isinstance(markov_bias, ColumnParallelLinear):
        markov_bias.gather_output = False
        return
    if not isinstance(markov_bias, (torch.nn.Linear, QuantLinearBase)):
        return
    local_v = int(getattr(lm_head, "out_features", 0) or 0)
    full_v = int(getattr(markov_bias, "out_features", 0) or 0)
    if local_v <= 0 or full_v <= local_v or full_v % local_v != 0:
        return
    pgm = getattr(model, "parallel_group_manager", None)
    tp_group = getattr(pgm, "tp_group", None) if pgm is not None else None
    lmhead_tp = getattr(pgm, "lmhead_tp_group", None) if pgm is not None else None
    shard_group = lmhead_tp if lmhead_tp is not None else tp_group
    if shard_group is None or int(shard_group.world_size) <= 1:
        return
    if int(shard_group.world_size) != full_v // local_v:
        # Prefer lmhead TP group size when it matches V/(V/TP).
        if tp_group is not None and int(tp_group.world_size) == full_v // local_v:
            shard_group = tp_group
        else:
            return
    markov.markov_bias = ColumnParallelLinear(
        markov_bias,
        tp_group=shard_group,
        global_tp_group=tp_group if tp_group is not None else shard_group,
        gather_output=False,
    )


def shard_model_by_ep(model: "ModelWrapperBase") -> "ModelWrapperBase":
    moe_config = model.model_config.moe_config
    if not moe_config or not getattr(model, "top_k", None) or not getattr(model, "num_routing_experts", None):
        return model

    ep_group = model.parallel_group_manager.ep_group
    model.num_external_shared_experts = 0
    model.num_redundant_experts = 0
    if not model.model_config.parallel_config.has_ep():
        if moe_config.enable_redundant_experts or moe_config.enable_external_shared_experts:
            raise ValueError(
                "enable_redundant_experts / enable_external_shared_experts require expert "
                "parallelism (expert_parallel_size > 1); got expert_parallel_size="
                f"{model.model_config.parallel_config.expert_parallel_size}. "
                "Disable the flags or increase --ep-size."
            )
    else:
        if moe_config.enable_external_shared_experts:
            if ep_group.world_size < 2:
                raise ValueError(
                    "enable_external_shared_experts requires an EP group with at least 2 ranks; "
                    f"got ep_group.world_size={ep_group.world_size}."
                )
            if model.top_k + 1 > ep_group.world_size:
                model.num_external_shared_experts = 1
            else:
                model.num_external_shared_experts = math.ceil(ep_group.world_size / (model.top_k + 1))

            num_routing_experts_device = ep_group.world_size - model.num_external_shared_experts
            model.num_redundant_experts = (
                num_routing_experts_device - model.num_routing_experts % num_routing_experts_device
            )
            if not moe_config.enable_redundant_experts and model.num_redundant_experts == num_routing_experts_device:
                model.num_redundant_experts = 0

            if not moe_config.host_external_shared_experts:
                if model.model_config.parallel_config.rank == -1:
                    model.parallel_group_manager.set_rank(model.num_external_shared_experts)
                else:
                    raise ValueError(
                        "If you want to check the performance of the device with external shared experts, "
                        f"set the rank to -1 or {model.num_external_shared_experts}."
                    )
        else:
            if moe_config.enable_redundant_experts:
                model.num_redundant_experts = ep_group.world_size

    dp_group = model.parallel_group_manager.dp_group
    tp_group = model.parallel_group_manager.tp_group
    moe_tp_group = model.parallel_group_manager.moe_tp_group
    pcp_group = getattr(model.parallel_group_manager, "pcp_group", None)
    shared_expert_tp_group = _get_shared_expert_tp_group(
        model.model_config.parallel_config,
        model.parallel_group_manager,
    )
    routed_expert_global_tp_group = tp_group if model.model_config.parallel_config.has_ep() else moe_tp_group
    for name, module in model._inner.named_modules():
        if isinstance(module, MoELayer):
            model._replace_module(
                name,
                ParallelMoELayer(
                    module,
                    dp_group,
                    routed_expert_global_tp_group,
                    shared_expert_tp_group,
                    ep_group,
                    model.num_external_shared_experts,
                    model.num_redundant_experts,
                    pcp_group=pcp_group,
                    shared_expert_local_tp=model.model_config.parallel_config.shared_expert_tp_size > 1,
                ),
            )
    return model


def shard_model(model: "ModelWrapperBase") -> "ModelWrapperBase":
    shard_model_by_ep(model)
    shard_model_by_tp(model)
    # shard_model_by_tp already resyncs; keep a second call cheap/no-op if missing.
    _resync_dflash_shared_vocab(model)
    wrapper = _find_dflash_wrapper(model)
    if wrapper is not None and callable(getattr(wrapper.draft, "configure_parallel", None)):
        wrapper.draft.configure_parallel(model.parallel_group_manager)
    profile = get_model_profile(model.hf_config.model_type)
    if profile is not None and profile.post_shard_method is not None:
        profile.post_shard_method(model)
    return model


def _exclude_unquantized_dsa_linears(model_config) -> None:
    modules_to_not_convert = model_config.quant_config.modules_to_not_convert
    if modules_to_not_convert is None:
        modules_to_not_convert = []
        model_config.quant_config.modules_to_not_convert = modules_to_not_convert

    # Quantized MLA decomposes kv_b_proj into quantized W_UK/W_UV.
    # DSA-CP must not suppress that prerequisite when attention quant is on.
    attention_quantized = any(config is not None for config in model_config.quant_config.attention_configs.values())
    patterns = ["*indexer*.wk", "*indexer*.weights_proj"]
    if not attention_quantized:
        patterns.append("*.kv_b_proj")
    getattr(model_config.quant_config, "required_linear_exclusions", []).extend(patterns)
    for pattern in patterns:
        if pattern not in modules_to_not_convert:
            modules_to_not_convert.append(pattern)


def _ensure_draft_excluded_from_linear_quant(model: "ModelWrapperBase") -> None:
    """RFC: draft-owned Linear must not share target ``--quantize-linear-action``.

    ``create_quant_config`` patterns like ``*.layers.*`` / ``*.mlp.*`` otherwise match
    ``draft.layers.*.dflash_block.mlp.*`` and quantize draft FFN/Attn projections.
    """
    if not config_has_draft_spec(model.model_config):
        return
    quant_config = getattr(model.model_config, "quant_config", None)
    if quant_config is None:
        return
    exclude = list(quant_config.modules_to_not_convert or [])
    if "draft" not in exclude:
        exclude.append("draft")
    quant_config.modules_to_not_convert = exclude


def _quantize_deepseek_v41_native_dspark(model: "ModelWrapperBase") -> None:
    """Apply the draft checkpoint's own FP8/FP4 storage contract.

    Native V4.1 DSpark is trained and stored independently from the target
    model, so it must not inherit ``--quantize-linear-action``.  Its dense
    attention/projection and shared-expert linears are FP8, while routed
    experts use packed MXFP4 weights with per-32 E8M0 scales.
    """
    draft = getattr(getattr(model, "_inner", None), "draft", None)
    if not bool(getattr(draft, "native_dspark", False)):
        return
    quant_linear_cls = getattr(model.model_config, "quant_linear_cls", None)
    if quant_linear_cls is None:
        return

    draft_quant = QuantConfig()
    fp8 = create_linear_quant_config(QuantizeLinearAction.FP8)
    mxfp4 = create_linear_quant_config(
        QuantizeLinearAction.W4A4_MXFP,
        weight_group_size=32,
        weight_quant_granularity=QuantGranularity.PER_GROUP,
    )
    # First-match wildcard resolution makes the FP8 exceptions override the
    # broad routed-expert rule below.
    for pattern in (
        "main_proj",
        "layers.*.attn.*",
        "layers.*.mlp.fused_moe.shared_experts.*",
        "layers.*.mlp.shared_experts.*",
    ):
        draft_quant.linear_configs[pattern] = fp8
    draft_quant.linear_configs["layers.*"] = mxfp4
    quantize_linear_modules(
        draft,
        quant_linear_cls,
        draft_quant,
        default_config_name=None,
        strip_module_fn=None,
    )


def _draft_attention_layer_indices(model: "ModelWrapperBase") -> set[int]:
    """Attention registry indices owned by DFlash/DSpark draft (skip attention quant)."""
    inner = getattr(model, "_inner", None)
    draft = getattr(inner, "draft", None)
    if draft is None:
        return set()
    idxs = getattr(draft, "_draft_attn_layer_indices", None)
    if idxs:
        return {int(i) for i in idxs}
    return set()


def _exclude_hif8_kv_projection_linears(model):
    """The MLA cache-only recipe executes decomposed KV projections in BF16.

    Preserve their backing floating weight rather than retaining an unregistered
    BF16 copy alongside a quantized kv_b_proj that the MLA path never executes.
    Other Linear modules continue to use the requested quantization action.
    """
    quant_config = model.model_config.quant_config
    if not any(qc is not None and qc.is_hif8_kv for qc in quant_config.attention_configs.values()):
        return
    projection_ids = set()
    for module in model._inner.modules():
        if not isinstance(module, MultiheadLatentAttentionBase):
            continue
        qc = quant_config.attention_configs.get(
            getattr(module, "layer_idx", -1), quant_config.attention_configs.get(-1)
        )
        kv_b_name = module.mla_config.field_names.kv_b_proj
        if qc is not None and qc.is_hif8_kv and kv_b_name is not None and hasattr(module, "kv_b_proj"):
            projection_ids.add(id(module.kv_b_proj))
    projections = [name for name, module in model._inner.named_modules() if id(module) in projection_ids]
    quant_config.required_linear_exclusions.extend(projections)
    excluded = list(quant_config.modules_to_not_convert or [])
    quant_config.modules_to_not_convert = excluded + [name for name in projections if name not in excluded]


def quantize_linear(
    model: "ModelWrapperBase",
    report: PatchReport | None = None,
) -> "ModelWrapperBase":
    """
    Replaces all nn.Linear modules with QuantLinear modules based on the
    quantization configuration stored in self.model_config.
    """
    from ..diffusers.diffusers_model import DiffusersTransformerModel

    if isinstance(model, DiffusersTransformerModel):
        if not model.model_config.quant_linear_cls:
            return model
        root = (
            model._inner.transformer_blocks
            if hasattr(model._inner, "transformer_blocks")
            else model._inner.blocks
            if hasattr(model._inner, "blocks")
            else None
        )
        before = {}
        if root is not None:
            before = {
                name: type(module).__name__
                for name, module in root.named_modules()
                if isinstance(module, torch.nn.Linear)
            }
        quantize_linear_modules(
            root,
            model.model_config.quant_linear_cls,
            model.model_config.quant_config,
            default_config_name="default_dit",
            strip_module_fn=None,
        )
        after_root = root
    else:
        if not model.model_config.quant_linear_cls:
            return model
        mla_config = model.model_config.mla_config
        if mla_config is not None and (
            mla_config.enable_dsa_cp or getattr(model._inner.config, "model_type", None) == "glm_moe_dsa"
        ):
            _exclude_unquantized_dsa_linears(model.model_config)
        _ensure_draft_excluded_from_linear_quant(model)
        _exclude_hif8_kv_projection_linears(model)
        before = {
            name: type(module).__name__
            for name, module in model._inner.named_modules()
            if isinstance(module, torch.nn.Linear)
        }
        quantize_linear_modules(
            model._inner,
            model.model_config.quant_linear_cls,
            model.model_config.quant_config,
            default_config_name=None,
            strip_module_fn=_strip_linear_wrappers,
        )
        after_root = model._inner

    if report is not None and after_root is not None:
        for name, module in after_root.named_modules():
            if name in before and isinstance(module, QuantLinearBase):
                report.add_replacement(name, before[name], type(module).__name__)
    return model


def _bind_attention_quant_config(module, quant_config):
    if quant_config is not None and quant_config.is_hif8_kv:
        # Each layer owns one persistent FP32 scale; include it in model buffers
        # rather than hiding scale storage in an untracked configuration object.
        module.register_buffer("hif8_kv_scale", quant_config.kv_scale.to(device="meta").clone())
        quant_config = dataclasses.replace(quant_config, kv_scale=module.hif8_kv_scale)
    module.quant_config = quant_config


def quantize_attention(
    model: "ModelWrapperBase",
    report: PatchReport | None = None,
) -> "ModelWrapperBase":
    if not hasattr(model.model_config, "quant_config"):
        return model

    attention_configs = model.model_config.quant_config.attention_configs
    default_attention_config = attention_configs.get(-1)
    if any(cfg is not None and cfg.is_mxfp_kv for cfg in attention_configs.values()):
        from ..core.input_generator import _shard_kv_heads, kv_cache_excluded_layer_indices

        parallel = model.model_config.parallel_config
        if model.model_config.mla_config is not None or parallel.decode_context_parallel_size > 1:
            raise ValueError("MXFP attention requires full MHA/GQA without decode context parallelism")
        if getattr(model.hf_config, "model_type", None) in {
            "mimo_v2_flash",
            "minimax_m3",
            "minimax_m3_vl",
            "qwen4_exp",
        }:
            raise ValueError("MXFP attention is unavailable for this model's specialized attention backend")
        kv_heads = _shard_kv_heads(model.text_config.num_key_value_heads, parallel.tensor_parallel_size)
        excluded_layers = kv_cache_excluded_layer_indices(model)
    draft_attn_idxs = _draft_attention_layer_indices(model)
    hif8_mla_layers = set()

    if model.model_config.mla_config:
        for name, module in model._inner.named_modules():
            # Draft is Qwen3 GQA — never apply target MLA attention quant under draft.*.
            if name == "draft" or name.startswith("draft."):
                continue
            if isinstance(module, MultiheadLatentAttentionBase):
                if hasattr(module, "layer_idx") and module.layer_idx in attention_configs:
                    _bind_attention_quant_config(module, attention_configs[module.layer_idx])
                else:
                    _bind_attention_quant_config(module, default_attention_config)
                if module.quant_config is not None:
                    module.quantize_params()
                    if module.quant_config.is_hif8_kv and hasattr(module, "layer_idx"):
                        hif8_mla_layers.add(module.layer_idx)
                    if report is not None:
                        report.add_replacement(
                            name,
                            type(module).__name__,
                            type(module).__name__,
                            {"attention_quantized": True},
                        )

    if hasattr(model, "attention_by_layers"):
        for i in range(model.num_hidden_layers):
            if i in hif8_mla_layers:
                # MLA owns its scale; this ordinary attention registry entry is
                # unused and must not introduce a second persistent scale.
                continue
            if i in draft_attn_idxs:
                # Keep draft attention unquantized (does not share target quant strategy).
                continue
            if i not in model.attention_by_layers:
                continue
            attention_layer = model.attention_by_layers[i]
            layer_config = attention_configs.get(i, default_attention_config)
            if layer_config is not None and layer_config.is_mxfp_kv:
                if i in excluded_layers:
                    continue
                head_dim = model.head_dim
                packed = layer_config.get_quant_dtype() == torch.int4
                if head_dim % 64 or (packed and head_dim != 128):
                    raise ValueError(
                        "MXFP8 attention requires head_dim divisible by 64 and MXFP4 requires head_dim=128"
                    )
                width = kv_heads * head_dim
                # Meta caches reserve space for V descale without copying checkpoint values.
                model.register_buffer(f"attention_{i}_v_descale", torch.empty(width, dtype=torch.uint8, device="meta"))
                reciprocal = torch.empty(width, dtype=model.model_config.dtype, device="meta")
                model.register_buffer(f"attention_{i}_v_reciprocal", reciprocal)
                layer_config = dataclasses.replace(layer_config, kv_scale=reciprocal)
                attention_layer.mxfp_head_dim = head_dim
            _bind_attention_quant_config(attention_layer, layer_config)
            if attention_layer.quant_config is not None and attention_layer.quant_config.is_hif8_kv:
                # attention_by_layers is a plain dict, not a registered ModuleDict.
                # Anchor its persistent scale on the owning model for weight-size
                # and PP accounting, while the attention op uses the same tensor.
                model.register_buffer(f"attention_{i}_hif8_kv_scale", attention_layer.hif8_kv_scale)
            if report is not None and model.attention_by_layers[i].quant_config is not None:
                report.add_replacement(
                    f"attention_by_layers.{i}",
                    type(model.attention_by_layers[i]).__name__,
                    type(model.attention_by_layers[i]).__name__,
                    {"attention_quantized": True},
                )
    return model


def quantize_model(
    model: "ModelWrapperBase",
    report: PatchReport | None = None,
) -> "ModelWrapperBase":
    from ..diffusers.diffusers_model import DiffusersTransformerModel

    report = report or PatchReport(pass_name="Quant", target_module_name="quantizable modules")  # nosec B106
    quantize_linear(model, report=report)
    if not isinstance(model, DiffusersTransformerModel):
        quantize_attention(model, report=report)
        _quantize_deepseek_v41_native_dspark(model)
    quant_config = model.model_config.quant_config
    if quant_config is not None and quant_config.linear_overrides:
        validate_applied_overrides(model._inner, quant_config)
        _guard_json_moe_fusion(model)
    attach_patch_report(model, report)
    return model


def _guard_json_moe_fusion(model):
    """Keep unsupported mixed/static expert recipes out of the monolithic DFC op."""
    from ..quantize_utils import LinearQuantType

    allowed_types = {LinearQuantType.W8A8, LinearQuantType.W4A8, LinearQuantType.FP8, LinearQuantType.MXFP4}
    for module in model._inner.modules():
        if not isinstance(module, MoELayer) or module.fused_moe.experts is None:
            continue
        experts = module.fused_moe.experts
        configs = [
            getattr(child, "quant_config", None)
            for child in experts.modules()
            if isinstance(child, (torch.nn.Linear, QuantLinearBase))
        ]
        first = configs[0] if configs else None
        compatible = len({quantization_signature(c) for c in configs}) == 1 and (
            first is None or (first.quant_type in allowed_types and first.activation_scale is None)
        )
        if not compatible:
            module.fused_moe.allow_dispatch_ffn_combine = False
