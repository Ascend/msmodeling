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
model_builder
"""

import contextlib
import logging

import torch
from transformers.initialization import no_init_weights

from .. import config
from ..core.config_resolver import ConfigResolver
from ..core.user_config import UserInputConfig
from ..layers.dflash import DflashWrapper
from ..layers.internal import CopyLayerWrapper, OpEfficiencyLayerWrapper, RegionMarkerWrapper
from ..layers.mtp import MtpWrapper
from ..pipeline_parallel import (
    apply_stage_boundaries,
    build_pipeline_plan,
    build_stage_model_config,
    PipelineModel,
    PipelineStageModel,
    UnsupportedPPConfigurationError,
)
from ..transformers.custom_model_registry import (
    get_model_profile,
    get_visual,
    get_visual_layers,
    get_vl_language_model,
)
from ..transformers.model import CausalLmWrapper, TransformerModel
from ..transformers.utils import init_on_device_without_buffers

logger = logging.getLogger(__name__)


def _mark_op_efficiency_layers(model, user_input, layer_start=0):
    if not user_input.capture_op_efficiency_invocations:
        return
    from ..transformers.transformations import _resolve_target_decoder_layers

    groups = [("decoder", _resolve_target_decoder_layers(model), layer_start)]
    if model.is_vl_model and not user_input.language_model_only:
        groups.append(("vision", get_visual_layers(model), 0))
    wrapper = model._inner
    if isinstance(wrapper, MtpWrapper):
        groups.append(("mtp", wrapper.mtp.layers, 0))
    if isinstance(wrapper, DflashWrapper):
        groups.append(("draft", wrapper.draft.layers, 0))
    for group, layers, start in groups:
        if layers is None:
            continue
        for index, layer in enumerate(layers):
            if isinstance(layer, OpEfficiencyLayerWrapper):
                continue
            source = layer.representative if isinstance(layer, CopyLayerWrapper) else layer
            if isinstance(source, RegionMarkerWrapper):
                source = source._inner
            layer_type = f"{group}:{type(source).__name__}"
            layers[index] = OpEfficiencyLayerWrapper(layer, f"{group}.{start + index}", layer_type)


def _prepare_vl_compile(model: TransformerModel) -> bool:
    # We intentionally skip compiling the visual encoder (ViT-like) by wrapping
    # visual.forward with torch._dynamo.disable and disabling full-graph:
    # 1) The visual path contributes a relatively small portion of end-to-end time (~20%),
    #    so the optimization headroom is limited.
    # 2) Vision blocks have few profitable fusion opportunities; even if fused,
    #    the expected gains are small compared to the language path.
    # 3) The current implementation causes compile errors and requires substantial
    #    adaptation effort (it is largely Python-level and not torch-native).
    # This introduces a deliberate graph break to improve stability with negligible
    # impact on overall performance analysis.
    logger.warning(
        "Skipping compile for visual encoder: wrap visual.forward with torch._dynamo.disable "
        "(small share ~20%, limited fusion benefit, current compile errors; introduces graph break)."
    )
    visual = get_visual(model)
    if visual is not None and hasattr(visual, "forward"):
        import torch._dynamo

        orig_forward = visual.forward

        def _wrapped_forward(*args, **kwargs):
            @torch._dynamo.disable
            def _call(*a, **k):
                return orig_forward(*a, **k)

            return _call(*args, **kwargs)

        visual.forward = _wrapped_forward
    return False


def _supports_pipeline_text_path(model_config) -> bool:
    """Return whether a VL profile exposes a language-only layer path for PP."""
    hf_config = getattr(model_config, "hf_config", None)
    if getattr(hf_config, "vision_config", None) is None:
        return True
    profile = get_model_profile(getattr(hf_config, "model_type", ""))
    return bool(
        profile
        and getattr(profile, "language_module_path", None)
        and getattr(profile, "language_layers_path_str", None)
    )


def _narrow_pipeline_vl_stage_to_language_model(
    stage_model: TransformerModel,
    stage_spec=None,
) -> TransformerModel:
    """Run pipeline stages through the VL profile's language module only."""
    if not getattr(stage_model, "is_vl_model", False) or not hasattr(stage_model, "unwrap"):
        return stage_model
    existing_inner = getattr(stage_model, "_inner", None)
    # Keep the speculative wrapper (MTP or DFlash/DSpark) and only re-wire its
    # target inner to the narrowed language model; dropping the wrapper would
    # discard the draft model while ServingCast still folds by acceptance length.
    # DsparkWrapper subclasses DflashWrapper.
    existing_spec_wrapper = existing_inner if isinstance(existing_inner, (MtpWrapper, DflashWrapper)) else None
    existing_lm_head = getattr(existing_inner, "lm_head", None)
    try:
        language_model = get_vl_language_model(stage_model)
    except AttributeError:
        return stage_model
    if language_model is None:
        return stage_model

    from .resident_memory import resident_memory_policy

    if resident_memory_policy(stage_model).retain_vision and (stage_spec is None or stage_spec.is_first):
        # Keep the deployed vision tower resident on the first PP stage even
        # though the PP execution path is narrowed to language-only forward.
        visual = get_visual(stage_model)
        if visual is not None:
            stage_model.add_module("_resident_vision", visual)
        mm = getattr(stage_model.unwrap(), "mm_projector", None)
        if mm is not None:
            stage_model.add_module("_resident_mm_projector", mm)

    dtype_context = (
        stage_model.set_default_dtype() if hasattr(stage_model, "set_default_dtype") else contextlib.nullcontext()
    )
    with dtype_context, init_on_device_without_buffers("meta"), no_init_weights():
        language_wrapper = CausalLmWrapper(stage_model.text_config, language_model)
    if isinstance(existing_lm_head, torch.nn.Module):
        language_wrapper.lm_head = existing_lm_head
    if existing_spec_wrapper is not None:
        existing_spec_wrapper._inner = language_wrapper
        stage_model._inner = existing_spec_wrapper
    else:
        stage_model._inner = language_wrapper
    stage_model.is_vl_model = False
    if getattr(stage_model, "_pipeline_body_path", None) is not None:
        # Model-owned bodies expose a stage-forward protocol; narrowing may
        # change their path, but common construction never imports model types.
        matches = [
            name
            for name, module in stage_model._inner.named_modules()
            if callable(getattr(module, "forward_pipeline", None))
        ]
        if len(matches) != 1:
            raise ValueError("PP narrowing requires exactly one pipeline execution body")
        stage_model._pipeline_body_path = matches[0]
    return stage_model


def _prepare_derived_weights(model) -> None:
    """Materialise load-time weight transformations before the measured run."""
    for module in model.modules():
        prepare = getattr(module, "prepare_tensor_cast_weights", None)
        if callable(prepare):
            prepare()


def _build_pipeline_model(
    user_input: UserInputConfig,
    model_config,
    omitted_paths: tuple[str, ...] = (),
) -> PipelineModel:
    if not _supports_pipeline_text_path(model_config):
        raise UnsupportedPPConfigurationError(
            "Pipeline parallel model construction only supports text-only decoder models "
            "or VL profiles with an explicit language module path for now."
        )
    pp_size = model_config.parallel_config.pipeline_parallel_size
    layer_partition = user_input.pp_layer_partition
    plan = build_pipeline_plan(model_config, pp_size, layer_partition=layer_partition)
    logger.info("Building pipeline model with %d stages", pp_size)
    stages = []
    for stage_index, stage_spec in enumerate(plan.stages, start=1):
        logger.info(
            "Building pipeline stage %d/%d with layers [%d, %d)",
            stage_index,
            pp_size,
            stage_spec.layer_start,
            stage_spec.layer_end,
        )
        stage_model_config = build_stage_model_config(model_config, stage_spec)
        stage_model = TransformerModel(
            user_input.model_id,
            stage_model_config,
            omitted_paths=omitted_paths,
        )
        # MiniMax image embedding belongs to stage 0. Other stages retain the
        # existing language-only path and do not own duplicate vision weights.
        if not (
            stage_spec.is_first
            and model_config.hf_config.model_type == "minimax_m3_vl"
            and user_input.image_batch_size is not None
        ):
            stage_model = _narrow_pipeline_vl_stage_to_language_model(stage_model, stage_spec)
        apply_stage_boundaries(stage_model, stage_spec)
        _prepare_derived_weights(stage_model)
        _mark_op_efficiency_layers(stage_model, user_input, stage_spec.layer_start)
        if user_input.do_compile:
            import torch
            from ..compilation import get_backend

            config.compilation.fusion_patterns.enable_dispatch_ffn_combine = bool(
                user_input.enable_dispatch_ffn_combine
            )
            stage_model = torch.compile(
                stage_model,
                backend=get_backend(device_name=user_input.device),
                dynamic=user_input.dynamic_shapes,
                fullgraph=not user_input.allow_graph_break,
            )
        stages.append(PipelineStageModel(stage_spec=stage_spec, model=stage_model))
    logger.info("Pipeline model construction completed with %d stages", len(stages))
    return PipelineModel(model_config=model_config, plan=plan, stages=stages)


def build_model(
    user_input: UserInputConfig | None = None,
    *,
    defer_compile: bool = False,
) -> TransformerModel | PipelineModel:
    """
    Build a transformer model based on the given args

    :param user_input: user_input
    :return: The loaded (and possibly compiled) Transformer or Pipeline model.
    """
    config.compilation.fusion_patterns.enable_mlapo = bool(user_input and user_input.enable_mlapo)
    config_resolver = ConfigResolver(user_input=user_input)
    model_config = config_resolver.resolve()
    omitted_paths = ()
    if user_input.language_model_only and getattr(model_config.hf_config, "vision_config", None) is not None:
        profile = get_model_profile(model_config.hf_config.model_type)
        if profile is None or not profile.visual_module_path:
            raise ValueError("language_model_only requires the model profile to declare visual_module_path")
        omitted_paths = (
            profile.visual_module_path,
            *profile.language_model_only_extra_paths,
        )
    if model_config.parallel_config.pipeline_parallel_size > 1:
        return _build_pipeline_model(
            user_input,
            model_config,
            omitted_paths=omitted_paths,
        )

    model = TransformerModel(user_input.model_id, model_config, omitted_paths=omitted_paths)
    _prepare_derived_weights(model)
    _mark_op_efficiency_layers(model, user_input)
    return model if defer_compile else compile_model(model, user_input)


def compile_model(model, user_input: UserInputConfig):
    """Apply the official compiler wrapper, including deferred native fallbacks."""
    use_full_graph = not user_input.allow_graph_break
    if user_input.do_compile and getattr(model, "is_vl_model", False):
        use_full_graph = _prepare_vl_compile(model)
    if user_input.do_compile:
        import torch
        from ..compilation import get_backend

        config.compilation.fusion_patterns.enable_dispatch_ffn_combine = bool(user_input.enable_dispatch_ffn_combine)
        model = torch.compile(
            model,
            backend=get_backend(device_name=user_input.device),
            dynamic=user_input.dynamic_shapes,
            fullgraph=use_full_graph,
        )
    return model
