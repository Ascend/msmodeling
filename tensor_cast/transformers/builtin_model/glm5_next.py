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

"""TensorCast profile for the language path of GLM-5.3-Flash."""

import torch

from ...layers import COLWISE_LINEAR, ROWWISE_LINEAR
from ...layers.glm5_next import (
    Glm5NextSparseAttention,
    glm5_next_decoder_forward,
    glm5_next_kda_forward,
    glm5_next_mhc_head_forward,
    glm5_next_mhc_forward,
    prepare_fused_kda_projection,
    prepare_glm5_next_mhc_weights,
)
from ...layers.mtp import MultiTokenPredictorLayer
from ..custom_model_registry import ModelProfile, register_model_profile, resolve_visual_config


def run_pcp_output_epilogue(hidden_states, pcp_group, router_width: int = 0):
    """Gather the global hidden/router buffers and scatter rows back per rank.

    vllm-ascend's PCP model epilogue gathers the global-shaped hidden buffer and
    the last MoE router statistics, then reduce_scatters the rows so each rank
    keeps its own token slice.
    """
    global_hidden = hidden_states.repeat(1, pcp_group.world_size, 1)
    pcp_group.all_gather(global_hidden, dim=1)
    reduced = pcp_group.reduce_scatter(global_hidden, dim=1)
    if router_width > 0:
        router_logits = global_hidden.new_empty((1, global_hidden.shape[1], router_width), dtype=torch.float32)
        pcp_group.all_gather(router_logits, dim=1)
    return reduced


class Glm5NextMoeExpertMLP(torch.nn.Module):
    """Expose a packed GLM5Next expert as TensorCast's standard SwiGLU MLP."""

    def __init__(self, original_experts_module: torch.nn.Module, expert_idx: int):
        super().__init__()
        hidden_size = original_experts_module.hidden_dim
        intermediate_size = original_experts_module.intermediate_dim
        self.swiglu_limit = original_experts_module.swiglu_limit
        self.gate_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = torch.nn.Linear(intermediate_size, hidden_size, bias=False)

        with torch.no_grad():
            gate_weight, up_weight = original_experts_module.gate_up_proj[expert_idx].chunk(2, dim=0)
            self.gate_proj.weight.copy_(gate_weight)
            self.up_proj.weight.copy_(up_weight)
            self.down_proj.weight.copy_(original_experts_module.down_proj[expert_idx])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            torch.ops.tensor_cast.clamped_swiglu(
                self.gate_proj(hidden_states), self.up_proj(hidden_states), self.swiglu_limit
            )
        )


def _exclude_unquantized_glm5_next_projections(model) -> None:
    """Keep the projections BF16 that the reference profile leaves unquantized.

    The measured vllm-ascend graph runs the KDA Q/K/V/O projections and the MLA
    Q-LoRA pair in BF16; only the KDA b/f_a/g_a (and f_b/g_b) projections and the
    MLA KV path are quantized. Name patterns cannot express that because
    q_proj/o_proj exist on both attention classes, so resolve the exact module
    names from the layer type before quantize_model runs.
    """
    quant_config = getattr(getattr(model, "model_config", None), "quant_config", None)
    if quant_config is None:
        return
    from transformers.models.glm5_next.modeling_glm5_next import (
        Glm5NextTextAttention,
        Glm5NextTextLinearAttention,
    )

    excluded = list(quant_config.modules_to_not_convert or [])
    for name, module in model._inner.named_modules():
        is_mla = False
        if isinstance(module, Glm5NextTextLinearAttention):
            keep_bf16 = ("q_proj", "k_proj", "v_proj", "o_proj")
        elif isinstance(module, Glm5NextTextAttention):
            # MLA quantizes the KV path only; the Q-LoRA projections stay BF16.
            keep_bf16 = ("q_a_proj", "q_b_proj", "q_proj")
            is_mla = True
        else:
            continue
        for attribute in keep_bf16:
            if getattr(module, attribute, None) is None:
                continue
            qualified = f"{name}.{attribute}" if name else attribute
            candidates = [qualified]
            if is_mla and ".self_attn." in qualified:
                # MLA attention is wrapped by patch_mla after patch_model, which
                # inserts an ``_inner`` segment before the HF module attributes.
                candidates.append(qualified.replace(".self_attn.", ".self_attn._inner."))
            for candidate in candidates:
                if candidate not in excluded:
                    excluded.append(candidate)
    quant_config.modules_to_not_convert = excluded


def patch_method_for_glm5_next(_model) -> None:
    """Bridge GLM5Next's NoPE MLA and KDA calls to TensorCast wrappers."""
    from transformers.models.glm5_next.modeling_glm5_next import (
        Glm5NextModel,
        Glm5NextTextDecoderLayer,
        Glm5NextTextHyperHead,
        Glm5NextTextLinearAttention,
        Glm5NextTextTopkRouter,
        Glm5NextTextHyperConnection,
        Glm5NextTextMLP,
        Glm5NextTextModel,
    )

    if not getattr(Glm5NextTextDecoderLayer, "_tensor_cast_glm5_next_nope_patch", False):
        Glm5NextTextDecoderLayer.forward = glm5_next_decoder_forward
        Glm5NextTextDecoderLayer._tensor_cast_glm5_next_nope_patch = True
        Glm5NextTextLinearAttention.forward = glm5_next_kda_forward
        Glm5NextTextLinearAttention.prepare_tensor_cast_weights = prepare_fused_kda_projection
        Glm5NextTextHyperConnection.forward = glm5_next_mhc_forward
        Glm5NextTextHyperConnection.prepare_tensor_cast_weights = prepare_glm5_next_mhc_weights
        Glm5NextTextHyperHead.forward = glm5_next_mhc_head_forward

        def router_forward(self, hidden_states):
            hidden_states = hidden_states.view(-1, self.hidden_dim)
            logits = torch.ops.tensor_cast.glm5_next_router_linear(
                hidden_states.to(torch.bfloat16), self.weight.to(torch.bfloat16)
            )
            weights, indices = torch.ops.tensor_cast.glm5_next_moe_gating_topk(
                logits.float(),
                self.e_score_correction_bias.float(),
                self.top_k,
                self.num_group,
                self.topk_group,
                self.norm_topk_prob,
                self.routed_scaling_factor,
            )
            return logits, weights, indices

        Glm5NextTextTopkRouter.forward = router_forward

        def patched_mlp_forward(self, hidden_states):
            return self.down_proj(
                torch.ops.tensor_cast.clamped_swiglu(
                    self.gate_proj(hidden_states), self.up_proj(hidden_states), self.swiglu_limit
                )
            )

        Glm5NextTextMLP.forward = patched_mlp_forward
        original_get_placeholder_mask = Glm5NextModel.get_placeholder_mask

        def patched_get_placeholder_mask(self, *args, **kwargs):
            # TensorCast uses meta image features. The upstream token-count
            # check materializes a scalar with ``.item()`` and is therefore
            # not evaluable in a shape-only simulation. Keep the masks and
            # skip only that value-dependent consistency check.
            kwargs["image_features"] = None
            kwargs["video_features"] = None
            return original_get_placeholder_mask(self, *args, **kwargs)

        Glm5NextModel.get_placeholder_mask = patched_get_placeholder_mask

        original_text_model_forward = Glm5NextTextModel.forward

        def patched_text_model_forward(self, *args, **kwargs):
            outputs = original_text_model_forward(self, *args, **kwargs)
            pcp_group = getattr(self, "tensor_cast_pcp_group", None)
            attention_meta = kwargs.get("attention_meta")
            if (
                pcp_group is not None
                and pcp_group.world_size > 1
                and attention_meta is not None
                and getattr(attention_meta, "pcp_restore_idx", None) is not None
            ):
                # vllm-ascend's PCP model epilogue gathers the final hidden
                # states for the global head and scatters the rows back to each
                # rank, then gathers the router statistics of the last MoE
                # layer for load-balance accounting.
                router_width = int(getattr(self.config, "n_routed_experts", 0) or 0)
                outputs.last_hidden_state = run_pcp_output_epilogue(outputs.last_hidden_state, pcp_group, router_width)
            return outputs

        Glm5NextTextModel.forward = patched_text_model_forward

    tp_group = _model.parallel_group_manager.tp_group
    pcp_group = _model.parallel_group_manager.pcp_group
    for module in _model._inner.modules():
        if isinstance(module, Glm5NextTextLinearAttention):
            module.tensor_cast_kda_head_projections = (
                "q_proj",
                "k_proj",
                "v_proj",
                "b_proj",
                "forget_gate.f_b_proj",
                "g_b_proj",
            )
            module.tensor_cast_tp_size = tp_group.world_size
            module.tensor_cast_tp_rank = tp_group.rank_in_group
            module.tensor_cast_tp_group = tp_group
            module.tensor_cast_pcp_group = pcp_group
        elif isinstance(module, Glm5NextTextModel):
            module.tensor_cast_pcp_group = pcp_group
        elif isinstance(module, MultiTokenPredictorLayer):
            # The MTP block owns its token domain (global rows on the prefill
            # step, one replicated token afterwards), so it needs the PCP group
            # to place that domain before handing rows to its sublayers.
            module.tensor_cast_pcp_group = pcp_group
    _exclude_unquantized_glm5_next_projections(_model)


GLM5_NEXT_VISUAL_CONFIG = resolve_visual_config(
    {
        "visual_merger_linear_mapping": {
            "visual.merger.gate_proj": COLWISE_LINEAR,
            "visual.merger.up_proj": COLWISE_LINEAR,
            "visual.merger.down_proj": ROWWISE_LINEAR,
        },
        "visual_mlp_linear_mapping": {
            "visual.blocks.*.mlp.gate_proj": COLWISE_LINEAR,
            "visual.blocks.*.mlp.up_proj": COLWISE_LINEAR,
            "visual.blocks.*.mlp.down_proj": ROWWISE_LINEAR,
        },
    }
)


register_model_profile(
    ModelProfile(
        model_type="glm5_next",
        mtp_block_module_name="Glm5NextTextDecoderLayer",
        mtp_attention_layer_type="deepseek_sparse_attention",
        mtp_share_target_lm_head=True,
        mtp_use_native_block_count=True,
        moe_module_name="Glm5NextTextMoE",
        moe_num_experts_key=["text_config", "n_routed_experts"],
        moe_gate_returns_raw_logits=False,
        mla_module_name="Glm5NextTextAttention",
        mla_module_class_type=Glm5NextSparseAttention,
        custom_expert_module_type=Glm5NextMoeExpertMLP,
        model_family="glm5_next",
        patch_method=patch_method_for_glm5_next,
        **GLM5_NEXT_VISUAL_CONFIG,
    )
)
