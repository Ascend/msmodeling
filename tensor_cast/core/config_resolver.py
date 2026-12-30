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
Resolves and configures model settings for tensor cast operations.
"""

import logging
from functools import cached_property
from pathlib import Path

import torch
import yaml

from ..core.quantization.datatypes import QuantizeAttentionAction, QuantizeLinearAction
from ..core.user_config import UserInputConfig
from ..layers.attention import AttentionTensorCast
from ..layers.quant_linear import TensorCastQuantLinear
from ..model_capabilities import SPECULATIVE_DFLASH, SPECULATIVE_MTP
from ..model_config import (
    DflashConfig,
    DsparkConfig,
    MlaConfig,
    ModelConfig,
    MtpConfig,
    ParallelConfig,
    QuantConfig,
)
from ..transformers.custom_model_registry import (
    get_mla_module,
    get_mla_module_name,
    get_model_profile,
    get_moe_config,
    get_mtp_block_module_name,
)
from ..transformers.utils import AutoModelConfigLoader

logger = logging.getLogger(__name__)

# vLLM-Ascend's GLM5Next initializer rejects a verification window wider than
# the AscendC recurrent KDA kernel can hold (num_spec + 1 <= 8).
_GLM5_NEXT_KDA_MAX_RECURRENT_TOKENS = 8


def _resolve_native_mtp_layers(hf_config) -> int | None:
    """Return the checkpoint-native physical MTP block count when declared."""
    for config in (
        getattr(hf_config, "text_config", None),
        getattr(hf_config, "hf_text_config", None),
        hf_config,
    ):
        native_mtp_layers = getattr(config, "num_nextn_predict_layers", None)
        if isinstance(native_mtp_layers, int) and not isinstance(native_mtp_layers, bool) and native_mtp_layers > 0:
            return native_mtp_layers
    return None


def _uses_native_mtp_block_count(model_type: str | None) -> bool:
    """Whether this model profile resolves physical MTP blocks from the checkpoint."""
    if not model_type:
        return False
    profile = get_model_profile(model_type)
    if profile is None and model_type == "glm5_next_text":
        profile = get_model_profile("glm5_next")
    return bool(profile and getattr(profile, "mtp_use_native_block_count", False))


def _resolve_effective_mtp_layers(hf_config, model_type: str | None, num_mtp_tokens: int) -> int:
    """Resolve physical MTP blocks for the quant config and model build.

    Only profiles that explicitly opt in (currently GLM5Next) use the
    checkpoint-native ``num_nextn_predict_layers``; every other model keeps the
    previous behavior where physical blocks equal the requested rollout depth.
    """
    requested = max(int(num_mtp_tokens or 0), 0)
    if requested == 0 or not _uses_native_mtp_block_count(model_type):
        return requested
    return _resolve_native_mtp_layers(hf_config) or requested


def _resolve_model_quant_config(model_type: str | None, quant_config: QuantConfig, hf_config=None) -> QuantConfig:
    """Apply the model profile's quantization overrides, when present."""
    profile = get_model_profile(model_type) if model_type else None
    resolver = getattr(profile, "quant_config_resolver", None)
    if resolver is None:
        return quant_config
    import inspect

    # Existing adapters keep their one-argument contract.
    kwargs = {"hf_config": hf_config} if "hf_config" in inspect.signature(resolver).parameters else {}
    resolved = resolver(quant_config, **kwargs)
    return quant_config if resolved is None else resolved


def _resolve_text_config(hf_config):
    """Return a nested text config when the HF config exposes one."""
    get_text_config = getattr(hf_config, "get_text_config", None)
    if callable(get_text_config):
        return get_text_config()
    return getattr(hf_config, "text_config", hf_config)


def _resolve_model_dtype(hf_config) -> torch.dtype:
    """Return the floating-point working dtype declared by a model config.

    HuggingFace configurations use both the legacy ``torch_dtype`` field and
    the newer ``dtype`` field.  For multimodal configurations the text model
    can own that field, while the outer config does not.  TensorCast uses one
    working dtype for the wrapped model, so prefer the outer declaration and
    then the text declaration.  FP16 remains the backwards-compatible
    fallback for absent or unsupported declarations.
    """
    configs = [hf_config]
    get_text_config = getattr(hf_config, "get_text_config", None)
    if callable(get_text_config):
        text_config = get_text_config()
        if text_config is not hf_config:
            configs.append(text_config)
    elif (text_config := getattr(hf_config, "text_config", None)) is not None:
        configs.append(text_config)

    aliases = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "float": torch.float32,
    }
    supported_dtypes = set(aliases.values())
    for config in configs:
        for field_name in ("torch_dtype", "dtype"):
            value = getattr(config, field_name, None)
            if isinstance(value, torch.dtype):
                if value in supported_dtypes:
                    return value
            elif isinstance(value, str):
                dtype = aliases.get(value.lower().removeprefix("torch."))
                if dtype is not None:
                    return dtype
            elif value is None:
                continue

            logger.warning(
                "Ignoring unsupported model configuration %s=%r; trying the next dtype declaration.",
                field_name,
                value,
            )

    return torch.float16


class ConfigResolver:
    """
    Resolves and configures model settings for tensor cast operations.

    This class handles the configuration of various model components including
    parallelization, quantization, MoE (Mixture of Experts), MLA (Multihead Latent Attention),
    and MTP (Multi-Token Prediction) settings. It loads the HuggingFace model configuration
    and applies user-specified overrides.

    Attributes:
        model_id: The identifier of the model to configure.
        hf_config: The loaded HuggingFace model configuration.
        user_input: User-provided input configuration.
        model_config: The resolved model configuration containing all settings.
    """

    def __init__(
        self,
        model_id: str = "",
        user_input: UserInputConfig = None,
        parallel_config: ParallelConfig = None,
        quant_config: QuantConfig = None,
    ):
        """
        Initialize the ConfigResolver.

        Args:
            model_id: The identifier of the model to configure. If empty, will use user_input.model_id.
            user_input: User-provided input configuration. If None, parallel_config and quant_config must be provided.
            parallel_config: Parallelization configuration. Required if user_input is None.
            quant_config: Quantization configuration. Required if user_input is None.

        Raises:
            ValueError: If user_input is None and either parallel_config or quant_config is None.
        """
        self.model_id = model_id or (user_input.model_id if user_input is not None else "")
        auto_loader = AutoModelConfigLoader()
        load_config_kwargs = {"remote_source": user_input.remote_source} if user_input is not None else {}
        self.hf_config = auto_loader.load_config(self.model_id, **load_config_kwargs)
        self.user_input = user_input

        if user_input is not None:
            model_type = getattr(self.hf_config, "model_type", None)
            num_mtp_tokens = getattr(user_input, "num_mtp_tokens", 0)
            quant_kwargs = {"model_type": model_type}
            if isinstance(num_mtp_tokens, int) and num_mtp_tokens > 0:
                quant_kwargs["num_mtp_layers"] = _resolve_effective_mtp_layers(
                    self.hf_config, model_type, num_mtp_tokens
                )
            quant_config = user_input.get_quant_config(**quant_kwargs)
            parallel_config = user_input.get_parallel_config()
        else:
            if parallel_config is None or quant_config is None:
                raise ValueError("When the user input is None,quant_config and parallel_config can not be None")
        quant_config = _resolve_model_quant_config(
            getattr(self.hf_config, "model_type", None), quant_config, self.hf_config
        )

        self.model_config = ModelConfig(
            parallel_config,
            quant_config,
            dtype=_resolve_model_dtype(self.hf_config),
            attention_cls=AttentionTensorCast,
            quant_linear_cls=TensorCastQuantLinear,
            profile_provider=get_model_profile,
            device_name=user_input.device if user_input is not None else None,
        )
        self.model_config.hf_config = self.hf_config
        self.model_config.trust_remote_code = not auto_loader.is_transformers_natively_supported
        self.model_config.is_compile_enabled = bool(user_input and user_input.do_compile)

    def resolve(self) -> ModelConfig:
        """
        Resolve and apply all configuration updates.

        Updates the model configuration with user-specified settings for
        repetition, hidden layers, MoE, MLA, and MTP features.

        Returns:
            ModelConfig: The fully resolved model configuration.
        """
        # Modeling aux is synthesized from last_hidden (see DflashWrapper), so
        # representative layer reuse stays enabled under Dflash/DSpark + --compile.
        enable_repetition = not self.user_input.disable_repetition
        self.update_hf_config(
            enable_repetition=enable_repetition,
            num_hidden_layers_override=self.user_input.num_hidden_layers_override,
        )
        self.update_moe_config(
            enable_redundant_experts=self.user_input.enable_redundant_experts,
            enable_external_shared_experts=self.user_input.enable_external_shared_experts,
            host_external_shared_experts=self.user_input.host_external_shared_experts,
        )
        self.update_mla_config(
            enable_dsa_cp=self.user_input.enable_sequence_parallel and self._has_dsa_structure(),
        )
        model_type = str(getattr(self.hf_config, "model_type", ""))
        if model_type == "mimo_v2":
            self.hf_config.validate_pro(self.user_input)
        if model_type == "mimo_v2_flash" and self.user_input.quantize_attention_action == QuantizeAttentionAction.HIF8:
            raise ValueError("HIF8 KV is not supported for MiMo V2 Flash")
        if self.user_input.quantize_attention_action == QuantizeAttentionAction.HIF8 and model_type in {
            "minimax_m3",
            "minimax_m3_vl",
        }:
            raise ValueError(f"HIF8 KV cache is not supported for the specialized {model_type} cache layout")
        speculative_method = self.user_input.speculative_method
        if (
            model_type == "deepseek_v41"
            and self.user_input.quantize_attention_action != QuantizeAttentionAction.DISABLED
        ):
            raise ValueError(
                "DeepSeek V4.1-Flash does not support --quantize-attention-action. "
                "Its CSA2 sparse attention keeps BF16 compute/output semantics while "
                "using fixed FP8 window KV and FP4 compressed/index KV storage."
            )
        if int(self.user_input.num_mtp_tokens or 0) > 0 and self.model_config.support(SPECULATIVE_MTP) is False:
            raise ValueError(self.model_config.unsupported_message("generic MTP path"))
        if speculative_method == "dflash" and self.model_config.support(SPECULATIVE_DFLASH) is False:
            raise ValueError(self.model_config.unsupported_message("generic DFlash draft model"))
        self.update_mtp_config(num_mtp_tokens=self.user_input.num_mtp_tokens)
        if (
            model_type == "deepseek_v41"
            and speculative_method == "dspark"
            and not self.user_input.num_speculative_tokens_explicit
        ):
            text_config = _resolve_text_config(self.hf_config)
            native_n = int(getattr(text_config, "dspark_block_size", 0) or 0)
            if native_n > 0:
                self.user_input.num_speculative_tokens = native_n
                if self.user_input.decode:
                    self.user_input.query_len = native_n + 1
        draft_block = self.user_input.draft_block_size()
        if speculative_method == "dspark" and draft_block >= 2:
            self.update_dspark_config(
                dspark=True,
                dspark_block_size=draft_block,
                num_draft_layers=self.user_input.num_draft_layers,
                dspark_acceptance_length=self.user_input.acceptance_length,
                draft_model_config_path=self.user_input.draft_model_config_path,
                context_length=self.user_input.context_length,
                markov_rank=self.user_input.dspark_markov_rank,
                markov_head_type=self.user_input.dspark_markov_head,
                adaptive_verification=self.user_input.dspark_adaptive_verification,
            )
        elif speculative_method == "dflash" and draft_block >= 2:
            self.update_dflash_config(
                dflash=True,
                dflash_block_size=draft_block,
                num_draft_layers=self.user_input.num_draft_layers,
                dflash_acceptance_length=self.user_input.acceptance_length,
                draft_model_config_path=self.user_input.draft_model_config_path,
                context_length=self.user_input.context_length,
            )
        self.update_parallel_config()
        self.validate_shared_expert_parallel_config()
        self.validate_projection_parallel_config()
        self.validate_moe_parallel_config()
        self.validate_glm5_next_kda_config()
        # Apply remote source configuration
        self.model_config.remote_source = self.user_input.remote_source
        return self.model_config

    def update_moe_config(
        self,
        model_type: str = "",
        enable_redundant_experts: bool = False,
        enable_external_shared_experts: bool = False,
        host_external_shared_experts: bool = False,
    ):
        """Update the Mixture of Experts (MoE) configuration.

        Args:
            model_type: The type of the model. If empty, uses the loaded model's type.
            enable_redundant_experts: Pad routing-expert count to a multiple of EP
                size so that every rank hosts the same number of experts.
            enable_external_shared_experts: Allocate dedicated EP ranks for shared experts.
            host_external_shared_experts: Place external shared experts on the host.
        """
        if not model_type:
            model_type = self.hf_config.model_type
        moe_config = get_moe_config(model_type)
        if moe_config is not None:
            moe_config.enable_redundant_experts = enable_redundant_experts
            moe_config.enable_external_shared_experts = enable_external_shared_experts
            moe_config.host_external_shared_experts = host_external_shared_experts
            moe_config.dispatch_with_quant = (
                model_type == "deepseek_v4" and self._v4_paged_runtime and not self.user_input.decode
            )
            if moe_config.dispatch_with_quant:
                # Expert tensor -> ModuleList conversion does not retain the
                # checkpoint activation scalar. Carry it with the MoE recipe.
                moe_config.swiglu_limit = float(getattr(self.hf_config, "swiglu_limit", 0.0) or 0.0)
        self.model_config.moe_config = moe_config

    def update_mla_config(self, model_type: str = "", enable_dsa_cp: bool = False):
        """
        Update the Multihead Latent Attention (MLA) configuration.

        Args:
            model_type: The type of the model. If empty, uses the loaded model's type.
            enable_dsa_cp: Whether to use the DSA-CP MLA projection layout.
        """
        if not model_type:
            model_type = self.hf_config.model_type
        mla_module_name = get_mla_module_name(model_type)
        if mla_module_name is not None:
            # Get field_names (including mla_field_names_override) from ModelProfile first
            # Otherwise, use the default MlaFieldNames
            profile = get_model_profile(model_type)
            if profile is not None:
                mla_config = profile.build_mla_config()
                if mla_config is not None:
                    mla_config.mla_cls = get_mla_module(model_type)
                    if profile.mla_class_resolver is not None:
                        mla_config.mla_cls = profile.mla_class_resolver(self.hf_config)
                    mla_config.enable_dsa_cp = enable_dsa_cp
                    self.model_config.mla_config = mla_config
            else:
                mla_config = MlaConfig(
                    module_name=mla_module_name,
                    mla_cls=get_mla_module(model_type),
                    enable_dsa_cp=enable_dsa_cp,
                )
                self.model_config.mla_config = mla_config
            if self.model_config.mla_config is not None:
                self.model_config.mla_config.use_paged_kv_cache = model_type == "deepseek_v4" and self._v4_paged_runtime
                if self.model_config.mla_config.use_paged_kv_cache:
                    from ..layers.deepseek_v4 import DeepseekV4AscendSparseAttention

                    self.model_config.mla_config.mla_cls = DeepseekV4AscendSparseAttention

    @cached_property
    def _v4_paged_runtime(self) -> bool:
        """Select the paged W8A8 graph from operator mappings and request semantics."""
        user = self.user_input
        if (
            self.hf_config.model_type != "deepseek_v4"
            or user.quantization_overrides
            or "profiling" not in user.performance_model
            or not user.profiling_database
            or self.model_config.dtype != torch.bfloat16
            or user.quantize_linear_action != QuantizeLinearAction.W8A8_DYNAMIC
            or user.quantize_attention_action != QuantizeAttentionAction.DISABLED
            or user.enable_sequence_parallel
            or user.num_mtp_tokens
            or user.speculative_method
            or user.block_size != 128
            or user.num_queries != 1
            or user.prefix_cache_hit_rate != 0
            or (user.decode and user.query_len != 1)
            or (not user.decode and (user.query_len < 4 or user.context_length != 0))
        ):
            return False
        path = Path(user.profiling_database) / "op_mapping.yaml"
        if not path.is_file():
            return False
        with path.open(encoding="utf-8") as stream:
            mappings = (yaml.safe_load(stream) or {}).get("operator_mappings", {})
        required = {
            "compressor.default": ("Compressor", "v4_physical", "v4_requests_v2"),
            "sparse_attn_sharedkv.default": (
                "SparseAttnSharedkv",
                "v4_physical",
                "v4_requests_v2",
            ),
            "scatter_nd_update_mla.default": (
                "ScatterNdUpdateV2",
                "scatter_nd_update_mla",
                None,
            ),
            "quant_lightning_indexer.default": (
                "VllmQuantLightningIndexer",
                "attention_lightning_indexer",
                None,
            ),
            "grouped_matmul_quant.packed": (
                "GroupedMatmul",
                "v4_grouped_moe",
                "ascend_v4_grouped_v1",
            ),
            "grouped_matmul_quant_swiglu.quantized": (
                "GroupedMatmulSwigluQuant",
                "v4_grouped_moe",
                "ascend_v4_grouped_v1",
            ),
        }
        for op, (kernel, mode, contract) in required.items():
            mapping = mappings.get(f"tensor_cast.{op}", {})
            if mapping.get("kernel_type") != kernel or mapping.get("query_mode") != mode:
                return False
            if contract is not None and mapping.get("physical_projection", {}).get("contract") != contract:
                return False
        return True

    def update_mtp_config(self, model_type: str = "", num_mtp_tokens: int = 0):
        """
        Update the Multi-Token Prediction (MTP) configuration.

        Args:
            model_type: The type of the model. If empty, uses the loaded model's type.
            num_mtp_tokens: Number of MTP tokens to enable.
        """
        if not model_type:
            model_type = self.hf_config.model_type
        if num_mtp_tokens > 0:
            profile = get_model_profile(model_type)
            mtp_config = profile.build_mtp_config(num_mtp_tokens) if profile is not None else None
            if mtp_config is None:
                mtp_config = MtpConfig(
                    num_mtp_layers=num_mtp_tokens,
                    num_speculative_tokens=num_mtp_tokens,
                    mtp_block_module_name=get_mtp_block_module_name(model_type),
                )
            else:
                mtp_config.num_speculative_tokens = num_mtp_tokens

            # MTP rollout length is a runtime choice; distinct draft block
            # count is part of the checkpoint architecture. Only profiles that
            # opt into native block resolution (GLM5Next) use
            # num_nextn_predict_layers; other models keep rollout == blocks.
            native_mtp_layers = (
                _resolve_native_mtp_layers(self.hf_config) if _uses_native_mtp_block_count(model_type) else None
            )
            if native_mtp_layers is not None:
                mtp_config.num_mtp_layers = native_mtp_layers
            self.model_config.mtp_config = mtp_config

    def _has_dsa_structure(self) -> bool:
        """Return whether the model text config describes a DSA indexer.

        ``index_topk`` is the checkpoint-facing field used by DSA's lightning
        indexer.  Model adapters may normalize it to ``topk_limit``; in that
        form ``index_n_heads`` is also required so an unrelated top-k setting
        is not mistaken for DSA.

        Composite Hugging Face configs keep language-model fields under
        ``text_config``.  Compatibility loaders may expose the same object as
        ``hf_text_config``, while text-only configs keep the fields at the
        root.  Prefer those locations in that order.  This structural check is
        intentional: a model-type allowlist would miss compatible derivatives.
        If upstream renames the indexer fields or changes config nesting, keep
        this predicate aligned with the corresponding model adapter.
        """
        text_config = getattr(self.hf_config, "text_config", None) or getattr(self.hf_config, "hf_text_config", None)
        config = text_config or self.hf_config
        return hasattr(config, "index_topk") or (hasattr(config, "topk_limit") and hasattr(config, "index_n_heads"))

    def update_dflash_config(
        self,
        dflash: bool = False,
        dflash_block_size: int = 0,
        num_draft_layers: int = 0,
        dflash_acceptance_length: float = 5.0,
        draft_model_config_path=None,
        context_length: int = 0,
    ):
        """Enable unified Dflash only when ``dflash`` is True; block/layers are overrides."""
        if not dflash:
            return
        cli_block_size = int(dflash_block_size) if int(dflash_block_size or 0) >= 2 else None
        if self.model_config.mtp_config is not None:
            raise ValueError("Dflash and MTP are mutually exclusive")

        from tensor_cast.layers.dflash import apply_cli_overrides_to_source_and_dcfg

        # Placeholder >=2 for DflashConfig validation; builtin/path wins when CLI omits block size.
        initial_block = cli_block_size if cli_block_size is not None else 8
        dcfg = DflashConfig(
            dflash_block_size=initial_block,
            num_draft_layers=int(num_draft_layers) if int(num_draft_layers or 0) > 0 else 6,
            dflash_acceptance_length=float(dflash_acceptance_length),
            draft_model_config_path=draft_model_config_path,
            context_length=int(context_length or 0),
        )
        apply_cli_overrides_to_source_and_dcfg(
            dcfg,
            cli_block_size=cli_block_size,
            cli_num_draft_layers=int(num_draft_layers) if int(num_draft_layers or 0) > 0 else None,
        )
        self.model_config.dflash_config = dcfg

    def update_dspark_config(
        self,
        dspark: bool = False,
        dspark_block_size: int = 0,
        num_draft_layers: int = 0,
        dspark_acceptance_length: float = 5.0,
        draft_model_config_path=None,
        context_length: int = 0,
        markov_rank: int | None = None,
        markov_head_type: str | None = None,
        enable_confidence_head: bool = True,
        confidence_head_with_markov: bool = True,
        adaptive_verification: bool = False,
    ):
        """Enable DSpark only when ``dspark`` is True (mutually exclusive with Dflash/MTP)."""
        if not dspark:
            return
        if self.model_config.mtp_config is not None:
            raise ValueError("DSpark and MTP are mutually exclusive")
        if self.model_config.dflash_config is not None:
            raise ValueError("DSpark and Dflash are mutually exclusive")
        head_type = str(markov_head_type or "vanilla")
        if head_type not in ("vanilla", "gated", "rnn"):
            raise ValueError(f"markov_head_type must be one of vanilla/gated/rnn, got {head_type!r}")

        from tensor_cast.layers.dspark import apply_cli_overrides_to_dspark_config

        text_config = _resolve_text_config(self.hf_config)
        if (
            draft_model_config_path is None
            and getattr(text_config, "model_type", None) in ("minimax_m3_vl", "minimax_m3_vl_text")
            and all(kind == "minimax_m3_sparse" for kind in (getattr(text_config, "layer_types", None) or [None]))
        ):
            from tensor_cast.layers.minimax_m31_dspark import MINIMAX_M31_DRAFT_CONFIG

            draft_model_config_path = str(MINIMAX_M31_DRAFT_CONFIG)
        # Only supported native DSpark adapters own these defaults. A positive
        # num_nextn_predict_layers on another model may describe generic MTP.
        native_dspark = getattr(text_config, "model_type", None) in (
            "deepseek_v41",
            "deepseek_v41_text",
        )
        native_layers = int(getattr(text_config, "num_nextn_predict_layers", 0) or 0) if native_dspark else 0
        native_target_ids = ()
        if native_dspark:
            native_target_ids = getattr(text_config, "dspark_target_layer_ids", None) or getattr(
                text_config, "excluded_dspark_layer_ids", ()
            )
        has_native_draft = native_layers > 0 and bool(native_target_ids)
        cli_block_size = int(dspark_block_size) if int(dspark_block_size or 0) >= 2 else None
        # Native dspark_block_size counts proposals, while DsparkConfig includes
        # the anchor. resolve() already passes an explicitly resolved block.
        native_tokens = int(getattr(text_config, "dspark_block_size", 0) or 0) if has_native_draft else 0
        initial_block = (
            cli_block_size if cli_block_size is not None else (native_tokens + 1 if native_tokens > 0 else 8)
        )
        scfg = DsparkConfig(
            dspark_block_size=initial_block,
            num_draft_layers=(
                int(num_draft_layers) if int(num_draft_layers or 0) > 0 else (native_layers if has_native_draft else 6)
            ),
            dspark_acceptance_length=float(dspark_acceptance_length),
            draft_model_config_path=draft_model_config_path,
            context_length=int(context_length or 0),
            markov_rank=int(markov_rank) if markov_rank is not None else 256,
            markov_rank_override=markov_rank,
            markov_head_override=markov_head_type,
            markov_head_type=head_type,
            enable_confidence_head=bool(enable_confidence_head),
            confidence_head_with_markov=bool(confidence_head_with_markov),
            adaptive_verification=adaptive_verification,
        )
        if has_native_draft:
            scfg.aux_hidden_state_layer_ids = list(native_target_ids)
            scfg.sliding_window = int(getattr(text_config, "sliding_window", 128) or 128)
        # The generic builtin file must not overwrite the native architecture.
        # Explicit config files and CLI overrides retain their existing path.
        if not has_native_draft or draft_model_config_path is not None:
            apply_cli_overrides_to_dspark_config(
                scfg,
                cli_block_size=cli_block_size,
                cli_num_draft_layers=int(num_draft_layers) if int(num_draft_layers or 0) > 0 else None,
            )
        self.model_config.dspark_config = scfg

    def update_hf_config(self, enable_repetition: bool = False, num_hidden_layers_override: int = 0):
        """
        Update the HuggingFace configuration settings.

        Args:
            enable_repetition: Whether to enable repetition in the model.
            num_hidden_layers_override: Override the number of hidden layers.
        """
        self.model_config.enable_repetition = enable_repetition
        self.model_config.num_hidden_layers_override = num_hidden_layers_override
        if hasattr(self.hf_config, "vision_config"):
            # This update of the dtype in the configuration ensures that the visual and language modules
            # use the same dtype during both initialization and execution,
            # thereby avoiding dtype mismatches in subsequent execution paths.
            dtype = self.model_config.dtype
            for sub_config_key in self.hf_config.sub_configs:
                sub_config = getattr(self.hf_config, sub_config_key)
                sub_config.dtype = dtype

    def update_parallel_config(self):
        if self.model_config.moe_config is None:
            self.model_config.parallel_config.expert_parallel_size = 1
            self.model_config.parallel_config.moe_tensor_parallel_size = 1
            self.model_config.parallel_config.moe_data_parallel_size = self.model_config.parallel_config.world_size

    def validate_shared_expert_parallel_config(self):
        """Validate shared-expert local TP against the MoE configuration."""
        moe_config = self.model_config.moe_config
        parallel = self.model_config.parallel_config
        if parallel.shared_expert_tp_size > 1:
            if moe_config is None:
                raise ValueError("shared_expert_tp_size > 1 requires a model with shared experts")
            if moe_config.enable_external_shared_experts or moe_config.host_external_shared_experts:
                raise ValueError("Shared expert local TP is incompatible with external shared experts")

    def validate_projection_parallel_config(self):
        """Validate KDA projection local TP against model type and head layout."""
        parallel = self.model_config.parallel_config
        if parallel.qkv_iproj_tp_size > 1 or parallel.gproj_tp_size > 1:
            model_type = self.hf_config.model_type
            text_config = getattr(self.hf_config, "text_config", self.hf_config)
            linear_attn = getattr(text_config, "linear_attn_config", None)
            is_kimi_kda = bool(
                linear_attn
                and (model_type == "kimi_k31" or (model_type == "kimi_k3" and getattr(text_config, "dsa_config", None)))
            )
            is_glm_kda = model_type == "glm5_next"
            if parallel.qkv_iproj_tp_size > 1 and not (is_kimi_kda or is_glm_kda):
                raise ValueError("QKV input projection local TP requires Kimi K3.1 or GLM-5.3-Flash")
            if parallel.gproj_tp_size > 1 and not is_kimi_kda:
                raise ValueError("G projection local TP requires Kimi K3.1")
            if is_kimi_kda:
                layout = linear_attn or {}
                if parallel.gproj_tp_size > 1 and not layout.get("use_full_rank_gate", False):
                    raise ValueError("Kimi projection local TP requires full-rank KDA output gates")
                qkv_heads = layout["num_heads"]
                g_heads = text_config.num_attention_heads
                if parallel.gproj_tp_size > 1 and g_heads % parallel.gproj_tp_size:
                    raise ValueError("gproj_tp_size must divide the DSA head count")
            else:
                qkv_heads = g_heads = text_config.linear_num_heads
            if qkv_heads % parallel.qkv_iproj_tp_size:
                raise ValueError("qkv_iproj_tp_size must divide the KDA head count")
            if parallel.gproj_tp_size > 1 and g_heads % parallel.gproj_tp_size:
                raise ValueError("gproj_tp_size must divide the KDA head count")

    def validate_moe_parallel_config(self):
        """Validate MoE token-domain constraints.

        Raises:
            ValueError: If enable_redundant_experts or
                enable_external_shared_experts is True but EP size <= 1.
            ValueError: If EP > 1 and EP * MOE-DP != TP * DP * PCP while sequence
                parallel or dispatch_ffn_combine is enabled (EP token-domain
                conservation, issue #456; moe_tp > 1 with EP stays legal on
                other model paths). PCP adds its own token slice to the stage
                domain, matching ``serving_cast``'s candidate search.
        """
        moe_config = self.model_config.moe_config
        if moe_config is None:
            return

        parallel = self.model_config.parallel_config

        expert_parallel_size = parallel.expert_parallel_size

        # Redundant / external shared experts are allocated by EP rank
        # (transformations.shard_model_by_ep), so an EP=1 deployment has no
        # layout for them. Reject with an actionable message instead of the
        # bare AssertionError the sharding layer used to raise.
        if getattr(moe_config, "enable_redundant_experts", False) is True and expert_parallel_size <= 1:
            raise ValueError(
                "When enable_redundant_experts=True, expert_parallel_size must be "
                "greater than 1. Either set enable_redundant_experts=False or "
                "set expert_parallel_size > 1."
            )

        if getattr(moe_config, "enable_external_shared_experts", False) is True and expert_parallel_size <= 1:
            raise ValueError(
                "When enable_external_shared_experts=True, expert_parallel_size must be "
                "greater than 1. Either set enable_external_shared_experts=False or "
                "set expert_parallel_size > 1."
            )

        # EP token-domain conservation (issue #456): with expert parallelism
        # enabled, the EP group must span the whole attention token world
        # (vLLM derives EP = TP x DP, i.e. moe_tp == 1), otherwise the MoE
        # DP-domain transform in tensor_cast/layers/moe_layer.py is
        # inconsistent and SP prefill fails with a residual broadcast error in
        # torch.compile. Enforce it ONLY for the model path that actually
        # fails on domain-broken EP shapes (sequence parallel /
        # dispatch_ffn_combine): moe_tp > 1 with EP remains a formal contract
        # elsewhere (cli/registry/validators.py moe_product_eq_num_devices).
        user_input = getattr(self, "user_input", None)
        ep_domain_enforced = bool(user_input) and bool(
            getattr(user_input, "enable_sequence_parallel", False)
            or getattr(user_input, "enable_dispatch_ffn_combine", False)
        )
        if expert_parallel_size > 1 and ep_domain_enforced:
            parallel_config = self.model_config.parallel_config
            pcp_size = getattr(parallel_config, "prefill_context_parallel_size", 1)
            # PCP ranks produce distinct prefill tokens, so the stage token
            # domain is TP x DP x PCP (same invariant as serving_cast's
            # is_valid_ep_domain call).
            token_world = parallel_config.tensor_parallel_size * parallel_config.data_parallel_size * pcp_size
            ep_token_world = expert_parallel_size * parallel_config.moe_data_parallel_size
            if ep_token_world != token_world:
                raise ValueError(
                    "Invalid expert-parallel domain for sequence parallel / dispatch_ffn_combine: "
                    "EP "
                    f"({expert_parallel_size}) x MOE-DP ({parallel_config.moe_data_parallel_size}) "
                    "must equal TP "
                    f"({parallel_config.tensor_parallel_size}) x DP ({parallel_config.data_parallel_size}) "
                    f"x PCP ({pcp_size}) when EP > 1 (vLLM semantics: EP = TP x DP x PCP). "
                    f"Got EP x MOE-DP = {ep_token_world} "
                    f"vs TP x DP x PCP = {token_world}. Set --moe-tp-size 1 (the default when --moe-tp-size is "
                    "omitted) or scale --ep-sizes/--moe-dp-sizes together so that EP x MOE-DP = TP x DP x PCP; "
                    "e.g. with TP=2 and DP=4, use EP=8 with MOE-DP=1, or EP=4 with MOE-DP=2."
                )

    def validate_glm5_next_kda_config(self):
        """Reject speculative windows the AscendC recurrent KDA kernel cannot hold.

        vLLM-Ascend's GLM5Next initializer requires ``num_spec + 1`` to fit
        ``KDA_MAX_RECURRENT_TOKENS`` (8): the recurrent state keeps one matrix
        slot per verify token plus the anchor. MTP rollout depth and the
        DFlash/DSpark draft block both feed this window.
        """
        model_types = {str(getattr(self.hf_config, "model_type", ""))}
        text_config = getattr(self.hf_config, "text_config", None)
        if text_config is not None:
            model_types.add(str(getattr(text_config, "model_type", "")))
        if not model_types & {"glm5_next", "glm5_next_text"}:
            return
        user = getattr(self, "user_input", None)
        if user is None:
            return
        num_mtp = int(getattr(user, "num_mtp_tokens", 0) or 0)
        draft_block = 0
        draft_block_size = getattr(user, "draft_block_size", None)
        if callable(draft_block_size):
            draft_block = int(draft_block_size())
        num_spec = max(num_mtp, max(draft_block - 1, 0))
        if num_spec + 1 > _GLM5_NEXT_KDA_MAX_RECURRENT_TOKENS:
            raise ValueError(
                f"GLM5Next AscendC KDA supports at most {_GLM5_NEXT_KDA_MAX_RECURRENT_TOKENS} "
                f"recurrent tokens (num_spec + 1), got num_spec={num_spec}"
            )
