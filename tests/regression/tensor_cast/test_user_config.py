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

"""Unit tests for tensor_cast.core.user_config."""

from dataclasses import fields

import pytest

from tensor_cast.core.quantization.datatypes import QuantizeAttentionAction, QuantizeLinearAction
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.model_config import WordEmbeddingTPMode


class TestUserInputConfigPrintInfo:
    def test_print_info_reports_mxfp4_and_non_expert_override(self, capsys):
        user_config = UserInputConfig(
            model_id="deepseek-ai/DeepSeek-V4",
            quantize_linear_action=QuantizeLinearAction.W4A4_MXFP,
            quantize_non_expert_linear_action=QuantizeLinearAction.FP8,
            mxfp4_group_size=32,
            quantize_attention_action=QuantizeAttentionAction.FP8,
        )

        user_config._print_info()
        output = capsys.readouterr().out

        assert "Quantization Linear: W4A4_MXFP" in output
        assert "MXFP4 group size: 32" in output
        assert "Quantization Non-Expert Linear (override): FP8" in output
        assert "Quantization Attention: FP8" in output

    def test_print_info_reports_disabled_quantization(self, capsys):
        user_config = UserInputConfig(
            model_id="test/model",
            quantize_linear_action=QuantizeLinearAction.DISABLED,
            quantize_non_expert_linear_action=QuantizeLinearAction.DISABLED,
            quantize_attention_action=QuantizeAttentionAction.DISABLED,
        )

        user_config._print_info()
        output = capsys.readouterr().out

        assert "Quantization Linear: Disabled" in output
        assert "Quantization Attention: Disabled" in output
        assert "Quantization Non-Expert Linear" not in output

    def test_get_quant_config_mxfp4_experts_fp8_non_expert(self):
        user_config = UserInputConfig(
            quantize_linear_action=QuantizeLinearAction.W4A4_MXFP,
            quantize_non_expert_linear_action=QuantizeLinearAction.FP8,
            mxfp4_group_size=32,
        )

        quant_config = user_config.get_quant_config()

        from tensor_cast.quantize_utils import LinearQuantType, QuantGranularity, get_quant_config

        non_expert_cfg = get_quant_config("model.layers.0.self_attn.q_proj", quant_config, "default_dit")
        expert_cfg = get_quant_config("model.layers.0.mlp.experts.1.up_proj", quant_config, "default_dit")

        assert non_expert_cfg.quant_type == LinearQuantType.FP8
        assert expert_cfg.quant_type == LinearQuantType.MXFP4
        assert expert_cfg.weight_group_size == 32
        assert expert_cfg.weight_quant_granularity == QuantGranularity.PER_GROUP

    def test_get_quant_config_w4a8_mxfp_experts_fp8_non_expert_keeps_group_kwarg_isolated(self):
        user_config = UserInputConfig(
            quantize_linear_action=QuantizeLinearAction.W4A8_MXFP,
            quantize_non_expert_linear_action=QuantizeLinearAction.FP8,
            mxfp4_group_size=32,
        )

        quant_config = user_config.get_quant_config()

        from tensor_cast.quantize_utils import LinearQuantType, QuantGranularity, get_quant_config

        non_expert_cfg = get_quant_config("model.layers.0.self_attn.q_proj", quant_config, "default_dit")
        expert_cfg = get_quant_config("model.layers.0.mlp.experts.1.up_proj", quant_config, "default_dit")

        assert non_expert_cfg.quant_type == LinearQuantType.FP8
        assert expert_cfg.quant_type == LinearQuantType.W4A8_MXFP
        assert expert_cfg.weight_group_size == 32
        # FP8 non-expert layers must not inherit the PER_GROUP weight kwargs.
        assert expert_cfg.weight_quant_granularity == QuantGranularity.PER_GROUP
        assert non_expert_cfg.dynamic_quant_granularity == QuantGranularity.PER_TENSOR

    @pytest.mark.parametrize(
        "action",
        [QuantizeLinearAction.W4A8_MXFP, QuantizeLinearAction.W8A8_MXFP],
    )
    def test_get_quant_config_rejects_non_32_group_for_mx_actions(self, action):
        """A user-supplied group size must fail validation, not be silently defaulted."""
        user_config = UserInputConfig(
            quantize_linear_action=action,
            mxfp4_group_size=64,
        )

        with pytest.raises(ValueError, match="requires weight_group_size=32"):
            user_config.get_quant_config()


class TestUserInputConfigWordEmbeddingTp:
    def test_word_embedding_tp_is_single_nullable_mode(self):
        user_config = UserInputConfig(word_embedding_tp="row")

        assert user_config.word_embedding_tp == WordEmbeddingTPMode.row
        removed_user_field = "word_embedding_tp" + "_mode"
        removed_parallel_field = "embedding_parallel" + "_mode"
        assert removed_user_field not in {field.name for field in fields(UserInputConfig)}

        parallel_config = user_config.get_parallel_config()
        assert parallel_config.embedding_parallel == WordEmbeddingTPMode.row
        assert removed_parallel_field not in {field.name for field in fields(type(parallel_config))}

    def test_legacy_bool_word_embedding_tp_is_still_normalized(self):
        enabled_config = UserInputConfig(word_embedding_tp=True)
        disabled_config = UserInputConfig(word_embedding_tp=False)

        assert enabled_config.word_embedding_tp == WordEmbeddingTPMode.col
        assert enabled_config.get_parallel_config().embedding_parallel == WordEmbeddingTPMode.col
        assert disabled_config.word_embedding_tp is None
        assert disabled_config.get_parallel_config().embedding_parallel is None

    def test_word_embedding_tp_invalid_value_raises(self):
        with pytest.raises(ValueError, match="word_embedding_tp must be one of"):
            UserInputConfig(word_embedding_tp="invalid")

        with pytest.raises(ValueError, match="word_embedding_tp must be one of"):
            UserInputConfig(word_embedding_tp=123)


class TestUserInputConfigLanguageModelOnly:
    def test_language_model_only_defaults_to_disabled(self):
        assert UserInputConfig().language_model_only is False

    @pytest.mark.parametrize("field_name", ["image_batch_size", "image_height", "image_width"])
    def test_language_model_only_rejects_image_options(self, field_name):
        with pytest.raises(ValueError, match="language_model_only cannot be combined"):
            UserInputConfig(language_model_only=True, **{field_name: 1})

    def test_language_model_only_rejects_non_default_vision_tp_size(self):
        with pytest.raises(ValueError, match="vision_tp_size"):
            UserInputConfig(language_model_only=True, vision_tp_size=4, world_size=4)

    def test_language_model_only_supports_pipeline_parallelism(self):
        config = UserInputConfig(language_model_only=True, pp_size=2, world_size=2)

        assert config.language_model_only is True
        assert config.pp_size == 2


class TestUserInputConfigSpeculativeExtras:
    def test_explicit_zero_markov_rank_is_preserved(self):
        user_config = UserInputConfig(speculative_method="dspark", dspark_markov_rank=0)

        assert user_config.speculative.extras["markov_rank"] == 0

    def test_missing_markov_rank_falls_back_to_256(self):
        user_config = UserInputConfig(speculative_method="dspark")
        user_config.dspark_markov_rank = None

        assert user_config.speculative.extras["markov_rank"] == 256

    def test_explicit_zero_acceptance_length_is_preserved(self):
        user_config = UserInputConfig(
            speculative_method="dflash",
            num_speculative_tokens=7,
            acceptance_length=0.0,
        )

        spec = user_config.speculative
        assert spec.acceptance_length == 0.0
        assert spec.fold_divisor() == 1.0

    def test_missing_acceptance_length_falls_back_to_5(self):
        user_config = UserInputConfig(speculative_method="dflash", num_speculative_tokens=7)
        user_config.acceptance_length = None

        assert user_config.speculative.acceptance_length == 5.0


class TestUserInputConfigApplyMoeComm:
    def test_apply_moe_comm_config_mirrors_threshold(self):
        from tensor_cast import config

        user_input = UserInputConfig(moe_allgather_token_threshold=7, ep_size=2)
        old = config.moe_comm.allgather_token_threshold
        try:
            user_input.apply_moe_comm_config()
            assert config.moe_comm.allgather_token_threshold == 7
        finally:
            config.moe_comm.allgather_token_threshold = old

    def test_apply_moe_comm_config_warns_and_survives_ep1(self, caplog):
        import logging

        from tensor_cast import config

        user_input = UserInputConfig(moe_allgather_token_threshold=4, ep_size=1)
        old = config.moe_comm.allgather_token_threshold
        try:
            with caplog.at_level(logging.WARNING, logger="tensor_cast.core.user_config"):
                user_input.apply_moe_comm_config()
            assert "requires EP > 1" in caplog.text
            # The knob is still mirrored; the fast path simply never engages.
            assert config.moe_comm.allgather_token_threshold == 4
        finally:
            config.moe_comm.allgather_token_threshold = old
