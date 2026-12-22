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

import unittest
from dataclasses import asdict
from typing import Union

import pytest
import torch
from tensor_cast.core.input_generator import generate_inputs
from tensor_cast.core.model_runner import ModelRunner, ModelRunnerMetrics
from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
from tensor_cast.core.user_config import UserInputConfig


@pytest.mark.nightly
class TestKimiK25(unittest.TestCase):
    """Unit tests for Kimi K2.5 model simulation."""

    def setUp(self):
        """Set up test fixtures."""
        self.device = "ATLAS_800_A3_560T_128G_DIE"
        self.model_id = "moonshotai/Kimi-K2.5"
        torch.compiler.reset()

    def _validate_inference_result(self, result: Union[dict, ModelRunnerMetrics], test_name: str = ""):
        """
        Validate the result from run_inference.

        Args:
            result: Dictionary containing inference metrics
            test_name: Name of the test for better error messages
        """
        if isinstance(result, ModelRunnerMetrics):
            result = asdict(result)

        # Check that result is a dictionary
        self.assertIsInstance(result, dict, f"{test_name}: Result should be a dict")

        # Check required keys exist
        required_keys = [
            "total_device_memory_gb",
            "model_weight_size_gb",
            "peak_memory_usage_gb",
            "kv_cache_size_gb",
            "model_activation_size_gb",
            "device_memory_available_gb",
            "execution_time_s",
            "table_result",
            "breakdowns",
        ]
        for key in required_keys:
            self.assertIn(key, result, f"{test_name}: Missing key '{key}' in result")

        # Validate memory metrics are non-negative
        self.assertGreaterEqual(
            result["total_device_memory_gb"],
            0,
            f"{test_name}: Total device memory should be non-negative",
        )
        self.assertGreaterEqual(
            result["model_weight_size_gb"],
            0,
            f"{test_name}: Model weight size should be non-negative",
        )
        self.assertGreaterEqual(
            result["peak_memory_usage_gb"],
            0,
            f"{test_name}: Peak memory usage should be non-negative",
        )
        self.assertGreaterEqual(
            result["kv_cache_size_gb"],
            0,
            f"{test_name}: KV cache size should be non-negative",
        )
        self.assertGreater(
            result["model_activation_size_gb"],
            0,
            f"{test_name}: Model activation size should be positive (Issue #463)",
        )

        # Validate execution time is positive
        exec_time = result["execution_time_s"]
        if isinstance(exec_time, dict):
            exec_time = next(iter(exec_time.values()))
        self.assertGreater(
            exec_time,
            0,
            f"{test_name}: Execution time should be positive",
        )

        # Validate table result is a string
        self.assertIsInstance(result["table_result"], str, f"{test_name}: Table result should be a string")
        self.assertGreater(
            len(result["table_result"]),
            0,
            f"{test_name}: Table result should not be empty",
        )

    def test_kimi_k25_text_only_generation(self):
        """
        Test Case 1: Text-only Generation Simulation

        Validates Kimi K2.5 text inference performance under complex parallel
        strategies (TP/EP/DP) and W4A8 dynamic quantization.
        """
        user_input = UserInputConfig(
            device=self.device,
            model_id=self.model_id,
            num_queries=24,
            query_len=1,
            context_length=4250,
            do_compile=True,
            allow_graph_break=False,
            quantize_linear_action=QuantizeLinearAction.W4A8_DYNAMIC,
            world_size=16,
            dp_size=2,
            tp_size=8,
            ep_size=16,
            moe_tp_size=1,
            moe_dp_size=1,
            enable_dispatch_ffn_combine=False,
        )

        model_runner = ModelRunner(user_input)
        result = model_runner.run_inference(generate_inputs_func=generate_inputs)

        # Validate the inference result
        self._validate_inference_result(result, "test_kimi_k25_text_only_generation")

        # Additional checks specific to Kimi K2.5 with MoE and MLA
        if isinstance(result, ModelRunnerMetrics):
            result_dict = asdict(result)

        # Verify the default unfused MLA path is present in the trace
        self.assertIn(
            "tensor_cast.multihead_latent_attention",
            result_dict["table_result"],
            "MLA attention should remain explicit when MLAPO is disabled by default",
        )
        self.assertNotIn("tensor_cast.mlapo", result_dict["table_result"])

        # Verify EP communication ops are present due to ep_size=16
        self.assertIn(
            "tensor_cast.all_to_all", result_dict["table_result"], "EP communication (all_to_all) should be present"
        )

    def test_kimi_k25_vision_language_generation(self):
        """
        Test Case 2: Vision-Language Generation Simulation

        Validates Kimi K2.5 multi-modal pipeline simulation with image input,
        ensuring proper coordination between vision encoder and language model.
        """
        user_input = UserInputConfig(
            device=self.device,
            model_id=self.model_id,
            num_queries=24,
            query_len=1,
            context_length=4250,
            do_compile=True,
            allow_graph_break=False,
            quantize_linear_action=QuantizeLinearAction.W4A8_DYNAMIC,
            world_size=16,
            dp_size=2,
            tp_size=8,
            ep_size=16,
            moe_tp_size=1,
            moe_dp_size=1,
            enable_dispatch_ffn_combine=False,
            # Vision-language specific parameters
            image_batch_size=1,
            image_height=1080,
            image_width=1920,
            decode=True,
        )

        model_runner = ModelRunner(user_input)

        # Verify the model is correctly identified as a VLM
        self.assertTrue(model_runner.model.is_vl_model, msg="Kimi K2.5 should be identified as a vision-language model")

        # Generate inputs to verify visual features are produced
        input_kwargs = generate_inputs(
            model_runner.model,
            model_runner.request_info_default,
            block_size=user_input.block_size,
        )

        # Verify that pixel_values behavior is correct based on mode
        # In decode mode, pixel_values are intentionally removed (see input_generator.py line 53-55)
        if user_input.decode:
            self.assertNotIn(
                "pixel_values",
                input_kwargs,
                "pixel_values should NOT be present in decode mode (image input is removed after prefill)",
            )
        else:
            self.assertIn(
                "pixel_values", input_kwargs, "pixel_values should be present for vision-language input in prefill mode"
            )

        # Run inference
        result = model_runner.run_inference(generate_inputs_func=generate_inputs)

        # Validate the inference result
        self._validate_inference_result(result, "test_kimi_k25_vision_language_generation")

        # Additional checks for VLM-specific operations
        if isinstance(result, ModelRunnerMetrics):
            result_dict = asdict(result)

        # Verify vision encoder operations are present
        # The visual tower should contribute to the computation trace
        self.assertGreater(
            result_dict["model_weight_size_gb"], 0, "Model weight size should include vision tower weights"
        )

        # Verify that the execution completed successfully with reasonable TPS
        exec_time = result_dict["execution_time_s"]
        if isinstance(exec_time, dict):
            exec_time = next(iter(exec_time.values()))

        # For a model of this size with compilation, execution should complete in reasonable time
        # (This is a sanity check, not a strict performance benchmark)
        self.assertLess(exec_time, 10.0, "Execution time should be reasonable (< 10s for meta device simulation)")

    def test_kimi_k25_long_context_text_generation(self):
        """
        Test Case 3: Long Context Text-only Generation Simulation

        Validates Kimi K2.5 inference performance under long sequence (4500 tokens)
        with complex parallel strategies and W4A8 dynamic quantization.
        """
        user_input = UserInputConfig(
            device=self.device,
            model_id=self.model_id,
            num_queries=24,
            query_len=4500,
            context_length=0,
            do_compile=True,
            allow_graph_break=False,
            quantize_linear_action=QuantizeLinearAction.W4A8_DYNAMIC,
            world_size=16,
            dp_size=2,
            tp_size=8,
            ep_size=16,
            moe_tp_size=1,
            moe_dp_size=1,
            enable_dispatch_ffn_combine=False,
        )

        model_runner = ModelRunner(user_input)
        result = model_runner.run_inference(generate_inputs_func=generate_inputs)

        # Validate the inference result
        self._validate_inference_result(result, "test_kimi_k25_long_context_text_generation")

        # Additional checks specific to long context scenarios
        if isinstance(result, ModelRunnerMetrics):
            result_dict = asdict(result)

        # Verify that KV cache occupies significant memory due to long context
        self.assertGreater(
            result_dict["kv_cache_size_gb"], 0, "KV cache size should be non-zero for long context generation"
        )

        # Verify the default unfused MLA path is present
        self.assertIn(
            "tensor_cast.multihead_latent_attention",
            result_dict["table_result"],
            "MLA attention should remain explicit when MLAPO is disabled by default",
        )
        self.assertNotIn("tensor_cast.mlapo", result_dict["table_result"])

        # Verify EP communication ops are present
        self.assertIn(
            "tensor_cast.all_to_all", result_dict["table_result"], "EP communication (all_to_all) should be present"
        )

    def test_kimi_k25_long_context_vision_language_generation(self):
        """
        Test Case 4: Long Context Vision-Language Generation Simulation

        Validates Kimi K2.5 multi-modal pipeline simulation with image input
        and long text context, ensuring proper coordination between vision
        encoder and language model.
        """
        user_input = UserInputConfig(
            device=self.device,
            model_id=self.model_id,
            num_queries=24,
            query_len=4500,
            context_length=0,
            do_compile=True,
            allow_graph_break=False,
            quantize_linear_action=QuantizeLinearAction.W4A8_DYNAMIC,
            world_size=16,
            dp_size=2,
            tp_size=8,
            ep_size=16,
            moe_tp_size=1,
            moe_dp_size=1,
            enable_dispatch_ffn_combine=False,
            # Vision-language specific parameters
            image_batch_size=1,
            image_height=1080,
            image_width=1920,
        )

        model_runner = ModelRunner(user_input)

        # Verify the model is correctly identified as a VLM
        self.assertTrue(model_runner.model.is_vl_model, msg="Kimi K2.5 should be identified as a vision-language model")

        # Generate inputs to verify visual features are produced
        input_kwargs = generate_inputs(
            model_runner.model,
            model_runner.request_info_default,
            block_size=user_input.block_size,
        )

        # Verify that pixel_values or visual features are present
        self.assertIn("pixel_values", input_kwargs, "pixel_values should be present for vision-language input")

        # Run inference
        result = model_runner.run_inference(generate_inputs_func=generate_inputs)

        # Validate the inference result
        self._validate_inference_result(result, "test_kimi_k25_long_context_vision_language_generation")

        # Additional checks for VLM-specific operations
        if isinstance(result, ModelRunnerMetrics):
            result_dict = asdict(result)

        # Verify vision encoder operations contribute to weight size
        self.assertGreater(
            result_dict["model_weight_size_gb"], 0, "Model weight size should include vision tower weights"
        )

        # Verify KV cache is allocated for long context
        self.assertGreater(
            result_dict["kv_cache_size_gb"], 0, "KV cache size should be non-zero for long context generation"
        )

        # Verify that the execution completed successfully with reasonable time
        exec_time = result_dict["execution_time_s"]
        if isinstance(exec_time, dict):
            exec_time = next(iter(exec_time.values()))

        # For a model of this size with compilation, execution should complete in reasonable time
        self.assertLess(
            exec_time, 60.0, "Execution time should be reasonable (< 60s for meta device simulation with long context)"
        )

    def test_kimi_k25_text_only_decode_with_mtp(self):
        """
        Test Case 5: Text-only Decode Simulation with MTP

        Validates Kimi K2.5 text decode inference performance with multi-token
        prediction (3 MTP tokens) under complex parallel strategies (TP/EP/DP)
        and W4A8 dynamic quantization.
        """
        user_input = UserInputConfig(
            device=self.device,
            model_id=self.model_id,
            num_queries=24,
            query_len=4,
            context_length=4250,
            do_compile=True,
            allow_graph_break=False,
            quantize_linear_action=QuantizeLinearAction.W4A8_DYNAMIC,
            world_size=16,
            dp_size=2,
            tp_size=8,
            ep_size=16,
            moe_tp_size=1,
            moe_dp_size=1,
            enable_dispatch_ffn_combine=False,
            num_mtp_tokens=3,
        )

        model_runner = ModelRunner(user_input)
        result = model_runner.run_inference(generate_inputs_func=generate_inputs)

        # Validate the inference result
        self._validate_inference_result(result, "test_kimi_k25_text_only_decode_with_mtp")

        # Additional checks specific to Kimi K2.5 with MoE and MLA
        if isinstance(result, ModelRunnerMetrics):
            result_dict = asdict(result)

        # Verify the default unfused MLA path is present in the trace
        self.assertIn(
            "tensor_cast.multihead_latent_attention",
            result_dict["table_result"],
            "MLA attention should remain explicit when MLAPO is disabled by default",
        )
        self.assertNotIn("tensor_cast.mlapo", result_dict["table_result"])

        # Verify EP communication ops are present due to ep_size=16
        self.assertIn(
            "tensor_cast.all_to_all", result_dict["table_result"], "EP communication (all_to_all) should be present"
        )

    def test_kimi_k25_vision_language_decode_with_mtp(self):
        """
        Test Case 6: Vision-Language Decode Simulation with MTP

        Validates Kimi K2.5 multi-modal decode pipeline simulation with image input
        and multi-token prediction (3 MTP tokens), ensuring proper coordination
        between vision encoder and language model.
        """
        user_input = UserInputConfig(
            device=self.device,
            model_id=self.model_id,
            num_queries=24,
            query_len=4,
            context_length=4250,
            do_compile=True,
            allow_graph_break=False,
            quantize_linear_action=QuantizeLinearAction.W4A8_DYNAMIC,
            world_size=16,
            dp_size=2,
            tp_size=8,
            ep_size=16,
            moe_tp_size=1,
            moe_dp_size=1,
            enable_dispatch_ffn_combine=False,
            # Vision-language specific parameters
            image_batch_size=1,
            image_height=1080,
            image_width=1920,
            decode=True,
            num_mtp_tokens=3,
        )

        model_runner = ModelRunner(user_input)

        # Verify the model is correctly identified as a VLM
        self.assertTrue(model_runner.model.is_vl_model, msg="Kimi K2.5 should be identified as a vision-language model")

        # Run inference
        result = model_runner.run_inference(generate_inputs_func=generate_inputs)

        # Validate the inference result
        self._validate_inference_result(result, "test_kimi_k25_vision_language_decode_with_mtp")

        # Additional checks for VLM-specific operations
        if isinstance(result, ModelRunnerMetrics):
            result_dict = asdict(result)

        # Verify vision encoder operations contribute to weight size
        self.assertGreater(
            result_dict["model_weight_size_gb"], 0, "Model weight size should include vision tower weights"
        )

        # Verify that the execution completed successfully with reasonable time
        exec_time = result_dict["execution_time_s"]
        if isinstance(exec_time, dict):
            exec_time = next(iter(exec_time.values()))

        # For a model of this size with compilation, execution should complete in reasonable time
        # (This is a sanity check, not a strict performance benchmark)
        self.assertLess(exec_time, 10.0, "Execution time should be reasonable (< 10s for meta device simulation)")


class TestKimiK25Patches(unittest.TestCase):
    """Guard-condition / boundary tests for Kimi-K2.5 monkey-patch functions.

    These tests exercise the four functions identified by CI gate
    coverage analysis WITHOUT requiring network access or model
    instantiation, so they can run in the standard ``-m 'not nightly'``
    job.
    """

    def setUp(self):
        """Reset global patch state before each test."""
        import tensor_cast.transformers.builtin_model.kimi_k25 as _km

        _km._shard_model_patched = False

    # ------------------------------------------------------------------
    # _hf_config_patch_for_kimi_k25
    # ------------------------------------------------------------------

    def test_hf_config_patch_guard_wrong_model_type(self):
        """Guard: returns early for non-``kimi_k25`` configs."""
        from tensor_cast.transformers.builtin_model.kimi_k25 import _hf_config_patch_for_kimi_k25

        class _Fake:
            model_type = "llama"

        self.assertIsNone(_hf_config_patch_for_kimi_k25(_Fake()))

    def test_hf_config_patch_delegates_and_self_guards_on_second_call(self):
        """Issue #596: the orchestrator always delegates to the class patcher;
        the patcher self-guards on already-patched remote module objects.
        """
        from unittest.mock import patch

        import tensor_cast.transformers.builtin_model.kimi_k25 as _km

        class _Kimi:
            model_type = "kimi_k25"
            hidden_size = 7168
            intermediate_size = 18432
            num_attention_heads = 64
            num_key_value_heads = 64
            num_hidden_layers = 61
            vocab_size = 163840

        _, restore = self._install_kimi_model_wrapper_patch()
        try:
            seen = []
            real_patch = _km._patch_model_classes_for_kimi_k25

            def _spy(config, model_id):
                seen.append(model_id)
                return real_patch(config, model_id)

            # Phases 3/4 are mocked out: they patch TensorCast's own modules
            # (one-shot, unrelated to Issue #596) and must not leak state.
            with (
                patch(
                    "transformers.dynamic_module_utils.get_class_from_dynamic_module",
                    side_effect=self._fake_get_class,
                ),
                patch.object(_km, "_patch_model_classes_for_kimi_k25", side_effect=_spy),
                patch.object(_km, "_patch_shard_model_for_kimi_vl"),
                patch.object(_km, "_patch_resize_image_for_kimi_k25"),
            ):
                self.assertIsNone(_km._hf_config_patch_for_kimi_k25(_Kimi(), model_id="moonshotai/Kimi-K2.5"))

            # The orchestrator delegated exactly once; the self-guard turned
            # the call into a no-op because the fake modules are marked.
            self.assertEqual(seen, ["moonshotai/Kimi-K2.5"])
        finally:
            restore()

    # ------------------------------------------------------------------
    # _patch_model_classes_for_kimi_k25
    # ------------------------------------------------------------------

    def test_patch_model_classes_guard_wrong_model_type(self):
        """Guard: returns False when model_type is not ``kimi_k25``."""
        from tensor_cast.transformers.builtin_model.kimi_k25 import _patch_model_classes_for_kimi_k25

        class _Fake:
            model_type = "llama"

        self.assertFalse(_patch_model_classes_for_kimi_k25(_Fake(), "moonshotai/Kimi-K2.5"))

    def test_patch_model_classes_guard_none_model_id(self):
        """Guard: returns False when model_id is None."""
        from tensor_cast.transformers.builtin_model.kimi_k25 import _patch_model_classes_for_kimi_k25

        class _Kimi:
            model_type = "kimi_k25"

        self.assertFalse(_patch_model_classes_for_kimi_k25(_Kimi(), None))

    # ------------------------------------------------------------------
    # _patch_shard_model_for_kimi_vl
    # ------------------------------------------------------------------

    def test_patch_shard_model_idempotent(self):
        """Second call is a no-op; restores original afterwards."""
        import tensor_cast.transformers.builtin_model.kimi_k25 as _km
        from tensor_cast.transformers import transformations as _t
        from tensor_cast.transformers.builtin_model.kimi_k25 import _patch_shard_model_for_kimi_vl

        _orig = _t.shard_model
        try:
            self.assertFalse(_km._shard_model_patched)
            _patch_shard_model_for_kimi_vl()
            self.assertTrue(_km._shard_model_patched)

            # Second call: no-op
            _patch_shard_model_for_kimi_vl()
            self.assertTrue(_km._shard_model_patched)
        finally:
            _t.shard_model = _orig
            _km._shard_model_patched = False

    # ------------------------------------------------------------------
    # _shard_lm_head_for_kimi_vl
    # ------------------------------------------------------------------

    def test_shard_lm_head_guard_no_tp(self):
        """Guard: returns early when lmhead_tp_group.world_size <= 1."""
        from unittest.mock import MagicMock
        from tensor_cast.transformers.builtin_model.kimi_k25 import _shard_lm_head_for_kimi_vl

        mock_model = MagicMock()
        mock_model.parallel_group_manager.lmhead_tp_group.world_size = 1

        self.assertIsNone(_shard_lm_head_for_kimi_vl(mock_model))

    # ------------------------------------------------------------------
    # _patch_resize_image_for_kimi_k25
    # ------------------------------------------------------------------

    def test_patch_resize_image_idempotent(self):
        """Second call is a no-op; global flag prevents re-patching."""
        import tensor_cast.core.input_generator as _ig
        import tensor_cast.transformers.builtin_model.kimi_k25 as _km
        from tensor_cast.transformers.builtin_model.kimi_k25 import _patch_resize_image_for_kimi_k25

        _orig = _ig.resize_image
        try:
            self.assertFalse(_km._resize_image_patched)
            _patch_resize_image_for_kimi_k25("moonshotai/Kimi-K2.5")
            self.assertTrue(_km._resize_image_patched)

            # Second call: no-op
            _patch_resize_image_for_kimi_k25("moonshotai/Kimi-K2.5")
            self.assertTrue(_km._resize_image_patched)
        finally:
            _ig.resize_image = _orig
            _km._resize_image_patched = False

    def test_patch_resize_image_non_kimi_fallback(self):
        """Non-Kimi model_id falls back to original resize_image."""
        import tensor_cast.core.input_generator as _ig
        import tensor_cast.transformers.builtin_model.kimi_k25 as _km
        from tensor_cast.transformers.builtin_model.kimi_k25 import _patch_resize_image_for_kimi_k25

        _orig = _ig.resize_image
        try:
            _patch_resize_image_for_kimi_k25("moonshotai/Kimi-K2.5")

            # Call with non-Kimi model_id should delegate to original
            result = _ig.resize_image(
                mid="Qwen/Qwen2-VL-7B",
                mtype="qwen2_vl",
                image_height=1080,
                image_width=1920,
                patch_size=14,
                merge_size=2,
                temporal_patch_size=1,
            )
            # Original resize logic returns a tuple of (height, width)
            self.assertIsInstance(result, tuple, "Original resize should return tuple")
            self.assertEqual(len(result), 2, "Result should have 2 elements")
            # The key point is that it uses the original logic, not Kimi's rounding
            # We just verify it returns valid dimensions
            self.assertGreater(result[0], 0, "Height should be positive")
            self.assertGreater(result[1], 0, "Width should be positive")
        finally:
            _ig.resize_image = _orig
            _km._resize_image_patched = False

    def test_patch_resize_image_kimi_rounding(self):
        """Kimi K2.5 rounds dimensions to factor multiples."""
        import tensor_cast.core.input_generator as _ig
        import tensor_cast.transformers.builtin_model.kimi_k25 as _km
        from tensor_cast.transformers.builtin_model.kimi_k25 import _patch_resize_image_for_kimi_k25

        _orig = _ig.resize_image
        try:
            _patch_resize_image_for_kimi_k25("moonshotai/Kimi-K2.5")

            # Kimi K2.5: factor = patch_size * merge_size = 14 * 2 = 28
            # 1080 -> ceil(1080/28)*28 = 39*28 = 1092
            # 1920 -> ceil(1920/28)*28 = 69*28 = 1932
            result = _ig.resize_image(
                mid="moonshotai/Kimi-K2.5",
                mtype="kimi_k25",
                image_height=1080,
                image_width=1920,
                patch_size=14,
                merge_size=2,
                temporal_patch_size=1,
            )
            self.assertEqual(result[0], 1092, "Height should round up to multiple of 28")
            self.assertEqual(result[1], 1932, "Width should round up to multiple of 28")
        finally:
            _ig.resize_image = _orig
            _km._resize_image_patched = False

    def _install_kimi_model_wrapper_patch(self, dynamic_package="transformers_modules.test_kimi_k25_hash"):
        import sys
        import types
        from unittest.mock import patch
        from tensor_cast.transformers.builtin_model.kimi_k25 import _patch_model_classes_for_kimi_k25
        from tensor_cast.transformers.model import ModelWrapper

        class _KimiConfig:
            model_type = "kimi_k25"

        class _FakeVLRemote:
            def forward(self, *args, **kwargs):
                return None

            def _merge_input_ids_with_image_features(self, *args, **kwargs):
                return None

        class _FakeRemote:
            def forward(self, *args, **kwargs):
                return None

            def moe_infer(self, *args, **kwargs):
                return None

        class _FakeVisionRemote(_FakeRemote):
            pass

        kimi_module_name = f"{dynamic_package}.modeling_kimi_k25"
        deepseek_module_name = f"{dynamic_package}.modeling_deepseek"
        _FakeVLRemote.__module__ = kimi_module_name
        _FakeVisionRemote.__module__ = kimi_module_name
        _FakeRemote.__module__ = deepseek_module_name

        fake_classes = {
            "modeling_kimi_k25.KimiK25ForConditionalGeneration": _FakeVLRemote,
            "modeling_kimi_k25.MoonViT3dEncoder": _FakeVisionRemote,
            "modeling_deepseek.DeepseekV3MoE": _FakeRemote,
            "modeling_deepseek.MoEGate": _FakeRemote,
            "modeling_deepseek.DeepseekV3DecoderLayer": _FakeRemote,
            "modeling_kimi_k25.MoonVision3dPatchEmbed": _FakeVisionRemote,
            "modeling_deepseek.DeepseekV3RotaryEmbedding": _FakeRemote,
        }

        def _fake_get_class(class_ref, *args, **kwargs):
            return fake_classes[class_ref]

        kimi_module = types.ModuleType(kimi_module_name)
        kimi_module.KimiK25ForConditionalGeneration = _FakeVLRemote
        kimi_module.MoonViT3dEncoder = _FakeVisionRemote
        kimi_module.MoonVision3dPatchEmbed = _FakeVisionRemote
        kimi_module.VL_VISION_ATTENTION_FUNCTIONS = {}
        deepseek_module = types.ModuleType(deepseek_module_name)
        deepseek_module.DeepseekV3MoE = _FakeRemote
        deepseek_module.MoEGate = _FakeRemote
        deepseek_module.DeepseekV3DecoderLayer = _FakeRemote
        deepseek_module.DeepseekV3RotaryEmbedding = _FakeRemote
        deepseek_module.ATTENTION_CLASSES = {"eager": _FakeRemote}
        original_dynamic_modules = {
            kimi_module_name: sys.modules.get(kimi_module_name),
            deepseek_module_name: sys.modules.get(deepseek_module_name),
        }
        sys.modules[kimi_module_name] = kimi_module
        sys.modules[deepseek_module_name] = deepseek_module

        original_model_wrapper_forward = ModelWrapper.forward
        had_model_wrapper_flag = hasattr(ModelWrapper, "_patched_for_mtp")
        original_model_wrapper_flag = getattr(ModelWrapper, "_patched_for_mtp", None)

        def _restore_model_wrapper():
            ModelWrapper.forward = original_model_wrapper_forward
            if had_model_wrapper_flag:
                ModelWrapper._patched_for_mtp = original_model_wrapper_flag
            elif hasattr(ModelWrapper, "_patched_for_mtp"):
                delattr(ModelWrapper, "_patched_for_mtp")
            for module_name, original_module in original_dynamic_modules.items():
                if original_module is None:
                    sys.modules.pop(module_name, None)
                else:
                    sys.modules[module_name] = original_module

        try:
            with patch("transformers.dynamic_module_utils.get_class_from_dynamic_module", side_effect=_fake_get_class):
                self.assertTrue(_patch_model_classes_for_kimi_k25(_KimiConfig(), "moonshotai/Kimi-K2.5"))
        except Exception:
            _restore_model_wrapper()
            raise
        self._fake_kimi_vl_class = _FakeVLRemote
        self._fake_get_class = _fake_get_class
        self._fake_module_names = (kimi_module_name, deepseek_module_name)
        return ModelWrapper, _restore_model_wrapper

    def test_patch_model_classes_reapplied_after_remote_module_reexecution(self):
        """Issue #596: when transformers re-executes the remote modeling files
        (fresh module objects in the same worker), the class patches must be
        re-applied; already-patched module objects are skipped.
        """
        import sys
        from unittest.mock import patch

        import tensor_cast.transformers.builtin_model.kimi_k25 as _km
        from tensor_cast.transformers.builtin_model.kimi_k25 import _patch_model_classes_for_kimi_k25

        class _KimiConfig:
            model_type = "kimi_k25"

        _, restore_first = self._install_kimi_model_wrapper_patch()
        try:
            kimi_module_name, deepseek_module_name = self._fake_module_names
            kimi_module = sys.modules[kimi_module_name]
            deepseek_module = sys.modules[deepseek_module_name]

            # First pass stamped both remote module objects.
            self.assertTrue(getattr(kimi_module, _km._K25_MODULE_PATCH_MARKER, False))
            self.assertTrue(getattr(deepseek_module, _km._K25_MODULE_PATCH_MARKER, False))
            self.assertIn("tensor_cast", deepseek_module.ATTENTION_CLASSES)

            # Second pass over the SAME module objects is a no-op.
            with patch(
                "transformers.dynamic_module_utils.get_class_from_dynamic_module",
                side_effect=self._fake_get_class,
            ):
                self.assertFalse(_patch_model_classes_for_kimi_k25(_KimiConfig(), "moonshotai/Kimi-K2.5"))
        finally:
            restore_first()

        # Simulate transformers re-executing the remote files: a brand-new
        # dynamic package whose module objects are fresh (pristine classes,
        # ATTENTION_CLASSES without 'tensor_cast').  The harness asserts the
        # patch call returned True, i.e. the fresh modules were re-patched.
        _, restore_second = self._install_kimi_model_wrapper_patch(
            dynamic_package="transformers_modules.test_kimi_k25_hash2"
        )
        try:
            kimi_module2 = sys.modules["transformers_modules.test_kimi_k25_hash2.modeling_kimi_k25"]
            deepseek_module2 = sys.modules["transformers_modules.test_kimi_k25_hash2.modeling_deepseek"]

            self.assertTrue(getattr(kimi_module2, _km._K25_MODULE_PATCH_MARKER, False))
            self.assertTrue(getattr(deepseek_module2, _km._K25_MODULE_PATCH_MARKER, False))
            self.assertIn("tensor_cast", deepseek_module2.ATTENTION_CLASSES)
            self.assertTrue(hasattr(kimi_module2.KimiK25ForConditionalGeneration, "_original_vl_forward"))
            self.assertTrue(hasattr(deepseek_module2.DeepseekV3DecoderLayer, "_original_decoder_forward"))
        finally:
            restore_second()

    def test_patch_model_classes_not_marked_after_partial_failure(self):
        """Issue #596 review: when a patch block swallows an exception, the
        remote modules must stay unmarked so the next entry point retries the
        full (idempotent) pass instead of permanently caching a half-patched
        module.
        """
        import sys
        from unittest.mock import patch

        import tensor_cast.transformers.builtin_model.kimi_k25 as _km
        from tensor_cast.transformers.builtin_model.kimi_k25 import _patch_model_classes_for_kimi_k25

        class _KimiConfig:
            model_type = "kimi_k25"

        _, restore = self._install_kimi_model_wrapper_patch()
        try:
            kimi_module_name, deepseek_module_name = self._fake_module_names
            kimi_module = sys.modules[kimi_module_name]
            deepseek_module = sys.modules[deepseek_module_name]
            self.assertTrue(getattr(kimi_module, _km._K25_MODULE_PATCH_MARKER, False))
            self.assertTrue(getattr(deepseek_module, _km._K25_MODULE_PATCH_MARKER, False))

            # Simulate fresh (unmarked) module objects plus a failing patch
            # block: ATTENTION_CLASSES without 'sdpa'/'eager' makes Patch 10
            # raise ValueError, which the big try/except swallows.
            delattr(kimi_module, _km._K25_MODULE_PATCH_MARKER)
            delattr(deepseek_module, _km._K25_MODULE_PATCH_MARKER)
            saved_attention_classes = deepseek_module.ATTENTION_CLASSES
            deepseek_module.ATTENTION_CLASSES = {}
            try:
                with patch(
                    "transformers.dynamic_module_utils.get_class_from_dynamic_module",
                    side_effect=self._fake_get_class,
                ):
                    self.assertTrue(_patch_model_classes_for_kimi_k25(_KimiConfig(), "moonshotai/Kimi-K2.5"))
                    # Partial failure: nothing is stamped, no permanent caching.
                    self.assertFalse(getattr(kimi_module, _km._K25_MODULE_PATCH_MARKER, False))
                    self.assertFalse(getattr(deepseek_module, _km._K25_MODULE_PATCH_MARKER, False))
                    # The next entry retries the full pass instead of no-op.
                    self.assertTrue(_patch_model_classes_for_kimi_k25(_KimiConfig(), "moonshotai/Kimi-K2.5"))
                    self.assertFalse(getattr(deepseek_module, _km._K25_MODULE_PATCH_MARKER, False))
                    # Heal the failure: the retry completes and stamps.
                    deepseek_module.ATTENTION_CLASSES = saved_attention_classes
                    self.assertTrue(_patch_model_classes_for_kimi_k25(_KimiConfig(), "moonshotai/Kimi-K2.5"))
                    self.assertTrue(getattr(kimi_module, _km._K25_MODULE_PATCH_MARKER, False))
                    self.assertTrue(getattr(deepseek_module, _km._K25_MODULE_PATCH_MARKER, False))
                    # Fully patched modules short-circuit again.
                    self.assertFalse(_patch_model_classes_for_kimi_k25(_KimiConfig(), "moonshotai/Kimi-K2.5"))
            finally:
                deepseek_module.ATTENTION_CLASSES = saved_attention_classes
        finally:
            restore()

    def test_merge_meta_inputs_without_image_features_uses_text_hidden_size(self):
        """Text-only capture must not call ``Tensor.to`` on ``sum([])``'s integer zero."""
        from types import SimpleNamespace

        _, restore_model_wrapper = self._install_kimi_model_wrapper_patch()
        try:
            model = self._fake_kimi_vl_class()
            model.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=7168))
            model.dtype = torch.bfloat16
            input_ids = torch.empty((1, 32), dtype=torch.long, device='meta')

            merged_embeddings, attention_mask, labels, position_ids = model._merge_input_ids_with_image_features(
                [], [], input_ids
            )

            self.assertEqual(merged_embeddings.shape, (1, 32, 7168))
            self.assertEqual(merged_embeddings.device.type, 'meta')
            self.assertEqual(merged_embeddings.dtype, torch.bfloat16)
            self.assertIsNone(attention_mask)
            self.assertIsNone(labels)
            self.assertIsNone(position_ids)
        finally:
            restore_model_wrapper()

    def test_merge_meta_inputs_with_image_features_uses_projected_width(self):
        """Image capture keeps the zero-valued dependency on projected vision features."""
        from types import SimpleNamespace

        _, restore_model_wrapper = self._install_kimi_model_wrapper_patch()
        try:
            model = self._fake_kimi_vl_class()
            model.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=7168))
            model.dtype = torch.bfloat16
            input_ids = torch.empty((1, 32), dtype=torch.long, device='meta')
            image_features = [torch.empty((8, 7168), dtype=torch.float32, device='meta')]

            merged_embeddings, *_ = model._merge_input_ids_with_image_features(
                image_features,
                [8],
                input_ids,
            )

            self.assertEqual(merged_embeddings.shape, (1, 32, 7168))
            self.assertEqual(merged_embeddings.device.type, 'meta')
            self.assertEqual(merged_embeddings.dtype, torch.bfloat16)
        finally:
            restore_model_wrapper()

    def test_merge_meta_inputs_rejects_empty_image_feature(self):
        """Invalid zero-token images fail explicitly instead of indexing past the tensor."""
        from types import SimpleNamespace

        _, restore_model_wrapper = self._install_kimi_model_wrapper_patch()
        try:
            model = self._fake_kimi_vl_class()
            model.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=7168))
            model.dtype = torch.bfloat16
            input_ids = torch.empty((1, 32), dtype=torch.long, device='meta')
            image_features = [torch.empty((0, 7168), dtype=torch.float32, device='meta')]

            with self.assertRaisesRegex(ValueError, "image_features must not contain empty tensors"):
                model._merge_input_ids_with_image_features(image_features, [0], input_ids)
        finally:
            restore_model_wrapper()

    def test_model_wrapper_mtp_patch_prunes_hidden_states_before_kimi_lm_head(self):
        """Kimi MTP wrapper must select target rows before running the internal lm_head."""
        from types import SimpleNamespace
        from tensor_cast.layers.sampler import SamplingMetadata, SpecDecodeMetadata

        class _RecordingLmHead(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.input_rows = []

            def forward(self, hidden_states):
                self.input_rows.append(hidden_states.reshape(-1, hidden_states.size(-1)).size(0))
                return hidden_states

        class _FakeLanguageBody(torch.nn.Module):
            def __init__(self, hidden_states):
                super().__init__()
                self.hidden_states = hidden_states
                self.layers = []

            def forward(self, **kwargs):
                return SimpleNamespace(last_hidden_state=self.hidden_states)

        class _FakeLanguageModel(torch.nn.Module):
            def __init__(self, hidden_states):
                super().__init__()
                self.model = _FakeLanguageBody(hidden_states)
                self.lm_head = _RecordingLmHead()

        class _FakeInner(torch.nn.Module):
            def __init__(self, hidden_states):
                super().__init__()
                self.language_model = _FakeLanguageModel(hidden_states)

            def forward(self, **kwargs):
                hidden_states = self.language_model.model(**kwargs).last_hidden_state
                logits = self.language_model.lm_head(hidden_states)
                return logits, (hidden_states,)

        ModelWrapper, restore_model_wrapper = self._install_kimi_model_wrapper_patch()
        try:
            hidden_states = torch.arange(8 * 3, dtype=torch.float32).view(1, 8, 3)
            wrapper = ModelWrapper(_FakeInner(hidden_states))
            spec_metadata = SpecDecodeMetadata(
                logits_indices=torch.tensor([2, 3, 4, 5, 6, 7], dtype=torch.long),
                num_active_requests=2,
                num_speculative_tokens=2,
            )
            sampling_metadata = SamplingMetadata(spec_decode_metadata=spec_metadata)

            logits, intermediate_hidden_states = wrapper(
                input_ids=None,
                position_ids=torch.arange(8, dtype=torch.long).view(1, 8),
                output_intermediate_hidden_states=True,
                sampling_metadata=sampling_metadata,
            )

            expected_logits = hidden_states.reshape(-1, 3).index_select(0, spec_metadata.logits_indices)
            self.assertEqual(logits.tolist(), expected_logits.tolist())
            self.assertIs(intermediate_hidden_states, hidden_states)
            self.assertEqual(wrapper._inner.language_model.lm_head.input_rows, [spec_metadata.logits_indices.numel()])
        finally:
            restore_model_wrapper()

    def test_model_wrapper_default_sampling_metadata_skips_kimi_fast_path(self):
        """Kimi text path must ignore SamplingMetadata's scalar default sentinel."""
        from types import SimpleNamespace
        from tensor_cast.layers.sampler import SamplingMetadata

        class _FakeLanguageBody(torch.nn.Module):
            def __init__(self, hidden_states):
                super().__init__()
                self.hidden_states = hidden_states
                self.layers = []

            def forward(self, **kwargs):
                return SimpleNamespace(last_hidden_state=self.hidden_states)

        class _FakeLanguageModel(torch.nn.Module):
            def __init__(self, hidden_states):
                super().__init__()
                self.model = _FakeLanguageBody(hidden_states)
                self.lm_head = torch.nn.Identity()

        class _FakeInner(torch.nn.Module):
            def __init__(self, fallback_logits, body_hidden_states):
                super().__init__()
                self.fallback_logits = fallback_logits
                self.language_model = _FakeLanguageModel(body_hidden_states)

            def forward(self, **kwargs):
                return (self.fallback_logits,)

        ModelWrapper, restore_model_wrapper = self._install_kimi_model_wrapper_patch()
        try:
            fallback_logits = torch.arange(3 * 2, dtype=torch.float32).view(1, 3, 2)
            body_hidden_states = fallback_logits + 100
            wrapper = ModelWrapper(_FakeInner(fallback_logits, body_hidden_states))

            logits = wrapper(
                input_ids=None,
                position_ids=torch.arange(3, dtype=torch.long).view(1, 3),
                sampling_metadata=SamplingMetadata(),
            )

            self.assertEqual(logits.tolist(), fallback_logits.tolist())
        finally:
            restore_model_wrapper()

    # ------------------------------------------------------------------
    # _shard_lm_head_for_kimi_vl — functional test with TP>1
    # ------------------------------------------------------------------

    def test_shard_lm_head_with_tp(self):
        """Replaces nested lm_head with ColumnParallelLinear when TP>1."""
        from unittest.mock import MagicMock, patch
        import torch.nn as nn
        from tensor_cast.transformers.builtin_model.kimi_k25 import _shard_lm_head_for_kimi_vl

        # Create a mock model with nested language_model.lm_head
        mock_model = MagicMock()
        mock_lm_head = nn.Linear(7168, 163840)
        mock_model._inner.named_modules.return_value = [
            ("language_model.lm_head", mock_lm_head),
        ]
        mock_model.parallel_group_manager.lmhead_tp_group.world_size = 8
        mock_model.parallel_group_manager.tp_group.world_size = 8

        # Mock ColumnParallelLinear to avoid actual sharding logic
        with patch("tensor_cast.layers.parallel_linear.ColumnParallelLinear") as mock_cpl:
            mock_cpl_instance = MagicMock()
            mock_cpl.return_value = mock_cpl_instance

            _shard_lm_head_for_kimi_vl(mock_model)

            # Verify ColumnParallelLinear was called with correct params
            mock_cpl.assert_called_once()
            args, kwargs = mock_cpl.call_args
            self.assertEqual(args[0], mock_lm_head)
            self.assertTrue(kwargs["gather_output"])

            # Verify _replace_module was called
            mock_model._replace_module.assert_called_once_with("language_model.lm_head", mock_cpl_instance)

    def test_shard_lm_head_mtp_suffix(self):
        """Also shards mtp.lm_head when present."""
        from unittest.mock import MagicMock, patch
        import torch.nn as nn
        from tensor_cast.transformers.builtin_model.kimi_k25 import _shard_lm_head_for_kimi_vl

        mock_model = MagicMock()
        mock_lm_head = nn.Linear(7168, 163840)
        mock_model._inner.named_modules.return_value = [
            ("mtp.lm_head", mock_lm_head),
        ]
        mock_model.parallel_group_manager.lmhead_tp_group.world_size = 8
        mock_model.parallel_group_manager.tp_group.world_size = 8

        with patch("tensor_cast.layers.parallel_linear.ColumnParallelLinear") as mock_cpl:
            mock_cpl_instance = MagicMock()
            mock_cpl.return_value = mock_cpl_instance

            _shard_lm_head_for_kimi_vl(mock_model)

            mock_cpl.assert_called_once()
            mock_model._replace_module.assert_called_once_with("mtp.lm_head", mock_cpl_instance)


class _FakeTextAttention:
    def __init__(self):
        self._extra_forward_kwargs = None


class _FakeTextLayer:
    def __init__(self):
        self.self_attn = _FakeTextAttention()


class _FakeTextBody:
    def __init__(self):
        self.layers = [_FakeTextLayer()]
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return ("body-hidden",)


class TestKimiK25PipelineTextForward(unittest.TestCase):
    """Kimi K2.5 PP: filter TensorCast extra kwargs and bypass the inner lm_head."""

    def _patched_class(self):
        from tensor_cast.transformers.builtin_model.kimi_k25 import _install_text_forward_kwargs_patch

        class FakeCausalLM:
            def __init__(self):
                self.model = _FakeTextBody()
                self.original_calls = []

            def forward(
                self,
                input_ids=None,
                attention_mask=None,
                position_ids=None,
                past_key_values=None,
                inputs_embeds=None,
                labels=None,
                use_cache=None,
                output_attentions=None,
                output_hidden_states=None,
                return_dict=None,
            ):
                self.original_calls.append(
                    (
                        input_ids,
                        attention_mask,
                        position_ids,
                        past_key_values,
                        inputs_embeds,
                        labels,
                        use_cache,
                        output_attentions,
                        output_hidden_states,
                        return_dict,
                    )
                )
                return ("original-output",)

        _install_text_forward_kwargs_patch(FakeCausalLM, logger=None)
        return FakeCausalLM

    def test_extra_kwargs_are_injected_and_body_is_called_directly(self):
        obj = self._patched_class()()
        result = obj.forward(input_ids="ids", position_ids="pos", attention_meta="meta", sampling_metadata=None)
        self.assertEqual(result, ("body-hidden",))
        self.assertEqual(obj.original_calls, [])
        self.assertEqual(obj.model.layers[0].self_attn._extra_forward_kwargs, {"attention_meta": "meta"})
        body_kwargs = obj.model.calls[-1]
        self.assertEqual(body_kwargs["input_ids"], "ids")
        self.assertEqual(body_kwargs["position_ids"], "pos")
        self.assertNotIn("attention_meta", body_kwargs)
        self.assertNotIn("sampling_metadata", body_kwargs)

    def test_no_extra_kwargs_filters_unknown_keys_and_calls_original(self):
        obj = self._patched_class()()
        result = obj.forward(input_ids="ids", sampling_metadata=None)
        self.assertEqual(result, ("original-output",))
        self.assertEqual(obj.model.calls, [])
        original_call = obj.original_calls[-1]
        self.assertEqual(original_call[0], "ids")
        self.assertEqual(original_call[1:], (None,) * 9)

    def test_use_cache_default_inherits_remote_forward_semantics(self):
        """Omitted use_cache must stay None so the body falls back to config.use_cache."""
        obj = self._patched_class()()
        obj.forward(input_ids="ids", attention_meta="meta")
        self.assertIsNone(obj.model.calls[-1]["use_cache"])

        obj.forward(input_ids="ids", use_cache=False, attention_meta="meta")
        self.assertIs(obj.model.calls[-1]["use_cache"], False)

        obj.forward(input_ids="ids", use_cache=True, attention_meta="meta")
        self.assertIs(obj.model.calls[-1]["use_cache"], True)

    def test_positional_args_are_forwarded_to_body(self):
        obj = self._patched_class()()
        result = obj.forward("ids", "mask", attention_meta="meta")
        self.assertEqual(result, ("body-hidden",))
        body_kwargs = obj.model.calls[-1]
        self.assertEqual(body_kwargs["input_ids"], "ids")
        self.assertEqual(body_kwargs["attention_mask"], "mask")
        self.assertNotIn("attention_meta", body_kwargs)

    def test_positional_labels_are_not_passed_to_body(self):
        obj = self._patched_class()()
        obj.forward("ids", "mask", "pos", "past", "emb", "labels", True, attention_meta="meta")
        body_kwargs = obj.model.calls[-1]
        self.assertEqual(body_kwargs["input_ids"], "ids")
        self.assertEqual(body_kwargs["attention_mask"], "mask")
        self.assertEqual(body_kwargs["position_ids"], "pos")
        self.assertEqual(body_kwargs["past_key_values"], "past")
        self.assertEqual(body_kwargs["inputs_embeds"], "emb")
        self.assertIs(body_kwargs["use_cache"], True)
        self.assertNotIn("labels", body_kwargs)

    def test_non_tc_branch_preserves_accepted_non_whitelist_kwargs(self):
        from tensor_cast.transformers.builtin_model.kimi_k25 import _install_text_forward_kwargs_patch

        class FutureCausalLM:
            def __init__(self):
                self.model = _FakeTextBody()
                self.calls = []

            def forward(
                self,
                input_ids=None,
                cache_position=None,
                logits_to_keep=None,
                output_router_logits=None,
            ):
                self.calls.append(
                    {
                        "input_ids": input_ids,
                        "cache_position": cache_position,
                        "logits_to_keep": logits_to_keep,
                        "output_router_logits": output_router_logits,
                    }
                )
                return ("original-output",)

        _install_text_forward_kwargs_patch(FutureCausalLM, logger=None)
        obj = FutureCausalLM()
        result = obj.forward(
            "ids",
            cache_position="positions",
            logits_to_keep=1,
            output_router_logits=True,
            sampling_metadata=None,
        )
        self.assertEqual(result, ("original-output",))
        self.assertEqual(
            obj.calls[-1],
            {
                "input_ids": "ids",
                "cache_position": "positions",
                "logits_to_keep": 1,
                "output_router_logits": True,
            },
        )

    def test_generic_signature_preserves_varargs_and_varkwargs(self):
        from tensor_cast.transformers.builtin_model.kimi_k25 import _install_text_forward_kwargs_patch

        class _VarArgsBody:
            def __init__(self):
                self.layers = [_FakeTextLayer()]
                self.calls = []

            def __call__(self, *args, **kwargs):
                self.calls.append((args, kwargs))
                return ("body-hidden",)

        class LegacyCausalLM:
            def __init__(self):
                self.model = _VarArgsBody()
                self.original_calls = []

            def forward(self, *args, **kwargs):
                self.original_calls.append((args, kwargs))
                return ("original-output",)

        _install_text_forward_kwargs_patch(LegacyCausalLM, logger=None)
        obj = LegacyCausalLM()
        result = obj.forward("ids", attention_meta="meta", extra_kwarg="x")
        self.assertEqual(result, ("body-hidden",))
        args, kwargs = obj.model.calls[-1]
        self.assertEqual(args, ("ids",))
        self.assertEqual(kwargs, {"extra_kwarg": "x"})

    def test_uninspectable_forward_falls_back_to_passthrough(self):
        from unittest.mock import patch

        import tensor_cast.transformers.builtin_model.kimi_k25 as _km

        obj = self._patched_class()()
        with patch.object(_km.inspect, "signature", side_effect=ValueError("no signature")):
            result = obj.forward(input_ids="ids", attention_meta="meta", extra_kwarg="x")
        self.assertEqual(result, ("body-hidden",))
        body_kwargs = obj.model.calls[-1]
        self.assertEqual(body_kwargs, {"input_ids": "ids", "extra_kwarg": "x"})

    def test_inject_failure_logs_warning(self):
        from unittest.mock import MagicMock

        from tensor_cast.transformers.builtin_model.kimi_k25 import _inject_tc_kwargs_into_text_layers

        logger = MagicMock()
        _inject_tc_kwargs_into_text_layers(object(), {"attention_meta": "meta"}, logger)
        logger.warning.assert_called_once()


@pytest.mark.nightly
class TestKimiK25PipelineParallel(unittest.TestCase):
    def test_pp2_text_generation_completes(self):
        from tests.helpers.model_assets import vendored_model_config_path

        model_dir = vendored_model_config_path("moonshotai/Kimi-K2.5")
        user_input = UserInputConfig(
            device="TEST_DEVICE",
            model_id=str(model_dir),
            num_queries=1,
            query_len=16,
            world_size=2,
            tp_size=1,
            pp_size=2,
        )
        result = ModelRunner(user_input).run_inference(generate_inputs_func=generate_inputs)
        exec_time = result.execution_time_s
        if isinstance(exec_time, dict):
            exec_time = next(iter(exec_time.values()))
        self.assertGreater(exec_time, 0)


if __name__ == "__main__":
    unittest.main()
