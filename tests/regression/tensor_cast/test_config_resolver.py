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

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tensor_cast.core.config_resolver import (
    ConfigResolver,
    _resolve_model_dtype,
    _resolve_model_quant_config,
    _resolve_text_config,
)
from tensor_cast.core.quantization.datatypes import (
    QuantizeAttentionAction,
    QuantizeLinearAction,
)
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.model_config import ParallelConfig, QuantConfig


def _make_resolver(
    ep_size: int = 1,
    tp_size: int = 2,
    dp_size: int = 2,
    moe_dp_size: int = 1,
    sp_or_dfc: bool = False,
    pcp_size: int = 1,
) -> ConfigResolver:
    """Build a ConfigResolver with mocked internals, no network needed.

    Defaults keep the EP token domain consistent (ep * moe_dp == tp * dp) so
    callers that only care about other constraints stay unaffected; pass
    explicit values to exercise the EP-domain validation. ``sp_or_dfc`` turns
    on enable_sequence_parallel (the model path the EP-domain check guards).
    """
    resolver = object.__new__(ConfigResolver)
    parallel_config = MagicMock(spec=ParallelConfig)
    parallel_config.shared_expert_tp_size = 1
    parallel_config.qkv_iproj_tp_size = 1
    parallel_config.gproj_tp_size = 1
    parallel_config.expert_parallel_size = ep_size
    parallel_config.tensor_parallel_size = tp_size
    parallel_config.data_parallel_size = dp_size
    parallel_config.moe_data_parallel_size = moe_dp_size
    parallel_config.prefill_context_parallel_size = pcp_size
    model_config = MagicMock()
    model_config.parallel_config = parallel_config
    resolver.model_config = model_config
    resolver.user_input = SimpleNamespace(
        enable_sequence_parallel=sp_or_dfc,
        enable_dispatch_ffn_combine=False,
    )
    return resolver


class ValidateMoeParallelConfigTestCase(unittest.TestCase):
    def test_no_moe_config_passes(self):
        resolver = _make_resolver()
        resolver.model_config.moe_config = None
        resolver.validate_moe_parallel_config()

    def test_shared_expert_local_tp_supports_ep_1(self):
        resolver = _make_resolver(ep_size=1)
        moe_config = MagicMock()
        resolver.model_config.parallel_config.shared_expert_tp_size = 2
        moe_config.enable_external_shared_experts = False
        moe_config.host_external_shared_experts = False
        resolver.model_config.moe_config = moe_config
        resolver.validate_shared_expert_parallel_config()

    def test_shared_expert_tp_and_host_external_mutually_exclusive(self):
        resolver = _make_resolver(ep_size=4)
        moe_config = MagicMock()
        resolver.model_config.parallel_config.shared_expert_tp_size = 2
        moe_config.enable_external_shared_experts = False
        moe_config.host_external_shared_experts = True
        resolver.model_config.moe_config = moe_config
        with self.assertRaises(ValueError) as ctx:
            resolver.validate_shared_expert_parallel_config()
        self.assertIn("incompatible with external shared experts", str(ctx.exception))

    def test_shared_expert_local_tp_requires_shared_expert_model(self):
        resolver = _make_resolver()
        resolver.model_config.parallel_config.shared_expert_tp_size = 2
        resolver.model_config.moe_config = None

        with self.assertRaisesRegex(ValueError, "requires a model with shared experts"):
            resolver.validate_shared_expert_parallel_config()

    def test_valid_shared_expert_tp_with_ep(self):
        resolver = _make_resolver(ep_size=4)
        moe_config = MagicMock()
        resolver.model_config.parallel_config.shared_expert_tp_size = 2
        moe_config.enable_external_shared_experts = False
        moe_config.host_external_shared_experts = False
        resolver.model_config.moe_config = moe_config
        resolver.validate_shared_expert_parallel_config()

    def test_qkv_local_tp_does_not_require_full_rank_output_gate(self):
        resolver = _make_resolver()
        resolver.model_config.parallel_config.qkv_iproj_tp_size = 2
        resolver.hf_config = SimpleNamespace(
            model_type="kimi_k31",
            text_config=SimpleNamespace(
                linear_attn_config={"num_heads": 16, "use_full_rank_gate": False},
                num_attention_heads=16,
            ),
        )
        resolver.validate_projection_parallel_config()

    def test_gproj_local_tp_requires_full_rank_output_gate(self):
        resolver = _make_resolver()
        resolver.model_config.parallel_config.gproj_tp_size = 2
        resolver.hf_config = SimpleNamespace(
            model_type="kimi_k31",
            text_config=SimpleNamespace(
                linear_attn_config={"num_heads": 16, "use_full_rank_gate": False},
                num_attention_heads=16,
            ),
        )
        with self.assertRaisesRegex(ValueError, "full-rank KDA output gates"):
            resolver.validate_projection_parallel_config()

    def test_glm_qkv_local_tp_is_supported_but_gproj_is_rejected(self):
        resolver = _make_resolver()
        resolver.model_config.parallel_config.qkv_iproj_tp_size = 2
        resolver.hf_config = SimpleNamespace(model_type="glm5_next", linear_num_heads=16)
        resolver.validate_projection_parallel_config()

        resolver.model_config.parallel_config.gproj_tp_size = 2
        with self.assertRaisesRegex(ValueError, "G projection local TP requires Kimi K3.1"):
            resolver.validate_projection_parallel_config()

    def test_glm5_next_kda_rejects_verification_window_over_eight_tokens(self):
        def resolver(num_mtp_tokens=0, draft_block=0):
            candidate = _make_resolver()
            candidate.hf_config = SimpleNamespace(model_type="glm5_next")
            candidate.user_input = SimpleNamespace(
                num_mtp_tokens=num_mtp_tokens,
                draft_block_size=lambda: draft_block,
            )
            return candidate

        resolver(num_mtp_tokens=7).validate_glm5_next_kda_config()
        with self.assertRaisesRegex(ValueError, "num_spec=8"):
            resolver(num_mtp_tokens=8).validate_glm5_next_kda_config()
        # DFlash/DSpark draft_block_size is the full window (num_spec + 1).
        resolver(draft_block=8).validate_glm5_next_kda_config()
        with self.assertRaisesRegex(ValueError, "num_spec=8"):
            resolver(draft_block=9).validate_glm5_next_kda_config()

    def test_projection_local_tp_rejects_non_kda_model_and_uneven_heads(self):
        resolver = _make_resolver()
        resolver.model_config.parallel_config.qkv_iproj_tp_size = 2
        resolver.hf_config = SimpleNamespace(model_type="qwen3", linear_num_heads=16)
        with self.assertRaisesRegex(ValueError, "requires Kimi K3.1 or GLM-5.3-Flash"):
            resolver.validate_projection_parallel_config()

        resolver.hf_config = SimpleNamespace(model_type="glm5_next", linear_num_heads=15)
        with self.assertRaisesRegex(ValueError, "must divide the KDA head count"):
            resolver.validate_projection_parallel_config()

    def test_redundant_experts_requires_ep_greater_than_1(self):
        resolver = _make_resolver(ep_size=1)
        moe_config = MagicMock()
        moe_config.enable_shared_expert_tp = False
        moe_config.host_external_shared_experts = False
        moe_config.enable_redundant_experts = True
        moe_config.enable_external_shared_experts = False
        resolver.model_config.moe_config = moe_config
        with self.assertRaises(ValueError) as ctx:
            resolver.validate_moe_parallel_config()
        self.assertIn("expert_parallel_size must be greater than 1", str(ctx.exception))
        self.assertIn("enable_redundant_experts", str(ctx.exception))

    def test_external_shared_experts_requires_ep_greater_than_1(self):
        resolver = _make_resolver(ep_size=1)
        moe_config = MagicMock()
        moe_config.enable_shared_expert_tp = False
        moe_config.host_external_shared_experts = False
        moe_config.enable_redundant_experts = False
        moe_config.enable_external_shared_experts = True
        resolver.model_config.moe_config = moe_config
        with self.assertRaises(ValueError) as ctx:
            resolver.validate_moe_parallel_config()
        self.assertIn("expert_parallel_size must be greater than 1", str(ctx.exception))
        self.assertIn("enable_external_shared_experts", str(ctx.exception))

    def test_redundant_and_external_experts_with_ep_pass(self):
        resolver = _make_resolver(ep_size=4)
        moe_config = MagicMock()
        moe_config.enable_shared_expert_tp = False
        moe_config.host_external_shared_experts = False
        moe_config.enable_redundant_experts = True
        moe_config.enable_external_shared_experts = True
        resolver.model_config.moe_config = moe_config
        resolver.validate_moe_parallel_config()  # should not raise

    def test_ep_domain_mismatch_raises(self):
        """EP x MOE-DP != TP x DP is rejected under SP (issue #456: TP=2, DP=4, EP=4)."""
        resolver = _make_resolver(ep_size=4, tp_size=2, dp_size=4, moe_dp_size=1, sp_or_dfc=True)
        moe_config = MagicMock()
        moe_config.host_external_shared_experts = False
        resolver.model_config.moe_config = moe_config
        with self.assertRaises(ValueError) as ctx:
            resolver.validate_moe_parallel_config()
        self.assertIn("Invalid expert-parallel domain", str(ctx.exception))
        self.assertIn("EP (4) x MOE-DP (1)", str(ctx.exception))
        self.assertIn("TP (2) x DP (4)", str(ctx.exception))
        self.assertIn("--moe-tp-size", str(ctx.exception))

    def test_ep_domain_includes_the_pcp_token_slice(self):
        """8 cards, TP1/PCP8/EP8/MOE-DP1: EP spans TP x DP x PCP, so it passes."""
        resolver = _make_resolver(ep_size=8, tp_size=1, dp_size=1, moe_dp_size=1, sp_or_dfc=True, pcp_size=8)
        moe_config = MagicMock()
        moe_config.enable_shared_expert_tp = False
        moe_config.host_external_shared_experts = False
        resolver.model_config.moe_config = moe_config
        resolver.validate_moe_parallel_config()  # should not raise

    def test_ep_domain_mismatch_reports_pcp(self):
        """EP x MOE-DP must still cover the PCP slice when PCP > 1."""
        resolver = _make_resolver(ep_size=4, tp_size=1, dp_size=1, moe_dp_size=1, sp_or_dfc=True, pcp_size=2)
        moe_config = MagicMock()
        moe_config.enable_shared_expert_tp = False
        moe_config.host_external_shared_experts = False
        resolver.model_config.moe_config = moe_config
        with self.assertRaises(ValueError) as ctx:
            resolver.validate_moe_parallel_config()
        self.assertIn("EP (4) x MOE-DP (1)", str(ctx.exception))
        self.assertIn("TP (1) x DP (1) x PCP (2)", str(ctx.exception))

    def test_ep_domain_mismatch_allowed_without_sp_or_dfc(self):
        """moe_tp > 1 with EP stays a formal contract without SP / dispatch_ffn_combine.

        The EP token-domain check (issue #456) must not fire on other model
        paths: cli/registry/validators.py accepts moe_tp x moe_dp x ep ==
        num_devices regardless of TP x DP.
        """
        resolver = _make_resolver(ep_size=4, tp_size=2, dp_size=4, moe_dp_size=1, sp_or_dfc=False)
        moe_config = MagicMock()
        moe_config.host_external_shared_experts = False
        resolver.model_config.moe_config = moe_config
        resolver.validate_moe_parallel_config()  # should not raise

    def test_ep_domain_conservation_with_moe_dp_passes(self):
        """EP x MOE-DP == TP x DP with MOE-DP > 1 is a valid expert-replicated domain."""
        resolver = _make_resolver(ep_size=4, tp_size=2, dp_size=4, moe_dp_size=2, sp_or_dfc=True)
        moe_config = MagicMock()
        moe_config.host_external_shared_experts = False
        resolver.model_config.moe_config = moe_config
        resolver.validate_moe_parallel_config()  # should not raise

    def test_ep_domain_vllm_style_passes(self):
        """vLLM-style EP = TP x DP with MOE-DP = 1 passes."""
        resolver = _make_resolver(ep_size=8, tp_size=2, dp_size=4, moe_dp_size=1, sp_or_dfc=True)
        moe_config = MagicMock()
        moe_config.host_external_shared_experts = False
        resolver.model_config.moe_config = moe_config
        resolver.validate_moe_parallel_config()  # should not raise

    def test_ep_domain_check_skipped_without_ep(self):
        """EP=1 disables expert parallelism; the domain check must not apply."""
        resolver = _make_resolver(ep_size=1, tp_size=2, dp_size=4, moe_dp_size=2)
        moe_config = MagicMock()
        moe_config.host_external_shared_experts = False
        resolver.model_config.moe_config = moe_config
        resolver.validate_moe_parallel_config()  # should not raise


class ModelDtypeResolutionTestCase(unittest.TestCase):
    def test_prefers_outer_torch_dtype(self):
        config = SimpleNamespace(torch_dtype="bfloat16", dtype="float16")

        self.assertIs(_resolve_model_dtype(config), torch.bfloat16)

    def test_uses_dtype_when_torch_dtype_is_absent(self):
        config = SimpleNamespace(dtype="bfloat16")

        self.assertIs(_resolve_model_dtype(config), torch.bfloat16)

    def test_uses_text_config_dtype_when_outer_config_has_no_declaration(self):
        config = SimpleNamespace(text_config=SimpleNamespace(dtype=torch.bfloat16))

        self.assertIs(_resolve_model_dtype(config), torch.bfloat16)

    def test_falls_back_to_fp16_for_missing_or_unsupported_dtype(self):
        self.assertIs(_resolve_model_dtype(SimpleNamespace()), torch.float16)
        self.assertIs(
            _resolve_model_dtype(SimpleNamespace(torch_dtype="float8_e4m3fn")),
            torch.float16,
        )

    @patch("tensor_cast.core.config_resolver.AutoModelConfigLoader")
    def test_config_resolver_passes_declared_dtype_to_model_config(self, loader_cls):
        loader = loader_cls.return_value
        loader.load_config.return_value = SimpleNamespace(torch_dtype="bfloat16", model_type="deepseek_v4")
        loader.is_transformers_natively_supported = True
        user_input = MagicMock()
        user_input.model_id = "test-model"
        user_input.remote_source = "huggingface"
        user_input.get_quant_config.return_value = MagicMock()
        user_input.get_parallel_config.return_value = MagicMock()

        for do_compile in (False, True):
            with self.subTest(do_compile=do_compile):
                user_input.do_compile = do_compile
                resolver = ConfigResolver(user_input=user_input)
                self.assertIs(resolver.model_config.dtype, torch.bfloat16)
                self.assertIs(resolver.model_config.is_compile_enabled, do_compile)

        self.assertEqual(user_input.get_quant_config.call_count, 2)
        user_input.get_quant_config.assert_called_with(model_type="deepseek_v4")


class TextConfigResolutionTestCase(unittest.TestCase):
    def test_uses_get_text_config_when_available(self):
        text_config = SimpleNamespace(dspark_block_size=5)
        config = SimpleNamespace(get_text_config=lambda: text_config)
        self.assertIs(_resolve_text_config(config), text_config)

    def test_uses_nested_text_config_without_getter(self):
        text_config = SimpleNamespace(dspark_block_size=5)
        config = SimpleNamespace(text_config=text_config)
        self.assertIs(_resolve_text_config(config), text_config)

    def test_falls_back_to_outer_config(self):
        config = SimpleNamespace(dspark_block_size=5)
        self.assertIs(_resolve_text_config(config), config)


class ModelQuantConfigResolutionTestCase(unittest.TestCase):
    @patch("tensor_cast.core.config_resolver.get_model_profile")
    def test_applies_model_profile_quant_config_resolver(self, get_profile):
        quant_config = QuantConfig()
        resolved_config = QuantConfig()
        resolver = MagicMock(return_value=resolved_config)
        get_profile.return_value = SimpleNamespace(quant_config_resolver=resolver)

        result = _resolve_model_quant_config("deepseek_v4", quant_config)

        resolver.assert_called_once_with(quant_config)
        self.assertIs(result, resolved_config)

    @patch("tensor_cast.core.config_resolver.get_model_profile", return_value=None)
    def test_keeps_config_when_model_has_no_profile_override(self, _get_profile):
        quant_config = QuantConfig()

        self.assertIs(_resolve_model_quant_config("qwen3", quant_config), quant_config)

    @patch("tensor_cast.core.config_resolver.get_model_profile")
    @patch("tensor_cast.core.config_resolver.AutoModelConfigLoader")
    def test_direct_quant_config_applies_model_profile_resolver(self, loader_cls, get_profile):
        loader = loader_cls.return_value
        loader.load_config.return_value = SimpleNamespace(model_type="deepseek_v4")
        loader.is_transformers_natively_supported = True
        source_config = QuantConfig()
        resolved_config = QuantConfig()
        profile_resolver = MagicMock(return_value=resolved_config)
        get_profile.return_value = SimpleNamespace(quant_config_resolver=profile_resolver)

        resolver = ConfigResolver(
            model_id="test-model",
            parallel_config=ParallelConfig(),
            quant_config=source_config,
        )

        loader.load_config.assert_called_once_with("test-model")
        profile_resolver.assert_called_once_with(source_config)
        self.assertIs(resolver.model_config.quant_config, resolved_config)


class DsaCpStructureTestCase(unittest.TestCase):
    @staticmethod
    def _v4_user(**overrides):
        root = Path(__file__).resolve().parents[3]
        options = dict(
            model_id=str(root / "tests/assets/model_config/deepseek_v4_flash"),
            device="TEST_DEVICE",
            performance_model="profiling",
            profiling_database=str(root / "tests/assets/profiling/v4_paged_w8a8"),
            num_queries=1,
            query_len=4096,
        )
        options.update(overrides)
        return UserInputConfig(**options)

    def test_v4_quantized_dispatch_depends_on_operator_contract_and_phase(self):
        for device, decode, enabled in (
            ("ATLAS_800_A3_752T_128G_DIE", False, True),
            ("TEST_DEVICE", False, True),
            ("ATLAS_800_A3_752T_128G_DIE", True, False),
        ):
            with self.subTest(device=device, decode=decode):
                user = self._v4_user(device=device, decode=decode, query_len=1 if decode else 4096)
                config = ConfigResolver(user_input=user).resolve()
                self.assertEqual(config.moe_config.dispatch_with_quant, enabled)
                self.assertEqual(config.moe_config.swiglu_limit, 10.0 if enabled else None)

    def test_v4_paged_cache_contract_is_independent_of_device(self):
        for device in (
            "TEST_DEVICE",
            "ATLAS_800_A3_752T_128G_DIE",
            "ATLAS_800_A2_280T_64G",
        ):
            with self.subTest(device=device):
                user = self._v4_user(device=device)
                config = ConfigResolver(user_input=user).resolve().mla_config
                self.assertTrue(config.use_paged_kv_cache)
                self.assertEqual(config.mla_cls.__name__, "DeepseekV4AscendSparseAttention")

    def test_v4_backend_keeps_reference_graph_outside_verified_modes(self):
        for options in (
            {"performance_model": "analytic"},
            {"profiling_database": None},
            {"enable_sequence_parallel": True},
            {"num_mtp_tokens": 1},
            {"num_queries": 2},
            {"block_size": 64},
            {"prefix_cache_hit_rate": 0.5},
            {"context_length": 128},
            {"decode": True, "query_len": 3},
            {"quantize_linear_action": QuantizeLinearAction.W4A8_DYNAMIC},
            {"quantize_attention_action": QuantizeAttentionAction.FP8},
        ):
            with self.subTest(options=str(options)):
                resolver = ConfigResolver(user_input=self._v4_user(**options))
                resolver.update_mla_config()
                resolver.update_moe_config()
                self.assertFalse(resolver.model_config.mla_config.use_paged_kv_cache)
                self.assertFalse(resolver.model_config.moe_config.dispatch_with_quant)

    def test_v4_contract_ignores_environment_labels_and_database_location(self):
        import yaml

        source = Path(self._v4_user().profiling_database) / "op_mapping.yaml"
        metadata = yaml.safe_load(source.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "op_mapping.yaml"
            for changed in (
                {},
                {"runtime_recipes": {"deepseek_v4": "unrelated"}},
                {"version": "unrelated-framework-version"},
                {"device": "other-device"},
                {"cann_version": "other-cann"},
                {"pytorch_version": "other-pytorch"},
            ):
                with self.subTest(changed=changed):
                    path.write_text(yaml.safe_dump({**metadata, **changed}), encoding="utf-8")
                    resolver = ConfigResolver(user_input=self._v4_user(profiling_database=directory))
                    self.assertTrue(resolver._v4_paged_runtime)

    def test_v4_contract_requires_compatible_operator_mappings(self):
        import copy
        import yaml

        source = Path(self._v4_user().profiling_database) / "op_mapping.yaml"
        metadata = yaml.safe_load(source.read_text(encoding="utf-8"))
        required_ops = (
            "compressor.default",
            "sparse_attn_sharedkv.default",
            "scatter_nd_update_mla.default",
            "quant_lightning_indexer.default",
            "grouped_matmul_quant.packed",
            "grouped_matmul_quant_swiglu.quantized",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "op_mapping.yaml"
            for op in required_ops:
                for field in (
                    "missing",
                    "kernel_type",
                    "query_mode",
                    "physical_projection",
                ):
                    with self.subTest(op=op, field=field):
                        changed = copy.deepcopy(metadata)
                        mappings = changed["operator_mappings"]
                        key = f"tensor_cast.{op}"
                        if field == "missing":
                            del mappings[key]
                        elif field == "physical_projection":
                            if field not in mappings[key]:
                                continue
                            mappings[key][field] = {"contract": "incompatible-abi"}
                        else:
                            mappings[key][field] = "incompatible"
                        path.write_text(yaml.safe_dump(changed), encoding="utf-8")
                        resolver = ConfigResolver(user_input=self._v4_user(profiling_database=directory))
                        resolver.update_mla_config()
                        resolver.update_moe_config()
                        self.assertFalse(resolver.model_config.mla_config.use_paged_kv_cache)
                        self.assertFalse(resolver.model_config.moe_config.dispatch_with_quant)

    def test_has_dsa_structure_matches_index_topk(self):
        resolver = _make_resolver()
        resolver.hf_config = SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=8))

        self.assertTrue(resolver._has_dsa_structure())

    def test_has_dsa_structure_matches_normalized_topk_limit_and_index_heads(self):
        resolver = _make_resolver()
        resolver.hf_config = SimpleNamespace(topk_limit=8, index_n_heads=64)

        self.assertTrue(resolver._has_dsa_structure())

    @patch("tensor_cast.core.config_resolver.get_mla_module")
    @patch("tensor_cast.core.config_resolver.get_model_profile", return_value=None)
    @patch("tensor_cast.core.config_resolver.get_mla_module_name", return_value="FakeMla")
    def test_update_mla_config_owns_dsa_cp_layout(self, _module_name, _profile, mla_cls):
        resolver = _make_resolver()
        resolver.hf_config = SimpleNamespace(model_type="fake_mla")

        resolver.update_mla_config(enable_dsa_cp=True)

        self.assertTrue(resolver.model_config.mla_config.enable_dsa_cp)
        self.assertIs(resolver.model_config.mla_config.mla_cls, mla_cls.return_value)


class DraftSpecRepetitionTestCase(unittest.TestCase):
    def _resolve_with(self, user_input):
        from tensor_cast.model_config import ModelConfig, ParallelConfig, QuantConfig

        resolver = object.__new__(ConfigResolver)
        resolver.user_input = user_input
        resolver.model_config = ModelConfig(ParallelConfig(), QuantConfig())
        resolver.hf_config = MagicMock()
        resolver.hf_config.model_type = "qwen3"
        captured = {}

        def capture(**kwargs):
            captured.update(kwargs)

        resolver.update_hf_config = capture
        resolver.update_moe_config = MagicMock()
        resolver.update_mla_config = MagicMock()
        resolver.update_mtp_config = MagicMock()
        resolver.update_dspark_config = MagicMock()
        resolver.update_dflash_config = MagicMock()
        resolver.update_parallel_config = MagicMock()
        resolver.validate_shared_expert_parallel_config = MagicMock()
        resolver.validate_projection_parallel_config = MagicMock()
        resolver.validate_moe_parallel_config = MagicMock()
        resolver.resolve()
        return captured

    def test_dspark_keeps_representative_layer_reuse(self):
        from tensor_cast.core.user_config import UserInputConfig

        captured = self._resolve_with(
            UserInputConfig(
                speculative_method="dspark",
                num_speculative_tokens=7,
                disable_repetition=False,
            )
        )
        self.assertTrue(captured["enable_repetition"])

    def test_dflash_keeps_representative_layer_reuse(self):
        from tensor_cast.core.user_config import UserInputConfig

        captured = self._resolve_with(
            UserInputConfig(
                speculative_method="dflash",
                num_speculative_tokens=7,
                disable_repetition=False,
            )
        )
        self.assertTrue(captured["enable_repetition"])

    def test_baseline_keeps_repetition_when_not_disabled(self):
        from tensor_cast.core.user_config import UserInputConfig

        captured = self._resolve_with(UserInputConfig(disable_repetition=False))
        self.assertTrue(captured["enable_repetition"])


class DsparkDefaultsTestCase(unittest.TestCase):
    @staticmethod
    def _resolver(hf_config):
        from tensor_cast.model_config import ModelConfig, QuantConfig

        resolver = object.__new__(ConfigResolver)
        resolver.hf_config = hf_config
        from tensor_cast.transformers import custom_model_registry

        resolver.model_config = ModelConfig(
            ParallelConfig(),
            QuantConfig(),
            profile_provider=lambda model_type: custom_model_registry.get_model_profile(model_type),
        )
        resolver.model_config.hf_config = hf_config
        return resolver

    @staticmethod
    def _native_config():
        return SimpleNamespace(
            model_type="deepseek_v41_text",
            num_nextn_predict_layers=3,
            dspark_target_layer_ids=[37, 38, 39],
            dspark_block_size=5,
            sliding_window=128,
        )

    def test_native_defaults_do_not_load_generic_draft(self):
        text = self._native_config()
        for config in (
            text,
            SimpleNamespace(text_config=text),
            SimpleNamespace(get_text_config=lambda: text),
        ):
            with self.subTest(config=repr(config)):
                resolver = self._resolver(config)
                with patch("tensor_cast.layers.dspark.apply_cli_overrides_to_dspark_config") as generic:
                    resolver.update_dspark_config(dspark=True)
                generic.assert_not_called()
                draft = resolver.model_config.dspark_config
                self.assertEqual(draft.num_draft_layers, 3)
                self.assertEqual(draft.aux_hidden_state_layer_ids, [37, 38, 39])
                self.assertEqual(draft.sliding_window, 128)
                self.assertEqual(draft.dspark_block_size, 6)
                self.assertIsNone(draft.layer_types)

    def test_normalized_native_aux_ids_are_supported(self):
        config = self._native_config()
        del config.dspark_target_layer_ids
        config.excluded_dspark_layer_ids = (37, 38, 39)
        resolver = self._resolver(config)
        resolver.update_dspark_config(dspark=True)
        self.assertEqual(resolver.model_config.dspark_config.num_draft_layers, 3)
        self.assertEqual(resolver.model_config.dspark_config.aux_hidden_state_layer_ids, [37, 38, 39])

    def test_generic_defaults_remain_six_layers(self):
        # MTP declarations on other model families must not select native DSpark.
        for config in (
            SimpleNamespace(model_type="qwen3"),
            SimpleNamespace(model_type="other", num_nextn_predict_layers=3),
            SimpleNamespace(model_type="deepseek_v41_text", num_nextn_predict_layers=0),
        ):
            with self.subTest(config=repr(config)):
                resolver = self._resolver(config)
                resolver.update_dspark_config(dspark=True)
                draft = resolver.model_config.dspark_config
                self.assertEqual(draft.num_draft_layers, 6)
                self.assertEqual(draft.dspark_block_size, 8)
                self.assertEqual(draft.aux_hidden_state_layer_ids, [1, 12, 24, 35, 47, 58])

    def test_explicit_cli_overrides_remain_effective(self):
        for config in (self._native_config(), SimpleNamespace(model_type="qwen3")):
            with self.subTest(config=repr(config)):
                resolver = self._resolver(config)
                resolver.update_dspark_config(dspark=True, num_draft_layers=4, dspark_block_size=4)
                draft = resolver.model_config.dspark_config
                self.assertEqual(draft.num_draft_layers, 4)
                self.assertEqual(draft.dspark_block_size, 4)
                self.assertEqual(draft.dspark_acceptance_length, 3)

    def test_explicit_draft_file_and_cli_priority_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.json"
            config_path.write_text(json.dumps({"num_hidden_layers": 2, "block_size": 4}), encoding="utf-8")
            for config in (self._native_config(), SimpleNamespace(model_type="qwen3")):
                resolver = self._resolver(config)
                resolver.update_dspark_config(dspark=True, draft_model_config_path=str(config_path))
                self.assertEqual(resolver.model_config.dspark_config.num_draft_layers, 2)
                self.assertEqual(resolver.model_config.dspark_config.dspark_block_size, 4)
                resolver.update_dspark_config(
                    dspark=True,
                    draft_model_config_path=str(config_path),
                    num_draft_layers=3,
                    dspark_block_size=6,
                )
                self.assertEqual(resolver.model_config.dspark_config.num_draft_layers, 3)
                self.assertEqual(resolver.model_config.dspark_config.dspark_block_size, 6)

    def test_resolved_checkpoint_defaults_build_native_draft(self):
        from tensor_cast.layers.deepseek_v41_dspark import DeepseekV41NativeDsparkDraft
        from tensor_cast.transformers.builtin_model.deepseek_v41 import (
            DeepseekV41Config,
        )

        checkpoint = Path(__file__).resolve().parents[2] / "assets/model_config/deepseek_v41_flash"
        config = DeepseekV41Config.from_pretrained(checkpoint)
        resolver = ConfigResolver(
            user_input=UserInputConfig(model_id=str(checkpoint), speculative_method="dspark", do_compile=True)
        )
        resolver.resolve()
        with torch.device("meta"):
            draft = DeepseekV41NativeDsparkDraft(config.get_text_config(), resolver.model_config.dspark_config)
        self.assertEqual(len(draft.layers), 3)
        self.assertEqual(draft.target_layer_ids, [37, 38, 39])
        self.assertEqual(draft.proposal_count, config.get_text_config().dspark_block_size)
        self.assertEqual(draft.layers[0].mlp.gate.top_k, 3)
        self.assertEqual(draft.layers[0].mlp.gate.weight.shape[0], 128)


@pytest.mark.parametrize(
    "attention_action",
    [
        QuantizeAttentionAction.HIF8,
        QuantizeAttentionAction.DISABLED,
        QuantizeAttentionAction.INT8,
        QuantizeAttentionAction.FP8,
    ],
)
def test_mimo_attention_quantization_support_boundary(attention_action):
    model_path = Path(__file__).resolve().parents[2] / "assets/model_config/mimo_v2_flash"
    resolver = ConfigResolver(
        user_input=UserInputConfig(
            model_id=str(model_path),
            quantize_linear_action=QuantizeLinearAction.HIF8,
            quantize_attention_action=attention_action,
        )
    )
    if attention_action == QuantizeAttentionAction.HIF8:
        with pytest.raises(ValueError, match="not supported for MiMo"):
            resolver.resolve()
    else:
        resolver.resolve()


class DeepseekV41AttentionQuantValidationTestCase(unittest.TestCase):
    def test_rejects_generic_attention_quantization(self):
        from tensor_cast.model_config import ModelConfig, QuantConfig

        resolver = object.__new__(ConfigResolver)
        resolver.user_input = UserInputConfig(
            quantize_attention_action=QuantizeAttentionAction.FP8,
        )
        resolver.model_config = ModelConfig(ParallelConfig(), QuantConfig())
        resolver.hf_config = MagicMock()
        resolver.hf_config.model_type = "deepseek_v41"
        resolver.update_hf_config = MagicMock()
        resolver.update_moe_config = MagicMock()
        resolver.update_mla_config = MagicMock()

        with self.assertRaisesRegex(ValueError, "does not support --quantize-attention-action"):
            resolver.resolve()

    def test_disabled_attention_quantization_is_allowed(self):
        from tensor_cast.model_config import ModelConfig, QuantConfig

        resolver = object.__new__(ConfigResolver)
        resolver.user_input = UserInputConfig(
            quantize_attention_action=QuantizeAttentionAction.DISABLED,
        )
        resolver.model_config = ModelConfig(ParallelConfig(), QuantConfig())
        resolver.hf_config = MagicMock()
        resolver.hf_config.model_type = "deepseek_v41"
        resolver.update_hf_config = MagicMock()
        resolver.update_moe_config = MagicMock()
        resolver.update_mla_config = MagicMock()
        resolver.update_mtp_config = MagicMock()
        resolver.update_parallel_config = MagicMock()
        resolver.validate_shared_expert_parallel_config = MagicMock()
        resolver.validate_projection_parallel_config = MagicMock()
        resolver.validate_moe_parallel_config = MagicMock()

        resolver.resolve()


class DeepseekV41SpeculativeEntryTestCase(unittest.TestCase):
    def _resolver(self, user_input):
        resolver = DsparkDefaultsTestCase._resolver(
            SimpleNamespace(
                model_type="deepseek_v41",
                get_text_config=DsparkDefaultsTestCase._native_config,
            )
        )
        resolver.user_input = user_input
        for name in (
            "update_hf_config",
            "update_moe_config",
            "update_mla_config",
            "update_mtp_config",
            "update_parallel_config",
            "validate_shared_expert_parallel_config",
            "validate_projection_parallel_config",
            "validate_moe_parallel_config",
        ):
            setattr(resolver, name, MagicMock())
        return resolver

    def test_rejects_generic_mtp_and_dflash_at_resolve_entry(self):
        for options, message in (
            ({"num_mtp_tokens": 2}, "generic MTP"),
            ({"speculative_method": "dflash"}, "generic DFlash"),
        ):
            with self.subTest(options=repr(options)):
                resolver = self._resolver(UserInputConfig(**options))
                with self.assertRaisesRegex(ValueError, message):
                    resolver.resolve()

    def test_native_decode_defaults_and_explicit_token_priority(self):
        for explicit, expected_tokens in ((False, 5), (True, 2)):
            with self.subTest(explicit=explicit):
                user = UserInputConfig(
                    speculative_method="dspark",
                    decode=True,
                    num_speculative_tokens=2,
                    num_speculative_tokens_explicit=explicit,
                    query_len=3,
                )
                resolver = self._resolver(user)
                config = resolver.resolve()
                self.assertEqual(user.num_speculative_tokens, expected_tokens)
                self.assertEqual(user.query_len, expected_tokens + 1)
                self.assertEqual(config.dspark_config.dspark_block_size, expected_tokens + 1)
                self.assertEqual(config.dspark_config.num_draft_layers, 3)


class CapabilitySpeculativeEntryTestCase(unittest.TestCase):
    def _resolver(self, model_type, user_input):
        resolver = DsparkDefaultsTestCase._resolver(
            SimpleNamespace(
                model_type=model_type,
                get_text_config=DsparkDefaultsTestCase._native_config,
            )
        )
        resolver.user_input = user_input
        for name in (
            "update_hf_config",
            "update_moe_config",
            "update_mla_config",
            "update_mtp_config",
            "update_parallel_config",
            "validate_moe_parallel_config",
        ):
            setattr(resolver, name, MagicMock())
        return resolver

    def test_declared_false_capabilities_reject_without_model_type_branch(self):
        from tensor_cast.model_capabilities import SPECULATIVE_DFLASH, SPECULATIVE_MTP

        capabilities = {SPECULATIVE_MTP: False, SPECULATIVE_DFLASH: False}
        profile = SimpleNamespace(support=capabilities.get)
        with patch(
            "tensor_cast.transformers.custom_model_registry.get_model_profile",
            return_value=profile,
        ):
            for options, pattern in (
                ({"num_mtp_tokens": 2}, "generic MTP"),
                ({"speculative_method": "dflash"}, "generic DFlash"),
            ):
                with self.subTest(options=repr(options)):
                    resolver = self._resolver("synthetic_capability_model", UserInputConfig(**options))
                    with self.assertRaisesRegex(ValueError, pattern):
                        resolver.resolve()

    def test_undeclared_capability_allows_the_option(self):
        profile = SimpleNamespace(support=lambda feature: None)
        with patch(
            "tensor_cast.transformers.custom_model_registry.get_model_profile",
            return_value=profile,
        ):
            resolver = self._resolver("synthetic_undeclared_model", UserInputConfig(num_mtp_tokens=2))
            resolver.resolve()


def test_update_mtp_config_uses_profile_and_native_physical_layers():
    """MTP rollout depth stays independent from the checkpoint's block count.

    Scenario: GLM-5.3 requests five speculative tokens while the checkpoint
    declares one physical nextn layer. The profile supplies the MTP block type,
    attention layout and shared target LM head; the native
    ``num_nextn_predict_layers`` caps physical blocks at one while
    ``speculative_token_count`` remains five.
    """
    import tensor_cast.transformers.builtin_model.glm5_next  # noqa: F401

    resolver = object.__new__(ConfigResolver)
    resolver.hf_config = SimpleNamespace(model_type="glm5_next", num_nextn_predict_layers=1)
    resolver.model_config = SimpleNamespace(mtp_config=None)
    resolver.update_mtp_config(num_mtp_tokens=5)

    mtp = resolver.model_config.mtp_config
    assert mtp.mtp_block_module_name == "Glm5NextTextDecoderLayer"
    assert mtp.mtp_attention_layer_type == "deepseek_sparse_attention"
    assert mtp.share_target_lm_head is True
    assert mtp.num_mtp_layers == 1
    assert mtp.num_speculative_tokens == 5
    assert mtp.speculative_token_count == 5


def test_update_mtp_config_reads_nested_native_layers_and_keeps_fallback():
    """Native MTP depth is GLM5Next-only; nested configs and fallback behave.

    Scenario: GLM5Next reads ``num_nextn_predict_layers`` from a nested
    text_config, skipping a non-positive nested value in favor of the root.
    An unrelated model type with the same native field must keep the requested
    rollout depth as its physical block count so other model families are not
    affected by the GLM5Next native-block correction.
    """
    import tensor_cast.transformers.builtin_model.glm5_next  # noqa: F401
    from tensor_cast.core.config_resolver import _resolve_effective_mtp_layers

    nested_glm5 = SimpleNamespace(
        model_type="glm5_next",
        text_config=SimpleNamespace(num_nextn_predict_layers=2),
    )
    resolver = object.__new__(ConfigResolver)
    resolver.hf_config = nested_glm5
    resolver.model_config = SimpleNamespace(mtp_config=None)
    resolver.update_mtp_config(num_mtp_tokens=5)
    assert resolver.model_config.mtp_config.num_mtp_layers == 2
    assert resolver.model_config.mtp_config.num_speculative_tokens == 5

    resolver.hf_config = SimpleNamespace(
        model_type="glm5_next",
        text_config=SimpleNamespace(num_nextn_predict_layers=0),
        num_nextn_predict_layers=3,
    )
    resolver.model_config = SimpleNamespace(mtp_config=None)
    resolver.update_mtp_config(num_mtp_tokens=5)
    assert resolver.model_config.mtp_config.num_mtp_layers == 3

    unrelated = SimpleNamespace(
        model_type="custom_mtp_model",
        num_nextn_predict_layers=3,
    )
    resolver.hf_config = unrelated
    resolver.model_config = SimpleNamespace(mtp_config=None)
    resolver.update_mtp_config(num_mtp_tokens=5)
    mtp = resolver.model_config.mtp_config
    assert mtp.num_mtp_layers == 5
    assert mtp.num_speculative_tokens == 5
    assert mtp.mtp_block_module_name is None
    assert mtp.mtp_attention_layer_type is None
    assert mtp.share_target_lm_head is False
    assert _resolve_effective_mtp_layers(nested_glm5, "glm5_next", 5) == 2
    assert _resolve_effective_mtp_layers(unrelated, "custom_mtp_model", 5) == 5
    assert _resolve_effective_mtp_layers(nested_glm5, "glm5_next", 0) == 0


def test_config_resolver_quant_description_uses_physical_mtp_layers(monkeypatch):
    """Quantization config must be filtered by resolved physical MTP layers.

    Scenario: a GLM5Next checkpoint declares three physical nextn layers while
    the user requests one MTP token. ConfigResolver finishes resolving the
    physical count before building quantization overrides, so ``mtp.0`` to
    ``mtp.2`` descriptions survive instead of being dropped at the one-token
    rollout. An unrelated model type with the same native field keeps the
    requested rollout depth and filters at one token.
    """
    import tensor_cast.transformers.builtin_model.glm5_next  # noqa: F401
    from tensor_cast.core import config_resolver as config_resolver_module

    class FakeLoader:
        model_type = "glm5_next"
        is_transformers_natively_supported = True

        def load_config(self, model_id, **kwargs):
            del model_id, kwargs
            return SimpleNamespace(
                model_type=self.model_type,
                num_nextn_predict_layers=3,
                torch_dtype="bfloat16",
            )

    monkeypatch.setattr(config_resolver_module, "AutoModelConfigLoader", lambda: FakeLoader())
    user = UserInputConfig(
        model_id="fake-glm5-mtp-model",
        device="TEST_DEVICE",
        num_mtp_tokens=1,
        num_queries=1,
        query_len=4,
        quantization_overrides={f"mtp.{index}.self_attn.q_a_proj.weight": "W8A8_DYNAMIC" for index in range(4)},
        quantization_is_description=True,
    )
    resolver = ConfigResolver(user_input=user)
    assert list(resolver.model_config.quant_config.linear_overrides) == [
        "mtp.0.self_attn.q_a_proj",
        "mtp.1.self_attn.q_a_proj",
        "mtp.2.self_attn.q_a_proj",
    ]

    FakeLoader.model_type = "custom_mtp_model"
    other = ConfigResolver(user_input=user)
    assert list(other.model_config.quant_config.linear_overrides) == ["mtp.0.self_attn.q_a_proj"]


if __name__ == "__main__":
    unittest.main()
