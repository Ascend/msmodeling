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

"""Tests for CLI validators integration (RFC §3.7 / gap #2.1).

parse_module_args() calls spec.validators after parse_args(). A failing
validator exits via parser.error() (stderr message + exit code 2, matching
argparse's built-in error style).
"""

from __future__ import annotations

import sys
import types
from unittest.mock import patch

import pytest

from cli.registry import validators as V
from cli.registry.argparse_adapter import build_argparser, parse_module_args
from cli.registry.modules import get_spec
from cli.spec_cli import make_enum_type
from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
from tests.helpers.cli_runner import run_cli_main


# ── Validator fires on invalid args ──────────────────────────────────


class TestValidatorIntegration:
    """Each sim module's cross-field validators are invoked by parse_module_args."""

    def _parse(self, module_id: str, argv: list[str]):
        """Run parse_module_args with given argv, capture SystemExit."""
        spec = get_spec(module_id)
        parser = build_argparser(spec)
        with patch.object(sys, "argv", ["prog", *argv]):
            # parse_module_args calls parser.error() → SystemExit(2) on failure
            return parse_module_args(spec, parser)

    @pytest.mark.parametrize("moe_tp", [None, 1])
    def test_text_generate_pipeline_stage_local_moe(self, moe_tp):
        argv = [
            "--model-id",
            "MiniMaxAI/MiniMax-M3.1-Flash",
            "--num-devices",
            "64",
            "--tp-size",
            "4",
            "--dp-size",
            "4",
            "--pp-size",
            "4",
            "--ep-size",
            "16",
            "--moe-dp-size",
            "1",
            "--num-queries",
            "2",
            "--query-length",
            "131072",
        ]
        if moe_tp is not None:
            argv.extend(["--moe-tp-size", str(moe_tp)])
        assert self._parse("text_generate", argv).pp_size == 4

    @pytest.mark.parametrize("component", ["o-proj", "mlp", "lmhead"])
    @pytest.mark.parametrize("explicit_tp", [False, True])
    def test_text_generate_component_dp_accounts_for_pcp(self, component, explicit_tp, capsys):
        argv = [
            "--model-id",
            "Qwen/Qwen3-0.6B",
            "--num-devices",
            "16",
            "--tp-size",
            "2",
            "--pp-size",
            "2",
            "--pcp-size",
            "2",
            "--dcp-size",
            "2",
            "--num-queries",
            "2",
            "--query-length",
            "16",
        ]
        if explicit_tp:
            argv += [f"--{component}-tp-size", "2"]
        dp_option = f"--{component}-dp-size"
        ns = self._parse("text_generate", [*argv, dp_option, "2"])
        assert getattr(ns, f"{component.replace('-', '_')}_dp_size") == 2
        with pytest.raises(SystemExit) as error:
            self._parse("text_generate", [*argv, dp_option, "4"])
        assert error.value.code == 2
        assert dp_option.removeprefix("--") in capsys.readouterr().err

    def test_moe_global_group_cannot_span_pipeline_stages(self):
        assert (
            V.moe_product_eq_num_devices(
                {
                    "num-devices": 64,
                    "pp-size": 4,
                    "ep-size": 16,
                    "moe-tp-size": 4,
                }
            )
            is not None
        )

    def test_moe_pipeline_requires_divisible_device_count(self):
        assert V.moe_product_eq_num_devices({"num-devices": 63, "pp-size": 4}) is not None

    @pytest.mark.parametrize(
        "external_options",
        [
            {"host-external-shared-experts": True},
            {"enable-external-shared-experts": True},
        ],
    )
    def test_shared_expert_local_tp_rejects_external_shared_experts(self, external_options):
        params = {"shared-expert-tp-size": 2, **external_options}
        assert V.shared_expert_mutex(params) == "Shared expert local TP is incompatible with external shared experts"

    def test_shared_expert_tp_size_one_allows_external_shared_experts(self):
        assert V.shared_expert_mutex({"shared-expert-tp-size": 1, "host-external-shared-experts": True}) is None

    def test_text_generate_tp_product_mismatch(self, capsys):
        """tg: tp_size × dp_size × pp_size != num_devices → validator error."""
        with pytest.raises(SystemExit) as exc_info:
            self._parse(
                "text_generate",
                [
                    "--model-id",
                    "Qwen/Qwen3-32B",
                    "--tp-size",
                    "3",
                    "--num-devices",
                    "8",
                    "--num-queries",
                    "1",
                    "--query-length",
                    "128",
                ],
            )
        assert exc_info.value.code == 2
        captured = capsys.readouterr()
        assert "tp_size" in captured.err
        assert "num_devices" in captured.err

    def test_text_generate_valid_args_pass(self):
        """tg: valid args → parse_module_args returns Namespace (no exit)."""
        ns = self._parse(
            "text_generate",
            [
                "--model-id",
                "Qwen/Qwen3-32B",
                "--tp-size",
                "8",
                "--num-devices",
                "8",
                "--num-queries",
                "1",
                "--query-length",
                "128",
            ],
        )
        assert ns.tp_size == 8
        assert ns.num_devices == 8

    @pytest.mark.parametrize(
        ("flag", "message"),
        [
            ("--enable-redundant-experts", "enable_redundant_experts requires ep_size > 1"),
            ("--enable-external-shared-experts", "enable_external_shared_experts requires ep_size > 1"),
        ],
    )
    def test_text_generate_expert_placement_flags_require_ep(self, flag, message, capsys):
        """tg: redundant/external expert flags are rejected at parse time for EP=1.

        The model builder has no EP=1 layout for them and used to fail with a
        bare AssertionError after model construction started.
        """
        with pytest.raises(SystemExit) as exc_info:
            self._parse(
                "text_generate",
                [
                    "--model-id",
                    "Qwen/Qwen3-30B-A3B",
                    "--num-queries",
                    "1",
                    "--query-length",
                    "128",
                    flag,
                ],
            )
        assert exc_info.value.code == 2
        assert message in capsys.readouterr().err

    def test_text_generate_redundant_experts_with_ep_passes(self):
        """tg: EP>1 keeps the documented redundant-experts layout accepted."""
        ns = self._parse(
            "text_generate",
            [
                "--model-id",
                "Qwen/Qwen3-30B-A3B",
                "--num-devices",
                "2",
                "--ep-size",
                "2",
                "--num-queries",
                "1",
                "--query-length",
                "128",
                "--enable-redundant-experts",
            ],
        )
        assert ns.enable_redundant_experts is True

    def test_throughput_optimizer_parallel_combo(self, capsys):
        """to: invalid parallel combo → validator error."""
        # throughput_optimizer's validators include a parallel combo check.
        # We trigger it by setting inconsistent sizes.
        with pytest.raises(SystemExit) as exc_info:
            self._parse(
                "throughput_optimizer",
                [
                    "--model-id",
                    "Qwen/Qwen3-32B",
                    "--tp-sizes",
                    "3",
                    "--num-devices",
                    "8",
                    "--input-length",
                    "128",
                    "--output-length",
                    "128",
                    "--max-batched-tokens",
                    "256",
                ],
            )
        assert exc_info.value.code == 2
        captured = capsys.readouterr()
        # The error should mention parallel-related fields
        assert len(captured.err) > 0

    @pytest.mark.parametrize(
        ("parallel_args", "num_devices", "ulysses_size", "cfg_parallel"),
        [
            ([], 1, 1, False),
            (["--num-devices", "2", "--ulysses-size", "2"], 2, 2, False),
            (
                ["--num-devices", "4", "--ulysses-size", "2", "--use-cfg", "--cfg-parallel"],
                4,
                2,
                True,
            ),
        ],
    )
    def test_video_generate_valid_parallel_contract(self, parallel_args, num_devices, ulysses_size, cfg_parallel):
        """vi: non-CFG uses N=U; CFG-parallel uses N=2U and requires CFG."""
        ns = self._parse(
            "video_generate",
            [
                "--model-id",
                "test-model",
                "--batch-size",
                "1",
                "--seq-len",
                "16",
                "--frame-num",
                "1",
                "--sample-step",
                "1",
                *parallel_args,
            ],
        )
        assert ns.num_devices == num_devices
        assert ns.ulysses_size == ulysses_size
        assert ns.cfg_parallel is cfg_parallel

    @pytest.mark.parametrize(
        ("parallel_args", "error"),
        [
            (
                ["--num-devices", "2", "--ulysses-size", "1"],
                "num-devices (2) must equal ulysses-size (1)",
            ),
            (
                ["--num-devices", "2", "--ulysses-size", "2", "--use-cfg", "--cfg-parallel"],
                "num-devices (2) must equal 2 * ulysses-size (2) = 4",
            ),
            (
                ["--num-devices", "2", "--ulysses-size", "1", "--cfg-parallel"],
                "cfg-parallel requires use-cfg to be enabled",
            ),
        ],
    )
    def test_video_generate_invalid_parallel_contract_rejected_during_parse(self, parallel_args, error, capsys):
        """vi: invalid parallel combinations fail registry parsing before inference."""
        with pytest.raises(SystemExit) as exc_info:
            self._parse(
                "video_generate",
                [
                    "--model-id",
                    "test-model",
                    "--batch-size",
                    "1",
                    "--seq-len",
                    "16",
                    *parallel_args,
                ],
            )
        assert exc_info.value.code == 2
        assert error in capsys.readouterr().err

    def test_image_generate_no_validators(self):
        """ig: no validators defined → parse_module_args returns Namespace."""
        # image_generate has validators=[] (empty), so no cross-field check fires.
        ns = self._parse(
            "image_generate",
            [
                "--model-id",
                "test-model",
                "--batch-size",
                "1",
                "--output-image-size",
                "256",
                "256",
                "--text-seq-len",
                "16",
            ],
        )
        assert ns.model_id == "test-model"


# ── effective_len_ge1 rounding parity (issue #496) ───────────────────


class TestEffectiveLenGe1:
    """effective_len_ge1 matches UserInputConfig.get_request_info rounding.

    Formula: length - floor(length × rate) ≥ 1 — the cached prefix is floored
    first, then subtracted; decode phase ignores the hit rate (mirrors
    get_effective_prefix_cache_hit_rate). Regression for issue #496: the old
    int(length × (1 - rate)) truncated the remaining fraction and wrongly
    rejected single-token queries at hit rate 0.5.
    """

    _ISSUE_BASE_ARGS = [
        "--model-id",
        "tests/assets/model_config/qwen3_dense_0_6b",
        "--device",
        "TEST_DEVICE",
        "--num-devices",
        "1",
        "--num-queries",
        "1",
        "--query-length",
        "1",
        "--context-length",
        "128",
    ]

    def _parse(self, module_id: str, argv: list[str]):
        """Run parse_module_args with given argv, capture SystemExit."""
        spec = get_spec(module_id)
        parser = build_argparser(spec)
        with patch.object(sys, "argv", ["prog", *argv]):
            return parse_module_args(spec, parser)

    # -- unit level: effective_len_ge1 (text_generate) --

    @pytest.mark.parametrize(
        ("length", "rate"),
        [
            (1, 0.0),
            (1, 0.5),  # issue #496: int(1 × 0.5) == 0 rejected this before
            (1, 0.9),
            (2, 0.6),
            (10, 0.91),  # issue #496: high hit rate on a short length
            (128, 0.99),
        ],
    )
    def test_prefill_boundaries_pass(self, length, rate):
        """length - floor(length × rate) ≥ 1 holds for any rate < 1."""
        params = {"query-length": length, "prefix-cache-hit-rate": rate}
        assert V.effective_len_ge1(params) is None

    @pytest.mark.parametrize("length", [1, 2, 128])
    def test_prefill_rate_one_rejected(self, length):
        """Rate 1 caches every token → effective length 0 → rejected."""
        params = {"query-length": length, "prefix-cache-hit-rate": 1.0}
        msg = V.effective_len_ge1(params)
        assert msg is not None
        assert "effective length must be ≥ 1" in msg

    @pytest.mark.parametrize("rate", [0.5, 1.0])
    def test_decode_ignores_rate(self, rate):
        """Decode phase ignores the hit rate entirely."""
        params = {"query-length": 1, "prefix-cache-hit-rate": rate, "decode": True}
        assert V.effective_len_ge1(params) is None

    @pytest.mark.parametrize("decode", [None, False])
    def test_prefill_phase_still_applies_rate(self, decode):
        """Without an explicit decode flag the rate applies (default prefill)."""
        params = {"query-length": 1, "prefix-cache-hit-rate": 1.0, "decode": decode}
        assert V.effective_len_ge1(params) is not None

    def test_missing_or_zero_length_skipped(self):
        """No/zero length (throughput-less context) skips the check."""
        assert V.effective_len_ge1({"prefix-cache-hit-rate": 0.5}) is None
        assert V.effective_len_ge1({"query-length": 0, "prefix-cache-hit-rate": 0.5}) is None

    def test_missing_rate_defaults_to_zero(self):
        assert V.effective_len_ge1({"query-length": 1}) is None

    # -- unit level: effective_len_ge1_to (throughput) --

    @pytest.mark.parametrize(
        ("length", "rate"),
        [
            (1, 0.5),
            (2, 0.6),
            (10, 0.91),
        ],
    )
    def test_throughput_boundaries_pass(self, length, rate):
        """Same rounding as OptimizerData.get_effective_input_length."""
        params = {"input-length": length, "prefix-cache-hit-rate": rate}
        assert V.effective_len_ge1_to(params) is None

    def test_throughput_rate_one_rejected(self):
        params = {"input-length": 1, "prefix-cache-hit-rate": 1.0}
        msg = V.effective_len_ge1_to(params)
        assert msg is not None
        assert "effective input length must be ≥ 1" in msg

    def test_throughput_yaml_path_skipped(self):
        """input-length may be a YAML distribution path; the check is skipped."""
        params = {"input-length": "length_dist.yaml", "prefix-cache-hit-rate": 0.5}
        assert V.effective_len_ge1_to(params) is None

    # -- CLI level: the four issue #496 commands parse successfully --

    @pytest.mark.parametrize("rate", ["0", "0.5"])
    @pytest.mark.parametrize("phase_flag", ["--prefill", "--decode"])
    def test_issue_496_commands_parse(self, phase_flag, rate):
        """Issue #496 repro matrix: query-length 1 × both phases × rate {0, 0.5}."""
        ns = self._parse(
            "text_generate",
            [
                *self._ISSUE_BASE_ARGS,
                phase_flag,
                "--prefix-cache-hit-rate",
                rate,
            ],
        )
        assert ns.query_length == 1

    def test_issue_496_rate_one_still_rejected(self, capsys):
        """Rate 1 stays invalid: the param declares exclusive_max=1."""
        with pytest.raises(SystemExit) as exc_info:
            self._parse(
                "text_generate",
                [*self._ISSUE_BASE_ARGS, "--prefill", "--prefix-cache-hit-rate", "1"],
            )
        assert exc_info.value.code == 2
        assert "must be < 1" in capsys.readouterr().err


# ── Validator contract ───────────────────────────────────────────────


class TestValidatorContract:
    """Validators follow the contract: fn(dict) → None(pass) | str(fail)."""

    def test_all_module_validators_callable(self):
        """Every module's spec.validators entries are callable."""
        for module_id in ["text_generate", "video_generate", "throughput_optimizer", "image_generate"]:
            spec = get_spec(module_id)
            for v in spec.validators:
                assert callable(v.fn), f"{module_id}.{v.name}.fn is not callable"
                assert isinstance(v.name, str), f"{module_id} validator name is not str"

    def test_validator_fn_accepts_kebab_keys(self):
        """Validator fn accepts a dict keyed by kebab-case Param.name.

        wants_provided=True validators additionally receive the explicitly-
        provided field set (empty here — nothing explicitly passed).
        """
        spec = get_spec("text_generate")
        # Build a valid params dict (all None should be accepted by validators
        # that check "if not value: return None")
        params = {p.name: None for p in spec.fields}
        for v in spec.validators:
            result = v.fn(params, set()) if v.wants_provided else v.fn(params)
            assert result is None or isinstance(result, str), (
                f"{v.name}.fn() returned {type(result)}, expected None|str"
            )


# ── video_generate: block_sparse_attention × attention quantization ────


class TestBlockSparseAttentionRejectsQuantization:
    """block_sparse_attention backend rejects non-DISABLED attention quantization
    (registry single source of truth; the engine-level guard in
    tensor_cast/diffusers/diffusers_attention.py:use_custom_sdpa backstops
    direct Python callers).
    """

    @staticmethod
    def _fn(params):
        from cli.registry.validators import block_sparse_attention_rejects_attention_quantization

        return block_sparse_attention_rejects_attention_quantization(params)

    def test_block_sparse_with_fp8_rejected(self):
        msg = self._fn({"attention-backend": "block_sparse_attention", "quantize-attention-action": "FP8"})
        assert msg is not None and "DISABLED" in msg

    def test_block_sparse_with_disabled_passes(self):
        assert (
            self._fn({"attention-backend": "block_sparse_attention", "quantize-attention-action": "DISABLED"}) is None
        )

    def test_dense_with_quantization_passes(self):
        assert self._fn({"attention-backend": "dense", "quantize-attention-action": "HIF8"}) is None

    def test_kebab_spelling_normalized(self):
        msg = self._fn({"attention-backend": "block-sparse-attention", "quantize-attention-action": "INT8"})
        assert msg is not None

    def test_enum_members_accepted(self):
        from tensor_cast.core.quantization.datatypes import QuantizeAttentionAction
        from tensor_cast.model_config import AttentionBackend

        msg = self._fn(
            {
                "attention-backend": AttentionBackend.block_sparse_attention,
                "quantize-attention-action": QuantizeAttentionAction.FP8,
            }
        )
        assert msg is not None

    def test_missing_values_pass(self):
        assert self._fn({}) is None
        assert self._fn({"attention-backend": None, "quantize-attention-action": None}) is None

    def test_spec_wires_validator(self):
        spec = get_spec("video_generate")
        assert "blockSparseAttentionRejectsAttentionQuantization" in [v.name for v in spec.validators]


# ── video_generate: minimum spatial size ──────────────────────────────


class TestMinSpatialSize:
    """height/width latent grid must be at least one transformer spatial patch."""

    @staticmethod
    def _config(overrides=None):
        model_config = {
            "_class_name": "WanTransformer3DModel",
            "patch_size": [1, 2, 2],
        }
        model_config.update(overrides or {})
        transformer_config = types.SimpleNamespace(model_config=model_config)
        return types.SimpleNamespace(transformer_config=transformer_config)

    def test_below_patch_rejected(self):
        config = self._config()
        msg = V.validate_min_spatial_size({"height": 15, "width": 15, "model_config": config}, set())
        assert msg is not None
        assert "smaller than the transformer spatial patch" in msg
        assert "--height must be >= 16" in msg
        assert "--width must be >= 16" in msg

    def test_at_patch_passes(self):
        config = self._config()
        assert V.validate_min_spatial_size({"height": 16, "width": 16, "model_config": config}, set()) is None

    def test_hunyuan_int_patch_rejected(self):
        config = self._config({"_class_name": "HunyuanVideoTransformer3DModel", "patch_size": 2})
        msg = V.validate_min_spatial_size({"height": 15, "width": 16, "model_config": config}, set())
        assert msg is not None and "--height must be >= 16" in msg
        assert V.validate_min_spatial_size({"height": 16, "width": 16, "model_config": config}, set()) is None

    def test_missing_model_config_skipped_without_network(self):
        """Plain CLI parse / Web UI params have no loaded model_config → safe no-op."""
        assert V.validate_min_spatial_size({"height": 1, "width": 1}, set()) is None
        assert V.validate_min_spatial_size({"height": 1, "width": 1, "model_config": None}, set()) is None

    def test_spatial_patch_single_element_sequence_and_int(self):
        from cli.registry.validators import _transformer_spatial_patch

        assert _transformer_spatial_patch((2,)) == (2, 2)
        assert _transformer_spatial_patch([2]) == (2, 2)
        assert _transformer_spatial_patch(2) == (2, 2)

    def test_extract_transformer_model_config_branches(self):
        from cli.registry.validators import _extract_transformer_model_config

        model_cfg = {"_class_name": "WanTransformer3DModel", "patch_size": [1, 2, 2]}

        # dict wrapper, transformer_config dict without nested model_config
        assert _extract_transformer_model_config({"transformer_config": model_cfg}) == model_cfg
        # dict wrapper, transformer_config dict with nested model_config
        assert _extract_transformer_model_config({"transformer_config": {"model_config": model_cfg}}) == model_cfg
        # dict wrapper, nested model_config is not a dict
        assert _extract_transformer_model_config({"transformer_config": {"model_config": 123}}) is None
        # dict wrapper, transformer_config object
        tc_obj = types.SimpleNamespace(model_config=model_cfg)
        assert _extract_transformer_model_config({"transformer_config": tc_obj}) == model_cfg
        assert _extract_transformer_model_config({"transformer_config": types.SimpleNamespace()}) is None
        assert (
            _extract_transformer_model_config({"transformer_config": types.SimpleNamespace(model_config="bad")}) is None
        )
        # bare transformer config dict
        assert _extract_transformer_model_config(model_cfg) == model_cfg
        # runtime-like object with transformer_config object
        runtime_obj = types.SimpleNamespace(transformer_config=types.SimpleNamespace(model_config=model_cfg))
        assert _extract_transformer_model_config(runtime_obj) == model_cfg
        assert (
            _extract_transformer_model_config(types.SimpleNamespace(transformer_config=types.SimpleNamespace())) is None
        )
        assert (
            _extract_transformer_model_config(
                types.SimpleNamespace(transformer_config=types.SimpleNamespace(model_config="bad"))
            )
            is None
        )
        # runtime-like object with dict transformer_config
        assert _extract_transformer_model_config(types.SimpleNamespace(transformer_config=model_cfg)) == model_cfg
        assert (
            _extract_transformer_model_config(types.SimpleNamespace(transformer_config={"model_config": model_cfg}))
            == model_cfg
        )
        assert (
            _extract_transformer_model_config(types.SimpleNamespace(transformer_config={"model_config": "bad"})) is None
        )
        # object missing transformer_config
        assert _extract_transformer_model_config(types.SimpleNamespace()) is None

    def test_height_or_width_none_skipped(self):
        config = self._config()
        assert V.validate_min_spatial_size({"height": None, "width": 16, "model_config": config}, set()) is None
        assert V.validate_min_spatial_size({"height": 16, "width": None, "model_config": config}, set()) is None

    def test_non_integer_height_or_width_skipped(self):
        config = self._config()
        assert V.validate_min_spatial_size({"height": "bad", "width": 16, "model_config": config}, set()) is None
        assert V.validate_min_spatial_size({"height": 16, "width": "bad", "model_config": config}, set()) is None
        assert V.validate_min_spatial_size({"height": [16], "width": 16, "model_config": config}, set()) is None

    def test_bare_dict_config_with_single_element_patch(self):
        config = {"_class_name": "WanTransformer3DModel", "patch_size": (2,)}
        msg = V.validate_min_spatial_size({"height": 15, "width": 16, "model_config": config}, set())
        assert msg is not None and "--height must be >= 16" in msg

    def test_spec_wires_validator(self):
        spec = get_spec("video_generate")
        assert "minSpatialSize" in [v.name for v in spec.validators]


# ── Capacity planning: derived --num-devices ─────────────────────────


class TestTargetQpsNumDevicesSemantics:
    """--target-qps turns --num-devices into a derived value.

    The Param default is 1, so "explicitly 1" and "not passed" are only
    distinguishable through the parser's provided set.
    """

    def test_auto_mode_clears_num_devices(self):
        from cli.registry.validators import target_qps_num_devices_semantics

        params = {"target-qps": 1000.0, "num-devices": 1}
        assert target_qps_num_devices_semantics(params, {"target-qps"}) is None
        assert params["num-devices"] is None

    def test_explicit_num_devices_is_preserved(self):
        from cli.registry.validators import target_qps_num_devices_semantics

        params = {"target-qps": 1000.0, "num-devices": 1}
        assert target_qps_num_devices_semantics(params, {"target-qps", "num-devices"}) is None
        assert params["num-devices"] == 1

    def test_without_target_qps_num_devices_is_untouched(self):
        from cli.registry.validators import target_qps_num_devices_semantics

        params = {"target-qps": None, "num-devices": 1}
        assert target_qps_num_devices_semantics(params, set()) is None
        assert params["num-devices"] == 1

    def test_validator_is_declared_before_parallel_combo_check(self):
        """The cleared value must reach validParallelCombo, which reads params."""
        spec = get_spec("throughput_optimizer")
        names = [v.name for v in spec.validators]
        assert names.index("targetQpsNumDevicesSemantics") < names.index("validParallelCombo")

    def test_auto_mode_clears_num_devices_through_the_parser(self):
        spec = get_spec("throughput_optimizer")
        parser = build_argparser(spec)
        argv = [
            "--model-id",
            "Qwen/Qwen3-32B",
            "--input-length",
            "1024",
            "--output-length",
            "512",
            "--target-qps",
            "1000",
            "--tp-sizes",
            "8",
        ]
        with patch.object(sys, "argv", ["prog", *argv]):
            args = parse_module_args(spec, parser)
        # Cleared so CapacityPlanner derives the budget range from comm_grid, and
        # --tp-sizes is no longer rejected against the placeholder value of 1.
        assert args.num_devices is None
        assert args.tp_sizes == [8]


class TestValidatorAdjustmentWriteBack:
    """Validator param adjustments are applied back, conservatively."""

    def test_changed_value_is_written_back(self):
        from types import SimpleNamespace

        from cli.registry.argparse_adapter import _apply_validator_adjustments

        field = SimpleNamespace(name="num-devices", dest_name="num_devices")
        spec = SimpleNamespace(fields=[field])
        args = SimpleNamespace(num_devices=1)
        _apply_validator_adjustments(args, spec, {"num-devices": None})
        assert args.num_devices is None

    def test_unchanged_value_leaves_namespace_untouched(self):
        from types import SimpleNamespace

        from cli.registry.argparse_adapter import _apply_validator_adjustments

        field = SimpleNamespace(name="num-devices", dest_name="num_devices")
        spec = SimpleNamespace(fields=[field])
        args = SimpleNamespace(num_devices=8)
        _apply_validator_adjustments(args, spec, {"num-devices": 8})
        assert args.num_devices == 8

    def test_absent_namespace_attribute_is_not_created(self):
        """argparse.SUPPRESS off-flags must not be resurrected as None."""
        from types import SimpleNamespace

        from cli.registry.argparse_adapter import _apply_validator_adjustments

        field = SimpleNamespace(name="no-foo", dest_name="no_foo")
        spec = SimpleNamespace(fields=[field])
        args = SimpleNamespace()
        _apply_validator_adjustments(args, spec, {"no-foo": None})
        assert not hasattr(args, "no_foo")

    def test_param_missing_from_params_is_skipped(self):
        from types import SimpleNamespace

        from cli.registry.argparse_adapter import _apply_validator_adjustments

        field = SimpleNamespace(name="num-devices", dest_name="num_devices")
        spec = SimpleNamespace(fields=[field])
        args = SimpleNamespace(num_devices=1)
        _apply_validator_adjustments(args, spec, {})
        assert args.num_devices == 1


# ── Help snapshots unaffected ────────────────────────────────────────


class TestHelpUnaffected:
    """Validator integration doesn't change --help output."""

    @pytest.mark.parametrize("module_id", ["text_generate", "throughput_optimizer", "video_generate"])
    def test_help_still_works(self, module_id):
        """--help exits 0 and includes expected sections."""
        from cli.inference import text_generate, video_generate, throughput_optimizer

        main_map = {
            "text_generate": text_generate.main,
            "video_generate": video_generate.main,
            "throughput_optimizer": throughput_optimizer.main,
        }
        result = run_cli_main(main_map[module_id], ["--help"], prog="msmodeling")
        assert result.returncode == 0
        assert "usage:" in result.stdout.lower()

    @pytest.mark.parametrize("module_id", ["text_generate", "throughput_optimizer"])
    def test_moe_threshold_help_describes_dispatch_domains(self, module_id):
        parser = build_argparser(get_spec(module_id))
        action = next(a for a in parser._actions if "--moe-allgather-token-threshold" in a.option_strings)
        assert action.default == 0
        summary = action.help.partition(". ")[0]
        assert "MoE dispatch/combine" in summary
        assert "Bailing" not in summary
        assert "EP > 1" in summary
        assert "copied-input" in action.help
        assert "full token count" in action.help
        assert "other layouts" in action.help
        assert "per-rank" in action.help
        assert "AllGather" in action.help
        assert "Quantized dispatch is unaffected" in action.help
        assert "0 disables threshold-based switching" in action.help


@pytest.mark.parametrize("prefix", ["o-proj", "mlp", "lmhead"])
@pytest.mark.parametrize("dp", [None, 1])
def test_per_layer_parallelism_uses_pipeline_stage_devices(prefix, dp):
    params = {"num-devices": 16, "pp-size": 4, prefix + "-tp-size": 4, prefix + "-dp-size": dp}
    assert V.per_layer_product_eq_num_devices(params) is None
    params[prefix + "-dp-size"] = 4
    assert V.per_layer_product_eq_num_devices(params) is not None


def test_per_layer_pipeline_requires_divisible_device_count():
    assert V.per_layer_product_eq_num_devices({"num-devices": 15, "pp-size": 4}) is not None


@pytest.mark.parametrize("module_id", ["text_generate", "throughput_optimizer", "image_generate", "video_generate"])
@pytest.mark.parametrize("action", ["FP8", "W4A4_MXFP", "W8A8_MXFP", "W4A8_MXFP"])
def test_linear_quant_mma_rejects_unsupported_device_before_execution(module_id, action, capsys):
    from tensor_cast.device import ATLAS_800

    spec = get_spec(module_id)
    parser = build_argparser(spec)
    argv = [
        "prog",
        "--model-id",
        "offline/model",
        "--device",
        ATLAS_800.A3_752T_128G_DIE.name,
        "--quantize-linear-action",
        action,
    ]
    if module_id == "text_generate":
        argv += ["--num-queries", "1", "--query-length", "128"]
    if module_id == "throughput_optimizer":
        argv += ["--input-length", "128", "--output-length", "1"]
    if module_id == "image_generate":
        argv += ["--batch-size", "1", "--text-seq-len", "128", "--output-image-size", "512", "512"]
    if module_id == "video_generate":
        argv += ["--batch-size", "1", "--seq-len", "128"]
    with patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc:
        parse_module_args(spec, parser)
    assert exc.value.code == 2
    assert f"{action} Linear quantization simulation requires a positive" in capsys.readouterr().err


@pytest.mark.parametrize("action", ["FP8", "W4A4_MXFP", "W8A8_MXFP", "W4A8_MXFP", "w8a8_mxfp"])
def test_linear_quant_mma_uses_mma_capabilities(action):
    from tensor_cast.device import A5, ATLAS_800

    assert V.linear_quant_mma({"device": A5.A850_486T_128G.name, "quantize-linear-action": action}) is None
    assert V.linear_quant_mma({"device": "TEST_DEVICE", "quantize-linear-action": action}) is None
    assert "requires a positive" in V.linear_quant_mma(
        {"device": ATLAS_800.A3_752T_128G_DIE.name, "quantize-linear-action": action}
    )
    assert V.linear_quant_mma({"device": "TEST_DEVICE", "quantize-linear-action": "DISABLED"}) is None
    assert V.linear_quant_mma({"device": "UNKNOWN", "quantize-linear-action": action}) is None


@pytest.mark.parametrize("flag", ["quantize-linear-action", "quantize-non-expert-linear-action"])
def test_linear_quant_mma_checks_every_selected_device(flag):
    from tensor_cast.device import ATLAS_800

    params = {"device": ["TEST_DEVICE", ATLAS_800.A3_752T_128G_DIE.name], flag: "W8A8_MXFP"}
    error = V.linear_quant_mma(params)
    assert "requires a positive FP8 MMA rate" in error
    assert ATLAS_800.A3_752T_128G_DIE.name in error
    assert V.linear_quant_mma({"device": ["TEST_DEVICE"], flag: "W8A8_MXFP"}) is None


@pytest.mark.parametrize(
    "legacy,expected",
    [("MXFP4", QuantizeLinearAction.W4A4_MXFP), ("MXFP8", QuantizeLinearAction.W8A8_MXFP)],
)
@pytest.mark.parametrize("flag", ["--quantize-linear-action", "--quantize-non-expert-linear-action"])
def test_retired_mx_action_spellings_upgrade_to_current_members(legacy, expected, flag):
    """Saved configs/scripts passing the pre-rename MXFP4/MXFP8 values keep
    running after the W4A4_MXFP/W8A8_MXFP rename (issue #692 review).
    """
    spec = get_spec("text_generate")
    parser = build_argparser(spec)
    argv = [
        "prog",
        "--model-id",
        "offline/model",
        "--device",
        "TEST_DEVICE",
        "--num-queries",
        "1",
        "--query-length",
        "128",
        flag,
        legacy,
    ]
    with patch.object(sys, "argv", argv):
        args = parse_module_args(spec, parser)
    attr = flag.removeprefix("--").replace("-", "_")
    assert getattr(args, attr) is expected


def test_retired_mx_action_spellings_accept_arbitrary_case():
    """Alias matching shares the kebab-case normalization, so `--quantize
    -linear-action mxfp4` parses too.
    """
    parse_fn, _meta = make_enum_type(QuantizeLinearAction, "--quantize-linear-action")

    assert parse_fn("MXFP4") is QuantizeLinearAction.W4A4_MXFP
    assert parse_fn("mxfp8") is QuantizeLinearAction.W8A8_MXFP
    assert parse_fn("w4a4-mxfp") is QuantizeLinearAction.W4A4_MXFP
    with pytest.raises(Exception, match="invalid choice 'MXFP16'"):
        parse_fn("MXFP16")


class TestProfilingDatabaseValidator:
    """--performance-model profiling requires --profiling-database-path."""

    def test_profiling_without_database_path_rejected(self):
        msg = V.validate_profiling_database({"performance-model": ["profiling"], "profiling-database-path": None})
        assert msg == "--profiling-database-path is required when using --performance-model profiling"

    def test_profiling_with_database_path_passes(self):
        params = {"performance-model": ["analytic", "profiling"], "profiling-database-path": "/tmp/db"}
        assert V.validate_profiling_database(params) is None

    def test_non_profiling_and_string_form(self):
        assert V.validate_profiling_database({}) is None
        assert V.validate_profiling_database({"performance-model": None}) is None
        assert V.validate_profiling_database({"performance-model": ["analytic"]}) is None
        assert V.validate_profiling_database({"performance-model": "profiling"}) == (
            "--profiling-database-path is required when using --performance-model profiling"
        )


class TestPpLayerPartitionsValidator:
    """--pp-layer-partitions cross-field validation."""

    @staticmethod
    def _patch_layers(return_value=None, side_effect=None):
        return patch(
            "tensor_cast.transformers.utils.AutoModelConfigLoader.load_config",
            return_value=return_value,
            side_effect=side_effect,
        )

    def test_absent_partitions_passes(self):
        assert V.validate_pp_layer_partitions({}) is None

    def test_structural_json_errors_defer_to_arg_parse(self):
        assert V.validate_pp_layer_partitions({"pp-layer-partitions": "{bad"}) is None
        assert V.validate_pp_layer_partitions({"pp-layer-partitions": "[1, 2]"}) is None
        assert V.validate_pp_layer_partitions({"pp-layer-partitions": 123}) is None

    def test_missing_pp_sizes_rejected(self):
        msg = V.validate_pp_layer_partitions({"pp-layer-partitions": "[[5, 6]]", "pp-sizes": None})
        assert msg == "--pp-layer-partitions requires --pp-sizes to be provided"

    def test_invalid_pp_sizes_returns_error(self):
        params = {
            "pp-layer-partitions": "[[5, 6]]",
            "pp-sizes": [4],
            "num-devices": 2,
            "model-id": "test-model",
        }
        msg = V.validate_pp_layer_partitions(params)
        assert msg is not None and msg.startswith("--pp-sizes:")

    def test_auto_mode_without_explicit_pp_sizes_skipped(self):
        params = {"pp-layer-partitions": "[[5, 6]]", "pp-sizes": [], "num-devices": None}
        assert V.validate_pp_layer_partitions(params) is None

    def test_sum_mismatch_rejected(self):
        params = {
            "pp-layer-partitions": "[[5, 6]]",
            "pp-sizes": [2],
            "num-devices": 2,
            "model-id": "test-model",
        }
        with self._patch_layers(types.SimpleNamespace(num_hidden_layers=28)):
            msg = V.validate_pp_layer_partitions(params)
        assert msg is not None and msg.startswith("--pp-layer-partitions:")

    def test_valid_partitions_pass_with_get_text_config(self):
        text_config = types.SimpleNamespace(num_hidden_layers=11)
        config = types.SimpleNamespace(get_text_config=lambda: text_config)

        def params():
            return {
                "pp-layer-partitions": "[[5, 6]]",
                "pp-sizes": [2],
                "num-devices": None,
                "model-id": "test-model",
            }

        with self._patch_layers(config):
            assert V.validate_pp_layer_partitions(params()) is None

    def test_unavailable_layer_count_skips_semantic_check(self):
        params = {
            "pp-layer-partitions": "[[5, 6]]",
            "pp-sizes": [2],
            "num-devices": 2,
            "model-id": "test-model",
        }
        with self._patch_layers(types.SimpleNamespace()):
            assert V.validate_pp_layer_partitions(params) is None
        with self._patch_layers(side_effect=OSError("no model")):
            assert V.validate_pp_layer_partitions(params) is None

    def test_plain_list_input_and_uncovered_partition_errors(self):
        params = {
            "pp-layer-partitions": [[5, 6]],
            "pp-sizes": [2, 4],
            "num-devices": 4,
            "model-id": "test-model",
        }
        with self._patch_layers(types.SimpleNamespace(num_hidden_layers=11)):
            msg = V.validate_pp_layer_partitions(params)
        assert msg is not None and msg.startswith("--pp-layer-partitions:")

    def test_validator_is_registered_in_specs(self):
        for module_id in ("text_generate", "throughput_optimizer"):
            names = [v.name for v in get_spec(module_id).validators]
            assert "profilingDatabaseRequired" in names
        names = [v.name for v in get_spec("throughput_optimizer").validators]
        assert "ppLayerPartitions" in names
