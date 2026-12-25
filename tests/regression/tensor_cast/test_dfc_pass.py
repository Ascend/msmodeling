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

# tests/regression/tensor_cast/test_dfc_pass.py
import operator
import unittest
from dataclasses import asdict

import pytest
import torch
import torch.fx as fx
from parameterized import parameterized
from tensor_cast import config
from tensor_cast.compilation import get_backend
from tensor_cast.compilation.freezing_passes.dispatch_ffn_combine_pass import (
    DispatchFFNCombinePass,
)
from tensor_cast.core.compilation_config import apply_compilation_config
from tensor_cast.core.config_resolver import ConfigResolver
from tensor_cast.core.input_generator import generate_inputs
from tensor_cast.core.model_runner import ModelRunner, ModelRunnerMetrics
from tensor_cast.core.quantization.datatypes import QuantizeLinearAction
from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.device import TEST_DEVICE
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.performance_model.memory_tracker import MemoryTracker
from tensor_cast.runtime import Runtime
from tensor_cast.transformers.model import TransformerModel


_MTP_UNFUSED_TAG_TARGETS = sorted(
    DispatchFFNCombinePass._GROUPED_MATMUL_OPS
    | DispatchFFNCombinePass._GROUPED_MATMUL_SWIGLU_OPS
    | {
        torch.ops.tensor_cast.init_routing_v2.default,
        torch.ops.tensor_cast.unpermute_tokens.default,
    },
    key=str,
)


@pytest.mark.parametrize("target", _MTP_UNFUSED_TAG_TARGETS, ids=str)
def test_dfc_mtp_unfused_tag_targets_accept_runtime_marker(target):
    schema_arg_names = {argument.name for argument in target._schema.arguments}

    assert "is_mtp_unfused" in schema_arg_names


class DfcPassTestMixin:
    """DispatchFFNCombine fusion pass tests.

    DSv3 configs from Phase 1 E2E (5525b21):
      Prefill: W8A8, TP=8/DP=2/EP=16, nq=1, ql=256
      Decode:  W8A8, TP=8/DP=2/EP=16, nq=16, ql=1, cl=4096
    DSv3 first_k_dense_replace=3, so num_hidden_layers_override≥4 to include MoE.
    """

    def setUp(self):
        torch.compiler.reset()
        apply_compilation_config([])

    def tearDown(self):
        apply_compilation_config(None)

    def _assert_no_dfc_residual_ops(self, table_result: str):
        residual_ops = [
            "tensor_cast.init_routing_v2.default",
            "tensor_cast.all_to_all.default",
            "tensor_cast.unpermute_tokens.default",
            "tensor_cast.grouped_matmul_quant_swiglu.default",
            "tensor_cast.grouped_matmul_quant.default",
            "tensor_cast.grouped_matmul_quant_int4_swiglu.default",
            "tensor_cast.grouped_matmul_quant_int4.default",
        ]
        for op_name in residual_ops:
            self.assertNotIn(op_name, table_result, f"Residual DFC op found: {op_name}")

    @parameterized.expand(
        [
            # (scenario, num_queries, query_len, context_length, quantize_linear_action)
            ("prefill_w8a8_static", 1, 256, 0, QuantizeLinearAction.W8A8_STATIC),
            ("decode_w8a8_static", 16, 1, 4096, QuantizeLinearAction.W8A8_STATIC),
            ("prefill_w8a8_dynamic", 1, 256, 0, QuantizeLinearAction.W8A8_DYNAMIC),
            ("decode_w8a8_dynamic", 16, 1, 4096, QuantizeLinearAction.W8A8_DYNAMIC),
            ("prefill_w4a8_dynamic", 1, 256, 0, QuantizeLinearAction.W4A8_DYNAMIC),
            ("decode_w4a8_dynamic", 16, 1, 4096, QuantizeLinearAction.W4A8_DYNAMIC),
        ]
    )
    def test_dfc_dsv3_ep(
        self,
        scenario,
        num_queries,
        query_len,
        context_length,
        quantize_linear_action,
    ):
        """Verify that DFC is effective for DSv3 large EP configuration (Phase 1)"""
        apply_compilation_config(["enable_dispatch_ffn_combine"])
        model_id = "deepseek-ai/DeepSeek-V3"
        user_input = UserInputConfig(
            device="ATLAS_800_A3_752T_128G_DIE",
            model_id=model_id,
            num_queries=num_queries,
            query_len=query_len,
            context_length=context_length,
            do_compile=True,
            allow_graph_break=True,
            world_size=16,
            tp_size=8,
            dp_size=2,
            ep_size=16,
            quantize_linear_action=quantize_linear_action,
            enable_dispatch_ffn_combine=True,
        )
        model_runner = ModelRunner(user_input)
        result = model_runner.run_inference(generate_inputs_func=generate_inputs)
        if isinstance(result, ModelRunnerMetrics):
            result = asdict(result)
        # Any DFC variant should be present (quant variant depends on model config)
        self.assertTrue(
            "tensor_cast.dispatch_ffn_combine" in result["table_result"],
            f"No DFC op found in table_result:\n{result['table_result']}",
        )
        self._assert_no_dfc_residual_ops(result["table_result"])

    def test_dfc_dsv3_ep_allgather_fast_path_bills_communication(self):
        """Fast-path integration: real module -> DFC pass -> non-zero EP comm.

        Regression for the round-3 P1 (zhenghaojie, PR #1167): with
        ``moe_allgather_token_threshold`` > 0 the fast path removed the
        all_to_all pair, so ``_resolve_dfc_variant`` used to find no
        all_to_all node and silently degrade to ``rank_group=[0]``,
        collapsing the whole EP communication charge to zero. This runs
        the real DSv3 EP module through the DFC pass and asserts the fused
        node bills a non-zero communication component.
        """
        apply_compilation_config(["enable_dispatch_ffn_combine"])
        user_input = UserInputConfig(
            device="ATLAS_800_A3_752T_128G_DIE",
            model_id="deepseek-ai/DeepSeek-V3",
            num_queries=8,
            query_len=1,
            context_length=4096,
            do_compile=True,
            allow_graph_break=True,
            world_size=16,
            tp_size=8,
            dp_size=2,
            ep_size=16,
            quantize_linear_action=QuantizeLinearAction.W8A8_STATIC,
            enable_dispatch_ffn_combine=True,
            moe_allgather_token_threshold=4,
            dump_op_bound_results=True,
        )
        model_runner = ModelRunner(user_input)
        result = model_runner.run_inference(generate_inputs_func=generate_inputs)
        if isinstance(result, ModelRunnerMetrics):
            result = asdict(result)

        # The DFC fusion consumed the fast-path graph: the fused node is
        # present and neither the replaced all_to_all pair nor a standalone
        # moe_allgather_comm node remains.
        self.assertIn("tensor_cast.dispatch_ffn_combine", result["table_result"])
        self.assertNotIn("tensor_cast.moe_allgather_comm.default", result["table_result"])
        self.assertNotIn("tensor_cast.all_to_all.default", result["table_result"])

        # With the real EP rank_group the estimator reaches the
        # moe_allgather branch (comm_mode == "moe_allgather",
        # comm_time_s > 0). A degraded rank_group=[0] would collapse the EP
        # comm block and render every communication cell "0.00%".
        table_lines = result["table_result"].splitlines()
        dfc_rows = [line for line in table_lines if "dispatch_ffn_combine" in line]
        self.assertTrue(dfc_rows, "DFC rows missing from op-bound table")
        self.assertTrue(
            any(line for line in table_lines if "comm %" in line),
            "op-bound table lacks the comm % column; dump_op_bound_results ignored?",
        )
        for row in dfc_rows:
            comm_ratio = self._extract_comm_percent(row)
            self.assertGreater(
                comm_ratio,
                0.0,
                f"DFC row bills zero communication (rank_group degradation?): {row}",
            )

    @staticmethod
    def _extract_comm_percent(row: str) -> float:
        """Extract the analytic comm % cell from an op-bound table row.

        Column order per ``runtime._average_table_headers`` with
        ``dump_op_bound_results=True`` and a single analytic model:
        memory %, comm %, mma %, gp %.
        """
        percent_cells = [token for token in row.split() if token.endswith("%")]
        if len(percent_cells) < 2:
            return 0.0
        return float(percent_cells[1].rstrip("%"))

    def test_dfc_output_shape_matches_baseline(self):
        """Verify that the DFC output shape is consistent with the unpermute_tokens baseline (Qwen3 non-EP)"""
        model_id = "Qwen/Qwen3-235B-A22B"

        def run_model(enable_dfc):
            config.compilation.fusion_patterns.enable_dispatch_ffn_combine = enable_dfc
            torch.compiler.reset()
            user_input = UserInputConfig(
                model_id=model_id,
                do_compile=True,
                num_hidden_layers_override=1,
                quantize_linear_action=QuantizeLinearAction.DISABLED,
            )
            config_resolver = ConfigResolver(user_input=user_input)
            model_config = config_resolver.resolve()
            model = TransformerModel(model_id, model_config)
            model = torch.compile(model, backend=get_backend(), fullgraph=True)
            inputs = torch.empty([1, 100], dtype=torch.long, device="meta")
            pos = torch.empty([1, 100], dtype=torch.long, device="meta")
            perf_model = AnalyticPerformanceModel(TEST_DEVICE)
            with (
                Runtime(
                    perf_model,
                    TEST_DEVICE,
                    memory_tracker=MemoryTracker(TEST_DEVICE),
                ) as _,
                torch.no_grad(),
            ):
                out = model.forward(inputs, pos)
            return out.shape

        baseline_shape = run_model(enable_dfc=False)
        dfc_shape = run_model(enable_dfc=True)
        self.assertEqual(baseline_shape, dfc_shape)

    def test_dfc_dsv3_w8a8_dynamic_profiling(self):
        """Verify DFC profiling performance model with DeepSeek-V3 config."""
        apply_compilation_config(["enable_dispatch_ffn_combine"])
        user_input = UserInputConfig(
            device="ATLAS_800_A3_752T_128G_DIE",
            model_id="deepseek-ai/DeepSeek-V3",
            num_queries=2,
            query_len=4096,
            do_compile=True,
            allow_graph_break=True,
            world_size=16,
            tp_size=8,
            dp_size=2,
            ep_size=16,
            quantize_linear_action=QuantizeLinearAction.W8A8_DYNAMIC,
            performance_model="profiling",
            profiling_database=(
                "tensor_cast/performance_model/profiling_database/data/"
                "ATLAS_800_A3_752T_128G_DIE/vllm_ascend/"
                "vllm0.15.0_torch2.9.0_cann8.5"
            ),
            enable_dispatch_ffn_combine=True,
        )
        model_runner = ModelRunner(user_input)
        result = model_runner.run_inference(generate_inputs_func=generate_inputs)
        if isinstance(result, ModelRunnerMetrics):
            result = asdict(result)

        # Any DFC variant should be present (quant variant depends on model config)
        self.assertTrue(
            "tensor_cast.dispatch_ffn_combine" in result["table_result"],
            f"No DFC op found in table_result:\n{result['table_result']}",
        )
        self._assert_no_dfc_residual_ops(result["table_result"])

    def test_dfc_estimator_produces_nonzero_time(self):
        """Verify DFC estimator computes meaningful execution time (not memory-only)."""
        apply_compilation_config(["enable_dispatch_ffn_combine"])
        model_id = "deepseek-ai/DeepSeek-V3"
        user_input = UserInputConfig(
            device="ATLAS_800_A3_752T_128G_DIE",
            model_id=model_id,
            num_queries=8,
            query_len=1,
            context_length=4096,
            do_compile=True,
            allow_graph_break=True,
            world_size=16,
            tp_size=8,
            dp_size=2,
            ep_size=16,
            quantize_linear_action=QuantizeLinearAction.W8A8_STATIC,
            enable_dispatch_ffn_combine=True,
        )
        model_runner = ModelRunner(user_input)
        result = model_runner.run_inference(generate_inputs_func=generate_inputs)
        if isinstance(result, ModelRunnerMetrics):
            result = asdict(result)

        # DFC quant variant should appear in table output
        self.assertTrue(
            "tensor_cast.dispatch_ffn_combine" in result["table_result"],
            f"No DFC op found in table_result:\n{result['table_result']}",
        )
        self._assert_no_dfc_residual_ops(result["table_result"])

        # Analytic model should produce non-trivial execution time
        analytic_time = result["execution_time_s"].get("analytic", 0)
        self.assertGreater(
            analytic_time,
            0,
            "Analytic execution time should be > 0",
        )


@pytest.mark.nightly
class DfcPassNightlyTestCase(DfcPassTestMixin, unittest.TestCase):
    """ModelRunner + do_compile integration paths.

    Slow due to DeepSeek-V3 MoE EP=16 full compile/inference (6 parameterized
    scenarios), profiling-database lookup, and Qwen3-235B torch.compile baseline.
    """


class DfcPassUnitTestCase(unittest.TestCase):
    @staticmethod
    def _dfc_swiglu_region_graph(swiglu_limit=None):
        """Build a one-expert region that DFC can fold when unclamped."""
        graph = fx.Graph()
        x = graph.placeholder("x")
        expert_indices = graph.placeholder("expert_indices")
        gate_up_weight = graph.placeholder("gate_up_weight")
        down_weight = graph.placeholder("down_weight")

        routed = graph.call_function(
            torch.ops.tensor_cast.init_routing_v2.default,
            args=(x, expert_indices),
        )
        kwargs = {} if swiglu_limit is None else {"swiglu_limit": swiglu_limit}
        activated = graph.call_function(
            torch.ops.tensor_cast.grouped_matmul_swiglu.default,
            args=([routed], [gate_up_weight], [None]),
            kwargs=kwargs,
        )
        projected = graph.call_function(
            torch.ops.tensor_cast.grouped_matmul.default,
            args=([activated], [down_weight], [None]),
        )
        output = graph.call_function(
            torch.ops.tensor_cast.unpermute_tokens.default,
            args=(projected, expert_indices),
        )
        graph.output(output)
        return fx.GraphModule(torch.nn.Module(), graph)

    def test_dfc_skips_clamped_swiglu_regions(self):
        """Only swiglu_limit blocks DFC folding; the unclamped twin still folds.

        Scenario: the same one-expert region is folded with and without
        swiglu_limit=30.0. The unclamped control must produce
        dispatch_ffn_combine, while the clamped variant must stay unfolded and
        keep grouped_matmul_swiglu with its swiglu_limit argument intact.
        """
        unclamped = DispatchFFNCombinePass()(self._dfc_swiglu_region_graph())
        unclamped_targets = {node.target for node in unclamped.graph.nodes if node.op == "call_function"}
        self.assertIn(torch.ops.tensor_cast.dispatch_ffn_combine.default, unclamped_targets)

        gm = DispatchFFNCombinePass()(self._dfc_swiglu_region_graph(30.0))
        targets = {node.target for node in gm.graph.nodes if node.op == "call_function"}
        fused = [
            node
            for node in gm.graph.nodes
            if node.op == "call_function" and node.target == torch.ops.tensor_cast.grouped_matmul_swiglu.default
        ]

        self.assertNotIn(torch.ops.tensor_cast.dispatch_ffn_combine.default, targets)
        self.assertTrue(fused)
        self.assertEqual(fused[0].kwargs.get("swiglu_limit"), 30.0)

    def test_dfc_quant_schema_ignores_epilogue_kwargs(self):
        """DFC argument extraction must ignore epilogue-only swiglu_limit.

        Scenario: the fused quant-INT8 and quant-INT4 GMM+SwiGLU op schemas
        carry kw-only is_mtp_unfused and swiglu_limit arguments in addition to
        the eight DFC quant positional arguments. Weight-only argument
        extraction must still resolve the same five weight/bias positions
        instead of rejecting the schema as having unexpected arguments.
        """
        expected = (1, 2, 3, 6, 7)
        for target in (
            torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default,
            torch.ops.tensor_cast.grouped_matmul_quant_int4_swiglu.default,
        ):
            self.assertEqual(DispatchFFNCombinePass._get_weight_only_arg_indices(target), expected)

    def test_dfc_respects_per_region_opt_out(self):
        graph = fx.Graph()
        x = graph.placeholder("x")
        expert_indices = graph.placeholder("expert_indices")
        gate_up_weight = graph.placeholder("gate_up_weight")
        down_weight = graph.placeholder("down_weight")

        routed = graph.call_function(
            torch.ops.tensor_cast.init_routing_v2.default,
            args=(x, expert_indices, False),
        )
        activated = graph.call_function(
            torch.ops.tensor_cast.grouped_matmul_swiglu.default,
            args=([routed], [gate_up_weight], [None]),
        )
        projected = graph.call_function(
            torch.ops.tensor_cast.grouped_matmul.default,
            args=([activated], [down_weight], [None]),
        )
        output = graph.call_function(
            torch.ops.tensor_cast.unpermute_tokens.default,
            args=(projected, expert_indices),
        )
        graph.output(output)

        gm = DispatchFFNCombinePass()(fx.GraphModule(torch.nn.Module(), graph))
        targets = {node.target for node in gm.graph.nodes if node.op == "call_function"}
        tagged_nodes = [
            node for node in gm.graph.nodes if node.op == "call_function" and node.target in _MTP_UNFUSED_TAG_TARGETS
        ]

        self.assertIn(torch.ops.tensor_cast.init_routing_v2.default, targets)
        self.assertNotIn(torch.ops.tensor_cast.dispatch_ffn_combine.default, targets)
        self.assertTrue(tagged_nodes)
        self.assertTrue(all(node.kwargs.get("is_mtp_unfused") is True for node in tagged_nodes))
        self.assertIn("is_mtp_unfused", gm.code)

    def test_resolve_dfc_variant_collects_all_unfused_gate_up_linears(self):
        """Case 2 should collect one gate_up and one down_proj linear per expert."""
        graph = fx.Graph()

        x = graph.placeholder("x")
        expert_indices = graph.placeholder("expert_indices")
        output_splits = graph.placeholder("output_splits")
        input_splits = graph.placeholder("input_splits")
        rank = graph.placeholder("rank")
        rank_group = graph.placeholder("rank_group")

        routed = graph.call_function(torch.ops.tensor_cast.init_routing_v2.default, args=(x, expert_indices))
        dispatched = graph.call_function(
            torch.ops.tensor_cast.all_to_all.default,
            args=(routed, output_splits, input_splits, rank, rank_group),
        )

        def add_quant_linear(name, activation):
            w = graph.placeholder(f"{name}_w")
            w_scale = graph.placeholder(f"{name}_w_scale")
            w_offset = graph.placeholder(f"{name}_w_offset")
            x_scale = graph.placeholder(f"{name}_x_scale")
            x_offset = graph.placeholder(f"{name}_x_offset")
            bias = graph.placeholder(f"{name}_bias")
            return graph.call_function(
                torch.ops.tensor_cast.static_quant_linear.default,
                args=(
                    activation,
                    w,
                    w_scale,
                    w_offset,
                    x_scale,
                    x_offset,
                    bias,
                    torch.bfloat16,
                ),
            )

        gate_up_0 = add_quant_linear("gate_up_0", dispatched)
        split_0 = graph.call_function(torch.ops.aten.split_with_sizes.default, args=(gate_up_0, [4, 4], 1))
        gate_0 = graph.call_function(operator.getitem, args=(split_0, 0))
        up_0 = graph.call_function(operator.getitem, args=(split_0, 1))
        swiglu_0 = graph.call_function(torch.ops.tensor_cast.swiglu.default, args=(gate_0, up_0))
        down_0 = add_quant_linear("down_0", swiglu_0)

        gate_up_1 = add_quant_linear("gate_up_1", dispatched)
        split_1 = graph.call_function(torch.ops.aten.split_with_sizes.default, args=(gate_up_1, [4, 4], 1))
        gate_1 = graph.call_function(operator.getitem, args=(split_1, 0))
        up_1 = graph.call_function(operator.getitem, args=(split_1, 1))
        swiglu_1 = graph.call_function(torch.ops.tensor_cast.swiglu.default, args=(gate_1, up_1))
        down_1 = add_quant_linear("down_1", swiglu_1)

        combined = graph.call_function(torch.ops.aten.cat.default, args=([down_0, down_1], 0))
        reduced = graph.call_function(
            torch.ops.tensor_cast.all_to_all.default,
            args=(combined, input_splits, output_splits, rank, rank_group),
        )
        unpermuted = graph.call_function(
            torch.ops.tensor_cast.unpermute_tokens.default,
            args=(reduced, expert_indices),
        )
        graph.output(unpermuted)

        gm = fx.GraphModule(torch.nn.Module(), graph)
        region_nodes = {node for node in gm.graph.nodes if node.op != "output"}

        result = DispatchFFNCombinePass()._resolve_dfc_variant(region_nodes)

        self.assertIsNotNone(result)
        _, gmm1_w_args, gmm2_w_args, resolved_rank, resolved_rank_group = result

        self.assertEqual(gmm1_w_args[0], [gate_up_0.args[1], gate_up_1.args[1]])
        self.assertEqual(gmm2_w_args[0], [down_0.args[1], down_1.args[1]])
        self.assertEqual(len(gmm1_w_args), 5)
        self.assertEqual(len(gmm2_w_args), 5)
        self.assertNotIn(gate_up_0.args[1], gmm2_w_args[0])
        self.assertNotIn(gate_up_1.args[1], gmm2_w_args[0])
        self.assertNotIn(gate_up_0.args[4], gmm1_w_args)
        self.assertNotIn(gate_up_0.args[5], gmm1_w_args)
        self.assertNotIn(down_0.args[4], gmm2_w_args)
        self.assertNotIn(down_0.args[5], gmm2_w_args)
        self.assertIs(resolved_rank, rank)
        self.assertIs(resolved_rank_group, rank_group)

    def test_quant_arg_index_mapping_is_shared_between_gmm_and_linear_paths(self):
        graph = fx.Graph()
        x = graph.placeholder("x")
        w = graph.placeholder("w")
        w_scale = graph.placeholder("w_scale")
        w_offset = graph.placeholder("w_offset")
        x_scale = graph.placeholder("x_scale")
        x_offset = graph.placeholder("x_offset")
        bias = graph.placeholder("bias")

        grouped_gmm = graph.call_function(
            torch.ops.tensor_cast.grouped_matmul_quant.default,
            args=(x, w, w_scale, w_offset, x_scale, x_offset, bias, torch.bfloat16),
        )

        expected_indices = DispatchFFNCombinePass._QUANT_WEIGHT_ARG_INDICES
        extracted_args = DispatchFFNCombinePass()._extract_grouped_gmm_args(grouped_gmm)

        self.assertEqual(
            DispatchFFNCombinePass._get_linear_arg_indices_for_dfc(torch.ops.tensor_cast.static_quant_linear.default),
            expected_indices,
        )
        self.assertEqual(
            extracted_args,
            tuple(grouped_gmm.args[i] for i in expected_indices),
        )

    def test_linear_arg_index_helper_rejects_target_without_schema(self):
        def plain_callable():
            return None

        with self.assertRaisesRegex(TypeError, "expects a torch op overload"):
            DispatchFFNCombinePass._get_linear_arg_indices_for_dfc(plain_callable)

    def test_quant_arg_extraction_rejects_missing_args(self):
        graph = fx.Graph()
        x = graph.placeholder("x")
        w = graph.placeholder("w")
        w_scale = graph.placeholder("w_scale")

        grouped_gmm = graph.call_function(
            torch.ops.tensor_cast.grouped_matmul_quant.default,
            args=(x, w, w_scale),
        )

        with self.assertRaisesRegex(ValueError, "Unexpected argument count"):
            DispatchFFNCombinePass()._extract_grouped_gmm_args(grouped_gmm)

    def test_resolve_dfc_variant_reads_rank_from_moe_allgather_comm(self):
        """The moe_allgather_token_threshold fast path (issue #660) has no
        all_to_all in the region; the rank/rank_group must come from the
        moe_allgather_comm node, not silently degrade to the non-EP
        rank=0/[0] fallback that zeroes the EP communication billing.
        """
        graph = fx.Graph()

        x = graph.placeholder("x")
        expert_indices = graph.placeholder("expert_indices")
        rank = graph.placeholder("rank")
        rank_group = graph.placeholder("rank_group")

        routed = graph.call_function(torch.ops.tensor_cast.init_routing_v2.default, args=(x, expert_indices))
        # Fast path dispatch: moe_allgather_comm(routed, x, out_rows, rank, group)
        dispatched = graph.call_function(
            torch.ops.tensor_cast.moe_allgather_comm.default,
            args=(routed, x, 8, rank, rank_group),
        )

        def add_quant_linear(name, activation):
            w = graph.placeholder(f"{name}_w")
            w_scale = graph.placeholder(f"{name}_w_scale")
            w_offset = graph.placeholder(f"{name}_w_offset")
            x_scale = graph.placeholder(f"{name}_x_scale")
            x_offset = graph.placeholder(f"{name}_x_offset")
            bias = graph.placeholder(f"{name}_bias")
            return graph.call_function(
                torch.ops.tensor_cast.static_quant_linear.default,
                args=(activation, w, w_scale, w_offset, x_scale, x_offset, bias, torch.bfloat16),
            )

        gate_up = add_quant_linear("gate_up", dispatched)
        split = graph.call_function(torch.ops.aten.split_with_sizes.default, args=(gate_up, [4, 4], 1))
        gate = graph.call_function(operator.getitem, args=(split, 0))
        up = graph.call_function(operator.getitem, args=(split, 1))
        swiglu = graph.call_function(torch.ops.tensor_cast.swiglu.default, args=(gate, up))
        down = add_quant_linear("down", swiglu)

        # Fast path combine: moe_allgather_comm(down, down, local_rows, rank, group)
        combined = graph.call_function(
            torch.ops.tensor_cast.moe_allgather_comm.default,
            args=(down, down, 4, rank, rank_group),
        )
        unpermuted = graph.call_function(
            torch.ops.tensor_cast.unpermute_tokens.default,
            args=(combined, expert_indices),
        )
        graph.output(unpermuted)

        gm = fx.GraphModule(torch.nn.Module(), graph)
        region_nodes = {node for node in gm.graph.nodes if node.op != "output"}

        result = DispatchFFNCombinePass()._resolve_dfc_variant(region_nodes)

        self.assertIsNotNone(result)
        _, _, _, resolved_rank, resolved_rank_group = result
        self.assertIs(resolved_rank, rank)
        self.assertIs(resolved_rank_group, rank_group)
