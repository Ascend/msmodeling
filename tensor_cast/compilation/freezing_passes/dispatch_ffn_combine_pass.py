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

import logging
from collections import deque

import torch
import torch.fx as fx

from ... import ops  # noqa: F401
from ..pass_base import TensorCastGraphModulePass
from ..topo_sort import stable_topo_sort
from ..utils import get_node_shape

logger = logging.getLogger(__name__)


class DispatchFFNCombinePass(TensorCastGraphModulePass):
    # W8A8/W4A8 quant ops feed DFC with weight-side quant args only.
    # Skip activation-side x_scale (idx 4) and x_offset (idx 5) because
    # dispatch_ffn_combine performs dynamic activation quantization itself.
    _QUANT_FULL_ARG_NAMES = (
        "x",
        "w",
        "w_scale",
        "w_offset",
        "x_scale",
        "x_offset",
        "bias",
        "out_dtype",
    )
    _QUANT_WEIGHT_ARG_NAMES = ("w", "w_scale", "w_offset", "bias", "out_dtype")
    _QUANT_WEIGHT_ARG_INDICES = (1, 2, 3, 6, 7)

    _GROUPED_MATMUL_OPS = {
        torch.ops.tensor_cast.grouped_matmul.default,
        torch.ops.tensor_cast.grouped_matmul_quant.default,
        torch.ops.tensor_cast.grouped_matmul_quant_int4.default,
        torch.ops.tensor_cast.grouped_matmul_fp8.default,
        torch.ops.tensor_cast.grouped_matmul_mxfp4.default,
    }

    _GROUPED_MATMUL_SWIGLU_OPS = {
        torch.ops.tensor_cast.grouped_matmul_swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_quant_int4_swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_fp8_swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu_quant.default,
    }

    _LINEAR_FFN_OPS = {
        torch.ops.tensor_cast.static_quant_linear.default,
        torch.ops.tensor_cast.static_quant_linear_int4.default,
        torch.ops.tensor_cast.fp8_linear.default,
        torch.ops.tensor_cast.w4a4_mxfp_linear.default,
    }

    _DFC_QUANT_WEIGHT_ONLY_OPS = {
        torch.ops.tensor_cast.grouped_matmul_quant.default,
        torch.ops.tensor_cast.grouped_matmul_quant_int4.default,
        torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_quant_int4_swiglu.default,
        torch.ops.tensor_cast.static_quant_linear.default,
        torch.ops.tensor_cast.static_quant_linear_int4.default,
    }

    _SWIGLU_OPS = {
        torch.ops.tensor_cast.swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_quant_int4_swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_fp8_swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu.default,
        torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu_quant.default,
    }

    # Map from grouped_matmul_*_swiglu target → DFC fused op target
    _DFC_OP_MAP_GMM = {
        torch.ops.tensor_cast.grouped_matmul_swiglu.default: (torch.ops.tensor_cast.dispatch_ffn_combine.default),
        torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default: (
            torch.ops.tensor_cast.dispatch_ffn_combine_quant.default
        ),
        torch.ops.tensor_cast.grouped_matmul_quant_int4_swiglu.default: (
            torch.ops.tensor_cast.dispatch_ffn_combine_quant_int4.default
        ),
        torch.ops.tensor_cast.grouped_matmul_fp8_swiglu.default: torch.ops.tensor_cast.dispatch_ffn_combine_fp8.default,
        torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu_quant.default: (
            torch.ops.tensor_cast.dispatch_ffn_combine_mxfp4.default
        ),
    }

    # Map from unfused linear_ffn target → DFC fused op target.
    # Used when SinkSplit doesn't group the MoE linear ops (the common case).
    # BF16 (aten.mm) is NOT included — it always takes the grouped path (Case 1)
    # because GroupedMatmulSwigluPass runs before DFC and successfully groups BF16.
    _DFC_OP_MAP_LINEAR = {
        torch.ops.tensor_cast.static_quant_linear.default: (torch.ops.tensor_cast.dispatch_ffn_combine_quant.default),
        torch.ops.tensor_cast.static_quant_linear_int4.default: (
            torch.ops.tensor_cast.dispatch_ffn_combine_quant_int4.default
        ),
        torch.ops.tensor_cast.fp8_linear.default: (torch.ops.tensor_cast.dispatch_ffn_combine_fp8.default),
        torch.ops.tensor_cast.w4a4_mxfp_linear.default: (torch.ops.tensor_cast.dispatch_ffn_combine_mxfp4.default),
    }

    # Upper bound on BFS depth when traversing from init_routing_v2 to
    # unpermute_tokens.  Derived from the largest observed MoE subgraph
    # (DeepSeek-V3 with 5 quant variants × ~100 nodes each ≈ 500 nodes,
    # plus 20% headroom → 600).
    _MAX_TRAVERSE_DEPTH = 600

    def __call__(self, gm: fx.GraphModule) -> fx.GraphModule:
        graph = gm.graph
        modified = False

        # Pre-scan: find all init_routing_v2 (start) and unpermute_tokens (end) nodes
        all_permute_starts = []
        all_unpermute_ends = []

        for node in graph.nodes:
            if self._is_permute_token(node):
                all_permute_starts.append(node)
            if self._is_unpermute_token(node):
                all_unpermute_ends.append(node)

        # Traverse from each init_routing_v2 to find corresponding unpermute_tokens
        processed_nodes = set()
        for start_node in all_permute_starts:
            if start_node in processed_nodes:
                continue
            if not self._allows_dispatch_ffn_combine(start_node):
                # DFC-disabled region (e.g. GLM5 MTP proposal blocks, or any MoE
                # with allow_dispatch_ffn_combine=False). The grouped_matmul /
                # init_routing_v2 / unpermute_tokens nodes here are NOT fused into
                # DFC, so the perf lookup must use the GLM5 fixed-capacity /
                # distribute kernel signature. Tag them so the lookup guard
                # (_lookup_grouped_moe / _lookup_moe_distribute) can distinguish
                # these unfused-MoE nodes from generic compute and avoid
                # cross-model 6656/distribute contamination.
                disabled_region, _ = self._collect_region_nodes_forward(
                    start_node, processed_nodes, self._MAX_TRAVERSE_DEPTH
                )
                for region_node in disabled_region:
                    if (
                        self._is_grouped_matmul(region_node)
                        or self._is_grouped_matmul_swiglu(region_node)
                        or self._is_permute_token(region_node)
                        or self._is_unpermute_token(region_node)
                    ):
                        if region_node.kwargs.get("is_mtp_unfused") is not True:
                            region_node.update_kwarg("is_mtp_unfused", True)
                            modified = True
                processed_nodes.update(disabled_region)
                logger.debug("DispatchFFNCombinePass skip explicitly disabled region start=%s", start_node.name)
                continue

            # Collect region nodes with forward BFS
            region_nodes, end_node = self._collect_region_nodes_forward(
                start_node, processed_nodes, self._MAX_TRAVERSE_DEPTH
            )

            if not region_nodes or end_node is None:
                continue

            # Check required operators in region
            has_required_ops, reason = self._check_region_features(region_nodes)
            if not has_required_ops:
                logger.debug(
                    "DispatchFFNCombinePass skip region start=%s end=%s reason=%s",
                    start_node.name,
                    end_node.name,
                    reason,
                )
                continue

            # Determine DFC variant and extract weight args
            result = self._resolve_dfc_variant(region_nodes)
            if result is None:
                logger.debug(
                    "DispatchFFNCombinePass skip: cannot resolve DFC variant (start=%s end=%s)",
                    start_node.name,
                    end_node.name,
                )
                continue

            dfc_target, gmm1_w_args, gmm2_w_args, rank_node, rank_group_node = result

            # Build fused args
            fused_args = (
                start_node.args[0],  # x
                start_node.args[1],  # expert_indices
                *gmm1_w_args,  # GMM1 weights/scales/bias
                *gmm2_w_args,  # GMM2 weights/scales/bias
                rank_node,  # rank
                rank_group_node,  # rank_group
            )

            # Replace region with fused operator
            with graph.inserting_before(end_node):
                fused_node = graph.create_node(
                    "call_function",
                    dfc_target,
                    args=fused_args,
                    kwargs={},
                    name="dispatch_ffn_combine_fused",
                )

            # Redirect all uses of unpermute_tokens to fused node
            end_node.replace_all_uses_with(fused_node)
            processed_nodes.update(region_nodes)
            modified = True

        # Clean up graph and recompile
        if modified:
            stable_topo_sort(gm)
            gm.graph.eliminate_dead_code()
            gm.graph.lint()
            gm.recompile()

        return gm

    @staticmethod
    def _allows_dispatch_ffn_combine(start_node: fx.Node) -> bool:
        if len(start_node.args) >= 3:
            return bool(start_node.args[2])
        return bool(start_node.kwargs.get("allow_dispatch_ffn_combine", True))

    def _resolve_dfc_variant(self, region_nodes):
        """Determine DFC variant and extract weight args from region.

        Handles two graph shapes:
        1. Grouped: region has grouped_matmul_*_swiglu + grouped_matmul_*
           (after SinkSplit + GroupedMatmulSwigluPass)
        2. Unfused: region has individual static_quant_linear/etc + swiglu
           (before SinkSplit, or SinkSplit didn't group MoE path)

        Returns (dfc_target, gmm1_w_args, gmm2_w_args, rank, rank_group)
        or None if cannot resolve.
        """
        # Find the EP collective node (present in EP mode, absent in non-EP MoE).
        # The moe_allgather_token_threshold fast path (issue #660) replaces the
        # all_to_all pair with moe_allgather_comm ops, which carry the same
        # rank/rank_group tail args; without recognizing them the region would
        # silently degrade to the non-EP rank fallback (rank=0, [0]) and the
        # DFC estimator would bill zero EP communication.
        all_to_all_node = None
        moe_allgather_node = None
        for node in region_nodes:
            if self._is_all_to_all(node):
                all_to_all_node = node
                break
            if self._is_moe_allgather_comm(node):
                moe_allgather_node = node
                break

        if all_to_all_node is not None:
            rank_node = all_to_all_node.args[3]
            rank_group_node = all_to_all_node.args[4]
        elif moe_allgather_node is not None:
            rank_node = moe_allgather_node.args[3]
            rank_group_node = moe_allgather_node.args[4]
        else:
            # Non-EP MoE (e.g., Qwen3): no EP collective, comm cost = 0
            rank_node = 0
            rank_group_node = [0]

        # Case 1: Grouped ops (after SinkSplit + GroupedMatmulSwigluPass)
        gmm_swiglu_node = None
        gmm_plain_node = None
        for node in region_nodes:
            if self._is_grouped_matmul_swiglu(node):
                gmm_swiglu_node = node
            elif self._is_grouped_matmul(node):
                gmm_plain_node = node

        if gmm_swiglu_node is not None and gmm_plain_node is not None:
            dfc_target = self._DFC_OP_MAP_GMM.get(gmm_swiglu_node.target)
            if dfc_target is None:
                return None
            # Skip args[0] (activation) from each GMM node.
            # For quant/int4, activation-side quantization parameters are
            # derived from routed/intermediate activations inside this region
            # and should be internal to DFC rather than external graph inputs.
            return (
                dfc_target,
                self._extract_grouped_gmm_args(gmm_swiglu_node),
                self._extract_grouped_gmm_args(gmm_plain_node),
                rank_node,
                rank_group_node,
            )

        # Case 1.5: Half-match — gmm_swiglu exists but gmm_plain is missing
        # (GroupedMatmulSwigluPass fused gate_up but GroupedMatmulPass didn't
        # fuse down_proj, leaving per-expert static_quant_linear nodes).
        if gmm_swiglu_node is not None and gmm_plain_node is None:
            logger.debug(
                "DFC: half-match — grouped_matmul_swiglu found but no "
                "grouped_matmul for down_proj. Skipping (SinkSplitPass "
                "did not fully group the MoE region)."
            )
            return None

        # Case 2: Unfused linear ops (common case — SinkSplit doesn't group MoE)
        # Identify gate_up and down_proj linears by tracing swiglu's inputs.
        swiglu_nodes = []
        linear_nodes = []
        for node in region_nodes:
            if node.op == "call_function" and node.target == torch.ops.tensor_cast.swiglu.default:
                swiglu_nodes.append(node)
            if self._is_linear_ffn(node):
                linear_nodes.append(node)

        if not swiglu_nodes or not linear_nodes:
            logger.debug("DFC: no swiglu or linear_ffn nodes in region")
            return None

        # Use the first linear node's target to determine quant variant
        linear_target = linear_nodes[0].target
        dfc_target = self._DFC_OP_MAP_LINEAR.get(linear_target)
        if dfc_target is None:
            logger.debug("DFC: unmapped linear target=%s", linear_target)
            return None

        # Case 2 regions contain one unfused branch per local expert:
        #   gate_up_linear -> split/getitem -> swiglu -> down_proj_linear
        # Collect every swiglu branch in graph order. The previous logic kept
        # only one swiglu node, so only one expert's gate_up linear landed in
        # GMM1 while all remaining gate_up linears were mis-bucketed into GMM2.
        graph_order = {node: idx for idx, node in enumerate(linear_nodes[0].graph.nodes)}
        swiglu_nodes.sort(key=graph_order.get)

        # Collect gate_up linears: trace back from ALL swiglu nodes
        gate_up_seen = set()
        gate_up_linears = []
        for swiglu_node in swiglu_nodes:
            for gate_up_node in self._collect_linear_predecessors(swiglu_node):
                if gate_up_node not in gate_up_seen:
                    gate_up_seen.add(gate_up_node)
                    gate_up_linears.append(gate_up_node)

        # Down linears = all linears NOT in gate_up set
        # (down_proj may not be a direct user of swiglu — there can be
        #  intermediate nodes like slice, quantize, copy between them)
        down_linears = [n for n in linear_nodes if n not in gate_up_seen]

        if not gate_up_linears:
            logger.debug("DFC: could not identify gate_up linear")
            return None

        if not down_linears:
            logger.debug("DFC: could not identify down_proj linear, skipping fusion")
            return None

        gate_up_linears.sort(key=graph_order.get)
        down_linears.sort(key=graph_order.get)

        # Collect ALL experts' weight args into List[Tensor] format.
        # Each expert has one gate_up linear and one down_proj linear.
        gmm1_w_args = self._collect_linear_args_as_lists(gate_up_linears)
        gmm2_w_args = self._collect_linear_args_as_lists(down_linears)

        if dfc_target == torch.ops.tensor_cast.dispatch_ffn_combine_mxfp4.default:
            group_size = self._infer_mxfp4_group_size(gate_up_linears[0])
            if group_size is None:
                logger.debug("DFC: cannot infer MXFP4 group size from unfused linear nodes")
                return None
            gmm1_w_args = (*gmm1_w_args, group_size)

        return (dfc_target, gmm1_w_args, gmm2_w_args, rank_node, rank_group_node)

    @staticmethod
    def _infer_mxfp4_group_size(linear_node: fx.Node) -> int | None:
        """Infer an exact MXFP4 input block size for an unfused DFC region.

        Unfused ``w4a4_mxfp_linear`` nodes do not carry group size explicitly.
        The common model shapes have a K dimension exactly divisible by the
        number of input-scale blocks; for partial tail blocks we conservatively
        skip DFC fusion instead of inventing a scale layout.
        """
        if len(linear_node.args) < 3:
            return None
        x_shape = get_node_shape(linear_node.args[0])
        x_scale_shape = get_node_shape(linear_node.args[2])
        if not x_shape or not x_scale_shape:
            return None
        k = x_shape[-1]
        k_groups = x_scale_shape[-1]
        if not isinstance(k, int) or not isinstance(k_groups, int) or k_groups <= 0 or k % k_groups != 0:
            return None
        return k // k_groups

    @staticmethod
    def _collect_linear_args_as_lists(linear_nodes: list) -> tuple:
        """Collect DFC args from multiple linear nodes into List[Tensor] format.

        Each linear op has signature (x, w, ...). We skip x (args[0]) and collect
        the remaining args across all nodes. For quant/int4 linears we keep only
        the static weight-side args and drop activation-side x_scale/x_offset.
        Tensor args become per-expert lists; non-tensor args (dtype, etc) are
        taken from the first node.

        Example: 16 static_quant_linear nodes with args (x, w, ws, wo, xs, xo, bias, dt)
        → ([w0..w15], [ws0..ws15], [wo0..wo15], [xs0..xs15], [xo0..xo15], [b0..b15], dt)
        """
        if not linear_nodes:
            return ()
        template = linear_nodes[0]
        arg_indices = DispatchFFNCombinePass._get_linear_arg_indices_for_dfc(template.target)
        result = []
        for i in arg_indices:
            DispatchFFNCombinePass._check_node_arg_index(template, i)
            first_val = template.args[i]
            if isinstance(first_val, fx.Node) or first_val is None:
                # Tensor arg or optional tensor → collect from all nodes into a list.
                # Optional tensor (e.g., w_offset=None) → collect into List[None].
                # Downstream _swiglu_fusion_properties_helper handles List[None]
                # correctly via `w_offset and i < len(w_offset)` guard.
                for node in linear_nodes:
                    DispatchFFNCombinePass._check_node_arg_index(node, i)
                result.append([node.args[i] for node in linear_nodes])
            else:
                # Non-tensor (dtype, etc) → take from first node
                result.append(first_val)
        return tuple(result)

    def _collect_linear_predecessors(self, node: fx.Node) -> list[fx.Node]:
        """Trace backwards from a node until the first linear_ffn ancestors."""
        predecessors = []
        seen = set()
        queue = [arg for arg in node.args if isinstance(arg, fx.Node)]

        while queue:
            current = queue.pop()
            if current in seen:
                continue
            seen.add(current)

            if self._is_linear_ffn(current):
                predecessors.append(current)
                continue

            for arg in getattr(current, "args", ()):
                if isinstance(arg, fx.Node):
                    queue.append(arg)

        return predecessors

    def _extract_grouped_gmm_args(self, node: fx.Node) -> tuple:
        """Extract grouped_matmul args to match the DFC fused op signature."""
        arg_indices = self._get_weight_only_arg_indices(node.target)
        if arg_indices is not None:
            # grouped_matmul_quant signature:
            #   (x, w, w_scale, w_offset, x_scale, x_offset, bias, out_dtype)
            # Keep only the static weight-side args. Activation-side dynamic
            # quantization is performed inside dispatch_ffn_combine.
            for i in arg_indices:
                self._check_node_arg_index(node, i)
            return tuple(node.args[i] for i in arg_indices)
        return node.args[1:]

    @classmethod
    def _get_weight_only_arg_indices(cls, target) -> tuple[int, ...] | None:
        if target in cls._DFC_QUANT_WEIGHT_ONLY_OPS:
            schema_arg_names = cls._get_schema_arg_names(target)
            if schema_arg_names != cls._QUANT_FULL_ARG_NAMES:
                raise ValueError(
                    "Unexpected DFC quant op schema for "
                    f"{target}: expected {cls._QUANT_FULL_ARG_NAMES}, "
                    f"got {schema_arg_names}"
                )
            return tuple(schema_arg_names.index(name) for name in cls._QUANT_WEIGHT_ARG_NAMES)
        return None

    @staticmethod
    def _get_linear_arg_indices_for_dfc(target) -> tuple[int, ...]:
        arg_indices = DispatchFFNCombinePass._get_weight_only_arg_indices(target)
        if arg_indices is not None:
            # static_quant_linear signature:
            #   (x, w, w_scale, w_offset, x_scale, x_offset, bias, out_dtype)
            return arg_indices
        schema_arg_names = DispatchFFNCombinePass._get_schema_arg_names(target)
        return tuple(range(1, len(schema_arg_names)))

    @staticmethod
    def _get_schema_arg_names(target) -> tuple[str, ...]:
        schema = getattr(target, "_schema", None)
        if schema is None:
            raise TypeError(f"DFC argument extraction expects a torch op overload with a _schema, got {target!r}")
        # Exclude runtime/epilogue-only kwargs that are not part of the DFC
        # kernel schema: is_mtp_unfused is injected by the DFC-disabled region
        # tagging, and swiglu_limit is an epilogue argument carried by fused
        # GMM+SwiGLU ops (clamped regions are rejected before DFC folding).
        return tuple(arg.name for arg in schema.arguments if arg.name not in ("is_mtp_unfused", "swiglu_limit"))

    @staticmethod
    def _check_node_arg_index(node: fx.Node, index: int) -> None:
        if index >= len(node.args):
            raise ValueError(
                "Unexpected argument count for DFC node "
                f"{node.name} ({node.target}): need index {index}, "
                f"but only {len(node.args)} args are present"
            )

    # Forward BFS to collect region nodes with depth limit
    def _collect_region_nodes_forward(self, start_node: fx.Node, processed: set, max_depth: int) -> tuple[set, fx.Node]:
        region = set()
        q = deque([(start_node, 0)])
        end_node = None

        while q and end_node is None:
            n, depth = q.popleft()

            if depth > max_depth or n in region or n in processed:
                continue

            region.add(n)

            # Stop traversal if unpermute_tokens is found
            if self._is_unpermute_token(n):
                end_node = n
                continue

            # Skip placeholders/constants
            if n.op in ["placeholder", "get_attr"]:
                continue

            # Traverse to next nodes
            for user in n.users:
                if isinstance(user, fx.Node) and user not in region:
                    q.append((user, depth + 1))

        return (region, end_node) if end_node else (set(), None)

    # Node type check helpers
    def _is_permute_token(self, node: fx.Node) -> bool:
        return node.op == "call_function" and node.target == torch.ops.tensor_cast.init_routing_v2.default

    def _is_unpermute_token(self, node: fx.Node) -> bool:
        return node.op == "call_function" and node.target == torch.ops.tensor_cast.unpermute_tokens.default

    def _is_grouped_matmul(self, node: fx.Node) -> bool:
        return node.op == "call_function" and node.target in self._GROUPED_MATMUL_OPS

    def _is_grouped_matmul_swiglu(self, node: fx.Node) -> bool:
        return node.op == "call_function" and node.target in self._GROUPED_MATMUL_SWIGLU_OPS

    def _is_linear_ffn(self, node: fx.Node) -> bool:
        return node.op == "call_function" and node.target in self._LINEAR_FFN_OPS

    def _is_swiglu(self, node: fx.Node) -> bool:
        return node.op == "call_function" and node.target in self._SWIGLU_OPS

    def _is_all_to_all(self, node: fx.Node) -> bool:
        return node.op == "call_function" and node.target == torch.ops.tensor_cast.all_to_all.default

    def _is_moe_allgather_comm(self, node: fx.Node) -> bool:
        return node.op == "call_function" and node.target == torch.ops.tensor_cast.moe_allgather_comm.default

    # Check if region contains required MoE FFN operators
    def _check_region_features(self, region: set) -> tuple[bool, str]:
        has_ffn_compute = False
        has_permute = False
        has_unpermute = False
        has_swiglu = False

        for node in region:
            if self._is_permute_token(node):
                has_permute = True
            if self._is_unpermute_token(node):
                has_unpermute = True
            if self._is_grouped_matmul(node) or self._is_grouped_matmul_swiglu(node) or self._is_linear_ffn(node):
                has_ffn_compute = True
            if self._is_swiglu(node):
                has_swiglu = True
            if self._is_grouped_matmul_swiglu(node) and node.kwargs.get("swiglu_limit") is not None:
                # The DFC kernels have no clamped SwiGLU epilogue; folding the
                # region would drop the clamp and change the model semantics.
                return False, "clamped_swiglu_region_unsupported"

        # Validate required operator counts
        if not has_permute:
            return False, "missing_init_routing_v2"
        if not has_unpermute:
            return False, "missing_unpermute_tokens"
        if not has_ffn_compute:
            return False, "missing_ffn_compute_ops"
        if not has_swiglu:
            return False, "missing_swiglu"
        return True, "matched"
