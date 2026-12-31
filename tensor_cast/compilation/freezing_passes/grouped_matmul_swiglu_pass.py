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

import operator

import torch
import torch.fx as fx
from torch.fx.experimental.symbolic_shapes import statically_known_true

from ... import ops  # noqa: F401
from ...core.quantization.datatypes import MXFP8_GROUP_SIZE
from ..pass_base import TensorCastGraphModulePass
from ..topo_sort import stable_topo_sort


class GroupedMatmulSwigluPass(TensorCastGraphModulePass):
    # Map original operators to their fused counterparts
    _op_map = {
        torch.ops.tensor_cast.grouped_matmul.default: (torch.ops.tensor_cast.grouped_matmul_swiglu.default),
        torch.ops.tensor_cast.grouped_matmul_quant.default: (torch.ops.tensor_cast.grouped_matmul_quant_swiglu.default),
        torch.ops.tensor_cast.grouped_matmul_quant_int4.default: (
            torch.ops.tensor_cast.grouped_matmul_quant_int4_swiglu.default
        ),
        torch.ops.tensor_cast.grouped_matmul_mxfp4.default: (torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu.default),
        torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp.default: (
            torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp_swiglu.default
        ),
        torch.ops.tensor_cast.grouped_matmul_fp8.default: (torch.ops.tensor_cast.grouped_matmul_fp8_swiglu.default),
    }

    _post_quant_ops = {
        torch.ops.tensor_cast.grouped_matmul_mxfp4.default: (
            torch.ops.tensor_cast.dynamic_quantize_mxfp4.default,
            torch.ops.tensor_cast.grouped_matmul_mxfp4_swiglu_quant.default,
        ),
        torch.ops.tensor_cast.grouped_matmul_mxfp8.default: (
            torch.ops.tensor_cast.dynamic_quantize_mxfp8.default,
            torch.ops.tensor_cast.grouped_matmul_mxfp8_swiglu_quant.default,
        ),
        torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp.default: (
            torch.ops.tensor_cast.dynamic_quantize_mxfp8.default,
            torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp_swiglu_quant.default,
        ),
    }

    def __call__(self, gm: fx.GraphModule) -> fx.GraphModule:
        graph = gm.graph
        modified = False

        # Iterate over all nodes to find swiglu nodes as entry points.
        # Use list() to create a copy since the graph may be modified during iteration.
        for node in list(graph.nodes):
            if not self._is_valid_swiglu_start(node):
                continue

            gate_node, up_node = node.args[:2]

            # 1. Validate getitem nodes
            if not self._is_valid_getitem_pair(gate_node, up_node):
                continue
            if (gate_node.args[1], up_node.args[1]) != (0, 1):
                continue

            # 2. Validate Split node (compatible with split.Tensor and split_with_sizes)
            split_node = gate_node.args[0]
            if not self._is_valid_split_node(split_node, up_node):
                continue

            # 3. Validate Matmul node
            matmul_node = split_node.args[0]
            if not self._is_valid_matmul_node(matmul_node):
                continue

            # 4. Check user counts to ensure no other operations reference these intermediate nodes
            if not self._check_user_counts(split_node, gate_node, up_node):
                continue

            # --- Perform Fusion ---
            fused_target = self._op_map.get(matmul_node.target)
            post_quant_match = self._get_post_swiglu_mx_quant(node, matmul_node)
            is_situ = node.target == torch.ops.tensor_cast.situ.default
            if is_situ and (
                post_quant_match is None
                or matmul_node.target != torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp.default
                or len(matmul_node.users) != 1
            ):
                continue
            if post_quant_match is None and fused_target is None:
                continue

            # Construct new node arguments by reusing matmul inputs.
            # Assumes grouped_matmul signature is (input, weight, bias?, ...)
            # and the fused op has the same signature, handling swiglu internally.
            new_args = tuple(matmul_node.args)
            if post_quant_match is not None:
                post_quant_node, group_size = post_quant_match
                _, fused_target = self._post_quant_ops[matmul_node.target]
                new_args = (*new_args, group_size)
                if is_situ:
                    fused_target = torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp_situ_quant.default
                    linear_beta = node.args[3] if len(node.args) == 4 else node.kwargs.get("linear_beta")
                    new_args = (*new_args, node.args[2], linear_beta)

            new_kwargs = dict(matmul_node.kwargs)
            if node.target == torch.ops.tensor_cast.clamped_swiglu.default:
                limit = node.args[2] if len(node.args) > 2 else node.kwargs.get("limit")
                if not isinstance(limit, (int, float)) or "swiglu_limit" in new_kwargs:
                    continue
                if not any(arg.name == "swiglu_limit" for arg in fused_target._schema.arguments):
                    continue
                new_kwargs["swiglu_limit"] = float(limit)

            with graph.inserting_before(node):
                fused_node = graph.create_node(
                    "call_function",
                    fused_target,
                    args=new_args,
                    kwargs=new_kwargs,
                )

            if post_quant_match is not None:
                # The native MX kernel already produces the payload/scale
                # pair that the following dynamic quantization would create.
                # Replacing the tuple preserves existing getitem users for
                # payload and scale without materializing a BF16 intermediate.
                fused_node.meta.update(post_quant_node.meta)
                post_quant_node.replace_all_uses_with(fused_node)
            else:
                # Replace all uses of the SwiGLU node with the fused node.
                node.replace_all_uses_with(fused_node)
            modified = True

        if modified:
            stable_topo_sort(gm)
            gm.graph.eliminate_dead_code()
            gm.graph.lint()
            gm.recompile()

        return gm

    def _is_valid_swiglu_start(self, node: fx.Node) -> bool:
        """Check for a standard or clamped SwiGLU call."""
        if node.op != "call_function":
            return False
        if node.target == torch.ops.tensor_cast.swiglu.default:
            return len(node.args) == 2
        if node.target == torch.ops.tensor_cast.clamped_swiglu.default:
            return len(node.args) in (2, 3)
        return node.target == torch.ops.tensor_cast.situ.default and len(node.args) in (3, 4)

    def _is_valid_getitem_pair(self, gate_node: fx.Node, up_node: fx.Node) -> bool:
        """Check if nodes are two getitem operations with indices 0 and 1."""
        if not isinstance(gate_node, fx.Node) or not isinstance(up_node, fx.Node):
            return False

        if gate_node.target != operator.getitem or up_node.target != operator.getitem:
            return False

        # getitem args are typically (source_node, index)
        if len(gate_node.args) != 2 or len(up_node.args) != 2:
            return False

        idx_gate = gate_node.args[1]
        idx_up = up_node.args[1]

        # Must be indices 0 and 1 (order does not matter)
        indices = sorted([idx_gate, idx_up])
        return indices == [0, 1]

    def _is_valid_split_node(self, split_node: fx.Node, up_node: fx.Node) -> bool:
        """
        Validate split node, compatible with both split.Tensor and split_with_sizes.
        Example split.Tensor: target=torch.ops.aten.split.Tensor, args=(768, -1)
        """
        if not isinstance(split_node, fx.Node):
            return False

        # Ensure up_node also originates from the same split_node
        if up_node.args[0] != split_node:
            return False

        target = split_node.target

        # Case A: aten.split_with_sizes.default
        if target == torch.ops.aten.split_with_sizes.default:
            # Args are typically (input, sizes_list, dim)
            if len(split_node.args) < 3:
                return False
            dim = split_node.args[2] if len(split_node.args) > 2 else 0
            sizes = split_node.args[1]

            # Verify split occurs on the last dimension (-1)
            try:
                input_tensor = split_node.args[0]
                if "val" in input_tensor.meta:
                    max_dim = input_tensor.meta["val"].dim() - 1
                    if dim not in [-1, max_dim]:
                        return False
                else:
                    if dim != -1:
                        return False
            except Exception:
                if dim != -1:
                    return False

            if isinstance(sizes, (list, tuple)) and len(sizes) == 2:
                return True
            return False

        # Case B: aten.split.Tensor
        elif target == torch.ops.aten.split.Tensor:
            # Args are typically (input, split_size, dim)
            if len(split_node.args) < 3:
                return False

            dim = split_node.args[2]

            # Verify dimension is the last one (-1)
            if dim != -1:
                try:
                    if "val" in split_node.meta:
                        max_dim = split_node.meta["val"].dim() - 1
                        if dim != max_dim:
                            return False
                    else:
                        return False  # Conservative rejection if meta info is missing
                except Exception:
                    return False

            # Verify split count implicitly via user count check (performed earlier)
            # split.Tensor(size, dim) splits into N chunks; we expect exactly 2 users (gate, up)
            return True

        return False

    def _is_valid_matmul_node(self, node: fx.Node) -> bool:
        """Check if the node is a supported grouped_matmul variant."""
        if not isinstance(node, fx.Node):
            return False
        if node.op != "call_function":
            return False
        return node.target in self._op_map or node.target in self._post_quant_ops

    def _check_user_counts(self, split_node: fx.Node, gate_node: fx.Node, up_node: fx.Node) -> bool:
        """
        Ensure intermediate nodes are not used by other operations to guarantee fusion safety.
        """
        # split node must only be used by the two getitem nodes
        if len(split_node.users) != 2:
            return False
        # getitem nodes must only be used by the swiglu node
        if len(gate_node.users) != 1 or len(up_node.users) != 1:
            return False
        return True

    def _get_post_swiglu_mx_quant(
        self,
        swiglu_node: fx.Node,
        matmul_node: fx.Node,
    ) -> tuple[fx.Node, int] | None:
        """Return a directly-following quant node for the same MX format."""
        targets = self._post_quant_ops.get(matmul_node.target)
        if targets is None:
            return None
        quant_target, _ = targets
        users = list(swiglu_node.users)
        if len(users) != 1:
            return None
        quant_node = users[0]
        if (
            quant_node.op != "call_function"
            or quant_node.target != quant_target
            or not quant_node.args
            or quant_node.args[0] is not swiglu_node
        ):
            return None
        group_size = quant_node.kwargs.get("group_size")
        if group_size is None and len(quant_node.args) > 1:
            group_size = quant_node.args[1]
        if not isinstance(group_size, int) or group_size <= 0:
            return None
        if quant_target == torch.ops.tensor_cast.dynamic_quantize_mxfp8.default:
            gate, up = swiglu_node.args[:2]
            if (gate.args[1], up.args[1]) != (0, 1) or group_size != MXFP8_GROUP_SIZE:
                return None
            split = gate.args[0]
            if split.target == torch.ops.aten.split_with_sizes.default:
                first, second = split.args[1]
                if not statically_known_true(first == second):
                    return None
            else:
                output = matmul_node.meta.get("val", matmul_node.meta.get("tensor_meta"))
                if output is None or not statically_known_true(output.shape[-1] == 2 * split.args[1]):
                    return None
        return quant_node, group_size
