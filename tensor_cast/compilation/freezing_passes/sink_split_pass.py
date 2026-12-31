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
import operator
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.fx as fx
from torch.fx.node import Argument, Node, Target

from ... import ops  # noqa: F401
from ...ops.swiglu import is_valid_swiglu_step_limit
from ..pass_base import TensorCastGraphModulePass
from ..topo_sort import stable_topo_sort
from ..utils import get_node_shape, is_non_scalar_tensor_node, maybe_copy_meta

logger = logging.getLogger(__name__)


def _is_split_with_sizes_node(node: Node) -> bool:
    return node.target == torch.ops.aten.split_with_sizes.default


def _get_num_split_users(split_node: Node) -> int:
    return sum(user.target == operator.getitem for user in split_node.users)


def _get_getitem_sizes(split_node: Node) -> Dict[int, Argument]:
    getitem_sizes = {}
    split_sizes = split_node.args[1]
    assert isinstance(split_sizes, (list, tuple))
    for user in split_node.users:
        if user.target == operator.getitem:
            index = user.args[1]
            assert isinstance(index, int) and index < len(split_sizes), index
            getitem_sizes[index] = split_sizes[index]
    return getitem_sizes


def _is_cat_node(node: Node) -> bool:
    return node.target in (
        torch.ops.aten.cat.default,
        torch.ops.tensor_cast.cat.default,
    )


def _is_leading_token_split(node: Node) -> bool:
    # Re-splitting a contiguous batched output must leave each partition
    # contiguous, just like the original activation output.
    return not node.kwargs and (len(node.args) == 2 or (len(node.args) == 3 and node.args[2] == 0))


def _required_swiglu_step_indices(split_node: Node) -> List[int]:
    # Only literal zero-size partitions may lack a consuming expert; unknown
    # sizes must still be represented. The output rewrite skips zero sizes.
    return [index for index, size in enumerate(split_node.args[1]) if type(size) is not int or size != 0]


def _same_swiglu_step_limit(nodes: List[Node]) -> bool:
    if not all(len(node.args) == 3 and not node.kwargs and is_valid_swiglu_step_limit(node.args[2]) for node in nodes):
        return False
    return all(node.args[2] == nodes[0].args[2] for node in nodes)


@dataclass
class _SwigluSinkMatch:
    """A per-expert SwiGLU pair whose token split can be sunk."""

    swiglu_node: Node
    gate_getitem: Node
    up_getitem: Node
    expert_index: int


@dataclass
class SinkConfig:
    """
    Configuration for a sinkable operation.

    Attributes:
        source_op: The source op type that we support to be rewritten into
                   a single op and allows the split op to sink.
        split_input_indices: Which input args (by index) of the Source Op
                             are allowed to be split.
        split_output_indices: Which output args (by index) of the Source Op
                              should be split after sinking.
        rewrite_op: The target op (Rewrite Op) to rewrite to.
                    If None, Source Op == Rewrite Op.
        custom_arg_builder: Custom function to build args for the Rewrite Op.
        extra_check: Extra check function to validate a match.
    """

    source_op: Target
    split_input_indices: Set[int] = field(default_factory=set)
    split_output_indices: Set[int] = field(default_factory=set)
    rewrite_op: Optional[Target] = None
    custom_arg_builder: Optional[Callable] = None
    extra_check: Optional[Callable] = None

    # These fields are populated automatically from the op schema
    rewrite_input_types: List[type] = field(init=False, default_factory=list)
    rewrite_output_types: List[type] = field(init=False, default_factory=list)

    @staticmethod
    def _get_py_type_from_schema_type(schema_type: torch._C.Type) -> type:
        type_str = str(schema_type)

        if type_str.startswith("List["):
            return list
        if "Tensor" in type_str:
            return torch.Tensor
        if type_str == "int" or "SymInt" in type_str:
            return int
        if type_str == "float":
            return float
        if type_str == "bool":
            return bool
        if type_str == "str":
            return str
        if type_str == "ScalarType" or "dtype" in type_str:
            return torch.dtype
        if type_str == "None":
            return type(None)
        if "Scalar" in type_str:
            return float

        return object

    def __post_init__(self):
        schema_op_target = self.rewrite_op or self.source_op
        assert hasattr(schema_op_target, "_schema")
        schema = schema_op_target._schema

        # Populate rewrite_input_types
        self.rewrite_input_types = [self._get_py_type_from_schema_type(arg.type) for arg in schema.arguments]

        # Populate rewrite_output_types
        self.rewrite_output_types = [self._get_py_type_from_schema_type(ret.type) for ret in schema.returns]


@dataclass
class Match:
    """
    A match of sinkable split pattern, i.e. a group of source ops connected
    to split nodes and can be rewritten to a single op.
    """

    op_config: SinkConfig
    source_op_group: List[Node]
    """A group of nodes that are connected to a single split node via getitems"""
    split_args: Dict[int, Node]
    """split args: mapping from arg index to the split node"""
    uniform_args: Dict[int, Argument]
    """uniform args: mapping from arg index to the uniform arg node"""
    uniform_kwargs: Dict[str, Argument]


class SinkSplitPass(TensorCastGraphModulePass):
    _sink_config_registry: Dict[Target, SinkConfig] = {}
    _sink_config_registry_populated: bool = False

    @classmethod
    def _populate_registry(cls):
        if cls._sink_config_registry_populated:
            return
        cls._sink_config_registry_populated = True

        # The reason why we need these custom arg builders is that the args
        # do not match between the grouped ops and the original ops.
        def mm_arg_builder(graph, match):
            source_op_group = match.source_op_group
            x_list = [source_op.args[0] for source_op in source_op_group]
            w_list = [source_op.args[1] for source_op in source_op_group]
            bias_list = [None] * len(source_op_group)
            return (x_list, w_list, bias_list), {}

        def addmm_arg_builder(graph, match):
            source_op_group = match.source_op_group
            x_list = [source_op.args[1] for source_op in source_op_group]
            w_list = [source_op.args[2] for source_op in source_op_group]
            bias_list = [source_op.args[0] for source_op in source_op_group]
            return (x_list, w_list, bias_list), {}

        def hif8_arg_builder(graph, match):
            # Linear uses x_scale,w_scale; GMM uses w_scale,x_scale.
            # The generic builder copies positional arguments and would swap
            # token and channel scales, despite their similar storage dtypes.
            nodes = match.source_op_group
            args = [[node.args[i] for node in nodes] for i in (0, 1, 3, 2, 4)]
            return (*args, nodes[0].args[5]), {}

        def _normalized_dim(dim: int, input_node: Node) -> int:
            """Resolve a split dimension against the input tensor's rank.

            Negative dims (e.g. -1) and their positive equivalents (e.g. 1 on a
            rank-2 tensor) refer to the same axis. Without normalization the raw
            comparison below treats ``1 != -1`` as different dims and wrongly
            allows sinking a split through a child split that is actually on the
            SAME axis, producing an invalid re-split with mismatched sizes.
            """
            shape = get_node_shape(input_node)
            if shape is not None and len(shape) > 0:
                return dim % len(shape)
            return dim

        def split_with_sizes_extra_check(split_node, source_op_group, split_args, uniform_args, template_kwargs):
            """Extra check for split_with_sizes op to be sunk. Only allow
            different split dim from the split node.
            """
            source_op = source_op_group[0]
            assert _is_split_with_sizes_node(source_op) or source_op.target == torch.ops.aten.split.Tensor, (
                f"Assertion failed: expected operator is 'split_with_sizes' or 'split'."
                f"The operator currently executed is: {source_op.target}. Please check if the correct operator is used."
            )
            split_dim = split_node.args[2] if len(split_node.args) > 2 else 0
            source_op_split_dim = source_op.args[2] if len(source_op.args) > 2 else 0
            split_dim = _normalized_dim(split_dim, split_node.args[0])
            source_op_split_dim = _normalized_dim(source_op_split_dim, source_op.args[0])
            return split_dim != source_op_split_dim

        # Helper to safely add ops to the config map
        def add_config(source_op, *config_args):
            cls._sink_config_registry[source_op] = SinkConfig(source_op, *config_args)

        # TODO(jgong5): for most of the ops below, we should add an extra check to make sure
        #  the values match in their uniform args.
        # Unary ops
        unary_ops = [
            torch.ops.prims.convert_element_type.default,
            torch.ops.aten.sigmoid.default,
            torch.ops.tensor_cast.all_reduce.default,
        ]
        for op in unary_ops:
            add_config(op, {0}, {0})
        add_config(
            torch.ops.aten.split_with_sizes.default,
            {0},
            {0},
            None,
            None,
            split_with_sizes_extra_check,
        )
        add_config(
            torch.ops.aten.split.Tensor,
            {0},
            {0},
            None,
            None,
            split_with_sizes_extra_check,
        )

        # Binary ops (gate/up split consumers; m3_* must match swiglu for sink_split rewrite)
        binary_ops = [
            torch.ops.aten.mul.Tensor,
            torch.ops.tensor_cast.swiglu.default,
            torch.ops.tensor_cast.clamped_swiglu.default,
            torch.ops.tensor_cast.m3_swiglu.default,
            # SiTU activation (Kimi K3) — same split consumer shape as swiglu:
            # consumes two getitems of a single split, outputs one tensor.
            torch.ops.tensor_cast.situ.default,
        ]
        for op in binary_ops:
            add_config(op, {0, 1}, {0})

        def swiglu_step_extra_check(split_node, source_op_group, split_args, uniform_args, template_kwargs):
            # A pointwise activation may only be batched when both operands carry
            # identical token partitions, paired in expert-index order.
            if split_args.keys() != {0, 1}:
                return False
            gate_split, up_split = split_args[0], split_args[1]
            if not (
                _is_leading_token_split(gate_split)
                and _is_leading_token_split(up_split)
                and gate_split.args[1:] == up_split.args[1:]
            ):
                return False
            required_indices = _required_swiglu_step_indices(gate_split)
            return len(required_indices) == len(source_op_group) and all(
                node.args[0].args[1] == node.args[1].args[1] == index
                for index, node in zip(required_indices, source_op_group)
            )

        add_config(torch.ops.tensor_cast.swiglu_step.default, {0, 1}, {0}, None, None, swiglu_step_extra_check)

        # Quantization ops
        add_config(torch.ops.tensor_cast.quantize.default, {0}, {0})
        add_config(
            torch.ops.tensor_cast.dynamic_quantize_asymmetric.default,
            {0},
            {0, 1, 2},
        )
        add_config(
            torch.ops.tensor_cast.dynamic_quantize_symmetric.default,
            {0},
            {0, 1},
        )

        def mx_quant_extra_check(split_node, source_op_group, split_args, uniform_args, template_kwargs):
            # Split payload and scales together along tokens to preserve MX block boundaries.
            dim = split_node.args[2] if len(split_node.args) > 2 else 0
            return _normalized_dim(dim, split_node.args[0]) == 0

        add_config(torch.ops.tensor_cast.dynamic_quantize_mxfp4.default, {0}, {0, 1}, None, None, mx_quant_extra_check)
        add_config(torch.ops.tensor_cast.dynamic_quantize_mxfp8.default, {0}, {0, 1}, None, None, mx_quant_extra_check)

        def hif8_quant_extra_check(split_node, source_op_group, split_args, uniform_args, template_kwargs):
            source = source_op_group[0]
            per_token = source.args[1] if len(source.args) > 1 else source.kwargs.get("per_token", True)
            split_dim = split_node.args[2] if len(split_node.args) > 2 else 0
            split_dim = _normalized_dim(split_dim, split_node.args[0])
            # Per-tensor reductions cannot be moved across expert splits.
            return per_token and split_dim == 0

        add_config(
            torch.ops.tensor_cast.dynamic_quantize_hif8.default,
            {0},
            {0, 1},
            None,
            None,
            hif8_quant_extra_check,
        )

        # Matmul Ops
        add_config(
            torch.ops.aten.mm.default,
            {0},
            {0},
            torch.ops.tensor_cast.grouped_matmul.default,
            mm_arg_builder,
        )
        add_config(
            torch.ops.aten.addmm.default,
            {1},
            {0},
            torch.ops.tensor_cast.grouped_matmul.default,
            addmm_arg_builder,
        )
        add_config(
            torch.ops.tensor_cast.static_quant_linear.default,
            {0, 4, 5},
            {0},
            torch.ops.tensor_cast.grouped_matmul_quant.default,
        )
        add_config(
            torch.ops.tensor_cast.static_quant_linear_int4.default,
            {0, 4, 5},
            {0},
            torch.ops.tensor_cast.grouped_matmul_quant_int4.default,
        )
        add_config(
            torch.ops.tensor_cast.fp8_linear.default,
            {0, 2},
            {0},
            torch.ops.tensor_cast.grouped_matmul_fp8.default,
        )
        add_config(
            torch.ops.tensor_cast.hif8_linear.default,
            {0, 2},
            {0},
            torch.ops.tensor_cast.grouped_matmul_hif8.default,
            hif8_arg_builder,
        )
        add_config(
            torch.ops.tensor_cast.w4a4_mxfp_linear.default,
            {0, 2},
            {0},
            torch.ops.tensor_cast.grouped_matmul_mxfp4.default,
        )
        add_config(
            torch.ops.tensor_cast.w8a8_mxfp_linear.default,
            {0, 2},
            {0},
            torch.ops.tensor_cast.grouped_matmul_mxfp8.default,
        )
        add_config(
            torch.ops.tensor_cast.w4a8_mxfp_linear.default,
            {0, 2},
            {0},
            torch.ops.tensor_cast.grouped_matmul_w4a8_mxfp.default,
            hif8_arg_builder,
        )

    @staticmethod
    def _collapse_split_tree(graph: fx.Graph) -> bool:
        """
        Collapses trees of torch.ops.aten.split_with_sizes.default into a single split.

        Criteria for collapsing:
        1. Operations must be split_with_sizes.default.
        2. Operations must act on the same dimension.
        3. Intermediate 'getitem' nodes must be consumed EXCLUSIVELY by the child split.
        (If an intermediate tensor is used elsewhere, we cannot flatten it without
            introducing a complex 'cat' or breaking the other usage).
        """

        # --- Inner Helper Functions ---
        def _find_getitem_user(node: Node, index: int) -> Optional[torch.fx.Node]:
            """Find the getitem node that extracts 'index' from 'node'."""
            for user in node.users:
                if user.target == operator.getitem and user.args[1] == index:
                    return user
            return None

        def _is_input_from_another_split(split_node: Node) -> bool:
            """Check if the input tensor to this split comes from a getitem of another split."""
            inp = split_node.args[0]
            if not isinstance(inp, Node):
                return False

            # Is input a getitem?
            if inp.target == operator.getitem:
                parent_of_inp = inp.args[0]
                assert isinstance(parent_of_inp, Node)
                return _is_split_with_sizes_node(parent_of_inp)
            return False

        def _expand_branch(
            getitem_node: Node,
            current_size: int,
            root_dim: int,
            nodes_to_purge: List[Node],
        ) -> Tuple[List[Tuple[int, Optional[Node]]], bool]:
            """
            Recursively checks if a getitem node feeds into another compatible split.

            Args:
                nodes_to_purge: A list to collect nodes that will be removed if the rewrite happens.

            Returns:
                leaves: List of (size, node_to_replace)
                expanded: Boolean, true if we successfully descended into a child split.
            """

            nodes_to_purge.append(getitem_node)  # Will be replaced, so mark for deletion

            # Constraint 1: If the intermediate tensor is used by anything OTHER than
            # a single split node, we cannot collapse it (without adding 'cat' ops).
            # We strictly check if it has exactly one user.
            if len(getitem_node.users) != 1:
                return [(current_size, getitem_node)], False

            user = next(iter(getitem_node.users))

            # Constraint 2: User must be a split_with_sizes
            if not _is_split_with_sizes_node(user):
                return [(current_size, getitem_node)], False

            # Constraint 3: Dimensions must match
            child_dim = user.args[2] if len(user.args) > 2 else 0
            child_sizes = user.args[1]

            if child_dim != root_dim:
                return [(current_size, getitem_node)], False

            # We found a collapsible child split!
            # Mark the child split for deletion
            nodes_to_purge.append(user)

            leaves = []

            for i, size in enumerate(child_sizes):
                child_getitem = _find_getitem_user(user, i)
                if child_getitem is None:
                    leaves.append((size, None))
                else:
                    # Recurse further
                    sub_leaves, _ = _expand_branch(child_getitem, size, root_dim, nodes_to_purge)
                    leaves.extend(sub_leaves)

            return leaves, True

        changed = False
        for node in list(graph.nodes):
            if not _is_split_with_sizes_node(node):
                continue

            # Check if this node is a child of another split-tree we would have processed.
            if _is_input_from_another_split(node):
                continue

            # We have a potential root. Let's try to flatten the tree starting here.
            root_split = node

            # Get arguments: input_tensor, split_sizes, dim
            root_dim = root_split.args[2] if len(root_split.args) > 2 else 0
            current_sizes = root_split.args[1]

            # Recursive collection
            leaves = []
            nodes_to_purge = [root_split]  # We aim to delete the root split as well
            has_nested_splits = False

            # Iterate through the current split's logical outputs
            for i, size in enumerate(current_sizes):
                # Find the getitem node corresponding to this index
                getitem_node = _find_getitem_user(root_split, i)

                if getitem_node is None:
                    leaves.append((size, None))
                    continue

                # Check if this branch can be expanded
                branch_leaves, branch_expanded = _expand_branch(getitem_node, size, root_dim, nodes_to_purge)
                leaves.extend(branch_leaves)
                if branch_expanded:
                    has_nested_splits = True

            # If no nested splits were found, do nothing for this root
            if not has_nested_splits:
                continue

            changed = True
            # --- REWRITING THE GRAPH ---
            with graph.inserting_after(root_split):
                # Calculate new sizes
                new_sizes = [leaf[0] for leaf in leaves]

                # Create the new split node
                new_split = graph.call_function(
                    torch.ops.aten.split_with_sizes.default,
                    args=(root_split.args[0], new_sizes, root_dim),
                )
                new_split.meta = root_split.meta  # Copy metadata if exists

                # Rewire users
                for idx, (_, old_getitem) in enumerate(leaves):
                    if old_getitem is None:
                        continue

                    # Create a new getitem for this leaf
                    with graph.inserting_after(new_split):
                        new_getitem = graph.call_function(operator.getitem, args=(new_split, idx))

                    # Replace all usages of the old leaf node with the new one
                    # This makes 'old_getitem' have 0 users.
                    old_getitem.replace_all_uses_with(new_getitem)

            # Erase the old nodes. We iterate in reverse order (Bottom-Up).
            # This ensures that by the time we reach a parent node (like a split),
            # its children (getitems) have already been erased, so the parent has 0 users.
            for node_to_erase in reversed(nodes_to_purge):
                assert len(node_to_erase.users) == 0
                graph.erase_node(node_to_erase)

        return changed

    @staticmethod
    def _collapse_cat_tree(graph: fx.Graph) -> bool:
        """
        Collapses trees of torch.ops.aten.cat.default into a single cat.

        Criteria:
        1. Operations must be cat.default.
        2. Same dimension.
        3. Intermediate cat nodes must be consumed EXCLUSIVELY by the parent cat.
        """

        def _flatten_inputs(input_node: Node, root_dim: int, nodes_to_purge: List[Node]) -> Tuple[List[Node], bool]:
            """
            Recursively checks if an input node is a compatible cat node.
            Returns (flattened_input_list, was_expanded).
            """
            # Check basic compatibility
            if not isinstance(input_node, Node):
                return [input_node], False
            if not _is_cat_node(input_node):
                return [input_node], False
            if len(input_node.users) != 1:
                return [input_node], False

            # Check dimension
            # cat args: (tensors, dim=0)
            child_dim = input_node.args[1] if len(input_node.args) > 1 else 0

            if child_dim != root_dim:
                return [input_node], False

            # It is collapsible!
            nodes_to_purge.append(input_node)
            child_inputs_list = input_node.args[0]

            flattened_inputs = []
            # We don't need to track if children expanded, just that THIS node expanded

            for child_input in child_inputs_list:
                # Recurse upwards
                sub_inputs, _ = _flatten_inputs(child_input, root_dim, nodes_to_purge)
                flattened_inputs.extend(sub_inputs)

            return flattened_inputs, True

        # We process nodes. Because we collapse inputs (upwards), standard iteration works fine.
        # If we process a downstream CAT, it will recursively pull in upstream CATs.
        changed = False
        for node in reversed(list(graph.nodes)):
            if not _is_cat_node(node):
                continue

            root_cat = node
            root_dim = root_cat.args[1] if len(root_cat.args) > 1 else 0
            current_inputs = root_cat.args[0]

            nodes_to_purge = []
            new_inputs = []
            has_nested_cats = False

            for inp in current_inputs:
                flattened, expanded = _flatten_inputs(inp, root_dim, nodes_to_purge)
                new_inputs.extend(flattened)
                if expanded:
                    has_nested_cats = True

            if not has_nested_cats:
                continue

            changed = True
            # Rewrite
            with graph.inserting_after(root_cat):
                new_cat = graph.call_function(torch.ops.tensor_cast.cat.default, args=(new_inputs, root_dim))
                new_cat.meta = root_cat.meta

                root_cat.replace_all_uses_with(new_cat)
                # The root cat is now unused, mark for deletion
                nodes_to_purge.append(root_cat)

            # Cleanup
            for node_to_erase in reversed(nodes_to_purge):
                assert len(node_to_erase.users) == 0
                graph.erase_node(node_to_erase)

        return changed

    @staticmethod
    def _cancel_split_concat(graph: fx.Graph):
        """Remove the paired split-concat patterns in the graph."""
        nodes_to_clean = set()
        for cat_node in graph.nodes:
            if not _is_cat_node(cat_node):
                continue

            tensors_arg = cat_node.args[0]
            assert isinstance(tensors_arg, (list, tuple))
            assert len(tensors_arg) > 0

            if not all(isinstance(n, Node) for n in tensors_arg):
                continue

            first_input = tensors_arg[0]
            if first_input.target != operator.getitem:
                continue

            split_node = first_input.args[0]
            if not _is_split_with_sizes_node(split_node):
                continue

            if len(tensors_arg) != len(split_node.users):
                continue

            # cat is the only user of split-getitems
            is_valid_pattern = True
            for node in tensors_arg:
                if not (node.target == operator.getitem and node.args[0] == split_node and len(node.users) == 1):
                    is_valid_pattern = False
                    break

            if not is_valid_pattern:
                continue

            # getitem nodes used by cat cover all items of split outputs
            sorted_tensors_arg = sorted(tensors_arg, key=lambda n: n.args[1])
            for i, node in enumerate(sorted_tensors_arg):
                if node.args[1] != i:
                    is_valid_pattern = False
                    break

            if not is_valid_pattern:
                continue

            split_dim = split_node.args[2] if len(split_node.args) > 2 else 0
            cat_dim = cat_node.args[1] if len(cat_node.args) > 1 else 0

            if split_dim != cat_dim:
                continue

            input_tensor = split_node.args[0]
            cat_node.replace_all_uses_with(input_tensor)

            nodes_to_clean.add(cat_node)
            nodes_to_clean.add(split_node)
            nodes_to_clean.update(tensors_arg)

        for node in reversed(graph.nodes):
            if node in nodes_to_clean:
                graph.erase_node(node)

        return len(nodes_to_clean) > 0

    @staticmethod
    def _find_split_getitem(split_node: Node, index: int) -> Optional[Node]:
        for user in split_node.users:
            if user.target == operator.getitem and len(user.args) == 2 and user.args[1] == index:
                return user
        return None

    @classmethod
    def _get_sibling_swiglu_split(cls, split_node: Node) -> Optional[Node]:
        """Find the matching expert-token split on SwiGLU's up branch."""
        parent_getitem = split_node.args[0]
        if not (
            isinstance(parent_getitem, Node)
            and parent_getitem.target == operator.getitem
            and len(parent_getitem.args) == 2
            and isinstance(parent_getitem.args[0], Node)
            and _is_split_with_sizes_node(parent_getitem.args[0])
            and parent_getitem.args[1] == 0
        ):
            return None

        hidden_split = parent_getitem.args[0]
        sibling_getitem = cls._find_split_getitem(hidden_split, 1)
        if sibling_getitem is None:
            return None

        split_dim = split_node.args[2] if len(split_node.args) > 2 else 0
        siblings = [
            user
            for user in sibling_getitem.users
            if _is_split_with_sizes_node(user)
            and (user.args[2] if len(user.args) > 2 else 0) == split_dim
            and user.args[1] == split_node.args[1]
        ]
        return siblings[0] if len(siblings) == 1 else None

    @classmethod
    def _match_swiglu_group(cls, graph: fx.Graph, split_node: Node) -> Optional[List[_SwigluSinkMatch]]:
        """Match SwiGLUs below sibling token splits of a gate/up split."""
        sibling_split = cls._get_sibling_swiglu_split(split_node)
        if sibling_split is None:
            return None

        matches = []
        for node in graph.nodes:
            if not (
                (node.target == torch.ops.tensor_cast.swiglu.default and len(node.args) == 2)
                or (node.target == torch.ops.tensor_cast.swiglu_step.default and len(node.args) == 3)
                or (node.target == torch.ops.tensor_cast.clamped_swiglu.default and len(node.args) >= 2)
            ):
                continue
            gate_getitem, up_getitem = node.args[:2]
            if not (
                isinstance(gate_getitem, Node)
                and isinstance(up_getitem, Node)
                and gate_getitem.target == operator.getitem
                and up_getitem.target == operator.getitem
                and gate_getitem.args[0] == split_node
                and up_getitem.args[0] == sibling_split
                and gate_getitem.args[1] == up_getitem.args[1]
                and len(gate_getitem.users) == 1
                and len(up_getitem.users) == 1
                and isinstance(gate_getitem.args[1], int)
            ):
                continue
            matches.append(_SwigluSinkMatch(node, gate_getitem, up_getitem, gate_getitem.args[1]))

        if not matches:
            return None
        first = matches[0].swiglu_node

        def _swiglu_signature(node: Node):
            # Clamped SwiGLU exposes the same limit whether passed positionally
            # or as the keyword-only ``limit`` argument; normalize it before
            # comparing experts so mixed call forms with equal limits can sink.
            if node.target == torch.ops.tensor_cast.clamped_swiglu.default:
                limit = node.args[2] if len(node.args) > 2 else node.kwargs.get("limit")
                other_kwargs = tuple(sorted((key, value) for key, value in node.kwargs.items() if key != "limit"))
                return node.target, limit, other_kwargs
            return node.target, tuple(node.args[2:]), tuple(sorted(node.kwargs.items()))

        first_signature = _swiglu_signature(first)
        if any(_swiglu_signature(match.swiglu_node) != first_signature for match in matches[1:]):
            return None
        split_indices = {user.args[1] for user in split_node.users if user.target == operator.getitem}
        sibling_indices = {user.args[1] for user in sibling_split.users if user.target == operator.getitem}
        matched_indices = {match.expert_index for match in matches}
        if split_indices != sibling_indices or matched_indices != split_indices:
            return None
        if any(match.swiglu_node.target == torch.ops.tensor_cast.swiglu_step.default for match in matches):
            if not (
                _is_leading_token_split(split_node)
                and _is_leading_token_split(sibling_split)
                and all(match.swiglu_node.target == torch.ops.tensor_cast.swiglu_step.default for match in matches)
                and matched_indices == set(_required_swiglu_step_indices(split_node))
                and len(matches) == len(matched_indices)
                and _same_swiglu_step_limit([match.swiglu_node for match in matches])
            ):
                return None
        return matches

    @staticmethod
    def _rewrite_swiglu_group(graph: fx.Graph, matches: List[_SwigluSinkMatch]):
        """Move the expert-token split after a single gate/up SwiGLU."""
        matches = sorted(matches, key=lambda match: match.expert_index)
        template = matches[0]
        token_split = template.gate_getitem.args[0]
        gate = token_split.args[0]
        sibling_token_split = template.up_getitem.args[0]
        up = sibling_token_split.args[0]
        assert isinstance(gate, Node) and isinstance(up, Node)
        split_dim = token_split.args[2] if len(token_split.args) > 2 else 0

        with graph.inserting_before(template.swiglu_node):
            swiglu = graph.call_function(
                template.swiglu_node.target,
                args=(gate, up, *template.swiglu_node.args[2:]),
                kwargs=template.swiglu_node.kwargs,
            )
            split = graph.call_function(
                torch.ops.aten.split_with_sizes.default,
                args=(swiglu, token_split.args[1], split_dim),
            )
        for match in matches:
            with graph.inserting_after(split):
                getitem = graph.call_function(operator.getitem, args=(split, match.expert_index))
                maybe_copy_meta(getitem, match.swiglu_node)
            match.swiglu_node.replace_all_uses_with(getitem)
            graph.erase_node(match.swiglu_node)

    @staticmethod
    def _check_pattern(split_node: Node, op_registry: Dict[Target, SinkConfig]) -> List[Match]:
        """
        Checks if the users of a split_node match the sinking criteria.
        """

        def uniform_arg_match(left, right) -> bool:
            """Matching rule for non-split args:
            1. Shape matches for Tensor args.
            2. Value matches for non-Tensor args.
            """
            if isinstance(left, Node) and isinstance(right, Node):
                shape_left = get_node_shape(left)
                shape_right = get_node_shape(right)
                return shape_left is not None and shape_right is not None and shape_left == shape_right
            else:
                return left == right

        def get_source_op_groups() -> List[List[Node]]:
            """Get groups of source ops from the users of a split node. Ops in each group have the same target.
            Returns:
                List[List[Node]]: A list of source op groups, each group is a list of source op nodes.
            """
            source_op_groups: List[List[Node]] = []
            assert isinstance(split_node.args[1], (list, tuple))
            if len(split_node.args[1]) == 1:
                return source_op_groups
            num_split_users = _get_num_split_users(split_node)
            if num_split_users == 0:
                return source_op_groups
            getitem_nodes = sorted(
                (user for user in split_node.users if user.target == operator.getitem),
                key=lambda node: node.args[1],
            )

            # Group source ops by their target
            target_to_group: Dict[Target, List[Node]] = {}
            for getitem_node in getitem_nodes:
                for user in getitem_node.users:
                    group = target_to_group.setdefault(user.target, [])
                    group.append(user)

            # Check that every user uses its getitem at the *same argument position*.
            # This pattern is required for "grouped" fusion (e.g., grouped_matmul).
            #
            # Valid example (multiple ops, same arg position):
            #   a, b = split(x)  # split produces 2 getitem nodes
            #   y1 = linear(a)   # a is at args[0] of linear1
            #   y2 = linear(b)   # b is at args[0] of linear2 → same position → OK
            #
            # Invalid (SwiGLU pattern):
            #   a, b = split(x)  # split produces 2 getitem nodes
            #   y = swiglu(a, b) # 1 op uses 2 getitems → filtered out
            source_op_groups = []
            for group in target_to_group.values():
                if len(group) != num_split_users:
                    continue

                arg_pos_set = set()
                for user_node in group:
                    if user_node.op != "call_function":
                        break

                    current_pos = []
                    for arg_idx, arg in enumerate(user_node.args):
                        if (
                            isinstance(arg, Node)
                            and arg.target == operator.getitem
                            and len(arg.args) > 0
                            and arg.args[0] == split_node
                        ):
                            current_pos.append(arg_idx)

                    if len(current_pos) != 1:
                        break

                    arg_pos_set.add(current_pos[0])
                    if len(arg_pos_set) > 1:
                        break
                if len(arg_pos_set) == 1:
                    source_op_groups.append(group)
            return source_op_groups

        matches = []
        source_op_groups = get_source_op_groups()
        if not source_op_groups:
            return matches
        for source_op_group in source_op_groups:
            source_op_target = source_op_group[0].target
            if source_op_target not in op_registry:
                continue
            if source_op_target == torch.ops.tensor_cast.swiglu_step.default and not _same_swiglu_step_limit(
                source_op_group
            ):
                continue

            op_config = op_registry[source_op_target]

            # Check Args
            template_source_op = source_op_group[0]
            template_args = template_source_op.args
            template_kwargs = template_source_op.kwargs

            split_args = {}
            uniform_args = {}
            matched = True
            # The default checking rules:
            # 1. For inputs that allow splitting, we check if they come from some split node.
            #    If all of the inputs come from the split node, we need all of them come from
            #    a single split node and use the getitem nodes in an ordered manner. Otherwise,
            #    we require all of them use the same node and treat them as uniform args.
            # 2. For inputs that don't allow splitting, we make sure their shapes match for
            #    tensors and values match for non-tensors.
            for i, arg_node in enumerate(template_args):
                if i in op_config.split_input_indices and is_non_scalar_tensor_node(arg_node):
                    if all(
                        isinstance(source_op.args[i], Node)
                        and source_op.args[i].target == operator.getitem
                        and len(source_op.args[i].args) > 0
                        and _is_split_with_sizes_node(source_op.args[i].args[0])
                        for source_op in source_op_group
                    ):
                        _split_node = arg_node.args[0]
                        if _get_num_split_users(_split_node) != len(source_op_group):
                            matched = False
                            break
                        for source_op in source_op_group:
                            _arg_node = source_op.args[i]
                            if _arg_node.args[0] != _split_node:
                                matched = False
                                break
                        if not matched:
                            break
                        split_args[i] = _split_node
                        continue
                    elif any(source_op.args[i] != arg_node for source_op in source_op_group):
                        matched = False
                        break
                uniform_args[i] = arg_node

            if not matched:
                continue

            for user in source_op_group[1:]:
                for i, val in uniform_args.items():
                    if not uniform_arg_match(user.args[i], val):
                        matched = False
                        break
                if not matched:
                    break
                if len(user.kwargs) != len(template_kwargs):
                    matched = False
                    break
                # NOTE: we assume all kwargs are uniform args here
                if not all(
                    uniform_arg_match(kwarg, template_kwarg)
                    for kwarg, template_kwarg in zip(user.kwargs.values(), template_kwargs.values())
                ):
                    matched = False
                    break

            if not matched:
                continue

            if op_config.extra_check and not op_config.extra_check(
                split_node, source_op_group, split_args, uniform_args, template_kwargs
            ):
                continue

            matches.append(
                Match(
                    op_config,
                    source_op_group,
                    split_args,
                    uniform_args,
                    dict(template_kwargs),
                )
            )

        return matches

    @staticmethod
    def _build_new_op(
        graph: fx.Graph,
        match: Match,
    ) -> Node:
        """
        Creates the new Rewrite Op node
        """
        source_op_group = match.source_op_group
        op_config = match.op_config
        split_args = match.split_args
        uniform_args = match.uniform_args
        uniform_kwargs = match.uniform_kwargs

        template_source_op = source_op_group[0]
        rewrite_op_target = op_config.rewrite_op or template_source_op.target

        if op_config.custom_arg_builder:
            new_op_args, new_op_kwargs = op_config.custom_arg_builder(graph, match)
        else:
            # Default arg building rule:
            # 1. For split args, use the split node's first output if the rewrite op
            #    expects a single tensor, else build a list of all split outputs.
            # 2. For uniform args, use the uniform node directly since we assume they are the same
            #    across all source ops.
            new_op_args = []
            for i, arg_type in enumerate(op_config.rewrite_input_types):
                if i >= len(template_source_op.args):
                    continue

                if arg_type == list and rewrite_op_target != template_source_op.target:  # noqa: E721
                    # when we use a different rewrite op which groups the input args
                    # into a list, such as grouped matmul, we need to build a list of split outputs.
                    arg_list = [source_op.args[i] for source_op in source_op_group]
                    new_op_args.append(arg_list)
                else:
                    if i in split_args:
                        new_op_args.append(split_args[i].args[0])
                    else:
                        assert i in uniform_args
                        uniform_node = uniform_args[i]
                        new_op_args.append(uniform_node)

            new_op_args = tuple(new_op_args)
            new_op_kwargs = uniform_kwargs

        with graph.inserting_before(template_source_op):
            new_op_node = graph.call_function(rewrite_op_target, args=new_op_args, kwargs=new_op_kwargs)
        return new_op_node

    def _rewrite_outputs(
        self,
        graph: fx.Graph,
        match: Match,
        rewrite_op: Node,
    ):
        """
        Rewrites the outputs of the new Rewrite Op node.
        We build new split nodes on outputs that are marked as split outputs in the config.
        For other outputs, we directly replace the old uses to use the new single output.
        """
        source_op_group = match.source_op_group

        # we assume the output splits share the same split dim as the input ones
        assert match.split_args
        split_node = next(iter(match.split_args.values()))
        split_sizes = split_node.args[1]
        split_dim = split_node.args[2] if len(split_node.args) > 2 else 0
        getitem_sizes = _get_getitem_sizes(split_node)

        op_config = match.op_config
        if op_config.source_op == torch.ops.tensor_cast.swiglu_step.default:
            # Match order is by expert index, not FX user creation order.
            getitem_sizes = dict(sorted(getitem_sizes.items()))
        num_outputs = len(op_config.rewrite_output_types)

        for i in range(num_outputs):
            output_type = op_config.rewrite_output_types[i]
            old_output_nodes = source_op_group
            new_output_node = rewrite_op
            if num_outputs > 1:
                # here, we are handling ops like dynamic quant node which
                # has multiple outputs, so we need to get the user of getitem node
                old_output_nodes = []
                for source_op in source_op_group:
                    for getitem in source_op.users:
                        assert getitem.target == operator.getitem
                        if getitem.args[1] == i:
                            old_output_nodes.append(getitem)
                            break
                assert len(old_output_nodes) == len(source_op_group)
                with graph.inserting_after(new_output_node):
                    new_output_node = graph.call_function(operator.getitem, args=(new_output_node, i))
                    maybe_copy_meta(new_output_node, old_output_nodes[0])

            old_node_shape = get_node_shape(old_output_nodes[0])
            assert output_type == list or old_node_shape is not None  # noqa: E721
            if i in op_config.split_output_indices and (output_type == list or len(old_node_shape) > 0):  # noqa: E721
                if output_type == list:  # noqa: E721
                    # we have to split on the getitem outputs so
                    # we insert the getitems after the split first
                    new_splits = {}
                    with graph.inserting_after(new_output_node):
                        old_template_node = old_output_nodes[0]
                        for user in old_template_node.users:
                            assert user.target == operator.getitem
                            index = user.args[1]
                            new_getitem = graph.call_function(operator.getitem, args=(new_output_node, index))
                            new_splits[index] = graph.call_function(
                                torch.ops.aten.split_with_sizes.default,
                                args=(new_getitem, split_sizes, split_dim),
                            )
                    old_node_idx = 0
                    for j, split_size in getitem_sizes.items():
                        if split_size == 0:
                            continue
                        assert old_node_idx < len(old_output_nodes)
                        old_node = old_output_nodes[old_node_idx]
                        for user in old_node.users:
                            assert user.target == operator.getitem
                            index = user.args[1]
                            with graph.inserting_after(new_splits[index]):
                                new_getitem = graph.call_function(operator.getitem, args=(new_splits[index], j))
                                maybe_copy_meta(new_getitem, user)
                            user.replace_all_uses_with(new_getitem)
                        old_node_idx += 1
                else:
                    with graph.inserting_after(new_output_node):
                        new_split = graph.call_function(
                            torch.ops.aten.split_with_sizes.default,
                            args=(new_output_node, split_sizes, split_dim),
                        )

                    old_node_idx = 0
                    for j, split_size in getitem_sizes.items():
                        if split_size == 0:
                            continue
                        assert old_node_idx < len(old_output_nodes)
                        old_node = old_output_nodes[old_node_idx]
                        with graph.inserting_after(new_split):
                            new_getitem = graph.call_function(operator.getitem, args=(new_split, j))
                            maybe_copy_meta(new_getitem, old_node)
                        old_node.replace_all_uses_with(new_getitem)
                        old_node_idx += 1
            else:
                for old_node in old_output_nodes:
                    old_node.replace_all_uses_with(new_output_node)

    def _cleanup_nodes(self, graph: fx.Graph, match: Match):
        """
        Cleans up the old nodes in the matched pattern.
        """
        source_op_group = match.source_op_group

        for source_op in source_op_group:
            users = list(source_op.users)
            if users and users[0].target == operator.getitem:
                getitem_nodes = users
                for getitem in getitem_nodes:
                    graph.erase_node(getitem)
            graph.erase_node(source_op)

    def _run_sinking_pass(self, graph: fx.Graph, op_registry: Dict[Target, SinkConfig]):
        pass_changed = False

        def has_output_metadata(match: Match) -> bool:
            """Return whether every output needed by ``_rewrite_outputs`` is shaped.

            Tensor-valued custom ops carry their shape directly on the call node,
            while tuple- and list-returning ops (for example dynamic quantization
            and ``split_with_sizes``) carry it on their ``getitem`` users.
            Treating either aggregate as a tensor made the metadata guard skip
            those matches, leaving per-expert quant and SwiGLU nodes unfused.
            """
            for output_index, output_type in enumerate(match.op_config.rewrite_output_types):
                for source_op in match.source_op_group:
                    if output_type is list:  # noqa: E721
                        output_getitems = [user for user in source_op.users if user.target == operator.getitem]
                        if not output_getitems or any(get_node_shape(user) is None for user in output_getitems):
                            return False
                    elif len(match.op_config.rewrite_output_types) == 1:
                        if get_node_shape(source_op) is None:
                            return False
                    else:
                        output_getitem = next(
                            (
                                user
                                for user in source_op.users
                                if user.target == operator.getitem and user.args[1] == output_index
                            ),
                            None,
                        )
                        if output_getitem is None or get_node_shape(output_getitem) is None:
                            return False
            return True

        for node in reversed(graph.nodes):
            if not _is_split_with_sizes_node(node):
                continue

            split_node = node

            swiglu_matches = self._match_swiglu_group(graph, split_node)
            if swiglu_matches:
                self._rewrite_swiglu_group(graph, swiglu_matches)
                pass_changed = True
                continue

            matches = self._check_pattern(split_node, op_registry)
            if not matches:
                continue

            for match in matches:
                # A fused custom op can legitimately reach this pass before
                # fake-tensor propagation has attached output metadata.  The
                # rewrite needs a tensor rank to reconstruct split outputs;
                # leave this local pattern unchanged when that information is
                # unavailable instead of aborting the whole compilation.
                if not has_output_metadata(match):
                    logger.debug("Skipping sink-split rewrite with missing output shape metadata")
                    continue
                new_op_node = self._build_new_op(graph, match)
                self._rewrite_outputs(graph, match, new_op_node)
                self._cleanup_nodes(graph, match)
                # Only a completed rewrite advances the fixed-point loop.
                # Metadata-less matches above leave the graph unchanged.
                pass_changed = True

        return pass_changed

    def __call__(self, gm: fx.GraphModule) -> fx.GraphModule:
        """
        Applies the Split Sinking optimization pass to a GraphModule.

        The pass performs two main transformations:
        1. Cancels redundant `split -> cat` patterns.
        2. "Sinks" `split_with_sizes` ops past their users,
        grouping the user ops into more efficient "grouped"
        kernels (such as grouped matmul) where possible.
        """

        # Ensure all ops are registered
        self._populate_registry()

        while True:
            changed_collapse_split = self._collapse_split_tree(gm.graph)
            changed_collapse_cat = self._collapse_cat_tree(gm.graph)
            changed_concat = self._cancel_split_concat(gm.graph)
            changed_sinking = self._run_sinking_pass(gm.graph, self._sink_config_registry)
            if not (changed_collapse_split or changed_collapse_cat or changed_concat or changed_sinking):
                break
        stable_topo_sort(gm)
        gm.graph.eliminate_dead_code()
        gm.recompile()
        return gm
