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

"""Sequence parallel pass with ordered pattern rewrites.

P1 + P2 run first:
  P1: all_reduce -> [region_begin?] -> rms_norm / add_rms_norm
      => reduce_scatter -> [...] -> norm -> all_gather
  P2: [region_begin?(residual) +] all_reduce -> add_rms_norm2
      => reduce_scatter -> add_rms_norm2 (selective all_gather)

P3 runs after P2 because it depends on the residual left local by P2.
  P3: getitem[1] + all_reduce[/view] -> add -> [region_end -> copy*] -> norm
      => reduce_scatter + residual -> add -> ... -> norm -> all_gather

M1 runs after P2 and folds the explicit TP full->local->full wrapper around
prefill MoE back into the local-token region:
  all_gather -> view -> gate -> TP slice -> topk
             -> TP slice(hidden) -> routed/shared experts -> all_gather
      => local view -> gate -> topk
                    -> routed/shared experts (local output)
"""

import logging
import operator

import torch
from torch.fx import Node

from ... import config
from ..pass_base import TensorCastGraphModulePass

logger = logging.getLogger(__name__)

# ── Op constants ──────────────────────────────────────────────────

_SINGLE_OUTPUT_NORMS = {
    torch.ops.tensor_cast.rms_norm.default,
    torch.ops.tensor_cast.add_rms_norm.default,
}
_ALL_REDUCE = torch.ops.tensor_cast.all_reduce.default
_REDUCE_SCATTER = torch.ops.tensor_cast.reduce_scatter.default
_ALL_GATHER = torch.ops.tensor_cast.all_gather.default
_REGION_BEGIN = torch.ops.tensor_cast._internal_mark_region_begin.default
_REGION_END = torch.ops.tensor_cast._internal_mark_region_end.default
_COPY_REGION = torch.ops.tensor_cast._internal_copy_region.default
_COPY_REGION_V2 = torch.ops.tensor_cast._internal_copy_region_v2.default
_ADD_RMS_NORM2 = torch.ops.tensor_cast.add_rms_norm2.default
_ADD_RMS_NORM = torch.ops.tensor_cast.add_rms_norm.default
_ADD_OPS = {torch.ops.aten.add.Tensor}
_INDEX_COPY_TARGETS = {
    torch.ops.aten.index_copy.default,
    torch.ops.aten.index_copy_.default,
}
_INDEX_PUT_TARGETS = {
    torch.ops.aten.index_put.default,
    torch.ops.aten.index_put_.default,
}
_VIEW_OPS = {torch.ops.aten.view.default, torch.ops.aten.reshape.default}
_SLICE = torch.ops.aten.slice.Tensor
# Fused MLAPO prolog variants. Unlike the unfused region these consume the
# rotary caches and slot mapping directly, so they carry no apply_rope_single /
# siso_reshape_and_cache call for _shard_mla_metadata to find.
_FUSED_MLAPO_TARGETS = {
    torch.ops.tensor_cast.mlapo.default,
    torch.ops.tensor_cast.mlapo_quant.default,
}
_UNFUSED_MLA_METADATA_TARGETS = {
    torch.ops.tensor_cast.apply_rope_single.default,
    torch.ops.tensor_cast.siso_reshape_and_cache.default,
}
_MOE_TOPK_OPS = {
    torch.ops.tensor_cast.moe_gating_top_k_softmax.default,
    torch.ops.tensor_cast.moe_gating_top_k_sigmoid.default,
    torch.ops.tensor_cast.moe_gating_top_k_grouped_sigmoid.default,
}
_INIT_ROUTING = torch.ops.tensor_cast.init_routing_v2.default
_UNPERMUTE_TOKENS = torch.ops.tensor_cast.unpermute_tokens.default
_AUTO_FUNCTIONALIZED_V2 = torch.ops.higher_order.auto_functionalized_v2
_DSA_INDEXER = torch.ops.tensor_cast.dsa_indexer.default
_DSA_ATTENTION_OPS = {
    torch.ops.tensor_cast.mla_sparse_attention.default,
    torch.ops.tensor_cast.mla_sparse_attention_quant.default,
}
_DENSE_MLA_ATTENTION_OPS = {
    torch.ops.tensor_cast.multihead_latent_attention.default,
    torch.ops.tensor_cast.multihead_latent_attention_quant.default,
}
_TRANSPARENT_OPS = _VIEW_OPS | {_REGION_BEGIN, _REGION_END, _COPY_REGION}


# ── Helpers ────────────────────────────────────────────────────────


def _shard_dim(node: Node) -> int:
    """Return 0 for 2-D tensors, else 1 (seq dim)."""
    meta = node.meta.get("val")
    if meta is not None and hasattr(meta, "dim") and meta.dim() == 2:
        return 0
    return 1


def _world_size(rank_group) -> int:
    return len(rank_group) if isinstance(rank_group, (list, tuple)) else 1


def _meta_shape(node):
    meta = node.meta.get("val") if isinstance(node, Node) else None
    if meta is None or not hasattr(meta, "shape"):
        return None
    return tuple(meta.shape)


def _is_dsa_topk_indices(node) -> bool:
    if isinstance(node, Node) and node.target is torch.ops.tensor_cast.dsa_indexer.default:
        return True
    if (
        not isinstance(node, Node)
        or node.op != "call_function"
        or node.target is not operator.getitem
        or len(node.args) < 2
        or node.args[1] != 0
    ):
        return False
    source = node.args[0]
    return (
        isinstance(source, Node)
        and source.op == "call_function"
        and source.target is _AUTO_FUNCTIONALIZED_V2
        and bool(source.args)
        and source.args[0] is _DSA_INDEXER
    )


def _set_local_token_meta(node, full_tokens, local_tokens):
    """Change the token dimension in an FX node's value metadata."""

    def rewrite(meta):
        if isinstance(meta, (tuple, list)):
            return type(meta)(rewrite(value) for value in meta)
        if not isinstance(meta, torch.Tensor) or full_tokens is None or local_tokens is None:
            return meta

        shape = list(meta.shape)
        if not shape:
            return meta
        # Batched activations use [1, tokens, ...]; flattened activations and
        # DSA attention outputs use [tokens, ...]. Do not replace another
        # dimension that happens to equal full_tokens.
        token_dim = 1 if len(shape) >= 3 and shape[0] == 1 else 0
        if token_dim >= len(shape) or shape[token_dim] != full_tokens:
            return meta
        shape[token_dim] = local_tokens
        return meta.new_empty(shape)

    node.meta["val"] = rewrite(node.meta["val"])


def _is_sp_local_shape(shape, expected_shape) -> bool:
    """Return True only when *shape* proves local-sequence shard layout.

    The rank-reduced case is for compiler IR that drops a leading batch
    dimension, so it is accepted only when the expected batch size is one.
    """
    if shape is None or expected_shape is None:
        return False
    shape = tuple(shape)
    expected_shape = tuple(expected_shape)
    if shape == expected_shape:
        return True
    if len(shape) == len(expected_shape) - 1 and expected_shape[0] == 1:
        return shape == expected_shape[1:]
    return False


def _infer_rs_shape(comm_node: Node, world_size: int):
    """Return the reduce_scatter output shape after any required view repair."""
    if not comm_node.args:
        return None
    inp = comm_node.args[0]
    inp_meta = inp.meta.get("val") if isinstance(inp, Node) else None
    if inp_meta is None or not hasattr(inp_meta, "dim"):
        return None

    comm_meta = comm_node.meta.get("val")
    if comm_meta is not None and hasattr(comm_meta, "dim") and inp_meta.dim() != comm_meta.dim():
        if abs(inp_meta.dim() - comm_meta.dim()) != 1:
            return None
        comm_shape = list(comm_meta.shape)
        # This path repairs compiler IR that squeezes the leading batch dim:
        # the input RS dim and comm-output RS dim name the same sequence axis.
        dim = _shard_dim(comm_node)
        if dim >= len(comm_shape) or comm_shape[dim] % world_size != 0:
            return None
        comm_shape[dim] = comm_shape[dim] // world_size
        return tuple(comm_shape)

    dim = _shard_dim(inp)
    if dim >= inp_meta.dim() or inp_meta.shape[dim] % world_size != 0:
        return None
    shape = list(inp_meta.shape)
    shape[dim] = shape[dim] // world_size
    return tuple(shape)


def _as_concrete_dim(dim):
    if isinstance(dim, int):
        return dim
    try:
        return int(dim)
    except (TypeError, ValueError, RuntimeError):
        return None


def _repair_view_shape_for_codegen(target_shape, inferred_dim: int):
    """Return a view shape that avoids unbound SymInt expressions in FX codegen."""
    shape = []
    for idx, dim in enumerate(target_shape):
        concrete_dim = _as_concrete_dim(dim)
        if concrete_dim is not None:
            shape.append(concrete_dim)
        elif idx == inferred_dim:
            shape.append(-1)
        else:
            shape.append(dim)
    return shape


def _insert_reduce_scatter(graph, comm_node, rank, rank_group):
    """Insert reduce_scatter and repair 2-D/3-D shape mismatches with a view."""
    inp = comm_node.args[0]
    rs_dim = _shard_dim(comm_node.args[0])
    ws = _world_size(rank_group)
    target_shape = _infer_rs_shape(comm_node, ws)
    with graph.inserting_after(comm_node):
        rs = graph.call_function(_REDUCE_SCATTER, (inp, rs_dim, rank, rank_group))
    if target_shape is None:
        return rs

    inp_meta = inp.meta.get("val") if isinstance(inp, Node) else None
    comm_meta = comm_node.meta.get("val")
    if (
        inp_meta is None
        or comm_meta is None
        or not hasattr(inp_meta, "dim")
        or not hasattr(comm_meta, "dim")
        or inp_meta.dim() == comm_meta.dim()
    ):
        return rs

    repair_dim = _shard_dim(comm_node)
    repair_shape = _repair_view_shape_for_codegen(target_shape, repair_dim)
    with graph.inserting_after(rs):
        return graph.call_function(torch.ops.aten.view.default, (rs, repair_shape))


def _infer_comm_rs_shape(comm_node):
    if not isinstance(comm_node, Node) or len(comm_node.args) < 3:
        return None
    return _infer_rs_shape(comm_node, _world_size(comm_node.args[2]))


def _is_comm_shardable(comm_node) -> bool:
    return _infer_comm_rs_shape(comm_node) is not None


def _is_sp_local_value(node, expected_shape=None, visited=None) -> bool:
    """Return True when node is proven to be on the local sequence shard."""
    if not isinstance(node, Node):
        return False
    if visited is None:
        visited = set()
    if node in visited:
        return False
    visited.add(node)

    if node.op == "call_function" and node.target is _ALL_GATHER:
        return False
    if node.op == "call_function" and node.target is _COPY_REGION_V2:
        # V2 deliberately allows the current Region input (arg 0) and replay
        # output template (arg 1) to have different token layouts. The output
        # layout follows the representative output template.
        return len(node.args) > 1 and _is_sp_local_value(node.args[1], expected_shape, visited)
    if node.op == "call_function" and node.target in _TRANSPARENT_OPS:
        return bool(node.args) and _is_sp_local_value(node.args[0], expected_shape, visited)
    if _is_sp_local_shape(_meta_shape(node), expected_shape):
        return True
    if node.op != "call_function":
        return False
    if node.target is _REDUCE_SCATTER:
        return True
    if node.target is operator.getitem and len(node.args) >= 2 and node.args[1] == 1 and isinstance(node.args[0], Node):
        return bool(node.args[0].meta.get("tensor_cast_sp_local"))
    return False


def _is_moe_sp_local_value(node, expected_shape=None, visited=None) -> bool:
    """MoE variant that also follows either output of an SP-local fused norm."""
    if not isinstance(node, Node):
        return False
    if node.meta.get("tensor_cast_sp_local"):
        return True
    if (
        node.op == "call_function"
        and node.target is operator.getitem
        and len(node.args) >= 2
        and node.args[1] in {0, 1}
        and isinstance(node.args[0], Node)
        and node.args[0].meta.get("tensor_cast_sp_local")
    ):
        return True
    return _is_sp_local_value(node, expected_shape, visited)


def _resolve_replayed_comm(node):
    """Resolve an all-reduce carried through a Region replay output.

    Returns ``(comm, comm_output, boundary)``. ``boundary`` is the value used
    by the current decoder layer, while ``comm_output`` is either the
    all-reduce itself or its immediately following view/reshape. V2 copies
    follow their output-template edge, never their current-input edge.
    """
    if not isinstance(node, Node):
        return None, None, None
    boundary = node
    current = node
    visited = set()
    while isinstance(current, Node) and current not in visited:
        visited.add(current)
        if current.op != "call_function":
            break
        if current.target is _ALL_REDUCE:
            return current, current, boundary
        if current.target is _REDUCE_SCATTER:
            source_comm = current.meta.get("tensor_cast_sp_source_all_reduce")
            if isinstance(source_comm, Node):
                return source_comm, source_comm, boundary
            break
        if current.target in _VIEW_OPS:
            source = current.args[0] if current.args else None
            if isinstance(source, Node) and source.target is _ALL_REDUCE:
                return source, current, boundary
            current = source
            continue
        if current.target is _COPY_REGION_V2:
            current = current.args[1] if len(current.args) > 1 else None
            continue
        if current.target in {_REGION_END, _COPY_REGION}:
            current = current.args[0] if current.args else None
            continue
        break
    return None, None, None


def _mark_replayed_value_local(node, full_tokens, local_tokens):
    """Mark a Region output path local without following a V2 current input."""
    current = node
    visited = set()
    while isinstance(current, Node) and current not in visited:
        visited.add(current)
        current.meta["tensor_cast_sp_local"] = True
        if "val" in current.meta:
            _set_local_token_meta(current, full_tokens, local_tokens)
        if current.op != "call_function":
            break
        if current.target is _COPY_REGION_V2:
            current = current.args[1] if len(current.args) > 1 else None
        elif current.target in _VIEW_OPS | {_REGION_END, _COPY_REGION}:
            current = current.args[0] if current.args else None
        else:
            break


def _replace_replayed_comm(graph, comm, comm_output, boundary, rank, rank_group, rewritten):
    """Rewrite one representative all-reduce and return this instance's local value."""
    rs = rewritten.get(comm)
    if rs is None:
        rs = _insert_reduce_scatter(graph, comm, rank, rank_group)
        rs.meta["tensor_cast_sp_source_all_reduce"] = comm
        rewritten[comm] = rs
        rs_users = [rs]
        if comm_output is comm:
            for user in list(comm.users):
                if user is not rs:
                    user.replace_input_with(comm, rs)
        else:
            comm_output.replace_input_with(comm, rs)
            rs_users.append(comm_output)
        for user in rs_users:
            user.meta["tensor_cast_sp_local"] = True

    local_value = rs if boundary is comm else boundary
    full_shape = _meta_shape(comm_output)
    local_shape = _infer_rs_shape(comm, _world_size(rank_group))
    if full_shape is not None and local_shape is not None:
        seq_dim = _shard_dim(comm_output)
        full_tokens = full_shape[seq_dim]
        local_tokens = local_shape[seq_dim]
        _mark_replayed_value_local(local_value, full_tokens, local_tokens)
    else:
        local_value.meta["tensor_cast_sp_local"] = True
    return local_value


def _p2_match(node):
    if node.op != "call_function" or node.target is not _ADD_RMS_NORM2:
        return None
    comm_inputs = [(*_resolve_replayed_comm(arg), arg) for arg in node.args[:2] if isinstance(arg, Node)]
    comm_inputs = [candidate for candidate in comm_inputs if candidate[0] is not None]
    if len(comm_inputs) != 1:
        return None
    comm, comm_output, boundary, _ = comm_inputs[0]
    other = node.args[1] if node.args[0] is boundary else node.args[0]
    expected_shape = _infer_comm_rs_shape(comm)
    if expected_shape is None:
        return None
    if not _is_sp_local_value(other, expected_shape):
        return None
    return comm, comm_output, boundary, node


def _p2_moe_match(node):
    """Match P2 structurally for MoE graphs before earlier layers are rewritten."""
    if node.op != "call_function" or node.target is not _ADD_RMS_NORM2:
        return None
    comm_inputs = [(*_resolve_replayed_comm(arg), arg) for arg in node.args[:2] if isinstance(arg, Node)]
    comm_inputs = [candidate for candidate in comm_inputs if candidate[0] is not None]
    if len(comm_inputs) != 1:
        return None
    comm, comm_output, boundary, _ = comm_inputs[0]
    comm_input_local = _is_moe_sp_local_value(comm.args[0])
    if not comm_input_local and _infer_comm_rs_shape(comm) is None:
        return None
    return comm, comm_output, boundary, node, comm_input_local


def _insert_all_gather(graph, node, dim, rank, rank_group):
    """Insert all_gather after *node* and redirect all downstream users."""
    existing = next((u for u in node.users if u.op == "call_function" and u.target is _ALL_GATHER), None)
    if existing is not None:
        return existing
    with graph.inserting_after(node):
        ag = graph.call_function(_ALL_GATHER, (node, dim, rank, rank_group))
    for u in list(node.users):
        if u is not ag:
            u.replace_input_with(node, ag)
    return ag


def _unwrap_comm(node):
    """Return (all_reduce_node, output_node) or (None, None)."""
    if isinstance(node, Node) and node.op == "call_function":
        if node.target is _ALL_REDUCE:
            return node, node
        if node.target in _VIEW_OPS:
            src = node.args[0] if node.args else None
            if isinstance(src, Node) and src.target is _ALL_REDUCE:
                return src, node
    return None, None


def _data_users(node):
    """Return users that are not graph-output bookkeeping edges."""
    return [user for user in node.users if user.op != "output"]


def _current_data_users(node):
    """Return users that consume *node* as the current Region value.

    ``_internal_copy_region_v2(current, template, ...)`` keeps the
    representative Region output as a template edge for every replayed layer.
    Those template-only edges are bookkeeping; following them makes the
    representative ``region_end`` appear to fan out and hides the unique
    add-to-norm data path from P3.
    """
    return [
        user
        for user in _data_users(node)
        if not (
            user.op == "call_function"
            and user.target is _COPY_REGION_V2
            and len(user.args) > 1
            and user.args[1] is node
            and user.args[0] is not node
        )
    ]


def _find_norm_after_add(add_node):
    """Walk add -> [region_end?] -> [copy_region*] -> norm."""
    users = _current_data_users(add_node)
    if len(users) != 1:
        return None
    cur = users[0]
    if cur.op == "call_function" and cur.target is _REGION_END:
        # Region replay keeps a formal output edge alive for Runtime aliases.
        # It is bookkeeping, not the decoder data path we are matching.
        users = _current_data_users(cur)
        if len(users) != 1:
            return None
        cur = users[0]
    visited = set()
    while cur.op == "call_function" and cur.target in {_COPY_REGION, _COPY_REGION_V2} and id(cur) not in visited:
        visited.add(id(cur))
        users = _current_data_users(cur)
        if len(users) != 1:
            return None
        cur = users[0]
    if cur.op == "call_function" and cur.target in _SINGLE_OUTPUT_NORMS:
        return cur
    return None


def _find_moe_norm_after_add(add_node):
    """MoE/repetition variant that accepts a region-begin before the norm."""
    users = _current_data_users(add_node)
    if len(users) != 1:
        return None
    cur = users[0]
    if cur.op == "call_function" and cur.target is _REGION_END:
        users = _current_data_users(cur)
        if len(users) != 1:
            return None
        cur = users[0]
    visited = set()
    while cur.op == "call_function" and cur.target in {_COPY_REGION, _COPY_REGION_V2} and id(cur) not in visited:
        visited.add(id(cur))
        users = _current_data_users(cur)
        if len(users) != 1:
            return None
        cur = users[0]
    if cur.op == "call_function" and cur.target is _REGION_BEGIN:
        norm_users = [user for user in cur.users if user.op == "call_function" and user.target in _SINGLE_OUTPUT_NORMS]
        if len(norm_users) != 1:
            return None
        cur = norm_users[0]
    return cur if cur.op == "call_function" and cur.target in _SINGLE_OUTPUT_NORMS else None


def _is_p3_tail(getitem_node):
    """True if *getitem_node* is consumed by a full P3 pattern.

    A P3 tail is: getitem[1] -> add(getitem, comm_or_view) ->
    [region_end?] -> [copy_region*] -> norm, or a fused
    add_rms_norm(getitem, comm_or_view). The comm side must be an all_reduce
    (possibly through a view/reshape). If any part of this chain is missing,
    we must NOT skip the all_gather.
    """
    users = list(getitem_node.users)
    if len(users) != 1:
        return False
    tail_node = users[0]
    if tail_node.op != "call_function":
        return False
    if tail_node.target is _ADD_RMS_NORM and len(tail_node.args) >= 2:
        comm, _ = _unwrap_comm(tail_node.args[1])
        return comm is not None and _is_comm_shardable(comm)
    if tail_node.target not in _ADD_OPS:
        return False
    other = None
    for a in tail_node.args:
        if isinstance(a, Node) and a is not getitem_node:
            other = a
            break
    if other is None:
        return False
    comm, _ = _unwrap_comm(other)
    if comm is None:
        return False
    return _is_comm_shardable(comm) and _find_norm_after_add(tail_node) is not None


def _is_moe_p3_tail(getitem_node):
    """MoE/repetition variant of _is_p3_tail."""
    users = list(getitem_node.users)
    if len(users) != 1:
        return False
    tail_node = users[0]
    if tail_node.op != "call_function":
        return False
    if tail_node.target is _ADD_RMS_NORM and len(tail_node.args) >= 2:
        comm, _ = _unwrap_comm(tail_node.args[1])
        return comm is not None and _is_comm_shardable(comm)
    if tail_node.target not in _ADD_OPS:
        return False
    other = next((arg for arg in tail_node.args if isinstance(arg, Node) and arg is not getitem_node), None)
    comm, _ = _unwrap_comm(other)
    return comm is not None and _is_comm_shardable(comm) and _find_moe_norm_after_add(tail_node) is not None


def _is_moe_residual_add(getitem_node):
    """True when getitem[1] feeds a residual add whose other operand derives
    from the SP-local MoE output.

    ``MoeLocalTokenRewriter`` keeps the routed result on the local token shard,
    so the residual operand of ``residual + moe_output`` must stay local too;
    otherwise P2 gathers it back to the full-token domain and the add mixes
    1000/2000-token tensors (issue #322).
    """
    users = list(getitem_node.users)
    if len(users) != 1:
        return False
    tail_node = users[0]
    if tail_node.op != "call_function" or tail_node.target not in _ADD_OPS:
        return False
    other = next(
        (arg for arg in tail_node.args if isinstance(arg, Node) and arg is not getitem_node),
        None,
    )
    if not isinstance(other, Node):
        return False
    return (
        _first_ancestor(
            other,
            lambda n: n.op == "call_function" and n.target in {_UNPERMUTE_TOKENS} | _MOE_TOPK_OPS,
        )
        is not None
    )


def _is_p2_chain_tail(getitem_node):
    """True if *getitem_node* feeds the residual input of a downstream P2 node."""
    users = list(getitem_node.users)
    if len(users) != 1:
        return False
    user = users[0]
    if user.op != "call_function" or user.target is not _ADD_RMS_NORM2:
        return False

    if len(user.args) < 2:
        return False
    if user.args[0] is not getitem_node and user.args[1] is not getitem_node:
        return False
    if user.meta.get("tensor_cast_sp_local"):
        return True

    for arg in user.args[:2]:
        if not isinstance(arg, Node) or arg is getitem_node:
            continue
        if arg.op != "call_function":
            continue
        if arg.target is _ALL_REDUCE:
            return _is_comm_shardable(arg)
        if arg.target is _REDUCE_SCATTER:
            return True
    return False


def _dsa_attention_sinks(norm: Node) -> set[Node]:
    """Find DSA attention consumers before the next norm or communication boundary."""
    queue, visited = list(norm.users), set()
    sinks = set()
    boundaries = (
        _SINGLE_OUTPUT_NORMS
        | _DENSE_MLA_ATTENTION_OPS
        | {_ADD_RMS_NORM2, _ALL_REDUCE, _ALL_GATHER, _REDUCE_SCATTER}
        | _MOE_TOPK_OPS
    )
    while queue:
        node = queue.pop()
        if node in visited or node.op == "output":
            continue
        visited.add(node)
        if node.op == "call_function" and node.target in _DSA_ATTENTION_OPS:
            sinks.add(node)
            continue
        if node.op == "call_function" and node.target in boundaries:
            continue
        queue.extend(node.users)
    return sinks


def is_dsa_attention(norm: Node) -> bool:
    """Return whether the current norm directly feeds a DSA attention region."""
    return bool(_dsa_attention_sinks(norm))


def _shard_mla_metadata(graph, norm, full_tokens, local_tokens, rank, rank_group):
    """Partition external position/cache metadata with DSA activation rows.

    Covers both MLA regimes. ``MoeLocalTokenRewriter._mark_local_descendants``
    localizes the MLA activation whether or not MLAPO fused the prolog, so a
    fused ``mlapo`` / ``mlapo_quant`` node needs the same treatment as the
    unfused ``apply_rope_single`` / ``siso_reshape_and_cache`` calls. Those two
    calls are what the unfused branches below key on, and a fused node has
    neither, so it must be matched explicitly.

    Identify metadata consumers by their operator targets and confirm that each
    candidate reaches DSA attention before a norm, communication, or dense MLA boundary.

    ``num_prefill_tokens`` / ``num_decode_tokens`` are deliberately left alone:
    they are global counters and the op splits the local activation between the
    phases itself (see ``local_mla_phase_token_counts``).
    """
    try:
        rank_index = list(rank_group).index(rank)
    except ValueError:
        logger.warning(
            "rank %s is not part of rank_group %s; skipping MLA metadata sharding",
            rank,
            rank_group,
        )
        return
    start = rank_index * local_tokens
    if not _dsa_attention_sinks(norm):
        raise RuntimeError("Cannot shard MLA metadata without a DSA attention consumer")
    queue, visited = list(norm.users), set()

    def shard(source, dim, consumer):
        shape = _meta_shape(source) if isinstance(source, Node) else None
        # A scalar or rank-deficient metadata tensor would make shape[dim] raise
        # IndexError, so validate the axis before indexing it.
        if shape is None or len(shape) == 0:
            return source
        if not -len(shape) <= dim < len(shape) or shape[dim] != full_tokens:
            logger.debug(
                "Skipping MLA metadata shard for %s: shape=%s dim=%d full_tokens=%s",
                source.name,
                shape,
                dim,
                full_tokens,
            )
            return source
        with graph.inserting_before(consumer):
            sliced = graph.call_function(_SLICE, (source, dim, start, start + local_tokens))
        sliced.meta = source.meta.copy()
        if "val" in source.meta:
            index = [slice(None)] * len(shape)
            index[dim] = slice(start, start + local_tokens)
            sliced.meta["val"] = source.meta["val"][tuple(index)]
        return sliced

    while queue:
        node = queue.pop(0)
        if node in visited or node.op == "output":
            continue
        visited.add(node)
        if node.op == "call_function" and node.target in _DSA_ATTENTION_OPS | _DENSE_MLA_ATTENTION_OPS:
            continue
        if node.target in (
            _SINGLE_OUTPUT_NORMS | {_ADD_RMS_NORM2, _ALL_REDUCE, _ALL_GATHER, _REDUCE_SCATTER} | _MOE_TOPK_OPS
        ):
            continue
        wrapped_target = node.args[0] if node.target is _AUTO_FUNCTIONALIZED_V2 and node.args else node.target
        if (
            wrapped_target in _UNFUSED_MLA_METADATA_TARGETS | _FUSED_MLAPO_TARGETS
            or node.target in _INDEX_COPY_TARGETS | _INDEX_PUT_TARGETS
        ) and _dsa_attention_sinks(node):
            args = list(node.args)
            kwargs = dict(node.kwargs)
            axes = {}
            if wrapped_target is torch.ops.tensor_cast.apply_rope_single.default:
                axes = {"cos": -2, "sin": -2}
            elif wrapped_target in _FUSED_MLAPO_TARGETS:
                axes = {"cos": -2, "sin": -2, "slot_mapping": 0}
            elif wrapped_target is torch.ops.tensor_cast.siso_reshape_and_cache.default:
                axes = {"slot_mapping": 0}
            if axes:
                for index, argument in enumerate(wrapped_target._schema.arguments):
                    if argument.name not in axes:
                        continue
                    dim = axes[argument.name]
                    if node.target is not _AUTO_FUNCTIONALIZED_V2 and index < len(args):
                        args[index] = shard(args[index], dim, node)
                    elif kwargs.get(argument.name) is not None:
                        kwargs[argument.name] = shard(kwargs[argument.name], dim, node)
                node.kwargs = kwargs
            elif node.target in _INDEX_COPY_TARGETS:
                if len(args) >= 3:
                    args[2] = shard(args[2], 0, node)
            elif node.target in _INDEX_PUT_TARGETS:
                if len(args) >= 2 and isinstance(args[1], (list, tuple)):
                    args[1] = [shard(index, 0, node) if index is not None else None for index in args[1]]
            node.args = tuple(args)
        queue.extend(node.users)


def _keep_dsa_attention_local(graph, comm, norm, rank, rank_group):
    """Keep the DSA attention region local and restore its output boundary."""
    sinks = _dsa_attention_sinks(norm)
    if any(
        isinstance(phases, (list, tuple)) and True in phases and False in phases
        for sink in sinks
        if (phases := sink.kwargs.get("is_decode_values")) is not None
    ):
        logger.info("Keeping mixed-phase DSA attention at full-token shape to preserve request boundaries")
        _insert_all_gather(graph, norm, _shard_dim(norm), rank, rank_group)
        return
    full_shape = _meta_shape(norm)
    local_shape = _infer_rs_shape(comm, _world_size(rank_group))
    if full_shape is None or local_shape is None:
        logger.warning("Falling back to full-token DSA attention because required shape metadata is missing")
        _insert_all_gather(graph, norm, _shard_dim(norm), rank, rank_group)
        return

    # Keep the DSA attention input, internal tensors, and output in local-token
    # shape. Static view/reshape arguments must be updated as part of this step.
    norm.meta["tensor_cast_sp_local"] = True
    seq_dim = _shard_dim(norm)
    full_tokens = full_shape[seq_dim]
    local_tokens = local_shape[seq_dim]
    MoeLocalTokenRewriter._mark_local_descendants(
        norm,
        full_tokens=full_tokens,
        local_tokens=local_tokens,
    )

    _shard_mla_metadata(graph, norm, full_tokens, local_tokens, rank, rank_group)

    # Restore the full-token branch after DSA attention. Dense FFN consumes this
    # all-gather directly; the MoE rewrite keeps gate local while routing the
    # hidden-state branch through this all-gather.
    post_attention_norm = _first_descendant(
        norm,
        lambda node: node.op == "call_function" and node.target is _ADD_RMS_NORM2,
        lambda node: node.op == "call_function" and node.target in {_ALL_GATHER, _ALL_REDUCE, _REDUCE_SCATTER},
    )
    if post_attention_norm is None:
        return
    post_attention_norm.meta["tensor_cast_sp_local"] = True
    for user in list(post_attention_norm.users):
        if user.op != "call_function" or user.target is not operator.getitem:
            continue
        user.meta["tensor_cast_sp_local"] = True
        if isinstance(user, Node) and "val" in user.meta:
            _set_local_token_meta(user, full_tokens, local_tokens)
        if user.args[1] == 0:
            _insert_all_gather(graph, user, _shard_dim(post_attention_norm), rank, rank_group)


# ===================================================================
# Pattern3Rewriter
# ===================================================================


class _P3Match:
    """Data class for a matched P3 pattern."""

    __slots__ = ("comm_node", "comm_output", "add_node", "norm_node")

    def __init__(self, comm_node, comm_output, add_node, norm_node):
        self.comm_node = comm_node
        self.comm_output = comm_output
        self.add_node = add_node
        self.norm_node = norm_node


class Pattern3Rewriter:
    """P3: residual + all_reduce[/view] -> add -> [...] -> norm.

    Extracted as standalone class per spec requirement.
    """

    def apply(self, graph):
        if any(node.op == "call_function" and node.target in _MOE_TOPK_OPS for node in graph.nodes):
            return self._apply_moe(graph)

        matches = self._find(graph)
        for m in matches:
            self._rewrite(graph, m)
        for m in matches:
            if m.comm_node in graph.nodes and not m.comm_node.users:
                graph.erase_node(m.comm_node)
        return len(matches)

    __call__ = apply

    def _find(self, graph):
        out, seen = [], set()
        for node in graph.nodes:
            if not (
                node.op == "call_function"
                and node.target is operator.getitem
                and len(node.args) >= 2
                and node.args[1] == 1
                and isinstance(node.args[0], Node)
                and node.args[0].target is _ADD_RMS_NORM2
            ):
                continue
            if not node.args[0].meta.get("tensor_cast_sp_local"):
                continue
            fused_users = [u for u in node.users if u.op == "call_function" and u.target is _ADD_RMS_NORM]
            if len(fused_users) == 1:
                norm = fused_users[0]
                if id(norm) in seen:
                    continue
                other = norm.args[1] if len(norm.args) >= 2 else None
                comm, comm_out = _unwrap_comm(other)
                if comm is None:
                    continue
                if not _is_comm_shardable(comm):
                    continue
                seen.add(id(norm))
                out.append(_P3Match(comm, comm_out, norm, norm))
                continue
            add_users = [u for u in node.users if u.op == "call_function" and u.target in _ADD_OPS]
            if len(add_users) != 1:
                continue
            add_node = add_users[0]
            if id(add_node) in seen:
                continue
            other = None
            for a in add_node.args:
                if isinstance(a, Node) and a is not node:
                    other = a
                    break
            if other is None:
                continue
            comm, comm_out = _unwrap_comm(other)
            if comm is None:
                continue
            if not _is_comm_shardable(comm):
                continue
            norm = _find_norm_after_add(add_node)
            if norm is None:
                continue
            seen.add(id(add_node))
            out.append(_P3Match(comm, comm_out, add_node, norm))
        return out

    def _rewrite(self, graph, m):
        rank, rg = m.comm_node.args[1], m.comm_node.args[2]
        rs = _insert_reduce_scatter(graph, m.comm_node, rank, rg)
        if m.comm_output is m.comm_node:
            m.add_node.replace_input_with(m.comm_node, rs)
        else:
            m.comm_output.replace_input_with(m.comm_node, rs)
        if is_dsa_attention(m.norm_node):
            _keep_dsa_attention_local(graph, m.comm_node, m.norm_node, rank, rg)
        else:
            _insert_all_gather(graph, m.norm_node, _shard_dim(m.norm_node), rank, rg)

    def _apply_moe(self, graph):
        matches = self._find_moe(graph)
        for match in matches:
            self._rewrite_moe(graph, match)
        for match in matches:
            if match.comm_node in graph.nodes and not match.comm_node.users:
                graph.erase_node(match.comm_node)
        return len(matches)

    def _find_moe(self, graph):
        matches = self._find(graph)
        seen = {id(match.add_node) for match in matches}
        for node in graph.nodes:
            if not (
                node.op == "call_function"
                and node.target is operator.getitem
                and len(node.args) >= 2
                and node.args[1] == 1
                and isinstance(node.args[0], Node)
                and node.args[0].target is _ADD_RMS_NORM2
                and node.args[0].meta.get("tensor_cast_sp_local")
            ):
                continue
            add_users = [user for user in node.users if user.op == "call_function" and user.target in _ADD_OPS]
            if len(add_users) != 1 or id(add_users[0]) in seen:
                continue
            add_node = add_users[0]
            other = next((arg for arg in add_node.args if isinstance(arg, Node) and arg is not node), None)
            comm, comm_out = _unwrap_comm(other)
            norm = _find_moe_norm_after_add(add_node)
            if comm is None or not _is_comm_shardable(comm) or norm is None:
                continue
            seen.add(id(add_node))
            matches.append(_P3Match(comm, comm_out, add_node, norm))
        return matches

    def _rewrite_moe(self, graph, match):
        self._rewrite(graph, match)
        match.add_node.meta["tensor_cast_sp_local"] = True


class Pattern1Rewriter:
    """P1: all_reduce -> [region_begin?] -> norm."""

    def apply(self, graph):
        matches = self._find(graph)
        for comm, marker, norm in matches:
            self._rewrite(graph, comm, marker, norm)
        return len(matches)

    @staticmethod
    def _find(graph):
        out = []
        for node in graph.nodes:
            if node.op != "call_function" or node.target not in _SINGLE_OUTPUT_NORMS:
                continue
            inp = node.args[0]
            if not isinstance(inp, Node):
                continue
            if inp.target is _REGION_BEGIN and isinstance(inp.args[0], Node) and inp.args[0].target is _ALL_REDUCE:
                if _is_comm_shardable(inp.args[0]):
                    out.append((inp.args[0], inp, node))
            elif inp.target is _ALL_REDUCE and _is_comm_shardable(inp):
                out.append((inp, None, node))
        return out

    @staticmethod
    def _rewrite(graph, comm, marker, norm):
        if not comm.args:
            return
        rank, rg = comm.args[1], comm.args[2]
        rs = _insert_reduce_scatter(graph, comm, rank, rg)
        if marker is not None:
            marker.replace_input_with(comm, rs)
        else:
            # Markerless path: the same all_reduce can feed both the entry
            # norm and add_rms_norm2(arg0). Markers normally provide a shared
            # region_begin wrapper for both consumers; without that wrapper,
            # we need to redirect the add_rms_norm2 edge explicitly.
            norm.replace_input_with(comm, rs)
            for user in list(comm.users):
                if (
                    user is not rs
                    and user is not norm
                    and user.op == "call_function"
                    and user.target is _ADD_RMS_NORM2
                    and len(user.args) >= 1
                    and user.args[0] is comm
                ):
                    user.replace_input_with(comm, rs)
        if is_dsa_attention(norm):
            _keep_dsa_attention_local(graph, comm, norm, rank, rg)
        else:
            _insert_all_gather(graph, norm, _shard_dim(norm), rank, rg)


class Pattern2Rewriter:
    """P2: all_reduce -> add_rms_norm2 with selective gather on outputs."""

    def apply(self, graph):
        if any(node.op == "call_function" and node.target in _MOE_TOPK_OPS for node in graph.nodes):
            return self._apply_moe(graph)

        # FIXME: Handle pp_sp_all_gather in the dense matcher once a
        # reproducible non-first, dense-only PP stage case is available.
        count = 0
        rewritten = {}
        for node in list(graph.nodes):
            match = _p2_match(node)
            if match is None:
                continue
            comm, comm_output, boundary, norm2 = match
            # Keep find+rewrite inline: downstream P2/P3 candidates may rely on
            # tensor_cast_sp_local metadata set by an earlier P2 in this walk.
            self._rewrite(graph, comm, comm_output, boundary, norm2, rewritten)
            count += 1
        return count

    @staticmethod
    def _rewrite(graph, comm, comm_output, boundary, norm2, rewritten):
        rank, rg = comm.args[1], comm.args[2]
        local_value = _replace_replayed_comm(graph, comm, comm_output, boundary, rank, rg, rewritten)
        norm2.replace_input_with(boundary, local_value)
        norm2.meta["tensor_cast_sp_local"] = True
        ag_dim = _shard_dim(norm2)
        for u in list(norm2.users):
            if u.op != "call_function" or u.target is not operator.getitem:
                continue
            if u.args[1] == 0 and is_dsa_attention(u):
                _keep_dsa_attention_local(graph, comm, u, rank, rg)
                continue
            if u.args[1] == 1 and (_is_p3_tail(u) or _is_p2_chain_tail(u)):
                continue  # residual stays local for P3
            _insert_all_gather(graph, u, ag_dim, rank, rg)

    def _apply_moe(self, graph):
        """Batch-rewrite all P2 patterns in a MoE graph from one snapshot."""
        matches = [match for node in graph.nodes if (match := _p2_moe_match(node)) is not None]
        rewritten = {}
        for comm, comm_output, boundary, norm2, comm_input_local in matches:
            if not comm_input_local:
                self._rewrite_pp_sp_allgather(graph, boundary, norm2)
            self._rewrite_moe(graph, comm, comm_output, boundary, norm2, comm_input_local, rewritten)
        return len(matches)

    @staticmethod
    def _rewrite_pp_sp_allgather(graph, boundary, norm2):
        """Move the model-annotated PP entry gather after the input norm."""
        residual = norm2.args[1] if norm2.args[0] is boundary else norm2.args[0]
        if not isinstance(residual, Node):
            return
        has_region = residual.target is _REGION_BEGIN
        gather = residual.args[0] if has_region else residual
        if not isinstance(gather, Node) or gather.target is not torch.ops.tensor_cast.pp_sp_all_gather.default:
            return
        local_input, dim, rank, rank_group = gather.args
        norm = next(user for user in residual.users if user.target is torch.ops.tensor_cast.rms_norm.default)

        # Keep the region marker on the local residual path when present.
        if has_region:
            residual.replace_input_with(gather, local_input)
            residual.meta["val"] = local_input.meta["val"]
        else:
            norm.replace_input_with(gather, local_input)
            norm2.replace_input_with(gather, local_input)
            residual = local_input
        residual.meta["tensor_cast_sp_local"] = True
        norm.meta["val"] = local_input.meta["val"]
        norm.meta["tensor_cast_sp_local"] = True
        norm_gather = _insert_all_gather(graph, norm, dim, rank, rank_group)
        norm_gather.meta = dict(gather.meta)
        graph.erase_node(gather)

    @staticmethod
    def _rewrite_moe(graph, comm, comm_output, boundary, norm2, comm_input_local, rewritten):
        rank, rg = comm.args[1], comm.args[2]
        if not comm_input_local:
            local_value = _replace_replayed_comm(graph, comm, comm_output, boundary, rank, rg, rewritten)
            norm2.replace_input_with(boundary, local_value)
            # ``add_rms_norm2`` derives its output shapes from its first input
            # (``torch.empty_like(x)``).  When the reduce-scattered attention
            # output lands in the residual slot, promote it to the
            # shape-defining ``x`` slot so the norm output truly becomes local;
            # the previous ``x`` moves to the residual slot and is restored to
            # the full-token domain by the selective all_gathers below.  This
            # keeps gate/topk and the MoE dispatch/combine token counts
            # consistent (issue #322).
            if norm2.args[0] is not local_value:
                prev_x = norm2.args[0]
                norm2.args = (local_value, prev_x, *norm2.args[2:])
        norm2.meta["tensor_cast_sp_local"] = True
        ag_dim = _shard_dim(norm2)
        for user in list(norm2.users):
            if user.op != "call_function" or user.target is not operator.getitem:
                continue
            if user.args[1] == 0 and is_dsa_attention(user):
                _keep_dsa_attention_local(graph, comm, user, rank, rg)
                continue
            if user.args[1] == 1 and (_is_moe_p3_tail(user) or _is_p2_chain_tail(user) or _is_moe_residual_add(user)):
                continue
            _insert_all_gather(graph, user, ag_dim, rank, rg)


def _first_ancestor(node, predicate):
    """Find an upstream FX node without recursing through an expanded model."""
    if not isinstance(node, Node):
        return None
    stack, visited = [node], set()
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        if predicate(current):
            return current
        # Push in reverse so traversal preserves the previous recursive order.
        stack.extend(arg for arg in reversed(current.args) if isinstance(arg, Node))
    return None


def _first_descendant(node, predicate, stop_predicate=None):
    """Find a downstream FX node iteratively, optionally pruning boundaries."""
    queue, visited, cursor = list(node.users), set(), 0
    while cursor < len(queue):
        current = queue[cursor]
        cursor += 1
        if current in visited:
            continue
        visited.add(current)
        if predicate(current):
            return current
        if stop_predicate is None or not stop_predicate(current):
            queue.extend(current.users)
    return None


class MoeLocalTokenRewriter:
    """Keep prefill MoE gate, routed experts, and shared experts SP-local.

    ``ParallelMoELayer`` emits a generic DP-domain wrapper before compilation:
    the norm result is gathered, gate logits and hidden states are sliced back
    to the TP-local token range, and the routed result is gathered again.  Once
    P2 has made the norm/residual genuinely sequence-local, those operations
    are redundant and, more importantly, break propagation into the next
    layer.  This rewriter is deliberately anchored on the TensorCast MoE top-k
    and routing ops so ordinary tensor slices/all-gathers are never folded.
    """

    def apply(self, graph):
        matches = self._find(graph)
        for match in matches:
            self._rewrite(graph, *match)
        return len(matches)

    def _find(self, graph):
        matches = []
        for topk in graph.nodes:
            match = self._find_one(topk)
            if match is not None:
                matches.append(match)
        return matches

    @staticmethod
    def _entry_gather_from_view(view_node):
        if not isinstance(view_node, Node) or not view_node.args:
            return None
        source = view_node.args[0]
        visited = set()
        while isinstance(source, Node) and source not in visited:
            visited.add(source)
            if source.op != "call_function":
                return None
            if source.target is _ALL_GATHER:
                return source
            if source.target in {_REGION_BEGIN, _REGION_END, _COPY_REGION}:
                source = source.args[0] if source.args else None
                continue
            if source.target is _COPY_REGION_V2:
                source = source.args[1] if len(source.args) > 1 else None
                continue
            return None
        return None

    @staticmethod
    def _find_one(topk):
        if topk.op != "call_function" or topk.target not in _MOE_TOPK_OPS or not topk.args:
            return None
        logits_slice = topk.args[0]
        if not isinstance(logits_slice, Node) or logits_slice.target is not _SLICE or not logits_slice.args:
            return None
        gate_logits = logits_slice.args[0]
        if not isinstance(gate_logits, Node):
            return None

        full_view = _first_ancestor(
            gate_logits,
            lambda n: (
                n.op == "call_function"
                and n.target in _VIEW_OPS
                and MoeLocalTokenRewriter._entry_gather_from_view(n) is not None
            ),
        )
        if full_view is None:
            return None
        view_shape = full_view.args[1] if len(full_view.args) > 1 else None
        if not isinstance(view_shape, (list, tuple)) or -1 not in view_shape:
            return None
        entry_gather = MoeLocalTokenRewriter._entry_gather_from_view(full_view)
        local_value = entry_gather.args[0]
        if not isinstance(local_value, Node) or not _is_moe_sp_local_value(local_value):
            return None

        hidden_slices = [
            user
            for user in full_view.users
            if user.op == "call_function"
            and user.target is _SLICE
            and any(u.op == "call_function" and u.target is _INIT_ROUTING for u in user.users)
        ]
        if len(hidden_slices) != 1:
            return None

        topk_indices = [
            user
            for user in topk.users
            if user.op == "call_function"
            and user.target is operator.getitem
            and len(user.args) > 1
            and user.args[1] == 1
        ]
        if len(topk_indices) != 1:
            return None
        unpermute = _first_descendant(
            topk_indices[0],
            lambda node: node.op == "call_function" and node.target is _UNPERMUTE_TOKENS,
            lambda node: node.op == "output",
        )
        if unpermute is None:
            return None
        exit_gather = _first_descendant(
            unpermute,
            lambda node: node.op == "call_function" and node.target is _ALL_GATHER,
            lambda node: node.op == "call_function" and node.target in {_ALL_REDUCE, _REDUCE_SCATTER},
        )
        if exit_gather is None:
            return None
        if any(_meta_shape(node) is None for node in (full_view, gate_logits, exit_gather)):
            logger.warning("Skipping SP MoE local-token rewrite because required shape metadata is missing")
            return None
        return full_view, entry_gather, local_value, gate_logits, hidden_slices[0], exit_gather

    @staticmethod
    def _rewrite(graph, full_view, entry_gather, local_value, gate_logits, hidden_slice, exit_gather):
        rank, rank_group = entry_gather.args[2], entry_gather.args[3]

        # Gate runs on local tokens. Keep the original gathered full-token view
        # for _dp_transform_enter's padding and TP slice on the hidden path.
        with graph.inserting_after(full_view):
            local_view = graph.call_function(full_view.target, (local_value, full_view.args[1]))
        local_view.meta = dict(full_view.meta)
        for user in list(full_view.users):
            if user is hidden_slice or user is local_view:
                continue
            user.replace_input_with(full_view, local_view)
        gate_full_shape = _meta_shape(full_view)
        gate_seq_dim = _shard_dim(full_view)
        gate_full_tokens = gate_full_shape[gate_seq_dim] if gate_full_shape else None
        gate_local_tokens = gate_full_tokens // _world_size(rank_group) if gate_full_tokens else None
        MoeLocalTokenRewriter._mark_local_descendants(
            local_view,
            gate_full_tokens,
            gate_local_tokens,
        )

        # Non-multistream vLLM Ascend runs the gate projection locally, then
        # restores full-token hidden states and router logits before the MoE
        # prepare stage pads/slices both tensors. Keep the original logits
        # slice so top-k consumes the same TP-local token range as hidden_slice.
        gate_gather = _insert_all_gather(graph, gate_logits, _shard_dim(gate_logits), rank, rank_group)
        if gate_gather is not None:
            gate_gather.meta = dict(gate_logits.meta)
            if isinstance(gate_gather, Node) and "val" in gate_gather.meta:
                _set_local_token_meta(gate_gather, gate_local_tokens, gate_full_tokens)

        # _dp_transform_exit restores full tokens. Reduce-scatter that result
        # back to the sequence-local residual domain.
        full_shape = _meta_shape(exit_gather)
        seq_dim = _shard_dim(exit_gather)
        full_tokens = full_shape[seq_dim] if full_shape else None
        local_tokens = full_tokens // _world_size(rank_group) if full_tokens else None
        with graph.inserting_after(exit_gather):
            local_output = graph.call_function(_REDUCE_SCATTER, (exit_gather, seq_dim, rank, rank_group))
        for user in list(exit_gather.users):
            if user is local_output:
                continue
            user.replace_input_with(exit_gather, local_output)
            MoeLocalTokenRewriter._mark_local_descendants(user, full_tokens, local_tokens)

        # In an expanded graph, the local MoE output is fused with the next
        # layer's input norm.  Repetition may instead expose a single-output
        # norm after the replay boundary.  Restore either normalized output to
        # the full-token attention domain; an add_rms_norm2 residual stays local
        # for the following o_proj reduce-scatter/P2 rewrite.
        boundary_norm = _first_descendant(
            local_output,
            lambda node: node.op == "call_function" and node.target in _SINGLE_OUTPUT_NORMS | {_ADD_RMS_NORM2},
            lambda node: node.op == "call_function" and node.target in {_ALL_GATHER, _REDUCE_SCATTER},
        )
        if boundary_norm is not None:
            boundary_norm.meta["tensor_cast_sp_local"] = True
            rank, rank_group = exit_gather.args[2], exit_gather.args[3]
            if boundary_norm.target in _SINGLE_OUTPUT_NORMS:
                gathered = _insert_all_gather(graph, boundary_norm, _shard_dim(boundary_norm), rank, rank_group)
                gathered.meta = dict(boundary_norm.meta)
                MoeLocalTokenRewriter._restore_full_descendants(gathered, local_tokens, full_tokens)
                return
            for user in list(boundary_norm.users):
                if user.op != "call_function" or user.target is not operator.getitem:
                    continue
                user.meta["tensor_cast_sp_local"] = True
                if user.args[1] == 0:
                    _insert_all_gather(graph, user, _shard_dim(boundary_norm), rank, rank_group)

    @staticmethod
    def _mark_local_descendants(start, full_tokens=None, local_tokens=None):
        """Propagate local-layout evidence through the post-MoE value chain."""
        queue, visited = [start], set()
        stop_ops = {_ALL_GATHER, _ALL_REDUCE, _REDUCE_SCATTER}
        while queue:
            node = queue.pop()
            if node in visited or node.op != "call_function" or node.target in stop_ops:
                continue
            visited.add(node)
            node.meta["tensor_cast_sp_local"] = True
            if isinstance(node, Node) and "val" in node.meta:
                _set_local_token_meta(node, full_tokens, local_tokens)
            if (
                node.target in _VIEW_OPS
                and len(node.args) > 1
                and isinstance(node.args[1], (list, tuple))
                and full_tokens is not None
                and local_tokens is not None
            ):
                shape = list(node.args[1])
                # Do not rewrite flattened 2-D views when hidden_size happens to equal full_tokens.
                seq_dim = _shard_dim(node)
                if len(shape) == 3 and seq_dim < len(shape) and shape[seq_dim] == full_tokens:
                    shape[seq_dim] = local_tokens
                elif len(shape) == 2 and shape[0] == full_tokens:
                    shape[0] = local_tokens
                node.args = (node.args[0], shape, *node.args[2:])
            if _is_dsa_topk_indices(node):
                continue
            if node.target is _ADD_RMS_NORM2:
                queue.extend(
                    user
                    for user in node.users
                    if user.op == "call_function"
                    and user.target is operator.getitem
                    and len(user.args) > 1
                    and user.args[1] == 0
                    and is_dsa_attention(user)
                )
                continue
            queue.extend(node.users)

    @staticmethod
    def _restore_full_descendants(start, local_tokens=None, full_tokens=None):
        """Restore full-token metadata and static views up to a communication boundary."""
        queue, visited = [start], set()
        stop_ops = {_ALL_GATHER, _ALL_REDUCE, _REDUCE_SCATTER}
        while queue:
            node = queue.pop()
            if node in visited or node.op != "call_function":
                continue
            visited.add(node)
            if node is not start and node.target in stop_ops:
                continue
            node.meta.pop("tensor_cast_sp_local", None)
            if "val" in node.meta:
                _set_local_token_meta(node, local_tokens, full_tokens)
            if (
                node.target in _VIEW_OPS
                and len(node.args) > 1
                and isinstance(node.args[1], (list, tuple))
                and local_tokens is not None
                and full_tokens is not None
            ):
                shape = list(node.args[1])
                seq_dim = _shard_dim(node)
                if seq_dim < len(shape) and shape[seq_dim] == local_tokens:
                    shape[seq_dim] = full_tokens
                    node.args = (node.args[0], shape, *node.args[2:])
            queue.extend(node.users)


# ===================================================================
# SequenceParallelPass
# ===================================================================


class SequenceParallelPass(TensorCastGraphModulePass):
    """Sequence-parallel pass with ordered P1/P2/P3 rewrites."""

    def __init__(self):
        self._p1_rewriter = Pattern1Rewriter()
        self._p2_rewriter = Pattern2Rewriter()
        self._p3_rewriter = Pattern3Rewriter()
        self._moe_rewriter = MoeLocalTokenRewriter()

    def __call__(self, gm):
        if not config.compilation.passes.enable_sequence_parallel:
            return gm
        graph = gm.graph
        ws = self._get_world_size(graph)
        if ws <= 1:
            return gm

        logger.debug("SP pass: world_size=%d", ws)

        # Discover and rewrite each independent pattern family in one batch.
        # P2 matching is structural, so all decoder layers are selected from
        # the original graph without waiting for local-layout metadata from a
        # preceding layer.  P3 and MoE then consume the graph state established
        # by the completed P2 batch.
        p1 = self._p1_rewriter.apply(graph)
        p2 = self._p2_rewriter.apply(graph)
        p3 = self._p3_rewriter.apply(graph)
        moe = self._moe_rewriter.apply(graph)
        logger.debug("SP ordered rewrites: %d P1, %d P2, %d MoE matches", p1, p2, moe)
        logger.debug("SP ordered rewrites: %d P3 matches", p3)

        if p1 == 0 and p2 == 0 and p3 == 0 and moe == 0:
            return gm

        gm.graph.eliminate_dead_code()
        gm.graph.lint()
        gm.recompile()
        return gm

    @staticmethod
    def _get_world_size(graph):
        for n in graph.nodes:
            if (
                n.op == "call_function"
                and n.target is _ALL_REDUCE
                and len(n.args) >= 3
                and isinstance(n.args[2], (list, tuple))
            ):
                return len(n.args[2])
        return 0
