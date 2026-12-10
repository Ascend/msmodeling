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

"""GLM-5.3-Flash language-only wrappers.

The upstream GLM5Next implementation has the same MLA tensor layout as the
existing GLM5 DSA path, but its decoder passes ``None`` for RoPE because this
model uses NoPE on MLA layers.  TensorCast's MLA wrapper still needs a
shape-carrying pair of tensors, including when the rotary dimension is zero.
"""

import torch
import torch.nn.functional as F

from .glm5 import Glm5SparseAttention
from .kda_projection_tp import project_owner_inputs
from .mla import tp_plan_nested_module_path
from . import COLWISE_LINEAR
from ..core.pcp import pcp_local_rows
from ..utils import exact_division


class Glm5NextSparseAttention(Glm5SparseAttention):
    """Reuse GLM5 sparse-MLA semantics for GLM5Next DSA layers.

    GLM5Next currently configures all indexer layers as ``full``.  The parent
    class retains the established full/shared IndexShare behaviour should a
    compatible GLM5Next configuration expose it in the future.
    """

    @property
    def indexer_cache_width(self) -> int:
        """Packed k-pool state: key, compression logits, and one valid flag."""
        return 2 * int(self.indexer.head_dim) + 1

    @property
    def indexer_cache_dtype(self) -> torch.dtype:
        """HF stores the k-pool state in the indexer projection dtype."""
        return self.indexer.wq_b.weight.dtype

    @classmethod
    def build_tp_plan_extras(cls, prefix, params, config_info):
        local_params = {**params, "head_num": config_info.linear_num_heads}
        return {
            tp_plan_nested_module_path(prefix, projection): (COLWISE_LINEAR, dict(local_params))
            # q_proj is already covered by the generic MLA plan. Repeating it
            # through this broad nested glob would wrap and shard it twice.
            for projection in ("k_proj", "v_proj", "b_proj", "forget_gate.f_b_proj", "g_b_proj")
        }

    def _run_sparse_attention_indexer(
        self, hidden_states, qa_normed, position_embeddings, attention_meta=None, **kwargs
    ):
        if attention_meta is None:
            raise ValueError("GLM5Next k-pool requires per-request attention metadata")
        indexer = self.indexer
        q = indexer.wq_b(qa_normed).view(*hidden_states.shape[:2], indexer.num_heads, indexer.head_dim)
        k = torch.ops.tensor_cast.layer_norm(
            indexer.wk(hidden_states), indexer.k_norm.weight, indexer.k_norm.bias, indexer.k_norm.eps
        )
        gates = F.linear(hidden_states, indexer.index_kpool_compress_gate)
        weights = indexer.weights_proj(hidden_states)
        cache = kwargs["indexer_cache_by_layers"][self.layer_idx]
        return torch.ops.tensor_cast.glm5_next_kpool_indexer(
            q,
            k,
            gates,
            weights,
            indexer.index_kpool_compress_ape,
            cache,
            attention_meta.query_lens,
            attention_meta.seq_lens,
            indexer.index_kpool,
            indexer.topk_limit,
            indexer.index_kpool_always_select_tail,
        )

    def _get_backend_kwargs(self, pre_attn_out):
        return {"topk_limit": pre_attn_out.shape[-1], "topk_indices": pre_attn_out}


def glm5_next_kda_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    """Keep real projection/TP calls around a KDA-specific semantic core."""
    extra = getattr(self, "_extra_forward_kwargs", {})
    metadata = kwargs.get("attention_meta", extra.get("attention_meta"))
    caches = kwargs.get("kv_cache_by_layers", extra.get("kv_cache_by_layers"))
    if metadata is None or caches is None:
        raise ValueError("GLM5Next KDA requires attention_meta and per-layer recurrent state")
    if attention_mask is not None:
        hidden_states = torch.ops.tensor_cast.linear_attn_apply_padding_mask(hidden_states, attention_mask)

    # Prefill Context Parallel restores the global batch before the recurrent
    # update (vllm-ascend ``kda_pcp_gather``): the recurrence walks the sequence
    # in causal order and cannot start from a DualChunkSwap rank slice, so every
    # PCP rank all-gathers the whole sequence and then advances only its own head
    # partition (``get_kda_parallel_size`` = TP x PCP). The o_proj partials are
    # summed over TP and PCP with one all-reduce (vllm-ascend keeps the gathered
    # rows, it does not reduce-scatter), then this rank selects its own rows back.
    # Decode rows are never token-sharded, so a batch without the prefill
    # permutations (mixed prefill/decode) keeps the rank-local path.
    pcp_group = getattr(self, "tensor_cast_pcp_group", None)
    restore_idx = getattr(metadata, "pcp_restore_idx", None)
    restore_pcp_batch = pcp_group is not None and pcp_group.world_size > 1 and restore_idx is not None
    token_dim = 1 if hidden_states.dim() == 3 else 0
    if restore_pcp_batch:
        hidden_states = pcp_group.all_gather(hidden_states, dim=token_dim)
        hidden_states = torch.index_select(hidden_states, token_dim, restore_idx)
        # The KDA cost model splits per request and validates that the lengths
        # add up to the token count, so a gathered batch reports global lengths.
        query_lens = getattr(metadata, "pcp_global_query_lens", None)
        seq_lens = getattr(metadata, "pcp_global_seq_lens", None)
        if query_lens is None or seq_lens is None:
            query_lens, seq_lens = metadata.query_lens, metadata.seq_lens
    else:
        query_lens, seq_lens = metadata.query_lens, metadata.seq_lens

    heads = exact_division(self.num_heads, getattr(self, "tensor_cast_tp_size", 1))
    dim = self.head_dim
    rank = getattr(self, "tensor_cast_tp_rank", 0)
    shape = (*hidden_states.shape[:2], heads, dim)
    q, k, v, beta = project_owner_inputs(
        hidden_states,
        getattr(self, "tensor_cast_qkv_iproj_group", None),
        self.q_proj,
        self.k_proj,
        self.v_proj,
        self.b_proj,
    )
    q, k, v = q.view(shape), k.view(shape), v.view(shape)
    forget = self.forget_gate.f_b_proj(self.forget_gate.f_a_proj(hidden_states)).view(shape)
    gate = self.g_b_proj(self.g_a_proj(hidden_states)).view(shape)
    # Conv and scalar parameters are not Linear modules: explicitly select each
    # local Q/K/V head partition without applying a global-group Conv1d.
    start, end = rank * heads * dim, (rank + 1) * heads * dim
    conv = self.conv1d.weight.view(3, self.num_heads * dim, self.conv_kernel_size)[:, start:end]
    output = torch.ops.tensor_cast.glm5_next_kda(
        q,
        k,
        v,
        forget,
        beta,
        gate,
        conv.contiguous(),
        self.forget_gate.A_log[rank * heads : (rank + 1) * heads],
        self.forget_gate.dt_bias[start:end],
        self.o_norm.weight,
        caches[self.layer_idx],
        query_lens,
        seq_lens,
        metadata.is_decode_values,
        self.forget_gate.safe_gate_lower_bound,
        self.o_norm.variance_epsilon,
    )
    output = self.o_proj(output.flatten(-2))
    if restore_pcp_batch:
        # KDA heads are partitioned over TP x PCP, so the o_proj output is a
        # partial head sum over both axes. TP ranks hold the same gathered rows:
        # reduce them first, then let the PCP all-reduce sum the remaining head
        # partials on the full gathered sequence.
        tp_group = getattr(self, "tensor_cast_tp_group", None)
        if tp_group is not None and tp_group.world_size > 1:
            output = tp_group.all_reduce(output)
        output = pcp_group.all_reduce(output)
        local_rows = pcp_local_rows(
            metadata.query_lens.tolist(),
            pcp_group.world_size,
            pcp_group.rank_in_group,
            device=output.device,
        )
        return torch.index_select(output, token_dim, local_rows)
    return output


def glm5_next_mhc_forward(self, hidden_streams):
    hc_mult = self.hc_mult
    flat = hidden_streams.float().flatten(start_dim=2)
    inv_rms = torch.ops.tensor_cast.hc_pre_inv_rms(hidden_streams, hc_mult)
    mixes = torch.matmul(flat, self.fn.float().transpose(0, 1)) * inv_rms
    collapsed, post, comb = torch.ops.tensor_cast.hc_pre_sinkhorn(
        mixes,
        hidden_streams,
        self.scale,
        self.base,
        hc_mult,
        self.hc_sinkhorn_iters,
        self.hc_eps,
    )
    return post, comb, collapsed


def glm5_next_mhc_head_forward(self, hidden_streams):
    return torch.ops.tensor_cast.mhc_head(hidden_streams)


def glm5_next_decoder_forward(
    self,
    hidden_states,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    use_cache=False,
    position_embeddings=None,
    prev_topk_indices=None,
    **kwargs,
):
    """Preserve the upstream collapse/sublayer/expand ordering at both sites."""
    residual = hidden_states
    post, comb, collapsed = self.attn_hc(hidden_states)
    collapsed = self.input_layernorm(collapsed)
    topk_indices = None
    # The MTP block runs on its own PCP token domain: its prefill step already
    # owns the gathered global rows ("global"), later steps own one replicated
    # token ("replicated"). Main layers leave this unset and use the rank-local
    # prefill path.
    spec_step_idx = kwargs.get("spec_step_idx")
    pcp_mode = None
    if spec_step_idx is not None:
        pcp_mode = "global" if spec_step_idx == 0 else "replicated"
    if self.block_type == "linear_attention":
        output = self.self_attn(
            collapsed,
            cache_params=past_key_values,
            attention_mask=attention_mask,
            pcp_mode=pcp_mode,
            **kwargs,
        )
    else:
        if position_embeddings is None:
            position_embeddings = glm5_next_nope_position_embeddings(collapsed)
        output, _, topk_indices = self.self_attn(
            hidden_states=collapsed,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            prev_topk_indices=prev_topk_indices,
            pcp_mode=pcp_mode,
            **kwargs,
        )
    hidden_states = torch.ops.tensor_cast.hc_post(output, residual, post, comb, self.attn_hc.hc_mult)
    residual = hidden_states
    post, comb, collapsed = self.ffn_hc(hidden_states)
    feed_forward_input = self.post_attention_layernorm(collapsed)
    attention_meta = kwargs.get("attention_meta")
    if getattr(self.mlp, "pcp_group", None) is not None and (attention_meta is not None or pcp_mode is not None):
        output = self.mlp(feed_forward_input, attention_meta=attention_meta, pcp_mode=pcp_mode)
    else:
        output = self.mlp(feed_forward_input)
    return torch.ops.tensor_cast.hc_post(output, residual, post, comb, self.ffn_hc.hc_mult), topk_indices


def glm5_next_nope_position_embeddings(hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return zero-width RoPE tensors for a GLM5Next NoPE MLA invocation."""
    sequence_length = hidden_states.shape[1]
    empty = hidden_states.new_empty((sequence_length, 0))
    return empty, empty
