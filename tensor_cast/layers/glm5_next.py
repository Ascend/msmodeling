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
from .quant_linear import TensorCastQuantLinear, fuse_quant_linear_params, run_quant_linear
from . import COLWISE_LINEAR
from ..core.pcp import pcp_local_rows
from ..utils import exact_division


class Glm5NextSparseAttention(Glm5SparseAttention):
    """Reuse GLM5 sparse-MLA semantics for GLM5Next DSA layers.

    GLM5Next currently configures all indexer layers as ``full``.  The parent
    class retains the established full/shared IndexShare behaviour should a
    compatible GLM5Next configuration expose it in the future.
    """

    # The reference profile keeps V-up and the decomposed kv_b projection in
    # BF16 while quantizing the attention KV cache path.
    v_up_projection_quantized = False
    kv_b_projection_quantized = False
    use_q_absorb_projection_op = True
    prefill_uses_latent_kv = True

    @staticmethod
    def cache_layout(text_config, dtype):
        """Byte-packed C8 cache row for quantized sparse KV.

        ``dtype`` is the attention quantization format (FP8 or INT8); the
        input generator stores the packed row in a uint8 byte cache.
        """
        if dtype not in (torch.float8_e4m3fn, torch.int8):
            return None
        from ..core.cache_layout import AttentionCacheLayout

        latent = int(text_config.kv_lora_rank)
        extra = int(text_config.qk_rope_head_dim)
        return AttentionCacheLayout(latent + 2 * extra + 4 * ((latent + 127) // 128), torch.float32)

    def _quantize_attention_query(self) -> bool:
        """SparseFlashAttention C8 quantizes KV while keeping Q in model dtype."""
        return False

    def _postprocess_unfused_mla_kv(self, kv_c, k_rope, cos, sin):
        kv_c = kv_c.reshape(-1, 1, 1, self.kv_lora_rank)
        kv_c = torch.ops.tensor_cast.rms_norm(
            kv_c,
            self.kv_a_layernorm.weight,
            (
                getattr(
                    self.kv_a_layernorm,
                    "variance_epsilon",
                    getattr(self.kv_a_layernorm, "eps", None),
                )
                or torch.finfo(kv_c.dtype).eps
            ),
        )
        kv_c = kv_c.reshape(-1, self.kv_lora_rank)
        k_rope = torch.ops.tensor_cast.apply_rope_single(k_rope, cos, sin, True, False)
        return kv_c, k_rope

    def _compute_sfa_prolog(self, hidden_states_view, cos, sin, *, pcp_sharded, defer_kv_postprocess=False):
        del pcp_sharded
        qa = self.q_a_proj(hidden_states_view)
        # Start KV-A while the independent Q-B projection is still pending.
        kv = self.kv_a_proj_with_mqa(hidden_states_view)
        qa_normed = torch.ops.tensor_cast.rms_norm(
            qa,
            self.q_a_layernorm.weight,
            (
                getattr(
                    self.q_a_layernorm,
                    "variance_epsilon",
                    getattr(self.q_a_layernorm, "eps", None),
                )
                or torch.finfo(qa.dtype).eps
            ),
        )
        q = self.q_b_proj(qa_normed)
        q = q.view(-1, self._num_heads_per_rank, self.qk_head_dim)
        q_nope, q_rope = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        kv_c, k_rope = kv.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        if not defer_kv_postprocess:
            kv_c, k_rope = self._postprocess_unfused_mla_kv(kv_c, k_rope, cos, sin)
        q_rope = torch.ops.tensor_cast.apply_rope_single(q_rope, cos, sin, True, False)
        return torch.cat((q_nope, q_rope), dim=-1), kv_c, k_rope, qa_normed, None

    def _write_prefill_mla_cache(self, kv, rope, cache, attention_meta, *, already_global=False):
        quant_config = self.quant_config
        if (
            quant_config is None
            or cache is None
            or attention_meta is None
            or cache.dtype not in (torch.int8, torch.uint8)
        ):
            return super()._write_prefill_mla_cache(kv, rope, cache, attention_meta, already_global=already_global)
        rows, width = kv.shape
        groups = (width + 127) // 128
        if int(cache.shape[-1]) != width + 2 * rope.shape[-1] + 4 * groups:
            return super()._write_prefill_mla_cache(kv, rope, cache, attention_meta, already_global=already_global)
        if width <= 128:
            grouped = kv.reshape(rows, 1, width)
        else:
            padded_width = groups * 128
            padded = kv
            if padded_width != width:
                padded = kv.new_zeros((rows, padded_width))
                padded[:, :width] = kv
            grouped = padded.reshape(rows, groups, 128)
        quantized, scales = torch.ops.tensor_cast.dynamic_quantize_symmetric(
            grouped, [-1], torch.float32, quant_config.get_quant_dtype()
        )
        if width <= 128:
            quantized = quantized.reshape(rows, width)
        else:
            quantized = quantized.reshape(rows, groups * 128)[:, :width]
        scales = scales.reshape(rows, groups)
        pcp_slots = getattr(attention_meta, "pcp_slot_mapping", None)
        pcp = pcp_slots is not None and self.pcp_group.world_size > 1
        if pcp and not already_global:
            quantized = self.pcp_group.all_gather(quantized, dim=0)
            rope = self.pcp_group.all_gather(rope, dim=0)
            scales = self.pcp_group.all_gather(scales, dim=0)
        slots = pcp_slots if pcp else attention_meta.slot_mapping
        if slots is None:
            return
        torch.ops.tensor_cast.sfa_c8_local_cache_write(quantized, rope, scales, cache, slots.reshape(-1))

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


_KDA_FUSED_PROJECTION_CACHE = "_tensor_cast_fused_kda_projection"
_KDA_FUSED_PROJECTION_UNSET = object()


def _kda_source_projections(module):
    """The six KDA projections vllm-ascend merges into ``in_proj_qkvbfg_a``."""
    return (
        module.q_proj,
        module.k_proj,
        module.v_proj,
        module.b_proj,
        module.forget_gate.f_a_proj,
        module.g_a_proj,
    )


def _float_kda_weight(projections):
    """Concatenate the TP-local float weights of the six KDA projections."""
    weights = []
    for projection in projections:
        inner = getattr(projection, "_inner", projection)
        if getattr(inner, "qweight", None) is not None:
            return None
        if getattr(inner, "bias", None) is not None:
            return None
        weight = getattr(inner, "weight", None)
        if weight is None or weight.dim() != 2:
            return None
        weights.append(weight)
    if len({int(weight.shape[1]) for weight in weights}) != 1 or len({weight.dtype for weight in weights}) != 1:
        return None
    return torch.cat(weights, dim=0), tuple(int(weight.shape[0]) for weight in weights)


def _quant_kda_params(projections):
    """Merge the TP-local quantized parameters of the six KDA projections."""
    inners = [getattr(projection, "_inner", projection) for projection in projections]
    if not all(isinstance(inner, TensorCastQuantLinear) for inner in inners):
        return None
    merged = fuse_quant_linear_params(inners)
    if merged is None:
        return None
    return merged, tuple(int(inner.qweight.shape[0]) for inner in inners)


def _build_fused_kda_projection(module):
    """Build compatible float/quantized GEMM groups; return None for full fallback."""
    projections = _kda_source_projections(module)
    if any(getattr(projection, "gather_slice_data", False) is True for projection in projections):
        return None
    quant_indices = [
        index
        for index, projection in enumerate(projections)
        if isinstance(getattr(projection, "_inner", projection), TensorCastQuantLinear)
    ]
    float_indices = [index for index in range(len(projections)) if index not in quant_indices]
    groups = []
    for indices, kind in ((float_indices, "float"), (quant_indices, "quant")):
        if len(indices) < 2:
            continue
        selected = [projections[index] for index in indices]
        built = _float_kda_weight(selected) if kind == "float" else _quant_kda_params(selected)
        if built is not None:
            payload, widths = built
            groups.append((kind, payload, widths, indices))
    return groups or None


def _kda_fusion_enabled(module):
    qkv_group = getattr(module, "tensor_cast_qkv_iproj_group", None)
    return qkv_group is None or qkv_group.world_size == 1


def prepare_fused_kda_projection(module) -> None:
    """Materialise the fused KDA input projection before the timed run starts."""
    if getattr(module, _KDA_FUSED_PROJECTION_CACHE, _KDA_FUSED_PROJECTION_UNSET) is _KDA_FUSED_PROJECTION_UNSET:
        setattr(
            module,
            _KDA_FUSED_PROJECTION_CACHE,
            _build_fused_kda_projection(module) if _kda_fusion_enabled(module) else None,
        )


def _fused_kda_projections(module, hidden_states):
    """Return fused Q/K/V/Beta/F_a/G_a projections or ``None`` to use per-projection path."""
    cached = getattr(module, _KDA_FUSED_PROJECTION_CACHE, _KDA_FUSED_PROJECTION_UNSET)
    if cached is _KDA_FUSED_PROJECTION_UNSET:
        cached = _build_fused_kda_projection(module)
        setattr(module, _KDA_FUSED_PROJECTION_CACHE, cached)
    if cached is None:
        return None
    outputs = [None] * 6
    for kind, payload, widths, indices in cached:
        output = run_quant_linear(payload, hidden_states) if kind == "quant" else F.linear(hidden_states, payload)
        for index, part in zip(indices, torch.split(output, widths, dim=-1)):
            outputs[index] = part
    for index, projection in enumerate(_kda_source_projections(module)):
        if outputs[index] is None:
            outputs[index] = projection(hidden_states)
    return tuple(outputs)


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
    head_group = getattr(self.o_proj, "tp_group", None)
    manual_reduce = head_group is not None and not self.o_proj.reduce_output
    restore_pcp_batch = manual_reduce and pcp_group is not None and pcp_group.world_size > 1 and restore_idx is not None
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

    head_group_size = head_group.world_size if manual_reduce else getattr(self, "tensor_cast_tp_size", 1)
    heads = exact_division(self.num_heads, head_group_size)
    dim = self.head_dim
    rank = head_group.rank_in_group if manual_reduce else getattr(self, "tensor_cast_tp_rank", 0)
    shape = (*hidden_states.shape[:2], heads, dim)
    qkv_group = getattr(self, "tensor_cast_qkv_iproj_group", None)
    projections = _fused_kda_projections(self, hidden_states) if _kda_fusion_enabled(self) else None
    if projections is None:
        q, k, v, beta = project_owner_inputs(
            hidden_states,
            qkv_group,
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.b_proj,
        )
        q, k, v = q.view(shape), k.view(shape), v.view(shape)
        forget = self.forget_gate.f_b_proj(self.forget_gate.f_a_proj(hidden_states)).view(shape)
        gate = self.g_b_proj(self.g_a_proj(hidden_states)).view(shape)
    else:
        q, k, v, beta, f_a, g_a = projections
        q, k, v = q.view(shape), k.view(shape), v.view(shape)
        forget = self.forget_gate.f_b_proj(f_a).view(shape)
        gate = self.g_b_proj(g_a).view(shape)
    # Conv and scalar parameters are not Linear modules: explicitly select each
    # local Q/K/V head partition without applying a global-group Conv1d.
    start, end = rank * heads * dim, (rank + 1) * heads * dim
    conv = self.conv1d.weight.view(3, self.num_heads * dim, self.conv_kernel_size)[:, start:end]
    # The reference profile runs ``causal_conv1d`` as its own kernel before the
    # KDA composite, so the convolution is emitted separately.
    conv_out = torch.ops.tensor_cast.glm5_next_kda_conv(
        q,
        k,
        v,
        conv.contiguous(),
        metadata.query_lens,
        metadata.seq_lens,
    )
    decode_flags = list(metadata.is_decode_values)
    num_spec = max(int(getattr(metadata, "num_spec", 0)), 0)
    lower_bound = self.forget_gate.safe_gate_lower_bound
    a_log = self.forget_gate.A_log[rank * heads : (rank + 1) * heads]
    dt_bias = self.forget_gate.dt_bias[start:end]
    state = caches[self.layer_idx]
    common = (a_log, dt_bias, state, lower_bound, num_spec)

    def run_kda(parts):
        q_p, k_p, v_p, forget_p, beta_p, conv_p, qlens_p, slens_p, phases_p = parts
        args = (q_p, k_p, v_p, forget_p, beta_p, conv_p, *common[:3], qlens_p, slens_p, phases_p, *common[3:])
        if any(phases_p):
            return torch.ops.tensor_cast.glm5_next_kda(*args) if all(phases_p) else None
        prepared = torch.ops.tensor_cast.glm5_next_chunk_kda_fwd_prepare(*args, None)
        return torch.ops.tensor_cast.glm5_next_chunk_kda_recurrence(*args, prepared)

    if all(decode_flags) or not any(decode_flags):
        output = run_kda((q, k, v, forget, beta, conv_out, query_lens, seq_lens, decode_flags))
    else:
        # Mixed batch: route contiguous phase runs so prefill requests still
        # use chunk-KDA while decode requests use the recurrent composite.
        try:
            lengths = query_lens.tolist()
        except (RuntimeError, TypeError, NotImplementedError):
            lengths = list(getattr(metadata, "query_lens_values", None) or [])
        can_split = (
            hidden_states.dim() == 3
            and hidden_states.shape[0] == 1
            and len(lengths) == len(decode_flags)
            and sum(lengths) == hidden_states.shape[1]
            and all(length > 0 for length in lengths)
        )
        if not can_split:
            output = torch.ops.tensor_cast.glm5_next_kda(
                q, k, v, forget, beta, conv_out, *common[:3], query_lens, seq_lens, decode_flags, *common[3:]
            )
        else:
            outputs = []
            token_start = req_start = 0
            for req_end in range(1, len(decode_flags) + 1):
                if req_end < len(decode_flags) and decode_flags[req_end] == decode_flags[req_start]:
                    continue
                token_end = token_start + sum(lengths[req_start:req_end])
                run_output = run_kda(
                    (
                        q[:, token_start:token_end],
                        k[:, token_start:token_end],
                        v[:, token_start:token_end],
                        forget[:, token_start:token_end],
                        beta[:, token_start:token_end],
                        conv_out[:, token_start:token_end],
                        query_lens[req_start:req_end],
                        seq_lens[req_start:req_end],
                        decode_flags[req_start:req_end],
                    )
                )
                if run_output is None:
                    outputs = None
                    break
                outputs.append(run_output)
                token_start, req_start = token_end, req_end
            output = (
                torch.ops.tensor_cast.glm5_next_kda(
                    q, k, v, forget, beta, conv_out, *common[:3], query_lens, seq_lens, decode_flags, *common[3:]
                )
                if outputs is None
                else torch.cat(outputs, dim=1)
            )
    # The reference runs gated RMSNorm as its own kernel after the KDA rule.
    output = torch.ops.tensor_cast.linear_attn_gated_rmsnorm(
        output, gate, self.o_norm.weight, self.o_norm.variance_epsilon, "sigmoid"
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


def prepare_glm5_next_mhc_weights(module):
    """Keep HC projection and mixing parameters in FP32 before tracing."""
    for name in ("fn", "scale", "base"):
        parameter = getattr(module, name)
        if parameter.dtype != torch.float32:
            converted = torch.nn.Parameter(parameter.detach().to(torch.float32), requires_grad=parameter.requires_grad)
            setattr(module, name, converted)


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
