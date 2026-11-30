# Copyright (C) 2025 HuggingFace Inc. team.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3 of the License.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
import logging
from typing import Optional

import torch
import torch.nn.functional as F

from ..model_config import MlaConfig
from ..parallel_group import ParallelGroup, ParallelGroupManager
from ..quantize_utils import QuantScheme
from ..utils import exact_division
from .attention import AttentionMetadataBase
from . import COLWISE_LINEAR, ROWWISE_LINEAR
from .mla import (
    DeepseekSparseAttention,
    MultiheadLatentAttentionTensorCast,
    _resolve_sparse_topk_limit,
)
from .mtp import MultiTokenPredictorLayer
from .quant_linear import TensorCastQuantLinear
from .utils import apply_static_quant_linear, ModelWrapperBase

logger = logging.getLogger(__name__)


def _write_v4_paged_kv(
    rows: torch.Tensor,
    cache: torch.Tensor,
    seq_lens: Optional[torch.Tensor],
    boundary_rows: int = 0,
) -> torch.Tensor:
    """Publish compressor scratch rows through the Ascend paged Scatter ABI."""
    indices = torch.empty(rows.shape[0] * rows.shape[1], dtype=torch.int32, device=rows.device)
    return torch.ops.tensor_cast.scatter_nd_update_mla(rows, cache, indices, 128, seq_lens, "PA_BSND", boundary_rows)


# ============================================================
# V4 MoE gate routing helpers
# ============================================================

# Activation granularities the fused quantized batched matmul can rebuild:
# one scale per token (PER_SAMPLE) or one scale per tile (PER_TENSOR).
_FUSED_ACTIVATION_GRANULARITIES = ("PER_TENSOR", "PER_SAMPLE")


def has_deepseek_v4_hash_routing(gate: torch.nn.Module, moe_layer_idx: Optional[int]) -> bool:
    gate_hash = getattr(gate, "hash", None)
    if gate_hash is not None:
        return bool(gate_hash)
    return moe_layer_idx is not None and moe_layer_idx < 3


def compute_v4_gate_scores(
    gate: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, float, bool]:
    gate_weight = _extract_gate_weight(gate)
    score_func = str(getattr(gate, "score_func", "sqrtsoftplus"))
    route_scale = float(getattr(gate, "route_scale", 1.0))
    scores = F.linear(hidden_states.float(), gate_weight.float())
    if score_func == "softmax":
        scores = scores.softmax(dim=-1)
    elif score_func == "sigmoid":
        scores = scores.sigmoid()
    else:
        scores = F.softplus(scores).sqrt()
    return scores, route_scale, score_func != "softmax"


def _slice_token_tensor_by_tp(tensor: torch.Tensor, tp_size: int, tp_rank: int) -> torch.Tensor:
    if tp_size <= 1:
        return tensor
    if tp_rank < 0 or tp_rank >= tp_size:
        raise ValueError(f"tp_rank must be in [0, {tp_size}), got {tp_rank}")

    if tensor.ndim > 2:
        tensor = tensor.reshape(-1, tensor.shape[-1])

    num_tokens = tensor.shape[0]
    pad = (-num_tokens) % tp_size
    if pad > 0:
        tensor = F.pad(tensor, (0, 0, 0, pad))
    return torch.tensor_split(tensor, tp_size, dim=0)[tp_rank]


def _slice_input_ids_by_tp(input_ids: torch.Tensor, tp_size: int, tp_rank: int) -> torch.Tensor:
    if tp_size <= 1:
        return input_ids
    if tp_rank < 0 or tp_rank >= tp_size:
        raise ValueError(f"tp_rank must be in [0, {tp_size}), got {tp_rank}")

    input_ids = input_ids.reshape(-1)
    pad = (-input_ids.shape[0]) % tp_size
    if pad > 0:
        input_ids = F.pad(input_ids, (0, pad), value=0)
    return torch.tensor_split(input_ids, tp_size, dim=0)[tp_rank]


def route_deepseek_v4_gate(
    gate: torch.nn.Module,
    hidden_states: torch.Tensor,
    top_k: int,
    input_ids: Optional[torch.Tensor] = None,
    moe_layer_idx: Optional[int] = None,
    *,
    tp_size: int = 1,
    tp_rank: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores, route_scale, normalize_weights = compute_v4_gate_scores(gate, hidden_states)
    use_hash_routing = has_deepseek_v4_hash_routing(gate, moe_layer_idx)
    topk_weights, topk_indices = route_v4_gate_tail(
        gate,
        top_k,
        use_hash_routing,
        scores,
        normalize_weights,
        route_scale,
        input_ids,
        tp_size=tp_size,
        tp_rank=tp_rank,
    )
    return topk_indices, topk_weights.to(hidden_states.dtype)


def route_v4_gate_tail(
    gate: torch.nn.Module,
    top_k: int,
    hash_routing: bool,
    scores: torch.Tensor,
    normalize_weights: bool,
    route_scale: float,
    input_ids: Optional[torch.Tensor],
    *,
    tp_size: int = 1,
    tp_rank: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tp_size > 1:
        scores = _slice_token_tensor_by_tp(scores, tp_size, tp_rank)
        if hash_routing and input_ids is not None:
            input_ids = _slice_input_ids_by_tp(input_ids, tp_size, tp_rank)

    if hash_routing:
        if input_ids is None:
            raise ValueError("DeepSeek V4 hash routing requires input_ids")
        tid2eid = _extract_tid2eid(gate)
        if tid2eid is None:
            raise ValueError("DeepSeek V4 hash routing requires gate.tid2eid")
        topk_weights, topk_indices = torch.ops.tensor_cast.moe_gating_top_k_hash(
            scores,
            top_k,
            normalize_weights,
            route_scale,
            input_ids,
            tid2eid,
        )
    else:
        bias = _extract_gate_bias(gate)
        topk_weights, topk_indices = torch.ops.tensor_cast.moe_gating_top_k(
            scores,
            top_k,
            normalize_weights,
            route_scale,
            bias,
        )
    gate_dtype = gate.weight.dtype if hasattr(gate, "weight") and hasattr(gate.weight, "dtype") else scores.dtype
    return topk_weights.to(gate_dtype), topk_indices


def _extract_gate_weight(gate: torch.nn.Module) -> torch.Tensor:
    weight = getattr(gate, "weight", None)
    if weight is not None:
        return weight.data if hasattr(weight, "data") else weight
    for param in gate.parameters(recurse=True):
        if param.ndim == 2:
            return param.data
    raise AttributeError("Hash-routing MoE gate must expose a 2D weight tensor for cost modeling")


def _extract_tid2eid(gate: torch.nn.Module) -> torch.Tensor | None:
    tid2eid = getattr(gate, "tid2eid", None)
    if tid2eid is None:
        return None
    return tid2eid.data if hasattr(tid2eid, "data") else tid2eid


def _extract_gate_bias(gate: torch.nn.Module) -> torch.Tensor | None:
    bias = getattr(gate, "bias", None)
    if bias is None:
        bias = getattr(gate, "e_score_correction_bias", None)
    if bias is None:
        return None
    return bias.data if hasattr(bias, "data") else bias


# ============================================================
# V4 MLA attention helpers
# ============================================================


def get_window_topk_idxs(
    window_size: int,
    batch_size: int,
    seq_length: int,
    device: torch.device,
    is_decode: bool = False,
) -> torch.Tensor:
    W = int(window_size)
    sl = int(seq_length)
    width = W if is_decode else min(sl, W)
    return torch.arange(width, device=device, dtype=torch.long).view(1, 1, -1).expand(int(batch_size), sl, -1)


def get_compress_topk_idxs(
    ratio: int,
    batch_size: int,
    seq_length: int,
    device: torch.device,
    total_seq_length: Optional[int] = None,
) -> torch.Tensor:
    R = int(ratio)
    query_len = int(seq_length)
    effective_seq_length = int(total_seq_length) if total_seq_length is not None else query_len
    width = max(effective_seq_length // R, 1)
    return torch.arange(width, device=device, dtype=torch.long).view(1, 1, -1).expand(int(batch_size), query_len, -1)


def _resolve_max_total_seq_len(attention_meta: Optional[AttentionMetadataBase]) -> Optional[int]:
    """Resolve batch max total sequence length without requiring tensor scalar extraction."""
    if attention_meta is None:
        return None
    max_total_seq_len = getattr(attention_meta, "max_total_seq_len", None)
    if max_total_seq_len is None:
        # Compatibility for hand-built metadata that still uses the old field name.
        max_total_seq_len = getattr(attention_meta, "max_seq_len", None)
    if max_total_seq_len is not None:
        return int(max_total_seq_len)

    # Last-resort eager fallback for hand-built metadata. Generated metadata
    # should always carry max_total_seq_len so compile paths avoid .item().
    seq_lens = getattr(attention_meta, "seq_lens", None)
    if seq_lens is None or getattr(seq_lens, "device", None) is None or seq_lens.device.type == "meta":
        return None
    try:
        return int(seq_lens.max().item())
    except (RuntimeError, TypeError, ValueError):
        return None


def _is_decode_attention_batch(
    seq_length: int,
    attention_meta: Optional[AttentionMetadataBase],
    batch_size: int = 1,
) -> bool:
    effective_query_length = int(seq_length)
    query_lens = attention_meta.query_lens if attention_meta is not None else None
    if query_lens is not None:
        request_count = int(query_lens.shape[0])
        if int(batch_size) == 1 and request_count > 1 and effective_query_length % request_count == 0:
            effective_query_length = effective_query_length // request_count
    # Keep aligned with performance_model's predictive-decoding rule:
    # query length < 5 is treated as decode, covering one sampled token plus MTP tokens.
    return effective_query_length < 5


# ============================================================
# V4 attention wrapper
# ============================================================


class DeepseekV4SparseAttention(DeepseekSparseAttention):
    """V4 sparse attention wrapper (covers Flash and Pro).

    The cost-modeling forward here mirrors
    `deepseek-ai/DeepSeek-V4-Flash/inference/model.py:Attention.forward` step-by-step.
    For every layer it preserves the same structural stages:

        1. ``q = q_norm(wq_a(x))``
        2. ``q = wq_b(q).view(...)`` followed by explicit per-head
           ``rsqrt(mean(q^2)+eps)`` normalization
        3. ``apply_rotary_emb(q[..., -rd:])`` on the Q branch
        4. ``kv = kv_norm(wkv(x))`` over the FULL shared `head_dim`
        5. ``apply_rotary_emb(kv[..., -rd:])`` on the shared-KV branch
        6. Window top-k index materialization (every layer): inlined
           host-side arange/clamp/where in `forward`. Prefill is op-for-op
           with `model.py:255 get_window_topk_idxs`; decode uses a single
           arange of the same shape and value range (cost-equivalent).
        7. (ratio==4 only) Indexer wrapper, which internally runs the
           indexer-local `compressor` (head_dim = `index_head_dim`) as its
           first stage and then `quant_lightning_indexer` for the learned
           compressed top-k — mirroring the reference `Indexer.forward`
        8. (ratio==128 only) Compress top-k index materialization (inlined
           in `forward`; prefill mirrors `model.py:269 get_compress_topk_idxs`
           op-for-op, decode uses an `arange + offset` matching the
           reference if-branch)
        9. ``cat(window_topk, compress_topk).int()`` (skipped on ratio==0)
       10. `scatter_nd_update_mla` writes every valid post-RoPE
           `kv_window_entry` row into the paged main KV cache and returns a
           functional handle
       11. (ratio>0 only) `compressor` for the shared coarse-grain KV
       12. `sparse_attn_sharedkv` over [window | compressed] memory
       13. ``apply_rotary_emb(o[..., -rd:], inverse=True)`` on the output
       14. Group-wise ``einsum("bsgd,grd->bsgr", o, wo_a)`` followed by
           ``wo_b(o.flatten(2))``

    Compared to V3.2 (which fuses RMS+matmul+rope into `mlapo`/`mlapo_quant`
    and writes KV via `concat_and_cache_mla`), V4 (Flash/Pro) deliberately keeps
    these stages as separate ops on NPU. This wrapper therefore also
    emits them as separate ops and DOES NOT call `mlapo` or
    `concat_and_cache_mla`. The paged main-KV write is preserved here as
    `scatter_nd_update_mla`: every valid post-RoPE `kv_window_entry` row is
    written into `kv_cache`, and the op returns a
    functional handle to the updated cache that is then fed into
    `sparse_attn_sharedkv`. This builds an explicit
    `wkv -> kv_norm -> KV-RoPE -> cat -> scatter -> sparse_attn` data edge,
    matching the reference's `self.kv_cache[:bsz] = kv; o = sparse_attn_sharedkv(
    q, self.kv_cache, ...)` pattern, and ensuring the full KV branch
    (including KV-RoPE and the cache write) is accounted for in the modeled
    runtime cost.

    Layer-policy specifics:
        - ratio == 0   (layers 0/1)         : window-only, no Compressor/Indexer
        - ratio == 4   (even layers >= 2)    : window + Compressor + Indexer
        - ratio == 128 (odd layers >= 3)     : window + Compressor only

    Critically, ratio=4 layers issue TWO `compressor` ops — one for the
    indexer-local KV cache (head_dim = `index_head_dim`, e.g. 128) and one
    for the shared coarse-grain KV stream (head_dim = `head_dim`, e.g. 512).
    """

    def _setup_kv_b_decomposition(self, tp_group: ParallelGroup) -> None:
        # V4 has no kv_b_proj (shared KV path); skip the legacy decomposition.
        return None

    def _quantize_kv_b_decomposition(self) -> None:
        # V4 has no kv_b_proj decomposition tensors to quantize.
        return None

    def quantize_params(self):
        if self.quant_config is not None and self.quant_config.is_hif8_kv:
            return  # V4 encodes shared KV, without the legacy kv_b decomposition.
        super().quantize_params()

    @staticmethod
    def _local_linear_out_features(module: torch.nn.Module) -> int:
        # Read the post-shard output width directly off the wrapped projection.
        # `ColumnParallelLinear.create_weights` rewrites `_inner.out_features`
        # to the per-rank shard width; the wrapper itself also exposes the
        # same value via `out_features_per_partition`. Both paths are honored
        # so this works whether we receive the wrapper or the bare quant
        # linear.
        out_features = getattr(module, "out_features_per_partition", None)
        if out_features is None:
            out_features = getattr(module, "out_features", None)
        if out_features is None and hasattr(module, "_inner"):
            out_features = getattr(module._inner, "out_features", None)
        if out_features is None:
            raise AttributeError(f"Unable to resolve local out_features from {type(module).__name__}")
        return int(out_features)

    @staticmethod
    def _extract_logical_linear_weight(module: torch.nn.Module) -> torch.Tensor:
        target = module._inner if hasattr(module, "_inner") else module
        if isinstance(target, TensorCastQuantLinear) and target.quant_config.quant_type.name == "W4A8":
            packed_weight = target.qweight
            # Relabel to uint8 before shifting: an int8 arithmetic right shift
            # would sign-extend and corrupt the high nibble (see pack_int4).
            packed_bytes = packed_weight.view(torch.uint8)
            high_bits = (packed_bytes >> 4).to(torch.int8) - 8
            low_bits = (packed_bytes & 0x0F).to(torch.int8) - 8
            unpacked = torch.empty(
                packed_weight.shape[0],
                packed_weight.shape[1] * 2,
                dtype=torch.int8,
                device=packed_weight.device,
            )
            unpacked[:, ::2] = high_bits
            unpacked[:, 1::2] = low_bits
            return unpacked
        weight, _, _ = MultiheadLatentAttentionTensorCast.extract_qparams(module)
        return weight

    @staticmethod
    def _extract_w8a8_qparams(module: torch.nn.Module):
        """Return the qparams the fused quantized batched matmul can consume.

        ``(qweight, weight_scale, weight_offset, activation_scale,
        activation_offset, granularity, scheme)``, or ``None`` when this layer
        must keep the eager grouped einsum. Only an int8 weight with int8
        activation quantization is expressible: packed (MXFP4/MXFP8), int4 and
        HIF8 weights return ``None``, and so does an activation granularity the
        operator cannot represent (see below).
        """
        target = module._inner if hasattr(module, "_inner") else module
        if not isinstance(target, TensorCastQuantLinear):
            return None
        quant_config = getattr(target, "quant_config", None)
        if quant_config is None or quant_config.quant_type.name != "W8A8":
            return None
        qweight = getattr(target, "qweight", None)
        if qweight is None:
            return None
        activation_scale = getattr(target, "activation_scale", None)
        granularity = quant_config.dynamic_quant_granularity
        if activation_scale is None:
            # Dynamic activation quantization: the fused op builds one scale per
            # token (PER_SAMPLE) or one per tile (PER_TENSOR). PER_GROUP and
            # PER_CHANNEL are not expressible, and degrading them to per-tensor
            # would silently change the quantization granularity relative to
            # TensorCastQuantLinear.forward, so keep the eager path instead.
            granularity_name = str(getattr(granularity, "name", "PER_TENSOR"))
            if granularity_name not in _FUSED_ACTIVATION_GRANULARITIES:
                logger.warning(
                    "wo_a fused quantized matmul cannot express %s activation granularity; "
                    "keeping the eager grouped einsum for layer %s.",
                    granularity_name,
                    getattr(target, "name", type(target).__name__),
                )
                return None
        return (
            qweight,
            target.weight_scale,
            target.weight_offset,
            activation_scale,
            getattr(target, "activation_offset", None),
            granularity,
            quant_config.dynamic_quant_scheme,
        )

    def _group_wo_a_weight(self, qweight: torch.Tensor, per_group_in_dim: int) -> torch.Tensor:
        """Lay the int8 ``wo_a`` weight out as ``(G, K, N)`` for the batched matmul.

        The stored layout is ``(G * R, D)``; the fused operator contracts over
        ``D`` and produces ``R`` per group, hence the ``(G, D, R)`` view.
        """
        grouped = qweight.reshape(self._n_local_groups, self._o_lora_rank, per_group_in_dim)
        return grouped.transpose(1, 2)

    @classmethod
    def build_tp_plan_extras(cls, prefix: str, params: dict, config_info) -> dict[str, tuple[str, dict]]:
        from .mla import tp_plan_module_path

        return {
            tp_plan_module_path(prefix, "self_attn.indexer.wq_b"): (COLWISE_LINEAR, dict(params)),
            tp_plan_module_path(prefix, "self_attn.indexer.weights_proj"): (
                COLWISE_LINEAR,
                {
                    **dict(params),
                    "head_num": getattr(config_info, "index_n_heads"),
                },
            ),
        }

    @classmethod
    def build_o_proj_tp_plan_extras(cls, prefix: str, params: dict, config_info) -> dict[str, tuple[str, dict]]:
        from .mla import tp_plan_module_path, tp_plan_nested_module_path

        group_params = {**dict(params), "dim": 1}
        if getattr(config_info, "model_type", None) == "deepseek_v4":
            # wo_a stores [groups * rank, per_group_input]: shard whole groups.
            group_params.update(dim=0, head_num=config_info.o_groups)
        return {
            # V4's grouped wo_a emits an o-proj-TP-local activation.  Keep wo_b
            # row-sharded even when generic DSA context parallelism is enabled.
            tp_plan_nested_module_path(prefix, "o_proj"): (
                ROWWISE_LINEAR,
                {**dict(params), "disable_tp": False},
            ),
            tp_plan_module_path(prefix, "self_attn.wo_a"): (COLWISE_LINEAR, group_params),
        }

    def __init__(
        self,
        mla_config: MlaConfig,
        mla_module: torch.nn.Module,
        tp_group: ParallelGroup,
        decode_only: bool = False,
        parallel_group_manager: Optional["ParallelGroupManager"] = None,
    ):
        MultiheadLatentAttentionTensorCast.__init__(
            self,
            mla_config,
            mla_module,
            tp_group,
            decode_only,
            parallel_group_manager=parallel_group_manager,
        )
        self.tp_group = tp_group
        self.compress_ratio = getattr(self._inner, "compress_ratio", 0)
        self.use_paged_kv_cache = bool(mla_config.use_paged_kv_cache)
        self.indexer_cache_dtype = torch.int8 if self.use_paged_kv_cache else None
        self.use_indexer = bool(getattr(self._inner, "use_indexer", False))
        self.use_compressor = bool(getattr(self._inner, "use_compressor", False))
        self.hc_mult = getattr(getattr(self._inner, "config", None), "hc_mult", 1)
        # Sliding-window size: reference model.py:452 stores it per-layer as
        # `self.window_size = args.window_size` (global, default 128). We mirror
        # that resolution order — inner attribute first, then inner.config, then
        # the V4 default of 128 — so ratio=0 layers correctly attend over
        # just the last `window_size` KV entries, and ratio>0 layers attend over
        # window + compressed-cache tails.
        inner_config = getattr(self._inner, "config", None)
        self.window_size = int(
            getattr(self._inner, "window_size", None) or getattr(inner_config, "window_size", None) or 128
        )
        # V4 distinguishes attention TP (`tp_group`) from o_proj TP
        # (`o_proj_tp_group`). When the parallel-group manager is available we
        # pick up the dedicated o_proj group; otherwise we fall back to the
        # same attention TP group (V3/V3.2 behavior).
        self.o_proj_tp_group = (
            parallel_group_manager.o_proj_tp_group
            if parallel_group_manager is not None
            and getattr(parallel_group_manager, "o_proj_tp_group", None) is not None
            else tp_group
        )
        # V4 native attributes — mirrors the reference Attention layout.
        # We pull them off the inner module (not via field_names) because
        # `head_dim` (full per-head 512), `n_groups`, and `o_lora_rank`
        # have no MLA wrapper field-name analogue.
        self._head_dim = int(getattr(self._inner, "head_dim"))
        self._qk_rope_head_dim = int(getattr(self._inner, "qk_rope_head_dim"))
        self._n_groups = int(getattr(self._inner, "n_groups", 1))
        if self.o_proj_tp_group.world_size > self._n_groups:
            raise RuntimeError(
                f"Skipped unsupported DeepSeek V4 parallel configuration: "
                f"o_proj_tp={self.o_proj_tp_group.world_size}, o_groups={self._n_groups}. "
                "Grouped O projection in the Flash/Pro model assumes o_proj_tp <= o_groups. "
                "If you have set other parallel configurations, please wait for those results."
            )
        # o_proj grouping follows o_proj_tp_group (may differ from attn TP on V4).
        self._n_local_groups = exact_division(self._n_groups, self.o_proj_tp_group.world_size)
        self._o_lora_rank = int(getattr(self._inner, "o_lora_rank", self._head_dim))
        # Local head count must agree with the actual per-rank Q-projection
        # width, not with `num_heads / tp_world_size`. The two diverge when
        # the column-parallel sharder uses `head_num` to keep whole heads on
        # each rank but the logical division leaves a different remainder
        # (e.g. 32 actual heads vs 64 logical heads after TP=2). Reading the
        # shard width off `q_b_proj` mirrors the flash-inference invariant
        # where local heads are derived from the local projection.
        self._n_local_heads = exact_division(self._local_linear_out_features(self.q_b_proj), self._head_dim)
        # Per-group input width consumed by `wo_a` after o is reshaped to
        # [B, S, n_local_groups, n_local_heads*head_dim/n_local_groups]
        self._per_group_in_dim = exact_division(self._n_local_heads * self._head_dim, self._n_local_groups)
        # Indexer's local KV cache uses `index_head_dim`, distinct from the
        # attention KV's `head_dim`. Defaults to None so ratio-0 layers do not
        # claim an indexer cache width they never use.
        self._index_head_dim: Optional[int] = None
        self.indexer = None
        if self.use_indexer and getattr(self._inner, "indexer", None) is not None:
            self.indexer = DeepseekV4SparseAttentionIndexer(
                self._inner.indexer,
                topk_limit=_resolve_sparse_topk_limit(
                    self._inner.indexer,
                    config=getattr(self._inner, "config", None),
                ),
                tp_group=None if self.use_paged_kv_cache else tp_group,
                compress_ratio=self.compress_ratio,
            )
            self._index_head_dim = int(self.indexer.head_dim)
            self.indexer.use_paged_kv_cache = self.use_paged_kv_cache

    @property
    def qk_rope_head_dim(self) -> int:
        return self._qk_rope_head_dim

    def _scatter_window_kv_prefill(
        self,
        kv_window_entry: torch.Tensor,
        kv_cache: Optional[torch.Tensor],
        slot_mapping: Optional[torch.Tensor],
        sl: int,
        meta_seq_lens: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write V4.1 prefill KV entries into its circular window cache."""
        window_size = int(self.window_size)
        kv_for_attn = kv_window_entry
        kv_attn_handle = kv_window_entry

        if kv_cache is None:
            return kv_for_attn, kv_attn_handle

        if sl <= window_size:
            kv_cache = torch.ops.tensor_cast.scatter_nd_update_mla(
                kv_window_entry,
                kv_cache,
                slot_mapping,
                sl,
                meta_seq_lens,
            )
        else:
            cutoff = sl % window_size
            kv_window_tail = kv_window_entry[:, -window_size:]
            if cutoff == 0:
                kv_cache = torch.ops.tensor_cast.scatter_nd_update_mla(
                    kv_window_tail,
                    kv_cache,
                    slot_mapping,
                    window_size,
                    meta_seq_lens,
                )
            else:
                first, second = kv_window_tail.split([window_size - cutoff, cutoff], dim=1)
                kv_cache = torch.ops.tensor_cast.scatter_nd_update_mla(
                    first,
                    kv_cache,
                    slot_mapping,
                    window_size - cutoff,
                    meta_seq_lens,
                )
                kv_cache = torch.ops.tensor_cast.scatter_nd_update_mla(
                    second,
                    kv_cache,
                    slot_mapping,
                    cutoff,
                    meta_seq_lens,
                )
        return kv_for_attn, kv_cache

    def _scatter_full_kv_prefill(
        self,
        kv_window_entry: torch.Tensor,
        kv_cache: Optional[torch.Tensor],
        slot_mapping: Optional[torch.Tensor],
        sl: int,
        meta_seq_lens: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write every valid prefill KV row into the paged main KV cache.

        Returns (kv_for_attn, kv_attn_handle) where ``kv_attn_handle`` is the
        post-write functional cache handle that must be wired into
        ``sparse_attn_sharedkv`` to keep the entire KV producer chain live.

        The profiling backend projects the logical PA_BSND inputs to the
        physical kernel ABI. The analytic path models the physical cache and
        block/offset indices explicitly. Neither path truncates writes to the
        sparse-attention read window.
        """
        kv_for_attn = kv_window_entry
        kv_attn_handle = kv_window_entry

        if kv_cache is None:
            return kv_for_attn, kv_attn_handle

        if slot_mapping is None:
            raise ValueError("Prefill KV cache update requires slot_mapping")
        if kv_cache.ndim != 3:
            raise ValueError(f"Expected paged KV cache [blocks, block_size, width], got {tuple(kv_cache.shape)}")

        num_tokens = kv_window_entry.shape[0] * kv_window_entry.shape[1]
        flat_slots = slot_mapping.reshape(-1)
        if flat_slots.shape[0] != num_tokens:
            raise ValueError(
                f"slot_mapping has {flat_slots.shape[0]} entries, but Prefill produced {num_tokens} KV rows"
            )
        if self.use_paged_kv_cache:
            kv_attn_handle = torch.ops.tensor_cast.scatter_nd_update_mla(
                kv_window_entry, kv_cache, flat_slots, int(self.window_size), meta_seq_lens, "PA_BSND"
            )
            return kv_for_attn, kv_attn_handle

        update = kv_window_entry.reshape(num_tokens, 1, kv_window_entry.shape[-1])
        # The serving scheduler materializes physical block/offset indices
        # outside the model graph. TensorCast only needs their runtime shape and
        # dtype to model the ScatterNdUpdateV2 kernel.
        indices = torch.empty((num_tokens, 2), dtype=torch.int32, device=flat_slots.device)
        paged_cache = kv_cache.unsqueeze(-2)
        updated_cache = torch.ops.tensor_cast.scatter_nd_update_mla(
            update,
            paged_cache,
            indices,
            sl,
            meta_seq_lens,
        )
        kv_attn_handle = updated_cache if updated_cache.shape == kv_cache.shape else updated_cache.reshape_as(kv_cache)

        return kv_for_attn, kv_attn_handle

    def _publish_v41_source(
        self,
        hidden_states,
        compressed_cache,
        compressed_scale_cache,
        index_cache,
        index_scale_cache,
        attention_meta,
        state,
        source_id,
    ):
        """Publish both cache branches from one unrotated CSA2 latent."""
        compressor = self._inner.compressor
        indexer = self._inner.indexer
        ratio = int(self.compress_ratio)
        start_pos = int(getattr(attention_meta, "start_pos", 0) or 0)
        slots = getattr(attention_meta, "compressed_slot_mapping", None)
        tail = state.get_compressor_tail(source_id) if state is not None else None
        latent, _, tail_kv, tail_scores = torch.ops.tensor_cast.csa2_compressor_v2(
            hidden_states,
            compressed_cache,
            ratio,
            self._head_dim,
            self._qk_rope_head_dim,
            False,
            getattr(attention_meta, "seq_lens", None),
            getattr(attention_meta, "query_lens", None),
            tail.pending_tokens if tail is not None else None,
            tail.pending_scores if tail is not None else None,
            start_pos,
            slots,
            compressor.wkv.weight,
            compressor.wgate.weight if compressor.wgate is not None else None,
            None,
        )
        if state is not None:
            state.update_compressor_tail(source_id, tail_kv, tail_scores)
        latent = torch.ops.tensor_cast.rms_norm(latent, compressor.norm.weight, self._inner.config.rms_norm_eps)

        index_key = torch.mm(latent.reshape(-1, latent.shape[-1]), indexer.wk.weight.transpose(0, 1)).reshape(
            *latent.shape[:-1], indexer.wk.weight.shape[0]
        )
        index_key = torch.ops.tensor_cast.rms_norm(index_key, indexer.k_norm.weight, self._inner.config.rms_norm_eps)
        index_key = torch.ops.tensor_cast.csa2_compressed_rope(
            index_key, self._qk_rope_head_dim, ratio, start_pos, self._inner.config.compress_rope_theta
        )
        index_payload, index_scale = torch.ops.tensor_cast.fp4_kv_quantize(index_key, 32, torch.float8_e8m0fnu)
        index_cache = torch.ops.tensor_cast.csa2_cache_update(index_cache, index_payload, slots)
        if index_scale_cache is not None:
            index_scale_cache = torch.ops.tensor_cast.csa2_cache_update(index_scale_cache, index_scale, slots)

        long_key = torch.ops.tensor_cast.csa2_compressed_rope(
            latent, self._qk_rope_head_dim, ratio, start_pos, self._inner.config.compress_rope_theta
        )
        long_payload, long_scale = torch.ops.tensor_cast.fp4_kv_quantize(long_key, 16, torch.float8_e4m3fn)
        compressed_cache = torch.ops.tensor_cast.csa2_cache_update(compressed_cache, long_payload, slots)
        if compressed_scale_cache is not None:
            compressed_scale_cache = torch.ops.tensor_cast.csa2_cache_update(compressed_scale_cache, long_scale, slots)
        if state is not None:
            state.index_k_by_source[source_id] = index_cache
            state.index_k_scale_by_source[source_id] = index_scale_cache
            state.compressed_kv_by_source[source_id] = compressed_cache
            state.compressed_kv_scale_by_source[source_id] = compressed_scale_cache
        return compressed_cache, compressed_scale_cache, index_cache, index_scale_cache

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        kv_cache_unused: Optional[torch.Tensor] = None,
        attention_meta: Optional[AttentionMetadataBase] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        kv_cache_by_layers = kwargs.pop("kv_cache_by_layers", None)
        compressed_kv_cache_by_source = kwargs.pop("compressed_kv_cache_by_source", None)
        compressed_kv_scale_cache_by_source = kwargs.pop("compressed_kv_scale_cache_by_source", None)
        csa2_cache_ownership = kwargs.pop("csa2_cache_ownership", None)
        csa2_state = kwargs.get("csa2_state")
        indexer_cache_by_layers = kwargs.pop("indexer_cache_by_layers", None)
        indexer_scale_cache_by_layers = kwargs.pop("indexer_scale_cache_by_layers", None)
        kv_cache = kv_cache_by_layers[self.layer_idx] if kv_cache_by_layers else None
        csa2_source_id = getattr(self, "kv_owner_layer_id", self.layer_idx)
        is_v41_config = getattr(getattr(self._inner, "config", None), "model_type", None) in (
            "deepseek_v41",
            "deepseek_v41_text",
        )
        if is_v41_config:
            # Resolve the absolute physical owner before looking up either
            # cache stream.  Meta tracing may not have executed the source
            # layer's Python state publication yet, so cache lookup must not
            # depend on ``csa2_state.compressed_kv_by_source`` being populated.
            owner_map = (
                csa2_cache_ownership.get("compressed_kv_owner_by_layer", {})
                if isinstance(csa2_cache_ownership, dict)
                else {}
            )
            mapped_owner = owner_map.get(self.layer_idx)
            if mapped_owner is not None:
                csa2_source_id = int(mapped_owner)
            elif getattr(self, "csa2_role", None) is not None:
                role_owner = getattr(self.csa2_role, "compressed_kv_owner", None)
                if role_owner is not None:
                    csa2_source_id = int(role_owner)
            if csa2_source_id is None:
                csa2_source_id = self.layer_idx
        compressed_kv_cache = (
            compressed_kv_cache_by_source.get(csa2_source_id)
            if compressed_kv_cache_by_source and csa2_source_id is not None
            else None
        )
        if is_v41_config and compressed_kv_cache is None and compressed_kv_cache_by_source:
            # Preserve the fallback when a source cache is absent; V4.1 wrappers
            # normally resolve this owner during module construction.
            config = getattr(self._inner, "config", None)
            sources = tuple(int(x) for x in getattr(config, "kv_source_layer_ids", ()))
            prior_sources = tuple(x for x in sources if x <= int(self.layer_idx))
            owner = max(prior_sources) if prior_sources else None
            if owner is not None:
                csa2_source_id = owner
                compressed_kv_cache = compressed_kv_cache_by_source.get(owner)
        compressed_kv_scale_cache = (
            compressed_kv_scale_cache_by_source.get(csa2_source_id)
            if compressed_kv_scale_cache_by_source and csa2_source_id is not None
            else None
        )
        if is_v41_config and compressed_kv_scale_cache is None and compressed_kv_scale_cache_by_source:
            compressed_kv_scale_cache = compressed_kv_scale_cache_by_source.get(csa2_source_id)
        indexer_cache = (
            indexer_cache_by_layers[self.layer_idx]
            if indexer_cache_by_layers and self.layer_idx in indexer_cache_by_layers
            else None
        )
        if hidden_states.ndim == 2:
            hidden_states = hidden_states.unsqueeze(0)
        if hidden_states.ndim != 3:
            raise RuntimeError(
                f"DeepSeek V4 attention L{self.layer_idx} expected [B,S,D], got {tuple(hidden_states.shape)}"
            )
        batch_size, seq_length = hidden_states.shape[:-1]
        is_v41 = is_v41_config
        cos, sin = position_embeddings
        rd = self._qk_rope_head_dim
        head_dim = self._head_dim
        n_local_heads = self._n_local_heads

        # --- Q path (reference model.py:495-499) ---
        # Keep the decoder-layer attn_norm boundary explicit; Q path itself then
        # starts from wq_a -> q_norm -> wq_b -> RoPE. V4 additionally applies
        # per-head inverse RMS after wq_b; V4.1 does not.
        q_a = apply_static_quant_linear(hidden_states, self.q_a_proj)
        q_a_normed = torch.ops.tensor_cast.rms_norm(
            q_a,
            self.q_a_layernorm.weight.data,
            getattr(self.q_a_layernorm, "variance_epsilon", 1e-6),
        )
        q_proj = apply_static_quant_linear(q_a_normed, self.q_b_proj)
        n_local_heads = exact_division(q_proj.shape[-1], head_dim)
        q_states = q_proj.view(batch_size, seq_length, n_local_heads, head_dim)
        if not is_v41:
            q_states *= torch.rsqrt(q_states.square().mean(-1, keepdim=True) + 1e-6).to(q_states.dtype)

        # Keep the op input/output at full head width (512 in V4) so memory
        # traffic matches the reference tensor shape; only the trailing `rd`
        # channels participate in RoPE math, as in model.py:499.
        torch.ops.tensor_cast.apply_rope_inplace(q_states, cos, sin, True, False, rd)

        # --- KV path (reference model.py:501-506) ---
        # The reference order is `wkv -> kv_norm -> apply_rotary_emb`; keep
        # those three stages explicit and in that order, with the wkv
        # projection between Q-RoPE and KV-RoPE so KV-RoPE is not collapsed
        # into Q-RoPE.
        #
        # Anchor `wkv`'s input to a Q-path produced tensor (`q_states`) so
        # torch.compile cannot CSE the per-input `dynamic_quantize_symmetric`
        # and concatenate `q_a_proj` (4096 -> q_lora_rank) and
        # `kv_a_proj_with_mqa` (4096 -> head_dim) weights into a single fused
        # (4096, q_lora_rank+head_dim) GEMM. Without this anchoring, inductor
        # collapses the two distinct first-linears into one wider node and
        # the KV first-linear vanishes from the trace.
        kv_input = torch.ops.tensor_cast._internal_order_barrier(hidden_states, q_states)
        kv = apply_static_quant_linear(kv_input, self.kv_a_proj_with_mqa).view(batch_size, seq_length, head_dim)
        kv_normed = torch.ops.tensor_cast.rms_norm(
            kv,
            self.kv_a_layernorm.weight.data,
            getattr(self.kv_a_layernorm, "variance_epsilon", 1e-6),
        )

        # Keep the op input/output at full head width so modeled bytes match
        # the reference shared-KV tensor shape; only the trailing `rd`
        # channels are rotated, as in model.py:504.
        torch.ops.tensor_cast.apply_rope_inplace(kv_normed, cos, sin, True, False, rd)

        # Reference model.py:506 `act_quant(kv[..., :-rd], 64, scale_fmt,
        # scale_dtype, True)`: QAT-style in-place FP8 act_quant over the
        # non-RoPE KV channels (RoPE dims stay bf16 for positional precision).
        # With `simulate=True`, the reference rounds values to FP8 precision
        # but leaves the tensor dtype unchanged so the downstream
        # `self.kv_cache[:bsz] = kv` write continues to consume bf16. We model
        # the per-pass cost via `dynamic_quantize_symmetric` (FP8 e4m3fn), then
        # write the quantized values back into the same slice so the graph keeps
        # a real data dependency on the KV act-quant producer chain.
        if is_v41:
            kv_window_entry, _ = torch.ops.tensor_cast.dynamic_quantize_symmetric(
                kv_normed,
                [-1],
                scale_dtype=torch.float32,
                out_dtype=torch.float8_e4m3fn,
            )
        elif self.quant_config is not None and self.quant_config.is_hif8_kv:
            kv_window_entry = torch.ops.tensor_cast.quantize_hif8(kv_normed, self.quant_config.kv_scale)
        elif self.quant_config is None:
            kv_nope_quant, _ = torch.ops.tensor_cast.dynamic_quantize_symmetric(
                kv_normed[..., :-rd],
                [-1],
                scale_dtype=torch.float32,
                out_dtype=torch.float8_e4m3fn,
            )
            kv_normed[..., :-rd] = kv_nope_quant.to(kv_normed.dtype)
            kv_window_entry = kv_normed.to(torch.bfloat16)
        else:
            quant_dtype = self.quant_config.get_quant_dtype()
            if quant_dtype == torch.float8_e4m3fn:
                # Byte-packed payload: FP8 non-RoPE followed by BF16 RoPE.
                # Keep logical head_dim separate from this physical row width.
                # Scale metadata and backend alignment are deliberately omitted.
                nope_dim = head_dim - rd
                kv_nope = torch.ops.tensor_cast.quantize(
                    kv_normed[..., :nope_dim],
                    self.quant_config.kv_scale,
                    self.quant_config.kv_offset,
                    quant_dtype,
                )
                kv_rope = kv_normed[..., nope_dim:].to(torch.bfloat16).contiguous()
                kv_window_entry = torch.cat([kv_nope.contiguous().view(torch.uint8), kv_rope.view(torch.uint8)], dim=-1)
            else:
                kv_window_entry = torch.ops.tensor_cast.quantize(
                    kv_normed,
                    self.quant_config.kv_scale,
                    self.quant_config.kv_offset,
                    quant_dtype,
                )

        # Reference op order (model.py:507-515 + 524-525 + 533):
        #   - Window top-k indices materialized on every layer (inlined below).
        #   - On ratio>0 layers, indexer (ratio==4) or arange-based compress
        #     topk (ratio==128) is concatenated with the window topk.
        #   - The indexer wrapper internally emits its compressor write
        #     (head_dim = `index_head_dim`) as the first stage of its forward,
        #     mirroring the reference `Indexer.forward(self.compressor(...))`.
        #   - Attention's own compressor (head_dim = `head_dim`) runs on
        #     ratio>0 layers, then `sparse_attn_sharedkv` consumes
        #     (q, kv_cache, topk_idxs).
        # `scatter_nd_update_mla` returns a functional handle so the
        # `wkv -> kv_norm -> KV-RoPE -> cat -> scatter -> sparse_attn` chain
        # is a real producer/consumer dataflow rather than relying on
        # `mutates_args` ordering.

        # Shared locals for window/compress topk construction.
        W = int(self.window_size)
        sl = int(seq_length)
        device = hidden_states.device

        meta_query_lens = attention_meta.query_lens if attention_meta is not None else None
        meta_seq_lens = attention_meta.seq_lens if attention_meta is not None else None
        is_decode = _is_decode_attention_batch(sl, attention_meta, batch_size)
        role = getattr(self, "csa2_role", None) if is_v41 else None
        indexer_scale_cache = (
            indexer_scale_cache_by_layers[self.layer_idx]
            if indexer_scale_cache_by_layers and self.layer_idx in indexer_scale_cache_by_layers
            else None
        )
        if is_v41:
            slot_mapping = attention_meta.slot_mapping if attention_meta is not None else None
            if is_decode:
                kv_for_attn = kv_window_entry
                kv_attn_handle = (
                    torch.ops.tensor_cast.scatter_nd_update_mla(
                        kv_window_entry, kv_cache, slot_mapping, sl, meta_seq_lens
                    )
                    if kv_cache is not None
                    else kv_window_entry
                )
                kv_for_attn = kv_attn_handle
            else:
                kv_for_attn, kv_attn_handle = self._scatter_window_kv_prefill(
                    kv_window_entry, kv_cache, slot_mapping, sl, meta_seq_lens
                )
            if (
                role is not None
                and role.owns_compressed_kv
                and compressed_kv_cache is not None
                and indexer_cache is not None
            ):
                compressed_kv_cache, compressed_kv_scale_cache, indexer_cache, indexer_scale_cache = (
                    self._publish_v41_source(
                        hidden_states,
                        compressed_kv_cache,
                        compressed_kv_scale_cache,
                        indexer_cache,
                        indexer_scale_cache,
                        attention_meta,
                        csa2_state,
                        csa2_source_id,
                    )
                )

        # 1. window topk (model.py:507). Keep the full construction in tensor
        # ops so torch.compile does not pull query_lens / seq_lens back through
        # Python scalars (`tolist` / `item`).
        topk_indices = get_window_topk_idxs(W, batch_size, sl, device, is_decode)

        # 2. ratio>0 layers: indexer (ratio==4) or arange-based compress topk
        # (ratio==128), then cat with window topk (model.py:508-514).
        if self.compress_ratio:
            R = int(self.compress_ratio)
            reuse_topk = (
                is_v41
                and csa2_state is not None
                and role is not None
                and role.topk_owner is not None
                and role.topk_owner != role.layer_id
            )
            if reuse_topk:
                compress_topk_indices = csa2_state.require_topk(role.topk_owner)
            elif self.use_indexer and self.indexer is not None and indexer_cache is not None:
                # Keep the indexer branch anchored to the post-KV tensor so
                # torch.compile cannot DCE or hoist the learned-indexer segment.
                indexer_hidden_states = torch.ops.tensor_cast._internal_order_barrier(hidden_states, kv_window_entry)
                indexer_q_a_normed = torch.ops.tensor_cast._internal_order_barrier(q_a_normed, kv_window_entry)
                if is_v41 and csa2_state is not None and role is not None:
                    owner = role.index_k_owner
                    indexer_cache = csa2_state.index_k_by_source.get(owner, indexer_cache)
                    indexer_scale_cache = csa2_state.index_k_scale_by_source.get(owner, indexer_scale_cache)
                index_result = self.indexer(
                    indexer_hidden_states,
                    indexer_q_a_normed,
                    position_embeddings,
                    indexer_cache,
                    attention_meta=attention_meta,
                    candidate_mask=(csa2_state.candidate_mask if is_v41 and csa2_state is not None else None),
                    indexer_scale_cache=indexer_scale_cache,
                )
                if is_v41:
                    compress_topk_indices, candidates = index_result
                    if role is not None and role.produces_candidate_pool and csa2_state is not None:
                        csa2_state.candidate_mask = candidates
                else:
                    compress_topk_indices = index_result
            else:
                compress_topk_indices = get_compress_topk_idxs(
                    R,
                    batch_size,
                    sl,
                    device,
                    # TensorCast's semantic sparse-attention op consumes a
                    # rectangular topk tensor. For packed varlen batches, use
                    # the batch max total length as a conservative width; the
                    # compressor/perf paths still receive per-request seq_lens
                    # and query_lens for row-count modeling.
                    total_seq_length=_resolve_max_total_seq_len(attention_meta),
                )
            if is_v41:
                # CSA2 attention always consumes at most index_topk compressed
                # positions.  Do not let a missing producer state fall back to
                # the full compressed context (which created 2176/4224-wide
                # gather inputs in the earlier trace).
                index_topk = int(getattr(getattr(self._inner, "config", None), "index_topk", 512))
                if compress_topk_indices.shape[-1] > index_topk:
                    compress_topk_indices = compress_topk_indices[..., :index_topk]
                elif compress_topk_indices.shape[-1] < index_topk:
                    compress_topk_indices = torch.nn.functional.pad(
                        compress_topk_indices,
                        (0, index_topk - compress_topk_indices.shape[-1]),
                        value=-1,
                    )
            if is_v41 and csa2_state is not None and role is not None and role.topk_owner == role.layer_id:
                csa2_state.publish_topk(role.layer_id, compress_topk_indices)
            # The first stream occupies the window position domain.  Prefixing
            # compressed indices with the window width makes the two physical
            # streams unambiguous to sparse_index_gather_attention.
            if is_v41:
                compress_topk_indices = torch.ops.tensor_cast.csa2_prepare_indices(
                    compress_topk_indices,
                    position_embeddings[0],
                    topk_indices.shape[-1],
                )
            topk_indices = torch.cat([topk_indices, compress_topk_indices], dim=-1)

        # 3. int-cast the merged topk indices (model.py:515).
        topk_indices = topk_indices.int()

        attn_sink = getattr(
            self._inner,
            "attention_sink",
            torch.empty(0, dtype=q_states.dtype, device=q_states.device),
        )
        if attn_sink.numel() and attn_sink.shape[0] != n_local_heads:
            # The learned sink follows the same head shard as Q, not the token shard.
            if attn_sink.shape[0] != n_local_heads * self.tp_group.world_size:
                raise ValueError("V4 attention sink does not match the local Q head shard")
            start = self.tp_group.rank_in_group * n_local_heads
            attn_sink = attn_sink[start : start + n_local_heads]
        softmax_scale = float(getattr(self._inner, "softmax_scale", getattr(self._inner, "scaling", head_dim**-0.5)))
        attention_op = torch.ops.tensor_cast.sparse_attn_sharedkv
        attention_quant_kwargs = {}
        hif8_kv = self.quant_config is not None and self.quant_config.is_hif8_kv
        compressor_quant_kwargs = {}
        if self.quant_config is not None:
            attention_quant_kwargs = {
                "kv_quant_dtype": self.quant_config.get_quant_dtype(),
                "rope_head_dim": rd,
            }
            if hif8_kv:
                q_states = q_states.to(torch.bfloat16)
                compressor_quant_kwargs = {"kv_scale": self.quant_config.kv_scale, "kv_format": "hif8"}
                attention_quant_kwargs.update(compressor_quant_kwargs)
        if self.use_paged_kv_cache and not is_v41 and not compressor_quant_kwargs:
            compressor_quant_kwargs = {"cache_layout": "PA_BSND"}
            attention_quant_kwargs["cache_layout"] = "PA_BSND"
        attention_quant_kwargs.update(
            compress_ratio=int(self.compress_ratio),
            window_size=W,
            compress_topk=int(compress_topk_indices.shape[-1]) if self.compress_ratio else 0,
            seq_lens=meta_seq_lens,
            query_lens=meta_query_lens,
        )
        # 4-6. scatter + compressor + sparse_attn (model.py:518-533).
        slot_mapping = attention_meta.slot_mapping if attention_meta is not None else None
        # V4 compressors consume full sequence lengths; only CSA2 attention
        # needs the window-clamped lengths.
        window_valid_len = meta_seq_lens
        if is_v41:
            window_valid_len = (
                torch.clamp(meta_seq_lens, max=W)
                if meta_seq_lens is not None
                else torch.full((batch_size,), min(sl, W), dtype=torch.long, device=hidden_states.device)
            )
        published_compressed_stream = None
        published_compressed_scale_stream = None

        if not is_decode:
            # Prefill: reference attention consumes freshly-built `kv`, but keep
            # the compiled graph anchored on the post-write cache handle so the
            # entire KV producer chain stays live. Feed sparse_attn a payload
            # whose visible data matches `[window | compressed]` while its dtype
            # / meta shape comes from the post-scatter/cache path.
            if not is_v41:
                kv_for_attn, kv_attn_handle = self._scatter_full_kv_prefill(
                    kv_window_entry,
                    kv_cache,
                    slot_mapping,
                    sl,
                    meta_seq_lens,
                )
            # On ratio>0 layers, chain the compressor to the post-scatter cache
            # and concat the compressed KV so sparse_attn sees [window|compressed].
            if self.use_compressor and kv_cache is not None and not is_v41:
                compressor_op = (
                    torch.ops.tensor_cast.csa2_compressor
                    if getattr(getattr(self._inner, "config", None), "model_type", None)
                    in ("deepseek_v41", "deepseek_v41_text")
                    else torch.ops.tensor_cast.compressor
                )
                compressor_args_cache = (
                    (compressed_kv_cache if compressed_kv_cache is not None else kv_cache)
                    if compressor_op == torch.ops.tensor_cast.csa2_compressor
                    else kv_cache
                )
                compressor_result = compressor_op(
                    hidden_states,
                    compressor_args_cache,
                    self.compress_ratio,
                    head_dim,
                    rd,
                    False,
                    window_valid_len,
                    meta_query_lens,
                    *(
                        (
                            csa2_state.get_compressor_tail(csa2_source_id).pending_tokens,
                            csa2_state.get_compressor_tail(csa2_source_id).pending_scores,
                            int(getattr(attention_meta, "start_pos", 0) or 0),
                            getattr(attention_meta, "compressed_slot_mapping", None),
                        )
                        if compressor_op == torch.ops.tensor_cast.csa2_compressor and csa2_state is not None
                        else ()
                    ),
                    **compressor_quant_kwargs,
                )
                if compressor_op == torch.ops.tensor_cast.csa2_compressor:
                    kv_compress, compressed_kv_cache, tail_kv, tail_scores = compressor_result
                    kv_compress = torch.ops.tensor_cast.csa2_compressed_rope(
                        kv_compress,
                        rd,
                        int(self.compress_ratio),
                        int(getattr(attention_meta, "start_pos", 0) or 0),
                        float(
                            getattr(
                                getattr(self._inner, "config", None),
                                "compress_rope_theta",
                                160000.0,
                            )
                        ),
                    )
                    fp4_payload, fp4_scale = torch.ops.tensor_cast.fp4_kv_quantize(kv_compress, 16, torch.float8_e4m3fn)
                    published_compressed_stream = fp4_payload
                    published_compressed_scale_stream = fp4_scale
                    if csa2_state is not None:
                        csa2_state.update_compressor_tail(csa2_source_id, tail_kv, tail_scores)
                        csa2_state.publish_compressed_kv(csa2_source_id, fp4_payload)
                        csa2_state.publish_compressed_kv_scale(csa2_source_id, fp4_scale)
                        if getattr(attention_meta, "compressed_slot_mapping", None) is not None:
                            csa2_state.publish_compressed_slot_mapping(
                                csa2_source_id, attention_meta.compressed_slot_mapping
                            )
                else:
                    kv_compress, kv_cache = compressor_result
                    if compressor_quant_kwargs.get("cache_layout") == "PA_BSND":
                        kv_cache = _write_v4_paged_kv(
                            kv_compress,
                            kv_cache,
                            meta_seq_lens,
                            batch_size * max(0, kv_compress.shape[1] - sl // self.compress_ratio),
                        )
                        # The physical boundary row is written to cache but is
                        # not an extra active compressed key for attention.
                        kv_compress = kv_compress[:, : sl // self.compress_ratio]
                if not is_v41:
                    if compressor_quant_kwargs.get("cache_layout") == "PA_BSND":
                        # Ascend attention reads two paged caches; no merged KV
                        # tensor is materialized. Keep only its logical shape.
                        logical_kv = torch.empty(
                            batch_size,
                            sl + kv_compress.shape[1],
                            head_dim,
                            dtype=kv_for_attn.dtype,
                            device=kv_for_attn.device,
                        )
                        kv_for_attn = torch.ops.tensor_cast._internal_order_barrier(logical_kv, kv_cache)
                    else:
                        kv_for_attn = torch.cat([kv_for_attn, kv_compress], dim=1)
                    kv_attn_handle = (
                        compressed_kv_cache if compressor_op == torch.ops.tensor_cast.csa2_compressor else kv_cache
                    )
            elif csa2_state is not None and csa2_source_id is not None and not is_v41:
                kv_for_attn = torch.cat([kv_for_attn, csa2_state.require_compressed_kv(csa2_source_id)], dim=1)
            # Bind the post-write cache handle to sparse_attn_sharedkv so
            # torch.compile cannot DCE the upstream cache-update chain
            # (wkv -> kv_norm -> RoPE -> scatter -> compressor).
            # This avoids materializing a full-cache elementwise add.
            if is_v41:
                candidate_mask = None
                compressed_stream = (
                    csa2_state.compressed_kv_by_source.get(csa2_source_id)
                    if is_v41 and csa2_state is not None
                    else compressed_kv_cache
                )
                if compressed_stream is None:
                    compressed_stream = compressed_kv_cache
                if published_compressed_stream is not None:
                    compressed_stream = published_compressed_stream
                compressed_scale_stream = (
                    csa2_state.compressed_kv_scale_by_source.get(csa2_source_id)
                    if is_v41 and csa2_state is not None
                    else compressed_kv_scale_cache
                )
                if compressed_scale_stream is None:
                    compressed_scale_stream = compressed_kv_scale_cache
                if published_compressed_scale_stream is not None:
                    compressed_scale_stream = published_compressed_scale_stream
                compressed_valid_len = (
                    meta_seq_lens // max(int(self.compress_ratio), 1)
                    if compressed_stream is not None and meta_seq_lens is not None
                    else None
                )
                attn_output = torch.ops.tensor_cast.sparse_index_gather_attention(
                    q_states,
                    kv_for_attn,
                    compressed_stream,
                    topk_indices,
                    attn_sink,
                    softmax_scale,
                    head_dim,
                    window_valid_len,
                    compressed_valid_len,
                    candidate_mask,
                    kv_attn_handle,
                    compressed_scale_stream,
                    16,
                    self.layer_idx,
                    hidden_states.dtype,
                )
            else:
                attn_output = attention_op(
                    q_states,
                    kv_for_attn,
                    attn_sink,
                    topk_indices,
                    softmax_scale,
                    head_dim,
                    kv_dependency=kv_attn_handle,
                    **attention_quant_kwargs,
                )
        else:
            # Decode (incl. packed multi-decode where sl=N>1 with all
            # query_lens==1): write `sl` rows (one per per-request decode
            # token), then route sparse_attn through the post-write handle so
            # scatter/compressor and their upstream KV producers remain in the
            # compiled graph.
            if not is_v41:
                kv_for_attn = kv_window_entry
            if kv_cache is not None and not is_v41:
                kv_cache = torch.ops.tensor_cast.scatter_nd_update_mla(
                    kv_window_entry,
                    kv_cache,
                    slot_mapping,
                    sl,
                    meta_seq_lens,
                    "PA_BSND" if self.use_paged_kv_cache else "BND",
                )
                kv_for_attn = kv_cache
            if self.use_compressor and kv_cache is not None and not is_v41:
                compressor_op = (
                    torch.ops.tensor_cast.csa2_compressor
                    if getattr(getattr(self._inner, "config", None), "model_type", None)
                    in ("deepseek_v41", "deepseek_v41_text")
                    else torch.ops.tensor_cast.compressor
                )
                compressor_args_cache = (
                    (compressed_kv_cache if compressed_kv_cache is not None else kv_cache)
                    if compressor_op == torch.ops.tensor_cast.csa2_compressor
                    else kv_cache
                )
                compressor_result = compressor_op(
                    hidden_states,
                    compressor_args_cache,
                    self.compress_ratio,
                    head_dim,
                    rd,
                    False,
                    window_valid_len,
                    meta_query_lens,
                    *(
                        (
                            csa2_state.get_compressor_tail(csa2_source_id).pending_tokens,
                            csa2_state.get_compressor_tail(csa2_source_id).pending_scores,
                            int(getattr(attention_meta, "start_pos", 0) or 0),
                            getattr(attention_meta, "compressed_slot_mapping", None),
                        )
                        if compressor_op == torch.ops.tensor_cast.csa2_compressor and csa2_state is not None
                        else ()
                    ),
                    **compressor_quant_kwargs,
                )
                if compressor_op == torch.ops.tensor_cast.csa2_compressor:
                    kv_compress, compressed_kv_cache, tail_kv, tail_scores = compressor_result
                    kv_compress = torch.ops.tensor_cast.csa2_compressed_rope(
                        kv_compress,
                        rd,
                        int(self.compress_ratio),
                        int(getattr(attention_meta, "start_pos", 0) or 0),
                        float(
                            getattr(
                                getattr(self._inner, "config", None),
                                "compress_rope_theta",
                                160000.0,
                            )
                        ),
                    )
                    fp4_payload, fp4_scale = torch.ops.tensor_cast.fp4_kv_quantize(kv_compress, 16, torch.float8_e4m3fn)
                    published_compressed_stream = fp4_payload
                    published_compressed_scale_stream = fp4_scale
                    if csa2_state is not None:
                        csa2_state.update_compressor_tail(csa2_source_id, tail_kv, tail_scores)
                        csa2_state.publish_compressed_kv(csa2_source_id, fp4_payload)
                        csa2_state.publish_compressed_kv_scale(csa2_source_id, fp4_scale)
                        if getattr(attention_meta, "compressed_slot_mapping", None) is not None:
                            csa2_state.publish_compressed_slot_mapping(
                                csa2_source_id, attention_meta.compressed_slot_mapping
                            )
                    # Decode attention consumes the window cache handle; the
                    # compressed source is bound as an explicit dependency
                    # until the sparse gather op accepts separate streams.
                    kv_for_attn = kv_for_attn
                    kv_attn_handle = compressed_kv_cache
                else:
                    kv_compress, kv_cache = compressor_result
                    if compressor_quant_kwargs.get("cache_layout") == "PA_BSND":
                        kv_cache = _write_v4_paged_kv(kv_compress, kv_cache, meta_seq_lens)
                    kv_for_attn = kv_cache
            if is_v41:
                candidate_mask = None
                compressed_stream = (
                    csa2_state.compressed_kv_by_source.get(csa2_source_id)
                    if is_v41 and csa2_state is not None
                    else compressed_kv_cache
                )
                if compressed_stream is None:
                    compressed_stream = compressed_kv_cache
                if published_compressed_stream is not None:
                    compressed_stream = published_compressed_stream
                compressed_scale_stream = (
                    csa2_state.compressed_kv_scale_by_source.get(csa2_source_id)
                    if is_v41 and csa2_state is not None
                    else compressed_kv_scale_cache
                )
                if compressed_scale_stream is None:
                    compressed_scale_stream = compressed_kv_scale_cache
                if published_compressed_scale_stream is not None:
                    compressed_scale_stream = published_compressed_scale_stream
                compressed_valid_len = (
                    meta_seq_lens // max(int(self.compress_ratio), 1)
                    if compressed_stream is not None and meta_seq_lens is not None
                    else None
                )
                attn_output = torch.ops.tensor_cast.sparse_index_gather_attention(
                    q_states,
                    kv_for_attn,
                    compressed_stream,
                    topk_indices,
                    attn_sink,
                    softmax_scale,
                    head_dim,
                    meta_seq_lens,
                    compressed_valid_len,
                    candidate_mask,
                    kv_attn_handle if "kv_attn_handle" in locals() else None,
                    compressed_scale_stream,
                    16,
                    self.layer_idx,
                    hidden_states.dtype,
                )
            else:
                attn_output = attention_op(
                    q_states,
                    kv_for_attn,
                    attn_sink,
                    topk_indices,
                    softmax_scale,
                    head_dim,
                    **attention_quant_kwargs,
                )
        # attn_output: [batch_size, seq_length, n_local_heads, head_dim]

        # Inverse RoPE on o[..., -rd:] (model.py:534, in-place).
        o_view = attn_output
        # Keep the op input/output at full head width so output de-rotation
        # preserves the reference tensor shape; only the trailing `rd`
        # channels are de-rotated, as in model.py:534.
        torch.ops.tensor_cast.apply_rope_inplace(o_view, cos, sin, True, True, rd)

        # --- O projection (reference model.py:537-542) ---
        # o = o.view(bsz, seqlen, n_local_groups, -1)
        # wo_a = self.wo_a.weight.view(n_local_groups, o_lora_rank, -1)
        # o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
        # x = self.wo_b(o.flatten(2))
        per_group_in_dim = exact_division(n_local_heads * head_dim, self._n_local_groups)
        o_grouped = o_view.reshape(batch_size, seq_length, self._n_local_groups, per_group_in_dim)
        # `wo_a` is already sharded by the transformation pass using the
        # dedicated o-projection TP group, so the runtime only needs to reshape
        # the local shard into per-group blocks before the grouped contraction.
        wo_a_qparams = self._extract_w8a8_qparams(self._inner.wo_a)
        if wo_a_qparams is not None:
            # Issue #694: consume the int8 weight through the quantized batched
            # matmul instead of materializing a floating-point copy of this
            # constant weight on every forward. The runtime kernel folds the
            # dequantization into the matmul, so billing a per-step ``.to()``
            # cast charged a ghost dequantization that never happens. This is
            # the same operator contract #600 established for the quantized MLA
            # Q absorption.
            qweight, weight_scale, weight_offset, static_scale, static_offset, granularity, scheme = wo_a_qparams
            grouped_weight = self._group_wo_a_weight(qweight, per_group_in_dim)  # (G, D, R)
            # (B, S, G, D) -> (G, B * S, D): groups become the batch axis.
            grouped_act = o_grouped.reshape(batch_size * seq_length, self._n_local_groups, per_group_in_dim)
            grouped_act = grouped_act.transpose(0, 1)
            # Quantize the activation exactly as the layer itself would: a fixed
            # scale/offset when the recipe ships them, otherwise a scale built
            # per token (PER_SAMPLE) or per tile (PER_TENSOR), symmetric or
            # asymmetric as the recipe declares.
            if static_scale is not None:
                # Static recipe: reuse the shipped activation scale and offset,
                # exactly like TensorCastQuantLinear.forward. No absmax
                # reduction is emitted.
                quantized = torch.ops.tensor_cast.quantize(
                    grouped_act,
                    static_scale,
                    static_offset,
                    torch.int8,
                )
                activation_scale, activation_offset = static_scale, static_offset
            else:
                dims = [-1] if str(getattr(granularity, "name", "")) == "PER_SAMPLE" else []
                if scheme == QuantScheme.ASYMMETRIC:
                    quantized, activation_scale, activation_offset = torch.ops.tensor_cast.dynamic_quantize_asymmetric(
                        grouped_act,
                        dims,
                        scale_dtype=weight_scale.dtype,
                        out_dtype=torch.int8,
                    )
                else:
                    quantized, activation_scale = torch.ops.tensor_cast.dynamic_quantize_symmetric(
                        grouped_act,
                        dims,
                        scale_dtype=weight_scale.dtype,
                        out_dtype=torch.int8,
                    )
                    activation_offset = None
            o_grouped = torch.ops.tensor_cast.batch_matmul_quant(
                quantized,
                grouped_weight,
                weight_scale,
                weight_offset,
                activation_scale,
                activation_offset,
                None,
                o_grouped.dtype,
            )  # (G, B * S, R)
            o_grouped = o_grouped.transpose(0, 1).reshape(
                batch_size, seq_length, self._n_local_groups, self._o_lora_rank
            )
        else:
            wo_a_weight = self._extract_logical_linear_weight(self._inner.wo_a)
            # MXFP4 qweight uses a packed layout (strides may be non-contiguous), so
            # use reshape instead of view when grouping for the per-group einsum.
            wo_a_grouped = wo_a_weight.reshape(self._n_local_groups, self._o_lora_rank, per_group_in_dim).to(
                o_grouped.dtype
            )
            # bsgd, grd -> bsgr
            o_grouped = torch.einsum("bsgd,grd->bsgr", o_grouped, wo_a_grouped)
        # RowParallel wo_b owns the output all-reduce.
        attn_output = self.o_proj(o_grouped.flatten(2))  # wo_b
        # Cast back to hidden_states dtype: mirrors V3.2 behavior where the attention
        # output dtype is anchored to the model working precision (bf16/fp16), so
        # float8_e4m3fn from the KV/cache stream does not pollute the hidden-state
        # flow through hc_post into MTP's RMSNorm layers.
        return attn_output.to(hidden_states.dtype), None


class DeepseekV4AscendSparseAttention(DeepseekV4SparseAttention):
    """vLLM-Ascend keeps Indexer projections replicated, independently of Q TP."""

    @classmethod
    def build_tp_plan_extras(cls, prefix: str, params: dict, config_info) -> dict[str, tuple[str, dict]]:
        return {}


class DeepseekV4SparseAttentionIndexer(ModelWrapperBase):
    """Wrapper for the ratio==4 learned Indexer path in V4 (Flash/Pro).

    Mirrors reference `Indexer.forward` (deepseek-ai/DeepSeek-V4-Flash/inference/model.py:402-433)
    so simulated execution cost tracks the reference's runtime. `rotate_activation`
    and `fp4_act_quant` on q have no standalone tensor_cast op; their cost is
    accounted for inside `quant_lightning_indexer` instead of as separate trace
    events.
    """

    def __init__(
        self,
        indexer,
        topk_limit: Optional[int] = None,
        tp_group: Optional[ParallelGroup] = None,
        compress_ratio: int = 0,
    ):
        super().__init__(indexer)
        self._topk_limit = _resolve_sparse_topk_limit(indexer, topk_limit=topk_limit)
        self.tp_group = tp_group
        self.compress_ratio = int(compress_ratio)
        self.use_paged_kv_cache = False

    @property
    def num_heads(self) -> int:
        return self._inner.num_heads

    @property
    def num_local_heads(self) -> int:
        # Same invariant as the main attention path: local head count must
        # come from the actual `wq_b` shard width, since the column-parallel
        # sharder may keep whole heads on each rank using `head_num` rather
        # than the logical `num_heads / world_size` split.
        out_features = getattr(self.wq_b, "out_features_per_partition", None)
        if out_features is None:
            out_features = getattr(self.wq_b, "out_features", None)
        if out_features is None and hasattr(self.wq_b, "_inner"):
            out_features = getattr(self.wq_b._inner, "out_features", None)
        if out_features is None:
            raise AttributeError(f"Unable to resolve local out_features from {type(self.wq_b).__name__}")
        return exact_division(int(out_features), self.head_dim)

    @property
    def head_dim(self) -> int:
        return self._inner.head_dim

    @property
    def topk_limit(self) -> int:
        return self._topk_limit

    def forward(
        self,
        hidden_states: torch.Tensor,
        qa_normed: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        indexer_cache: torch.Tensor,
        attention_meta: Optional[AttentionMetadataBase] = None,
        candidate_mask: Optional[torch.Tensor] = None,
        indexer_scale_cache: Optional[torch.Tensor] = None,
    ):
        # Mirrors reference `Indexer.forward` (deepseek-ai/DeepSeek-V4-Flash/
        # inference/model.py:402-433) op-for-op so the cost trace tracks the
        # original execution. Reference order:
        #     q = wq_b(qr)
        #     q = q.unflatten(-1, (n_local_heads, head_dim))
        #     apply_rotary_emb(q[..., -rd:])           # q-side RoPE
        #     q = rotate_activation(q)                  # Hadamard-style rotation
        #     fp4_act_quant(q, fp4_block_size, True)    # FP4 simulate
        #     self.compressor(x, start_pos)             # compressor write into kv_cache
        #     weights = weights_proj(x) * scale
        #     index_score = einsum(q, kv_cache[:end_pos // ratio])
        #     index_score = (index_score.relu_() * weights[..., None]).sum(2)
        #     all_reduce(index_score)                   # when world_size > 1
        #     prefill: index_score += where(mask, -inf, 0)
        #     topk_idxs = topk(index_score, k=min(index_topk, end_pos // ratio))
        #     prefill: topk_idxs = where(mask, -1, topk_idxs + offset)
        #     decode:  topk_idxs += offset
        cos, sin = position_embeddings
        seq_lens_meta = attention_meta.seq_lens if attention_meta is not None else None
        query_lens_meta = attention_meta.query_lens if attention_meta is not None else None
        batch_size, seq_length = hidden_states.shape[:-1]
        rd = int(self.qk_rope_head_dim)

        # V4 keeps wq_b/weights_proj replicated; other variants may shard them
        # through their TP plan. Derive the head count from the actual output.
        q_proj = apply_static_quant_linear(qa_normed, self.wq_b)
        num_local_heads = exact_division(q_proj.shape[-1], self.head_dim)
        q_states = q_proj.view(batch_size, seq_length, num_local_heads, self.head_dim)
        is_v41_indexer = getattr(getattr(self._inner, "config", None), "model_type", None) in (
            "deepseek_v41",
            "deepseek_v41_text",
        )
        query_scale = None
        if is_v41_indexer:
            config = getattr(self._inner, "config", None)
            q_states = torch.ops.tensor_cast.csa2_compressed_rope(
                q_states,
                rd,
                1,
                int(getattr(attention_meta, "start_pos", 0) or 0),
                float(getattr(config, "compress_rope_theta", 160000.0)),
            )
            query_payload, query_scale = torch.ops.tensor_cast.csa2_query_quant(q_states, 32)
        else:
            torch.ops.tensor_cast.apply_rope_inplace(q_states, cos, sin, True, False, rd)
            if self.use_paged_kv_cache:
                q_states, query_scale = torch.ops.tensor_cast.v4_indexer_query_quant(q_states)

        # The reference FP4 preparation is absorbed by the semantic core.
        # Ascend has already emitted Hadamard/INT8 preparation explicitly.

        # `self.compressor(x, start_pos)` — runs AFTER the q-side ops, matching
        # reference model.py:417. Writes the indexer-local compressed KV cache
        # used by the einsum below; rebind `indexer_cache` from the compressor
        # return so its data edge into `quant_lightning_indexer` survives
        # torch.compile DCE.
        if self.compress_ratio and getattr(getattr(self._inner, "config", None), "model_type", None) not in (
            "deepseek_v41",
            "deepseek_v41_text",
        ):
            compressor_op = (
                torch.ops.tensor_cast.csa2_compressor
                if getattr(getattr(self._inner, "config", None), "model_type", None)
                in ("deepseek_v41", "deepseek_v41_text")
                else torch.ops.tensor_cast.compressor
            )
            compressed_kv, state_handle = compressor_op(
                hidden_states,
                indexer_cache,
                self.compress_ratio,
                int(self.head_dim),
                rd,
                True,
                seq_lens_meta,
                query_lens_meta,
                **({"cache_layout": "PA_BSND"} if self.use_paged_kv_cache else {}),
            )
            if self.use_paged_kv_cache:
                boundary_rows = (
                    batch_size * max(0, compressed_kv.shape[1] - seq_length // self.compress_ratio)
                    if not _is_decode_attention_batch(seq_length, attention_meta, batch_size)
                    else 0
                )
                key, key_scale = torch.ops.tensor_cast.v4_indexer_query_quant(compressed_kv)
                indexer_cache = _write_v4_paged_kv(key, state_handle, seq_lens_meta, boundary_rows)
                if indexer_scale_cache is None:
                    indexer_scale_cache = torch.empty(
                        *indexer_cache.shape[:-1], 1, dtype=torch.float16, device=indexer_cache.device
                    )
                indexer_scale_cache = _write_v4_paged_kv(
                    key_scale.unsqueeze(-1), indexer_scale_cache, seq_lens_meta, boundary_rows
                )
                indexer_cache = torch.ops.tensor_cast._internal_order_barrier(indexer_cache, indexer_scale_cache)
            else:
                indexer_cache = state_handle

        # weights = weights_proj(x) * (softmax_scale * n_heads ** -0.5).
        weights = apply_static_quant_linear(hidden_states, self.weights_proj) * (
            float(self.head_dim) ** -0.5 * float(self.num_heads) ** -0.5
        )

        # `quant_lightning_indexer` collapses the remaining reference stages into
        # one semantic op whose cost model accounts for, in this order:
        #   - rotate_activation(q) + fp4_act_quant(q) (charged here, not above)
        #   - einsum("bshd,btd->bsht", q, kv_cache[:bsz, :end_pos // ratio])
        #   - relu_() and weighted sum across heads
        #   - all_reduce(index_score) when tp_world_size > 1
        #   - prefill index_score += where(mask, -inf, 0) mask-add
        #   - topk over min(topk_limit, end_pos // ratio)
        # See `_register_op_properties(quant_lightning_indexer)` in
        # tensor_cast/performance_model/__init__.py.
        if is_v41_indexer:
            config = getattr(self._inner, "config", None)
            ratio = int(config.compress_ratios[self._inner.layer_idx])
            is_candidate_source = self._inner.layer_idx == config.candidate_source_layer_id
            uses_candidates = self._inner.layer_idx > config.candidate_source_layer_id
            return torch.ops.tensor_cast.csa2_index_select(
                query_payload,
                query_scale,
                weights,
                indexer_cache,
                indexer_scale_cache,
                int(self.topk_limit),
                ratio,
                int(getattr(attention_meta, "start_pos", 0) or 0),
                candidate_mask,
                int(config.candidate_block_size),
                int(config.candidate_topk_blocks),
                is_candidate_source,
                uses_candidates,
            )
        if self.use_paged_kv_cache:
            weights = weights.to(torch.float16)
        return torch.ops.tensor_cast.quant_lightning_indexer(
            q_states,
            weights,
            indexer_cache,
            int(self.topk_limit),
            int(self.tp_group.world_size) if self.tp_group is not None else 1,
            seq_lens_meta,
            query_lens_meta,
            "PA_BSND" if self.use_paged_kv_cache else "BND",
            query_scale,
        )


class HyperConnectedMultiTokenPredictorLayer(MultiTokenPredictorLayer):
    """MTP layer for V4 family with Hyper-Connection (HC).

    The main model output is already HC-reduced to [B,S,D] but the MTP block
    expects HC-expanded [B,S,Hc,D]. This subclass bridges the shape with HC-expand
    at entry and HC-head reduction at exit, mirroring the reference MTPBlock
    semantics (each MTPBlock owns its own hc_head params).
    """

    def __init__(self, hf_config, mtp_block: torch.nn.Module):
        super().__init__(hf_config, mtp_block)
        self.hc_mult = int(getattr(mtp_block, "hc_mult", None) or getattr(hf_config, "hc_mult", 1) or 1)
        self.hc_eps = float(getattr(mtp_block, "hc_eps", 1e-6))
        hc_dim = self.hc_mult * hf_config.hidden_size
        self.hc_head_fn = torch.nn.Parameter(torch.empty(self.hc_mult, hc_dim, dtype=torch.float32))
        self.hc_head_base = torch.nn.Parameter(torch.empty(self.hc_mult, dtype=torch.float32))
        self.hc_head_scale = torch.nn.Parameter(torch.empty(1, dtype=torch.float32))

    def _run_mtp_block(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        position_embeddings: Optional[torch.Tensor],
        mtp_input_ids: Optional[torch.Tensor],
        **kwargs,
    ) -> torch.Tensor:
        """Normalize decoder output to the hidden stream consumed by the HC head."""
        output = self.mtp_block(
            hidden_states,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            input_ids=mtp_input_ids,
            **kwargs,
        )
        if isinstance(output, tuple):
            # GLM5NextTextDecoderLayer returns (hidden_states, topk_indices).
            # Its MTP sparse layers use full indexers, so the predictor only
            # consumes the hidden stream; the auxiliary indices are unused here.
            return output[0]
        return output

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        position_embeddings: Optional[torch.Tensor] = None,
        mtp_input_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        inputs_embeds = self.emb_norm(inputs_embeds)
        previous_hidden_states = self.hidden_norm(previous_hidden_states)

        hidden_states = self.linear_proj(torch.cat([inputs_embeds, previous_hidden_states], dim=-1))

        # HC-expand [B,S,D] -> [B,S,Hc,D] so the decoder block's HC pre/post
        # ops trace with the correct shapes (matches main-model expansion in
        # DeepseekV4Model.forward).
        hidden_states = hidden_states.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)

        hidden_states = self._run_mtp_block(
            hidden_states,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            mtp_input_ids=mtp_input_ids,
            **kwargs,
        )

        # HC-reduce [B,S,Hc,D] -> [B,S,D] so the downstream lm_head receives
        # the standard hidden-size tensor (mirrors ParallelHead.hc_head and
        # DeepseekV4Model.forward's output reduction).
        hidden_states = torch.ops.tensor_cast.hc_head(
            hidden_states,
            self.hc_head_fn,
            self.hc_head_scale,
            self.hc_head_base,
            self.hc_mult,
            self.hc_eps,
        )

        return hidden_states
