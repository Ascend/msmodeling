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

import copy
import logging
import math
from abc import ABC, abstractmethod
from functools import lru_cache
from statistics import NormalDist
from typing import Any, List, Optional

import torch
import torch.nn.functional as F

from .. import config, ops  # noqa: F401
from ..model_config import LinearQuantType, MoEConfig, QuantGranularity, QuantScheme
from ..parallel_group import _DEFAULT_PG, ParallelGroup
from .internal import mark_lane_begin, mark_lane_end
from .parallel_linear import ColumnParallelLinear, RowParallelLinear
from .utils import ModelWrapperBase
from .quant_linear import TensorCastQuantLinear

logger = logging.getLogger(__name__)

# Process-wide once-flag for the quantized-dispatch/threshold warning. The
# check runs at model build time (outside any Dynamo capture), so torch.compile
# runs surface it too; the previous forward-time check was compile-blind
# (`torch.compiler.is_compiling()` skipped it) and silently dropped the knob
# (PR #1167 review).
_quantized_allgather_threshold_warned = False


def _warn_quantized_dispatch_ignores_allgather_threshold(threshold: int, world_size: int) -> None:
    """Warn once per process that the W8A8 quantized dispatch path has no fast path.

    ``dispatch_with_quant`` always uses all_to_all, so a nonzero
    ``moe_comm.allgather_token_threshold`` has no effect on quantized-dispatch
    MoE layers. Emitted at build time, when ``_quantized_dispatch_experts`` is
    known and before any compile capture begins (PR #1167 review).
    """
    global _quantized_allgather_threshold_warned
    if _quantized_allgather_threshold_warned:
        return
    if threshold > 0 and world_size > 1:
        logger.warning(
            "moe_allgather_token_threshold=%d is set but the W8A8 quantized dispatch path "
            "(dispatch_with_quant) always uses all_to_all; the threshold has no effect on "
            "quantized-dispatch MoE layers.",
            threshold,
        )
        _quantized_allgather_threshold_warned = True


def is_3d_tensor_experts(experts: torch.nn.Module | None, expected_num_experts: int) -> bool:
    """Whether an expert container packs the expert axis into weight tensors."""
    return (
        isinstance(experts, torch.nn.Module)
        and not isinstance(experts, torch.nn.ModuleList)
        and any(weight.ndim == 3 and weight.shape[0] == expected_num_experts for weight in experts.parameters())
    )


def assign_experts(num_experts, world_size, rank):
    num_experts_per_device = num_experts // world_size
    num_experts_rest = num_experts % world_size
    if rank < num_experts_rest:
        start = rank * (num_experts_per_device + 1)
        num_local_experts = num_experts_per_device + 1
    else:
        start = num_experts_rest * (num_experts_per_device + 1) + (rank - num_experts_rest) * num_experts_per_device
        num_local_experts = num_experts_per_device

    return start, num_local_experts


def _balanced_split(total: int, parts: int) -> List[int]:
    """Split ``total`` items across ``parts`` buckets with at most one item of skew."""
    if parts <= 0:
        raise ValueError(f"parts must be positive, got {parts}")
    # ``total`` can be a torch.SymInt while this helper is traced by
    # torch.compile. Dynamo does not support tracing the builtin ``divmod``
    # for symbolic integers, so spell out the equivalent arithmetic.
    base = total // parts
    remainder = total - base * parts
    return [base + int(index < remainder) for index in range(parts)]


@lru_cache(maxsize=None)
def _expected_max_z(parts: int) -> float:
    """Return the normal-order-statistic quantile used for ``parts`` buckets."""
    if parts <= 1:
        return 0.0
    # Blom's approximation estimates the expected maximum of ``parts``
    # approximately normal bucket loads without introducing a tuning knob.
    quantile = (parts - 0.375) / (parts + 0.25)
    return NormalDist().inv_cdf(quantile)


def _expected_max_load(total: int, parts: int, z: Optional[float] = None) -> int:
    """Estimate a finite-sample hotspot load for uniform random routing.

    A perfectly balanced split models the mean bucket load and hides the
    critical-rank effect of finite token counts.  Treating routed pairs as
    uniformly sampled buckets gives a deterministic estimate of the expected
    maximum load, which is used as the representative critical-rank load.
    """
    if parts <= 0:
        raise ValueError(f"parts must be positive, got {parts}")
    if total < 0:
        raise ValueError(f"total must be non-negative, got {total}")
    if total == 0 or parts == 1:
        return total

    mean_load = total / parts
    variance = mean_load * (1 - 1 / parts)
    z = _expected_max_z(parts) if z is None else z
    max_load = math.ceil(mean_load + z * math.sqrt(variance))
    return min(total, max_load)


_SOFT_SPLIT_MIN_EXPERTS_PER_RANK = 4


def _expert_capacity_load(total: int, num_global_experts: int, num_local_experts: int) -> int:
    """Estimate the per-rank capacity when every local expert has one bucket."""
    if num_global_experts <= 0:
        raise ValueError(f"num_global_experts must be positive, got {num_global_experts}")
    if num_local_experts < 0:
        raise ValueError(f"num_local_experts must be non-negative, got {num_local_experts}")
    if total < 0:
        raise ValueError(f"total must be non-negative, got {total}")
    if total == 0 or num_local_experts == 0:
        return 0

    per_expert_capacity = math.ceil(total / num_global_experts)
    return min(total, per_expert_capacity * num_local_experts)


def _soft_critical_load(
    total: int,
    parts: int,
    num_global_experts: int,
    num_local_experts: int,
    z: Optional[float] = None,
    *,
    top_k: int = 1,
    full_token_count: Optional[int] = None,
    capacity_weight: int = MoEConfig._expert_capacity_weight,
) -> int:
    """Return the explicit critical-rank load or estimate it automatically.

    The expected maximum approximates finite-sample random routing, while the
    per-expert capacity is a conservative upper envelope for sparse workloads.
    For large MoE layouts, bias the representative load toward the capacity
    envelope so GMM does not inherit an unrealistically small perfectly
    balanced shape. Small layouts retain the exact balanced split because the
    normal approximation is not meaningful there and it keeps edge-case
    routing behavior stable. Complete copied input instead uses the finite-sample
    estimate with its known token capacity, without the legacy capacity bias.
    """
    if parts <= 0:
        raise ValueError(f"parts must be positive, got {parts}")
    if total < 0:
        raise ValueError(f"total must be non-negative, got {total}")
    if num_global_experts <= 0:
        raise ValueError(f"num_global_experts must be positive, got {num_global_experts}")
    if num_local_experts < 0:
        raise ValueError(f"num_local_experts must be non-negative, got {num_local_experts}")
    if full_token_count is not None and (full_token_count < 0 or total > full_token_count * num_global_experts):
        raise ValueError("Copied-input pair budget exceeds full token capacity")
    if total == 0:
        return 0

    balanced_load = (total + parts - 1) // parts
    override = config.moe_comm.critical_rank_load
    if override:
        tokens_per_expert = total // top_k
        maximum_load = min(total, tokens_per_expert * num_local_experts)
        if not balanced_load <= override <= maximum_load:
            raise ValueError(
                f"moe_critical_rank_load={override} is outside the valid range "
                f"[{balanced_load}, {maximum_load}] for {total} routed pairs and {parts} active EP ranks"
            )
        return override
    if full_token_count is not None:
        return min(_expected_max_load(total, parts, z), full_token_count * num_local_experts)
    if num_global_experts < _SOFT_SPLIT_MIN_EXPERTS_PER_RANK * parts:
        return balanced_load

    expected_max_load = _expected_max_load(total, parts, z)
    capacity_load = _expert_capacity_load(total, num_global_experts, num_local_experts)
    capacity_weighted_load = math.ceil((expected_max_load + capacity_weight * capacity_load) / (capacity_weight + 1))
    return min(total, max(expected_max_load, capacity_weighted_load))


def moe_routing_splits(
    *,
    num_routed_pairs: int,
    top_k: int,
    num_global_experts: int,
    world_size: int,
    num_external_shared_experts: int = 0,
    expected_max_z: float | None = None,
    capacity_weight: int = MoEConfig._expert_capacity_weight,
    full_token_count: Optional[int] = None,
) -> tuple[list[int], list[int]]:
    """Compute dispatch splits for fused and decomposed MoE paths.

    num_routed_pairs is the original token count multiplied by top_k.
    world_size is the EP group size. The leading num_external_shared_experts
    ranks host only shared experts. expected_max_z is derived when omitted.
    full_token_count selects the complete copied-input estimate; otherwise
    the existing per-source estimate is retained.

    Return the splits indexed by EP rank (external shared-expert ranks first),
    followed by the splits indexed by global routed expert ID.
    """
    num_routing_devices = world_size - num_external_shared_experts
    if full_token_count is not None:
        if full_token_count < 0 or not 0 < top_k <= num_global_experts or num_routed_pairs != full_token_count * top_k:
            raise ValueError("Copied-input pair budget must equal full tokens times TopK")
        if num_external_shared_experts or num_routing_devices <= 0 or num_global_experts % num_routing_devices:
            raise ValueError("Copied-input split requires equal expert ownership")
    expert_assignments = [
        assign_experts(num_global_experts, num_routing_devices, rank) for rank in range(num_routing_devices)
    ]

    # Use a soft critical-rank load: the
    # expected maximum captures finite-sample imbalance, while the local
    # expert capacity prevents GMM from inheriting an idealized tiny
    # shape. Conserve the remaining pairs across the other EP ranks.
    routing_ranks_with_experts = [rank for rank, (_, num_experts) in enumerate(expert_assignments) if num_experts > 0]
    routed_tokens_by_rank = [0] * num_routing_devices
    if routing_ranks_with_experts:
        critical_rank = routing_ranks_with_experts[0]
        if expected_max_z is None:
            num_active_routing_devices = max(
                1,
                min(num_global_experts, len(routing_ranks_with_experts)),
            )
            expected_max_z = _expected_max_z(num_active_routing_devices)
        critical_load = _soft_critical_load(
            num_routed_pairs,
            len(routing_ranks_with_experts),
            num_global_experts,
            expert_assignments[critical_rank][1],
            expected_max_z,
            top_k=top_k,
            full_token_count=full_token_count,
            capacity_weight=capacity_weight,
        )
        routed_tokens_by_rank[critical_rank] = critical_load

        remaining_ranks = routing_ranks_with_experts[1:]
        remaining_tokens = num_routed_pairs - critical_load
        routed_tokens = _balanced_split(remaining_tokens, len(remaining_ranks)) if remaining_ranks else []
        for rank, rank_tokens in zip(remaining_ranks, routed_tokens):
            routed_tokens_by_rank[rank] = rank_tokens

        if config.moe_comm.critical_rank_load:
            num_original_tokens = num_routed_pairs // top_k
            rank_capacities = [num_original_tokens * num_experts for _, num_experts in expert_assignments]
            if any(load > capacity for load, capacity in zip(routed_tokens_by_rank, rank_capacities)):
                logger.warning(
                    "Approximate MoE rank loads exceed capacity; loads=%s, capacities=%s.",
                    routed_tokens_by_rank,
                    rank_capacities,
                )

    input_split_sizes_by_expert = [0] * num_global_experts
    input_split_sizes_by_device = []
    if num_external_shared_experts > 0:
        num_tokens_per_device = num_routed_pairs // top_k // num_external_shared_experts
        num_tokens_rest = num_routed_pairs // top_k % num_external_shared_experts
        for rank in range(num_external_shared_experts):
            input_split_sizes_by_device.append(num_tokens_per_device + (rank < num_tokens_rest))

    for rank, (start, num_experts) in enumerate(expert_assignments):
        local_split_sizes = _balanced_split(routed_tokens_by_rank[rank], num_experts) if num_experts else []
        input_split_sizes_by_expert[start : start + num_experts] = local_split_sizes
        input_split_sizes_by_device.append(sum(local_split_sizes))

    return input_split_sizes_by_device, input_split_sizes_by_expert


class ExpertWrapper(torch.nn.Module):
    """
    A unified wrapper for both ModuleList and fused expert implementations.

    This wrapper abstracts the differences between:
    1. Traditional ModuleList-based experts (each expert is a separate module)
    2. Fused / merged expert implementations (single module with num_expert attribute)

    Core purposes:
    - Provide a unified interface to call individual experts
    - Support expert slicing/sharding for expert parallelism (EP)
    - Hide implementation details from upper MoE layers
    - Ensure compatibility across different MoE model architectures

    The wrapper maintains consistent behavior regardless of how experts are stored,
    enabling unified parallelism and execution logic in MoE layers.
    """

    def __init__(self, experts: torch.nn.Module):
        super().__init__()
        self.experts = experts
        if isinstance(self.experts, torch.nn.ModuleList):
            self._num_experts = len(self.experts)
            self._is_module_list = True
        elif hasattr(self.experts, "num_experts"):
            self._num_experts = self.experts.num_experts
            self._is_module_list = False
        else:
            raise ValueError("Cannot determine number of experts")

    @property
    def num_experts(self) -> int:
        return self._num_experts

    def call_expert(self, expert_idx: int, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """
        Call the i-th expert with input x.
        For ModuleList: calls self.experts[i](x)
        For fused expert: calls self.experts(x, *args, **kwargs)
        """
        if x.numel() == 0:
            return x  # early return for empty tensors

        if self._is_module_list:
            return self.experts[expert_idx](x)
        else:
            # fused expert: ignore expert_idx, use global routing info in args/kwargs
            return self.experts(x, *args, **kwargs)

    def slice_experts(self, start: int, num_local_experts: int):
        """Slice the experts according to assigned range."""
        if isinstance(self.experts, torch.nn.ModuleList):
            self.experts = self.experts[start : start + num_local_experts]
            self._num_experts = num_local_experts  # update cached value
        elif hasattr(self.experts, "num_experts"):
            old_experts_module = self.experts
            new_gate_up = old_experts_module.gate_up_proj.data[start : start + num_local_experts]
            new_down = old_experts_module.down_proj.data[start : start + num_local_experts]
            old_experts_module.gate_up_proj = torch.nn.Parameter(new_gate_up)
            old_experts_module.down_proj = torch.nn.Parameter(new_down)
            old_experts_module.num_experts = num_local_experts
            self._num_experts = num_local_experts  # update cached value
        else:
            raise ValueError("Unsupported expert type for slicing")


class FusedMoEBase(torch.nn.Module, ABC):
    def __init__(
        self,
        moe_config: MoEConfig,
        experts: torch.nn.Module,
        shared_experts: Optional[torch.nn.Module],
        shared_experts_gate: Optional[torch.nn.Module],
        top_k: Optional[int],
    ):
        super().__init__()
        self.moe_config = moe_config
        self.experts = ExpertWrapper(experts) if experts is not None else None
        self.shared_experts = shared_experts
        self.shared_experts_gate = shared_experts_gate
        self.top_k = top_k
        self.allow_dispatch_ffn_combine = True
        if top_k is None:
            logger.error(
                """The required parameter 'top_k' is missing in the MoE configuration.
Please ensure your model configuration provides a valid 'top_k' value.
If you are using a custom model, check that the model's configuration includes 'top_k'.
If the field name for top_k is non-standard, you may need to adjust the model profile."""
            )
            raise ValueError("Missing required parameter 'top_k' in MoE configuration. See logs for detailed guidance.")

    @abstractmethod
    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
        skip_shared_experts: bool = False,
    ) -> torch.Tensor:
        raise NotImplementedError("FusedMoEBase is an abstract class and should not be instantiated directly")


def _bf16_router_kwargs(enabled: bool) -> dict[str, bool]:
    # Model adapters may implement route/forward without this opt-in keyword.
    return {"use_bf16_router": True} if enabled else {}


def _ep_router_kwargs(tp_group: ParallelGroup) -> dict[str, int]:
    return {"tp_size": tp_group.world_size, "tp_rank": tp_group.rank_in_group}


class MoELayer(torch.nn.Module):
    def __init__(
        self,
        moe_config: MoEConfig,
        module: torch.nn.Module,
    ):
        super().__init__()
        self.moe_config = moe_config
        self.gate = self.get_attr(module, "gate", None)
        # `moe_layer_idx` is owned by the decoder-layer-specific MoE module
        # (e.g. DeepseekV4MoE), not the gate, because the gate may be shared
        # across structurally-identical decoder layers under
        # `maybe_reuse_layers`.  Reading from the per-layer mlp keeps each
        # MoELayer wrapper's routing decision tied to its own decoder layer.
        self.moe_layer_idx = getattr(module, "moe_layer_idx", None)
        self.top_k = self.get_attr(module, "top_k", self.get_attr(self.gate, "top_k", None))
        self.norm_topk_prob = self.get_attr(module, "norm_topk_prob", self.get_attr(self.gate, "norm_topk_prob", None))

        fused_moe_cls = moe_config.fused_moe_cls or FusedMoETensorCast
        self.fused_moe = fused_moe_cls(
            self.moe_config,
            self.get_attr(module, "experts", None),
            self.get_attr(module, "shared_experts", None),
            self.get_attr(module, "shared_experts_gate", None),
            self.top_k,
        )

    def route(
        self,
        hidden_states: torch.Tensor,
        tp_size: int = 1,
        tp_rank: int = 0,
        input_ids: Optional[torch.Tensor] = None,
        return_logits: bool = False,
        *,
        use_bf16_router: bool = False,
    ):
        """Compute top-k expert indices and routing weights.

        Args:
            hidden_states: Input tensor of shape [batch, seq_len, hidden_dim].
            tp_size: Tensor parallel world size.
            tp_rank: Current tensor parallel rank.
            input_ids: Token IDs for hash-based routing. When hash routing is
                enabled (e.g., V4 family), the gate uses ``tid2eid[input_ids]``
                to determine expert indices instead of top-k scoring.
                Ignored for score-based routing.
            return_logits: Also return the raw router logits. PCP MoE gathers
                these over the context-parallel group before the global top-k,
                which is why the wrapper needs the pre-top-k tensor.
            use_bf16_router: Use BF16 operands and FP32 logits for a standard
                linear gate in the raw-logits path without a custom router.
        """
        if use_bf16_router and (not self.moe_config.gate_returns_raw_logits or self.moe_config.gate_router is not None):
            raise ValueError("use_bf16_router requires raw logits without a custom router")
        router_logits = None
        if self.moe_config.gate_router is not None:
            if return_logits:
                raise ValueError("PCP MoE routing requires a gate that exposes raw router logits")
            topk_indices, topk_weights = self.moe_config.gate_router(
                self.gate,
                hidden_states,
                self.top_k,
                input_ids,
                self.moe_layer_idx,
                tp_size=tp_size,
                tp_rank=tp_rank,
            )
        elif self.moe_config.gate_returns_raw_logits:
            # Branch 1: Custom fused top-k + softmax gating (from raw logits)
            # Uses tensor_cast custom moe_gating_top_k_softmax kernel.
            # Gate runs on full tokens (matching vllm-ascend design where gate is called
            # before TP slice). When tp_size > 1, router_logits are sliced here to align
            # with the hidden_states slice done by _dp_transform_enter().
            if self.top_k is None:
                raise ValueError("top_k must be specified if gate_returns_raw_logits is True")
            router_logits = self.project_router_logits(hidden_states, use_bf16_router=use_bf16_router)
            if tp_size > 1:
                # Pad to tp_size multiple then slice, matching vllm-ascend prepare() logic
                num_tokens = router_logits.shape[0]
                pad = (-num_tokens) % tp_size
                if pad > 0:
                    router_logits = F.pad(router_logits, (0, 0, 0, pad))
                router_logits = torch.tensor_split(router_logits, tp_size, dim=0)[tp_rank]
            topk_weights, topk_indices = torch.ops.tensor_cast.moe_gating_top_k_softmax(router_logits, self.top_k)
            if self.norm_topk_prob:
                topk_weights /= topk_weights.sum(dim=-1, keepdim=True)
            topk_weights = topk_weights.to(hidden_states.dtype)
        else:
            # Branch 2: Standard gating (gate returns pre-computed results or raw logits)
            # Supports tuple (indices/weights) or raw logits (needs manual top-k)
            gate_output = self.gate(hidden_states)
            if isinstance(gate_output, tuple) and len(gate_output) >= 2:
                # Gate returns pre-computed top-k results (tuple output)
                # Used by: Mixtral, Qwen MoE, Grok, old DeepSeek MoE
                if len(gate_output) == 3:
                    router_logits, topk_weights, topk_indices = gate_output
                else:
                    if return_logits:
                        raise ValueError("PCP MoE routing requires a gate that exposes raw router logits")
                    topk_indices, topk_weights = gate_output[0], gate_output[1]
            elif isinstance(gate_output, torch.Tensor):
                # Gate returns raw logits only (tensor output)
                # Used by: DeepSeek3.1
                router_logits = gate_output
                top_k = self.top_k
                topk_weights, topk_indices = torch.topk(gate_output, top_k, dim=-1)
            else:
                raise ValueError(f"Expected gate to return tuple with at least 2 elements, got {type(gate_output)}")
            if topk_indices.shape[0] == hidden_states.shape[0]:
                topk_indices = topk_indices.view(*hidden_states.shape[:-1], topk_indices.shape[-1])
                topk_weights = topk_weights.view(*hidden_states.shape[:-1], topk_weights.shape[-1])

        if return_logits:
            if router_logits is None:
                raise ValueError("PCP MoE routing requires a gate that exposes raw router logits")
            return router_logits, topk_indices, topk_weights
        return topk_indices, topk_weights

    def project_router_logits(self, hidden_states, *, use_bf16_router=False):
        if use_bf16_router:
            gate = self.gate
            if (
                not isinstance(gate, torch.nn.Linear)
                or getattr(gate.forward, "__func__", None) is not torch.nn.Linear.forward
            ):
                raise ValueError("use_bf16_router requires a standard torch.nn.Linear gate")
            logits = torch.ops.tensor_cast.moe_router_linear(
                hidden_states.reshape(-1, hidden_states.shape[-1]).to(torch.bfloat16),
                gate.weight.to(torch.bfloat16),
            )
            return logits if gate.bias is None else logits + gate.bias.to(logits.dtype)
        output = self.gate(hidden_states)
        return output[0] if isinstance(output, tuple) else output

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        *,
        skip_shared_experts: bool = False,
        use_bf16_router: bool = False,
    ):
        """Forward pass through the MoE layer.

        Args:
            hidden_states: Input tensor of shape [batch, seq_len, hidden_dim].
            input_ids: Token IDs for hash-based routing. When the model uses
                hash routing (V4 family), ``input_ids`` is used by the gate
                router to look up the precomputed token-to-expert mapping
                ``tid2eid[input_ids]`` instead of computing top-k over scores.
                Ignored for score-based routing layers. Must have shape
                [batch, seq_len] matching the batch dimension of
                ``hidden_states``.
        """
        topk_indices, topk_weights = self.route(
            hidden_states, input_ids=input_ids, **_bf16_router_kwargs(use_bf16_router)
        )
        return self.fused_moe(hidden_states, topk_indices, topk_weights, skip_shared_experts=skip_shared_experts)

    def get_attr(self, module: torch.nn.Module, name: str, default: Any) -> Any:
        if hasattr(self.moe_config.field_names, name):
            return getattr(module, getattr(self.moe_config.field_names, name), default)
        return default


class ParallelMoELayer(ModelWrapperBase):
    def __init__(
        self,
        module: MoELayer,
        global_dp_group: ParallelGroup,
        global_tp_group: ParallelGroup,
        shared_expert_tp_group: Optional[ParallelGroup],
        ep_group: ParallelGroup,
        num_external_shared_experts: int,
        num_redundant_experts: int,
        pcp_group: Optional[ParallelGroup] = None,
        *,
        shared_expert_local_tp: bool = False,
    ):
        super().__init__(module)
        self.ep_group = ep_group
        self.pcp_group = pcp_group if pcp_group is not None else _DEFAULT_PG
        self.has_ep = self.ep_group.world_size > 1
        self.num_external_shared_experts = num_external_shared_experts
        self.num_redundant_experts = num_redundant_experts
        self._replicated_layout_supported = not shared_expert_local_tp and self._supports_replicated_layout(
            module,
            global_dp_group,
            global_tp_group,
            shared_expert_tp_group,
            ep_group,
            num_external_shared_experts,
            num_redundant_experts,
        )

        moe_config = module.moe_config
        experts = module.fused_moe.experts.experts if module.fused_moe.experts is not None else None
        shared_experts = module.fused_moe.shared_experts
        shared_experts_gate = module.fused_moe.shared_experts_gate
        num_routing_experts = module.fused_moe.experts.num_experts if module.fused_moe.experts is not None else 0
        if moe_config.enable_external_shared_experts:
            if shared_experts is None:
                raise ValueError(
                    "enable_external_shared_experts requires the checkpoint to define shared "
                    f"experts, but {type(module).__name__} has no shared_experts. "
                    "Disable --enable-external-shared-experts or use a model with shared experts."
                )
            if ep_group.rank_in_group < num_external_shared_experts:
                experts = None
            else:
                shared_experts, shared_experts_gate = None, None

        if experts is not None and num_redundant_experts > 0:
            for _ in range(num_redundant_experts):
                experts.append(copy.deepcopy(experts[0]))

        fused_moe_cls = moe_config.fused_moe_cls or FusedMoETensorCast
        allow_dispatch_ffn_combine = getattr(module.fused_moe, "allow_dispatch_ffn_combine", True)
        self._inner.fused_moe = fused_moe_cls(
            moe_config,
            experts,
            shared_experts,
            shared_experts_gate,
            module.top_k,
            self.ep_group,
            num_external_shared_experts=num_external_shared_experts,
            num_global_experts=num_routing_experts + num_redundant_experts,
            global_tp_size=global_tp_group.world_size,
        )
        self._inner.fused_moe.allow_dispatch_ffn_combine = allow_dispatch_ffn_combine

        self.global_dp_group = global_dp_group
        self.global_tp_group = global_tp_group
        self.shared_expert_tp_group = shared_expert_tp_group or global_tp_group
        self.shared_expert_local_tp = shared_expert_local_tp
        self.shared_expert_tp_enabled = (
            self.shared_expert_tp_group.world_size > 1
            and shared_experts is not None
            and not num_external_shared_experts
        )
        if self.has_ep:
            self.transform_dp_group = self.global_dp_group.world_size != self.ep_group.world_size
        else:
            self.transform_dp_group = self.global_dp_group.world_size != 1

    @staticmethod
    def _validate_replicated_policy(moe_config):
        if (
            moe_config.enable_external_shared_experts
            or moe_config.enable_redundant_experts
            or moe_config.host_external_shared_experts
            or moe_config.route_after_dp_transform
        ):
            raise ValueError("Replicated MoE requires standard local ModuleList experts and full-token routing")
        if moe_config.dispatch_with_quant:
            raise ValueError("Replicated MoE does not support quantized dispatch")
        if moe_config.fused_moe_cls not in (None, FusedMoETensorCast):
            raise ValueError("Replicated MoE requires the standard TensorCast fused backend")
        if not getattr(moe_config.gate_router, "supports_replicated_tokens", False):
            raise ValueError("Custom MoE router has not declared support for full replicated tokens")

    @classmethod
    def _supports_replicated_layout(cls, module, dp, tp, shared_tp, ep, external, redundant) -> bool:
        """Admit verified copied-input layouts without requiring measured routes.

        Unsupported callers retain their existing backend. Admission precedes TP
        sharding; effective projections are checked again at the forward boundary.
        """
        cfg, fused = module.moe_config, module.fused_moe
        if type(fused) is not FusedMoETensorCast:
            return False
        experts = fused.experts.experts if fused.experts is not None else None
        # The verified full-token selector and final reduction require the
        # shared-expert TP path; unverified layouts retain their legacy route.
        if external or redundant or fused.shared_experts is None or type(experts) is not torch.nn.ModuleList:
            return False
        shared_tp = shared_tp or tp
        if (
            ep.world_size <= 1
            or ep.world_size != ep.global_world_size
            or dp.world_size != 1
            or tp.rank_group != ep.rank_group
            or shared_tp.rank_group != tp.rank_group
            or not all(g.rank == ep.rank and g.global_world_size == ep.global_world_size for g in (dp, tp, shared_tp))
            or not experts
            or len(experts) % ep.world_size
            or not isinstance(module.top_k, int)
            or not 0 < module.top_k <= len(experts)
        ):
            return False
        registry = torch.nn.modules.module
        if registry._global_forward_hooks or registry._global_forward_pre_hooks:
            return False
        try:
            cls._validate_replicated_policy(cfg)
            for expert in [*experts, *([fused.shared_experts] if fused.shared_experts is not None else [])]:
                cls._validate_replicated_expert_forward(expert)
                for name in ("gate_proj", "up_proj", "down_proj"):
                    projection = getattr(expert, name, None)
                    if type(projection) in (ColumnParallelLinear, RowParallelLinear):
                        cls._require_replicated_call(projection, type(projection).forward)
                        projection = projection._inner
                    if type(projection) is not torch.nn.Linear or projection.weight.dtype != torch.bfloat16:
                        return False
                    cls._require_replicated_call(projection, torch.nn.Linear.forward)
        except ValueError:
            return False
        return True

    def _uses_replicated_input(self, hidden_states):
        registry = torch.nn.modules.module
        if (
            not self._replicated_layout_supported
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim not in (2, 3)
            or hidden_states.shape[-1] <= 0
            or config.compilation.fusion_patterns.enable_dispatch_ffn_combine
            or registry._global_forward_hooks
            or registry._global_forward_pre_hooks
        ):
            return False
        threshold = int(config.moe_comm.allgather_token_threshold or 0)
        full_tokens = hidden_states.numel() // hidden_states.shape[-1]
        return threshold > 0 and 0 < full_tokens <= threshold

    @staticmethod
    def _require_replicated_call(module, expected):
        # Compare class functions and reject instance overrides. Dynamo does
        # not expose bound-method __func__/__self__ like eager Python does.
        if (
            expected is None
            or type(module).forward is not expected
            or "forward" in module.__dict__
            or type(module).__call__ is not torch.nn.Module.__call__
            or type(module)._call_impl is not torch.nn.Module._call_impl
            or "_call_impl" in module.__dict__
            or module._compiled_call_impl is not None
            or module._forward_hooks
            or module._forward_pre_hooks
        ):
            raise ValueError(
                "Replicated MoE requires a verified communication-free expert forward without call overrides"
            )

    @classmethod
    def _validate_replicated_expert_forward(cls, expert):
        cls._require_replicated_call(expert, getattr(expert, "_replicated_moe_forward", None))
        activation = getattr(expert, "act_fn", None)
        if activation is not None:
            cls._require_replicated_call(activation, getattr(expert, "_replicated_moe_activation_forward", None))

    def _validate_replicated_projections(self, hidden_states):
        # EP wrapping precedes TP sharding: check the effective projections,
        # not their unsharded constructors. Captured graphs specialize on these modules.
        if hidden_states.dtype != torch.bfloat16 or hidden_states.ndim not in (2, 3):
            raise ValueError("Replicated MoE supports rank-2/rank-3 BF16 activations")
        fused = self._inner.fused_moe
        for expert in fused.experts.experts:
            self._validate_replicated_expert_forward(expert)
            for name, wrapper in (
                ("gate_proj", ColumnParallelLinear),
                ("up_proj", ColumnParallelLinear),
                ("down_proj", RowParallelLinear),
            ):
                linear = getattr(expert, name, None)
                if type(linear) is wrapper and linear.tp_size == 1 and not linear.gather_slice_data:
                    self._require_replicated_call(linear, wrapper.forward)
                    linear = linear._inner
                if type(linear) is not torch.nn.Linear or linear.weight.dtype != hidden_states.dtype:
                    raise ValueError(
                        "Replicated MoE requires unquantized expert projections with expert TP=1 and no token gathering"
                    )
                self._require_replicated_call(linear, torch.nn.Linear.forward)
        shared = fused.shared_experts
        if shared is None:
            return
        self._validate_replicated_expert_forward(shared)
        if (
            not self.shared_expert_tp_enabled
            or self.shared_expert_local_tp
            or self.shared_expert_tp_group.rank_group != self.global_tp_group.rank_group
        ):
            raise ValueError("Replicated MoE requires shared experts sharded over the final TP reduction group")
        for name, wrapper in (
            ("gate_proj", ColumnParallelLinear),
            ("up_proj", ColumnParallelLinear),
            ("down_proj", RowParallelLinear),
        ):
            linear = getattr(shared, name, None)
            if (
                type(linear) is not wrapper
                or linear.tp_size != self.global_tp_group.world_size
                or linear.tp_group.rank_group != self.global_tp_group.rank_group
                or linear.gather_slice_data
                or type(linear._inner) is not torch.nn.Linear
                or linear._inner.weight.dtype != hidden_states.dtype
                or (name == "down_proj" and (linear.reduce_output or linear.slice_input_by_last_dim))
                or (name != "down_proj" and linear.gather_output)
            ):
                raise ValueError(
                    "Replicated MoE requires standard shared TP projections with an unreduced down projection"
                )
            self._require_replicated_call(linear, wrapper.forward)
            # The wrapper calls its immediate child. Recursively unwrapping
            # could conceal an extra reduction around an ordinary Linear.
            self._require_replicated_call(linear._inner, torch.nn.Linear.forward)
        gate = fused.shared_experts_gate
        if gate is not None and type(gate) is not torch.nn.Linear:
            raise ValueError("Replicated MoE requires a replicated linear shared output gate")
        if gate is not None:
            self._require_replicated_call(gate, torch.nn.Linear.forward)

    def _forward_ep_raw_logits(
        self,
        hidden_states: torch.Tensor,
        input_ids: Optional[torch.Tensor],
        skip_shared_experts: bool = False,
        *,
        use_bf16_router: bool = False,
    ) -> tuple[torch.Tensor, int]:
        """Route full tokens before slicing to the routed EP input layout."""
        tp_kwargs = _ep_router_kwargs(self.global_tp_group)
        topk_indices, topk_weights = self._inner.route(
            hidden_states, **tp_kwargs, input_ids=input_ids, **_bf16_router_kwargs(use_bf16_router)
        )
        hidden_states, num_tokens = self._dp_transform_enter(hidden_states)
        hidden_states = self._inner.fused_moe(
            hidden_states, topk_indices, topk_weights, skip_shared_experts=skip_shared_experts
        )
        return hidden_states, num_tokens

    def _run_shared_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Current EP path gathers routed outputs by token dimension, so we cannot
        # reuse vLLM's "add partial shared + partial routed, then one all-reduce"
        # scheme directly without over-reducing the routed branch. Instead, we
        # all-reduce only the shared-expert partial output here.
        role = "shared_expert"
        hidden_states = mark_lane_begin(hidden_states, role)
        if self.shared_expert_local_tp:
            # Keep the layout changes inside the markers so the lane can start
            # from the common input and see the add with the routed branch as its join.
            gathered = self.shared_expert_tp_group.all_gather(hidden_states.flatten(0, -2), dim=0)
            shared_output = self._inner.fused_moe._run_shared_experts(gathered)
            reduced = self.shared_expert_tp_group.reduce_scatter(shared_output, dim=0)
            reduced = reduced.reshape_as(hidden_states)
        else:
            shared_output = self._inner.fused_moe._run_shared_experts(hidden_states)
            reduced = self.shared_expert_tp_group.all_reduce(shared_output)
        return mark_lane_end(reduced, role)

    def _get_dp_alignment(self):
        """Get the alignment divisor for MoE DP domain transformations.

        We align token count to global TP size before `global_tp_group.slice`,
        so exact_division() is always satisfied in transform_dp_group paths.
        """
        return self.global_tp_group.world_size

    def _dp_transform_enter(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Pre-MoE DP domain transform. Returns (transformed, num_tokens_original)."""
        num_tokens = hidden_states.shape[0]
        if self.has_ep:
            divisor = self._get_dp_alignment()
            padding_tokens = (-num_tokens) % divisor
            if padding_tokens > 0:
                hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, padding_tokens))
            hidden_states = self.global_tp_group.slice(hidden_states, dim=0)
        else:
            hidden_states = self.global_dp_group.all_gather(hidden_states, dim=0)
        return hidden_states, num_tokens

    def _dp_transform_routing_tensor(self, tensor: Optional[torch.Tensor], num_tokens: int) -> Optional[torch.Tensor]:
        """Apply the same token-domain transform as hidden_states to routing metadata."""
        if tensor is None:
            return None
        tensor = tensor.reshape(-1)
        if tensor.shape[0] != num_tokens:
            raise ValueError(f"MoE routing metadata has {tensor.shape[0]} tokens, expected {num_tokens}")
        if self.has_ep:
            divisor = self._get_dp_alignment()
            padding_tokens = (-num_tokens) % divisor
            if padding_tokens > 0:
                tensor = F.pad(tensor, (0, padding_tokens), value=0)
            return self.global_tp_group.slice(tensor, dim=0)
        return self.global_dp_group.all_gather(tensor, dim=0)

    def _dp_transform_exit(self, hidden_states: torch.Tensor, num_tokens: int) -> torch.Tensor:
        """Post-MoE DP domain transform. Restores original token count."""
        if self.has_ep:
            hidden_states = self.global_tp_group.all_gather(hidden_states, dim=0)
        else:
            hidden_states = self.global_dp_group.slice(hidden_states, dim=0)
        return hidden_states[:num_tokens]

    def _align_routing_to_tp_slice(self, topk_indices, topk_weights, num_tokens, local_tokens):
        """Align full-token routing with the padded TP input slice, exactly once."""
        if topk_indices.shape != topk_weights.shape or topk_indices.ndim != 2:
            raise ValueError("MoE routing indices and weights must have matching [tokens, top_k] shapes")
        routing_tokens = topk_indices.shape[0]
        config = self._inner.moe_config
        # With one token, full and local sizes can coincide. Standard gates still
        # return full routing; raw-logits/custom routers own their TP slicing.
        full_standard_routing = (
            routing_tokens == num_tokens and not config.gate_returns_raw_logits and config.gate_router is None
        )
        if routing_tokens == local_tokens and not full_standard_routing:
            return topk_indices, topk_weights
        if routing_tokens != num_tokens:
            raise ValueError(
                f"MoE routing has {routing_tokens} tokens; expected {num_tokens} full or {local_tokens} local tokens"
            )
        tp_size = self.global_tp_group.world_size
        tp_rank = self.global_tp_group.rank_in_group
        padding = (-num_tokens) % tp_size
        if padding:
            topk_indices = F.pad(topk_indices, (0, 0, 0, padding))
            topk_weights = F.pad(topk_weights, (0, 0, 0, padding))
        return (
            torch.tensor_split(topk_indices, tp_size, dim=0)[tp_rank],
            torch.tensor_split(topk_weights, tp_size, dim=0)[tp_rank],
        )

    def _forward_pcp(
        self, hidden_states: torch.Tensor, input_ids: Optional[torch.Tensor], attention_meta, *, use_bf16_router=False
    ) -> torch.Tensor:
        """MoE for the PCP prefill domain: gather tokens, run experts, scatter back.

        vllm-ascend replicates the gathered token domain on every PCP rank while
        expert parallelism still partitions the experts. Routing therefore runs
        globally (the gate logits are gathered before the top-k, and the MoE
        layer never performs an all-to-all dispatch), each rank computes only its own
        experts on the rows routed to them, and one reduce_scatter sums the
        per-rank partial contributions back onto this rank's token slice.
        """
        pcp_group = self.pcp_group
        shape = hidden_states.shape
        x = hidden_states.reshape(-1, shape[-1])
        router_logits, topk_indices, topk_weights = self._inner.route(
            x, input_ids=input_ids, return_logits=True, **_bf16_router_kwargs(use_bf16_router)
        )
        fused = self._inner.fused_moe
        global_lens = getattr(attention_meta, "pcp_global_query_lens", None) if attention_meta is not None else None
        already_global = global_lens is not None and x.shape[0] == int(global_lens.sum())
        if not already_global:
            # The MTP block already owns the gathered rows; every other prefill
            # layer enters with its rank-local slice. This is the single post-
            # attention hidden gather of the layer (the attention epilogue must
            # not gather the same tensor again); the router logits follow so the
            # global top-k can run before ``init_routing_v2``.
            local_tokens = x.shape[0]
            x = pcp_group.all_gather(x.reshape(1, local_tokens, x.shape[-1]), dim=1).reshape(-1, x.shape[-1])
            pcp_group.all_gather(router_logits.reshape(1, local_tokens, router_logits.shape[-1]), dim=1)
            pcp_size = pcp_group.world_size
            topk_indices = torch.cat([topk_indices] * pcp_size, dim=0)
            topk_weights = torch.cat([topk_weights] * pcp_size, dim=0)
        routed = fused(x, topk_indices, topk_weights, skip_shared_experts=True, pcp_replicated=True)
        routed = routed.reshape(1, routed.shape[0], routed.shape[-1])
        output = pcp_group.reduce_scatter(routed, dim=1)
        if already_global:
            # The MTP prefill block keeps its gathered residual stream, so after
            # the scatter sums the expert partials the local rows are repeated
            # back to the global row count for the residual add.
            output = output.repeat(1, pcp_group.world_size, 1)
        output = output.reshape(-1, output.shape[-1])
        if fused.shared_experts is not None and self.num_external_shared_experts == 0:
            # The shared expert (not EP-sharded) runs on the same token domain as
            # the routed branch: the rank slice for a normal PCP layer, or the
            # gathered rows for the MTP prefill block.
            local_hidden = hidden_states.reshape(-1, shape[-1])
            output = output + self._run_shared_experts(local_hidden)
        return output.reshape(shape)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        attention_meta=None,
        pcp_mode=None,
        *,
        use_bf16_router: bool = False,
    ):
        pcp_group = getattr(self, "pcp_group", None)
        if (
            pcp_group is not None
            and pcp_group.world_size > 1
            and (
                pcp_mode is not None
                or (attention_meta is not None and getattr(attention_meta, "pcp_restore_idx", None) is not None)
            )
        ):
            return self._forward_pcp(hidden_states, input_ids, attention_meta, use_bf16_router=use_bf16_router)
        if getattr(self, "sequence_parallel_input", False):
            return self._forward_sequence_parallel(hidden_states, input_ids, use_bf16_router=use_bf16_router)
        if self._uses_replicated_input(hidden_states):
            self._validate_replicated_projections(hidden_states)
            x = hidden_states.reshape(-1, hidden_states.shape[-1])
            indices, weights = self._inner.route(x, input_ids=input_ids, **_bf16_router_kwargs(use_bf16_router))
            fused = self._inner.fused_moe
            partial = fused.forward_replicated(x, indices, weights)
            if fused.shared_experts is not None:
                partial = partial + fused._run_shared_experts(x)
            return self.global_tp_group.all_reduce(partial).reshape(hidden_states.shape)

        if self.shared_expert_local_tp and self.shared_expert_tp_enabled:
            routed = self._forward_default(
                hidden_states, input_ids, skip_shared_experts=True, use_bf16_router=use_bf16_router
            )
            shared = self._run_shared_experts(hidden_states)
            return routed + shared
        if self.shared_expert_tp_enabled:
            router_kwargs = _bf16_router_kwargs(use_bf16_router)
            origin_shape = hidden_states.shape
            if len(origin_shape) == 3:
                hidden_states = hidden_states.view(-1, *origin_shape[2:])
            # post-run shared expert to decrease memory peak
            residuals = hidden_states

            skip_shared_experts = (
                self._inner.fused_moe.shared_experts is not None and self.num_external_shared_experts == 0
            )
            ep_transform = self.transform_dp_group and self.has_ep
            tp_kwargs = _ep_router_kwargs(self.global_tp_group) if ep_transform else {}
            route_after_dp = ep_transform and self._inner.moe_config.route_after_dp_transform
            if route_after_dp:
                hidden_states, num_tokens = self._dp_transform_enter(hidden_states)
            elif self.transform_dp_group and not ep_transform:
                num_tokens = hidden_states.shape[0]
                hidden_states, _ = self._dp_transform_enter(hidden_states)
                input_ids = self._dp_transform_routing_tensor(input_ids, num_tokens)
            topk_indices, topk_weights = self._inner.route(
                hidden_states, **tp_kwargs, input_ids=input_ids, **router_kwargs
            )
            if ep_transform and not route_after_dp:
                hidden_states, num_tokens = self._dp_transform_enter(hidden_states)
                topk_indices, topk_weights = self._align_routing_to_tp_slice(
                    topk_indices, topk_weights, num_tokens, hidden_states.shape[0]
                )

            # Keep the supported layout's dispatch decision in the complete token domain.
            hidden_states = self._inner.fused_moe(
                hidden_states,
                topk_indices,
                topk_weights,
                skip_shared_experts=skip_shared_experts or (self.transform_dp_group and not self.has_ep),
                **({"full_token_count": num_tokens} if ep_transform and self._replicated_layout_supported else {}),
            )
            if self.transform_dp_group:
                hidden_states = self._dp_transform_exit(hidden_states, num_tokens)
            if skip_shared_experts:
                hidden_states = hidden_states + self._run_shared_experts(residuals)

            if len(origin_shape) == 3:
                hidden_states = hidden_states.view(*origin_shape[:2], *hidden_states.shape[1:])
            return hidden_states

        return self._forward_default(hidden_states, input_ids, use_bf16_router=use_bf16_router)

    def _forward_default(self, hidden_states, input_ids, *, skip_shared_experts=False, use_bf16_router=False):
        router_kwargs = _bf16_router_kwargs(use_bf16_router)
        raw_logits_ep = self.has_ep and self._inner.moe_config.gate_returns_raw_logits
        origin_shape = hidden_states.shape if raw_logits_ep or self.transform_dp_group else None
        if origin_shape is not None and len(origin_shape) == 3:
            hidden_states = hidden_states.view(-1, *origin_shape[2:])

        if raw_logits_ep and self.transform_dp_group:
            hidden_states, num_tokens = self._forward_ep_raw_logits(
                hidden_states, input_ids, skip_shared_experts, use_bf16_router=use_bf16_router
            )
        else:
            if self.transform_dp_group:
                original_num_tokens = hidden_states.shape[0]
                hidden_states, num_tokens = self._dp_transform_enter(hidden_states)
                input_ids = self._dp_transform_routing_tensor(input_ids, original_num_tokens)
            hidden_states = self._inner(
                hidden_states, input_ids=input_ids, skip_shared_experts=skip_shared_experts, **router_kwargs
            )

        if self.transform_dp_group:
            hidden_states = self._dp_transform_exit(hidden_states, num_tokens)
        if origin_shape is not None and len(origin_shape) == 3:
            hidden_states = hidden_states.view(*origin_shape[:2], *hidden_states.shape[1:])

        return hidden_states

    def _forward_sequence_parallel(self, hidden_states, input_ids, *, use_bf16_router=False):
        """Consume an already-local token shard without a second DP transform."""
        shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, shape[-1])
        ids, weights = self._inner.route(hidden_states, input_ids=input_ids, **_bf16_router_kwargs(use_bf16_router))
        fused = self._inner.fused_moe
        shared = fused.shared_experts is not None and self.num_external_shared_experts == 0
        out = fused(hidden_states, ids, weights, skip_shared_experts=shared)
        if shared:
            if self.shared_expert_tp_enabled:
                full = self.shared_expert_tp_group.all_gather(hidden_states, dim=0)
                partial = fused._run_shared_experts(full)
                shared_out = self.shared_expert_tp_group.reduce_scatter(partial, dim=0)
            else:
                shared_out = fused._run_shared_experts(hidden_states)
            out = out + shared_out
        return out.reshape(shape)


class FusedMoETensorCast(FusedMoEBase):
    def __init__(
        self,
        moe_config: MoEConfig,
        experts: torch.nn.Module,
        shared_experts: Optional[torch.nn.Module],
        shared_experts_gate: Optional[torch.nn.Module],
        top_k: Optional[int],
        ep_group: Optional[ParallelGroup] = _DEFAULT_PG,
        num_external_shared_experts: int = 0,
        num_global_experts: Optional[int] = None,
        global_tp_size: int = 1,
    ):
        super().__init__(moe_config, experts, shared_experts, shared_experts_gate, top_k)
        self.ep_group = ep_group
        self.num_global_experts = num_global_experts or (self.experts.num_experts if self.experts is not None else 0)
        self.num_external_shared_experts = num_external_shared_experts
        num_routing_devices = self.ep_group.world_size - num_external_shared_experts
        num_active_routing_devices = max(1, min(self.num_global_experts, num_routing_devices))
        # Precompute this outside the compiled forward path.  NormalDist uses
        # the CPython _statistics builtin, which TorchDynamo cannot trace.
        self._expected_max_z = _expected_max_z(num_active_routing_devices)
        # Global TP size for per-expert local padding.
        # RowParallelLinear.gather_slice_data needs token dim % global_tp == 0.
        self._global_tp_size = global_tp_size

        if self.experts is not None:
            expert_idx_start, num_local_experts = assign_experts(
                self.num_global_experts,
                self.ep_group.world_size - num_external_shared_experts,
                self.ep_group.rank_in_group - num_external_shared_experts,
            )
            self.experts.slice_experts(expert_idx_start, num_local_experts)
            self.num_local_experts = num_local_experts
            self.expert_idx_start = expert_idx_start

        # W8A8 AllToAllv sends quantized activations and
        # scales before the expert GMMs. Resolve this once, outside Dynamo.
        self._quantized_dispatch_experts = []
        if (
            moe_config.dispatch_with_quant
            and ep_group.world_size > 1
            and num_external_shared_experts == 0
            and self.experts is not None
            and self.experts._is_module_list
        ):
            for expert in self.experts.experts:
                linears = [getattr(expert, name, None) for name in ("gate_proj", "up_proj", "down_proj")]
                compatible = True
                resolved = []
                for linear in linears:
                    if isinstance(linear, ModelWrapperBase):
                        if getattr(linear, "tp_size", 1) != 1 or getattr(linear, "gather_slice_data", False):
                            compatible = False
                            break
                        linear = linear.unwrap()
                    if not isinstance(linear, TensorCastQuantLinear):
                        compatible = False
                        break
                    qc = linear.quant_config
                    if (
                        qc.quant_type != LinearQuantType.W8A8
                        # The generic CLI recipe defaults to PER_TENSOR. This
                        # backend owns activation quantization: the dispatcher
                        # and fused GMM1 both emit per-token FP32 scales.
                        or qc.dynamic_quant_granularity
                        not in (QuantGranularity.PER_TENSOR, QuantGranularity.PER_SAMPLE)
                        or qc.dynamic_quant_scheme != QuantScheme.SYMMETRIC
                        or linear.activation_scale is not None
                        or linear.weight_offset is not None
                        or linear.bias is not None
                        or linear.weight_dtype != torch.bfloat16
                        or qc.out_dtype not in (None, torch.bfloat16)
                    ):
                        compatible = False
                        break
                    resolved.append(linear)
                if not compatible:
                    self._quantized_dispatch_experts = []
                    break
                self._quantized_dispatch_experts.append(tuple(resolved))
        self._dispatch_swiglu_limit = (
            float(
                moe_config.swiglu_limit
                if moe_config.swiglu_limit is not None
                else getattr(self.experts.experts[0], "swiglu_limit", 0.0)
            )
            if self._quantized_dispatch_experts
            else 0.0
        )
        if self._quantized_dispatch_experts:
            # Build-time (compile-visible) counterpart of the knob guard: the
            # quantized dispatch path has no AllGather fast path, so a nonzero
            # threshold is a no-op on these layers. Once per process.
            _warn_quantized_dispatch_ignores_allgather_threshold(
                int(getattr(config.moe_comm, "allgather_token_threshold", 0) or 0),
                self.ep_group.world_size,
            )

    def _run_shared_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.shared_experts is None:
            raise RuntimeError("_run_shared_experts called but shared_experts is None")
        role = "shared_expert"
        hidden_states = mark_lane_begin(hidden_states, role)
        output = self.shared_experts(hidden_states)
        if self.shared_experts_gate:
            output = torch.nn.functional.sigmoid(self.shared_experts_gate(hidden_states)) * output
        return mark_lane_end(output, role)

    def get_split_sizes(self, num_tokens: int, top_k: int, *, full_token_count: Optional[int] = None):
        input_split_sizes_by_device, input_split_sizes_by_expert = moe_routing_splits(
            num_routed_pairs=num_tokens,
            top_k=top_k,
            num_global_experts=self.num_global_experts,
            world_size=self.ep_group.world_size,
            num_external_shared_experts=self.num_external_shared_experts,
            expected_max_z=getattr(self, "_expected_max_z", None),
            capacity_weight=getattr(
                getattr(self, "moe_config", None), "_expert_capacity_weight", MoEConfig._expert_capacity_weight
            ),
            full_token_count=full_token_count,
        )
        output_split_sizes_by_device = [
            input_split_sizes_by_device[self.ep_group.rank_in_group]
        ] * self.ep_group.world_size
        if self.ep_group.rank_in_group >= self.num_external_shared_experts:
            output_split_sizes_by_expert = [
                input_split_sizes_by_expert[self.expert_idx_start : self.expert_idx_start + self.num_local_experts]
            ] * self.ep_group.world_size
        else:
            output_split_sizes_by_expert = None

        return (
            input_split_sizes_by_device,
            output_split_sizes_by_device,
            input_split_sizes_by_expert,
            output_split_sizes_by_expert,
        )

    def forward_replicated(self, hidden_states, topk_indices, topk_weights):
        """Consume the existing estimate once for the complete copied batch.

        The global per-expert vector describes one logical source. The receive
        matrix repeats source contributions and must not multiply copied input.
        """
        global_rows = self.get_split_sizes(topk_indices.numel(), self.top_k, full_token_count=hidden_states.shape[0])[2]
        start = self.expert_idx_start
        rows = global_rows[start : start + self.num_local_experts]
        if any(n > hidden_states.shape[0] for n in rows):
            raise ValueError("Replicated MoE expert load exceeds the full token batch")
        local = torch.ops.tensor_cast.moe_local_dispatch(hidden_states, topk_indices, self.expert_idx_start, rows)
        if rows:
            outputs = [
                self.experts.call_expert(i, part, topk_indices, topk_weights)
                for i, part in enumerate(torch.split(local, rows, dim=0))
            ]
            local = torch.cat(outputs, dim=0)
        return torch.ops.tensor_cast.moe_local_combine(local, topk_indices, topk_weights, self.expert_idx_start, rows)

    def rearrange_token_by_expert(
        self,
        x: torch.Tensor,
        split_sizes_by_device: List[int],
        split_sizes_by_expert: Optional[List[List[int]]],
    ) -> List[torch.Tensor]:
        if self.ep_group.rank_in_group < self.num_external_shared_experts:
            return [x]

        x = x.split(split_sizes_by_device)
        x = [x[rank].split(split_sizes_by_expert[rank]) for rank in range(self.ep_group.world_size)]
        rearranged_x = []
        for i in range(self.num_local_experts):
            cur_expert_tokens = [x[rank][i] for rank in range(self.ep_group.world_size)]
            rearranged_x.append(torch.cat(cur_expert_tokens, dim=0))
        # TODO(jgong5): We deliberately concat and then split rearranged_x here to form
        # a split pattern in the graph so that the sink_split_pass can recognize the pattern
        # and is able to do horizontal fusion for experts later on. This is a workaround
        # for now. A better way is to directly recognize the split+split+concat pattern
        # in the graph without the need of hacking the python script here.
        rearranged_x_tensor = torch.cat(rearranged_x, dim=0)
        return list(torch.split_with_sizes(rearranged_x_tensor, [t.shape[0] for t in rearranged_x], dim=0))

    def rearrange_token_by_device(
        self, x: List[torch.Tensor], split_sizes_by_expert: Optional[List[List[int]]]
    ) -> torch.Tensor:
        if self.ep_group.rank_in_group < self.num_external_shared_experts:
            return x[0]

        split_x_by_expert = [
            x[i].split([split_sizes_by_expert[rank][i] for rank in range(self.ep_group.world_size)])
            for i in range(self.num_local_experts)
        ]

        rearranged_x = []
        for rank in range(self.ep_group.world_size):
            for i in range(self.num_local_experts):
                rearranged_x.append(split_x_by_expert[i][rank])
        return torch.cat(rearranged_x, dim=0)

    def _moe_allgather_comm(self, routed: torch.Tensor, payload: torch.Tensor, out_rows: int) -> torch.Tensor:
        """Bill one fast-path AllGather of ``payload`` and return ``out_rows`` rows.

        vLLM-Ascend moe_allgather_token_threshold fast path: a single
        AllGather per direction replaces the per-pair AllToAllv. The
        communication payload is ``payload`` and depends on the direction,
        mirroring the runtime semantics: dispatch gathers the original tokens
        (local_tokens x hidden), combine gathers ALL local-expert output rows
        this rank computed (the routed rows — a hot rank broadcasts its full
        share, not a clamped average). ``routed`` is consumed as an
        argument to keep its producer chain (routing compute / expert
        outputs) alive, and the output keeps the routed row budget the
        downstream compute expects. The opaque op cannot be folded apart by
        graph passes, unlike a gather/slice/cat composition.
        """
        return torch.ops.tensor_cast.moe_allgather_comm(
            routed,
            payload,
            out_rows,
            self.ep_group.rank,
            self.ep_group.rank_group,
        )

    def dispatch_tokens(
        self,
        x: torch.Tensor,
        expert_indices: torch.Tensor,
        input_split_sizes_by_device: List[int],
        output_split_sizes_by_device: List[int],
        output_split_sizes_by_expert: Optional[List[List[int]]],
        *,
        use_allgather_fast_path: bool = False,
    ) -> List[torch.Tensor]:
        if use_allgather_fast_path and self.ep_group.world_size > 1:
            # Fast path: gather the original tokens once, then route and run
            # the local experts locally. ``init_routing_v2`` keeps its routing
            # charge and feeds the billing op as ``routed``.
            routed = torch.ops.tensor_cast.init_routing_v2(
                x,
                expert_indices,
                self.allow_dispatch_ffn_combine,
            )
            dispatched_x = self._moe_allgather_comm(routed, x, sum(output_split_sizes_by_device))
        else:
            x = torch.ops.tensor_cast.init_routing_v2(
                x,
                expert_indices,
                self.allow_dispatch_ffn_combine,
            )
            dispatched_x = self.ep_group.all_to_all(x, output_split_sizes_by_device, input_split_sizes_by_device)
        return self.rearrange_token_by_expert(dispatched_x, output_split_sizes_by_device, output_split_sizes_by_expert)

    def combine_tokens(
        self,
        x: List[torch.Tensor],
        expert_indices: torch.Tensor,
        input_split_sizes_by_device: List[int],
        output_split_sizes_by_device: List[int],
        output_split_sizes_by_expert: Optional[List[List[int]]],
        *,
        use_allgather_fast_path: bool = False,
    ) -> torch.Tensor:
        x = self.rearrange_token_by_device(x, output_split_sizes_by_expert)
        if use_allgather_fast_path and self.ep_group.world_size > 1:
            # Fast path: broadcast ALL local-expert output rows this rank
            # computed (routed rows — not clamped to the average
            # local_tokens * top_k budget, so a hot rank's larger share is
            # billed in full), while the op output keeps the routed row
            # budget the all_to_all path would return for unpermute.
            local_rows = sum(input_split_sizes_by_device)
            combined_x = self._moe_allgather_comm(x, x, local_rows)
        else:
            combined_x = self.ep_group.all_to_all(x, input_split_sizes_by_device, output_split_sizes_by_device)
        return torch.ops.tensor_cast.unpermute_tokens(combined_x, expert_indices)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,  # [bsz, seq, topk]
        topk_weights: torch.Tensor,
        skip_shared_experts: bool = False,
        pcp_replicated: bool = False,
        *,
        full_token_count: Optional[int] = None,
    ) -> torch.Tensor:
        if pcp_replicated:
            return self._forward_pcp_replicated(hidden_states, topk_indices, topk_weights)
        original_shape = hidden_states.shape  # e.g., (2, 100, 4096)
        num_tokens = topk_indices.numel()
        threshold = int(getattr(config.moe_comm, "allgather_token_threshold", 0) or 0)
        threshold_tokens = num_tokens // max(1, self.top_k or 1) if full_token_count is None else full_token_count
        small_batch_allgather = bool(threshold > 0 and self.ep_group.world_size > 1 and threshold_tokens <= threshold)
        split_sizes = self.get_split_sizes(num_tokens, self.top_k)

        if self._quantized_dispatch_experts and hidden_states.dtype == torch.bfloat16:
            # A nonzero threshold is a no-op on the quantized dispatch path; the
            # build-time warning (_warn_quantized_dispatch_ignores_allgather_threshold)
            # covers this combination — including under torch.compile, where the
            # previous forward-time check was silently skipped.
            return self._forward_quantized_ep(
                hidden_states, topk_indices, topk_weights, split_sizes, skip_shared_experts
            )

        if self.num_external_shared_experts > 0:
            expert_indices = torch.cat(
                [
                    topk_indices,
                    torch.empty(*topk_indices.shape[:-1], 1, device=hidden_states.device),
                ],
                dim=-1,
            )
            expert_weights = torch.cat(
                [
                    topk_weights,
                    torch.ones(*topk_weights.shape[:-1], 1, device=hidden_states.device),
                ],
                dim=-1,
            )
        else:
            expert_indices = topk_indices
            expert_weights = topk_weights

        dispatched_hidden_states = self.dispatch_tokens(
            hidden_states,
            expert_indices,
            split_sizes[0],
            split_sizes[1],
            split_sizes[3],
            use_allgather_fast_path=small_batch_allgather,
        )

        experts_hidden_states = []
        if self.ep_group.rank_in_group < self.num_external_shared_experts:
            assert len(dispatched_hidden_states) == 1
            experts_hidden_states.append(self._run_shared_experts(dispatched_hidden_states[0]))
        else:
            for expert_idx, x in enumerate(dispatched_hidden_states):
                num_expert_tokens = x.shape[0]
                pad_size = (-num_expert_tokens) % self._global_tp_size
                if pad_size > 0:
                    x = torch.nn.functional.pad(x, (0, 0, 0, pad_size))
                out = self.experts.call_expert(expert_idx, x, topk_indices, topk_weights)
                experts_hidden_states.append(out[:num_expert_tokens])

        combined_hidden_states = self.combine_tokens(
            experts_hidden_states,
            expert_indices,
            split_sizes[0],
            split_sizes[1],
            split_sizes[3],
            use_allgather_fast_path=small_batch_allgather,
        )
        final_hidden_states = (combined_hidden_states * expert_weights.unsqueeze(-1)).sum(dim=-2)

        # Handle shape mismatch when input is 2D (e.g., Qwen3.5 with certain configurations)
        # The combined_hidden_states may have extra tokens due to TP sharding padding
        # Use pure Python operation to avoid TorchDynamo graph break
        expected_num_elements = 1
        for dim in original_shape:
            expected_num_elements *= dim
        actual_num_elements = final_hidden_states.numel()
        if actual_num_elements != expected_num_elements:
            # Truncate to expected size if there are extra tokens
            if not torch.compiler.is_compiling():
                logger.warning(
                    "MoE output shape mismatch: expected %d elements, got %d. "
                    "Truncating extra tokens from TP sharding padding.",
                    expected_num_elements,
                    actual_num_elements,
                )
            final_hidden_states = final_hidden_states.view(-1)[:expected_num_elements].view(original_shape)
        else:
            final_hidden_states = final_hidden_states.view(original_shape)
        if self.shared_experts and self.num_external_shared_experts == 0 and not skip_shared_experts:
            final_hidden_states = final_hidden_states + self._run_shared_experts(hidden_states)

        return final_hidden_states.to(hidden_states.dtype)

    def _forward_pcp_replicated(self, hidden_states, expert_indices, expert_weights):
        """Run this rank's experts on the replicated PCP token domain.

        Every PCP rank holds all routed pairs, but only the experts assigned to
        it by EP actually compute. ``get_split_sizes`` gives the same expected
        per-expert load it gives the all-to-all path, so the per-expert GMM
        shapes stay comparable; the difference is purely the missing dispatch
        collective. The local expert outputs are packed back into the global
        routed-row layout (the untaken rows are zeros) so ``unpermute_tokens``
        sees the same [tokens x top_k, hidden] contract as the ordinary path.
        """
        if self.experts is None:
            raise ValueError("PCP replicated-token MoE requires local experts")
        total_routed = expert_indices.numel()
        split_sizes = self.get_split_sizes(total_routed, self.top_k)
        local_counts = split_sizes[2][self.expert_idx_start : self.expert_idx_start + self.num_local_experts]
        local_total = sum(local_counts)
        routed = torch.ops.tensor_cast.init_routing_v2(hidden_states, expert_indices, self.allow_dispatch_ffn_combine)
        chunks = routed.narrow(0, 0, local_total).split(local_counts)
        outs = []
        for expert_idx, chunk in enumerate(chunks):
            rows = chunk.shape[0]
            pad_size = (-rows) % self._global_tp_size
            if pad_size > 0:
                chunk = F.pad(chunk, (0, 0, 0, pad_size))
            out = self.experts.call_expert(expert_idx, chunk, expert_indices, expert_weights)
            outs.append(out[:rows])
        local = torch.cat(outs, dim=0)
        if local.shape[0] < total_routed:
            local = F.pad(local, (0, 0, 0, total_routed - local.shape[0]))
        unpermuted = torch.ops.tensor_cast.unpermute_tokens(local, expert_indices)
        return (unpermuted * expert_weights.unsqueeze(-1)).sum(dim=-2)

    def _forward_quantized_ep(self, hidden_states, expert_indices, expert_weights, split_sizes, skip_shared_experts):
        """W8A8 AllToAllv/GMM boundaries; routing split approximation is unchanged."""
        counts = torch.histc(expert_indices, bins=self.num_global_experts, min=0, max=self.num_global_experts)
        counts = self.ep_group.all_gather(counts.to(torch.int32), dim=0)
        x = torch.ops.tensor_cast._internal_order_barrier(hidden_states, counts)
        x = torch.ops.tensor_cast.init_routing_v2(x, expert_indices, self.allow_dispatch_ffn_combine)
        x, scales = torch.ops.tensor_cast.dynamic_quantize_symmetric(
            x, [-1], scale_dtype=torch.float32, out_dtype=torch.int8
        )
        received_scales = self.ep_group.all_to_all(scales.reshape(-1), split_sizes[1], split_sizes[0])
        x = torch.ops.tensor_cast._internal_order_barrier(x, received_scales)
        x = self.ep_group.all_to_all(x, split_sizes[1], split_sizes[0])
        xs = self.rearrange_token_by_expert(x, split_sizes[1], split_sizes[3])
        xscales = self.rearrange_token_by_expert(received_scales, split_sizes[1], split_sizes[3])
        up_weights = [
            torch.cat((gate.qweight, up.qweight), dim=0).t() for gate, up, _ in self._quantized_dispatch_experts
        ]
        up_scales = [
            torch.cat(
                (
                    gate.weight_scale.reshape(-1).expand(gate.out_features),
                    up.weight_scale.reshape(-1).expand(up.out_features),
                )
            )
            for gate, up, _ in self._quantized_dispatch_experts
        ]
        count = len(xs)
        missing = [None] * count
        y, yscale = torch.ops.tensor_cast.grouped_matmul_quant_swiglu.quantized(
            xs,
            up_weights,
            up_scales,
            missing,
            xscales,
            missing,
            missing,
            hidden_states.dtype,
            self._dispatch_swiglu_limit,
        )
        sizes = [value.shape[0] for value in xs]
        output = torch.ops.tensor_cast.grouped_matmul_quant.packed(
            list(y.split(sizes)),
            [down.qweight.t() for _, _, down in self._quantized_dispatch_experts],
            [down.weight_scale for _, _, down in self._quantized_dispatch_experts],
            missing,
            list(yscale.split(sizes)),
            missing,
            missing,
            hidden_states.dtype,
        )
        outputs = list(output.split(sizes))
        ordered = self.rearrange_token_by_device(outputs, split_sizes[3])
        combined = self.ep_group.all_to_all(ordered, split_sizes[0], split_sizes[1])
        result = torch.ops.tensor_cast.unpermute_tokens(combined, expert_indices, probs=expert_weights)
        result = result.reshape(hidden_states.shape)
        if self.shared_experts and not skip_shared_experts:
            result = result + self._run_shared_experts(hidden_states)
        return result
