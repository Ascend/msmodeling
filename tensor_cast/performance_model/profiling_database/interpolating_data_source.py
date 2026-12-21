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

"""Profiling datasource wrapper for measured-data interpolation.

The wrapper preserves ProfilingDataSource exact hits. When the base datasource
returns PARTIAL or None, it attempts Phase 1 interpolation for supported compute
and attention_special operators. Communication interpolation remains owned by
ProfilingDataSource.
"""

import hashlib
import json
import logging
import math
import weakref
from collections.abc import Iterator, Mapping
from dataclasses import replace
from itertools import combinations
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch

from ..op_invoke_info import is_hif8_op_from_info
from .backend_projector import (
    V4_CACHE_CONTRACT,
    _V4_CONTRACT,
    _v4_row_workload,
    _v4_shapes,
    V4_GROUPED_CONTRACT,
    project_v4_cache_leaf,
    v4_grouped_row_workload,
)
from .data_source import (
    DataSourcePerformanceModel,
    QueryResult,
    QuerySource,
    ShapeMatchInfo,
)
from .interpolation_index import (
    CandidateGroup,
    CandidateIndex,
    CandidatePoint,
    InterpolationResult,
    InterpolationTarget,
    make_regime_key,
)
from .profiling_data_source import (
    _AVG_SEQ_LEN_TOLERANCE,
    _DTYPE_COMPAT,
    _DTYPE_RELAXED_KERNELS,
    _MATMUL_KERNELS,
    _SWIGLU_KERNELS,
    COMPOSITE_DECOMPOSERS,
    DTYPE_MAP,
    ProfilingDataSource,
    SubKernelSpec,
    _aligned_input_metadata,
    _compute_scale_input_format,
    _is_block_padded,
    _is_varlen_encoder_attention,
    _normalize_fia_q_shape,
    _normalize_func_name,
    _parse_shape_str,
    _parse_str_list,
    _project_dispatch_ffn_combine_inputs,
    _resolve_batch_phase,
    _strip_batch_dim,
    _uses_glm5_sampling_bmm_mul,
    _v4_grouped_workload,
    fractal_nz_to_nd,
)
from .profiling_data_source import (
    _compute_scale_axes as _base_compute_scale_axes,
)
from .profiling_data_source import (
    _compute_scale_mode as _base_compute_scale_mode,
)
from .profiling_data_source import (
    _compute_scale_profiling_dtype as _base_compute_scale_profiling_dtype,
)
from .profiling_data_source import (
    _scalar_aware_numel as _base_scalar_aware_numel,
)

if TYPE_CHECKING:
    from ..op_invoke_info import OpInvokeInfo

logger = logging.getLogger(__name__)

_BATCHED_MATMUL_KERNELS = frozenset({"BatchMatMulV2", "BatchMatMulNd", "TransposeBatchMatMul", "QuantBatchMatmulV3"})
_INTERPOLATION_MATMUL_KERNELS = _MATMUL_KERNELS | frozenset({"BatchMatMulNd"})
_UNKNOWN_SPARSE_MODE = -1
_UNKNOWN_KV_HEADS = -1
_FIA_MAX_RELATIVE_ATTENTION_WORK_GAP = 0.01


def _to_int_cell(value: Any) -> Optional[int]:
    try:
        if value is None or pd.isna(value):
            return None
    except TypeError:
        pass
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(numeric):
        return None
    if not numeric.is_integer():
        return None
    return int(numeric)


def _to_finite_float_cell(value: Any) -> Optional[float]:
    try:
        if value is None or pd.isna(value):
            return None
    except TypeError:
        pass
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) else None


def _optional_str_cell(value: Any) -> Optional[str]:
    try:
        if value is None or pd.isna(value):
            return None
    except TypeError:
        pass
    text = str(value).strip()
    return text or None


def _finite_positive_latency(value: Any) -> Optional[float]:
    try:
        latency = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if math.isfinite(latency) and latency > 0:
        return latency
    return None


def _candidate_latency_cols(preferred_col: str) -> tuple[str, ...]:
    cols = (
        preferred_col,
        "Profiling Average Duration(us)",
        "Profiling Median Duration(us)",
        "Average Duration(us)",
        "Median Duration(us)",
        "Duration(us)",
    )
    return tuple(dict.fromkeys(cols))


class _ColumnarRow(Mapping[str, Any]):
    """Lightweight Series-compatible row view backed by columnar tuples."""

    __slots__ = ("_values", "index")

    def __init__(self, col_index: dict[str, int], values: tuple[Any, ...]) -> None:
        self.index = col_index
        self._values = values

    def __getitem__(self, key: str) -> Any:
        return self._values[self.index[key]]

    def get(self, key: str, default: Any = None) -> Any:
        pos = self.index.get(key)
        return default if pos is None else self._values[pos]

    def __contains__(self, key: object) -> bool:
        return key in self.index

    def __iter__(self) -> Iterator[str]:
        return iter(self.index)

    def __len__(self) -> int:
        return len(self.index)


def _iter_dataframe_rows(df: pd.DataFrame) -> Iterator[tuple[int, Any]]:
    """Yield (row_index, row_view) pairs via columnar extraction without pd.Series allocation."""
    if len(df) == 0:
        return
    if not df.columns.is_unique:
        yield from ((idx, row) for idx, (_, row) in enumerate(df.iterrows()))
        return
    if df.columns.empty:
        yield from ((i, _ColumnarRow({}, ())) for i in range(len(df)))
        return
    col_index = {col: idx for idx, col in enumerate(df.columns)}
    yield from ((i, _ColumnarRow(col_index, vals)) for i, vals in enumerate(df.itertuples(index=False, name=None)))


def _infer_attention_input_layout(q_shape: Tuple[int, ...], head_dim: int = 0) -> Optional[str]:
    if len(q_shape) == 4:
        return "BNSD_NBSD"
    if len(q_shape) == 3:
        return "TND"
    if len(q_shape) == 2 and _normalize_fia_q_shape(q_shape, head_dim) is not None:
        return "TND"
    return None


def _infer_attention_sparse_mode(query_lens: Any, input_layout: Optional[str]) -> Optional[int]:
    if input_layout == "BNSD_NBSD":
        return 0
    if input_layout == "TND" or query_lens is not None:
        return 3
    return None


def _attention_kv_heads_from_key(key: Any, input_layout: Optional[str]) -> Optional[int]:
    if not isinstance(key, torch.Tensor) or key.ndim < 2:
        return None
    if input_layout == "BNSD_NBSD" and key.ndim >= 4:
        return int(key.shape[1])
    if input_layout == "TND" and key.ndim >= 3:
        return int(key.shape[-2])
    return int(key.shape[-2]) if key.ndim >= 2 else None


def _explicit_attention_quant_mode(
    op_invoke_info: "OpInvokeInfo",
    mapping: dict,
    kernel_override_quant_mode: Optional[str],
) -> Optional[str]:
    if kernel_override_quant_mode is not None:
        return str(kernel_override_quant_mode)
    if mapping.get("quant_mode") is not None:
        return str(mapping["quant_mode"])
    kwargs = getattr(op_invoke_info, "kwargs", {}) or {}
    if kwargs.get("quant_mode") is not None:
        return str(kwargs["quant_mode"])
    return None


_COMPUTE_AXIS_GROUPS = (
    ("M",),
    ("K",),
    ("N",),
    ("M", "K"),
    ("M", "N"),
    ("K", "N"),
    ("M", "K", "N"),
)
_COMPUTE_SCALE_AXIS_GROUPS = (("M",), ("K",), ("M", "K"))
_COMPUTE_SCALE_SUBCATEGORY = "compute_scale"
_QUANTIZED_MATMUL_SUBCATEGORY = "quantized_matmul"
_GENERIC_COMPUTE_AXIS_GROUPS = (("axis_0",),)
_GENERIC_COMPUTE_AXIS_0 = "axis_0"
_GENERIC_COMPUTE_OUTPUT_NUMEL_AXIS = "output_numel"
_LATENCY_COLUMN_PREFERRED = "preferred_latency_column"
_LATENCY_COLUMN_ALTERNATE = "alternate_latency_column"

_ATTENTION_AXES = (
    "seq",
    "batch",
    "heads",
    "head_dim",
)
_ATTENTION_AXIS_GROUPS = tuple(axes for dim in range(1, 4) for axes in combinations(_ATTENTION_AXES, dim))
_MOE_FUSED_AXIS_GROUPS = (("tokens",),)
_ELEMENTWISE_AXIS_GROUPS = (("io_numel",),)
_LIGHTNING_INDEXER_AXIS_GROUPS = (
    ("q_tokens",),
    ("effective_kv_len",),
    ("q_tokens", "effective_kv_len"),
)
_SPARSE_ATTENTION_AXIS_GROUPS = (("prefill_tokens",),) + _LIGHTNING_INDEXER_AXIS_GROUPS
_SCATTER_ND_UPDATE_AXIS_GROUPS = (("tokens",),)
_RUNTIME_ATTENTION_KERNELS = frozenset({"LightningIndexer", "LightningIndexerVllm"})
_SPARSE_RUNTIME_ATTENTION_KERNELS = frozenset({"SparseFlashAttention"})
_FIA_BLOCK_TABLE_INPUT_INDEX = 14  # 15th FusedInferAttentionScore input: block_table
_MOE_FUSED_ROUTE_INPUT_INDEX = 3
_MOE_FUSED_ROUTE_DTYPE = "INT32"


class InterpolatingDataSource(DataSourcePerformanceModel):
    """Datasource decorator that adds interpolation fallback.

    When the base ProfilingDataSource returns PARTIAL or None, this layer tries
    supported interpolation paths and returns QuerySource.INTERPOLATED only
    after a complete interpolation result is available.
    """

    def __init__(self, base: ProfilingDataSource):
        self.base = base
        ip = self.base._op_mapping.get("interpolation_policy", {})
        self._policy_hash = self._stable_digest(ip)
        self._kernel_overrides = ip.get("kernel_overrides", {})
        self._compute_index_cache: Dict[tuple[Any, ...], CandidateIndex] = {}
        self._attention_index_cache: Dict[tuple[Any, ...], CandidateIndex] = {}
        self._moe_fused_index_cache: Dict[tuple[Any, ...], tuple[CandidateIndex, dict[str, int]]] = {}
        self._elementwise_index_cache: Dict[tuple[Any, ...], CandidateIndex] = {}
        self._lightning_indexer_index_cache: Dict[tuple[Any, ...], tuple[CandidateIndex, dict[str, int]]] = {}
        self._sparse_attention_index_cache: Dict[tuple[Any, ...], tuple[CandidateIndex, dict[str, int]]] = {}
        self._scatter_nd_update_index_cache: Dict[tuple[Any, ...], tuple[CandidateIndex, dict[str, int]]] = {}
        self._v4_physical_index_cache: Dict[tuple[Any, ...], CandidateIndex] = {}
        self._fia_row_workload_cache: Dict[tuple[str, str, int], Optional[dict[str, Any]]] = {}
        self._dataframe_fingerprint_cache: Dict[int, tuple[weakref.ReferenceType, str]] = {}
        self._compute_index_diagnostics: Dict[Any, dict[str, Any]] = {}
        self._attention_index_diagnostics: Dict[str, dict[str, Any]] = {}
        self._last_miss_reason = ""
        self._last_miss_details: dict[str, Any] = {}

    @property
    def last_miss_reason(self) -> str:
        return self._last_miss_reason or self.base.last_miss_reason

    @property
    def last_miss_details(self) -> dict[str, Any]:
        return dict(self._last_miss_details)

    def _record_miss(self, reason: str, **details: Any) -> None:
        prior_attempts = list(self._last_miss_details.get("miss_history", []))
        attempt = {"reason": reason, **details}
        self._last_miss_reason = reason
        self._last_miss_details = {**details, "miss_reason": reason, "miss_history": [*prior_attempts, attempt]}

    def lookup(self, op_invoke_info: "OpInvokeInfo") -> Optional[QueryResult]:
        self._last_miss_reason = ""
        self._last_miss_details = {}
        func_str = _normalize_func_name(op_invoke_info.func)
        mapping = self.base._op_mapping.get("operator_mappings", {}).get(func_str)
        is_registered_composite = bool(
            mapping is not None and mapping.get("composite") and func_str in COMPOSITE_DECOMPOSERS
        )
        if is_registered_composite:
            result = self.base.lookup(
                op_invoke_info,
                sub_kernel_fallback=self._interpolate_composite_sub_kernel,
            )
        else:
            result = self.base.lookup(op_invoke_info)
        if result is None and is_hif8_op_from_info(op_invoke_info):
            self._record_miss("hif8_requires_verified_profile")
            return None
        if result is not None and result.source != QuerySource.PARTIAL:
            return result
        if is_registered_composite:
            if result is not None:
                # Preserve PARTIAL only as diagnostic evidence; EmpiricalPerformanceModel
                # ignores its incomplete latency and uses the full analytic fallback.
                # "method" retains the legacy diagnostic tag, not a shape-match rule.
                return replace(
                    result,
                    details={**result.details, "method": "decomposed_interpolation_partial"},
                )
            if not self._last_miss_reason:
                self._record_miss(
                    "composite_sub_kernel_miss"
                    if self.base.last_miss_reason.startswith("sub_kernel_miss:")
                    else "composite_decompose_failed",
                    base_miss_reason=self.base.last_miss_reason,
                    fallback_from="composite",
                )
            return None
        # PARTIAL or None: try interpolation.
        fallback_from = "partial" if result is not None and result.source == QuerySource.PARTIAL else "exact_miss"
        interp_result = self._interpolate(op_invoke_info, fallback_from=fallback_from)
        if interp_result is not None:
            # Mark as interpolated so runtime writes shape_match_rule="interpolated"
            if interp_result.shape_match_info is None:
                return replace(
                    interp_result,
                    shape_match_info=ShapeMatchInfo(
                        simulation_shapes=[],
                        kernel_shapes=[],
                        shape_match_rule="interpolated",
                    ),
                )
            return interp_result
        # Interpolation failed; return None so empirical falls back to analytic.
        if not self._last_miss_reason:
            self._record_miss(
                "wrapper_interpolation_failed",
                base_miss_reason=self.base.last_miss_reason,
                fallback_from=fallback_from,
            )
        return None

    def _interpolate(
        self, op_invoke_info: "OpInvokeInfo", *, fallback_from: str = "exact_miss"
    ) -> Optional[QueryResult]:
        """Determine which query path to use and dispatch to the right interpolator."""
        func_str = _normalize_func_name(op_invoke_info.func)
        mappings = self.base._op_mapping.get("operator_mappings", {})
        mapping = mappings.get(func_str)
        if mapping is None:
            self._record_miss(
                "wrapper_unmapped",
                op_name=func_str,
                base_miss_reason=self.base.last_miss_reason,
            )
            return None

        # Don't interpolate zero_cost or accepted_miss ops
        if mapping.get("zero_cost") or mapping.get("accepted_miss"):
            self._record_miss(
                "wrapper_not_applicable",
                op_name=func_str,
                base_miss_reason=self.base.last_miss_reason,
            )
            return None

        # Registered dynamic composites already consumed their leaf fallback in
        # lookup(). Static composites keep their existing base-only behavior.
        if mapping.get("composite"):
            return None

        if mapping.get("category") == "communication":
            # Comm interpolation handled by base's _query_comm_csv alpha-beta model
            self._record_miss(
                "wrapper_communication_owned_by_base",
                op_name=func_str,
                base_miss_reason=self.base.last_miss_reason,
            )
            return None
        if mapping.get("query_mode") == "moe_fused":
            return self._interpolate_moe_fused(op_invoke_info, mapping, fallback_from=fallback_from)
        if mapping.get("query_mode") == "attention_special":
            if _is_varlen_encoder_attention(op_invoke_info):
                # Encoder varlen attention carries no paged FIA params, so the
                # FIA interpolation cannot apply. Exact routing already ran in
                # the base source via varlen_encoder_kernel_type; record a
                # dedicated miss for collection planning (PR-9) and keep the
                # analytic fallback.
                self._record_miss(
                    "varlen_encoder_not_interpolated",
                    kernel_type=mapping.get("varlen_encoder_kernel_type"),
                    base_miss_reason=self.base.last_miss_reason,
                )
                return None
            return self._interpolate_attention(op_invoke_info, mapping, fallback_from=fallback_from)
        if mapping.get("query_mode") == "v4_physical":
            return self._interpolate_v4_physical(op_invoke_info, mapping, fallback_from=fallback_from)
        if mapping.get("query_mode") == "v4_grouped_moe":
            return self._interpolate_v4_grouped_moe(op_invoke_info, mapping, fallback_from=fallback_from)
        if mapping.get("query_mode") == "v4_cache":
            if (
                mapping.get("kernel_type") == "ScatterNdUpdateV2"
                and func_str == "tensor_cast.scatter_nd_update_mla.default"
            ):
                return self._interpolate_v4_scatter(op_invoke_info, mapping, fallback_from=fallback_from)
            # Unsupported phases/layouts must retain their semantic guard.
            # Exact physical anchors are handled by the base shared projector.
            self._record_miss(self.base.last_miss_reason or "v4_cache_contract_or_shape_mismatch")
            return None
        if mapping.get("query_mode") == "attention_lightning_indexer":
            self._record_miss(
                self.base.last_miss_reason
                if self.base.last_miss_reason.startswith("v4_cache_")
                else "runtime_attention_leaf_required",
                kernel_type=mapping.get("kernel_type"),
                query_mode="attention_lightning_indexer",
            )
            return None
        if mapping.get("query_mode") == "scatter_nd_update_mla":
            return self._interpolate_scatter_nd_update(op_invoke_info, mapping, fallback_from=fallback_from)
        if mapping.get("query_mode") == "elementwise":
            return self._interpolate_elementwise(op_invoke_info, mapping, fallback_from=fallback_from)
        # query_mode values such as mtp_projection are owned by the base exact
        # path; compute_subcategory explicitly selects the wrapper fallback.
        compute_subcategory = self._compute_subcategory(mapping)
        if compute_subcategory == _COMPUTE_SCALE_SUBCATEGORY:
            return self._interpolate_compute_scale(op_invoke_info, mapping, fallback_from=fallback_from)
        if compute_subcategory == _QUANTIZED_MATMUL_SUBCATEGORY:
            return self._interpolate_compute_multidim(op_invoke_info, mapping, fallback_from=fallback_from)
        if compute_subcategory is not None:
            self._record_miss(
                "compute_subcategory_unknown",
                op_name=func_str,
                compute_subcategory=compute_subcategory,
            )
            return None
        return self._interpolate_compute(op_invoke_info, mapping, fallback_from=fallback_from)

    def _interpolate_candidate_groups(
        self, target, groups, axis_groups, *, fallback_from, extra_details, include_latency_column=False
    ):
        """Apply the common interpolation policy after backend shape normalization."""
        attempts = []
        override = self._kernel_overrides.get(target.kernel_type, {})
        for candidate_group in groups:
            for latency_column, group in self._latency_column_pure_candidate_group_attempts(candidate_group):
                details = dict(extra_details)
                if include_latency_column:
                    details["latency_column_group"] = latency_column
                result = group.interpolate(
                    target.axes,
                    axis_groups,
                    fallback_from=fallback_from,
                    max_interpolation_dim=override.get("max_interpolation_dim"),
                    extra_details=details,
                )
                if result is not None:
                    return self._query_result_from_interpolation(target, result), attempts
                attempts.append(
                    {"latency_column_group": latency_column, "diagnostics": group.last_diagnostics}
                    if include_latency_column
                    else group.last_diagnostics
                )
        return None, attempts

    def _interpolate_v4_grouped_moe(self, op_invoke_info, mapping, *, fallback_from):
        try:
            workload = _v4_grouped_workload(op_invoke_info, mapping)
        except (ValueError, TypeError, AttributeError) as error:
            self._record_miss(str(error), query_mode="v4_grouped_moe")
            return None
        kernel = mapping["kernel_type"]
        index = self._get_physical_index(
            kernel,
            v4_grouped_row_workload,
            self._grouped_interpolation_coordinates,
            "v4_grouped_physical_signature_invalid",
        )
        if index is None:
            self._record_miss("compute_csv_not_found", kernel_type=kernel)
            return None
        axes, regime_key = self._grouped_interpolation_coordinates(kernel, workload)
        target = InterpolationTarget(
            func_name=_normalize_func_name(op_invoke_info.func),
            kernel_type=kernel,
            axes=axes,
            regime_key=regime_key,
            tc_shapes=[tuple(shape) for shape, _ in self.base._extract_tensor_inputs(op_invoke_info)],
            query_mode="v4_grouped_moe",
        )
        groups = index.candidate_groups_matching(target.regime_key, required_target_fields=set(dict(regime_key)))
        result, attempts = self._interpolate_candidate_groups(
            target,
            groups,
            [("tokens",)],
            fallback_from=fallback_from,
            extra_details={"physical_projection": V4_GROUPED_CONTRACT, "interpolation_path": "v4_grouped_moe"},
        )
        if result is not None:
            return result
        self._record_miss(
            "v4_grouped_regime_unmatched"
            if not groups
            else self._candidate_failure_reason("v4_grouped_interpolation_failed", attempts[-1] if attempts else {}),
            kernel_type=kernel,
            packed_workload=workload,
            attempts=attempts,
        )
        return None

    # ---- Multidimensional index helpers ----

    @staticmethod
    def _dtype_key(kernel_type: str, dtype_str: str) -> str:
        if kernel_type in _DTYPE_RELAXED_KERNELS:
            return _DTYPE_COMPAT.get(dtype_str, dtype_str)
        return dtype_str

    @staticmethod
    def _compute_subcategory(mapping: dict) -> Optional[str]:
        value = mapping.get("compute_subcategory")
        return str(value) if value is not None else None

    @staticmethod
    def _stable_digest(value: Any) -> str:
        payload = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _compute_dataframe_fingerprint(df: pd.DataFrame) -> str:
        digest = hashlib.sha256()
        digest.update(str(df.shape).encode("utf-8"))
        digest.update(json.dumps([str(column) for column in df.columns], separators=(",", ":")).encode("utf-8"))
        try:
            row_hashes = pd.util.hash_pandas_object(df, index=True).to_numpy(dtype="uint64", copy=False)
        except (TypeError, ValueError):
            row_hashes = pd.util.hash_pandas_object(df.astype(str), index=True).to_numpy(dtype="uint64", copy=False)
        digest.update(row_hashes.tobytes())
        return digest.hexdigest()

    def _dataframe_fingerprint(self, df: pd.DataFrame) -> str:
        cached = self._dataframe_fingerprint_cache.get(id(df))
        if cached is not None and cached[0]() is df:
            return cached[1]
        fingerprint = self._compute_dataframe_fingerprint(df)
        self._dataframe_fingerprint_cache[id(df)] = (weakref.ref(df), fingerprint)
        return fingerprint

    @staticmethod
    def _build_candidate_index(
        df: pd.DataFrame,
        candidate_builder: Callable[
            [Any, int],
            tuple[Optional[CandidatePoint], Optional[str]],
        ],
    ) -> tuple[CandidateIndex, dict[str, int]]:
        points: list[CandidatePoint] = []
        rejected_reasons: dict[str, int] = {}
        for row_index, row in _iter_dataframe_rows(df):
            point, reason = candidate_builder(row, row_index)
            if point is not None:
                points.append(point)
            elif reason:
                rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
        return CandidateIndex(points), rejected_reasons

    @staticmethod
    def _runtime_int_values(value: Any) -> Optional[tuple[int, ...]]:
        if isinstance(value, torch.Tensor):
            if value.device.type == "meta":
                return None
            try:
                value = value.detach().cpu().reshape(-1).tolist()
            except (RuntimeError, TypeError, ValueError):
                return None
        elif isinstance(value, str):
            value = [item.strip() for item in value.split(",") if item.strip()]
        elif not isinstance(value, (list, tuple)):
            value = [value]

        result: list[int] = []
        for item in value:
            parsed = _to_int_cell(item)
            if parsed is None:
                return None
            result.append(parsed)
        return tuple(result) if result else None

    @staticmethod
    def _query_lengths_from_cumulative(
        q_tokens: int,
        cumulative_offsets: Sequence[int],
    ) -> Optional[tuple[int, ...]]:
        if q_tokens <= 0 or not cumulative_offsets:
            return None
        previous = 0
        query_lengths: list[int] = []
        for offset in cumulative_offsets:
            current = int(offset)
            if current < previous or current > q_tokens:
                return None
            query_lengths.append(current - previous)
            previous = current
        if previous != q_tokens:
            return None
        return tuple(query_lengths)

    @staticmethod
    def _attention_runtime_workload(
        *,
        q_tokens: int,
        query_lengths: Sequence[int],
        kv_lengths: Sequence[int],
    ) -> Optional[dict[str, Any]]:
        if q_tokens <= 0 or not query_lengths or len(query_lengths) != len(kv_lengths):
            return None
        query_values = tuple(int(value) for value in query_lengths)
        kv_values = tuple(int(value) for value in kv_lengths)
        if any(value < 0 for value in query_values) or any(value < 0 for value in kv_values):
            return None
        if sum(query_values) != q_tokens:
            return None
        active = [(query_len, kv_len) for query_len, kv_len in zip(query_values, kv_values) if query_len > 0]
        if not active or any(kv_len <= 0 for _, kv_len in active):
            return None
        if all(query_len == kv_len for query_len, kv_len in active):
            phase = "prefill"
        elif all(query_len == 1 for query_len, _ in active):
            phase = "decode"
        else:
            phase = "mixed"
        effective_kv_len = sum(query_len * kv_len for query_len, kv_len in active) / q_tokens
        if not math.isfinite(effective_kv_len) or effective_kv_len <= 0:
            return None
        return {
            "q_tokens": float(q_tokens),
            "effective_kv_len": float(effective_kv_len),
            "phase": phase,
            "batch_size": len(query_values),
        }

    @staticmethod
    def _logical_csv_shape(shape: Tuple[int, ...], fmt: str) -> Tuple[int, ...]:
        if fmt == "FRACTAL_NZ":
            return fractal_nz_to_nd(shape)
        return tuple(shape)

    @staticmethod
    def _normalize_matmul_shape(shape: Tuple[int, ...], *, batched: bool) -> Tuple[int, ...]:
        """Normalize explicit batch=1 without destroying a valid 2D M=1 matrix."""
        shape = tuple(shape)
        if batched:
            return shape
        if len(shape) >= 3 and shape[0] == 1:
            return shape[1:]
        return shape

    def _candidate_latency(
        self,
        row: Any,
        kernel_type: str,
        latency_col: Optional[str] = None,
    ) -> tuple[Optional[float], dict[str, Any]]:
        # Preserve the historical two-argument helper for direct callers while
        # production candidate builders pass the kernel type so exact lookup and
        # interpolation share the same versioned latency policy.
        if latency_col is None:
            latency_col = kernel_type
            kernel_type = ""
        if not isinstance(row, (pd.Series, _ColumnarRow)):
            row = pd.Series(row)

        base = getattr(self, "base", None)
        if base is not None:
            effective_latency = base._effective_row_latency(row, kernel_type, latency_col)
            if effective_latency is not None:
                selected_col, latency, details = effective_latency
                return latency, {
                    "latency_column": selected_col,
                    "latency_column_selection": (
                        _LATENCY_COLUMN_PREFERRED if selected_col == latency_col else _LATENCY_COLUMN_ALTERNATE
                    ),
                    "raw_latency_us": latency,
                    **details,
                }
            candidate_columns = base._candidate_latency_cols(latency_col)
        else:
            candidate_columns = _candidate_latency_cols(latency_col)

        first_rejection: Optional[dict[str, Any]] = None
        for column in candidate_columns:
            try:
                raw_value = row[column]
            except KeyError:
                continue
            latency = _finite_positive_latency(raw_value)
            if latency is not None:
                return latency, {
                    "latency_column": column,
                    "latency_column_selection": (
                        _LATENCY_COLUMN_PREFERRED if column == latency_col else _LATENCY_COLUMN_ALTERNATE
                    ),
                    "raw_latency_us": latency,
                }
            try:
                numeric_value = float(raw_value)
            except (TypeError, ValueError, OverflowError):
                numeric_value = None
            if numeric_value is not None and math.isfinite(numeric_value) and numeric_value == 0.0:
                if first_rejection is None:
                    first_rejection = {
                        "latency_rejected_reason": "latency_zero",
                        "latency_column": column,
                        "raw_latency_us": numeric_value,
                    }
                continue
            if first_rejection is None:
                first_rejection = {
                    "latency_rejected_reason": "latency_invalid",
                    "latency_column": column,
                    "raw_latency_us": numeric_value if numeric_value is not None else raw_value,
                }
        return None, first_rejection or {"latency_rejected_reason": "latency_invalid"}

    @staticmethod
    def _extract_matmul_axes_from_shapes(
        kernel_type: str,
        input_shapes: List[Tuple[int, ...]],
    ) -> Optional[tuple[dict[str, float], tuple[tuple[int, ...], tuple[int, ...]], str]]:
        if len(input_shapes) < 2:
            return None
        batched = kernel_type in _BATCHED_MATMUL_KERNELS
        lhs = InterpolatingDataSource._normalize_matmul_shape(tuple(input_shapes[0]), batched=batched)
        rhs = InterpolatingDataSource._normalize_matmul_shape(tuple(input_shapes[1]), batched=batched)
        if len(lhs) < 2 or len(rhs) < 2:
            return None

        m_dim = lhs[-2]
        k_dim = lhs[-1]
        if rhs[-2] == k_dim:
            n_dim = rhs[-1]
            source_layout = "rhs_k_n"
        elif rhs[-1] == k_dim:
            # Profiling rows sometimes store matmul weights as (N, K) while
            # TensorCast sees (K, N).
            n_dim = rhs[-2]
            source_layout = "rhs_n_k"
        else:
            return None

        axes = {"M": float(m_dim), "K": float(k_dim), "N": float(n_dim)}
        batch_dims = (tuple(lhs[:-2]), tuple(rhs[:-2]))
        return axes, batch_dims, source_layout

    def _candidate_from_compute_row_with_reason(
        self,
        row: Any,
        kernel_type: str,
        latency_col: str,
        row_index: int,
        tc_input_count: Optional[int],
        *,
        include_output_signature: bool = False,
    ) -> tuple[Optional[CandidatePoint], Optional[str]]:
        csv_shapes = _parse_shape_str(str(row.get("Input Shapes", "")), preserve_empty_slots=False)
        if tc_input_count is not None:
            csv_shapes = csv_shapes[:tc_input_count]
        if len(csv_shapes) < 2:
            return None, "input_shapes_lt_2"

        csv_dtypes = _parse_str_list(str(row.get("Input Data Types", "")))
        csv_formats = _parse_str_list(str(row.get("Input Formats", "")))
        if tc_input_count is not None:
            csv_dtypes = csv_dtypes[:tc_input_count]
            csv_formats = csv_formats[:tc_input_count]
        if len(csv_dtypes) < len(csv_shapes):
            return None, "input_dtypes_missing"
        if len(csv_formats) < len(csv_shapes):
            return None, "input_formats_missing"

        logical_shapes = [self._logical_csv_shape(tuple(shape), csv_formats[i]) for i, shape in enumerate(csv_shapes)]
        axes_and_batch = self._extract_matmul_axes_from_shapes(kernel_type, logical_shapes)
        if axes_and_batch is None:
            return None, "matmul_axes_unextractable"
        axes, batch_dims, source_layout = axes_and_batch

        latency, latency_meta = self._candidate_latency(row, kernel_type, latency_col)
        if latency is None:
            return None, str(latency_meta["latency_rejected_reason"])

        input_count = tc_input_count if tc_input_count is not None else len(csv_shapes)
        dtype_key = tuple(self._dtype_key(kernel_type, dtype) for dtype in csv_dtypes[:input_count])
        regime_fields: list[tuple[str, Any]] = [
            ("kernel_type", kernel_type),
            ("input_count", input_count),
            ("input_dtypes", dtype_key),
            ("batch_dims", batch_dims),
            ("input_formats", tuple(csv_formats[:input_count])),
        ]
        if include_output_signature:
            output_shapes = _parse_shape_str(str(row.get("Output Shapes", "")))
            output_dtypes = _parse_str_list(str(row.get("Output Data Types", "")))
            output_formats = _parse_str_list(str(row.get("Output Formats", "")))
            if (
                not output_shapes
                or len(output_dtypes) != len(output_shapes)
                or len(output_formats) != len(output_shapes)
            ):
                return None, "output_signature_missing"
            regime_fields.extend(
                [
                    ("output_count", len(output_shapes)),
                    ("output_dtypes", tuple(output_dtypes)),
                    ("output_formats", tuple(output_formats)),
                ]
            )
        return CandidatePoint(
            kernel_type=kernel_type,
            axes=axes,
            latency_us=latency,
            regime_key=make_regime_key(regime_fields),
            input_shapes=logical_shapes,
            input_dtypes=csv_dtypes[:input_count],
            input_formats=csv_formats[:input_count],
            row_index=row_index,
            row_meta={"batch_dims": batch_dims, "source_layout": source_layout, **latency_meta},
        ), None

    def _get_compute_index(
        self,
        kernel_type: str,
        tc_input_count: Optional[int],
        *,
        include_output_signature: bool = False,
    ) -> Optional[CandidateIndex]:
        df = self.base._load_csv(kernel_type)
        if df is None:
            return None
        cache_key = (
            kernel_type,
            tc_input_count,
            include_output_signature,
            self._dataframe_fingerprint(df),
            self._policy_hash,
        )
        if cache_key in self._compute_index_cache:
            return self._compute_index_cache[cache_key]
        latency_col = self.base._latency_col(df)
        points = []
        rejected_reasons: dict[str, int] = {}
        for row_index, row in _iter_dataframe_rows(df):
            point, reason = self._candidate_from_compute_row_with_reason(
                row,
                kernel_type,
                latency_col,
                row_index,
                tc_input_count,
                include_output_signature=include_output_signature,
            )
            if point is not None:
                points.append(point)
            elif reason:
                rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
        self._compute_index_diagnostics[(kernel_type, include_output_signature)] = {
            "csv_rows": len(df),
            "usable_points": len(points),
            "rejected_reasons": rejected_reasons,
        }
        index = CandidateIndex(points)
        self._compute_index_cache[cache_key] = index
        return index

    @staticmethod
    def _extract_slot_tensor_inputs(op_invoke_info: "OpInvokeInfo") -> List[Tuple[Tuple[int, ...], torch.dtype]]:
        """Slot-aware tensor-input extraction for matmul-style compute targets.

        ``ProfilingDataSource._extract_tensor_inputs`` flattens ``List[Tensor]``
        arguments element by element. For grouped matmuls whose ``x``/``w`` are
        per-expert lists (e.g. grouped_matmul_quant_int4 after sink-split, with
        14-element lists under EP=64), flattening followed by a
        ``tc_input_count=2`` slice picks ``(x_0, x_1)`` and displaces the weight
        slot, so every interpolation target degenerates to None. This variant
        keeps ONE entry per argument slot instead:

        * single tensor       -> its own shape/dtype (identical to flattening)
        * single-element list -> the element's shape/dtype (identical)
        * multi-element list  -> first slot (activations): dim-0 concatenation
          ``(sum(M_i), *shape[1:])`` matching the CSV total-M semantics; later
          slots (weights): leading group dim ``(len(list), *elem_shape)``
          matching the CSV grouped rhs shape ``[G, K, N]`` and its
          ``batch_dims=((), (G,))`` regime.
        """
        inputs: List[Tuple[Tuple[int, ...], torch.dtype]] = []
        for arg in op_invoke_info.args:
            if isinstance(arg, torch.Tensor) and arg.ndim > 0:
                inputs.append((tuple(arg.shape), arg.dtype))
                continue
            if not isinstance(arg, (list, tuple)):
                continue
            tensors = [item for item in arg if isinstance(item, torch.Tensor) and item.ndim > 0]
            if not tensors:
                continue
            if len(tensors) == 1 and len(arg) == 1:
                shape = tuple(tensors[0].shape)
            elif inputs:
                shape = (len(tensors), *tensors[0].shape)
            else:
                shape = (sum(int(t.shape[0]) for t in tensors), *tensors[0].shape[1:])
            inputs.append((shape, tensors[0].dtype))
        return inputs

    @staticmethod
    def _restore_packed_int4_weight_shapes(
        mapping: dict,
        input_shapes: List[Tuple[int, ...]],
        dtypes: List[torch.dtype],
    ) -> List[Tuple[int, ...]]:
        """Restore logical shapes of packed INT4 weight slots.

        Sink-split groups W4A8 weights as per-expert packed tensors: two 4-bit
        values per uint8/int8 byte (``[K/2, N]``) or eight per int32 word
        (``[K/8, N]``). The packed contraction dim no longer equals the
        activation K, so both rhs layout checks in
        ``_extract_matmul_axes_from_shapes`` fail and the target degenerates
        to None. op_mapping pins the affected slots with
        ``expected_input_dtypes=DT_INT4``; restore the logical K by expanding
        the packed dim that matches the activation K.
        """
        expected_input_dtypes = mapping.get("expected_input_dtypes")
        if not isinstance(expected_input_dtypes, list) or not input_shapes:
            return input_shapes
        activation_shape = input_shapes[0]
        if not activation_shape:
            return input_shapes
        k = activation_shape[-1]
        if not isinstance(k, int) or k <= 0:
            return input_shapes
        restored = list(input_shapes)
        for i, pinned in enumerate(expected_input_dtypes):
            if i >= len(restored) or not isinstance(pinned, str) or pinned.strip() != "DT_INT4":
                continue
            shape = restored[i]
            if len(shape) < 2 or i >= len(dtypes):
                continue
            pack = 8 if dtypes[i] == torch.int32 else 2
            prefix, a, b = shape[:-2], int(shape[-2]), int(shape[-1])
            if a * pack == k:
                restored[i] = (*prefix, k, b)
            elif b * pack == k:
                restored[i] = (*prefix, a, k)
        return restored

    def _build_compute_target(
        self,
        op_invoke_info: "OpInvokeInfo",
        mapping: dict,
        kernel_type: str,
    ) -> Optional[InterpolationTarget]:
        if kernel_type not in _INTERPOLATION_MATMUL_KERNELS:
            return None

        func_name = _normalize_func_name(op_invoke_info.func)
        tc_inputs = (
            self._extract_slot_tensor_inputs(op_invoke_info)
            if mapping.get("slot_tensor_inputs")
            else self.base._extract_tensor_inputs(op_invoke_info)
        )
        tc_input_count = mapping.get("tc_input_count")
        if tc_input_count is not None:
            tc_inputs = tc_inputs[:tc_input_count]
        if len(tc_inputs) < 2:
            return None

        input_shapes = [tuple(shape) for shape, _ in tc_inputs]
        compute_subcategory = self._compute_subcategory(mapping)
        if compute_subcategory == _QUANTIZED_MATMUL_SUBCATEGORY:
            output_tensors = self._output_tensors(getattr(op_invoke_info, "out", None))
            activation_shape = input_shapes[0]
            if output_tensors is None or len(activation_shape) != 2 or output_tensors[0].ndim != 2:
                return None
            output_shape = tuple(output_tensors[0].shape)
            if any(int(dim) <= 0 for dim in (*activation_shape, *output_shape)):
                return None
            if int(activation_shape[0]) != int(output_shape[0]):
                return None
            axes = {
                "M": float(activation_shape[0]),
                "K": float(activation_shape[1]),
                "N": float(output_shape[1]),
            }
            batch_dims = ((), ())
        else:
            if mapping.get("restore_packed_int4"):
                input_shapes = self._restore_packed_int4_weight_shapes(
                    mapping, input_shapes, [dtype for _, dtype in tc_inputs]
                )
            axes_and_batch = self._extract_matmul_axes_from_shapes(kernel_type, input_shapes)
            if axes_and_batch is None:
                return None
            axes, batch_dims, _source_layout = axes_and_batch

        dtype_values = []
        expected_input_dtypes = mapping.get("expected_input_dtypes")
        for i, (_, dtype) in enumerate(tc_inputs):
            # Quantized weights have no torch dtype of their own (pack_int4 ->
            # uint8) or are passed through a proxy dtype (int8/int32 views,
            # or a native activation dtype on dynamically-quantized paths), so
            # op_mapping pins the expected profile dtype via
            # expected_input_dtypes to keep the regime key aligned with the
            # CSV dtype prefix (see the static_quant_linear_int4 and
            # grouped_matmul_quant_int4 mapping notes).
            pinned = None
            if (
                isinstance(expected_input_dtypes, list)
                and i < len(expected_input_dtypes)
                and isinstance(expected_input_dtypes[i], str)
            ):
                pinned = expected_input_dtypes[i].strip()
            if pinned:
                dtype_str = pinned
            else:
                dtype_str = DTYPE_MAP.get(dtype)
                if dtype_str is None:
                    return None
            dtype_values.append(self._dtype_key(kernel_type, dtype_str))

        input_count = tc_input_count if tc_input_count is not None else len(tc_inputs)
        regime_fields: list[tuple[str, Any]] = [
            ("kernel_type", kernel_type),
            ("input_count", input_count),
            ("input_dtypes", tuple(dtype_values[:input_count])),
        ]
        if not mapping.get("ignore_batch_dims"):
            # Grouped matmuls carry a per-call group count (e.g. 10 hit
            # experts) as the rhs batch dim, while the CSV anchors were
            # collected with a fixed expert count (e.g. 14 under EP=64).
            # The group count is routing semantics, not a shape axis; op_mapping
            # marks these ops with ignore_batch_dims so the regime omits it
            # and candidate matching tolerates the CSV-side field.
            regime_fields.append(("batch_dims", batch_dims))
        if compute_subcategory == _QUANTIZED_MATMUL_SUBCATEGORY:
            expected_input_formats = mapping.get("expected_input_formats")
            if (
                not isinstance(expected_input_formats, list)
                or len(expected_input_formats) != input_count
                or any(not isinstance(fmt, str) or not fmt.strip() for fmt in expected_input_formats)
            ):
                return None
            regime_fields.append(("input_formats", tuple(fmt.strip() for fmt in expected_input_formats)))
            output_dtypes = []
            for tensor in output_tensors:
                dtype_str = DTYPE_MAP.get(tensor.dtype)
                if dtype_str is None:
                    return None
                output_dtypes.append(dtype_str)
            regime_fields.extend(
                [
                    ("output_count", len(output_tensors)),
                    ("output_dtypes", tuple(output_dtypes)),
                    ("output_formats", tuple("ND" for _ in output_tensors)),
                ]
            )
        regime_key = make_regime_key(regime_fields)
        return InterpolationTarget(
            func_name=func_name,
            kernel_type=kernel_type,
            axes=axes,
            regime_key=regime_key,
            tc_shapes=input_shapes,
            input_dtypes=dtype_values[:input_count],
            query_mode="compute",
        )

    def _build_compute_target_from_shapes(
        self,
        kernel_type: str,
        input_shapes: List[Tuple[int, ...]],
        dtype_str: str,
        *,
        tc_input_count: Optional[int] = None,
        func_name: Optional[str] = None,
        query_mode: str = "compute",
    ) -> Optional[InterpolationTarget]:
        if kernel_type not in _INTERPOLATION_MATMUL_KERNELS:
            return None
        input_shapes = [tuple(shape) for shape in input_shapes]
        if tc_input_count is not None:
            input_shapes = input_shapes[:tc_input_count]
        if len(input_shapes) < 2:
            return None

        axes_and_batch = self._extract_matmul_axes_from_shapes(kernel_type, input_shapes)
        if axes_and_batch is None:
            return None
        axes, batch_dims, _source_layout = axes_and_batch

        input_count = len(input_shapes)
        dtype_key = tuple(self._dtype_key(kernel_type, dtype_str) for _ in range(input_count))
        regime_key = make_regime_key(
            [
                ("kernel_type", kernel_type),
                ("input_count", input_count),
                ("input_dtypes", dtype_key),
                ("batch_dims", batch_dims),
            ]
        )
        return InterpolationTarget(
            func_name=func_name or kernel_type,
            kernel_type=kernel_type,
            axes=axes,
            regime_key=regime_key,
            tc_shapes=input_shapes,
            input_dtypes=list(dtype_key),
            query_mode=query_mode,
        )

    @staticmethod
    def _matched_axis_shapes(result: InterpolationResult) -> List[List[float]]:
        matched_shapes = []
        for point in result.matched_points:
            reported_axes = point.row_meta.get("pre_transform_axes", point.axes)
            matched_shapes.append([float(reported_axes[axis]) for axis in result.axes if axis in reported_axes])
        return matched_shapes

    def _query_result_from_interpolation(
        self,
        target: InterpolationTarget,
        result: InterpolationResult,
    ) -> QueryResult:
        details = {
            **result.details,
            "kernel_type": target.kernel_type,
            "query_mode": target.query_mode,
        }
        return QueryResult(
            latency_us=result.latency_us,
            confidence=result.confidence,
            source=QuerySource.INTERPOLATED,
            details=details,
            shape_match_info=ShapeMatchInfo(
                simulation_shapes=[list(shape) for shape in target.tc_shapes],
                kernel_shapes=self._matched_axis_shapes(result),
                shape_match_rule=result.shape_match_rule,
            ),
        )

    @staticmethod
    def _candidate_failure_reason(default_reason: str, diagnostics: Optional[dict[str, Any]]) -> str:
        attempts = (diagnostics or {}).get("attempts") or []
        fallback_status = None
        if attempts:
            for attempt in attempts:
                status = attempt.get("status")
                if not status:
                    continue
                if fallback_status is None:
                    fallback_status = str(status)
                if status != "missing_target_axis":
                    return str(status)
        if fallback_status is not None:
            return fallback_status
        return default_reason

    @staticmethod
    def _moe_fused_activation_shape_info(shape: Tuple[int, ...]) -> Optional[tuple[float, int, Tuple[int, ...]]]:
        if len(shape) < 2:
            return None
        token_count = math.prod(int(dim) for dim in shape[:-1])
        hidden = int(shape[-1])
        return float(token_count), hidden, tuple(shape[:-1])

    @staticmethod
    def _first_output_tensor(op_invoke_info: "OpInvokeInfo") -> Optional[torch.Tensor]:
        out = getattr(op_invoke_info, "out", None)
        if isinstance(out, (list, tuple)):
            out = out[0] if out else None
        return out if isinstance(out, torch.Tensor) and out.ndim > 0 else None

    @staticmethod
    def _moe_fused_topk(
        input_shapes: List[Tuple[int, ...]],
        *,
        tokens: float,
        input_dtypes: Optional[List[str]] = None,
    ) -> Optional[int]:
        dtype_list = input_dtypes or []
        if len(input_shapes) <= _MOE_FUSED_ROUTE_INPUT_INDEX or len(dtype_list) <= _MOE_FUSED_ROUTE_INPUT_INDEX:
            return None
        route_shape = input_shapes[_MOE_FUSED_ROUTE_INPUT_INDEX]
        route_dtype = str(dtype_list[_MOE_FUSED_ROUTE_INPUT_INDEX]).upper()
        if len(route_shape) < 2 or route_dtype != _MOE_FUSED_ROUTE_DTYPE:
            return None
        topk = int(route_shape[-1])
        route_tokens = math.prod(int(dim) for dim in route_shape[:-1])
        if float(route_tokens) != float(tokens) or topk <= 0:
            return None
        return topk

    @classmethod
    def _elementwise_axes_from_shapes(
        cls,
        input_shapes: List[Tuple[int, ...]],
        output_shape: Tuple[int, ...],
    ) -> Optional[dict[str, float]]:
        input_numels = [cls._shape_numel(shape) for shape in input_shapes]
        write_numel = cls._shape_numel(output_shape)
        if any(numel is None for numel in input_numels) or write_numel is None:
            return None
        read_numel = sum(numel for numel in input_numels if numel is not None)
        return {"io_numel": float(read_numel + write_numel)}

    @staticmethod
    def _elementwise_broadcast_pattern(
        output_shape: Tuple[int, ...],
        input_shapes: Optional[List[Tuple[int, ...]]] = None,
    ) -> tuple[Any, ...]:
        if not output_shape or not input_shapes:
            return ()
        output_shape = tuple(output_shape)
        patterns = []
        for input_shape in input_shapes:
            logical_shape = tuple(input_shape)
            padded = (None,) * max(0, len(output_shape) - len(logical_shape)) + logical_shape[-len(output_shape) :]
            relation = []
            for input_dim, output_dim in zip(padded, output_shape):
                if input_dim is None:
                    relation.append("missing")
                elif int(input_dim) == int(output_dim):
                    relation.append("same")
                elif int(input_dim) == 1 and int(output_dim) != 1:
                    relation.append("broadcast")
                else:
                    relation.append("other")
            patterns.append((len(logical_shape), tuple(relation)))
        return tuple(patterns)

    @staticmethod
    def _generic_compute_shape_signature(
        input_shapes: List[Tuple[int, ...]],
        co_varying_input_indices: Sequence[int] = (),
    ) -> Optional[tuple[Any, ...]]:
        if not input_shapes:
            return ()
        first = tuple(input_shapes[0])
        if not first:
            return None
        axis_0 = first[0]
        co_varying = set(co_varying_input_indices)
        signature_shapes = []
        for index, shape in enumerate(input_shapes[1:], start=1):
            logical_shape = tuple(shape)
            if index in co_varying:
                if logical_shape and logical_shape[0] == axis_0:
                    logical_shape = logical_shape[1:]
                elif axis_0 != 1 or logical_shape != first[1:]:
                    # A declared co-varying input must either expose the same
                    # leading token axis or be the already-stripped M=1 form.
                    return None
            signature_shapes.append(logical_shape)
        return (first[1:], tuple(signature_shapes))

    def _generic_compute_policy(self, kernel_type: str, policy_kernel_type: Optional[str] = None) -> dict[str, Any]:
        kernel_types = [kernel_type]
        if policy_kernel_type is not None and policy_kernel_type not in kernel_types:
            kernel_types.append(policy_kernel_type)
        for kt in kernel_types:
            override = self._kernel_overrides.get(kt, {})
            policy = override.get("generic_compute", {})
            if isinstance(policy, dict) and policy:
                return policy
        return {}

    def _generic_compute_axis_name(self, kernel_type: str, policy_kernel_type: Optional[str] = None) -> str:
        axis = self._generic_compute_policy(kernel_type, policy_kernel_type).get("axis", _GENERIC_COMPUTE_AXIS_0)
        if axis == _GENERIC_COMPUTE_OUTPUT_NUMEL_AXIS:
            return _GENERIC_COMPUTE_OUTPUT_NUMEL_AXIS
        return _GENERIC_COMPUTE_AXIS_0

    def _generic_compute_axis_groups(
        self,
        kernel_type: str,
        policy_kernel_type: Optional[str] = None,
    ) -> tuple[tuple[str, ...], ...]:
        return ((self._generic_compute_axis_name(kernel_type, policy_kernel_type),),)

    @staticmethod
    def _shape_numel(shape: Tuple[int, ...]) -> Optional[int]:
        numel = 1
        for dim in shape:
            if dim < 0:
                return None
            numel *= int(dim)
        return numel

    @staticmethod
    def _extract_output_shapes(output: Any) -> List[Tuple[int, ...]]:
        if isinstance(output, torch.Tensor):
            return [tuple(output.shape)]
        if isinstance(output, (list, tuple)):
            shapes = []
            for item in output:
                if isinstance(item, torch.Tensor):
                    shapes.append(tuple(item.shape))
            return shapes
        return []

    @staticmethod
    def _canonical_output_numel_shape(shape: Tuple[int, ...]) -> Tuple[int, ...]:
        shape = tuple(shape)
        if len(shape) >= 3 and shape[0] == 1:
            return shape[1:]
        return shape

    def _generic_compute_axes_and_regime_with_reason(
        self,
        kernel_type: str,
        logical_shapes: List[Tuple[int, ...]],
        output_shapes: Optional[List[Tuple[int, ...]]] = None,
        policy_kernel_type: Optional[str] = None,
    ) -> tuple[Optional[tuple[dict[str, float], list[tuple[str, Any]]]], Optional[str]]:
        axis_name = self._generic_compute_axis_name(kernel_type, policy_kernel_type)
        if axis_name == _GENERIC_COMPUTE_OUTPUT_NUMEL_AXIS:
            if not output_shapes:
                return None, "generic_compute_output_shape_unavailable"
            if len(output_shapes) != 1:
                return None, "generic_compute_output_numel_multi_output_unsupported"
            output_shape = self._canonical_output_numel_shape(tuple(output_shapes[0]))
            numel = self._shape_numel(output_shape)
            if numel is None:
                return None, "generic_compute_output_shape_invalid"
            return (
                {_GENERIC_COMPUTE_OUTPUT_NUMEL_AXIS: float(numel)},
                [("output_tail_shape", output_shape[1:])],
            ), None
        if not logical_shapes or not logical_shapes[0]:
            return None, "generic_compute_input_shape_unavailable"
        generic_policy = self._generic_compute_policy(kernel_type, policy_kernel_type)
        co_varying_input_indices = generic_policy.get("co_varying_input_indices", [])
        if not isinstance(co_varying_input_indices, list) or any(
            not isinstance(index, int) or index <= 0 for index in co_varying_input_indices
        ):
            return None, "generic_compute_co_varying_input_indices_invalid"
        shape_signature = self._generic_compute_shape_signature(logical_shapes, co_varying_input_indices)
        if shape_signature is None:
            return None, "generic_compute_co_varying_input_axis_mismatch"
        return (
            {_GENERIC_COMPUTE_AXIS_0: float(logical_shapes[0][0])},
            [("shape_signature", shape_signature)],
        ), None

    def _generic_compute_axes_and_regime(
        self,
        kernel_type: str,
        logical_shapes: List[Tuple[int, ...]],
        output_shapes: Optional[List[Tuple[int, ...]]] = None,
        policy_kernel_type: Optional[str] = None,
    ) -> Optional[tuple[dict[str, float], list[tuple[str, Any]]]]:
        axes_and_regime, _reason = self._generic_compute_axes_and_regime_with_reason(
            kernel_type,
            logical_shapes,
            output_shapes,
            policy_kernel_type,
        )
        return axes_and_regime

    def _build_generic_compute_target_from_shapes_with_reason(
        self,
        kernel_type: str,
        input_shapes: List[Tuple[int, ...]],
        dtype_str: str,
        *,
        dtype_values: Optional[List[str]] = None,
        output_shapes: Optional[List[Tuple[int, ...]]] = None,
        tc_input_count: Optional[int] = None,
        func_name: Optional[str] = None,
        query_mode: str = "compute",
        policy_kernel_type: Optional[str] = None,
    ) -> tuple[Optional[InterpolationTarget], Optional[str]]:
        input_shapes = [tuple(shape) for shape in input_shapes]
        if tc_input_count is not None:
            input_shapes = input_shapes[:tc_input_count]
        if not input_shapes:
            return None, "generic_compute_input_shape_unavailable"
        generic_policy = self._generic_compute_policy(kernel_type, policy_kernel_type)
        if generic_policy.get("shape_normalize") == "conv_1d_bt" and len(input_shapes[0]) == 3:
            batch, channels, tokens = input_shapes[0]
            input_shapes[0] = (batch * tokens, channels)
        elif generic_policy.get("shape_normalize") == "varlen_bt":
            # Pack batched q/k/v to the CSV's (1, B*T, H, D) layout.
            input_shapes = [
                (1, shape[0] * shape[1], *shape[2:]) if len(shape) == 4 else shape for shape in input_shapes
            ]
        logical_shapes = [tuple(_strip_batch_dim(shape)) for shape in input_shapes]
        if not logical_shapes[0]:
            return None, "generic_compute_input_shape_unavailable"

        # Exact lookup merges TensorCast's gate/up tensors into the single
        # concatenated SwiGlu input represented by CANN profiling rows.
        if kernel_type in _SWIGLU_KERNELS and len(logical_shapes) == 2:
            first, second = logical_shapes
            if (
                len(first) != len(second)
                or not first
                or first[:-1] != second[:-1]
                or (dtype_values is not None and (len(dtype_values) < 2 or dtype_values[0] != dtype_values[1]))
            ):
                return None, "swiglu_inputs_unmergeable"
            logical_shapes = [first[:-1] + (first[-1] + second[-1],)]
            if dtype_values is not None:
                dtype_values = dtype_values[:1]

        input_count = len(logical_shapes)
        if dtype_values is None:
            dtype_key = tuple(self._dtype_key(kernel_type, dtype_str) for _ in range(input_count))
        else:
            if len(dtype_values) < input_count:
                return None, "generic_compute_dtype_unavailable"
            dtype_key = tuple(self._dtype_key(kernel_type, dtype) for dtype in dtype_values[:input_count])
        axes_and_extra_regime, reason = self._generic_compute_axes_and_regime_with_reason(
            kernel_type, logical_shapes, output_shapes, policy_kernel_type
        )
        if axes_and_extra_regime is None:
            return None, reason
        axes, extra_regime = axes_and_extra_regime
        regime_key = make_regime_key(
            [
                ("kernel_type", kernel_type),
                ("input_count", input_count),
                ("input_dtypes", dtype_key),
                *extra_regime,
            ]
        )
        return InterpolationTarget(
            func_name=func_name or kernel_type,
            kernel_type=kernel_type,
            axes=axes,
            regime_key=regime_key,
            tc_shapes=input_shapes,
            input_dtypes=list(dtype_key),
            query_mode=query_mode,
        ), None

    def _build_generic_compute_target_from_shapes(
        self,
        kernel_type: str,
        input_shapes: List[Tuple[int, ...]],
        dtype_str: str,
        *,
        dtype_values: Optional[List[str]] = None,
        output_shapes: Optional[List[Tuple[int, ...]]] = None,
        tc_input_count: Optional[int] = None,
        func_name: Optional[str] = None,
        query_mode: str = "compute",
        policy_kernel_type: Optional[str] = None,
    ) -> Optional[InterpolationTarget]:
        target, _reason = self._build_generic_compute_target_from_shapes_with_reason(
            kernel_type,
            input_shapes,
            dtype_str,
            dtype_values=dtype_values,
            output_shapes=output_shapes,
            tc_input_count=tc_input_count,
            func_name=func_name,
            query_mode=query_mode,
            policy_kernel_type=policy_kernel_type,
        )
        return target

    def _build_generic_compute_target(
        self,
        op_invoke_info: "OpInvokeInfo",
        mapping: dict,
        kernel_type: str,
        policy_kernel_type: Optional[str] = None,
    ) -> Optional[InterpolationTarget]:
        tc_inputs = self.base._extract_tensor_inputs(op_invoke_info)
        tc_input_count = mapping.get("tc_input_count")
        if tc_input_count is not None:
            tc_inputs = tc_inputs[:tc_input_count]
        if not tc_inputs:
            return None
        input_shapes = [tuple(shape) for shape, _ in tc_inputs]
        dtype_values = []
        for _, dtype in tc_inputs:
            dtype_str = DTYPE_MAP.get(dtype)
            if dtype_str is None:
                return None
            dtype_values.append(dtype_str)
        return self._build_generic_compute_target_from_shapes(
            kernel_type,
            input_shapes,
            dtype_values[0] if dtype_values else "",
            dtype_values=dtype_values,
            output_shapes=self._extract_output_shapes(getattr(op_invoke_info, "out", None)),
            tc_input_count=None,
            func_name=_normalize_func_name(op_invoke_info.func),
            query_mode="compute",
            policy_kernel_type=policy_kernel_type,
        )

    def _v4_interpolation_coordinates(self, _kernel, workload):
        """Use the existing runtime-attention axes after physical projection."""
        runtime = self._attention_runtime_workload(
            q_tokens=workload["tokens"],
            query_lengths=workload["query_lengths"],
            kv_lengths=workload["kv_lengths"],
        )
        if runtime is None:
            raise ValueError("v4_request_lengths_invalid")
        fields = {key: value for key, value in workload.items() if key not in {"tokens", "query_lengths", "kv_lengths"}}
        fields["phase"] = runtime["phase"]
        if workload.get("compress_ratio") == 128:
            # This top-k is derived from KV length, which is an interpolation axis.
            fields.pop("compress_topk", None)
        return self._runtime_attention_axes(runtime, include_sparse_fields=True), make_regime_key(fields)

    @staticmethod
    def _grouped_interpolation_coordinates(kernel, workload):
        fields = {key: value for key, value in workload.items() if key != "tokens"}
        fields.update(kernel_type=kernel, contract=V4_GROUPED_CONTRACT)
        return {"tokens": float(workload["tokens"])}, make_regime_key(fields)

    def _get_physical_index(self, kernel_type, decoder, coordinates, invalid_reason):
        df = self.base._load_csv(kernel_type)
        if df is None:
            return None
        cache_key = (kernel_type, decoder, self._dataframe_fingerprint(df), self._policy_hash)
        if cache_key in self._v4_physical_index_cache:
            return self._v4_physical_index_cache[cache_key]
        latency_col = self.base._latency_col(df)

        def candidate_builder(row, row_index):
            try:
                workload = decoder(kernel_type, row)
                axes, regime_key = coordinates(kernel_type, workload)
            except (ValueError, TypeError, KeyError, IndexError):
                return None, invalid_reason
            latency, meta = self._candidate_latency(row, kernel_type, latency_col)
            if latency is None:
                return None, "invalid_latency"
            return (
                CandidatePoint(
                    kernel_type=kernel_type,
                    axes=axes,
                    latency_us=latency,
                    regime_key=regime_key,
                    row_index=row_index,
                    row_meta=meta,
                    input_shapes=list(_v4_shapes(row["Input Shapes"])),
                ),
                None,
            )

        index, _ = self._build_candidate_index(df, candidate_builder)
        self._v4_physical_index_cache[cache_key] = index
        return index

    def _interpolate_v4_physical(self, op_invoke_info, mapping, *, fallback_from):
        kernel = mapping["kernel_type"]
        try:
            workload = self.base._v4_workload(op_invoke_info, mapping)
            axes, regime_key = self._v4_interpolation_coordinates(kernel, workload)
        except (ValueError, TypeError, KeyError) as error:
            self._record_miss(str(error), kernel_type=kernel)
            return None
        index = self._get_physical_index(
            kernel, _v4_row_workload, self._v4_interpolation_coordinates, "v4_physical_signature_invalid"
        )
        if index is None:
            self._record_miss("compute_csv_not_found", kernel_type=kernel)
            return None
        target = InterpolationTarget(
            func_name=_normalize_func_name(op_invoke_info.func),
            kernel_type=kernel,
            axes=axes,
            regime_key=regime_key,
            tc_shapes=[tuple(shape) for shape, _ in self.base._extract_tensor_inputs(op_invoke_info)],
            query_mode="v4_physical",
        )
        groups = index.candidate_groups_matching(target.regime_key)
        result, attempts = self._interpolate_candidate_groups(
            target,
            groups,
            _SPARSE_ATTENTION_AXIS_GROUPS,
            fallback_from=fallback_from,
            extra_details={"interpolation_path": "v4_physical", "physical_projection": _V4_CONTRACT},
        )
        if result is not None:
            return result
        reason = (
            "regime_key_unmatched"
            if not groups
            else self._candidate_failure_reason("candidate_group_failed", attempts[-1] if attempts else {})
        )
        self._record_miss(reason, kernel_type=kernel, attempts=attempts)
        return None

    def _candidate_from_generic_compute_row_with_reason(
        self,
        row: Any,
        kernel_type: str,
        latency_col: str,
        row_index: int,
        tc_input_count: Optional[int],
        policy_kernel_type: Optional[str] = None,
    ) -> tuple[Optional[CandidatePoint], Optional[str]]:
        csv_shapes, csv_dtypes, csv_formats = _aligned_input_metadata(row)
        if tc_input_count is not None:
            csv_shapes = csv_shapes[:tc_input_count]
            csv_dtypes = csv_dtypes[:tc_input_count]
            csv_formats = csv_formats[:tc_input_count]
        if not csv_shapes:
            return None, "input_shapes_missing"
        if len(csv_dtypes) < len(csv_shapes):
            return None, "input_dtypes_missing"
        if len(csv_formats) < len(csv_shapes):
            return None, "input_formats_missing"

        logical_shapes = [self._logical_csv_shape(tuple(shape), csv_formats[i]) for i, shape in enumerate(csv_shapes)]
        logical_shapes = [tuple(_strip_batch_dim(shape)) for shape in logical_shapes]
        if not logical_shapes[0]:
            return None, "input_shape_empty"
        output_shapes = _parse_shape_str(str(row.get("Output Shapes", "")))
        output_shapes = [tuple(shape) for shape in output_shapes]
        axes_and_extra_regime, reason = self._generic_compute_axes_and_regime_with_reason(
            kernel_type,
            logical_shapes,
            output_shapes,
            policy_kernel_type,
        )
        if axes_and_extra_regime is None:
            return None, reason or "generic_compute_axis_unextractable"
        axes, extra_regime = axes_and_extra_regime
        latency, latency_meta = self._candidate_latency(row, policy_kernel_type or kernel_type, latency_col)
        if latency is None:
            return None, str(latency_meta["latency_rejected_reason"])

        input_count = len(logical_shapes)
        dtype_key = tuple(self._dtype_key(kernel_type, dtype) for dtype in csv_dtypes[:input_count])
        regime_key = make_regime_key(
            [
                ("kernel_type", kernel_type),
                ("input_count", input_count),
                ("input_dtypes", dtype_key),
                *extra_regime,
            ]
        )
        return CandidatePoint(
            kernel_type=kernel_type,
            axes=axes,
            latency_us=latency,
            regime_key=regime_key,
            input_shapes=logical_shapes,
            input_dtypes=csv_dtypes[:input_count],
            input_formats=csv_formats[:input_count],
            row_index=row_index,
            row_meta={**latency_meta},
        ), None

    def _get_generic_compute_index(
        self,
        kernel_type: str,
        tc_input_count: Optional[int],
        policy_kernel_type: Optional[str] = None,
    ) -> Optional[CandidateIndex]:
        df = self.base._load_csv(kernel_type)
        if df is None:
            return None
        effective_policy_kernel_type = policy_kernel_type or kernel_type
        cache_key = (
            "generic_compute",
            kernel_type,
            effective_policy_kernel_type,
            tc_input_count,
            self._dataframe_fingerprint(df),
            self._policy_hash,
        )
        if cache_key in self._compute_index_cache:
            return self._compute_index_cache[cache_key]
        latency_col = self.base._latency_col(df)
        index, rejected_reasons = self._build_candidate_index(
            df,
            lambda row, row_index: self._candidate_from_generic_compute_row_with_reason(
                row,
                kernel_type,
                latency_col,
                row_index,
                tc_input_count,
                policy_kernel_type,
            ),
        )
        self._compute_index_diagnostics[kernel_type] = {
            "csv_rows": len(df),
            "usable_points": len(index.points),
            "rejected_reasons": rejected_reasons,
        }
        self._compute_index_cache[cache_key] = index
        return index

    def _interpolate_generic_compute_target(
        self,
        target: InterpolationTarget,
        tc_input_count: Optional[int],
        *,
        fallback_from: str,
        interpolation_path: str,
        policy_kernel_type: Optional[str] = None,
    ) -> Optional[QueryResult]:
        index = self._get_generic_compute_index(target.kernel_type, tc_input_count, policy_kernel_type)
        if index is None:
            self._record_miss(
                "compute_csv_not_found",
                kernel_type=target.kernel_type,
                interpolation_path=interpolation_path,
            )
            return None
        candidate_groups = index.candidate_groups_matching(target.regime_key)
        if not candidate_groups:
            self._record_miss(
                "regime_key_unmatched",
                kernel_type=target.kernel_type,
                interpolation_path=interpolation_path,
                target_axes=target.axes,
                target_regime_key=dict(target.regime_key),
                index_diagnostics=self._compute_index_diagnostics.get(target.kernel_type, {}),
            )
            return None
        attempts: list[dict[str, Any]] = []
        override = self._kernel_overrides.get(target.kernel_type, {})
        for candidate_group in candidate_groups:
            for latency_column_group, candidate_subset in self._latency_column_pure_candidate_group_attempts(
                candidate_group
            ):
                result = candidate_subset.interpolate(
                    target.axes,
                    self._generic_compute_axis_groups(target.kernel_type, policy_kernel_type),
                    fallback_from=fallback_from,
                    max_interpolation_dim=override.get("max_interpolation_dim"),
                    extra_details={
                        "kernel_type": target.kernel_type,
                        "query_mode": target.query_mode,
                        "interpolation_path": interpolation_path,
                        "latency_column_group": latency_column_group,
                    },
                )
                if result is None:
                    attempts.append(
                        {
                            "regime_key": dict(candidate_subset.regime_key),
                            "latency_column_group": latency_column_group,
                            "diagnostics": candidate_subset.last_diagnostics,
                        }
                    )
                    continue
                return self._query_result_from_interpolation(target, result)
        self._record_miss(
            self._candidate_failure_reason(
                "candidate_group_failed", attempts[-1].get("diagnostics") if attempts else {}
            ),
            kernel_type=target.kernel_type,
            interpolation_path=interpolation_path,
            attempts=attempts,
            target_axes=target.axes,
        )
        return None

    @staticmethod
    def _compute_candidate_group_rank(candidate_group: CandidateGroup) -> tuple[int, int]:
        fields = dict(candidate_group.regime_key)
        input_formats = fields.get("input_formats")
        n_pts = candidate_group.point_count if hasattr(candidate_group, "point_count") else len(candidate_group.points)
        if isinstance(input_formats, tuple) and input_formats and all(fmt == "ND" for fmt in input_formats):
            return 0, -n_pts
        return 1, -n_pts

    @staticmethod
    def _candidate_latency_column_selection(point: CandidatePoint) -> Optional[str]:
        value = point.row_meta.get("latency_column_selection")
        if value in {_LATENCY_COLUMN_PREFERRED, _LATENCY_COLUMN_ALTERNATE}:
            return str(value)
        return None

    @classmethod
    def _latency_column_pure_candidate_group_attempts(
        cls, candidate_group: CandidateGroup
    ) -> list[tuple[str, CandidateGroup]]:
        derived_cache = getattr(candidate_group, "_derived_cache", None)
        if derived_cache is not None and "latency_column_attempts" in derived_cache:
            return list(derived_cache["latency_column_attempts"])

        preferred_column_points: list[CandidatePoint] = []
        alternate_column_points: list[CandidatePoint] = []
        unlabeled_points: list[CandidatePoint] = []
        for point in candidate_group.points:
            selection = cls._candidate_latency_column_selection(point)
            if selection == _LATENCY_COLUMN_PREFERRED:
                preferred_column_points.append(point)
            elif selection == _LATENCY_COLUMN_ALTERNATE:
                alternate_column_points.append(point)
            else:
                unlabeled_points.append(point)

        if not preferred_column_points and not alternate_column_points:
            if derived_cache is not None:
                derived_cache["latency_column_attempts"] = (("all", candidate_group),)
            return [("all", candidate_group)]

        attempts: list[tuple[str, CandidateGroup]] = []
        for label, points in (
            ("preferred_column_only", preferred_column_points),
            ("alternate_column_only", alternate_column_points),
            ("unlabeled_only", unlabeled_points),
        ):
            if points:
                attempts.append((label, CandidateGroup(candidate_group.regime_key, points)))
        if derived_cache is not None:
            derived_cache["latency_column_attempts"] = tuple(attempts)
        return attempts

    def _interpolate_compute_target(
        self,
        target: InterpolationTarget,
        tc_input_count: Optional[int],
        *,
        fallback_from: str,
        interpolation_path: str,
        compute_subcategory: Optional[str] = None,
        prefer_same_group: bool = False,
    ) -> Optional[QueryResult]:
        include_output_signature = compute_subcategory == _QUANTIZED_MATMUL_SUBCATEGORY
        if include_output_signature:
            index = self._get_compute_index(
                target.kernel_type,
                tc_input_count,
                include_output_signature=True,
            )
        else:
            index = self._get_compute_index(target.kernel_type, tc_input_count)
        if index is None:
            self._record_miss(
                "compute_csv_not_found",
                kernel_type=target.kernel_type,
                interpolation_path=interpolation_path,
            )
            return None
        allow_extra_fields = {"output_count", "output_dtypes", "output_formats"}
        # op_mapping marks ops whose per-call group count is routing semantics
        # (not a shape axis) with prefer_same_group; combined with
        # ignore_batch_dims the target regime omits batch_dims, so candidate
        # ordering prefers the queried weight footprint.
        prefer_same_group = prefer_same_group and "batch_dims" not in dict(target.regime_key)
        if prefer_same_group:
            allow_extra_fields.add("batch_dims")
        if compute_subcategory != _QUANTIZED_MATMUL_SUBCATEGORY:
            allow_extra_fields.add("input_formats")
        candidate_groups = index.candidate_groups_matching(target.regime_key, allow_extra_fields=allow_extra_fields)
        if not candidate_groups:
            self._record_miss(
                "regime_key_unmatched",
                kernel_type=target.kernel_type,
                interpolation_path=interpolation_path,
                target_axes=target.axes,
                target_regime_key=dict(target.regime_key),
                index_diagnostics=self._compute_index_diagnostics.get(
                    (target.kernel_type, include_output_signature),
                    {},
                ),
            )
            return None
        attempts: list[dict[str, Any]] = []
        override = self._kernel_overrides.get(target.kernel_type, {})
        ordered_groups = sorted(candidate_groups, key=self._compute_candidate_group_rank)
        if prefer_same_group:
            # Prefer the queried weight footprint while preserving the existing
            # format and coverage order within each tier.
            target_batch_dims = tuple(shape[:-2] for shape in target.tc_shapes[:2])
            ordered_groups.sort(key=lambda group: dict(group.regime_key).get("batch_dims") != target_batch_dims)
        for candidate_group in ordered_groups:
            for latency_column_group, candidate_subset in self._latency_column_pure_candidate_group_attempts(
                candidate_group
            ):
                result = candidate_subset.interpolate(
                    target.axes,
                    _COMPUTE_AXIS_GROUPS,
                    fallback_from=fallback_from,
                    max_interpolation_dim=override.get("max_interpolation_dim"),
                    extra_details={
                        "kernel_type": target.kernel_type,
                        "query_mode": target.query_mode,
                        "interpolation_path": interpolation_path,
                        "latency_column_group": latency_column_group,
                        **({"compute_subcategory": compute_subcategory} if compute_subcategory is not None else {}),
                    },
                )
                if result is None:
                    attempts.append(
                        {
                            "regime_key": dict(candidate_subset.regime_key),
                            "latency_column_group": latency_column_group,
                            "diagnostics": candidate_subset.last_diagnostics,
                        }
                    )
                    continue
                logger.debug(
                    "INTERPOLATED compute op=%s kernel=%s dim=%d axes=%s method=%s confidence=%.2f",
                    target.func_name,
                    target.kernel_type,
                    result.interpolation_dim,
                    ",".join(result.axes),
                    result.method,
                    result.confidence,
                )
                if compute_subcategory is not None:
                    result.details["interpolation_path"] = f"{compute_subcategory}_{result.interpolation_dim}d"
                return self._query_result_from_interpolation(target, result)

        self._record_miss(
            self._candidate_failure_reason(
                "candidate_group_failed", attempts[-1].get("diagnostics") if attempts else {}
            ),
            kernel_type=target.kernel_type,
            interpolation_path=interpolation_path,
            attempts=attempts,
            target_axes=target.axes,
        )
        return None

    def _interpolate_compute_multidim(
        self,
        op_invoke_info: "OpInvokeInfo",
        mapping: dict,
        *,
        fallback_from: str = "exact_miss",
    ) -> Optional[QueryResult]:
        kernel_type = mapping.get("kernel_type")
        if not kernel_type:
            return None
        kernel_types = [kernel_type]
        for alt in mapping.get("alternate_kernel_types", []):
            if alt not in kernel_types:
                kernel_types.append(alt)

        tc_input_count = mapping.get("tc_input_count")
        compute_subcategory = self._compute_subcategory(mapping)
        if compute_subcategory != _QUANTIZED_MATMUL_SUBCATEGORY:
            compute_subcategory = None
        attempts: list[dict[str, Any]] = []
        for kt in kernel_types:
            target = self._build_compute_target(op_invoke_info, mapping, kt)
            if target is None:
                attempts.append({"kernel_type": kt, "status": "target_unavailable"})
                continue
            result = self._interpolate_compute_target(
                target,
                tc_input_count,
                fallback_from=fallback_from,
                interpolation_path=compute_subcategory or "multidim",
                compute_subcategory=compute_subcategory,
                prefer_same_group=bool(mapping.get("prefer_same_group")),
            )
            if result is not None:
                return result
            attempts.append(
                {
                    "kernel_type": kt,
                    "status": self.last_miss_reason or "candidate_group_failed",
                    "miss_details": self.last_miss_details,
                }
            )
        self._record_miss(
            "compute_multidim_interpolation_failed",
            attempted_kernel_types=kernel_types,
            attempts=attempts,
        )
        return None

    # ---- MoE / DispatchFFNCombine interpolation ----

    def _candidate_from_moe_fused_row(
        self,
        row: Any,
        kernel_type: str,
        latency_col: str,
        row_index: int,
    ) -> tuple[Optional[CandidatePoint], Optional[str]]:
        csv_shapes = _parse_shape_str(str(row.get("Input Shapes", "")), preserve_empty_slots=False)
        csv_dtypes = _parse_str_list(str(row.get("Input Data Types", "")))
        csv_formats = _parse_str_list(str(row.get("Input Formats", "")))
        if not csv_shapes:
            return None, "input_shapes_missing"
        if not csv_dtypes:
            return None, "input_dtypes_missing"
        if not csv_formats:
            return None, "input_formats_missing"
        if len(csv_shapes) != len(csv_dtypes) or len(csv_shapes) != len(csv_formats):
            return None, "moe_physical_signature_incomplete"
        if len(csv_shapes) != 7:
            return None, "moe_physical_signature_incomplete"
        input_dtype_signature = tuple(csv_dtypes)

        logical_shapes = [tuple(shape) for shape in csv_shapes]
        gmm1_weight_shape = logical_shapes[1]
        gmm2_weight_shape = logical_shapes[2]
        if len(gmm1_weight_shape) < 3 or len(gmm2_weight_shape) < 3:
            return None, "moe_weight_shapes_unextractable"
        first_format = csv_formats[0]
        first_shape = self._logical_csv_shape(tuple(csv_shapes[0]), first_format)
        logical_shapes[0] = first_shape
        shape_info = self._moe_fused_activation_shape_info(first_shape)
        if shape_info is None:
            return None, "token_axis_unextractable"
        tokens, hidden, leading_dims = shape_info

        latency, latency_meta = self._candidate_latency(row, kernel_type, latency_col)
        if latency is None:
            return None, str(latency_meta["latency_rejected_reason"])

        has_ep_size = hasattr(row, "index") and "EP Size" in row.index
        ep_size = _to_int_cell(row.get("EP Size")) if has_ep_size and hasattr(row, "get") else None
        if not has_ep_size or ep_size is None:
            return None, "ep_size_missing"
        if ep_size <= 0:
            return None, "ep_size_invalid"
        topk = self._moe_fused_topk(
            logical_shapes,
            tokens=tokens,
            input_dtypes=csv_dtypes,
        )
        if topk is None:
            return None, "topk_unextractable"
        axes = {"tokens": float(tokens)}
        regime_fields: list[tuple[str, Any]] = [
            ("kernel_type", kernel_type),
            ("activation_dtype", self._dtype_key(kernel_type, csv_dtypes[0])),
            ("activation_format", first_format),
            ("input_dtype_signature", input_dtype_signature),
            ("gmm1_weight_shape", gmm1_weight_shape),
            ("gmm2_weight_shape", gmm2_weight_shape),
            ("hidden", hidden),
            ("topk", topk),
            ("ep_size", ep_size),
        ]

        return CandidatePoint(
            kernel_type=kernel_type,
            axes=axes,
            latency_us=latency,
            regime_key=make_regime_key(regime_fields),
            input_shapes=logical_shapes,
            input_dtypes=csv_dtypes,
            input_formats=csv_formats,
            row_index=row_index,
            row_meta={
                "tokens": tokens,
                "hidden": hidden,
                "leading_dims": leading_dims,
                "ep_size": ep_size,
                "input_dtype_signature": input_dtype_signature,
                "input_format_signature": tuple(csv_formats),
                "gmm1_weight_shape": gmm1_weight_shape,
                "gmm2_weight_shape": gmm2_weight_shape,
                "moe_axes": dict(axes),
                **latency_meta,
            },
        ), None

    def _get_moe_fused_index(self, kernel_type: str) -> tuple[Optional[CandidateIndex], dict[str, int]]:
        df = self.base._load_csv(kernel_type)
        if df is None:
            return None, {}
        cache_key = (
            "moe_fused",
            kernel_type,
            self._dataframe_fingerprint(df),
            self._policy_hash,
        )
        if cache_key in self._moe_fused_index_cache:
            return self._moe_fused_index_cache[cache_key]

        latency_col = self.base._latency_col(df)
        rejected_reasons: dict[str, int] = {}
        if "EP Size" not in df.columns:
            rejected_reasons["ep_size_missing"] = len(df)
            index = CandidateIndex([])
            self._moe_fused_index_cache[cache_key] = (index, rejected_reasons)
            return index, rejected_reasons
        index, rejected_reasons = self._build_candidate_index(
            df,
            lambda row, row_index: self._candidate_from_moe_fused_row(row, kernel_type, latency_col, row_index),
        )
        self._moe_fused_index_cache[cache_key] = (index, rejected_reasons)
        return index, rejected_reasons

    def _build_moe_fused_target(self, op_invoke_info: "OpInvokeInfo", mapping: dict) -> Optional[InterpolationTarget]:
        kernel_type = mapping.get("kernel_type")
        if not kernel_type:
            return None
        projected_inputs = _project_dispatch_ffn_combine_inputs(op_invoke_info)
        if projected_inputs is None:
            return None

        projected_shapes = [tuple(int(dim) for dim in shape) for shape, _dtype in projected_inputs]
        first_shape, first_dtype = projected_inputs[0]
        shape_info = self._moe_fused_activation_shape_info(tuple(first_shape))
        if shape_info is None:
            return None
        tokens, hidden, _leading_dims = shape_info
        dtype_str = DTYPE_MAP.get(first_dtype, str(first_dtype))
        input_dtype_signature = tuple(DTYPE_MAP.get(dtype, str(dtype)) for _shape, dtype in projected_inputs)
        gmm1_weight_shape = projected_shapes[1]
        gmm2_weight_shape = projected_shapes[2]

        regime_fields: list[tuple[str, Any]] = [
            ("kernel_type", kernel_type),
            ("activation_dtype", self._dtype_key(kernel_type, dtype_str)),
            ("activation_format", "ND"),
            ("input_dtype_signature", input_dtype_signature),
            ("gmm1_weight_shape", gmm1_weight_shape),
            ("gmm2_weight_shape", gmm2_weight_shape),
            ("hidden", hidden),
        ]
        if self.base.ep_size is None:
            return None
        regime_fields.append(("ep_size", int(self.base.ep_size)))

        topk = self._moe_fused_topk(
            projected_shapes,
            tokens=tokens,
            input_dtypes=list(input_dtype_signature),
        )
        if topk is None:
            return None
        regime_fields.append(("topk", topk))
        return InterpolationTarget(
            func_name=_normalize_func_name(op_invoke_info.func),
            kernel_type=kernel_type,
            axes={"tokens": float(tokens)},
            regime_key=make_regime_key(regime_fields),
            tc_shapes=projected_shapes,
            input_dtypes=[dtype_str],
            query_mode="moe_fused",
        )

    def _interpolate_moe_fused(
        self,
        op_invoke_info: "OpInvokeInfo",
        mapping: dict,
        *,
        fallback_from: str = "exact_miss",
    ) -> Optional[QueryResult]:
        kernel_type = mapping.get("kernel_type")
        if not kernel_type:
            return None
        override = self._kernel_overrides.get(kernel_type, {})
        if self.base.ep_size is None:
            self._record_miss("ep_size_not_configured", kernel_type=kernel_type, query_mode="moe_fused")
            return None

        index, rejected_reasons = self._get_moe_fused_index(kernel_type)
        if index is None:
            self._record_miss("csv_not_found", kernel_type=kernel_type, query_mode="moe_fused")
            return None
        target = self._build_moe_fused_target(op_invoke_info, mapping)
        if target is None:
            self._record_miss("moe_fused_target_unextractable", kernel_type=kernel_type)
            return None

        target_regime = dict(target.regime_key)
        candidate_groups = index.candidate_groups_matching(target.regime_key)
        attempts: list[dict[str, Any]] = []
        if not candidate_groups:
            attempts.append({"status": "regime_key_unmatched", "target_regime": dict(target.regime_key)})
        for candidate_group in candidate_groups:
            for latency_column_group, candidate_subset in self._latency_column_pure_candidate_group_attempts(
                candidate_group
            ):
                result = candidate_subset.interpolate(
                    target.axes,
                    _MOE_FUSED_AXIS_GROUPS,
                    max_interpolation_dim=override.get("max_interpolation_dim"),
                    fallback_from=fallback_from,
                    extra_details={
                        "kernel_type": target.kernel_type,
                        "query_mode": "moe_fused",
                        "interpolation_path": "moe_fused_1d",
                        "latency_column_group": latency_column_group,
                        "ep_size": self.base.ep_size,
                        "input_dtype_signature": target_regime.get("input_dtype_signature"),
                        "target_moe_axes": dict(target.axes),
                        "rejected_reasons": rejected_reasons,
                    },
                )
                if result is None:
                    attempts.append(
                        {
                            "status": "candidate_group_failed",
                            "regime_key": dict(candidate_subset.regime_key),
                            "latency_column_group": latency_column_group,
                            "diagnostics": candidate_subset.last_diagnostics,
                        }
                    )
                    continue
                return self._query_result_from_interpolation(target, result)

        self._record_miss(
            self._candidate_failure_reason(
                "moe_fused_interpolation_failed", attempts[-1].get("diagnostics") if attempts else {}
            ),
            kernel_type=kernel_type,
            query_mode="moe_fused",
            candidate_count=len(index.points),
            rejected_reasons=rejected_reasons,
            attempts=attempts,
            target_axes=target.axes,
        )
        return None

    def _candidate_from_attention_row(
        self,
        row: Any,
        kernel_type: str,
        latency_col: str,
        row_index: int,
        avg_seq_col: str,
        *,
        has_sparse_col: bool,
        has_kv_heads_col: bool,
        has_layout_col: bool,
        has_quant_col: bool,
    ) -> Optional[CandidatePoint]:
        seq_value = _to_finite_float_cell(row.get(avg_seq_col))
        if seq_value is None or seq_value < 0:
            return None

        input_shapes = _parse_shape_str(str(row.get("Input Shapes", "")), preserve_empty_slots=False)
        q_raw = input_shapes[0] if input_shapes else None
        if q_raw is None:
            return None
        csv_head_dim = input_shapes[1][-1] if len(input_shapes) > 1 and input_shapes[1] else q_raw[-1]
        q_3d = _normalize_fia_q_shape(q_raw, csv_head_dim)
        if q_3d is None:
            return None

        csv_dtypes = _parse_str_list(str(row.get("Input Data Types", "")))
        if not csv_dtypes:
            return None

        latency, latency_meta = self._candidate_latency(row, kernel_type, latency_col)
        if latency is None:
            return None

        axes = {
            "q_tokens": float(q_3d[0]),
            "seq": float(seq_value),
            "heads": float(q_3d[1]),
            "head_dim": float(q_3d[2]),
        }
        if "Runtime batch_size" in row.index:
            batch_value = _to_int_cell(row.get("Runtime batch_size"))
        elif len(q_raw) == 4 and q_raw[2] == 1:
            batch_value = int(q_raw[0])
        else:
            batch_value = None
        if batch_value is not None:
            axes["batch"] = float(batch_value)

        key_fields: list[tuple[str, Any]] = [
            ("kernel_type", kernel_type),
            ("dtype", csv_dtypes[0]),
        ]
        sparse_value = _to_int_cell(row.get("Runtime sparse_mode")) if has_sparse_col else None
        kv_heads_value = _to_int_cell(row.get("Runtime num_key_value_heads")) if has_kv_heads_col else None
        if has_sparse_col:
            key_fields.append(("sparse_mode", sparse_value if sparse_value is not None else _UNKNOWN_SPARSE_MODE))
        if has_kv_heads_col:
            key_fields.append(("kv_heads", kv_heads_value if kv_heads_value is not None else _UNKNOWN_KV_HEADS))
        if has_layout_col:
            layout_value = _optional_str_cell(row.get("Runtime input_layout"))
            if layout_value is not None:
                key_fields.append(("input_layout", layout_value))
        if has_quant_col:
            quant_value = _optional_str_cell(row.get("Runtime quant_mode"))
            if quant_value is not None:
                key_fields.append(("quant_mode", quant_value))

        return CandidatePoint(
            kernel_type=kernel_type,
            axes=axes,
            latency_us=latency,
            regime_key=make_regime_key(key_fields),
            input_shapes=[q_3d],
            input_dtypes=[csv_dtypes[0]],
            row_index=row_index,
            row_meta={
                "q_shape_3d": q_3d,
                "sparse_mode": sparse_value,
                "kv_heads": kv_heads_value,
                **latency_meta,
            },
        )

    def _get_attention_index(self, kernel_type: str) -> Optional[CandidateIndex]:
        df = self.base._load_csv(kernel_type)
        if df is None:
            return None
        cache_key = (kernel_type, self._dataframe_fingerprint(df), self._policy_hash)
        if cache_key in self._attention_index_cache:
            return self._attention_index_cache[cache_key]
        if "Runtime avg_seq_len" in df.columns:
            avg_seq_col = "Runtime avg_seq_len"
        elif "avg_seq_len" in df.columns:
            avg_seq_col = "avg_seq_len"
        else:
            return None
        if "Input Shapes" not in df.columns:
            return None

        latency_col = self.base._latency_col(df)
        has_sparse_col = "Runtime sparse_mode" in df.columns
        has_kv_heads_col = "Runtime num_key_value_heads" in df.columns
        has_layout_col = "Runtime input_layout" in df.columns
        has_quant_col = "Runtime quant_mode" in df.columns
        self._attention_index_diagnostics[kernel_type] = {
            "csv_rows": len(df),
            "has_sparse_col": has_sparse_col,
            "has_kv_heads_col": has_kv_heads_col,
            "has_layout_col": has_layout_col,
            "has_quant_col": has_quant_col,
        }
        points = []
        for row_index, row in _iter_dataframe_rows(df):
            point = self._candidate_from_attention_row(
                row,
                kernel_type,
                latency_col,
                row_index,
                avg_seq_col,
                has_sparse_col=has_sparse_col,
                has_kv_heads_col=has_kv_heads_col,
                has_layout_col=has_layout_col,
                has_quant_col=has_quant_col,
            )
            if point is not None:
                points.append(point)
        self._attention_index_diagnostics[kernel_type]["usable_points"] = len(points)
        index = CandidateIndex(points)
        self._attention_index_cache[cache_key] = index
        return index

    def _build_attention_target(
        self,
        op_invoke_info: "OpInvokeInfo",
        mapping: dict,
        kernel_type: str,
        *,
        include_batch_axis: bool = False,
    ) -> Optional[InterpolationTarget]:
        args = op_invoke_info.args
        if len(args) < 7:
            return None

        query = args[0]
        key = args[1]
        seq_lens = args[6]
        query_lens = args[7] if len(args) > 7 else None
        if not isinstance(query, torch.Tensor) or not isinstance(seq_lens, torch.Tensor):
            return None

        head_dim = key.shape[-1] if isinstance(key, torch.Tensor) and key.ndim >= 1 else 0
        q_3d = _normalize_fia_q_shape(tuple(query.shape), head_dim)
        if q_3d is None:
            return None
        try:
            avg_seq_len = float(seq_lens.float().mean().item())
        except Exception:
            return None
        if not math.isfinite(avg_seq_len) or avg_seq_len < 0:
            return None

        dtype_str = DTYPE_MAP.get(query.dtype)
        if dtype_str is None:
            return None

        axes = {
            "q_tokens": float(q_3d[0]),
            "seq": float(avg_seq_len),
            "heads": float(q_3d[1]),
            "head_dim": float(q_3d[2]),
        }
        batch_axis = None
        if query.ndim == 4:
            batch_axis = float(query.shape[0])
        elif seq_lens.ndim > 0:
            batch_axis = float(seq_lens.numel())
        if include_batch_axis and batch_axis is not None:
            axes["batch"] = batch_axis

        input_layout = _infer_attention_input_layout(tuple(query.shape), head_dim)
        sparse_mode = _infer_attention_sparse_mode(query_lens, input_layout)
        if sparse_mode is None:
            self._record_miss(
                "attention_sparse_mode_unknown",
                kernel_type=kernel_type,
                query_shape=tuple(query.shape),
                input_layout=input_layout,
            )
            return None
        kv_heads = _attention_kv_heads_from_key(key, input_layout)
        quant_mode = _explicit_attention_quant_mode(
            op_invoke_info,
            mapping,
            self._kernel_overrides.get(kernel_type, {}).get("quant_mode"),
        )

        key_fields: list[tuple[str, Any]] = [
            ("kernel_type", kernel_type),
            ("dtype", dtype_str),
            ("sparse_mode", sparse_mode),
            ("kv_heads", int(kv_heads) if kv_heads is not None else _UNKNOWN_KV_HEADS),
        ]
        if input_layout is not None:
            key_fields.append(("input_layout", input_layout))
        if quant_mode is not None:
            key_fields.append(("quant_mode", quant_mode))

        return InterpolationTarget(
            func_name=_normalize_func_name(op_invoke_info.func),
            kernel_type=kernel_type,
            axes=axes,
            regime_key=make_regime_key(key_fields),
            tc_shapes=[tuple(arg.shape) for arg in args if isinstance(arg, torch.Tensor)],
            input_dtypes=[dtype_str],
            query_mode="attention_special",
            metadata={"batch_axis": batch_axis} if batch_axis is not None else {},
        )

    def _build_attention_target_from_params(
        self,
        kernel_type: str,
        params: Dict[str, Any],
        dtype_str: str,
        *,
        func_name: Optional[str] = None,
    ) -> Optional[InterpolationTarget]:
        q_shape_3d = params.get("q_shape_3d")
        avg_seq_len = params.get("avg_seq_len")
        if q_shape_3d is None or avg_seq_len is None:
            return None
        q_shape_3d = tuple(q_shape_3d)
        if len(q_shape_3d) < 3:
            return None

        axes = {
            "q_tokens": float(q_shape_3d[0]),
            "seq": float(avg_seq_len),
            "heads": float(q_shape_3d[1]),
            "head_dim": float(q_shape_3d[2]),
        }
        if params.get("batch_size") is not None:
            axes["batch"] = float(params["batch_size"])

        key_fields: list[tuple[str, Any]] = [
            ("kernel_type", kernel_type),
            ("dtype", dtype_str),
        ]
        if params.get("sparse_mode") is not None:
            key_fields.append(("sparse_mode", int(params["sparse_mode"])))
        if params.get("num_kv_heads") is not None:
            key_fields.append(("kv_heads", int(params["num_kv_heads"])))
        input_layout = self._attention_input_layout_from_params(params)
        if input_layout is not None:
            key_fields.append(("input_layout", input_layout))
        if params.get("quant_mode") is not None:
            key_fields.append(("quant_mode", str(params["quant_mode"])))

        return InterpolationTarget(
            func_name=func_name or kernel_type,
            kernel_type=kernel_type,
            axes=axes,
            regime_key=make_regime_key(key_fields),
            tc_shapes=[q_shape_3d],
            input_dtypes=[dtype_str],
            query_mode="attention_special",
            metadata={"batch_axis": float(params["batch_size"])} if params.get("batch_size") is not None else {},
        )

    def _attention_quant_unknown_details(self, kernel_type: str, target: InterpolationTarget) -> dict[str, Any]:
        target_quant_mode = dict(target.regime_key).get("quant_mode")
        if target_quant_mode is None:
            return {}
        df = self.base._load_csv(kernel_type)
        if df is not None and "Runtime quant_mode" not in df.columns:
            return {
                "quant_mode_unknown_in_csv": True,
                "target_quant_mode": target_quant_mode,
            }
        return {}

    def _attention_csv_has_quant_column(self, kernel_type: str) -> bool:
        df = self.base._load_csv(kernel_type)
        return df is not None and "Runtime quant_mode" in df.columns

    def _attention_matching_fields(self, kernel_type: str, target: InterpolationTarget) -> tuple[set[str], set[str]]:
        target_fields = dict(target.regime_key)
        required_fields = {"sparse_mode", "kv_heads"}
        allow_extra_fields: set[str] = set()
        if "input_layout" in target_fields:
            required_fields.add("input_layout")
        if "quant_mode" in target_fields and self._attention_csv_has_quant_column(kernel_type):
            required_fields.add("quant_mode")
        return required_fields, allow_extra_fields

    @staticmethod
    def _attention_target_batch_axis(target: InterpolationTarget) -> Optional[float]:
        batch_axis = target.axes.get("batch")
        if batch_axis is not None:
            return float(batch_axis)
        metadata_batch = target.metadata.get("batch_axis")
        if metadata_batch is not None:
            return float(metadata_batch)
        return None

    @staticmethod
    def _attention_q_tokens_match(candidate_value: float, target_value: float) -> bool:
        candidate = int(candidate_value)
        target = int(target_value)
        return candidate == target or _is_block_padded(candidate, target) or _is_block_padded(target, candidate)

    @staticmethod
    def _fia_contiguous_prefill_workload(row: Any) -> Optional[dict[str, Any]]:
        """Recover a full-Prefill workload from one contiguous FIA row.

        TND ``actual_seq_lengths*`` values are cumulative offsets.  Treating
        them as independent request lengths makes ``avg_seq_len`` look close
        while hiding a different scheduler partition.  Recover the request
        lengths first so the comparison can use actual attention work.
        """

        try:
            input_shapes = _parse_shape_str(str(row.get("Input Shapes", "")))
        except (TypeError, ValueError):
            return None
        if len(input_shapes) < 3:
            return None
        q_shape, key_shape, value_shape = input_shapes[:3]
        if len(q_shape) != 3 or len(key_shape) != 3 or len(value_shape) != 3:
            return None
        if any(int(dim) <= 0 for shape in (q_shape, key_shape, value_shape) for dim in shape):
            return None
        if key_shape != value_shape or key_shape[0] != q_shape[0]:
            return None
        if len(input_shapes) > _FIA_BLOCK_TABLE_INPUT_INDEX and input_shapes[_FIA_BLOCK_TABLE_INPUT_INDEX]:
            return None
        if _optional_str_cell(row.get("Runtime block_table_shape")) is not None:
            return None
        cache_mode = _optional_str_cell(row.get("Runtime kv_cache_mode"))
        if cache_mode not in (None, "contiguous"):
            return None
        runtime_phase = _optional_str_cell(row.get("Runtime phase"))
        if runtime_phase is not None and runtime_phase.lower() != "prefill":
            return None

        q_tokens = int(q_shape[0])
        query_offsets = InterpolatingDataSource._runtime_int_values(row.get("Runtime actual_seq_lengths_values"))
        kv_offsets = InterpolatingDataSource._runtime_int_values(row.get("Runtime actual_seq_lengths_kv_values"))
        if query_offsets is None or kv_offsets is None:
            return None
        query_lengths = InterpolatingDataSource._query_lengths_from_cumulative(q_tokens, query_offsets)
        kv_lengths = InterpolatingDataSource._query_lengths_from_cumulative(int(key_shape[0]), kv_offsets)
        if query_lengths is None or kv_lengths is None:
            return None
        if any(value <= 0 for value in (*query_lengths, *kv_lengths)):
            return None
        workload = InterpolatingDataSource._attention_runtime_workload(
            q_tokens=q_tokens,
            query_lengths=query_lengths,
            kv_lengths=kv_lengths,
        )
        if workload is None or workload["phase"] != "prefill":
            return None
        return {
            **workload,
            "q_shape": q_shape,
            "key_shape": key_shape,
            "query_lengths": query_lengths,
            "kv_lengths": kv_lengths,
        }

    def _fia_row_workload(
        self,
        kernel_type: str,
        dataframe_fingerprint: str,
        row_index: int,
        row: Any,
    ) -> Optional[dict[str, Any]]:
        """Cache parsed FIA row workloads for repeated layer queries."""

        cache_key = (kernel_type, dataframe_fingerprint, row_index)
        if cache_key not in self._fia_row_workload_cache:
            self._fia_row_workload_cache[cache_key] = self._fia_contiguous_prefill_workload(row)
        return self._fia_row_workload_cache[cache_key]

    def _interpolate_fia_full_prefill_projection(
        self,
        op_invoke_info: "OpInvokeInfo",
        mapping: dict,
        *,
        fallback_from: str,
    ) -> tuple[Optional[QueryResult], bool]:
        """Project scheduler-equivalent full Prefill onto a measured FIA row.

        TensorCast represents KV through a block table, while vLLM may launch
        the full-Prefill FIA kernel with contiguous TND K/V.  A service batch
        can also split the same total Q tokens across requests.  Such rows are
        safe only as a bounded proxy: exact lookup remains strict, and this
        path reports INTERPOLATED after comparing the true attention work
        ``sum(query_len * kv_len)``.
        """

        kernel_type = mapping.get("kernel_type")
        if kernel_type != "FusedInferAttentionScore":
            return None, False
        args = op_invoke_info.args
        if len(args) < 8:
            return None, False
        query, key, value = args[:3]
        if not all(isinstance(tensor, torch.Tensor) for tensor in (query, key, value)):
            return None, False
        if key.shape != value.shape or query.dtype != key.dtype or key.dtype != value.dtype:
            return None, False
        head_dim = int(key.shape[-1]) if key.ndim >= 1 else 0
        q_shape = _normalize_fia_q_shape(tuple(query.shape), head_dim)
        dtype_str = DTYPE_MAP.get(query.dtype)
        if q_shape is None or dtype_str is None:
            return None, False

        kv_lengths = self._runtime_int_values(args[6])
        query_lengths = self._runtime_int_values(args[7]) or kv_lengths
        if query_lengths is None or kv_lengths is None:
            return None, False
        if any(value <= 0 for value in (*query_lengths, *kv_lengths)):
            return None, False
        target_workload = self._attention_runtime_workload(
            q_tokens=int(q_shape[0]),
            query_lengths=query_lengths,
            kv_lengths=kv_lengths,
        )
        if target_workload is None or target_workload["phase"] != "prefill":
            return None, False
        explicit_phase = _resolve_batch_phase(op_invoke_info, len(query_lengths))
        if explicit_phase not in (None, "prefill"):
            return None, False

        input_layout = _infer_attention_input_layout(tuple(query.shape), head_dim)
        sparse_mode = _infer_attention_sparse_mode(args[7], input_layout)
        kv_heads = _attention_kv_heads_from_key(key, input_layout)
        block_size = int(key.shape[1]) if key.ndim == 4 else None
        if input_layout != "TND" or sparse_mode is None or kv_heads is None or block_size is None or block_size <= 0:
            return None, False
        block_table = args[4]
        required_blocks = [math.ceil(length / block_size) for length in kv_lengths]
        if (
            not isinstance(block_table, torch.Tensor)
            or block_table.ndim != 2
            or int(block_table.shape[0]) != len(kv_lengths)
            or int(block_table.shape[1]) < max(required_blocks)
            or int(key.shape[0]) < sum(required_blocks)
        ):
            return None, False

        df = self.base._load_csv(kernel_type)
        if df is None or df.empty:
            return None, False
        latency_col = self.base._latency_col(df)
        dataframe_fingerprint = self._dataframe_fingerprint(df)
        candidates: list[dict[str, Any]] = []
        for row_index, row in _iter_dataframe_rows(df):
            source_workload = self._fia_row_workload(kernel_type, dataframe_fingerprint, row_index, row)
            if source_workload is None or source_workload["q_shape"] != q_shape:
                continue
            input_dtypes = _parse_str_list(str(row.get("Input Data Types", "")))
            if len(input_dtypes) < 3 or any(value != dtype_str for value in input_dtypes[:3]):
                continue
            source_key_shape = source_workload["key_shape"]
            if source_key_shape[-2:] != (int(kv_heads), head_dim):
                continue
            exact_runtime_fields = (
                ("Runtime sparse_mode", sparse_mode),
                ("Runtime num_key_value_heads", kv_heads),
                ("Runtime num_heads", q_shape[1]),
                ("Runtime block_size", block_size),
            )
            if any(_to_int_cell(row.get(column)) != int(target) for column, target in exact_runtime_fields):
                continue
            if _optional_str_cell(row.get("Runtime input_layout")) != input_layout:
                continue

            work_gap = abs(target_workload["effective_kv_len"] - source_workload["effective_kv_len"])
            relative_work_gap = work_gap / target_workload["effective_kv_len"]
            if work_gap > _AVG_SEQ_LEN_TOLERANCE or relative_work_gap > _FIA_MAX_RELATIVE_ATTENTION_WORK_GAP:
                continue
            latency, latency_meta = self._candidate_latency(row, latency_col)
            if latency is None:
                continue
            candidates.append(
                {
                    "row_index": row_index,
                    "latency_us": latency,
                    "work_gap": work_gap,
                    "relative_work_gap": relative_work_gap,
                    "workload": source_workload,
                    **latency_meta,
                }
            )

        if not candidates:
            return None, False
        candidates.sort(key=lambda item: (item["work_gap"], item["row_index"]))
        best = candidates[0]
        tied = [
            item for item in candidates if math.isclose(item["work_gap"], best["work_gap"], rel_tol=0.0, abs_tol=1e-9)
        ]
        if len(tied) != 1:
            self._record_miss(
                f"ambiguous_semantic_match:{kernel_type}",
                kernel_type=kernel_type,
                interpolation_path="fia_full_prefill_projection",
                candidate_count=len(tied),
            )
            return None, True

        source_workload = best["workload"]
        return QueryResult(
            latency_us=best["latency_us"],
            confidence=0.75,
            source=QuerySource.INTERPOLATED,
            details={
                "kernel_type": kernel_type,
                "query_mode": "attention_special",
                "method": "bounded_full_prefill_work_projection",
                "interpolation_path": "fia_full_prefill_projection",
                "fallback_from": fallback_from,
                "candidate_count": len(candidates),
                "source_query_lengths": list(source_workload["query_lengths"]),
                "target_query_lengths": list(query_lengths),
                "source_effective_kv_len": source_workload["effective_kv_len"],
                "target_effective_kv_len": target_workload["effective_kv_len"],
                "effective_kv_len_gap": best["work_gap"],
                "relative_attention_work_gap": best["relative_work_gap"],
                "latency_column": best["latency_column"],
                "latency_column_selection": best["latency_column_selection"],
            },
            shape_match_info=ShapeMatchInfo(
                simulation_shapes=[list(q_shape)],
                kernel_shapes=[list(source_workload["q_shape"])],
                shape_match_rule="fia_full_prefill_work_projection",
            ),
        ), True

    @staticmethod
    def _attention_input_layout_from_params(params: Dict[str, Any]) -> Optional[str]:
        explicit_layout = params.get("input_layout")
        if explicit_layout is not None:
            return str(explicit_layout)
        sparse_mode = params.get("sparse_mode")
        if sparse_mode is None:
            return None
        try:
            sparse_mode_int = int(sparse_mode)
        except (TypeError, ValueError):
            return None
        if sparse_mode_int == 0:
            return "BNSD_NBSD"
        if sparse_mode_int == 3:
            return "TND"
        return None

    @staticmethod
    def _sqrt_seq_group(candidate_group: CandidateGroup) -> CandidateGroup:
        derived_cache = getattr(candidate_group, "_derived_cache", None)
        if derived_cache is not None and "sqrt_seq_group" in derived_cache:
            return derived_cache["sqrt_seq_group"]

        transformed_points = []
        for point in candidate_group.points:
            if "seq" not in point.axes or point.axes["seq"] < 0:
                continue
            axes = dict(point.axes)
            row_meta = dict(point.row_meta)
            row_meta["pre_transform_axes"] = dict(point.axes)
            axes["seq"] = math.sqrt(axes["seq"])
            transformed_points.append(replace(point, axes=axes, row_meta=row_meta))
        transformed = CandidateGroup(candidate_group.regime_key, transformed_points)
        if derived_cache is not None:
            derived_cache["sqrt_seq_group"] = transformed
        return transformed

    @staticmethod
    def _attention_batch_partition(
        candidate_group: CandidateGroup,
    ) -> tuple[bool, Optional[CandidateGroup], int, tuple[float, ...]]:
        cache = getattr(candidate_group, "_derived_cache", None)
        if cache is not None and "attention_batch_partition" in cache:
            return cache["attention_batch_partition"]
        pts = candidate_group.points
        batchless = [pt for pt in pts if "batch" not in pt.axes]
        n_batched = len(pts) - len(batchless)
        grp = CandidateGroup(candidate_group.regime_key, batchless) if n_batched and batchless else None
        vals = tuple(sorted({float(pt.axes["batch"]) for pt in pts})) if n_batched and not batchless else ()
        part = (n_batched > 0, grp, n_batched, vals)
        if cache is not None:
            cache["attention_batch_partition"] = part
        return part

    def _interpolate_attention_target(
        self,
        target: InterpolationTarget,
        *,
        fallback_from: str,
        interpolation_path: str,
    ) -> Optional[QueryResult]:
        index = self._get_attention_index(target.kernel_type)
        if index is None:
            self._record_miss(
                "attention_index_unavailable",
                kernel_type=target.kernel_type,
                interpolation_path=interpolation_path,
            )
            return None

        override = self._kernel_overrides.get(target.kernel_type, {})
        transform_config = override.get("axis_transform", override.get("shape_transform"))
        use_sqrt = transform_config in {"sqrt", "sqrt_seq"}
        axis_transform = None
        if use_sqrt:
            axis_transform = "sqrt(seq)"

        extra_details = {
            "kernel_type": target.kernel_type,
            "query_mode": target.query_mode,
            "interpolation_path": interpolation_path,
            "attention_axes": dict(target.axes),
            "target_regime_key": dict(target.regime_key),
            **self._attention_quant_unknown_details(target.kernel_type, target),
        }
        target_fields = dict(target.regime_key)
        index_diagnostics = self._attention_index_diagnostics.get(target.kernel_type, {})
        if index_diagnostics.get("has_layout_col") and "input_layout" not in target_fields:
            self._record_miss(
                "attention_input_layout_unavailable",
                kernel_type=target.kernel_type,
                interpolation_path=interpolation_path,
                target_axes=target.axes,
                target_regime_key=target_fields,
                index_diagnostics=index_diagnostics,
            )
            return None
        required_fields, allow_extra_fields = self._attention_matching_fields(target.kernel_type, target)
        candidate_groups = index.candidate_groups_matching(
            target.regime_key,
            required_target_fields=required_fields,
            allow_extra_fields=allow_extra_fields,
        )
        if not candidate_groups:
            self._record_miss(
                "regime_key_unmatched",
                kernel_type=target.kernel_type,
                interpolation_path=interpolation_path,
                target_axes=target.axes,
                target_regime_key=dict(target.regime_key),
            )
            return None

        attempts: list[dict[str, Any]] = []
        target_batch_axis = self._attention_target_batch_axis(target)
        for candidate_group in candidate_groups:
            target_axes = dict(target.axes)
            batch_axis_status: Optional[str] = None
            batch_axis_details: dict[str, Any] = {}
            active_candidate_group = candidate_group
            bp = (
                self._attention_batch_partition(candidate_group) if "batch" not in target_axes else (False, None, 0, ())
            )
            if bp[0]:
                if target_batch_axis is not None:
                    target_axes["batch"] = target_batch_axis
                else:
                    _, batchless_group, dropped_batched_count, batch_values = bp
                    if batchless_group is not None:
                        batch_axis_status = "batch_axis_filtered"
                        batch_axis_details = {"dropped_batched_candidates": dropped_batched_count}
                        active_candidate_group = batchless_group
                    else:
                        if len(batch_values) == 1:
                            batch_axis_status = "batch_axis_constant"
                            batch_value = batch_values[0]
                            target_axes["batch"] = batch_value
                            batch_axis_details = {"batch": batch_value}
                        else:
                            attempts.append(
                                {
                                    "regime_key": dict(candidate_group.regime_key),
                                    "diagnostics": {
                                        "attempts": [
                                            {
                                                "status": "batch_axis_unconstrained",
                                                "axes": ["batch"],
                                                "batch_values": sorted(batch_values),
                                            }
                                        ]
                                    },
                                }
                            )
                            continue
            axes_pre_transform = dict(target_axes)
            if use_sqrt:
                target_axes["seq"] = math.sqrt(target_axes["seq"])
            active_group = self._sqrt_seq_group(active_candidate_group) if use_sqrt else active_candidate_group
            interpolation_extra_details = {
                **extra_details,
                "attention_axes": axes_pre_transform,
            }
            if use_sqrt:
                interpolation_extra_details["axes_pre_transform"] = axes_pre_transform
            if batch_axis_status is not None:
                interpolation_extra_details["batch_axis_status"] = batch_axis_status
                interpolation_extra_details.update(batch_axis_details)
            result = active_group.interpolate(
                target_axes,
                _ATTENTION_AXIS_GROUPS,
                fallback_from=fallback_from,
                axis_transform=axis_transform,
                extra_details=interpolation_extra_details,
                axis_matchers={"q_tokens": self._attention_q_tokens_match},
            )
            if result is None:
                attempts.append(
                    {
                        "regime_key": dict(candidate_group.regime_key),
                        "diagnostics": active_group.last_diagnostics,
                    }
                )
                continue
            if use_sqrt:
                result = self._mark_sqrt_interpolation(result)
            logger.debug(
                "INTERPOLATED attention op=%s kernel=%s dim=%d axes=%s method=%s confidence=%.2f",
                target.func_name,
                target.kernel_type,
                result.interpolation_dim,
                ",".join(result.axes),
                result.method,
                result.confidence,
            )
            return self._query_result_from_interpolation(target, result)

        self._record_miss(
            self._candidate_failure_reason(
                "attention_candidate_group_failed", attempts[-1].get("diagnostics") if attempts else {}
            ),
            kernel_type=target.kernel_type,
            interpolation_path=interpolation_path,
            attempts=attempts,
            target_axes=target.axes,
        )
        return None

    def _interpolate_attention_multidim(
        self,
        op_invoke_info: "OpInvokeInfo",
        mapping: dict,
        *,
        fallback_from: str = "exact_miss",
    ) -> Optional[QueryResult]:
        kernel_type = mapping.get("kernel_type")
        if not kernel_type:
            return None
        kernel_types = [kernel_type]
        for alt in mapping.get("alternate_kernel_types", []):
            if alt not in kernel_types:
                kernel_types.append(alt)

        for kt in kernel_types:
            index = self._get_attention_index(kt)
            if index is None:
                self._record_miss("attention_index_unavailable", kernel_type=kt)
                continue
            target = self._build_attention_target(
                op_invoke_info,
                mapping,
                kt,
            )
            if target is None:
                self._record_miss("attention_target_unavailable", kernel_type=kt)
                continue

            result = self._interpolate_attention_target(
                target,
                fallback_from=fallback_from,
                interpolation_path="multidim",
            )
            if result is not None:
                return result
        return None

    @staticmethod
    def _mark_sqrt_interpolation(result: InterpolationResult) -> InterpolationResult:
        method = result.method
        details = dict(result.details)
        if not method.endswith("_sqrt"):
            method = f"{method}_sqrt"
            details["method"] = method
        return replace(
            result,
            method=method,
            details=details,
            shape_match_rule=f"{result.shape_match_rule}_sqrt",
        )

    # ---- Attention auxiliary: LightningIndexer ----

    @staticmethod
    def _runtime_attention_regime_fields(
        kernel_type: str,
        dtype_str: str,
        q_shape: tuple[int, ...],
        workload: dict[str, Any],
        params: dict[str, Any],
        kv_lengths: Sequence[int] = (),
        *,
        include_sparse_fields: bool,
    ) -> Optional[list[tuple[str, Any]]]:
        required = (
            "sparse_mode",
            "num_kv_heads",
            "input_layout",
            "topk",
            "block_size",
            "num_heads",
            "cache_layout",
            "kv_cache_mode",
        )
        if any(params.get(field) is None for field in required):
            return None
        sparse_mode = _to_int_cell(params["sparse_mode"])
        kv_heads = _to_int_cell(params["num_kv_heads"])
        topk = _to_int_cell(params["topk"])
        block_size = _to_int_cell(params["block_size"])
        num_heads = _to_int_cell(params["num_heads"])
        if (
            sparse_mode is None
            or kv_heads is None
            or kv_heads <= 0
            or topk is None
            or topk <= 0
            or block_size is None
            or block_size <= 0
            or num_heads is None
            or num_heads <= 0
        ):
            return None
        fields: list[tuple[str, Any]] = [
            ("kernel_type", kernel_type),
            ("dtype", dtype_str),
            ("phase", workload["phase"]),
            ("query_rank", len(q_shape)),
            ("head_dim", int(q_shape[-1])),
            ("sparse_mode", sparse_mode),
            ("kv_heads", kv_heads),
            ("input_layout", str(params["input_layout"])),
            ("topk", topk),
            ("block_size", block_size),
            ("num_heads", num_heads),
            ("cache_layout", str(params["cache_layout"])),
            ("kv_cache_mode", str(params["kv_cache_mode"])),
        ]
        if include_sparse_fields:
            if not kv_lengths:
                return None
            sparse_required = ("sparse_block_size", "sparse_indices_pattern", "sparse_indices_valid_count")
            if any(params.get(field) is None for field in sparse_required):
                return None
            sparse_block_size = _to_int_cell(params["sparse_block_size"])
            sparse_indices_valid_count = _to_int_cell(params["sparse_indices_valid_count"])
            if (
                sparse_block_size is None
                or sparse_block_size <= 0
                or sparse_indices_valid_count is None
                or sparse_indices_valid_count <= 0
            ):
                return None
            expected_valid_count = min(topk, max(int(value) for value in kv_lengths))
            if sparse_indices_valid_count != expected_valid_count:
                return None
            valid_count_state = "topk_capped" if expected_valid_count == topk else "kv_limited"
            fields.extend(
                [
                    ("sparse_block_size", sparse_block_size),
                    ("sparse_indices_pattern", str(params["sparse_indices_pattern"])),
                    # The exact count is derived from min(topk, max(kv_lengths)).
                    # Keep the topk boundary as a strict regime without turning
                    # every shorter sequence length into an unrelated regime.
                    ("sparse_indices_valid_count_state", valid_count_state),
                ]
            )
        return fields

    @staticmethod
    def _runtime_attention_axes(
        workload: dict[str, Any],
        *,
        include_sparse_fields: bool,
    ) -> dict[str, float]:
        if include_sparse_fields and workload["phase"] == "prefill" and workload["batch_size"] == 1:
            # For one-request Prefill, q_tokens and effective_kv_len are the
            # same physical degree of freedom. Representing them as a 2-D grid
            # makes valid measured points collinear and prevents interpolation.
            return {"prefill_tokens": workload["q_tokens"]}
        return {
            "q_tokens": workload["q_tokens"],
            "effective_kv_len": workload["effective_kv_len"],
        }

    def _candidate_from_runtime_attention_row(
        self,
        row: Any,
        kernel_type: str,
        latency_col: str,
        row_index: int,
        *,
        include_sparse_fields: bool,
    ) -> tuple[Optional[CandidatePoint], Optional[str]]:
        if "Runtime metadata_completeness" in row.index:
            completeness = _optional_str_cell(row.get("Runtime metadata_completeness"))
            if completeness != "complete":
                return None, "runtime_metadata_incomplete"
        input_shapes = _parse_shape_str(str(row.get("Input Shapes", "")), preserve_empty_slots=False)
        input_dtypes = _parse_str_list(str(row.get("Input Data Types", "")))
        if not input_shapes or not input_dtypes:
            return None, "input_signature_missing"
        q_shape = tuple(input_shapes[0])
        if len(q_shape) != 3 or any(int(dim) <= 0 for dim in q_shape):
            return None, "query_shape_unextractable"
        q_tokens = int(q_shape[0])
        cumulative = self._runtime_int_values(row.get("Runtime actual_seq_lengths_values"))
        kv_lengths = self._runtime_int_values(row.get("Runtime actual_seq_lengths_kv_values"))
        if cumulative is None or kv_lengths is None:
            return None, "runtime_sequence_values_missing"
        query_lengths = self._query_lengths_from_cumulative(q_tokens, cumulative)
        if query_lengths is None:
            return None, "runtime_query_offsets_invalid"
        workload = self._attention_runtime_workload(
            q_tokens=q_tokens,
            query_lengths=query_lengths,
            kv_lengths=kv_lengths,
        )
        if workload is None:
            return None, "runtime_workload_unextractable"
        params = {
            "sparse_mode": _to_int_cell(row.get("Runtime sparse_mode")),
            "num_kv_heads": _to_int_cell(row.get("Runtime num_key_value_heads")),
            "input_layout": _optional_str_cell(row.get("Runtime input_layout")),
            "topk": _to_int_cell(row.get("Runtime topk")),
            "block_size": _to_int_cell(row.get("Runtime block_size")),
            "num_heads": _to_int_cell(row.get("Runtime num_heads")),
            "cache_layout": _optional_str_cell(row.get("Runtime cache_layout")),
            "kv_cache_mode": _optional_str_cell(row.get("Runtime kv_cache_mode")),
            "sparse_block_size": _to_int_cell(row.get("Runtime sparse_block_size")),
            "sparse_indices_pattern": _optional_str_cell(row.get("Runtime sparse_indices_pattern")),
            "sparse_indices_valid_count": _to_int_cell(row.get("Runtime sparse_indices_valid_count")),
        }
        regime_fields = self._runtime_attention_regime_fields(
            kernel_type,
            input_dtypes[0],
            q_shape,
            workload,
            params,
            kv_lengths,
            include_sparse_fields=include_sparse_fields,
        )
        if regime_fields is None:
            return None, "runtime_regime_incomplete"
        latency, latency_meta = self._candidate_latency(row, kernel_type, latency_col)
        if latency is None:
            return None, str(latency_meta["latency_rejected_reason"])
        return CandidatePoint(
            kernel_type=kernel_type,
            axes=self._runtime_attention_axes(workload, include_sparse_fields=include_sparse_fields),
            latency_us=latency,
            regime_key=make_regime_key(regime_fields),
            input_shapes=[q_shape],
            input_dtypes=[input_dtypes[0]],
            row_index=row_index,
            row_meta={
                "phase": workload["phase"],
                "batch_size": workload["batch_size"],
                "query_lengths": query_lengths,
                "kv_lengths": kv_lengths,
                **latency_meta,
            },
        ), None

    def _candidate_from_lightning_indexer_row(
        self,
        row: Any,
        kernel_type: str,
        latency_col: str,
        row_index: int,
    ) -> tuple[Optional[CandidatePoint], Optional[str]]:
        return self._candidate_from_runtime_attention_row(
            row,
            kernel_type,
            latency_col,
            row_index,
            include_sparse_fields=False,
        )

    def _candidate_from_sparse_attention_row(
        self,
        row: Any,
        kernel_type: str,
        latency_col: str,
        row_index: int,
    ) -> tuple[Optional[CandidatePoint], Optional[str]]:
        return self._candidate_from_runtime_attention_row(
            row,
            kernel_type,
            latency_col,
            row_index,
            include_sparse_fields=True,
        )

    def _build_runtime_attention_target_from_params(
        self,
        kernel_type: str,
        params: dict[str, Any],
        dtype_str: str,
        *,
        include_sparse_fields: bool,
    ) -> Optional[InterpolationTarget]:
        q_shape_value = params.get("q_shape_3d")
        if not isinstance(q_shape_value, (list, tuple)):
            return None
        try:
            q_shape = tuple(int(dim) for dim in q_shape_value)
        except (TypeError, ValueError):
            return None
        if len(q_shape) != 3 or any(dim <= 0 for dim in q_shape):
            return None
        q_tokens = q_shape[0]
        cumulative = self._runtime_int_values(params.get("actual_seq_lengths_values"))
        kv_lengths = self._runtime_int_values(params.get("actual_seq_lengths_kv_values"))
        if cumulative is None or kv_lengths is None:
            return None
        query_lengths = self._query_lengths_from_cumulative(q_tokens, cumulative)
        if query_lengths is None:
            return None
        workload = self._attention_runtime_workload(
            q_tokens=q_tokens,
            query_lengths=query_lengths,
            kv_lengths=kv_lengths,
        )
        if workload is None:
            return None
        regime_fields = self._runtime_attention_regime_fields(
            kernel_type,
            dtype_str,
            q_shape,
            workload,
            params,
            kv_lengths,
            include_sparse_fields=include_sparse_fields,
        )
        if regime_fields is None:
            return None
        path = "sparse_attention" if include_sparse_fields else "lightning_indexer"
        return InterpolationTarget(
            func_name=kernel_type,
            kernel_type=kernel_type,
            axes=self._runtime_attention_axes(workload, include_sparse_fields=include_sparse_fields),
            regime_key=make_regime_key(regime_fields),
            tc_shapes=[q_shape],
            input_dtypes=[dtype_str],
            query_mode=path,
            metadata={
                "phase": workload["phase"],
                "batch_size": workload["batch_size"],
            },
        )

    def _get_lightning_indexer_index(self, kernel_type: str) -> tuple[Optional[CandidateIndex], dict[str, int]]:
        df = self.base._load_csv(kernel_type)
        if df is None:
            return None, {}
        cache_key = ("lightning_indexer", kernel_type, self._dataframe_fingerprint(df), self._policy_hash)
        if cache_key in self._lightning_indexer_index_cache:
            return self._lightning_indexer_index_cache[cache_key]
        latency_col = self.base._latency_col(df)
        index, rejected_reasons = self._build_candidate_index(
            df,
            lambda row, row_index: self._candidate_from_lightning_indexer_row(
                row,
                kernel_type,
                latency_col,
                row_index,
            ),
        )
        self._lightning_indexer_index_cache[cache_key] = (index, rejected_reasons)
        return index, rejected_reasons

    def _get_sparse_attention_index(self, kernel_type: str) -> tuple[Optional[CandidateIndex], dict[str, int]]:
        df = self.base._load_csv(kernel_type)
        if df is None:
            return None, {}
        cache_key = ("sparse_attention", kernel_type, self._dataframe_fingerprint(df), self._policy_hash)
        if cache_key in self._sparse_attention_index_cache:
            return self._sparse_attention_index_cache[cache_key]
        latency_col = self.base._latency_col(df)
        index, rejected_reasons = self._build_candidate_index(
            df,
            lambda row, row_index: self._candidate_from_sparse_attention_row(
                row,
                kernel_type,
                latency_col,
                row_index,
            ),
        )
        self._sparse_attention_index_cache[cache_key] = (index, rejected_reasons)
        return index, rejected_reasons

    # ---- V4 MLA cache update: ScatterNdUpdate ----

    @staticmethod
    def _scatter_update_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
        if len(shape) <= 2:
            return shape
        return (int(math.prod(shape[:-1])), int(shape[-1]))

    def _candidate_from_scatter_nd_update_row(
        self,
        row: Any,
        kernel_type: str,
        latency_col: str,
        row_index: int,
    ) -> tuple[Optional[CandidatePoint], Optional[str]]:
        input_shapes = _parse_shape_str(str(row.get("Input Shapes", "")), preserve_empty_slots=False)
        input_dtypes = _parse_str_list(str(row.get("Input Data Types", "")))
        input_formats = _parse_str_list(str(row.get("Input Formats", "")))
        if len(input_shapes) < 3:
            return None, "input_shapes_missing"
        if len(input_dtypes) < 3:
            return None, "input_dtypes_missing"
        if len(input_formats) < 3:
            return None, "input_formats_missing"
        cache_shape = tuple(input_shapes[0])
        update_shape = self._scatter_update_shape(tuple(input_shapes[2]))
        if not cache_shape or not update_shape:
            return None, "scatter_shape_unextractable"
        latency, latency_meta = self._candidate_latency(row, kernel_type, latency_col)
        if latency is None:
            return None, str(latency_meta["latency_rejected_reason"])
        key_fields: list[tuple[str, Any]] = [
            ("kernel_type", kernel_type),
            ("cache_dtype", input_dtypes[0]),
            ("index_dtype", input_dtypes[1]),
            ("update_dtype", input_dtypes[2]),
            ("cache_tail", cache_shape[1:] if len(cache_shape) >= 2 else cache_shape),
            ("update_tail", update_shape[1:]),
            ("input_formats", tuple(input_formats[:3])),
        ]
        return CandidatePoint(
            kernel_type=kernel_type,
            axes={"tokens": float(update_shape[0])},
            latency_us=latency,
            regime_key=make_regime_key(key_fields),
            input_shapes=[cache_shape, tuple(input_shapes[1]), update_shape],
            input_dtypes=input_dtypes[:3],
            input_formats=input_formats[:3],
            row_index=row_index,
            row_meta=latency_meta,
        ), None

    def _build_scatter_nd_update_target(
        self,
        op_invoke_info: "OpInvokeInfo",
        kernel_type: str,
    ) -> Optional[InterpolationTarget]:
        args = getattr(op_invoke_info, "args", ())
        if len(args) < 3:
            return None
        # TensorCast calls (update, cache, index), while the profiling CSV stores
        # physical inputs as (cache, index, update).
        update, cache, index = args[:3]
        if not all(isinstance(arg, torch.Tensor) for arg in (update, cache, index)):
            return None
        update_shape = self._scatter_update_shape(tuple(update.shape))
        cache_shape = tuple(cache.shape)
        if not update_shape or not cache_shape:
            return None
        cache_dtype = DTYPE_MAP.get(cache.dtype)
        update_dtype = DTYPE_MAP.get(update.dtype)
        index_dtype = DTYPE_MAP.get(index.dtype)
        if cache_dtype is None or update_dtype is None or index_dtype is None:
            return None
        return InterpolationTarget(
            func_name=_normalize_func_name(op_invoke_info.func),
            kernel_type=kernel_type,
            axes={"tokens": float(update_shape[0])},
            regime_key=make_regime_key(
                [
                    ("kernel_type", kernel_type),
                    ("cache_dtype", cache_dtype),
                    ("index_dtype", index_dtype),
                    ("update_dtype", update_dtype),
                    ("cache_tail", cache_shape[1:] if len(cache_shape) >= 2 else cache_shape),
                    ("update_tail", update_shape[1:]),
                    # TensorCast tensors do not carry physical format metadata;
                    # the current cache-update mapping is intentionally ND-only.
                    ("input_formats", ("ND", "ND", "ND")),
                ]
            ),
            tc_shapes=[cache_shape, tuple(index.shape), update_shape],
            input_dtypes=[cache_dtype, index_dtype, update_dtype],
            query_mode="scatter_nd_update_mla",
        )

    @staticmethod
    def _build_scatter_nd_update_target_from_shapes(
        kernel_type: str,
        input_shapes: Sequence[Tuple[int, ...]],
        input_dtypes: Sequence[str],
    ) -> Optional[InterpolationTarget]:
        if len(input_shapes) < 3 or len(input_dtypes) < 3:
            return None
        cache_shape = tuple(input_shapes[0])
        index_shape = tuple(input_shapes[1])
        update_shape = InterpolatingDataSource._scatter_update_shape(tuple(input_shapes[2]))
        if not cache_shape or not index_shape or not update_shape:
            return None
        return InterpolationTarget(
            func_name=kernel_type,
            kernel_type=kernel_type,
            axes={"tokens": float(update_shape[0])},
            regime_key=make_regime_key(
                [
                    ("kernel_type", kernel_type),
                    ("cache_dtype", input_dtypes[0]),
                    ("index_dtype", input_dtypes[1]),
                    ("update_dtype", input_dtypes[2]),
                    ("cache_tail", cache_shape[1:] if len(cache_shape) >= 2 else cache_shape),
                    ("update_tail", update_shape[1:]),
                    ("input_formats", ("ND", "ND", "ND")),
                ]
            ),
            tc_shapes=[cache_shape, index_shape, update_shape],
            input_dtypes=list(input_dtypes[:3]),
            query_mode="scatter_cache_write",
        )

    def _get_scatter_nd_update_index(self, kernel_type: str) -> tuple[Optional[CandidateIndex], dict[str, int]]:
        df = self.base._load_csv(kernel_type)
        if df is None:
            return None, {}
        cache_key = ("scatter_nd_update", kernel_type, self._dataframe_fingerprint(df), self._policy_hash)
        if cache_key in self._scatter_nd_update_index_cache:
            return self._scatter_nd_update_index_cache[cache_key]
        latency_col = self.base._latency_col(df)
        index, rejected_reasons = self._build_candidate_index(
            df,
            lambda row, row_index: self._candidate_from_scatter_nd_update_row(
                row,
                kernel_type,
                latency_col,
                row_index,
            ),
        )
        self._scatter_nd_update_index_cache[cache_key] = (index, rejected_reasons)
        return index, rejected_reasons

    def _interpolate_scatter_nd_update_by_shapes(
        self,
        kernel_types: Sequence[str],
        input_shapes: Sequence[Tuple[int, ...]],
        input_dtypes: Sequence[str],
    ) -> Optional[QueryResult]:
        attempts: list[dict[str, Any]] = []
        for kernel_type in kernel_types:
            index, rejected_reasons = self._get_scatter_nd_update_index(kernel_type)
            if index is None:
                attempts.append({"kernel_type": kernel_type, "status": "csv_not_found"})
                continue
            target = self._build_scatter_nd_update_target_from_shapes(
                kernel_type,
                input_shapes,
                input_dtypes,
            )
            if target is None:
                attempts.append({"kernel_type": kernel_type, "status": "scatter_target_unextractable"})
                continue
            override = self._kernel_overrides.get(kernel_type, {})
            candidate_groups = index.candidate_groups_matching(target.regime_key)
            if not candidate_groups:
                attempts.append(
                    {
                        "kernel_type": kernel_type,
                        "status": "regime_key_unmatched",
                        "target_regime": dict(target.regime_key),
                        "rejected_reasons": rejected_reasons,
                    }
                )
                continue
            for candidate_group in candidate_groups:
                for latency_column_group, candidate_subset in self._latency_column_pure_candidate_group_attempts(
                    candidate_group
                ):
                    result = candidate_subset.interpolate(
                        target.axes,
                        _SCATTER_ND_UPDATE_AXIS_GROUPS,
                        max_interpolation_dim=override.get("max_interpolation_dim"),
                        fallback_from="composite",
                        extra_details={
                            "kernel_type": kernel_type,
                            "query_mode": "scatter_cache_write",
                            "interpolation_path": "scatter_cache_write_1d",
                            "latency_column_group": latency_column_group,
                            "rejected_reasons": rejected_reasons,
                        },
                    )
                    if result is not None:
                        return self._query_result_from_interpolation(target, result)
                    attempts.append(
                        {
                            "kernel_type": kernel_type,
                            "status": "candidate_group_failed",
                            "latency_column_group": latency_column_group,
                            "diagnostics": candidate_subset.last_diagnostics,
                        }
                    )
        final_diagnostics = attempts[-1].get("diagnostics") if attempts else None
        self._record_miss(
            self._candidate_failure_reason("scatter_cache_write_interpolation_failed", final_diagnostics),
            attempted_kernel_types=list(kernel_types),
            attempts=attempts,
        )
        return None

    def _interpolate_scatter_nd_update(
        self,
        op_invoke_info: "OpInvokeInfo",
        mapping: dict,
        *,
        fallback_from: str = "exact_miss",
    ) -> Optional[QueryResult]:
        layout = op_invoke_info.args[5] if len(op_invoke_info.args) > 5 else op_invoke_info.kwargs.get("cache_layout")
        if layout == "PA_BSND":
            return self._interpolate_v4_scatter(op_invoke_info, mapping, fallback_from=fallback_from)
        kernel_types = [mapping.get("kernel_type")]
        kernel_types.extend(mapping.get("alternate_kernel_types") or [])
        kernel_types = [str(kernel_type) for kernel_type in kernel_types if kernel_type]
        attempts: list[dict[str, Any]] = []
        for kernel_type in kernel_types:
            index, rejected_reasons = self._get_scatter_nd_update_index(kernel_type)
            if index is None:
                attempts.append({"kernel_type": kernel_type, "status": "csv_not_found"})
                continue
            target = self._build_scatter_nd_update_target(op_invoke_info, kernel_type)
            if target is None:
                attempts.append({"kernel_type": kernel_type, "status": "scatter_target_unextractable"})
                continue
            candidate_groups = index.candidate_groups_matching(target.regime_key)
            if not candidate_groups:
                attempts.append(
                    {
                        "kernel_type": kernel_type,
                        "status": "regime_key_unmatched",
                        "target_regime": dict(target.regime_key),
                    }
                )
                continue
            result, diagnostics = self._interpolate_candidate_groups(
                target,
                candidate_groups,
                _SCATTER_ND_UPDATE_AXIS_GROUPS,
                fallback_from=fallback_from,
                include_latency_column=True,
                extra_details={
                    "kernel_type": kernel_type,
                    "query_mode": "scatter_nd_update_mla",
                    "interpolation_path": "scatter_nd_update_mla_1d",
                    "rejected_reasons": rejected_reasons,
                },
            )
            if result is not None:
                return result
            attempts.extend(
                {"kernel_type": kernel_type, "status": "candidate_group_failed", **item} for item in diagnostics
            )

        self._record_miss(
            self._candidate_failure_reason(
                "scatter_nd_update_interpolation_failed",
                attempts[-1].get("diagnostics") if attempts else {},
            ),
            query_mode="scatter_nd_update_mla",
            attempted_kernel_types=kernel_types,
            attempts=attempts,
        )
        return None

    def _interpolate_v4_scatter(self, op_invoke_info, mapping, *, fallback_from):
        """Project physical updates, then use the existing Scatter interpolation rules.

        Exact lookup and this path share the V4 projector. Interpolate update
        rows within one captured pool shape, index layout, dtype and update
        format. The simulated pool may differ from that captured allocation.
        """
        demand = self.base._v4_cache_query_demand(op_invoke_info, mapping)
        if demand is None or demand.kernel_type != "ScatterNdUpdateV2":
            self._record_miss(self.base.last_miss_reason or "v4_scatter_contract_required")
            return None
        kernel = demand.kernel_type
        df = self.base._load_csv(kernel)
        if df is None:
            self._record_miss("compute_csv_not_found", kernel_type=kernel)
            return None
        cache_key = ("v4_scatter", demand.signature, self._dataframe_fingerprint(df), self._policy_hash)
        if cache_key not in self._scatter_nd_update_index_cache:
            latency_col = self.base._latency_col(df)

            def candidate(row, row_index):
                projected = project_v4_cache_leaf(demand, row)
                if projected is None:
                    return None, "v4_scatter_physical_contract_mismatch"
                shapes = _v4_shapes(row.get("Input Shapes", ""))
                if len(shapes[1]) != 2:
                    return None, "v4_scatter_physical_shape_invalid"
                tokens = shapes[1][0]
                width = demand.input_shapes[0][-1]
                update = (tokens, width) if len(shapes[2]) == 2 else (tokens, 1, width)
                if shapes[1] != (tokens, 2) or shapes[2] != update or tokens <= 0 or tokens > math.prod(shapes[0][:2]):
                    return None, "v4_scatter_physical_shape_invalid"
                latency, metadata = self._candidate_latency(row, kernel, latency_col)
                if latency is None:
                    return None, str(metadata["latency_rejected_reason"])
                formats = tuple(_parse_str_list(str(row.get("Input Formats", ""))))
                signature = (shapes[0], shapes[1][1:], update[1:], projected.input_dtypes, formats)
                return CandidatePoint(
                    kernel_type=kernel,
                    axes={"tokens": float(tokens)},
                    latency_us=latency,
                    regime_key=make_regime_key({"physical_signature": signature}),
                    input_shapes=list(shapes),
                    input_dtypes=list(projected.input_dtypes),
                    input_formats=list(formats),
                    row_index=row_index,
                    row_meta=metadata,
                ), None

            self._scatter_nd_update_index_cache[cache_key] = self._build_candidate_index(df, candidate)
        index, rejected = self._scatter_nd_update_index_cache[cache_key]
        attempts = []
        for group in index.candidate_groups_matching((), allow_extra_fields={"physical_signature"}):
            target = InterpolationTarget(
                func_name=demand.op_name,
                kernel_type=kernel,
                axes={"tokens": float(math.prod(demand.input_shapes[0][:-1]))},
                regime_key=group.regime_key,
                tc_shapes=list(demand.input_shapes),
                query_mode="v4_cache",
            )
            result, diagnostics = self._interpolate_candidate_groups(
                target,
                [group],
                _SCATTER_ND_UPDATE_AXIS_GROUPS,
                fallback_from=fallback_from,
                extra_details={
                    "physical_projection": V4_CACHE_CONTRACT,
                    "interpolation_path": "v4_scatter_physical_1d",
                },
            )
            if result is not None:
                return result
            attempts.extend(diagnostics)
        self._record_miss(
            self._candidate_failure_reason("v4_scatter_interpolation_failed", attempts[-1] if attempts else {}),
            kernel_type=kernel,
            physical_projection=V4_CACHE_CONTRACT,
            usable_points=len(index.points),
            rejected_reasons=rejected,
            attempts=attempts,
        )
        return None

    # ---- Compute subcategory: quantization scale ----

    @staticmethod
    def _compute_scale_axes(shape: Tuple[int, ...]) -> Optional[dict[str, float]]:
        return _base_compute_scale_axes(shape)

    @staticmethod
    def _compute_scale_profiling_dtype(dtype: torch.dtype) -> Optional[str]:
        return _base_compute_scale_profiling_dtype(dtype)

    @staticmethod
    def _scalar_aware_numel(shape: Tuple[int, ...]) -> Optional[int]:
        return _base_scalar_aware_numel(shape)

    @staticmethod
    def _compute_scale_mode(
        input_shape: Tuple[int, ...],
        scale_shape: Tuple[int, ...],
        kernel_type: str,
    ) -> Optional[tuple[str, Optional[int]]]:
        return _base_compute_scale_mode(input_shape, scale_shape, kernel_type)

    @staticmethod
    def _output_tensors(output: Any) -> Optional[list[torch.Tensor]]:
        if isinstance(output, torch.Tensor):
            return [output]
        if isinstance(output, (list, tuple)) and output and all(isinstance(item, torch.Tensor) for item in output):
            return list(output)
        return None

    def _candidate_from_compute_scale_row(
        self,
        row: Any,
        kernel_type: str,
        latency_col: str,
        row_index: int,
    ) -> tuple[Optional[CandidatePoint], Optional[str]]:
        input_shapes = _parse_shape_str(str(row.get("Input Shapes", "")), preserve_empty_slots=False)
        input_dtypes = _parse_str_list(str(row.get("Input Data Types", "")))
        input_formats = _parse_str_list(str(row.get("Input Formats", "")))
        output_shapes = _parse_shape_str(str(row.get("Output Shapes", "")))
        output_dtypes = _parse_str_list(str(row.get("Output Data Types", "")))
        output_formats = _parse_str_list(str(row.get("Output Formats", "")))
        if not input_shapes:
            return None, "input_shapes_missing"
        if not input_dtypes:
            return None, "input_dtypes_missing"
        if not input_formats:
            return None, "input_formats_missing"
        if len(output_shapes) < 2:
            return None, "compute_scale_outputs_lt_2"
        if len(output_dtypes) != len(output_shapes):
            return None, "output_dtypes_mismatch"
        if len(output_formats) != len(output_shapes):
            return None, "output_formats_mismatch"

        input_shape = self._logical_csv_shape(tuple(input_shapes[0]), input_formats[0])
        quant_shape = self._logical_csv_shape(tuple(output_shapes[0]), output_formats[0])
        if quant_shape != input_shape:
            return None, "quant_output_shape_mismatch"
        axes = self._compute_scale_axes(input_shape)
        extracted_modes = [
            self._compute_scale_mode(input_shape, tuple(shape), kernel_type) for shape in output_shapes[1:]
        ]
        if axes is None or any(mode is None for mode in extracted_modes):
            return None, "compute_scale_mode_unextractable"
        auxiliary_modes = tuple(mode for mode in extracted_modes if mode is not None)
        scale_mode, block_size = auxiliary_modes[0]
        latency, latency_meta = self._candidate_latency(row, kernel_type, latency_col)
        if latency is None:
            return None, str(latency_meta["latency_rejected_reason"])

        regime_fields: list[tuple[str, Any]] = [
            ("kernel_type", kernel_type),
            ("input_dtype", self._dtype_key(kernel_type, input_dtypes[0])),
            ("input_format", input_formats[0]),
            ("output_count", len(output_shapes)),
            ("output_dtypes", tuple(output_dtypes)),
            ("output_formats", tuple(output_formats)),
            ("scale_mode", scale_mode),
            ("auxiliary_modes", auxiliary_modes),
        ]
        if block_size is not None:
            regime_fields.append(("block_size", block_size))
        return CandidatePoint(
            kernel_type=kernel_type,
            axes=axes,
            latency_us=latency,
            regime_key=make_regime_key(regime_fields),
            input_shapes=[input_shape],
            input_dtypes=[input_dtypes[0]],
            input_formats=[input_formats[0]],
            row_index=row_index,
            row_meta={
                "compute_subcategory": _COMPUTE_SCALE_SUBCATEGORY,
                "scale_mode": scale_mode,
                "block_size": block_size,
                "auxiliary_modes": auxiliary_modes,
                **latency_meta,
            },
        ), None

    def _get_compute_scale_index(self, kernel_type: str) -> Optional[CandidateIndex]:
        df = self.base._load_csv(kernel_type)
        if df is None:
            return None
        cache_key = (
            _COMPUTE_SCALE_SUBCATEGORY,
            kernel_type,
            self._dataframe_fingerprint(df),
            self._policy_hash,
        )
        if cache_key in self._compute_index_cache:
            return self._compute_index_cache[cache_key]
        latency_col = self.base._latency_col(df)
        index, rejected_reasons = self._build_candidate_index(
            df,
            lambda row, row_index: self._candidate_from_compute_scale_row(
                row,
                kernel_type,
                latency_col,
                row_index,
            ),
        )
        diagnostics_key = (_COMPUTE_SCALE_SUBCATEGORY, kernel_type)
        self._compute_index_diagnostics[diagnostics_key] = {
            "csv_rows": len(df),
            "usable_points": len(index.points),
            "rejected_reasons": rejected_reasons,
        }
        self._compute_index_cache[cache_key] = index
        return index

    def _build_compute_scale_target(
        self,
        op_invoke_info: "OpInvokeInfo",
        kernel_type: str,
    ) -> Optional[InterpolationTarget]:
        tc_inputs = self.base._extract_tensor_inputs(op_invoke_info)
        if not tc_inputs:
            return None
        input_shape, input_dtype = tc_inputs[0]
        input_shape = tuple(input_shape)
        axes = self._compute_scale_axes(input_shape)
        input_dtype_str = self._compute_scale_profiling_dtype(input_dtype)
        output_tensors = self._output_tensors(getattr(op_invoke_info, "out", None))
        if axes is None or input_dtype_str is None or output_tensors is None or len(output_tensors) < 2:
            return None
        output_shapes = [tuple(tensor.shape) for tensor in output_tensors]
        if output_shapes[0] != input_shape:
            return None
        output_dtypes = []
        for tensor in output_tensors:
            dtype_str = self._compute_scale_profiling_dtype(tensor.dtype)
            if dtype_str is None:
                return None
            output_dtypes.append(dtype_str)
        extracted_modes = [self._compute_scale_mode(input_shape, shape, kernel_type) for shape in output_shapes[1:]]
        if any(mode is None for mode in extracted_modes):
            return None
        auxiliary_modes = tuple(mode for mode in extracted_modes if mode is not None)
        scale_mode, block_size = auxiliary_modes[0]
        input_format = _compute_scale_input_format(input_shape)
        regime_fields: list[tuple[str, Any]] = [
            ("kernel_type", kernel_type),
            ("input_dtype", self._dtype_key(kernel_type, input_dtype_str)),
            ("input_format", input_format),
            ("output_count", len(output_tensors)),
            ("output_dtypes", tuple(output_dtypes)),
            ("output_formats", (input_format, *(["ND"] * (len(output_tensors) - 1)))),
            ("scale_mode", scale_mode),
            ("auxiliary_modes", auxiliary_modes),
        ]
        if block_size is not None:
            regime_fields.append(("block_size", block_size))
        return InterpolationTarget(
            func_name=_normalize_func_name(op_invoke_info.func),
            kernel_type=kernel_type,
            axes=axes,
            regime_key=make_regime_key(regime_fields),
            tc_shapes=[input_shape],
            input_dtypes=[input_dtype_str],
            query_mode="compute_scale",
            metadata={
                "scale_mode": scale_mode,
                "block_size": block_size,
                "auxiliary_modes": auxiliary_modes,
            },
        )

    def _interpolate_compute_scale(
        self,
        op_invoke_info: "OpInvokeInfo",
        mapping: dict,
        *,
        fallback_from: str = "exact_miss",
    ) -> Optional[QueryResult]:
        kernel_type = mapping.get("kernel_type")
        if not kernel_type:
            self._record_miss("compute_kernel_type_missing")
            return None
        kernel_types = [kernel_type]
        for alternate in mapping.get("alternate_kernel_types", []):
            if alternate not in kernel_types:
                kernel_types.append(alternate)

        attempts: list[dict[str, Any]] = []
        for candidate_kernel in kernel_types:
            target = self._build_compute_scale_target(op_invoke_info, candidate_kernel)
            if target is None:
                attempts.append({"kernel_type": candidate_kernel, "status": "target_unavailable"})
                continue
            index = self._get_compute_scale_index(candidate_kernel)
            diagnostics_key = (_COMPUTE_SCALE_SUBCATEGORY, candidate_kernel)
            if index is None:
                attempts.append({"kernel_type": candidate_kernel, "status": "csv_not_found"})
                continue
            candidate_groups = index.candidate_groups_matching(target.regime_key)
            if not candidate_groups:
                attempts.append(
                    {
                        "kernel_type": candidate_kernel,
                        "status": "regime_key_unmatched",
                        "target_regime": dict(target.regime_key),
                        "index_diagnostics": self._compute_index_diagnostics.get(diagnostics_key, {}),
                    }
                )
                continue
            override = {
                **self._kernel_overrides.get(kernel_type, {}),
                **self._kernel_overrides.get(candidate_kernel, {}),
            }
            for candidate_group in candidate_groups:
                for latency_column_group, candidate_subset in self._latency_column_pure_candidate_group_attempts(
                    candidate_group
                ):
                    result = candidate_subset.interpolate(
                        target.axes,
                        _COMPUTE_SCALE_AXIS_GROUPS,
                        fallback_from=fallback_from,
                        max_interpolation_dim=override.get("max_interpolation_dim"),
                        extra_details={
                            "kernel_type": candidate_kernel,
                            "query_mode": target.query_mode,
                            "compute_subcategory": _COMPUTE_SCALE_SUBCATEGORY,
                            "scale_mode": target.metadata["scale_mode"],
                            "block_size": target.metadata["block_size"],
                            "auxiliary_modes": target.metadata["auxiliary_modes"],
                            "latency_column_group": latency_column_group,
                        },
                    )
                    if result is None:
                        attempts.append(
                            {
                                "kernel_type": candidate_kernel,
                                "status": "candidate_group_failed",
                                "regime_key": dict(candidate_subset.regime_key),
                                "latency_column_group": latency_column_group,
                                "diagnostics": candidate_subset.last_diagnostics,
                            }
                        )
                        continue
                    result.details["interpolation_path"] = f"{_COMPUTE_SCALE_SUBCATEGORY}_{result.interpolation_dim}d"
                    return self._query_result_from_interpolation(target, result)

        final_diagnostics = attempts[-1].get("diagnostics") if attempts else None
        self._record_miss(
            self._candidate_failure_reason("compute_scale_interpolation_failed", final_diagnostics),
            compute_subcategory=_COMPUTE_SCALE_SUBCATEGORY,
            attempted_kernel_types=kernel_types,
            attempts=attempts,
        )
        return None

    # ---- Compute interpolation ----

    def _interpolate_compute(
        self,
        op_invoke_info: "OpInvokeInfo",
        mapping: dict,
        *,
        fallback_from: str = "exact_miss",
    ) -> Optional[QueryResult]:
        kernel_type = mapping.get("kernel_type")
        if not kernel_type:
            self._record_miss("compute_kernel_type_missing")
            return None

        # CANN lowers the known GLM5 sampling BMM to broadcast Mul. Try that
        # physical kernel first, but preserve the existing matmul/alternate
        # fallback when no compatible Mul interpolation regime exists.
        degenerate_bmm_kernel = mapping.get("degenerate_bmm_kernel_type")
        tc_inputs = self.base._extract_tensor_inputs(op_invoke_info)
        if isinstance(degenerate_bmm_kernel, str) and _uses_glm5_sampling_bmm_mul(tc_inputs):
            result = self._interpolate_elementwise_kernel(
                op_invoke_info,
                mapping,
                degenerate_bmm_kernel,
                fallback_from=fallback_from,
            )
            if result is not None:
                return result

        if kernel_type in _INTERPOLATION_MATMUL_KERNELS:
            return self._interpolate_compute_multidim(op_invoke_info, mapping, fallback_from=fallback_from)

        kernel_types = [kernel_type]
        for alt in mapping.get("alternate_kernel_types", []):
            if alt not in kernel_types:
                kernel_types.append(alt)
        for kt in kernel_types:
            target = self._build_generic_compute_target(
                op_invoke_info,
                mapping,
                kt,
                policy_kernel_type=kernel_type,
            )
            if target is None:
                self._record_miss("compute_target_unavailable", kernel_type=kt)
                continue
            result = self._interpolate_generic_compute_target(
                target,
                mapping.get("tc_input_count"),
                fallback_from=fallback_from,
                interpolation_path="compute_1d",
                policy_kernel_type=kernel_type,
            )
            if result is not None:
                return result
        return None

    # ---- Communication interpolation ----

    # Communication interpolation is handled by ProfilingDataSource._query_comm_csv
    # which has built-in alpha-beta least-squares interpolation. If base.lookup()
    # returns None for a comm op, there's no data to interpolate against.

    # ---- Attention interpolation ----

    def _interpolate_attention(
        self,
        op_invoke_info: "OpInvokeInfo",
        mapping: dict,
        *,
        fallback_from: str = "exact_miss",
    ) -> Optional[QueryResult]:
        projected, terminal = self._interpolate_fia_full_prefill_projection(
            op_invoke_info,
            mapping,
            fallback_from=fallback_from,
        )
        if terminal:
            return projected
        return self._interpolate_attention_multidim(op_invoke_info, mapping, fallback_from=fallback_from)

    def _interpolate_composite_sub_kernel(self, spec: SubKernelSpec) -> Optional[QueryResult]:
        """Interpolate one already-decomposed leaf after base exact lookup misses."""
        kernel_types = [spec.kernel_type] + (spec.alternate_kernel_types or [])
        result = None
        if spec.query_mode == "attention" and spec.attention_params:
            result = self._interpolate_attention_by_params(kernel_types, spec.attention_params, spec.dtype)
        elif spec.query_mode == "scatter_cache_write" and spec.cache_params:
            input_dtypes = spec.input_dtypes or [spec.dtype] * len(spec.input_shapes)
            result = self._interpolate_scatter_nd_update_by_shapes(
                kernel_types,
                spec.input_shapes,
                input_dtypes,
            )
        elif spec.query_mode in {"compute", "mlapo_preprocess", "cache_postprocess"}:
            result = self._interpolate_compute_by_shapes(
                kernel_types,
                spec.input_shapes,
                spec.dtype,
                spec.tc_input_count,
                input_dtypes=spec.input_dtypes,
            )
        else:
            self._record_miss(
                "composite_sub_kernel_query_mode_not_interpolated",
                kernel_type=spec.kernel_type,
                query_mode=spec.query_mode,
                fallback_from="composite",
            )
            return None

        if result is None:
            self._record_miss(
                "composite_sub_kernel_failed",
                kernel_type=spec.kernel_type,
                query_mode=spec.query_mode,
                fallback_from="composite",
                candidate_kernel_types=kernel_types,
                sub_kernel_miss_reason=self.last_miss_reason,
                sub_kernel_miss_details=self.last_miss_details,
            )
        return result

    def _interpolate_compute_by_shapes(
        self,
        kernel_type: str | list[str],
        input_shapes: List[Tuple[int, ...]],
        dtype_str: str,
        tc_input_count: Optional[int] = None,
        input_dtypes: Optional[List[str]] = None,
    ) -> Optional[QueryResult]:
        """Interpolate a compute sub-kernel by explicit shapes.

        Same logic as _interpolate_compute but takes shapes directly
        instead of extracting from OpInvokeInfo.
        """
        if not input_shapes:
            return None

        kernel_types = [kernel_type] if isinstance(kernel_type, str) else list(kernel_type)
        policy_kernel_type = kernel_types[0] if kernel_types else None
        for kt in kernel_types:
            result = self._interpolate_compute_by_shapes_one(
                kt,
                input_shapes,
                dtype_str,
                tc_input_count,
                policy_kernel_type=policy_kernel_type,
                input_dtypes=input_dtypes,
            )
            if result is not None:
                return result
        return None

    def _interpolate_compute_by_shapes_one(
        self,
        kernel_type: str,
        input_shapes: List[Tuple[int, ...]],
        dtype_str: str,
        tc_input_count: Optional[int] = None,
        policy_kernel_type: Optional[str] = None,
        input_dtypes: Optional[List[str]] = None,
    ) -> Optional[QueryResult]:
        effective_tc_input_count = tc_input_count if tc_input_count is not None else len(input_shapes)
        if kernel_type in _INTERPOLATION_MATMUL_KERNELS:
            target = self._build_compute_target_from_shapes(
                kernel_type,
                input_shapes,
                dtype_str,
                tc_input_count=effective_tc_input_count,
                query_mode="compute",
            )
            if target is None:
                self._record_miss(
                    "compute_target_unavailable",
                    kernel_type=kernel_type,
                    interpolation_path="composite_compute",
                )
                return None
            return self._interpolate_compute_target(
                target,
                effective_tc_input_count,
                fallback_from="composite",
                interpolation_path="composite_compute",
            )

        target, reason = self._build_generic_compute_target_from_shapes_with_reason(
            kernel_type,
            input_shapes,
            dtype_str,
            dtype_values=input_dtypes,
            tc_input_count=effective_tc_input_count,
            query_mode="compute",
            policy_kernel_type=policy_kernel_type,
        )
        if target is None:
            self._record_miss(
                reason or "compute_target_unavailable",
                kernel_type=kernel_type,
                interpolation_path="composite_compute_1d",
            )
            return None
        return self._interpolate_generic_compute_target(
            target,
            effective_tc_input_count,
            fallback_from="composite",
            interpolation_path="composite_compute_1d",
            policy_kernel_type=policy_kernel_type,
        )

    def _interpolate_attention_by_params(
        self,
        kernel_type: str | list[str],
        params: Dict,
        dtype_str: str,
    ) -> Optional[QueryResult]:
        """Interpolate attention sub-kernel using enriched CSV by explicit params.

        params: {q_shape_3d, avg_seq_len, sparse_mode->, num_kv_heads->}
        """
        kernel_types = [kernel_type] if isinstance(kernel_type, str) else list(kernel_type)
        for kt in kernel_types:
            result = self._interpolate_attention_by_params_one(kt, params, dtype_str)
            if result is not None:
                return result
        return None

    def _interpolate_attention_by_params_one(
        self,
        kernel_type: str,
        params: Dict,
        dtype_str: str,
    ) -> Optional[QueryResult]:
        if kernel_type in _RUNTIME_ATTENTION_KERNELS:
            return self._interpolate_runtime_attention_by_params_one(
                kernel_type,
                params,
                dtype_str,
                include_sparse_fields=False,
            )
        if kernel_type in _SPARSE_RUNTIME_ATTENTION_KERNELS:
            return self._interpolate_runtime_attention_by_params_one(
                kernel_type,
                params,
                dtype_str,
                include_sparse_fields=True,
            )
        index = self._get_attention_index(kernel_type)
        if index is None:
            self._record_miss(
                "attention_index_unavailable",
                kernel_type=kernel_type,
                interpolation_path="composite_attention",
            )
            return None
        target = self._build_attention_target_from_params(kernel_type, params, dtype_str)
        if target is None:
            self._record_miss(
                "attention_target_unavailable",
                kernel_type=kernel_type,
                interpolation_path="composite_attention",
            )
            return None
        return self._interpolate_attention_target(
            target,
            fallback_from="composite",
            interpolation_path="composite_attention",
        )

    def _interpolate_runtime_attention_by_params_one(
        self,
        kernel_type: str,
        params: Dict[str, Any],
        dtype_str: str,
        *,
        include_sparse_fields: bool,
    ) -> Optional[QueryResult]:
        if include_sparse_fields:
            index, rejected_reasons = self._get_sparse_attention_index(kernel_type)
            axis_groups = _SPARSE_ATTENTION_AXIS_GROUPS
            interpolation_path = "sparse_attention"
        else:
            index, rejected_reasons = self._get_lightning_indexer_index(kernel_type)
            axis_groups = _LIGHTNING_INDEXER_AXIS_GROUPS
            interpolation_path = "lightning_indexer"
        if index is None:
            self._record_miss(
                "csv_not_found",
                kernel_type=kernel_type,
                interpolation_path=interpolation_path,
            )
            return None
        target = self._build_runtime_attention_target_from_params(
            kernel_type,
            params,
            dtype_str,
            include_sparse_fields=include_sparse_fields,
        )
        if target is None:
            self._record_miss(
                f"{interpolation_path}_target_unextractable",
                kernel_type=kernel_type,
                rejected_reasons=rejected_reasons,
            )
            return None

        attempts: list[dict[str, Any]] = []
        candidate_groups = index.candidate_groups_matching(target.regime_key)
        if not candidate_groups:
            attempts.append({"status": "regime_key_unmatched", "target_regime": dict(target.regime_key)})
        override = self._kernel_overrides.get(kernel_type, {})
        for candidate_group in candidate_groups:
            for latency_column_group, candidate_subset in self._latency_column_pure_candidate_group_attempts(
                candidate_group
            ):
                result = candidate_subset.interpolate(
                    target.axes,
                    axis_groups,
                    max_interpolation_dim=override.get("max_interpolation_dim"),
                    fallback_from="composite",
                    extra_details={
                        "kernel_type": kernel_type,
                        "query_mode": target.query_mode,
                        "interpolation_path": interpolation_path,
                        "attention_axes": dict(target.axes),
                        "phase": target.metadata["phase"],
                        "latency_column_group": latency_column_group,
                        "rejected_reasons": rejected_reasons,
                    },
                )
                if result is not None:
                    return self._query_result_from_interpolation(target, result)
                attempts.append(
                    {
                        "status": "candidate_group_failed",
                        "regime_key": dict(candidate_subset.regime_key),
                        "latency_column_group": latency_column_group,
                        "diagnostics": candidate_subset.last_diagnostics,
                    }
                )
        self._record_miss(
            self._candidate_failure_reason(
                f"{interpolation_path}_interpolation_failed",
                attempts[-1].get("diagnostics") if attempts else {},
            ),
            kernel_type=kernel_type,
            query_mode=target.query_mode,
            candidate_count=len(index.points),
            rejected_reasons=rejected_reasons,
            attempts=attempts,
            target_axes=target.axes,
        )
        return None

    # ---- Elementwise interpolation ----

    @staticmethod
    def _elementwise_input_role(input_shape: tuple[int, ...], output_shape: tuple[int, ...]) -> str:
        if not input_shape:
            return "scalar"
        if input_shape == output_shape:
            return "full"
        if len(input_shape) < len(output_shape) and input_shape == output_shape[-len(input_shape) :]:
            return "broadcast"
        if all(dim == 1 for dim in input_shape):
            return "scalar"
        return "unknown"

    @classmethod
    def _elementwise_input_signature(
        cls,
        input_shapes: list[tuple[int, ...]],
        output_shape: tuple[int, ...],
    ) -> Optional[tuple[tuple[str, tuple[int, ...]], ...]]:
        if not input_shapes:
            return None
        signature = []
        for shape in input_shapes:
            logical_shape = tuple(_strip_batch_dim(tuple(shape)))
            role = cls._elementwise_input_role(logical_shape, output_shape)
            if role == "full":
                signature_shape = logical_shape[1:]
            elif role == "scalar":
                signature_shape = ()
            elif role == "unknown" and logical_shape and output_shape and logical_shape[0] == output_shape[0]:
                signature_shape = logical_shape[1:]
            else:
                signature_shape = logical_shape
            signature.append((role, signature_shape))
        return tuple(signature)

    def _candidate_from_elementwise_row(
        self,
        row: Any,
        kernel_type: str,
        latency_col: str,
        row_index: int,
        tc_dtype_str: str,
    ) -> Optional[CandidatePoint]:
        csv_input_shapes = _parse_shape_str(str(row.get("Input Shapes", "")), preserve_empty_slots=False)
        csv_out_shapes = _parse_shape_str(str(row.get("Output Shapes", "")))
        csv_out_dtypes = _parse_str_list(str(row.get("Output Data Types", "")))
        if not csv_out_shapes:
            return None

        csv_shape = _strip_batch_dim(tuple(csv_out_shapes[0]))
        if not csv_shape:
            return None

        latency, latency_meta = self._candidate_latency(row, kernel_type, latency_col)
        if latency is None:
            return None

        csv_dtype_str = csv_out_dtypes[0] if csv_out_dtypes else None
        if not csv_dtype_str or not tc_dtype_str or csv_dtype_str != tc_dtype_str:
            return None

        input_shapes = [_strip_batch_dim(tuple(shape)) for shape in csv_input_shapes]
        axes = self._elementwise_axes_from_shapes(input_shapes, csv_shape)
        if axes is None:
            return None
        broadcast_pattern = self._elementwise_broadcast_pattern(csv_shape, input_shapes)
        regime_key = make_regime_key(
            [
                ("kernel_type", kernel_type),
                ("query_mode", "elementwise"),
                ("output_rank", len(csv_shape)),
                ("input_count", len(input_shapes)),
                ("output_dtype", csv_dtype_str),
                ("broadcast_pattern", broadcast_pattern),
            ]
        )
        return CandidatePoint(
            kernel_type=kernel_type,
            axes=axes,
            latency_us=latency,
            regime_key=regime_key,
            input_shapes=input_shapes or [csv_shape],
            input_dtypes=[csv_dtype_str],
            row_index=row_index,
            row_meta={
                **latency_meta,
                "csv_output_dtype": csv_dtype_str,
                "target_output_dtype": tc_dtype_str,
                "output_shape": csv_shape,
                "broadcast_pattern": broadcast_pattern,
                "elementwise_axes": dict(axes),
            },
        )

    def _get_elementwise_index(self, kernel_type: str, tc_dtype_str: Optional[str]) -> Optional[CandidateIndex]:
        df = self.base._load_csv(kernel_type)
        if df is None:
            return None
        cache_key = (
            "elementwise",
            kernel_type,
            tc_dtype_str or "",
            self._dataframe_fingerprint(df),
            self._policy_hash,
        )
        if cache_key in self._elementwise_index_cache:
            return self._elementwise_index_cache[cache_key]

        latency_col = self.base._latency_col(df)
        index, _rejected_reasons = self._build_candidate_index(
            df,
            lambda row, row_index: (
                self._candidate_from_elementwise_row(row, kernel_type, latency_col, row_index, tc_dtype_str),
                None,
            ),
        )
        self._elementwise_index_cache[cache_key] = index
        return index

    def _interpolate_elementwise(
        self,
        op_invoke_info: "OpInvokeInfo",
        mapping: dict,
        *,
        fallback_from: str = "exact_miss",
    ) -> Optional[QueryResult]:
        """Interpolate elementwise ops using guarded 1D total-I/O work."""
        kernel_type = mapping.get("kernel_type")
        if not kernel_type:
            return None
        kernel_types = [kernel_type]
        for alt in mapping.get("alternate_kernel_types", []):
            if alt not in kernel_types:
                kernel_types.append(alt)

        attempts: list[dict[str, Any]] = []
        for kt in kernel_types:
            result = self._interpolate_elementwise_kernel(
                op_invoke_info,
                mapping,
                kt,
                fallback_from=fallback_from,
            )
            if result is not None:
                return result
            attempts.append(
                {
                    "kernel_type": kt,
                    "status": self.last_miss_reason or "candidate_group_failed",
                    "miss_details": self.last_miss_details,
                }
            )

        if len(attempts) > 1:
            self._record_miss(
                "elementwise_interpolation_failed",
                attempted_kernel_types=kernel_types,
                attempts=attempts,
            )
        return None

    def _interpolate_elementwise_kernel(
        self,
        op_invoke_info: "OpInvokeInfo",
        mapping: dict,
        kernel_type: str,
        *,
        fallback_from: str,
    ) -> Optional[QueryResult]:
        """Interpolate one concrete elementwise kernel type."""
        override = self._kernel_overrides.get(kernel_type, {})

        out = self._first_output_tensor(op_invoke_info)
        if out is None:
            self._record_miss("elementwise_output_unavailable", kernel_type=kernel_type)
            return None

        output_shape = _strip_batch_dim(tuple(out.shape))
        if len(output_shape) < 1:
            self._record_miss("elementwise_output_shape_unavailable", kernel_type=kernel_type)
            return None
        tc_dtype_str = DTYPE_MAP.get(out.dtype)
        tc_inputs = self.base._extract_tensor_inputs(op_invoke_info)
        input_shapes = [_strip_batch_dim(tuple(shape)) for shape, _ in tc_inputs]
        target_axes = self._elementwise_axes_from_shapes(input_shapes, output_shape)
        if target_axes is None:
            self._record_miss("elementwise_shape_invalid", kernel_type=kernel_type)
            return None
        broadcast_pattern = self._elementwise_broadcast_pattern(output_shape, input_shapes)

        target = InterpolationTarget(
            func_name=_normalize_func_name(op_invoke_info.func),
            kernel_type=kernel_type,
            axes=target_axes,
            regime_key=make_regime_key(
                [
                    ("kernel_type", kernel_type),
                    ("query_mode", "elementwise"),
                    ("output_rank", len(output_shape)),
                    ("input_count", len(input_shapes)),
                    ("output_dtype", tc_dtype_str or ""),
                    ("broadcast_pattern", broadcast_pattern),
                ]
            ),
            tc_shapes=[tuple(output_shape)],
            input_dtypes=[tc_dtype_str] if tc_dtype_str else [],
            query_mode="elementwise",
        )
        index = self._get_elementwise_index(kernel_type, tc_dtype_str)
        if index is None:
            self._record_miss(
                "elementwise_csv_not_found",
                kernel_type=kernel_type,
                interpolation_path="elementwise_1d",
            )
            return None

        candidate_groups = index.candidate_groups_matching(target.regime_key)
        candidate_count = sum(g.point_count if hasattr(g, "point_count") else len(g.points) for g in candidate_groups)
        if not candidate_groups:
            self._record_miss(
                "insufficient_filtered_candidates",
                kernel_type=kernel_type,
                query_mode="elementwise",
                interpolation_path="elementwise_1d",
                target=float(target_axes.get("io_numel", 0.0)),
                target_axes=target_axes,
                target_regime_key=dict(target.regime_key),
                candidate_count=candidate_count,
            )
            return None

        attempts: list[dict[str, Any]] = []
        for candidate_group in candidate_groups:
            for latency_column_group, candidate_subset in self._latency_column_pure_candidate_group_attempts(
                candidate_group
            ):
                result = candidate_subset.interpolate(
                    target.axes,
                    _ELEMENTWISE_AXIS_GROUPS,
                    max_interpolation_dim=override.get("max_interpolation_dim"),
                    fallback_from=fallback_from,
                    extra_details={
                        "kernel_type": kernel_type,
                        "query_mode": "elementwise",
                        "interpolation_path": "elementwise_1d",
                        "latency_column_group": latency_column_group,
                        "csv_output_dtype": dict(candidate_subset.regime_key).get("output_dtype"),
                        "target_elementwise_axes": dict(target.axes),
                    },
                )
                if result is None:
                    attempts.append(
                        {
                            "regime_key": dict(candidate_subset.regime_key),
                            "latency_column_group": latency_column_group,
                            "diagnostics": candidate_subset.last_diagnostics,
                        }
                    )
                    continue
                details = dict(result.details)
                details["dtype_scaled"] = False
                details["latency_column_group"] = latency_column_group
                result = replace(result, details=details)
                return self._query_result_from_interpolation(target, result)

        self._record_miss(
            self._candidate_failure_reason(
                "candidate_group_failed", attempts[-1].get("diagnostics") if attempts else {}
            ),
            kernel_type=kernel_type,
            query_mode="elementwise",
            interpolation_path="elementwise_1d",
            target=float(target_axes.get("io_numel", 0.0)),
            target_axes=target_axes,
            target_regime_key=dict(target.regime_key),
            candidate_count=candidate_count,
            attempts=attempts,
        )
        return None
