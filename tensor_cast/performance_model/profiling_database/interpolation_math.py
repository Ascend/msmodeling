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

"""Stateless math helpers for profiling interpolation."""

from __future__ import annotations

from bisect import bisect_left
import logging
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def validate_positive_latency(value: Any, *, min_latency_us: float = 0.0) -> bool:
    """Return True when value is finite and greater than a lower bound."""
    try:
        latency = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(latency) and latency > float(min_latency_us)


def validate_interpolated_latency(
    value: Any,
    candidate_latencies: Optional[Sequence[float]] = None,
) -> bool:
    """Return True when an interpolated latency is finite and positive."""
    if not validate_positive_latency(value):
        return False

    if candidate_latencies is None:
        return True

    return any(validate_positive_latency(latency) for latency in candidate_latencies)


def find_boundary(values: Sequence[float], target: float) -> Optional[tuple[float, float]]:
    """Find the closest lower/upper boundary values containing target.

    Returns None when target is outside the measured range. Phase 1 does not
    extrapolate.
    """
    finite_values = sorted({float(v) for v in values if math.isfinite(float(v))})
    if not finite_values or not math.isfinite(float(target)):
        return None

    below = [v for v in finite_values if v <= target]
    above = [v for v in finite_values if v >= target]
    if not below or not above:
        return None
    return max(below), min(above)


def find_boundary_sorted(sorted_values: Sequence[float], target: float) -> Optional[tuple[float, float]]:
    """Find the closest lower/upper boundary in an ascending sequence of finite floats."""
    if len(sorted_values) == 0:
        return None
    target_value = float(target)
    if not math.isfinite(target_value) or target_value < sorted_values[0] or target_value > sorted_values[-1]:
        return None
    index = bisect_left(sorted_values, target_value)
    upper = float(sorted_values[index])
    return (upper, upper) if upper == target_value else (float(sorted_values[index - 1]), upper)


def linear_interp(x: float, x0: float, y0: float, x1: float, y1: float) -> float:
    """One-dimensional linear interpolation."""
    if x1 == x0:
        return float(y0)
    t = (x - x0) / (x1 - x0)
    return float(y0 + t * (y1 - y0))


def _import_linear_nd_interpolator() -> tuple[Any, Optional[dict[str, Any]]]:
    try:
        from scipy.interpolate import LinearNDInterpolator
    except ImportError as exc:
        logger.debug("griddata_linear_interp scipy unavailable; falling back to analytic path", exc_info=True)
        return None, {"failure_reason": "scipy_unavailable", "exception_type": type(exc).__name__}
    return LinearNDInterpolator, None


def _log_scipy_exception(exc: Exception, point_count: int) -> None:
    if isinstance(exc, MemoryError):
        logger.warning("griddata_linear_interp encountered MemoryError with %d points; falling back", point_count)
        logger.debug("griddata_linear_interp MemoryError details", exc_info=exc)
    else:
        logger.debug("griddata_linear_interp scipy exception; falling back to analytic path", exc_info=exc)


class PreparedGridInterpolator:
    """Reusable 2D/3D SciPy Delaunay linear interpolator over a fixed point grid."""

    def __init__(
        self, points: Sequence[Sequence[float]], values: Sequence[float], *, _interpolator_cls: Any = None
    ) -> None:
        self._dim = self._point_count = 0
        self._interpolator: Any = None
        self._has_positive_value = self.retryable_failure = False
        self._build_failure: Optional[tuple[int, dict[str, Any]]] = None

        if _interpolator_cls is None:
            interpolator_cls, imp_err = _import_linear_nd_interpolator()
            if imp_err is not None:
                self._build_failure = (1, imp_err)
                return
            pts = np.array(points, dtype=float, copy=True)
            vals = np.array(values, dtype=float, copy=True)
            if pts.ndim != 2 or vals.ndim != 1:
                self._build_failure = (2, {"failure_reason": "invalid_array_rank"})
                return
            self._dim, self._point_count = int(pts.shape[1]), len(pts)
            if len(pts) != len(vals):
                self._build_failure = (3, {"failure_reason": "shape_mismatch"})
            elif self._dim not in (2, 3) or len(pts) < self._dim + 1:
                self._build_failure = (4, {"failure_reason": "insufficient_points"})
            elif not np.isfinite(pts).all() or not np.isfinite(vals).all():
                self._build_failure = (5, {"failure_reason": "non_finite_input"})
            if self._build_failure is not None:
                return
        else:
            interpolator_cls, pts, vals = _interpolator_cls, points, values  # type: ignore[assignment]
            self._dim, self._point_count = int(pts.shape[1]), len(pts)

        if np.linalg.matrix_rank(pts - pts[0]) < self._dim:
            self._build_failure = (6, {"failure_reason": "degenerate_point_cloud"})
            return
        try:
            interpolator = interpolator_cls(pts, vals)
        except Exception as exc:
            _log_scipy_exception(exc, self._point_count)
            self._build_failure = (7, {"failure_reason": "scipy_exception", "exception_type": type(exc).__name__})
            self.retryable_failure = isinstance(exc, MemoryError)
            return
        self._interpolator = interpolator
        self._has_positive_value = bool(np.any(vals > 0.0))

    @property
    def ready(self) -> bool:
        return self._interpolator is not None

    def query(
        self, target: Sequence[float], *, return_details: bool = False
    ) -> Optional[float] | tuple[Optional[float], dict[str, Any]]:
        """Evaluate linear interpolation at target using the cached triangulation."""
        stage, fdet = self._build_failure or (0, None)
        if stage == 1:
            return (None, dict(fdet or {})) if return_details else None
        t = np.asarray(target, dtype=float)
        if t.ndim != 1:
            err: dict[str, Any] = {"failure_reason": "invalid_array_rank"}
        elif stage == 2:
            err = dict(fdet or {})
        elif self._dim != t.shape[0]:
            err = {"failure_reason": "shape_mismatch"}
        elif stage in (3, 4):
            err = dict(fdet or {})
        elif not np.isfinite(t).all():
            err = {"failure_reason": "non_finite_input"}
        else:
            return self._query_validated(t, return_details=return_details)
        return (None, err) if return_details else None

    def _query_validated(
        self, target_array: np.ndarray, *, return_details: bool = False
    ) -> Optional[float] | tuple[Optional[float], dict[str, Any]]:
        if self._build_failure is not None:
            return (None, dict(self._build_failure[1])) if return_details else None
        try:
            result = self._interpolator(target_array.reshape(1, -1))
            simplex_index = int(self._interpolator.tri.find_simplex(target_array))
        except Exception as exc:
            _log_scipy_exception(exc, self._point_count)
            err = {"failure_reason": "scipy_exception", "exception_type": type(exc).__name__}
            return (None, err) if return_details else None
        if result is None or len(result) == 0:
            return (None, {"failure_reason": "empty_result"}) if return_details else None
        latency = float(result[0])
        if simplex_index < 0 or not math.isfinite(latency):
            return (None, {"failure_reason": "outside_convex_hull"}) if return_details else None
        details: dict[str, Any] = {}
        if return_details:
            dim, tri = self._dim, self._interpolator.tri
            t = tri.transform[simplex_index]
            b = np.dot(t[:dim], target_array - t[dim])
            details["simplex_vertex_indices"] = tri.simplices[simplex_index].tolist()
            details["barycentric_weights"] = np.append(b, 1.0 - b.sum()).tolist()
        if not (validate_positive_latency(latency) and self._has_positive_value):
            details["failure_reason"] = "latency_guard_rejected"
            return (None, details) if return_details else None
        return (latency, details) if return_details else latency


def griddata_linear_interp(
    points: Sequence[Sequence[float]],
    values: Sequence[float],
    target: Sequence[float],
    *,
    return_details: bool = False,
) -> Optional[float] | tuple[Optional[float], dict[str, Any]]:
    """Linear 2D/3D interpolation through SciPy Delaunay simplices.

    Returns None for invalid data, degenerate point clouds, target outside the
    convex hull, scipy numerical failures, NaN, Inf, or negative latency.
    """
    details: dict[str, Any] = {}
    interpolator_cls, import_failure = _import_linear_nd_interpolator()
    if import_failure is not None:
        return (None, dict(import_failure)) if return_details else None

    point_array = np.asarray(points, dtype=float)
    value_array = np.asarray(values, dtype=float)
    target_array = np.asarray(target, dtype=float)

    if point_array.ndim != 2 or value_array.ndim != 1 or target_array.ndim != 1:
        details["failure_reason"] = "invalid_array_rank"
        return (None, details) if return_details else None
    if len(point_array) != len(value_array) or point_array.shape[1] != target_array.shape[0]:
        details["failure_reason"] = "shape_mismatch"
        return (None, details) if return_details else None
    dim = point_array.shape[1]
    if dim not in (2, 3) or len(point_array) < dim + 1:
        details["failure_reason"] = "insufficient_points"
        return (None, details) if return_details else None
    if not np.isfinite(point_array).all() or not np.isfinite(value_array).all() or not np.isfinite(target_array).all():
        details["failure_reason"] = "non_finite_input"
        return (None, details) if return_details else None

    prepared = PreparedGridInterpolator(point_array, value_array, _interpolator_cls=interpolator_cls)
    return prepared._query_validated(target_array, return_details=return_details)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def build_interpolation_details(
    *,
    method: str,
    interpolation_dim: int,
    axes: Sequence[str],
    target: Mapping[str, float],
    axis_boundary: Mapping[str, tuple[float, float]],
    candidate_points: Sequence[Mapping[str, float]],
    candidate_count: int,
    confidence: float,
    fallback_from: str = "exact_miss",
    exact_fields: Optional[Mapping[str, Any]] = None,
    axis_transform: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict:
    """Build a serializable details dict for QueryResult."""
    details = {
        "method": method,
        "interpolation_dim": interpolation_dim,
        "axes": list(axes),
        "target": dict(target),
        "axis_boundary": {axis: list(bounds) for axis, bounds in axis_boundary.items()},
        "candidate_points": list(candidate_points),
        "candidate_count": int(candidate_count),
        "confidence": float(confidence),
        "fallback_from": fallback_from,
    }
    if exact_fields:
        details["exact_fields"] = dict(exact_fields)
    if axis_transform:
        details["axis_transform"] = axis_transform
    if extra:
        details.update(extra)
    return _jsonable(details)
