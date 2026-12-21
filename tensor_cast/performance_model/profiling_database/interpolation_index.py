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

"""Candidate point indexes for profiling interpolation."""

from __future__ import annotations

from collections import OrderedDict
import copy
import math
from numbers import Real
import statistics
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from .interpolation_math import (
    PreparedGridInterpolator,
    build_interpolation_details,
    find_boundary_sorted,
    linear_interp,
    validate_interpolated_latency,
    validate_positive_latency,
)


RegimeKey = tuple[tuple[str, Any], ...]
_EMPTY_FROZENSET: frozenset[str] = frozenset()
_MAX_MATCH_CACHE_ENTRIES = 4096
_MAX_EXACT_SLICE_CACHE_ENTRIES = 2048
_MAX_MATCHER_SLICE_CACHE_ENTRIES = 2048


@dataclass
class CandidatePoint:
    kernel_type: str
    axes: dict[str, float]
    latency_us: float
    regime_key: RegimeKey
    input_shapes: list[tuple[int, ...]] = field(default_factory=list)
    input_dtypes: list[str] = field(default_factory=list)
    input_formats: list[str] = field(default_factory=list)
    row_index: int = -1
    row_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class InterpolationTarget:
    func_name: str
    kernel_type: str
    axes: dict[str, float]
    regime_key: RegimeKey
    tc_shapes: list[tuple[int, ...]] = field(default_factory=list)
    input_dtypes: list[str] = field(default_factory=list)
    query_mode: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class InterpolationResult:
    latency_us: float
    confidence: float
    method: str
    interpolation_dim: int
    axes: tuple[str, ...]
    details: dict[str, Any]
    shape_match_rule: str
    matched_points: list[CandidatePoint]


def make_regime_key(fields: Mapping[str, Any] | Iterable[tuple[str, Any]]) -> RegimeKey:
    """Build a stable tuple key from ordered fields."""
    if isinstance(fields, Mapping):
        items = fields.items()
    else:
        items = fields
    return tuple((str(k), _freeze_value(v)) for k, v in items)


def _freeze_value(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple((str(k), _freeze_value(v)) for k, v in sorted(value.items()))
    if isinstance(value, list):
        return tuple(_freeze_value(v) for v in value)
    if isinstance(value, tuple):
        return tuple(_freeze_value(v) for v in value)
    return value


def _key_dict(key: RegimeKey) -> dict[str, Any]:
    return {name: value for name, value in key}


def _clone_candidate_point(pt: CandidatePoint) -> CandidatePoint:
    c = copy.copy(pt)
    c.axes, c.input_shapes = dict(pt.axes), list(pt.input_shapes)
    c.input_dtypes, c.input_formats = list(pt.input_dtypes), list(pt.input_formats)
    c.row_meta = copy.deepcopy(pt.row_meta) if pt.row_meta else {}
    return c


def _has_nan(values: tuple[Any, ...]) -> bool:
    return any(isinstance(value, Real) and value != value for value in values)


def _lru_get(cache: OrderedDict[Any, Any], lock: threading.Lock, key: Any) -> tuple[Any, bool]:
    with lock:
        try:
            value = cache.get(key)
        except TypeError:
            return None, False
        if value is not None:
            cache.move_to_end(key)
        return value, True


def _lru_put(cache: OrderedDict[Any, Any], lock: threading.Lock, key: Any, value: Any, max_entries: int) -> None:
    with lock:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > max_entries:
            cache.popitem(last=False)


def _split_fixed_axes(
    target_axes: Mapping[str, float], selected: set[str], axis_matchers: Any
) -> tuple[tuple[str, ...], list[tuple[str, Callable[[float, float], bool]]], tuple[Any, ...]]:
    fixed = [a for a in target_axes if a not in selected]
    matchers = [(a, axis_matchers[a]) for a in fixed if axis_matchers and axis_matchers.get(a) is not None]
    matcher_set = {a for a, _ in matchers}
    exact_fixed = tuple(sorted(a for a in fixed if a not in matcher_set))
    return exact_fixed, matchers, tuple(target_axes[a] for a in exact_fixed)


class _CandidateSlice:
    """Lazily cached per-slice interpolation structures for one axis projection."""

    __slots__ = ("_axis_sorted_values", "_grid_data", "_prepared_grid", "candidates", "selected_axes")

    def __init__(self, selected_axes: tuple[str, ...], candidates: tuple[CandidatePoint, ...]) -> None:
        self.selected_axes, self.candidates = selected_axes, candidates
        self._axis_sorted_values: Optional[dict[str, tuple[float, ...]]] = None
        self._grid_data: Optional[tuple[dict[tuple[float, ...], CandidatePoint], dict[str, Any]]] = None
        self._prepared_grid: Optional[tuple[PreparedGridInterpolator, tuple[CandidatePoint, ...]]] = None

    def bounds_for_target(self, target_axes: Mapping[str, float]) -> Optional[dict[str, tuple[float, float]]]:
        if self._axis_sorted_values is None:
            self._axis_sorted_values = {
                a: tuple(sorted({v for pt in self.candidates if math.isfinite(v := float(pt.axes[a]))}))
                for a in self.selected_axes
            }
        bounds: dict[str, tuple[float, float]] = {}
        for axis in self.selected_axes:
            if (b := find_boundary_sorted(self._axis_sorted_values[axis], float(target_axes[axis]))) is None:
                return None
            bounds[axis] = b
        return bounds

    def _get_grid_data(self) -> tuple[dict[tuple[float, ...], CandidatePoint], dict[str, Any]]:
        if self._grid_data is not None:
            return self._grid_data
        axes, dim = self.selected_axes, len(self.selected_axes)
        by_coord = CandidateGroup._point_map(self.candidates, axes)
        axis_counts = {axes[i]: len({coord[i] for coord in by_coord}) for i in range(dim)}
        deg = tuple(a for a, cnt in axis_counts.items() if cnt < 2)
        reason = "unique_point_count_lt_min" if len(by_coord) < dim + 1 else ("degenerate_axes" if deg else None)
        quality: dict[str, Any] = {
            "unique_point_count": len(by_coord),
            "min_unique_point_count": dim + 1,
            "axis_unique_counts": axis_counts,
            "degenerate_axes": deg,
            "rejected": reason is not None,
            "rejected_reason": reason,
        }
        grid_data = self._grid_data = (by_coord, quality)
        return grid_data

    def copy_grid_quality(self) -> dict[str, Any]:
        _, q = self._get_grid_data()
        return {**q, "axis_unique_counts": dict(q["axis_unique_counts"]), "degenerate_axes": list(q["degenerate_axes"])}

    def try_1d(
        self, target_axes: Mapping[str, float], bounds: Mapping[str, tuple[float, float]]
    ) -> Optional[tuple[float, list[CandidatePoint]]]:
        by_coord, _ = self._get_grid_data()
        axis = self.selected_axes[0]
        lo, hi = bounds[axis]
        lo_pt, hi_pt = by_coord.get((lo,)), by_coord.get((hi,))
        if lo_pt is None or hi_pt is None:
            return None
        lat = linear_interp(float(target_axes[axis]), lo, lo_pt.latency_us, hi, hi_pt.latency_us)
        return lat, ([lo_pt] if lo == hi else [lo_pt, hi_pt])

    def try_griddata(
        self, target_axes: Mapping[str, float]
    ) -> tuple[Optional[tuple[float, list[CandidatePoint]]], dict[str, Any]]:
        cached = self._prepared_grid
        if cached is None:
            by_coord, _ = self._get_grid_data()
            unique_pts = tuple(by_coord.values())
            prepared = PreparedGridInterpolator(list(by_coord), [pt.latency_us for pt in unique_pts])
            if not prepared.retryable_failure:
                self._prepared_grid = (prepared, unique_pts)
        else:
            prepared, unique_pts = cached
        latency, details = prepared.query(tuple(float(target_axes[a]) for a in self.selected_axes), return_details=True)
        if latency is None:
            return None, details
        return (latency, [unique_pts[int(i)] for i in details.get("simplex_vertex_indices", [])]), details


class CandidateGroup:
    """Candidate points in one exact/regime group."""

    _CONFIDENCE_BY_DIM = {1: 0.70, 2: 0.65, 3: 0.60}

    def __init__(
        self,
        regime_key: RegimeKey,
        points: Sequence[CandidatePoint],
    ):
        self.regime_key = regime_key
        self._points: tuple[CandidatePoint, ...] = ()
        self.last_diagnostics: dict[str, Any] = {}
        self._valid_points: tuple[CandidatePoint, ...] = ()
        self._bucket_indexes: dict[Any, dict[tuple[Any, ...], tuple[CandidatePoint, ...]]] = {}
        self._exact_slice_cache: OrderedDict[Any, _CandidateSlice] = OrderedDict()
        self._slice_by_points_cache: OrderedDict[Any, _CandidateSlice] = OrderedDict()
        self._slice_cache_lock = threading.Lock()
        self._derived_cache: dict[str, Any] = {}
        self.replace_points(points)

    @property
    def points(self) -> list[CandidatePoint]:
        return [_clone_candidate_point(point) for point in self._points]

    @property
    def point_count(self) -> int:
        return len(self._points)

    def replace_points(self, points: Sequence[CandidatePoint]) -> None:
        self._points = tuple(_clone_candidate_point(point) for point in points)
        self._valid_points = tuple(pt for pt in self._points if validate_positive_latency(pt.latency_us))
        self._bucket_indexes.clear()
        with self._slice_cache_lock:
            self._exact_slice_cache.clear()
            self._slice_by_points_cache.clear()
        self._derived_cache.clear()

    def interpolate(
        self,
        target_axes: Mapping[str, float],
        axis_groups: Sequence[Sequence[str]],
        *,
        fallback_from: str = "exact_miss",
        axis_transform: Optional[str] = None,
        max_interpolation_dim: Optional[int] = None,
        extra_details: Optional[Mapping[str, Any]] = None,
        axis_matchers: Optional[Mapping[str, Callable[[float, float], bool]]] = None,
    ) -> Optional[InterpolationResult]:
        attempts: list[dict[str, Any]] = []
        for axis_group in axis_groups:
            axes = tuple(axis_group)
            if len(axes) == 0 or len(axes) > 3:
                continue
            if max_interpolation_dim is not None and len(axes) > int(max_interpolation_dim):
                attempts.append({"axes": list(axes), "status": "interpolation_dim_disabled"})
                continue
            if any(axis not in target_axes for axis in axes):
                attempts.append({"axes": list(axes), "status": "missing_target_axis"})
                continue

            slice_obj, candidate_count = self._resolve_slice(target_axes, axes, axis_matchers=axis_matchers)
            if slice_obj is None:
                attempts.append(
                    {
                        "axes": list(axes),
                        "status": "insufficient_filtered_candidates",
                        "candidate_count": candidate_count,
                    }
                )
                continue

            candidates = slice_obj.candidates
            bounds = slice_obj.bounds_for_target(target_axes)
            if bounds is None:
                attempts.append(
                    {
                        "axes": list(axes),
                        "status": "outside_axis_boundary",
                        "candidate_count": len(candidates),
                    }
                )
                continue

            if len(axes) == 1:
                linear = slice_obj.try_1d(target_axes, bounds)
                if linear is None:
                    attempts.append(
                        {
                            "axes": list(axes),
                            "status": "boundary_point_missing",
                            "candidate_count": len(candidates),
                        }
                    )
                    continue
                latency, matched_points = linear
                result = self._build_result(
                    latency,
                    "linear_1d",
                    axes,
                    target_axes,
                    bounds,
                    candidates,
                    matched_points,
                    fallback_from,
                    axis_transform,
                    extra_details,
                )
                if result is not None:
                    self.last_diagnostics = {
                        "attempts": attempts,
                        "selected_axes": list(axes),
                        "status": "success",
                    }
                    return result
                attempts.append(
                    {
                        "axes": list(axes),
                        "status": "latency_guard_rejected",
                        "candidate_count": len(candidates),
                    }
                )

            if len(axes) >= 2:
                grid_quality = slice_obj.copy_grid_quality()
                if grid_quality["rejected"]:
                    attempts.append(
                        {
                            "axes": list(axes),
                            "status": "grid_structure_rejected",
                            "candidate_count": len(candidates),
                            "quality": grid_quality,
                        }
                    )
                    continue
                griddata, grid_details = slice_obj.try_griddata(target_axes)
                if griddata is not None:
                    latency, matched_points = griddata
                    grid_extra = {
                        **(extra_details or {}),
                        "grid_quality": grid_quality,
                        "simplex": grid_details,
                    }
                    result = self._build_result(
                        latency,
                        "griddata_linear",
                        axes,
                        target_axes,
                        bounds,
                        candidates,
                        matched_points,
                        fallback_from,
                        axis_transform,
                        grid_extra,
                    )
                    if result is not None:
                        self.last_diagnostics = {
                            "attempts": attempts,
                            "selected_axes": list(axes),
                            "status": "success",
                        }
                        return result
                    attempts.append(
                        {
                            "axes": list(axes),
                            "status": "latency_guard_rejected",
                            "candidate_count": len(candidates),
                        }
                    )
                else:
                    attempts.append(
                        {
                            "axes": list(axes),
                            "status": grid_details.get("failure_reason", "griddata_failed"),
                            "candidate_count": len(candidates),
                            "griddata": grid_details,
                        }
                    )

        self.last_diagnostics = {"attempts": attempts, "status": "failed"}
        return None

    def _get_bucket_index(
        self, required_axes: tuple[str, ...], exact_fixed_axes: tuple[str, ...]
    ) -> dict[tuple[Any, ...], tuple[CandidatePoint, ...]]:
        schema = (required_axes, exact_fixed_axes)
        if (existing := self._bucket_indexes.get(schema)) is not None:
            return existing
        raw: dict[tuple[Any, ...], list[CandidatePoint]] = {}
        all_req = required_axes + exact_fixed_axes
        for pt in self._valid_points:
            if any(a not in pt.axes for a in all_req) or _has_nan(fkey := tuple(pt.axes[a] for a in exact_fixed_axes)):
                continue
            try:
                raw.setdefault(fkey, []).append(pt)
            except TypeError:
                continue
        buckets = self._bucket_indexes[schema] = {k: tuple(v) for k, v in raw.items()}
        return buckets

    def _lookup_candidates(
        self, target: Mapping[str, float], selected: Sequence[str], split: tuple[Any, ...], axis_matchers: Any
    ) -> tuple[tuple[CandidatePoint, ...], bool]:
        fixed, matchers, fkey = split
        req = tuple(sorted(set(selected) | {a for a, _ in matchers}))
        try:
            base = self._get_bucket_index(req, fixed).get(fkey, ())
        except TypeError:
            return tuple(self._filter_candidates_scan(target, selected, axis_matchers=axis_matchers)), False
        if not matchers or not base:
            return base, True
        specs = tuple((a, fn, float(target[a])) for a, fn in matchers)
        return tuple(pt for pt in base if all(fn(float(pt.axes[a]), tv) for a, fn, tv in specs)), True

    def _resolve_slice(
        self, target_axes: Mapping[str, float], selected_axes: tuple[str, ...], axis_matchers: Any = None
    ) -> tuple[Optional[_CandidateSlice], int]:
        split = _split_fixed_axes(target_axes, set(selected_axes), axis_matchers)
        fixed, matchers, fkey = split
        if _has_nan(fkey):
            return None, 0
        if not matchers:
            key: Any = (selected_axes, fixed, fkey)
            cache, limit = self._exact_slice_cache, _MAX_EXACT_SLICE_CACHE_ENTRIES
            if (cached := _lru_get(cache, self._slice_cache_lock, key)[0]) is not None:
                return cached, len(cached.candidates)
            cands, cacheable = self._lookup_candidates(target_axes, selected_axes, split, None)
        else:
            cands, _ = self._lookup_candidates(target_axes, selected_axes, split, axis_matchers)
            key = (selected_axes, tuple(id(pt) for pt in cands))
            cache, limit, cacheable = self._slice_by_points_cache, _MAX_MATCHER_SLICE_CACHE_ENTRIES, True
        if len(cands) < 2:
            return None, len(cands)
        if matchers and (cached := _lru_get(cache, self._slice_cache_lock, key)[0]) is not None:
            return cached, len(cands)
        slice_obj = _CandidateSlice(selected_axes, cands)
        if cacheable:
            _lru_put(cache, self._slice_cache_lock, key, slice_obj, limit)
        return slice_obj, len(cands)

    def _filter_candidates_scan(
        self,
        target_axes: Mapping[str, float],
        selected_axes: Sequence[str],
        *,
        axis_matchers: Optional[Mapping[str, Callable[[float, float], bool]]] = None,
    ) -> list[CandidatePoint]:
        selected = set(selected_axes)
        candidates = []
        for point in self._valid_points:
            if any(axis not in point.axes for axis in selected_axes):
                continue
            matched = True
            for axis, target_value in target_axes.items():
                if axis in selected:
                    continue
                if axis not in point.axes:
                    matched = False
                    break
                point_value = point.axes[axis]
                matcher = axis_matchers.get(axis) if axis_matchers else None
                if matcher is not None:
                    if not matcher(float(point_value), float(target_value)):
                        matched = False
                        break
                    continue
                if point_value != target_value:
                    matched = False
                    break
            if matched:
                candidates.append(point)
        return candidates

    def _filter_candidates(
        self, target_axes: Mapping[str, float], selected_axes: Sequence[str], *, axis_matchers: Any = None
    ) -> list[CandidatePoint]:
        split = _split_fixed_axes(target_axes, set(selected_axes), axis_matchers)
        if _has_nan(split[2]):
            return []
        return list(self._lookup_candidates(target_axes, selected_axes, split, axis_matchers)[0])

    @staticmethod
    def _point_map(
        candidates: Sequence[CandidatePoint],
        selected_axes: Sequence[str],
    ) -> dict[tuple[float, ...], CandidatePoint]:
        grouped: dict[tuple[float, ...], list[CandidatePoint]] = {}
        for point in candidates:
            coord = tuple(float(point.axes[axis]) for axis in selected_axes)
            grouped.setdefault(coord, []).append(point)

        by_coord: dict[tuple[float, ...], CandidatePoint] = {}
        for coord, points in grouped.items():
            if len(points) == 1:
                by_coord[coord] = points[0]
                continue
            merged = copy.copy(points[0])
            latencies = [float(point.latency_us) for point in points]
            merged.latency_us = float(statistics.median(latencies))
            merged.row_meta = {
                **points[0].row_meta,
                "duplicate_count": len(points),
                "duplicate_row_indices": [point.row_index for point in points],
                "duplicate_row_meta": [dict(point.row_meta) for point in points],
                "duplicate_latency_min_us": min(latencies),
                "duplicate_latency_max_us": max(latencies),
                "duplicate_latency_std_us": statistics.pstdev(latencies),
                "aggregation": "median",
            }
            by_coord[coord] = merged
        return by_coord

    @staticmethod
    def _shape_rule(method: str, dim: int) -> str:
        if method == "linear_1d":
            return "interpolated_1d_linear"
        return f"interpolated_{dim}d_griddata_linear"

    def _build_result(
        self,
        latency: float,
        method: str,
        selected_axes: tuple[str, ...],
        target_axes: Mapping[str, float],
        bounds: Mapping[str, tuple[float, float]],
        candidates: Sequence[CandidatePoint],
        matched_points: Sequence[CandidatePoint],
        fallback_from: str,
        axis_transform: Optional[str],
        extra_details: Optional[Mapping[str, Any]],
    ) -> Optional[InterpolationResult]:
        candidate_latencies = [point.latency_us for point in matched_points] or [
            point.latency_us for point in candidates
        ]
        if not validate_interpolated_latency(latency, candidate_latencies):
            return None

        dim = len(selected_axes)
        confidence = self._CONFIDENCE_BY_DIM.get(dim, 0.60)
        target = {axis: float(target_axes[axis]) for axis in selected_axes}
        candidate_points = [
            {axis: float(point.axes[axis]) for axis in selected_axes if axis in point.axes} for point in matched_points
        ]
        filter_info = self._axis_filter_info(candidates, target_axes, selected_axes)
        details_extra = {**(extra_details or {}), **filter_info}
        matched_row_meta = [dict(point.row_meta) for point in matched_points if point.row_meta]
        if matched_row_meta:
            details_extra["matched_row_meta"] = matched_row_meta
        exact_axis_values = (
            {axis: bounds[axis][0] for axis in selected_axes if bounds[axis][0] == bounds[axis][1]}
            if method == "linear_1d"
            else {}
        )
        if exact_axis_values:
            details_extra["exact_axis_value"] = exact_axis_values
        exact_coordinate_match = any(
            all(float(point.axes[axis]) == float(target_axes[axis]) for axis in selected_axes)
            for point in matched_points
        )
        details_extra["exact_coordinate_match"] = exact_coordinate_match
        if axis_transform is not None:
            pre_transform = self._pre_transform_info(matched_points, target_axes, selected_axes, bounds, extra_details)
            details_extra.update(pre_transform)
        effective_bounds = {
            axis: (
                min(float(point.axes[axis]) for point in matched_points),
                max(float(point.axes[axis]) for point in matched_points),
            )
            for axis in selected_axes
        }
        details = build_interpolation_details(
            method=method,
            interpolation_dim=dim,
            axes=selected_axes,
            target=target,
            axis_boundary=effective_bounds,
            candidate_points=candidate_points,
            candidate_count=len(candidates),
            confidence=confidence,
            fallback_from=fallback_from,
            exact_fields=dict(self.regime_key),
            axis_transform=axis_transform,
            extra=details_extra,
        )
        return InterpolationResult(
            latency_us=float(latency),
            confidence=confidence,
            method=method,
            interpolation_dim=dim,
            axes=selected_axes,
            details=details,
            shape_match_rule=self._shape_rule(method, dim),
            matched_points=[_clone_candidate_point(point) for point in matched_points],
        )

    @staticmethod
    def _axis_filter_info(
        candidates: Sequence[CandidatePoint],
        target_axes: Mapping[str, float],
        selected_axes: Sequence[str],
    ) -> dict[str, Any]:
        selected = set(selected_axes)
        non_selected_axes = [axis for axis in target_axes if axis not in selected]
        effective_filters = []
        unfiltered_due_to_missing_axis = []
        for axis in non_selected_axes:
            present_count = sum(1 for point in candidates if axis in point.axes)
            if present_count:
                effective_filters.append(axis)
            if present_count < len(candidates):
                unfiltered_due_to_missing_axis.append(axis)
        return {
            "effective_filters": effective_filters,
            "unfiltered_due_to_missing_axis": unfiltered_due_to_missing_axis,
        }

    @staticmethod
    def _pre_transform_info(
        matched_points: Sequence[CandidatePoint],
        target_axes: Mapping[str, float],
        selected_axes: Sequence[str],
        bounds: Mapping[str, tuple[float, float]],
        extra_details: Optional[Mapping[str, Any]],
    ) -> dict[str, Any]:
        if extra_details is None:
            raise ValueError("axis_transform interpolation requires pre-transform axes in extra_details")
        if "axes_pre_transform" in extra_details:
            original_target_axes = dict(extra_details["axes_pre_transform"])
        elif "attention_axes" in extra_details:
            original_target_axes = dict(extra_details["attention_axes"])
        else:
            raise ValueError("axis_transform interpolation requires axes_pre_transform or attention_axes")
        missing_axes = [axis for axis in selected_axes if axis not in original_target_axes]
        if missing_axes:
            raise ValueError(f"axis_transform interpolation missing pre-transform axes: {missing_axes}")

        target_pre_transform = {}
        axis_boundary_pre_transform = {}
        for axis in selected_axes:
            target_pre_transform[axis] = float(original_target_axes[axis])
            values = []
            for point in matched_points:
                original_axes = point.row_meta.get("pre_transform_axes", point.axes)
                if axis in original_axes:
                    values.append(float(original_axes[axis]))
            if values:
                axis_boundary_pre_transform[axis] = [min(values), max(values)]
            else:
                axis_boundary_pre_transform[axis] = [float(bounds[axis][0]), float(bounds[axis][1])]

        return {
            "target_pre_transform": target_pre_transform,
            "axis_boundary_pre_transform": axis_boundary_pre_transform,
        }


class CandidateIndex:
    """Interpolation candidate index grouped by exact/regime key."""

    def __init__(self, points: Sequence[CandidatePoint]):
        self.points = list(points)
        self._candidate_groups: dict[RegimeKey, CandidateGroup] = {}
        grouped: dict[RegimeKey, list[CandidatePoint]] = {}
        for point in self.points:
            grouped.setdefault(point.regime_key, []).append(point)
        for key, group_points in grouped.items():
            self._candidate_groups[key] = CandidateGroup(key, group_points)
        self._group_entries = tuple((_key_dict(k), grp) for k, grp in self._candidate_groups.items())
        self._match_cache: OrderedDict[Any, tuple[CandidateGroup, ...]] = OrderedDict()
        self._match_cache_lock = threading.Lock()

    def candidate_groups_matching(
        self,
        target_key: RegimeKey,
        *,
        allow_extra_fields: Optional[set[str]] = None,
        required_target_fields: Optional[set[str]] = None,
    ) -> list[CandidateGroup]:
        allow_extra_fields = frozenset(allow_extra_fields) if allow_extra_fields else _EMPTY_FROZENSET  # type: ignore[assignment]
        required_target_fields = frozenset(required_target_fields) if required_target_fields else _EMPTY_FROZENSET  # type: ignore[assignment]
        target = _key_dict(target_key) if required_target_fields else None
        if target is not None and not required_target_fields.issubset(target):
            return []

        cache_key = (target_key, allow_extra_fields, required_target_fields)
        cached, cacheable = _lru_get(self._match_cache, self._match_cache_lock, cache_key)
        if cached is not None:
            return list(cached)
        if target is None:
            target = _key_dict(target_key)

        matches = []
        for candidate, candidate_group in self._group_entries:
            mismatch = False
            for required_field in required_target_fields:
                if required_field in target and required_field not in candidate:
                    mismatch = True
                    break
            if mismatch:
                continue
            for key_field, value in candidate.items():
                if key_field in target:
                    if target[key_field] != value:
                        mismatch = True
                        break
                elif key_field not in allow_extra_fields:
                    mismatch = True
                    break
            if mismatch:
                continue
            matches.append(candidate_group)

        if cacheable:
            _lru_put(self._match_cache, self._match_cache_lock, cache_key, tuple(matches), _MAX_MATCH_CACHE_ENTRIES)
        return matches
