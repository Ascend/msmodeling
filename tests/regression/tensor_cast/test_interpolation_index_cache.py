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

import math
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from tensor_cast.performance_model.profiling_database import interpolating_data_source as ids_mod
from tensor_cast.performance_model.profiling_database import interpolation_index as idx_mod


def _pt(axes, lat, key, idx=0, meta=None):
    return idx_mod.CandidatePoint("MatMulV2", axes, lat, key, row_index=idx, row_meta=meta or {})


def _grid(key, ks=(100.0,), s=1.0):
    cs = [(k, m, n) for k in ks for m in (16.0, 64.0) for n in (512.0, 1024.0)]
    return [_pt({"M": m, "N": n, "K": k}, s * (m + n / 100), key, i, {"t": [i]}) for i, (k, m, n) in enumerate(cs)]


def test_interpolation_cache_isolation_lru_concurrency_and_edges(monkeypatch):
    scipy_i, CG = pytest.importorskip("scipy.interpolate"), idx_mod.CandidateGroup
    orig_cls, orig_pm = scipy_i.LinearNDInterpolator, CG._point_map
    monkeypatch.setattr(scipy_i, "LinearNDInterpolator", builds := MagicMock(wraps=orig_cls))
    monkeypatch.setattr(CG, "_point_map", staticmethod(pmaps := MagicMock(wraps=orig_pm)))
    for attr in ("_MAX_MATCH_CACHE_ENTRIES", "_MAX_EXACT_SLICE_CACHE_ENTRIES", "_MAX_MATCHER_SLICE_CACHE_ENTRIES"):
        monkeypatch.setattr(idx_mod, attr, 2)
    keys = [idx_mod.make_regime_key([("k", "M"), ("d", f"D{i}")]) for i in range(4)]
    bk, q = idx_mod.make_regime_key([("k", "M")]), {"M": 32.0, "N": 768.0, "K": 100.0}
    pts = _grid(keys[0], (100.0, 200.0, 300.0, 400.0)) + [_pt({"M": 16.0, "N": 512.0, "K": 100.0}, 40.0, keys[0], 99)]
    grp = CG(keys[0], pts)
    pts[0].latency_us, pts[0].row_meta["t"][0], grp.points[0].row_meta["t"][0] = 99999.0, -1, -2
    grp._filter_candidates(q, ("M", "N")).clear()
    assert grp.point_count == len(pts) and len(grp._filter_candidates(q, ("M", "N"))) == 5
    with pytest.raises(AttributeError):
        grp.points = []  # type: ignore[misc]
    r1 = grp.interpolate(q, [("M", "N")])
    r1.details["grid_quality"]["degenerate_axes"].append("N")
    r1.matched_points[0].latency_us, r1.matched_points[0].row_meta.get("t", [0])[0] = -9.0, -9
    r2 = grp.interpolate(q, [("M", "N")])
    assert r1 and r2 and r2.latency_us == pytest.approx(r1.latency_us) and builds.call_count == pmaps.call_count == 1
    assert not r2.details["grid_quality"]["degenerate_axes"] and all(p.latency_us > 0 for p in r2.matched_points)
    assert grp.points[0].row_meta["t"] == [0] and grp.interpolate({**q, "K": 250.0}, [("M", "K", "N")])
    assert builds.call_count == 2
    m, q40 = {"K": lambda c, t: abs(c - t) <= 1.0}, {**q, "M": 40.0}
    for kw, cache in (({}, grp._exact_slice_cache), ({"axis_matchers": m}, grp._slice_by_points_cache)):
        assert grp.interpolate(q, [("M", "N")], **kw)
        hk, ho, b0 = next(reversed(cache)), next(reversed(cache.values())), builds.call_count
        for ck in (200.0, 300.0):
            assert grp.interpolate({**q, "K": ck}, [("M", "N")], **kw) and grp.interpolate(q40, [("M", "N")], **kw)
        assert len(cache) == 2 and cache[hk] is ho and builds.call_count == b0 + 2
    idx = idx_mod.CandidateIndex([_pt({"M": 16.0}, 10.0 + i, k) for i, k in enumerate(keys)])
    idx.candidate_groups_matching(bk, allow_extra_fields={"d"}).clear()
    assert len(idx.candidate_groups_matching(bk, allow_extra_fields={"d"})) == 4
    assert all(len(idx.candidate_groups_matching(keys[i])) == 1 for i in (0, 1, 0, 2, 0))
    assert len(before := list(idx._match_cache)) == 2 and (keys[0], frozenset(), frozenset()) in idx._match_cache
    assert idx.candidate_groups_matching(bk, required_target_fields={"d"}) == [] and list(idx._match_cache) == before
    bar, sl = threading.Barrier(8), idx_mod._CandidateSlice(("M", "N"), tuple(_grid(bk)))

    def worker(tid):
        bar.wait()
        assert not sl.copy_grid_quality()["rejected"] and len(sl.try_griddata({"M": 32.0, "N": 768.0})[0][1]) == 3
        for s in range(16):
            qk = {**q, "K": float(((tid + s) % 4 + 1) * 100)}
            assert idx.candidate_groups_matching(keys[(tid + s) % 4]) and grp.interpolate(qk, [("M", "N")])
            assert grp.interpolate(qk, [("M", "N")], axis_matchers=m)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))
    assert max(len(idx._match_cache), len(grp._exact_slice_cache), len(grp._slice_by_points_cache)) <= 2
    grp.replace_points(_grid(keys[0], (100.0,), s=10.0))
    assert not grp._bucket_indexes and grp.interpolate(q, [("M", "N")]).latency_us >= 100.0
    for exc_cls, recover in ((MemoryError, True), (ValueError, False)):
        monkeypatch.setattr(scipy_i, "LinearNDInterpolator", MagicMock(side_effect=exc_cls("boom")))
        assert (tg := CG(bk, _grid(bk))).interpolate(q, [("M", "N")]) is None
        monkeypatch.setattr(scipy_i, "LinearNDInterpolator", orig_cls)
        assert (tg.interpolate(q, [("M", "N")]) is not None) is recover
    deg, qd = CG(bk, [_pt({"M": 16.0, "N": n}, n, bk) for n in (512.0, 1024.0, 2048.0)]), {"M": 16.0, "N": 768.0}
    assert deg.interpolate(qd, [("M", "N")]) is None
    deg.last_diagnostics["attempts"][0]["quality"]["degenerate_axes"].append("BAD")
    assert deg.interpolate(qd, [("M", "N")]) is None
    assert deg.last_diagnostics["attempts"][0]["quality"]["degenerate_axes"] == ["M"]
    nan32, ids = np.float32(np.nan), ids_mod.InterpolatingDataSource
    specs = ((-0.0, 10.0, 100.0), (-0.0, 20.0, 200.0), (0.0, 10.0, 10.0), (0.0, 20.0, 20.0), (nan32, 10.0, 9.0))
    eg = CG(bk, [_pt({"m": mv, "s": sv}, lv, bk, i) for i, (sv, mv, lv) in enumerate(specs)])
    pos = {"s": lambda c, t: c == 0.0 and math.copysign(1.0, c) > 0.0 and math.copysign(1.0, t) > 0.0}
    assert all(eg.interpolate({"m": 15.0, "s": v}, [("m",)]) is None for v in (math.nan, nan32))
    assert eg.interpolate({"m": 15.0, "s": -0.0}, [("m",)], axis_matchers=pos) is None
    q0 = {"m": 15.0, "s": 0.0}
    rp = eg.interpolate(q0, [("m",)], axis_matchers=pos)
    assert rp and [p.row_index for p in rp.matched_points] == [2, 3]
    assert [p.latency_us for p in eg._filter_candidates_scan(q0, ("m",), axis_matchers=pos)] == [10.0, 20.0]
    att = ids._latency_column_pure_candidate_group_attempts(eg)
    g0, ag = att[0][1], CG(bk, [_pt({"seq": 100.0}, 10.0, bk), _pt({"seq": 400.0, "batch": 2.0}, 20.0, bk)])
    att.clear()
    bp = ids._attention_batch_partition(ag)
    assert ids._latency_column_pure_candidate_group_attempts(eg)[0][1] is g0 and bp[0] and bp[2] == 1
    assert ids._sqrt_seq_group(ag) is ids._sqrt_seq_group(ag) and bp[1] is ids._attention_batch_partition(ag)[1]
    ir, crow = ids_mod._iter_dataframe_rows, ids_mod._ColumnarRow
    df = pd.DataFrame({"A": ["1,2", "3,4"], "B": [12.5, math.nan], "C": ["ok", "q,t"]})
    zr, st = list(ir(pd.DataFrame(index=[0, 1]))), list(ir(df))
    assert not list(ir(pd.DataFrame(columns=["a"]))) and len(list(ir(pd.DataFrame([[1, 2]], columns=["a", "a"])))) == 1
    assert len(zr) == 2 and all(isinstance(r, crow) and not r for _, r in zr) and isinstance(r0 := st[0][1], crow)
    assert "A" in r0 and "X" not in r0 and "A" in r0.index and r0.get("X", "d") == "d" and list(r0) == list(df.columns)
    for (si, sr), (ei, (_, er)) in zip(st, enumerate(df.iterrows())):
        assert si == ei and all(pd.isna(sr[c]) if pd.isna(er[c]) else sr[c] == er[c] for c in df.columns)
