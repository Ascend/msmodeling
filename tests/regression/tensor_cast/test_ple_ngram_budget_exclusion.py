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

"""Regression tests for the host-resident PLE n-gram budget exclusion."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensor_cast.core.model_runner import ModelRunner
from tensor_cast.pipeline_parallel import PipelineRunResult

MIB = 1024**2


class Embedding(torch.nn.Module):
    """Fake PLE table; the exact type name is part of the detection rule."""

    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.weight = torch.zeros(num_embeddings, embedding_dim)


class _RepeatRegion(torch.nn.Module):
    """Stand-in for RegionMarkerWrapper: one storage repeated N times."""

    def __init__(self, inner, repeat_count):
        super().__init__()
        self.inner = inner
        self.repeat_count = repeat_count


class _StageModel(torch.nn.Module):
    """Stage-local model plus the stage bookkeeping the exclusion reads."""

    def __init__(self, stage_id, model, weight_size):
        super().__init__()
        self.stage_spec = SimpleNamespace(stage_id=stage_id)
        self.model = model
        self.weight_size = weight_size


class _PipelineModel(torch.nn.Module):
    """Stand-in for PipelineModel: per-stage weights behind a per-rank max."""

    def __init__(self, stages, weight_size):
        super().__init__()
        self.stages = stages
        self.weight_size = weight_size


class _SingleCardModel(torch.nn.Module):
    """Stand-in for a plain (non-pipeline) model."""

    def __init__(self, weight_size):
        super().__init__()
        self.weight_size = weight_size


def _ple_table(num_bytes):
    rows = num_bytes // 4
    return Embedding(rows, 1)


def _bare_runner(model, model_weight_size_gb):
    runner = ModelRunner.__new__(ModelRunner)
    runner.model = model
    runner.model_weight_size_gb = model_weight_size_gb
    return runner


class TestPleNgramBytesForRoot:
    def test_counts_only_ple_embedding_paths(self):
        runner = _bare_runner(None, 0)
        model = _SingleCardModel(weight_size=0)
        model.ple_embedding = _ple_table(2 * MIB)
        model.ple_embedding_shared = _RepeatRegion(_ple_table(1 * MIB), repeat_count=4)
        model.ple_embedding_proj = torch.nn.Linear(16, 16)  # wrong type: not counted
        model.other_embedding = _ple_table(1 * MIB)  # wrong path: not counted
        assert runner._ple_ngram_bytes_for_root(model) == 2 * MIB + 4 * MIB

    def test_model_without_ple_paths_yields_zero(self):
        runner = _bare_runner(None, 0)
        model = _SingleCardModel(weight_size=0)
        model.lm_head = torch.nn.Linear(16, 16)
        assert runner._ple_ngram_bytes_for_root(model) == 0


class TestBudgetExclusion:
    def test_pipeline_deduction_keeps_stage_correspondence(self):
        # Stage 0 hosts the 20 MiB PLE table inside a 90 MiB weight; stage 1
        # is heavier (100 MiB) and holds no PLE. The per-rank budget is set
        # by stage 1, so nothing may be deducted: mixing stage 0's PLE into
        # stage 1's weight would wrongly report 80 MiB.
        stages = [
            _StageModel(0, _SingleCardModel(0), 90 * MIB),
            _StageModel(1, _SingleCardModel(0), 100 * MIB),
        ]
        stages[0].model.ple_embedding = _ple_table(20 * MIB)
        pipeline_model = _PipelineModel(stages, weight_size=100 * MIB)
        runner = _bare_runner(pipeline_model, 100 * MIB / 1024**3)

        runner._apply_ple_ngram_budget_exclusion()

        assert runner._ple_ngram_stage_bytes == {0: 20 * MIB, 1: 0}
        assert runner.ple_ngram_host_resident_size_gb == pytest.approx(20 * MIB / 1024**3)
        assert runner.model_weight_size_gb == pytest.approx(100 * MIB / 1024**3)

    def test_pipeline_deducts_when_ple_stage_sets_the_budget(self):
        # Stage 0 (100 MiB incl. 30 MiB PLE) is heaviest before the exclusion;
        # after dropping its PLE it shrinks to 70 MiB and stage 1 (80 MiB)
        # carries the per-rank budget instead.
        stages = [
            _StageModel(0, _SingleCardModel(0), 100 * MIB),
            _StageModel(1, _SingleCardModel(0), 80 * MIB),
        ]
        stages[0].model.ple_embedding = _ple_table(30 * MIB)
        pipeline_model = _PipelineModel(stages, weight_size=100 * MIB)
        runner = _bare_runner(pipeline_model, 100 * MIB / 1024**3)

        runner._apply_ple_ngram_budget_exclusion()

        assert runner.model_weight_size_gb == pytest.approx(80 * MIB / 1024**3)
        assert runner.ple_ngram_host_resident_size_gb == pytest.approx(30 * MIB / 1024**3)

    def test_single_card_deducts_full_table(self):
        model = _SingleCardModel(weight_size=10 * MIB)
        model.ple_embedding = _ple_table(6 * MIB)
        runner = _bare_runner(model, 10 * MIB / 1024**3)

        runner._apply_ple_ngram_budget_exclusion()

        assert runner.ple_ngram_host_resident_size_gb == pytest.approx(6 * MIB / 1024**3)
        assert runner.model_weight_size_gb == pytest.approx(4 * MIB / 1024**3)

    def test_single_card_clamps_oversized_table(self):
        model = _SingleCardModel(weight_size=10 * MIB)
        model.ple_embedding = _ple_table(12 * MIB)
        runner = _bare_runner(model, 10 * MIB / 1024**3)

        runner._apply_ple_ngram_budget_exclusion()

        assert runner.ple_ngram_host_resident_size_gb == pytest.approx(12 * MIB / 1024**3)
        assert runner.model_weight_size_gb == pytest.approx(0.0)

    def test_model_without_ple_keeps_budget_identical(self):
        model = _SingleCardModel(weight_size=10 * MIB)
        model.lm_head = torch.nn.Linear(16, 16)
        runner = _bare_runner(model, 10 * MIB / 1024**3)

        runner._apply_ple_ngram_budget_exclusion()

        assert runner.ple_ngram_host_resident_size_gb == 0.0
        assert runner.model_weight_size_gb == pytest.approx(10 * MIB / 1024**3)


def _stage_entry(
    stage_id,
    weight_bytes,
    peak_bytes,
    kv_cache_bytes=4 * MIB,
    activation_bytes=MIB,
    kv_cache_per_token_bytes=8.0,
    indexer_cache_per_token_bytes=0.0,
    fixed_cache_bytes=MIB,
):
    return {
        "stage_id": stage_id,
        "layer_start": stage_id * 8,
        "layer_end": stage_id * 8 + 8,
        "weight_bytes": weight_bytes,
        "kv_cache_bytes": kv_cache_bytes,
        "kv_cache_per_token_bytes": kv_cache_per_token_bytes,
        "indexer_cache_bytes": 0,
        "indexer_cache_per_token_bytes": indexer_cache_per_token_bytes,
        "fixed_cache_bytes": fixed_cache_bytes,
        "peak_bytes": peak_bytes,
        "activation_bytes": activation_bytes,
    }


def _pipeline_result(entries, peak_bytes, weight_bytes):
    return PipelineRunResult(
        logits=torch.zeros(1),
        execution_time_s={"constant": 2.0},
        table_result="",
        breakdowns={},
        runtime_event_list=[],
        peak_memory_usage_bytes=peak_bytes,
        kv_cache_size_bytes=8 * MIB,
        kv_cache_per_token_bytes=8.0,
        model_weight_size_bytes=weight_bytes,
        stage_memory_breakdown=entries,
    )


def _metrics_runner(ple_stage_bytes):
    runner = ModelRunner.__new__(ModelRunner)
    runner._ple_ngram_stage_bytes = ple_stage_bytes
    runner.ple_ngram_host_resident_size_gb = (max(ple_stage_bytes.values(), default=0)) / 1024**3
    runner.model_weight_size_gb = 0.25
    runner.total_device_memory_gb = 128.0
    runner.user_input = SimpleNamespace(reserved_memory_gb=0.0, num_queries=8, query_len=16, world_size=4)
    runner.engram_host_resident_size_gb = 0.0
    runner.engram_host_resident_per_rank_gb = 0.0
    runner.perf_models = []
    return runner


class TestPipelineMetrics:
    def test_summary_never_mixes_stages(self):
        # Stage 0 peak 90 MiB with a 20 MiB host-resident PLE table, stage 1
        # peak 100 MiB without PLE. The summary must stay 100 MiB — mixing
        # stage 0's PLE into stage 1's peak would report 80 MiB.
        runner = _metrics_runner({0: 20 * MIB, 1: 0})
        entries = [
            _stage_entry(0, 90 * MIB, 90 * MIB),
            _stage_entry(1, 100 * MIB, 100 * MIB),
        ]
        result = _pipeline_result(entries, peak_bytes=100 * MIB, weight_bytes=100 * MIB)

        metrics = runner._build_pipeline_metrics(result, batch_size=8, run_time_s=2.0)

        assert metrics.peak_memory_usage_gb == pytest.approx(100 * MIB / 1024**3)
        assert metrics.model_weight_size_gb == pytest.approx(100 * MIB / 1024**3)

    def test_breakdown_entries_carry_per_stage_exclusion(self):
        runner = _metrics_runner({0: 20 * MIB, 1: 0})
        entries = [
            _stage_entry(0, 90 * MIB, 90 * MIB),
            _stage_entry(1, 100 * MIB, 100 * MIB),
        ]
        result = _pipeline_result(entries, peak_bytes=100 * MIB, weight_bytes=100 * MIB)

        metrics = runner._build_pipeline_metrics(result, batch_size=8, run_time_s=2.0)

        assert metrics.stage_memory_breakdown[0]["weight_bytes"] == 70 * MIB
        assert metrics.stage_memory_breakdown[0]["peak_bytes"] == 70 * MIB
        assert metrics.stage_memory_breakdown[1]["weight_bytes"] == 100 * MIB
        assert metrics.stage_memory_breakdown[1]["peak_bytes"] == 100 * MIB
        # kv/activation bytes are PLE-independent and stay untouched.
        assert metrics.stage_memory_breakdown[0]["kv_cache_bytes"] == 4 * MIB
        assert metrics.stage_memory_breakdown[0]["activation_bytes"] == MIB

    def test_summary_follows_new_heaviest_stage_after_exclusion(self):
        # Stage 0 peak 100 MiB (30 MiB PLE) drops to 70 MiB; stage 1 peak
        # 90 MiB then carries the per-rank summary with its own weight. The
        # pipeline aggregates still describe stage 0 (the pre-deduction
        # summary), so KV/activation must come from stage 1's entry instead.
        runner = _metrics_runner({0: 30 * MIB, 1: 0})
        entries = [
            _stage_entry(0, 100 * MIB, 100 * MIB, kv_cache_bytes=4 * MIB, activation_bytes=MIB),
            _stage_entry(1, 85 * MIB, 90 * MIB, kv_cache_bytes=6 * MIB, activation_bytes=2 * MIB),
        ]
        result = _pipeline_result(entries, peak_bytes=100 * MIB, weight_bytes=100 * MIB)

        metrics = runner._build_pipeline_metrics(result, batch_size=8, run_time_s=2.0)

        assert metrics.peak_memory_usage_gb == pytest.approx(90 * MIB / 1024**3)
        assert metrics.model_weight_size_gb == pytest.approx(85 * MIB / 1024**3)
        assert metrics.kv_cache_size_gb == pytest.approx(6 * MIB / 1024**3)
        assert metrics.model_activation_size_gb == pytest.approx(2 * MIB / 1024**3)

    def test_summary_kv_activation_follow_summary_entry(self):
        # Same-stage consistency: after the exclusion the summary switches to
        # stage 1, so KV and activation can no longer quote stage 0's
        # pipeline aggregates (8 MiB / 4 MiB) next to stage 1's peak.
        runner = _metrics_runner({0: 20 * MIB, 1: 0})
        entries = [
            _stage_entry(0, 90 * MIB, 90 * MIB, kv_cache_bytes=8 * MIB, activation_bytes=4 * MIB),
            _stage_entry(1, 100 * MIB, 100 * MIB, kv_cache_bytes=5 * MIB, activation_bytes=2 * MIB),
        ]
        result = _pipeline_result(entries, peak_bytes=100 * MIB, weight_bytes=100 * MIB)

        metrics = runner._build_pipeline_metrics(result, batch_size=8, run_time_s=2.0)

        assert metrics.kv_cache_size_gb == pytest.approx(5 * MIB / 1024**3)
        assert metrics.model_activation_size_gb == pytest.approx(2 * MIB / 1024**3)

    def test_summary_per_token_and_fixed_cache_follow_summary_entry(self):
        # Token-capacity estimates divide available memory by per-token bytes,
        # so per-token KV and fixed cache must come from the same post-deduction
        # summary stage as the total KV bytes (stage 1 here), not from stage 0.
        runner = _metrics_runner({0: 20 * MIB, 1: 0})
        entries = [
            _stage_entry(
                0,
                90 * MIB,
                90 * MIB,
                kv_cache_bytes=8 * MIB,
                kv_cache_per_token_bytes=16.0,
                indexer_cache_per_token_bytes=2.0,
                fixed_cache_bytes=6 * MIB,
            ),
            _stage_entry(
                1,
                100 * MIB,
                100 * MIB,
                kv_cache_bytes=5 * MIB,
                kv_cache_per_token_bytes=10.0,
                indexer_cache_per_token_bytes=1.0,
                fixed_cache_bytes=3 * MIB,
            ),
        ]
        result = _pipeline_result(entries, peak_bytes=100 * MIB, weight_bytes=100 * MIB)

        metrics = runner._build_pipeline_metrics(result, batch_size=8, run_time_s=2.0)

        assert metrics.kv_cache_per_token_gb == pytest.approx(11.0 / 1024**3)
        assert metrics.fixed_cache_size_gb == pytest.approx(3 * MIB / 1024**3)
        assert metrics.kv_cache_size_gb == pytest.approx(5 * MIB / 1024**3)

    def test_without_ple_metrics_match_pipeline_summary(self):
        runner = _metrics_runner({})
        entries = [
            _stage_entry(0, 90 * MIB, 90 * MIB, kv_cache_bytes=4 * MIB, activation_bytes=MIB),
            _stage_entry(1, 100 * MIB, 100 * MIB, kv_cache_bytes=8 * MIB, activation_bytes=2 * MIB),
        ]
        result = _pipeline_result(entries, peak_bytes=100 * MIB, weight_bytes=100 * MIB)

        metrics = runner._build_pipeline_metrics(result, batch_size=8, run_time_s=2.0)

        assert metrics.peak_memory_usage_gb == pytest.approx(100 * MIB / 1024**3)
        assert metrics.model_weight_size_gb == pytest.approx(100 * MIB / 1024**3)
        assert metrics.kv_cache_size_gb == pytest.approx(8 * MIB / 1024**3)
        assert metrics.model_activation_size_gb == pytest.approx(2 * MIB / 1024**3)
        assert metrics.stage_memory_breakdown == entries
