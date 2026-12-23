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
from tensor_cast.device import DeviceProfile
from tensor_cast.performance_model.base import PerformanceModel
from tensor_cast.pipeline_parallel import (
    PipelineRunResult,
    PipelineStageCacheStats,
    PipelineStageModel,
    PipelineStageSpec,
    StageRunner,
    _build_pipeline_profile,
    _stage_device_weight_bytes,
    _stage_memory_breakdown_entry,
)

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


def _metrics_runner():
    runner = ModelRunner.__new__(ModelRunner)
    runner.ple_ngram_host_resident_size_gb = 0.0
    runner.model_weight_size_gb = 0.25
    runner.total_device_memory_gb = 128.0
    runner.user_input = SimpleNamespace(reserved_memory_gb=0.0, num_queries=8, query_len=16, world_size=4)
    runner.engram_host_resident_size_gb = 0.0
    runner.engram_host_resident_per_rank_gb = 0.0
    runner.perf_models = []
    return runner


class TestStageDeviceWeightBytes:
    """Stage-level weight derivation drops host-resident PLE tables (issue #845)."""

    def test_stage_weight_drops_its_own_ple_table(self):
        stage = _StageModel(0, _SingleCardModel(0), 90 * MIB)
        stage.model.ple_embedding = _ple_table(20 * MIB)

        assert _stage_device_weight_bytes(stage) == 70 * MIB

    def test_stage_without_ple_keeps_weight_identical(self):
        stage = _StageModel(1, _SingleCardModel(0), 100 * MIB)

        assert _stage_device_weight_bytes(stage) == 100 * MIB

    def test_stage_weight_clamps_oversized_table(self):
        stage = _StageModel(0, _SingleCardModel(0), 10 * MIB)
        stage.model.ple_embedding = _ple_table(12 * MIB)

        assert _stage_device_weight_bytes(stage) == 0

    def test_stage_weight_counts_merged_layer_repeats(self):
        stage = _StageModel(0, _SingleCardModel(0), 30 * MIB)
        stage.model.ple_embedding_shared = _RepeatRegion(_ple_table(5 * MIB), repeat_count=2)

        assert _stage_device_weight_bytes(stage) == 20 * MIB


class _ConstantPerformanceModel(PerformanceModel):
    """Perf model with a fixed per-op latency, enough to run a stage under Runtime."""

    def __init__(self, execution_time_s: float = 1e-4):
        super().__init__("constant", DeviceProfile.all_device_profiles["TEST_DEVICE"])
        self.execution_time_s = execution_time_s

    def process_op(self, op_invoke_info):
        del op_invoke_info
        return PerformanceModel.Result(execution_time_s=self.execution_time_s)


class _StageBody(torch.nn.Module):
    """Minimal stage-local model carrying the bookkeeping StageRunner reads."""

    def __init__(self, weight_size):
        super().__init__()
        self.weight_size = weight_size

    def iter_weight_tensor_registrations(self):
        for tensor in self.parameters():
            yield tensor, False

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        inputs_embeds=None,
        output_intermediate_hidden_states: bool = False,
        **kwargs,
    ):
        del input_ids, position_ids, inputs_embeds, kwargs
        logits = torch.empty(1, 2, 8, device="meta")
        hidden_states = torch.empty(1, 2, 4, device="meta")
        if output_intermediate_hidden_states:
            return logits, hidden_states
        return logits


def _run_first_stage(weight_size, *, ple_bytes=0):
    """Run one PP first stage through StageRunner.run; optionally host a PLE table."""
    stage_spec = PipelineStageSpec(0, 2, 0, 4, True, False)
    body = _StageBody(weight_size)
    if ple_bytes:
        body.ple_embedding = _ple_table(ple_bytes)
    stage = PipelineStageModel(stage_spec=stage_spec, model=body)
    runner = StageRunner(
        stage,
        perf_models=[_ConstantPerformanceModel()],
        device_profile=DeviceProfile.all_device_profiles["TEST_DEVICE"],
    )
    stage_kwargs = {
        "input_ids": torch.empty(1, 2, dtype=torch.long, device="meta"),
        "position_ids": torch.empty(1, 2, dtype=torch.long, device="meta"),
    }
    return runner.run(stage_kwargs, cache_stats=PipelineStageCacheStats())


class TestStageRunPleExclusion:
    """``StageRunner.run`` must report PLE-excluded stage weight and peak.

    The stage result feeds the pipeline memory breakdown and the
    ``PipelineStageProfile`` that the ServingCast PP wave memory gate reads, so
    the host-resident PLE table must be gone from all four downstream views,
    not just from the per-rank budget in ``ModelRunner``.
    """

    def test_stage_run_excludes_ple_from_weight_peak_breakdown_and_profile(self):
        baseline = _run_first_stage(90 * MIB)
        with_ple = _run_first_stage(90 * MIB, ple_bytes=20 * MIB)

        # StageRunner.run result: weight and peak both drop by the PLE table.
        assert baseline.weight_size_bytes == 90 * MIB
        assert with_ple.weight_size_bytes == 70 * MIB
        assert with_ple.peak_memory_usage_bytes == baseline.peak_memory_usage_bytes - 20 * MIB

        # Pipeline memory breakdown entry carries the deducted bytes.
        entry = _stage_memory_breakdown_entry(with_ple)
        assert entry["weight_bytes"] == 70 * MIB
        assert entry["peak_bytes"] == with_ple.peak_memory_usage_bytes

        # PipelineStageProfile (ServingCast PP wave memory gate) matches.
        profile = _build_pipeline_profile([with_ple], [])
        assert profile is not None
        stage_profile = profile.stages[0]
        assert stage_profile.weight_bytes == 70 * MIB
        assert stage_profile.runtime_peak_bytes == with_ple.peak_memory_usage_bytes

    def test_stage_run_without_ple_keeps_weight_identical(self):
        result = _run_first_stage(90 * MIB)

        assert result.weight_size_bytes == 90 * MIB


class TestPipelineMetrics:
    """``_build_pipeline_metrics`` consumes stage entries that already exclude PLE.

    The exclusion moved to stage weight derivation (``StageRunner`` /
    ``_stage_device_weight_bytes``), so the summary stage is simply the heaviest
    post-exclusion stage and the entries must not be deducted a second time.
    """

    def test_summary_never_mixes_stages(self):
        # Stage 0 (70 MiB after its 20 MiB PLE table was excluded) vs stage 1
        # (100 MiB, no PLE): the summary must stay 100 MiB.
        runner = _metrics_runner()
        entries = [
            _stage_entry(0, 70 * MIB, 70 * MIB),
            _stage_entry(1, 100 * MIB, 100 * MIB),
        ]
        result = _pipeline_result(entries, peak_bytes=100 * MIB, weight_bytes=100 * MIB)

        metrics = runner._build_pipeline_metrics(result, batch_size=8, run_time_s=2.0)

        assert metrics.peak_memory_usage_gb == pytest.approx(100 * MIB / 1024**3)
        assert metrics.model_weight_size_gb == pytest.approx(100 * MIB / 1024**3)

    def test_breakdown_entries_are_not_deducted_twice(self):
        runner = _metrics_runner()
        entries = [
            _stage_entry(0, 70 * MIB, 70 * MIB),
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
        # Stage 0 was the pre-exclusion summary (100 MiB incl. 30 MiB PLE);
        # after the per-stage exclusion it is 70 MiB, so stage 1 (90 MiB peak)
        # carries the per-rank summary with its own weight/kv/activation.
        runner = _metrics_runner()
        entries = [
            _stage_entry(0, 70 * MIB, 70 * MIB, kv_cache_bytes=4 * MIB, activation_bytes=MIB),
            _stage_entry(1, 85 * MIB, 90 * MIB, kv_cache_bytes=6 * MIB, activation_bytes=2 * MIB),
        ]
        result = _pipeline_result(entries, peak_bytes=100 * MIB, weight_bytes=100 * MIB)

        metrics = runner._build_pipeline_metrics(result, batch_size=8, run_time_s=2.0)

        assert metrics.peak_memory_usage_gb == pytest.approx(90 * MIB / 1024**3)
        assert metrics.model_weight_size_gb == pytest.approx(85 * MIB / 1024**3)
        assert metrics.kv_cache_size_gb == pytest.approx(6 * MIB / 1024**3)
        assert metrics.model_activation_size_gb == pytest.approx(2 * MIB / 1024**3)

    def test_summary_kv_activation_follow_summary_entry(self):
        # Same-stage consistency: the summary is stage 1, so KV and activation
        # can no longer quote stage 0's pipeline aggregates next to stage 1's
        # peak.
        runner = _metrics_runner()
        entries = [
            _stage_entry(0, 70 * MIB, 70 * MIB, kv_cache_bytes=8 * MIB, activation_bytes=4 * MIB),
            _stage_entry(1, 100 * MIB, 100 * MIB, kv_cache_bytes=5 * MIB, activation_bytes=2 * MIB),
        ]
        result = _pipeline_result(entries, peak_bytes=100 * MIB, weight_bytes=100 * MIB)

        metrics = runner._build_pipeline_metrics(result, batch_size=8, run_time_s=2.0)

        assert metrics.kv_cache_size_gb == pytest.approx(5 * MIB / 1024**3)
        assert metrics.model_activation_size_gb == pytest.approx(2 * MIB / 1024**3)

    def test_summary_per_token_and_fixed_cache_follow_summary_entry(self):
        # Token-capacity estimates divide available memory by per-token bytes,
        # so per-token KV and fixed cache must come from the same summary stage
        # as the total KV bytes (stage 1 here), not from stage 0.
        runner = _metrics_runner()
        entries = [
            _stage_entry(
                0,
                70 * MIB,
                70 * MIB,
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
        runner = _metrics_runner()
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
