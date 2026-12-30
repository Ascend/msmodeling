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

"""Unit tests for Prefill Context Parallel (PCP) modeling.

Covers A1 (config-layer ``pcp_size`` plumbing + validation, incl. world_size
expansion and SP mutual exclusion), A2 (memory accounting: weights/KV/KDA state
per layer type), and A3 (time accounting: local_tokens projection + communication
terms). See Issue #644 and the PCP-RecoverSSM design doc.
"""

import pytest
import torch

from tensor_cast.core.user_config import UserInputConfig
from tensor_cast.model_config import ParallelConfig


class TestParallelConfigPcpValidation:
    """A1: PCP expands world_size; dp = world / (tp * pp * pcp)."""

    def test_valid_pcp_expands_world(self):
        config = ParallelConfig(
            world_size=16,
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=4,
        )
        assert config.prefill_context_parallel_size == 4
        assert config.has_pcp()
        assert config.data_parallel_size == 2  # 16 / (2 * 1 * 4)

    def test_pcp_defaults_to_one_and_not_active(self):
        config = ParallelConfig(world_size=8, tensor_parallel_size=8)
        assert config.prefill_context_parallel_size == 1
        assert not config.has_pcp()
        assert config.data_parallel_size == 1  # 8 / 8

    def test_pcp_below_one_raises(self):
        with pytest.raises(ValueError, match="must be >= 1"):
            ParallelConfig(world_size=8, tensor_parallel_size=8, prefill_context_parallel_size=0)

    def test_pcp_negative_raises(self):
        with pytest.raises(ValueError, match="must be >= 1"):
            ParallelConfig(world_size=8, tensor_parallel_size=8, prefill_context_parallel_size=-1)

    def test_world_not_divisible_by_tp_pp_pcp_raises(self):
        # 8 % (2 * 1 * 3) != 0
        with pytest.raises(ValueError, match="divisible by"):
            ParallelConfig(
                world_size=8,
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=3,
            )

    def test_pcp_with_pp(self):
        config = ParallelConfig(
            world_size=16,
            tensor_parallel_size=2,
            pipeline_parallel_size=2,
            prefill_context_parallel_size=2,
        )
        assert config.data_parallel_size == 2  # 16 / (2 * 2 * 2)

    def test_pcp_moe_world_size(self):
        config = ParallelConfig(
            world_size=16,
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=4,
            expert_parallel_size=2,
            moe_data_parallel_size=1,
        )
        # MoE EP/MC2 spans DP × PCP × TP: moe_world = 16, moe_tp = 16 / 2 = 8.
        assert config.moe_tensor_parallel_size == 8


class TestUserInputConfigPcpPassThrough:
    """A1: UserInputConfig.pcp_size flows into ParallelConfig.prefill_context_parallel_size."""

    def test_pcp_size_passed_through(self):
        user_config = UserInputConfig(world_size=16, tp_size=2, pcp_size=4)
        parallel_config = user_config.get_parallel_config()
        assert parallel_config.prefill_context_parallel_size == 4

    def test_pcp_default_is_one(self):
        user_config = UserInputConfig(world_size=8, tp_size=8)
        parallel_config = user_config.get_parallel_config()
        assert parallel_config.prefill_context_parallel_size == 1

    def test_pcp_with_sp_raises(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            UserInputConfig(world_size=16, tp_size=2, pcp_size=4, enable_sequence_parallel=True)


class TestPcpLocalTokens:
    """A3: local_tokens = 2 * ceil(L / (2 * PCP)) for prefill."""

    @pytest.mark.parametrize(
        "query_len,pcp,expected",
        [
            (8072, 1, 8072),  # PCP=1: no change
            (8072, 2, 4036),  # 2 * ceil(8072/(2*2)) = 2 * 2018 = 4036
            (8072, 4, 2018),  # 2 * ceil(8072/(2*4)) = 2 * 1009 = 2018
            (8072, 8, 1010),  # 2 * ceil(8072/(2*8)) = 2 * 505 = 1010
            (100, 4, 26),  # 2 * ceil(100/8) = 2 * 13 = 26
            (7, 2, 4),  # 2 * ceil(7/4) = 2 * 2 = 4
            (8, 2, 4),  # 2 * ceil(8/4) = 2 * 2 = 4
        ],
    )
    def test_local_tokens_projection(self, query_len, pcp, expected):
        # The formula is: local = 2 * ceil(L / (2 * PCP))
        # For PCP=1: local = 2 * ceil(L/2) = L (when L is even) or L+1 (when L is odd)
        # But we only apply when pcp > 1, so PCP=1 keeps original.
        if pcp == 1:
            assert query_len == expected
        else:
            local = 2 * ((query_len + 2 * pcp - 1) // (2 * pcp))
            assert local == expected


class TestPcpRequestLengthInvariant:
    @pytest.mark.parametrize(
        "query_len,seq_len,pcp,expected_query,expected_seq",
        [
            (1, 1, 2, 2, 2),  # padded query exceeds original sequence: lift seq too
            (3, 4, 2, 2, 4),  # ordinary local shard keeps the full context
            (7, 7, 4, 2, 7),  # short prefill remains seq >= local query
            (8072, 8072, 8, 1010, 8072),
        ],
    )
    def test_projection_preserves_seq_ge_query(self, query_len, seq_len, pcp, expected_query, expected_seq):
        from tensor_cast.core.pcp import project_pcp_request_lengths

        local_query, local_seq = project_pcp_request_lengths(query_len, seq_len, pcp)
        assert (local_query, local_seq) == (expected_query, expected_seq)
        assert local_seq >= local_query


class TestPcpKdaStateSharding:
    """A2: KDA state sharding under PCP (TP=1 only)."""

    def test_kda_state_tp1_pcp1(self):
        import torch
        from tensor_cast.core.input_generator import glm5_next_kda_state_shape

        class FakeTextConfig:
            linear_num_heads = 8
            linear_head_dim = 64
            linear_conv_kernel_dim = 4

        rows, bytes_per_row = glm5_next_kda_state_shape(
            FakeTextConfig(), torch.bfloat16, tp_size=1, batch_size=4, pcp_size=1
        )
        assert rows == 4
        # heads=8, dim=64: recurrent = 8*64*64*4 = 131072,
        # conv = 3*8*64*(kernel-1)*2 = 3*8*64*3*2 = 9216.
        assert bytes_per_row == 131072 + 9216

    def test_kda_state_tp1_pcp4(self):
        import torch
        from tensor_cast.core.input_generator import glm5_next_kda_state_shape

        class FakeTextConfig:
            linear_num_heads = 8
            linear_head_dim = 64
            linear_conv_kernel_dim = 4

        rows, bytes_per_row = glm5_next_kda_state_shape(
            FakeTextConfig(), torch.bfloat16, tp_size=1, batch_size=4, pcp_size=4
        )
        assert rows == 4
        # heads=8/4=2, dim=64: recurrent = 2*64*64*4 = 32768,
        # conv = 3*2*64*(kernel-1)*2 = 2304.
        assert bytes_per_row == 32768 + 2304

    def test_kda_state_tp2_pcp4_shards_over_the_combined_grid(self):
        import torch
        from tensor_cast.core.input_generator import glm5_next_kda_state_shape

        class FakeTextConfig:
            linear_num_heads = 8
            linear_head_dim = 64
            linear_conv_kernel_dim = 4

        # GLM KDA head parallelism is vllm-ascend's get_kda_parallel_size =
        # TP x PCP, so the persistent state follows the same H/(TP*PCP) shard.
        rows, bytes_per_row = glm5_next_kda_state_shape(
            FakeTextConfig(), torch.bfloat16, tp_size=2, batch_size=4, pcp_size=4
        )
        assert rows == 4
        # heads=8/(2*4)=1, dim=64: recurrent = 1*64*64*4 = 16384,
        # conv = 3*1*64*(kernel-1)*2 = 1152.
        assert bytes_per_row == 16384 + 1152


class TestPcpMoeSearchDomain:
    def test_moe_tp_keeps_pcp_in_stage_token_domain(self):
        from serving_cast.service.utils import build_pp_search_candidates

        candidates = build_pp_search_candidates(
            num_devices=16,
            tp_sizes=[2],
            pp_sizes=[1],
            num_hidden_layers=45,
            ep_sizes=[2],
            moe_dp_sizes=[1],
            pcp_sizes=[4],
        )
        assert len(candidates) == 1
        candidate = candidates[0]
        assert candidate.dp_size == 2  # ordinary DP: 16 / (TP2 × PCP4)
        assert candidate.moe_tp_size == 8  # MoE domain: DP2 × PCP4 × TP2 / EP2
        assert candidate.tp_size * candidate.dp_size * candidate.pcp_size == 16


class TestPcpCommunicationGroups:
    """A4: the PCP rank axis sits immediately outside TP, as in vllm-ascend."""

    def test_pcp_group_is_a_tp_strided_slice(self):
        from tensor_cast.parallel_group import ParallelGroupManager

        # world = 16 = DP 2 x PCP 4 x TP 2; rank = ((block * PCP) + pcp) * TP + tp.
        manager = ParallelGroupManager(
            ParallelConfig(world_size=16, tensor_parallel_size=2, prefill_context_parallel_size=4)
        )
        assert manager.pcp_group.world_size == 4
        assert manager.pcp_group.rank_groups == [
            [0, 2, 4, 6],
            [1, 3, 5, 7],
            [8, 10, 12, 14],
            [9, 11, 13, 15],
        ]
        # The linearized TP x PCP grid is the vocabulary-shard axis.
        assert manager.tp_pcp_group.world_size == 8
        assert manager.tp_pcp_group.rank_groups == [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]]

    def test_pcp_group_membership_tracks_the_local_rank(self):
        from tensor_cast.parallel_group import ParallelGroupManager

        manager = ParallelGroupManager(
            ParallelConfig(world_size=8, tensor_parallel_size=2, prefill_context_parallel_size=4, rank=5)
        )
        assert manager.pcp_group.rank_group == [1, 3, 5, 7]
        assert manager.pcp_group.rank_in_group == 2

    def test_pcp_disabled_keeps_singleton_groups(self):
        from tensor_cast.parallel_group import ParallelGroupManager

        manager = ParallelGroupManager(ParallelConfig(world_size=8, tensor_parallel_size=8))
        assert manager.pcp_group.world_size == 1
        assert manager.tp_pcp_group.rank_groups == manager.tp_group.rank_groups

    @pytest.mark.parametrize(
        "world_size,tp,pcp,ep,moe_dp",
        [
            (16, 2, 4, 2, 1),  # moe_dp * ep == dp: moe_tp spans one DP replica's PCP x TP domain
            (32, 2, 2, 2, 2),  # moe_dp * ep != dp: the MoE reshape must still align exactly
        ],
    )
    def test_moe_groups_partition_stage_domain_with_pcp_and_ep(self, world_size, tp, pcp, ep, moe_dp):
        from tensor_cast.parallel_group import ParallelGroupManager

        config = ParallelConfig(
            world_size=world_size,
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            expert_parallel_size=ep,
            moe_data_parallel_size=moe_dp,
        )
        # ParallelConfig folds PCP into moe_tp (moe_dp * ep * moe_tp == world / pp),
        # so the stage-local MoE block size always equals the per-stage domain
        # dp * pcp * tp; the reshape never mismatches and never crosses stages.
        assert config.moe_data_parallel_size * ep * config.moe_tensor_parallel_size == (
            config.data_parallel_size * pcp * tp
        )
        manager = ParallelGroupManager(config)
        for group, size in (
            (manager.ep_group, ep),
            (manager.moe_tp_group, config.moe_tensor_parallel_size),
            (manager.moe_dp_group, moe_dp),
        ):
            groups = group.rank_groups
            assert len(groups) == world_size // size
            assert all(len(ranks) == size for ranks in groups)
            assert sorted(rank for ranks in groups for rank in ranks) == list(range(world_size))
        if moe_dp * ep == config.data_parallel_size:
            # moe_tp == pcp * tp: each MoE TP group is one DP replica's contiguous
            # PCP x TP block, and EP pairs the same (pcp, tp) slot across replicas.
            block = pcp * tp
            assert manager.moe_tp_group.rank_groups == [list(range(i, i + block)) for i in range(0, world_size, block)]
            assert manager.ep_group.rank_groups == [[i, i + block] for i in range(block)]


class TestPcpDualChunkSwapIndices:
    """A4: the gather/scatter permutations that restore causal token order."""

    @pytest.mark.parametrize("pcp_size", [2, 4, 8])
    @pytest.mark.parametrize("local_tokens", [4, 8, 960])
    def test_indices_are_permutations(self, pcp_size, local_tokens):
        from tensor_cast.core.pcp import pcp_output_index, pcp_restore_index

        total = pcp_size * local_tokens
        assert sorted(pcp_restore_index([local_tokens], pcp_size).tolist()) == list(range(total))
        assert sorted(pcp_output_index([local_tokens], pcp_size).tolist()) == list(range(total))

    @pytest.mark.parametrize("pcp_size", [2, 4, 8])
    def test_output_chunk_holds_the_rank_owned_rows(self, pcp_size):
        from tensor_cast.core.pcp import pcp_output_index, pcp_restore_index

        local_tokens = 8
        chunk = local_tokens // 2
        output = pcp_output_index([local_tokens], pcp_size)
        restore = pcp_restore_index([local_tokens], pcp_size)
        for rank in range(pcp_size):
            owned = sorted(
                list(range(rank * chunk, (rank + 1) * chunk))
                + list(range((2 * pcp_size - 1 - rank) * chunk, (2 * pcp_size - rank) * chunk))
            )
            # reduce_scatter keeps chunk ``rank`` on rank ``rank``.
            assert sorted(output[rank * local_tokens : (rank + 1) * local_tokens].tolist()) == owned
            # The gathered rows that map into ``owned`` are the ones rank ``rank`` sent.
            gathered = sorted(i for i, natural in enumerate(restore.tolist()) if natural in set(owned))
            assert gathered == list(range(rank * local_tokens, (rank + 1) * local_tokens))

    def test_multiple_requests_permute_per_request(self):
        from tensor_cast.core.pcp import pcp_restore_index

        restore = pcp_restore_index([8, 8], 2)
        assert sorted(restore.tolist()) == list(range(32))
        # Each request block stays inside its own 16-row window.
        assert max(restore[:16].tolist()) < 16
        assert min(restore[16:].tolist()) >= 16


class TestPcpPrefillMetadata:
    """A4: restored-batch layers need global lengths plus row permutations."""

    def test_metadata_reports_global_lengths(self):
        from tensor_cast.core.pcp import build_pcp_batch_metadata

        metadata = build_pcp_batch_metadata([960], [7680], 8)
        assert metadata["pcp_global_query_lens"].tolist() == [7680]
        assert metadata["pcp_global_seq_lens"].tolist() == [7680]
        assert metadata["pcp_restore_idx"].numel() == 7680
        assert metadata["pcp_output_idx"].numel() == 7680
        assert metadata["pcp_slot_mapping"].numel() == 7680

    def test_metadata_lifts_short_sequences_to_the_padded_batch(self):
        from tensor_cast.core.pcp import build_pcp_batch_metadata

        # 7681 tokens pad to 962 per rank, i.e. 7696 gathered rows.
        metadata = build_pcp_batch_metadata([962], [7681], 8)
        assert metadata["pcp_global_query_lens"].tolist() == [7696]
        assert metadata["pcp_global_seq_lens"].tolist() == [7696]
        assert metadata["pcp_restore_idx"].numel() == 7696

    def test_metadata_ragged_batch_keeps_request_blocks(self):
        from tensor_cast.core.pcp import build_pcp_batch_metadata

        metadata = build_pcp_batch_metadata([4, 8], [4, 8], 2)
        assert metadata["pcp_global_query_lens"].tolist() == [8, 16]
        assert metadata["pcp_restore_idx"].numel() == 24


class TestPcpCachedPrefix:
    """Review: explicit ``context_length`` must survive the PCP projection."""

    @pytest.mark.parametrize(
        "query_len,seq_len,context,pcp,expected",
        [
            # No cached prefix, already padded sequence: only the query shards.
            (100, 100, 0, 4, (26, 100, 0)),
            # Cached prefix stays verbatim; only the new token block is sharded.
            # ``seq_len`` stays global because the replicated KV cache (and the
            # attention that reads it) still covers the whole sequence.
            (100, 1100, 1000, 4, (26, 1100, 1000)),
            (100, 120, 20, 4, (26, 120, 20)),
            (4, 20, 16, 8, (2, 20, 16)),
            (100, 2000, 1900, 8, (14, 2000, 1900)),
            # Short request: the padded local query lifts ``seq_len`` to the
            # rank slice, never by the padding twice (no invented third token).
            (1, 1, 0, 2, (2, 2, 0)),
            (7, 7, 0, 4, (2, 7, 0)),
            # PCP=1 is identity (the tuple still reports seq_len >= context + query).
            (100, 1100, 1000, 1, (100, 1100, 1000)),
        ],
    )
    def test_projection_keeps_the_cached_prefix(self, query_len, seq_len, context, pcp, expected):
        from tensor_cast.core.pcp import project_pcp_prefill_lengths

        local_query, local_seq, local_context = project_pcp_prefill_lengths(query_len, seq_len, context, pcp)
        assert (local_query, local_seq, local_context) == expected
        # Invariants: the prefix is never lost, the sequence covers its (possibly
        # padded) rank slice, and a short request does not grow a phantom prefix.
        assert local_seq >= local_context + local_query
        assert local_seq >= query_len
        if local_context == 0:
            assert local_query <= local_seq == max(seq_len, local_query)

    def test_metadata_separates_prefix_from_the_gathered_rows(self):
        from tensor_cast.core.pcp import build_pcp_batch_metadata

        # 1000 cached tokens + 26 sharded rows per rank at PCP=4: the gathered
        # block pads to 4 x 26 = 104 new rows on top of the untouched prefix.
        metadata = build_pcp_batch_metadata([26], [1100], 4, [1000])
        assert metadata["pcp_global_query_lens"].tolist() == [104]
        assert metadata["pcp_global_seq_lens"].tolist() == [1104]
        assert metadata["pcp_local_context_lens"].tolist() == [1000]
        # Only the new tokens are gathered, so the permutations cover 4 x 26 rows.
        assert metadata["pcp_restore_idx"].numel() == 104

    def test_prefill_inputs_keep_start_pos_at_the_end_of_the_prefix(self):
        """End-to-end: ``start_pos`` still points past the cached prefix under PCP."""
        import torch

        from tensor_cast.core.input_generator import generate_inputs
        from tensor_cast.core.user_config import RequestInfo

        class FakeModelConfig:
            mtp_config = None
            parallel_config = ParallelConfig(world_size=8, tensor_parallel_size=1, prefill_context_parallel_size=8)
            hf_config = type(
                "HF",
                (),
                {
                    "model_type": "glm5_next",
                    "layer_types": ["full_attention"],
                    "num_key_value_heads": 8,
                    "num_attention_heads": 8,
                    "head_dim": 64,
                    "hidden_size": 512,
                },
            )()
            # Placeholder hooks: the GLM KDA + attention layers are not built.
            mla_config = None
            draft_method = None
            dtype = None

            def draft_block_size(self):  # pragma: no cover - no spec decode here
                return 0

        class FakeModel:
            model_config = FakeModelConfig()
            is_vl_model = False
            model_type = "glm5_next"
            num_hidden_layers = 1
            head_dim = 64
            text_config = FakeModelConfig.hf_config

        request = RequestInfo(query_len=100, seq_len=1100, concurrency=1, is_decode=False, context_length=1000)
        meta = generate_inputs(FakeModel(), [request])["attention_meta"]
        local_query = 2 * ((100 + 2 * 8 - 1) // (2 * 8))
        assert meta.query_lens_values == [local_query]
        # The cached prefix is not silently dropped: absolute start position and
        # KV sizing keep the full context instead of restarting at 0.
        assert meta.start_pos == 1000
        assert meta.seq_lens_values == [1100]
        assert meta.max_total_seq_len == 1100
        assert meta.pcp_global_seq_lens.tolist() == [1000 + 8 * local_query]
        assert meta.pcp_local_context_lens.tolist() == [1000]
        assert meta.slot_mapping.numel() == local_query
        del torch


class TestPcpVisibleLengths:
    """Owner-local causal lengths for every physical row (padding=0)."""

    def test_padding_zero_and_decode_replicated(self):
        from tensor_cast.core.pcp import PCPBatchLayout

        # Prefill q=7 pads to 4 local rows (rank0: head [0,1] + tail [6,-1]);
        # the decode row is replicated on every rank with its full context.
        layout = PCPBatchLayout((7, 1), (7, 5), (False, True), 2)
        assert layout.visible_lengths(0) == [1, 2, 7, 0, 5]
        assert layout.visible_lengths(1) == [3, 4, 5, 6, 5]

    def test_owner_interleave_splits_visible_context(self):
        from tensor_cast.core.pcp import PCPBatchLayout

        layout = PCPBatchLayout((7, 1), (7, 5), (False, True), 2)
        assert layout.visible_lengths(0, owners=2, owner_rank=0) == [1, 1, 4, 0, 3]
        assert layout.visible_lengths(0, owners=2, owner_rank=1) == [0, 1, 3, 0, 2]

    def test_total_visible_matches_causal_pairs(self):
        from tensor_cast.core.pcp import PCPBatchLayout

        # Ragged batch with cached prefixes and non-aligned final chunks: the
        # per-row visible lengths must sum to the exact causal pair count.
        layout = PCPBatchLayout((4096, 13), (122060, 19), (False, False), 8)
        for rank in range(layout.size):
            assert sum(layout.visible_lengths(rank)) == layout.causal_pairs(rank)


class TestPcpCacheRowExchange:
    """exchange_pcp_cache_rows: fused-prolog packed rows -> local cache writes."""

    @staticmethod
    def _group(pcp=2):
        from tensor_cast.parallel_group import ParallelGroupManager

        return ParallelGroupManager(
            ParallelConfig(world_size=pcp, tensor_parallel_size=1, prefill_context_parallel_size=pcp)
        ).pcp_group

    def test_decode_only_or_missing_layout_skips_exchange(self):
        from types import SimpleNamespace

        from tensor_cast.core.pcp import PCPBatchLayout, exchange_pcp_cache_rows
        from tensor_cast.device import TEST_DEVICE
        from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
        from tensor_cast.runtime import Runtime

        cache = torch.empty((16, 8), dtype=torch.bfloat16, device="meta")
        group = self._group()
        decode = PCPBatchLayout((1, 1), (5, 9), (True, True), 2)
        with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
            exchange_pcp_cache_rows(cache, SimpleNamespace(pcp_layout=decode), group)
            exchange_pcp_cache_rows(cache, SimpleNamespace(pcp_layout=None), group)
        assert not runtime.event_list

    def test_exchange_reads_produced_rows_and_writes_global_slots(self):
        from types import SimpleNamespace

        from tensor_cast.core.pcp import PCPBatchLayout, exchange_pcp_cache_rows
        from tensor_cast.device import TEST_DEVICE
        from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
        from tensor_cast.runtime import Runtime

        layout = PCPBatchLayout((7, 1), (7, 5), (False, True), 2)
        local_rows = sum(layout.local_lens)  # 4 prefill rows (1 padded) + 1 decode
        global_rows = sum(layout.query_lens)
        group = self._group()
        metadata = SimpleNamespace(
            **layout.metadata(),
            slot_mapping=torch.arange(local_rows, dtype=torch.long, device="meta"),
        )
        cache = torch.empty((4, 16, 8), dtype=torch.bfloat16, device="meta")
        with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
            exchange_pcp_cache_rows(cache, metadata, group)

        events = [e.op_invoke_info for e in runtime.event_list]
        read = next(i for i in events if i.func == torch.ops.tensor_cast.sfa_c8_cache_index_select.default)
        assert read.args[0].shape == (64, 8)
        assert read.args[1] is metadata.slot_mapping
        assert read.out.shape == (local_rows, 8)
        gather = next(i for i in events if i.func == torch.ops.tensor_cast.all_gather.default)
        assert gather.args[3] == list(group.rank_group)
        write = next(i for i in events if i.func == torch.ops.tensor_cast.siso_reshape_and_cache.default)
        assert write.args[0].shape == (global_rows, 8)
        assert write.args[2].shape == (global_rows,)

        # Read cost covers the produced rows plus the slot map, never the full
        # cache capacity; the rows are also written once.
        properties = read.get_perf_properties()
        row_bytes = local_rows * 8 * cache.element_size()
        assert properties.memory_read_bytes == row_bytes + local_rows * 8
        assert properties.memory_write_bytes == row_bytes


class TestPcpTemplateCaptureGuard:
    """Review: ``template_graph capture --pcp-size`` must not silently capture PCP=1."""

    def test_capture_refuses_pcp_greater_than_one(self, tmp_path):
        from cli.inference.template_graph import main

        argv = [
            'capture',
            '--model-id',
            'GLM-5.3-Flash',
            '--device',
            'TEST_DEVICE',
            '--num-queries',
            '1',
            '--query-length',
            '128',
            '--num-devices',
            '8',
            '--tp-size',
            '1',
            '--pcp-size',
            '8',
            '--cache-dir',
            str(tmp_path),
        ]
        with pytest.raises(SystemExit) as excinfo:
            main(argv)
        assert excinfo.value.code == 2


class TestPcpShapeHelperEdges:
    """A3/A4: validation edges of the shared PCP shape helpers."""

    def test_local_tokens_rejects_negative_and_zero_pcp(self):
        from tensor_cast.core.pcp import compute_pcp_local_tokens

        with pytest.raises(ValueError, match="query_len must be non-negative"):
            compute_pcp_local_tokens(-1, 4)
        with pytest.raises(ValueError, match="pcp_size must be >= 1"):
            compute_pcp_local_tokens(8, 0)

    def test_local_tokens_pcp_one_is_identity(self):
        from tensor_cast.core.pcp import compute_pcp_local_tokens

        assert compute_pcp_local_tokens(7, 1) == 7

    def test_projection_rejects_invalid_inputs(self):
        from tensor_cast.core.pcp import project_pcp_prefill_lengths

        with pytest.raises(ValueError, match="context_length must be non-negative"):
            project_pcp_prefill_lengths(8, 8, -1, 2)
        with pytest.raises(ValueError, match="at least one new token"):
            project_pcp_prefill_lengths(0, 8, 8, 2)
        with pytest.raises(ValueError, match="pcp_size must be >= 1"):
            project_pcp_prefill_lengths(8, 8, 0, 0)

    def test_chunk_size_rejects_odd_rank_slice(self):
        from tensor_cast.core.pcp import _pcp_chunk_size

        assert _pcp_chunk_size(8) == 4
        with pytest.raises(ValueError, match="even rank-local token count"):
            _pcp_chunk_size(7)

    @pytest.mark.parametrize("helper", ["pcp_restore_index", "pcp_output_index"])
    def test_index_helpers_reject_zero_pcp(self, helper):
        import tensor_cast.core.pcp as pcp

        with pytest.raises(ValueError, match="pcp_size must be >= 1"):
            getattr(pcp, helper)([4], 0)
        assert getattr(pcp, helper)([], 2).numel() == 0

    def test_metadata_validates_shapes_and_defaults_the_prefix(self):
        from tensor_cast.core.pcp import build_pcp_batch_metadata

        with pytest.raises(ValueError, match="one sequence length per query length"):
            build_pcp_batch_metadata([4, 4], [8], 2)
        with pytest.raises(ValueError, match="one cached-prefix length per query length"):
            build_pcp_batch_metadata([4], [8], 2, [0, 0])
        # Omitting the prefix means "no cached history".
        assert build_pcp_batch_metadata([4], [8], 2)["pcp_local_context_lens"].tolist() == [0]


class TestPcpVarlenPrefill:
    """A3: the varlen entry projects prefill rows and keeps decode rows untouched."""

    class _FakeModel:
        class _Config:
            mtp_config = None
            parallel_config = ParallelConfig(world_size=8, tensor_parallel_size=1, prefill_context_parallel_size=8)
            hf_config = type(
                "HF",
                (),
                {
                    "model_type": "glm5_next",
                    "layer_types": ["full_attention"],
                    "num_key_value_heads": 8,
                    "num_attention_heads": 8,
                    "head_dim": 64,
                    "hidden_size": 512,
                },
            )()
            mla_config = None
            draft_method = None
            dtype = None

            def draft_block_size(self):
                return 0

        model_config = _Config()
        is_vl_model = False
        model_type = "glm5_next"
        num_hidden_layers = 1
        head_dim = 64
        text_config = _Config.hf_config

    def _requests(self):
        from tensor_cast.core.user_config import RequestInfo

        return [
            RequestInfo(query_len=8, seq_len=8, concurrency=1, is_decode=False),
            # 16 cached tokens + 4 new ones: the prefix must survive the projection.
            RequestInfo(query_len=4, seq_len=20, concurrency=1, is_decode=False),
        ]

    def test_varlen_prefill_projects_every_row_and_carries_the_prefix(self):
        from tensor_cast.core.input_generator import generate_inputs_varlen

        meta = generate_inputs_varlen(self._FakeModel(), self._requests(), 128)["attention_meta"]
        # 8 tokens -> 2 local rows, 4 new tokens (+16 cached) -> 2 local rows.
        assert meta.query_lens_values == [2, 2]
        assert meta.seq_lens_values == [8, 20]
        assert meta.pcp_local_context_lens.tolist() == [0, 16]
        # Mixed prefixes cannot share one absolute start position.
        assert meta.start_pos is None
        # The gathered batch multiplies only the new tokens by PCP.
        assert meta.pcp_global_query_lens.tolist() == [16, 16]
        assert meta.pcp_global_seq_lens.tolist() == [16, 32]
        assert meta.pcp_restore_idx.numel() == 32
        assert meta.slot_mapping.numel() == 4

    def test_varlen_start_pos_tracks_the_cached_prefix(self):
        from tensor_cast.core.input_generator import generate_inputs_varlen
        from tensor_cast.core.user_config import RequestInfo

        requests = [RequestInfo(query_len=4, seq_len=20, concurrency=1, is_decode=False, context_length=16)]
        meta = generate_inputs_varlen(self._FakeModel(), requests, 128)["attention_meta"]
        # ``query_lens`` is rank-local (2), so ``seq_len - query_len`` (18) is the
        # padding, not the prefix; start_pos must come from the carried prefix.
        assert meta.query_lens_values == [2]
        assert meta.seq_lens_values == [20]
        assert meta.start_pos == 16

    def test_varlen_short_request_does_not_invent_history(self):
        from tensor_cast.core.input_generator import generate_inputs_varlen
        from tensor_cast.core.user_config import RequestInfo

        requests = [RequestInfo(query_len=1, seq_len=1, concurrency=1, is_decode=False)]
        meta = generate_inputs_varlen(self._FakeModel(), requests, 128)["attention_meta"]
        # One token pads to a two-row rank slice with no cached prefix: start at 0.
        assert meta.query_lens_values == [2]
        assert meta.seq_lens_values == [2]
        assert meta.start_pos == 0

    def test_varlen_decode_rows_keep_their_local_lengths(self):
        from tensor_cast.core.input_generator import generate_inputs_varlen
        from tensor_cast.core.user_config import RequestInfo

        requests = [RequestInfo(query_len=1, seq_len=1024, concurrency=1, is_decode=True)]
        meta = generate_inputs_varlen(self._FakeModel(), requests, 128)["attention_meta"]
        # Decode rows are never token-sharded, so no PCP permutations are built.
        assert meta.query_lens_values == [1]
        assert meta.seq_lens_values == [1024]
        assert meta.pcp_restore_idx is None


class TestPcpGatherLayerPaths:
    """A4: the layers that must see the whole sequence under PCP."""

    @staticmethod
    def _metadata(pcp_size=2, local=4):
        from tensor_cast.core.pcp import build_pcp_batch_metadata
        from tensor_cast.layers.attention import AttentionMetadataTensorCast

        payload = build_pcp_batch_metadata([local], [local], pcp_size, [0])
        return AttentionMetadataTensorCast(
            query_start_loc=torch.tensor([0, local]),
            seq_lens=torch.tensor([local]),
            query_lens=torch.tensor([local]),
            seq_lens_values=[local],
            query_lens_values=[local],
            is_decode_values=[False],
            max_total_seq_len=local,
            start_pos=0,
            **payload,
        )

    @staticmethod
    def _pcp_group():
        from tensor_cast.model_config import ParallelConfig
        from tensor_cast.parallel_group import ParallelGroupManager

        return ParallelGroupManager(
            ParallelConfig(world_size=2, tensor_parallel_size=1, prefill_context_parallel_size=2)
        ).pcp_group

    def test_kda_prefill_gathers_then_restores_causal_order(self):
        from types import SimpleNamespace

        from tensor_cast.layers import glm5_next

        heads, dim, local = 2, 8, 4

        class _Linear(torch.nn.Module):
            def __init__(self, out):
                super().__init__()
                self.out = out

            def forward(self, hidden):
                return torch.zeros(*hidden.shape[:-1], self.out, device="meta")

        class _Up(torch.nn.Module):
            def forward(self, hidden):
                return torch.zeros(*hidden.shape[:-1], 4, device="meta")

        module = torch.nn.Module()
        module.layer_idx = 0
        module.num_heads = heads
        module.head_dim = dim
        module.conv_kernel_size = 4
        module.q_proj = module.k_proj = module.v_proj = _Linear(heads * dim)
        module.forget_gate = SimpleNamespace(
            f_a_proj=_Up(),
            f_b_proj=_Linear(heads * dim),
            A_log=torch.zeros(heads, device="meta"),
            dt_bias=torch.zeros(heads * dim, device="meta"),
            safe_gate_lower_bound=-5.0,
        )
        module.b_proj = _Linear(heads)
        module.g_a_proj = _Up()
        module.g_b_proj = _Linear(heads * dim)
        module.conv1d = SimpleNamespace(weight=torch.zeros(3 * heads * dim * 4, device="meta"))
        module.o_norm = SimpleNamespace(weight=torch.zeros(dim, device="meta"), variance_epsilon=1e-6)
        module.o_proj = _Linear(dim)
        module.tensor_cast_tp_size = 1
        module.tensor_cast_tp_rank = 0
        module.tensor_cast_pcp_group = self._pcp_group()

        meta = self._metadata()
        output = glm5_next.glm5_next_kda_forward(
            module,
            torch.zeros(1, local, heads * dim, device="meta"),
            None,
            attention_meta=meta,
            kv_cache_by_layers={0: torch.empty((2, 800), dtype=torch.uint8, device="meta")},
        )
        # The PCP all-reduce keeps the gathered rows; the layer then selects
        # this rank's own DualChunkSwap rows.
        assert output.shape == (1, local, dim)

    def test_mla_cache_gather_is_a_noop_without_pcp(self):
        import torch as _torch

        from tensor_cast.layers.mla import MultiheadLatentAttentionTensorCast

        from types import SimpleNamespace

        stub = SimpleNamespace(pcp_group=SimpleNamespace(world_size=1))
        values = _torch.zeros(4, 3, device="meta")
        slots = _torch.zeros(4, dtype=_torch.long, device="meta")
        got_values, got_slots = MultiheadLatentAttentionTensorCast._pcp_gather_kv(stub, values, slots, None)
        assert got_values is values and got_slots is slots
        got_values, got_slots = MultiheadLatentAttentionTensorCast._pcp_gather_kv(stub, values, slots, slots)
        assert got_values is values and got_slots is slots

    def test_mla_cache_gather_keeps_non_two_dimensional_payloads(self):
        import torch as _torch

        from tensor_cast.layers.mla import MultiheadLatentAttentionTensorCast

        from types import SimpleNamespace

        stub = SimpleNamespace(pcp_group=SimpleNamespace(world_size=2, all_gather=lambda v, dim=0: v))
        values = _torch.zeros(2, 4, 3, device="meta")
        slots = _torch.zeros(8, dtype=_torch.long, device="meta")
        got_values, got_slots = MultiheadLatentAttentionTensorCast._pcp_gather_kv(stub, values, slots, slots)
        assert got_values is values and got_slots is slots

    def test_mla_cache_gather_writes_the_global_sequence(self):
        import torch as _torch

        from tensor_cast.layers.mla import MultiheadLatentAttentionTensorCast

        from types import SimpleNamespace

        calls = {}

        def _all_gather(value, dim=0):
            calls["dim"] = dim
            return _torch.zeros(value.shape[0] * 2, value.shape[1], device="meta")

        stub = SimpleNamespace(pcp_group=SimpleNamespace(world_size=2, all_gather=_all_gather))
        values = _torch.zeros(4, 3, device="meta")
        slots = _torch.zeros(4, dtype=_torch.long, device="meta")
        pcp_slots = _torch.zeros(8, dtype=_torch.long, device="meta")
        got_values, got_slots = MultiheadLatentAttentionTensorCast._pcp_gather_kv(stub, values, slots, pcp_slots)
        assert got_values.shape == (8, 3) and calls["dim"] == 0
        assert got_slots is pcp_slots


class TestPcpDisplayAndCliGuards:
    """A1: operator-facing labels and CLI-level PCP guards."""

    def test_parallel_label_surfaces_pcp_only_when_enabled(self):
        from serving_cast.service.utils import format_parallel_label

        pcp = ParallelConfig(world_size=8, tensor_parallel_size=1, prefill_context_parallel_size=8)
        label = format_parallel_label(pcp, False)
        assert "PCP=8" in label
        # Non-PCP runs keep their historical label untouched.
        plain = ParallelConfig(world_size=8, tensor_parallel_size=8)
        assert "PCP" not in format_parallel_label(plain, False)

    def test_template_capture_refuses_pcp_greater_than_one(self, tmp_path):
        from cli.inference.template_graph import main

        argv = [
            "capture",
            "--model-id",
            "GLM-5.3-Flash",
            "--device",
            "TEST_DEVICE",
            "--num-queries",
            "1",
            "--query-length",
            "128",
            "--num-devices",
            "8",
            "--tp-size",
            "1",
            "--pcp-size",
            "8",
            "--cache-dir",
            str(tmp_path),
        ]
        with pytest.raises(SystemExit) as excinfo:
            main(argv)
        assert excinfo.value.code == 2
        assert not list(tmp_path.glob("*.tpl"))

    def test_template_capture_rejects_inconsistent_num_devices(self, tmp_path):
        from cli.inference.template_graph import main

        argv = [
            "capture",
            "--model-id",
            "GLM-5.3-Flash",
            "--device",
            "TEST_DEVICE",
            "--num-queries",
            "1",
            "--query-length",
            "128",
            "--num-devices",
            "4",
            "--tp-size",
            "2",
            "--pcp-size",
            "4",
            "--cache-dir",
            str(tmp_path),
        ]
        with pytest.raises(SystemExit) as excinfo:
            main(argv)
        assert excinfo.value.code == 2


class TestPcpParallelDomainValidation:
    """A1: the TP/DP domain resolver owns the PCP arithmetic once."""

    def test_domain_derivation_includes_pcp(self):
        config = ParallelConfig(world_size=8, tensor_parallel_size=2, prefill_context_parallel_size=4)
        # world = TP x DP x PP x PCP -> DP = 8 / (2 * 1 * 4).
        assert (config.tensor_parallel_size, config.data_parallel_size) == (2, 1)

    def test_explicit_domain_that_breaks_the_product_is_rejected(self):
        with pytest.raises(ValueError, match=r"o_proj: tensor_size \(2\) \* data_size \(3\)"):
            ParallelConfig(
                world_size=8,
                tensor_parallel_size=2,
                prefill_context_parallel_size=4,
                o_proj_data_parallel_size=3,
            )

    def test_world_must_divide_by_tp_pp_pcp(self):
        with pytest.raises(ValueError, match="must be divisible by"):
            ParallelConfig(world_size=8, tensor_parallel_size=4, prefill_context_parallel_size=4)

    def test_pcp_lower_bound_is_enforced(self):
        with pytest.raises(ValueError, match="must be >= 1"):
            ParallelConfig(world_size=8, tensor_parallel_size=4, prefill_context_parallel_size=0)


class TestPcpWeightSwitchLinear:
    """A3: the PCP o_proj gathers resident weights for the full-width projection."""

    @staticmethod
    def _wrapper(tp_size, pcp_size, in_features=8, out_features=8):
        from tensor_cast.layers.parallel_linear import PcpWeightSwitchLinear
        from tensor_cast.parallel_group import ParallelGroupManager

        manager = ParallelGroupManager(
            ParallelConfig(
                world_size=tp_size * pcp_size,
                tensor_parallel_size=tp_size,
                prefill_context_parallel_size=pcp_size,
            )
        )
        inner = torch.nn.Linear(in_features, out_features, bias=False, device="meta")
        return PcpWeightSwitchLinear(
            inner,
            manager.o_proj_tp_group,
            manager.pcp_group,
            head_num=in_features,
        )

    def test_resident_weight_is_sharded_over_tp_and_pcp(self):
        wrapper = self._wrapper(tp_size=2, pcp_size=4)
        # 8 input channels / (TP 2 x PCP 4) = 1 resident column per rank.
        assert wrapper._inner.weight.shape == (8, 1)
        assert wrapper.pcp_sharded_attrs == [("weight", 1)]
        assert "pcp_size=4" in repr(wrapper)

    def test_projection_runs_on_the_gathered_full_width(self):
        from tensor_cast.layers.parallel_linear import PcpWeightSwitchLinear
        from tensor_cast.parallel_group import ParallelGroupManager

        seen = {}

        class _RecordingLinear(torch.nn.Linear):
            def forward(self, x):
                seen["weight"] = tuple(self.weight.shape)
                seen["x"] = tuple(x.shape)
                return super().forward(x)

        manager = ParallelGroupManager(
            ParallelConfig(world_size=4, tensor_parallel_size=1, prefill_context_parallel_size=4)
        )
        inner = _RecordingLinear(8, 8, bias=False, device="meta")
        wrapper = PcpWeightSwitchLinear(inner, manager.tp_group, manager.pcp_group, head_num=8)
        assert wrapper._inner.weight.shape == (8, 2)  # 1 / (TP 1 x PCP 4)
        wrapper(torch.empty(3, 8, device="meta"))
        # The projection must see the gathered [out, in] weight, not the 1/PCP
        # resident shard (the old plan billed 1/PCP of the GEMM instead).
        assert seen["weight"] == (8, 8)
        assert seen["x"] == (3, 8)

    def test_forward_gathers_the_weight_and_restores_the_resident_shard(self):
        wrapper = self._wrapper(tp_size=2, pcp_size=4)
        # The activation already carries the TP-local width (8 / TP 2 = 4); the
        # PCP gather must make the weight match it again.
        out = wrapper(torch.empty(3, 4, device="meta"))
        assert out.shape == (3, 8)
        assert wrapper._inner.weight.shape == (8, 1)

    def test_pre_gathered_weight_is_reused_without_a_second_gather(self):
        from tensor_cast.device import TEST_DEVICE
        from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
        from tensor_cast.runtime import Runtime

        wrapper = self._wrapper(tp_size=1, pcp_size=4)
        with Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
            full_weight = wrapper.gather_full_weight()
            out = wrapper(torch.empty(3, 8, device="meta"), full_weight=full_weight)
        assert tuple(full_weight["weight"].shape) == (8, 8)
        assert out.shape == (3, 8)
        gathers = [
            e.op_invoke_info
            for e in runtime.event_list
            if e.op_invoke_info.func == torch.ops.tensor_cast.all_gather.default
        ]
        # The hoisted gather is the only one; forward must not gather again.
        assert len(gathers) == 1

    def test_tp1_forward_uses_the_full_input_width(self):
        wrapper = self._wrapper(tp_size=1, pcp_size=8)
        out = wrapper(torch.empty(5, 8, device="meta"))
        assert out.shape == (5, 8)

    def test_decode_uses_the_sharded_row_parallel_path(self):
        wrapper = self._wrapper(tp_size=2, pcp_size=4)
        # Decode: the activation is already TP-local (8 / TP 2 = 4) and only the
        # PCP resident shard is taken out; both reductions then run.
        out = wrapper(torch.empty(3, 4, device="meta"), is_prefill=False)
        assert out.shape == (3, 8)
        assert wrapper._inner.weight.shape == (8, 1)

    def test_pcp_shard_must_divide_the_tp_local_width(self):
        from tensor_cast.layers.parallel_linear import PcpWeightSwitchLinear
        from tensor_cast.parallel_group import ParallelGroupManager

        # in_features=6 with TP=1 and PCP=4 leaves a non-divisible TP-local
        # width; a padded shard would feed a wider weight than the activation.
        manager = ParallelGroupManager(
            ParallelConfig(world_size=4, tensor_parallel_size=1, prefill_context_parallel_size=4)
        )
        inner = torch.nn.Linear(6, 8, bias=False, device="meta")
        with pytest.raises(ValueError, match="divisible by pcp_size"):
            PcpWeightSwitchLinear(inner, manager.o_proj_tp_group, manager.pcp_group, head_num=6)


class TestPcpShardPlan:
    """A1: the GLM5Next TP plan shards the head/attn output axes over PCP."""

    @staticmethod
    def _model(pcp_size, tp_size=1, layer_types=("linear_attention",)):
        from types import SimpleNamespace

        class _Group:
            def __init__(self, size):
                self.world_size = size
                self.rank_groups = [list(range(size))]
                self.rank_group = list(range(size))
                self.rank_in_group = 0

        class _Manager:
            def __init__(self):
                self.tp_group = _Group(tp_size)
                self.pcp_group = _Group(pcp_size)
                self.tp_pcp_group = _Group(tp_size * pcp_size)
                self.o_proj_tp_group = self.tp_group
                self.mlp_tp_group = self.tp_group
                self.lmhead_tp_group = self.tp_group
                self.vision_tp_group = self.tp_group
                self.moe_tp_group = self.tp_group

        hf = SimpleNamespace(
            # ``glm5_next`` is the registered family; the ``_text`` variant is
            # only an HF config spelling and has no model profile of its own.
            model_type="glm5_next",
            layer_types=list(layer_types),
            linear_num_heads=8,
            num_attention_heads=8,
            num_key_value_heads=8,
            head_dim=64,
            hidden_size=512,
            num_hidden_layers=len(layer_types),
        )
        # GLM5 is a VL-profile family: its decoder layers live one level down.
        inner = torch.nn.Module()
        language = torch.nn.Module()
        layers = torch.nn.ModuleList()
        for layer_type in layer_types:
            attn = torch.nn.Module()
            if layer_type == "linear_attention":
                attn.num_heads = hf.linear_num_heads
                attn.tensor_cast_kda_head_projections = (
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "b_proj",
                    "forget_gate.f_b_proj",
                    "g_b_proj",
                )
            for name in ("q_proj", "k_proj", "v_proj", "b_proj", "g_b_proj", "o_proj"):
                attn.add_module(name, torch.nn.Linear(8, 8, device="meta"))
            gate = torch.nn.Module()
            gate.add_module("f_b_proj", torch.nn.Linear(8, 8, device="meta"))
            attn.add_module("forget_gate", gate)
            layer = torch.nn.Module()
            layer.add_module("self_attn", attn)
            layers.append(layer)
        language.add_module("layers", layers)
        inner.add_module("language_model", language)
        model = SimpleNamespace(
            parallel_group_manager=_Manager(),
            model_config=SimpleNamespace(
                parallel_config=ParallelConfig(
                    world_size=pcp_size * tp_size,
                    tensor_parallel_size=tp_size,
                    prefill_context_parallel_size=pcp_size,
                ),
                embedding_parallel=None,
                mla_config=None,
                mtp_config=None,
            ),
            hf_config=hf,
            text_config=hf,
            is_vl_model=False,
            _inner=inner,
        )
        model.replacements = {}
        model.unwrap = lambda: model
        model._replace_module = lambda name, module: model.replacements.__setitem__(name, module)
        return model

    def test_tp1_kda_projection_and_o_proj_are_pcp_sharded(self):
        from tensor_cast.adapter.patch_report import PatchReport
        from tensor_cast.transformers.transformations import shard_model_by_tp

        model = self._model(pcp_size=2, tp_size=1)
        report = PatchReport(pass_name="Shard")
        shard_model_by_tp(model, report=report)
        sharded = " ".join(report.replaced_modules)
        # TP=1: the KDA projections keep one H/PCP head shard and the attention
        # output projection is sliced over the linearized TP x PCP grid.
        assert "language_model.layers.0.self_attn.q_proj" in sharded
        assert "language_model.layers.0.self_attn.o_proj" in sharded
        # Only the PCP-specific patterns matter here; the generic MLP/lm_head
        # globs of the full model are outside this minimal stub.
        assert not [name for name in report.unmatched_patterns if "self_attn" in name]

    def test_o_proj_uses_the_full_weight_switch_path(self):
        from tensor_cast.layers.parallel_linear import PcpWeightSwitchLinear
        from tensor_cast.transformers.transformations import shard_model_by_tp

        model = self._model(pcp_size=4, tp_size=1, layer_types=("full_attention",))
        shard_model_by_tp(model)
        wrapper = model.replacements["language_model.layers.0.self_attn.o_proj"]
        assert isinstance(wrapper, PcpWeightSwitchLinear)
        # Resident weight keeps 1/PCP of the TP-local input width and is gathered
        # back before the projection (FULL_WEIGHT), not all-reduced as partials.
        assert wrapper._inner.weight.shape == (8, 2)
        assert wrapper.pcp_sharded_attrs == [("weight", 1)]

    def test_full_attention_o_proj_is_wrapped_once_over_tp_and_pcp(self):
        from tensor_cast.layers.parallel_linear import PcpWeightSwitchLinear
        from tensor_cast.transformers.transformations import shard_model_by_tp

        model = self._model(pcp_size=2, tp_size=2, layer_types=("full_attention",))
        shard_model_by_tp(model)
        wrapper = model.replacements["language_model.layers.0.self_attn.o_proj"]
        assert isinstance(wrapper, PcpWeightSwitchLinear)
        # The broad MLA o_proj glob and the PCP-specific entry both match this
        # module; the specific one must replace it (not shard the already
        # sharded inner again): 8 / (TP 2 x PCP 2) = 2 resident columns.
        assert wrapper._inner.weight.shape == (8, 2)

    def test_kda_projections_shard_over_the_combined_tp_pcp_grid(self):
        from tensor_cast.layers.parallel_linear import ColumnParallelLinear, RowParallelLinear
        from tensor_cast.transformers.transformations import shard_model_by_tp

        model = self._model(pcp_size=2, tp_size=2, layer_types=("linear_attention",))
        shard_model_by_tp(model)
        kda_q = model.replacements["language_model.layers.0.self_attn.q_proj"]
        kda_o = model.replacements["language_model.layers.0.self_attn.o_proj"]
        # get_kda_parallel_size = TP x PCP = 4: one H/4 head shard per rank and
        # the o_proj partial output follows the same grid.
        assert isinstance(kda_q, ColumnParallelLinear) and kda_q.tp_size == 4
        assert isinstance(kda_o, RowParallelLinear) and kda_o.tp_size == 4
        assert kda_o.reduce_output is False

    def test_plan_requires_layer_types(self):
        import copy

        from tensor_cast.transformers.transformations import shard_model_by_tp

        model = self._model(pcp_size=2)
        model.text_config = copy.copy(model.hf_config)
        model.text_config.layer_types = None
        model.is_vl_model = True  # the plan reads text_config for VL models
        with pytest.raises(ValueError, match="requires layer_types"):
            shard_model_by_tp(model)


class TestPcpUserConfigWorldBounds:
    """A1: the user-facing layer rejects impossible PCP degrees before ParallelConfig."""

    @pytest.mark.parametrize("pcp_size", [0, -1])
    def test_pcp_below_one_names_the_field(self, pcp_size):
        from tensor_cast.core.user_config import UserInputConfig

        # The modulo that divides the world by PCP would raise ZeroDivisionError
        # for 0; the user layer must report the flag it was given instead.
        with pytest.raises(ValueError, match=rf"pcp_size \({pcp_size}\) must be >= 1"):
            UserInputConfig(world_size=8, tp_size=8, pcp_size=pcp_size)

    def test_pcp_may_not_exceed_the_device_count(self):
        from tensor_cast.core.user_config import UserInputConfig

        with pytest.raises(ValueError, match="must not exceed world_size"):
            UserInputConfig(world_size=1, tp_size=1, pcp_size=2)
        with pytest.raises(ValueError, match="must not exceed world_size"):
            UserInputConfig(world_size=2, tp_size=1, pcp_size=4)

    def test_world_must_divide_by_pcp(self):
        from tensor_cast.core.user_config import UserInputConfig

        # Seven devices cannot be split into equal PCP groups.
        with pytest.raises(ValueError, match="must be divisible by pcp_size"):
            UserInputConfig(world_size=7, tp_size=1, pcp_size=2)

    def test_valid_degree_still_passes(self):
        from tensor_cast.core.user_config import UserInputConfig

        assert UserInputConfig(world_size=8, tp_size=1, pcp_size=8).get_parallel_config().data_parallel_size == 1


class TestPcpLocalRows:
    """P1: the gathered all-reduce rows are packed back into rank order."""

    def test_rank_rows_are_head_then_mirrored_tail(self):
        from tensor_cast.core.pcp import pcp_local_rows

        assert pcp_local_rows([4], 2, 0).tolist() == [0, 1, 6, 7]
        assert pcp_local_rows([4], 2, 1).tolist() == [2, 3, 4, 5]
        # Multi-request blocks are offset by PCP * local_tokens.
        assert pcp_local_rows([2, 4], 2, 1).tolist() == [1, 2, 6, 7, 8, 9]

    def test_rejects_out_of_range_rank_and_odd_slice(self):
        from tensor_cast.core.pcp import pcp_local_rows

        with pytest.raises(ValueError, match="pcp rank must be in"):
            pcp_local_rows([4], 2, 2)
        with pytest.raises(ValueError, match="even rank-local token count"):
            pcp_local_rows([3], 2, 0)


class TestPcpMoEPaths:
    """P0-1: the PCP MoE gathers tokens, routes globally and scatters partials."""

    @staticmethod
    def _pcp_group():
        from tensor_cast.model_config import ParallelConfig
        from tensor_cast.parallel_group import ParallelGroupManager

        return ParallelGroupManager(
            ParallelConfig(world_size=2, tensor_parallel_size=1, prefill_context_parallel_size=2)
        ).pcp_group

    @staticmethod
    def _runtime():
        from tensor_cast.device import TEST_DEVICE
        from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
        from tensor_cast.runtime import Runtime

        return Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE)

    @staticmethod
    def _route_tensors(tokens):
        with torch.device("meta"):
            logits = torch.zeros(tokens, 3, dtype=torch.float32)
            return logits, torch.zeros(tokens, 2, dtype=torch.long), torch.zeros(tokens, 2)

    def test_route_returns_raw_logits_for_the_pcp_gather(self):
        from types import SimpleNamespace

        from tensor_cast.layers.moe_layer import MoELayer

        class _Gate(torch.nn.Module):
            def forward(self, hidden):
                logits, indices, weights = TestPcpMoEPaths._route_tensors(hidden.shape[0])
                return logits, weights, indices

        layer = MoELayer.__new__(MoELayer)  # pylint: disable=no-value-for-parameter
        torch.nn.Module.__init__(layer)  # pylint: disable=no-value-for-parameter
        layer.gate = _Gate()
        layer.top_k = 2
        layer.norm_topk_prob = False
        layer.moe_config = SimpleNamespace(gate_router=None, gate_returns_raw_logits=False)
        logits, indices, weights = layer.route(torch.zeros(4, 8, device="meta"), return_logits=True)
        assert logits.shape == (4, 3)
        assert indices.shape == (4, 2)
        assert weights.shape == (4, 2)

    @pytest.mark.parametrize("bf16", [False, True])
    @pytest.mark.parametrize("rows,gather_shapes", [(4, [(1, 4, 32), (1, 4, 3)]), (8, [])])
    def test_forward_pcp_gathers_only_rank_local_rows(self, rows, gather_shapes, bf16):
        from types import SimpleNamespace

        from tensor_cast.layers.moe_layer import ParallelMoELayer

        class _Fused:
            shared_experts = None

            def __call__(self, x, indices, weights, *, skip_shared_experts=False, pcp_replicated=False):
                assert pcp_replicated
                return x

        def _route(x, input_ids=None, return_logits=False, **kwargs):
            assert return_logits
            assert kwargs == ({"use_bf16_router": True} if bf16 else {})
            return self._route_tensors(x.shape[0])

        layer = ParallelMoELayer.__new__(ParallelMoELayer)  # pylint: disable=no-value-for-parameter
        torch.nn.Module.__init__(layer)  # pylint: disable=no-value-for-parameter
        layer.pcp_group = self._pcp_group()
        layer.num_external_shared_experts = 0
        layer._inner = SimpleNamespace(route=_route, fused_moe=_Fused())
        meta = SimpleNamespace(
            pcp_restore_idx=torch.zeros(8, dtype=torch.long),
            pcp_global_query_lens=torch.tensor([8]),
        )
        hidden = torch.zeros(1, rows, 32, device="meta")
        with self._runtime() as runtime:
            output = layer(hidden, attention_meta=meta, use_bf16_router=bf16)
        assert output.shape == hidden.shape
        events = [e.op_invoke_info for e in runtime.event_list]
        gathers = [tuple(i.args[0].shape) for i in events if i.func == torch.ops.tensor_cast.all_gather.default]
        assert gathers == gather_shapes
        scatter = next(i for i in events if i.func == torch.ops.tensor_cast.reduce_scatter.default)
        assert scatter.args[0].shape == (1, 8, 32)
        assert scatter.args[1] == 1

    def test_replicated_experts_run_without_a_dispatch_collective(self):
        from tensor_cast.layers.moe_layer import FusedMoETensorCast
        from tensor_cast.model_config import ParallelConfig
        from tensor_cast.parallel_group import ParallelGroupManager

        ep_group = ParallelGroupManager(ParallelConfig(world_size=1, tensor_parallel_size=1)).ep_group

        class _Experts:
            def call_expert(self, expert_idx, x, *args):
                return x

        fused = FusedMoETensorCast.__new__(FusedMoETensorCast)
        torch.nn.Module.__init__(fused)
        fused.experts = _Experts()
        fused._global_tp_size = 1
        fused.expert_idx_start = 0
        fused.num_local_experts = 2
        fused.num_global_experts = 2
        fused.num_external_shared_experts = 0
        fused.ep_group = ep_group
        fused.top_k = 2
        fused.allow_dispatch_ffn_combine = True
        hidden = torch.zeros(4, 32, device="meta")
        indices = torch.zeros(4, 2, device="meta", dtype=torch.long)
        weights = torch.zeros(4, 2, device="meta")
        with self._runtime() as runtime:
            output = fused._forward_pcp_replicated(hidden, indices, weights)
        assert output.shape == (4, 32)
        events = [e.op_invoke_info for e in runtime.event_list]
        routing = next(i for i in events if i.func == torch.ops.tensor_cast.init_routing_v2.default)
        assert routing.args[0].shape == (4, 32)
        unpermute = next(i for i in events if i.func == torch.ops.tensor_cast.unpermute_tokens.default)
        assert unpermute.args[0].shape == (8, 32)


class TestPcpMlaCacheModes:
    """P2/MTP: the KV write uses the global mapping without a second gather."""

    def test_already_global_rows_swap_in_the_global_slot_mapping(self):
        import torch as _torch

        from tensor_cast.layers.mla import MultiheadLatentAttentionTensorCast

        from types import SimpleNamespace

        calls = []

        def _all_gather(value, dim=0):
            calls.append(tuple(value.shape))
            return value

        stub = SimpleNamespace(pcp_group=SimpleNamespace(world_size=2, all_gather=_all_gather))
        values = _torch.zeros(8, 3, device="meta")
        slots = _torch.zeros(4, dtype=_torch.long, device="meta")
        pcp_slots = _torch.zeros(8, dtype=_torch.long, device="meta")
        got_values, got_slots = MultiheadLatentAttentionTensorCast._pcp_gather_kv(
            stub, values, slots, pcp_slots, already_global=True
        )
        assert got_values is values and got_slots is pcp_slots
        assert calls == []


class TestPcpMtpTokenDomain:
    """P0-2: the MTP block owns the global prompt then one replicated token."""

    @staticmethod
    def _pcp_group():
        from tensor_cast.model_config import ParallelConfig
        from tensor_cast.parallel_group import ParallelGroupManager

        return ParallelGroupManager(
            ParallelConfig(world_size=2, tensor_parallel_size=1, prefill_context_parallel_size=2)
        ).pcp_group

    @staticmethod
    def _layer(pcp_group, block):
        from tensor_cast.layers.mtp import HcStreamMultiTokenPredictorLayer

        class _Identity(torch.nn.Module):
            def forward(self, hidden):
                return hidden

        class _Proj(torch.nn.Module):
            # Stands in for ``Linear(2 * hidden, hidden)``.
            def forward(self, hidden):
                return hidden[..., : hidden.shape[-1] // 2]

        layer = HcStreamMultiTokenPredictorLayer.__new__(HcStreamMultiTokenPredictorLayer)  # pylint: disable=no-value-for-parameter
        torch.nn.Module.__init__(layer)  # pylint: disable=no-value-for-parameter
        layer.emb_norm = _Identity()
        layer.hidden_norm = _Identity()
        layer.linear_proj = _Proj()
        layer.hc_mult = 1
        layer.mtp_block = block
        layer.tensor_cast_pcp_group = pcp_group
        return layer

    def _metadata(self):
        from types import SimpleNamespace

        return SimpleNamespace(
            pcp_restore_idx=torch.zeros(8, dtype=torch.long),
            pcp_global_query_lens=torch.tensor([8]),
            pcp_global_seq_lens=torch.tensor([8]),
            query_lens=torch.tensor([4]),
            seq_lens=torch.tensor([8]),
            query_lens_values=[4],
            seq_lens_values=[8],
            is_decode_values=[False],
        )

    def test_prefill_step_gathers_the_prompt_once(self):
        seen = {}

        class _Block(torch.nn.Module):
            def forward(self, hidden, **kwargs):
                seen["shape"] = tuple(hidden.shape)
                seen["meta"] = kwargs["attention_meta"]
                return hidden

        layer = self._layer(self._pcp_group(), _Block())
        hidden = torch.zeros(1, 4, 32, device="meta")
        output = layer(
            hidden, torch.zeros(1, 4, dtype=torch.long), hidden, attention_meta=self._metadata(), spec_step_idx=0
        )
        assert tuple(output.shape) == (1, 8, 32)
        assert seen["shape"] == (1, 8, 32)
        # The block sees global lens and no PCP permutation, so its sublayers
        # cannot gather the gathered rows a second time.
        assert seen["meta"].pcp_restore_idx is None
        assert seen["meta"].query_lens.tolist() == [8]

    def test_later_steps_continue_from_one_token(self):
        seen = {}

        class _Block(torch.nn.Module):
            def forward(self, hidden, **kwargs):
                seen["shape"] = tuple(hidden.shape)
                seen["meta"] = kwargs["attention_meta"]
                return hidden

        layer = self._layer(self._pcp_group(), _Block())
        inputs = torch.zeros(1, 4, 32, device="meta")
        previous = torch.zeros(1, 8, 32, device="meta")
        output = layer(
            inputs, torch.zeros(1, 4, dtype=torch.long), previous, attention_meta=self._metadata(), spec_step_idx=1
        )
        assert tuple(output.shape) == (1, 1, 32)
        assert seen["shape"] == (1, 1, 32)
        assert seen["meta"].is_decode_values == [True]
        assert seen["meta"].query_lens_values == [1]


class TestPcpOutputAndMtpTypes:
    """P2: the epilogue gathers/scatters global buffers; PCP MTP is full attention."""

    @staticmethod
    def _pcp_group():
        from tensor_cast.model_config import ParallelConfig
        from tensor_cast.parallel_group import ParallelGroupManager

        return ParallelGroupManager(
            ParallelConfig(world_size=2, tensor_parallel_size=1, prefill_context_parallel_size=2)
        ).pcp_group

    def test_output_epilogue_gathers_global_hidden_and_router(self):
        from tensor_cast.device import TEST_DEVICE
        from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
        from tensor_cast.runtime import Runtime
        from tensor_cast.transformers.builtin_model.glm5_next import run_pcp_output_epilogue

        hidden = torch.zeros(1, 4, 32, device="meta")
        with Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
            output = run_pcp_output_epilogue(hidden, self._pcp_group(), router_width=3)
        assert output.shape == (1, 4, 32)
        events = [e.op_invoke_info for e in runtime.event_list]
        gathers = [i for i in events if i.func == torch.ops.tensor_cast.all_gather.default]
        assert {tuple(i.args[0].shape) for i in gathers} == {(1, 8, 32), (1, 8, 3)}
        scatter = next(i for i in events if i.func == torch.ops.tensor_cast.reduce_scatter.default)
        assert scatter.args[0].shape == (1, 8, 32)

    def test_pcp_mtp_blocks_become_full_attention(self):
        from types import SimpleNamespace

        from tensor_cast.transformers.transformations import apply_pcp_mtp_layer_types

        cfg = SimpleNamespace(model_type="glm5_next_text", layer_types=["linear_attention"] * 6)
        apply_pcp_mtp_layer_types(cfg, 2, 2)
        assert cfg.layer_types == ["linear_attention"] * 4 + ["deepseek_sparse_attention"] * 2

        unchanged = SimpleNamespace(model_type="glm5_next_text", layer_types=["linear_attention"] * 6)
        apply_pcp_mtp_layer_types(unchanged, 2, 1)
        assert unchanged.layer_types == ["linear_attention"] * 6
