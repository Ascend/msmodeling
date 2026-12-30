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

"""Source-contract and accounting regressions for K3.1 PROLOG_V3."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tensor_cast.core.input_generator import _owner_local_page_count
from tensor_cast.performance_model import causal_local_lengths
from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo


def tensor(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, dtype=dtype, device="meta")


def properties(op, *args):
    out = op(*args)
    info = OpInvokeInfo(op, args, {}, out)
    return out, info.get_perf_properties()


def test_causal_visibility_and_empty_owner_prefix():
    # Exact interleave ownership: summing rank-local counts recovers the
    # causal global prefix separately for each token of a verification window.
    ranks = [causal_local_lengths([18], [4], 4, r) for r in range(4)]
    assert [sum(values) for values in zip(*ranks)] == [15, 16, 17, 18]
    assert causal_local_lengths([1], [1], 16, 15) == [0]
    assert causal_local_lengths([4], [4], 1, 0) == [1, 2, 3, 4]


def test_pages_are_reserved_per_request_not_fractionally_pooled():
    model = SimpleNamespace(
        model_config=SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=16))
    )
    assert _owner_local_page_count(model, 3171, 128, 24, 24 * 16904) == 216
    assert _owner_local_page_count(model, 1, 128, 2, 2, [1, 1]) == 2


def test_qli_scans_local_history_but_keeps_global_candidate_width():
    q = tensor(8, 32, 128, dtype=torch.float8_e4m3fn)
    common = (
        q,
        tensor(8, 32, dtype=torch.float32),
        tensor(8, 32, dtype=torch.float32),
        tensor(20, 128, 128, dtype=q.dtype),
        tensor(20, 128, 1, dtype=torch.float32),
        [16904],
        [8],
        [True],
    )
    out, local = properties(torch.ops.tensor_cast.quant_lightning_indexer_local.default, *common, 16, 0, 2048)
    _, full = properties(torch.ops.tensor_cast.quant_lightning_indexer_local.default, *common, 1, 0, 2048)
    assert out[0].shape == (8, 1, 2048)
    assert out[0].dtype == torch.int32 and out[1].dtype == torch.float32
    assert local.compute_ops[q.dtype].mma_ops < full.compute_ops[q.dtype].mma_ops / 15
    assert local.memory_read_bytes < full.memory_read_bytes
    # Decode has no extra pagination penalty; other input traffic is identical.
    local_pairs = sum(causal_local_lengths([16904], [8], 16, 0))
    full_pairs = sum(causal_local_lengths([16904], [8], 1, 0))
    assert full.memory_read_bytes - local.memory_read_bytes == (full_pairs - local_pairs) * 132


def test_index_write_accounts_scales_and_only_appended_owner_rows():
    op = torch.ops.tensor_cast.index_cache_write.default
    k, scale, slots = (
        tensor(192, 128, dtype=torch.float8_e4m3fn),
        tensor(192, 1, dtype=torch.float32),
        tensor(192, dtype=torch.int64),
    )
    _, p = properties(
        op, k, scale, tensor(216, 128, 128, dtype=k.dtype), tensor(216, 128, 1, dtype=scale.dtype), slots, 24
    )
    assert p.memory_write_bytes == 24 * 132
    assert p.memory_readwrite_bytes == 0


def test_candidate_transport_and_lse_payload_shapes():
    ids, score = tensor(192, 1, 2048, dtype=torch.int32), tensor(192, 1, 2048, dtype=torch.float32)
    packed = torch.ops.tensor_cast.indexer_candidate_pack(ids, score, 16, 0)
    assert packed.shape == (192, 2048, 2)
    merged = torch.ops.tensor_cast.indexer_candidate_merge(tensor(3072, 2048, 2, dtype=torch.int32), 192, 2048, 16, 0)
    assert merged.shape == (192, 1, 2048)
    payload = torch.ops.tensor_cast.attention_cp_pack(
        tensor(192, 96, 512), tensor(192, 96, 1, dtype=torch.float32), tensor(192, 96, 1, dtype=torch.float32), 16
    )
    assert payload.shape == (16, 6, 192, 516) and payload.dtype == torch.bfloat16
    output = torch.ops.tensor_cast.attention_cp_combine(payload)
    assert output.shape == (192, 6, 512)


def test_candidate_transport_accounts_sort_and_merge_work():
    ids = tensor(192, 1, 2048, dtype=torch.int32)
    scores = tensor(192, 1, 2048, dtype=torch.float32)
    _, pack = properties(torch.ops.tensor_cast.indexer_candidate_pack.default, ids, scores, 16, 0)
    assert pack.compute_ops[torch.float32].gp_ops == 192 * 2048 * (4 + 11)
    assert pack.memory_read_bytes == 192 * 2048 * 8
    assert pack.memory_write_bytes == 192 * 2048 * 8
    incoming = tensor(3072, 2048, 2, dtype=torch.int32)
    _, merge = properties(torch.ops.tensor_cast.indexer_candidate_merge.default, incoming, 192, 2048, 16, 0)
    assert merge.compute_ops[torch.float32].gp_ops == 3072 * 2048 * (4 + 4)
    assert merge.memory_read_bytes == 3072 * 2048 * 8
    assert merge.memory_write_bytes == 192 * 2048 * 4


def test_dcp_owner_slots_and_lse_merge_accounting():
    slots = tensor(192, dtype=torch.int64)
    mapped, slot_cost = properties(torch.ops.tensor_cast.context_parallel_owner_slots.default, slots, 16, 0)
    assert mapped.shape == slots.shape and mapped.dtype == slots.dtype
    assert slot_cost.compute_ops[torch.float32].gp_ops == 4 * 192
    payload, pack = properties(
        torch.ops.tensor_cast.attention_cp_pack.default,
        tensor(192, 96, 512),
        tensor(192, 96, 1, dtype=torch.float32),
        tensor(192, 96, 1, dtype=torch.float32),
        16,
    )
    assert pack.compute_ops[torch.float32].gp_ops == 192 * 96 * 18
    assert pack.memory_write_bytes == 16 * 6 * 192 * 516 * 2
    output, combine = properties(torch.ops.tensor_cast.attention_cp_combine.default, payload)
    assert output.shape == (192, 6, 512)
    assert combine.compute_ops[torch.float32].gp_ops == 16 * 6 * 192 * (18 + 2 * 512)
    assert combine.memory_read_bytes == 16 * 6 * 192 * 516 * 2
    assert combine.memory_write_bytes == 192 * 6 * 512 * 2


def test_rotary_lookup_traffic_depends_on_positions_not_cache_capacity():
    positions = tensor(192, dtype=torch.int64)
    op = torch.ops.tensor_cast.rotary_cache_lookup.default
    outputs, small = properties(op, tensor(1024, 128), positions, 64, torch.bfloat16)
    _, large = properties(op, tensor(131072, 128), positions, 64, torch.bfloat16)
    assert all(out.shape == (192, 64) and out.dtype == torch.bfloat16 for out in outputs)
    assert small.memory_read_bytes == large.memory_read_bytes == 192 * 8 + 2 * 192 * 64 * 2
    assert small.memory_write_bytes == 2 * 192 * 64 * 2


def test_sfa_head_count_controls_math_without_repeating_kv_traffic():
    common = (
        tensor(216, 128, 656, dtype=torch.uint8),
        tensor(192, 1, 2048, dtype=torch.int32),
        [16904] * 24,
        [8] * 24,
        16,
        0,
        512,
        64,
        2048,
        1,
    )
    out, padded = properties(torch.ops.tensor_cast.latent_sparse_attention.default, tensor(192, 128, 576), *common)
    _, unpadded = properties(torch.ops.tensor_cast.latent_sparse_attention.default, tensor(192, 96, 576), *common)
    assert out[0].shape == (192, 128, 512)
    assert padded.compute_ops[torch.float8_e4m3fn].mma_ops == unpadded.compute_ops[torch.float8_e4m3fn].mma_ops * 4 // 3
    # Cache read term is head-independent; only Q and output traffic changes.
    assert padded.memory_read_bytes - unpadded.memory_read_bytes == 192 * 32 * 576 * 2

    int8_args = list(common)
    int8_args[-1] = 2
    _, int8 = properties(torch.ops.tensor_cast.latent_sparse_attention.default, tensor(192, 96, 576), *int8_args)
    assert int8.compute_ops[torch.int8].mma_ops == unpadded.compute_ops[torch.float8_e4m3fn].mma_ops


@pytest.mark.parametrize('tp,dcp', [(8, 1), (8, 8), (16, 1), (16, 16)])
@pytest.mark.parametrize('cache_dtype', [torch.float8_e4m3fn, torch.int8])
def test_byte_quantized_forward_keeps_actual_heads_and_restores_tp_heads(tp, dcp, cache_dtype):
    from torch import nn
    from tensor_cast.transformers.builtin_model.kimi_k31 import KimiK31SparseAttention

    tokens, local_heads = 4, 96 // tp

    class Group:
        world_size = dcp
        rank_in_group = 0

        def all_gather(self, x, dim):
            shape = list(x.shape)
            shape[dim] *= dcp
            return x.new_empty(shape)

        def all_to_all(self, x, input_splits, output_splits):
            assert input_splits == output_splits == [1] * dcp
            assert x.shape[:2] == (dcp, local_heads)
            return x

    model = object.__new__(KimiK31SparseAttention)
    nn.Module.__init__(model)
    model.mla_config = SimpleNamespace(field_names=SimpleNamespace())
    model.quant_config = SimpleNamespace(get_quant_dtype=lambda: cache_dtype)
    model.dcp_group = Group()
    model.layer_idx = 0
    model.kv_lora_rank = 512
    model.qk_rope_head_dim = 64
    model.indexer = SimpleNamespace(topk_limit=2048, num_heads=32, head_dim=128)
    model.W_UV = tensor(local_heads, 512, 128, dtype=cache_dtype)
    model.o_proj = nn.Identity()
    model._prolog_v3 = lambda *args: (tensor(tokens, local_heads, 512), tensor(tokens, local_heads, 64), None, None)
    model._local_indexer = lambda *args: tensor(tokens, 1, 2048, dtype=torch.int32)
    model._postprocess_attention_output = lambda output, hidden: output
    model._format_forward_output = lambda output, *args: output
    seen = []
    op = torch.ops.tensor_cast.latent_sparse_attention.default

    class RecordSparseQuery(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is op:
                seen.append(args[0].shape)
            return func(*args, **(kwargs or {}))

    meta = SimpleNamespace(
        seq_lens_values=[131588],
        query_lens_values=[tokens],
        is_decode_values=[True],
        slot_mapping=tensor(tokens, dtype=torch.int64),
    )
    with RecordSparseQuery():
        output = model(
            tensor(1, tokens, 7168),
            attention_meta=meta,
            kv_cache_by_layers={0: tensor(2, 128, 656, dtype=torch.uint8)},
            indexer_cache_by_layers={0: tensor(2, 128, 128, dtype=cache_dtype)},
            indexer_scale_cache_by_layers={0: tensor(2, 128, 1)},
        )
    assert seen == [torch.Size([tokens, local_heads * dcp, 576])]
    assert output.shape == (1, tokens, local_heads * 128)


@pytest.mark.parametrize("tokens", [8, 192])
def test_prolog_fuses_absorption_for_both_phases(tokens):
    op = torch.ops.tensor_cast.mla_prolog_v3.default
    args = (
        tensor(tokens, 7168, dtype=torch.int8),
        tensor(tokens, 1, dtype=torch.float32),
        tensor(1536, 7168, dtype=torch.int8),
        tensor(1152, 1536, dtype=torch.int8),
        tensor(576, 7168, dtype=torch.int8),
        tensor(6, 128, 512),
        tensor(1536),
        tensor(512),
        tensor(1),
        tensor(1),
        tensor(1),
        tensor(216, 128, 656, dtype=torch.uint8),
        tensor(tokens, dtype=torch.int64),
        6,
        1536,
        512,
        128,
        64,
        (tokens + 15) // 16,
    )
    out, p = properties(op, *args)
    assert [x.shape for x in out] == [(tokens, 6, 512), (tokens, 6, 64), (tokens, 1536), (tokens, 1)]
    assert out[2].dtype == torch.int8 and out[3].dtype == torch.float32
    assert p.compute_ops[torch.bfloat16].mma_ops == 2 * tokens * 6 * 128 * 512
    assert p.memory_write_bytes >= ((tokens + 15) // 16) * 656


@pytest.mark.parametrize(
    "group_size, expected_groups, expected_dtype",
    [
        (-1, None, None),
        (0, 1, torch.float32),
        (32, 2, torch.float8_e8m0fnu),
    ],
)
def test_prolog_qa_group_size(group_size, expected_groups, expected_dtype):
    tokens, hidden_size, qrank, latent = 2, 64, 33, 16
    args = (
        tensor(tokens, hidden_size, dtype=torch.int8),
        tensor(tokens, 1, dtype=torch.float32),
        tensor(qrank, hidden_size, dtype=torch.int8),
        tensor(32, qrank, dtype=torch.int8),
        tensor(32, hidden_size, dtype=torch.int8),
        tensor(1, 16, latent),
        tensor(qrank),
        tensor(latent),
        None,
        None,
        None,
        tensor(1, 128, 32, dtype=torch.uint8),
        tensor(tokens, dtype=torch.int64),
        1,
        qrank,
        latent,
        16,
        16,
        tokens,
    )
    op = torch.ops.tensor_cast.mla_prolog_v3.default
    if group_size < 0:
        with pytest.raises(ValueError, match="qa_group_size must be non-negative, got -1"):
            op(*args, qa_group_size=group_size)
        return

    *_, scale = op(*args, qa_group_size=group_size)
    assert scale.shape == (tokens, expected_groups)
    assert scale.dtype == expected_dtype
