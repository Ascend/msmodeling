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

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo
from tensor_cast.transformers.builtin_model.kimi_k31 import (
    KimiK31SparseAttention,
    KimiK31QuantLinear,
    configure_deployment_precision,
)


def tensor(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, dtype=dtype, device="meta")


def properties(op, *args):
    out = op(*args)
    return out, OpInvokeInfo(op, args, {}, out).get_perf_properties()


def test_empty_history_attnres_is_norm_without_block_mixing():
    op = torch.ops.tensor_cast.attn_res_fused.default
    x, w = tensor(3, 7168), tensor(7168)
    out, p = properties(op, x, None, tensor(3, 0, 7168), w, w, w, 1e-5)
    assert all(y.shape == x.shape for y in out)
    assert p.memory_read_bytes == x.numel() * 2 + w.numel() * 2
    _, added = properties(op, x, x, tensor(3, 0, 7168), w, w, w, 1e-5)
    assert added.compute_ops[torch.float32].gp_ops - p.compute_ops[torch.float32].gp_ops == x.numel()
    _, mixed = properties(op, x, None, tensor(3, 2, 7168), w, w, w, 1e-5)
    assert mixed.compute_ops[torch.float32].gp_ops > p.compute_ops[torch.float32].gp_ops
    assert mixed.memory_read_bytes > p.memory_read_bytes


def test_conv_packed_and_batch_layout_have_identical_request_traffic():
    op = torch.ops.tensor_cast.linear_attn_causal_conv_update.default
    _, packed = properties(op, tensor(1, 2304, 48), 4, [4] * 12, True)
    _, shaped = properties(op, tensor(12, 2304, 4), 4, [4] * 12, True)
    assert packed == shaped
    # Input/output, weights, 12 histories and 12 speculative windows.
    assert shaped.memory_read_bytes == (48 * 2304 + 4 * 2304 + 12 * 3 * 2304) * 2
    assert shaped.memory_write_bytes == (48 * 2304 + 12 * 6 * 2304) * 2
    with pytest.raises(ValueError, match="request lengths"):
        op(tensor(1, 2304, 48), 4, [4] * 11)


def test_recurrent_packed_and_batch_layout_preserve_checkpoint_writes():
    op = torch.ops.tensor_cast.linear_attn_recurrent_gated_delta_rule.default
    q = tensor(12, 4, 6, 128)
    args = (q, q, q, tensor(12, 4, 6), q, 1, 1, [4] * 12, True)
    _, shaped = properties(op, *args)
    flat = tensor(1, 48, 6, 128)
    _, packed = properties(op, flat, flat, flat, tensor(1, 48, 6), flat, 1, 1, [4] * 12, True)
    assert shaped == packed
    _, old = properties(
        op,
        flat.reshape(48, 1, 6, 128),
        flat.reshape(48, 1, 6, 128),
        flat.reshape(48, 1, 6, 128),
        tensor(48, 1, 6),
        flat.reshape(48, 1, 6, 128),
        1,
        1,
    )
    state_bytes = 6 * 128 * 128 * 4
    assert old.memory_read_bytes - shaped.memory_read_bytes == 36 * state_bytes
    assert old.memory_write_bytes == shaped.memory_write_bytes
    assert old.compute_ops == shaped.compute_ops


def test_qli_metadata_is_small_and_a_dependency_of_scoring():
    metadata, p = properties(
        torch.ops.tensor_cast.quant_lightning_indexer_metadata.default,
        tensor(13, dtype=torch.int32),
        tensor(12, dtype=torch.int32),
        32,
        128,
        2048,
        16,
        0,
    )
    assert metadata.shape == (1024,) and metadata.dtype == torch.int32
    assert p.memory_read_bytes == 25 * 4
    assert p.memory_write_bytes == 4096
    assert p.compute_ops[torch.float32].mma_ops == 0
    assert "metadata" in str(torch.ops.tensor_cast.quant_lightning_indexer_local.default._schema)


@pytest.mark.parametrize("wrapped", [False, True])
def test_dsa_post_attention_projections_restore_bf16_weights_and_matmul(wrapped):
    attn = object.__new__(KimiK31SparseAttention)
    nn.Module.__init__(attn)
    attn.mla_config = SimpleNamespace(field_names=SimpleNamespace())
    attn.g_proj = KimiK31QuantLinear(nn.Linear(64, 16, bias=False, device="meta"))
    attn.o_proj = KimiK31QuantLinear(nn.Linear(16, 64, bias=False, device="meta"))
    owner = attn
    if wrapped:
        owner = nn.Module()
        owner.g_proj, owner.o_proj = attn.g_proj, attn.o_proj
        del attn.g_proj, attn.o_proj
        attn._inner = owner
        attn.mla_config.field_names.o_proj = "o_proj"
    root = nn.Module()
    root.attn = attn
    root.mlp_res_proj = KimiK31QuantLinear(nn.Linear(64, 1, bias=False, device="meta"))
    model = SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k31"), _inner=root)
    configure_deployment_precision(model)
    assert type(root.mlp_res_proj) is nn.Linear
    assert owner.g_proj.weight.dtype == owner.o_proj.weight.dtype == torch.bfloat16
    assert owner.g_proj.weight.numel() + owner.o_proj.weight.numel() == 2048
    seen = []

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            seen.append(func)
            return func(*args, **(kwargs or {}))

    with Record():
        owner.o_proj(owner.g_proj(tensor(48, 64)))
    assert seen.count(torch.ops.aten.mm.default) == 2
    assert not any("quant" in str(op) for op in seen)


@pytest.mark.parametrize("tokens,heads", [(48, 6), (0, 6), (4, 96)])
def test_query_gather_prep_is_one_copy(tokens, heads):
    q, rope = tensor(tokens, heads, 512), tensor(tokens, heads, 64)
    out, p = properties(torch.ops.tensor_cast.query_gather_prep_head_major.default, q, rope)
    assert out.shape == (heads, tokens, 576)
    assert out.is_contiguous() and out.dtype == q.dtype
    assert p.memory_read_bytes == p.memory_write_bytes == tokens * heads * 576 * 2
    assert not p.compute_ops


def test_owner_slots_are_shared_only_within_forward_and_physical_cache_group():
    from tensor_cast.transformers.builtin_model.kimi_k31 import _prepare_owner_slots

    meta = SimpleNamespace(slot_mapping=tensor(48, dtype=torch.int64))
    cache = {}
    first = _prepare_owner_slots(meta, 16, 0, cache)
    assert _prepare_owner_slots(meta, 16, 0, cache) is first
    # Same request geometry in a different physical group cannot reuse slots.
    other = SimpleNamespace(slot_mapping=tensor(48, dtype=torch.int64))
    assert _prepare_owner_slots(other, 16, 0, cache) is not first
    assert _prepare_owner_slots(meta, 16, 1, cache) is not first
    assert _prepare_owner_slots(meta, 16, 0, {}) is not first
    single = _prepare_owner_slots(meta, 1, 0, {})
    assert single.shape == meta.slot_mapping.shape


@pytest.mark.parametrize("writes,save", [(0, False), (0, True), (1, False), (1, True), (2, True)])
def test_recurrent_checkpoint_policy_respects_write_passes(writes, save):
    q = tensor(2, 4, 1, 8)
    beta = tensor(2, 4, 1)
    op = torch.ops.tensor_cast.linear_attn_recurrent_gated_delta_rule.default
    _, p = properties(op, q, q, q, beta, q, 0, writes, [4, 4], save)
    state_rows = 8 if save else 2
    assert p.memory_write_bytes == q.numel() * 2 + writes * state_rows * 8 * 8 * 4


def test_conv_history_policy_does_not_infer_speculation_from_request_lengths():
    op = torch.ops.tensor_cast.linear_attn_causal_conv_update.default
    _, plain = properties(op, tensor(12, 2304, 4), 4, [4] * 12)
    _, speculative = properties(op, tensor(12, 2304, 4), 4, [4] * 12, True)
    assert speculative.memory_read_bytes == plain.memory_read_bytes
    assert speculative.memory_write_bytes - plain.memory_write_bytes == 12 * 3 * 2304 * 2
