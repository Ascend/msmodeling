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

"""DCP merge accounts for real statistics and preserves native payload precision."""

import pytest
import torch

from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo


def props(op, *args):
    out = op(*args)
    return out, OpInvokeInfo(op, args, {}, out).get_perf_properties()


@pytest.mark.parametrize("dtype,lanes", [(torch.bfloat16, 4), (torch.float16, 4), (torch.float32, 1)])
def test_pack_and_combine_shapes_traffic_and_fp32_reduction(dtype, lanes):
    output = torch.empty(3, 8, 16, device="meta", dtype=dtype)
    lse = torch.empty(3, 8, 1, device="meta", dtype=torch.float32)
    packed, pack = props(torch.ops.tensor_cast.pack_dcp_output_lse.default, output, lse, 4)
    assert packed.shape == (4, 2, 3, 16 + lanes)
    assert packed.dtype == dtype
    assert pack.memory_read_bytes == output.numel() * output.element_size() + lse.numel() * 4
    assert pack.memory_write_bytes == packed.numel() * packed.element_size()
    combined, combine = props(torch.ops.tensor_cast.dcp_lse_combine.default, packed)
    assert combined.shape == (3, 2, 16)
    assert combined.dtype == dtype
    assert combine.memory_read_bytes == (packed.numel() + 4 * 2 * 3 * lanes) * packed.element_size()
    assert combine.memory_write_bytes == combined.numel() * combined.element_size()
    assert combine.compute_ops[torch.float32].gp_ops > 0
    assert sum(v.mma_ops for v in combine.compute_ops.values()) == 0


@pytest.mark.parametrize("bad", ["heads", "shape", "dtype"])
def test_pack_rejects_invalid_statistics(bad):
    output = torch.empty(3, 8, 16, device="meta", dtype=torch.bfloat16)
    lse = torch.empty(3, 8, 1, device="meta", dtype=torch.float32)
    owners = 4
    if bad == "heads":
        owners = 3
    elif bad == "shape":
        lse = torch.empty(3, 7, 1, device="meta", dtype=torch.float32)
    else:
        lse = lse.to(torch.bfloat16)
    with pytest.raises(ValueError):
        torch.ops.tensor_cast.pack_dcp_output_lse(output, lse, owners)


def test_dcp_core_exposes_lse_and_charges_its_write():
    q = torch.empty(4, 2, 16, device="meta", dtype=torch.bfloat16)
    projected = torch.empty(0, 2, 16, device="meta", dtype=q.dtype)
    absorbed = torch.empty(4, 2, 24, device="meta", dtype=q.dtype)
    cache = torch.empty(8, 128, 24, device="meta", dtype=q.dtype)
    table = torch.empty(1, 8, device="meta", dtype=torch.int64)
    cu = torch.empty(2, device="meta", dtype=torch.int64)
    lens = torch.empty(1, device="meta", dtype=torch.int64)
    args = (q, projected, absorbed, cache, table, cu, lens, lens, 8, 16)
    old, old_p = props(torch.ops.tensor_cast.multihead_latent_attention.default, *args)
    new, new_p = props(torch.ops.tensor_cast.multihead_latent_attention_with_lse.default, *args)
    assert len(old) == 2 and len(new) == 3
    assert new[2].shape == (4, 2, 1) and new[2].dtype == torch.float32
    assert new_p.memory_write_bytes - old_p.memory_write_bytes == 4 * 2 * 4
    assert old_p.compute_ops == new_p.compute_ops


def test_quantized_dcp_core_returns_float_lse_and_float_output():
    q = torch.empty(4, 2, 16, device="meta", dtype=torch.int8)
    projected = torch.empty(0, 2, 16, device="meta", dtype=q.dtype)
    absorbed = torch.empty(4, 2, 24, device="meta", dtype=q.dtype)
    cache = torch.empty(8, 128, 24, device="meta", dtype=q.dtype)
    table = torch.empty(1, 8, device="meta", dtype=torch.int64)
    cu = torch.empty(2, device="meta", dtype=torch.int64)
    lens = torch.empty(1, device="meta", dtype=torch.int64)
    scale = torch.empty((), device="meta", dtype=torch.float32)
    args = (
        q,
        projected,
        absorbed,
        cache,
        table,
        cu,
        lens,
        lens,
        8,
        16,
        None,
        None,
        scale,
        None,
        scale,
        None,
        scale,
        None,
        scale,
        None,
        None,
        None,
        torch.bfloat16,
    )
    out, properties = props(torch.ops.tensor_cast.multihead_latent_attention_quant_with_lse.default, *args)
    assert out[1].shape == (4, 2, 16) and out[1].dtype == torch.bfloat16
    assert out[2].shape == (4, 2, 1) and out[2].dtype == torch.float32
    assert sum(v.mma_ops for v in properties.compute_ops.values()) > 0


def test_legacy_sparse_dcp_merge_keeps_local_heads_and_fp32_exchange():
    from types import SimpleNamespace
    from tensor_cast.layers.mla import MultiheadLatentAttentionTensorCast

    class Group:
        world_size = 2

        def all_to_all(self, payload, input_splits, output_splits):
            self.payload = payload
            self.splits = (input_splits, output_splits)
            return payload

    group = Group()
    attention = SimpleNamespace(dcp_group=group, _num_heads_per_rank=2)
    output = torch.ones(6, 4, 16, dtype=torch.bfloat16)
    # Pin the default dtype: another module may have left float16 as the global
    # default, which changes the fp32 exchange buffer this test inspects.
    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        merged = MultiheadLatentAttentionTensorCast._legacy_sparse_dcp_merge_all_to_all(attention, output, 2, 3)
    finally:
        torch.set_default_dtype(original_dtype)
    assert group.payload.shape == (4, 6 * 17)
    assert group.payload.dtype == torch.float32
    assert group.splits == ([2, 2], [2, 2])
    torch.testing.assert_close(merged, output[:, :2, :])
