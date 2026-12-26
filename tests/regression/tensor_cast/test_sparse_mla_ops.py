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

import pytest
import torch

from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo


def test_sfa_c8_cache_write_and_gather():
    ops = torch.ops.tensor_cast
    latent = torch.arange(12.0).reshape(3, 4).to(torch.float8_e4m3fn)
    rope = torch.arange(6.0).reshape(3, 2).to(torch.bfloat16)
    scales = torch.arange(3.0).reshape(3, 1) + 1
    slots = torch.tensor([3, -1, 0])
    cache = torch.zeros(2, 2, 24, dtype=torch.int8)
    with pytest.raises(ValueError):
        ops.sfa_c8_local_cache_write(latent, rope, scales, cache, slots)
    assert torch.count_nonzero(cache) == 0

    write = ops.sfa_c8_local_cache_write.default
    cache = cache.new_zeros(2, 2, 12)
    args = (latent, rope, scales, cache, slots)
    write(*args)
    props = OpInvokeInfo(write, args, {}, None).get_perf_properties()
    assert (props.memory_read_bytes, props.memory_write_bytes, props.memory_readwrite_bytes) == (60, 36, 0)
    select = ops.sfa_c8_cache_index_select.default
    args = (cache.view(-1, 12), slots[[0, 2]])
    gathered = select(*args)
    expected = torch.cat([part.view(torch.int8) for part in (latent, rope, scales)], dim=-1)
    assert torch.equal(gathered, expected[[0, 2]])
    assert torch.count_nonzero(cache.view(-1, 12)[1:3]) == 0
    props = OpInvokeInfo(select, args, {}, gathered).get_perf_properties()
    assert (props.memory_read_bytes, props.memory_write_bytes, props.memory_readwrite_bytes) == (40, 24, 0)


@pytest.mark.parametrize("quantized,decode", [(False, 0), (False, 1), (True, 1)])
@pytest.mark.parametrize("latent_prefill", [False, True], ids=["projected", "latent"])
def test_mla_sparse_attention_prefill_value_width(quantized, decode, latent_prefill):
    width = 32 if latent_prefill else 16
    dtype = torch.float8_e4m3fn if quantized else torch.bfloat16
    q = torch.empty(3, 4, width + 8, dtype=dtype, device="meta")
    projected = q.new_empty(3, 1 if latent_prefill else 4, width)
    args = (q, projected, q.new_empty(decode, 4, 40), q.new_empty(1, 128, 40), torch.zeros(1 + decode, 1).long())
    lengths = ([0, 3, 4], [16, 8], [3, 1]) if decode else ([0, 3], [128], [3])
    args += (*map(torch.tensor, lengths), 16 if decode else width, 32, 16 if not decode else 4, None)
    kwargs = {"is_decode_values": [False, True] if decode else [False]}
    if latent_prefill:
        kwargs["prefill_latent_kv"] = True
    op = torch.ops.tensor_cast.mla_sparse_attention.default
    if quantized:
        op = torch.ops.tensor_cast.mla_sparse_attention_quant.default
        scale = q.new_ones(1)
        args += (scale, None, scale, None, scale, None, scale, None, None, None, torch.bfloat16)
    out = op(*args, **kwargs)
    assert [tensor.shape for tensor in out] == [(3, 4, width), (decode, 4, 32)]
    assert out[0].dtype == out[1].dtype == torch.bfloat16
    if not decode:
        props = OpInvokeInfo(op, args, kwargs, out).get_perf_properties()
        assert props.compute_ops[dtype].mma_ops == 2 * 3 * 16 * 4 * (width + 8 + width)
