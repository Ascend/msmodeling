# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/PSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY
# KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Billing tests for _mla_input_projection_properties.

Covers the four registered mla_kv_projection / mla_q_absorb_projection
(non-)quant estimator paths: phase-local token selection, per-row activation
reads, weight auto-reads, MMA on the activation dtype, and the quant-variant
GP dequant ops.
"""

import torch

from tensor_cast.device import TEST_DEVICE
from tensor_cast.performance_model import _mla_input_projection_properties
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.runtime import Runtime


def test_mla_kv_projection_bills_prefill_local_rows_and_full_weight():
    kv_c_normed = torch.empty((12, 512), dtype=torch.bfloat16, device="meta")
    kv_b_proj = torch.empty((512, 64), dtype=torch.bfloat16, device="meta")

    with Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        out = torch.ops.tensor_cast.mla_kv_projection(kv_c_normed, kv_b_proj, 12, 8, 0)

    # output_dim = 64 // 8; prefill rows 12, decode rows 0 -> 12 output rows
    assert out.shape == (12, 8, 8)
    props = runtime.op_invoke_infos[-1].get_perf_properties()
    # MMA: phase-local tokens * weight elements * 2
    assert props.compute_ops[torch.bfloat16].mma_ops == 12 * (512 * 64) * 2
    assert props.compute_ops[torch.bfloat16].gp_ops == 0
    # Reads: activation is billed per phase-local row (12/12 rows), weight
    # auto-read; output written back.
    activation_rows = 12 * 512 * 2
    weight_bytes = 512 * 64 * 2
    assert props.memory_read_bytes == activation_rows + weight_bytes
    assert props.memory_write_bytes == 12 * 8 * 8 * 2


def test_mla_q_absorb_projection_quant_bills_decode_tokens_and_gp_ops():
    q = torch.empty((3, 256), dtype=torch.bfloat16, device="meta")
    w_uk_t = torch.empty((128, 64), dtype=torch.bfloat16, device="meta")

    with Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        out = torch.ops.tensor_cast.mla_q_absorb_projection_quant(
            q,
            w_uk_t,
            3,  # num_decode_tokens
            16,  # qk_rope_head_dim
            0,  # num_prefill_tokens
            torch.empty((3, 4), device="meta"),
            None,
            torch.empty((4,), device="meta"),
            None,
        )

    # rows = decode tokens 3; width = w_uk_t rows + rope head dim
    assert out.shape == (3, 128, 64 + 16)
    props = runtime.op_invoke_infos[-1].get_perf_properties()
    # MMA on decode-phase tokens; quant variant adds per-token dequant GP ops
    assert props.compute_ops[torch.bfloat16].mma_ops == 3 * (128 * 64) * 2
    assert props.compute_ops[torch.bfloat16].gp_ops == 3 * 64 * 2
    # Activation reads bill the decode rows (3/3); weight + scale tensors are
    # auto-read.
    activation_rows = 3 * 256 * 2
    weight_bytes = 128 * 64 * 2
    scales = 3 * 4 * 4 + 4 * 4
    assert props.memory_read_bytes == activation_rows + weight_bytes + scales


def test_mla_input_projection_properties_direct_call_matches_registered_path():
    """Calling the helper directly on a registered OpInvokeInfo is stable."""
    kv_c_normed = torch.empty((12, 512), dtype=torch.bfloat16, device="meta")
    kv_b_proj = torch.empty((512, 64), dtype=torch.bfloat16, device="meta")

    with Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        torch.ops.tensor_cast.mla_kv_projection(kv_c_normed, kv_b_proj, 12, 8, 0)
        info = runtime.op_invoke_infos[-1]
        registered = info.get_perf_properties()
        replayed = _mla_input_projection_properties(info)

    assert replayed.compute_ops[torch.bfloat16].mma_ops == registered.compute_ops[torch.bfloat16].mma_ops
    assert replayed.memory_read_bytes == registered.memory_read_bytes
    assert replayed.memory_read_bytes == 12 * 512 * 2 + 512 * 64 * 2
