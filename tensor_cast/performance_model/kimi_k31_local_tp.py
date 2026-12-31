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
import torch

from .base import PerformanceModel
from .cost_utils import accumulate_compute_ops, elementwise_sigmoid_ops, rmsnorm_ops
from .op_estimator_registry import get_op_estimator, register_op_estimator
from .op_invoke_info import OpInvokeInfo


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.kimi_k31_beta_projection.default)
def _(info):
    x, weight = info.args[:2]
    p = info.get_memory_access_properties()
    accumulate_compute_ops(p, x.dtype, mma_ops=2 * x.numel() * weight.shape[0])
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.kimi_k31_gated_rmsnorm_transpose.default)
def _(info):
    core = info.args[0]
    p = info.get_memory_access_properties()
    rows = core.numel() // core.shape[-1]
    accumulate_compute_ops(
        p,
        torch.float32,
        gp_ops=rmsnorm_ops(rows, core.shape[-1]) + 2 * core.numel() + elementwise_sigmoid_ops(core.numel()),
    )
    return p


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.kimi_k31_post_sfa_gate.default)
def _(info):
    p = info.get_memory_access_properties()
    n = info.args[0].numel()
    accumulate_compute_ops(p, torch.float32, gp_ops=n + elementwise_sigmoid_ops(n))
    return p


@register_op_estimator(torch.ops.tensor_cast.kimi_k31_mm_reduce_scatter.default, None)
def _(info, device):
    from .comm_analytic import CommAnalyticModel

    x, weight, rank, ranks = info.args
    partial = x.new_empty(x.shape[0], weight.shape[0])
    rs = OpInvokeInfo(torch.ops.tensor_cast.reduce_scatter.default, (partial, 0, rank, ranks), {}, info.out)
    compute = get_op_estimator(None, device.name)(info, device)
    comm = CommAnalyticModel(device).process_op(rs)
    return PerformanceModel.Result(
        execution_time_s=compute.execution_time_s + comm.execution_time_s,
        statistics={**compute.statistics, "comm_time_s": comm.execution_time_s},
    )


@OpInvokeInfo.register_op_properties(torch.ops.tensor_cast.kimi_k31_mm_reduce_scatter.default)
def _(info):
    x, weight = info.args[:2]
    p = info.get_memory_access_properties()
    accumulate_compute_ops(p, x.dtype, mma_ops=2 * x.shape[0] * weight.shape[0] * x.shape[-1])
    return p
