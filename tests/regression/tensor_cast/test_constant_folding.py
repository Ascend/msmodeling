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

import operator

import pytest
import torch
from tensor_cast.compilation.constant_folding import fold_meta_constants
from tensor_cast.device import TEST_DEVICE
from tensor_cast.runtime import Runtime


@pytest.mark.parametrize(
    "collective,args,rows",
    [
        (torch.ops.tensor_cast.all_gather.default, (0, 0, [0, 1]), 8),
        (torch.ops.tensor_cast.all_reduce.default, (0, [0, 1]), 4),
        (torch.ops.tensor_cast.reduce_scatter.default, (0, 0, [0, 1]), 2),
        (torch.ops.tensor_cast.all_to_all.default, ([2, 2], [2, 2], 0, [0, 1]), 4),
        (torch.ops.tensor_cast.pp_sp_all_gather.default, (0, 0, [0, 1]), 8),
        (torch.ops.tensor_cast.moe_allgather_comm.default, (6, 0, [0, 1]), 6),
        (torch.ops.tensor_cast.pipeline_send_recv.default, (0, 1, 0, 1), 4),
        (torch.ops.tensor_cast.kv_offload_transfer.default, (0,), 4),
    ],
)
def test_constant_input_collective_still_runs_after_folding(collective, args, rows):
    module = torch.nn.Module()
    module.register_buffer("weight", torch.empty(4, 2, device="meta"))
    graph = torch.fx.Graph()
    weight = graph.get_attr("weight")
    if collective is torch.ops.tensor_cast.moe_allgather_comm.default:
        args = (weight, *args)
    communicated = graph.call_function(collective, (weight, *args))
    graph.output(graph.call_function(torch.ops.aten.clone.default, (communicated,)))
    gm = fold_meta_constants(torch.fx.GraphModule(module, graph))

    with Runtime([], TEST_DEVICE) as runtime:
        out = gm()

    assert out.shape == (rows, 2)
    assert [event.op_invoke_info.func for event in runtime.event_list] == [
        collective,
        torch.ops.aten.clone.default,
    ]


def test_pure_constant_expression_is_folded():
    graph = torch.fx.Graph()
    graph.output(graph.call_function(operator.add, (2, 3)))
    gm = fold_meta_constants(torch.fx.GraphModule(torch.nn.Module(), graph))

    assert gm() == 5
    assert not gm.graph.find_nodes(op="call_function", target=operator.add)
