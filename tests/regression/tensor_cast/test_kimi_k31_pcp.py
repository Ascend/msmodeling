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

"""Kimi K3.1 KDA 的 PCP 前向回归（重点看护 TP>1+PCP>1 联合 head 切分）。

背景：PR1140 遗留问题②——TP>1 时若 KDA head 只按 TP 切分，同一 TP 位置的各
PCP rank 会持有相同 head、产出相同输出，o_proj 的 reduce_scatter 求和会把结果
放大 PCP 倍。commit d4d3729c 的结构化分支（transformations.py 中识别
``num_k_heads``+``q_conv1d`` 的分支）改用 ``tp_pcp_group`` 切 head 修复了该问题。

本用例按仓库 meta+Runtime 惯例（参见 test_glm5_next.py 的 PCP 用例），用真实
``ParallelGroupManager`` / ``ColumnParallelLinear`` / ``RowParallelLinear`` 复刻
结构化分支对 KDA 投影的调用，再按 Kimi 生产输出通路（gather→逐请求 core→tp
all_reduce→PCP AllReduce+本地恢复）驱动前向，断言：
  * q_proj.tp_size == TP×PCP（TP>1 时 PCP 仍参与 head 切分）；
  * KDA varlen core op 收到的 head 数 == H/(TP×PCP)；
  * token 维 all_gather 落在 PCP 组；输出归约为 PCP 组 AllReduce（对齐实测，非 reduce_scatter）；
  * TP>1 时存在 TP 组 all_reduce（头部分片显式求和，无放大）；
  * 输出恢复为 rank-local hidden 形状。
"""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from tensor_cast.core.pcp import PCPBatchLayout, gather_pcp_rows, scatter_pcp_rows
from tensor_cast.layers.parallel_linear import ColumnParallelLinear, RowParallelLinear
from tensor_cast.model_config import ParallelConfig
from tensor_cast.parallel_group import ParallelGroupManager
from tensor_cast.performance_model.analytic import AnalyticPerformanceModel
from tensor_cast.runtime import Runtime
from tensor_cast.device import TEST_DEVICE

H = 8  # num_heads（K3 KDA 中 num_k_heads == num_heads）
DK = 8  # head_k_dim / head_v_dim
HID = 64  # hidden_size
LOCAL_TOKENS = 4  # 每 rank DualChunkSwap 本地 token 数


class KdaStandIn(torch.nn.Module):
    """具有结构化分支识别特征（num_k_heads + q_conv1d）的最小 KDA 替身。"""

    def __init__(self):
        super().__init__()
        self.num_heads = H
        self.num_k_heads = H
        self.head_k_dim = DK
        self.head_dim = DK
        self.q_conv1d = torch.nn.Identity()  # 结构化分支识别标志
        with torch.device("meta"):
            self.q_proj = torch.nn.Linear(HID, H * DK, bias=False)
            self.k_proj = torch.nn.Linear(HID, H * DK, bias=False)
            self.v_proj = torch.nn.Linear(HID, H * DK, bias=False)
            self.b_proj = torch.nn.Linear(HID, H, bias=False)  # beta：每 head 一个
            self.f_proj = torch.nn.Linear(HID, H * DK, bias=False)  # full-rank gate
            self.o_proj = torch.nn.Linear(H * DK, HID, bias=False)


def shard_like_structural_branch(module: KdaStandIn, manager: ParallelGroupManager) -> KdaStandIn:
    from tensor_cast.transformers.transformations import _add_kda_pcp_shard_plan

    module.tensor_cast_kda_head_projections = ("q_proj", "k_proj", "v_proj", "b_proj", "f_proj")
    plan = {}
    _add_kda_pcp_shard_plan(plan, module, manager.tp_group, manager.pcp_group, manager.tp_pcp_group)
    for name, (_, kwargs) in plan.items():
        wrapper = RowParallelLinear if name == "o_proj" else ColumnParallelLinear
        assert kwargs["tp_group"] is manager.tp_pcp_group
        setattr(module, name, wrapper(getattr(module, name), **kwargs))
    return module


@dataclass
class _Meta:
    """PCP 前向所需的最小 metadata 载体。"""

    pcp_layout: object = None
    pcp_restore_idx: object = None
    pcp_output_idx: object = None
    pcp_global_query_lens: object = None
    pcp_global_seq_lens: object = None
    pcp_slot_mapping: object = None
    query_start_loc: object = None
    query_lens: object = None
    seq_lens: object = None
    query_lens_values: object = None
    seq_lens_values: object = None
    is_decode_values: object = None
    slot_mapping: object = None
    compressed_slot_mapping: object = None
    max_total_seq_len: object = None
    start_pos: object = None


def _kda_core_forward(module: KdaStandIn):
    """单请求 KDA 前向：头部分片投影 → varlen core op → o_proj（延迟 reduce）。"""
    local_heads = module.num_heads // module.q_proj.tp_size

    def forward(hidden_slice, item):
        tokens = hidden_slice.shape[1]
        query = module.q_proj(hidden_slice).reshape(1, tokens, local_heads, DK)
        key = module.k_proj(hidden_slice).reshape(1, tokens, local_heads, DK)
        value = module.v_proj(hidden_slice).reshape(1, tokens, local_heads, DK)
        beta = module.b_proj(hidden_slice).reshape(1, tokens, local_heads)
        gate = module.f_proj(hidden_slice).reshape(1, tokens, local_heads, DK)
        queries = list(item.query_lens_values)
        contexts = [s - q for q, s in zip(item.query_lens_values, item.seq_lens_values)]
        core = torch.ops.tensor_cast.linear_attn_varlen_chunk_gated_delta_rule(
            query, key, value, beta, gate, queries, contexts, 64
        )
        return module.o_proj(core.reshape(1, tokens, local_heads * DK))

    return forward


def _kimi_pcp_forward(module: KdaStandIn, hidden, metadata):
    """复刻 Kimi K3 KDA 生产输出通路（kimi_k3.py：gather→逐请求 core→tp all_reduce→PCP AllReduce+本地恢复）。"""
    pcp_group = module.tensor_cast_pcp_group
    tp_group = module.tensor_cast_tp_group
    gathered = gather_pcp_rows(hidden, metadata, pcp_group, dim=1)
    layout = metadata.pcp_layout
    core_forward = _kda_core_forward(module)
    parts = []
    start = 0
    for query, seq, decode in zip(layout.query_lens, layout.seq_lens, layout.is_decode):
        item = SimpleNamespace(query_lens_values=[query], seq_lens_values=[seq], is_decode_values=[decode])
        parts.append(core_forward(gathered.narrow(1, start, query), item))
        start += query
    output = torch.cat(parts, dim=1)
    output = tp_group.all_reduce(output)
    return scatter_pcp_rows(output, metadata, pcp_group, dim=1, reduce=True, reduce_mode="all_reduce")


@pytest.mark.parametrize("tp,pcp", [(1, 8), (2, 2), (2, 4)])
def test_kimi_k31_kda_pcp_joint_head_shard_forward(tp, pcp):
    """TP×PCP 联合 head 切分的前向回归；TP2×PCP4 为报告点名场景。"""
    world = tp * pcp
    manager = ParallelGroupManager(
        ParallelConfig(
            world_size=world,
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
        )
    )
    module = shard_like_structural_branch(KdaStandIn(), manager)

    # 修复核心：head 按 TP×PCP 切分，而非仅 TP。
    assert module.q_proj.tp_size == world
    assert module.num_heads // module.q_proj.tp_size == H // world
    assert module.o_proj.reduce_output is False
    assert module.tensor_cast_pcp_group is manager.pcp_group

    global_q = pcp * LOCAL_TOKENS
    layout = PCPBatchLayout((global_q,), (global_q,), (False,), pcp)
    metadata = _Meta(
        **layout.metadata(),
        query_lens_values=[global_q],
        seq_lens_values=[global_q],
        is_decode_values=[False],
    )
    with torch.device("meta"):
        hidden = torch.empty((1, LOCAL_TOKENS, HID), dtype=torch.bfloat16)

    with torch.no_grad(), Runtime(AnalyticPerformanceModel(TEST_DEVICE), TEST_DEVICE) as runtime:
        output = _kimi_pcp_forward(module, hidden, metadata)

    assert output.shape == hidden.shape
    events = [e.op_invoke_info for e in runtime.event_list]
    pcp_ranks = list(manager.pcp_group.rank_group)

    # token 维 gather 落在 PCP 组。
    gather = next(i for i in events if i.func == torch.ops.tensor_cast.all_gather.default)
    assert gather.args[0].shape == (1, LOCAL_TOKENS, HID)
    assert gather.args[1] == 1  # token 维
    assert gather.args[3] == pcp_ranks

    # 输出归约对齐实测：PCP 组 AllReduce 全量行 + 本地恢复，而非 reduce_scatter。
    all_reduces = [i for i in events if i.func == torch.ops.tensor_cast.all_reduce.default]
    pcp_all_reduce = [i for i in all_reduces if i.args[2] == pcp_ranks]
    assert pcp_all_reduce, "Kimi KDA 输出应在 PCP 组 AllReduce（对齐实测组 775）"
    assert pcp_all_reduce[0].args[0].shape == (1, global_q, HID)
    assert not any(i.func == torch.ops.tensor_cast.reduce_scatter.default for i in events)

    # TP>1 时必须存在 TP 组 all_reduce（头部分片显式求和）；TP=1 时该组为 no-op。
    tp_all_reduce = [i for i in all_reduces if i.args[2] == list(manager.tp_group.rank_group)]
    if tp > 1:
        assert tp_all_reduce, "TP>1 缺少头部分片求和，可能放大 PCP 倍"
    else:
        assert not tp_all_reduce

    # KDA core op 收到的 head 数 == H/(TP×PCP)。
    core = next(i for i in events if i.func == torch.ops.tensor_cast.linear_attn_varlen_chunk_gated_delta_rule.default)
    assert core.args[0].shape == (1, global_q, H // world, DK)
    assert core.args[3].shape == (1, global_q, H // world)  # beta 同样按 TP×PCP 切头


@pytest.mark.parametrize("window", [None, 2048, 131072])
def test_kimi_prefill_padding_and_causal_pairs(window):
    # Two requests with different cached prefixes and non-aligned final chunks.
    layout = PCPBatchLayout((4096, 13), (122060, 19), (False, False), 8)
    rows = torch.tensor([row for rank in range(layout.size) for row in layout.rank_rows(rank)])
    assert torch.equal(rows[layout.restore_indices()], torch.arange(4109))
    assert (rows == -1).sum().item() == 3
    totals = [layout.pairs_by_request(rank, window) for rank in range(layout.size)]
    for index, (query, seq) in enumerate(zip(layout.query_lens, layout.seq_lens)):
        expected = sum(min(pos, window or seq) for pos in range(seq - query + 1, seq + 1))
        assert sum(pairs[index] for pairs in totals) == expected


def test_kimi_prefill_preserves_explicit_mxfp_precision():
    from tensor_cast.core.quantization.config import create_linear_quant_config
    from tensor_cast.transformers.builtin_model.kimi_k31 import configure_deployment_precision

    recipe = create_linear_quant_config("W8A8_MXFP", weight_group_size=32)
    quant = SimpleNamespace(linear_configs={"*.self_attn.*": recipe})
    root = torch.nn.Module()
    root.moe = torch.nn.Module()
    root.moe.shared_experts = torch.nn.Module()
    root.moe.shared_experts.up_proj = torch.nn.Linear(64, 16, bias=False, device="meta")
    model = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="kimi_k31"),
        model_config=SimpleNamespace(quant_config=quant),
        _inner=root,
    )
    configure_deployment_precision(model)
    projection = root.moe.shared_experts.up_proj
    assert projection.quant_config.quant_type == recipe.quant_type
    assert projection.weight_scale.dtype == torch.float8_e8m0fnu
