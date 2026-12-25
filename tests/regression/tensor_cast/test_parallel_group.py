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

from dataclasses import replace
from itertools import product

import pytest

from tensor_cast.model_config import ParallelConfig
from tensor_cast.parallel_group import ParallelGroupManager
from tensor_cast.pipeline_parallel import _derive_stage_local_rank


@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("pcp_size", [1, 2])
def test_attention_groups_follow_dense_rank_axes(pp_size, pcp_size):
    config = ParallelConfig(
        world_size=4 * pp_size * pcp_size,
        tensor_parallel_size=2,
        pipeline_parallel_size=pp_size,
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=2,
    )
    groups = ParallelGroupManager(config)
    ranks = dict(zip(product(range(2), range(pp_size), range(pcp_size), range(2)), range(config.world_size)))
    for (dp, stage, pcp, tp), rank in ranks.items():
        groups.set_rank(rank)
        assert groups.dp_group.rank_group == [ranks[d, stage, pcp, tp] for d in range(2)]
        assert groups.pcp_group.rank_group == [ranks[dp, stage, c, tp] for c in range(pcp_size)]
        assert groups.tp_group.rank_group == [ranks[dp, stage, pcp, t] for t in range(2)]
        assert groups.dcp_group.rank_group == groups.tp_group.rank_group
        assert groups.lmhead_tp_group.rank_group == groups.tp_group.rank_group
        # Default PCP vocabulary sharding uses TP × PCP, not lmhead_tp_group.
        assert groups.tp_pcp_group.rank_group == [ranks[dp, stage, c, t] for c, t in product(range(pcp_size), range(2))]


@pytest.mark.parametrize("pcp_size", [1, 2])
def test_component_groups_project_within_pipeline_stage_and_pcp_lane(pcp_size):
    pp_size = tp_size = dp_size = 2
    config = ParallelConfig(
        world_size=dp_size * pp_size * pcp_size * tp_size,
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=pp_size,
        prefill_context_parallel_size=pcp_size,
        o_proj_tensor_parallel_size=1,
        mlp_tensor_parallel_size=4,
        lmhead_tensor_parallel_size=1,
    )
    global_groups = ParallelGroupManager(config)
    local_groups = ParallelGroupManager(
        replace(config, world_size=config.world_size // pp_size, pipeline_parallel_size=1)
    )
    ranks = dict(
        zip(product(range(dp_size), range(pp_size), range(pcp_size), range(tp_size)), range(config.world_size))
    )
    for (dp, stage, pcp, tp), rank in ranks.items():
        global_groups.set_rank(rank)
        rank_config = replace(config, rank=rank)
        local_groups.set_rank(_derive_stage_local_rank(rank_config, pp_size, stage))
        lane = [ranks[d, stage, pcp, t] for d, t in product(range(dp_size), range(tp_size))]
        stage_ranks = [r for coords, r in ranks.items() if coords[1] == stage]
        for component, component_tp in (("o_proj", 1), ("mlp", 4), ("lmhead", 1)):
            component_dp_rank, component_tp_rank = divmod(dp * tp_size + tp, component_tp)
            tp_start = component_dp_rank * component_tp
            for axis, expected in (
                ("tp", lane[tp_start : tp_start + component_tp]),
                ("dp", lane[component_tp_rank::component_tp]),
            ):
                group_name = f"{component}_{axis}_group"
                assert getattr(global_groups, group_name).rank_group == expected, (rank, group_name)
                assert [stage_ranks[r] for r in getattr(local_groups, group_name).rank_group] == expected
