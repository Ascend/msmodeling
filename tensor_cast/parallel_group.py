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

try:
    # Native in Python 3.11+
    from enum import StrEnum
except ImportError:
    # Fallback for Python 3.10
    from strenum import StrEnum
from typing import List

import numpy as np
import torch

from .model_config import ParallelConfig
from .utils import exact_division


class ParallelGroup:
    """
    ParallelGroup handles all communication operations of its process group.
    """

    def __init__(
        self,
        rank: int,
        rank_groups: List[List[int]],
        global_world_size: int,
    ):
        """
        Initialize an instance of class ParallelGroup.

        Args:
            rank:
                The global rank.
            rank_groups:
                All the groups divided according to the current parallel strategy. We need to find the group
                that contains the given global rank.
                For instance, when tp_size is 2 and world_size is 8, the input rank_groups would be
                [[0, 1], [2, 3], [4, 5], [6, 7]] —— these represents all the tp_groups. If the given global rank is 5,
                the corresponding group we need is [4, 5], which means the attribute `ranks` will be set to [4, 5].
            global_world_size:
                The world size of the whole process group.
        """
        self.rank_groups = rank_groups
        self.set_rank(rank)
        self.world_size = len(self.rank_group)
        self.global_world_size = global_world_size

    def set_rank(self, rank):
        self.rank = rank
        self.rank_group = None
        for ranks in self.rank_groups:
            if self.rank in ranks:
                self.rank_group = ranks
                self.rank_group.sort()
                self.rank_in_group = self.rank_group.index(self.rank)
                break

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1:
            return input_

        return torch.ops.tensor_cast.all_reduce(input_, self.rank, self.rank_group)

    def reduce_scatter(self, input_: torch.Tensor, dim: int = 0) -> torch.Tensor:
        if self.world_size == 1:
            return input_

        return torch.ops.tensor_cast.reduce_scatter(input_, dim, self.rank, self.rank_group)

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if self.world_size == 1:
            return input_

        return torch.ops.tensor_cast.all_gather(input_, dim, self.rank, self.rank_group)

    def pp_sp_all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if self.world_size == 1:
            return input_

        return torch.ops.tensor_cast.pp_sp_all_gather(input_, dim, self.rank, self.rank_group)

    def all_to_all(
        self,
        input_: torch.Tensor,
        output_split_sizes: List[int],
        input_split_sizes: List[int],
    ) -> torch.Tensor:
        if self.world_size == 1:
            return input_

        return torch.ops.tensor_cast.all_to_all(
            input_, output_split_sizes, input_split_sizes, self.rank, self.rank_group
        )

    def slice(self, input_: torch.Tensor, dim: int = 0) -> torch.Tensor:
        if self.world_size == 1:
            return input_

        split_size = exact_division(input_.size()[dim], self.world_size)
        start_pos = self.rank_in_group * split_size
        return torch.narrow(input_, dim=dim, start=start_pos, length=split_size)


_DEFAULT_PG = ParallelGroup(0, [[0]], 1)


class ParallelGroupType(StrEnum):
    TENSOR_PARALLEL = "tensor_parallel"
    DATA_PARALLEL = "data_parallel"
    EXPERT_PARALLEL = "expert_parallel"
    PIPELINE_PARALLEL = "pipeline_parallel"


class ParallelGroupManager:
    def __init__(self, parallel_config: ParallelConfig):
        self.parallel_config = parallel_config
        self.initialize_model_parallel()

    def set_rank(self, rank):
        for value in vars(self).values():
            if isinstance(value, ParallelGroup):
                value.set_rank(rank)

    def initialize_model_parallel(self):
        world_size = self.parallel_config.world_size
        rank = self.parallel_config.rank
        if rank == -1:
            rank = 0

        tensor_parallel_size = self.parallel_config.tensor_parallel_size
        data_parallel_size = self.parallel_config.data_parallel_size
        pipeline_parallel_size = self.parallel_config.pipeline_parallel_size
        pcp_size = self.parallel_config.prefill_context_parallel_size

        all_ranks = np.arange(world_size)
        # Dense axes [DP, PP, PCP, TP] must match the pipeline runner's rank projection.
        dense_ranks = all_ranks.reshape(data_parallel_size, pipeline_parallel_size, pcp_size, tensor_parallel_size)
        stage_ranks = dense_ranks.transpose(1, 0, 2, 3).reshape(pipeline_parallel_size, -1)

        def initialize_parallel(rank_grid, axis):
            # Ranks vary along axis within a group; all other coordinates identify the group.
            rank_groups = rank_grid.swapaxes(axis, -1).reshape(-1, rank_grid.shape[axis])
            return ParallelGroup(rank, rank_groups.tolist(), world_size)

        def initialize_legacy_parallel(
            parallel_type,
            tensor_parallel_size,
            data_parallel_size,
            expert_parallel_size=1,
            pipeline_parallel_size=1,
            context_parallel_size=1,
            stage_local_domain=False,
        ):
            domain_ranks = stage_ranks if stage_local_domain and pcp_size > 1 else all_ranks
            if stage_local_domain and pcp_size > 1:
                pipeline_parallel_size = 1
            rank_groups_raw = domain_ranks.reshape(
                -1,
                data_parallel_size,
                pipeline_parallel_size,
                context_parallel_size,
                expert_parallel_size,
                tensor_parallel_size,
            )

            axis = {
                ParallelGroupType.DATA_PARALLEL: 1,
                ParallelGroupType.PIPELINE_PARALLEL: 2,
                ParallelGroupType.EXPERT_PARALLEL: 4,
                ParallelGroupType.TENSOR_PARALLEL: 5,
            }[parallel_type]
            return initialize_parallel(rank_groups_raw, axis)

        self.dp_group = initialize_parallel(dense_ranks, 0)
        self.pcp_group = initialize_parallel(dense_ranks, 2)
        self.tp_group = initialize_parallel(dense_ranks, 3)

        # DCP splits each TP group into contiguous slices. The vocabulary-shard
        # group instead combines the full contiguous PCP × TP block.
        dcp_size = self.parallel_config.decode_context_parallel_size
        self.dcp_group = initialize_parallel(dense_ranks.reshape(-1, dcp_size), -1)
        self.tp_pcp_group = initialize_parallel(dense_ranks.reshape(-1, pcp_size * tensor_parallel_size), -1)

        def local_tp_group(size):
            groups = [ranks[i : i + size] for ranks in self.dp_group.rank_groups for i in range(0, len(ranks), size)]
            return ParallelGroup(rank, groups, world_size)

        self.shared_expert_tp_group = local_tp_group(self.parallel_config.shared_expert_tp_size)
        self.qkv_iproj_tp_group = local_tp_group(self.parallel_config.qkv_iproj_tp_size)
        self.gproj_tp_group = local_tp_group(self.parallel_config.gproj_tp_size)

        # Component TP/DP repartitions the same ranks without moving them to a
        # different pipeline stage or PCP token lane.
        stage_pcp_lanes = dense_ranks.transpose(1, 2, 0, 3)

        def component_groups(tp_size, dp_size):
            # Restore [DP, PP, PCP, TP] with the component sizes and return (TP group, DP group).
            grid = stage_pcp_lanes.reshape(pipeline_parallel_size, pcp_size, dp_size, tp_size).transpose(2, 0, 1, 3)
            return initialize_parallel(grid, 3), initialize_parallel(grid, 0)

        self.o_proj_tp_group, self.o_proj_dp_group = component_groups(
            self.parallel_config.o_proj_tensor_parallel_size, self.parallel_config.o_proj_data_parallel_size
        )
        self.mlp_tp_group, self.mlp_dp_group = component_groups(
            self.parallel_config.mlp_tensor_parallel_size, self.parallel_config.mlp_data_parallel_size
        )
        self.lmhead_tp_group, self.lmhead_dp_group = component_groups(
            self.parallel_config.lmhead_tensor_parallel_size, self.parallel_config.lmhead_data_parallel_size
        )

        self.all_rank_group = initialize_legacy_parallel(
            ParallelGroupType.TENSOR_PARALLEL,
            world_size // pipeline_parallel_size,
            1,
            pipeline_parallel_size=pipeline_parallel_size,
            stage_local_domain=True,
        )

        self.ep_group = initialize_legacy_parallel(
            ParallelGroupType.EXPERT_PARALLEL,
            self.parallel_config.moe_tensor_parallel_size,
            self.parallel_config.moe_data_parallel_size,
            expert_parallel_size=self.parallel_config.expert_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            stage_local_domain=True,
        )
        self.moe_tp_group = initialize_legacy_parallel(
            ParallelGroupType.TENSOR_PARALLEL,
            self.parallel_config.moe_tensor_parallel_size,
            self.parallel_config.moe_data_parallel_size,
            expert_parallel_size=self.parallel_config.expert_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            stage_local_domain=True,
        )
        self.moe_dp_group = initialize_legacy_parallel(
            ParallelGroupType.DATA_PARALLEL,
            self.parallel_config.moe_tensor_parallel_size,
            self.parallel_config.moe_data_parallel_size,
            expert_parallel_size=self.parallel_config.expert_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            stage_local_domain=True,
        )

        self.vision_tp_group = initialize_legacy_parallel(
            ParallelGroupType.TENSOR_PARALLEL,
            self.parallel_config.vision_tensor_parallel_size,
            self.parallel_config.vision_data_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
        )
        self.vision_dp_group = initialize_legacy_parallel(
            ParallelGroupType.DATA_PARALLEL,
            self.parallel_config.vision_tensor_parallel_size,
            self.parallel_config.vision_data_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            context_parallel_size=pcp_size,
        )
