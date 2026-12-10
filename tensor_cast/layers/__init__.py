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

from .parallel_embedding import ParallelEmbedding
from .parallel_linear import ColumnParallelLinear, PcpWeightSwitchLinear, RowParallelLinear
from . import minimax_m31_draft_config  # noqa: F401 (register lightweight built-in draft plugin)
from . import dspark_config  # noqa: F401 (register DSpark attention configuration routing)

COLWISE_LINEAR = "colwise"
ROWWISE_LINEAR = "rowwise"
PCP_WEIGHT_SWITCH_LINEAR = "pcp_weight_switch"
PARALLEL_EMBEDDING = "prallel_embedding"

PARALLEL_MODULE_CLS = {
    COLWISE_LINEAR: ColumnParallelLinear,
    ROWWISE_LINEAR: RowParallelLinear,
    PCP_WEIGHT_SWITCH_LINEAR: PcpWeightSwitchLinear,
    PARALLEL_EMBEDDING: ParallelEmbedding,
}
