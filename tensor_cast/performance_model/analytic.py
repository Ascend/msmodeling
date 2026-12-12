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

import logging
from typing import Dict, List, Tuple

from overrides import override

from ..device import DeviceProfile
from .base import PerformanceModel
from .bound_analyzer import (
    BoundComponents,
    COMMUNICATION_BOUND,
    COMPUTE_BOUND_GP,
    COMPUTE_BOUND_MMA,
    MEMORY_BOUND,
    UNKNOWN_BOUND,
    BoundAnalyzer,
)
from .op_efficiency import STAT_KEY, OpEfficiencyProfile, resolve_efficiencies
from .op_estimator_registry import estimate_op, get_op_estimator
from .op_invoke_info import OpInvokeInfo


logger = logging.getLogger(__name__)


class OpBoundClassifier(PerformanceModel.OpClassifier):
    @property
    def name(self):
        return "OpBound"

    @staticmethod
    def _accumulate_dominant_components(
        breakdown: Dict[str, float],
        dominant_bound: str,
        components: BoundComponents,
    ) -> None:
        if dominant_bound == MEMORY_BOUND:
            breakdown[MEMORY_BOUND] += components.memory_time_s
        elif dominant_bound == COMMUNICATION_BOUND:
            breakdown[COMMUNICATION_BOUND] += components.communication_time_s
        elif dominant_bound in (COMPUTE_BOUND_MMA, COMPUTE_BOUND_GP):
            # Keep the compute split visible even when either compute type is dominant.
            breakdown[COMPUTE_BOUND_MMA] += components.mma_ops_time_s
            breakdown[COMPUTE_BOUND_GP] += components.gp_ops_time_s
        elif dominant_bound == UNKNOWN_BOUND:
            return
        else:
            logger.warning("Unrecognized dominant bound: %s", dominant_bound)

    def classify(self, event_list: List[Tuple[OpInvokeInfo, "PerformanceModel.Result"]]) -> Dict[str, float]:
        breakdown: Dict[str, float] = {
            MEMORY_BOUND: 0,
            COMMUNICATION_BOUND: 0,
            COMPUTE_BOUND_MMA: 0,
            COMPUTE_BOUND_GP: 0,
        }
        for _, result in event_list:
            dominant_bound = BoundAnalyzer.dominant(result)
            components = BoundAnalyzer.components(result)
            self._accumulate_dominant_components(breakdown, dominant_bound, components)
        return breakdown


class AnalyticPerformanceModel(PerformanceModel):
    """
    Analytic performance model uses simple roofline model to estimate the
    op execution time.
    TODO: add cache model to more accurately estimate the execution time.
    """

    def __init__(
        self,
        device_profile: DeviceProfile,
        *,
        op_efficiency_profile: OpEfficiencyProfile | None = None,
        record_op_efficiency: bool = False,
    ):
        """Use device defaults or apply the supplied operator efficiency profile.

        Set record_op_efficiency for a baseline export. An imported profile
        always records which overrides were consumed for the import summary.
        """
        super().__init__("analytic", device_profile)
        self.classifiers = [OpBoundClassifier()]
        self.op_efficiency_profile = op_efficiency_profile
        self.record_op_efficiency = record_op_efficiency or (
            op_efficiency_profile is not None and op_efficiency_profile.match == "invocation"
        )

    @override
    def process_op(self, op_invoke_info: OpInvokeInfo) -> PerformanceModel.Result:
        if not self.record_op_efficiency and self.op_efficiency_profile is None:
            op_estimator = get_op_estimator(op_invoke_info.func, self.device_profile.name)
            return op_estimator(op_invoke_info, self.device_profile)

        if self.op_efficiency_profile is None:
            context = resolve_efficiencies(self.device_profile)
        else:
            key = self.op_efficiency_profile.key_for(op_invoke_info)
            context = self.op_efficiency_profile.resolve(key, self.device_profile)
        result = estimate_op(op_invoke_info, self.device_profile, op_efficiency=context)
        return PerformanceModel.Result(
            result.execution_time_s, {**result.statistics, STAT_KEY: context.statistics(self.device_profile)}
        )

    @override
    def cache_key_for(self, op_invoke_info: OpInvokeInfo):
        cache_key = super().cache_key_for(op_invoke_info)
        if self.op_efficiency_profile is None:
            return cache_key
        key = self.op_efficiency_profile.key_for(op_invoke_info)
        overrides = self.op_efficiency_profile.overrides.get(key)
        if overrides is None or all(value is None for value in overrides):
            return cache_key
        return cache_key, overrides

    def get_classifiers(self) -> List[PerformanceModel.OpClassifier]:
        return self.classifiers
