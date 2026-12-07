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

import dataclasses
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Protocol, Tuple

from .. import ops  # noqa: F401
from ..device import DeviceProfile
from .op_invoke_info import OpInvokeInfo


class PerformanceModel(ABC):
    """
    Performance model used to estimate the execution time of op invocations
    on a given device.
    """

    record_op_efficiency = False

    @dataclasses.dataclass
    class Result:
        execution_time_s: float
        statistics: Dict[str, Any] = dataclasses.field(default_factory=dict)
        """Misc runtime statistics produced by implementation"""

        def combine(self, other: "PerformanceModel.Result", method: str = "max"):
            if method == "max":
                self.execution_time_s = max(self.execution_time_s, other.execution_time_s)
            elif method == "sum":
                self.execution_time_s += other.execution_time_s
            else:
                raise ValueError(f"Unsupported method {method} for combining performance result")
            self.statistics.update(other.statistics)

    class OpClassifier(Protocol):
        @property
        def name(self): ...

        def classify(self, event_list: List[Tuple[OpInvokeInfo, "PerformanceModel.Result"]]) -> Dict[str, float]:
            """
            Classify an event list into a breakdown.

            [NOTE: Breakdown from Op Classifier] The semantics of the values are defined by the performance
            models but they should account for a breakdown of sum(values) so that the caller can then compute the
            percentage of each category according to the values.

            :param event_list: Event list of classify
            :return: category name -> value
            """
            ...

    def __init__(self, name, device_profile: DeviceProfile):
        self.name = name
        self.device_profile = device_profile

    @abstractmethod
    def process_op(self, op_invoke_info: OpInvokeInfo) -> "PerformanceModel.Result":
        """
        Estimate the execution time of an op invocation on the given device.
        Returns:
            op execution time in seconds and misc runtime statistics
        """

    def get_classifiers(self) -> List[OpClassifier]:
        return []

    def record_cache_hit(self, op_invoke_info: OpInvokeInfo) -> None:
        """Account for an invocation whose performance result was reused."""

    def cache_key_for(self, op_invoke_info: OpInvokeInfo):
        return op_invoke_info.cache_key


class CachingPerformanceModel(PerformanceModel):
    """
    A performance model that caches the results of another performance model.
    """

    def __init__(self, base_model: PerformanceModel):
        super().__init__(base_model.name, base_model.device_profile)
        self._base_model = base_model
        self.record_op_efficiency = base_model.record_op_efficiency
        self._cache: Dict[object, PerformanceModel.Result] = {}

    def process_op(self, op_invoke_info: OpInvokeInfo) -> "PerformanceModel.Result":
        cache_key = self.cache_key_for(op_invoke_info)
        if cache_key in self._cache:
            self._base_model.record_cache_hit(op_invoke_info)
            return self._cache[cache_key]
        result = self._base_model.process_op(op_invoke_info)
        self._cache[cache_key] = result
        return result

    def get_classifiers(self) -> List[PerformanceModel.OpClassifier]:
        return self._base_model.get_classifiers()

    def cache_key_for(self, op_invoke_info: OpInvokeInfo):
        return self._base_model.cache_key_for(op_invoke_info)
