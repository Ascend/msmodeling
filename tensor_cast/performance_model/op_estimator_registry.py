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
from typing import Callable, List, Optional, Union

from ..device import DeviceProfile
from .base import PerformanceModel
from .op_invoke_info import OpInvokeInfo


_op_estimator_table = {}

logger = logging.getLogger(__name__)


def register_op_estimator(
    op, device_names: Optional[Union[str, List[str]]], override: Optional[bool] = False, *, supports_op_efficiency=False
):
    if not isinstance(device_names, (list, tuple)):
        device_names = [device_names]

    def decorator(estimator):
        for device_name in device_names:
            if device_name not in _op_estimator_table:
                _op_estimator_table[device_name] = {}
            if op in _op_estimator_table[device_name]:
                if override:
                    logger.warning(
                        "Overwriting existing estimator for op %s (device: %s)",
                        op,
                        device_name,
                    )
                else:
                    raise ValueError(f"Op {op} already registered for device {device_name}")
            _op_estimator_table[device_name][op] = (estimator, supports_op_efficiency)
        return estimator

    return decorator


def get_op_estimator(
    op, device_name: Optional[str]
) -> Callable[[OpInvokeInfo, DeviceProfile], PerformanceModel.Result]:
    estimator, _ = _get_estimator_entry(op, device_name)
    return estimator


def _get_estimator_entry(op, device_name):
    for dev_key, op_key in (
        (device_name, op),
        (None, op),
        (device_name, None),
        (None, None),
    ):
        device_table = _op_estimator_table.get(dev_key)
        if device_table is not None and op_key in device_table:
            return device_table[op_key]
    raise KeyError(f"No op estimator registered for op={op} on device={device_name}")


def estimate_op(info, device_profile, *, op_efficiency):
    estimator, supports_op_efficiency = _get_estimator_entry(info.func, device_profile.name)
    if supports_op_efficiency:
        return estimator(info, device_profile, op_efficiency=op_efficiency)
    return estimator(info, device_profile)
