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
# MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Canonical capability names shared by ModelProfile declarations and consumers.

Capabilities are declared in one level of categories: category -> feature -> bool.
A feature value means:

* ``True``  -- the model declares the capability is supported;
* ``False`` -- the model declares the capability is explicitly unsupported;
* missing   -- not declared (``ModelProfile.support()`` returns ``None``).

Every consumer that checks a capability must use the constants below so the
category and feature strings stay globally unified.
"""

CAPABILITY_CATEGORY_SPECULATIVE = "speculative"

SPECULATIVE_MTP = "mtp"
SPECULATIVE_DFLASH = "dflash"
SPECULATIVE_DSPARK = "dspark"

KNOWN_CAPABILITIES = {
    CAPABILITY_CATEGORY_SPECULATIVE: frozenset(
        {
            SPECULATIVE_MTP,
            SPECULATIVE_DFLASH,
            SPECULATIVE_DSPARK,
        }
    ),
}
