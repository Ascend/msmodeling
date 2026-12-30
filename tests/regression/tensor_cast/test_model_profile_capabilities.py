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
"""ModelProfile / ModelConfig capability declaration and support() contract tests."""

from types import SimpleNamespace

from tensor_cast.adapter.profile import validate_profile
from tensor_cast.model_capabilities import (
    CAPABILITY_CATEGORY_SPECULATIVE,
    SPECULATIVE_DFLASH,
    SPECULATIVE_DSPARK,
    SPECULATIVE_MTP,
)
from tensor_cast.model_config import ModelConfig, ParallelConfig, QuantConfig
from tensor_cast.transformers.custom_model_registry import ModelProfile


def test_support_returns_none_when_capability_not_declared():
    profile = ModelProfile(model_type="unit_capability_undeclared")
    assert profile.support(SPECULATIVE_MTP) is None
    assert profile.support_of(CAPABILITY_CATEGORY_SPECULATIVE) is None


def test_support_returns_declared_bool_and_support_of_returns_dict():
    profile = ModelProfile(
        model_type="unit_capability_declared",
        capabilities={
            CAPABILITY_CATEGORY_SPECULATIVE: {
                SPECULATIVE_MTP: False,
                SPECULATIVE_DFLASH: True,
            }
        },
    )
    assert profile.support(SPECULATIVE_MTP) is False
    assert profile.support(SPECULATIVE_DFLASH) is True
    assert profile.support(SPECULATIVE_DSPARK) is None
    assert profile.support_of(CAPABILITY_CATEGORY_SPECULATIVE) == {
        SPECULATIVE_MTP: False,
        SPECULATIVE_DFLASH: True,
    }
    assert profile.support_of("other_category") is None


def test_model_config_support_combines_features_with_is_any_or_is_all():
    profile = ModelProfile(
        model_type="unit_model_config_capability",
        capabilities={
            CAPABILITY_CATEGORY_SPECULATIVE: {
                SPECULATIVE_MTP: False,
                SPECULATIVE_DFLASH: True,
                SPECULATIVE_DSPARK: True,
            }
        },
    )
    config = ModelConfig(
        ParallelConfig(),
        QuantConfig(),
        hf_config=SimpleNamespace(model_type="unit_model_config_capability"),
        profile_provider=lambda model_type: profile,
    )
    assert config.support(SPECULATIVE_MTP) is False
    assert config.support(SPECULATIVE_DFLASH) is True
    assert config.support([SPECULATIVE_DFLASH, SPECULATIVE_DSPARK]) is True
    assert config.support([SPECULATIVE_MTP, SPECULATIVE_DFLASH]) is True
    assert config.support([SPECULATIVE_MTP, SPECULATIVE_DFLASH], mode="isAll") is False
    assert config.support([SPECULATIVE_DFLASH, SPECULATIVE_DSPARK], mode="isAll") is True
    assert config.support("unregistered-feature") is None
    assert config.support([SPECULATIVE_MTP, "unregistered-feature"]) is None
    assert config.support([SPECULATIVE_MTP, SPECULATIVE_DFLASH, "unregistered-feature"]) is True
    assert config.support(["unregistered-feature", "another-unregistered-feature"]) is None
    assert config.support_of(CAPABILITY_CATEGORY_SPECULATIVE) == {
        SPECULATIVE_MTP: False,
        SPECULATIVE_DFLASH: True,
        SPECULATIVE_DSPARK: True,
    }
    assert config.support_of(CAPABILITY_CATEGORY_SPECULATIVE, as_text=True) == (
        "speculative: mtp=False, dflash=True, dspark=True"
    )
    assert config.support_of("other_category", as_text=True) == "other_category: undefined"
    assert config.unsupported_message("generic MTP path") == (
        "Model 'unit_model_config_capability' does not support the generic MTP path."
    )


def test_model_config_support_is_any_returns_false_only_when_all_declared_false():
    profile = ModelProfile(
        model_type="unit_model_config_all_false",
        capabilities={
            CAPABILITY_CATEGORY_SPECULATIVE: {
                SPECULATIVE_MTP: False,
                SPECULATIVE_DFLASH: False,
            }
        },
    )
    config = ModelConfig(
        ParallelConfig(),
        QuantConfig(),
        hf_config=SimpleNamespace(model_type="unit_model_config_all_false"),
        profile_provider=lambda model_type: profile,
    )
    assert config.support([SPECULATIVE_MTP, SPECULATIVE_DFLASH]) is False
    assert config.support([SPECULATIVE_MTP, SPECULATIVE_DSPARK]) is None


def test_validate_profile_rejects_unknown_or_non_bool_capability():
    unknown_category = validate_profile(
        ModelProfile(model_type="unit_cap", capabilities={"not_registered": {SPECULATIVE_MTP: True}})
    )
    assert not unknown_category.passed
    assert "model_capabilities.py" in unknown_category.issues[0].message

    unknown_feature = validate_profile(
        ModelProfile(model_type="unit_cap", capabilities={CAPABILITY_CATEGORY_SPECULATIVE: {"not_registered": True}})
    )
    assert not unknown_feature.passed
    assert "model_capabilities.py" in unknown_feature.issues[0].message

    non_bool = validate_profile(
        ModelProfile(model_type="unit_cap", capabilities={CAPABILITY_CATEGORY_SPECULATIVE: {SPECULATIVE_MTP: "yes"}})
    )
    assert not non_bool.passed
    assert "must be a bool" in non_bool.issues[0].message


def test_model_config_support_is_none_without_profile_provider():
    config = ModelConfig(
        ParallelConfig(),
        QuantConfig(),
        hf_config=SimpleNamespace(model_type="unit_model_config_capability"),
    )
    assert config.support(SPECULATIVE_MTP) is None
    assert config.support_of(CAPABILITY_CATEGORY_SPECULATIVE) is None
    assert config.support_of(CAPABILITY_CATEGORY_SPECULATIVE, as_text=True) == "speculative: undefined"
