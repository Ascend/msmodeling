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

from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, PretrainedConfig

from tensor_cast.model_config import ModelConfig, ParallelConfig, QuantConfig, RemoteSource
from tensor_cast.transformers.model import TransformerModel
from tensor_cast.transformers.utils import (
    AutoModelConfigLoader,
    init_on_device_without_buffers,
    validate_num_hidden_layers_override,
)


def test_init_on_device_without_buffers_moves_parameters_and_restores_factories() -> None:
    original_empty = torch.empty

    class TinyModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2))
            self.register_buffer("scale", torch.tensor([1.0]))

    with init_on_device_without_buffers("meta"):
        module = TinyModule()
        tensor = torch.zeros(1)

    assert module.weight.device.type == "meta"
    assert module.scale.device.type == "cpu"
    assert tensor.device.type == "meta"
    assert torch.empty is original_empty
    assert torch.empty(1).device.type == "cpu"


def test_validate_num_hidden_layers_override_accepts_reduction_and_noop() -> None:
    config = PretrainedConfig(num_hidden_layers=4)

    validate_num_hidden_layers_override(config, 0)
    validate_num_hidden_layers_override(config, 2)
    validate_num_hidden_layers_override(config, 4)


def test_validate_num_hidden_layers_override_rejects_growth() -> None:
    config = PretrainedConfig(num_hidden_layers=4)

    with pytest.raises(
        ValueError, match=r"num_hidden_layers_override \(5\) must not exceed the model's num_hidden_layers \(4\)"
    ):
        validate_num_hidden_layers_override(config, 5)


def test_transformer_model_rejects_override_above_checkpoint_layers() -> None:
    model_dir = Path(__file__).resolve().parents[3] / "tests" / "assets" / "model_config" / "qwen3_dense_0_6b"
    hf_config = AutoConfig.from_pretrained(str(model_dir))
    model_config = ModelConfig(
        ParallelConfig(),
        QuantConfig(),
        hf_config=hf_config,
        num_hidden_layers_override=999,
    )

    with pytest.raises(ValueError, match=r"num_hidden_layers_override \(999\) must not exceed"):
        TransformerModel(str(model_dir), model_config)


def test_auto_load_rejects_override_above_loaded_config_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    loader = AutoModelConfigLoader()
    monkeypatch.setattr(
        AutoModelConfigLoader, "load_config", lambda *args, **kwargs: PretrainedConfig(num_hidden_layers=2)
    )

    class _ModelConfig:
        num_hidden_layers_override = 9
        remote_source = RemoteSource.huggingface

        def __getattr__(self, name):
            raise AssertionError(f"unexpected ModelConfig access after validation: {name}")

    with pytest.raises(
        ValueError, match=r"num_hidden_layers_override \(9\) must not exceed the model's num_hidden_layers \(2\)"
    ):
        loader.auto_load_model_and_config("dummy", _ModelConfig())
