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

import pytest

from cli.inference import text_generate
from cli.registry.modules import get_spec


@pytest.fixture
def pp_argv():
    return [
        "tests/assets/model_config/qwen3_dense_0_6b",
        "--num-devices=2",
        "--pp-size=2",
        "--num-queries=1",
        "--query-length=8",
        "--num-hidden-layers-override=4",
    ]


def test_pp_layer_partitions_preserves_raw_cli_value(pp_argv):
    args = text_generate.arg_parse([*pp_argv, "--pp-layer-partitions", "[3, 5]"])
    assert args.pp_layer_partitions == "[3, 5]"
    assert args.pp_layer_partition == (3, 5)


def test_pp_layer_partitions_rejects_single_stage(pp_argv, capsys):
    argv = [pp_argv[0], "--num-devices=1", "--pp-size=1", *pp_argv[3:], "--pp-layer-partitions=[8]"]
    with pytest.raises(SystemExit) as exc_info:
        text_generate.arg_parse(argv)
    assert exc_info.value.code == 2
    assert "greater than 1" in capsys.readouterr().err


def test_pp_layer_partitions_is_cli_only():
    assert "pp-layer-partitions" not in {param.name for param in get_spec("text_generate").fields}


@pytest.mark.parametrize("option, split", [([], 2), (["--pp-layer-partitions=[3,1]"], 3)])
def test_pp_layer_partitions_sets_real_stage_boundaries(pp_argv, option, split, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["text_generate", *pp_argv, *option])
    text_generate.main()
    output = capsys.readouterr().out
    assert f"[analytic] stage 0 (layers 0:{split}):" in output
    assert f"[analytic] stage 1 (layers {split}:4):" in output


@pytest.mark.parametrize(
    "partition, error",
    [
        ("[3,", "valid JSON"),
        ("[true,3]", "positive integers"),
        ("[0,4]", "positive integers"),
        ("[[3,1]]", "positive integers"),
        ("[4]", "length must equal --pp-size"),
    ],
)
def test_pp_layer_partitions_rejects_invalid_cli_input(pp_argv, partition, error, capsys):
    with pytest.raises(SystemExit) as exc_info:
        text_generate.arg_parse([*pp_argv, "--pp-layer-partitions", partition])
    assert exc_info.value.code == 2
    assert error in capsys.readouterr().err


def test_pp_layer_partitions_rejects_wrong_layer_sum(pp_argv, monkeypatch):
    monkeypatch.setattr("sys.argv", ["text_generate", *pp_argv, "--pp-layer-partitions=[3,2]"])
    with pytest.raises(ValueError, match=r"pp_layer_partition sum \(5\) must equal num_hidden_layers \(4\)"):
        text_generate.main()
