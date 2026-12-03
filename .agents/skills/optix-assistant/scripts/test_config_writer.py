# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodeling is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ownership: agent (test). Unit tests for config_writer.py."""

import importlib.util
import sys
from pathlib import Path

import tomlkit

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPT = SCRIPT_DIR / "config_writer.py"


def load_module():
    # config_writer 以 `from optix_assistant_common import ...` 引用同目录模块，需先把 scripts 目录挂上 sys.path
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    spec = importlib.util.spec_from_file_location("config_writer", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(tmp_path, *set_args):
    module = load_module()
    config = tmp_path / "config.toml"
    config.write_text("[vllm]\n")
    argv = ["--config", str(config)]
    for kv in set_args:
        argv += ["--set", kv]
    assert module.main(argv) == 0
    return tomlkit.parse(config.read_text())


def test_env_numeric_value_stays_string(tmp_path):
    # 回归现场：env 段 schema 是 dict[str, str]，--set vllm.env.HCCL_BUFFSIZE=512
    # 曾被 coerce 数字推断写成 int，pydantic 校验拒绝；env 叶子必须 force_str。
    doc = _run(tmp_path, "vllm.env.HCCL_BUFFSIZE=512")
    assert doc["vllm"]["env"]["HCCL_BUFFSIZE"] == "512"
    assert isinstance(doc["vllm"]["env"]["HCCL_BUFFSIZE"], str)


def test_env_embedded_quotes_are_stripped(tmp_path):
    # 回归现场：为对抗数字推断手工加引号（'"512"'）曾把引号嵌入值，HCCL
    # StrToULong 解析崩溃；force_str 路径须剥掉成对包围引号。
    doc = _run(tmp_path, 'vllm.env.HCCL_BUFFSIZE="512"')
    assert doc["vllm"]["env"]["HCCL_BUFFSIZE"] == "512"


def test_non_env_numeric_inference_unchanged(tmp_path):
    # 非 env 路径的数字推断行为不变：command 普通字段仍转 int；剥引号是先于
    # 推断的输入归一化，带引号的数字在推断路径上仍应转成数字。
    doc = _run(tmp_path, "vllm.command.max_num_seqs=32", 'vllm.command.gpu_memory_utilization="0.9"')
    assert doc["vllm"]["command"]["max_num_seqs"] == 32
    assert doc["vllm"]["command"]["gpu_memory_utilization"] == 0.9


def test_string_command_field_unchanged(tmp_path):
    # _STRING_COMMAND_FIELDS（port）保持字符串语义不变。
    doc = _run(tmp_path, "vllm.command.port=8089")
    assert doc["vllm"]["command"]["port"] == "8089"
    assert isinstance(doc["vllm"]["command"]["port"], str)


def test_settings_accepts_plugin_sections_and_rejects_invalid_phase_schema():
    module = load_module()
    errors, notes = module.validate_settings('[vllm_pd]\nremote_tmp_dir="/tmp/pd"\n[cluster]\nhosts=[]\n')
    assert not notes  # This regression must exercise the installed OptiX schema.
    assert not errors
    errors, notes = module.validate_settings('[pd_disagg.prefill]\nbenchmark_run_count=0\n')
    assert not notes
    assert errors and "benchmark_run_count" in errors[0]


def test_full_service_can_be_disabled_without_removing_its_section(tmp_path):
    doc = _run(tmp_path, "pd_disagg.full_service.enabled=false")
    assert doc["pd_disagg"]["full_service"]["enabled"] is False
    module = load_module()
    errors, notes = module.validate_settings('[pd_disagg.full_service]\nenabled=true\n')
    assert not notes
    assert errors and "requires CONCURRENCY" in errors[0]


def test_pd_role_env_numeric_value_stays_string(tmp_path):
    # 回归现场：vllm_pd 的 PD 角色 env 表（env_prefill / env_decode）schema 同为
    # dict[str, str]，VLLM_ENGINE_READY_TIMEOUT_S=30000 曾被数字推断写成 int，
    # 导致整份 PD 配置被 schema 静默拒绝并退回 localhost。
    module = load_module()
    config = tmp_path / "config.toml"
    config.write_text("[vllm_pd]\n\n[vllm_pd.env_prefill]\n")
    assert module.main(["--config", str(config), "--set", "vllm_pd.env_prefill.VLLM_ENGINE_READY_TIMEOUT_S=30000"]) == 0
    doc = tomlkit.parse(config.read_text())
    value = doc["vllm_pd"]["env_prefill"]["VLLM_ENGINE_READY_TIMEOUT_S"]
    assert value == "30000"
    assert isinstance(value, str)


def test_pd_role_env_decode_non_numeric_unchanged(tmp_path):
    # 非数字值（AIV）在 PD 角色 env 表里同样以字符串落盘。
    module = load_module()
    config = tmp_path / "config.toml"
    config.write_text("[vllm_pd]\n\n[vllm_pd.env_decode]\n")
    assert module.main(["--config", str(config), "--set", "vllm_pd.env_decode.HCCL_OP_EXPANSION_MODE=AIV"]) == 0
    doc = tomlkit.parse(config.read_text())
    assert doc["vllm_pd"]["env_decode"]["HCCL_OP_EXPANSION_MODE"] == "AIV"
