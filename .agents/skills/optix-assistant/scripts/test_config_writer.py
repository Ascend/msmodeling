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
import pytest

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


def _config_with_int_target_field(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(
        "[vllm]\n\n"
        "[[vllm.target_field]]\nname = \"tp\"\ndtype = \"int\"\nmin = 1\nmax = 8\nvalue = 2\nconfig_position = \"run\"\n"
    )
    return config


def test_upsert_target_field_rejects_dtype_change(tmp_path):
    # ISSUE-030: dtype 变更在 upsert 上被拒绝，旧定义原样保留，报错给出先删后建指引。
    module = load_module()
    config = _config_with_int_target_field(tmp_path)
    rc = module.main(
        ["--config", str(config), "--target-field", "engine=vllm", "name=tp", "dtype=enum", "dtype_param=[1,2,4,8]"]
    )
    assert rc == 2
    doc = tomlkit.parse(config.read_text())
    field = doc["vllm"]["target_field"][0]
    assert field["dtype"] == "int"
    assert field["min"] == 1
    assert field["max"] == 8
    assert "dtype_param" not in field


def test_remove_target_field_removes_entry(tmp_path):
    module = load_module()
    config = _config_with_int_target_field(tmp_path)
    rc = module.main(["--config", str(config), "--remove-target-field", "engine=vllm", "name=tp"])
    assert rc == 0
    doc = tomlkit.parse(config.read_text())
    # 空数组序列化时整块消失，键不存在与空列表等价
    assert list(doc["vllm"].get("target_field") or []) == []


def test_remove_target_field_missing_returns_error(tmp_path):
    module = load_module()
    config = _config_with_int_target_field(tmp_path)
    rc = module.main(["--config", str(config), "--remove-target-field", "engine=vllm", "name=dp"])
    assert rc == 2
    doc = tomlkit.parse(config.read_text())
    assert doc["vllm"]["target_field"][0]["name"] == "tp"


def test_remove_then_add_replaces_definition(tmp_path):
    # 先删后建：一条命令完成类型重建，产物只含新定义、无旧键残留。
    module = load_module()
    config = _config_with_int_target_field(tmp_path)
    rc = module.main(
        [
            "--config",
            str(config),
            "--remove-target-field",
            "engine=vllm",
            "name=tp",
            "--target-field",
            "engine=vllm",
            "name=tp",
            "dtype=enum",
            "dtype_param=[1,2,4,8]",
            "value=2",
            "config_position=run",
        ]
    )
    assert rc == 0
    doc = tomlkit.parse(config.read_text())
    fields = doc["vllm"]["target_field"]
    assert len(fields) == 1
    field = fields[0]
    assert field["dtype"] == "enum"
    assert list(field["dtype_param"]) == [1, 2, 4, 8]
    assert field["value"] == 2
    assert "min" not in field
    assert "max" not in field


def test_upsert_implicit_float_field_rejects_dtype_change(tmp_path):
    # 检视 202107781：TOML 省略 dtype 的既有字段有效类型是模型默认 float——
    # 隐式类型不能绕过跨 dtype 检查（旧实现 old_dtype 为空串直接放行）。
    module = load_module()
    config = tmp_path / "config.toml"
    config.write_text(
        "[vllm]\n\n[[vllm.target_field]]\nname = \"tp\"\nmin = 1\nmax = 8\nvalue = 2\nconfig_position = \"run\"\n"
    )
    rc = module.main(
        ["--config", str(config), "--target-field", "engine=vllm", "name=tp", "dtype=enum", "dtype_param=[1,2,4,8]"]
    )
    assert rc == 2
    doc = tomlkit.parse(config.read_text())
    field = doc["vllm"]["target_field"][0]
    assert "dtype" not in field
    assert field["min"] == 1
    assert field["max"] == 8
    assert "dtype_param" not in field


def test_upsert_explicit_empty_dtype_rejected(tmp_path):
    # 显式传 dtype=（空值）与"键缺失"不同：空串写入会让定义自相矛盾，必须拒绝。
    module = load_module()
    config = _config_with_int_target_field(tmp_path)
    rc = module.main(["--config", str(config), "--target-field", "engine=vllm", "name=tp", "dtype="])
    assert rc == 2
    doc = tomlkit.parse(config.read_text())
    assert doc["vllm"]["target_field"][0]["dtype"] == "int"


def test_new_target_field_rejects_empty_dtype_and_mixed_structure():
    # 新建路径与更新路径必须同一套防护：空 dtype、float 混入 enum 结构键都不得落盘。
    module = load_module()
    doc = {"vllm": {}}
    with pytest.raises(ValueError, match="显式空 dtype 不接受"):
        module.upsert_target_field(doc, "vllm", {"name": "batch", "dtype": "", "min": 1, "max": 8})
    with pytest.raises(ValueError, match="不接受结构键"):
        module.upsert_target_field(
            doc, "vllm", {"name": "batch", "dtype": "float", "min": 1, "max": 8, "choices": [1, 2]}
        )
    assert list(doc["vllm"].get("target_field") or []) == []


def test_existing_float_target_field_rejects_enum_structure_merge():
    # 旧实现只在“同名更新”里做 dtype 检查，float + choices 会绕过并落盘矛盾定义。
    module = load_module()
    doc = tomlkit.parse(
        "[vllm]\n\n[[vllm.target_field]]\nname = \"batch\"\ndtype = \"float\"\nmin = 1\nmax = 8\n"
        "value = 2\nconfig_position = \"run\"\n"
    )
    with pytest.raises(ValueError, match="不接受结构键"):
        module.upsert_target_field(doc, "vllm", {"name": "batch", "choices": [1, 2]})
    assert "choices" not in doc["vllm"]["target_field"][0]


def test_new_enum_target_field_accepts_dtype_param_with_range():
    # enum 的模型语义允许 min/max 用于映射选择区间，dtype_param 是枚举集合本身；
    # 防护不能把这条合法定义误判成跨类型合并。
    module = load_module()
    doc = {"vllm": {}}
    action = module.upsert_target_field(
        doc,
        "vllm",
        {"name": "tp", "dtype": "enum", "min": 0, "max": 1, "dtype_param": [1, 2], "value": 1},
    )
    assert action == "added"
    assert doc["vllm"]["target_field"][0]["dtype_param"] == [1, 2]


def test_remove_last_mindie_field_reports_error(tmp_path):
    # 检视 202107781：删空 MindIE target_field 后 MindieConfig 缺省会回退
    # default_support_field，静默启用整套默认搜索轴——写盘前显式拦截，文件不变。
    module = load_module()
    config = tmp_path / "config.toml"
    config.write_text(
        "[mindie]\n\n"
        "[[mindie.target_field]]\nname = \"max_batch_size\"\ndtype = \"int\"\nmin = 1\nmax = 32\nvalue = 8\n"
        "config_position = \"run\"\n"
    )
    rc = module.main(["--config", str(config), "--remove-target-field", "engine=mindie", "name=max_batch_size"])
    assert rc == 2
    doc = tomlkit.parse(config.read_text())
    assert doc["mindie"]["target_field"][0]["name"] == "max_batch_size"


def test_remove_and_rebuild_mindie_field_succeeds(tmp_path):
    # 同命令先删后建 MindIE 字段：最终列表非空，放行。
    module = load_module()
    config = tmp_path / "config.toml"
    config.write_text(
        "[mindie]\n\n"
        "[[mindie.target_field]]\nname = \"max_batch_size\"\ndtype = \"int\"\nmin = 1\nmax = 32\nvalue = 8\n"
        "config_position = \"run\"\n"
    )
    rc = module.main(
        [
            "--config",
            str(config),
            "--remove-target-field",
            "engine=mindie",
            "name=max_batch_size",
            "--target-field",
            "engine=mindie",
            "name=max_batch_size",
            "dtype=int",
            "min=2",
            "max=16",
            "value=8",
            "config_position=run",
        ]
    )
    assert rc == 0
    doc = tomlkit.parse(config.read_text())
    field = doc["mindie"]["target_field"][0]
    assert field["min"] == 2
    assert field["max"] == 16


def _out_of_order_config(tmp_path):
    # 分段 TOML：doc['vllm'] 解析为 OutOfOrderTableProxy（不是 tomlkit Table）。
    config = tmp_path / "config.toml"
    config.write_text(
        "[vllm]\n"
        "max_num_seqs = 32\n\n"
        "[other]\n"
        "flag = true\n\n"
        "[vllm.command]\n"
        'model = "kimi"\n'
        'port = "8089"\n\n'
        "[[vllm.target_field]]\n"
        'name = "tp"\n'
        'dtype = "int"\n'
        "min = 1\n"
        "max = 8\n"
        "value = 2\n"
        'config_position = "run"\n'
    )
    return config


def test_out_of_order_section_rejects_dtype_change_without_data_loss(tmp_path):
    # 检视 211485802：旧 table_or_create 只认 tomlkit Table，分段 TOML 下误建空表覆盖
    # [vllm] 段，丢失 command/model、target_field，并绕过 dtype 守卫。
    module = load_module()
    config = _out_of_order_config(tmp_path)
    original = config.read_text()
    assert not isinstance(tomlkit.parse(original)["vllm"], tomlkit.items.Table)
    rc = module.main(
        ["--config", str(config), "--target-field", "engine=vllm", "name=tp", "dtype=enum", "dtype_param=[1,2,4,8]"]
    )
    assert rc == 2
    assert config.read_text() == original


def test_out_of_order_section_upsert_preserves_command_and_target_field(tmp_path):
    module = load_module()
    config = _out_of_order_config(tmp_path)
    rc = module.main(
        ["--config", str(config), "--target-field", "engine=vllm", "name=dp", "dtype=int", "min=1", "max=4"]
    )
    assert rc == 0
    doc = tomlkit.parse(config.read_text())
    assert doc["vllm"]["max_num_seqs"] == 32
    assert doc["vllm"]["command"]["model"] == "kimi"
    assert doc["vllm"]["command"]["port"] == "8089"
    assert [f["name"] for f in doc["vllm"]["target_field"]] == ["tp", "dp"]


def test_out_of_order_section_set_others_preserves_command_fields(tmp_path):
    module = load_module()
    config = _out_of_order_config(tmp_path)
    rc = module.main(["--config", str(config), "--set-others", "vllm=--foo 1"])
    assert rc == 0
    doc = tomlkit.parse(config.read_text())
    assert doc["vllm"]["command"]["model"] == "kimi"
    assert doc["vllm"]["command"]["port"] == "8089"
    assert doc["vllm"]["command"]["others"] == "--foo 1"
    assert doc["vllm"]["target_field"][0]["name"] == "tp"


def test_table_or_create_preserves_existing_mapping_and_rejects_non_table():
    load_module()
    from optix_assistant_common import table_or_create

    doc = {"vllm": {"keep": 1}}
    assert table_or_create(doc, "vllm") is doc["vllm"]
    doc["scalar"] = 3
    with pytest.raises(ValueError, match="拒绝覆盖"):
        table_or_create(doc, "scalar")
    assert doc["scalar"] == 3


def test_same_command_remove_rebuild_replaces_in_place(tmp_path):
    # 检视 211485898：先删后 append 会把字段挪到末尾改变声明顺序；同名配对须原位整体替换。
    module = load_module()
    config = tmp_path / "config.toml"
    config.write_text(
        "[vllm]\n\n"
        '[[vllm.target_field]]\nname = "a"\ndtype = "int"\nmin = 1\nmax = 8\nvalue = 2\nconfig_position = "run"\n\n'
        '[[vllm.target_field]]\nname = "tp"\ndtype = "int"\nmin = 1\nmax = 8\nvalue = 2\nconfig_position = "run"\n\n'
        '[[vllm.target_field]]\nname = "b"\ndtype = "int"\nmin = 1\nmax = 8\nvalue = 2\nconfig_position = "run"\n'
    )
    rc = module.main(
        [
            "--config",
            str(config),
            "--remove-target-field",
            "engine=vllm",
            "name=tp",
            "--target-field",
            "engine=vllm",
            "name=tp",
            "dtype=enum",
            "dtype_param=[1,2,4,8]",
            "value=2",
            "config_position=run",
        ]
    )
    assert rc == 0
    doc = tomlkit.parse(config.read_text())
    fields = doc["vllm"]["target_field"]
    assert [f["name"] for f in fields] == ["a", "tp", "b"]
    assert fields[1]["dtype"] == "enum"
    assert "min" not in fields[1]
    assert "max" not in fields[1]


def _dependent_config(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(
        "[mindie]\n\n"
        '[[mindie.target_field]]\nname = "max_batch_size"\ndtype = "int"\nmin = 1\nmax = 32\nvalue = 8\nconfig_position = "run"\n\n'
        '[[mindie.target_field]]\nname = "max_prefill_batch_size"\ndtype = "ratio"\ndtype_param = "max_batch_size"\n'
        'min = 1\nmax = 32\nvalue = 8\nconfig_position = "run"\n\n'
        '[[mindie.target_field]]\nname = "max_preempt_count"\ndtype = "ratio"\ndtype_param = "max_batch_size"\n'
        'min = 1\nmax = 32\nvalue = 8\nconfig_position = "run"\n\n'
        '[[mindie.target_field]]\nname = "seq_len"\ndtype = "int"\nmin = 1\nmax = 32\nvalue = 8\nconfig_position = "run"\n'
    )
    return config


def test_remove_referenced_target_rejected_and_reports_dependents(tmp_path, capsys):
    # 检视 211485960：删除被 ratio 依赖的 target 运行时静默保留原比例；写盘门禁须拒绝并点名依赖方。
    module = load_module()
    config = _dependent_config(tmp_path)
    original = config.read_text()
    rc = module.main(["--config", str(config), "--remove-target-field", "engine=mindie", "name=max_batch_size"])
    assert rc == 2
    assert config.read_text() == original
    out = capsys.readouterr().out
    assert "max_batch_size" in out
    assert "max_prefill_batch_size" in out
    assert "max_preempt_count" in out


def test_remove_target_with_dependents_in_one_command_allowed(tmp_path):
    module = load_module()
    config = _dependent_config(tmp_path)
    rc = module.main(
        [
            "--config",
            str(config),
            "--remove-target-field",
            "engine=mindie",
            "name=max_batch_size",
            "--remove-target-field",
            "engine=mindie",
            "name=max_prefill_batch_size",
            "--remove-target-field",
            "engine=mindie",
            "name=max_preempt_count",
        ]
    )
    assert rc == 0
    fields = tomlkit.parse(config.read_text())["mindie"]["target_field"]
    assert [f["name"] for f in fields] == ["seq_len"]


def test_remove_and_rebuild_target_with_dependents_in_one_command(tmp_path):
    # 同命令删旧 target + 重建依赖方：最终态自洽放行。
    module = load_module()
    config = _dependent_config(tmp_path)
    rc = module.main(
        [
            "--config",
            str(config),
            "--remove-target-field",
            "engine=mindie",
            "name=max_batch_size",
            "--remove-target-field",
            "engine=mindie",
            "name=max_prefill_batch_size",
            "--remove-target-field",
            "engine=mindie",
            "name=max_preempt_count",
            "--target-field",
            "engine=mindie",
            "name=max_batch_size",
            "dtype=int",
            "min=2",
            "max=64",
            "value=16",
            "config_position=run",
            "--target-field",
            "engine=mindie",
            "name=max_prefill_batch_size",
            "dtype=ratio",
            "dtype_param=max_batch_size",
            "min=1",
            "max=64",
            "value=16",
            "config_position=run",
            "--target-field",
            "engine=mindie",
            "name=max_preempt_count",
            "dtype=ratio",
            "dtype_param=max_batch_size",
            "min=1",
            "max=64",
            "value=8",
            "config_position=run",
        ]
    )
    assert rc == 0
    fields = tomlkit.parse(config.read_text())["mindie"]["target_field"]
    names = [f["name"] for f in fields]
    assert names[0] == "max_batch_size"
    assert set(names) == {"max_batch_size", "max_prefill_batch_size", "max_preempt_count", "seq_len"}


def test_new_dangling_reference_rejected(tmp_path):
    module = load_module()
    config = _dependent_config(tmp_path)
    original = config.read_text()
    rc = module.main(
        [
            "--config",
            str(config),
            "--target-field",
            "engine=mindie",
            "name=extra_ratio",
            "dtype=ratio",
            "dtype_param=missing_target",
            "value=2",
            "config_position=run",
        ]
    )
    assert rc == 2
    assert config.read_text() == original


def test_legacy_violation_does_not_block_unrelated_edit(tmp_path):
    # delta 严格性：手工改坏的历史配置仍可编辑无关字段；--check-only 才全量报错。
    module = load_module()
    config = tmp_path / "config.toml"
    config.write_text(
        "[vllm]\n\n"
        '[[vllm.target_field]]\nname = "legacy_ratio"\ndtype = "ratio"\ndtype_param = "gone"\n'
        'min = 1\nmax = 8\nvalue = 2\nconfig_position = "run"\n'
    )
    rc = module.main(
        [
            "--config",
            str(config),
            "--target-field",
            "engine=vllm",
            "name=x",
            "dtype=int",
            "min=1",
            "max=4",
            "value=2",
            "config_position=run",
        ]
    )
    assert rc == 0
    assert [f["name"] for f in tomlkit.parse(config.read_text())["vllm"]["target_field"]] == ["legacy_ratio", "x"]
    assert module.main(["--config", str(config), "--check-only"]) == 1


def test_check_flag_is_strict_and_blocks_write_with_legacy_violation(tmp_path, capsys):
    module = load_module()
    config = tmp_path / "config.toml"
    original = (
        "[vllm]\n\n"
        '[[vllm.target_field]]\nname = "legacy_ratio"\ndtype = "ratio"\ndtype_param = "gone"\n'
        'min = 1\nmax = 8\nvalue = 2\nconfig_position = "run"\n'
    )
    config.write_text(original)
    rc = module.main(
        [
            "--config",
            str(config),
            "--target-field",
            "engine=vllm",
            "name=x",
            "dtype=int",
            "min=1",
            "max=4",
            "value=2",
            "config_position=run",
            "--check",
        ]
    )
    assert rc == 1
    assert config.read_text() == original
    out = capsys.readouterr().out
    assert "legacy_ratio" in out
    assert "gone" in out


def test_check_only_reports_existing_ref_and_order_violations(tmp_path, capsys):
    module = load_module()
    config = tmp_path / "config.toml"
    config.write_text(
        "[vllm]\n\n"
        '[[vllm.target_field]]\nname = "le"\ndtype = "le_enum"\n'
        'dtype_param = {values = [1, 2], target_name = "tp"}\nvalue = 1\nconfig_position = "run"\n\n'
        '[[vllm.target_field]]\nname = "tp"\ndtype = "int"\nmin = 1\nmax = 8\nvalue = 2\nconfig_position = "run"\n\n'
        '[[vllm.target_field]]\nname = "r"\ndtype = "ratio"\ndtype_param = "gone"\n'
        'min = 1\nmax = 8\nvalue = 2\nconfig_position = "run"\n'
    )
    assert module.main(["--config", str(config), "--check-only"]) == 1
    out = capsys.readouterr().out
    assert "le" in out
    assert "声明在其后" in out
    assert "gone" in out


def test_new_le_enum_order_violation_rejected(tmp_path):
    module = load_module()
    config = tmp_path / "config.toml"
    config.write_text("[vllm]\n")
    rc = module.main(
        [
            "--config",
            str(config),
            "--target-field",
            "engine=vllm",
            "name=le",
            "dtype=le_enum",
            'dtype_param={"values": [1, 2], "target_name": "tp"}',
            "value=1",
            "config_position=run",
            "--target-field",
            "engine=vllm",
            "name=tp",
            "dtype=int",
            "min=1",
            "max=8",
            "value=2",
            "config_position=run",
        ]
    )
    assert rc == 2
    assert config.read_text() == "[vllm]\n"


def test_same_command_rebuild_preserves_le_enum_order(tmp_path):
    # 检视 211485898 原场景：le_enum 依赖的 target 原位替换（int → enum）后仍声明在前。
    module = load_module()
    config = tmp_path / "config.toml"
    config.write_text(
        "[vllm]\n\n"
        '[[vllm.target_field]]\nname = "tp"\ndtype = "int"\nmin = 1\nmax = 8\nvalue = 2\nconfig_position = "run"\n\n'
        '[[vllm.target_field]]\nname = "le"\ndtype = "le_enum"\n'
        'dtype_param = {values = [1, 2, 4, 8], target_name = "tp"}\nvalue = 2\nconfig_position = "run"\n'
    )
    rc = module.main(
        [
            "--config",
            str(config),
            "--remove-target-field",
            "engine=vllm",
            "name=tp",
            "--target-field",
            "engine=vllm",
            "name=tp",
            "dtype=enum",
            "dtype_param=[1,2,4,8]",
            "value=2",
            "config_position=run",
        ]
    )
    assert rc == 0
    fields = tomlkit.parse(config.read_text())["vllm"]["target_field"]
    assert [f["name"] for f in fields] == ["tp", "le"]
    assert fields[0]["dtype"] == "enum"
    assert module.schema_violations(tomlkit.parse(config.read_text())) == set()


def test_schema_violations_ref_metadata_matches_runtime_shapes():
    module = load_module()
    # ratio 不要求顺序（运行时使用完整字段列表）
    doc = tomlkit.parse(
        "[vllm]\n\n"
        '[[vllm.target_field]]\nname = "r"\ndtype = "ratio"\ndtype_param = "tp"\nmin = 1\nmax = 8\nvalue = 2\nconfig_position = "run"\n\n'
        '[[vllm.target_field]]\nname = "tp"\ndtype = "int"\nmin = 1\nmax = 8\nvalue = 2\nconfig_position = "run"\n'
    )
    assert module.schema_violations(doc) == set()
    # ternary_* 的引用来自 dtype_param.target_names
    doc = tomlkit.parse(
        "[vllm]\n\n"
        '[[vllm.target_field]]\nname = "tf"\ndtype = "ternary_factories"\n'
        'dtype_param = {target_names = ["a", "b"], product = 8}\nmin = 1\nmax = 8\nvalue = 2\nconfig_position = "run"\n\n'
        '[[vllm.target_field]]\nname = "a"\ndtype = "int"\nmin = 1\nmax = 8\nvalue = 2\nconfig_position = "run"\n'
    )
    assert module.schema_violations(doc) == {("vllm", "tf", "missing_ref", "b")}
    # share 的 dtype_param 本身就是 target name
    doc = tomlkit.parse(
        "[vllm]\n\n"
        '[[vllm.target_field]]\nname = "sh"\ndtype = "share"\ndtype_param = "tp"\nmin = 1\nmax = 8\nvalue = 2\nconfig_position = "run"\n'
    )
    assert module.schema_violations(doc) == {("vllm", "sh", "missing_ref", "tp")}
