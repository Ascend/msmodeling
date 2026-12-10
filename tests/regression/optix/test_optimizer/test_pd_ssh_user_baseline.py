# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Regression tests for the Issue #676 SSH user security baseline (vllm_pd).

The baseline is: no remote plugin may ship an implicit ``root`` SSH user. A missing
or empty ``ssh_user`` must fail config loading with an actionable message, and explicit
``root`` must still load but warn once. SSH execution is delegated to ``msremote``,
whose ``from_node()`` falls back to ``root`` when the user is unset, so the executor
keeps its own pre-connection refusal on top of the config loader. Both layers are
covered below.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from loguru import logger

REPO_ROOT = Path(__file__).resolve().parents[4]
PLUGIN_ROOT = REPO_ROOT / "contrib/optix/vllm_pd_simulator"
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

import vllm_pd_simulator.config as pd_config  # noqa: E402

BASE_CONFIG = """\
[[cluster.hosts]]
id = "rank0"
ssh_ip = "192.0.2.10"
ssh_port = 22222
ssh_user = "worker"
service_ip = "127.0.0.1"
network_interface = "eth0"

[[cluster.hosts]]
id = "rank1"
ssh_ip = "192.0.2.11"
ssh_port = 22222
ssh_user = "worker"
service_ip = "127.0.0.1"
network_interface = "eth0"

[[vllm_pd.prefill_groups]]
dp_rpc_port = 12345

[[vllm_pd.prefill_groups.nodes]]
hosts = "rank0"
gpu_ids = [0, 1]

[[vllm_pd.decode_groups]]
dp_rpc_port = 12356

[[vllm_pd.decode_groups.nodes]]
hosts = "rank1"
gpu_ids = [0, 1]

[vllm_pd.proxy]
hosts = "rank0"
service_port = 8000
"""


def _load(monkeypatch, tmp_path, text: str, *, strict: bool = False):
    """Point the loader at a temporary TOML and return the parsed config."""
    config_path = tmp_path / "pd.toml"
    config_path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(pd_config, "_find_config_file", lambda: config_path)
    return pd_config.load_pd_config(strict=strict)


@pytest.fixture
def warning_messages():
    """Capture loguru WARNING+ records emitted during one test."""
    messages: list[str] = []
    handler_id = logger.add(lambda message: messages.append(str(message)), level="WARNING", format="{message}")
    yield messages
    logger.remove(handler_id)


def test_missing_host_ssh_user_fails_with_actionable_error(monkeypatch, tmp_path):
    text = BASE_CONFIG.replace('ssh_user = "worker"\n', "", 1)

    # Default (non-strict) loading must not swallow the error and fall back to
    # either root or the all-localhost default cluster.
    with pytest.raises(pd_config.PdConfigError) as excinfo:
        _load(monkeypatch, tmp_path, text)

    message = str(excinfo.value)
    assert "ssh_user" in message
    assert "非 root 普通用户" in message
    assert pd_config.SECURITY_GUIDE_PATH in message
    assert "user_name" in message


@pytest.mark.parametrize("value", ['""', '"   "'])
def test_empty_or_blank_ssh_user_fails(monkeypatch, tmp_path, value):
    text = BASE_CONFIG.replace('ssh_user = "worker"', f"ssh_user = {value}", 1)

    with pytest.raises(pd_config.PdConfigError):
        _load(monkeypatch, tmp_path, text)


def test_strict_mode_keeps_actionable_error_and_names_the_file(monkeypatch, tmp_path):
    text = BASE_CONFIG.replace('ssh_user = "worker"\n', "", 1)
    config_path = tmp_path / "pd.toml"
    config_path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(pd_config, "_find_config_file", lambda: config_path)

    with pytest.raises(pd_config.PdConfigError) as excinfo:
        pd_config.load_pd_config(strict=True)

    message = str(excinfo.value)
    assert str(config_path) in message
    assert "非 root 普通用户" in message


def test_legacy_inline_node_without_user_fails(monkeypatch, tmp_path):
    text = """\
[[vllm_pd.prefill_groups]]

[[vllm_pd.prefill_groups.nodes]]
host = "192.0.2.10"
port = 18000
gpu_ids = [0]
"""

    with pytest.raises(pd_config.PdConfigError) as excinfo:
        _load(monkeypatch, tmp_path, text)

    assert "prefill_groups.nodes" in str(excinfo.value)


def test_flat_node_without_ssh_user_fails(monkeypatch, tmp_path):
    text = """\
[[vllm_pd.nodes]]
role = "prefill"
ssh_ip = "192.0.2.10"
gpu_ids = [0]
"""

    with pytest.raises(pd_config.PdConfigError) as excinfo:
        _load(monkeypatch, tmp_path, text)

    assert "[[vllm_pd.nodes]]" in str(excinfo.value)


def test_unknown_host_reference_reports_reference_not_user(monkeypatch, tmp_path):
    text = """\
[[cluster.hosts]]
id = "rank0"
ssh_ip = "192.0.2.10"
ssh_user = "worker"

[[vllm_pd.nodes]]
role = "prefill"
hosts = "missing"
gpu_ids = [0]
"""

    with pytest.raises(pd_config.PdConfigError) as excinfo:
        _load(monkeypatch, tmp_path, text)

    message = str(excinfo.value)
    assert "未在 [[cluster.hosts]] 中定义" in message
    assert "'missing'" in message
    assert "配置项 ssh_user 缺失或为空" not in message


def test_group_node_unknown_host_reference_reports_reference(monkeypatch, tmp_path):
    # No [[cluster.hosts]] section at all: the dangling reference must still be the
    # reported cause instead of a misleading missing-ssh_user error.
    text = """\
[[vllm_pd.prefill_groups]]

[[vllm_pd.prefill_groups.nodes]]
hosts = "rank0"
gpu_ids = [0]
"""

    with pytest.raises(pd_config.PdConfigError) as excinfo:
        _load(monkeypatch, tmp_path, text)

    message = str(excinfo.value)
    assert "未在 [[cluster.hosts]] 中定义" in message
    assert "'rank0'" in message


def test_unknown_host_reference_with_inline_user_still_loads(monkeypatch, tmp_path):
    # Compatibility: an inline ssh_user remains usable when a legacy hosts ref is stale.
    text = """\
[[vllm_pd.nodes]]
role = "prefill"
hosts = "missing"
ssh_ip = "192.0.2.10"
ssh_user = "worker"
gpu_ids = [0]
"""

    config = _load(monkeypatch, tmp_path, text)

    assert config is not None
    assert config.nodes[0].ssh_user == "worker"
    assert config.nodes[0].ssh_ip == "192.0.2.10"


def test_explicit_non_root_user_loads_without_warning(monkeypatch, tmp_path, warning_messages):
    config = _load(monkeypatch, tmp_path, BASE_CONFIG)

    assert config is not None
    assert config.prefill_groups[0].nodes[0].ssh_user == "worker"
    assert config.decode_groups[0].nodes[0].ssh_user == "worker"
    assert config.proxy.ssh_user == "worker"
    assert not [message for message in warning_messages if "root" in message]


def test_explicit_root_loads_with_one_aggregated_warning(monkeypatch, tmp_path, warning_messages):
    config = _load(monkeypatch, tmp_path, BASE_CONFIG.replace('"worker"', '"root"'))

    assert config is not None
    assert config.prefill_groups[0].nodes[0].ssh_user == "root"

    root_warnings = [message for message in warning_messages if "'root'" in message]
    assert len(root_warnings) == 1
    assert pd_config.SECURITY_GUIDE_PATH in root_warnings[0]
    # Nodes/proxy inherit the host user, so only the two configured hosts are reported.
    assert "[[vllm_pd" not in root_warnings[0]


def test_root_inline_node_is_still_reported(monkeypatch, tmp_path, warning_messages):
    text = """\
[[vllm_pd.prefill_groups]]

[[vllm_pd.prefill_groups.nodes]]
host = "192.0.2.10"
port = 18000
ssh_user = "root"
gpu_ids = [0]
"""

    _load(monkeypatch, tmp_path, text)

    root_warnings = [message for message in warning_messages if "'root'" in message]
    assert len(root_warnings) == 1
    assert "P 组" in root_warnings[0]


def test_legacy_user_name_still_maps_to_ssh_user(monkeypatch, tmp_path, warning_messages):
    text = """\
[[vllm_pd.prefill_groups]]

[[vllm_pd.prefill_groups.nodes]]
host = "192.0.2.10"
port = 18000
user_name = "worker"
gpu_ids = [0]

[[vllm_pd.decode_groups]]

[[vllm_pd.decode_groups.nodes]]
host = "192.0.2.11"
port = 18100
user_name = "worker"
gpu_ids = [0]
"""

    config = _load(monkeypatch, tmp_path, text)

    assert config is not None
    assert config.prefill_groups[0].nodes[0].ssh_user == "worker"
    assert config.decode_groups[0].nodes[0].ssh_user == "worker"
    assert any("[DEPRECATION]" in message for message in warning_messages)


@pytest.mark.parametrize("strict", [False, True])
def test_explicit_proxy_without_ssh_user_fails(monkeypatch, tmp_path, strict):
    text = """\
[vllm_pd.proxy]
service_port = 8000
"""

    with pytest.raises(pd_config.PdConfigError) as excinfo:
        _load(monkeypatch, tmp_path, text, strict=strict)

    assert "[vllm_pd.proxy]" in str(excinfo.value)


def test_omitted_proxy_loads_with_placeholder_and_warns(monkeypatch, tmp_path, warning_messages):
    text = """\
[[vllm_pd.prefill_groups]]

[[vllm_pd.prefill_groups.nodes]]
host = "192.0.2.10"
port = 18000
ssh_user = "worker"
gpu_ids = [0]
"""

    config = _load(monkeypatch, tmp_path, text)

    assert config is not None
    assert config.proxy.ssh_user == ""
    proxy_warnings = [message for message in warning_messages if "[vllm_pd.proxy]" in message]
    assert len(proxy_warnings) == 1


def test_flat_proxy_node_does_not_trigger_placeholder_warning(monkeypatch, tmp_path, warning_messages):
    text = """\
[[vllm_pd.nodes]]
role = "prefill"
host = "192.0.2.10"
port = 18000
ssh_user = "worker"
gpu_ids = [0]

[[vllm_pd.nodes]]
role = "proxy"
host = "192.0.2.11"
port = 18001
ssh_user = "worker"
service_port = 8000
"""

    config = _load(monkeypatch, tmp_path, text)

    assert config is not None
    # The flat proxy node is promoted to config.proxy at runtime by _apply_ep_split();
    # config loading must not report the absent [vllm_pd.proxy] table as a placeholder.
    assert [node.role for node in config.nodes] == ["prefill", "proxy"]
    assert config.nodes[1].ssh_user == "worker"
    assert config.proxy.ssh_user == ""
    proxy_warnings = [message for message in warning_messages if "占位 proxy" in message]
    assert proxy_warnings == []


def test_credential_fields_are_not_used_and_warn(monkeypatch, tmp_path, warning_messages):
    text = BASE_CONFIG.replace('id = "rank0"', 'id = "rank0"\npassword = "secret"', 1)

    config = _load(monkeypatch, tmp_path, text)

    assert config is not None
    credential_warnings = [message for message in warning_messages if "不会将其用于认证" in message]
    assert len(credential_warnings) == 1
    assert "deployment.json" in credential_warnings[0]


@pytest.mark.parametrize(
    "text",
    [
        '[vllm_pd]\nnodes = "oops"\n',
        '[vllm_pd]\nprefill_groups = "oops"\n',
        '[[vllm_pd.prefill_groups]]\nnodes = "oops"\n',
        '[vllm_pd.nodes]\nrole = "prefill"\nssh_user = "worker"\n',
        '[vllm_pd.proxy] = "oops"\n',
    ],
)
@pytest.mark.parametrize("strict", [False, True])
def test_malformed_structure_fails_in_both_modes(monkeypatch, tmp_path, text, strict):
    with pytest.raises(pd_config.PdConfigError):
        _load(monkeypatch, tmp_path, text, strict=strict)


@pytest.mark.parametrize(
    "text",
    [
        "vllm_pd = false\n",
        "vllm_pd = 0\n",
        'vllm_pd = ""\n',
        "vllm_pd = []\n",
        "vllm_pd = {}\n",
        "[vllm_pd]\n",
        "cluster = false\n[vllm_pd]\nnodes = []\n",
        "cluster = 1\n[vllm_pd]\nnodes = []\n",
        "[cluster]\nhosts = false\n[vllm_pd]\nnodes = []\n",
        "[cluster.hosts]\n[vllm_pd]\nnodes = []\n",
        "vllm_hosts = false\n[vllm_pd]\nnodes = []\n",
        "vllm_hosts = {}\n[vllm_pd]\nnodes = []\n",
        "hosts = false\n[vllm_pd]\nnodes = []\n",
    ],
)
@pytest.mark.parametrize("strict", [False, True])
def test_malformed_top_level_or_hosts_value_fails(monkeypatch, tmp_path, text, strict):
    with pytest.raises(pd_config.PdConfigError):
        _load(monkeypatch, tmp_path, text, strict=strict)


@pytest.mark.parametrize("strict", [False, True])
def test_absent_vllm_pd_key_is_the_only_missing_section_path(monkeypatch, tmp_path, strict):
    text = '[[cluster.hosts]]\nid = "rank0"\nssh_ip = "192.0.2.10"\nssh_user = "worker"\n'

    if strict:
        with pytest.raises(pd_config.PdConfigError) as excinfo:
            _load(monkeypatch, tmp_path, text, strict=True)
        assert "[vllm_pd]" in str(excinfo.value)
    else:
        assert _load(monkeypatch, tmp_path, text) is None


def test_explicit_empty_hosts_list_is_still_allowed(monkeypatch, tmp_path, warning_messages):
    text = """\
hosts = []

[[vllm_pd.nodes]]
role = "prefill"
host = "192.0.2.10"
port = 18000
ssh_user = "worker"
gpu_ids = [0]
"""

    config = _load(monkeypatch, tmp_path, text)

    assert config is not None
    assert config.nodes[0].ssh_user == "worker"


@pytest.mark.parametrize("strict", [False, True])
def test_invalid_toml_syntax_raises_instead_of_falling_back(monkeypatch, tmp_path, strict):
    with pytest.raises(pd_config.PdConfigError):
        _load(monkeypatch, tmp_path, "[[[invalid", strict=strict)


def test_missing_config_file_still_returns_none(monkeypatch, tmp_path):
    missing = tmp_path / "missing.toml"
    monkeypatch.setattr(pd_config, "_find_config_file", lambda: missing)
    assert pd_config.load_pd_config() is None


def test_credential_keys_are_matched_case_insensitively(monkeypatch, tmp_path, warning_messages):
    text = BASE_CONFIG.replace(
        'id = "rank0"',
        'id = "rank0"\nPassword = "Secret"\nSSH_PASSWORD = "Secret"',
        1,
    )

    config = _load(monkeypatch, tmp_path, text)

    assert config is not None
    credential_warnings = [message for message in warning_messages if "不会将其用于认证" in message]
    assert len(credential_warnings) == 1
    assert "Password" in credential_warnings[0]
    assert "SSH_PASSWORD" in credential_warnings[0]


def test_model_construction_has_no_privileged_default():
    config = pd_config.VLLMPDDisaggConfig()

    # The empty proxy placeholder must stay unset instead of defaulting to root.
    assert config.proxy.ssh_user == ""
    assert pd_config.ClusterNodeConfig().ssh_user == ""
    assert pd_config.HostConfig().ssh_user == ""
    # Model-boundary normalization closes the programmatic whitespace bypass.
    assert pd_config.ClusterNodeConfig(ssh_user="   ").ssh_user == ""
    assert pd_config.ClusterNodeConfig(ssh_user=" worker ").ssh_user == "worker"


def test_bundled_config_toml_has_no_root_user():
    import tomllib

    config_path = PLUGIN_ROOT / "vllm_pd_simulator" / "config.toml"
    with config_path.open("rb") as handle:
        data = tomllib.load(handle)

    hosts = data.get("cluster", {}).get("hosts", [])
    assert hosts, "bundled config.toml must define [[cluster.hosts]]"
    for host in hosts:
        assert host.get("ssh_user"), f"host {host.get('id')!r} is missing ssh_user"
        assert host["ssh_user"].strip().lower() != "root"


@pytest.fixture
def simulator_module(monkeypatch):
    """Import the remote executor, stubbing only the import-time SSH CLI dependency.

    The executor only needs ``invoke.exceptions.CommandTimedOut`` at import time;
    ``fabric`` is loaded lazily inside ``SshRemote.conn`` and must never be reached
    by these tests. Keeping this lazy lets the config-only tests above run without
    the remote dependencies installed.
    """
    try:
        from invoke.exceptions import CommandTimedOut  # noqa: F401
    except ImportError:
        monkeypatch.setitem(sys.modules, "invoke.exceptions", SimpleNamespace(CommandTimedOut=TimeoutError))
    return importlib.import_module("vllm_pd_simulator.pd_cluster_simulator")


@pytest.mark.parametrize("ssh_user", ["", "   "])
def test_exec_for_node_refuses_unset_user_before_from_node(monkeypatch, simulator_module, ssh_user):
    """The executor must refuse an unset ssh_user before msremote can fall back to root."""
    calls: list = []

    def _record(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(container_key="unexpected")

    monkeypatch.setattr(simulator_module.SshRemote, "from_node", _record)
    owner = SimpleNamespace(_executors={})
    node = SimpleNamespace(ssh_ip="192.0.2.10", ssh_port=22, ssh_user=ssh_user)

    with pytest.raises(ValueError, match="SSH 用户名未配置"):
        simulator_module.PdClusterSimulator._exec_for_node(owner, node)

    assert calls == [], "from_node() (and therefore a connection) must not run before the refusal"
    assert owner._executors == {}


def test_exec_for_node_rejects_password_field(monkeypatch, simulator_module):
    """A node carrying an SSH password must fail before msremote enables password auth."""
    calls: list = []

    def _record(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(container_key="unexpected")

    monkeypatch.setattr(simulator_module.SshRemote, "from_node", _record)
    owner = SimpleNamespace(_executors={})
    node = SimpleNamespace(ssh_ip="192.0.2.10", ssh_port=22, ssh_user="worker", password="secret")

    with pytest.raises(ValueError, match="password"):
        simulator_module.PdClusterSimulator._exec_for_node(owner, node)

    assert calls == [], "from_node() must not run when a password is present"
    assert owner._executors == {}


def test_placeholder_proxy_is_refused_before_from_node(monkeypatch, simulator_module):
    """The omitted-proxy placeholder must be refused at the executor layer too."""
    calls: list = []

    def _record(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(container_key="unexpected")

    monkeypatch.setattr(simulator_module.SshRemote, "from_node", _record)
    owner = SimpleNamespace(_executors={})
    proxy = pd_config.VLLMPDDisaggConfig().proxy
    assert proxy.ssh_user == ""

    with pytest.raises(ValueError, match="SSH 用户名未配置"):
        simulator_module.PdClusterSimulator._exec_for_node(owner, proxy)

    assert calls == []
    assert owner._executors == {}


def test_exec_for_node_allows_explicit_user(monkeypatch, simulator_module):
    """An explicit user must still pass the guard (no over-rejection)."""
    calls: list = []
    executor = SimpleNamespace(container_key="192.0.2.10:22:")

    def _build(node, **kwargs):
        calls.append(kwargs)
        return executor

    monkeypatch.setattr(simulator_module.SshRemote, "from_node", _build)
    owner = SimpleNamespace(_executors={}, _ssh_cmd_timeout=30)
    node = SimpleNamespace(ssh_ip="192.0.2.10", ssh_port=22, ssh_user="worker", docker_use_sudo=False)

    assert simulator_module.PdClusterSimulator._exec_for_node(owner, node) is executor
    assert len(calls) == 2
    assert owner._executors == {executor.container_key: executor}
