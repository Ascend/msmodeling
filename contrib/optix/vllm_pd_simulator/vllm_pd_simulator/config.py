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

from __future__ import annotations

from typing import ClassVar, Dict, List, Optional, Set
from pathlib import Path
from loguru import logger

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None
from pydantic import BaseModel, Field, ConfigDict, field_validator


# Import OptimizerConfigField from the core module to ensure compatibility
from optix.config.config import OptimizerConfigField

from .security import (
    KNOWN_CREDENTIAL_KEYS,
    SECURITY_GUIDE_PATH,
    credential_fields_warning,
    proxy_omitted_warning,
    ssh_user_is_set,
    ssh_user_required_error,
)


class PdConfigError(ValueError):
    """Actionable PD deployment configuration error.

    Unlike generic parsing failures, this error must not degrade into the
    all-localhost fallback: a deployment config that cannot name the SSH login user
    is unsafe to run remotely (RFC #676). ``load_pd_config`` re-raises it as-is.
    """


class SshConnectable(BaseModel):
    """SSH connection fields shared by HostConfig / ClusterNodeConfig."""

    model_config = ConfigDict(extra='allow')
    ssh_ip: str = Field(default="localhost")
    ssh_port: int = Field(default=22)
    # Required for remote deployment but intentionally has no privileged default:
    # an unset value stays empty and is rejected at config load / connect time
    # (RFC #676). Do not reintroduce a "root" default here.
    ssh_user: str = Field(default="", description="SSH 用户名（必填；非 root 普通用户，需免密登录）")
    docker_container_id: Optional[str] = Field(default=None, description="Docker 容器 ID（走 docker exec）")
    docker_use_sudo: bool = Field(default=False, description="docker 命令是否需要 sudo")

    @field_validator("ssh_user", mode="before")
    @classmethod
    def _strip_ssh_user(cls, value):
        """Normalize surrounding whitespace; blank values stay blank and are rejected later."""
        return value.strip() if isinstance(value, str) else value


class HostConfig(SshConnectable):
    """Host configuration (deployment info unrelated to business logic)."""

    id: str = Field(default="", description="主机唯一标识")
    service_ip: str = Field(default="", description="服务绑定 IP（空则使用 ssh_ip）")
    network_interface: str = Field(default="lo")


def _resolve_host_ref(
    node_data: dict,
    hosts_map: Dict[str, HostConfig],
    unresolved_refs: Optional[Dict[int, str]] = None,
    inherited: Optional[Set[int]] = None,
):
    """Resolve the hosts reference in node/proxy into host fields, filling node_data.

    New format: node/proxy contains hosts = "id"; host fields are taken from [[cluster.hosts]].
    Old format: no hosts field; host info is inline and left unchanged.

    ``unresolved_refs`` records ``id(node_data) -> host_id`` for references that do not
    exist, so validation can report the real cause instead of blaming ``ssh_user``.
    ``inherited`` records nodes whose SSH fields came from a host, so the root warning
    counts each configured host once instead of host + every inheriting node.
    """
    host_id = node_data.pop("hosts", None) or node_data.pop("vllm_hosts", None)
    if host_id is None:
        return
    host = hosts_map.get(host_id)
    if host is None:
        logger.warning(f"Host id '{host_id}' not found in [[cluster.hosts]]")
        if unresolved_refs is not None:
            unresolved_refs[id(node_data)] = host_id
        return
    node_data["ssh_ip"] = host.ssh_ip
    node_data["ssh_port"] = host.ssh_port
    node_data["ssh_user"] = host.ssh_user
    node_data["docker_container_id"] = host.docker_container_id
    node_data["docker_use_sudo"] = host.docker_use_sudo
    # gpu_ids is determined by the node config itself, not inherited from host
    node_data.setdefault("gpu_ids", [])
    node_data["network_interface"] = host.network_interface
    node_data["bind_ip"] = host.service_ip
    node_data["hccl_if_ip"] = host.service_ip or host.ssh_ip
    if inherited is not None:
        inherited.add(id(node_data))


def _normalize_node_fields(node_data: dict):
    """Map legacy node field names to the new ssh_ip/ssh_user/service_port fields.

    Covers both PD legacy (host/port) and cluster legacy (user_name/bind_port) naming.
    Values are taken from legacy fields only when the target field is missing, to avoid
    overriding explicit new-format configuration.
    """
    if not isinstance(node_data, dict):
        return
    # PD legacy: host -> ssh_ip, port -> service_port
    if "ssh_ip" not in node_data and "host" in node_data:
        node_data["ssh_ip"] = node_data["host"]
    if "service_port" not in node_data and "port" in node_data:
        node_data["service_port"] = node_data["port"]
    # cluster legacy: user_name -> ssh_user, bind_port -> service_port
    if "ssh_user" not in node_data and "user_name" in node_data:
        logger.warning("[DEPRECATION] Node 'user_name' is deprecated; use 'ssh_user' instead.")
        node_data["ssh_user"] = node_data.pop("user_name")
    if "service_port" not in node_data and "bind_port" in node_data:
        logger.warning("[DEPRECATION] Node 'bind_port' is deprecated; use 'service_port' instead.")
        node_data["service_port"] = node_data.pop("bind_port")


class ClusterNodeConfig(SshConnectable):
    """Unified node config for cluster/PD/proxy roles."""

    bind_ip: str = Field(default="", description="vLLM 服务绑定 IP（空则使用 ssh_ip）")
    service_port: int = Field(default=18080, description="vLLM 服务端口基址，实际端口 = 基址 + dp_rank")
    gpu_ids: List[int] = Field(default_factory=list)
    kv_port: int = Field(default=30100, description="KV 传输端口基址，实际端口 = 基址 + dp_rank * tp_size")
    rpc_port: int = Field(default=29500, description="RPC 端口基址，实际端口 = 基址 + dp_rank")
    engine_id: str = Field(
        default="", description="[自动生成] Mooncake engine_id，格式为 P-{dp_rank} / D-{dp_rank}，无需手动配置"
    )
    dp_rpc_port: int = Field(default=12345)
    timeout_seconds: int = Field(default=7200, description="启动超时（秒）")
    check_interval_seconds: int = Field(default=10, description="检查间隔（秒）")
    network_interface: str = Field(default="lo")
    hccl_if_ip: str = Field(default="127.0.0.1", description="HCCL 通信 IP，默认 127.0.0.1")
    ascend_base_port: Optional[int] = Field(
        default=None, description="Ascend Direct Transport 基础端口（节点级，不配置则回落到实例级再回落到 20000）"
    )
    role: str = Field(default="", description="节点角色: prefill/decode/proxy")
    env: Dict[str, str] = Field(default_factory=dict, description="节点级环境变量，切分时继承到对应 group")


class PDGroup(BaseModel):
    model_config = ConfigDict(extra='allow')
    """PD group configuration, including DP coordination address/port and node list."""
    dp_address: str = Field(default='127.0.0.1', description='DP 协调地址')
    dp_rpc_port: int = Field(default=12345, description="DP Coordinator ZMQ 端口")
    env: Dict[str, str] = Field(default_factory=dict, description="组环境变量")
    nodes: List[ClusterNodeConfig] = Field(default_factory=list)


class VLLMPDDisaggConfig(BaseModel):
    ASCEND_DEFAULT_BASE_PORT: ClassVar[int] = (
        20000  # 类常量（ClassVar 语义，pydantic BaseModel 类常量不进 model_fields）
    )
    model_config = ConfigDict(extra='allow')
    """vLLM PD disaggregated configuration."""

    model_path: str = Field(default="/path/to/model")
    served_model_name: str = Field(default="default", description="vLLM --served-model-name")
    vllm_others: str = Field(default="", description="vLLM 额外启动参数")
    prefill_instances: Optional[int] = Field(
        default=None, description="P 侧实例（组）数量，None 时自动按 total_gpus // ep_size 推导"
    )
    decode_instances: Optional[int] = Field(
        default=None, description="D 侧实例（组）数量，None 时自动按 total_gpus // ep_size 推导"
    )
    ssh_command_timeout: int = Field(default=30, description="SSH 命令超时（秒）")
    remote_tmp_dir: str = Field(
        default="/tmp",  # nosec B108
        description="ssh 模式远端工作临时目录前缀；_remote_dir={remote_tmp_dir}/vllm_{pd|cluster}_{cluster_id}",
    )
    stop_grace_timeout: int = Field(
        default=30,
        description="stop 脚本 SIGTERM 后等优雅退出+端口释放的宽限（秒）；可由环境变量 STOP_GRACE_TIMEOUT 覆盖",
    )
    stop_kill_timeout: int = Field(
        default=10, description="stop 脚本 SIGKILL 后等端口释放的超时（秒）；可由环境变量 STOP_KILL_TIMEOUT 覆盖"
    )
    prefill_groups: List[PDGroup] = Field(default_factory=list)
    decode_groups: List[PDGroup] = Field(default_factory=list)
    # Placeholder used when [vllm_pd.proxy] is absent. ssh_user stays unset on
    # purpose (no implicit root); SshRemote refuses to connect until the config
    # provides a real login user.
    proxy: ClusterNodeConfig = Field(default_factory=lambda: ClusterNodeConfig(role="proxy", service_port=8000))
    target_field: List[OptimizerConfigField] = Field(default_factory=list)
    nodes: List[ClusterNodeConfig] = Field(
        default_factory=list, description="扁平节点池,用 role 标记 prefill/decode/proxy"
    )
    env_prefill: Dict[str, str] = Field(default_factory=dict, description="P 侧环境变量")
    env_decode: Dict[str, str] = Field(default_factory=dict, description="D 侧环境变量")
    env_proxy: Dict[str, str] = Field(default_factory=dict, description="Proxy 侧环境变量")
    ascend_base_port: Optional[int] = Field(
        default=None,
        description="实例级 Ascend Direct Transport 基础端口（节点未配置时回落到此值）",
    )


_ENV_ROLE_BUCKETS = {"prefill": "env_prefill", "decode": "env_decode", "proxy": "env_proxy"}
_ENV_BUCKETS = tuple(_ENV_ROLE_BUCKETS.values())


def _normalize_proxy_fields(proxy_data: dict):
    """Map legacy proxy field names to ClusterNodeConfig field names.

    Legacy config.toml proxy uses host for the host IP and proxy_port for the service port;
    the new ClusterNodeConfig uses ssh_ip / service_port.
    """
    if not isinstance(proxy_data, dict):
        return
    if "ssh_ip" not in proxy_data and "host" in proxy_data:
        proxy_data["ssh_ip"] = proxy_data["host"]
    if "service_port" not in proxy_data and "proxy_port" in proxy_data:
        proxy_data["service_port"] = proxy_data["proxy_port"]


def _normalized_ssh_user(data: dict, *, scope: str) -> str:
    """Return the stripped ``ssh_user`` of one host/node, or raise an actionable error."""
    user = data.get("ssh_user")
    if not ssh_user_is_set(user):
        raise PdConfigError(ssh_user_required_error(scope))
    user = user.strip()
    data["ssh_user"] = user
    return user


def _host_ref_error(host_id: str, scope: str) -> str:
    """Error used when a node references a host that does not exist."""
    return (
        f"节点引用的 host id {host_id!r} 未在 [[cluster.hosts]] 中定义（{scope}），"
        f"且该节点没有自己的 ssh_user。请修正 hosts 引用，或为该节点补充 ssh_user；"
        f"安全要求参见 {SECURITY_GUIDE_PATH} 的「运行用户建议」。"
    )


def _require_table_list(value, key: str) -> List[dict]:
    """Validate a TOML table array, treating an absent/None value as empty."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise PdConfigError(f"{key} 必须是 table 数组，实际是 {type(value).__name__}；请使用 [[...]] 语法。")
    for index, item in enumerate(value, start=1):
        if not isinstance(item, dict):
            raise PdConfigError(f"{key} 第 {index} 项必须是 table，实际是 {type(item).__name__}。")
    return value


def _explicit_hosts_list(toml_data: dict) -> List[dict]:
    """Return configured hosts after validating every explicitly provided source.

    The legacy lookup order (``cluster.hosts`` → ``vllm_hosts`` → ``hosts``) uses
    truthiness to pick the first populated source. Validating the raw values first
    keeps a malformed explicit value (scalar or single table instead of a table array)
    from being skipped as falsy and silently degrading to "no hosts".
    """
    cluster = toml_data.get("cluster")
    if cluster is not None and not isinstance(cluster, dict):
        raise PdConfigError("[cluster] 必须是 table 配置，不能是数组或标量。")
    if isinstance(cluster, dict) and "hosts" in cluster:
        _require_table_list(cluster["hosts"], "[[cluster.hosts]]")
    if "vllm_hosts" in toml_data:
        _require_table_list(toml_data["vllm_hosts"], "[[vllm_hosts]]")
    if "hosts" in toml_data:
        _require_table_list(toml_data["hosts"], "[[hosts]]")
    return (cluster or {}).get("hosts", []) or toml_data.get("vllm_hosts", []) or toml_data.get("hosts", [])


def _validate_deployment_structure(plugin_data: dict, hosts_list) -> None:
    """Reject malformed deployment containers before the SSH user baseline.

    A malformed structure used to escape ``_iter_deployment_nodes`` and fail later in
    model construction, where non-strict loading silently degraded to the all-localhost
    default cluster. Treat absent/None as empty, but any present non-table value is a
    hard configuration error.
    """
    _require_table_list(hosts_list, "[[cluster.hosts]]")
    _require_table_list(plugin_data.get("nodes"), "[[vllm_pd.nodes]]")
    for group_key in ("prefill_groups", "decode_groups"):
        groups = _require_table_list(plugin_data.get(group_key), f"[[vllm_pd.{group_key}]]")
        for group_index, group in enumerate(groups, start=1):
            _require_table_list(
                group.get("nodes"),
                f"[[vllm_pd.{group_key}]] 第 {group_index} 组的 nodes",
            )
    if "proxy" in plugin_data and not isinstance(plugin_data["proxy"], dict):
        raise PdConfigError("[vllm_pd.proxy] 必须是 table，不能是数组或标量。")


def _has_flat_proxy_node(plugin_data: dict) -> bool:
    """Return True when the flat node pool already declares the proxy role.

    In the flat-nodes style, ``[[vllm_pd.nodes]]`` entries carry ``role`` and
    ``pd_cluster_simulator._apply_ep_split()`` promotes the ``role = "proxy"`` node to
    ``config.proxy``. That config has no ``[vllm_pd.proxy]`` table by design, so the
    placeholder warning would be a false positive.
    """
    return any(isinstance(node, dict) and node.get("role") == "proxy" for node in plugin_data.get("nodes") or [])


def _iter_deployment_nodes(plugin_data: dict):
    """Yield (scope, node-dict) for every configured deployment node/proxy.

    Structure is validated by :func:`_validate_deployment_structure` first, so this
    iterator never silently skips a malformed entry. A present but empty
    ``[vllm_pd.proxy]`` table is still yielded so the required-user check rejects it.
    """
    for index, node in enumerate(plugin_data.get("nodes") or [], start=1):
        yield f"[[vllm_pd.nodes]] 第 {index} 项", node
    for group_key, role_label in (("prefill_groups", "P"), ("decode_groups", "D")):
        for group_index, group in enumerate(plugin_data.get(group_key) or [], start=1):
            for node_index, node in enumerate(group.get("nodes") or [], start=1):
                yield (
                    f"{role_label} 组 {group_index} 第 {node_index} 个节点（[[vllm_pd.{group_key}.nodes]]）",
                    node,
                )
    if "proxy" in plugin_data:
        yield "[vllm_pd.proxy]", plugin_data["proxy"]


def _validate_ssh_users(
    plugin_data: dict,
    hosts_list,
    *,
    inherited: Optional[Set[int]] = None,
    unresolved_refs: Optional[Dict[int, str]] = None,
) -> None:
    """Enforce the #676 baseline: every host/node/proxy must name an SSH user.

    Explicit ``root`` is still accepted (privileged containers / test rigs) but
    reported once with a pointer to SECURITY.md; missing or empty values raise
    ``PdConfigError`` so the caller cannot silently fall back to either root or the
    all-localhost default cluster.

    ``inherited`` holds nodes whose SSH fields came from a host: their root status is
    already reported through that host, so they are not counted again. An unresolved
    ``hosts`` reference is reported as such instead of as a missing ``ssh_user``.
    """
    root_scopes: List[str] = []
    for index, host in enumerate(hosts_list or [], start=1):
        if not isinstance(host, dict):
            continue
        host_id = host.get("id")
        scope = f"[[cluster.hosts]] 第 {index} 项" + (f"（id={host_id!r}）" if host_id else "")
        if _normalized_ssh_user(host, scope=scope) == "root":
            root_scopes.append(scope)
    for scope, node in _iter_deployment_nodes(plugin_data):
        unresolved = unresolved_refs.get(id(node)) if unresolved_refs else None
        if unresolved is not None and not ssh_user_is_set(node.get("ssh_user")):
            raise PdConfigError(_host_ref_error(unresolved, scope))
        if _normalized_ssh_user(node, scope=scope) == "root":
            if inherited is None or id(node) not in inherited:
                root_scopes.append(scope)
    if root_scopes:
        preview = "、".join(root_scopes[:5])
        more = f" 等 {len(root_scopes)} 处" if len(root_scopes) > 5 else ""
        logger.warning(
            f"检测到 ssh_user 显式配置为 'root'：{preview}{more}。root 权限过大，"
            f"仅建议用于特权容器/测试场景；生产环境请改用非 root 普通用户，"
            f"参见 {SECURITY_GUIDE_PATH} 的「运行用户建议」。"
        )


def _credential_hits(data: dict) -> Set[str]:
    """Return credential-looking keys, case-insensitively, preserving their spelling."""
    return {key for key in data if str(key).lower() in KNOWN_CREDENTIAL_KEYS}


def _warn_credential_fields(plugin_data: dict, hosts_list) -> None:
    """Warn once when credential-looking fields would be archived with the config."""
    found: Set[str] = set()
    for host in hosts_list or []:
        found.update(_credential_hits(host))
    for _, node in _iter_deployment_nodes(plugin_data):
        found.update(_credential_hits(node))
    if found:
        logger.warning(credential_fields_warning(found))


def _find_config_file() -> Path:
    """Resolve the config file: prefer -c (last toml_file), else plugin config.toml."""
    from optix.config.config import get_settings

    toml_files = get_settings().model_config.get('toml_file', [])
    if toml_files:
        # The last one is specified via -c (highest priority)
        candidate = Path(toml_files[-1])
        if candidate.exists() and candidate != Path(__file__).parent / "config.toml":
            return candidate
    return Path(__file__).parent / "config.toml"


def load_pd_config(*, strict: bool = False) -> Optional[VLLMPDDisaggConfig]:
    """Load the plugin config.toml, supporting both legacy format (inline host info) and new format ([[hosts]] reference).

    Raises:
        PdConfigError: when a present ``[vllm_pd]`` deployment configuration cannot be
            parsed, has an invalid container structure, or any host/node/proxy has a
            missing or empty ``ssh_user``. These errors are never downgraded to the
            all-localhost fallback, even with ``strict=False``: a deployment that cannot
            be validated is unsafe to run silently (RFC #676 security baseline).

        ``None`` is returned only when no deployment exists to validate: ``tomllib`` is
        unavailable, the config file is missing, or the file has no ``[vllm_pd]`` key
        (with ``strict=True`` that last case raises instead). An explicitly present but
        empty or non-table ``[vllm_pd]`` value is a malformed configuration and raises.
    """
    if tomllib is None:
        return None

    config_file = _find_config_file()

    if not config_file.exists():
        return None

    try:
        with open(config_file, "rb") as f:
            toml_data = tomllib.load(f)

        if "vllm_pd" not in toml_data:
            if strict:
                raise ValueError("Missing [vllm_pd] deployment configuration")
            return None
        plugin_data = toml_data["vllm_pd"]
        if not isinstance(plugin_data, dict):
            raise PdConfigError("[vllm_pd] 必须是 table 配置。")
        if not plugin_data:
            raise PdConfigError("[vllm_pd] 配置节为空：请移除该节（表示不使用 PD 部署）或补充部署配置。")

        # Check whether a [[hosts]] section exists (new format)
        # The [[hosts]] section may be referenced under both the flat nodes style
        # and the legacy prefill_groups/decode_groups/proxy style; resolve hosts
        # references uniformly.
        hosts_list = _explicit_hosts_list(toml_data)
        _validate_deployment_structure(plugin_data, hosts_list)
        if strict:
            host_ids = {h.get("id") for h in hosts_list or []}
            referenced = [*(plugin_data.get("nodes") or []), plugin_data.get("proxy") or {}]
            for node in referenced:
                ref = node.get("hosts") or node.get("vllm_hosts")
                if ref and ref not in host_ids:
                    raise ValueError(f"Unknown deployment host reference: {ref}")
        hosts_map: Dict[str, HostConfig] = {}
        for h in hosts_list or []:
            hc = HostConfig(**h)
            if hc.id:
                hosts_map[hc.id] = hc

        # Resolve hosts references for every node/proxy. This also runs without a
        # [[cluster.hosts]] section so a dangling reference is reported as such.
        inherited: Set[int] = set()
        unresolved_refs: Dict[int, str] = {}

        for node_data in plugin_data.get("nodes") or []:
            _resolve_host_ref(node_data, hosts_map, unresolved_refs, inherited)

        for group in plugin_data.get("prefill_groups") or []:
            for node_data in group.get("nodes") or []:
                _resolve_host_ref(node_data, hosts_map, unresolved_refs, inherited)

        for group in plugin_data.get("decode_groups") or []:
            for node_data in group.get("nodes") or []:
                _resolve_host_ref(node_data, hosts_map, unresolved_refs, inherited)

        if "proxy" in plugin_data:
            _resolve_host_ref(plugin_data["proxy"], hosts_map, unresolved_refs, inherited)

        # Map environment variables to env_prefill/env_decode/env_proxy, supporting two formats:
        # 1. [[vllm_pd.env]] array format (each entry may carry a role: prefill/decode/proxy)
        # 2. [vllm_pd.env] table format (common variables written directly in the table,
        #    with prefill/decode/proxy as sub-tables)
        # Common variables apply to all three roles; a role-specific table overrides the common one
        # for that role only. Proxy is a separate process on the proxy node, so it must be rendered
        # with its own env bucket (before this, config env never reached the proxy script).
        env_data = plugin_data.pop("env", [])
        if isinstance(env_data, list):
            # Array format: collect common and role-specific variables first, then apply
            # common (low) before role-specific (high). Updating the buckets inline made a
            # role entry lose to a later common entry, so the effective precedence depended
            # on declaration order instead of the documented "role overrides common".
            common_env: Dict[str, str] = {}
            role_env: Dict[str, Dict[str, str]] = {role: {} for role in _ENV_ROLE_BUCKETS}
            for entry in env_data:
                item = dict(entry)
                role = item.pop("role", "")
                if role in role_env:
                    role_env[role].update(item)
                else:
                    if role:
                        logger.warning(f"[vllm_pd.env] unknown role '{role}', treating its variables as common")
                    common_env.update(item)
            for bucket in _ENV_BUCKETS:
                plugin_data.setdefault(bucket, {}).update(common_env)
            for role, bucket in _ENV_ROLE_BUCKETS.items():
                plugin_data.setdefault(bucket, {}).update(role_env[role])
        elif isinstance(env_data, dict):
            # Table format: common variables directly in the env table, with role sub-tables.
            # A role key that is not a table is kept as a plain common variable instead of
            # being popped and crashed on (that used to abort the whole config and silently
            # fall back to the default all-localhost cluster).
            role_tables: Dict[str, Dict[str, str]] = {}
            for role in _ENV_ROLE_BUCKETS:
                sub = env_data.pop(role, None)
                if isinstance(sub, dict):
                    sub.pop("role", None)
                    role_tables[role] = sub
                elif sub is not None:
                    logger.warning(
                        f"[vllm_pd.env] '{role}' is not a table of variables "
                        f"(got {type(sub).__name__}); treated as a common variable"
                    )
                    env_data[role] = sub
            # The remaining are common variables, merged into P, D and proxy
            for bucket in _ENV_BUCKETS:
                plugin_data.setdefault(bucket, {}).update(env_data)
            for role, bucket in _ENV_ROLE_BUCKETS.items():
                plugin_data.setdefault(bucket, {}).update(role_tables.get(role, {}))

        # Legacy config.toml compatibility: nodes in prefill_groups/decode_groups and
        # proxy may use host/port (node) or host/proxy_port (proxy) field names; map
        # them uniformly to ClusterNodeConfig.ssh_ip/service_port.
        for node_data in plugin_data.get("nodes") or []:
            _normalize_node_fields(node_data)
        for group in plugin_data.get("prefill_groups") or []:
            for node_data in group.get("nodes") or []:
                _normalize_node_fields(node_data)
        for group in plugin_data.get("decode_groups") or []:
            for node_data in group.get("nodes") or []:
                _normalize_node_fields(node_data)
        if "proxy" in plugin_data:
            _normalize_proxy_fields(plugin_data["proxy"])
            _normalize_node_fields(plugin_data["proxy"])

        # RFC #676: every host and node must name a non-privileged SSH user before
        # the model is built. Missing/empty values raise PdConfigError (never fall
        # back to root); explicit root is accepted with one aggregated warning.
        _validate_ssh_users(plugin_data, hosts_list, inherited=inherited, unresolved_refs=unresolved_refs)
        _warn_credential_fields(plugin_data, hosts_list)
        if "proxy" not in plugin_data and not _has_flat_proxy_node(plugin_data):
            logger.warning(proxy_omitted_warning())

        return VLLMPDDisaggConfig(**plugin_data)

    except PdConfigError as e:
        # Keep the actionable message, but name the file so multi-config setups can
        # tell which deployment TOML needs the fix.
        raise PdConfigError(f"PD 部署配置校验失败（{config_file}）：{e}") from e
    except Exception as e:
        # Any present deployment config that fails to parse/build is a hard error:
        # degrading to the all-localhost default would hide a broken deployment.
        raise PdConfigError(f"PD 部署配置无法解析（{config_file}）：{e}") from e
