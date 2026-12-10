# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodeling is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared SSH user security rules for the vllm_pd plugin (Issue #676).

This module is intentionally dependency-free so both the config loader and the
remote executor can reuse the same policy and messages. Keeping the SECURITY.md
path and the "is the user set" rule in one place avoids the documentation-vs-code
drift that Issue #676 is about.
"""

from __future__ import annotations

# Repository-level security guidance referenced by the SSH user baseline (RFC #676).
SECURITY_GUIDE_PATH = "docs/zh/legal/SECURITY.md"


def ssh_user_is_set(value: object) -> bool:
    """Return True only for a non-blank string user name.

    Plain truthiness is not enough: ``"   "`` is truthy in Python but is not a
    usable SSH account, so every caller must use this helper instead of ``if user``.
    """
    return isinstance(value, str) and bool(value.strip())


def ssh_user_required_error(scope: str) -> str:
    """Actionable message for a missing/blank ``ssh_user`` in one config location."""
    return (
        f"配置项 ssh_user 缺失或为空（{scope}）：请显式填写用于远端登录的非 root 普通用户，"
        f'例如 ssh_user = "<your-user>"，并为该用户配置免密 SSH（插件仅支持免密/SSH agent）。'
        f"安全要求参见 {SECURITY_GUIDE_PATH} 的「运行用户建议」。"
        f"旧配置迁移：旧内联节点的 user_name 仍会自动映射为 ssh_user（会有弃用告警），"
        f"使用 [[cluster.hosts]] 的配置请为每个 host 补充 ssh_user。"
    )


def ssh_user_unset_error() -> str:
    """Actionable message used by the executor when it refuses to open a connection."""
    return (
        "SSH 用户名未配置：请为节点显式指定非 root 普通用户"
        "（[[cluster.hosts]].ssh_user 或节点 ssh_user/user_name），并配置免密登录；"
        f"参见 {SECURITY_GUIDE_PATH} 的「运行用户建议」。"
    )


def ssh_password_unsupported_error() -> str:
    """Actionable message used when a node carries an SSH ``password``.

    The plugin only supports passwordless SSH / SSH-agent. ms-remote's
    ``SshRemote.from_node`` would otherwise read ``password`` and silently enable
    password authentication, which also leaks the password into the remote command
    line via ``sudo -S``. Release must reject it before any connection is built.
    """
    return (
        "检测到 SSH 凭据字段 password：插件仅支持免密登录/SSH agent，不允许密码登录。"
        "请从配置中移除 password 并为节点配置免密登录；"
        f"参见 {SECURITY_GUIDE_PATH} 的「运行用户建议」。"
    )


# Known SSH credential keys rejected by the reference plugin (multihost_infer) and
# slated for unified rejection in #604. vllm_pd does not use them for authentication,
# but they are still archived with the config text and deployment.json, so the loader
# warns when they are present.
KNOWN_CREDENTIAL_KEYS = frozenset(
    {
        "password",
        "ssh_password",
        "private_key",
        "key_filename",
        "pkey",
        "passphrase",
    }
)


def credential_fields_warning(keys: set[str]) -> str:
    """Warn that credential-looking fields are ignored yet still persisted."""
    names = ", ".join(sorted(keys))
    return (
        f"检测到 SSH 凭据字段（{names}）：插件不会将其用于认证，"
        f"但这些字段不会被剔除，会随配置原文与运行归档 deployment.json 落盘；"
        f"请从配置中移除，字段拒绝/归档脱敏由 #604 统一处理。"
    )


def proxy_omitted_warning() -> str:
    """Warn that [vllm_pd.proxy] is absent and only a placeholder is used."""
    return (
        "未配置 [vllm_pd.proxy]，且 [[vllm_pd.nodes]] 中也没有 role = \"proxy\" 的节点："
        "将使用 localhost 占位 proxy（ssh_user 为空）。该占位仅用于结构兼容，"
        "执行层会拒绝建立连接；实际 PD 部署请显式配置 [vllm_pd.proxy] 与 ssh_user，"
        "或在扁平节点池中配置 role = \"proxy\" 节点。"
    )
