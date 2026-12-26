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

"""Local SSH executor compatibility layer for observability file transfers."""

import os
import shlex

from loguru import logger
from msremote import SshRemote as _BaseSshRemote


class SshRemote(_BaseSshRemote):
    """Add parent-directory creation and container-aware downloads to msremote."""

    def put(self, local_path, remote_path):
        parent = os.path.dirname(remote_path)
        if parent:
            command = f"mkdir -p {shlex.quote(parent)}"
            try:
                self.conn.run(command, hide=True, timeout=self._ssh_command_timeout)
            except Exception:
                self.conn.run(command, hide=True, timeout=self._ssh_command_timeout)
        super().put(local_path, remote_path)

    def get(self, remote_path: str, local_path: str) -> None:
        if not self.docker_container_id:
            super().get(remote_path, local_path)
            return

        uid, gid = self.conn.run("id -u; id -g", hide=True, timeout=self._ssh_command_timeout).stdout.split()
        staging_dir = self.conn.run(
            'mktemp -d "$HOME/.optix_download.XXXXXXXXXX"',
            hide=True,
            timeout=self._ssh_command_timeout,
        ).stdout.strip()
        host_path = f"{staging_dir}/payload"
        copy_cmd = (
            f"docker cp {shlex.quote(self.docker_container_id)}:{shlex.quote(remote_path)} {shlex.quote(host_path)}"
        )
        try:
            self.conn.run(self._build_sudo_cmd(copy_cmd), hide=True, timeout=self._ssh_command_timeout)
            self.conn.run(
                self._build_sudo_cmd(f"chown -R {uid}:{gid} {shlex.quote(host_path)}"),
                hide=True,
                timeout=self._ssh_command_timeout,
            )
            self.conn.get(host_path, local_path)
        finally:
            try:
                self.conn.run(
                    f"rm -rf {shlex.quote(staging_dir)}",
                    hide=True,
                    timeout=self._ssh_command_timeout,
                )
            except Exception as exc:
                logger.warning("Failed to clean up remote staging directory {}: {}", staging_dir, exc)

    @staticmethod
    def from_node(node, *args, **kwargs):
        remote = _BaseSshRemote.from_node(node, *args, **kwargs)
        if isinstance(remote, _BaseSshRemote):
            remote.__class__ = SshRemote
        return remote
