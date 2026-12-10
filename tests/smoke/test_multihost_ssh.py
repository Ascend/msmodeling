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

"""Multihost cluster-config regressions; no cluster or plugin dependencies required.

SSH execution moved to the ``ms-remote`` package, so this file only keeps the
plugin-owned configuration checks. Executor-level SSH behaviour is covered by
ms-remote itself instead of re-testing a third-party internal here.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[2] / "contrib/optix/multihost_infer"


def _load_config():
    """Load the standalone cluster_config module without importing the package."""
    spec = importlib.util.spec_from_file_location(
        "multihost_cluster_config",
        PLUGIN_ROOT / "multihost_inference_optimization" / "cluster_config.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestMultihostConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = _load_config()

    def test_sample_config_has_no_credentials(self):
        config = self.config.Config.from_file(PLUGIN_ROOT / "multihost_inference_optimization/config.toml")
        self.assertTrue(config.workers)
        self.assertFalse(hasattr(config.workers[0], "password"))

    def test_credential_fields_are_rejected_without_echoing_values(self):
        for field in ("password", "ssh_password", "private_key", "key_filename", "pkey", "passphrase"):
            for value in ("", "legacy-auth-placeholder", "bGVnYWN5LWF1dGgtcGxhY2Vob2xkZXI="):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, "configure passwordless SSH") as caught:
                        self.config.NodeConfig.from_dict({"host": "worker", field: value})
                    self.assertIn(f"Remove {field};", str(caught.exception))
                    if value:
                        self.assertNotIn(value, str(caught.exception))

    def test_error_lists_only_configured_credentials_in_sorted_order(self):
        with self.assertRaises(ValueError) as caught:
            self.config.NodeConfig.from_dict({"host": "worker", "ssh_password": "", "key_filename": "", "password": ""})
        self.assertEqual(
            str(caught.exception),
            "SSH authentication fields are not supported in node configuration. "
            "Remove key_filename, password, ssh_password; "
            "configure passwordless SSH in the optimizer's runtime environment.",
        )

    def test_missing_ssh_user_is_rejected(self):
        # ssh_user no longer defaults to root: omitting it (or leaving it empty) must
        # fail instead of silently logging in as a privileged account.
        for node in ({"host": "worker"}, {"host": "worker", "ssh_user": ""}):
            with self.subTest(node=node):
                with self.assertRaisesRegex(ValueError, "missing 'ssh_user'"):
                    self.config.NodeConfig.from_dict(node)

    def test_legacy_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cluster.toml"
            path.write_text('[[vllm_mix.workers]]\nhost = "worker"\npassword = ""\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Remove password;"):
                self.config.Config.from_file(path)


if __name__ == "__main__":
    unittest.main()
