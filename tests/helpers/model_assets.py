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

"""Vendored model asset paths under ``tests/assets/model_config/``."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODEL_CONFIG_ROOT = _REPO_ROOT / "assets" / "model_config"


@contextmanager
def isolated_hf_modules_cache(cache_dir: Path) -> Iterator[Path]:
    """Isolate a test's remote modules and restore their import roots on exit."""
    import transformers.dynamic_module_utils as dynamic_modules

    cache_dir = cache_dir.resolve()
    previous_cache = dynamic_modules.HF_MODULES_CACHE
    previous_path = list(sys.path)
    previous_modules = {
        name: module
        for name, module in tuple(sys.modules.items())
        if name == "transformers_modules" or name.startswith("transformers_modules.")
    }
    try:
        for name in previous_modules:
            del sys.modules[name]
        dynamic_modules.HF_MODULES_CACHE = str(cache_dir)
        dynamic_modules.init_hf_modules()
        # Existing cache roots must not win the import of the temporary package.
        sys.path.remove(str(cache_dir))
        sys.path.insert(0, str(cache_dir))
        importlib.invalidate_caches()
        yield cache_dir
    finally:
        for name in tuple(sys.modules):
            if name == "transformers_modules" or name.startswith("transformers_modules."):
                del sys.modules[name]
        sys.modules.update(previous_modules)
        sys.path[:] = previous_path
        dynamic_modules.HF_MODULES_CACHE = previous_cache
        importlib.invalidate_caches()


# Hub repo id -> directory name containing a vendored ``config.json``.
# Only Wave A models that already have fixtures and actually load configs.
_VENDORED_MODEL_CONFIG_DIRS: dict[str, str] = {
    "MiniMaxAI/MiniMax-M2": "minimax_m2",
    "MiniMaxAI/MiniMax-M2.7": "minimax_m2_7",
    "inclusionAI/Ling-3.0-flash-VL": "ling_3_0_flash_vl",
    "inclusionAI/Ling-1T": "ling_1t",
    "inclusionAI/Ling-2.6-flash": "ling_2_6_flash",
    "inclusionAI/Ling-flash-2.0": "ling_flash_2_0",
    "moonshotai/Kimi-K2-Thinking": "kimi_k2_thinking",
    "moonshotai/Kimi-K2.5": "kimi_k2_5",
    "moonshotai/Kimi-K3": "kimi_k3",
    "Qwen/Qwen2.5-7B": "qwen2_5_7b",
    "Qwen/Qwen3-0.6B": "qwen3_dense_0_6b",
    "Qwen/Qwen3-8B": "qwen3_dense_8b",
    "Qwen/Qwen3-30B-A3B": "qwen3_moe_30b_a3b",
    "Qwen/Qwen3-32B": "qwen3_dense_32b",
    "Qwen/Qwen3-235B-A22B": "qwen3_moe_235b_a22b",
    "Qwen/Qwen3-Next-80B-A3B-Instruct": "qwen3_next_80b_a3b",
    "Qwen/Qwen3-VL-8B-Instruct": "qwen3_vl_8b_instruct",
    "Qwen/Qwen3-VL-235B-A22B-Instruct": "qwen3_vl_moe_235b_a22b",
    "Qwen/Qwen3.5-27B": "qwen3_5_27b",
    "Qwen/Qwen3.5-397B-A17B": "qwen3_5_moe_397b_a17b",
    "XiaomiMiMo/MiMo-V2-Flash": "mimo_v2_flash",
    "deepseek-ai/DeepSeek-V3": "deepseek_v3",
    "deepseek-ai/DeepSeek-V3.1": "deepseekv3.1_remote",
    "deepseek-ai/DeepSeek-V3.2": "deepseek_v32",
    "deepseek-ai/DeepSeek-V4-Flash": "deepseek_v4_flash",
    "deepseek-ai/DeepSeek-V4.1-Flash": "deepseek_v41_flash",
    "stepfun-ai/Step-5-Preview": "step5_preview",
    "zai-org/GLM-4.1V-9B-Thinking": "glm4v_9b_thinking",
    "zai-org/GLM-4.5V": "glm4v_moe_4_5v",
    "zai-org/GLM-4.7": "glm4_7",
    "zai-org/GLM-5.1": "glm5_1",
    "zai-org/GLM-5.2": "glm5_2",
}

# Hub repo id -> directory name under tests/assets/model_config/.
_VENDORED_PREPROCESSOR_DIRS: dict[str, str] = {
    "Qwen/Qwen3-VL-8B-Instruct": "qwen3_vl_8b_instruct",
    "Qwen/Qwen3-VL-235B-A22B-Instruct": "qwen3_vl_moe_235b_a22b",
    "inclusionAI/Ling-3.0-flash-VL": "ling_3_0_flash_vl",
}


_offline_hub_remap_enabled = True


def set_offline_hub_remap(enabled: bool) -> None:
    """Allow ``@pytest.mark.network`` tests to keep the original Hub id."""
    global _offline_hub_remap_enabled
    _offline_hub_remap_enabled = enabled


def resolve_offline_model_id(model_id: str) -> str:
    """Rewrite a registered Hub id to its vendored config directory."""
    if not _offline_hub_remap_enabled:
        return model_id
    if model_id in _VENDORED_MODEL_CONFIG_DIRS:
        return vendored_model_config_path(model_id)
    return model_id


def wrap_load_config(load_config):
    """Rewrite registered Hub ids before ``AutoModelConfigLoader.load_config``."""

    def _load_config(self, model_id, *args, **kwargs):
        return load_config(self, resolve_offline_model_id(model_id), *args, **kwargs)

    return _load_config


def vendored_model_config_path(model_id: str) -> str:
    """Return a local config directory for a model used by an offline test."""
    try:
        dir_name = _VENDORED_MODEL_CONFIG_DIRS[model_id]
    except KeyError as exc:
        raise KeyError(f"No vendored model config registered for {model_id!r}") from exc
    config_dir = _MODEL_CONFIG_ROOT / dir_name
    if not (config_dir / "config.json").is_file():
        raise FileNotFoundError(f"Vendored config is missing for {model_id!r}: {config_dir}")
    return str(config_dir)


def vendored_preprocessor_config_path(model_id: str) -> Path | None:
    """Return a vendored ``preprocessor_config.json`` path for ``model_id``, if present."""
    dir_name = _VENDORED_PREPROCESSOR_DIRS.get(model_id)
    if dir_name is None:
        return None
    config_path = _MODEL_CONFIG_ROOT / dir_name / "preprocessor_config.json"
    return config_path if config_path.is_file() else None
