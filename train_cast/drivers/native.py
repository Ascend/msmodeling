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

"""Reference Qwen Dense text-training capture using FakeTensor on CPU."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from ..allocator.capacity import CapacityBudget, CapacitySim
from ..report import replay_device_view, serialize_device_view
from ..report.attribution import filter_events
from ..tracker import TrackingMode, activation_accounting
from .fsdp2 import FSDP2Semantics


def _load_qwen(config_path):
    try:
        from torchturbo.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
        from torchturbo.models.qwen3_5.model import TurboQwen3_5ForConditionalGeneration

        _ensure_ops_dispatcher()
    except ImportError as exc:
        raise RuntimeError("Qwen Dense training estimation requires the optional TorchTurbo source package.") from exc
    config = Qwen3_5Config.from_pretrained(config_path.parent, local_files_only=True)
    config._attn_implementation = "eager"
    config.text_config._attn_implementation = "eager"
    return config, TurboQwen3_5ForConditionalGeneration


def _ensure_ops_dispatcher():
    """Register TorchTurbo CPU fallbacks for the reference GDN kernels."""
    from torchturbo.ops.base import OpPolicy
    from torchturbo.ops.ops import get_or_create_ops
    from torchturbo.runtime import get_device_runtime

    from .qwen_ops_fallback import TorchCausalConv1d, TorchChunkGatedDeltaRule

    dispatcher = get_or_create_ops(device_runtime=get_device_runtime(), default_policy=OpPolicy.AUTO)
    for cls in (TorchCausalConv1d, TorchChunkGatedDeltaRule):
        spec = cls.op_spec()
        if spec.impl_name not in dispatcher._impl_classes:
            dispatcher._impl_classes[spec.impl_name] = cls
        dispatcher._unresolved_ops.pop(spec.op_name, None)


def _causal_eager_attention_patch():
    """Review minghang_c, !1274 (causal mask): TorchTurbo's
    ``eager_attention_forward`` applies the mask as an ADDITIVE bias and
    only when it is not None -- the reference step passed none, so every
    full-attention layer saw future tokens and the [B, H, T, T] masked
    score request never entered the capture.

    The patch injects a causal additive mask at the eager path itself
    (built INSIDE FakeTensorMode from the fake query, so the T x T mask
    never materializes on the CPU) and restores the original function on
    exit. The GDN layers do not route through this function.

    An ImportError degrades to a no-op: the unstubbed loader already
    refuses to run without TorchTurbo, so reaching the except branch
    means the loader was stubbed (the optional-dependency test doubles)
    and there is no eager path to patch.
    """
    try:
        from torchturbo.models.qwen3_5 import modeling_qwen3_5 as tt_modeling
    except ImportError:
        return lambda: None

    original = tt_modeling.eager_attention_forward

    def causal_eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        seq_len = query.shape[2]
        causal_mask = torch.zeros((1, 1, seq_len, seq_len), dtype=query.dtype)
        causal_mask = causal_mask.masked_fill(
            torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1),
            float("-inf"),
        )
        return original(module, query, key, value, causal_mask, scaling, dropout=dropout, **kwargs)

    tt_modeling.eager_attention_forward = causal_eager_attention_forward

    def _restore():
        tt_modeling.eager_attention_forward = original

    return _restore


def run_training_step(
    model_dir: str | Path,
    *,
    world_size: int,
    text_tokens: int,
    capacity_budget_bytes: int | None = None,
) -> dict:
    """Capture one single-microbatch CE reference step through backward on rank 0."""
    values = {"world_size": world_size, "text_tokens": text_tokens}
    if capacity_budget_bytes is not None:
        values["capacity_budget_bytes"] = capacity_budget_bytes
    for name, value in values.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    config_path = Path(model_dir) / "config.json"
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    if raw_config.get("model_type") != "qwen3_5":
        raise ValueError("The reference driver supports Qwen3.5 Dense configs (model_type=qwen3_5).")
    config, model_class = _load_qwen(config_path)
    if text_tokens > config.text_config.max_position_embeddings:
        raise ValueError("text_tokens exceeds max_position_embeddings in the model config")
    source_dtype = config.text_config.dtype or torch.bfloat16
    if source_dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        raise ValueError(f"Unsupported model source dtype: {source_dtype}")
    vocab_size = config.text_config.vocab_size

    mode = TrackingMode()
    mode.cache_enabled = False
    # review minghang_c, !1274 (compute dtype): the bare constructor leaves
    # every nn.Linear that does not specify a dtype on the PROCESS default
    # (lm_head came out FP32 under a BF16 config), while the FSDP2
    # all-gather accounting bills param_dtype bytes. Build the model with
    # the source dtype as the COMPUTE dtype and bill the all-gathered
    # parameters at the same itemsize, so one report never mixes
    # precisions; the resident sharded states keep the source dtype.
    compute_dtype = source_dtype
    fsdp = FSDP2Semantics(
        mode,
        world_size,
        param_dtype_bytes=compute_dtype.itemsize,
        source_dtype_bytes=source_dtype.itemsize,
    )
    restore_eager = _causal_eager_attention_patch()
    try:
        with torch.device("cpu"), mode:
            with mode.phase_as("build"):
                model = model_class._from_config(config, dtype=compute_dtype)
            ledger = fsdp.attach(model, seq_len=text_tokens)
            fsdp.begin_step()
            fsdp.begin_microbatch()
            with activation_accounting(mode) as accountant:
                input_ids = torch.full((1, text_tokens), 5, dtype=torch.long)
                with mode.phase_as("forward"):
                    position_ids = torch.arange(text_tokens, dtype=torch.long).unsqueeze(0)
                    output = model(input_ids=input_ids, position_ids=position_ids)
                    logits = output.logits
                labels = input_ids.clone()
                logits.register_hook(lambda _grad: fsdp.record_backward_unshard(fsdp.root_group))
                with mode.phase_as("loss"), mode.dispatch_as("ce_loss"):
                    loss = F.cross_entropy(logits.view(-1, vocab_size).float(), labels.view(-1))
                with mode.phase_as("backward"):
                    loss.backward()
                    fsdp.record_backward_reduce(fsdp.root_group)
            capture = mode.freeze_capture(accountant=accountant)
    finally:
        restore_eager()

    allocs, frees = filter_events(capture.alloc_events, capture.free_events)
    resident_groups = [
        (fsdp.group_param_bytes(index, world_size), fsdp.group_reached_optimizer_bytes(index, world_size))
        for index in range(len(ledger.groups))
    ]
    view = replay_device_view(
        allocs,
        frees,
        capture.capture_end_order,
        phase_boundaries=capture.phase_boundaries,
        per_group_bytes=resident_groups,
        extra_resident_bytes=fsdp.extra_resident_bytes(steady_state=True),
    )
    result = {
        "model_type": "qwen3_5",
        "world_size": world_size,
        "reference_rank": 0,
        "text_tokens": text_tokens,
        "logits_shape": tuple(logits.shape),
        "source_dtype": str(source_dtype),
        "accounting": {"objective": "ce_reference", "regime": "naive", "capture_scope": "after_backward"},
        "device_view": serialize_device_view(view),
    }
    if capacity_budget_bytes is not None:
        sim = CapacitySim(budget=CapacityBudget(total_bytes=capacity_budget_bytes))
        replay = sim.replay_with_capacity(
            view.section_allocs,
            view.section_frees,
            phase_boundaries=view.section_boundaries,
            capture_end_order=capture.capture_end_order,
        )
        result["capacity_replay"] = {"budget_bytes": capacity_budget_bytes, **asdict(replay)}
    return result
