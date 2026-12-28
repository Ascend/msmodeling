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

import copy
import functools
import inspect
from typing import Callable, Optional

import torch

from .. import config, ops  # noqa: F401
from ..model_config import MtpConfig
from .sampler import Sampler, SamplingMetadata, select_lm_head_hidden_states
from .utils import ModelWrapperBase


def _split_mtp_output(output):
    if not isinstance(output, tuple):
        return output, None
    # Only the (hidden_states, topk_indices) contract carries routing indices.
    indices = output[1] if len(output) == 2 else None
    if not isinstance(indices, torch.Tensor) or indices.dtype not in (torch.int32, torch.int64):
        indices = None
    return output[0], indices


class MultiTokenPredictorLayer(torch.nn.Module):
    captures_topk = True

    def __init__(self, hf_config, mtp_block: torch.nn.Module):
        super().__init__()
        self.emb_norm = torch.nn.RMSNorm(hf_config.hidden_size, eps=hf_config.rms_norm_eps)
        self.hidden_norm = torch.nn.RMSNorm(hf_config.hidden_size, eps=hf_config.rms_norm_eps)
        self.linear_proj = torch.nn.Linear(hf_config.hidden_size * 2, hf_config.hidden_size, bias=False)
        self.mtp_block = mtp_block

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        position_embeddings: Optional[torch.Tensor] = None,
        mtp_input_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        del mtp_input_ids
        inputs_embeds = self.emb_norm(inputs_embeds)
        previous_hidden_states = self.hidden_norm(previous_hidden_states)

        hidden_states = self.linear_proj(torch.cat([inputs_embeds, previous_hidden_states], dim=-1))

        capture_mtp_topk = kwargs.pop("_capture_mtp_topk", False)
        block_output = self.mtp_block(
            hidden_states,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states, indices = _split_mtp_output(block_output)
        return (hidden_states, indices) if capture_mtp_topk else hidden_states


class BailingV3MultiTokenPredictorLayer(torch.nn.Module):
    captures_topk = True

    def __init__(self, hf_config, mtp_block: torch.nn.Module):
        super().__init__()
        del hf_config
        self.mtp_block = mtp_block

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        position_embeddings: Optional[torch.Tensor] = None,
        mtp_input_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        del mtp_input_ids
        capture_mtp_topk = kwargs.pop("_capture_mtp_topk", False)
        hidden_states = self.mtp_block(
            inputs_embeds,
            previous_hidden_states,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states, indices = _split_mtp_output(hidden_states)
        return (hidden_states, indices) if capture_mtp_topk else hidden_states


class HcStreamMultiTokenPredictorLayer(MultiTokenPredictorLayer):
    """MTP layer for HC models whose decoder blocks own their HC sublayers.

    GLM-5.3's decoder layers stream ``[B,S,Hc,D]`` through the block and
    manage the hyper-connection pre/post mixing internally (attn_hc/ffn_hc),
    exactly like the main model: expand the projected hidden state at
    entry (pure view expand, mirroring Glm5NextTextModel.forward) and
    reduce with the parameter-free ``mhc_head`` op before lm_head.
    """

    def __init__(self, hf_config, mtp_block: torch.nn.Module):
        super().__init__(hf_config, mtp_block)
        attn_hc = getattr(mtp_block, "attn_hc", None)
        ffn_hc = getattr(mtp_block, "ffn_hc", None)
        # Same source chain as _resolve_mtp_layer_cls so the routed
        # layer never disagrees with the mult it was selected with:
        # block HC submodules first, then the block itself, then the
        # HF config fallback.
        hc_mult = (
            getattr(attn_hc, "hc_mult", None)
            or getattr(ffn_hc, "hc_mult", None)
            or getattr(mtp_block, "hc_mult", None)
            or getattr(hf_config, "hc_mult", 1)
        )
        self.hc_mult = int(hc_mult or 1)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        position_embeddings: Optional[torch.Tensor] = None,
        mtp_input_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        del mtp_input_ids
        # PCP: the prefill step leaves the gathered global rows behind, while the
        # next speculative step continues from the single last token per request.
        # Trim before the concat so both inputs share the 1-token domain.
        pcp_group = getattr(self, "tensor_cast_pcp_group", None)
        attention_meta = kwargs.get("attention_meta")
        pcp_active = (
            pcp_group is not None
            and pcp_group.world_size > 1
            and attention_meta is not None
            and getattr(attention_meta, "pcp_restore_idx", None) is not None
        )
        if pcp_active and kwargs.get("spec_step_idx") not in (None, 0):
            inputs_embeds = inputs_embeds[:, -1:, :]
            previous_hidden_states = previous_hidden_states[:, -1:, :]
        inputs_embeds = self.emb_norm(inputs_embeds)
        previous_hidden_states = self.hidden_norm(previous_hidden_states)

        hidden_states = self.linear_proj(torch.cat([inputs_embeds, previous_hidden_states], dim=-1))

        # PCP token domain of the MTP block: its prefill step runs on the
        # gathered global rows (one all-gather for the whole block), while the
        # later speculative steps run on the single replicated token. Without
        # this the block would hand an already-global row set to layers that
        # gather again (7680 -> 61440).
        pcp_group = getattr(self, "tensor_cast_pcp_group", None)
        attention_meta = kwargs.get("attention_meta")
        if (
            pcp_group is not None
            and pcp_group.world_size > 1
            and attention_meta is not None
            and getattr(attention_meta, "pcp_restore_idx", None) is not None
        ):
            spec_step_idx = kwargs.get("spec_step_idx")
            if spec_step_idx == 0:
                # Build the MTP attention/KV on the gathered prompt: the block
                # owns the global rows from here on, so its sublayers must see
                # global query lengths and no PCP restore permutation.
                local_tokens = int(hidden_states.shape[1])
                hidden_states = pcp_group.all_gather(hidden_states, dim=1)
                # Measured MTP prefill also gathers one int32 metadata row per
                # local token before the block starts.
                pcp_group.all_gather(hidden_states.new_empty((local_tokens,), dtype=torch.int32), dim=0)
                global_query_lens = attention_meta.pcp_global_query_lens
                global_seq_lens = attention_meta.pcp_global_seq_lens
                global_meta = copy.copy(attention_meta)
                global_meta.query_lens = global_query_lens
                global_meta.seq_lens = global_seq_lens
                global_meta.query_lens_values = global_query_lens.tolist()
                global_meta.seq_lens_values = global_seq_lens.tolist()
                global_meta.query_start_loc = torch.cat(
                    (
                        torch.zeros(1, dtype=torch.long, device=global_query_lens.device),
                        torch.cumsum(global_query_lens, dim=0),
                    )
                )
                global_meta.pcp_restore_idx = None
                kwargs["attention_meta"] = global_meta
            elif spec_step_idx is not None:
                # Later speculative steps continue from one token per request.
                hidden_states = hidden_states[:, -1:, :]
                decode_meta = copy.copy(attention_meta)
                decode_meta.query_lens = torch.ones(1, dtype=torch.long)
                decode_meta.seq_lens = attention_meta.pcp_global_seq_lens[:1]
                decode_meta.query_lens_values = [1]
                decode_meta.seq_lens_values = decode_meta.seq_lens.tolist()
                decode_meta.query_start_loc = torch.tensor([0, 1], dtype=torch.long)
                decode_meta.is_decode_values = [True]
                decode_meta.start_pos = int(decode_meta.seq_lens_values[0]) - 1
                decode_meta.pcp_restore_idx = None
                kwargs["attention_meta"] = decode_meta

        if self.hc_mult > 1:
            hidden_states = hidden_states.unsqueeze(2).expand(-1, -1, self.hc_mult, -1).contiguous()

        capture_mtp_topk = kwargs.pop("_capture_mtp_topk", False)
        hidden_states = self.mtp_block(
            hidden_states,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states, indices = _split_mtp_output(hidden_states)
        if self.hc_mult > 1:
            hidden_states = torch.ops.tensor_cast.mhc_head(hidden_states)

        return (hidden_states, indices) if capture_mtp_topk else hidden_states


class Qwen4ExpMultiTokenPredictorLayer(MultiTokenPredictorLayer):
    """MTP layer for qwen4_exp flattened hyper-connection streams.

    The qwen4_exp decoder block consumes ``[B, S, hc_count * D]`` flattened
    stream bundles: the main model expands embeddings with
    ``inputs_embeds.repeat(1, 1, hc_count)`` and reduces the final bundle with
    a dedicated ``hyper_connection_mixer`` (a
    ``Qwen4ExpTextGatedResidual(use_combine=False)``). Each simulated MTP
    layer owns an equivalent mixer so the block output matches the lm_head /
    next-iteration ``previous_hidden_states`` shape ``[B, S, D]``.
    """

    def __init__(self, hf_config, mtp_block: torch.nn.Module):
        super().__init__(hf_config, mtp_block)
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
            Qwen4ExpTextGatedResidual,
        )

        self.hc_count = int(hf_config.hc_count)
        self.hc_mixer = Qwen4ExpTextGatedResidual(hf_config, use_combine=False)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        position_embeddings: Optional[torch.Tensor] = None,
        mtp_input_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        del mtp_input_ids
        inputs_embeds = self.emb_norm(inputs_embeds)
        previous_hidden_states = self.hidden_norm(previous_hidden_states)

        hidden_states = self.linear_proj(torch.cat([inputs_embeds, previous_hidden_states], dim=-1))

        # HC-expand [B, S, D] -> [B, S, hc_count * D], matching the main
        # model's stream initialization (Qwen4ExpTextModel.forward).
        hidden_states = hidden_states.repeat(1, 1, self.hc_count)

        capture_mtp_topk = kwargs.pop("_capture_mtp_topk", False)
        hidden_states = self.mtp_block(
            hidden_states,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states, indices = _split_mtp_output(hidden_states)

        # Reduce the stream bundle back to [B, S, D].
        hidden_states = self.hc_mixer(hidden_states)
        return (hidden_states, indices) if capture_mtp_topk else hidden_states


def _resolve_mtp_layer_cls(hf_config, mtp_block):
    """Select the appropriate MTP layer class based on HC (Hyper-Connection) config.

    V4 models have hc_mult > 1 and require HyperConnectedMultiTokenPredictorLayer
    to expand [B,S,D] -> [B,S,Hc,D] before the MTP block and reduce after.
    Blocks that own their hyper-connection sublayers (e.g. GLM-5.3's
    Glm5NextTextDecoderLayer with attn_hc/ffn_hc) stream [B,S,Hc,D]
    through the block, so they use HcStreamMultiTokenPredictorLayer:
    same expand at entry, parameter-free mhc_head reduction at exit.
    qwen4_exp blocks carry flattened HC streams (hc_count > 1) and require
    Qwen4ExpMultiTokenPredictorLayer for the same bridging.
    V3/V3.2 models use the base MultiTokenPredictorLayer.
    """
    # Remote-code model classes are loaded from a dynamic module, so matching
    # the stable class name avoids importing a vendor-specific implementation.
    if type(mtp_block).__name__ == "BailingMoeV3MTPLayer":
        return BailingV3MultiTokenPredictorLayer

    # Same source chain as HcStreamMultiTokenPredictorLayer.__init__
    # (attn_hc -> ffn_hc -> block -> config): a model may declare the
    # multiplier only on its HC submodules, and the routed layer must
    # never disagree with the mult it was selected with (PR !1000 review).
    attn_hc = getattr(mtp_block, "attn_hc", None)
    ffn_hc = getattr(mtp_block, "ffn_hc", None)
    hc_mult = int(
        getattr(attn_hc, "hc_mult", None)
        or getattr(ffn_hc, "hc_mult", None)
        or getattr(mtp_block, "hc_mult", None)
        or getattr(hf_config, "hc_mult", 1)
        or 1
    )
    if hc_mult > 1:
        block_owns_hc = isinstance(attn_hc, torch.nn.Module) or isinstance(ffn_hc, torch.nn.Module)
        if block_owns_hc:
            return HcStreamMultiTokenPredictorLayer
        # Import here to avoid circular dependency at module level.
        from .deepseek_v4 import HyperConnectedMultiTokenPredictorLayer

        return HyperConnectedMultiTokenPredictorLayer

    qwen4_hc_count = getattr(getattr(mtp_block, "attn_hyper_connection", None), "hc_count", None)
    if qwen4_hc_count is not None and int(qwen4_hc_count) > 1:
        return Qwen4ExpMultiTokenPredictorLayer
    return MultiTokenPredictorLayer


def _rotary_emb_accepts_dtype(rotary_emb: torch.nn.Module) -> bool:
    try:
        signature = inspect.signature(rotary_emb.forward)
    except (TypeError, ValueError):
        return False
    return "dtype" in signature.parameters


def _build_position_embeddings(
    rotary_emb: torch.nn.Module,
    accepts_dtype: bool,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
):
    if accepts_dtype:
        return rotary_emb(hidden_states, position_ids, hidden_states.dtype)
    return rotary_emb(hidden_states, position_ids)


def _find_text_rotary_emb(module: torch.nn.Module):
    fallback = None
    for name, submodule in module.named_modules():
        if name.endswith(".rotary_emb"):
            if "language_model" in name or name.startswith("model."):
                return submodule
            if fallback is None:
                fallback = submodule
    return fallback


def _shift_and_update_inputs_embeds(
    inputs_embeds: torch.Tensor,
    query_start_loc: Optional[torch.Tensor],
    update_embeds: torch.Tensor,
) -> torch.Tensor:
    if inputs_embeds.is_meta:
        return torch.empty_like(inputs_embeds)

    new_inputs_embeds = inputs_embeds.clone()
    flat_update_embeds = update_embeds.reshape(-1, inputs_embeds.size(-1)).to(inputs_embeds.device)

    if query_start_loc is None:
        if inputs_embeds.ndim == 2:
            new_inputs_embeds[:-1] = inputs_embeds[1:]
            new_inputs_embeds[-1] = flat_update_embeds[0]
            return new_inputs_embeds
        new_inputs_embeds[..., :-1, :] = inputs_embeds[..., 1:, :]
        new_inputs_embeds[..., -1, :] = flat_update_embeds.reshape(new_inputs_embeds[..., -1, :].shape)
        return new_inputs_embeds

    flat_inputs_embeds = inputs_embeds.reshape(-1, inputs_embeds.size(-1))
    flat_new_inputs_embeds = new_inputs_embeds.reshape(-1, inputs_embeds.size(-1))
    starts = query_start_loc.to(device="cpu", dtype=torch.long).tolist()
    for request_idx, (start, end) in enumerate(zip(starts[:-1], starts[1:])):
        if end <= start:
            continue
        if end - start > 1:
            flat_new_inputs_embeds[start : end - 1] = flat_inputs_embeds[start + 1 : end]
        flat_new_inputs_embeds[end - 1] = flat_update_embeds[request_idx]
    return new_inputs_embeds


class MultiTokenPredictor(torch.nn.Module):
    def __init__(
        self,
        hf_config,
        num_mtp_layers,
        mtp_block_creator: Callable[[int], torch.nn.Module],
    ):
        super().__init__()
        self.mtp_start_layer_idx = hf_config.num_hidden_layers
        self.num_mtp_layers = num_mtp_layers
        # First block determines whether HC layers are needed; all subsequent
        # blocks share the same model family so the same choice applies to all.
        first_block = mtp_block_creator(self.mtp_start_layer_idx)
        layer_cls = _resolve_mtp_layer_cls(hf_config, first_block)
        self.layers = torch.nn.ModuleList(
            [
                layer_cls(
                    hf_config,
                    mtp_block_creator(idx),
                )
                for idx in range(
                    self.mtp_start_layer_idx,
                    self.mtp_start_layer_idx + self.num_mtp_layers,
                )
            ]
        )
        self.embed_tokens = torch.nn.Embedding(
            hf_config.vocab_size,
            hf_config.hidden_size,
        )
        # TODO(jgong5): lm_head should share the weights with the main model and among MTP layers.
        #               Otherwise, the memory consumption would be higher.
        self.lm_head = torch.nn.Linear(hf_config.hidden_size, hf_config.vocab_size, bias=False)
        self._shared_lm_head = None

    def bind_shared_lm_head(self, lm_head: torch.nn.Module) -> None:
        """Use the target LM head without counting a second vocab projection."""
        if "lm_head" in self._modules:
            del self._modules["lm_head"]
        # Keep the reference unregistered: the target already owns and accounts
        # for this module under its own model path.
        object.__setattr__(self, "_shared_lm_head", lm_head)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: Optional[torch.Tensor] = None,
        position_embeddings: Optional[torch.Tensor] = None,
        spec_step_idx: int = 0,
        *,
        capture_topk_indices: bool = False,
        physical_layer_idx: Optional[int] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        layer_idx = spec_step_idx if physical_layer_idx is None else physical_layer_idx
        layer = self.layers[layer_idx]
        capture = capture_topk_indices and getattr(layer, "captures_topk", False)
        if capture:
            kwargs["_capture_mtp_topk"] = True
        layer_output = layer(
            inputs_embeds,
            positions,
            previous_hidden_states,
            position_embeddings=position_embeddings,
            mtp_input_ids=input_ids,
            # The PCP token domain differs per speculative step; the decoder
            # block selects its gather/slice behaviour from this index.
            spec_step_idx=spec_step_idx,
            **kwargs,
        )
        if capture:
            intermediate_hidden_states, topk_indices = layer_output
        else:
            intermediate_hidden_states = layer_output[0] if isinstance(layer_output, tuple) else layer_output
            topk_indices = None
        sampling_metadata: Optional[SamplingMetadata] = kwargs.get("sampling_metadata")
        assert sampling_metadata is not None, "No sampling metadata given for MTP"
        hidden_states = select_lm_head_hidden_states(intermediate_hidden_states, sampling_metadata, mode="proposal")
        lm_head = self._shared_lm_head if self._shared_lm_head is not None else self.lm_head
        hidden_states = lm_head(hidden_states)
        if capture_topk_indices:
            return hidden_states, intermediate_hidden_states, topk_indices
        return hidden_states, intermediate_hidden_states


class MtpWrapper(ModelWrapperBase):
    """For TensorCast only, simulate the MTP computation"""

    def __init__(self, mtp_config: MtpConfig, hf_config, model: torch.nn.Module):
        super().__init__(model)
        self.mtp_config = mtp_config
        self.hf_config = hf_config
        mtp_block_cls = self.get_mtp_block_cls()
        assert mtp_block_cls is not None, (
            f"unable to find mtp block class {self.mtp_config.mtp_block_module_name} in {self._inner}"
        )
        self.mtp = MultiTokenPredictor(
            hf_config,
            self.mtp_config.num_mtp_layers,
            functools.partial(mtp_block_cls, self.hf_config),
        )
        self.sampler = Sampler()
        self.rotary_emb = self.get_rotary_emb()
        # GLM5Next text attention uses NoPE; its patched decoder supplies the
        # zero-width position tensors needed by TensorCast's MLA path.
        uses_nope = (
            getattr(hf_config, "model_type", None) == "glm5_next_text"
            and getattr(hf_config, "qk_rope_head_dim", None) == 0
        )
        if self.rotary_emb is None and not uses_nope:
            raise ValueError(f"Unable to find rotary embedding module from {model}")
        self._rotary_emb_accepts_dtype = self.rotary_emb is not None and _rotary_emb_accepts_dtype(self.rotary_emb)

    def bind_shared_lm_head(self) -> None:
        """Bind to the final, transformed target head used by the main model."""
        from .dflash import resolve_target_embed_and_lm_head

        _, target_lm_head = resolve_target_embed_and_lm_head(self._inner)
        self.mtp.bind_shared_lm_head(target_lm_head)

    def bind_shared_lm_head_if_needed(self) -> None:
        """Bind the shared target LM head only when the profile requests it."""
        if self.mtp_config.share_target_lm_head:
            self.bind_shared_lm_head()

    def get_mtp_block_cls(self):
        for _, module in self._inner.named_modules():
            if type(module).__name__ == self.mtp_config.mtp_block_module_name:
                return type(module)
        return None

    def get_rotary_emb(self):
        return _find_text_rotary_emb(self._inner)

    def _draft_step_rows(self, kwargs):
        """Return the row indices a draft step actually consumes.

        vLLM's MTP draft pass processes exactly one new token per request: the
        target pass verifies the whole spec window, then each draft step only
        consumes the token proposed by the previous step. TensorCast replayed
        the draft block over all ``batch * query_len`` verify rows, overstating
        every draft-layer token count by ``query_len`` (6x with five speculative
        tokens).
        """
        if not config.performance_model.is_mtp_draft_single_token(getattr(self.hf_config, "model_type", None)):
            return None
        meta = kwargs.get("attention_meta")
        if meta is None or getattr(meta, "query_lens", None) is None:
            return None
        # A one-token decode batch already matches the draft step; nothing to do.
        # Prefer the materialized python values to avoid a device sync in compile.
        query_lens_values = getattr(meta, "query_lens_values", None)
        if query_lens_values is not None and max(int(value) for value in query_lens_values) <= 1:
            return None
        # Draft steps only exist for decode/spec-verify batches.
        is_decode_values = getattr(meta, "is_decode_values", None)
        if is_decode_values is not None and not all(is_decode_values):
            return None
        # Derive the token layout from the attention metadata itself: the last
        # row of each request is ``cumsum(query_lens) - 1``. Sampler metadata may
        # be per-request rather than per-token, so it cannot supply these rows.
        query_lens = meta.query_lens.to(torch.long).reshape(-1)
        if int(query_lens.numel()) == 0:
            return None
        return torch.cumsum(query_lens, dim=0) - 1

    @staticmethod
    def _select_draft_rows(tensor, rows):
        """Select ``rows`` along the token axis of a draft-step input.

        Token tensors arrive as ``[T]``, ``[B, S]``, ``[B, S, H]`` or the mHC
        layout ``[B, S, mult, H]``; the token axis is the flattened ``B * S``
        prefix and every trailing dimension (hidden, HC multiplicity) survives.
        A packed ``[1, B*S, ...]`` layout becomes ``[1, B, ...]`` while an
        explicit ``[B, S, ...]`` batch becomes ``[B, 1, ...]``. Tensors that
        already carry one row per request are returned unchanged so later draft
        steps do not index them again.
        """
        if tensor is None:
            return None
        rows = rows.to(device=tensor.device)
        if tensor.ndim <= 1:
            return tensor.index_select(0, rows)
        rest = tensor.shape[2:]
        flat = tensor.reshape(-1, *rest)
        if int(flat.shape[0]) == int(rows.numel()):
            return tensor
        selected = flat.index_select(0, rows)
        return selected.reshape(tensor.shape[0], -1, *rest)

    def _build_draft_sampling_metadata(self, sampling_metadata, rows):
        """Clone sampling metadata as a one-row-per-request draft proposal.

        Draft steps feed one token per request to the LM head and sampler, so
        the verify-window indices and spec-decode metadata must not leak into
        the proposal pass. A plain one-token-per-request query layout keeps
        ``select_lm_head_hidden_states`` and the sampler aligned with the
        selected draft rows.
        """
        batch = int(rows.numel())
        source = getattr(sampling_metadata, "query_start_loc", None)
        device = source.device if source is not None else rows.device
        dtype = source.dtype if source is not None else torch.long
        draft_sampling = copy.copy(sampling_metadata)
        draft_sampling.query_start_loc = torch.arange(0, batch + 1, dtype=dtype, device=device)
        draft_sampling.selected_token_indices = None
        draft_sampling.spec_decode_metadata = None
        return draft_sampling

    def _build_draft_metadata(self, meta, rows, step_idx: int = 1):
        """Clone attention metadata for draft step ``step_idx`` (one token/request).

        Later draft steps advance each sequence by one more token relative to the
        target verify window, so ``seq_lens`` grows by ``step_idx`` and
        ``max_total_seq_len`` is refreshed. The rewritten start position follows
        ``seq_lens - query_lens`` per request and becomes ``None`` when requests
        do not share a start position.
        """
        draft_meta = copy.copy(meta)
        draft_step = int(step_idx)
        batch = int(rows.numel())
        device = meta.query_start_loc.device
        draft_meta.query_lens = torch.ones(batch, dtype=meta.query_lens.dtype, device=device)
        draft_meta.query_lens_values = [1] * batch
        draft_meta.query_start_loc = torch.arange(0, batch + 1, dtype=meta.query_start_loc.dtype, device=device)
        draft_meta.is_decode_values = [True] * batch
        seq_lens_values = None
        if meta.seq_lens is not None:
            source_seq_lens = meta.seq_lens_values or meta.seq_lens.tolist()
            seq_lens_values = [int(value) + draft_step for value in source_seq_lens]
            draft_meta.seq_lens = meta.seq_lens + draft_step
            draft_meta.seq_lens_values = seq_lens_values
            draft_meta.max_total_seq_len = max(seq_lens_values)
        if seq_lens_values is not None:
            start_positions = [
                seq_len - query_len
                for seq_len, query_len in zip(seq_lens_values, draft_meta.query_lens_values, strict=True)
            ]
            draft_meta.start_pos = start_positions[0] if len(set(start_positions)) == 1 else None
        if meta.slot_mapping is not None:
            slot_mapping = meta.slot_mapping.reshape(-1)
            draft_meta.slot_mapping = slot_mapping.index_select(0, rows.to(slot_mapping.device))
        return draft_meta

    def _run_proposal(self, i, input_ids, position_ids, hidden_states, inputs_embeds, position_embeddings, kwargs):
        if i >= self.mtp.num_mtp_layers:
            kwargs["physical_layer_idx"] = i % self.mtp.num_mtp_layers
        return self.mtp.forward(
            input_ids,
            position_ids,
            hidden_states,
            inputs_embeds,
            position_embeddings=position_embeddings,
            spec_step_idx=i,
            **kwargs,
        )

    def _proposal_runner(self, attention_meta):
        return self._run_proposal

    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        inputs_embeds: Optional[torch.Tensor] = None,
        **kwargs: object,  # NOTE: extra args should be torch.compile compatible
    ) -> torch.Tensor:
        sampling_metadata: Optional[SamplingMetadata] = kwargs.get("sampling_metadata")
        assert sampling_metadata is not None, "No sampling metadata given for MTP"
        target_input_ids = None if inputs_embeds is not None else input_ids
        mtp_inputs_embeds = inputs_embeds
        logits, hidden_states = self._inner(
            target_input_ids,
            position_ids,
            inputs_embeds,
            output_intermediate_hidden_states=True,
            **kwargs,
        )
        next_tokens = self.sampler(logits, sampling_metadata)
        num_speculative_tokens = self.mtp_config.speculative_token_count
        run_proposal = self._proposal_runner(kwargs.get("attention_meta"))
        # The first target-model pass returns target tokens plus one bonus token per request.
        # This model assumes every speculative token is accepted and feeds the last returned token forward.
        output = torch.empty(
            [next_tokens.size(0), num_speculative_tokens + 1],
            dtype=torch.long,
            device=next_tokens.device,
        )
        output[:, 0] = next_tokens[:, -1]
        position_embeddings = None
        if self.rotary_emb is not None:
            position_embeddings = _build_position_embeddings(
                self.rotary_emb,
                self._rotary_emb_accepts_dtype,
                hidden_states,
                position_ids,
            )
        for i in range(num_speculative_tokens):
            if input_ids is not None:
                input_ids = torch.ops.tensor_cast.shift_and_update_input_ids(
                    input_ids, sampling_metadata.query_start_loc, next_tokens
                )
            if mtp_inputs_embeds is not None:
                update_embeds = self.mtp.embed_tokens(next_tokens[:, -1])
                mtp_inputs_embeds = _shift_and_update_inputs_embeds(
                    mtp_inputs_embeds,
                    sampling_metadata.query_start_loc,
                    update_embeds,
                )
            mtp_kwargs = dict(kwargs)
            # The first draft block runs on the target's full verify window: the
            # MTP head is applied to every row of the target pass and the sampler
            # keeps the last column per request. Later draft blocks only see the
            # token proposed by the previous step (one per request).
            draft_rows = None if i == 0 else self._draft_step_rows(kwargs)
            if draft_rows is None:
                step_input_ids = input_ids
                step_position_ids = position_ids
                step_hidden_states = hidden_states
                step_inputs_embeds = mtp_inputs_embeds
                step_position_embeddings = position_embeddings
            else:
                # One new token per request: the remaining verify rows are
                # target-side speculation that the draft block never touches.
                step_input_ids = self._select_draft_rows(input_ids, draft_rows)
                step_position_ids = self._select_draft_rows(position_ids, draft_rows)
                step_hidden_states = self._select_draft_rows(hidden_states, draft_rows)
                step_inputs_embeds = self._select_draft_rows(mtp_inputs_embeds, draft_rows)
                step_position_embeddings = position_embeddings
                if self.rotary_emb is not None:
                    step_position_embeddings = _build_position_embeddings(
                        self.rotary_emb,
                        self._rotary_emb_accepts_dtype,
                        step_hidden_states,
                        step_position_ids,
                    )
                mtp_kwargs["attention_meta"] = self._build_draft_metadata(
                    kwargs["attention_meta"], draft_rows, step_idx=i
                )
                mtp_kwargs["sampling_metadata"] = self._build_draft_sampling_metadata(sampling_metadata, draft_rows)

            logits, hidden_states = run_proposal(
                i,
                step_input_ids,
                step_position_ids,
                step_hidden_states,
                step_inputs_embeds,
                step_position_embeddings,
                mtp_kwargs,
            )
            next_tokens = self.sampler(logits, mtp_kwargs["sampling_metadata"], mode="proposal")
            output[:, i + 1] = next_tokens[:, -1]
        return output
