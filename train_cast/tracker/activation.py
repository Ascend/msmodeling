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

"""Saved-tensor (activation) accounting via autograd hooks.

The autograd saved-tensor set is the bulk of training activations: pack is
called when a tensor is saved for backward, unpack when it is consumed during
backward. The peak of the live saved set approximates the activation
watermark that the backward pass relies on.
"""

from __future__ import annotations

import contextlib
import weakref
from dataclasses import dataclass

from torch.autograd.graph import saved_tensors_hooks

from .fake_mode import TrackingMode


@dataclass
class SavedTensorEvent:
    """One save-for-backward event."""

    size_bytes: int
    phase: str


class ActivationAccountant:
    """Track the autograd saved-tensor set of a training step.

    P1.2: saved handles join the mode's *storage identity registry* instead
    of injecting a parallel accounting world.

    * A storage already tracked by the mode (its aten block is billed) never
      gets a second block on save: the packed handle registers as an owner
      of the same storage, so a 4 MiB tensor saved for backward stays a
      single 4 MiB block (the previous pack injected a storage-capacity copy
      on top of the aten block and peaked at 8 MiB).
    * A storage created outside the mode keeps the P0 injection semantics
      (one ``activation.saved`` block per storage capacity) and that block
      registers in the same registry, so its release follows the handle too.
    * ``unpack`` is a READ, never a release: with ``backward(retain_graph=True)``
      the first backward reads the saved tensors while the packed handles
      stay alive; the saved owner is only released when autograd drops the
      handle (second plain backward, or the graph itself being discarded).
      Each pack returns a detached alias of the same storage -- the handle
      payload -- so the release hook fires on handle gc without autograd
      reference cycles.
    * Build-phase storages are never injected or owned: the static shard
      ledger owns build material and a saved build weight must not
      re-introduce full parameters into the dynamic view.

    The accountant keeps its own logical metrics (live/peak/unpacked bytes,
    pack events) separate from the physical block accounting: they measure
    the autograd saved set, not the device watermark.
    """

    INJECT_MIN_BYTES = 2**20

    def __init__(self, mode):
        self.mode = mode
        self.saved_events: list[SavedTensorEvent] = []
        self.current_saved_bytes = 0
        self.peak_saved_bytes = 0
        self.unpacked_bytes = 0
        self.unpack_count = 0
        self.build_saved_skipped = 0
        self.untracked_skipped_bytes = 0

    @staticmethod
    def _release_logical(acc_ref, size_bytes) -> None:
        """Finalizer: a packed handle left; out-bill its LOGICAL volume.

        The logical saved metrics follow the HANDLE lifecycle (bill at
        pack, un-bill at handle release) -- unpack is a read and never
        un-bills, so retain_graph's second backward cannot drive the
        metric negative (codex review R3).
        """
        acc = acc_ref()
        if acc is not None:
            acc.current_saved_bytes -= size_bytes

    def _arm_handle_lifecycle(self, tensor, entry, token, size_bytes):
        """Return the handle payload with its lifecycle armed.

        The payload is a detached same-storage alias (no autograd cycles);
        its release fires BOTH the logical un-billing (always) and, when a
        physical owner token was issued, the storage's owner release.
        """
        keep = tensor.detach()  # same storage, no autograd reference cycle
        if entry is not None and token is not None:
            weakref.finalize(
                keep,
                TrackingMode._release_saved_owner,
                weakref.ref(self.mode),
                weakref.ref(entry),
                token,
            )
        weakref.finalize(
            keep,
            ActivationAccountant._release_logical,
            weakref.ref(self),
            size_bytes,
        )
        return keep

    def _storage_capacity(self, tensor) -> int:
        """Byte capacity of the tensor's storage (the view may be smaller)."""
        return int(tensor.untyped_storage().nbytes())

    def pack(self, tensor):
        """Hook: a tensor is saved for backward; register a handle owner."""
        size_bytes = tensor.numel() * tensor.element_size()
        self.current_saved_bytes += size_bytes
        self.peak_saved_bytes = max(self.peak_saved_bytes, self.current_saved_bytes)
        self.saved_events.append(SavedTensorEvent(size_bytes=size_bytes, phase=self.mode.phase))
        storage = tensor.untyped_storage()
        entry = self.mode._storage_registry.get(storage)
        if entry is not None and not entry.closed and entry.phase == "build":
            # build weights belong to the static shard ledger; never
            # re-introduce the excluded full parameters into the dynamic
            # view. The LOGICAL handle lifecycle still bills in/out.
            self.build_saved_skipped += 1
            return self._arm_handle_lifecycle(tensor, None, None, size_bytes)
        if entry is None or entry.closed:
            # mode-external origin (or the previous generation is fully
            # billed out): inject the storage capacity as one fresh block
            # (sub-MiB keeps the volume trims of the previous design).
            # A closed entry is never re-armed -- the re-pack starts a new
            # accounting cycle with a new alloc id (codex review R1).
            capacity = self._storage_capacity(tensor)
            if capacity < self.INJECT_MIN_BYTES:
                self.untracked_skipped_bytes += capacity
                return self._arm_handle_lifecycle(tensor, None, None, size_bytes)
            handle = self.mode.record_external_alloc("activation.saved", capacity)
            entry = self.mode.register_external_storage(storage, handle, capacity)
        elif not entry.external:
            # the storage already has its aten block billed; flag it out of
            # the workspace fold so two independently saved same-shape
            # storages never share a slot
            self.mode.mark_saved_storage(entry.event_id)
        # one independent saved-owner token per packed handle; unpack is a
        # read, the token is released with the handle itself
        token = next(self.mode._owner_tokens)
        entry.saved_tokens.add(token)
        entry.saved_ever = True
        return self._arm_handle_lifecycle(tensor, entry, token, size_bytes)

    def unpack(self, tensor):
        """Hook: a saved tensor is READ in backward; reads never release."""
        size_bytes = tensor.numel() * tensor.element_size()
        self.unpacked_bytes += size_bytes
        self.unpack_count += 1
        # reads never un-bill the logical metric and never release the
        # physical owner: the handle lives until autograd drops it
        # (retain_graph keeps handles across backward passes)
        return tensor


@contextlib.contextmanager
def activation_accounting(mode):
    """Install saved-tensor accounting hooks around a block of code."""
    accountant = ActivationAccountant(mode)
    with saved_tensors_hooks(accountant.pack, accountant.unpack):
        yield accountant
