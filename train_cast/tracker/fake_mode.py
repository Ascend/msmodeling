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

"""TrackingMode: FakeTensorMode subclass with allocation accounting.

Mechanisms
----------
1. **Metadata passthrough**: ops whose arguments contain no FakeTensor run
   natively, so small real metadata tensors (``grid_thw``, ``cu_seqlens``,
   ``input_ids``) keep working through data-dependent control flow
   (``.tolist()`` / ``.item()``) and dynamic-shape ops (``repeat_interleave``
   with tensor repeats). Only large accounted tensors travel the fake path.
2. **Allocation accounting**: for every dispatched op, non-aliasing fake
   outputs are recorded as :class:`~train_cast.tracker.events.AllocEvent`;
   aliasing outputs (views, inplace returns) are recorded as
   :class:`~train_cast.tracker.events.ViewEvent` and never counted. Aliasing
   is decided from the op schema's alias annotations.
3. **Lifetime tracking**: each counted allocation registers a weakref
   finalizer on the tensor object; when the tensor dies, a FreeEvent is
   recorded. Tensors kept alive by autograd (saved tensors) therefore stay
   counted until they are actually released.

Known limitations (refined in the allocator-simulation pass)
------------------------------------------------------------
* ``reshape``-style ops that *may* copy are annotated as aliasing in the
  schema, so the copy case under-counts; the opposite holds for schemas
  without annotations that happen to alias. The allocator replay and an
  explicit alias plan (borrowing the in-repo ``MemoryTracker`` design) refine
  this later.
* A base tensor freed while a view still references it decrements early;
  block-level pooling in the allocator pass resolves this.
"""

from __future__ import annotations

import contextlib
import itertools
import weakref
from dataclasses import dataclass, field, replace

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from .events import AllocEvent, FreeEvent, PhaseBoundary, ViewEvent


def _contains_fake(value) -> bool:
    """Return True if any FakeTensor is reachable in the (possibly nested) value."""
    if isinstance(value, FakeTensor):
        return True
    if isinstance(value, (list, tuple)):
        return any(_contains_fake(v) for v in value)
    return False


def _contains_real_tensor(value) -> bool:
    """Return True if any non-fake Tensor is reachable in the (possibly nested) value."""
    if isinstance(value, torch.Tensor):
        return not isinstance(value, FakeTensor)
    if isinstance(value, (list, tuple)):
        return any(_contains_real_tensor(v) for v in value)
    return False


def _iter_fake_tensors(value):
    """Yield FakeTensor leaves from a (possibly nested) op output structure."""
    if isinstance(value, FakeTensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_fake_tensors(item)


def _iter_real_tensors(value):
    """Yield non-fake Tensor leaves (integer-factory metadata channel)."""
    if isinstance(value, torch.Tensor) and not isinstance(value, FakeTensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_real_tensors(item)


_INTEGER_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _is_integer_dtype(dtype) -> bool:
    return any(dtype == candidate for candidate in _INTEGER_DTYPES)


def _all_integer_fakes(outputs) -> bool:
    """True when every fake tensor in the op output uses an integer/bool dtype."""
    fakes = list(_iter_fake_tensors(outputs))
    if not fakes:
        return False
    return all(_is_integer_dtype(tensor.dtype) for tensor in fakes)


class _StorageEntry:
    """Per-storage ownership registry entry (P1.2).

    Ties ONE device allocation (``event_id``) to the set of live owners of
    its underlying storage: dispatched tensor owners and autograd
    packed-handle tokens. The block frees exactly once, when the LAST owner
    leaves. The entry holds no strong reference to any tensor or to the
    storage; the registry is a ``WeakKeyDictionary`` keyed by the storage
    object itself, so dead storages clean themselves up and object-id reuse
    can never cross-wire two different storages.

    Tensor owners are id-keyed weakrefs instead of a ``WeakSet``: adding or
    looking up a multi-element tensor in a WeakSet triggers its boolean
    comparison and raises. Each registration's finalizer carries the exact
    ``weakref.ref`` it was armed with and only pops that ref, so a late
    finalizer of a dead tensor can never remove a live tensor that reused
    the id.
    """

    __slots__ = (
        "__weakref__",  # finalizer callbacks hold weak refs to the entry
        "capacity",
        "closed",
        "event_id",
        "external",
        "phase",
        "saved_ever",
        "saved_tokens",
        "tensor_owners",
    )

    def __init__(self, event_id: int, capacity: int, phase: str, external: bool = False):
        self.event_id = event_id
        self.capacity = capacity
        self.phase = phase
        self.external = external
        self.tensor_owners: dict[int, weakref.ref] = {}
        self.saved_tokens: set[int] = set()
        self.saved_ever = False
        # allocation generation: True once this entry's block has been
        # freed. A closed entry must never be re-billed or re-armed: the
        # next accounting cycle for the same storage REPLACES the entry
        # with a fresh alloc id (codex review R1, 2026-11-09).
        self.closed = False

    def has_owners(self) -> bool:
        return bool(self.tensor_owners) or bool(self.saved_tokens)


@dataclass
class FrozenCapture:
    """Immutable delivery snapshot of one tracked run (P1.3).

    The lists are shallow COPIES taken at the capture cutoff: late finalizer
    callbacks still fire in the live mode (releasing ownership there), but
    they can never append to -- or otherwise alter -- the frozen snapshot.
    The owner audit keeps per-entry counters only (ids, bytes, origins,
    counts, states): no strong reference to any tensor, storage or payload.
    """

    alloc_events: list
    free_events: list
    view_events: list
    phase_boundaries: list
    capture_end_order: int
    owner_audit: list = field(default_factory=list)
    coverage: dict = field(default_factory=dict)
    counters: dict = field(default_factory=dict)


class TrackingMode(FakeTensorMode):
    """FakeTensorMode that records an alloc/free event stream with phases."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("allow_non_fake_inputs", True)
        super().__init__(*args, **kwargs)
        self.phase = "init"
        self.alloc_events: list[AllocEvent] = []
        self.free_events: list[FreeEvent] = []
        self.view_events: list[ViewEvent] = []
        self.current_bytes = 0
        self.peak_bytes = 0
        self._event_ids = itertools.count(1)
        self._external_sizes: dict[int, int] = {}
        # P1.2 storage identity registry: storage object -> _StorageEntry.
        # One physical block per storage; owners (tensors + saved handles)
        # extend its lifetime instead of billing a second block.
        self._storage_registry: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._owner_tokens = itertools.count(1)
        self._alloc_by_id: dict[int, AllocEvent] = {}
        # P1.3 phase boundaries + capture cutoff state
        self.phase_boundaries: list[PhaseBoundary] = []
        self._phase_occurrences: dict[str, int] = {}
        self._frozen = False
        self._frozen_capture: FrozenCapture | None = None
        self.capture_end_order: int | None = None
        # codex P3-G1: the ACTIVE call domain -- a module-level forward
        # hook (or an explicit dispatch_as block) sets it, every caught
        # allocation carries it, and the attribution matches the domain
        # FIRST: the same shape under a different calling module is a
        # different kernel context, never a borrowed rule
        self.current_dispatch: str = ""
        # the nesting stack behind the paired pre/post domain hooks
        self._dispatch_stack: list[str] = []

    # ------------------------------------------------------------ dispatch domain
    @contextlib.contextmanager
    def dispatch_as(self, domain: str):
        """Mark the caught allocations with a call-domain identity."""
        previous = self.current_dispatch
        self.current_dispatch = domain
        try:
            yield
        finally:
            self.current_dispatch = previous

    # ---------------------------------------------------------------- accounting
    @property
    def total_allocated_bytes(self) -> int:
        """Sum of all allocation events (before any frees)."""
        return sum(event.size_bytes for event in self.alloc_events)

    @contextlib.contextmanager
    def phase_as(self, phase: str):
        """Mark the accounting phase (e.g. forward / loss / backward).

        P1.3: every enter/exit is recorded as a PhaseBoundary drawing its
        order from the SAME global sequence as alloc ids and free orders,
        so phase boundaries interleave with the event stream in true
        occurrence order. Repeated names (microbatch loops) keep an
        occurrence counter so every interval stays addressable.
        """
        previous = self.phase
        occurrence = self._phase_occurrences.get(phase, 0) + 1
        self._phase_occurrences[phase] = occurrence
        self.phase_boundaries.append(
            PhaseBoundary(order=next(self._event_ids), kind="enter", phase=phase, occurrence=occurrence)
        )
        self.phase = phase
        try:
            yield
        finally:
            self.phase_boundaries.append(
                PhaseBoundary(order=next(self._event_ids), kind="exit", phase=phase, occurrence=occurrence)
            )
            self.phase = previous

    # ---------------------------------------------------------------- freezing
    def freeze_capture(self, accountant=None) -> FrozenCapture:
        """Freeze the run at the capture cutoff (after the last backward).

        Freezing contract (codex P1.3 review F1): the FIRST call fixes the
        cutoff and the snapshot's CONTENT for the rest of the mode's life --
        repeated calls return the cached first snapshot unchanged. The
        snapshot's event lists copy every event BY VALUE
        (``dataclasses.replace``): later live mutations (e.g. a pack marking
        its alloc ``saved_storage``) reach the LIVE stream, never the
        delivered copy. Late finalizers keep settling in the live mode but
        cannot alter the frozen delivery. The owner audit stores scalar
        counters only -- no tensor, storage or payload reference survives.
        """
        if self._frozen_capture is not None:
            return self._frozen_capture
        if self.capture_end_order is None:
            self.capture_end_order = next(self._event_ids)
        owner_audit = []
        for entry in self._storage_registry.values():
            if entry.has_owners() or entry.saved_ever or not entry.closed:
                owner_audit.append(
                    {
                        "alloc_event_id": entry.event_id,
                        "capacity_bytes": entry.capacity,
                        "origin_phase": entry.phase,
                        "external": entry.external,
                        "tensor_owner_count": len(entry.tensor_owners),
                        "saved_handle_count": len(entry.saved_tokens),
                        "saved_ever": entry.saved_ever,
                        "closed": entry.closed,
                    }
                )
        coverage = {
            "build_alloc_events": sum(1 for e in self.alloc_events if e.phase == "build"),
            "external_saved_injects": sum(1 for e in self.alloc_events if e.op == "activation.saved"),
            "phase_boundaries": len(self.phase_boundaries),
        }
        if accountant is not None:
            coverage.update(
                {
                    "saved_pack_events": len(accountant.saved_events),
                    "sub_mib_untracked_skip_bytes": accountant.untracked_skipped_bytes,
                    "build_saved_skips": accountant.build_saved_skipped,
                }
            )
        counters = {
            "alloc_events": len(self.alloc_events),
            "free_events": len(self.free_events),
            "view_events": len(self.view_events),
            "phase_boundaries": len(self.phase_boundaries),
            "owner_audit_entries": len(owner_audit),
        }
        frozen = FrozenCapture(
            alloc_events=[replace(e) for e in self.alloc_events],
            free_events=[replace(e) for e in self.free_events],
            view_events=[replace(e) for e in self.view_events],
            phase_boundaries=[replace(b) for b in self.phase_boundaries],
            capture_end_order=self.capture_end_order,
            owner_audit=owner_audit,
            coverage=coverage,
            counters=counters,
        )
        self._frozen_capture = frozen  # the first cutoff stands, verbatim
        return frozen

    # ---------------------------------------------------------------- external accounting
    def record_external_alloc(
        self,
        op: str,
        size_bytes: int,
        *,
        shard_elements: int = 0,
        shard_group_index: int = -1,
        shard_member_index: int = -1,
        shard_members: tuple = (),
    ) -> int:
        """Record a driver-simulated allocation (e.g. FSDP2 all-gather buffers).

        These buffers are semantic reproductions that do not originate from a
        dispatched op, so the driver injects them directly into the event
        stream; they participate in peak/watermark accounting and allocator
        replay like any other allocation. ``shard_elements`` marks a
        world-size-dependent sharded allocation (see :class:`AllocEvent`);
        ``shard_group_index`` tags the ledger group behind an fsdp2.sharded_grad
        request so the sweep rescales it through the member-detail formula;
        ``shard_member_index`` tags the GROUP-LOCAL member identity of an
        optimizer state/temporary request (codex R4 -- never a numel);
        ``shard_members`` carries the ISSUE-TIME member-set snapshot of a
        sharded-grad block (codex C2: extensions never rewrite it).
        """
        event_id = next(self._event_ids)
        self.alloc_events.append(
            AllocEvent(
                event_id=event_id,
                op=op,
                size_bytes=size_bytes,
                phase=self.phase,
                shape=(),
                dtype="external",
                shard_elements=shard_elements,
                shard_group_index=shard_group_index,
                shard_member_index=shard_member_index,
                shard_members=tuple(shard_members),
            )
        )
        self.current_bytes += size_bytes
        self.peak_bytes = max(self.peak_bytes, self.current_bytes)
        self._external_sizes[event_id] = size_bytes
        return event_id

    def record_external_free(self, event_id: int) -> None:
        """Release a driver-simulated allocation."""
        size_bytes = self._external_sizes.pop(event_id, None)
        if size_bytes is None:
            return
        self.free_events.append(
            FreeEvent(
                order=next(self._event_ids),
                alloc_event_id=event_id,
                size_bytes=size_bytes,
                phase=self.phase,
                reason="external",
            )
        )
        self.current_bytes -= size_bytes

    # ---------------------------------------------------------------- dispatch
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        flat = list(args) + list(kwargs.values())
        has_fake = any(_contains_fake(v) for v in flat)
        has_real_tensor = any(_contains_real_tensor(v) for v in flat)
        if has_real_tensor and not has_fake:
            # Metadata channel (ops on real tensors): run natively so that
            # small real metadata tensors (grid_thw, cu_seqlens, input_ids)
            # keep data-dependent control flow (.tolist/.item) and
            # dynamic-shape ops working across the whole real-only chain.
            return func(*args, **kwargs)
        outputs = super().__torch_dispatch__(func, types, args, kwargs)
        if not has_real_tensor and not has_fake and _all_integer_fakes(outputs):
            # Metadata channel (integer factories): layout tensors such as
            # indices, positions, masks and grids are consumed by
            # data-dependent ops downstream (nonzero/tolist/item/repeats
            # arguments), so the fake outputs are replaced by a native run
            # whose values the control flow can actually read.
            #
            # Review eveyin1, !1274: these tensors are REAL device memory --
            # an [S, S] attention mask is not "small metadata" -- so they are
            # billed here on the REAL outputs. Ownership finalizers are armed
            # on the returned tensors, so the block stays billed exactly as
            # long as the tensor the caller holds (a transient fake owner
            # would free the block immediately and bill nothing). The fake
            # dispatch above never executes the real kernel (factory ops with
            # no tensor inputs), so func() runs exactly once.
            real = func(*args, **kwargs)
            self._account(func, real, tensors=_iter_real_tensors(real))
            return real
        self._account(func, outputs)
        return outputs

    # ---------------------------------------------------------------- internals
    @staticmethod
    def _aliasing_return_indices(func) -> frozenset:
        """Indices of schema returns that alias an input (view/inplace outputs)."""
        schema = getattr(func, "_schema", None)
        if schema is None:
            return frozenset()
        return frozenset(i for i, ret in enumerate(schema.returns) if ret.alias_info is not None)

    def _account(self, func, outputs, *, tensors=None) -> None:
        fakes = list(_iter_fake_tensors(outputs)) if tensors is None else list(tensors)
        if not fakes:
            return
        aliasing = self._aliasing_return_indices(func)
        op_name = str(func)
        # Outputs flattened in order align with schema returns when every
        # return is a tensor; on mismatch we count everything (conservative:
        # over-accounting only inflates the peak estimate slightly).
        positional_match = len(fakes) == len(getattr(func, "_schema", None) and func._schema.returns or ())
        for index, tensor in enumerate(fakes):
            shape = tuple(tensor.shape)
            if positional_match and index in aliasing:
                self.view_events.append(ViewEvent(op=op_name, phase=self.phase, shape=shape))
                if self.phase != "build":
                    entry = self._storage_registry.get(tensor.untyped_storage())
                    if entry is not None and entry.phase != "build":
                        # detach()/view joins the storage's owner set: the
                        # aten block must outlive the original tensor while
                        # the alias still holds the storage (P1.2 detach
                        # counterexample -- previously the free fired with
                        # the original tensor's gc and the live alias was
                        # billed zero)
                        self._register_tensor_owner(entry, tensor)
                continue
            # Physical request = the storage's byte capacity, NOT the
            # tensor's logical element count: a non-contiguous allocation
            # like empty_strided((1024,1024),(2048,1)) holds 8384512 bytes
            # while numel*element_size reports 4194304 (codex review R2).
            # The logical element count remains available via the event's
            # shape/dtype fields.
            size_bytes = tensor.untyped_storage().nbytes()
            if size_bytes == 0:
                # A ZERO-BYTE storage (torch.empty((0, 1024)) and friends)
                # holds no device memory, yet the allocator's rounding
                # would turn it into 512 B allocated plus a 2 MiB small
                # segment reserved -- a phantom request that could tip a
                # tight budget into a false OOM (review: hepeixian, !1274).
                # Tracking keeps the empty tensor auditable as a view;
                # only the physical allocation (and its matching free) is
                # skipped. A zero-ELEMENT view over a non-empty storage
                # does NOT land here: its nbytes is the backing storage's.
                self.view_events.append(ViewEvent(op=op_name, phase=self.phase, shape=shape))
                continue
            storage = tensor.untyped_storage()
            entry = self._storage_registry.get(storage)
            if entry is not None and entry.has_owners() and not entry.closed:
                # The SAME storage is already billed with a live block:
                # decomposed op chains re-dispatch their outputs (e.g.
                # aten.sum.dim_IntList -> aten.sum.default) and re-account
                # the identical tensor; a saved alias re-materialized by an
                # op lands here too. Physically it is still ONE device
                # block -- audit as a view and extend the existing owners.
                self.view_events.append(ViewEvent(op=op_name, phase=self.phase, shape=shape))
                if self.phase != "build" and entry.phase != "build":
                    self._register_tensor_owner(entry, tensor)
                continue
            event_id = next(self._event_ids)
            event = AllocEvent(
                event_id=event_id,
                op=op_name,
                size_bytes=size_bytes,
                phase=self.phase,
                shape=shape,
                dtype=str(tensor.dtype),
                dispatch=self.current_dispatch,
            )
            self.alloc_events.append(event)
            self._alloc_by_id[event_id] = event
            self.current_bytes += size_bytes
            self.peak_bytes = max(self.peak_bytes, self.current_bytes)
            storage = tensor.untyped_storage()
            if self.phase == "build":
                # register for pack-side origin detection only: build events
                # are excluded from the dynamic replay (filter_events) and
                # their tensors must never carry finalizers -- staying
                # weakref-free keeps Module dtype conversions possible
                if storage not in self._storage_registry:
                    self._storage_registry[storage] = _StorageEntry(event_id, size_bytes, self.phase)
            else:
                # One physical block per storage, owned by its live tensors
                # and saved handles: multi-output storages register once and
                # every owner extends the block instead of re-billing it.
                # A closed entry belongs to a finished accounting cycle:
                # re-billing starts a fresh generation with a new alloc id
                # instead of re-arming the freed one (codex review R1).
                entry = self._storage_registry.get(storage)
                if entry is None or entry.closed:
                    entry = _StorageEntry(event_id, size_bytes, self.phase)
                    self._storage_registry[storage] = entry
                self._register_tensor_owner(entry, tensor)

    # ---------------------------------------------------------------- ownership
    def _register_tensor_owner(self, entry: _StorageEntry, tensor) -> bool:
        """Add a tensor as an owner of a registered storage.

        Owners are keyed by ``id(tensor)`` with identity-armed finalizers:
        the callback pops only the exact ``weakref.ref`` it was registered
        with, so a late finalizer can never hit a different tensor that
        reused the id. Re-registering the same object is a no-op.
        """
        tensor_id = id(tensor)
        existing = entry.tensor_owners.get(tensor_id)
        if existing is not None and existing() is tensor:
            return False
        tensor_ref = weakref.ref(tensor)
        entry.tensor_owners[tensor_id] = tensor_ref
        weakref.finalize(
            tensor,
            TrackingMode._release_tensor_owner,
            weakref.ref(self),
            weakref.ref(entry),
            tensor_id,
            tensor_ref,
        )
        return True

    @staticmethod
    def _release_tensor_owner(mode_ref, entry_ref, tensor_id, tensor_ref) -> None:
        """Finalizer: a tensor owner died; free the block on the LAST owner."""
        entry = entry_ref()
        mode = mode_ref()
        if entry is None or mode is None:
            return  # registry/mode gone: late callbacks must be no-ops
        current = entry.tensor_owners.get(tensor_id)
        if current is tensor_ref:
            entry.tensor_owners.pop(tensor_id, None)
        if entry.closed:
            return  # this generation is already billed out; late owner no-op
        if not entry.has_owners():
            mode._emit_entry_free(entry)

    @staticmethod
    def _release_saved_owner(mode_ref, entry_ref, token) -> None:
        """Finalizer: autograd released a packed handle (NOT an unpack read)."""
        entry = entry_ref()
        mode = mode_ref()
        if entry is None or mode is None:
            return
        entry.saved_tokens.discard(token)
        if entry.closed:
            return  # this generation is already billed out; late token no-op
        if not entry.has_owners():
            mode._emit_entry_free(entry)

    def _emit_entry_free(self, entry: _StorageEntry) -> None:
        """Emit the single free for a storage whose last owner has left.

        Idempotent per generation: the first call closes the entry, so a
        duplicated or late callback can never free the same alloc twice
        (codex review R1). Late releases keep settling in the LIVE mode
        after a freeze -- the frozen snapshot's copied lists are already
        isolated, so the settlement never reaches the delivery.
        """
        if entry.closed:
            return
        if entry.external:
            self.record_external_free(entry.event_id)
            entry.closed = True
            return
        self.free_events.append(
            FreeEvent(
                order=next(self._event_ids),
                alloc_event_id=entry.event_id,
                size_bytes=entry.capacity,
                phase=self.phase,
                reason="gc",
            )
        )
        self.current_bytes -= entry.capacity
        entry.closed = True

    def release_tensor_storage(self, tensor) -> bool:
        """OWNER-SAFE zero_grad observer for one tensor's storage (codex R2).

        The zero pass drops the .grad REFERENCE; the storage settles
        through its REAL owners (P1.2 identity finalizers). This helper
        exists for DIAGNOSIS ONLY: it reports whether the storage's
        billing ended after the reference drop -- a detached alias or a
        saved handle still holding the block keeps it alive (the forced
        close that used to live here bypassed the owner rule and let
        alias-held storages drop out of the accounting).
        """
        try:
            storage = tensor.untyped_storage()
        except RuntimeError:
            return False
        entry = self._storage_registry.get(storage)
        if entry is None:
            return False
        return bool(entry.closed)

    def register_external_storage(self, storage, event_id: int, capacity: int) -> _StorageEntry:
        """Register an injected (mode-external origin) block for a storage.

        Used by the saved-tensor accountant when a storage created outside
        the mode is packed for backward: the injected ``activation.saved``
        block becomes the storage's registry entry so packed handles extend
        it like any other block.
        """
        entry = _StorageEntry(event_id, capacity, self.phase, external=True)
        self._storage_registry[storage] = entry
        return entry

    def mark_saved_storage(self, event_id: int) -> None:
        """Flag a tracked allocation whose storage has been packed for backward.

        Saved storages are exempt from the workspace fold: two independent
        same-shape storages held by different backward passes are two
        physical blocks, and folding them would under-count peaks exactly
        where the saved set drives the peak.
        """
        event = self._alloc_by_id.get(event_id)
        if event is not None:
            event.saved_storage = True
