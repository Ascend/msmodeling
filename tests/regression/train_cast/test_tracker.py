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

"""Unit tests for the train_cast accounting tracker (CPU only, no markers)."""

from __future__ import annotations

import gc

import torch
from torch._subclasses.fake_tensor import FakeTensor

from train_cast.tracker import TrackingMode, activation_accounting


def test_factory_op_counted_and_freed_on_gc():
    with TrackingMode() as mode:
        tensor = torch.zeros(64, 64)
        assert isinstance(tensor, FakeTensor)
        assert mode.current_bytes == 64 * 64 * 4
        assert mode.peak_bytes == 64 * 64 * 4
        assert len(mode.alloc_events) == 1
        assert "zeros" in mode.alloc_events[0].op
        del tensor
        gc.collect()
        assert len(mode.free_events) == 1
        assert mode.current_bytes == 0
        # peak is a high-watermark: it survives the free
        assert mode.peak_bytes == 64 * 64 * 4


def test_same_external_storage_is_billed_until_both_saved_handles_release():
    tensor = torch.empty(2**18, dtype=torch.float32)
    mode = TrackingMode()
    with activation_accounting(mode) as accountant:
        first = accountant.pack(tensor[:16])
        second = accountant.pack(tensor[-16:])
        assert mode.current_bytes == 2**20
        assert mode.total_allocated_bytes == 2**20
        assert not mode.release_tensor_storage(tensor)
        del first
        gc.collect()
        assert mode.current_bytes == 2**20
        del second
        gc.collect()
        assert mode.release_tensor_storage(tensor)
        assert mode.current_bytes == 0


def test_view_ops_do_not_allocate():
    with TrackingMode() as mode:
        base = torch.zeros(64, 64)
        n_alloc = len(mode.alloc_events)
        sliced = base[::2]
        permuted = base.permute(1, 0)
        reshaped = base.reshape(64 * 64)
        expanded = base.expand(2, 64, 64)
        assert len(mode.alloc_events) == n_alloc
        assert len(mode.view_events) >= 4
        assert sliced.shape[0] == 32 and permuted.shape[1] == 64
        assert reshaped.shape[0] == 64 * 64 and expanded.shape[0] == 2


def test_inplace_op_does_not_allocate():
    with TrackingMode() as mode:
        tensor = torch.zeros(8, 8)
        n_alloc = len(mode.alloc_events)
        tensor.add_(1)
        assert len(mode.alloc_events) == n_alloc
        assert mode.current_bytes == 8 * 8 * 4


def test_compute_ops_allocate_outputs():
    with TrackingMode() as mode:
        left = torch.zeros(16, 16)
        right = torch.zeros(16, 16)
        n_alloc = len(mode.alloc_events)
        product = left @ right
        total = left + right
        assert product.shape == right.shape and total.shape == left.shape
        assert len(mode.alloc_events) == n_alloc + 2
        assert mode.current_bytes >= 2 * 16 * 16 * 4


def test_clone_allocates_new_storage():
    with TrackingMode() as mode:
        base = torch.zeros(32, 32)
        n_alloc = len(mode.alloc_events)
        cloned = base.clone()
        assert len(mode.alloc_events) == n_alloc + 1
        assert cloned.shape == base.shape


def test_metadata_passthrough_keeps_real_values():
    grid = torch.tensor([[1, 2, 2]])  # real metadata tensor
    with TrackingMode() as mode:
        scaled = grid * 2
        assert not isinstance(scaled, FakeTensor)
        assert scaled.tolist() == [[2, 4, 4]]
        seq = torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0])
        assert seq.tolist() == [4]
        fake = torch.zeros(4, 24)
        assert isinstance(fake, FakeTensor)
        # fake accounting is untouched by the metadata channel
        assert mode.current_bytes == 4 * 24 * 4


def test_phase_marking():
    with TrackingMode() as mode:
        with mode.phase_as("forward"):
            first = torch.zeros(4)
        with mode.phase_as("backward"):
            second = torch.zeros(4)
        assert mode.alloc_events[0].phase == "forward"
        assert mode.alloc_events[-1].phase == "backward"
        assert first.shape == second.shape


def test_peak_is_high_watermark_across_alloc_free():
    with TrackingMode() as mode:
        small = torch.zeros(1000)
        assert mode.peak_bytes == 4000
        del small
        gc.collect()
        assert mode.current_bytes == 0
        large = torch.zeros(2000)
        assert large.shape[0] == 2000
        assert mode.peak_bytes == 8000


def test_integer_factories_stay_real_and_are_billed():
    # Review eveyin1, !1274: integer/bool factories carry real device memory
    # (an [S, S] mask is not "small metadata") and must enter the accounting
    # while keeping their values real for data-dependent control flow.
    with TrackingMode() as mode:
        segments = torch.ones(2, 4, dtype=torch.long)
        offsets = torch.arange(6)
        grid = torch.tensor([[1, 2, 2]])
        assert not isinstance(segments, FakeTensor)
        assert not isinstance(offsets, FakeTensor)
        assert not isinstance(grid, FakeTensor)
        assert segments.tolist() == [[1, 1, 1, 1], [1, 1, 1, 1]]
        assert offsets.tolist() == [0, 1, 2, 3, 4, 5]
        assert grid.tolist() == [[1, 2, 2]]
        # ones/arange are billed at storage capacity; torch.tensor(data)
        # bypasses dispatch (FakeTensorMode materialises it directly), which
        # is the pre-existing behaviour of the real-construction channel
        assert len(mode.alloc_events) == 2
        assert mode.current_bytes == 2 * 4 * 8 + 6 * 8


def test_integer_factory_blocks_live_until_tensor_dies():
    # The integer channel bills the REAL tensor, so the finalizer frees the
    # block when the caller drops the tensor -- not when the transient fake
    # output of the dispatch goes out of scope (which would bill nothing).
    with TrackingMode() as mode:
        mask = torch.ones(64, 64, dtype=torch.bool)
        assert mode.current_bytes == 64 * 64
        del mask
        gc.collect()
        assert mode.current_bytes == 0
        assert len(mode.free_events) == 1


def test_float_factories_are_counted_as_activations():
    with TrackingMode() as mode:
        hidden = torch.zeros(16, 16, dtype=torch.float32)
        assert isinstance(hidden, FakeTensor)
        assert len(mode.alloc_events) == 1
        assert mode.current_bytes == 16 * 16 * 4


def test_saved_tensors_and_backward_phases():
    with TrackingMode() as mode:
        with mode.phase_as("forward"), activation_accounting(mode) as accountant:
            x = torch.zeros(8, 8, requires_grad=True)
            hidden = (x * 2).relu()
            loss = hidden.sum()
            forward_peak = accountant.peak_saved_bytes
        with mode.phase_as("backward"):
            loss.backward()
        assert forward_peak > 0
        assert accountant.current_saved_bytes == 0
        assert accountant.unpacked_bytes == forward_peak
        assert any(event.phase == "backward" for event in mode.alloc_events)


def test_zero_byte_storage_skips_allocation_accounting():
    """A ZERO-BYTE storage (torch.empty((0, 1024)) and friends) holds no
    device memory, yet the allocator's rounding would bill 512 B
    allocated plus a 2 MiB small segment reserved -- a phantom request
    that could tip a tight budget into a false OOM (review: hepeixian,
    !1274). Tracking keeps the empty tensor auditable as a view; only
    the physical allocation (and its matching free) is skipped.
    """
    with TrackingMode() as mode:
        empty = torch.empty((0, 1024))
        assert isinstance(empty, FakeTensor)
        assert empty.untyped_storage().nbytes() == 0
        assert mode.current_bytes == 0
        assert mode.peak_bytes == 0
        assert mode.alloc_events == []
        assert len(mode.view_events) == 1
        assert tuple(mode.view_events[0].shape) == (0, 1024)
        del empty
        gc.collect()
        assert mode.free_events == []
        assert mode.current_bytes == 0


def test_zero_element_view_over_nonempty_storage_still_bills_the_storage():
    """A zero-ELEMENT view over a NON-EMPTY storage must not take the
    zero-byte path: the backing storage keeps its allocation and stays
    billed while the alias lives (review: hepeixian, !1274 -- both sides
    of the boundary in one file).
    """
    with TrackingMode() as mode:
        base = torch.zeros(8, 8)  # 256 B, billed once as one storage
        zero_view = base[:0]  # zero elements, SAME backing storage
        assert zero_view.untyped_storage().nbytes() == 256
        assert mode.current_bytes == 256
        assert len(mode.alloc_events) == 1
        assert len(mode.view_events) >= 1
        del zero_view
        gc.collect()
        assert mode.current_bytes == 256  # the base tensor still owns it
        assert mode.free_events == []
        del base
        gc.collect()
        assert mode.current_bytes == 0
