# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Readonly workspace restoration and expert bank teardown."""

from __future__ import annotations
from types import SimpleNamespace
from flagmega.artifacts.package.tests.test_multi_bucket_artifact_v3 import compiled_buckets, multi_bucket_artifact  # noqa: F401


def test_tail_borrow_controller_workspace_borrow_and_coalesced_runs():
    import torch
    from flagmega.runtime.offload.expert_cache import TailBorrowController, _coalesced_shadow_runs

    slot_bytes = 512
    # 6 reclaimable tail slots packed contiguously at end of a 10-slot resident buffer.
    resident = torch.arange(10 * slot_bytes, dtype=torch.uint8)
    offsets = torch.full((2, 8, 2), -1, dtype=torch.int64)
    shadow_buf = bytearray(6 * slot_bytes)
    plan = []
    for k in range(6):
        dst_abs = (4 + k) * slot_bytes
        layer = k // 3
        exp = k % 3
        res_off = dst_abs
        shadow_off = k * slot_bytes
        shadow_buf[shadow_off:shadow_off + slot_bytes] = bytes([100 + k]) * slot_bytes
        offsets[layer, exp, 0] = res_off
        offsets[layer, exp, 1] = shadow_off
        plan.append((dst_abs, layer, exp, res_off, shadow_off))

    class DummyMapping:
        def view(self, offset, count):
            return memoryview(shadow_buf)[offset:offset + count]

    runs = _coalesced_shadow_runs(plan, slot_bytes)
    assert runs == [(4 * slot_bytes, 0, 6 * slot_bytes)]

    class DummyArena:
        def __init__(self):
            self.lendable_start = 4 * slot_bytes
            self.granularity = slot_bytes
            self.va_bytes = 10 * slot_bytes
            self._mapped = [True] * 6
            self._handles = [500 + i for i in range(6)]

        @property
        def lent_page_count(self):
            return sum(1 for m in self._mapped if not m)

        def page_byte_range(self, idx):
            start = self.lendable_start + idx * self.granularity
            return start, start + self.granularity

        def peek_high_pages(self, count):
            avail = [i for i in range(len(self._mapped) - 1, -1, -1) if self._mapped[i]]
            return avail[:count]

        def lend_pages(self, indices):
            for idx in indices:
                self._mapped[idx] = False
            return [(idx, self._handles[idx]) for idx in indices]

        def reclaim_page(self, idx, handle):
            assert self._handles[idx] == handle
            self._mapped[idx] = True

        def lowest_lent_byte_offset(self):
            for idx, mapped in enumerate(self._mapped):
                if not mapped:
                    return self.lendable_start + idx * self.granularity
            return self.va_bytes

        def close(self):
            pass

    ctrl = TailBorrowController(resident, offsets, DummyMapping(), slot_bytes, plan, vmm_arena=DummyArena())
    # Placeholder workspace and borrowed workspace share the exact same fixed data_ptr at plan[0] [4*512 .. 7*512).
    placeholder = ctrl.placeholder_workspace(3 * slot_bytes)
    assert placeholder.data_ptr() == resident.narrow(0, 4 * slot_bytes, 3 * slot_bytes).data_ptr()

    # Borrow 2 KV pages from the very end [8*512 .. 10*512).
    lent = ctrl.borrow_kv_pages(2)
    assert lent == [(5, 505), (4, 504)]
    assert ctrl.active_borrowed_slots == 2
    assert offsets[1, 1, 0].item() == -1 and offsets[1, 2, 0].item() == -1

    # Borrow 3 workspace slots at fixed low end [4*512 .. 7*512) — non-overlapping with KV and fixed data_ptr!
    ws = ctrl.borrow_workspace(3 * slot_bytes)
    assert ws.data_ptr() == placeholder.data_ptr()
    assert ctrl.active_borrowed_slots == 5
    # Slots 0..2 evicted for workspace; slot 3 (layer 1, exp 0) stays resident; slots 4..5 evicted for KV.
    assert offsets[0, 0, 0].item() == -1
    assert offsets[0, 1, 0].item() == -1
    assert offsets[0, 2, 0].item() == -1
    assert offsets[1, 0, 0].item() == 7 * slot_bytes

def test_expert_bank_unmaps_after_workspace_restore_stops():
    from flagmega.runtime.programs.call_graph_runtime import BaseCallGraphRuntime

    released = []
    runtime = object.__new__(BaseCallGraphRuntime)
    runtime._clear_step_graphs = lambda: None
    runtime._release_backend = lambda: None
    from flagmega.runtime.offload.runtime_extension import ExpertBankRuntimeExtension

    runtime._expert_bank = object()
    runtime._execution_extension = ExpertBankRuntimeExtension.__new__(ExpertBankRuntimeExtension)
    runtime._device = None
    runtime._bank_capture = None
    runtime._tail_borrow = SimpleNamespace(close=lambda: released.append("restore worker"))
    runtime._bank_mapping = SimpleNamespace(close=lambda: released.append("pinned weights"))
    runtime._device_dptr = runtime._device_window = None
    runtime._tensor_descriptors = {}
    runtime._release_resources()
    assert released == ["restore worker", "pinned weights"]
