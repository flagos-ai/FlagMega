# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for 3-bucket host staging, cold-expert auto-promotion, and DP4A 3+3+2 head planes."""

from __future__ import annotations

from types import SimpleNamespace

import torch



def test_vmm_kv_growth_keeps_fixed_va_and_zero_graph_recaptures():
    from flagmega.runtime.host_staged.decode_entry import HostStagedDecodeEntry

    class _FakeVmmBuffer:
        def __init__(self, max_bytes, granularity=64):
            self.max_bytes = max_bytes
            self.granularity = granularity
            self.tensor = torch.zeros(max_bytes, dtype=torch.uint8)
            self._pages = []
            self.mapped_bytes = 0
            self.zero_mapped_calls = 0

        @property
        def has_borrowed_pages(self):
            return any(page_idx is not None for _, _, page_idx in self._pages)

        def pages_needed_for(self, needed_bytes):
            target = ((min(self.max_bytes, max(0, needed_bytes)) + self.granularity - 1)
                      // self.granularity * self.granularity)
            return max(0, (target - self.mapped_bytes) // self.granularity)

        def grow_to(self, needed_bytes, *, borrow_pages=None, zero_new=True):
            count = self.pages_needed_for(needed_bytes)
            if count <= 0:
                return 0
            borrowed = borrow_pages(count) if borrow_pages is not None else None
            old = self.mapped_bytes
            for i in range(count):
                off = old + i * self.granularity
                page_idx, handle = borrowed[i] if borrowed is not None else (None, 100 + len(self._pages))
                self._pages.append((off, handle, page_idx))
            self.mapped_bytes = old + count * self.granularity
            if zero_new:
                self.tensor[old:min(self.mapped_bytes, self.max_bytes)].zero_()
            return count

        def shrink_to(self, target_bytes, *, return_page=None):
            target = ((min(self.max_bytes, max(0, target_bytes)) + self.granularity - 1)
                      // self.granularity * self.granularity)
            returned = 0
            while self._pages and self._pages[-1][0] >= target:
                _, handle, page_idx = self._pages.pop()
                if page_idx is not None:
                    if return_page is not None:
                        return_page(page_idx, handle)
                    returned += 1
            self.mapped_bytes = self._pages[-1][0] + self.granularity if self._pages else 0
            return returned

        def zero_mapped(self):
            self.zero_mapped_calls += 1
            self.tensor[:min(self.mapped_bytes, self.max_bytes)].zero_()

    class _FakeTailBorrow:
        has_vmm = True

        def __init__(self):
            self.lent = []
            self.returned = []
            self.finished = 0
            self._next_page = 500

        @property
        def kv_pages_lent(self):
            return len(self.lent) - len(self.returned)

        def borrow_kv_pages(self, count):
            out = []
            for _ in range(count):
                self._next_page -= 1
                item = (self._next_page, 9000 + self._next_page)
                self.lent.append(item)
                out.append(item)
            return out

        def return_kv_page(self, page_index, handle):
            self.returned.append((page_index, handle))

        def finish_kv_return(self):
            self.finished += 1

    entry = object.__new__(HostStagedDecodeEntry)
    entry._device = "cpu"
    entry._capacity = 262144
    entry._paged_config = SimpleNamespace(block_size=256, num_blocks=1024, storage_shape=(1024, 2, 4))
    entry._index_config = SimpleNamespace(block_size=256, num_blocks=1024, storage_shape=(1024, 1, 2))
    entry._config = {"eos_token_id": 0, "ngram_size": 2}
    entry._require_loaded = lambda: None
    entry._synchronize_device = lambda _torch: None
    entry._tail_borrow = _FakeTailBorrow()
    clears = []
    entry._clear_cuda_graphs = lambda: clears.append("graph")
    entry._clear_step_graphs = lambda: clears.append("step")

    vmm_paged = _FakeVmmBuffer(1024 * 8, granularity=64)
    vmm_index = _FakeVmmBuffer(1024 * 2, granularity=64)
    vmm_paged.grow_to(24 * 8)
    vmm_index.grow_to(24 * 2)
    paged_tensor = vmm_paged.tensor.view(torch.int8).view((1024, 2, 4))
    index_tensor = vmm_index.tensor.view(torch.int8).view((1024, 1, 2))
    orig_paged_ptr = paged_tensor.data_ptr()
    orig_index_ptr = index_tensor.data_ptr()

    state = SimpleNamespace(
        length=4096,
        gdn=SimpleNamespace(convolution=torch.zeros(4), recurrent=torch.zeros(4)),
        paged=SimpleNamespace(
            config=entry._paged_config, kv_caches=paged_tensor,
            seq_lens=torch.zeros(1, dtype=torch.int32), slot_mapping=torch.zeros(1, dtype=torch.int64),
        ),
        index=SimpleNamespace(
            config=entry._index_config, kv_caches=index_tensor,
            seq_lens=torch.zeros(1, dtype=torch.int32), slot_mapping=torch.zeros(1, dtype=torch.int64),
        ),
        history=(torch.zeros(2),),
        next_history=(torch.zeros(2),),
        history_swapped=False,
        context=[0],
        staged_token=None,
        staged_token_value=None,
        vmm_paged=vmm_paged,
        vmm_index=vmm_index,
        vmm_initial_bytes=(24 * 8, 24 * 2),
        kv_mapped_tokens=0,
    )
    state.kv_mapped_tokens = entry._compute_kv_mapped_tokens(state)
    assert state.kv_mapped_tokens >= 6144

    # 4K -> 1K (5120 tokens) fits in initial mapped pages with zero borrow and zero graph clears.
    entry.ensure_kv_capacity(state, 5120)
    assert state.paged.kv_caches.shape == (1024, 2, 4)
    assert state.paged.kv_caches.data_ptr() == orig_paged_ptr
    assert state.index.kv_caches.data_ptr() == orig_index_ptr
    assert clears == []
    assert entry._tail_borrow.kv_pages_lent == 0

    # Growing to 64K and then 256K borrows tail pages into the exact same fixed VA with ZERO graph clears!
    entry.ensure_kv_capacity(state, 65536)
    assert state.kv_mapped_tokens >= 65536
    assert state.paged.kv_caches.data_ptr() == orig_paged_ptr
    assert state.index.kv_caches.data_ptr() == orig_index_ptr
    assert entry._tail_borrow.kv_pages_lent > 0
    assert clears == []

    entry.ensure_kv_capacity(state, 262144)
    assert state.kv_mapped_tokens == 262144
    assert state.paged.kv_caches.data_ptr() == orig_paged_ptr
    assert state.index.kv_caches.data_ptr() == orig_index_ptr
    assert clears == []

    # reset_state(preserve_graphs=True) returns all borrowed pages, keeps VA fixed, and keeps graphs intact!
    entry.reset_state(state, preserve_graphs=True)
    assert entry._tail_borrow.kv_pages_lent == 0
    assert entry._tail_borrow.finished == 1
    assert state.paged.kv_caches.data_ptr() == orig_paged_ptr
    assert state.index.kv_caches.data_ptr() == orig_index_ptr
    assert vmm_paged.zero_mapped_calls == 1 and vmm_index.zero_mapped_calls == 1
    assert clears == []
