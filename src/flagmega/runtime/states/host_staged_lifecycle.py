# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Allocate, reset and resize host-staged sequence state."""

from math import prod

from flagmega.abi.states.gdn import GatedDeltaNetUpdates
from flagmega.errors import RuntimeContractError
from flagmega.ir import logical_type
from flagmega.runtime.core.device_backend import (
    make_event,
)
from flagmega.runtime.entries.tensor_abi import (
    _allocate_tensor,
    _runtime_tensor_shape,
    _torch,
    _torch_dtype,
)
from flagmega.runtime.states.host_staged_state import HostStagedDecodeState
from flagmega.runtime.states.paged_attention import create_paged_attention_state
from flagmega.runtime.states.recurrent import GatedDeltaNetState


class HostStagedLifecycle:
    """Allocate, reset and resize host-staged sequence state."""

    def create_state(self, *, shared_state=None):
        self._require_loaded()
        torch = _torch()
        if shared_state is not None:
            gdn = shared_state.gdn
            trace = getattr(shared_state, "verify_trace", None)
        else:
            gdn = GatedDeltaNetState(**{
                name: _allocate_tensor(torch, value, self._device, zero=True)
                for name, value in self._parameter_types[1].fields
                if name in ("convolution", "recurrent")
            })
            trace = None
            if self.ir_module.metadata.get("speculative_state_abi") == 1:
                from flagmega.runtime.backends.triton.verify_state_runtime import VerifyTraceArena

                trace_tokens = dict(self._parameter_types[1].fields)["gdn_conv_qkv"].shape[1].fixed_value
                trace = VerifyTraceArena(device=self._device, ple_output=True, tokens=trace_tokens,
                                         ple_ring=trace_tokens > 8)
        histories = tuple(logical_type(value) for value in self._parameter_types[5:4 + 2 * len(self._tables):2])
        if self._staging_cuda:
            row_specs = []
            extent = 0
            for _, table in self._staged_rows:
                dtype, shape = getattr(torch, table["host_dtype"]), self._call_shape(table)
                extent = -(-extent // 256) * 256
                end = extent + prod(shape) * dtype.itemsize
                row_specs.append((extent, end, dtype, shape))
                extent = end
            pinned_slab = torch.empty(extent, dtype=torch.uint8, device="cpu", pin_memory=True)
            device_slab = torch.empty_like(pinned_slab, device=self._device)
            pinned_rows, rows = (
                tuple(slab[start:end].view(dtype).view(shape) for start, end, dtype, shape in row_specs)
                for slab in (pinned_slab, device_slab)
            )
        else:
            pinned_slab = device_slab = None
            pinned_rows = tuple(torch.empty(
                self._call_shape(table), dtype=getattr(torch, table["host_dtype"]),
                device="cpu", pin_memory=self._staging_device,
            ) for _, table in self._staged_rows)
            rows = (tuple(torch.empty_like(row, device=self._device) for row in pinned_rows)
                    if self._staging_device else pinned_rows)
        next_token_type = logical_type(self._output_types[1])

        def writable_bytes(cpu_rows):
            return tuple(memoryview(row.view(torch.uint8).numpy()).cast("B") for row in cpu_rows)

        alternate_staging = None
        if self._staging_device and not self._staging_cuda:
            alternate_rows = tuple(torch.empty_like(row, pin_memory=True) for row in pinned_rows)
            alternate_staging = alternate_rows, writable_bytes(alternate_rows), make_event(torch, self._device)
        vmm_paged = vmm_index = None
        vmm_initial_bytes = (0, 0)
        if shared_state is not None:
            paged_state = shared_state.paged
            index_state = shared_state.index
            vmm_paged = shared_state.vmm_paged
            vmm_index = shared_state.vmm_index
            vmm_initial_bytes = shared_state.vmm_initial_bytes
            history_tensors = shared_state.history
            next_history_tensors = shared_state.next_history
        else:
            if self._staging_cuda:
                from flagmega.runtime.memory.cuda_vmm import VmmBuffer, vmm_supported

                dev_obj = torch.device(self._device)
                dev_index = 0 if dev_obj.index is None else int(dev_obj.index)
                if vmm_supported(dev_index):
                    paged_dtype = getattr(torch, self._paged_config.cache_dtype.value)
                    index_dtype = getattr(torch, self._index_config.cache_dtype.value)
                    paged_block_bytes = prod(self._paged_config.storage_shape[1:]) * paged_dtype.itemsize
                    index_block_bytes = prod(self._index_config.storage_shape[1:]) * index_dtype.itemsize
                    paged_max_bytes = self._paged_config.num_blocks * paged_block_bytes
                    index_max_bytes = self._index_config.num_blocks * index_block_bytes
                    initial_paged_bytes = min(24, self._paged_config.num_blocks) * paged_block_bytes
                    initial_index_bytes = min(24, self._index_config.num_blocks) * index_block_bytes
                    vmm_paged = VmmBuffer(dev_index, paged_max_bytes)
                    try:
                        vmm_index = VmmBuffer(dev_index, index_max_bytes)
                        vmm_paged.grow_to(initial_paged_bytes)
                        vmm_index.grow_to(initial_index_bytes)
                    except BaseException:
                        vmm_paged.close()
                        if vmm_index is not None:
                            vmm_index.close()
                        raise
                    vmm_initial_bytes = (initial_paged_bytes, initial_index_bytes)
                    paged_state = create_paged_attention_state(
                        self._paged_config, device=self._device,
                        pool=vmm_paged.tensor.view(paged_dtype).view(self._paged_config.storage_shape),
                    )
                    index_state = create_paged_attention_state(
                        self._index_config, device=self._device,
                        pool=vmm_index.tensor.view(index_dtype).view(self._index_config.storage_shape),
                    )
                else:
                    paged_state = create_paged_attention_state(self._paged_config, device=self._device)
                    index_state = create_paged_attention_state(self._index_config, device=self._device)
            else:
                paged_state = create_paged_attention_state(self._paged_config, device=self._device)
                index_state = create_paged_attention_state(self._index_config, device=self._device)
            history_tensors = tuple(_allocate_tensor(torch, value, self._device, zero=True) for value in histories)
            next_history_tensors = tuple(_allocate_tensor(torch, value, self._device) for value in histories)
        input_ids_type = logical_type(self._parameter_types[0])
        single_token_entry = input_ids_type.shape[0].value == 1
        state = HostStagedDecodeState(
            gdn, paged_state, index_state,
            history_tensors,
            next_history_tensors,
            [self._config["eos_token_id"]] * (self._config["ngram_size"] - 1),
            rows=rows, pinned_rows=pinned_rows,
            pinned_bytes=writable_bytes(pinned_rows),
            graph_input_ids=_allocate_tensor(torch, input_ids_type, self._device) if single_token_entry else None,
            graph_next_token=_allocate_tensor(torch, logical_type(self._output_types[1]), self._device),
            staging_complete=make_event(torch, self._device) if self._staging_device else None,
            row_slab=device_slab, pinned_row_slab=pinned_slab, slab_rows=rows,
            slab_row_pointers=tuple(row.data_ptr() for row in rows),
            pinned_next_token=torch.empty(
                _runtime_tensor_shape(next_token_type, "next_token"), device="cpu", pin_memory=True,
                dtype=_torch_dtype(torch, next_token_type.dtype),
            ) if self._staging_cuda and self._expert_bank is not None else None,
            dflash_outputs=tuple(
                _allocate_tensor(torch, logical_type(value), self._device) for value in self._output_types[-2:]
            ) if single_token_entry and "dflash_tap_layers" in self.ir_module.metadata else (),
            verify_trace=trace,
            alternate_staging=alternate_staging,
            vmm_paged=vmm_paged,
            vmm_index=vmm_index,
            vmm_initial_bytes=vmm_initial_bytes,
        )
        state.kv_mapped_tokens = self._compute_kv_mapped_tokens(state)
        slots = self._slots
        if slots:
            first = len(self._function.parameters) - slots - 1
            state.token_states = tuple(GatedDeltaNetState(**{
                name: _allocate_tensor(torch, value, self._device, zero=True)
                for name, value in self._parameter_types[first + t].fields
            }) for t in range(slots))
            state.gdn_updates = GatedDeltaNetUpdates(_allocate_tensor(
                torch, self._parameter_types[-1].fields[0][1], self._device, zero=True))
        if self._kept_rows:
            state.kept_rows, state.gate_padding = (
                _allocate_tensor(torch, logical_type(value), self._device) for value in self._parameter_types[-2:])
            self.keep_tokens(state, self._tokens)
        if self._tokens > 1:
            taps = self._dflash_taps()
            last = len(self._output_types) - taps
            if slots:
                steps = self._output_types[last - len(self._tables) - 1:last - 1]
                state.history_steps = tuple(_allocate_tensor(torch, logical_type(value), self._device)
                                            for value in steps)
            state.hidden_streams = _allocate_tensor(torch, logical_type(self._output_types[last - 1]), self._device)
            if taps:
                state.dflash_taps = _allocate_tensor(torch, logical_type(self._output_types[-1]), self._device)
        if shared_state is None:
            self._states[id(state)] = state
        return state

    def _compute_kv_mapped_tokens(self, state) -> int:
        if state.vmm_paged is None or state.vmm_index is None:
            return self._capacity
        paged_block_bytes = prod(self._paged_config.storage_shape[1:]) * state.paged.kv_caches.element_size()
        index_block_bytes = prod(self._index_config.storage_shape[1:]) * state.index.kv_caches.element_size()
        paged_tokens = (state.vmm_paged.mapped_bytes // paged_block_bytes) * self._paged_config.block_size
        index_tokens = (state.vmm_index.mapped_bytes // index_block_bytes) * self._index_config.block_size
        return min(self._capacity, paged_tokens, index_tokens)

    def _dflash_taps(self):
        """1 when the verify step also returns the DFlash2 taps (its last output), else 0."""
        slots, tables = self._slots, len(self._tables)
        return len(self._output_types) - 5 - tables - slots - (tables if slots else 0) - (self._tokens > 1)

    def _call_shape(self, table):
        shape = tuple(table["host_shape"])
        return (getattr(self, "_tokens", 1) * shape[0], *shape[1:])

    def ensure_kv_capacity(self, state, needed_tokens: int) -> None:
        """Map additional physical VMM pages into fixed-VA KV caches without changing data_ptr or graphs."""
        self._require_loaded()
        if needed_tokens > self._capacity:
            raise RuntimeContractError("Host-staged context exceeds artifact cache capacity.")
        if state.vmm_paged is None or state.vmm_index is None:
            return
        if needed_tokens <= state.kv_mapped_tokens:
            return
        paged_blocks = min(
            self._paged_config.num_blocks,
            (needed_tokens + self._paged_config.block_size - 1) // self._paged_config.block_size,
        )
        index_blocks = min(
            self._index_config.num_blocks,
            (needed_tokens + self._index_config.block_size - 1) // self._index_config.block_size,
        )
        paged_block_bytes = prod(self._paged_config.storage_shape[1:]) * state.paged.kv_caches.element_size()
        index_block_bytes = prod(self._index_config.storage_shape[1:]) * state.index.kv_caches.element_size()
        need_paged = paged_blocks * paged_block_bytes
        need_index = index_blocks * index_block_bytes
        p_pages = state.vmm_paged.pages_needed_for(need_paged)
        i_pages = state.vmm_index.pages_needed_for(need_index)
        if p_pages + i_pages > 0:
            torch = _torch()
            tail_borrow = getattr(self, "_tail_borrow", None)
            use_borrow = False
            if tail_borrow is not None and tail_borrow.has_vmm:
                if tail_borrow.kv_pages_lent > 0:
                    use_borrow = True
                elif torch.device(self._device).type == "cuda":
                    need_vram = (p_pages + i_pages) * state.vmm_paged.granularity + 256 * 1024 * 1024
                    free_bytes, _ = torch.cuda.mem_get_info(self._device)
                    if free_bytes < need_vram:
                        torch.cuda.empty_cache()
                        free_bytes, _ = torch.cuda.mem_get_info(self._device)
                    use_borrow = free_bytes < need_vram
                else:
                    use_borrow = True
            borrow_fn = tail_borrow.borrow_kv_pages if use_borrow else None
            if p_pages > 0:
                state.vmm_paged.grow_to(need_paged, borrow_pages=borrow_fn)
            if i_pages > 0:
                state.vmm_index.grow_to(need_index, borrow_pages=borrow_fn)
            self._synchronize_device(torch)
        state.kv_mapped_tokens = self._compute_kv_mapped_tokens(state)

    def reset_state(self, state, *, preserve_graphs=False):
        """Restore the initial decode state using the existing fixed-VA device buffers."""
        self._require_loaded()
        torch = _torch()
        if preserve_graphs:
            if getattr(self, "_staging_device", True) and state.history_swapped:
                state.history, state.next_history = state.next_history, state.history
                state.history_swapped = False
        else:
            self._clear_cuda_graphs()
            self._clear_step_graphs()
        self._synchronize_device(torch)
        if any(host.nbytes > 64 << 20 for host, _, _ in (getattr(state, "prefill_staging", None) or ())):
            state.prefill_staging = None
            state.packed_q8_staging = None
        if state.vmm_paged is not None and state.vmm_index is not None:
            tail_borrow = getattr(self, "_tail_borrow", None)
            if state.vmm_paged.has_borrowed_pages or state.vmm_index.has_borrowed_pages:
                ret_fn = tail_borrow.return_kv_page if tail_borrow is not None and tail_borrow.has_vmm else None
                state.vmm_paged.shrink_to(state.vmm_initial_bytes[0], return_page=ret_fn)
                state.vmm_index.shrink_to(state.vmm_initial_bytes[1], return_page=ret_fn)
                if tail_borrow is not None:
                    tail_borrow.finish_kv_return()
                state.kv_mapped_tokens = self._compute_kv_mapped_tokens(state)
            state.vmm_paged.zero_mapped()
            state.vmm_index.zero_mapped()
        else:
            for cache in (state.paged, state.index):
                cache.kv_caches.zero_()
        state.gdn.convolution.zero_()
        state.gdn.recurrent.zero_()
        if getattr(state, "gdn_updates", None) is not None:
            state.gdn_updates.keep(0)
        for cache in (state.paged, state.index):
            cache.seq_lens.zero_()
            cache.slot_mapping.zero_()
            if (starts := getattr(cache, "query_start_loc", None)) is not None:
                starts[:1].zero_()
                starts[1:].fill_(1)
        for history in state.history:
            history.zero_()
        state.context[:] = [self._config["eos_token_id"]] * (self._config["ngram_size"] - 1)
        state.length = 0
        state.staged_token = None
        state.staged_token_value = None
        if getattr(self, "_staging_cuda", False):
            self._synchronize_device(torch)
