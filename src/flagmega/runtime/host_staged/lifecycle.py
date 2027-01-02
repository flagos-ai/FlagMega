# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Allocate, reset and resize host-staged sequence state."""

from math import prod

from flagmega.abi.states.gdn import GatedDeltaNetUpdates
from flagmega.errors import RuntimeContractError
from flagmega.ir import logical_type
from flagmega.runtime.core.tensor_abi import (
    _allocate_tensor,
    _runtime_tensor_shape,
    _torch,
    _torch_dtype,
)
from flagmega.runtime.hal import (
    device_namespace,
    make_event,
)
from flagmega.runtime.host_staged.state import HostStagedDecodeState
from flagmega.runtime.states import GatedDeltaNetState, create_paged_attention_state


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
                from flagmega.runtime.host_staged.verify_state import VerifyTraceArena

                trace_tokens = dict(self._parameter_types[1].fields)["gdn_conv_qkv"].shape[1].fixed_value
                trace = VerifyTraceArena(
                    device=self._device, ple_output=True, tokens=trace_tokens, ple_ring=trace_tokens > 8,
                    has_index=self._has_index, has_ple=bool(self._tables),
                )
        param_base = 1 + self._state_count
        histories = tuple(
            logical_type(value) for value in self._parameter_types[param_base + 1:param_base + 2 * len(self._tables):2]
        )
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
            vmm_device = self._vmm_device(torch)
            paged_state, vmm_paged, paged_bytes = self._allocate_cache(torch, self._paged_config, vmm_device)
            if paged_state is not None and trace is not None:
                backing = torch.zeros(8, dtype=torch.int32, device=self._device)
                paged_state.seq_lens = backing[:1]
                paged_state._tree_meta_backing = backing
            try:
                index_state, vmm_index, index_bytes = self._allocate_cache(torch, self._index_config, vmm_device)
            except BaseException:
                if vmm_paged is not None:
                    vmm_paged.close()
                raise
            vmm_initial_bytes = (paged_bytes, index_bytes)
            history_tensors = tuple(_allocate_tensor(torch, value, self._device, zero=True) for value in histories)
            next_history_tensors = tuple(_allocate_tensor(torch, value, self._device) for value in histories)
        input_ids_type = logical_type(self._parameter_types[0])
        single_token_entry = input_ids_type.shape[0].value == 1
        state = HostStagedDecodeState(
            gdn, paged_state, index_state,
            history_tensors,
            next_history_tensors,
            [self._config["eos_token_id"]] * max(0, self._config.get("ngram_size", 0) - 1),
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
            ) if self._staging_cuda and getattr(self, "_expert_bank", None) is not None else None,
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

    def _vmm_device(self, torch):
        if not self._staging_cuda:
            return None
        from flagmega.runtime.memory.vmm import vmm_supported

        device = torch.device(self._device).index or 0
        return device if vmm_supported(device) else None

    def _allocate_cache(self, torch, config, vmm_device):
        if config is None:
            return None, None, 0
        if vmm_device is None:
            return create_paged_attention_state(config, device=self._device), None, 0
        from flagmega.runtime.memory.vmm import VmmBuffer

        dtype = getattr(torch, config.cache_dtype.value)
        block_bytes = prod(config.storage_shape[1:]) * dtype.itemsize
        initial_bytes = min(24, config.num_blocks) * block_bytes
        vmm = VmmBuffer(vmm_device, config.num_blocks * block_bytes)
        try:
            vmm.grow_to(initial_bytes)
            pool = vmm.tensor.view(dtype).view(config.storage_shape)
            cache = create_paged_attention_state(config, device=self._device, pool=pool)
        except BaseException:
            vmm.close()
            raise
        return cache, vmm, initial_bytes

    def _vmm_caches(self, state):
        for config, cache, vmm, initial in (
            (self._paged_config, state.paged, state.vmm_paged, state.vmm_initial_bytes[0]),
            (self._index_config, state.index, state.vmm_index, state.vmm_initial_bytes[1]),
        ):
            if vmm is not None:
                yield config, vmm, initial, prod(config.storage_shape[1:]) * cache.kv_caches.element_size()

    def _compute_kv_mapped_tokens(self, state) -> int:
        if state.vmm_paged is None:
            return self._capacity
        mapped = (
            vmm.mapped_bytes // block_bytes * config.block_size
            for config, vmm, _, block_bytes in self._vmm_caches(state)
        )
        return min(self._capacity, *mapped)

    def _dflash_taps(self):
        """1 when the verify step also returns the DFlash2 taps (its last output), else 0."""
        slots, tables = self._slots, len(self._tables)
        out_base = 2 + self._state_count
        return len(self._output_types) - out_base - tables - slots - (tables if slots else 0) - (self._tokens > 1)

    def _call_shape(self, table):
        shape = tuple(table["host_shape"])
        return (getattr(self, "_tokens", 1) * shape[0], *shape[1:])

    def ensure_kv_capacity(self, state, needed_tokens: int) -> None:
        """Map additional physical VMM pages into fixed-VA KV caches without changing data_ptr or graphs."""
        self._require_loaded()
        if needed_tokens > self._capacity:
            raise RuntimeContractError("Host-staged context exceeds artifact cache capacity.")
        if state.vmm_paged is None or needed_tokens <= state.kv_mapped_tokens:
            return
        growth = []
        for config, vmm, _, block_bytes in self._vmm_caches(state):
            blocks = min(config.num_blocks, (needed_tokens + config.block_size - 1) // config.block_size)
            needed_bytes = blocks * block_bytes
            if pages := vmm.pages_needed_for(needed_bytes):
                growth.append((vmm, needed_bytes, pages))
        if growth:
            torch = _torch()
            tail_borrow = getattr(self, "_tail_borrow", None)
            use_borrow = False
            if tail_borrow is not None and tail_borrow.has_vmm:
                if tail_borrow.kv_pages_lent > 0:
                    use_borrow = True
                elif (ns := device_namespace(torch, self._device)) is not None:
                    need_vram = sum(pages * vmm.granularity for vmm, _, pages in growth) + 256 * 1024 * 1024
                    free_bytes, _ = ns.mem_get_info(self._device)
                    if free_bytes < need_vram:
                        ns.empty_cache()
                        free_bytes, _ = ns.mem_get_info(self._device)
                    use_borrow = free_bytes < need_vram
                else:
                    use_borrow = True
            borrow_fn = tail_borrow.borrow_kv_pages if use_borrow else None
            for vmm, needed_bytes, _ in growth:
                vmm.grow_to(needed_bytes, borrow_pages=borrow_fn)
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
        caches = tuple(self._vmm_caches(state)) if state.vmm_paged is not None else ()
        if any(vmm.has_borrowed_pages for _, vmm, _, _ in caches):
            tail_borrow = getattr(self, "_tail_borrow", None)
            ret_fn = tail_borrow.return_kv_page if tail_borrow is not None and tail_borrow.has_vmm else None
            for _, vmm, initial, _ in caches:
                vmm.shrink_to(initial, return_page=ret_fn)
            if tail_borrow is not None:
                tail_borrow.finish_kv_return()
            state.kv_mapped_tokens = self._compute_kv_mapped_tokens(state)
        for _, vmm, _, _ in caches:
            vmm.zero_mapped()
        for cache, vmm in ((state.paged, state.vmm_paged), (state.index, state.vmm_index)):
            if cache is not None and vmm is None:
                cache.kv_caches.zero_()
        state.gdn.convolution.zero_()
        state.gdn.recurrent.zero_()
        if getattr(state, "gdn_updates", None) is not None:
            state.gdn_updates.keep(0)
        for cache in (state.paged, state.index):
            if cache is None:
                continue
            backing = getattr(cache, "_tree_meta_backing", cache.seq_lens)
            backing.zero_()
            cache.slot_mapping.zero_()
            if (starts := getattr(cache, "query_start_loc", None)) is not None:
                starts[:1].zero_()
                starts[1:].fill_(1)
        trace = getattr(state, "verify_trace", None)
        if trace is not None:
            trace.tree_meta.zero_()
            trace._active_tree = None
        for history in state.history:
            history.zero_()
        state.context[:] = [self._config["eos_token_id"]] * max(0, self._config.get("ngram_size", 0) - 1)
        state.length = 0
        state.staged_token = None
        state.staged_token_value = None
        if getattr(self, "_staging_cuda", False):
            self._synchronize_device(torch)
