# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pack, upload and bind host table rows for prefill and verify."""

import os
from functools import partial
from math import prod

from flagmega.errors import RuntimeContractError
from flagmega.ir.schemas.states.speculative_verify import (
    is_transactional_verify,
    verify_uses_external_head,
)
from flagmega.runtime.core.tensor_abi import (
    _bind_ref_buffers,
    _torch,
)
from flagmega.runtime.hal import (
    make_event,
)
from flagmega.runtime.hal.nvidia.async_submit import cuda_async_submit
from flagmega.runtime.memory.host_tables.row_helpers import (
    _PackedVerifyRows,
)


class HostPrefillRows:
    """Pack, upload and bind host table rows for prefill and verify."""

    def _auto_device_ngram_table(self) -> bool:
        """Auto-enable GPU-resident FP8 n-gram tables on large-memory HIP devices (e.g. 64+ GiB APUs)."""
        cached = getattr(self, "_auto_device_ngram_decision", None)
        if cached is not None:
            return cached
        torch = _torch()
        if not getattr(torch.version, "hip", None) or torch.device(self._device).type != "cuda":
            self._auto_device_ngram_decision = False
            return False
        if any(not hasattr(table, "device_table") for table, _ in self._staged_rows):
            self._auto_device_ngram_decision = False
            return False
        table_bytes = sum(
            int(table._fp8[0].nbytes)
            for table, _ in self._staged_rows
            if getattr(table, "_fp8", None) is not None
        )
        if table_bytes <= 0:
            self._auto_device_ngram_decision = False
            return False
        try:
            props = torch.cuda.get_device_properties(self._device)
            total_bytes = int(getattr(props, "total_memory", 0) or 0)
            free_bytes, _ = torch.cuda.mem_get_info(self._device)
        except RuntimeError:
            self._auto_device_ngram_decision = False
            return False
        decision = total_bytes >= (64 << 30) and int(free_bytes) >= table_bytes + (8 << 30)
        self._auto_device_ngram_decision = decision
        return decision

    def _device_tables(self):
        """FP8 n-gram tables held on device (explicit FLAGMEGA_DEVICE_NGRAM_TABLE=1, or auto on 64+ GiB HIP)."""
        flag = os.environ.get("FLAGMEGA_DEVICE_NGRAM_TABLE")
        if flag == "0" or not self._staging_cuda or not self._staged_rows:
            return None
        if any(not hasattr(table, "device_table") for table, _ in self._staged_rows):
            return None
        if flag != "1" and not self._auto_device_ngram_table():
            return None
        tables = [table.device_table(self._device) for table, _ in self._staged_rows]
        return None if any(table is None for table in tables) else tables

    def _stage_rows_on_device(self, token, state, tables):
        torch = _torch()
        tokens = token if isinstance(token, list) else [token]
        for (table, _), (rows_u8, values), row in zip(self._staged_rows, tables, state.rows, strict=True):
            context, indices = list(state.context), []
            for value in tokens:
                indices.extend(table.device_rows(value, context))
                if context:
                    context = [*context[1:], value]
            buffers = table.__dict__.setdefault("_index_buffers", {})
            count = len(indices)
            if count not in buffers:
                slots = [
                    (
                        torch.empty(count, dtype=torch.int64, pin_memory=True),
                        make_event(torch, self._device),
                    )
                    for _ in range(2)
                ]
                buffers[count] = [
                    slots,
                    torch.empty(count, dtype=torch.int64, device=self._device),
                    0,
                ]
            entry = buffers[count]
            slot_idx = entry[2]
            entry[2] = (slot_idx + 1) % len(entry[0])
            pinned, ready = entry[0][slot_idx]
            index = entry[1]
            ready.synchronize()
            pinned.numpy()[:] = indices
            index.copy_(pinned, non_blocking=True)
            ready.record()
            codes = rows_u8.index_select(0, index)
            row.view(-1).copy_(values.index_select(0, codes.view(-1).to(torch.int32)))
        return ("device", None)

    def _prefill_arguments(self, runtime, input_ids, rows, logits, next_token, state, *, dflash_outputs=()):
        function = runtime.buffer_plan.function_map[runtime.ir_module.entry]
        params, outputs = function.parameters, function.outputs
        head_outputs = 0 if verify_uses_external_head(runtime.ir_module.metadata) else 2
        bindings = {params[0][1][0]: input_ids}
        if head_outputs:
            bindings.update({outputs[0][1][0]: logits, outputs[1][1][0]: next_token})
        references = self._state_reference_values(state)
        for index, values in enumerate(references):
            for node, buffers in (params[index + 1], outputs[index + head_outputs]):
                bindings.update(_bind_ref_buffers(runtime.ir_module.node_map[node].type, buffers, values))
        for row, (_, descriptor) in zip(rows, self._staged_rows, strict=True):
            bindings[params[descriptor["rows_parameter_index"]][1][0]] = row
        next_history = state.next_history
        if self._tables and is_transactional_verify(runtime.ir_module.metadata):
            next_history = (state.verify_trace.ple_output,)
        for index, (_, descriptor) in enumerate(self._tables):
            bindings[params[descriptor["history_parameter_index"]][1][0]] = state.history[index]
            output_index = descriptor["next_history_output_index"] - (2 - head_outputs)
            bindings[outputs[output_index][1][0]] = next_history[index]
        if dflash_outputs:
            count = 1 if runtime.ir_module.metadata.get("prefill_taps_only") is True else 2
            bindings.update((buffers[0], tensor) for (_, buffers), tensor in
                            zip(outputs[-count:], dflash_outputs, strict=True))
        return runtime._external_values(bindings)

    def _prefill_layout(self, size):
        torch = _torch()
        specs = [(torch.int32, ())]
        specs.extend((getattr(torch, descriptor["host_dtype"]), (descriptor["host_shape"][1],))
                     for _, descriptor in self._staged_rows)
        extent = 0
        views = []
        for dtype, widths in specs:
            start = -(-extent // 256) * 256
            shape = (size, *widths)
            extent = start + prod(shape) * dtype.itemsize
            views.append((start, extent, dtype, shape))
        return views, extent

    def _ensure_prefill_staging(self, state, capacity, *, slots=2, device_slab=None, shared_device=False,
                               extent=None):
        torch = _torch()
        if extent is None:
            _, extent = self._prefill_layout(capacity)
        aligned = -(-extent // 256) * 256
        if device_slab is not None:
            packed_bytes = self._packed_prefill_staging_nbytes(capacity)
            if device_slab.numel() < slots * aligned + packed_bytes:
                raise RuntimeContractError("Borrowed prefill staging slab is smaller than required capacity.")
            existing = state.prefill_staging
            if existing is None or len(existing) != slots or existing[0][0].numel() < extent:
                hosts_events = [
                    (
                        torch.empty(extent, dtype=torch.uint8, device="cpu", pin_memory=self._staging_cuda),
                        make_event(torch, self._device) if self._staging_device else None,
                    )
                    for _ in range(slots)
                ]
            else:
                hosts_events = [(host, event) for host, _, event in existing]
            state.prefill_staging = tuple(
                (host, device_slab.narrow(0, slot * aligned, extent), event)
                for slot, (host, event) in enumerate(hosts_events)
            )
            if packed_bytes:
                state.packed_q8_staging = device_slab.narrow(0, slots * aligned, packed_bytes)
            return state.prefill_staging
        if state.prefill_staging is None or state.prefill_staging[0][0].numel() < extent:
            buffers = []
            for _ in range(slots):
                host = torch.empty(extent, dtype=torch.uint8, device="cpu", pin_memory=self._staging_cuda)
                if shared_device and buffers:
                    device = buffers[0][1]
                else:
                    device = torch.empty_like(host, device=self._device) if self._staging_device else host
                event = make_event(torch, self._device) if self._staging_device else None
                buffers.append((host, device, event))
            state.prefill_staging = tuple(buffers)
        return state.prefill_staging

    def _packed_prefill_staging_nbytes(self, capacity):
        from flagmega.runtime.host_staged.decode_entry import packed_prefill_staging_nbytes

        if not self._staging_cuda or self.manifest.get("target") != "nvidia-sm120":
            return 0
        return packed_prefill_staging_nbytes(self.manifest.get("host_staging") or {}, capacity)

    def _prefill_packed_q8(self, descriptor, size):
        return (size >= 2 and self._staging_cuda and self.manifest.get("target") == "nvidia-sm120"
                and descriptor.get("encoding") == "q8_0" and descriptor["host_dtype"] == "bfloat16")

    def _prefill_rows_host(self, tokens, context, state, capacity, slot=0):
        host, _, event = self._ensure_prefill_staging(state, capacity)[slot]
        if event is not None:
            event.synchronize()
        views, extent = self._gather_prefill_rows(tokens, context, host)
        return views, extent, slot

    def _gather_prefill_rows(self, tokens, context, host, *, layout=None):
        size = tokens.numel()
        views, extent = self._prefill_layout(size) if layout is None else layout
        start, end, dtype, shape = views[0]
        host[start:end].view(dtype).view(shape).copy_(tokens)
        for (table, descriptor), (start, end, dtype, shape) in zip(self._staged_rows, views[1:], strict=True):
            if self._prefill_packed_q8(descriptor, size):
                stride = table.packed_token_bytes
                raw = host[start:start + size * stride].view(size, stride)
                table.gather_packed_batch_into(tokens, context, raw)
            else:
                table.gather_batch_into(tokens, context, host[start:end].view(dtype).view(shape))
        return views, extent

    def _prefill_rows_commit(self, views, extent, state, slot=0, *, host_source=None):
        host, device, event = state.prefill_staging[slot]
        source = host if host_source is None else host_source
        device_views = tuple(device[start:end].view(dtype).view(shape) for start, end, dtype, shape in views)
        ids, *rows = device_views
        if event is not None:
            packed = tuple(self._prefill_packed_q8(descriptor, ids.numel()) for _, descriptor in self._staged_rows)
            try:
                if any(packed):
                    staging = getattr(state, "packed_q8_staging", None)
                    nbytes = self._packed_prefill_staging_nbytes(ids.numel())
                    if staging is None or staging.numel() < nbytes:
                        staging = state.packed_q8_staging = device.new_empty(nbytes)
                    self._commit_packed_prefill_rows(source, device, views, ids, rows, packed, staging)
                else:
                    device[:extent].copy_(source[:extent], non_blocking=True)
            finally:
                if host_source is None:
                    event.record()
        elif host_source is not None:
            device[:extent].copy_(source[:extent])
        return ids, rows

    def _commit_packed_prefill_rows(self, host, device, views, ids, rows, packed, staging):
        from flagmega.runtime.memory.host_tables.q8_dequant import q8_0_rows_to_bf16

        end_ids = views[0][1]
        device[:end_ids].copy_(host[:end_ids], non_blocking=True)
        for (table, _), view, output, raw in zip(self._staged_rows, views[1:], rows, packed, strict=True):
            start, end, _, _ = view
            if raw:
                stride = table.packed_token_bytes
                source = host[start:start + ids.numel() * stride].view(ids.numel(), stride)
                chunk_rows = staging.numel() // stride
                if chunk_rows == 0:
                    raise RuntimeContractError("Packed prefill staging cannot hold one row.")
                for begin in range(0, ids.numel(), chunk_rows):
                    chunk = source[begin:begin + chunk_rows]
                    staged = staging[:chunk.numel()].view_as(chunk)
                    staged.copy_(chunk, non_blocking=True)
                    q8_0_rows_to_bf16(staged, output[begin:begin + chunk_rows])
            else:
                device[start:end].copy_(host[start:end], non_blocking=True)

    def _create_packed_verify_rows(self, size):
        packed_sizes = (0, *(table.packed_token_bytes * size if self._prefill_packed_q8(descriptor, size) else 0
                             for table, descriptor in self._staged_rows))
        if not any(packed_sizes):
            return None

        from flagmega.runtime.memory.host_tables.q8_dequant import q8_0_rows_to_bf16

        torch = _torch()
        views, _ = self._prefill_layout(size)
        # Keep the upload's IDs and raw rows aligned and the packed tables contiguous.
        extent = 0
        layout = list(views)
        for index, ((start, end, dtype, shape), packed_size) in enumerate(zip(views, packed_sizes, strict=True)):
            if not packed_size:
                extent = -(-extent // 256) * 256
                layout[index] = extent, extent + end - start, dtype, shape
                extent += end - start
        packed_start = -(-extent // 256) * 256
        extent = packed_start
        for index, packed_size in enumerate(packed_sizes):
            if packed_size:
                _, _, dtype, shape = layout[index]
                layout[index] = extent, extent + packed_size, dtype, shape
                extent += packed_size

        upload = torch.empty(extent, dtype=torch.uint8, device=self._device)
        decoded = torch.empty(sum(packed_sizes) // 34 * 32, dtype=torch.bfloat16, device=self._device)
        outputs = []
        decoded_start = 0
        for (start, end, dtype, shape), packed_size in zip(layout, packed_sizes, strict=True):
            if packed_size:
                decoded_end = decoded_start + prod(shape)
                outputs.append(decoded[decoded_start:decoded_end].view(shape))
                decoded_start = decoded_end
            else:
                outputs.append(upload[start:end].view(dtype).view(shape))
        hosts = tuple(
            (torch.empty(extent, dtype=torch.uint8, device="cpu", pin_memory=True), make_event(torch, self._device))
            for _ in range(2)
        )
        ids, *rows = outputs
        packed = upload[packed_start:]
        return _PackedVerifyRows((tuple(layout), extent), hosts, upload, packed, decoded, ids,
                                 tuple(rows), (packed, decoded), partial(q8_0_rows_to_bf16, packed, decoded))

    def _upload_packed_verify_rows(self, tokens, context, staging, slot, transaction):
        host, event = staging.hosts[slot]
        reuse = event.query()
        source = host if reuse else _torch().empty_like(host, pin_memory=True)
        ready = event.cuda_event if reuse else None
        self._gather_prefill_rows(tokens, context, source, layout=staging.layout)
        if ready:
            stream = _torch()._C._cuda_getCurrentRawStream(staging.upload.get_device())
            driver = cuda_async_submit()
            driver.check(driver.cuMemcpyHtoDAsync_v2(
                staging.upload.data_ptr(), source.data_ptr(), source.nbytes, stream,
            ))
            driver.check(driver.cuEventRecord(ready, stream))
        else:
            staging.upload.copy_(source, non_blocking=True)
            if reuse:
                event.record()
        transaction.replay(
            "packed_q8", staging.decode_bindings,
            staging.unpack, stable_bindings=True,
        )
        return staging.ids, staging.rows

    def _verify_rows_commit(self, views, state, slot, source):
        host, device, event = state.prefill_staging[slot]
        binding = state.unpacked_verify_rows
        if binding is None or device is not binding[0]:
            ids, *rows = (device[start:end].view(dtype).view(shape) for start, end, dtype, shape in views)
            binding = state.unpacked_verify_rows = device, ids, tuple(rows)
        if source is not device:
            device[:views[-1][1]].copy_(source[:views[-1][1]], non_blocking=self._staging_device)
        if source is host and event is not None:
            event.record()
        return binding[1], binding[2]

    def _prefill_rows(self, tokens, context, state, capacity, *, fresh_host=False, host_slot=None):
        if host_slot is not None:
            if state.packed_verify_rows is None:
                state.packed_verify_rows = self._create_packed_verify_rows(tokens.numel())
            if state.packed_verify_rows is not None:
                return self._upload_packed_verify_rows(tokens, context, state.packed_verify_rows, host_slot, state)
            # Keep one set of device pointers for replay and alternate the pinned DMA sources.
            layout = self._prefill_layout(tokens.numel())
            capacity_extent = layout[1] if tokens.numel() == capacity else None
            host, _, event = self._ensure_prefill_staging(
                state, capacity, shared_device=True, extent=capacity_extent,
            )[host_slot]
            if event is not None and not event.query():
                # The caching pinned allocator retains this overflow buffer until its DMA completes.
                host = _torch().empty_like(host, pin_memory=self._staging_cuda)
            views, _ = self._gather_prefill_rows(tokens, context, host, layout=layout)
            return self._verify_rows_commit(views, state, host_slot, host)
        if fresh_host:
            host, _, _ = self._ensure_prefill_staging(state, capacity, shared_device=True)[0]
            # The caching pinned allocator retains the upload source until DMA is done.
            source = _torch().empty_like(host, pin_memory=self._staging_cuda)
            views, extent = self._gather_prefill_rows(tokens, context, source)
            return self._prefill_rows_commit(views, extent, state, host_source=source)
        views, extent, slot = self._prefill_rows_host(tokens, context, state, capacity, slot=0)
        return self._prefill_rows_commit(views, extent, state, slot=slot)

    def _stage_rows(self, token, state):
        tables = self._device_tables()
        if tables is not None:
            return self._stage_rows_on_device(token, state, tables)
        alternate = getattr(state, "alternate_staging", None)
        if alternate is not None and state.use_alternate_staging:
            pinned_rows, pinned_bytes, complete = alternate
        else:
            pinned_rows, pinned_bytes, complete = state.pinned_rows, state.pinned_bytes, state.staging_complete
        if complete is not None and not complete.query():
            # Wait for the DMA using this slot. The previous step has its own slot.
            complete.synchronize()
        if isinstance(token, list):
            context = list(state.context)
            for t, value in enumerate(token):
                for i, (table, _) in enumerate(self._staged_rows):
                    size = len(pinned_bytes[i]) // len(token)
                    table.gather_into(value, context, pinned_bytes[i][t * size:(t + 1) * size])
                if context:
                    context = [*context[1:], value]
        else:
            for i, (table, _) in enumerate(self._staged_rows):
                table.gather_into(token, state.context, pinned_bytes[i])
        if alternate is not None:
            state.use_alternate_staging = not state.use_alternate_staging
        return pinned_rows, complete

    def _copy_rows(self, state, staging):
        if isinstance(staging[0], str):
            return
        if getattr(self, "_staging_device", True):
            pinned_rows, complete = staging
            try:
                if (self._staging_cuda and pinned_rows is state.pinned_rows and state.rows is state.slab_rows
                        and all(row.data_ptr() == ptr
                                for row, ptr in zip(state.rows, state.slab_row_pointers, strict=True))):
                    state.row_slab.copy_(state.pinned_row_slab, non_blocking=True)
                else:
                    for row, pinned in zip(state.rows, pinned_rows, strict=True):
                        row.copy_(pinned, non_blocking=True)
            finally:
                complete.record()
