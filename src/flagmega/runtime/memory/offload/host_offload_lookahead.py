# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and launch dense copy-ahead schedules."""

import ctypes
import os

from flagmega.abi.programs.routed_experts import GROUPED_ACTIVATION_ROWS
from flagmega.errors import RuntimeContractError
from flagmega.runtime.memory.offload.host_offload_plan import COPY_AHEAD_MIN_TOKENS, QUANTIZE_STRIPES


class HostOffloadLookahead:
    """Build and launch dense copy-ahead schedules."""

    @staticmethod
    def phase_grid(phase, grid, experts):
        return (QUANTIZE_STRIPES, experts, 1) if phase == 5 else grid

    def _copied_event(self, bank):
        return self.cold_copied[bank] if isinstance(self.cold_copied, tuple) else self.cold_copied

    def _submit_slot_copies(self, bank, sources, copy, cached=()):
        staging = self.staging[bank].data_ptr()
        start = 0
        while start < len(sources):
            if start < len(cached) and sources[start] == cached[start]:
                start += 1
                continue
            end = start + 1
            while (end < len(sources) and sources[end] == sources[end - 1] + self.slot_bytes
                   and (end >= len(cached) or sources[end] != cached[end])):
                end += 1
            self._check(self._copy_to_device(
                staging + start * self.slot_bytes,
                self.host_base + sources[start],
                (end - start) * self.slot_bytes,
                copy.cuda_stream,
            ))
            start = end

    def _submit_chunk_copy(self, bank, sources, host_map, slot_len, copy, cached=()):
        self._submit_slot_copies(bank, sources, copy, cached)
        self._check(self._copy_to_device(
            self.stage_map[bank].data_ptr(), host_map, 4 * slot_len, copy.cuda_stream,
        ))

    def _enqueue_next_lookahead(self, state):
        if state["enqueued"] >= len(state["queue"]):
            return
        group_index, sources, host_map, slot_len = state["queue"][state["enqueued"]]
        state["enqueued"] += 1
        num_banks = getattr(self, "num_banks", 2)
        bank = state["next_bank"]
        state["next_bank"] = (bank + 1) % num_banks
        copy = self.copy_stream
        self._wait_to_write_bank(bank)
        self._submit_chunk_copy(bank, sources, host_map, slot_len, copy)
        self._copied_event(bank).record(copy)
        state["in_flight"].append((group_index, bank, len(sources), host_map))

    def _copy_ahead_enabled(self):
        tokens = getattr(self, "_active_tokens", None)
        setting = os.environ.get("FLAGMEGA_PREFILL_COPY_AHEAD")
        return setting == "1" or (setting is None and tokens is not None and tokens >= COPY_AHEAD_MIN_TOKENS)

    def _active_projections(self, kernels):
        # Every wave before down projects and quantizes one contiguous route range.
        # The down launch still consumes the complete active route prefix.
        tokens = getattr(self, "_active_tokens", None)
        if len(kernels) <= 3 or tokens is None:
            return kernels
        waves = -(-(tokens * self.top_k) // GROUPED_ACTIVATION_ROWS)
        if getattr(self, "_packed_activation", False) and waves > 1:
            return kernels
        return (*kernels[:-1][:2 * waves], kernels[-1])

    def _cold_projections(self, kernels, expert_ids):
        if getattr(self, "_packed_activation", False) and len(expert_ids) <= 64:
            def prefix(expert):
                value = self._offsets[expert]
                return ~value if value < 0 else value

            routes = sum(prefix(expert + 1) - prefix(expert) for expert in expert_ids)
            if routes <= GROUPED_ACTIVATION_ROWS:
                return (*kernels[:2], kernels[-1])
        return self._active_projections(kernels)

    def _launch_lookahead(self, index, compute, launch, state):
        layer, prefix, resident, cold = self.groups[index]
        launch(prefix)
        chunks = state["counts"].get(index, 0)
        packed = getattr(self, "_packed_activation", False) and chunks > 0
        if packed:
            self._snapshot_sparse(layer, compute, self._readback_stream, admit_enabled=False)
        warm_clock = getattr(self, "_warm_clock", False)
        if warm_clock:
            self._plan_clock_warmup(layer)
        launch(index + 1)
        launch(index + 2)
        for kernel in self._active_projections(resident):
            launch(kernel)
        if packed:
            self.offsets_ready.synchronize()
        for _ in range(chunks):
            group_index, bank, cold_count, host_map = state["in_flight"].pop(0)
            if group_index != index:
                raise RuntimeContractError(
                    f"Lookahead cold stage group mismatch: expected {index}, got {group_index}."
                )
            compute.wait_event(self._copied_event(bank))
            expert_ids = ((ctypes.c_int32 * cold_count).from_address(host_map + 4 * self.experts)
                          if packed else ())
            projections = (self._cold_projections(cold[bank], expert_ids) if packed
                           else self._active_projections(cold[bank]))
            for kernel in projections:
                if getattr(kernel, "_accepts_stage_weights", False):
                    launch(kernel, cold_count=cold_count, stage_weights=self.staging[bank])
                else:
                    launch(kernel, cold_count=cold_count)
            if warm_clock:
                self._copy_clock_warmup(layer, bank, cold_count)
            self.cold_consumed[bank].record(compute)
            self._bank_in_use.add(bank)
            self._enqueue_next_lookahead(state)
        if warm_clock and chunks:
            self._publish_clock_warmup(layer)
