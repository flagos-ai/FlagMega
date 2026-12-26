# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copy active NVFP4 expert slots from the pinned bank while resident MMA runs."""

import ctypes
import os

from flagmega.errors import RuntimeContractError
from flagmega.runtime.memory.expert_cache import (
    _profile_ranks,
)
from flagmega.runtime.memory.offload.host_offload_admission import HostOffloadAdmission
from flagmega.runtime.memory.offload.host_offload_lookahead import HostOffloadLookahead
from flagmega.runtime.memory.offload.host_offload_plan import COPY_AHEAD_EXPERTS as COPY_AHEAD_EXPERTS
from flagmega.runtime.memory.offload.host_offload_plan import COPY_AHEAD_MIN_TOKENS as COPY_AHEAD_MIN_TOKENS
from flagmega.runtime.memory.offload.host_offload_plan import LOOKAHEAD_TOKEN_THRESHOLD as LOOKAHEAD_TOKEN_THRESHOLD
from flagmega.runtime.memory.offload.host_offload_plan import MAX_SPARSE_ADMIT_PER_LAYER as MAX_SPARSE_ADMIT_PER_LAYER
from flagmega.runtime.memory.offload.host_offload_plan import MAX_STAGE_SLOTS as MAX_STAGE_SLOTS
from flagmega.runtime.memory.offload.host_offload_plan import PREFILL_ADMIT_MAX_TOKENS as PREFILL_ADMIT_MAX_TOKENS
from flagmega.runtime.memory.offload.host_offload_plan import QUANTIZE_STRIPES as QUANTIZE_STRIPES
from flagmega.runtime.memory.offload.host_offload_plan import STAGE_SLOTS as STAGE_SLOTS
from flagmega.runtime.memory.offload.host_offload_plan import _active_cold, _admit_token_limit
from flagmega.runtime.memory.offload.host_offload_plan import cold_chunks as cold_chunks
from flagmega.runtime.memory.offload.host_offload_plan import cold_stage_enabled as cold_stage_enabled
from flagmega.runtime.memory.offload.host_offload_plan import cold_stage_groups as cold_stage_groups
from flagmega.runtime.memory.offload.host_offload_plan import dense_cold_chunks as dense_cold_chunks
from flagmega.runtime.memory.offload.host_offload_plan import lookahead_threshold as lookahead_threshold
from flagmega.runtime.memory.offload.host_offload_plan import prefill_expert_admit as prefill_expert_admit


class ColdExpertPrefillStager(HostOffloadAdmission, HostOffloadLookahead):
    def __init__(self, torch, device, mapped_bank, layout, groups, *,
                 expert_offsets=None, fixed_tokens=None,
                 resident_base=None, layer_desc=None, original_cold_bytes=0,
                 staging_buffer=None, num_banks=None, stage_slots=None):
        self.groups = groups
        self._packed_activation = any(
            getattr(cold, "flagmega_packed_activation", False)
            for _, _, phases in groups.values() for _, _, _, _, cold in phases
        )
        self.ordered_groups = tuple(sorted(groups))
        self.experts = layout.num_experts
        self.layers = layout.num_layers
        self.top_k = layout.top_k
        self.slot_bytes = layout.slot_bytes
        if staging_buffer is not None:
            if num_banks is None or stage_slots is None:
                raise RuntimeContractError("Borrowed cold staging requires explicit num_banks and stage_slots.")
            need_bytes = num_banks * stage_slots * self.slot_bytes
            if staging_buffer.numel() * staging_buffer.element_size() < need_bytes:
                raise RuntimeContractError("Borrowed cold staging buffer is smaller than requested bank capacity.")
            self.num_banks = int(num_banks)
            self.stage_slots = int(stage_slots)
            self.max_banks = self.num_banks
            self.max_stage_slots = self.stage_slots
            self.staging = tuple(
                staging_buffer.narrow(0, bank * self.stage_slots * self.slot_bytes,
                                      self.stage_slots * self.slot_bytes)
                for bank in range(self.num_banks)
            )
        else:
            free_bytes = 0
            if torch.cuda.is_available():
                try:
                    free_bytes, _ = torch.cuda.mem_get_info(device)
                except RuntimeError:
                    free_bytes = 0
            # Prefer 4 staging banks x 32 slots (128 slots ~= 227 MiB) so copy_stream
            # continuously prefetches cold experts across layer boundaries without stalling
            # compute on PCIe bubbles. Fall back gracefully when VRAM is tighter.
            picked_banks, picked_slots = 2, STAGE_SLOTS
            for cand_banks, cand_slots in (
                (4, MAX_STAGE_SLOTS), (4, 24), (4, 16),
                (2, MAX_STAGE_SLOTS), (2, 16), (2, STAGE_SLOTS),
            ):
                if free_bytes >= cand_banks * cand_slots * self.slot_bytes + 64 * 1024 * 1024:
                    picked_banks, picked_slots = cand_banks, cand_slots
                    break
            self.num_banks = picked_banks
            self.stage_slots = picked_slots
            self.max_banks = self.num_banks
            self.max_stage_slots = self.stage_slots
            self.staging = torch.empty((self.num_banks, self.stage_slots * self.slot_bytes),
                                       dtype=torch.uint8, device=device).unbind()
        self.sources = mapped_bank.cold_slot_sources
        self.host_base = mapped_bank.host_address
        self.expert_offsets = expert_offsets
        self.fixed_tokens = fixed_tokens
        self.copy_stream = torch.cuda.Stream(device=device)
        self.routes_ready = torch.cuda.Event()
        self.offsets_ready = torch.cuda.Event()
        self.cold_copied = tuple(torch.cuda.Event() for _ in range(self.num_banks))
        self.cold_consumed = tuple(torch.cuda.Event() for _ in range(self.num_banks))
        self.allocation_ready = torch.cuda.Event()
        # Offset snapshots and slot maps have disjoint device storage. The copy
        # stream may read the snapshot while resident kernels use the bank.
        self.snapshot = torch.empty(self.experts + 1, dtype=torch.int32, device=device)
        self.stage_map = torch.empty((self.num_banks, self.experts + self.stage_slots),
                                     dtype=torch.int32, device=device).unbind()
        self.allocation_ready.record(torch.cuda.current_stream(device))
        self.host_offsets = torch.empty(self.experts + 1, dtype=torch.int32, pin_memory=True)
        min_slots = min(self.stage_slots, STAGE_SLOTS)
        self._chunks_per_layer = (self.experts + min_slots - 1) // min_slots
        self.host_maps = torch.empty((len(self.sources), self._chunks_per_layer, self.experts + self.stage_slots),
                                     dtype=torch.int32, pin_memory=True)
        self._offsets = (ctypes.c_int32 * (self.experts + 1)).from_address(self.host_offsets.data_ptr())
        self._map_stride = self.host_maps.shape[-1] * self.host_maps.element_size()
        if expert_offsets is not None:
            self.host_expert_offsets = torch.empty((self.layers, self.experts, 2),
                                                   dtype=torch.int64, pin_memory=True)
            self._expert_offsets = (ctypes.c_int64 * (self.layers * self.experts * 2)).from_address(
                self.host_expert_offsets.data_ptr(),
            )
        else:
            self.host_expert_offsets = None
            self._expert_offsets = None
        self._lookahead = None
        self._active_tokens = None
        self._readback_stream = torch.cuda.Stream(device=device)
        self._prefetched = None
        self._bank_in_use = set()
        self._hot_cold = {}
        self._profile_ranks = _profile_ranks(os.environ.get("FLAGMEGA_EXPERT_PROFILE"), self.layers, self.experts)
        self._next_group = dict(zip(self.ordered_groups[:-1], self.ordered_groups[1:], strict=True))
        driver = ctypes.CDLL("libcuda.so.1")
        self._copy_to_host = driver.cuMemcpyDtoHAsync_v2
        self._copy_to_host.argtypes = (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
        self._copy_to_device = driver.cuMemcpyHtoDAsync_v2
        self._copy_to_device.argtypes = (ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
        self._copy_d2d = driver.cuMemcpyDtoDAsync_v2
        self._copy_d2d.argtypes = (ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
        self._original_cold_bytes = int(original_cold_bytes)
        self._reclaim_shadow_start = getattr(mapped_bank, "reclaim_shadow_start", self._original_cold_bytes)
        self._reclaim_shadow_end = getattr(mapped_bank, "reclaim_shadow_end", self._reclaim_shadow_start)
        self._init_sparse_admit(torch, layout, resident_base, layer_desc, expert_offsets, original_cold_bytes)


    def entry_variants(self):
        entries = {}
        for index, (_, prefix, phases) in self.groups.items():
            entries[index] = (1, (prefix,))
            for offset, (phase, _, _, resident, cold) in enumerate(phases, start=3):
                entries[index + offset] = (phase, (resident, cold))
        return entries

    def bind_prepared(self, entries):
        num_banks = getattr(self, "num_banks", 2)
        for index, (layer, _, phases) in self.groups.items():
            prefix, = entries[index]
            per_phase = [entries[index + offset] for offset in range(3, 3 + len(phases))]
            resident = tuple(phase[0] for phase in per_phase)
            cold_banks = tuple(
                tuple(phase[1 + bank] for phase in per_phase)
                for bank in range(num_banks)
            )
            self.groups[index] = (layer, prefix, resident, cold_banks)


    def begin_prefill(self, compute, active_tokens, *, warmup_prompt_tokens=0):
        """Enable zero-sync layer-ahead prefetching for large-T prefills."""
        self._lookahead = None
        self._active_tokens = active_tokens
        self._prefetched = None
        self.final_route_counts = None
        self._warm_clock = (
            bool(getattr(self, "_clock_scratch", None))
            and warmup_prompt_tokens > _admit_token_limit()
            and os.environ.get("FLAGMEGA_PREFILL_FINAL_CLOCK_ADMIT", "1") != "0"
        )
        if self._warm_clock:
            self.final_route_counts = self._route_counts
        if active_tokens is None or active_tokens < lookahead_threshold():
            return False
        copy = self.copy_stream
        compute.wait_event(self.allocation_ready)
        copy.wait_event(self.allocation_ready)
        # One upfront handshake before layer 0 ensures prior compute/copy work
        # finished with staging/host_maps and captures current residency once.
        self.routes_ready.record(compute)
        copy.wait_event(self.routes_ready)
        expert_offsets = getattr(self, "expert_offsets", None)
        if expert_offsets is not None:
            self._check(self._copy_to_host(
                self.host_expert_offsets.data_ptr(),
                expert_offsets.data_ptr(),
                self.host_expert_offsets.numel() * self.host_expert_offsets.element_size(),
                copy.cuda_stream,
            ))
        self.offsets_ready.record(copy)
        self.offsets_ready.synchronize()

        queue = []
        counts = {}
        ordered = getattr(self, "ordered_groups", tuple(sorted(self.groups)))
        stage_slots = getattr(self, "stage_slots", STAGE_SLOTS)
        chunks_per_layer = getattr(self, "_chunks_per_layer",
                                   (self.experts + stage_slots - 1) // stage_slots)
        host_maps_base = self.host_maps.data_ptr()
        host_residency = getattr(self, "_expert_offsets", None) if expert_offsets is not None else None
        for group_index in ordered:
            layer = self.groups[group_index][0]
            resident_view = (host_residency[2 * layer * self.experts:2 * (layer + 1) * self.experts]
                             if host_residency is not None else None)
            layer_chunks = list(dense_cold_chunks(
                self.sources[layer], self.experts, resident_view, stage_slots=stage_slots,
            ))
            counts[group_index] = len(layer_chunks)
            for chunk_id, (sources, slots) in enumerate(layer_chunks):
                host_map = host_maps_base + (layer * chunks_per_layer + chunk_id) * self._map_stride
                (ctypes.c_int32 * len(slots)).from_address(host_map)[:] = slots
                queue.append((group_index, sources, host_map, len(slots)))

        num_banks = getattr(self, "num_banks", 2)
        state = {
            "queue": queue,
            "counts": counts,
            "enqueued": 0,
            "in_flight": [],
            "next_bank": 0,
        }
        self._lookahead = state
        while state["enqueued"] < len(queue) and len(state["in_flight"]) < num_banks:
            self._enqueue_next_lookahead(state)
        return True

    def rebind_staging(self, staging_buffer, active_banks, active_slots):
        """Rebind active bank/slot views into a dynamically sized borrowed tail slice."""
        active_banks = int(active_banks)
        active_slots = int(active_slots)
        if not 1 <= active_banks <= self.max_banks or not STAGE_SLOTS <= active_slots <= self.max_stage_slots:
            raise RuntimeContractError(
                f"Active cold staging ({active_banks}x{active_slots}) exceeds prepared "
                f"capacity ({self.max_banks}x{self.max_stage_slots})."
            )
        need_bytes = active_banks * active_slots * self.slot_bytes
        if staging_buffer.numel() * staging_buffer.element_size() < need_bytes:
            raise RuntimeContractError("Rebound cold staging buffer is smaller than requested capacity.")
        self.num_banks = active_banks
        self.stage_slots = active_slots
        self.staging = tuple(
            staging_buffer.narrow(0, bank * active_slots * self.slot_bytes, active_slots * self.slot_bytes)
            for bank in range(active_banks)
        )


    def drain_prefill(self):
        self._readback_stream.synchronize()
        self.copy_stream.synchronize()

    def end_prefill(self):
        self._lookahead = None
        self._active_tokens = None
        self._prefetched = None
        self._warm_clock = False


    def close(self):
        self.drain_prefill()


    def _launch_sparse(self, index, compute, launch):
        layer, prefix, resident, cold = self.groups[index]
        copy = self.copy_stream
        compute.wait_event(self.allocation_ready)
        launch(prefix)
        admit_enabled = (
            getattr(self, "_admit_enabled", False)
            and not getattr(self, "_warm_clock", False)
            and prefill_expert_admit(getattr(self, "_active_tokens", None))
        )
        copy_ahead = self._copy_ahead_enabled()
        readback = self._readback_stream if copy_ahead else copy
        self._snapshot_sparse(layer, compute, readback, admit_enabled=admit_enabled)
        launch(index + 1)
        launch(index + 2)
        for kernel in self._active_projections(resident):
            launch(kernel)

        self.offsets_ready.synchronize()
        gpu_experts = [
            (expert, source) for expert, source, _, _ in _active_cold(self._offsets, self.sources[layer])
        ]
        cached = self._reuse_copy_ahead(index, gpu_experts, compute) if copy_ahead else ()
        self._launch_sparse_chunks(layer, compute, launch, gpu_experts, cold, cached, admit_enabled=admit_enabled)
        if copy_ahead:
            self._enqueue_copy_ahead(index, layer)


    def launch(self, index, compute, launch):
        state = getattr(self, "_lookahead", None)
        if state is not None:
            self._launch_lookahead(index, compute, launch, state)
            return False
        return self._launch_sparse(index, compute, launch)

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeContractError(f"CUDA expert staging copy failed with driver status {status}.")
