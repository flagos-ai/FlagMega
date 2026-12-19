# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copy active NVFP4 expert slots from the pinned bank while resident MMA runs."""

import ctypes
import os

from flagmega.errors import RuntimeContractError

STAGE_SLOTS = 8
MAX_STAGE_SLOTS = 32
QUANTIZE_STRIPES = 8
LOOKAHEAD_TOKEN_THRESHOLD = 2048


def cold_stage_enabled():
    return os.environ.get("FLAGMEGA_DISABLE_ASYNC_COLD_STAGE") != "1"


def _pack_chunks(active, experts, stage_slots=STAGE_SLOTS):
    for begin in range(0, len(active), stage_slots):
        chunk = active[begin:begin + stage_slots]
        slots = [-1] * experts
        for slot, (expert, _) in enumerate(chunk):
            slots[expert] = slot
        yield [source for _, source in chunk], slots + [expert for expert, _ in chunk]


def cold_chunks(snapshot, sources, experts, *, stage_slots=STAGE_SLOTS):
    # The prefix complements the start of each cold expert. Decode it when
    # using that element as the previous expert's exclusive end.
    active = []
    for expert, source in sources.items():
        start = snapshot[expert]
        end = snapshot[expert + 1]
        if start < 0 and (~end if end < 0 else end) > ~start:
            active.append((expert, source))
    yield from _pack_chunks(active, experts, stage_slots)


def dense_cold_chunks(sources, experts, resident_offsets=None, *, stage_slots=STAGE_SLOTS):
    """Partition all currently cold experts into fixed stage_slots batches."""
    active = [
        (expert, source) for expert, source in sources.items()
        if resident_offsets is None or resident_offsets[2 * expert] < 0
    ]
    yield from _pack_chunks(active, experts, stage_slots)


def cold_stage_groups(kernels, specs, sources, experts):
    """Identify isolated grouped launches and their source-bound alternatives."""
    groups = {}
    for index, kernel in enumerate(kernels):
        marker = getattr(kernel, "flagmega_cold_stage", None)
        if marker is None or marker[0] != 1:
            continue
        _, layer, count, prefix, _ = marker
        if count != experts or not 0 <= layer < len(sources) or not sources[layer]:
            continue
        phases = tuple(getattr(kernels[index + offset], "flagmega_cold_stage", None)
                       for offset in (3, 4, 5)) if index + 5 < len(kernels) else ()
        if tuple(phase[:3] if phase else None for phase in phases) != tuple(
            (phase, layer, count) for phase in (4, 5, 6)
        ):
            continue
        invocation = specs[index:index + 6]
        if any(spec.get("calls") != invocation[0].get("calls")
               or spec.get("call_path") != invocation[0].get("call_path")
               or spec.get("requires_grid_wide_sync")
               or spec.get("stream_index", 0) or spec.get("fork_gather") or spec.get("join_gather")
               for spec in invocation):
            continue
        groups[index] = (layer, prefix, phases)
    return groups


class ColdExpertPrefillStager:
    def __init__(self, torch, device, mapped_bank, layout, groups, *,
                 expert_offsets=None, fixed_tokens=None):
        self.groups = groups
        self.ordered_groups = tuple(sorted(groups))
        self.experts = layout.num_experts
        self.layers = layout.num_layers
        self.slot_bytes = layout.slot_bytes
        free_bytes = 0
        if torch.cuda.is_available():
            try:
                free_bytes, _ = torch.cuda.mem_get_info(device)
            except RuntimeError:
                free_bytes = 0
        # Prefer 4 staging banks x 32 slots (128 slots ~= 227 MiB) so copy_stream
        # continuously prefetches cold experts across layer boundaries without stalling
        # compute on PCIe bubbles. Fall back gracefully when VRAM is tighter.
        num_banks, stage_slots = 2, STAGE_SLOTS
        for cand_banks, cand_slots in (
            (4, MAX_STAGE_SLOTS), (4, 24), (4, 16),
            (2, MAX_STAGE_SLOTS), (2, 16), (2, STAGE_SLOTS),
        ):
            if free_bytes >= cand_banks * cand_slots * self.slot_bytes + 160 * 1024 * 1024:
                num_banks, stage_slots = cand_banks, cand_slots
                break
        self.num_banks = num_banks
        self.stage_slots = stage_slots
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
        self.staging = torch.empty((self.num_banks, self.stage_slots * self.slot_bytes),
                                   dtype=torch.uint8, device=device).unbind()
        # Offset snapshots and slot maps have disjoint device storage. The copy
        # stream may read the snapshot while resident kernels use the bank.
        self.snapshot = torch.empty(self.experts + 1, dtype=torch.int32, device=device)
        self.stage_map = torch.empty((self.num_banks, self.experts + self.stage_slots),
                                     dtype=torch.int32, device=device).unbind()
        self.allocation_ready.record(torch.cuda.current_stream(device))
        self.host_offsets = torch.empty(self.experts + 1, dtype=torch.int32, pin_memory=True)
        self._chunks_per_layer = (self.experts + self.stage_slots - 1) // self.stage_slots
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
        driver = ctypes.CDLL("libcuda.so.1")
        self._copy_to_host = driver.cuMemcpyDtoHAsync_v2
        self._copy_to_host.argtypes = (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
        self._copy_to_device = driver.cuMemcpyHtoDAsync_v2
        self._copy_to_device.argtypes = (ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)

    def entry_variants(self):
        entries = {}
        for index, (_, prefix, phases) in self.groups.items():
            entries[index] = (1, (prefix,))
            for offset, (phase, _, _, resident, cold) in zip((3, 4, 5), phases, strict=True):
                entries[index + offset] = (phase, (resident, cold))
        return entries

    def bind_prepared(self, entries):
        num_banks = getattr(self, "num_banks", 2)
        for index, (layer, _, _) in self.groups.items():
            prefix, = entries[index]
            per_phase = [entries[index + offset] for offset in (3, 4, 5)]
            resident = tuple(phase[0] for phase in per_phase)
            cold_banks = tuple(
                tuple(phase[1 + bank] for phase in per_phase)
                for bank in range(num_banks)
            )
            self.groups[index] = (layer, prefix, resident, cold_banks)

    @staticmethod
    def phase_grid(phase, grid, experts):
        return (QUANTIZE_STRIPES, experts, 1) if phase == 5 else grid

    def _copied_event(self, bank):
        return self.cold_copied[bank] if isinstance(self.cold_copied, tuple) else self.cold_copied

    def _submit_chunk_copy(self, bank, sources, host_map, slot_len, copy):
        staging = self.staging[bank].data_ptr()
        first = 0
        for end in range(1, len(sources) + 1):
            if end < len(sources) and sources[end] == sources[end - 1] + self.slot_bytes:
                continue
            self._check(self._copy_to_device(
                staging + first * self.slot_bytes,
                self.host_base + sources[first],
                (end - first) * self.slot_bytes,
                copy.cuda_stream,
            ))
            first = end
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
        if state["bank_consumed"][bank]:
            copy.wait_event(self.cold_consumed[bank])
        self._submit_chunk_copy(bank, sources, host_map, slot_len, copy)
        self._copied_event(bank).record(copy)
        state["in_flight"].append((group_index, bank, len(sources)))

    def begin_prefill(self, compute, active_tokens):
        """Enable zero-sync layer-ahead prefetching for large-T prefills."""
        self._lookahead = None
        if active_tokens is None or active_tokens < LOOKAHEAD_TOKEN_THRESHOLD:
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
            "bank_consumed": [False] * num_banks,
            "next_bank": 0,
        }
        self._lookahead = state
        while state["enqueued"] < len(queue) and len(state["in_flight"]) < num_banks:
            self._enqueue_next_lookahead(state)
        return True

    def end_prefill(self):
        self._lookahead = None

    def _launch_lookahead(self, index, compute, launch, state):
        _, prefix, resident, cold = self.groups[index]
        launch(prefix)
        launch(index + 1)
        launch(index + 2)
        for kernel in resident:
            launch(kernel)
        for _ in range(state["counts"].get(index, 0)):
            group_index, bank, cold_count = state["in_flight"].pop(0)
            if group_index != index:
                raise RuntimeContractError(
                    f"Lookahead cold stage group mismatch: expected {index}, got {group_index}."
                )
            compute.wait_event(self._copied_event(bank))
            for kernel in cold[bank]:
                launch(kernel, cold_count=cold_count)
            self.cold_consumed[bank].record(compute)
            state["bank_consumed"][bank] = True
            self._enqueue_next_lookahead(state)

    def _launch_sparse(self, index, compute, launch):
        layer, prefix, resident, cold = self.groups[index]
        copy = self.copy_stream
        compute.wait_event(self.allocation_ready)
        launch(prefix)
        self.routes_ready.record(compute)
        copy.wait_event(self.routes_ready)
        self._check(self._copy_to_host(self.host_offsets.data_ptr(), self.snapshot.data_ptr(),
                                       self.host_offsets.numel() * self.host_offsets.element_size(), copy.cuda_stream))
        self.offsets_ready.record(copy)
        launch(index + 1)
        launch(index + 2)
        for kernel in resident:
            launch(kernel)

        self.offsets_ready.synchronize()
        stage_slots = getattr(self, "stage_slots", STAGE_SLOTS)
        num_banks = getattr(self, "num_banks", 2)
        for chunk_id, (sources, slots) in enumerate(
            cold_chunks(self._offsets, self.sources[layer], self.experts, stage_slots=stage_slots)
        ):
            bank = chunk_id % num_banks
            if chunk_id >= num_banks:
                copy.wait_event(self.cold_consumed[bank])
            host_map = self.host_maps.data_ptr() + chunk_id * self._map_stride
            (ctypes.c_int32 * len(slots)).from_address(host_map)[:] = slots
            self._submit_chunk_copy(bank, sources, host_map, len(slots), copy)
            copied = self._copied_event(bank)
            copied.record(copy)
            compute.wait_event(copied)
            for kernel in cold[bank]:
                launch(kernel, cold_count=len(sources))
            self.cold_consumed[bank].record(compute)

    def launch(self, index, compute, launch):
        state = getattr(self, "_lookahead", None)
        if state is not None:
            self._launch_lookahead(index, compute, launch, state)
            return
        self._launch_sparse(index, compute, launch)

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeContractError(f"CUDA expert staging copy failed with driver status {status}.")
