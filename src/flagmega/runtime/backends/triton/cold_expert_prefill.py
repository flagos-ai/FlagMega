# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copy active NVFP4 expert slots from the pinned bank while resident MMA runs."""

import ctypes
import os

from flagmega.errors import RuntimeContractError

STAGE_SLOTS = 8
QUANTIZE_STRIPES = 8


def cold_stage_enabled():
    return os.environ.get("FLAGMEGA_DISABLE_ASYNC_COLD_STAGE") != "1"


def cold_chunks(snapshot, sources, experts):
    # The prefix complements the start of each cold expert. Decode it when
    # using that element as the previous expert's exclusive end.
    active = []
    for expert, source in sources.items():
        start = snapshot[expert]
        end = snapshot[expert + 1]
        if start < 0 and (~end if end < 0 else end) > ~start:
            active.append((expert, source))
    for begin in range(0, len(active), STAGE_SLOTS):
        chunk = active[begin:begin + STAGE_SLOTS]
        slots = [-1] * experts
        for slot, (expert, _) in enumerate(chunk):
            slots[expert] = slot
        yield [source for _, source in chunk], slots + [expert for expert, _ in chunk]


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
                       for offset in (3, 4, 5)) if index + 6 < len(kernels) else ()
        if tuple(phase[:3] if phase else None for phase in phases) != tuple(
            (phase, layer, count) for phase in (4, 5, 6)
        ):
            continue
        invocation = specs[index:index + 7]
        if any(spec.get("calls") != invocation[0].get("calls")
               or spec.get("call_path") != invocation[0].get("call_path")
               or spec.get("requires_grid_wide_sync")
               or spec.get("stream_index", 0) or spec.get("fork_gather") or spec.get("join_gather")
               for spec in invocation):
            continue
        groups[index] = (layer, prefix, phases)
    return groups


class ColdExpertPrefillStager:
    def __init__(self, torch, device, mapped_bank, layout, groups):
        self.groups = groups
        self.experts = layout.num_experts
        self.slot_bytes = layout.slot_bytes
        self.sources = mapped_bank.cold_slot_sources
        self.host_base = mapped_bank.host_address
        self.copy_stream = torch.cuda.Stream(device=device)
        self.routes_ready = torch.cuda.Event()
        self.offsets_ready = torch.cuda.Event()
        self.cold_copied = torch.cuda.Event()
        self.cold_consumed = (torch.cuda.Event(), torch.cuda.Event())
        self.allocation_ready = torch.cuda.Event()
        self.staging = torch.empty((2, STAGE_SLOTS * self.slot_bytes), dtype=torch.uint8, device=device).unbind()
        # Offset snapshots and slot maps have disjoint device storage. The copy
        # stream may read the snapshot while resident kernels use the bank.
        self.snapshot = torch.empty(self.experts + 1, dtype=torch.int32, device=device)
        self.stage_map = torch.empty((2, self.experts + STAGE_SLOTS), dtype=torch.int32, device=device).unbind()
        self.allocation_ready.record(torch.cuda.current_stream(device))
        self.host_offsets = torch.empty(self.experts + 1, dtype=torch.int32, pin_memory=True)
        self.host_maps = torch.empty(((self.experts + STAGE_SLOTS - 1) // STAGE_SLOTS,
                                      self.experts + STAGE_SLOTS), dtype=torch.int32, pin_memory=True)
        self._offsets = (ctypes.c_int32 * (self.experts + 1)).from_address(self.host_offsets.data_ptr())
        self._map_stride = self.host_maps.shape[1] * self.host_maps.element_size()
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
        for index, (layer, _, _) in self.groups.items():
            prefix, = entries[index]
            resident, cold_first, cold_second = zip(*(entries[index + offset] for offset in (3, 4, 5)), strict=True)
            self.groups[index] = (layer, prefix, resident, (cold_first, cold_second))

    @staticmethod
    def phase_grid(phase, grid, experts):
        return (QUANTIZE_STRIPES, experts, 1) if phase == 5 else grid

    def launch(self, index, compute, launch):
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
        for chunk_id, (sources, slots) in enumerate(cold_chunks(self._offsets, self.sources[layer], self.experts)):
            bank = chunk_id % 2
            if chunk_id >= 2:
                copy.wait_event(self.cold_consumed[bank])
            staging = self.staging[bank].data_ptr()
            first = 0
            for end in range(1, len(sources) + 1):
                if end < len(sources) and sources[end] == sources[end - 1] + self.slot_bytes:
                    continue
                self._check(self._copy_to_device(staging + first * self.slot_bytes, self.host_base + sources[first],
                                                 (end - first) * self.slot_bytes, copy.cuda_stream))
                first = end
            host_map = self.host_maps.data_ptr() + chunk_id * self._map_stride
            (ctypes.c_int32 * len(slots)).from_address(host_map)[:] = slots
            self._check(self._copy_to_device(
                self.stage_map[bank].data_ptr(), host_map, 4 * len(slots), copy.cuda_stream,
            ))
            self.cold_copied.record(copy)
            compute.wait_event(self.cold_copied)
            for kernel in cold[bank]:
                launch(kernel, cold_count=len(sources))
            self.cold_consumed[bank].record(compute)

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeContractError(f"CUDA expert staging copy failed with driver status {status}.")
