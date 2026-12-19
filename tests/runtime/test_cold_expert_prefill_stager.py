# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega.runtime.backends.triton.cold_expert_prefill import STAGE_SLOTS, cold_chunks, cold_stage_enabled


@pytest.mark.parametrize(
    "count, sizes",
    [(0, []), (17, [STAGE_SLOTS, STAGE_SLOTS, 1]), (65, [STAGE_SLOTS] * 8 + [1])],
)
def test_cold_chunks_and_slot_maps(count, sizes):
    experts = 256
    active = list(range(1, 2 * count, 2))
    offsets = [0]
    for expert in range(experts):
        offsets.append(offsets[-1] + (expert in active or expert == 0))
    # The snapshot complements the starting offset for each currently cold expert.
    snapshot = [~start if expert % 2 else start for expert, start in enumerate(offsets)]
    sources = {expert: expert * 4096 for expert in range(1, experts, 2)}
    chunks = list(cold_chunks(snapshot, sources, experts))
    assert [len(copies) for copies, _ in chunks] == sizes
    assert [source for copies, _ in chunks for source in copies] == [sources[e] for e in active]
    for index, (copies, slots) in enumerate(chunks):
        selected = active[index * STAGE_SLOTS:index * STAGE_SLOTS + len(copies)]
        assert slots[:experts] == [selected.index(e) if e in selected else -1 for e in range(experts)]
        assert slots[experts:] == selected


def test_cold_stage_disable_flag(monkeypatch):
    monkeypatch.delenv("FLAGMEGA_DISABLE_ASYNC_COLD_STAGE", raising=False)
    assert cold_stage_enabled()
    monkeypatch.setenv("FLAGMEGA_DISABLE_ASYNC_COLD_STAGE", "1")
    assert not cold_stage_enabled()


def test_cold_slot_sources_include_original_and_shadow_slots():
    import struct
    from types import SimpleNamespace

    from flagmega.runtime.memory.expert_cache import cold_slot_sources

    layout = SimpleNamespace(num_layers=2, num_experts=3)
    descriptors = struct.pack("<36q", *([0] * 18 + [0] * 4 + [8192] + [0] * 13))
    # Includes a resident with a shadow copy, an immutable resident, and a cold expert.
    offsets = struct.pack("<12q", 0, 16384, 4096, -1, -1, 0, 0, -1, -1, 0, -1, 4096)
    assert cold_slot_sources(layout, offsets + b"cache metadata", descriptors) == (
        {0: 16384, 2: 0}, {1: 8192, 2: 12288},
    )


@pytest.mark.parametrize("count", [0, 65])
def test_stage_submission_overlaps_copy_and_reuses_safely(count):
    import ctypes
    from types import SimpleNamespace

    from flagmega.runtime.backends.triton.cold_expert_prefill import ColdExpertPrefillStager

    operations = []

    class Event:
        def __init__(self, name):
            self.name = name

        def record(self, stream):
            operations.append(("record", self.name, stream.cuda_stream))

        def synchronize(self):
            operations.append(("sync", self.name))

    def stream(index):
        return SimpleNamespace(cuda_stream=index, wait_event=lambda event: operations.append(
            ("wait", index, event.name),
        ))

    def pointer(address):
        return SimpleNamespace(data_ptr=lambda: address, numel=lambda: 257, element_size=lambda: 4)

    stager = object.__new__(ColdExpertPrefillStager)
    phases = ("gate", "quant", "down")
    stager.groups = {10: (0, "prefix", tuple(f"resident_{phase}" for phase in phases),
                          tuple(tuple(f"cold_{bank}_{phase}" for phase in phases) for bank in range(2)))}
    stager.experts = 256
    stager.sources = ({expert: (expert + (expert >= 4)) * 4096 for expert in range(65)},)
    stager._offsets = [~min(expert, count) for expert in range(256)] + [count]
    stager.slot_bytes = 4096
    stager.host_base = 100_000
    stager.copy_stream = stream(2)
    stager.routes_ready = Event("routes_ready")
    stager.offsets_ready = Event("offsets_ready")
    stager.cold_copied = Event("cold_copied")
    stager.cold_consumed = (Event("cold_consumed_0"), Event("cold_consumed_1"))
    stager.allocation_ready = Event("allocation_ready")
    stager.host_offsets = pointer(10)
    stager.snapshot = pointer(20)
    stager.stage_map = (pointer(30), pointer(40))
    stager.staging = (pointer(200_000), pointer(300_000))
    map_width = 256 + STAGE_SLOTS
    host_maps = (ctypes.c_int32 * (9 * map_width))()
    stager.host_maps = pointer(ctypes.addressof(host_maps))
    stager._map_stride = map_width * 4
    stager._copy_to_host = lambda *args: operations.append(("d2h", *args))
    stager._copy_to_device = lambda *args: operations.append(("h2d", *args))

    def launch(kernel, *, cold_count=None):
        operations.append(("launch", kernel, cold_count))

    stager.launch(10, stream(1), launch)
    assert operations[:12] == [
        ("wait", 1, "allocation_ready"), ("launch", "prefix", None),
        ("record", "routes_ready", 1), ("wait", 2, "routes_ready"), ("d2h", 10, 20, 1028, 2),
        ("record", "offsets_ready", 2), ("launch", 11, None), ("launch", 12, None),
        ("launch", "resident_gate", None), ("launch", "resident_quant", None),
        ("launch", "resident_down", None), ("sync", "offsets_ready"),
    ]
    if not count:
        assert len(operations) == 12
        return
    remaining = iter(operations[12:])
    for chunk, size in enumerate(([STAGE_SLOTS] * 8 + [1])):
        bank = chunk % 2
        consumed = f"cold_consumed_{bank}"
        if chunk >= 2:
            assert next(remaining) == ("wait", 2, consumed)
        if chunk == 0:
            assert next(remaining) == ("h2d", 200_000, 100_000, 4 * 4096, 2)
            assert next(remaining) == ("h2d", 200_000 + 4 * 4096, 100_000 + 5 * 4096, 4 * 4096, 2)
        else:
            assert next(remaining) == (
                "h2d", 200_000 + bank * 100_000, 100_000 + (chunk * STAGE_SLOTS + 1) * 4096, size * 4096, 2,
            )
        assert next(remaining) == ("h2d", 30 + bank * 10,
                                   ctypes.addressof(host_maps) + chunk * stager._map_stride, (256 + size) * 4, 2)
        assert next(remaining) == ("record", "cold_copied", 2)
        assert next(remaining) == ("wait", 1, "cold_copied")
        assert [next(remaining) for _ in range(3)] == [
            ("launch", f"cold_{bank}_{phase}", size) for phase in phases
        ]
        assert next(remaining) == ("record", consumed, 1)
    assert list(remaining) == []
