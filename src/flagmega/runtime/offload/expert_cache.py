# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Layout of the runtime-only suffix of an NVFP4 expert offset table."""

import struct
from collections import deque
from threading import Condition, Event, Lock

from flagmega.contracts.expert_cache import CACHE_HEADER as CACHE_HEADER
from flagmega.contracts.expert_cache import COPY_MASK as COPY_MASK
from flagmega.contracts.expert_cache import FIRST_SLOT as FIRST_SLOT
from flagmega.contracts.expert_cache import HAND as HAND
from flagmega.contracts.expert_cache import HITS as HITS
from flagmega.contracts.expert_cache import MAX_SLOTS as MAX_SLOTS
from flagmega.contracts.expert_cache import MISSES as MISSES
from flagmega.contracts.expert_cache import REFERENCE_WORDS as REFERENCE_WORDS
from flagmega.contracts.expert_cache import REFERENCES as REFERENCES
from flagmega.contracts.expert_cache import SLOT_COUNT as SLOT_COUNT
from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.offload.expert_repacking import _coalesced_shadow_runs as _coalesced_shadow_runs
from flagmega.runtime.offload.expert_repacking import _profile_ranks as _profile_ranks
from flagmega.runtime.offload.expert_repacking import extend_resident_experts as extend_resident_experts
from flagmega.runtime.offload.expert_repacking import (
    repack_resident_for_kv_borrowing as repack_resident_for_kv_borrowing,
)
from flagmega.runtime.offload.expert_workspace import ExpertWorkspaceBorrow


class TailBorrowController(ExpertWorkspaceBorrow):
    """Borrow tail VRAM from resident_base for prefill scratch and VMM zero-copy KV pages."""

    def __init__(self, resident_tensor, expert_offsets_tensor, mapping, slot_bytes, reclaim_plan, *, vmm_arena=None):
        self._resident = resident_tensor
        self._offsets = expert_offsets_tensor
        self._mapping = mapping
        self._slot_bytes = int(slot_bytes)
        self._plan = tuple(reclaim_plan)
        self._total_bytes = int(resident_tensor.numel())
        self._vmm_arena = vmm_arena
        self._kv_slots = 0
        self._ws_slots = 0
        self._restore_end = 0
        self._restore_cursor = 0
        self._workspace_clock_end = 0
        self._restore_completed = deque()
        self._restore_pending_slots = set()
        self._restore_priority = tuple(reversed(range(len(self._plan))))
        self._restore_thread = None
        self._restore_stop = Event()
        self._restore_batch_lock = Lock()
        self._restore_gate = Condition(self._restore_batch_lock)
        self._restore_pause_depth = 0
        self._restore_decode_done = None
        self._restore_batch_pending = False
        self._restore_error = None
        self._restore_stream = None
        self._restore_event = None
        self._restore_chunk_slots = 8
        self._plan_indices = None
        self._clock_table = None
        self._clock_sources = ()
        self._layer_bases = ()

    @property
    def max_borrow_bytes(self) -> int:
        return len(self._plan) * self._slot_bytes

    @property
    def available_workspace_bytes(self) -> int:
        capacity = (len(self._plan) - self._kv_slots) * self._slot_bytes
        if self._vmm_arena is not None and self._plan:
            capacity = min(capacity, self._vmm_arena.lowest_lent_byte_offset() - self._plan[0][0])
        return max(0, capacity)

    @property
    def active_borrowed_slots(self) -> int:
        return self._kv_slots + max(self._ws_slots, self._restore_cursor)

    @property
    def has_vmm(self) -> bool:
        return self._vmm_arena is not None

    @property
    def kv_pages_lent(self) -> int:
        return 0 if self._vmm_arena is None else self._vmm_arena.lent_page_count

    def _slot_floor_for_byte(self, byte_offset: int) -> int:
        for index, entry in enumerate(self._plan):
            if entry[0] + self._slot_bytes > byte_offset:
                return index
        return len(self._plan)

    def placeholder_workspace(self, workspace_nbytes: int):
        """Return the fixed, aligned tail view at the start of the reclaimable zone."""
        ws_slots = (workspace_nbytes + self._slot_bytes - 1) // self._slot_bytes
        if ws_slots > len(self._plan):
            raise RuntimeContractError(
                f"Prefill workspace ({workspace_nbytes} B) exceeds reclaimable tail capacity "
                f"({self.max_borrow_bytes} B)."
            )
        start = self._plan[0][0]
        return self._resident.narrow(0, start, workspace_nbytes)

    def _range_indices(self, start, end):
        if self._plan_indices is None:
            import torch

            self._plan_indices = tuple(
                torch.tensor([entry[column] for entry in self._plan], dtype=torch.int64, device=self._offsets.device)
                for column in (1, 2, 3)
            )
        return tuple(index[start:end] for index in self._plan_indices)

    def _evict_range(self, start: int, end: int) -> None:
        if start >= end:
            return
        import torch

        layers, experts, expected = self._range_indices(start, end)
        current = self._offsets[layers, experts, 0]
        # Only evict experts still residing at their tail slot (not promoted into a dynamic core slot).
        self._offsets[layers, experts, 0] = torch.where(current == expected, -1, current)

    def _reattach_range(self, start: int, end: int) -> None:
        if start >= end:
            return
        import torch

        layers, experts, res_offs = self._range_indices(start, end)
        current = self._offsets[layers, experts, 0]
        # Only re-attach experts that are still cold (preserve any promoted into dynamic core slots).
        self._offsets[layers, experts, 0] = torch.where(current < 0, res_offs, current)

    def bind_clock_cache(self, layout, descriptors, sources, profile_path):
        """Remember which host weights can refill a dynamic core slot at reset."""
        width = CACHE_HEADER + MAX_SLOTS + layout.top_k
        self._clock_table = self._offsets.as_strided(
            (self._offsets.numel() + 1 + layout.num_layers * width,), (1,),
        )
        self._layer_bases = tuple(record[2] for record in struct.iter_unpack("<18q", descriptors))
        tail = {(layer, expert) for _, layer, expert, _, _ in self._plan}
        ranks = _profile_ranks(profile_path, layout.num_layers, layout.num_experts) or {}
        self._restore_priority = tuple(sorted(
            range(len(self._plan)),
            key=lambda slot: (ranks.get(self._plan[slot][1:3], layout.num_layers * layout.num_experts), -slot),
        ))
        self._clock_sources = tuple(
            tuple(sorted(
                ((expert, source) for expert, source in row.items() if (layer, expert) not in tail),
                key=lambda item: (ranks.get((layer, item[0]), layout.num_layers * layout.num_experts), item[0]),
            ))
            for layer, row in enumerate(sources)
        )

    def _restore_clock_slots(self, start, end):
        """Move reclaimed experts home and repopulate any duplicate core slots."""
        import torch

        if self._clock_table is None:
            self._reattach_range(start, end)
            return
        snapshot = self._clock_table.to(device="cpu", copy=True)
        offsets_end = self._offsets.numel()
        offsets = snapshot[:offsets_end].view(self._offsets.shape).numpy()
        cache = snapshot[offsets_end + 1:].view(offsets.shape[0], -1).numpy()
        for _, layer, expert, tail_offset, _ in self._plan[start:end]:
            row = cache[layer]
            current = offsets[layer, expert, 0]
            if current >= 0 and current != tail_offset:
                owners = row[CACHE_HEADER:CACHE_HEADER + int(row[SLOT_COUNT])]
                slot = next((i for i, owner in enumerate(owners) if owner == expert), None)
                if slot is None:
                    raise RuntimeContractError("A promoted tail expert has no CLOCK slot.")
                replacement = next(((candidate, source) for candidate, source in self._clock_sources[layer]
                                    if offsets[layer, candidate, 0] < 0), None)
                if replacement is None:
                    raise RuntimeContractError("No cold expert can refill a reclaimed CLOCK slot.")
                candidate, source = replacement
                data = torch.frombuffer(self._mapping.view(source, self._slot_bytes), dtype=torch.uint8)
                destination = self._layer_bases[layer] + int(current)
                self._resident.narrow(0, destination, self._slot_bytes).copy_(data, non_blocking=True)
                offsets[layer, candidate, 0] = current
                owners[slot] = candidate
                row[REFERENCES + slot // 64] &= ~(1 << (slot % 64)) if slot % 64 != 63 else (1 << 63) - 1
            offsets[layer, expert, 0] = tail_offset
        self._clock_table.copy_(snapshot)

    def _copy_range_async(self, start: int, end: int) -> None:
        if start >= end:
            return
        import torch

        for dst_abs, shadow_off, nbytes in _coalesced_shadow_runs(self._plan[start:end], self._slot_bytes):
            host_view = torch.frombuffer(self._mapping.view(shadow_off, nbytes), dtype=torch.uint8)
            self._resident.narrow(0, dst_abs, nbytes).copy_(host_view, non_blocking=True)

    def borrow_kv_pages(self, count: int) -> list[tuple[int, int]]:
        """Evict coldest high-end tail experts and zero-copy lend their 2 MiB VMM physical handles."""
        if self._vmm_arena is None:
            raise RuntimeContractError("Zero-copy KV page borrowing requires a VMM-backed resident arena.")
        if count <= 0:
            return []
        import torch

        page_indices = self._vmm_arena.peek_high_pages(count)
        min_byte = min(self._vmm_arena.page_byte_range(idx)[0] for idx in page_indices)
        slot_floor = self._slot_floor_for_byte(min_byte)
        ws_occupied = max(self._ws_slots, self._restore_cursor)
        if ws_occupied > slot_floor or (
            ws_occupied > 0 and self._plan[0][0] + ws_occupied * self._slot_bytes > min_byte
        ):
            if self.workspace_restore_pending:
                self.finish_workspace_restore()
                ws_occupied = self._ws_slots
            if ws_occupied > slot_floor or (
                ws_occupied > 0 and self._plan[0][0] + ws_occupied * self._slot_bytes > min_byte
            ):
                raise RuntimeContractError(
                    f"Requested {count} VMM KV pages reaching slot {slot_floor} while "
                    f"{ws_occupied} low-end workspace slots are active."
                )
        total = len(self._plan)
        new_kv_slots = max(self._kv_slots, total - slot_floor)
        if new_kv_slots > self._kv_slots:
            self._evict_range(total - new_kv_slots, total - self._kv_slots)
            self._kv_slots = new_kv_slots
        if self._offsets.device.type == "cuda":
            torch.cuda.synchronize(self._offsets.device)
        return self._vmm_arena.lend_pages(page_indices)

    def return_kv_page(self, page_index: int, handle: int) -> None:
        """Remap a returned 2 MiB physical handle back into resident_base tail VA."""
        if self._vmm_arena is not None:
            self._vmm_arena.reclaim_page(page_index, handle)

    def finish_kv_return(self) -> None:
        """Restore expert weights from pinned shadow RAM into reclaimed high-end tail pages."""
        if self._vmm_arena is None or self._kv_slots <= 0:
            return
        import torch

        total = len(self._plan)
        lowest_lent = self._vmm_arena.lowest_lent_byte_offset()
        new_kv_slots = total - self._slot_floor_for_byte(lowest_lent)
        if new_kv_slots >= self._kv_slots:
            return
        restore_start = total - self._kv_slots
        restore_end = total - new_kv_slots
        self._copy_range_async(restore_start, restore_end)
        workspace_end = max(self._ws_slots, self._restore_cursor)
        self._restore_clock_slots(workspace_end, restore_end)
        self._kv_slots = new_kv_slots
        if self._offsets.device.type == "cuda":
            torch.cuda.synchronize(self._offsets.device)


    def restore_all(self) -> None:
        """Restore all evicted workspace and reclaimed KV tail slots back into resident_base."""
        self.finish_workspace_restore(restore_clock=True)
        if self._ws_slots > 0:
            import torch

            self._copy_range_async(0, self._ws_slots)
            self._reattach_range(0, self._ws_slots)
            self._ws_slots = 0
            torch.cuda.synchronize(self._offsets.device)
        self.finish_kv_return()

    def close(self) -> None:
        """Release any owned VMM resident arena."""
        self._stop_workspace_worker()
        if self._vmm_arena is not None:
            self._vmm_arena.close()
            self._vmm_arena = None
        self._resident = None

def cache_tables(layout, offsets, resident_address, cold_bytes, *, extended_descriptors=None, dynamic_slots=None,
                 victim_layers=None, shadow_base=None):
    """Return the amended table, metadata, and resident-to-host shadow copies.

    Offsets in the prefix use the corresponding per-layer descriptors.
    Each shadow copy gives an absolute resident and pinned-arena byte offset.
    """
    if dynamic_slots is not None and (type(dynamic_slots) is not int or not 0 <= dynamic_slots <= MAX_SLOTS):
        raise ArtifactError(f"Dynamic expert slots must be between 0 and {MAX_SLOTS}.")
    if victim_layers is not None and (dynamic_slots is None or len(victim_layers) != layout.num_layers):
        raise ArtifactError("Invalid ranked expert victim table.")
    pairs = list(struct.iter_unpack("<2q", offsets))
    metadata = [resident_address]
    copies = []
    resident_base = cold_base = 0
    shadow_base = cold_bytes if shadow_base is None else shadow_base
    descriptors = tuple(struct.iter_unpack("<18q", extended_descriptors)) if extended_descriptors else ()
    for layer in range(layout.num_layers):
        start = layer * layout.num_experts
        resident = [(offset, expert) for expert, (offset, _) in
                    enumerate(pairs[start:start + layout.num_experts]) if offset >= 0]
        resident.sort()
        layer_res_size = None
        if descriptors:
            resident_base, layer_res_size, cold_base, _ = descriptors[layer][2:6]
        core_resident = (
            [(offset, expert) for offset, expert in resident if offset < layer_res_size]
            if layer_res_size is not None else resident
        )
        if dynamic_slots is not None:
            count = min(dynamic_slots, len(core_resident))
        elif descriptors:
            count = min(16, len(core_resident))
        else:
            count = min(128, len(core_resident) * 2 // 3)
        if count < layout.top_k or (len(resident) == layout.num_experts and not descriptors):
            count = 0
        dynamic = core_resident[len(core_resident) - count:]
        if victim_layers is not None:
            victims = victim_layers[layer]
            by_expert = {expert: offset for offset, expert in core_resident}
            if (len(victims) != min(dynamic_slots, len(core_resident))
                    or len(set(victims)) != len(victims)
                    or any(type(expert) is not int or expert not in by_expert for expert in victims)):
                raise ArtifactError("Ranked expert victims must name the resident tail.")
            if count:
                dynamic = [(by_expert[expert], expert) for expert in victims]
        metadata.extend((count, dynamic[0][0] if count else 0, 0, 0, 0, 0))
        metadata.extend([0] * REFERENCE_WORDS)
        metadata.extend(expert for _, expert in dynamic)
        metadata.extend([-1] * (MAX_SLOTS - count))
        metadata.extend([-1] * layout.top_k)
        for offset, expert in dynamic:
            if pairs[start + expert][1] >= 0:
                continue
            copies.append((resident_base + offset, shadow_base))
            pairs[start + expert] = offset, shadow_base - cold_base
            shadow_base += layout.slot_bytes
        resident_base += len(resident) * layout.slot_bytes
        cold_base += (layout.num_experts - len(resident)) * layout.slot_bytes
    prefix = b"".join(struct.pack("<2q", *pair) for pair in pairs)
    return prefix + struct.pack(f"<{len(metadata)}q", *metadata), sorted(copies)

def cold_slot_sources(layout, offsets, descriptors):
    """Cache the backing slot of every expert that can be cold, including cache victims."""
    pairs = iter(struct.iter_unpack("<2q", offsets[:layout.num_layers * layout.num_experts * 16]))
    return tuple(
        {expert: record[4] + cold for expert, (_, cold) in
         enumerate(next(pairs) for _ in range(layout.num_experts)) if cold >= 0}
        for record in struct.iter_unpack("<18q", descriptors)
    )
