# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Manage resident slot admission and asynchronous bank transfers."""

import ctypes
import os

from flagmega.contracts.runtime import load_runtime_host
from flagmega.runtime.memory.expert_cache import (
    CACHE_HEADER,
    HAND,
    MAX_SLOTS,
    REFERENCES,
    SLOT_COUNT,
)
from flagmega.runtime.memory.offload.host_offload_plan import (
    COPY_AHEAD_EXPERTS,
    MAX_SPARSE_ADMIT_PER_LAYER,
    STAGE_SLOTS,
    _active_cold,
    _pack_chunks,
)


class HostOffloadAdmission:
    """Manage resident slot admission and asynchronous bank transfers."""

    def _init_sparse_admit(self, torch, layout, resident_base, layer_desc, expert_offsets, original_cold_bytes):
        self._admit_enabled = False
        self._clock_scratch = None
        self.final_route_counts = None
        if (resident_base is None or layer_desc is None or expert_offsets is None
                or not original_cold_bytes or os.environ.get("FLAGMEGA_DISABLE_PREFILL_EXPERT_ADMIT") == "1"):
            return
        cache_stride = CACHE_HEADER + MAX_SLOTS + layout.top_k
        prefix_i64 = 2 * self.layers * self.experts
        need_bytes = (prefix_i64 + 1 + self.layers * cache_stride) * 8
        if expert_offsets.untyped_storage().nbytes() < need_bytes:
            return
        self._admit_enabled = True
        self._resident_base_ptr = int(resident_base.data_ptr())
        self._layer_res_bases = tuple(int(layer_desc[layer, 2].item()) for layer in range(self.layers))
        self._offsets_base_ptr = int(expert_offsets.data_ptr())
        self._cache_base_ptr = self._offsets_base_ptr + (prefix_i64 + 1) * 8
        self._cache_stride = cache_stride
        if self.experts == MAX_SLOTS and self.slot_bytes % 4 == 0 and torch.cuda.get_device_capability(
            expert_offsets.device,
        ) == (12, 0):
            self._clock_resident = resident_base
            self._clock_entries = expert_offsets.as_strided(
                (self.layers, cache_stride), (cache_stride, 1), expert_offsets.storage_offset() + prefix_i64 + 1,
            )
            self._clock_scratch = (
                torch.empty(self.experts, device=expert_offsets.device, dtype=torch.int64),
                torch.empty(MAX_SLOTS, device=expert_offsets.device, dtype=torch.int32),
                torch.empty(self.experts, device=expert_offsets.device, dtype=torch.int32),
            )
            self._route_counts = torch.empty(
                (self.layers, self.experts), device=expert_offsets.device, dtype=torch.int32,
            )
        self._admit_layer_offsets = torch.empty(self.experts * 2, dtype=torch.int64, pin_memory=True)
        self._admit_cache_entry = torch.empty(cache_stride, dtype=torch.int64, pin_memory=True)
        self._admit_offsets_c = (ctypes.c_int64 * (self.experts * 2)).from_address(
            self._admit_layer_offsets.data_ptr()
        )
        self._admit_cache_c = (ctypes.c_int64 * cache_stride).from_address(self._admit_cache_entry.data_ptr())

    def _plan_clock_warmup(self, layer):
        from flagmega.runtime.backends.triton.precompiled_cubins import launch_helper_kernel

        def _load():
            return load_runtime_host().triton_helper_family("prefill_clock").plan_clock_warmup

        return launch_helper_kernel(
            "prefill_clock.plan_clock_warmup",
            _load,
            (1,),
            (
                self.snapshot,
                self.expert_offsets[layer],
                self._clock_entries[layer],
                *self._clock_scratch,
                self._route_counts[layer],
            ),
            {},
            device=self.snapshot.device,
        )

    def _copy_clock_warmup(self, layer, bank, cold_count):
        from flagmega.runtime.backends.triton.precompiled_cubins import launch_helper_kernel

        def _load():
            return load_runtime_host().triton_helper_family("prefill_clock").copy_staged_clock_rows

        destinations, _, copied = self._clock_scratch
        stripes = 32
        return launch_helper_kernel(
            "prefill_clock.copy_staged_clock_rows",
            _load,
            (cold_count, stripes),
            (
                self._clock_resident,
                self.staging[bank],
                self.stage_map[bank],
                destinations,
                copied,
                self._layer_res_bases[layer],
                self.slot_bytes // 4,
                2048,
                stripes,
            ),
            {},
            device=self._clock_resident.device,
        )

    def _publish_clock_warmup(self, layer):
        from flagmega.runtime.backends.triton.precompiled_cubins import launch_helper_kernel

        def _load():
            return load_runtime_host().triton_helper_family("prefill_clock").publish_clock_warmup

        _, replacements, copied = self._clock_scratch
        return launch_helper_kernel(
            "prefill_clock.publish_clock_warmup",
            _load,
            (1,),
            (self.expert_offsets[layer], self._clock_entries[layer], replacements, copied),
            {},
            device=replacements.device,
        )

    def _prepare_sparse_admit(self, layer):
        """Rank genuinely cold prompt experts in this layer for zero-PCIe D2D cache admission."""
        count = int(self._admit_cache_c[SLOT_COUNT])
        if count <= 0:
            return None
        scored = []
        for expert, source in self.sources[layer].items():
            if self._reclaim_shadow_start <= source < self._reclaim_shadow_end:
                continue
            start = self._offsets[expert]
            end = self._offsets[expert + 1]
            if start < 0:
                hits = (~end if end < 0 else end) - (~start)
                if hits > 0 and self._admit_offsets_c[2 * expert] < 0:
                    scored.append((hits, expert))
        if not scored:
            return None
        scored.sort(key=lambda item: (-item[0], item[1]))
        budget = min(count // 2, MAX_SPARSE_ADMIT_PER_LAYER, len(scored))
        targets = {expert: hits for hits, expert in scored[:budget]}
        # When a layer still has a cold burst (new topic / cold prompt), allow full
        # second-chance CLOCK eviction so prompt experts enter cache before decode.
        # When the prompt is already mostly warm in cache (few cold tail experts),
        # only claim unreferenced (ref=0) slots so warm decode experts stay resident.
        allow_ref_evict = len(scored) > 2
        prompt_active = set()
        for expert in range(self.experts):
            start = self._offsets[expert]
            if start >= 0:
                end = self._offsets[expert + 1]
                if (~end if end < 0 else end) > start:
                    prompt_active.add(expert)
        return {
            "targets": targets,
            "count": count,
            "hand": int(self._admit_cache_c[HAND]) % count,
            "prompt_active": prompt_active,
            "allow_ref_evict": allow_ref_evict,
            "admitted": 0,
        }

    def _admit_chunk_experts(self, layer, bank, chunk_experts, state, compute):
        """D2D-copy promoted prompt experts from staging[bank] into core dynamic slots."""
        if state is None or not state["targets"]:
            return
        count = state["count"]
        hand = state["hand"]
        prompt_active = state["prompt_active"]
        allow_ref_evict = state.get("allow_ref_evict", False)
        layer_res_base = self._layer_res_bases[layer]
        staging_ptr = int(self.staging[bank].data_ptr())
        for slot_idx, expert in enumerate(chunk_experts):
            hits = state["targets"].get(expert)
            if hits is None:
                continue
            can_sweep = allow_ref_evict or hits >= 2
            victim_slot = -1
            # Pass 1: always prefer an already-unreferenced (ref=0) slot without
            # disturbing ref=1 bits of warm experts from prior turns.
            for step in range(count):
                cand_slot = (hand + step) % count
                cand_exp = int(self._admit_cache_c[CACHE_HEADER + cand_slot])
                if cand_exp < 0 or cand_exp in prompt_active or self._admit_offsets_c[2 * cand_exp] < 0:
                    continue
                word_idx = REFERENCES + (cand_slot // 64)
                bit = 1 << (cand_slot & 63)
                ref_u64 = int(self._admit_cache_c[word_idx]) & 0xFFFFFFFFFFFFFFFF
                if not (ref_u64 & bit):
                    victim_slot = cand_slot
                    break
            # Pass 2: if every eligible slot is referenced and sweeping is allowed,
            # clear reference bits on the first sweep and evict on the second.
            if victim_slot < 0 and can_sweep:
                for step in range(2 * count):
                    cand_slot = (hand + step) % count
                    cand_exp = int(self._admit_cache_c[CACHE_HEADER + cand_slot])
                    if cand_exp < 0 or cand_exp in prompt_active or self._admit_offsets_c[2 * cand_exp] < 0:
                        continue
                    word_idx = REFERENCES + (cand_slot // 64)
                    bit = 1 << (cand_slot & 63)
                    ref_u64 = int(self._admit_cache_c[word_idx]) & 0xFFFFFFFFFFFFFFFF
                    if step < count and (ref_u64 & bit):
                        cleared = ref_u64 & ~bit
                        self._admit_cache_c[word_idx] = cleared - (1 << 64) if cleared >= (1 << 63) else cleared
                        continue
                    victim_slot = cand_slot
                    break
            if victim_slot < 0:
                continue
            old_exp = int(self._admit_cache_c[CACHE_HEADER + victim_slot])
            dest_off = int(self._admit_offsets_c[2 * old_exp])
            self._check(self._copy_d2d(
                self._resident_base_ptr + layer_res_base + dest_off,
                staging_ptr + slot_idx * self.slot_bytes,
                self.slot_bytes,
                compute.cuda_stream,
            ))
            self._admit_offsets_c[2 * old_exp] = -1
            self._admit_offsets_c[2 * expert] = dest_off
            self._admit_cache_c[CACHE_HEADER + victim_slot] = expert
            word_idx = REFERENCES + (victim_slot // 64)
            updated = (int(self._admit_cache_c[word_idx]) & 0xFFFFFFFFFFFFFFFF) | (1 << (victim_slot & 63))
            self._admit_cache_c[word_idx] = updated - (1 << 64) if updated >= (1 << 63) else updated
            prompt_active.add(expert)
            state["targets"].pop(expert, None)
            hand = (victim_slot + 1) % count
            state["admitted"] += 1
        state["hand"] = hand

    def _snapshot_sparse(self, layer, compute, copy, *, admit_enabled):
        self.routes_ready.record(compute)
        copy.wait_event(self.routes_ready)
        self._check(self._copy_to_host(self.host_offsets.data_ptr(), self.snapshot.data_ptr(),
                                       self.host_offsets.numel() * self.host_offsets.element_size(), copy.cuda_stream))
        if admit_enabled:
            layer_off_ptr = self._offsets_base_ptr + layer * self.experts * 16
            cache_ent_ptr = self._cache_base_ptr + layer * self._cache_stride * 8
            self._check(self._copy_to_host(
                self._admit_layer_offsets.data_ptr(), layer_off_ptr, self.experts * 16, copy.cuda_stream,
            ))
            self._check(self._copy_to_host(
                self._admit_cache_entry.data_ptr(), cache_ent_ptr, self._cache_stride * 8, copy.cuda_stream,
            ))
        self.offsets_ready.record(copy)

    def _reuse_copy_ahead(self, index, experts, compute):
        if self._prefetched is None or self._prefetched[0] != index:
            return ()
        _, ahead = self._prefetched
        self._prefetched = None
        if not experts:
            # A borrowed bank may be returned as soon as the compute stream finishes.
            compute.wait_event(self._copied_event(0))
        positions = {entry: slot for slot, entry in enumerate(experts)}
        for slot, entry in enumerate(ahead[:len(experts)]):
            prior = positions.get(entry)
            if prior is not None:
                displaced = experts[slot]
                experts[slot], experts[prior] = experts[prior], experts[slot]
                positions[entry] = slot
                positions[displaced] = prior
        return tuple(source for _, source in ahead)

    def _wait_to_write_bank(self, bank):
        if bank in self._bank_in_use:
            self.copy_stream.wait_event(self.cold_consumed[bank])
            self._bank_in_use.remove(bank)

    def _enqueue_copy_ahead(self, index, layer):
        active = sorted(_active_cold(self._offsets, self.sources[layer]), key=lambda row: (row[2] - row[3], row[0]))
        self._hot_cold[layer] = [(expert, source) for expert, source, _, _ in active[:COPY_AHEAD_EXPERTS]]
        next_group = self._next_group.get(index)
        if next_group is None:
            return
        next_layer = self.groups[next_group][0]
        ahead = self._hot_cold.get(next_layer)
        if ahead is None:
            # Seed the first prompt with original cold slots. Later prompts
            # use the observed route counts for this layer.
            ahead = [(expert, source) for expert, source in self.sources[next_layer].items()
                     if source < self._original_cold_bytes]
            if self._profile_ranks:
                missing = self.layers * self.experts
                ahead.sort(key=lambda entry: self._profile_ranks.get((next_layer, entry[0]), missing))
        ahead = ahead[:min(self.stage_slots, COPY_AHEAD_EXPERTS)]
        if ahead:
            copy = self.copy_stream
            copy.wait_event(self.allocation_ready)
            self._wait_to_write_bank(0)
            self._submit_slot_copies(0, [source for _, source in ahead], copy)
            self._copied_event(0).record(copy)
            self._prefetched = (next_group, ahead)

    def _launch_sparse_chunks(self, layer, compute, launch, gpu_experts, cold, cached, *, admit_enabled):
        copy = self.copy_stream
        admit_state = self._prepare_sparse_admit(layer) if admit_enabled else None
        warm_clock = getattr(self, "_warm_clock", False)
        if warm_clock:
            self._plan_clock_warmup(layer)
        stage_slots = getattr(self, "stage_slots", STAGE_SLOTS)
        num_banks = getattr(self, "num_banks", 2)
        for chunk_id, (sources, slots) in enumerate(
            _pack_chunks(gpu_experts, self.experts, stage_slots)
        ):
            bank = chunk_id % num_banks
            self._wait_to_write_bank(bank)
            map_id = layer * self._chunks_per_layer + chunk_id
            host_map = self.host_maps.data_ptr() + map_id * self._map_stride
            (ctypes.c_int32 * len(slots)).from_address(host_map)[:] = slots
            self._submit_chunk_copy(bank, sources, host_map, len(slots), copy, cached if chunk_id == 0 else ())
            copied = self._copied_event(bank)
            copied.record(copy)
            compute.wait_event(copied)
            for kernel in self._cold_projections(cold[bank], slots[self.experts:]):
                if getattr(kernel, "_accepts_stage_weights", False):
                    launch(kernel, cold_count=len(sources), stage_weights=self.staging[bank])
                else:
                    launch(kernel, cold_count=len(sources))
            if admit_state is not None:
                self._admit_chunk_experts(layer, bank, slots[self.experts:], admit_state, compute)
            if warm_clock:
                self._copy_clock_warmup(layer, bank, len(sources))
            self.cold_consumed[bank].record(compute)
            self._bank_in_use.add(bank)
        if warm_clock and gpu_experts:
            self._publish_clock_warmup(layer)
        self._publish_sparse_admit(layer, admit_state, compute)

    def _publish_sparse_admit(self, layer, admit_state, compute):
        if admit_state is not None and admit_state["admitted"] > 0:
            self._admit_cache_c[HAND] = admit_state["hand"]
            layer_off_ptr = self._offsets_base_ptr + layer * self.experts * 16
            cache_ent_ptr = self._cache_base_ptr + layer * self._cache_stride * 8
            self._check(self._copy_to_device(
                layer_off_ptr, self._admit_layer_offsets.data_ptr(), self.experts * 16, compute.cuda_stream,
            ))
            self._check(self._copy_to_device(
                cache_ent_ptr, self._admit_cache_entry.data_ptr(), self._cache_stride * 8, compute.cuda_stream,
            ))
