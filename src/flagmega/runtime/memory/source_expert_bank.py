# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Load resident and mapped expert bank sections."""

from __future__ import annotations

import hashlib
from bisect import bisect_right
from contextlib import ExitStack

from flagmega.errors import ArtifactError
from flagmega.runtime.memory.source_bank_storage import (
    BANK_STREAM_CHUNK_BYTES,
    _copy_verified_image,
    _MappedBankPointer,
    _PinnedBankArena,
    _ReadonlyRegistrationUnsupportedError,
    _RegisteredFile,
    _verify_bank_addresses,
)


def _maybe_repack_for_kv_borrowing(
    bank, tables, resident_bytes, free, other_roots, *,
    dynamic_cache, promotions, kv_reserve_bytes, headroom_bytes,
    dynamic_slots, victim_layers, profile_path, extra_resident_experts=None,
):
    if not (dynamic_cache and not promotions and bank.cold_bytes > 0):
        return None
    required = resident_bytes + other_roots
    if kv_reserve_bytes <= 0 and required + headroom_bytes <= free:
        return None
    slot_bytes = bank.nvfp4.slot_bytes
    overflow = max(0, required + headroom_bytes - free)
    surplus = max(0, free - required - headroom_bytes)
    trim_slots = (overflow + slot_bytes - 1) // slot_bytes if overflow > 0 else 0
    promote_slots = (surplus // slot_bytes) if (kv_reserve_bytes > 0 and profile_path and trim_slots == 0) else 0
    if extra_resident_experts is not None:
        requested_slots = sum(map(len, extra_resident_experts))
        promote_slots = requested_slots if requested_slots <= surplus // slot_bytes else 0
    reclaim_slots = (kv_reserve_bytes + slot_bytes - 1) // slot_bytes if kv_reserve_bytes > 0 else 0
    if not (trim_slots > 0 or reclaim_slots > 0 or promote_slots > 0):
        return None
    from flagmega.runtime.memory.expert_cache import repack_resident_for_kv_borrowing

    return repack_resident_for_kv_borrowing(
        bank.nvfp4, tables, trim_slots=trim_slots, reclaim_slots=reclaim_slots,
        cold_bytes=bank.cold_bytes, promote_slots=promote_slots, dynamic_slots=dynamic_slots,
        victim_layers=victim_layers, profile_path=profile_path,
        extra_resident_experts=extra_resident_experts,
    )

def _adjust_victims_for_resident(layout, offsets, victim_layers, dynamic_slots, profile_path):
    """Ensure every dynamic-cache victim names a currently resident expert."""
    if victim_layers is None or not dynamic_slots:
        return victim_layers
    import struct

    from flagmega.runtime.memory.expert_cache import _profile_ranks

    pairs = list(struct.iter_unpack("<2q", offsets))
    ranks = _profile_ranks(profile_path, layout.num_layers, layout.num_experts)
    adjusted = []
    for layer in range(layout.num_layers):
        start = layer * layout.num_experts
        res_set = {e for e, (off, _) in enumerate(pairs[start:start + layout.num_experts]) if off >= 0}
        target = min(dynamic_slots, len(res_set))
        kept = [e for e in victim_layers[layer] if e in res_set][:target]
        if len(kept) < target:
            kept_set = set(kept)
            candidates = [e for e in res_set if e not in kept_set]
            if ranks is not None:
                candidates.sort(key=lambda e: ranks.get((layer, e), 1 << 30), reverse=True)
            else:
                candidates.sort(reverse=True)
            kept.extend(candidates[:target - len(kept)])
        if ranks is not None:
            # Place the coldest dynamic victims at the front so CLOCK (hand=0)
            # evicts least-frequent experts first instead of the hottest ones.
            kept.sort(key=lambda e: ranks.get((layer, e), 1 << 30), reverse=True)
        adjusted.append(tuple(kept))
    return tuple(adjusted)

def _apply_extra_resident_experts(
    bank, tables, resident_bytes, resident_ranges, free, other_roots, *,
    dynamic_cache, extra_resident_experts, kv_reserve_bytes, headroom_bytes,
    dynamic_slots, victim_layers, profile_path,
):
    if extra_resident_experts is None:
        return tables, resident_bytes, resident_ranges, [], victim_layers
    from flagmega.runtime.memory.expert_cache import extend_resident_experts

    if not dynamic_cache or bank.nvfp4 is None:
        raise ArtifactError("Extra resident experts require the NVFP4 dynamic cache.")
    if len(extra_resident_experts) != bank.nvfp4.num_layers:
        raise ArtifactError("Invalid extra expert residency layer count.")
    extra_bytes = sum(len(layer) for layer in extra_resident_experts) * bank.nvfp4.slot_bytes
    if resident_bytes + extra_bytes + other_roots + headroom_bytes > free:
        adjusted = _adjust_victims_for_resident(
            bank.nvfp4, tables["expert_offsets"], victim_layers, dynamic_slots, profile_path,
        )
        return tables, resident_bytes, resident_ranges, [], adjusted
    if kv_reserve_bytes > 0:
        # Repack the hot core and borrowable tail together while offsets still address the original images.
        return tables, resident_bytes, resident_ranges, [], victim_layers
    tables, resident_bytes, resident_ranges, promotions = extend_resident_experts(
        bank.nvfp4, tables, extra_resident_experts,
    )
    return tables, resident_bytes, resident_ranges, promotions, victim_layers

def load_expert_bank(artifact, descriptor, bank, *, device, dynamic_cache=False, extra_resident_experts=None,
                     dynamic_slots=None, victim_layers=None, kv_reserve_bytes=0,
                     headroom_bytes=640 * 1024 * 1024, profile_path=None, verify_images=True):
    """Materialize the verified roots and transfer their mapping owner on success."""
    import torch

    from flagmega.artifacts.source_layout import read_expert_bank_assets

    paths, tables = read_expert_bank_assets(artifact, descriptor, bank)
    values = {}
    mapping = None
    shadows, shadow_starts = [], []
    trimmed_copies = []
    reclaim_plan = []
    slot_bytes = 0
    cache_data = None
    resident_bytes = bank.resident_bytes
    resident_ranges = [(0, 0, resident_bytes)]
    promotions = []
    repacked = False
    next_shadow_offset = bank.cold_bytes
    with torch.cuda.device(device), ExitStack() as unwind:
        free = 0
        other_roots = 0
        if bank.nvfp4 is not None:
            free, _ = torch.cuda.mem_get_info(device)
            other_roots = sum(
                root.nbytes for name, root in bank.roots.items()
                if name != "resident_base" and (name != "cold_mapped_base" or not bank.cold_bytes)
            )
        tables, resident_bytes, resident_ranges, promotions, victim_layers = _apply_extra_resident_experts(
            bank, tables, resident_bytes, resident_ranges, free, other_roots,
            dynamic_cache=dynamic_cache, extra_resident_experts=extra_resident_experts,
            kv_reserve_bytes=kv_reserve_bytes, headroom_bytes=headroom_bytes,
            dynamic_slots=dynamic_slots, victim_layers=victim_layers, profile_path=profile_path,
        )
        if bank.nvfp4 is not None:
            plan = _maybe_repack_for_kv_borrowing(
                bank, tables, resident_bytes, free, other_roots,
                dynamic_cache=dynamic_cache, promotions=promotions,
                kv_reserve_bytes=kv_reserve_bytes, headroom_bytes=headroom_bytes,
                dynamic_slots=dynamic_slots, victim_layers=victim_layers, profile_path=profile_path,
                extra_resident_experts=extra_resident_experts,
            )
            if plan is not None:
                tables = plan["tables"]
                resident_bytes = plan["resident_bytes"]
                resident_ranges = plan["resident_ranges"]
                promotions = list(plan.get("promotions", ()))
                trimmed_copies = plan["trimmed_copies"]
                shadows = list(plan["reclaim_shadows"])
                reclaim_plan = plan["reclaim_plan"]
                next_shadow_offset = plan["next_shadow_offset"]
                repacked = True
            resident_offsets = memoryview(tables["expert_offsets"]).cast("q")[::2]
            values["_resident_expert_count"] = sum(offset >= 0 for offset in resident_offsets)
            required = resident_bytes + other_roots
            if required > free:
                raise ArtifactError(f"ModelOpt expert bank requires {required} available device bytes, found {free}.")
        vmm_arena = None
        if dynamic_cache:
            from flagmega.runtime.memory.cuda_vmm import VmmResidentArena, vmm_supported
            from flagmega.runtime.memory.expert_cache import cache_tables

            if victim_layers is not None and profile_path:
                victim_layers = _adjust_victims_for_resident(
                    bank.nvfp4, tables["expert_offsets"], victim_layers, dynamic_slots, profile_path,
                )
            alloc_bytes = resident_bytes if repacked else max(resident_bytes, bank.roots["resident_base"].nbytes)
            dev_obj = torch.device(device)
            dev_index = 0 if dev_obj.index is None else int(dev_obj.index)
            if repacked and reclaim_plan and dev_obj.type == "cuda" and vmm_supported(dev_index):
                vmm_arena = VmmResidentArena(dev_index, alloc_bytes, core_bytes=reclaim_plan[0][0])
                unwind.callback(vmm_arena.close)
                resident = vmm_arena.tensor
            else:
                resident = torch.empty(alloc_bytes, dtype=torch.uint8, device=device)
            values["resident_base"] = resident
            cache_data, cache_shadows = cache_tables(
                bank.nvfp4, tables["expert_offsets"], resident.data_ptr(), bank.cold_bytes,
                extended_descriptors=tables["layer_desc"] if (promotions or repacked) else None,
                dynamic_slots=dynamic_slots, victim_layers=victim_layers,
                shadow_base=next_shadow_offset,
            )
            slot_bytes = bank.nvfp4.slot_bytes
            shadows = sorted([*shadows, *cache_shadows])
            shadow_starts = [offset for offset, _ in shadows]
            total_shadow_slots = len(trimmed_copies) + len(shadows)
            if total_shadow_slots or promotions:
                asset = descriptor["roots"]["cold_mapped_base"]
                mapping = _PinnedBankArena(paths["cold_mapped_base"], bank.cold_bytes, asset["sha256"],
                                           shadow_nbytes=total_shadow_slots * slot_bytes,
                                           verify_hash=verify_images)
                unwind.callback(mapping.close)
        for name, root in bank.roots.items():
            dtype = getattr(torch, root.dtype)
            asset = descriptor["roots"][name]
            if name == "cold_mapped_base":
                pointer, mapping = _load_mapped_bank_root(
                    paths[name], bank.cold_bytes, dtype, asset, mapping, unwind, verify_hash=verify_images,
                )
                if pointer is not None:
                    values[name] = pointer
                    continue
            value = values.get(name)
            if name == "expert_offsets" and cache_data is not None:
                # Keep the published root shape and append runtime-only cache state.
                storage = torch.frombuffer(bytearray(cache_data), dtype=dtype).to(device=device)
                values[name] = storage[:root.nbytes // 8].reshape(root.shape)
                continue
            if value is None:
                value = torch.empty(root.shape, dtype=dtype, device=device)
            if name == "resident_base":
                _load_resident_bank_root(
                    torch, value, mapping, paths[name], bank.resident_bytes, asset["sha256"],
                    resident_ranges, promotions, shadows, shadow_starts, slot_bytes,
                    trimmed_copies=trimmed_copies, verify_hash=verify_images,
                )
            elif name in tables:
                value.copy_(torch.frombuffer(bytearray(tables[name]), dtype=dtype).reshape(root.shape),
                            non_blocking=False)
            values[name] = value
        _verify_bank_addresses(bank, values)
        if bank.nvfp4 is not None and mapping is not None:
            from flagmega.runtime.memory.expert_cache import TailBorrowController, cold_slot_sources

            values["cold_mapped_base"].reclaim_shadow_start = bank.cold_bytes + len(trimmed_copies) * slot_bytes
            values["cold_mapped_base"].reclaim_shadow_end = next_shadow_offset
            values["cold_mapped_base"].cold_slot_sources = cold_slot_sources(
                bank.nvfp4, cache_data if cache_data is not None else tables["expert_offsets"], tables["layer_desc"],
            )
            if reclaim_plan:
                values["_tail_borrow"] = TailBorrowController(
                    values["resident_base"], values["expert_offsets"], mapping, slot_bytes, reclaim_plan,
                    vmm_arena=vmm_arena,
                )
                values["_tail_borrow"].bind_clock_cache(
                    bank.nvfp4, tables["layer_desc"], values["cold_mapped_base"].cold_slot_sources, profile_path,
                )
        unwind.pop_all()
    return values, mapping

def _load_mapped_bank_root(path, cold_bytes, dtype, asset, mapping, unwind, *, verify_hash=True):
    if path.stat().st_size != asset["file_nbytes"]:
        raise ArtifactError("C3_ASSET_HASH: expert bank cold image size differs from its manifest.")
    if cold_bytes:
        if mapping is not None:
            return _MappedBankPointer(mapping, dtype), mapping
        try:
            mapping = _RegisteredFile(path, nbytes=cold_bytes)
        except _ReadonlyRegistrationUnsupportedError:
            mapping = _PinnedBankArena(path, cold_bytes, asset["sha256"], verify_hash=verify_hash)
            unwind.callback(mapping.close)
        else:
            unwind.callback(mapping.close)
            if verify_hash and hashlib.sha256(mapping.array).hexdigest() != asset["sha256"]:
                raise ArtifactError("C3_ASSET_HASH: expert bank cold image hash differs from its manifest.")
        return _MappedBankPointer(mapping, dtype), mapping
    if verify_hash and asset["sha256"] != hashlib.sha256(b"").hexdigest():
        raise ArtifactError("C3_ASSET_HASH: empty cold image hash differs from its manifest.")
    return None, mapping

def _load_resident_bank_root(
    torch, value, mapping, path, resident_bytes, digest, resident_ranges,
    promotions, shadows, shadow_starts, slot_bytes, *, trimmed_copies=(), verify_hash=True,
):
    starts = [start for start, _, _ in resident_ranges]
    trimmed_starts = [src for src, _ in trimmed_copies]

    def write_slices(offset, data, host_tensor, *, non_blocking):
        end = offset + len(data)
        if trimmed_copies:
            t_idx = bisect_right(trimmed_starts, offset - slot_bytes)
            while t_idx < len(trimmed_copies) and trimmed_starts[t_idx] < end:
                src, dst = trimmed_copies[t_idx]
                begin, limit = max(src, offset), min(src + slot_bytes, end)
                if begin < limit:
                    mapping.write(dst + begin - src, data[begin - offset:limit - offset])
                t_idx += 1
        if resident_ranges:
            index = max(0, bisect_right(starts, offset) - 1)
            while index < len(resident_ranges):
                start, destination, length = resident_ranges[index]
                if start >= end:
                    break
                begin, limit = max(start, offset), min(start + length, end)
                if begin < limit:
                    dst_off = destination + begin - start
                    rel_begin = begin - offset
                    rel_len = limit - begin
                    if shadows:
                        dst_end = dst_off + rel_len
                        s_idx = bisect_right(shadow_starts, dst_off - slot_bytes)
                        while s_idx < len(shadows) and shadow_starts[s_idx] < dst_end:
                            s_start, s_dst = shadows[s_idx]
                            sb, sl = max(s_start, dst_off), min(s_start + slot_bytes, dst_end)
                            mapping.write(
                                s_dst + sb - s_start,
                                data[rel_begin + sb - dst_off:rel_begin + sl - dst_off],
                            )
                            s_idx += 1
                    value.narrow(0, dst_off, rel_len).copy_(
                        host_tensor.narrow(0, rel_begin, rel_len),
                        non_blocking=non_blocking,
                    )
                index += 1

    if resident_bytes > 0 and value.is_cuda:
        chunk_bytes = min(BANK_STREAM_CHUNK_BYTES, resident_bytes)
        pin_bufs = [torch.empty(chunk_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        pin_mvs = [memoryview(buf.numpy()).cast("B") for buf in pin_bufs]
        events = [torch.cuda.Event() for _ in range(2)]
        checksum = hashlib.sha256() if verify_hash else None
        offset = 0
        slot = 0
        try:
            with path.open("rb") as source:
                while offset < resident_bytes:
                    events[slot].synchronize()
                    want = min(chunk_bytes, resident_bytes - offset)
                    count = source.readinto(pin_mvs[slot][:want])
                    if not count:
                        break
                    data = pin_mvs[slot][:count]
                    write_slices(offset, data, pin_bufs[slot], non_blocking=True)
                    events[slot].record()
                    if checksum is not None:
                        checksum.update(data)
                    offset += count
                    slot ^= 1
                if offset != resident_bytes or source.read(1) or (
                        checksum is not None and checksum.hexdigest() != digest):
                    raise ArtifactError("C3_ASSET_HASH: expert bank image size or hash differs from its manifest.")
        finally:
            torch.cuda.synchronize(value.device)
    else:
        def write(offset, data):
            write_slices(offset, data, torch.frombuffer(data, dtype=torch.uint8), non_blocking=False)

        _copy_verified_image(path, resident_bytes, digest, write, verify_hash=verify_hash)

    for source, destination in promotions:
        data = torch.frombuffer(mapping.view(source, slot_bytes), dtype=torch.uint8)
        value.narrow(0, destination, slot_bytes).copy_(data, non_blocking=False)
