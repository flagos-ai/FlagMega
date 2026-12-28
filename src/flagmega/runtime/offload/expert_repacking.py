# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Choose resident experts and repack cold bank slots."""

import struct
from pathlib import Path

from flagmega.errors import ArtifactError


def extend_resident_experts(layout, tables, layers):
    """Append selected cold slots to the device tier, keeping cold file addresses."""
    if not isinstance(layers, (tuple, list)) or len(layers) != layout.num_layers:
        raise ArtifactError("Invalid extra expert residency layer count.")
    layer_record = struct.Struct("<18q")
    expert_record = struct.Struct("<2q")
    descriptors = bytearray(tables["layer_desc"])
    offsets = bytearray(tables["expert_offsets"])
    resident_ranges, promotions = [], []
    resident_end = 0
    for layer, experts in enumerate(layers):
        if (not isinstance(experts, (tuple, list))
                or any(type(expert) is not int or not 0 <= expert < layout.num_experts for expert in experts)
                or len(set(experts)) != len(experts)):
            raise ArtifactError("Invalid extra resident expert IDs.")
        descriptor_offset = layer * layer_record.size
        fields = list(layer_record.unpack_from(descriptors, descriptor_offset))
        old_base, old_size, cold_base, cold_size = fields[2:6]
        new_size = old_size
        for expert in experts:
            index = (layer * layout.num_experts + expert) * expert_record.size
            resident, cold = expert_record.unpack_from(offsets, index)
            if resident >= 0 or not 0 <= cold <= cold_size - layout.slot_bytes or cold % layout.slot_bytes:
                raise ArtifactError("Extra resident expert must name a complete cold slot.")
            expert_record.pack_into(offsets, index, new_size, cold)
            promotions.append((cold_base + cold, resident_end + new_size))
            new_size += layout.slot_bytes
        fields[2:4] = resident_end, new_size
        layer_record.pack_into(descriptors, descriptor_offset, *fields)
        if old_size:
            resident_ranges.append((old_base, resident_end, old_size))
        resident_end += new_size
    return dict(layer_desc=bytes(descriptors), expert_offsets=bytes(offsets)), resident_end, resident_ranges, promotions

def _profile_ranks(path, num_layers, num_experts):
    """Return {(layer, expert): rank} (0 = hottest) from a v1 expert profile, or None."""
    if not path:
        return None
    target = Path(path)
    if not target.is_file():
        return None
    raw = target.read_bytes()
    header = struct.Struct("<5I")
    record = struct.Struct("<HH")
    if len(raw) < header.size:
        return None
    version, layers, experts, slots, entries = header.unpack_from(raw)
    if (version, layers, experts, slots) != (1, num_layers, num_experts, num_layers * num_experts):
        return None
    end = header.size + entries * record.size
    if len(raw) < end:
        return None
    return {pair: rank for rank, pair in enumerate(record.iter_unpack(memoryview(raw)[header.size:end]))}

def _ordered_coldest_eligible(layout, descriptors, layer_resident, protected, profile_path):
    """Return eligible (layer, expert, old_abs_off) sorted globally coldest-first."""
    ranks = _profile_ranks(profile_path, layout.num_layers, layout.num_experts)
    per_layer = []
    for layer in range(layout.num_layers):
        old_res_base = descriptors[layer][2]
        eligible = [
            (layer, exp, old_res_base + off)
            for off, exp in layer_resident[layer]
            if exp not in protected[layer]
        ]
        max_take = max(0, len(layer_resident[layer]) - max(layout.top_k, len(protected[layer])))
        if ranks is not None:
            eligible.sort(key=lambda item: ranks.get((item[0], item[1]), 1 << 30), reverse=True)
        else:
            eligible.reverse()
        per_layer.append(eligible[:max_take])
    if ranks is not None:
        ordered = [item for bucket in per_layer for item in bucket]
        ordered.sort(key=lambda item: ranks.get((item[0], item[1]), 1 << 30), reverse=True)
        return ordered
    ordered = []
    max_depth = max((len(bucket) for bucket in per_layer), default=0)
    for depth in range(max_depth):
        for layer in range(layout.num_layers - 1, -1, -1):
            if depth < len(per_layer[layer]):
                ordered.append(per_layer[layer][depth])
    return ordered

def _select_promoted_cold_experts(layout, descriptors, pairs, promote_slots, profile_path, requested):
    """Select up to promote_slots hottest cold experts grouped by layer."""
    promoted_by_layer = [[] for _ in range(layout.num_layers)]
    if promote_slots <= 0:
        return promoted_by_layer
    slot_bytes = layout.slot_bytes
    ranks = _profile_ranks(profile_path, layout.num_layers, layout.num_experts)
    cold_candidates = []
    for layer in range(layout.num_layers):
        start = layer * layout.num_experts
        cold_base, cold_size = descriptors[layer][4:6]
        selected = range(layout.num_experts) if requested is None else requested[layer]
        for exp, (res_off, cold_off) in enumerate(pairs[start:start + layout.num_experts]):
            if (exp in selected and res_off < 0
                    and 0 <= cold_off <= cold_size - slot_bytes and cold_off % slot_bytes == 0):
                cold_candidates.append((layer, exp, cold_base + cold_off, cold_off))
    if requested is not None and len(cold_candidates) != promote_slots:
        raise ArtifactError("Extra resident expert must name a unique complete cold slot.")
    if ranks is not None:
        cold_candidates.sort(key=lambda item: ranks.get((item[0], item[1]), 1 << 30))
    for layer, exp, cold_abs, cold_off in cold_candidates[:int(promote_slots)]:
        promoted_by_layer[layer].append((exp, cold_abs, cold_off))
    return promoted_by_layer

def repack_resident_for_kv_borrowing(
    layout,
    tables,
    *,
    trim_slots,
    reclaim_slots,
    cold_bytes,
    promote_slots=0,
    dynamic_slots=None,
    victim_layers=None,
    profile_path=None,
    extra_resident_experts=None,
):
    """Repack resident experts into [hot core | reclaimable tail] + pinned shadows."""
    slot_bytes = layout.slot_bytes
    layer_record = struct.Struct("<18q")
    expert_record = struct.Struct("<2q")
    descriptors = [list(rec) for rec in layer_record.iter_unpack(tables["layer_desc"])]
    pairs = list(expert_record.iter_unpack(tables["expert_offsets"]))

    protected = [set() for _ in range(layout.num_layers)]
    layer_resident = []
    for layer in range(layout.num_layers):
        start = layer * layout.num_experts
        res = sorted((off, exp) for exp, (off, _) in enumerate(pairs[start:start + layout.num_experts]) if off >= 0)
        layer_resident.append(res)
        if victim_layers is not None:
            protected[layer] = set(victim_layers[layer])
        elif dynamic_slots:
            count = min(dynamic_slots, len(res))
            if count >= layout.top_k and len(res) < layout.num_experts:
                protected[layer] = {exp for _, exp in res[len(res) - count:]}

    promoted_by_layer = _select_promoted_cold_experts(
        layout, descriptors, pairs, promote_slots if trim_slots <= 0 else 0, profile_path, extra_resident_experts,
    )

    ordered_coldest = _ordered_coldest_eligible(layout, descriptors, layer_resident, protected, profile_path)
    take_trim = min(max(0, int(trim_slots)), len(ordered_coldest))
    trimmed_list = ordered_coldest[:take_trim]
    remaining_eligible = ordered_coldest[take_trim:]
    take_reclaim = min(max(0, int(reclaim_slots)), len(remaining_eligible))
    coldest_reclaim = remaining_eligible[:take_reclaim]
    # Place the coldest experts at both ends of the reclaimable tail so
    # workspace borrows (growing from index 0) and KV borrows (growing from
    # index N-1) both evict the coldest experts first, keeping warmer tail
    # experts resident in the middle unless both regions approach capacity.
    reclaim_list = [*coldest_reclaim[0::2], *reversed(coldest_reclaim[1::2])]

    trimmed_set = {(layer, exp) for layer, exp, _ in trimmed_list}
    reclaim_set = {(layer, exp) for layer, exp, _ in reclaim_list}

    new_pairs = list(pairs)
    resident_ranges = []
    promotions = []
    trimmed_copies = []
    reclaim_shadows = []
    reclaim_plan = []
    shadow_cursor = cold_bytes

    # 1. Pack hot core per layer at [0 .. core_bytes), including promoted hot cold experts.
    core_cursor = 0
    for layer in range(layout.num_layers):
        old_res_base = descriptors[layer][2]
        start = layer * layout.num_experts
        layer_new_base = core_cursor
        layer_new_size = 0
        for off, exp in layer_resident[layer]:
            if (layer, exp) in trimmed_set or (layer, exp) in reclaim_set:
                continue
            src_abs = old_res_base + off
            dst_abs = layer_new_base + layer_new_size
            resident_ranges.append((src_abs, dst_abs, slot_bytes))
            _, cold_off = pairs[start + exp]
            new_pairs[start + exp] = (layer_new_size, cold_off)
            layer_new_size += slot_bytes
        for exp, cold_abs, cold_off in promoted_by_layer[layer]:
            dst_abs = layer_new_base + layer_new_size
            promotions.append((cold_abs, dst_abs))
            new_pairs[start + exp] = (layer_new_size, cold_off)
            layer_new_size += slot_bytes
        descriptors[layer][2] = layer_new_base
        descriptors[layer][3] = layer_new_size
        core_cursor += layer_new_size

    # 2. Demote trimmed slots directly into pinned host shadow arena (not on GPU).
    for layer, exp, src_abs in trimmed_list:
        start = layer * layout.num_experts
        cold_base = descriptors[layer][4]
        _, existing_cold = pairs[start + exp]
        if existing_cold >= 0:
            new_pairs[start + exp] = (-1, existing_cold)
        else:
            trimmed_copies.append((src_abs, shadow_cursor))
            new_pairs[start + exp] = (-1, shadow_cursor - cold_base)
            shadow_cursor += slot_bytes

    # 3. Pack reclaimable tail contiguously at [core_cursor .. new_resident_bytes) + shadow in pinned RAM.
    tail_cursor = core_cursor
    for layer, exp, src_abs in reclaim_list:
        start = layer * layout.num_experts
        layer_new_base = descriptors[layer][2]
        cold_base = descriptors[layer][4]
        dst_abs = tail_cursor
        res_off = dst_abs - layer_new_base
        resident_ranges.append((src_abs, dst_abs, slot_bytes))
        _, existing_cold = pairs[start + exp]
        if existing_cold >= 0:
            shadow_off = cold_base + existing_cold
            new_pairs[start + exp] = (res_off, existing_cold)
        else:
            shadow_off = shadow_cursor
            reclaim_shadows.append((dst_abs, shadow_off))
            new_pairs[start + exp] = (res_off, shadow_off - cold_base)
            shadow_cursor += slot_bytes
        reclaim_plan.append((dst_abs, layer, exp, res_off, shadow_off))
        tail_cursor += slot_bytes

    # Coalesce contiguous source->dest ranges sorted by src_abs for streaming load.
    resident_ranges.sort()
    coalesced = []
    for src, dst, length in resident_ranges:
        if coalesced and coalesced[-1][0] + coalesced[-1][2] == src and coalesced[-1][1] + coalesced[-1][2] == dst:
            coalesced[-1] = (coalesced[-1][0], coalesced[-1][1], coalesced[-1][2] + length)
        else:
            coalesced.append((src, dst, length))

    new_tables = {
        "layer_desc": b"".join(layer_record.pack(*rec) for rec in descriptors),
        "expert_offsets": b"".join(expert_record.pack(*pair) for pair in new_pairs),
    }
    return {
        "tables": new_tables,
        "resident_bytes": tail_cursor,
        "core_bytes": core_cursor,
        "resident_ranges": coalesced,
        "promotions": promotions,
        "trimmed_copies": sorted(trimmed_copies),
        "reclaim_shadows": sorted(reclaim_shadows),
        "reclaim_plan": reclaim_plan,
        "next_shadow_offset": shadow_cursor,
    }

def _coalesced_shadow_runs(entries, slot_bytes: int):
    """Merge contiguous (dst_abs, shadow_off) tail slots into bulk H2D spans."""
    runs = []
    for dst_abs, _layer, _expert, _res_off, shadow_off in entries:
        if runs and runs[-1][0] + runs[-1][2] == dst_abs and runs[-1][1] + runs[-1][2] == shadow_off:
            runs[-1] = (runs[-1][0], runs[-1][1], runs[-1][2] + slot_bytes)
        else:
            runs.append((dst_abs, shadow_off, slot_bytes))
    return runs

def _contiguous_slot_ranges(indices):
    start = end = None
    for slot in sorted(indices):
        if slot != end:
            if start is not None:
                yield start, end
            start = slot
        end = slot + 1
    if start is not None:
        yield start, end
