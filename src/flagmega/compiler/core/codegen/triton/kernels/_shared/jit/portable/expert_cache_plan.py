# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Plan and gather routed expert slots."""

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_quantization import add_rn, mul_rn
from flagmega.contracts import expert_cache
from flagmega.ir.bufferization.memory_pool import STAGE_SLOT_BYTES as DEFAULT_STAGE_SLOT_BYTES

CACHE_HEADER = tl.constexpr(expert_cache.CACHE_HEADER)


COPY_MASK = tl.constexpr(expert_cache.COPY_MASK)


FIRST_SLOT = tl.constexpr(expert_cache.FIRST_SLOT)


HAND = tl.constexpr(expert_cache.HAND)


HITS = tl.constexpr(expert_cache.HITS)


MAX_SLOTS = tl.constexpr(expert_cache.MAX_SLOTS)


MISSES = tl.constexpr(expert_cache.MISSES)


REFERENCES = tl.constexpr(expert_cache.REFERENCES)


REFERENCE_WORDS = tl.constexpr(expert_cache.REFERENCE_WORDS)


SLOT_COUNT = tl.constexpr(expert_cache.SLOT_COUNT)


_COPY_LAYOUT = tl.constexpr(gpu.BlockEncoding([4], [32], [4], [0]))


_PERSISTENT_COPY_LAYOUT = tl.constexpr(gpu.BlockEncoding([4], [32], [8], [0]))


@tr.jit
def _bit_or(a, b):
    return a | b

@tr.jit
def _flagmega_plan_static_experts(Offsets, experts, ranks, LAYER: tl.constexpr, NUM_EXPERTS: tl.constexpr,
                                 NUM_LAYERS: tl.constexpr, TOP_K: tl.constexpr):
    table = Offsets + 2 * (NUM_EXPERTS * NUM_LAYERS)
    cache = table + 1 + LAYER * (CACHE_HEADER + MAX_SLOTS + TOP_K)
    valid = (ranks < TOP_K) & (experts >= 0) & (experts < NUM_EXPERTS)
    offsets = Offsets + 2 * NUM_EXPERTS * LAYER
    resident = tl.load(offsets + 2 * experts, valid, -1) >= 0
    miss = valid & ~resident
    mask = tl.sum(tl.where(miss, tl.full((), 1, tl.uint32) << ranks, 0), 0).to(tl.uint64)
    tl.store(cache + HITS, tl.load(cache + HITS) + tl.sum((valid & resident).to(tl.int32), 0))
    if mask != 0:
        tl.store(cache + CACHE_HEADER + MAX_SLOTS + ranks, -2, miss)
        tl.store(cache + MISSES, tl.load(cache + MISSES) + tl.sum(miss.to(tl.int32), 0))
    tl.store(cache + COPY_MASK, (mask << 32) | mask)

@tr.jit
def _protected_expert_slots(victim, experts, valid, TOP_K: tl.constexpr):
    matches = (victim[:, None] == experts[None, :]) & valid[None, :] & (experts[None, :] >= 0)
    return tl.reduce(matches.to(tl.int32), 1, _bit_or) != 0

@tr.jit
def _flagmega_plan_dynamic_experts(Offsets, experts, ranks, LAYER: tl.constexpr, NUM_EXPERTS: tl.constexpr,
                                  NUM_LAYERS: tl.constexpr, TOP_K: tl.constexpr, STAGE_SLOT_BYTES: tl.constexpr,
                                  SLOT_TILE: tl.constexpr, RANKED_VICTIMS: tl.constexpr):
    table = Offsets + 2 * (NUM_EXPERTS * NUM_LAYERS)
    cache = table + 1 + LAYER * (CACHE_HEADER + MAX_SLOTS + TOP_K)
    slots = cache + CACHE_HEADER
    destinations = slots + MAX_SLOTS
    offsets = Offsets + 2 * NUM_EXPERTS * LAYER
    valid = (ranks < TOP_K) & (experts >= 0) & (experts < NUM_EXPERTS)
    resident_offset = tl.load(offsets + 2 * experts, valid, -1)
    resident = resident_offset >= 0
    miss = valid & ~resident
    one = tl.full((), 1, tl.uint32)
    copy_mask = tl.sum(tl.where(miss, one << ranks, 0).to(tl.uint32), 0)
    miss_mask = copy_mask
    misses = tl.sum(miss.to(tl.int32), 0)
    tl.store(cache + HITS, tl.load(cache + HITS) + tl.sum((valid & resident).to(tl.int32), 0))
    if misses > 0:
        tl.store(destinations + ranks, -2, miss)
        tl.store(cache + MISSES, tl.load(cache + MISSES) + misses)
    count = tl.load(cache + SLOT_COUNT).to(tl.int32)
    if count > 0:
        if RANKED_VICTIMS:
            slot = tl.arange(0, SLOT_TILE)
            slot_bit = tl.full((), 1, tl.uint64) << (slot & 63)
            victim = tl.load(slots + slot, slot < count, -1).to(tl.int32)
            protected = _protected_expert_slots(victim, experts, valid, TOP_K)
            hit_slot = slot
            hit = protected
            hit_bit = slot_bit
        else:
            first = tl.load(cache + FIRST_SLOT)
            hit_slot = (resident_offset - first).to(tl.int32) // STAGE_SLOT_BYTES
            hit = valid & (resident_offset >= first) & (hit_slot < count)
            hit_bit = tl.full((), 1, tl.uint64) << (hit_slot & 63)
        if misses > 0:
            hand = tl.load(cache + HAND).to(tl.int32)
            if not RANKED_VICTIMS:
                slot = tl.arange(0, SLOT_TILE)
                slot_bit = tl.full((), 1, tl.uint64) << (slot & 63)
                victim = tl.load(slots + slot, slot < count, -1).to(tl.int32)
                protected = _protected_expert_slots(victim, experts, valid, TOP_K)
            # Ranked hits are already marked lane by lane in the slot vector.
            referenced = protected if RANKED_VICTIMS else tl.full((SLOT_TILE,), False, tl.int1)
            for word in tl.static_range((SLOT_TILE + 63) // 64):
                reference = tl.load(cache + REFERENCES + word).to(tl.uint64)
                if not RANKED_VICTIMS:
                    reference |= tl.reduce(tl.where(hit & (hit_slot // 64 == word), hit_bit, 0), 0, _bit_or)
                referenced |= (slot // 64 == word) & ((reference & slot_bit) != 0)
            available = (slot < count) & ~protected
            for rank in tl.range(0, TOP_K, loop_unroll_factor=1):
                if ((miss_mask >> rank) & 1) != 0:
                    expert = tl.sum(tl.where(ranks == rank, experts, 0), 0)
                    # A duplicate route shares the earlier promotion and does
                    # not schedule a second copy into that destination.
                    duplicate = tl.sum(((ranks < rank) & (experts == expert)).to(tl.int32), 0) > 0
                    if duplicate:
                        copy_mask = copy_mask & ~(one << rank)
                    else:
                        distance = tl.where(slot >= hand, slot - hand, slot + count - hand)
                        clock_distance = distance + tl.where(referenced, count, 0)
                        next_slot = tl.argmin(tl.where(available, clock_distance, 2 * MAX_SLOTS), 0)
                        passed = tl.min(tl.where(slot == next_slot, clock_distance, 2 * MAX_SLOTS), 0)
                        referenced = (referenced & ~(available & (distance <= passed))) | (slot == next_slot)
                        old = tl.sum(tl.where(slot == next_slot, victim, 0), 0)
                        if RANKED_VICTIMS:
                            destination = tl.load(offsets + 2 * old)
                        else:
                            destination = first + next_slot.to(tl.int64) * STAGE_SLOT_BYTES
                        tl.store(offsets + 2 * old, -1)
                        tl.store(offsets + 2 * expert, destination)
                        tl.store(slots + next_slot, expert)
                        tl.store(destinations + rank, destination)
                        available = available & (slot != next_slot)
                        hand = tl.where(next_slot + 1 == count, 0, next_slot + 1)
            tl.store(cache + HAND, hand)
            for word in tl.static_range((SLOT_TILE + 63) // 64):
                live = (slot // 64 == word) & referenced
                reference = tl.reduce(tl.where(live, slot_bit, 0), 0, _bit_or)
                tl.store(cache + REFERENCES + word, reference.to(tl.int64))
        else:
            for word in tl.static_range((SLOT_TILE + 63) // 64):
                added = tl.reduce(tl.where(hit & (hit_slot // 64 == word), hit_bit, 0), 0, _bit_or)
                if added != 0:
                    reference = tl.load(cache + REFERENCES + word).to(tl.uint64)
                    updated = reference | added
                    if updated != reference:
                        tl.store(cache + REFERENCES + word, updated.to(tl.int64))
    # Copy only the first promotion of a duplicate expert, but defer all
    # routes whose weights were absent when this step began.
    tl.store(cache + COPY_MASK, (miss_mask.to(tl.uint64) << 32) | copy_mask.to(tl.uint64))

@tr.jit
def plan_expert_cache(ColdMapped, Layers, Offsets, Ids, Stage, LAYER: tl.constexpr,
                      NUM_EXPERTS: tl.constexpr, NUM_LAYERS: tl.constexpr,
                      TOP_K: tl.constexpr, STAGE_SLOT_BYTES: tl.constexpr,
                      SLOT_TILE: tl.constexpr = MAX_SLOTS, RANKED_VICTIMS: tl.constexpr = False):
    ranks = tl.arange(0, tr.next_power_of_2(TOP_K))
    experts = tl.load(Ids + ranks, ranks < TOP_K, -1)
    if SLOT_TILE == 0:
        _flagmega_plan_static_experts(Offsets, experts, ranks, LAYER, NUM_EXPERTS, NUM_LAYERS, TOP_K)
    else:
        _flagmega_plan_dynamic_experts(Offsets, experts, ranks, LAYER, NUM_EXPERTS, NUM_LAYERS, TOP_K,
                                      STAGE_SLOT_BYTES, SLOT_TILE, RANKED_VICTIMS)

@tr.jit
def _copy_expert_tile(source, destination, size, tile, COPY_TILE_BYTES: tl.constexpr,
                      LAYOUT: tl.constexpr = _COPY_LAYOUT):
    # The loader proves aligned bases and whole words within each expert.
    word = gpu.set_layout(tl.arange(0, COPY_TILE_BYTES // 4), LAYOUT)
    # AxisInfo tracks pointer divisibility in bytes.
    src = tl.multiple_of((source + tile).to(tl.pointer_type(tl.uint32)), 16)
    dst = tl.multiple_of((destination + tile).to(tl.pointer_type(tl.uint32)), 16)
    if tile + COPY_TILE_BYTES <= size:
        tl.store(dst + word, tl.load(src + word, cache_modifier=".cg"), cache_modifier=".cs")
    else:
        active = tile + 4 * word < size
        tl.store(dst + word, tl.load(src + word, active, 0, cache_modifier=".cg"), active, cache_modifier=".cs")

@tr.jit
def gather_mapped_experts(ColdMapped, Layers, Offsets, Ids, Stage, LAYER: tl.constexpr,
                          NUM_EXPERTS: tl.constexpr = 256,
                          STAGE_SLOT_BYTES: tl.constexpr = DEFAULT_STAGE_SLOT_BYTES,
                          COPY_TILE_BYTES: tl.constexpr = 4096,
                          NUM_LAYERS: tl.constexpr = 0, TOP_K: tl.constexpr = 0,
                          COPY_CTAS: tl.constexpr = 0):
    layer = Layers + 18 * LAYER
    tile_bytes: tl.constexpr = COPY_TILE_BYTES
    tile = tl.program_id(0).to(tl.int64) * tile_bytes
    if NUM_LAYERS:
        table = Offsets + 2 * (NUM_EXPERTS * NUM_LAYERS)
        cache = table + 1 + LAYER * (CACHE_HEADER + MAX_SLOTS + TOP_K)
        mask = tl.load(cache + COPY_MASK).to(tl.uint32)
        if mask != 0:
            size = tl.load(layer + 1)
            if (tile < size) & (size <= STAGE_SLOT_BYTES):
                cold = ColdMapped + tl.load(layer + 4)
                resident = tl.load(table).to(tl.pointer_type(tl.uint8)) + tl.load(layer + 2)
                while mask != 0:
                    route = tl.inline_asm_elementwise("bfind.u32 $0, $1;", "=r,r", [mask],
                                                     tl.int32, is_pure=True, pack=1)
                    mask = mask ^ (tl.full((), 1, tl.uint32) << route)
                    expert = tl.load(Ids + route)
                    cold_offset = tl.load(Offsets + 2 * (NUM_EXPERTS * LAYER + expert) + 1)
                    offset = tl.load(cache + CACHE_HEADER + MAX_SLOTS + route)
                    destination = resident + offset if offset >= 0 else Stage + route.to(tl.int64) * STAGE_SLOT_BYTES
                    if COPY_CTAS:
                        if COPY_TILE_BYTES >= 8192:
                            layout: tl.constexpr = _PERSISTENT_COPY_LAYOUT
                        else:
                            layout: tl.constexpr = _COPY_LAYOUT
                        for chunk in tl.range(tile, size, COPY_CTAS * tile_bytes, loop_unroll_factor=2):
                            _copy_expert_tile(cold + cold_offset, destination, size, chunk, tile_bytes, layout)
                    else:
                        _copy_expert_tile(cold + cold_offset, destination, size, tile, COPY_TILE_BYTES)
    else:
        route = tl.program_id(1).to(tl.int64)
        expert = tl.load(Ids + route).to(tl.int64)
        if (expert >= 0) & (expert < NUM_EXPERTS):
            cold_offset = tl.load(Offsets + 2 * (NUM_EXPERTS * LAYER + expert) + 1)
            if cold_offset >= 0:
                size = tl.load(layer + 1)
                if (tile < size) & (size <= STAGE_SLOT_BYTES):
                    source = ColdMapped + tl.load(layer + 4) + cold_offset
                    destination = Stage + route * STAGE_SLOT_BYTES
                    _copy_expert_tile(source, destination, size, tile, COPY_TILE_BYTES)

@tr.jit
def routed_combine(Parts, Scores, Y, TOP_K: tl.constexpr, HIDDEN_DIM: tl.constexpr):
    tiles: tl.constexpr = tl.cdiv(HIDDEN_DIM, 128)
    task = tl.program_id(0).to(tl.int64)
    row = task // tiles
    col = 128 * (task % tiles) + tl.arange(0, 128)
    Parts += row * TOP_K * HIDDEN_DIM
    Scores += row * TOP_K
    Y += row * HIDDEN_DIM
    active = col < HIDDEN_DIM
    value = mul_rn(tl.load(Parts + col, active, 0).to(tl.float32), tl.load(Scores))
    if Parts.dtype.element_ty == tl.bfloat16:
        value = add_rn(0.0, value)
    for rank in tl.static_range(1, TOP_K):
        part = tl.load(Parts + rank * HIDDEN_DIM + col, active, 0).to(tl.float32)
        value = add_rn(value, mul_rn(part, tl.load(Scores + rank)))
    tl.store(Y + col, value, active)
