# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 kernels for the routed Q8_1 and expert-bank ABI."""

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.common import E as WARP_ROWS
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import _COPY_LAYOUT as _COPY_LAYOUT
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import (
    _PERSISTENT_COPY_LAYOUT as _PERSISTENT_COPY_LAYOUT,
)
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import CACHE_HEADER as CACHE_HEADER
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import COPY_MASK as COPY_MASK
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import FIRST_SLOT as FIRST_SLOT
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import HAND as HAND
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import HITS as HITS
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import MAX_SLOTS as MAX_SLOTS
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import MISSES as MISSES
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import REFERENCE_WORDS as REFERENCE_WORDS
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import REFERENCES as REFERENCES
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import SLOT_COUNT as SLOT_COUNT
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import _bit_or as _bit_or
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import (
    _copy_expert_tile as _copy_expert_tile,
)
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import (
    _flagmega_plan_dynamic_experts as _flagmega_plan_dynamic_experts,
)
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import (
    _flagmega_plan_static_experts as _flagmega_plan_static_experts,
)
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import (
    _protected_expert_slots as _protected_expert_slots,
)
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import (
    gather_mapped_experts as gather_mapped_experts,
)
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import (
    plan_expert_cache as plan_expert_cache,
)
from flagmega.codegen.triton.kernels._shared.jit.portable.expert_cache_plan import routed_combine as routed_combine
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import add_rn as add_rn
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import b2_word as b2_word
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import group_integer as group_integer
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import group_product as group_product
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import half_scale as half_scale
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import (
    hidden_q8_cuda_v1 as hidden_q8_cuda_v1,
)
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import iq3_signed as iq3_signed
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import mul_rn as mul_rn
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import packet_group as packet_group
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import (
    store_q8_1_cuda_v1 as store_q8_1_cuda_v1,
)
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import (
    swiglu_cuda_fast as swiglu_cuda_fast,
)
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import (
    swiglu_q8_cuda_v1 as swiglu_q8_cuda_v1,
)
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import u32 as u32
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import warp_add as warp_add
from flagmega.codegen.triton.kernels._shared.jit.portable.routed_quantization import warp_coords as warp_coords
from flagmega.ir.bufferization.memory_pool import STAGE_SLOT_BYTES as DEFAULT_STAGE_SLOT_BYTES

_NVFP4_WORD_K256 = tl.constexpr(gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0]))

_NVFP4_VALUE_K256 = tl.constexpr(gpu.BlockEncoding([1, 8], [1, 32], [4, 1], [1, 0]))

_NVFP4_WORD_K512 = tl.constexpr(gpu.BlockEncoding([1, 2], [1, 32], [4, 1], [1, 0]))

_NVFP4_SCALE_K512 = tl.constexpr(gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0]))

_NVFP4_VALUE_K512 = tl.constexpr(gpu.BlockEncoding([1, 16], [1, 32], [4, 1], [1, 0]))

_NVFP4_GATE_SUM = tl.constexpr(gpu.BlockEncoding([1, 1], [1, 32], [1, 4], [1, 0]))

_NVFP4_DOWN_SUM = tl.constexpr(gpu.BlockEncoding([1, 1], [4, 8], [1, 4], [0, 1]))

@tr.jit
def routed_project(Resident, Stage, Layers, Offsets, Ids, Q, LUT, Y,
                   LAYER: tl.constexpr, GATE_UP: tl.constexpr, FORMAT: tl.constexpr,
                   TOP_K: tl.constexpr = 8, HIDDEN_DIM: tl.constexpr = 2048,
                   INTERMEDIATE_DIM: tl.constexpr = 512, NUM_EXPERTS: tl.constexpr = 256,
                   STAGE_SLOT_BYTES: tl.constexpr = DEFAULT_STAGE_SLOT_BYTES):
    warp, lane = warp_coords()
    route = tl.program_id(1).to(tl.int64)
    expert = tl.load(Ids + route).to(tl.int64)
    if (expert >= 0) & (expert < NUM_EXPERTS):
        layer = Layers + 18 * LAYER
        pair = Offsets + 2 * (NUM_EXPERTS * LAYER + expert)
        resident_offset = tl.load(pair)
        cold_offset = tl.load(pair + 1)
        if resident_offset >= 0:
            bank = Resident + tl.load(layer + 2) + resident_offset
        else:
            bank = Stage + route * STAGE_SLOT_BYTES
        if (resident_offset >= 0) | (cold_offset >= 0):
            if GATE_UP:
                plane = tl.program_id(2).to(tl.int64)
                packets = Q
                out = Y + (plane * TOP_K + route) * INTERMEDIATE_DIM
                groups: tl.constexpr = HIDDEN_DIM // 32
            else:
                plane = 2
                groups: tl.constexpr = INTERMEDIATE_DIM // 32
                packets = Q + route * groups * 36
                out = Y + route * HIDDEN_DIM
            row = 4 * tl.program_id(0).to(tl.int64) + warp
            component = layer + 6 + 4 * plane
            address = bank + tl.load(component) + row * tl.load(component + 2)
            value = group_product(address, packets, lane, LUT, lane < groups, FORMAT)
            value = tl.where(lane < groups, value, 0.0)
            for start in tl.static_range(32, groups, 32):
                index = lane + start
                partial = group_product(address, packets, index, LUT, index < groups, FORMAT)
                value = tl.where(index < groups, add_rn(value, partial), value)
            for i in tl.static_range(5):
                value = warp_add(gpu.set_layout(value, WARP_ROWS), 16 >> i, False)
            tl.store(out + row, value, lane == 0)

@tr.jit
def decode_e2m1(code):
    # Nibble lookup of twice the magnitude: 0, 1, 2, 3, 4, 6, 8, 12.
    magnitude = (0xC8643210 >> (4 * (code.to(tl.uint32) & 7))) & 15
    decoded = 0.5 * magnitude
    return tl.where((code & 8) != 0, -decoded, decoded)

@tr.jit
def nvfp4_activations(X, col, WIDTH: tl.constexpr, GATE_UP: tl.constexpr, TOP_K: tl.constexpr, route):
    if GATE_UP:
        return tl.load(X + col, col < WIDTH, 0)
    gate = tl.load(X + route * WIDTH + col, col < WIDTH, 0)
    up = tl.load(X + (TOP_K + route) * WIDTH + col, col < WIDTH, 0)
    return (gate / (1.0 + tl.exp(-gate))) * up

@tr.jit
def _nvfp4_unpack_words(packed, TILE_ROWS: tl.constexpr, BLOCK_K: tl.constexpr):
    pairs = tl.reshape(tl.broadcast_to(packed[:, :, None], (TILE_ROWS, BLOCK_K // 8, 4)),
                       (TILE_ROWS, BLOCK_K // 2))
    shift = 8 * (tl.arange(0, BLOCK_K // 2)[None, :] % 4)
    pairs = (pairs >> shift).to(tl.uint8)
    halves = tl.inline_asm_elementwise(
        "{ .reg .b8 pair; .reg .f16x2 values; cvt.u8.u32 pair, $1; "
        "cvt.rn.f16x2.e2m1x2 values, pair; mov.b32 $0, values; }",
        "=r,r", [pairs], tl.uint32, is_pure=True, pack=1,
    )
    low = halves.to(tl.uint16).to(tl.float16, bitcast=True)
    high = (halves >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return tl.interleave(low, high).to(tl.float32)

@tr.jit
def _nvfp4_weight_tile(words, scales, row, start, ROWS: tl.constexpr, WIDTH: tl.constexpr,
                       TILE_ROWS: tl.constexpr, BLOCK_K: tl.constexpr, WORD_LAYOUT: tl.constexpr,
                       NATIVE_UNPACK: tl.constexpr):
    word_col = start // 8 + tl.arange(0, BLOCK_K // 8)
    group_col = start // 16 + tl.arange(0, BLOCK_K // 16)
    row_mask = row < ROWS
    address = gpu.set_layout(row[:, None] * (WIDTH // 8) + word_col[None, :], WORD_LAYOUT)
    active = gpu.set_layout(row_mask[:, None] & (word_col[None, :] < WIDTH // 8), WORD_LAYOUT)
    packed = tl.load(words + address, active, 0, eviction_policy="evict_first")
    if NATIVE_UNPACK:
        decoded = _nvfp4_unpack_words(packed, TILE_ROWS, BLOCK_K)
    else:
        lane = tl.arange(0, BLOCK_K)
        nibbles = tl.reshape(tl.broadcast_to(packed[:, :, None], (TILE_ROWS, BLOCK_K // 8, 8)),
                             (TILE_ROWS, BLOCK_K))
        decoded = decode_e2m1(nibbles >> (4 * (lane[None, :] % 8)))
    scale = tl.load(scales + row[:, None] * (WIDTH // 16) + group_col[None, :],
                    row_mask[:, None] & (group_col[None, :] < WIDTH // 16), 0, eviction_policy="evict_first")
    scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    scale = tl.reshape(tl.broadcast_to(scale[:, :, None], (TILE_ROWS, BLOCK_K // 16, 16)),
                       (TILE_ROWS, BLOCK_K))
    return decoded * scale

@tr.jit
def _nvfp4_tile_k512_dot(words, scales, x_tile, row, start, ROWS: tl.constexpr, WIDTH: tl.constexpr,
                         TILE_ROWS: tl.constexpr):
    word_col = start // 8 + tl.arange(0, 64)
    group_col = start // 16 + tl.arange(0, 32)
    row_mask = row < ROWS
    waddr = gpu.set_layout(row[:, None] * (WIDTH // 8) + word_col[None, :], _NVFP4_WORD_K512)
    wact = gpu.set_layout(row_mask[:, None] & (word_col[None, :] < WIDTH // 8), _NVFP4_WORD_K512)
    packed = tl.load(words + waddr, wact, 0, eviction_policy="evict_first")
    decoded = _nvfp4_unpack_words(packed, TILE_ROWS, 512)
    saddr = gpu.set_layout(row[:, None] * (WIDTH // 16) + group_col[None, :], _NVFP4_SCALE_K512)
    sact = gpu.set_layout(row_mask[:, None] & (group_col[None, :] < WIDTH // 16), _NVFP4_SCALE_K512)
    scale = tl.load(
        scales + saddr, sact, 0, eviction_policy="evict_first",
    ).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    scale_b = tl.reshape(tl.broadcast_to(scale[:, :, None], (TILE_ROWS, 32, 16)), (TILE_ROWS, 512))
    return gpu.set_layout((decoded * scale_b) * x_tile[None, :], _NVFP4_VALUE_K512)

@tr.jit
def _nvfp4_gate_up_paired_tiled(gate_weights, gate_scales, up_weights, up_scales, X, row,
                                ROWS: tl.constexpr, WIDTH: tl.constexpr, TILE_ROWS: tl.constexpr,
                                BLOCK_K: tl.constexpr, NATIVE_UNPACK: tl.constexpr):
    gate_words = tl.multiple_of(gate_weights.to(tl.pointer_type(tl.uint32)), 16)
    up_words = tl.multiple_of(up_weights.to(tl.pointer_type(tl.uint32)), 16)
    lane = tl.arange(0, BLOCK_K)
    if BLOCK_K == 512 and NATIVE_UNPACK and WIDTH % 512 == 0 and TILE_ROWS % 4 == 0:
        gate_acc = gpu.set_layout(tl.zeros((TILE_ROWS, 512), tl.float32), _NVFP4_VALUE_K512)
        up_acc = gpu.set_layout(tl.zeros((TILE_ROWS, 512), tl.float32), _NVFP4_VALUE_K512)
        for start in tl.range(0, WIDTH, 512, loop_unroll_factor=2):
            x = tl.load(X + start + lane)
            gate_acc += _nvfp4_tile_k512_dot(gate_words, gate_scales, x, row, start, ROWS, WIDTH, TILE_ROWS)
            up_acc += _nvfp4_tile_k512_dot(up_words, up_scales, x, row, start, ROWS, WIDTH, TILE_ROWS)
        return tl.sum(gate_acc, 1), tl.sum(up_acc, 1)
    gate_acc = gpu.set_layout(tl.zeros((TILE_ROWS, BLOCK_K), tl.float32), _NVFP4_VALUE_K256)
    up_acc = gpu.set_layout(tl.zeros((TILE_ROWS, BLOCK_K), tl.float32), _NVFP4_VALUE_K256)
    for start in tl.range(0, WIDTH, BLOCK_K):
        x = tl.load(X + start + lane, start + lane < WIDTH, 0)
        gate = _nvfp4_weight_tile(gate_words, gate_scales, row, start, ROWS, WIDTH, TILE_ROWS,
                                  BLOCK_K, _NVFP4_WORD_K256, NATIVE_UNPACK)
        gate_acc += gpu.set_layout(gate * x[None, :], _NVFP4_VALUE_K256)
        up = _nvfp4_weight_tile(up_words, up_scales, row, start, ROWS, WIDTH, TILE_ROWS,
                                BLOCK_K, _NVFP4_WORD_K256, NATIVE_UNPACK)
        up_acc += gpu.set_layout(up * x[None, :], _NVFP4_VALUE_K256)
    return tl.sum(gate_acc, 1), tl.sum(up_acc, 1)

@tr.jit
def _nvfp4_project_tiled(weights, scales, X, row, route,
                         ROWS: tl.constexpr, WIDTH: tl.constexpr, TILE_ROWS: tl.constexpr,
                         BLOCK_K: tl.constexpr, GATE_UP: tl.constexpr, TOP_K: tl.constexpr,
                         NATIVE_UNPACK: tl.constexpr, PREACTIVATED: tl.constexpr = False):
    if (BLOCK_K == 512 and NATIVE_UNPACK and (GATE_UP or PREACTIVATED)
            and WIDTH % 512 == 0 and TILE_ROWS % 4 == 0):
        words = tl.multiple_of(weights.to(tl.pointer_type(tl.uint32)), 16)
        lane = tl.arange(0, 512)
        acc = gpu.set_layout(tl.zeros((TILE_ROWS, 512), tl.float32), _NVFP4_VALUE_K512)
        for start in tl.range(0, WIDTH, 512):
            x = tl.load(X + start + lane) if GATE_UP else tl.load(X + route * WIDTH + start + lane)
            acc += _nvfp4_tile_k512_dot(words, scales, x, row, start, ROWS, WIDTH, TILE_ROWS)
        return tl.sum(acc, 1)
    if GATE_UP or PREACTIVATED and BLOCK_K == 256:
        word_layout: tl.constexpr = _NVFP4_WORD_K256
        value_layout: tl.constexpr = _NVFP4_VALUE_K256
    elif BLOCK_K == 512:
        word_layout: tl.constexpr = gpu.BlockEncoding([1, 2], [1, 32], [4, 1], [1, 0])
        value_layout: tl.constexpr = gpu.BlockEncoding([1, 16], [1, 32], [4, 1], [1, 0])
    else:
        word_layout: tl.constexpr = gpu.BlockEncoding([1, 1], [2, 16], [4, 1], [1, 0])
        value_layout: tl.constexpr = gpu.BlockEncoding([1, 8], [2, 16], [4, 1], [1, 0])
    words = weights.to(tl.pointer_type(tl.uint32))
    if PREACTIVATED:
        words = tl.multiple_of(words, 16)
    lane = tl.arange(0, BLOCK_K)
    acc = gpu.set_layout(tl.zeros((TILE_ROWS, BLOCK_K), tl.float32), value_layout)
    for start in tl.range(0, WIDTH, BLOCK_K):
        weights_tile = _nvfp4_weight_tile(words, scales, row, start, ROWS, WIDTH, TILE_ROWS,
                                         BLOCK_K, word_layout, NATIVE_UNPACK)
        if PREACTIVATED and not GATE_UP:
            x = tl.load(X + route * WIDTH + start + lane, start + lane < WIDTH, 0)
        else:
            x = nvfp4_activations(X, start + lane, WIDTH, GATE_UP, TOP_K, route)
        acc += gpu.set_layout(weights_tile * x[None, :], value_layout)
    return tl.sum(acc, 1)

@tr.jit
def routed_project_nvfp4(Resident, Stage, Layers, Offsets, Ids, X, Y, LAYER: tl.constexpr,
                         NUM_EXPERTS: tl.constexpr, GATE_UP: tl.constexpr, TOP_K: tl.constexpr,
                         ROWS: tl.constexpr, WIDTH: tl.constexpr, TILE_ROWS: tl.constexpr,
                         TILE_WIDTH: tl.constexpr, STAGE_SLOT_BYTES: tl.constexpr,
                         VECTORIZED: tl.constexpr = False, BLOCK_K: tl.constexpr = 0,
                         NATIVE_UNPACK: tl.constexpr = False, PREACTIVATED: tl.constexpr = False,
                         CACHE_LAYERS: tl.constexpr = 0, CACHE_PHASE: tl.constexpr = 0):
    """One tile of E2M1 GEMV with checkpoint-native E4M3FN block scales."""
    if CACHE_PHASE:
        table = Offsets + 2 * (NUM_EXPERTS * CACHE_LAYERS)
        cache = table + 1 + LAYER * (CACHE_HEADER + MAX_SLOTS + TOP_K)
        mask = (tl.load(cache + COPY_MASK).to(tl.uint64) >> 32).to(tl.uint32)
    if CACHE_PHASE == 2:
        while mask != 0:
            route = tl.inline_asm_elementwise("bfind.u32 $0, $1;", "=r,r", [mask],
                                              tl.int32, is_pure=True, pack=1)
            mask ^= tl.full((), 1, tl.uint32) << route
            _routed_project_nvfp4_route(Resident, Stage, Layers, Offsets, Ids, X, Y, route, LAYER,
                                        NUM_EXPERTS, GATE_UP, TOP_K, ROWS, WIDTH, TILE_ROWS, TILE_WIDTH,
                                        STAGE_SLOT_BYTES, VECTORIZED, BLOCK_K, NATIVE_UNPACK, PREACTIVATED, CACHE_PHASE)
    else:
        route = tl.program_id(1)
        active = mask >> route & 1 == 0 if CACHE_PHASE == 1 else True
        _routed_project_nvfp4_route(Resident, Stage, Layers, Offsets, Ids, X, Y, route, LAYER,
                                    NUM_EXPERTS, GATE_UP, TOP_K, ROWS, WIDTH, TILE_ROWS, TILE_WIDTH,
                                    STAGE_SLOT_BYTES, VECTORIZED, BLOCK_K, NATIVE_UNPACK, PREACTIVATED, CACHE_PHASE,
                                    active)

@tr.jit
def _routed_project_nvfp4_route(Resident, Stage, Layers, Offsets, Ids, X, Y, route, LAYER: tl.constexpr,
                                NUM_EXPERTS: tl.constexpr, GATE_UP: tl.constexpr, TOP_K: tl.constexpr,
                                ROWS: tl.constexpr, WIDTH: tl.constexpr, TILE_ROWS: tl.constexpr,
                                TILE_WIDTH: tl.constexpr, STAGE_SLOT_BYTES: tl.constexpr,
                                VECTORIZED: tl.constexpr, BLOCK_K: tl.constexpr, NATIVE_UNPACK: tl.constexpr,
                                PREACTIVATED: tl.constexpr, CACHE_PHASE: tl.constexpr, route_active=True):
    expert = tl.load(Ids + route, route_active, -1).to(tl.int64)
    if (expert >= 0) & (expert < NUM_EXPERTS):
        layer = Layers + LAYER * 18
        resident_offset = tl.load(Offsets + 2 * (LAYER * NUM_EXPERTS + expert))
        plane = (0 if PREACTIVATED else tl.program_id(2)) if GATE_UP else 2
        component = tl.load(layer + 6 + 4 * plane)
        if CACHE_PHASE == 1:
            # The cache planner protects every selected expert from eviction.
            # A hit never reads the staging allocation used by the copy stream.
            bank = Resident + tl.load(layer + 2) + resident_offset
        else:
            if resident_offset >= 0:
                bank = Resident + tl.load(layer + 2) + resident_offset
            else:
                bank = Stage + route.to(tl.int64) * STAGE_SLOT_BYTES

        weights = bank + component
        row = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
        scales = weights + ROWS * (WIDTH // 2)
        global_scale = tl.load((scales + ROWS * (WIDTH // 16)).to(tl.pointer_type(tl.float32)))
        if PREACTIVATED and GATE_UP:
            up_weights = bank + tl.load(layer + 10)
            up_scales = up_weights + ROWS * (WIDTH // 2)
            up_multiplier = tl.load((up_scales + ROWS * (WIDTH // 16)).to(tl.pointer_type(tl.float32)))
            if TILE_ROWS >= 8 or (TILE_ROWS == 4 and BLOCK_K == 512):
                gate, up = _nvfp4_gate_up_paired_tiled(weights, scales, up_weights, up_scales, X, row,
                                                     ROWS, WIDTH, TILE_ROWS, BLOCK_K, NATIVE_UNPACK)
            else:
                gate = _nvfp4_project_tiled(weights, scales, X, row, route, ROWS, WIDTH, TILE_ROWS,
                                           BLOCK_K, True, TOP_K, NATIVE_UNPACK)
                up = _nvfp4_project_tiled(up_weights, up_scales, X, row, route, ROWS, WIDTH, TILE_ROWS,
                                         BLOCK_K, True, TOP_K, NATIVE_UNPACK)
            gate *= global_scale
            up *= up_multiplier
            result = (gate / (1.0 + tl.exp(-gate))) * up
        elif BLOCK_K:
            result = _nvfp4_project_tiled(weights, scales, X, row, route, ROWS, WIDTH, TILE_ROWS,
                                         BLOCK_K, GATE_UP, TOP_K, NATIVE_UNPACK, PREACTIVATED) * global_scale
        elif VECTORIZED:
            # Keep the original FP32 multiply and reduction order. Moving the
            # multiplier after the sum changes greedy tokens on long prompts.
            group = tl.arange(0, TILE_WIDTH // 16)
            pair = tl.arange(0, TILE_WIDTH // 2)
            col = tl.arange(0, TILE_WIDTH)
            x = nvfp4_activations(X, col, WIDTH, GATE_UP, TOP_K, route)
            active = (row[:, None] < ROWS) & (group[None, :] < WIDTH // 16)
            packed = tl.load(weights + row[:, None] * (WIDTH // 2) + pair[None, :],
                             (row[:, None] < ROWS) & (pair[None, :] < WIDTH // 2), 0)
            packed = tl.reshape(tl.broadcast_to(packed[:, :, None], (TILE_ROWS, TILE_WIDTH // 2, 2)),
                                (TILE_ROWS, TILE_WIDTH))
            code = packed >> (4 * (col[None, :] % 2))
            scale = tl.load(scales + row[:, None] * (WIDTH // 16) + group[None, :], active, 0)
            scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            scale = tl.reshape(tl.broadcast_to(scale[:, :, None], (TILE_ROWS, TILE_WIDTH // 16, 16)),
                               (TILE_ROWS, TILE_WIDTH))
            values = ((decode_e2m1(code) * scale) * global_scale) * x[None, :]
            values = gpu.set_layout(values, _NVFP4_GATE_SUM) if GATE_UP else gpu.set_layout(values, _NVFP4_DOWN_SUM)
            result = tl.sum(values, 1)
        else:
            # Older artifacts use the original specialization.
            col = tl.arange(0, TILE_WIDTH)
            x = nvfp4_activations(X, col, WIDTH, GATE_UP, TOP_K, route)
            active = (row[:, None] < ROWS) & (col[None, :] < WIDTH)
            packed = tl.load(weights + row[:, None] * (WIDTH // 2) + col[None, :] // 2, active, 0)
            code = (packed >> (4 * (col[None, :] % 2))) & 15
            scale = tl.load(scales + row[:, None] * (WIDTH // 16) + col[None, :] // 16, active, 0)
            scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            result = tl.sum(((decode_e2m1(code) * scale) * global_scale) * x[None, :], 1)
        tl.store(Y + (plane * TOP_K + route if GATE_UP else route) * ROWS + row, result, row < ROWS)
