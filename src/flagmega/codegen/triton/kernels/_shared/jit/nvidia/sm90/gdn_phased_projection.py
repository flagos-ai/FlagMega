# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare GDN projections for the phased SM90 schedule."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra import libdevice

from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_whole_head_direct import _normalize_qk_exact


@triton.jit
def _projection_partials(weight, head, chunks, lanes, activation, PROJ_K: tl.constexpr):
    row = weight.to(tl.pointer_type(tl.uint32)) + head * (PROJ_K // 256 * 34)
    active = chunks < (PROJ_K // 128)
    block = row + chunks // 2 * 34
    header = tl.load(block, active, 0)
    scales = tl.load(block + 1, active, 0)
    d = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    group = (chunks % 2 * 4)[:, None] + lanes[None, :] // 32
    multiplier = (((scales[:, None] >> (group * 4)) & 15)
                  | (((header[:, None] >> (16 + group * 2)) & 3) << 4)).to(tl.int32) - 32

    # Each warp loads the sixteen consecutive words of its 128-element
    # chunk. A shuffle distributes those words to the original FP32 lanes.
    lane = lanes % 32
    packed = tl.load(block[:, None] + (2 + chunks % 2 * 16)[:, None] + lane[None, :],
                     (lane[None, :] < 16) & active[:, None], other=0)
    source = lanes[None, :] // 32 * 4 + lane[None, :] % 16 // 4
    shift = (lane[None, :] % 4) * 8 + lane[None, :] // 16 * 4
    code_value = tl.inline_asm_elementwise(
        """{
        .reg .b32 word, code, table, low, high;
        .reg .s32 signed_value;
        .reg .pred upper;
        shfl.sync.idx.b32 word, $1, $2, 31, -1;
        bfe.u32 code, word, $3, 4;
        and.b32 table, code, 7;
        or.b32 table, table, 0x8880;
        prmt.b32 low, 0xbfad9881, 0xf6eaddcf, table;
        prmt.b32 high, 0x26190d01, 0x71594535, table;
        setp.ge.u32 upper, code, 8;
        selp.b32 word, high, low, upper;
        bfe.s32 signed_value, word, 0, 8;
        cvt.rn.f32.s32 $0, signed_value;
        }""",
        constraints="=f,r,r,r", args=[packed, source, shift],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    decoded = d[:, None] * multiplier.to(tl.float32) * code_value
    return tl.sum(decoded * activation, 1)

@triton.jit
def _ordered_sum(partials, chunks, WARPS: tl.constexpr, CHUNKS: tl.constexpr):
    if WARPS == 1:
        total = 0.0
        for i in tl.static_range(CHUNKS):
            total += tl.sum(tl.where(chunks == i, partials, 0.0), 0)
    else:
        shared = tle.gpu.alloc((triton.next_power_of_2(CHUNKS),), tl.float32)
        tl.store(tle.gpu.local_ptr(shared, (chunks,)), partials)
        tl.debug_barrier()
        total = 0.0
        for i in tl.static_range(CHUNKS):
            total += tl.load(tle.gpu.local_ptr(shared, (i,)))
    return total

@triton.jit
def _prepare_gates(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                   head, WARPS: tl.constexpr, BETA: tl.constexpr, DECAY: tl.constexpr,
                   PROJ_K: tl.constexpr, VALUE_HEADS: tl.constexpr):
    CHUNKS: tl.constexpr = PROJ_K // 128
    CHUNK_TILE: tl.constexpr = triton.next_power_of_2(CHUNKS)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    chunks = tle.gpu.set_layout(tl.arange(0, CHUNK_TILE), tle.gpu.SlicedEncoding(1, layout))
    lanes = tle.gpu.set_layout(tl.arange(0, 128), tle.gpu.SlicedEncoding(0, layout))
    active = chunks[:, None] < CHUNKS
    values = tl.load(projection_input + chunks[:, None] * 128 + lanes[None, :], active, 0).reshape(CHUNK_TILE, 4, 32)

    scale = tl.max(tl.abs(values), 2) * (1.0 / 127.0)
    inverse = tl.where(scale > 0.0, tl.div_rn(1.0, scale), 0.0)
    quantized = libdevice.round(values * inverse[:, :, None])
    activation = (quantized * scale.to(tl.float16).to(tl.float32)[:, :, None]).reshape(CHUNK_TILE, 128)
    activation = tle.gpu.set_layout(activation, layout)
    if BETA:
        beta = _ordered_sum(
            _projection_partials(b_weight, head, chunks, lanes, activation, PROJ_K), chunks, WARPS, CHUNKS
        )
        tl.store(gate_scratch + head, tl.sigmoid(beta))
    if DECAY:
        a = _ordered_sum(_projection_partials(a_weight, head, chunks, lanes, activation, PROJ_K), chunks, WARPS, CHUNKS)
        exponent = a + tl.load(dt_bias + head)
        softplus = tl.where(exponent > 20.0, exponent, libdevice.log1p(libdevice.exp(exponent)))
        decay = libdevice.exp(-libdevice.exp(tl.load(a_log + head)) * softplus)
        tl.store(gate_scratch + VALUE_HEADS + head, decay)

@triton.jit
def _prepare_qk(
    qkv, qk_norm_scratch, head, EPS: tl.constexpr, WARPS: tl.constexpr, KEY_HEADS: tl.constexpr, KEY_DIM: tl.constexpr
):
    lane_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, tle.gpu.BlockEncoding(
        [1, 1], [1, 32], [WARPS, 1], [1, 0]))
    lanes = tle.gpu.set_layout(tl.arange(0, KEY_DIM), lane_layout)
    idx = head * KEY_DIM + lanes
    values = _normalize_qk_exact(tl.load(qkv + idx), EPS)
    values *= tl.where(head < KEY_HEADS, KEY_DIM ** -0.5, 1.0)
    tl.store(qk_norm_scratch + idx, values)

@triton.jit
def whole_head_sm90_prep_v4(qkv, projection_input, b_weight, a_weight, a_log, dt_bias,
                           qk_norm_scratch, gate_scratch, task, QK_EPS: tl.constexpr,
                           GRID: tl.constexpr, WARPS: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048):
    if GRID == VALUE_HEADS and 2 * KEY_HEADS == VALUE_HEADS:
        _prepare_qk(qkv, qk_norm_scratch, task, QK_EPS, WARPS, KEY_HEADS, KEY_DIM)
        _prepare_gates(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                       task, WARPS, True, True, PROJ_K, VALUE_HEADS)
    elif GRID == VALUE_HEADS + 2 * KEY_HEADS:
        if task < VALUE_HEADS:
            _prepare_gates(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                           task, WARPS, True, True, PROJ_K, VALUE_HEADS)
        else:
            _prepare_qk(qkv, qk_norm_scratch, task - VALUE_HEADS, QK_EPS, WARPS, KEY_HEADS, KEY_DIM)
    else:
        tl.static_assert(GRID == 2 * VALUE_HEADS + 2 * KEY_HEADS)
        if task < VALUE_HEADS:
            _prepare_gates(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                           task, WARPS, True, False, PROJ_K, VALUE_HEADS)
        elif task < 2 * VALUE_HEADS:
            _prepare_gates(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                           task - VALUE_HEADS, WARPS, False, True, PROJ_K, VALUE_HEADS)
        else:
            _prepare_qk(qkv, qk_norm_scratch, task - 2 * VALUE_HEADS, QK_EPS, WARPS, KEY_HEADS, KEY_DIM)

@triton.jit
def whole_head_sm90_core_v4(qkv, qk_norm_scratch, gate_scratch, state, core_scratch, task,
                           GRID: tl.constexpr, WARPS: tl.constexpr, EVICTION: tl.constexpr = "",
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048):
    ROWS: tl.constexpr = (VALUE_HEADS * VALUE_DIM) // GRID
    state_layout: tl.constexpr = tle.gpu.BlockEncoding([ROWS // WARPS, 4], [1, 32], [WARPS, 1], [1, 0])
    rows = task * ROWS + tle.gpu.set_layout(tl.arange(0, ROWS), tle.gpu.SlicedEncoding(1, state_layout))
    keys = tle.gpu.set_layout(tl.arange(0, KEY_DIM), tle.gpu.SlicedEncoding(0, state_layout))
    head = task // (GRID // VALUE_HEADS)
    state_ptr = state + rows[:, None] * KEY_DIM + keys[None, :]
    previous = tl.load(state_ptr, eviction_policy=EVICTION)
    query_ptr = qk_norm_scratch + (head % KEY_HEADS) * KEY_DIM + keys
    query = tl.load(query_ptr)
    key = tl.load(query_ptr + KEY_HEADS * KEY_DIM)
    beta = tl.load(gate_scratch + head)
    decay = tl.load(gate_scratch + VALUE_HEADS + head)
    value = tl.load(qkv + 2 * KEY_HEADS * KEY_DIM + rows)

    decayed = previous * decay
    delta = (value - tl.sum(decayed * key[None, :], 1)) * beta
    updated = decayed + delta[:, None] * key[None, :]
    tl.store(state_ptr, updated)
    tl.store(core_scratch + rows, tl.sum(updated * query[None, :], 1))

@triton.jit
def whole_head_sm90_norm_v4(core_scratch, z, norm_weight, result, task, EPS: tl.constexpr,
                           GRID: tl.constexpr, WARPS: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048):
    tl.static_assert(GRID == VALUE_HEADS and WARPS == 1)
    layout: tl.constexpr = tle.gpu.BlockEncoding([4], [32], [1], [0])
    lane = tle.gpu.set_layout(tl.arange(0, VALUE_DIM), layout)
    idx = task * VALUE_DIM + lane
    core = tl.load(core_scratch + idx)
    rms = tl.rsqrt(tl.sum(core * core, 0) * (1.0 / VALUE_DIM) + EPS)
    weight = tl.load(norm_weight + lane)
    gate = tl.sigmoid(tl.load(z + idx))
    tl.store(result + idx, core * rms * weight * gate)

@triton.jit
def prep_v4(qkv, projection_input, b_weight, a_weight, a_log, dt_bias, qk_norm_scratch,
            gate_scratch, QK_EPS: tl.constexpr, GRID: tl.constexpr, WARPS: tl.constexpr):
    whole_head_sm90_prep_v4(qkv, projection_input, b_weight, a_weight, a_log, dt_bias,
                           qk_norm_scratch, gate_scratch, tl.program_id(0), QK_EPS, GRID, WARPS)

@triton.jit
def core_v4(qkv, qk_norm_scratch, gate_scratch, state, core_scratch, GRID: tl.constexpr,
            WARPS: tl.constexpr, EVICTION: tl.constexpr = ""):
    whole_head_sm90_core_v4(qkv, qk_norm_scratch, gate_scratch, state, core_scratch,
                           tl.program_id(0), GRID, WARPS, EVICTION)

@triton.jit
def norm_v4(core_scratch, z, norm_weight, result, EPS: tl.constexpr, GRID: tl.constexpr, WARPS: tl.constexpr):
    whole_head_sm90_norm_v4(core_scratch, z, norm_weight, result, tl.program_id(0), EPS, GRID, WARPS)
