# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Q8 GDN recurrence, history and committed state operations."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.gdn_q8_projection import (
    _ab_gates,
    _conv,
    _history_offsets,
    _unit_l2,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.glu_wpr import _q8_lanes, _warp_lanes


@triton.jit
def _rms_silu_rows(scratch, z, gamma, out, head, EPS: tl.constexpr,
                   NW: tl.constexpr, SIGMOID_ONLY: tl.constexpr, ROWS: tl.constexpr,
                   Q8: tl.constexpr, NUM_VALUE_HEADS: tl.constexpr = 48, VALUE_DIM: tl.constexpr = 128):
    GROUPS: tl.constexpr = VALUE_DIM // 32
    ITERATIONS: tl.constexpr = (GROUPS + NW - 1) // NW
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [NW, 1], [1, 0])
    warp, lane = _warp_lanes(NW, layout)
    scales = ()
    for i in tl.static_range(ITERATIONS):
        col = (i * NW + warp) * 32 + lane
        scales += (tl.load(gamma + col, col < VALUE_DIM, 0).to(tl.float32),)
    for m in tl.static_range(ROWS):
        row = m * NUM_VALUE_HEADS + head
        cores = ()
        squares = gpu.set_layout(tl.full((NW, 32), 0., tl.float32), layout)
        for i in tl.static_range(ITERATIONS):
            col = (i * NW + warp) * 32 + lane
            core = tl.load(scratch + row * VALUE_DIM + col, col < VALUE_DIM, 0, cache_modifier=".cg")
            cores += (core,)
            squares = tl.fma(core, core, squares)
        inv = tl.rsqrt(tl.sum(tl.sum(squares, 1), 0) * (1. / VALUE_DIM) + EPS)
        for i in tl.static_range(ITERATIONS):
            group = i * NW + warp
            col = group * 32 + lane
            value = tl.load(z + row * VALUE_DIM + col, col < VALUE_DIM, 0).to(tl.float32)
            gate = tl.sigmoid(value)
            if not SIGMOID_ONLY:
                gate *= value
            y = cores[i] * inv * scales[i] * gate
            if Q8:
                q, header = _q8_lanes(y.to(z.dtype.element_ty).to(tl.float32))
                record = row * GROUPS + group
                q8_u32 = out.to(tl.pointer_type(tl.uint32))
                tl.store(out + record * 36 + 4 + lane, q.to(tl.uint8), col < VALUE_DIM, eviction_policy="evict_last")
                tl.store(q8_u32 + record * 9, header, (lane == 0) & (group < GROUPS), eviction_policy="evict_last")
            else:
                tl.store(out + row * VALUE_DIM + col, y, col < VALUE_DIM)


@triton.jit
def _normalize_qk(qkv, normalized, head, QK_NORM_ADD: tl.constexpr,
                  QK_NORM_EPS: tl.constexpr, ROUND_QK: tl.constexpr):
    i = head * 128 + tl.arange(0, 128)
    value = tl.load(qkv + i).to(tl.float32)
    if head < 32:
        value = _unit_l2(value, QK_NORM_ADD, QK_NORM_EPS)
        if ROUND_QK:
            value = value.to(qkv.dtype.element_ty).to(tl.float32)
    tl.store(normalized + i, value, eviction_policy="evict_last")

@triton.jit
def _rms_silu(scratch, z, gamma, out, head, EPS: tl.constexpr,
              NW: tl.constexpr, SIGMOID_ONLY: tl.constexpr):
    layout: tl.constexpr = gpu.BlockEncoding([4], [32], [NW], [0])
    i = gpu.set_layout(tl.arange(0, 128), layout)
    offset = head * 128 + i
    # cg bypasses stale per-SM L1 data in the last-arrival epilogue.
    core = tl.load(scratch + offset, cache_modifier=".cg")
    value = tl.load(z + offset).to(tl.float32)
    scale = tl.load(gamma + i).to(tl.float32)
    inv = tl.rsqrt(tl.sum(core * core, 0) * (1. / 128.) + EPS)
    gate = tl.sigmoid(value)
    if not SIGMOID_ONLY:
        gate *= value
    tl.store(out + offset, core * inv * scale * gate)

@triton.jit
def _recurrent_delta_step(old, key, value, gate, beta):
    # Reduce before applying decay, as in the single-row recurrent update.
    recall = tl.sum(old * key[None, :], 1)
    delta = (value - gate * recall) * beta
    return tl.fma(gate, old, delta[:, None] * key[None, :])

@triton.jit
def _state_update(conv, beta, gate, state, head, TILE_V: tl.constexpr,
                  NUM_WARPS: tl.constexpr, PRESCALE_Q: tl.constexpr, TILED_HEADS: tl.constexpr, state_out=None,
                  NUM_KEY_HEADS: tl.constexpr = 16, NUM_VALUE_HEADS: tl.constexpr = 48,
                       KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128):
    start = tl.program_id(1) * TILE_V
    q_head = head % NUM_KEY_HEADS if TILED_HEADS else head // (NUM_VALUE_HEADS // NUM_KEY_HEADS)
    layout: tl.constexpr = gpu.BlockEncoding([1, 4], [1, 32], [NUM_WARPS, 1], [1, 0])
    k = gpu.set_layout(tl.arange(0, KEY_DIM), gpu.SlicedEncoding(0, layout))
    row = gpu.set_layout(start + tl.arange(0, TILE_V), gpu.SlicedEncoding(1, layout))
    qv = tl.load(conv + q_head * KEY_DIM + k, eviction_policy="evict_last").to(tl.float32)
    kv = tl.load(conv + (q_head + NUM_KEY_HEADS) * KEY_DIM + k, eviction_policy="evict_last").to(tl.float32)
    if not PRESCALE_Q:
        qv *= (KEY_DIM ** -0.5)
    g = tl.load(gate + head)
    b = tl.load(beta + head)
    offset = (head * VALUE_DIM + row[:, None]) * KEY_DIM + k[None, :]
    old = tl.load(state + offset, eviction_policy="evict_first")
    # The reduction axis belongs to one warp. Triton lowers both sums to
    # lane-local adds and warp shuffles under this layout.
    value = tl.load(conv + 2 * NUM_KEY_HEADS * KEY_DIM + head * VALUE_DIM + row).to(tl.float32)
    new = _recurrent_delta_step(old, kv, value, g, b)
    state_out = state if state_out is None else state_out
    tl.store(state_out + offset, new, eviction_policy="evict_first")
    core = tl.sum(new * qv[None, :], 1)
    return row, core

@triton.jit
def _state_head_tile(TILE_V: tl.constexpr, HEAD_CONTIGUOUS: tl.constexpr,
                     NUM_VALUE_HEADS: tl.constexpr = 48, VALUE_DIM: tl.constexpr = 128):
    if HEAD_CONTIGUOUS:
        tiles: tl.constexpr = VALUE_DIM // TILE_V
        linear = tl.program_id(1) * NUM_VALUE_HEADS + tl.program_id(0)
        return linear // tiles, linear % tiles
    return tl.program_id(0), tl.program_id(1)

@triton.jit
def _state_prefix_step(conv, beta, gate, s, head, q_head, k, row, m,
                       NUM_KEY_HEADS: tl.constexpr = 16, NUM_VALUE_HEADS: tl.constexpr = 48,
                       KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128, CONV_CHANNELS: tl.constexpr = 10240):
    conv_m = conv + m * CONV_CHANNELS
    kv = tl.load(conv_m + (q_head + NUM_KEY_HEADS) * KEY_DIM + k, eviction_policy="evict_last").to(tl.float32)
    g = tl.load(gate + m * NUM_VALUE_HEADS + head)
    b = tl.load(beta + m * NUM_VALUE_HEADS + head)
    value = tl.load(conv_m + 2 * NUM_KEY_HEADS * KEY_DIM + head * VALUE_DIM + row).to(tl.float32)
    return _recurrent_delta_step(s, kv, value, g, b)

@triton.jit
def _state_step(conv, beta, gate, scratch, s, head, q_head, k, row, m,
                dtype: tl.constexpr, PRESCALE_Q: tl.constexpr, ROUND_CORE: tl.constexpr,
                NUM_KEY_HEADS: tl.constexpr = 16, NUM_VALUE_HEADS: tl.constexpr = 48,
                       KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128, CONV_CHANNELS: tl.constexpr = 10240):
    qv = tl.load(conv + m * CONV_CHANNELS + q_head * KEY_DIM + k, eviction_policy="evict_last").to(tl.float32)
    if not PRESCALE_Q:
        qv *= (KEY_DIM ** -0.5)
    s = _state_prefix_step(
        conv, beta, gate, s, head, q_head, k, row, m, NUM_KEY_HEADS, NUM_VALUE_HEADS, KEY_DIM, VALUE_DIM, CONV_CHANNELS
    )
    core = tl.sum(s * qv[None, :], 1)
    if ROUND_CORE:
        core = core.to(dtype).to(tl.float32)
    tl.store(scratch + (m * NUM_VALUE_HEADS + head) * VALUE_DIM + row, core, cache_modifier=".cg")
    return s

@triton.jit
def _state_update_rows(conv, beta, gate, state, scratch, head, v_tile, dtype: tl.constexpr,
                       TILE_V: tl.constexpr, NUM_WARPS: tl.constexpr, PRESCALE_Q: tl.constexpr,
                       TILED_HEADS: tl.constexpr, ROUND_CORE: tl.constexpr, ROWS: tl.constexpr,
                       UNROLL_M: tl.constexpr, state_out=None,
                       NUM_KEY_HEADS: tl.constexpr = 16, NUM_VALUE_HEADS: tl.constexpr = 48,
                       KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128, CONV_CHANNELS: tl.constexpr = 10240):
    q_head = head % NUM_KEY_HEADS if TILED_HEADS else head // (NUM_VALUE_HEADS // NUM_KEY_HEADS)
    layout: tl.constexpr = gpu.BlockEncoding([1, 4], [1, 32], [NUM_WARPS, 1], [1, 0])
    k = gpu.set_layout(tl.arange(0, KEY_DIM), gpu.SlicedEncoding(0, layout))
    row = gpu.set_layout(v_tile * TILE_V + tl.arange(0, TILE_V), gpu.SlicedEncoding(1, layout))
    offset = (head * VALUE_DIM + row[:, None]) * KEY_DIM + k[None, :]
    s = tl.load(state + offset, eviction_policy="evict_first")
    if UNROLL_M:
        for m in tl.static_range(ROWS):
            s = _state_step(
                conv,
                beta,
                gate,
                scratch,
                s,
                head,
                q_head,
                k,
                row,
                m,
                dtype,
                PRESCALE_Q,
                ROUND_CORE,
                NUM_KEY_HEADS,
                NUM_VALUE_HEADS,
                KEY_DIM,
                VALUE_DIM,
                CONV_CHANNELS,
            )
    else:
        for m in tl.range(ROWS, loop_unroll_factor=1):
            s = _state_step(
                conv,
                beta,
                gate,
                scratch,
                s,
                head,
                q_head,
                k,
                row,
                m,
                dtype,
                PRESCALE_Q,
                ROUND_CORE,
                NUM_KEY_HEADS,
                NUM_VALUE_HEADS,
                KEY_DIM,
                VALUE_DIM,
                CONV_CHANNELS,
            )
    state_out = state if state_out is None else state_out
    tl.store(state_out + offset, s, eviction_policy="evict_first")

@triton.jit
def _commit_q_history(history, history_out, qkv, head, COUNT: tl.constexpr):
    channel = head * 128 + tl.arange(0, 128)
    hist, step = _history_offsets(channel, 1)
    for tap in tl.static_range(3):
        if COUNT + tap < 3:
            value = tl.load(history + hist + (COUNT + tap) * step)
        else:
            value = tl.load(qkv + (COUNT + tap - 3) * 10240 + channel)
        tl.store(history_out + hist + tap * step, value)

@triton.jit
def _gdn_commit_prefix_prep_kernel(
    history, history_out, traces, rdata, weight_offsets, normalized, beta, gate,
    ROWS: tl.constexpr, COUNT: tl.constexpr,
    CONV_DTYPE: tl.constexpr, DT_DTYPE: tl.constexpr, A_DTYPE: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr, ROUND_BEFORE_ACTIVATION: tl.constexpr, CURRENT_FIRST: tl.constexpr,
    QK_NORM_ADD: tl.constexpr, QK_NORM_EPS: tl.constexpr, ROUND_BETA: tl.constexpr,
):
    pid, layer = tl.program_id(0), tl.program_id(1)
    offsets = weight_offsets + layer * 5
    trace_offset = layer * ROWS * 10240
    if pid < 48:
        wa = rdata + tl.load(offsets + 1)
        wb = rdata + tl.load(offsets + 2)
        dt = (rdata + tl.load(offsets + 3)).to(tl.pointer_type(DT_DTYPE))
        decay = (rdata + tl.load(offsets + 4)).to(tl.pointer_type(A_DTYPE))
        projection_input = tl.load(traces + layer * 2 + 1).to(tl.pointer_type(tl.bfloat16))
        gate_offset = layer * ROWS * 48
        _ab_gates(projection_input, wa, wb, dt, decay,
                  beta + gate_offset, gate + gate_offset, pid, False, True, True, ROUND_BETA,
                  COUNT, OPTIMIZED=True)
    else:
        qkv = tl.load(traces + layer * 2).to(tl.pointer_type(tl.bfloat16))
        # Each layer occupies 1280 * 3 * 8 scalar BF16 elements.
        source = history + layer * 30720
        destination = history_out + layer * 30720
        head = pid - 48
        if head < 16:
            _commit_q_history(source, destination, qkv, head, COUNT)
        else:
            weight = (rdata + tl.load(offsets)).to(tl.pointer_type(CONV_DTYPE))
            _conv(source, qkv, weight, normalized + trace_offset,
                  head, 4, 1, ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST, True,
                  QK_NORM_ADD, QK_NORM_EPS, True, COUNT, destination, VECTOR_WEIGHTS=True)

@triton.jit
def _gdn_commit_prefix_kernel(
    normalized, beta, gate, backup, state, ROWS: tl.constexpr, COUNT: tl.constexpr,
    TILED_HEADS: tl.constexpr, TILE_V: tl.constexpr = 16, NUM_WARPS: tl.constexpr = 4,
    CTA_ORDER: tl.constexpr = 0, BACKUP_CACHE: tl.constexpr = 0,
):
    layer = tl.program_id(2)
    if CTA_ORDER == 1:
        tile, head = tl.program_id(0), tl.program_id(1)
    elif CTA_ORDER == 2:
        index = tl.program_id(0)
        q_group, v_group = index // 3, index % 3
        head = v_group * 16 + q_group if TILED_HEADS else index
        tile = tl.program_id(1)
    else:
        head, tile = tl.program_id(0), tl.program_id(1)
    layout: tl.constexpr = gpu.BlockEncoding([1, 4], [1, 32], [NUM_WARPS, 1], [1, 0])
    k = gpu.set_layout(tl.arange(0, 128), gpu.SlicedEncoding(0, layout))
    row = gpu.set_layout(tile * TILE_V + tl.arange(0, TILE_V), gpu.SlicedEncoding(1, layout))
    offset = ((layer * 48 + head) * 128 + row[:, None]) * 128 + k[None, :]
    q_head = head % 16 if TILED_HEADS else head // 3
    conv = normalized + layer * ROWS * 10240
    if BACKUP_CACHE:
        if BACKUP_CACHE == 1:
            load: tl.constexpr = "ld.global.cs.v4.f32"
        else:
            load: tl.constexpr = "ld.global.nc.L1::no_allocate.v4.f32"
        s = tl.inline_asm_elementwise(
            load + " {$0,$1,$2,$3}, [$4];",
            "=f,=f,=f,=f,l,l,l,l", [backup + offset], tl.float32, True, 4)
    else:
        s = tl.load(backup + offset, eviction_policy="evict_first")
    for m in tl.static_range(COUNT):
        s = _state_prefix_step(conv, beta + layer * ROWS * 48, gate + layer * ROWS * 48,
                               s, head, q_head, k, row, m)
    if BACKUP_CACHE:
        tl.store(state + offset, s, cache_modifier=".cs")
    else:
        tl.store(state + offset, s, eviction_policy="evict_first")

@triton.jit
def _gdn_state_core_kernel(
    conv, beta, gate, state, scratch, done, z, gamma, out,
    TILE_V: tl.constexpr, NUM_WARPS: tl.constexpr, FUSE_EPILOGUE: tl.constexpr,
    PRESCALE_Q: tl.constexpr, EPS: tl.constexpr, TILED_HEADS: tl.constexpr = True,
    ROUND_CORE: tl.constexpr = False, SIGMOID_ONLY: tl.constexpr = False,
    ROWS: tl.constexpr = 1, UNROLL_M: tl.constexpr = False, HEAD_CONTIGUOUS: tl.constexpr = False,
):
    head, v_tile = _state_head_tile(TILE_V, HEAD_CONTIGUOUS)
    if ROWS == 1 and not HEAD_CONTIGUOUS:
        row, core = _state_update(conv, beta, gate, state, head, TILE_V, NUM_WARPS, PRESCALE_Q, TILED_HEADS)
        if ROUND_CORE:
            core = core.to(out.dtype.element_ty).to(tl.float32)
        tl.store(scratch + head * 128 + row, core, cache_modifier=".cg")
    else:
        _state_update_rows(conv, beta, gate, state, scratch, head, v_tile, out.dtype.element_ty,
                           TILE_V, NUM_WARPS, PRESCALE_Q, TILED_HEADS, ROUND_CORE, ROWS, UNROLL_M)
    if FUSE_EPILOGUE:
        # Publish all row stores before this CTA joins the per-head release
        # sequence. The last arrival acquires each earlier CTA's stores.
        tl.debug_barrier()
        old_count = tl.atomic_add(done + head, 1, sem="acq_rel", scope="gpu")
        if old_count == 128 // TILE_V - 1:
            tl.store(done + head, 0)
            if ROWS == 1:
                _rms_silu(scratch, z, gamma, out, head, EPS, NUM_WARPS, SIGMOID_ONLY)
            else:
                _rms_silu_rows(scratch, z, gamma, out, head, EPS, NUM_WARPS, SIGMOID_ONLY, ROWS, False)

@triton.jit
def _gdn_rms_silu_out_kernel(scratch, z, gamma, out, EPS: tl.constexpr,
                            SIGMOID_ONLY: tl.constexpr = False):
    _rms_silu(scratch, z, gamma, out, tl.program_id(0), EPS, 1, SIGMOID_ONLY)
