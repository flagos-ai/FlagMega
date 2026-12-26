# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Q8 GDN convolution and gate preparation."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra.cuda import libdevice

from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.glu_wpr import (
    _packets,
    _reduce_glu,
    _warp_lanes,
)


@triton.jit
def _unit_l2(value, ADD_EPS: tl.constexpr, EPS: tl.constexpr):
    ss = tl.sum(value * value, 0)
    if ADD_EPS:
        return value * tl.rsqrt(ss + EPS)
    return value / tl.maximum(tl.sqrt(ss), EPS)

@triton.jit
def _conv_weights(weight, channel, DTYPE: tl.constexpr, VECTOR_WEIGHTS: tl.constexpr):
    taps = weight + channel * 4
    if VECTOR_WEIGHTS and weight.dtype.element_ty == tl.float32:
        w0, w1, w2, w3 = tl.inline_asm_elementwise(
            "ld.global.nc.L1::no_allocate.v4.f32 {$0,$1,$2,$3}, [$4];",
            "=f,=f,=f,=f,l", [taps], (tl.float32, tl.float32, tl.float32, tl.float32), True, 1)
    else:
        w0, w1, w2, w3 = tl.load(taps), tl.load(taps + 1), tl.load(taps + 2), tl.load(taps + 3)
    w0, w1 = w0.to(DTYPE).to(tl.float32), w1.to(DTYPE).to(tl.float32)
    w2, w3 = w2.to(DTYPE).to(tl.float32), w3.to(DTYPE).to(tl.float32)
    return w0, w1, w2, w3

@triton.jit
def _history_offsets(channel, HIST_LAYOUT: tl.constexpr):
    if HIST_LAYOUT == 1:
        hist = channel // 8 * 24 + channel % 8
        step: tl.constexpr = 8
    else:
        hist = 3 * channel
        step: tl.constexpr = 1
    return hist, step

@triton.jit
def _conv_sample(h0, h1, h2, x, w0, w1, w2, w3, DTYPE: tl.constexpr,
                 ROUND_PRODUCTS: tl.constexpr, ROUND_BEFORE_ACTIVATION: tl.constexpr,
                 CURRENT_FIRST: tl.constexpr):
    if ROUND_PRODUCTS:
        p0 = (h0 * w0).to(DTYPE).to(tl.float32)
        p1 = (h1 * w1).to(DTYPE).to(tl.float32)
        p2 = (h2 * w2).to(DTYPE).to(tl.float32)
        p3 = (x * w3).to(DTYPE).to(tl.float32)
        value = p3 + p0 + p1 + p2 if CURRENT_FIRST else p0 + p1 + p2 + p3
    else:
        if CURRENT_FIRST:
            value = tl.fma(h2, w2, tl.fma(h1, w1, tl.fma(h0, w0, x * w3)))
        else:
            value = tl.fma(x, w3, tl.fma(h2, w2, tl.fma(h1, w1, h0 * w0)))
    if ROUND_BEFORE_ACTIVATION:
        value = value.to(DTYPE).to(tl.float32)
    value = (value * tl.sigmoid(value)).to(DTYPE).to(tl.float32)
    return value

@triton.jit
def _conv(history, current, weight, out, head, NW: tl.constexpr,
          HIST_LAYOUT: tl.constexpr, ROUND_PRODUCTS: tl.constexpr,
          ROUND_BEFORE_ACTIVATION: tl.constexpr, CURRENT_FIRST: tl.constexpr,
          NORMALIZE: tl.constexpr, QK_NORM_ADD: tl.constexpr,
          QK_NORM_EPS: tl.constexpr, PRESCALE_Q: tl.constexpr, ROWS: tl.constexpr = 1,
          history_out=None, VECTOR_WEIGHTS: tl.constexpr = False):
    layout: tl.constexpr = gpu.BlockEncoding([1], [32], [NW], [0])
    channel = head * 128 + gpu.set_layout(tl.arange(0, 128), layout)
    dtype: tl.constexpr = current.dtype.element_ty
    w0, w1, w2, w3 = _conv_weights(weight, channel, dtype, VECTOR_WEIGHTS)
    hist, step = _history_offsets(channel, HIST_LAYOUT)
    h0 = tl.load(history + hist).to(tl.float32)
    h1 = tl.load(history + hist + step).to(tl.float32)
    h2 = tl.load(history + hist + 2 * step).to(tl.float32)
    for m in tl.static_range(ROWS):
        x = tl.load(current + m * 10240 + channel).to(tl.float32)
        value = _conv_sample(h0, h1, h2, x, w0, w1, w2, w3, dtype,
                             ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST)
        if NORMALIZE and head < 32:
            value = _unit_l2(value, QK_NORM_ADD, QK_NORM_EPS)
            if PRESCALE_Q:
                value = tl.where(head < 16, value * 0.08838834764831845, value)
        tl.store(out + m * 10240 + channel, value, eviction_policy="evict_last")
        h0, h1, h2 = h1, h2, x
    if history_out is None:
        history_out = history
    tl.store(history_out + hist, h0)
    tl.store(history_out + hist + step, h1)
    tl.store(history_out + hist + 2 * step, h2)

@triton.jit
def _conv_four_heads(history, current, weight, out, first_head,
                     HIST_LAYOUT: tl.constexpr, ROUND_PRODUCTS: tl.constexpr,
                     ROUND_BEFORE_ACTIVATION: tl.constexpr, CURRENT_FIRST: tl.constexpr,
                     QK_NORM_ADD: tl.constexpr, QK_NORM_EPS: tl.constexpr,
                     PRESCALE_Q: tl.constexpr, ROWS: tl.constexpr, history_out=None):
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0])
    warp, lane = _warp_lanes(4, layout)
    channel = (first_head + warp) * 128 + lane
    dtype: tl.constexpr = current.dtype.element_ty
    weights, histories = (), ()
    for chunk in tl.static_range(4):
        weights += (_conv_weights(weight, channel + chunk * 32, dtype, True),)
        hist, step = _history_offsets(channel + chunk * 32, HIST_LAYOUT)
        histories += ((tl.load(history + hist).to(tl.float32),
                       tl.load(history + hist + step).to(tl.float32),
                       tl.load(history + hist + 2 * step).to(tl.float32)),)
    for m in tl.static_range(ROWS):
        values, shifted = (), ()
        for chunk in tl.static_range(4):
            h0, h1, h2 = histories[chunk]
            w0, w1, w2, w3 = weights[chunk]
            x = tl.load(current + m * 10240 + channel + chunk * 32).to(tl.float32)
            values += (_conv_sample(h0, h1, h2, x, w0, w1, w2, w3, dtype,
                                    ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST),)
            shifted += ((h1, h2, x),)
        histories = shifted
        if first_head < 32:
            # Match the XOR-16..1 lane reduction and the XOR-2 then XOR-1
            # reduction across the original four 32-channel chunks.
            s0, s2 = _reduce_glu(values[0] * values[0], values[2] * values[2])
            s1, s3 = _reduce_glu(values[1] * values[1], values[3] * values[3])
            squares = (s0 + s2) + (s1 + s3)
            for chunk in tl.static_range(4):
                if QK_NORM_ADD:
                    value = values[chunk] * tl.rsqrt(squares + QK_NORM_EPS)
                else:
                    value = values[chunk] / tl.maximum(tl.sqrt(squares), QK_NORM_EPS)
                if PRESCALE_Q:
                    value = tl.where(first_head < 16, value * 0.08838834764831845, value)
                tl.store(out + m * 10240 + channel + chunk * 32, value, eviction_policy="evict_last")
        else:
            for chunk in tl.static_range(4):
                tl.store(out + m * 10240 + channel + chunk * 32, values[chunk],
                         eviction_policy="evict_last")
    if history_out is None:
        history_out = history
    for chunk in tl.static_range(4):
        hist, step = _history_offsets(channel + chunk * 32, HIST_LAYOUT)
        h0, h1, h2 = histories[chunk]
        tl.store(history_out + hist, h0)
        tl.store(history_out + hist + step, h1)
        tl.store(history_out + hist + 2 * step, h2)

@triton.jit
def _unpack_bytes(word):
    return ((word << 24) >> 24).to(tl.float32), ((word << 16) >> 24).to(tl.float32), (
        (word << 8) >> 24).to(tl.float32), (word >> 24).to(tl.float32)

@triton.jit
def _batched_byte_dot(f, x):
    return tl.fma(f[3], x[3], tl.fma(f[2], x[2], tl.fma(f[1], x[1], f[0] * x[0])))

@triton.jit
def _load_gate_input(x, i, VECTOR: tl.constexpr):
    ptr = x + i
    if VECTOR and x.dtype.element_ty == tl.bfloat16:
        lo, hi = tl.inline_asm_elementwise(
            "ld.global.nc.L1::evict_last.v2.u32 {$0,$1}, [$2];", "=r,=r,l",
            [ptr], (tl.uint32, tl.uint32), True, 1)
        return ((lo << 16).to(tl.float32, bitcast=True),
                (lo & 0xffff0000).to(tl.float32, bitcast=True),
                (hi << 16).to(tl.float32, bitcast=True),
                (hi & 0xffff0000).to(tl.float32, bitcast=True))
    elif VECTOR and x.dtype.element_ty == tl.float32:
        return tl.inline_asm_elementwise(
            "ld.global.nc.L1::evict_last.v4.f32 {$0,$1,$2,$3}, [$4];",
            "=f,=f,=f,=f,l", [ptr], (tl.float32, tl.float32, tl.float32, tl.float32), True, 1)
    else:
        return (tl.load(ptr, eviction_policy="evict_last").to(tl.float32),
                tl.load(ptr + 1, eviction_policy="evict_last").to(tl.float32),
                tl.load(ptr + 2, eviction_policy="evict_last").to(tl.float32),
                tl.load(ptr + 3, eviction_policy="evict_last").to(tl.float32))

@triton.jit
def _dp4a(a, b, acc):
    return tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;", "=r,r,r,r", [a, b, acc], tl.int32, True, 1)

@triton.jit
def _q8_byte(x, scale):
    q = libdevice.round(tl.div_rn(x, scale))
    return tl.clamp(q, -127., 127.).to(tl.int32) & 255

@triton.jit
def _q8_pack(x0, x1, x2, x3, scale):
    return (_q8_byte(x0, scale) | (_q8_byte(x1, scale) << 8)
            | (_q8_byte(x2, scale) << 16) | (_q8_byte(x3, scale) << 24))

@triton.jit
def _iq4_packet(weight, block, lane, VECTOR: tl.constexpr):
    ptr = weight.to(tl.pointer_type(tl.uint32)) + block
    if VECTOR:
        lo, hi = tl.inline_asm_elementwise(
            "ld.global.nc.L1::no_allocate.v2.u32 {$0,$1}, [$2];",
            "=r,=r,l", [ptr], (tl.uint32, tl.uint32), True, 1)
        word = tl.inline_asm_elementwise(
            "ld.global.nc.L1::no_allocate.u32 $0, [$1];",
            "=r,l", [ptr + 2 + lane], tl.uint32, True, 1)
    else:
        lo = tl.load(ptr, eviction_policy="evict_first")
        hi = tl.load(ptr + 1, eviction_policy="evict_first")
        word = tl.load(ptr + 2 + lane, eviction_policy="evict_first")
    group = lane // 4
    scale = (((hi >> (4 * group)) & 15) | (((lo >> (16 + 2 * group)) & 3) << 4))
    d = (lo & 65535).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    a, b = _packets(word)
    return a, b, d * (scale.to(tl.int32) - 32).to(tl.float32)

@triton.jit
def _gate_values(a, b, dt, factor, DTYPE: tl.constexpr, A_IS_LOG: tl.constexpr,
                 ROUND_PROJECTIONS: tl.constexpr, ROUND_BETA: tl.constexpr):
    if ROUND_PROJECTIONS:
        a = a.to(DTYPE).to(tl.float32)
        b = b.to(DTYPE).to(tl.float32)
    rate = tl.sigmoid(b)
    if ROUND_BETA:
        rate = rate.to(DTYPE).to(tl.float32)
    v = a + dt
    if A_IS_LOG:
        sp = tl.where(v > 20., v, libdevice.log1p(libdevice.exp(v)))
        gate_value = libdevice.exp(sp * factor)
    else:
        sp = tl.where(v > 20., v, libdevice.log1p(tl.exp(v)))
        gate_value = tl.exp(sp * factor)
    return rate, gate_value

@triton.jit
def _ab_exchange(a_sums, b_sums, warp, lane, ROWS: tl.constexpr, LAYOUT: tl.constexpr):
    # The exchange addresses only live rows. The shared layout requires a
    # power-of-two allocation even for non-power-of-two decode chunks.
    shared = gpu.alloc((triton.next_power_of_2(ROWS * 8),), tl.float32,
                       layout=None, nv_mma_shared_layout=False, alignment_bytes=16)
    # Interleave logical warps 0, 2, 1, 3 to match the original XOR-2 then XOR-1 tree.
    slot = ((warp & 1) * 2 + warp // 2) * 2
    for m in tl.static_range(ROWS):
        a, b = _reduce_glu(a_sums[m], b_sums[m])
        ptr = gpu.set_layout(gpu.local_ptr(shared, (m * 8 + slot,), shape=(4, 32)), LAYOUT)
        tl.inline_asm_elementwise(
            """{
            .reg .u64 addr; .reg .pred write;
            cvta.to.shared.u64 addr, $1;
            setp.eq.u32 write, $2, 0;
            @write st.shared.v2.f32 [addr], {$3,$4};
            mov.u32 $0, 0;
            }""", "=r,l,r,f,f", [ptr.to(tl.uint64), lane, a, b], tl.int32, False, 1)
    tl.debug_barrier()
    return shared

@triton.jit
def _read_ab_exchange(shared, lane, ROWS: tl.constexpr, NW: tl.constexpr):
    layout: tl.constexpr = gpu.BlockEncoding([1], [32], [NW], [0])
    ptr = gpu.set_layout(gpu.local_ptr(shared, (tl.minimum(lane, ROWS - 1) * 8,), shape=(32,)), layout)
    a0, b0, a1, b1, a2, b2, a3, b3 = tl.inline_asm_elementwise(
        """{
        .reg .u64 addr; .reg .pred read;
        cvta.to.shared.u64 addr, $8;
        setp.ne.u32 read, $9, 0;
        mov.b32 $0,0; mov.b32 $1,0; mov.b32 $2,0; mov.b32 $3,0;
        mov.b32 $4,0; mov.b32 $5,0; mov.b32 $6,0; mov.b32 $7,0;
        @read ld.shared.v4.f32 {$0,$1,$2,$3}, [addr];
        @read ld.shared.v4.f32 {$4,$5,$6,$7}, [addr+16];
        }""", "=f,=f,=f,=f,=f,=f,=f,=f,l,r", [ptr.to(tl.uint64), (lane < ROWS).to(tl.int32)],
        (tl.float32, tl.float32, tl.float32, tl.float32,
         tl.float32, tl.float32, tl.float32, tl.float32), False, 1)
    a = (a0 + a1) + (a2 + a3)
    b = (b0 + b1) + (b2 + b3)
    return a, b

@triton.jit
def _ab_gates(x, wa, wb, dt, decay, beta, gate, head, USE_Q8_1: tl.constexpr,
              A_IS_LOG: tl.constexpr, ROUND_PROJECTIONS: tl.constexpr,
              ROUND_BETA: tl.constexpr, ROWS: tl.constexpr = 1,
              NW: tl.constexpr = 4, OPTIMIZED: tl.constexpr = False,
              HIDDEN_K: tl.constexpr = 5120, NUM_VALUE_HEADS: tl.constexpr = 48):
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [NW, 1], [1, 0])
    vector: tl.constexpr = OPTIMIZED and not USE_Q8_1 and ROWS <= 32
    warp, lane = _warp_lanes(4, layout)
    zero = gpu.set_layout(tl.full((4, 32), 0., tl.float32), layout)
    a_sums = ()
    b_sums = ()
    for _ in tl.static_range(ROWS):
        a_sums += (zero,)
        b_sums += (zero,)
    BLOCKS: tl.constexpr = HIDDEN_K // 256
    for batch in range((BLOCKS + 3) // 4):
        block = 4 * batch + warp
        if BLOCKS % 4:
            block = tl.minimum(block, BLOCKS - 1)
        i = block * 256 + (lane // 4) * 32 + (lane % 4) * 4
        offset = (head * BLOCKS + block) * 34
        a0, a1, da = _iq4_packet(wa, offset, lane, vector)
        b0, b1, db = _iq4_packet(wb, offset, lane, vector)
        if not USE_Q8_1:
            fa0, fa1 = _unpack_bytes(a0), _unpack_bytes(a1)
            fb0, fb1 = _unpack_bytes(b0), _unpack_bytes(b1)
        for m in tl.static_range(ROWS):
            x_m = x + m * HIDDEN_K
            x_low = _load_gate_input(x_m, i, vector)
            x_high = _load_gate_input(x_m, i + 16, vector)
            if USE_Q8_1:
                x0, x1, x2, x3 = x_low
                x4, x5, x6, x7 = x_high
                m0 = tl.maximum(tl.maximum(tl.abs(x0), tl.abs(x1)), tl.maximum(tl.abs(x2), tl.abs(x3)))
                m1 = tl.maximum(tl.maximum(tl.abs(x4), tl.abs(x5)), tl.maximum(tl.abs(x6), tl.abs(x7)))
                amax = tl.maximum(m0, m1)
                for off in tl.static_range(2):
                    amax = tl.inline_asm_elementwise(
                        "{ .reg .b32 p; shfl.sync.bfly.b32 p, $1, $2, 31, -1; max.f32 $0, $1, p; }",
                        "=f,f,r", [amax, 2 >> off], tl.float32, False, 1)
                d = tl.minimum(amax * (1. / 127.), 65504.)
                scale = tl.where(d == 0., 1., d)
                q0 = _q8_pack(x0, x1, x2, x3, scale)
                q1 = _q8_pack(x4, x5, x6, x7, scale)
                dx = d.to(tl.float16).to(tl.float32)
                a_dot = _dp4a(a1, q1, _dp4a(a0, q0, 0)).to(tl.float32) * dx
                b_dot = _dp4a(b1, q1, _dp4a(b0, q0, 0)).to(tl.float32) * dx
            else:
                a_dot = _batched_byte_dot(fa0, x_low) + _batched_byte_dot(fa1, x_high)
                b_dot = _batched_byte_dot(fb0, x_low) + _batched_byte_dot(fb1, x_high)
            if BLOCKS % 4:
                valid = 4 * batch + warp < BLOCKS
                a_dot = tl.where(valid, a_dot, 0.0)
                b_dot = tl.where(valid, b_dot, 0.0)
            a_sums = a_sums[:m] + (tl.fma(a_dot, da, a_sums[m]),) + a_sums[m + 1:]
            b_sums = b_sums[:m] + (tl.fma(b_dot, db, b_sums[m]),) + b_sums[m + 1:]
    if vector:
        shared = _ab_exchange(a_sums, b_sums, warp, lane, ROWS, layout)
        # Only the first physical warp consumes the shared rows.
        tid = tl.inline_asm_elementwise("mov.u32 $0, %tid.x;", "=r", [], tl.uint32, False, 1)
        if tid < 32:
            row_layout: tl.constexpr = gpu.BlockEncoding([1], [32], [NW], [0])
            row = gpu.set_layout(tl.arange(0, 32), row_layout)
            active = row < ROWS
            a, b = _read_ab_exchange(shared, row, ROWS, NW)
            dt_h = tl.load(dt + head).to(tl.float32)
            factor = tl.load(decay + head).to(tl.float32)
            if A_IS_LOG:
                factor = -libdevice.exp(factor)
            rate, gate_value = _gate_values(a, b, dt_h, factor, x.dtype.element_ty, A_IS_LOG,
                                            ROUND_PROJECTIONS, ROUND_BETA)
            tl.store(beta + row * NUM_VALUE_HEADS + head, rate, active, eviction_policy="evict_last")
            tl.store(gate + row * NUM_VALUE_HEADS + head, gate_value, active, eviction_policy="evict_last")
    else:
        dt_h = tl.load(dt + head).to(tl.float32)
        factor = tl.load(decay + head).to(tl.float32)
        if A_IS_LOG:
            factor = -libdevice.exp(factor)
        for m in tl.static_range(ROWS):
            a = tl.sum(tl.sum(a_sums[m], 1), 0)
            b = tl.sum(tl.sum(b_sums[m], 1), 0)
            rate, gate_value = _gate_values(a, b, dt_h, factor, x.dtype.element_ty, A_IS_LOG,
                                            ROUND_PROJECTIONS, ROUND_BETA)
            tl.store(beta + m * NUM_VALUE_HEADS + head, rate, eviction_policy="evict_last")
            tl.store(gate + m * NUM_VALUE_HEADS + head, gate_value, eviction_policy="evict_last")

@triton.jit
def _gdn_prep_fused_kernel(
    history, current, weight, out, x, wa, wb, dt, decay, beta, gate,
    HIST_LAYOUT: tl.constexpr, ROUND_PRODUCTS: tl.constexpr,
    ROUND_BEFORE_ACTIVATION: tl.constexpr, CURRENT_FIRST: tl.constexpr,
    QK_NORM_ADD: tl.constexpr, QK_NORM_EPS: tl.constexpr, PRESCALE_Q: tl.constexpr,
    USE_Q8_1: tl.constexpr, A_IS_LOG: tl.constexpr, ROUND_PROJECTIONS: tl.constexpr,
    ROUND_BETA: tl.constexpr, ROWS: tl.constexpr = 1,
):
    pid = tl.program_id(0)
    if pid < 80:
        _conv(history, current, weight, out, pid, 4, HIST_LAYOUT, ROUND_PRODUCTS,
              ROUND_BEFORE_ACTIVATION, CURRENT_FIRST, True, QK_NORM_ADD, QK_NORM_EPS, PRESCALE_Q, ROWS)
    else:
        _ab_gates(x, wa, wb, dt, decay, beta, gate, pid - 80, USE_Q8_1,
                  A_IS_LOG, ROUND_PROJECTIONS, ROUND_BETA, ROWS)

@triton.jit
def _gdn_conv_l2_kernel(history, current, weight, out, HIST_LAYOUT: tl.constexpr,
                        ROUND_PRODUCTS: tl.constexpr, ROUND_BEFORE_ACTIVATION: tl.constexpr,
                        CURRENT_FIRST: tl.constexpr, QK_NORM_ADD: tl.constexpr,
                        QK_NORM_EPS: tl.constexpr, PRESCALE_Q: tl.constexpr,
                        NUM_WARPS: tl.constexpr = 4, NORMALIZE: tl.constexpr = True):
    _conv(history, current, weight, out, tl.program_id(0), NUM_WARPS, HIST_LAYOUT,
          ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST, NORMALIZE,
          QK_NORM_ADD, QK_NORM_EPS, PRESCALE_Q)

@triton.jit
def _gdn_ab_gates_kernel(x, wa, wb, dt, decay, beta, gate, USE_Q8_1: tl.constexpr,
                         A_IS_LOG: tl.constexpr, ROUND_PROJECTIONS: tl.constexpr,
                         ROUND_BETA: tl.constexpr):
    _ab_gates(x, wa, wb, dt, decay, beta, gate, tl.program_id(0), USE_Q8_1,
              A_IS_LOG, ROUND_PROJECTIONS, ROUND_BETA)
