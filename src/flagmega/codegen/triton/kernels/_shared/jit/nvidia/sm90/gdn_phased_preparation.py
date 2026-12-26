# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare Q/K and gate inputs for the later phased schedule."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra import libdevice

from flagmega.codegen.triton.kernels._shared.jit.nvidia.common.iq4_xs_dp4a import (
    _iq4_activation_half,
    _iq4_broadcast,
    _iq4_dot_half,
    _iq4_fold_k128,
    _iq4_xor,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_projection import whole_head_sm90_prep_v4


@triton.jit
def _sm90_load4(ptr, MODIFIER: tl.constexpr):
    return tl.inline_asm_elementwise(
        "ld.global" + MODIFIER + ".v4.f32 {$0, $1, $2, $3}, [$4];",
        constraints="=f,=f,=f,=f,l", args=[ptr],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=MODIFIER == ".nc", pack=1,
    )

@triton.jit
def _sm90_load_nc(ptr):
    return tl.inline_asm_elementwise(
        "ld.global.nc.f32 $0, [$1];", constraints="=f,l",
        args=[ptr], dtype=tl.float32, is_pure=True, pack=1,
    )

@triton.jit
def _prep_load4(ptr, aligned):
    if aligned:
        values = _sm90_load4(ptr, ".nc")
    else:
        values = _sm90_load_nc(ptr), _sm90_load_nc(ptr + 1), _sm90_load_nc(ptr + 2), _sm90_load_nc(ptr + 3)
    return values

@triton.jit
def _qk_shuffle(value, source):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;", "=r,r,r",
        [value, source], dtype=tl.float32, is_pure=True, pack=1,
    )

@triton.jit
def _qk_exchange(a, b, lane, BIT: tl.constexpr):
    first = (lane & BIT) == 0
    exchanged = _qk_shuffle(tl.where(first, b, a), lane ^ BIT)
    return tl.where(first, a, exchanged), tl.where(first, exchanged, b)

@triton.jit
def normalized_qk_v5(a, b, c, d, lane, EPS: tl.constexpr):
    # Transpose the squared values inside the warp to match v4's
    # strided lane ownership and FP32 addition order.
    aa, bb = _qk_exchange(a * a, b * b, lane, 8)
    cc, dd = _qk_exchange(c * c, d * d, lane, 8)
    aa, cc = _qk_exchange(aa, cc, lane, 16)
    bb, dd = _qk_exchange(bb, dd, lane, 16)
    ss = _qk_shuffle(((aa + bb) + cc) + dd, (lane & 3) * 8 + (lane >> 2))
    for shift in tl.static_range(5):
        ss += _iq4_xor(ss, 16 >> shift)
    length = tl.sqrt(ss + EPS)
    return tl.div_rn(a, length), tl.div_rn(b, length), tl.div_rn(c, length), tl.div_rn(d, length)

@triton.jit
def _prepare_qk_v5(qkv, scratch, head, EPS: tl.constexpr, WARPS: tl.constexpr):
    layout: tl.constexpr = tle.gpu.BlockEncoding([1], [32], [WARPS], [0])
    lane = tle.gpu.set_layout(tl.arange(0, 32), layout)
    thread = tl.inline_asm_elementwise("mov.u32 $0, %tid.x;", "=r", [], tl.int32, True, 1)
    if thread < 32:
        idx = head * 128 + lane * 4
        a, b, c, d = _prep_load4(qkv + idx, (qkv.to(tl.uint64) & 15) == 0)
        a, b, c, d = normalized_qk_v5(a, b, c, d, lane, EPS)
        factor = tl.where(head < 16, 128.0 ** -0.5, 1.0)
        tl.inline_asm_elementwise(
            "st.global.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0;",
            "=r,l,f,f,f,f",
            [(scratch + idx).to(tl.uint64), a * factor, b * factor, c * factor, d * factor],
            dtype=tl.int32, is_pure=False, pack=1,
        )

@triton.jit
def _quantize_prep_v5(source, codes, scales, WARPS: tl.constexpr):
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [4, 8], [WARPS, 1], [1, 0])
    batch: tl.constexpr = 16 * WARPS if WARPS < 4 else 64
    group_id = tle.gpu.set_layout(tl.arange(0, batch), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 8), tle.gpu.SlicedEncoding(0, layout))[None, :]
    slot = ((lane & 2) << 1) | ((lane & 4) >> 1) | (lane & 1)
    for first in tl.range(0, 64, batch, loop_unroll_factor=1):
        group = group_id + first
        a, b, c, d = _prep_load4(source + group * 32 + lane * 4, (source.to(tl.uint64) & 15) == 0)
        maximum = tl.maximum(tl.maximum(tl.abs(a), tl.abs(b)), tl.maximum(tl.abs(c), tl.abs(d)))
        for shift in tl.static_range(3):
            maximum = tl.maximum(maximum, _iq4_xor(maximum, 4 >> shift))
        scale = maximum * (1.0 / 127.0)
        inverse = tl.where(scale > 0.0, tl.div_rn(1.0, scale), 0.0)
        q0 = libdevice.round(a * inverse).to(tl.int32)
        q1 = libdevice.round(b * inverse).to(tl.int32)
        q2 = libdevice.round(c * inverse).to(tl.int32)
        q3 = libdevice.round(d * inverse).to(tl.int32)
        word = tl.inline_asm_elementwise(
            """{
            .reg .b32 lo, hi;
            prmt.b32 lo, $1, $2, 0x0040;
            prmt.b32 hi, $3, $4, 0x0040;
            prmt.b32 $0, lo, hi, 0x5410;
            }""",
            "=r,r,r,r,r", [q0, q1, q2, q3], dtype=tl.uint32, is_pure=True, pack=1,
        )
        other = _iq4_xor(word, 1)
        tl.inline_asm_elementwise(
            """{
            .reg .pred words, scale;
            setp.eq.u32 words, $6, 0;
            setp.eq.u32 scale, $7, 0;
            @words st.shared.v2.u32 [$1], {$3, $4};
            @scale st.shared.b32 [$2], $5;
            mov.u32 $0, 0;
            }""",
            "=r,l,l,r,r,f,r,r",
            [(codes + group * 8 + slot).to(tl.uint64), (scales + group).to(tl.uint64),
             word, other, scale.to(tl.float16).to(tl.float32), lane & 1, lane],
            dtype=tl.int32, is_pure=False, pack=1,
        )

@triton.jit
def _prep_weight_pair(ptr):
    # IQ4_XS rows and blocks are only guaranteed to be four-byte aligned.
    return tl.inline_asm_elementwise(
        """{
        .reg .b64 next;
        add.u64 next, $2, 4;
        ld.global.nc.u32 $0, [$2];
        ld.global.nc.u32 $1, [next];
        }""",
        "=r,=r,l", [ptr], dtype=(tl.uint32, tl.uint32), is_pure=True, pack=1,
    )

@triton.jit
def _prep_weight_pair_aligned(ptr):
    return tl.inline_asm_elementwise(
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l", [ptr], dtype=(tl.uint32, tl.uint32), is_pure=False, pack=1,
    )

@triton.jit
def _prep_fetch_k128(row, block, part, aligned8):
    address = row + block * 136
    payload = address + 8 + part * 8
    if aligned8:
        s0, s1 = _prep_weight_pair_aligned(address)
        w0, w1 = _prep_weight_pair_aligned(payload)
    else:
        s0, s1 = _prep_weight_pair(address)
        w0, w1 = _prep_weight_pair(payload)
    return s0, s1, w0, w1

@triton.jit
def _prep_dot_k128(weights, block, part, codes, scales):
    s0, s1, w0, w1 = weights
    group = block * 8 + (part >> 1)
    x0, x1, x2, x3 = _iq4_activation_half(codes, group, part & 1)
    tables = (0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
    dot, weight_scale = _iq4_dot_half(s0, s1, w0, w1, part >> 1, x0, x1, x2, x3, tables)
    return _iq4_fold_k128(dot, (weight_scale, tl.load(scales + group)))

@triton.jit
def _prep_fold_pair(total, pair):
    for lane in tl.static_range(0, 32, 8):
        total += _iq4_broadcast(pair, lane)
    return total

@triton.jit
def _prep_write_gate(total, a_log, dt_bias, gate_scratch, head, gate):
    if gate == 0:
        output = tl.sigmoid(total)
    else:
        exponent = total + tl.load(dt_bias + head)
        softplus = tl.where(exponent > 20.0, exponent, libdevice.log1p(libdevice.exp(exponent)))
        output = libdevice.exp(-libdevice.exp(tl.load(a_log + head)) * softplus)
    # The caller selects the writer lane. A scalar tl.store would additionally
    # restrict the write to the first thread of the CTA.
    tl.inline_asm_elementwise(
        "st.global.f32 [$1], $2; mov.u32 $0, 0;",
        "=r,l,f", [(gate_scratch + gate * 32 + head).to(tl.uint64), output],
        dtype=tl.int32, is_pure=False, pack=1,
    )

@triton.jit
def _prepare_gates_v5(projection, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                      head, only_gate, WARPS: tl.constexpr, GATES: tl.constexpr):
    WARPS_PER_GATE: tl.constexpr = WARPS // GATES
    PAIRS: tl.constexpr = 4 // WARPS_PER_GATE
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))[None, :]
    thread = tl.inline_asm_elementwise("mov.u32 $0, %tid.x;", "=r", [], tl.int32, True, 1)
    gate = warp // WARPS_PER_GATE if GATES == 2 else only_gate
    thread_gate = thread // (32 * WARPS_PER_GATE) if GATES == 2 else only_gate
    warp_in_gate = warp % WARPS_PER_GATE
    thread_in_gate = thread % (32 * WARPS_PER_GATE)

    b_row = b_weight + head * 1088
    a_row = a_weight + head * 1088
    row = tl.where(gate == 0, b_row, a_row)
    # Each block and packed payload starts at an eight-byte offset from its row.
    # For a two-gate CTA both rows must support the vector load.
    alignment = b_row.to(tl.uint64) | a_row.to(tl.uint64) if GATES == 2 else row.to(tl.uint64)
    aligned8 = (alignment & 7) == 0
    block = warp_in_gate * (2 * PAIRS) + (lane >> 4)
    part = lane & 15
    pending = _prep_fetch_k128(row, block, part, aligned8)

    code_mem = tle.gpu.alloc((512,), tl.uint32, nv_mma_shared_layout=False)
    scale_mem = tle.gpu.alloc((64,), tl.float32, nv_mma_shared_layout=False)
    codes = tle.gpu.local_ptr(code_mem, (0,))
    scales = tle.gpu.local_ptr(scale_mem, (0,))
    _quantize_prep_v5(projection, codes, scales, WARPS)
    tl.debug_barrier()

    if WARPS_PER_GATE == 1:
        total = tle.gpu.set_layout(tl.full((WARPS, 32), 0.0, tl.float32), layout)
        for pair in tl.static_range(PAIRS):
            weights = pending
            if pair + 1 < PAIRS:
                pending = _prep_fetch_k128(row, block + 2 * (pair + 1), part, aligned8)
            partial = _prep_dot_k128(weights, block + 2 * pair, part, codes, scales)
            total = _prep_fold_pair(total, partial)
        totals_mem = tle.gpu.alloc((2,), tl.float32, nv_mma_shared_layout=False)
        tl.store(tle.gpu.local_ptr(totals_mem, (gate + lane * 0,)), total, lane == 0)
        if thread_in_gate == 0:
            _prep_write_gate(tl.load(tle.gpu.local_ptr(totals_mem, (thread_gate,))),
                             a_log, dt_bias, gate_scratch, head, thread_gate)
    elif WARPS_PER_GATE == 2:
        following = _prep_fetch_k128(row, block + 2, part, aligned8)
        first_pair = _prep_dot_k128(pending, block, part, codes, scales)
        second_pair = _prep_dot_k128(following, block + 2, part, codes, scales)
        merge_mem = tle.gpu.alloc((2,), tl.float32, nv_mma_shared_layout=False)
        merge = tle.gpu.local_ptr(merge_mem, (0,)) + gate
        if thread_in_gate < 32:
            total = _prep_fold_pair(_prep_fold_pair(0.0, first_pair), second_pair)
            tl.store(merge + lane * 0, total, (warp_in_gate == 0) & (lane == 0))
        tl.debug_barrier()
        if thread_in_gate >= 32:
            total = _prep_fold_pair(_prep_fold_pair(tl.load(merge) + lane * 0.0, first_pair), second_pair)
            tl.store(merge + lane * 0, total, (warp_in_gate == 1) & (lane == 0))
        if thread_in_gate == 32:
            _prep_write_gate(tl.load(tle.gpu.local_ptr(merge_mem, (thread_gate,))),
                             a_log, dt_bias, gate_scratch, head, thread_gate)
    else:
        # Four warps own four successive K128 chunks each. The writer folds
        # the individual partials in ascending order across all four warps.
        partial = _prep_dot_k128(pending, block, part, codes, scales)
        partial_mem = tle.gpu.alloc((32,), tl.float32, nv_mma_shared_layout=False)
        chunks = gate * 16 + block * 2 + ((lane & 15) >> 3)
        tl.store(tle.gpu.local_ptr(partial_mem, (chunks,)), partial, (lane & 7) == 0)
        tl.debug_barrier()
        if thread_in_gate == 0:
            total = 0.0
            for chunk in tl.static_range(16):
                total += tl.load(tle.gpu.local_ptr(partial_mem, (thread_gate * 16 + chunk,)))
            _prep_write_gate(total, a_log, dt_bias, gate_scratch, head, thread_gate)

@triton.jit
def whole_head_sm90_prep_v5(qkv, projection_input, b_weight, a_weight, a_log, dt_bias,
                           qk_norm_scratch, gate_scratch, task, QK_EPS: tl.constexpr,
                           GRID: tl.constexpr, WARPS: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048, PREPROJECTED: tl.constexpr = False):
    if PREPROJECTED:
        if task < VALUE_HEADS:
            beta = tl.sigmoid(tl.load(b_weight + task))
            exponent = tl.load(a_weight + task) + tl.load(dt_bias + task)
            softplus = tl.where(exponent > 20.0, exponent, libdevice.log1p(libdevice.exp(exponent)))
            decay = libdevice.exp(-libdevice.exp(tl.load(a_log + task)) * softplus)
            tl.store(gate_scratch + task, beta)
            tl.store(gate_scratch + VALUE_HEADS + task, decay)
        elif task < VALUE_HEADS + 2 * KEY_HEADS:
            _prepare_qk_v5(qkv, qk_norm_scratch, task - VALUE_HEADS, QK_EPS, WARPS)
    elif KEY_HEADS != 16 or VALUE_HEADS != 32 or KEY_DIM != 128 or PROJ_K != 2048:
        whole_head_sm90_prep_v4(qkv, projection_input, b_weight, a_weight, a_log, dt_bias,
                               qk_norm_scratch, gate_scratch, task, QK_EPS, GRID, WARPS,
                               KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM, PROJ_K)
    else:
        tl.static_assert(GRID == 32 or GRID == 64 or GRID == 96)
        tl.static_assert(WARPS == 4 or (WARPS == 2 and GRID != 96) or (WARPS == 8 and GRID == 64))
        if GRID == 32:
            _prepare_qk_v5(qkv, qk_norm_scratch, task, QK_EPS, WARPS)
            _prepare_gates_v5(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch, task, 0, WARPS, 2)
        elif GRID == 64:
            if task < 32:
                _prepare_gates_v5(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch, task, 0, WARPS, 2)
            else:
                _prepare_qk_v5(qkv, qk_norm_scratch, task - 32, QK_EPS, WARPS)
        else:
            if task < 64:
                _prepare_gates_v5(projection_input, b_weight, a_weight, a_log, dt_bias, gate_scratch,
                                  task % 32, task // 32, WARPS, 1)
            else:
                _prepare_qk_v5(qkv, qk_norm_scratch, task - 64, QK_EPS, WARPS)

@triton.jit
def prep_v5(qkv, projection_input, b_weight, a_weight, a_log, dt_bias, qk_norm_scratch,
            gate_scratch, QK_EPS: tl.constexpr, GRID: tl.constexpr, WARPS: tl.constexpr):
    whole_head_sm90_prep_v5(qkv, projection_input, b_weight, a_weight, a_log, dt_bias,
                           qk_norm_scratch, gate_scratch, tl.program_id(0), QK_EPS, GRID, WARPS)
