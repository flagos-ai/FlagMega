# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 GDN transactional prefix-commit kernels for speculative verification."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_packets,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_fetch_pair,
)
from flagmega.compiler.ops.recurrent.codegen.triton.kernels.platforms.nvidia.sm120.fused_q8 import (
    _compute_ab_gate,
    _conv_sample,
    _conv_weights,
)


@triton.jit
def _unpack_s8x4_f32(packed):
    b0 = ((packed << 24).to(tl.int32) >> 24).to(tl.float32)
    b1 = ((packed << 16).to(tl.int32) >> 24).to(tl.float32)
    b2 = ((packed << 8).to(tl.int32) >> 24).to(tl.float32)
    b3 = (packed.to(tl.int32) >> 24).to(tl.float32)
    return b0, b1, b2, b3


@triton.jit
def _dot_s8x4_bf16(packed, x_ptr, offset):
    w0, w1, w2, w3 = _unpack_s8x4_f32(packed)
    x0 = tl.load(x_ptr + offset).to(tl.float32)
    x1 = tl.load(x_ptr + offset + 1).to(tl.float32)
    x2 = tl.load(x_ptr + offset + 2).to(tl.float32)
    x3 = tl.load(x_ptr + offset + 3).to(tl.float32)
    return w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3


@triton.jit
def _ab_gates_bf16(
    x_ptr,
    wa,
    wb,
    dt_ptr,
    a_log_ptr,
    beta_out,
    gate_out,
    head,
    ROWS: tl.constexpr,
    HIDDEN_K: tl.constexpr,
    NUM_VALUE_HEADS: tl.constexpr,
    ROUND_BETA: tl.constexpr,
):
    """Project IQ4_XS a/b gates from BF16 trace inputs across ROWS."""
    tl.static_assert(HIDDEN_K % 512 == 0)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0])
    warp = tle.gpu.set_layout(tl.arange(0, 4), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))[None, :]
    part = lane & 15
    blocks: tl.constexpr = HIDDEN_K // 256
    pairs: tl.constexpr = HIDDEN_K // 512
    tables = (0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
    zero = tle.gpu.set_layout(tl.full((4, 32), 0.0, tl.float32), layout)

    acc_a, acc_b = (), ()
    for _ in tl.static_range(ROWS):
        acc_a += (zero,)
        acc_b += (zero,)

    num_iters: tl.constexpr = (pairs + 3) // 4
    for it in tl.range(num_iters, loop_unroll_factor=1):
        pair = it * 4 + warp
        active = pair < pairs
        safe_pair = tl.minimum(pair, pairs - 1)
        grp_in_blk = part >> 1
        group = (safe_pair * 2 + (lane >> 4)) * 8 + grp_in_blk
        base_k = group * 32 + (part & 1) * 8

        as0, as1, aw0, aw1 = _iq4_fetch_pair(wa, head, lane, safe_pair, blocks, 8, True, active)
        a_delta = as0.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        a_sc = (((as1 >> (grp_in_blk * 4)) & 15) | (((as0 >> (16 + grp_in_blk * 2)) & 3) << 4)).to(tl.int32) - 32
        a_ws = tl.where(active, a_delta * a_sc.to(tl.float32), 0.0)
        aq0, aq2 = _iq4_packets(aw0, tables[0], tables[1], tables[2], tables[3])
        aq1, aq3 = _iq4_packets(aw1, tables[0], tables[1], tables[2], tables[3])
        na = ()
        for m in tl.static_range(ROWS):
            xm = x_ptr + m * HIDDEN_K
            da = (
                _dot_s8x4_bf16(aq0, xm, base_k)
                + _dot_s8x4_bf16(aq1, xm, base_k + 4)
                + _dot_s8x4_bf16(aq2, xm, base_k + 16)
                + _dot_s8x4_bf16(aq3, xm, base_k + 20)
            )
            na += (acc_a[m] + a_ws * da,)
        acc_a = na

        bs0, bs1, bw0, bw1 = _iq4_fetch_pair(wb, head, lane, safe_pair, blocks, 8, True, active)
        b_delta = bs0.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        b_sc = (((bs1 >> (grp_in_blk * 4)) & 15) | (((bs0 >> (16 + grp_in_blk * 2)) & 3) << 4)).to(tl.int32) - 32
        b_ws = tl.where(active, b_delta * b_sc.to(tl.float32), 0.0)
        bq0, bq2 = _iq4_packets(bw0, tables[0], tables[1], tables[2], tables[3])
        bq1, bq3 = _iq4_packets(bw1, tables[0], tables[1], tables[2], tables[3])
        nb = ()
        for m in tl.static_range(ROWS):
            xm = x_ptr + m * HIDDEN_K
            db = (
                _dot_s8x4_bf16(bq0, xm, base_k)
                + _dot_s8x4_bf16(bq1, xm, base_k + 4)
                + _dot_s8x4_bf16(bq2, xm, base_k + 16)
                + _dot_s8x4_bf16(bq3, xm, base_k + 20)
            )
            nb += (acc_b[m] + b_ws * db,)
        acc_b = nb

    dt = tl.load(dt_ptr + head).to(tl.float32)
    a_log_val = tl.load(a_log_ptr + head).to(tl.float32)
    for m in tl.static_range(ROWS):
        sum_a = tl.sum(tl.sum(acc_a[m], axis=1), axis=0)
        sum_b = tl.sum(tl.sum(acc_b[m], axis=1), axis=0)
        rate, decay = _compute_ab_gate(sum_a, sum_b, dt, a_log_val, tl.bfloat16, True, ROUND_BETA)
        tl.store(beta_out + m * NUM_VALUE_HEADS + head, rate)
        tl.store(gate_out + m * NUM_VALUE_HEADS + head, decay)


@triton.jit
def _gdn_commit_prefix_prep_kernel(
    history,
    history_out,
    traces,
    rdata,
    weight_offsets,
    normalized,
    beta,
    gate,
    ROWS: tl.constexpr,
    COUNT: tl.constexpr,
    CONV_DTYPE: tl.constexpr,
    DT_DTYPE: tl.constexpr,
    A_DTYPE: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
    ROUND_BEFORE_ACTIVATION: tl.constexpr,
    CURRENT_FIRST: tl.constexpr,
    QK_NORM_ADD: tl.constexpr,
    QK_NORM_EPS: tl.constexpr,
    ROUND_BETA: tl.constexpr,
    CONV_CHANNELS: tl.constexpr = 10240,
    HIDDEN_K: tl.constexpr = 5120,
    NUM_KEY_HEADS: tl.constexpr = 16,
    NUM_VALUE_HEADS: tl.constexpr = 48,
    KEY_DIM: tl.constexpr = 128,
):
    """Replay COUNT accepted rows of conv history + K/V + a/b gates across all GDN layers."""
    pid, layer = tl.program_id(0), tl.program_id(1)
    offsets = weight_offsets + layer * 5
    trace_offset = layer * ROWS * CONV_CHANNELS
    if pid < NUM_VALUE_HEADS:
        wa = rdata + tl.load(offsets + 1)
        wb = rdata + tl.load(offsets + 2)
        dt = (rdata + tl.load(offsets + 3)).to(tl.pointer_type(DT_DTYPE))
        decay = (rdata + tl.load(offsets + 4)).to(tl.pointer_type(A_DTYPE))
        projection_input = tl.load(traces + layer * 2 + 1).to(tl.pointer_type(tl.bfloat16))
        gate_offset = layer * ROWS * NUM_VALUE_HEADS
        _ab_gates_bf16(
            projection_input, wa, wb, dt, decay,
            beta + gate_offset, gate + gate_offset, pid,
            COUNT, HIDDEN_K, NUM_VALUE_HEADS, ROUND_BETA,
        )
        return

    qkv = tl.load(traces + layer * 2).to(tl.pointer_type(tl.bfloat16))
    layer_hist_elems: tl.constexpr = CONV_CHANNELS * 3
    source = history + layer * layer_hist_elems
    destination = history_out + layer * layer_hist_elems
    head = pid - NUM_VALUE_HEADS
    layout: tl.constexpr = tle.gpu.BlockEncoding([1], [32], [4], [0])
    channel = head * KEY_DIM + tle.gpu.set_layout(tl.arange(0, KEY_DIM), layout)
    hist = (channel // 8) * 24 + (channel % 8)
    if head < NUM_KEY_HEADS:
        for tap in tl.static_range(3):
            if COUNT + tap < 3:
                value = tl.load(source + hist + (COUNT + tap) * 8)
            else:
                value = tl.load(qkv + (COUNT + tap - 3) * CONV_CHANNELS + channel)
            tl.store(destination + hist + tap * 8, value)
        return

    weight = (rdata + tl.load(offsets)).to(tl.pointer_type(CONV_DTYPE))
    w0, w1, w2, w3 = _conv_weights(weight, channel, tl.bfloat16)
    h0 = tl.load(source + hist).to(tl.float32)
    h1 = tl.load(source + hist + 8).to(tl.float32)
    h2 = tl.load(source + hist + 16).to(tl.float32)
    for m in tl.static_range(COUNT):
        x = tl.load(qkv + m * CONV_CHANNELS + channel).to(tl.float32)
        value = _conv_sample(
            h0, h1, h2, x, w0, w1, w2, w3, tl.bfloat16,
            ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST,
        )
        if head < 2 * NUM_KEY_HEADS:
            ss = tl.sum(value * value, axis=0)
            value = value * tl.rsqrt(ss + QK_NORM_EPS) if QK_NORM_ADD else value / tl.maximum(tl.sqrt(ss), QK_NORM_EPS)
        tl.store(normalized + trace_offset + m * CONV_CHANNELS + channel, value, eviction_policy="evict_last")
        h0, h1, h2 = h1, h2, x
    tl.store(destination + hist, h0)
    tl.store(destination + hist + 8, h1)
    tl.store(destination + hist + 16, h2)


@triton.jit
def _gdn_commit_prefix_kernel(
    normalized,
    beta,
    gate,
    backup,
    state,
    ROWS: tl.constexpr,
    COUNT: tl.constexpr,
    TILED_HEADS: tl.constexpr,
    TILE_V: tl.constexpr = 16,
    NUM_WARPS: tl.constexpr = 4,
    CTA_ORDER: tl.constexpr = 0,
    BACKUP_CACHE: tl.constexpr = 0,
    NUM_KEY_HEADS: tl.constexpr = 16,
    NUM_VALUE_HEADS: tl.constexpr = 48,
    KEY_DIM: tl.constexpr = 128,
    VALUE_DIM: tl.constexpr = 128,
    CONV_CHANNELS: tl.constexpr = 10240,
):
    """Advance GDN recurrent state across COUNT accepted prefix rows."""
    layer = tl.program_id(2)
    if CTA_ORDER == 1:
        tile, head = tl.program_id(0), tl.program_id(1)
    elif CTA_ORDER == 2:
        index = tl.program_id(0)
        group_size: tl.constexpr = NUM_VALUE_HEADS // NUM_KEY_HEADS
        q_group, v_group = index // group_size, index % group_size
        head = v_group * NUM_KEY_HEADS + q_group if TILED_HEADS else index
        tile = tl.program_id(1)
    else:
        head, tile = tl.program_id(0), tl.program_id(1)

    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 4], [1, 32], [NUM_WARPS, 1], [1, 0])
    k = tle.gpu.set_layout(tl.arange(0, KEY_DIM), tle.gpu.SlicedEncoding(0, layout))
    row = tle.gpu.set_layout(tile * TILE_V + tl.arange(0, TILE_V), tle.gpu.SlicedEncoding(1, layout))
    offset = ((layer * NUM_VALUE_HEADS + head) * VALUE_DIM + row[:, None]) * KEY_DIM + k[None, :]
    q_head = head % NUM_KEY_HEADS if TILED_HEADS else head // (NUM_VALUE_HEADS // NUM_KEY_HEADS)
    conv = normalized + layer * ROWS * CONV_CHANNELS
    beta_base = beta + layer * ROWS * NUM_VALUE_HEADS
    gate_base = gate + layer * ROWS * NUM_VALUE_HEADS

    if BACKUP_CACHE:
        load: tl.constexpr = "ld.global.cs.v4.f32" if BACKUP_CACHE == 1 else "ld.global.nc.L1::no_allocate.v4.f32"
        s = tl.inline_asm_elementwise(
            load + " {$0,$1,$2,$3}, [$4];",
            "=f,=f,=f,=f,l,l,l,l",
            [backup + offset],
            tl.float32,
            True,
            4,
        )
    else:
        s = tl.load(backup + offset, eviction_policy="evict_first")

    k_base = (NUM_KEY_HEADS + q_head) * KEY_DIM
    v_base = 2 * NUM_KEY_HEADS * KEY_DIM + head * VALUE_DIM
    for m in tl.static_range(COUNT):
        conv_m = conv + m * CONV_CHANNELS
        k_vec = tl.load(conv_m + k_base + k, eviction_policy="evict_last").to(tl.float32)
        v_vec = tl.load(conv_m + v_base + row, eviction_policy="evict_last").to(tl.float32)
        g_val = tl.load(gate_base + m * NUM_VALUE_HEADS + head).to(tl.float32)
        b_val = tl.load(beta_base + m * NUM_VALUE_HEADS + head).to(tl.float32)
        s = s * g_val
        pred = tl.sum(s * k_vec[None, :], axis=1)
        delta = (v_vec - pred) * b_val
        s = s + delta[:, None] * k_vec[None, :]

    if BACKUP_CACHE:
        tl.store(state + offset, s, cache_modifier=".cs")
    else:
        tl.store(state + offset, s, eviction_policy="evict_first")


@triton.jit
def _gdn_prep_bf16_single_kernel(
    history,
    qkv,
    weight,
    normalized,
    x,
    wa,
    wb,
    dt,
    a_log,
    beta,
    gate,
    done,
    ROUND_PRODUCTS: tl.constexpr,
    ROUND_BEFORE_ACTIVATION: tl.constexpr,
    CURRENT_FIRST: tl.constexpr,
    QK_NORM_ADD: tl.constexpr,
    QK_NORM_EPS: tl.constexpr,
    ROUND_BETA: tl.constexpr,
    CONV_CHANNELS: tl.constexpr = 10240,
    HIDDEN_K: tl.constexpr = 5120,
    NUM_KEY_HEADS: tl.constexpr = 16,
    NUM_VALUE_HEADS: tl.constexpr = 48,
    KEY_DIM: tl.constexpr = 128,
):
    """Single-row BF16-trace GDN prep matching gdn_core_fused_q8_kernel for audit replay."""
    pid = tl.program_id(0)
    if pid < NUM_VALUE_HEADS:
        tl.store(done + pid, 0)
        _ab_gates_bf16(x, wa, wb, dt, a_log, beta, gate, pid, 1, HIDDEN_K, NUM_VALUE_HEADS, ROUND_BETA)
        return
    head = pid - NUM_VALUE_HEADS
    layout: tl.constexpr = tle.gpu.BlockEncoding([1], [32], [4], [0])
    channel = head * KEY_DIM + tle.gpu.set_layout(tl.arange(0, KEY_DIM), layout)
    hist = (channel // 8) * 24 + (channel % 8)
    w0, w1, w2, w3 = _conv_weights(weight, channel, tl.bfloat16)
    h0 = tl.load(history + hist).to(tl.float32)
    h1 = tl.load(history + hist + 8).to(tl.float32)
    h2 = tl.load(history + hist + 16).to(tl.float32)
    x_val = tl.load(qkv + channel).to(tl.float32)
    value = _conv_sample(
        h0, h1, h2, x_val, w0, w1, w2, w3, tl.bfloat16,
        ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST,
    )
    if head < 2 * NUM_KEY_HEADS:
        ss = tl.sum(value * value, axis=0)
        value = value * tl.rsqrt(ss + QK_NORM_EPS) if QK_NORM_ADD else value / tl.maximum(tl.sqrt(ss), QK_NORM_EPS)
        if head < NUM_KEY_HEADS:
            value = value * (KEY_DIM ** -0.5)
    tl.store(normalized + channel, value, eviction_policy="evict_last")
    tl.store(history + hist, h1)
    tl.store(history + hist + 8, h2)
    tl.store(history + hist + 16, x_val)


__all__ = ["_gdn_commit_prefix_kernel", "_gdn_commit_prefix_prep_kernel", "_gdn_prep_bf16_single_kernel"]
