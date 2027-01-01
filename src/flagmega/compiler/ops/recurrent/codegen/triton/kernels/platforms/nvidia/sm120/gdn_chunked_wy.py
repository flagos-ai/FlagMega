# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 high-throughput chunked-WY prefill and register-resident verify scan for GDN."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra.cuda import libdevice

from flagmega.compiler.ops.recurrent.codegen.triton.kernels.platforms.nvidia.sm120.verify_recurrent import (
    _load_state_quad,
    _pending_gdn_marker,
    _pending_tree_path,
    _replay_rank_one,
    _store_committed_state,
    _tree_meta_ptr,
    _tree_parent,
    _tree_parents,
)


@triton.jit
def _wy_inverse_32(coeff, FP16_INVERSE: tl.constexpr):
    row = tl.arange(0, 32)[:, None]
    col = tl.arange(0, 32)[None, :]
    identity = (row == col).to(tl.float32)
    inv = identity + tl.where((row // 2 == col // 2) & (row > col), coeff, 0.0)
    for shift in tl.static_range(2, 6):
        blk = 1 << shift
        half = blk >> 1
        cross = (row // blk == col // blk) & (((row // half) & 1) == 1) & (((col // half) & 1) == 0)
        sub_a = tl.where(cross, coeff, 0.0)
        if FP16_INVERSE:
            partial = tl.dot(sub_a.to(tl.float16), inv.to(tl.float16))
            inv = inv + tl.dot(inv.to(tl.float16), partial.to(tl.float16))
        else:
            inv = inv + tl.dot(inv, tl.dot(sub_a, inv, input_precision="tf32"), input_precision="tf32")
    return inv


@triton.jit
def _sm120_wy_prepare(
    qkv_ptr, b_ptr, a_ptr, a_log_ptr, dt_bias_ptr, wy_ptr, wy_qk_ptr, tokens,
    HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, QKV_STRIDE: tl.constexpr,
    QKV_DTYPE: tl.constexpr, GATE_DTYPE: tl.constexpr, TILED: tl.constexpr,
    ADD_EPSILON: tl.constexpr, ROUND_QK: tl.constexpr, ROUND_BETA: tl.constexpr,
    QK_EPSILON: tl.constexpr, chunk: tl.constexpr = 32, FP16_INVERSE: tl.constexpr = False,
):
    tl.static_assert(chunk == 32 or chunk == 64)
    wy_stride: tl.constexpr = 2 * chunk + 4
    pairs: tl.constexpr = HEADS // KEY_HEADS
    num_chunks = tl.cdiv(tokens, chunk)
    total_tasks = num_chunks * (HEADS if chunk == 64 else KEY_HEADS)
    row = tl.arange(0, chunk)
    col = tl.arange(0, chunk)
    feature = tl.arange(0, 128)
    lower = row[:, None] > col[None, :]
    causal = row[:, None] >= col[None, :]
    scale: tl.constexpr = 128 ** -0.5

    for task in tl.range(tl.program_id(0), total_tasks, tl.num_programs(0), num_stages=1):
        if chunk == 64:
            head_index = task % HEADS
            key_head = head_index % KEY_HEADS if TILED else head_index // pairs
            pair_index = head_index // KEY_HEADS if TILED else head_index % pairs
            chunk_id = task // HEADS
        else:
            key_head = task % KEY_HEADS
            pair_index = 0
            chunk_id = task // KEY_HEADS
        token = chunk_id * chunk + row
        live = token < tokens
        qkv_row = qkv_ptr + token[:, None].to(tl.int64) * QKV_STRIDE
        qk_off = key_head * 128 + feature[None, :]
        q = tl.load(qkv_row + qk_off, live[:, None], 0.0).to(tl.float32)
        k = tl.load(qkv_row + KEY_HEADS * 128 + qk_off, live[:, None], 0.0).to(tl.float32)
        q_sq = tl.sum(q * q, 1)
        k_sq = tl.sum(k * k, 1)
        if ADD_EPSILON:
            q = q * tl.rsqrt(q_sq + QK_EPSILON)[:, None]
            k = k * tl.rsqrt(k_sq + QK_EPSILON)[:, None]
        else:
            q = q / tl.maximum(tl.sqrt(q_sq), QK_EPSILON)[:, None]
            k = k / tl.maximum(tl.sqrt(k_sq), QK_EPSILON)[:, None]
        if ROUND_QK:
            q = q.to(QKV_DTYPE).to(tl.float32)
            k = k.to(QKV_DTYPE).to(tl.float32)
        q = tl.where(live[:, None], q * scale, 0.0)
        k = tl.where(live[:, None], k, 0.0)

        key_norm = tl.sum(k * k, 1)
        q16 = q.to(tl.float16)
        k16 = k.to(tl.float16)
        rk = k16.to(tl.float32)
        rnorm = tl.sum(rk * rk, 1)
        kscale = tl.sqrt(key_norm / tl.where(rnorm > 0.0, rnorm, 1.0))
        gram = tl.dot(k16, tl.trans(k16)) * kscale[:, None] * kscale[None, :]
        qk_score = tl.dot(q16, tl.trans(k16)) * kscale[None, :]

        qk_base = (chunk_id.to(tl.int64) * KEY_HEADS + key_head) * (chunk * 256) + row * 256
        if pair_index == 0:
            tl.store(wy_qk_ptr + qk_base[:, None] + feature[None, :], q16)
            tl.store(wy_qk_ptr + qk_base[:, None] + 128 + feature[None, :], k16)

        for pair in tl.static_range(1 if chunk == 64 else pairs):
            ordinal = pair_index + pair
            head = key_head + ordinal * KEY_HEADS if TILED else key_head * pairs + ordinal
            a_log_val = tl.load(a_log_ptr + head).to(tl.float32)
            bias = tl.load(dt_bias_ptr + head).to(tl.float32)
            gidx = token.to(tl.int64) * HEADS + head
            beta = tl.sigmoid(tl.load(b_ptr + gidx, live, 0.0).to(tl.float32))
            if ROUND_BETA:
                beta = beta.to(GATE_DTYPE).to(tl.float32)
            beta = tl.where(live, beta, 0.0)
            din = tl.load(a_ptr + gidx, live, 0.0).to(tl.float32) + bias
            softplus = tl.where(din > 20.0, din, libdevice.log1p(libdevice.exp(din)))
            log_decay = tl.where(live, -libdevice.exp(a_log_val) * softplus, 0.0)
            g = tl.cumsum(log_decay, 0)
            end = tl.sum(log_decay, 0)
            atten = tl.exp(tl.where(causal, g[:, None] - g[None, :], 0.0))
            coeff = tl.where(lower, -beta[:, None] * atten * gram, 0.0)
            score = tl.where(causal, qk_score * atten, 0.0)
            wy_chunk = wy_ptr + (chunk_id.to(tl.int64) * HEADS + head) * (chunk * wy_stride)
            wy_base = wy_chunk + row * wy_stride
            tl.store(wy_base[:, None] + chunk + col[None, :], score.to(tl.float16))
            tl.store(wy_base + 2 * chunk, beta.to(tl.float16))
            tl.store(wy_base + 2 * chunk + 1, tl.exp(g).to(tl.float16))
            tl.store(wy_base + 2 * chunk + 2, tl.exp(tl.minimum(end - g, 0.0)).to(tl.float16))
            tl.store(wy_base + 2 * chunk + 3, tl.exp(end).to(tl.float16))
            if chunk == 64:
                tl.store(wy_base[:, None] + col[None, :], coeff.to(tl.float16))
            else:
                inv = _wy_inverse_32(coeff, FP16_INVERSE)
                tl.store(wy_base[:, None] + col[None, :], inv.to(tl.float16))



@triton.jit
def _sm120_wy_invert64(wy_ptr, tokens, HEADS: tl.constexpr):
    """Invert I - C, with the lower-left block given by inv11 @ C10 @ inv00."""
    chunk: tl.constexpr = 64
    stride: tl.constexpr = 2 * chunk + 4
    d = tl.arange(0, 32)
    offsets = d[:, None] * stride + d[None, :]
    for task in tl.range(tl.program_id(0), tl.cdiv(tokens, chunk) * HEADS, tl.num_programs(0), num_stages=1):
        base = wy_ptr + task.to(tl.int64) * chunk * stride
        dst = base + offsets
        c00 = tl.load(dst).to(tl.float32)
        c10 = tl.load(dst + 32 * stride)
        c11 = tl.load(dst + 32 * stride + 32).to(tl.float32)
        inv00 = _wy_inverse_32(c00, True).to(tl.float16)
        inv11 = _wy_inverse_32(c11, True).to(tl.float16)
        inv10 = tl.dot(inv11, tl.dot(c10, inv00).to(tl.float16))
        tl.store(dst, inv00)
        tl.store(dst + 32, 0.0)
        tl.store(dst + 32 * stride, inv10.to(tl.float16))
        tl.store(dst + 32 * stride + 32, inv11)


@triton.jit
def _sm120_wy_update(
    qkv_ptr, state_in_ptr, state_out_ptr, wy_ptr, wy_qk_ptr, wy_core_ptr, tokens,
    HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, QKV_STRIDE: tl.constexpr,
    OUT_DTYPE: tl.constexpr, TILED: tl.constexpr, ROUND_CORE: tl.constexpr, chunk: tl.constexpr = 32,
    STAGES: tl.constexpr = 2,
):
    wy_stride: tl.constexpr = 2 * chunk + 4
    v_tile: tl.constexpr = 32
    stripes: tl.constexpr = 128 // v_tile
    pairs: tl.constexpr = HEADS // KEY_HEADS
    task = tl.program_id(0)
    head = task // stripes
    v_off = (task % stripes) * v_tile + tl.arange(0, v_tile)
    k_off = tl.arange(0, 128)
    row = tl.arange(0, chunk)
    col = tl.arange(0, chunk)
    key_head = head % KEY_HEADS if TILED else head // pairs

    s_idx = head.to(tl.int64) * 16384 + v_off[None, :].to(tl.int64) * 128 + k_off[:, None]
    state = tl.load(state_in_ptr + s_idx).to(tl.float32)
    num_chunks = tl.cdiv(tokens, chunk)
    for chunk_id in tl.range(0, num_chunks, num_stages=STAGES):
        token = chunk_id * chunk + row
        live = token < tokens
        qk_base = (chunk_id.to(tl.int64) * KEY_HEADS + key_head) * (chunk * 256) + row * 256
        q = tl.load(wy_qk_ptr + qk_base[:, None] + k_off[None, :])
        k = tl.load(wy_qk_ptr + qk_base[:, None] + 128 + k_off[None, :])
        wy_chunk = wy_ptr + (chunk_id.to(tl.int64) * HEADS + head) * (chunk * wy_stride)
        wy_row = wy_chunk + row * wy_stride
        inv = tl.load(wy_row[:, None] + col[None, :])
        score = tl.load(wy_row[:, None] + chunk + col[None, :])
        beta = tl.load(wy_row + 2 * chunk).to(tl.float32)
        pref = tl.load(wy_row + 2 * chunk + 1).to(tl.float32)
        suff = tl.load(wy_row + 2 * chunk + 2).to(tl.float32)
        cdec = tl.load(wy_chunk + 2 * chunk + 3).to(tl.float32)
        v_base = qkv_ptr + token[:, None].to(tl.int64) * QKV_STRIDE + (2 * KEY_HEADS + head) * 128
        v = tl.load(v_base + v_off[None, :], live[:, None], 0.0).to(tl.float32)
        s16 = state.to(tl.float16)
        recalled = tl.dot(k, s16)
        rhs = beta[:, None] * (v - pref[:, None] * recalled)
        upd = tl.dot(inv, rhs.to(tl.float16))
        core = tl.dot(score, upd.to(tl.float16)) + pref[:, None] * tl.dot(q, s16)
        state = tl.dot(tl.trans(k), (suff[:, None] * upd).to(tl.float16), state * cdec)
        if ROUND_CORE:
            core = core.to(OUT_DTYPE).to(tl.float32)
        c_idx = (token[:, None].to(tl.int64) * HEADS + head) * 128 + v_off[None, :]
        tl.store(wy_core_ptr + c_idx, core, live[:, None])
    tl.store(state_out_ptr + s_idx, state)


@triton.jit
def _sm120_wy_norm(
    z_ptr, norm_w_ptr, wy_core_ptr, output_ptr, tokens,
    HEADS: tl.constexpr, OUT_DTYPE: tl.constexpr, SIGMOID_GATE: tl.constexpr, EPSILON: tl.constexpr,
    chunk: tl.constexpr = 32,
):
    num_chunks = tl.cdiv(tokens, chunk)
    total_tasks = num_chunks * HEADS
    row = tl.arange(0, chunk)
    feature = tl.arange(0, 128)
    gamma = tl.load(norm_w_ptr + feature).to(tl.float32)
    for task in tl.range(tl.program_id(0), total_tasks, tl.num_programs(0)):
        head = task % HEADS
        token = (task // HEADS) * chunk + row
        live = token < tokens
        idx = (token[:, None].to(tl.int64) * HEADS + head) * 128 + feature[None, :]
        core = tl.load(wy_core_ptr + idx, live[:, None], 0.0).to(tl.float32)
        rms = tl.rsqrt(tl.sum(core * core, 1) / 128.0 + EPSILON)
        z = tl.load(z_ptr + idx, live[:, None], 0.0).to(tl.float32)
        gated = tl.sigmoid(z) if SIGMOID_GATE else (tl.sigmoid(z) * z)
        tl.store(output_ptr + idx, (core * rms[:, None] * gamma[None, :] * gated).to(OUT_DTYPE), live[:, None])


@triton.jit
def dispatch_sm120_chunked_wy_phase(
    qkv_ptr, z_ptr, b_ptr, a_ptr, a_log_ptr, dt_bias_ptr, norm_w_ptr,
    state_in_ptr, state_out_ptr, output_ptr, wy_ptr, wy_qk_ptr, wy_core_ptr, tokens,
    HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, QKV_STRIDE: tl.constexpr,
    QKV_DTYPE: tl.constexpr, GATE_DTYPE: tl.constexpr, OUT_DTYPE: tl.constexpr,
    TILED: tl.constexpr, ADD_EPSILON: tl.constexpr, ROUND_QK: tl.constexpr,
    ROUND_BETA: tl.constexpr, ROUND_CORE: tl.constexpr, SIGMOID_GATE: tl.constexpr,
    EPSILON: tl.constexpr, QK_EPSILON: tl.constexpr, PHASE: tl.constexpr, CHUNK: tl.constexpr = 32,
):
    """Unified multi-phase dispatcher for SM120 FP16-TC chunked-WY prefill."""
    tl.static_assert(CHUNK == 32 or CHUNK == 64)
    if PHASE == 0:
        _sm120_wy_prepare(
            qkv_ptr, b_ptr, a_ptr, a_log_ptr, dt_bias_ptr, wy_ptr, wy_qk_ptr, tokens,
            HEADS, KEY_HEADS, QKV_STRIDE, QKV_DTYPE, GATE_DTYPE, TILED,
            ADD_EPSILON, ROUND_QK, ROUND_BETA, QK_EPSILON, chunk=CHUNK,
        )
    elif PHASE == 1:
        tl.static_assert(CHUNK == 64)
        _sm120_wy_invert64(wy_ptr, tokens, HEADS)
    elif PHASE == 2:
        _sm120_wy_update(
            qkv_ptr, state_in_ptr, state_out_ptr, wy_ptr, wy_qk_ptr, wy_core_ptr, tokens,
            HEADS, KEY_HEADS, QKV_STRIDE, OUT_DTYPE, TILED, ROUND_CORE, chunk=CHUNK, STAGES=1 if CHUNK == 64 else 2,
        )
    else:
        tl.static_assert(PHASE == 3)
        _sm120_wy_norm(
            z_ptr, norm_w_ptr, wy_core_ptr, output_ptr, tokens, HEADS, OUT_DTYPE, SIGMOID_GATE, EPSILON, chunk=CHUNK,
        )


@triton.jit
def _load_bf16_quad(ptr, VECTOR: tl.constexpr):
    if VECTOR:
        lo, hi = tl.inline_asm_elementwise(
            "ld.global.v2.u32 {$0, $1}, [$2];",
            constraints="=r,=r,l", args=[ptr], dtype=(tl.uint32, tl.uint32), is_pure=True, pack=1,
        )
        return (
            (lo << 16).to(tl.float32, bitcast=True),
            (lo & 0xFFFF0000).to(tl.float32, bitcast=True),
            (hi << 16).to(tl.float32, bitcast=True),
            (hi & 0xFFFF0000).to(tl.float32, bitcast=True),
        )
    return (
        tl.load(ptr).to(tl.float32), tl.load(ptr + 1).to(tl.float32),
        tl.load(ptr + 2).to(tl.float32), tl.load(ptr + 3).to(tl.float32),
    )


@triton.jit(do_not_specialize=["tokens"])
def sm120_verify_scan_head(
    qkv_ptr, z_ptr, b_ptr, a_ptr, a_log_ptr, dt_bias_ptr, norm_w_ptr,
    state_in_ptr, trace_k_ptr, trace_delta_ptr, trace_decay_ptr, output_ptr,
    tokens, HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, QKV_STRIDE: tl.constexpr,
    QKV_DTYPE: tl.constexpr, GATE_DTYPE: tl.constexpr, OUT_DTYPE: tl.constexpr,
    TILED: tl.constexpr, ADD_EPSILON: tl.constexpr, ROUND_QK: tl.constexpr,
    ROUND_BETA: tl.constexpr, ROUND_CORE: tl.constexpr, SIGMOID_GATE: tl.constexpr,
    EPSILON: tl.constexpr, QK_EPSILON: tl.constexpr,
    TRACE_TOKENS: tl.constexpr = 8, LAZY_GDN: tl.constexpr = False,
    TREE_METADATA: tl.constexpr = False, VECTOR_QKV: tl.constexpr = True,
):
    """Single-pass 8-warp register-resident transactional verify scan (zero state spills)."""
    head = tl.program_id(0)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    row = gpu.set_layout(tl.arange(0, 128), gpu.SlicedEncoding(1, layout))
    col = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout)) * 4
    s_ptr = state_in_ptr + head.to(tl.int64) * 16384 + row[:, None] * 128 + col[None, :]
    s0, s1, s2, s3 = _load_state_quad(s_ptr)

    if LAZY_GDN or TREE_METADATA:
        meta = _tree_meta_ptr(trace_decay_ptr, TRACE_TOKENS)
    if LAZY_GDN:
        tl.static_assert(HEADS == 32)
        # Trace pointers already refer to the current layer. Publish its
        # pending committed state before overwriting any trace records.
        marker = _pending_gdn_marker(trace_decay_ptr, 0, head, TRACE_TOKENS)
        keep = (-tl.load(marker)).to(tl.int32)
        if keep > 0:
            pending_path = _pending_tree_path(meta)
            s0, s1, s2, s3 = _replay_rank_one(
                s0, s1, s2, s3, trace_k_ptr, trace_delta_ptr, trace_decay_ptr, row, col, head, keep,
                pending_path,
            )
            _store_committed_state(s_ptr, s0, s1, s2, s3)
            # Later tree branches reload the committed state across warps.
            tl.debug_barrier()
            tl.store(marker, 0.0)

    key_head = head % KEY_HEADS if TILED else head // (HEADS // KEY_HEADS)
    rate = -libdevice.exp(tl.load(a_log_ptr + head).to(tl.float32))
    bias = tl.load(dt_bias_ptr + head).to(tl.float32)
    scale: tl.constexpr = 128 ** -0.5
    # The packed QKV buffer is aligned and each head starts on a 128-element boundary.
    vector_qkv: tl.constexpr = VECTOR_QKV and tl.bfloat16 == QKV_DTYPE and QKV_STRIDE % 4 == 0

    parents = tl.full((), 0, tl.uint64)
    if (LAZY_GDN or TREE_METADATA) and tl.load(meta + 1) == 0x54524545:
        parents = _tree_parents(meta)
    is_tree = parents != 0

    for token in tl.range(0, tokens):
        if (LAZY_GDN or TREE_METADATA) and is_tree:
            parent = _tree_parent(parents, token)
            if parent != token - 1:
                path = tl.full((), 0, tl.uint64)
                depth = 0
                while parent >= 0:
                    path = (path << 4) | parent.to(tl.uint64)
                    depth += 1
                    parent = _tree_parent(parents, parent)
                tl.debug_barrier()
                s0, s1, s2, s3 = _load_state_quad(s_ptr)
                s0, s1, s2, s3 = _replay_rank_one(
                    s0, s1, s2, s3, trace_k_ptr, trace_delta_ptr, trace_decay_ptr, row, col, head, depth, path,
                )
        qkv_row = qkv_ptr + token.to(tl.int64) * QKV_STRIDE
        k_ptr = qkv_row + (KEY_HEADS + key_head) * 128 + col
        k0, k1, k2, k3 = _load_bf16_quad(k_ptr, vector_qkv)

        k_sq = tl.sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3, 0)
        k_inv = tl.rsqrt(k_sq + QK_EPSILON) if ADD_EPSILON else 1.0 / tl.maximum(tl.sqrt(k_sq), QK_EPSILON)
        k0, k1, k2, k3 = k0 * k_inv, k1 * k_inv, k2 * k_inv, k3 * k_inv
        if ROUND_QK:
            k0 = k0.to(QKV_DTYPE).to(tl.float32)
            k1 = k1.to(QKV_DTYPE).to(tl.float32)
            k2 = k2.to(QKV_DTYPE).to(tl.float32)
            k3 = k3.to(QKV_DTYPE).to(tl.float32)

        gidx = token.to(tl.int64) * HEADS + head
        beta = tl.sigmoid(tl.load(b_ptr + gidx).to(tl.float32))
        if ROUND_BETA:
            beta = beta.to(GATE_DTYPE).to(tl.float32)
        din = tl.load(a_ptr + gidx).to(tl.float32) + bias
        softplus = tl.where(din > 20.0, din, libdevice.log1p(libdevice.exp(din)))
        decay = libdevice.exp(rate * softplus)

        s0 = libdevice.mul_rn(s0, decay)
        s1 = libdevice.mul_rn(s1, decay)
        s2 = libdevice.mul_rn(s2, decay)
        s3 = libdevice.mul_rn(s3, decay)
        recalled = tl.sum(s0 * k0[None, :] + s1 * k1[None, :] + s2 * k2[None, :] + s3 * k3[None, :], 1)
        val = tl.load(qkv_row + (2 * KEY_HEADS + head) * 128 + row).to(tl.float32)
        delta = (val - recalled) * beta
        s0 = tl.fma(delta[:, None], k0[None, :], s0)
        s1 = tl.fma(delta[:, None], k1[None, :], s1)
        s2 = tl.fma(delta[:, None], k2[None, :], s2)
        s3 = tl.fma(delta[:, None], k3[None, :], s3)

        tk = trace_k_ptr + gidx * 128 + col
        # The column slice broadcasts K to all eight warps. Warp zero owns
        # the write, with four contiguous FP32 values for each of its lanes.
        tl.inline_asm_elementwise(
            "{ .reg .u32 tid; .reg .pred owner; mov.u32 tid, %tid.x; "
            "setp.lt.u32 owner, tid, 32; @owner st.global.cs.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }",
            "=r,l,f,f,f,f", [tk.to(tl.uint64), k0, k1, k2, k3], dtype=tl.uint32, is_pure=False, pack=1,
        )
        tl.store(trace_delta_ptr + gidx * 128 + row, delta, cache_modifier=".cs")
        tl.store(trace_decay_ptr + gidx, decay)

        q_ptr = qkv_row + key_head * 128 + col
        q0, q1, q2, q3 = _load_bf16_quad(q_ptr, vector_qkv)
        q_sq = tl.sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, 0)
        q_inv = tl.rsqrt(q_sq + QK_EPSILON) if ADD_EPSILON else 1.0 / tl.maximum(tl.sqrt(q_sq), QK_EPSILON)
        q0, q1, q2, q3 = q0 * q_inv, q1 * q_inv, q2 * q_inv, q3 * q_inv
        if ROUND_QK:
            q0 = q0.to(QKV_DTYPE).to(tl.float32)
            q1 = q1.to(QKV_DTYPE).to(tl.float32)
            q2 = q2.to(QKV_DTYPE).to(tl.float32)
            q3 = q3.to(QKV_DTYPE).to(tl.float32)
        ro = tl.sum(s0 * q0[None, :] + s1 * q1[None, :] + s2 * q2[None, :] + s3 * q3[None, :], 1) * scale
        if ROUND_CORE:
            ro = ro.to(OUT_DTYPE).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(ro * ro, 0) / 128.0 + EPSILON)
        out_idx = gidx * 128 + row
        z = tl.load(z_ptr + out_idx).to(tl.float32)
        gated = tl.sigmoid(z) if SIGMOID_GATE else (tl.sigmoid(z) * z)
        gamma = tl.load(norm_w_ptr + row).to(tl.float32)
        tl.store(output_ptr + out_idx, (ro * inv_rms * gamma * gated).to(OUT_DTYPE))
