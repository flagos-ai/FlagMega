# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generalized SM120 Skinny-M (1 <= M <= 15) Row-M deferred-RMS fused projection kernels."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_5d import nvfp4_gelu
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_skinny_common import (
    chunk_layout,
    combine_deferred_rms,
    deferred_inverse_smem,
    deferred_modulation,
    paired_coordinates,
    pdl_release_step,
    prefetch_weights,
    quantized_chunk,
    store_deferred_handoff,
    stream_packed_mma,
)


@triton.jit
def _paired_deferred_mma(
    W, WS, Q_IN, S_IN, PSQ, M: tl.constexpr, K: tl.constexpr, BN: tl.constexpr,
    BK: tl.constexpr, STAGES: tl.constexpr, WARPS: tl.constexpr, SCALE_ROWS: tl.constexpr,
    pid, PDL: tl.constexpr, PREFETCH_STEPS: tl.constexpr, PREFETCH_STRIDE: tl.constexpr,
    RELEASE: tl.constexpr, PSQ_GROUPS: tl.constexpr, EPSILON: tl.constexpr = 1e-6,
):
    release_step: tl.constexpr = pdl_release_step(RELEASE, K // BK)
    tile: tl.constexpr = 2 * BN
    col = pid * tile + tl.arange(0, tile)
    if PDL:
        if RELEASE == "top":
            pdl.launch_dependents()
        for step in tl.static_range(0, min(PREFETCH_STEPS, K // BK)):
            prefetch_weights(W, WS, col, step, K, BK, SCALE_ROWS, PREFETCH_STRIDE)
        if RELEASE == "prefetch":
            pdl.launch_dependents()
        pdl.wait()
        if RELEASE == "wait":
            pdl.launch_dependents()
    inverse = deferred_inverse_smem(PSQ, M, K, WARPS, PSQ_GROUPS, EPSILON) if PSQ_GROUPS else None
    rows: tl.constexpr = M + (PSQ_GROUPS > 0)
    if PDL and RELEASE == "pack":
        pdl.launch_dependents()
    acc = stream_packed_mma(
        Q_IN, S_IN, W, WS, 0, col, rows, K, K, tile, BK, STAGES, WARPS, SCALE_ROWS,
        TRANSPOSE_SCALES=PSQ_GROUPS == K // 16, PDL=PDL, RELEASE_STEP=release_step,
    )
    if PDL and RELEASE == "mma":
        pdl.launch_dependents()
    return acc, inverse


@triton.jit
def skinny_dense_deferred_nvfp4(
    ACTION, W, BIAS, SCALE, SHIFT, OUT, Q, S, PSQ,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, WARPS: tl.constexpr,
    SCALE_OFFSET: tl.constexpr = 1.0, PDL: tl.constexpr = False, TASK=None,
    EARLY_INPUTS: tl.constexpr = False,
):
    """Skinny-M FP32->BF16 dense projection + bias with Row-M deferred-RMS NVFP4 handoff."""
    pid = tl.program_id(0) if TASK is None else TASK
    r = tl.arange(0, 16)
    K_PAD: tl.constexpr = triton.next_power_of_2(K)
    k = tl.arange(0, K_PAD)
    k_mask = k < K
    c = tl.arange(0, BN)
    if PDL and EARLY_INPUTS:
        weight = tl.load(W + (pid * BN + c[None, :]) * K + k[:, None], k_mask[:, None], 0)
    if PDL:
        pdl.wait()
        pdl.launch_dependents()
    if not (PDL and EARLY_INPUTS):
        weight = tl.load(W + (pid * BN + c[None, :]) * K + k[:, None], k_mask[:, None], 0)
    scale, shift = deferred_modulation(SCALE, SHIFT, pid, BN, WARPS, SCALE_OFFSET)
    action = tl.load(ACTION + r[:, None] * K + k[None, :], (r[:, None] < M) & k_mask[None, :], 0).to(tl.bfloat16)
    acc = tl.dot(action, weight)
    wm: tl.constexpr = 2 if BN == 16 and WARPS == 4 else 1
    mma: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [wm, WARPS // wm], [16, 8])
    row = tle.gpu.set_layout(r, tle.gpu.SlicedEncoding(1, mma))
    col = tle.gpu.set_layout(c, tle.gpu.SlicedEncoding(0, mma))
    bias = tl.load(BIAS + pid * BN + col).to(tl.float32)
    value = (acc.to(tl.bfloat16).to(tl.float32) + bias[None, :]).to(tl.bfloat16)
    store_deferred_handoff(
        OUT, Q, S, PSQ, value, SCALE, SHIFT, scale, shift, pid, row, col, M, N, BN, WARPS, SCALE_OFFSET,
    )


@triton.jit
def _store_deferred_qkv_fp8(
    Q, KEY, V, lo, hi, head, row, col,
    M: tl.constexpr, BN: tl.constexpr, HEAD_DIM: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
):
    HALF_HEAD: tl.constexpr = HEAD_DIM // 2
    low = lo.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    high = hi.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    pair = low.to(tl.uint32) | (high.to(tl.uint32) << 16)
    shift = (col % 2) * 8
    words = tl.sum((pair << shift).reshape(16, BN // 2, 2), 2, keep_dims=True)
    words = tl.broadcast_to(words, (16, BN // 2, 2)).reshape(16, BN)
    is_q = head < NUM_Q_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    base = Q if is_q else (KEY if is_k else V)
    q_stride: tl.constexpr = NUM_Q_HEADS * HALF_HEAD
    kv_stride: tl.constexpr = NUM_KV_HEADS * HALF_HEAD
    local_head = tl.where(is_q, head, tl.where(is_k, head - NUM_Q_HEADS, head - NUM_Q_HEADS - NUM_KV_HEADS))
    offset = tl.where(is_q, row * q_stride, row * kv_stride) + local_head * HALF_HEAD + col // 2
    dest = base.to(tl.pointer_type(tl.uint16)) + offset
    mask = (row < M) & (col % 2 == 0)
    tl.store(dest, words.to(tl.uint16), mask)
    tl.store(dest + HALF_HEAD // 2, (words >> 16).to(tl.uint16), mask)


@triton.jit
def skinny_qkv_deferred_rope(
    Q_IN, S_IN, PSQ, W, WS, WG, ROPE, Q_OUT, K_OUT, V_OUT,
    M: tl.constexpr, K: tl.constexpr, HEAD_DIM: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr, WARPS: tl.constexpr,
    SCALE_ROWS: tl.constexpr = 32, STATIC_MULTIPLIER: tl.constexpr = 1.0,
    EPSILON: tl.constexpr = 1e-6, PDL: tl.constexpr = False, TASK=None,
    PREFETCH_STEPS: tl.constexpr = 4, PREFETCH_STRIDE: tl.constexpr = 64,
    RELEASE: tl.constexpr = "step:1", FP8_OUT: tl.constexpr = True,
    PSQ_GROUPS: tl.constexpr = 32,
):
    """Skinny-M Row-M deferred-RMS NVFP4 QKV projection with interleaved RoPE and FP8/BF16 output."""
    HALF_HEAD: tl.constexpr = HEAD_DIM // 2
    pid = tl.program_id(0) if TASK is None else TASK
    acc, inverse = _paired_deferred_mma(
        W, WS, Q_IN, S_IN, PSQ, M, K, BN, BK, STAGES, WARPS, SCALE_ROWS,
        pid, PDL, PREFETCH_STEPS, PREFETCH_STRIDE, RELEASE, PSQ_GROUPS, EPSILON,
    )
    head = pid // (HALF_HEAD // BN)
    row, col = paired_coordinates(BN, WARPS)
    pairs = combine_deferred_rms(inverse, acc, M, BN, WARPS) if PSQ_GROUPS else acc.reshape(16, BN, 2)
    lo, hi = tl.split(pairs)
    col += pid % (HALF_HEAD // BN) * BN
    part = tl.where(head < NUM_Q_HEADS, 0, tl.where(head < NUM_Q_HEADS + NUM_KV_HEADS, 1, 2))
    weight_scale = tl.load(WG + part)
    alpha = weight_scale if STATIC_MULTIPLIER == 1.0 else tl.div_rn(weight_scale, STATIC_MULTIPLIER)
    lo = (lo * alpha).to(tl.bfloat16).to(tl.float32)
    hi = (hi * alpha).to(tl.bfloat16).to(tl.float32)
    if head < NUM_Q_HEADS + NUM_KV_HEADS:
        rope = ROPE + row * HEAD_DIM + col
        cos = tl.load(rope, row < M, 0.0)
        sin = tl.load(rope + HALF_HEAD, row < M, 0.0)
        out_lo = lo * cos - hi * sin
        out_hi = hi * cos + lo * sin
    else:
        out_lo, out_hi = lo, hi
    if FP8_OUT:
        _store_deferred_qkv_fp8(
            Q_OUT, K_OUT, V_OUT, out_lo, out_hi, head, row, col,
            M, BN, HEAD_DIM, NUM_Q_HEADS, NUM_KV_HEADS,
        )
    else:
        is_q = head < NUM_Q_HEADS
        is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
        local_head = tl.where(is_q, head, tl.where(is_k, head - NUM_Q_HEADS, head - NUM_Q_HEADS - NUM_KV_HEADS))
        dst = (
            Q_OUT + row * (NUM_Q_HEADS * HEAD_DIM) + local_head * HEAD_DIM + col
            if is_q
            else (K_OUT if is_k else V_OUT) + row * (NUM_KV_HEADS * HEAD_DIM) + local_head * HEAD_DIM + col
        )
        tl.store(dst, out_lo.to(tl.bfloat16), row < M)
        tl.store(dst + HALF_HEAD, out_hi.to(tl.bfloat16), row < M)


@triton.jit
def _accurate_tail_gelu(gate):
    z = 0.7978845608028654 * tl.fma(0.044715, gate * gate * gate, gate)
    exp = tl.exp(2.0 * tl.minimum(z, 0.0))
    tanh = (2.0 * exp) / (1.0 + exp) - 1.0
    tail = (0.5 * gate) * (1.0 + tanh)
    return tl.where(gate < -1.0, tail, nvfp4_gelu(gate))


@triton.jit
def skinny_geglu_deferred_nvfp4(
    Q_IN, S_IN, PSQ, W, WS, WG, Q_OUT, S_OUT,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    STAGES: tl.constexpr, WARPS: tl.constexpr, OUT_MULTIPLIER: tl.constexpr,
    SCALE_ROWS: tl.constexpr = 128, STATIC_MULTIPLIER: tl.constexpr = 1.0,
    EPSILON: tl.constexpr = 1e-6, PDL: tl.constexpr = False, TASK=None,
    PREFETCH_STEPS: tl.constexpr = 2, PREFETCH_STRIDE: tl.constexpr = 64,
    RELEASE: tl.constexpr = "step:1", FAST_GELU: tl.constexpr = True,
    PSQ_GROUPS: tl.constexpr = 32,
):
    """Skinny-M Row-M deferred-RMS paired NVFP4 GeGLU with direct NVFP4 output handoff."""
    pid = tl.program_id(0) if TASK is None else TASK
    acc, inverse = _paired_deferred_mma(
        W, WS, Q_IN, S_IN, PSQ, M, K, BN, BK, STAGES, WARPS, SCALE_ROWS,
        pid, PDL, PREFETCH_STEPS, PREFETCH_STRIDE, RELEASE, PSQ_GROUPS, EPSILON,
    )
    row, col = paired_coordinates(BN, WARPS)
    pairs = combine_deferred_rms(inverse, acc, M, BN, WARPS) if PSQ_GROUPS else acc.reshape(16, BN, 2)
    lo, hi = tl.split(pairs)
    gate_scale = tl.load(WG)
    up_scale = tl.load(WG + 1)
    if STATIC_MULTIPLIER != 1.0:
        gate_scale = tl.div_rn(gate_scale, STATIC_MULTIPLIER)
        up_scale = tl.div_rn(up_scale, STATIC_MULTIPLIER)
    gate = (lo * gate_scale).to(tl.bfloat16).to(tl.float32)
    up = (hi * up_scale).to(tl.bfloat16).to(tl.float32)
    gelu = (nvfp4_gelu(gate) if FAST_GELU else _accurate_tail_gelu(gate)).to(tl.bfloat16).to(tl.float32)
    value = (gelu * up).to(tl.bfloat16)
    shared = tle.gpu.alloc((16, BN), tl.bfloat16, nv_mma_shared_layout=False)
    tl.store(tle.gpu.local_ptr(shared, (row, col)), value)
    tl.debug_barrier()
    layout: tl.constexpr = chunk_layout(WARPS)
    qr = tle.gpu.set_layout(tl.arange(0, 16), tle.gpu.SlicedEncoding(1, layout))
    qc = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, layout))
    operand = tl.load(tle.gpu.local_ptr(shared, (qr[:, None], qc[None, :]), shape=(16, BN)))
    packed, scale, qr, byte, sr, group = quantized_chunk(operand, pid * BN, OUT_MULTIPLIER, BN, WARPS)
    tl.store(Q_OUT + qr[:, None] * (N // 2) + byte[None, :], packed, qr[:, None] < M)
    if BN == 32 or BN == 64:
        word = tl.sum(scale.to(tl.uint32) << (group[None, :] % (BN // 16) * 8), 1)
        dtype: tl.constexpr = tl.uint16 if BN == 32 else tl.uint32
        tl.store(S_OUT.to(tl.pointer_type(dtype)) + sr * (N // BN) + pid, word.to(dtype), sr < M)
    else:
        tl.store(S_OUT + sr[:, None] * (N // 16) + group[None, :], scale, sr[:, None] < M)


@triton.jit
def skinny_linear_gated_residual_deferred(
    A, AS, X, GATE, W, WS, WG, SCALE, SHIFT, OUT, Q, S, PSQ,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
    WARPS: tl.constexpr, SCALE_ROWS: tl.constexpr,
    STATIC_MULTIPLIER: tl.constexpr, SCALE_OFFSET: tl.constexpr = 1.0,
    PDL: tl.constexpr = False, TASK=None,
    PREFETCH_STEPS: tl.constexpr = 2, PREFETCH_STRIDE: tl.constexpr = 64,
    RELEASE: tl.constexpr = "prefetch", PRELOAD_RESIDUAL: tl.constexpr = False,
    PREFETCH_MODULATION: tl.constexpr = False, EARLY_MODULATION: tl.constexpr = False,
):
    """Skinny-M NVFP4 linear + gated residual add + Row-M deferred-RMS NVFP4 handoff."""
    pid = tl.program_id(0) if TASK is None else TASK
    col = tl.arange(0, BN)
    mma: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [1, WARPS], [16, 8])
    row = tle.gpu.set_layout(tl.arange(0, 16), tle.gpu.SlicedEncoding(1, mma))
    dst = tle.gpu.set_layout(col, tle.gpu.SlicedEncoding(0, mma))
    if PRELOAD_RESIDUAL:
        offset = row[:, None] * N + (pid * BN + dst)[None, :]
        hidden = tl.load(X + offset, row[:, None] < M, 0)
        gate = tl.load(GATE + pid * BN + dst)
    if SCALE is not None and EARLY_MODULATION:
        scale, shift = deferred_modulation(SCALE, SHIFT, pid, BN, WARPS, SCALE_OFFSET)
    else:
        scale = None
        shift = None
    if PDL and SCALE is not None and PREFETCH_MODULATION:
        pdl.prefetch_immutable(SCALE + pid * BN)
        pdl.prefetch_immutable(SHIFT + pid * BN)
    if PDL:
        for step in tl.static_range(0, min(PREFETCH_STEPS, K // BK)):
            prefetch_weights(W, WS, pid * BN + col, step, K, BK, SCALE_ROWS, PREFETCH_STRIDE)
        if RELEASE == "prefetch":
            pdl.launch_dependents()
        pdl.wait()
        if RELEASE == "wait":
            pdl.launch_dependents()
        if RELEASE == "pack":
            pdl.launch_dependents()
    release_step: tl.constexpr = pdl_release_step(RELEASE, K // BK)
    acc = stream_packed_mma(
        A, AS, W, WS, 0, pid * BN + col, M, K, K, BN, BK, STAGES, WARPS, SCALE_ROWS,
        PDL=PDL, RELEASE_STEP=release_step,
    )
    if not PRELOAD_RESIDUAL:
        offset = row[:, None] * N + (pid * BN + dst)[None, :]
        hidden = tl.load(X + offset, row[:, None] < M, 0)
        gate = tl.load(GATE + pid * BN + dst)
    weight_scale = tl.load(WG)
    if STATIC_MULTIPLIER == 8.0 or STATIC_MULTIPLIER == 16.0:
        alpha = weight_scale * (1.0 / STATIC_MULTIPLIER)
    else:
        alpha = tl.div_rn(weight_scale, STATIC_MULTIPLIER)
    update = (acc * alpha).to(tl.bfloat16).to(tl.float32)
    gated = (update * gate[None, :].to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    value = (hidden.to(tl.float32) + gated).to(tl.bfloat16)
    store_deferred_handoff(
        OUT, Q, S, PSQ, value, SCALE, SHIFT, scale, shift, pid, row, dst, M, N, BN, WARPS, SCALE_OFFSET,
    )


@triton.jit
def skinny_adarms_dense_euler(
    X, SCALE, SHIFT, W, BIAS, ACTION, OUT,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BN: tl.constexpr, WARPS: tl.constexpr, DT: tl.constexpr,
    EPSILON: tl.constexpr = 1e-6, SCALE_OFFSET: tl.constexpr = 1.0,
    PDL: tl.constexpr = False, TASK=None, EARLY_INPUTS: tl.constexpr = True,
    PSQ=None, PSQ_GROUPS: tl.constexpr = 0,
):
    """Skinny-M AdaRMS (with optional precomputed PSQ) + dense projection + Euler step."""
    pid = tl.program_id(0) if TASK is None else TASK
    row = pid // (N // BN)
    output_tile = pid % (N // BN)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [1, 32], [1, WARPS], [1, 0])
    k = tle.gpu.set_layout(tl.arange(0, K), tle.gpu.SlicedEncoding(0, layout))
    col = output_tile * BN + tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(1, layout))
    offset = row * N + col
    if PDL and EARLY_INPUTS:
        w_bf16 = tl.load(W + col[:, None] * K + k[None, :])
        bias = tl.load(BIAS + col).to(tl.float32)
    if PDL:
        pdl.wait()
        pdl.launch_dependents()
    if not (PDL and EARLY_INPUTS):
        w_bf16 = tl.load(W + col[:, None] * K + k[None, :])
        bias = tl.load(BIAS + col).to(tl.float32)
    action = tl.load(ACTION + offset)
    scale_bf16 = tl.load(SCALE + k)
    shift_bf16 = tl.load(SHIFT + k)
    x = tl.load(X + row * K + k).to(tl.float32)
    scale = (scale_bf16.to(tl.float32) + SCALE_OFFSET).to(tl.bfloat16).to(tl.float32)
    shift = shift_bf16.to(tl.float32)
    if PSQ_GROUPS:
        group = tle.gpu.set_layout(tl.arange(0, PSQ_GROUPS), tle.gpu.SlicedEncoding(0, layout))
        partials = tl.load(PSQ + row * PSQ_GROUPS + group)
        inverse = tl.rsqrt(tl.sum(partials, 0) * (1.0 / K) + EPSILON)
    else:
        grouped = tl.reshape(x, (K // 16, 16))
        square = tl.sum(tl.sum(grouped * grouped, 1).to(tl.float64), 0)
        inverse = tl.rsqrt(square.to(tl.float32) * (1.0 / K) + EPSILON)
    affine = (x * inverse * scale).to(tl.bfloat16).to(tl.float32)
    a = (affine + shift).to(tl.bfloat16).to(tl.float32)
    acc = tl.sum(a[None, :] * w_bf16.to(tl.float32), 1)
    velocity = (acc.to(tl.bfloat16).to(tl.float32) + bias).to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + offset, action + DT * velocity)
