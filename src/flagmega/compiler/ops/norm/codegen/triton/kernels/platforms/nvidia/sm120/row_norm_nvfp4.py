# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generalized SM120 row normalization and Split-K reduction with direct NVFP4-5D output."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_5d import (
    nvfp4_alpha,
    nvfp4_scale_offset,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_5d_epilogue import (
    nvfp4_quantize_group,
)

_RMS_MODE = tl.constexpr("rms")


@triton.constexpr_function
def row_group_layout(WARPS: tl.constexpr, PACK_SCALES: tl.constexpr):
    return tle.gpu.BlockEncoding([4 if PACK_SCALES and WARPS == 1 else 1, 16], [32, 1], [WARPS, 1], [1, 0])


@triton.jit
def store_row_scales_5d(
    S, row, group, bits, K: tl.constexpr, S_ROWS: tl.constexpr,
    WARPS: tl.constexpr, GROUP_TILE: tl.constexpr, PACK_SCALES: tl.constexpr,
):
    if PACK_SCALES:
        tl.static_assert(K % 64 == 0)
        if WARPS == 1:
            word_layout: tl.constexpr = tle.gpu.SlicedEncoding(
                1, tle.gpu.BlockEncoding([1, 4], [32, 1], [1, 1], [1, 0]),
            )
        else:
            word_layout: tl.constexpr = tle.gpu.SlicedEncoding(
                1, tle.gpu.BlockEncoding([1, 1], [8, 4], [WARPS, 1], [1, 0]),
            )
        atom = tle.gpu.set_layout(tl.arange(0, GROUP_TILE // 4), word_layout)
        words = tl.sum((bits.to(tl.uint32) << (group % 4 * 8)).reshape(GROUP_TILE // 4, 4), 1)
        offset = nvfp4_scale_offset(row, 4 * atom, K // 16, S_ROWS) // 4
        tl.store(S.to(tl.pointer_type(tl.uint32)) + offset, words, atom < K // 64)
    else:
        tl.store(S + nvfp4_scale_offset(row, group, K // 16, S_ROWS), bits, group < K // 16)


@triton.jit
def store_quantized_row_5d(
    value, Q, S, row, group, K: tl.constexpr, S_ROWS: tl.constexpr,
    GLOBAL_SCALE: tl.constexpr, WARPS: tl.constexpr, GROUP_TILE: tl.constexpr,
    PACK_SCALES: tl.constexpr = False,
):
    packed, bits = nvfp4_quantize_group(value, 1.0 / GLOBAL_SCALE)
    q_layout: tl.constexpr = tle.gpu.BlockEncoding(
        [4 if PACK_SCALES and WARPS == 1 else 1, 8], [32, 1], [WARPS, 1], [1, 0],
    )
    qg = tle.gpu.set_layout(tl.arange(0, GROUP_TILE), tle.gpu.SlicedEncoding(1, q_layout))
    qp = tle.gpu.set_layout(tl.arange(0, 8), tle.gpu.SlicedEncoding(0, q_layout))
    tl.store(Q + row * (K // 2) + qg[:, None] * 8 + qp[None, :], packed, qg[:, None] < K // 16)
    store_row_scales_5d(S, row, group, bits, K, S_ROWS, WARPS, GROUP_TILE, PACK_SCALES)


@triton.jit
def nvfp4_quantize_5d_static(
    X, Q, S, M: tl.constexpr, K: tl.constexpr, S_ROWS: tl.constexpr, GLOBAL_SCALE: tl.constexpr,
    WARPS: tl.constexpr, TASK=None, TASKS: tl.constexpr = 0, ROWS_PER_TASK: tl.constexpr = 1,
    PDL: tl.constexpr = False, PACK_SCALES: tl.constexpr = False,
):
    """Static-scale row-wise BF16->NVFP4-5D activation quantization."""
    if PDL:
        pdl.wait()
        pdl.launch_dependents()
    task = tl.program_id(0) if TASK is None else TASK
    padded: tl.constexpr = triton.cdiv(M, S_ROWS) * S_ROWS if S_ROWS else M
    tasks: tl.constexpr = TASKS or triton.cdiv(padded, ROWS_PER_TASK)
    groups: tl.constexpr = triton.next_power_of_2(K) // 16
    layout: tl.constexpr = row_group_layout(WARPS, PACK_SCALES)
    group = tle.gpu.set_layout(tl.arange(0, groups), tle.gpu.SlicedEncoding(1, layout))
    lane = tle.gpu.set_layout(tl.arange(0, 16), tle.gpu.SlicedEncoding(0, layout))
    if TASKS and triton.cdiv(padded, ROWS_PER_TASK) > TASKS:
        for row in tl.range(task, padded, tasks, num_stages=1):
            if not S_ROWS or M % S_ROWS == 0 or row < M:
                val = tl.load(
                    X + row * K + group[:, None] * 16 + lane[None, :], group[:, None] < K // 16, 0,
                ).to(tl.float32)
                store_quantized_row_5d(val, Q, S, row, group, K, S_ROWS, GLOBAL_SCALE, WARPS, groups, PACK_SCALES)
            else:
                store_row_scales_5d(S, row, group, (group * 0).to(tl.uint8), K, S_ROWS, WARPS, groups, PACK_SCALES)
    else:
        for index in tl.static_range(ROWS_PER_TASK):
            row = task * ROWS_PER_TASK + index
            if row < padded or padded % ROWS_PER_TASK == 0:
                if not S_ROWS or M % S_ROWS == 0 or row < M:
                    val = tl.load(
                        X + row * K + group[:, None] * 16 + lane[None, :], group[:, None] < K // 16, 0,
                    ).to(tl.float32)
                    store_quantized_row_5d(val, Q, S, row, group, K, S_ROWS, GLOBAL_SCALE, WARPS, groups, PACK_SCALES)
                else:
                    store_row_scales_5d(S, row, group, (group * 0).to(tl.uint8), K, S_ROWS, WARPS, groups, PACK_SCALES)


@triton.jit
def _norm_row(
    X, Q, S, weight, bias, row, col, group, M: tl.constexpr, K: tl.constexpr,
    S_ROWS: tl.constexpr, GLOBAL_SCALE: tl.constexpr, MODE: tl.constexpr,
    EPSILON: tl.constexpr, WEIGHT_OFFSET: tl.constexpr,
    ROUND_BEFORE_WEIGHT: tl.constexpr, ROUND_BEFORE_BIAS: tl.constexpr,
    WARPS: tl.constexpr, GROUP_TILE: tl.constexpr, PACK_SCALES: tl.constexpr,
):
    if M % S_ROWS == 0 or row < M:
        value = tl.load(X + row * K + col, col < K, 0).to(tl.float32)
        if MODE == "layer":
            mean = tl.sum(tl.sum(value, 1), 0) / K
            value = tl.where(col < K, value - mean, 0.0)
        total = tl.sum(tl.sum(value * value, 1), 0)
        value *= tl.rsqrt(total / K + EPSILON)
        if ROUND_BEFORE_WEIGHT:
            value = value.to(tl.bfloat16).to(tl.float32)
        if weight is not None:
            value *= weight
        if bias is not None:
            if ROUND_BEFORE_BIAS:
                value = value.to(tl.bfloat16).to(tl.float32)
            value += bias
        value = value.to(tl.bfloat16)
        if S is None:
            tl.store(Q + row * K + col, value, col < K)
        else:
            store_quantized_row_5d(
                value.to(tl.float32), Q, S, row, group, K, S_ROWS, GLOBAL_SCALE, WARPS, GROUP_TILE, PACK_SCALES,
            )
    elif S is not None:
        store_row_scales_5d(S, row, group, (group * 0).to(tl.uint8), K, S_ROWS, WARPS, GROUP_TILE, PACK_SCALES)


@triton.jit
def row_normalize_nvfp4_5d(
    X, Q, S, WEIGHT, BIAS, M: tl.constexpr, K: tl.constexpr,
    S_ROWS: tl.constexpr, GLOBAL_SCALE: tl.constexpr, MODE: tl.constexpr,
    EPSILON: tl.constexpr, WEIGHT_OFFSET: tl.constexpr,
    ROUND_BEFORE_WEIGHT: tl.constexpr, ROUND_BEFORE_BIAS: tl.constexpr,
    WARPS: tl.constexpr = 4, TASK=None, TASKS: tl.constexpr = 0,
    ROWS_PER_TASK: tl.constexpr = 1, PDL: tl.constexpr = False,
    PACK_SCALES: tl.constexpr = False, PDL_RELEASE: tl.constexpr = True,
):
    """Fused LayerNorm / RMSNorm -> direct NVFP4-5D activation quantization."""
    task = tl.program_id(0) if TASK is None else TASK
    padded: tl.constexpr = triton.cdiv(M, S_ROWS) * S_ROWS
    tasks: tl.constexpr = TASKS or triton.cdiv(padded, ROWS_PER_TASK)
    group_tile: tl.constexpr = triton.next_power_of_2(K) // 16
    layout: tl.constexpr = row_group_layout(WARPS, PACK_SCALES)
    group = tle.gpu.set_layout(tl.arange(0, group_tile), tle.gpu.SlicedEncoding(1, layout))
    lane = tle.gpu.set_layout(tl.arange(0, 16), tle.gpu.SlicedEncoding(0, layout))
    col = group[:, None] * 16 + lane[None, :]
    if PDL:
        pdl.wait()
    weight = tl.load(WEIGHT + col, col < K, 0).to(tl.float32) + WEIGHT_OFFSET if WEIGHT is not None else None
    bias = tl.load(BIAS + col, col < K, 0).to(tl.float32) if BIAS is not None else None
    if TASKS and triton.cdiv(padded, ROWS_PER_TASK) > TASKS:
        for row in tl.range(task, padded, tasks, num_stages=1):
            _norm_row(
                X, Q, S, weight, bias, row, col, group, M, K, S_ROWS, GLOBAL_SCALE, MODE,
                EPSILON, WEIGHT_OFFSET, ROUND_BEFORE_WEIGHT, ROUND_BEFORE_BIAS, WARPS, group_tile, PACK_SCALES,
            )
    else:
        for index in tl.static_range(ROWS_PER_TASK):
            row = task * ROWS_PER_TASK + index
            if row < padded or padded % ROWS_PER_TASK == 0:
                _norm_row(
                    X, Q, S, weight, bias, row, col, group, M, K, S_ROWS, GLOBAL_SCALE, MODE,
                    EPSILON, WEIGHT_OFFSET, ROUND_BEFORE_WEIGHT, ROUND_BEFORE_BIAS, WARPS, group_tile, PACK_SCALES,
                )
    if PDL and PDL_RELEASE:
        pdl.launch_dependents()


@triton.jit
def splitk_reduce_residual_norm_nvfp4(
    PARTIAL, AG, BG, RESIDUAL, RES_OUT, WEIGHT, Q, S,
    M: tl.constexpr, N: tl.constexpr, SPLIT_K: tl.constexpr, S_ROWS: tl.constexpr,
    TASK=None, EPSILON: tl.constexpr = 1e-6, WEIGHT_OFFSET: tl.constexpr = 1.0,
    ROWS_PER_TASK: tl.constexpr = 1, BIAS=None, WARPS: tl.constexpr = 4,
    PDL: tl.constexpr = False, MODE: tl.constexpr = _RMS_MODE,
    PROJECTION_BIAS=None, ROUND_BEFORE_BIAS: tl.constexpr = False,
    UNSCALED_PARTIALS: tl.constexpr = False,
):
    """Fused Split-K partial reduction + residual add + RMSNorm/LayerNorm -> NVFP4-5D."""
    tl.static_assert(MODE == "rms" or MODE == "layer")
    task = tl.program_id(0) if TASK is None else TASK
    groups: tl.constexpr = triton.next_power_of_2(N) // 16
    layout: tl.constexpr = row_group_layout(WARPS, True)
    group = tle.gpu.set_layout(tl.arange(0, groups), tle.gpu.SlicedEncoding(1, layout))
    lane = tle.gpu.set_layout(tl.arange(0, 16), tle.gpu.SlicedEncoding(0, layout))
    col = group[:, None] * 16 + lane[None, :]
    if PDL:
        pdl.launch_dependents()
        pdl.wait()
    if PARTIAL.dtype.element_ty == tl.float32 or UNSCALED_PARTIALS:
        alpha = nvfp4_alpha(tl.load(AG), tl.load(BG), True)
    weight = (
        tl.load(WEIGHT + col, col < N, 0).to(tl.float32) + (WEIGHT_OFFSET if MODE == "rms" else 0.0)
        if WEIGHT is not None
        else None
    )
    bias = tl.load(BIAS + col, col < N, 0).to(tl.float32) if BIAS is not None else None
    proj_bias = tl.load(PROJECTION_BIAS + col, col < N, 0).to(tl.float32) if PROJECTION_BIAS is not None else None
    padded: tl.constexpr = triton.cdiv(M, S_ROWS) * S_ROWS if S_ROWS else M
    for index in tl.static_range(ROWS_PER_TASK):
        row = task * ROWS_PER_TASK + index
        if M % ROWS_PER_TASK == 0 and padded == M or row < M:
            offset = row * N + col
            residual = tl.load(RESIDUAL + offset, col < N, 0).to(tl.float32)
            value = tl.load(PARTIAL + offset, col < N, 0).to(tl.float32)
            for part in tl.static_range(1, SPLIT_K):
                value += tl.load(PARTIAL + part * M * N + offset, col < N, 0).to(tl.float32)
            if PARTIAL.dtype.element_ty == tl.float32 or UNSCALED_PARTIALS:
                value *= alpha
            if proj_bias is not None:
                value += proj_bias
            if MODE == "rms" and bias is not None:
                value += bias
            value += residual
            rounded = value.to(tl.bfloat16)
            if RES_OUT is not None:
                tl.store(RES_OUT + offset, rounded, col < N)
            if weight is not None:
                norm_in = rounded.to(tl.float32)
                if MODE == "layer":
                    mean = tl.sum(tl.sum(norm_in, 1), 0) / N
                    norm_in = tl.where(col < N, norm_in - mean, 0.0)
                total = tl.sum(tl.sum(norm_in * norm_in, 1), 0)
                norm = norm_in * tl.rsqrt(total / N + EPSILON) * weight
                if MODE == "layer" and bias is not None:
                    if ROUND_BEFORE_BIAS:
                        norm = norm.to(tl.bfloat16).to(tl.float32)
                    norm += bias
                norm = norm.to(tl.bfloat16)
                if S is None:
                    tl.store(Q + row * N + col, norm, col < N)
                else:
                    store_quantized_row_5d(norm.to(tl.float32), Q, S, row, group, N, S_ROWS, 1.0, WARPS, groups, True)
        elif S is not None and row < padded:
            if PDL:
                pdl.launch_dependents()
                pdl.wait()
            store_row_scales_5d(S, row, group, (group * 0).to(tl.uint8), N, S_ROWS, WARPS, groups, True)
