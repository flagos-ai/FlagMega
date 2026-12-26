# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hopper GDN preparation, state update, and normalization for IQ4_XS decode."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra import libdevice

from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import (
    _prep_dot_k128 as _prep_dot_k128,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import (
    _prep_fetch_k128 as _prep_fetch_k128,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import (
    _prep_fold_pair as _prep_fold_pair,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import _prep_load4 as _prep_load4
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import (
    _prep_weight_pair as _prep_weight_pair,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import (
    _prep_weight_pair_aligned as _prep_weight_pair_aligned,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import (
    _prep_write_gate as _prep_write_gate,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import (
    _prepare_gates_v5 as _prepare_gates_v5,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import (
    _prepare_qk_v5 as _prepare_qk_v5,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import _qk_exchange as _qk_exchange
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import _qk_shuffle as _qk_shuffle
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import (
    _quantize_prep_v5 as _quantize_prep_v5,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import _sm90_load4 as _sm90_load4
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import (
    _sm90_load_nc as _sm90_load_nc,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import (
    normalized_qk_v5 as normalized_qk_v5,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import prep_v5 as prep_v5
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_preparation import (
    whole_head_sm90_prep_v5 as whole_head_sm90_prep_v5,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_projection import _ordered_sum as _ordered_sum
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_projection import (
    _prepare_gates as _prepare_gates,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_projection import _prepare_qk as _prepare_qk
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_projection import (
    _projection_partials as _projection_partials,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_projection import core_v4 as core_v4
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_projection import norm_v4 as norm_v4
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_projection import prep_v4 as prep_v4
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_projection import (
    whole_head_sm90_core_v4 as whole_head_sm90_core_v4,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_projection import (
    whole_head_sm90_norm_v4 as whole_head_sm90_norm_v4,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_phased_projection import (
    whole_head_sm90_prep_v4 as whole_head_sm90_prep_v4,
)


@triton.jit
def _sm90_row_layout(task, GRID: tl.constexpr, WARPS: tl.constexpr, VALUE_HEADS: tl.constexpr, VALUE_DIM: tl.constexpr):
    ROWS: tl.constexpr = (VALUE_HEADS * VALUE_DIM) // GRID
    ROWS_PER_WARP: tl.constexpr = ROWS // WARPS
    tl.static_assert(ROWS % WARPS == 0)
    tl.static_assert(ROWS_PER_WARP == 1 or ROWS_PER_WARP == 2 or ROWS_PER_WARP == 4)
    layout: tl.constexpr = tle.gpu.BlockEncoding([ROWS_PER_WARP, 1], [1, 32], [WARPS, 1], [1, 0])
    rows = task.to(tl.int32) * ROWS + tle.gpu.set_layout(
        tl.arange(0, ROWS), tle.gpu.SlicedEncoding(1, layout))
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))
    return rows, lane

@triton.jit
def whole_head_sm90_state_load_v5(state, task, GRID: tl.constexpr, WARPS: tl.constexpr,
                                 LOAD_MODIFIER: tl.constexpr, KEY_DIM: tl.constexpr = 128,
                                 VALUE_HEADS: tl.constexpr = 32, VALUE_DIM: tl.constexpr = 128):
    if KEY_DIM != 128:
        return state, ()

    rows, lane = _sm90_row_layout(task, GRID, WARPS, VALUE_HEADS, VALUE_DIM)
    # The ABI validates full-state slabs and the lane owns four contiguous keys.
    state_ptr = state + rows[:, None] * 128 + lane[None, :] * 4
    return state_ptr, _sm90_load4(state_ptr, LOAD_MODIFIER)

@triton.jit
def whole_head_sm90_core_v5(qkv, qk_norm_scratch, gate_scratch, core_scratch, state_ptr,
                           previous, task, GRID: tl.constexpr, WARPS: tl.constexpr,
                           STORE_MODIFIER: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048, GROUPED: tl.constexpr = False):
    if KEY_DIM != 128:
        whole_head_sm90_core_v4(qkv, qk_norm_scratch, gate_scratch, state_ptr,
                                core_scratch, task, GRID, WARPS, "",
                                KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM, PROJ_K)
    else:
        rows, lane = _sm90_row_layout(task, GRID, WARPS, VALUE_HEADS, VALUE_DIM)
        head = task.to(tl.int32) // (GRID // VALUE_HEADS)
        key_head = head // (VALUE_HEADS // KEY_HEADS) if GROUPED else head % KEY_HEADS
        query_ptr = qk_norm_scratch + key_head * KEY_DIM + lane * 4
        q0, q1, q2, q3 = _sm90_load4(query_ptr, ".nc")
        k0, k1, k2, k3 = _sm90_load4(query_ptr + KEY_HEADS * KEY_DIM, ".nc")
        beta = _sm90_load_nc(gate_scratch + head)
        decay = _sm90_load_nc(gate_scratch + VALUE_HEADS + head)
        value = _sm90_load_nc(qkv + 2 * KEY_HEADS * KEY_DIM + rows)
        p0, p1, p2, p3 = previous
        s0, s1, s2, s3 = p0 * decay, p1 * decay, p2 * decay, p3 * decay
        k0, k1, k2, k3 = k0[None, :], k1[None, :], k2[None, :], k3[None, :]
        # Preserve v4's left-to-right register sum before the warp reduction.
        prediction = tl.sum(((s0 * k0 + s1 * k1) + s2 * k2) + s3 * k3, 1)
        delta = ((value - prediction) * beta)[:, None]
        u0, u1, u2, u3 = s0 + delta * k0, s1 + delta * k1, s2 + delta * k2, s3 + delta * k3
        tl.inline_asm_elementwise(
            "st.global" + STORE_MODIFIER + ".v4.f32 [$1], {$2, $3, $4, $5};",
            constraints="=r,l,f,f,f,f", args=[state_ptr.to(tl.uint64), u0, u1, u2, u3],
            dtype=tl.int32, is_pure=False, pack=1,
        )
        output = tl.sum(((u0 * q0[None, :] + u1 * q1[None, :]) + u2 * q2[None, :])
                        + u3 * q3[None, :], 1)
        tl.store(core_scratch + rows, output)

@triton.jit(do_not_specialize=["layer", "record"])
def core_v5(state, layer, workspace, offsets, record, GRID: tl.constexpr, WARPS: tl.constexpr,
            LOAD_MODIFIER: tl.constexpr, STORE_MODIFIER: tl.constexpr,
            QKV_OFFSET: tl.constexpr = 0, QK_OFFSET: tl.constexpr = 8192,
            GATE_OFFSET: tl.constexpr = 12288, CORE_OFFSET: tl.constexpr = 12352):
    task = tl.program_id(0)
    ptr, previous = whole_head_sm90_state_load_v5(
        state + layer.to(tl.int64) * 524288, task, GRID, WARPS, LOAD_MODIFIER)
    byte_offset = tl.load(offsets + record)
    base = (workspace.to(tl.pointer_type(tl.uint8)) + byte_offset).to(tl.pointer_type(tl.float32))
    whole_head_sm90_core_v5(base + QKV_OFFSET, base + QK_OFFSET,
                            base + GATE_OFFSET, base + CORE_OFFSET,
                            ptr, previous, task, GRID, WARPS, STORE_MODIFIER)

@triton.jit
def _sm90_sigmoid_v5(value):
    return tl.inline_asm_elementwise(
        """{
        .reg .f32 t, e, d;
        mul.rn.f32 t, $1, -1.4426950408889634;
        ex2.approx.ftz.f32 e, t;
        add.rn.f32 d, e, 1.0;
        div.full.f32 $0, 1.0, d;
        }""",
        "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )

@triton.jit
def _store_norm_q8(result, task, lane, r0, r1, r2, r3, WIDTH: tl.constexpr):
    maximum = tl.maximum(tl.maximum(tl.abs(r0), tl.abs(r1)), tl.maximum(tl.abs(r2), tl.abs(r3)))
    # Eight lanes hold the 32 consecutive values of one quantization group.
    for offset in tl.static_range(3):
        peer = tl.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;",
            "=f,f,r", [maximum, 1 << offset], tl.float32, is_pure=True, pack=1,
        )
        maximum = tl.maximum(maximum, peer)
    scale = maximum * (1.0 / 127.0)
    divisor = tl.where(scale > 0.0, scale, 1.0)
    q0 = libdevice.round(r0 / divisor).to(tl.int8).to(tl.uint8).to(tl.uint32)
    q1 = libdevice.round(r1 / divisor).to(tl.int8).to(tl.uint8).to(tl.uint32)
    q2 = libdevice.round(r2 / divisor).to(tl.int8).to(tl.uint8).to(tl.uint32)
    q3 = libdevice.round(r3 / divisor).to(tl.int8).to(tl.uint8).to(tl.uint32)
    codes = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24)
    tl.store(result.to(tl.pointer_type(tl.uint32)) + task * 32 + lane // 4, codes)
    scales = (result + WIDTH).to(tl.pointer_type(tl.float32))
    tl.store(scales + task * 4 + lane // 32, scale.to(tl.float16).to(tl.float32), lane % 32 == 0)

@triton.jit
def whole_head_sm90_norm_v5(core_scratch, z, norm_weight, result, task, EPS: tl.constexpr,
                           GRID: tl.constexpr, WARPS: tl.constexpr,
                           CORE_MODIFIER: tl.constexpr = "", Z_MODIFIER: tl.constexpr = "",
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048, Q8_1: tl.constexpr = False):
    if VALUE_DIM != 128:
        tl.static_assert(not Q8_1)
        whole_head_sm90_norm_v4(core_scratch, z, norm_weight, result, task, EPS, GRID, WARPS,
                                KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM, PROJ_K)
    else:
        tl.static_assert(GRID == VALUE_HEADS and WARPS == 1)
        layout: tl.constexpr = tle.gpu.BlockEncoding([1], [32], [1], [0])
        lane = tle.gpu.set_layout(tl.arange(0, 32), layout) * 4
        idx = task * 128 + lane
        c0, c1, c2, c3 = _sm90_load4(core_scratch + idx, CORE_MODIFIER)
        w0, w1, w2, w3 = _sm90_load4(norm_weight + lane, ".nc")
        z0, z1, z2, z3 = _sm90_load4(z + idx, Z_MODIFIER)
        rms = tl.rsqrt(tl.sum(((c0 * c0 + c1 * c1) + c2 * c2) + c3 * c3, 0) * (1.0 / 128.0) + EPS)
        r0 = c0 * rms * w0 * _sm90_sigmoid_v5(z0)
        r1 = c1 * rms * w1 * _sm90_sigmoid_v5(z1)
        r2 = c2 * rms * w2 * _sm90_sigmoid_v5(z2)
        r3 = c3 * rms * w3 * _sm90_sigmoid_v5(z3)
        if Q8_1:
            _store_norm_q8(result, task, lane, r0, r1, r2, r3, VALUE_HEADS * VALUE_DIM)
        else:
            tl.inline_asm_elementwise(
                "st.global.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0;",
                "=r,l,f,f,f,f", [(result + idx).to(tl.uint64), r0, r1, r2, r3],
                dtype=tl.int32, is_pure=False, pack=1,
            )

@triton.jit
def norm_v5(core_scratch, z, norm_weight, result, EPS: tl.constexpr, GRID: tl.constexpr, WARPS: tl.constexpr,
            CORE_MODIFIER: tl.constexpr = "", Z_MODIFIER: tl.constexpr = ""):
    whole_head_sm90_norm_v5(core_scratch, z, norm_weight, result, tl.program_id(0), EPS, GRID, WARPS,
                            CORE_MODIFIER, Z_MODIFIER)
