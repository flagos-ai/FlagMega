# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Direct-register Hopper recurrence for packed-weight decode."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_head_operations import (
    _decode_projection_chunk as _decode_projection_chunk,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_head_operations import (
    _flagmega_iq4_xs_packets as _flagmega_iq4_xs_packets,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_head_operations import _gates as _gates
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_head_operations import _gates_ordered as _gates_ordered
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_head_operations import _normalize_qk as _normalize_qk
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_head_operations import (
    _normalize_qk_exact as _normalize_qk_exact,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_head_operations import (
    _project_groups as _project_groups,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_head_operations import _recur as _recur


@triton.jit
def whole_head_sm90_direct32(qkv, z, projection, b, a, a_log, bias, norm, state, result,
                             head, QK_EPS: tl.constexpr, EPS: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048):
    first = head * VALUE_DIM
    rows, values = _recur(
        qkv,
        projection,
        b,
        a,
        a_log,
        bias,
        state,
        head,
        first,
        VALUE_DIM,
        8,
        QK_EPS,
        False,
        KEY_HEADS,
        VALUE_HEADS,
        KEY_DIM,
        VALUE_DIM,
        PROJ_K,
    )
    inv_rms = tl.rsqrt(tl.sum(values * values, 0) / VALUE_DIM + EPS)
    offsets = first + rows
    tl.store(result + offsets, values * inv_rms * tl.load(norm + rows) * tl.sigmoid(tl.load(z + offsets)))

@triton.jit
def whole_head_sm90_direct128(qkv, z, projection, b, a, a_log, bias, norm, state, result,
                              core, partial_ss, arrival, task, QK_EPS: tl.constexpr, EPS: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048):
    SLICES: tl.constexpr = VALUE_DIM // 32
    head = task // SLICES
    first = task * 32
    rows, values = _recur(
        qkv,
        projection,
        b,
        a,
        a_log,
        bias,
        state,
        head,
        first,
        32,
        4,
        QK_EPS,
        False,
        KEY_HEADS,
        VALUE_HEADS,
        KEY_DIM,
        VALUE_DIM,
        PROJ_K,
    )
    tl.store(core + first + rows, values)
    ss = tl.sum(values * values, 0)
    tl.store(partial_ss + task, ss)

    # Publish all scratch stores before the scalar arrival. Stream order
    # protects the reset from the following invocation.
    tl.debug_barrier()
    old = tl.atomic_add(arrival + head, 1, sem="acq_rel", scope="gpu")
    if old == SLICES - 1:
        tl.store(arrival + head, 0)
        slices = tl.arange(0, SLICES)
        ss = tl.sum(tl.load(partial_ss + head * SLICES + slices, cache_modifier=".cg"), 0)
        inv_rms = tl.rsqrt(ss / VALUE_DIM + EPS)
        columns = tl.arange(0, VALUE_DIM)
        offsets = head * VALUE_DIM + columns
        full_values = tl.load(core + offsets, cache_modifier=".cg")
        tl.store(result + offsets, full_values * inv_rms * tl.load(norm + columns) * tl.sigmoid(tl.load(z + offsets)))

@triton.jit
def direct32(qkv, z, projection, b, a, a_log, bias, norm, state, result,
             QK_EPS: tl.constexpr, EPS: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048):
    whole_head_sm90_direct32(qkv, z, projection, b, a, a_log, bias, norm, state, result,
                             tl.program_id(0), QK_EPS, EPS, KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM, PROJ_K)

@triton.jit
def direct128(qkv, z, projection, b, a, a_log, bias, norm, state, result,
              core, partial_ss, arrival, QK_EPS: tl.constexpr, EPS: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048):
    whole_head_sm90_direct128(
        qkv,
        z,
        projection,
        b,
        a,
        a_log,
        bias,
        norm,
        state,
        result,
        core,
        partial_ss,
        arrival,
        tl.program_id(0),
        QK_EPS,
        EPS,
        KEY_HEADS,
        VALUE_HEADS,
        KEY_DIM,
        VALUE_DIM,
        PROJ_K,
    )

@triton.jit
def _finish_head(core, partial_ss, arrival, norm, z, result, head,
                 SLICES: tl.constexpr, WARPS: tl.constexpr, EPS: tl.constexpr):
    # All threads publish their stores before the CTA's leader arrives.
    tl.inline_asm_elementwise("fence.acq_rel.gpu; mov.u32 $0, 0;", "=r", [],
                             dtype=tl.int32, is_pure=False, pack=1)
    if WARPS > 1:
        tl.debug_barrier()

    # Explicit lane ownership avoids a CTA-wide broadcast of the atomic
    # result. The warp barrier propagates the leader's acquire to the
    # lanes that load the completed head. Each lane writes one float4.
    tl.inline_asm_elementwise(
        """{
        .reg .pred active, leader, last, valid;
        .reg .u32 tid, lane, old, i, byte_offset, count;
        .reg .u64 ptr, addr;
        .reg .f32 ss, t, rms, c<4>, n<4>, z<4>;
        mov.u32 tid, %tid.x;
        mov.u32 lane, %laneid;
        setp.lt.u32 active, tid, 32;
        @!active bra FINISH;
        setp.eq.u32 leader, lane, 0;
        mov.u32 old, 0;
        @leader atom.global.gpu.acq_rel.add.u32 old, [$3], 1;
        shfl.sync.idx.b32 old, old, 0, 31, -1;
        setp.eq.u32 last, old, $7;
        @!last bra FINISH;
        @leader st.global.u32 [$3], 0;
        bar.warp.sync -1;
        fence.acq_rel.gpu;
        mov.f32 ss, 0f00000000;
        mov.u32 i, lane;
        mul.wide.u32 ptr, i, 4;
        add.u64 addr, $2, ptr;
        setp.lt.u32 valid, i, $8;
        @valid ld.global.cg.f32 ss, [addr];
        add.u32 i, i, 32;
        add.u64 addr, addr, 128;
        setp.lt.u32 valid, i, $8;
        mov.f32 t, 0f00000000;
        @valid ld.global.cg.f32 t, [addr];
        add.rn.f32 ss, ss, t;
        shfl.sync.bfly.b32 t, ss, 16, 31, -1;
        add.rn.f32 ss, ss, t;
        shfl.sync.bfly.b32 t, ss, 8, 31, -1;
        add.rn.f32 ss, ss, t;
        shfl.sync.bfly.b32 t, ss, 4, 31, -1;
        add.rn.f32 ss, ss, t;
        shfl.sync.bfly.b32 t, ss, 2, 31, -1;
        add.rn.f32 ss, ss, t;
        shfl.sync.bfly.b32 t, ss, 1, 31, -1;
        add.rn.f32 ss, ss, t;
        mul.rn.f32 ss, ss, 0f3c000000;
        add.rn.f32 ss, ss, $9;
        rsqrt.approx.ftz.f32 rms, ss;
        mul.wide.u32 ptr, lane, 16;
        add.u64 addr, $1, ptr;
        ld.global.cg.v4.b32 {c0,c1,c2,c3}, [addr];
        add.u64 addr, $4, ptr;
        ld.global.v4.b32 {n0,n1,n2,n3}, [addr];
        add.u64 addr, $5, ptr;
        ld.global.v4.b32 {z0,z1,z2,z3}, [addr];
        """ + _EPILOGUE_PTX + """
        add.u64 addr, $6, ptr;
        st.global.v4.b32 [addr], {c0,c1,c2,c3};
        FINISH:
        mov.u32 $0, 0;
        }""",
        constraints="=r,l,l,l,l,l,l,r,r,f",
        args=[(core + head * 128).to(tl.uint64), (partial_ss + head * SLICES * WARPS).to(tl.uint64),
              (arrival + head).to(tl.uint64), norm.to(tl.uint64),
              (z + head * 128).to(tl.uint64), (result + head * 128).to(tl.uint64),
              SLICES - 1, SLICES * WARPS, EPS],
        dtype=tl.int32, is_pure=False, pack=1,
    )

_EPILOGUE_PTX = tl.constexpr("""
""" + "".join(
    f"""
        mul.rn.f32 z{i}, z{i}, 0fbfb8aa3b;
        ex2.approx.ftz.f32 z{i}, z{i};
        add.rn.f32 z{i}, z{i}, 0f3f800000;
        div.full.f32 z{i}, 0f3f800000, z{i};
        mul.rn.f32 c{i}, c{i}, rms;
        mul.rn.f32 c{i}, c{i}, n{i};
        mul.rn.f32 c{i}, c{i}, z{i};
    """ for i in range(4)
))

@triton.jit
def _finish_head_generic(core, partial_ss, arrival, norm, z, result, head,
                         SLICES: tl.constexpr, WARPS: tl.constexpr, EPS: tl.constexpr,
                         VALUE_DIM: tl.constexpr):
    tl.debug_barrier()
    old = tl.atomic_add(arrival + head, 1, sem="acq_rel", scope="gpu")
    if old == SLICES - 1:
        parts = tl.arange(0, SLICES * WARPS)
        ss = tl.sum(tl.load(partial_ss + head * (SLICES * WARPS) + parts, cache_modifier=".cg"), 0)
        inv_rms = tl.rsqrt(ss / VALUE_DIM + EPS)
        columns = tl.arange(0, VALUE_DIM)
        offsets = head * VALUE_DIM + columns
        values = tl.load(core + offsets, cache_modifier=".cg")
        tl.store(result + offsets, values * inv_rms * tl.load(norm + columns) * tl.sigmoid(tl.load(z + offsets)))
        tl.store(arrival + head, 0)

@triton.jit
def whole_head_sm90_direct_v3(qkv, z, projection, b, a, a_log, bias, norm, state, result,
                              core, partial_ss, arrival, task, QK_EPS: tl.constexpr, EPS: tl.constexpr,
                              GRID: tl.constexpr, WARPS: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048):
    ROWS: tl.constexpr = (VALUE_HEADS * VALUE_DIM) // GRID
    SLICES: tl.constexpr = GRID // VALUE_HEADS
    head = task // SLICES
    first = task * ROWS
    rows, values = _recur(qkv, projection, b, a, a_log, bias, state, head, first,
                           ROWS, WARPS, QK_EPS, True, KEY_HEADS, VALUE_HEADS, KEY_DIM, VALUE_DIM, PROJ_K)
    tl.store(core + first + rows, values)

    if WARPS == 1:
        tl.store(partial_ss + task, tl.sum(values * values, 0))
    else:
        partial_layout: tl.constexpr = tle.gpu.SlicedEncoding(2, tle.gpu.BlockEncoding(
            [1, ROWS // WARPS, 4], [1, 1, 32], [WARPS, 1, 1], [2, 1, 0]))
        squared = tle.gpu.set_layout((values * values).reshape(WARPS, ROWS // WARPS), partial_layout)
        warp_ss = tl.sum(squared, 1)
        warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, partial_layout))
        tl.store(partial_ss + task * WARPS + warp, warp_ss)
    if VALUE_DIM == 128:
        _finish_head(core, partial_ss, arrival, norm, z, result, head, SLICES, WARPS, EPS)
    else:
        _finish_head_generic(core, partial_ss, arrival, norm, z, result, head, SLICES, WARPS, EPS, VALUE_DIM)

@triton.jit
def direct_v3(qkv, z, projection, b, a, a_log, bias, norm, state, result,
              core, partial_ss, arrival, QK_EPS: tl.constexpr, EPS: tl.constexpr,
              GRID: tl.constexpr, WARPS: tl.constexpr,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048):
    whole_head_sm90_direct_v3(
        qkv,
        z,
        projection,
        b,
        a,
        a_log,
        bias,
        norm,
        state,
        result,
        core,
        partial_ss,
        arrival,
        tl.program_id(0),
        QK_EPS,
        EPS,
        GRID,
        WARPS,
        KEY_HEADS,
        VALUE_HEADS,
        KEY_DIM,
        VALUE_DIM,
        PROJ_K,
    )
