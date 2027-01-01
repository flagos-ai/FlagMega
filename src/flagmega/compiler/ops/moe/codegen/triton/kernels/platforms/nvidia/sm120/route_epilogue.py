# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 routed NVFP4 MoE output epilogues shared by prefill and decode."""

import triton
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl


@triton.jit
def _add_moe_residual(acc, residual, residual_stride, tok, col, valid, OUT_DTYPE: tl.constexpr):
    result = acc.to(OUT_DTYPE)
    if residual is not None:
        skip = tl.load(residual + tok.to(tl.int64) * residual_stride + col, valid, 0).to(tl.float32)
        result = (result.to(tl.float32) + skip).to(OUT_DTYPE)
    return result


@triton.jit
def _shared_coefficient(shared_gate, gate_in, tok, gate_stride, x_stride,
                        WIDTH: tl.constexpr, PROJECT_GATE: tl.constexpr):
    if PROJECT_GATE:
        col = tl.arange(0, triton.next_power_of_2(WIDTH))
        x = tl.load(gate_in + tok.to(tl.int64) * x_stride + col, col < WIDTH, 0).to(tl.float32)
        w = tl.load(shared_gate + col, col < WIDTH, 0).to(tl.float32)
        sg = tl.sum(x * w, 0).to(tl.bfloat16).to(tl.float32)
    else:
        sg = tl.load(shared_gate + tok.to(tl.int64) * gate_stride).to(tl.float32)
    return tl.sigmoid(sg)


@triton.jit
def finalize_routes_fp32(
    Accum, Output, tokens, out_stride,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr, OUT_DTYPE: tl.constexpr,
    SharedOut=None, SharedGate=None, shared_stride=0, shared_gate_stride=1,
    HAS_SHARED: tl.constexpr = False, INV_SCALE: tl.constexpr = 1.0 / 65536.0,
    Residual=None, residual_stride=0, GateInput=None, x_stride=0, PROJECT_GATE: tl.constexpr = False,
):
    """Dequantize int32 fixed-point routed sum and fuse optional gated shared expert."""
    tiles_n: tl.constexpr = triton.cdiv(WIDTH, BLOCK)
    total = tokens * tiles_n
    lane = tl.arange(0, BLOCK)
    for task in tl.range(tl.program_id(0), total, tl.num_programs(0)):
        tok = task // tiles_n
        col = (task % tiles_n) * BLOCK + lane
        valid = col < WIDTH
        acc = tl.load(Accum + tok.to(tl.int64) * WIDTH + col, valid, 0).to(tl.float32) * INV_SCALE
        if HAS_SHARED:
            coefficient = _shared_coefficient(
                SharedGate, GateInput, tok, shared_gate_stride, x_stride, WIDTH, PROJECT_GATE,
            )
            so = tl.load(SharedOut + tok.to(tl.int64) * shared_stride + col, valid, 0.0).to(tl.float32)
            acc += so * coefficient
        result = _add_moe_residual(acc, Residual, residual_stride, tok, col, valid, OUT_DTYPE)
        tl.store(Output + tok.to(tl.int64) * out_stride + col, result, valid)


@triton.jit
def combine_routes_fp32(
    Parts, Scores, Output, tokens, out_stride,
    TOP_K: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr, OUT_DTYPE: tl.constexpr,
    SharedOut=None, SharedGate=None, shared_stride=0, shared_gate_stride=1,
    HAS_SHARED: tl.constexpr = False, PDL: tl.constexpr = False,
    Residual=None, residual_stride=0, GateInput=None, x_stride=0, PROJECT_GATE: tl.constexpr = False,
):
    """Weighted reduction over TOP_K expert outputs (+ optional gated shared expert, batch-invariant)."""
    if PDL:
        pdl.wait()
    tiles_n: tl.constexpr = triton.cdiv(WIDTH, BLOCK)
    total = tokens * tiles_n
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    lane = tl.arange(0, BLOCK)
    for task in tl.range(base_tid, total, stride):
        tok = task // tiles_n
        pn = task % tiles_n
        col = pn * BLOCK + lane
        valid = col < WIDTH
        acc = tl.zeros((BLOCK,), tl.float32)
        for route in tl.static_range(TOP_K):
            pair = tok * TOP_K + route
            val = tl.load(Parts + pair.to(tl.int64) * WIDTH + col, valid, 0.0).to(tl.float32)
            score = tl.load(Scores + pair).to(tl.float32)
            acc += val * score
        if HAS_SHARED:
            coefficient = _shared_coefficient(
                SharedGate, GateInput, tok, shared_gate_stride, x_stride, WIDTH, PROJECT_GATE,
            )
            so = tl.load(SharedOut + tok.to(tl.int64) * shared_stride + col, valid, 0.0).to(tl.float32)
            acc += so * coefficient
        if PDL and task + stride >= total:
            pdl.launch_dependents()
        result = _add_moe_residual(acc, Residual, residual_stride, tok, col, valid, OUT_DTYPE)
        tl.store(Output + tok.to(tl.int64) * out_stride + col, result, valid)
