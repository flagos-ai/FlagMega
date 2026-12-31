# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve packed GEMV strides and contiguous weight tiles."""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping

from flagmega.abi.package.safe_expr import SafeExpressionError, parse_arithmetic_expr


def _affine_source_walk(expression: str, variable: str) -> tuple[int, int] | None:
    """Prove an entire source expression is base + stride * local K."""
    def affine(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value, 0
        if isinstance(node, ast.Name) and node.id == variable:
            return 0, 1
        if not isinstance(node, ast.BinOp):
            raise ValueError
        a, b = affine(node.left), affine(node.right)
        if isinstance(node.op, ast.Add):
            return a[0] + b[0], a[1] + b[1]
        if isinstance(node.op, ast.Mult) and not (a[1] and b[1]):
            return a[0] * b[0], a[1] * b[0] + b[1] * a[0]
        raise ValueError
    try:
        base, stride = affine(ast.parse(expression.strip(), mode="eval").body)
        return (base, stride) if base >= 0 and base % 8 == 0 and stride > 0 else None
    except (SyntaxError, ValueError, AttributeError):
        return None


def _gemv_k_streams(descriptor: Mapping[str, object]) -> None:
    """Annotate each GEMV call with how many independent K streams to use.

    These kernels are latency-bound, not bandwidth-bound. A K loop with one
    dependent load chain reaches ~94 GB/s on BI-V150 against a 819 GB/s peak,
    because the generated code waits on each load before forming the next
    address. Eight independent streams over the same bytes reach ~317 GB/s.

    Measured non-factors, each confirmed in the device assembly rather than
    assumed: coalescing the lane-to-address mapping (73.7 -> 70.1 ms/token,
    noise) and widening the loads to 16 bytes (73.7 -> 71.8, noise, despite
    `dwordx4` genuinely rising from 196 to 366). So the stream count is the
    only knob here worth setting.

    Four streams is the measured optimum for the vectorized GEMV form, where
    each iteration already issues two or three 16-byte loads, so the depth that
    eight scalar streams bought is reached with less register pressure. End to
    end on a 28-layer batch-1 decode model at context 1:

        2 streams   24.01 ms/token
        4 streams   20.04
        8 streams   20.62
       16 streams   23.80

    The scalar form's own saturation point was eight (~317 GB/s against ~94 for
    a single dependent chain), which is why the count changed with the shape of
    the loop rather than because the earlier number was wrong.

    The stream count must *divide* the K extent. A bounds check inside the
    unrolled stream body re-serializes the loads completely -- measured 98.6
    vs 316.9 GB/s for the same 8-stream loop with and without a `break`,
    because the branch collapses the generated load cluster from 6 to 1. So
    the count is chosen to divide evenly and the guard is omitted, rather than
    emitted and relied upon to be cheap.

    The same reasoning applies to the call's own `source_active` predicate. It
    is usually just `k < k_capacity`, which the loop bound already guarantees,
    so `k_predicate_redundant` records when it can be dropped. A predicate
    that is *not* provably implied stays, and the stream count drops to 1 --
    better to lose the pipelining than to emit a branch that silently costs
    3x, or to drop a guard that was actually doing something.
    """

    import re
    if descriptor.get("platform") == "espressif":
        return

    for call in descriptor.get("render_calls", ()):
        if call.get("family") not in {
            "dense_matmul",
            "dense_matmul_glu",
            "qkv_parallel_linear",
        }:
            continue
        capacity = int(call.get("local_k_capacity", 0) or 0)
        prefix = {
            "dense_matmul_glu": "dense_glu",
            "qkv_parallel_linear": "qkv",
        }.get(call["family"], "dense")
        # Accept the shapes the renderers actually emit for a pure bounds
        # check, normalizing whitespace and redundant parentheses. Anything
        # else is treated as a real predicate.
        predicate = re.sub(r"\s+", "", str(call.get("source_active", "")))
        expected = {
            f"(0<(1))&(({prefix}_local_k_offsets)<({capacity}))",
            f"({prefix}_local_k_offsets)<({capacity})",
            "True",
        }
        redundant = predicate in expected
        call["k_predicate_redundant"] = redundant
        value = 4 if redundant else 1
        while value > 1 and (capacity < value * 2 or capacity % value):
            value //= 2
        call["k_streams"] = value
        lane = _weight_k_lane(call, prefix)
        call["weight_k_lane"] = lane
        block = _weight_block(call, prefix, lane, capacity)
        if block:
            call["weight_block_n"], call["weight_block_k"] = block
            stride = _weight_group_stride(call, prefix, lane)
            if stride:
                call["weight_group_stride"] = stride


def _compile_weight_offset(
    call: Mapping[str, object], prefix: str
) -> Callable[[int, int], int] | None:
    source = call.get("weight_offset") or call.get("gate_weight_offset")
    if not isinstance(source, str) or not source:
        return None
    try:
        expression = parse_arithmetic_expr(
            source, allow_broadcast_subscript=True, allow_min_max=True
        )
    except SafeExpressionError:
        return None

    def offset(k: int, n: int) -> int:
        return expression.evaluate({f"{prefix}_global_k": k, f"{prefix}_global_n": n, "one": 1})

    return offset


def _weight_block(
    call: Mapping[str, object],
    prefix: str,
    lane: int,
    capacity: int,
) -> tuple[int, int] | None:
    """Return the packed layout's contiguous `(block_n, block_k)` tile, or None.

    `_weight_k_lane` finds the contiguous K run for one N. That run is not the
    whole contiguous region: in `k_major_n8_k16` the layout stores a whole
    `block_n x block_k` tile contiguously (8 N by 16 K = one 128-element,
    256-byte block), N-major inside it, and only then strides to the next K
    group. Knowing the tile -- not just the run -- is what lets a thread read
    `block_n * block_k` elements as a sequence of *independent* 16-byte loads.

    That distinction is the whole point. Loading one 32-byte run per iteration
    is wide but leaves a single dependent chain, which measured 30.1 ms/token
    against the narrow 8-stream loop's 21.8: this device is limited by loads in
    flight, and width alone trades that away. A whole tile is both wide *and*
    16 loads deep, so the two effects compose instead of competing.

    Derived from the call's own address formula by checking the tile identity

        offset(k0 + kl, n0 + ni) == offset(k0, n0) + ni * block_k + kl

    at several `(k0, n0)` tile origins rather than trusting the layout name, so
    a differently interleaved layout falls back to the scalar path instead of
    reading the wrong bytes.
    """

    if lane < 8 or lane % 8 or capacity <= 0 or capacity % lane:
        return None
    offset = _compile_weight_offset(call, prefix)
    if offset is None:
        return None

    try:
        # Widen the N extent while the tile stays contiguous. `lane` is the K
        # extent; N grows until the next N no longer continues the block.
        block_n = 1
        while block_n < 64 and offset(0, block_n) == offset(0, 0) + block_n * lane:
            block_n *= 2
        if block_n < 2:
            return None
        # Verify the full tile identity at origins the kernel actually walks,
        # including a shard-shifted one, rather than only at (0, 0).
        for k0 in (0, lane, capacity - lane):
            for n0 in (0, block_n, block_n * 3):
                base = offset(k0, n0)
                for ni in range(block_n):
                    for kl in range(lane):
                        if offset(k0 + kl, n0 + ni) != base + ni * lane + kl:
                            return None
        return block_n, lane
    except Exception:
        return None


def _weight_group_stride(
    call: Mapping[str, object],
    prefix: str,
    lane: int,
) -> int | None:
    """Elements between consecutive K groups of the packed weight, or None.

    An SME producer stages a whole K group per transaction batch, so it needs
    the distance from one group to the next. Derived from the call's own
    address formula (the offset at `k = lane` minus the offset at `k = 0`)
    rather than from the layout name, and only accepted when the step is
    uniform across several groups -- a layout that interleaves differently
    falls back to the non-staged path instead of staging wrong bytes.
    """

    offset = _compile_weight_offset(call, prefix)
    if offset is None:
        return None

    try:
        base = offset(0, 0)
        step = offset(lane, 0) - base
        if step <= 0:
            return None
        for group in range(1, 4):
            if offset(group * lane, 0) - base != group * step:
                return None
        return int(step)
    except Exception:
        return None


def _weight_k_lane(call: Mapping[str, object], prefix: str) -> int:
    """Length of the weight layout's contiguous K run, or 0 if unknown.

    This is the `k_lane` of the packed layout: the weight stores `k_lane`
    consecutive K values for one N, and the N groups follow each other, so the
    payload slot `s` maps to `(n = s / k_lane, k = s % k_lane)` and consecutive
    slots are consecutive addresses.

    Walking that order is what makes adjacent *threads* read adjacent
    addresses. Walking the logical `(n, k)` order instead -- one thread per N,
    stepping K -- puts adjacent threads one whole run apart, which is the
    32 KB-strided scatter the Triton backend's own notes identify as the
    difference between ~16-25 GB/s and full bandwidth (ITERATION.md Trial 79).

    Measured from the call's own address formula rather than assumed: the ABI's
    innermost stride for these buffers is 128, not 1, so the run length is a
    property of the formula and not of any single ABI axis.
    """

    offset = _compile_weight_offset(call, prefix)
    if offset is None:
        return 0

    try:
        base = offset(0, 0)
        run = 1
        while run < 64 and offset(run, 0) == base + run:
            run *= 2
        if run < 2:
            return 0
        # The payload order only holds if the next N group begins exactly where
        # this one ends. Verify rather than assume; a layout that interleaves
        # differently keeps the logical-order path.
        if offset(0, 1) != base + run:
            return 0
        return run
    except Exception:
        return 0
