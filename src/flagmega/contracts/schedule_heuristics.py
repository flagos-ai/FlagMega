# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hardware-agnostic Python schedule heuristics over HardwareModel and ScheduleProblem."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product
from math import lcm
from typing import TYPE_CHECKING

from flagmega.contracts.hardware_model import HardwareModel

if TYPE_CHECKING:
    from flagmega.contracts.schedule_solver import ScheduleCandidate, ScheduleProblem

_LOCAL_MEMORY = frozenset({"smem", "lds", "vtcm", "sram", "tcm", "ub"})
_MATRIX_OPS = frozenset({"matmul", "grouped_matmul", "nn.matmul", "math.matmul", "nn.grouped_matmul"})
_ATTENTION_OPS = frozenset({"attention", "paged_attention", "nn.paged_attention"})


def _ceildiv(value: int, divisor: int) -> int:
    return -(-value // divisor)


def _pow2_up(value: int) -> int:
    return 1 if value <= 1 else 1 << (value - 1).bit_length()


def _pow2_down(value: int) -> int:
    return 1 if value <= 1 else 1 << (value.bit_length() - 1)


def _scaled_tiles(quantum: int, extent: int, limit: int) -> tuple[int, ...]:
    cap = max(1, min(limit, extent) // quantum)
    return tuple(quantum * (1 << shift) for shift in range(cap.bit_length()))


def _pick_representative(values: tuple[int, ...], *, target: int, prefer_large: bool) -> tuple[int, ...]:
    """Select up to 3 high-leverage tile extents around the target regime."""
    if len(values) <= 3:
        return values
    nearest = min(values, key=lambda v: (abs(v - target), -v if prefer_large else v))
    idx = values.index(nearest)
    chosen = [nearest]
    for offset in ((1, -1) if prefer_large else (-1, 1)):
        pos = idx + offset
        if 0 <= pos < len(values) and values[pos] not in chosen and len(chosen) < 2:
            chosen.append(values[pos])
    edge = values[-1] if prefer_large else values[0]
    if edge not in chosen:
        chosen.append(edge)
    return tuple(sorted(set(chosen)))


def _pick_wave_tiles(values: tuple[int, ...], extent: int, m_blocks: int, units: int) -> tuple[int, ...]:
    """Select up to 3 tile_n choices: best wave efficiency, largest wide tile, and smallest base."""
    if len(values) <= 3:
        return values

    def _wave_key(tn: int) -> tuple[float, int]:
        grid = m_blocks * _ceildiv(extent, tn)
        wave = grid / (_ceildiv(grid, units) * units)
        return (wave, tn)

    ranked = sorted(values, key=_wave_key, reverse=True)
    picks = [ranked[0]]
    for extra in (values[-1], ranked[1], values[0]):
        if extra not in picks and len(picks) < 3:
            picks.append(extra)
    return tuple(sorted(picks))


def _pick_splits(units: int, grid: int, max_splits: int) -> tuple[int, ...]:
    if max_splits <= 1:
        return (1,)
    ideal = _pow2_up(_ceildiv(units, max(1, grid)))
    picks = {1}
    for candidate in (ideal, ideal // 2, max_splits):
        if 1 <= candidate <= max_splits:
            picks.add(_pow2_down(candidate))
    return tuple(sorted(picks))


def _pick_warps(warp_limit: int, tile_area: int, subgroup: int, *, compute_bound: bool) -> tuple[int, ...]:
    if warp_limit <= 1:
        return (1,)
    max_p2 = _pow2_down(warp_limit)
    desired = min(max_p2, max(1, _pow2_down(_ceildiv(tile_area, max(1, subgroup * 4)))))
    picks = {desired, max_p2}
    if not compute_bound:
        picks.add(min(max_p2, 4))
    else:
        picks.add(min(max_p2, 8))
    return tuple(sorted(v for v in picks if 1 <= v <= warp_limit))


def _max_legal_vector(vector_limit: int, extent: int) -> int:
    width = _pow2_down(vector_limit)
    while width > 1 and extent % width:
        width >>= 1
    return width


def heuristic_candidates(hardware: HardwareModel, problem: ScheduleProblem) -> Iterator[ScheduleCandidate]:
    """Generate a compact, regime-aware set of legal tile candidates.

    Purely driven by HardwareModel parameters (units, subgroup width, local
    memory async DMA, matrix shapes, alignment) without any platform branches.
    """
    from flagmega.contracts.schedule_solver import ScheduleCandidate

    m, n, k = problem.dimensions
    compute = hardware.compute
    units = compute.count or 1
    subgroup = min(compute.warp_or_lane_width, compute.max_threads_per_block)
    local = next((tier for tier in hardware.memory_hierarchy if tier.name in _LOCAL_MEMORY), None)
    native_bytes = (compute.vector_width_bits or 0) // 8
    if hardware.execution_model == "simt" and local is not None:
        native_bytes = max(native_bytes, local.alignment_bytes)
    vector_limit = max(1, min(problem.alignment, native_bytes) // problem.dtype.itemsize)
    lanes = max(compute.warp_or_lane_width, vector_limit)
    group = problem.reduction_group
    allow_pdl = hardware.supports("pdl") and problem.fusion_role is not None
    stages_options = (2, 1) if (local and local.supports_async_dma and problem.is_reduction) else (1,)

    emitted: set[ScheduleCandidate] = set()

    def _emit(
        tm: int, tn: int, tk: int, split: int, warps: int, stages: int, layout: str | None,
    ) -> Iterator[ScheduleCandidate]:
        vec = _max_legal_vector(vector_limit, tk if problem.is_reduction else tn)
        for pdl in ((True, False) if allow_pdl else (False,)):
            cand = ScheduleCandidate(tm, tn, tk, split, warps, stages, vec, pdl, layout)
            if cand not in emitted:
                emitted.add(cand)
                yield cand

    # 1. Pointwise / non-reduction ops: single row, wide coalesced tile_n, no split_k.
    if not problem.is_reduction:
        min_n = max(1, min(n, lanes))
        tn_all = _scaled_tiles(min_n, n, lanes * min_n)
        for tn in _pick_representative(tn_all, target=min(n, lanes * 4), prefer_large=True):
            warp_limit = min(compute.max_threads_per_block, max(subgroup, tn)) // subgroup
            for warps in _pick_warps(warp_limit, tn, subgroup, compute_bound=False):
                yield from _emit(1, tn, 1, 1, warps, 1, None)
        return

    # 2. Attention ops: split_k=1, tight tile_m/tile_n around sequence & head_dim.
    if problem.op_kind in _ATTENTION_OPS:
        min_n = max(1, min(n, lanes))
        tm_opts = _pick_representative(_scaled_tiles(1, m, lanes), target=min(m, lanes), prefer_large=m > 8)
        tn_opts = _pick_representative(
            _scaled_tiles(min_n, n, lanes * min_n), target=min(n, lanes * 2), prefer_large=True,
        )
        tk_opts = _pick_representative(_scaled_tiles(group, k, lcm(lanes, group)), target=k, prefer_large=True)
        for tm, tn, tk in product(tm_opts, tn_opts, tk_opts):
            warp_limit = min(compute.max_threads_per_block, max(subgroup, tm * tn)) // subgroup
            for warps in _pick_warps(warp_limit, tm * tn, subgroup, compute_bound=m > 8):
                for stages in stages_options:
                    yield from _emit(tm, tn, tk, 1, warps, stages, None)
        return

    # 3. Matrix / reduction ops: split into Decode (memory-bound, M <= 8) vs Prefill (compute-bound, M > 8).
    compute_bound = m > 8
    matrix_shapes = hardware.mma_shapes_for(problem.dtype) if problem.op_kind in _MATRIX_OPS else ()
    bases: list[tuple[int, int, int, str | None]] = []
    if matrix_shapes:
        # Prefer the hardware's largest MMA tile for prefill and smallest MMA tile for decode/medium M.
        ordered_mma = sorted(matrix_shapes, key=lambda s: (s[0] * s[1] * s[2], s))
        selected_mma = {ordered_mma[0], ordered_mma[-1]}
        for tm, tn, tk in sorted(selected_mma):
            bases.append((tm, tn, lcm(tk, group), "swizzled_mma"))
    if not compute_bound or not bases:
        bases.append((1, max(1, min(n, lanes)), group, None))

    for min_m, min_n, min_k, layout in bases:
        tm_all = _scaled_tiles(min_m, m, lanes)
        tn_all = _scaled_tiles(min_n, n, lanes * min_n)
        tk_all = _scaled_tiles(min_k, k, lcm(lanes, min_k))

        tm_target = min(lanes, _pow2_up(m)) if not compute_bound else min(lanes, max(min_m, _pow2_down(m)))
        tm_opts = _pick_representative(tm_all, target=tm_target, prefer_large=compute_bound)

        # Balance output tiles against compute unit count to minimize wave quantization tail.
        m_blocks = max(1, _ceildiv(m, tm_opts[-1]))
        tn_opts = _pick_wave_tiles(tn_all, n, m_blocks, units)
        tk_opts = tuple(sorted({tk_all[0], tk_all[-1]})) if len(tk_all) > 2 else tk_all

        for tm, tn, tk in product(tm_opts, tn_opts, tk_opts):
            grid = _ceildiv(m, tm) * _ceildiv(n, tn)
            max_splits = min(_ceildiv(units, grid), _ceildiv(k, tk)) if problem.op_kind in _MATRIX_OPS else 1
            splits = _pick_splits(units, grid, max_splits) if (not compute_bound or grid < units) else (1,)
            warp_limit = min(compute.max_threads_per_block, max(subgroup, tm * tn)) // subgroup
            warps_opts = _pick_warps(warp_limit, tm * tn, subgroup, compute_bound=compute_bound)
            for split, warps, stages in product(splits, warps_opts, stages_options):
                yield from _emit(tm, tn, tk, split, warps, stages, layout)
