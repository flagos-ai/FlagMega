# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Test physical byte ranges and affine spans for overlap."""

from __future__ import annotations

AffineSpan = tuple[str, int, int, int, int]


def affine_span_tuple(descriptor, *, extra_offset: int = 0) -> AffineSpan | None:
    """Extract a canonical ``(symbol, start_base, start_stride, size_base, size_stride)`` tuple."""
    affine = descriptor.mem_span.buffer.affine
    if affine is None:
        return None
    span = descriptor.physical_access_span
    if span.size.is_fixed and span.size.fixed_value == 0:
        return (affine.symbol, 0, 0, 0, 0)
    if span.start.is_fixed:
        return (
            affine.symbol,
            affine.start_base + span.start.fixed_value + extra_offset,
            affine.start_stride,
            affine.size_base,
            affine.size_stride,
        )
    view_min = span.start.minimum
    if view_min is not None and view_min >= 0 and affine.start_stride >= 0 and affine.size_stride >= 0:
        return (
            affine.symbol,
            affine.start_base + view_min + extra_offset,
            affine.start_stride,
            affine.size_base,
            affine.size_stride,
        )
    return ("", -1, 1, 1, 0)


def descriptor_byte_span(
    descriptor,
    *,
    extra_offset: int = 0,
) -> tuple[AffineSpan | None, int | None, int | None]:
    """Derive runtime ``(affine_span, offset, nbytes)`` without exposing upper-bound affine offsets."""
    span = descriptor.physical_access_span
    if span.size.is_fixed and span.size.fixed_value == 0:
        return None, 0, 0
    affine = affine_span_tuple(descriptor, extra_offset=extra_offset)
    if affine is not None:
        if affine[0] != "" and affine[2] == 0 and affine[4] == 0:
            size = span.size.fixed_value if span.size.is_fixed and extra_offset == 0 else affine[3]
            return (affine[0], affine[1], 0, size, 0), affine[1], size
        return affine, None, None
    lo = span.absolute_start.minimum
    hi = span.absolute_end.maximum
    if lo is None or hi is None:
        return None, None, None
    return None, lo + extra_offset, hi - lo


def _is_provably_empty(affine: AffineSpan | None, nbytes: int | None) -> bool:
    if affine is not None:
        return affine[3] == 0 and affine[4] == 0
    return nbytes is not None and nbytes <= 0


def _span_bounds(
    affine: AffineSpan | None,
    offset: int | None,
    nbytes: int | None,
) -> tuple[int | None, int | None]:
    if affine is not None:
        symbol, base, start_stride, size_base, size_stride = affine
        if symbol == "" and base < 0:
            return None, None
        if start_stride < 0 or size_stride < 0 or size_base < 0:
            return None, None
        if symbol != "" and start_stride == 0 and size_stride == 0:
            return base, base + size_base
        return base, None
    if offset is None or nbytes is None:
        return None, None
    return offset, offset + nbytes


def byte_spans_may_overlap(
    lhs_affine: AffineSpan | None,
    rhs_affine: AffineSpan | None,
    lhs_offset: int | None,
    lhs_nbytes: int | None,
    rhs_offset: int | None,
    rhs_nbytes: int | None,
) -> bool:
    """Return False only when two physical spans are provably disjoint for all non-negative symbol values."""
    if _is_provably_empty(lhs_affine, lhs_nbytes) or _is_provably_empty(rhs_affine, rhs_nbytes):
        return False
    if (
        lhs_affine is not None
        and rhs_affine is not None
        and lhs_affine[0] != ""
        and lhs_affine[0] == rhs_affine[0]
    ):
        _, lo, lk, lc, la = lhs_affine
        _, ro, rk, rc, ra = rhs_affine
        if lk < 0 or la < 0 or rk < 0 or ra < 0 or lc < 0 or rc < 0:
            return True
        lhs_before = lo + lc <= ro and lk + la <= rk
        rhs_before = ro + rc <= lo and rk + ra <= lk
        return not (lhs_before or rhs_before)
    l_lo, l_hi = _span_bounds(lhs_affine, lhs_offset, lhs_nbytes)
    r_lo, r_hi = _span_bounds(rhs_affine, rhs_offset, rhs_nbytes)
    lhs_before = l_hi is not None and r_lo is not None and l_hi <= r_lo
    rhs_before = r_hi is not None and l_lo is not None and r_hi <= l_lo
    return not (lhs_before or rhs_before)


def _affine_ranges_may_overlap(
    lhs: AffineSpan | None,
    rhs: AffineSpan | None,
    lhs_offset: int,
    lhs_nbytes: int,
    rhs_offset: int,
    rhs_nbytes: int,
) -> bool:
    return byte_spans_may_overlap(lhs, rhs, lhs_offset, lhs_nbytes, rhs_offset, rhs_nbytes)


__all__ = [
    "AffineSpan",
    "_affine_ranges_may_overlap",
    "affine_span_tuple",
    "byte_spans_may_overlap",
    "descriptor_byte_span",
]
