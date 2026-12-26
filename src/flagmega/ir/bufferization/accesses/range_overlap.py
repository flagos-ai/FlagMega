# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Test physical byte ranges and affine spans for overlap."""

from __future__ import annotations


def _affine_ranges_may_overlap(
    lhs: tuple[str, int, int, int, int] | None,
    rhs: tuple[str, int, int, int, int] | None,
    lhs_offset: int,
    lhs_nbytes: int,
    rhs_offset: int,
    rhs_nbytes: int,
) -> bool:
    if lhs is not None and rhs is not None and lhs[0] == rhs[0]:
        _, lo, lk, lc, la = lhs
        _, ro, rk, rc, ra = rhs
        lhs_before = lo + lc <= ro and lk + la <= rk
        rhs_before = ro + rc <= lo and rk + ra <= lk
        return not (lhs_before or rhs_before)
    return lhs_offset < rhs_offset + rhs_nbytes and rhs_offset < lhs_offset + lhs_nbytes
