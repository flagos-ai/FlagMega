# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Normalization / gated-residual cost-model hooks."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.cost_hooks import FamilyCostHooks, register_family_cost_hooks


def _gated_residual_inject_cycles(*, mem, warps, compute, **_):
    if warps > 4:
        penalty = (warps / 4) ** 2
        compute *= penalty
        mem *= penalty
    return mem, compute


register_family_cost_hooks(
    "gated_residual_inject",
    hooks=FamilyCostHooks(cycle_adjust=_gated_residual_inject_cycles),
)
