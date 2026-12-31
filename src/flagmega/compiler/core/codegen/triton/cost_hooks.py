# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registry for op-owned cost-model workload, grid, and cycle hooks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class FamilyCostHooks:
    """Optional op-specific overrides consumed by the generic Triton cost model."""

    workload: Callable[..., object] | None = None
    fidelity_facts: Callable[..., dict[str, object]] | None = None
    fidelity_rounding: Callable[..., tuple[str, ...]] | None = None
    grid: Callable[..., int | None] | None = None
    register_floor: Callable[..., int | None] | None = None
    default_registers: Callable[..., int | None] | None = None
    wave_efficiency_boost: Callable[..., bool] | None = None
    zero_l2_fraction: bool = False
    memory_adjust: Callable[..., float] | None = None
    tensor_macs_scale: Callable[..., float] | None = None
    cycle_adjust: Callable[..., tuple[float, float]] | None = None
    search_maxnreg: bool = False
    score_adjust: Callable[..., float] | None = None
    prefer_priority_candidate: Callable[..., str | None] | None = None


_FAMILY_COST_HOOKS: dict[str, FamilyCostHooks] = {}
_OP_GRID_HOOKS: dict[str, Callable[..., int | None]] = {}


def register_family_cost_hooks(*families: str, hooks: FamilyCostHooks) -> None:
    """Register cost-model hooks for one or more kernel families."""
    for family in families:
        existing = _FAMILY_COST_HOOKS.get(family)
        if existing is not None and existing != hooks:
            raise ValueError(f"Cost hooks for family {family!r} are already registered.")
        _FAMILY_COST_HOOKS[family] = hooks


def register_op_grid_hook(semantic_op: str, hook: Callable[..., int | None]) -> None:
    """Register a whole-head CTA grid estimator for a semantic op."""
    _OP_GRID_HOOKS[semantic_op] = hook


def family_cost_hooks(family: str) -> FamilyCostHooks | None:
    from flagmega.compiler.core.codegen.triton.families.selection import ensure_triton_candidate_providers_loaded

    ensure_triton_candidate_providers_loaded()
    return _FAMILY_COST_HOOKS.get(family)


def op_grid_hook(semantic_op: str) -> Callable[..., int | None] | None:
    from flagmega.compiler.core.codegen.triton.families.selection import ensure_triton_candidate_providers_loaded

    ensure_triton_candidate_providers_loaded()
    return _OP_GRID_HOOKS.get(semantic_op)


__all__ = [
    "FamilyCostHooks",
    "family_cost_hooks",
    "op_grid_hook",
    "register_family_cost_hooks",
    "register_op_grid_hook",
]
