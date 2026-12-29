# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sampling cost-model hooks."""

from __future__ import annotations

from math import ceil

from flagmega.compiler.core.codegen.triton.cost_hooks import FamilyCostHooks, register_family_cost_hooks


def _greedy_sample_grid(*, params, work, topology):
    if params.get("single_owner"):
        return min(topology.sm_count, ceil(work.width / params["vocab_tile"]))
    return None


register_family_cost_hooks(
    "greedy_sample",
    hooks=FamilyCostHooks(grid=_greedy_sample_grid),
)
