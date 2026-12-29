# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recurrent operator transactional-verify and cost-model hooks."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.cost_hooks import FamilyCostHooks, register_family_cost_hooks
from flagmega.compiler.core.codegen.triton.families.selection.core import register_transactional_verify_family


def _gdn_recurrent_verify_modifier(semantic, metadata) -> None:
    if metadata.get("sm120_lazy_gdn_commit") is True:
        semantic["lazy_gdn_commit"] = True


register_transactional_verify_family(
    "gdn_convolution", "gated_delta_net", "ple_short_conv", "depthwise_state_convolution",
)
register_transactional_verify_family("gdn_recurrent", modifier=_gdn_recurrent_verify_modifier)


def _gdn_recurrent_cycles(*, mem, warps, compute, facts, topology, **_):
    if not facts.get("whole_head_cta"):
        return mem, compute
    if not facts.get("phased_whole_head"):
        compute *= 4
        compute += 2 * topology.grid_sync_cycles
    elif warps == 1:
        compute *= 4
        mem *= 1.3
    return mem, compute


def _gdn_recurrent_score(*, cost, implementation, candidate, topology, **_):
    if candidate.facts.get("whole_head_cta"):
        cost *= 0.9 if candidate.facts.get("phased_whole_head") else 1
    if implementation.variant.startswith("sm120_v4_split"):
        cost -= topology.grid_sync_cycles
    return cost


def _gdn_recurrent_prefer(*, model, preferences, **_):
    native = [
        entry for entry in preferences
        if model.implementation(entry[-1]).variant == "sm120_v4_split"
    ]
    return min(native)[-1] if native else None


register_family_cost_hooks(
    "gdn_recurrent",
    hooks=FamilyCostHooks(
        default_registers=lambda *, facts, **_: 160 if facts.get("phased_whole_head") else None,
        wave_efficiency_boost=lambda *, facts: bool(facts.get("phased_whole_head")),
        cycle_adjust=_gdn_recurrent_cycles,
        score_adjust=_gdn_recurrent_score,
        prefer_priority_candidate=_gdn_recurrent_prefer,
    ),
)
