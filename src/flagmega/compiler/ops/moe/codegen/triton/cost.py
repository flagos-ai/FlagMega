# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MoE cost-model hooks."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.cost_hooks import FamilyCostHooks, register_family_cost_hooks
from flagmega.compiler.core.codegen.triton.families.legacy_workload import CostContext, matmul_family_workload


def _routed_bank_cycles(*, params, mem, warps, compute, streaming, registers, floor, **_):
    if params.get("pre_load"):
        if streaming:
            mem *= 0.86
    else:
        mem *= 1.18
    if warps > 16:
        compute *= warps / 16
        mem *= warps / 16
    if registers >= floor:
        mem *= 1 + (registers - floor) / 256
    return mem, compute


def _staged_routing_memory(*, mem, implementation, params, warps, **_):
    if implementation.variant == "warp":
        mem /= max(1, 4 / warps) * 4
    return mem * params["elements_per_program"]


def _staged_routing_prefer(*, model, preferences, **_):
    native = [entry for entry in preferences if model.implementation(entry[-1]).variant == "warp"]
    return min(native)[-1] if native else None


def _prefer_priority_in_cost_context(*, preferences, context, **_):
    if isinstance(context, CostContext):
        return min(preferences)[-1]
    return None


register_family_cost_hooks(
    "routed_bank_gate_up",
    hooks=FamilyCostHooks(
        workload=lambda **kw: matmul_family_workload(
            kw["family"], kw["inputs"], kw["shape"], kw["attrs"],
            kw["rows"], kw["read_bytes"], kw["write_bytes"], kw["width"],
            routed_bank_mode="dual", dual_projection=True,
        ),
        register_floor=lambda *, params, **_: 40 if params.get("v4") else None,
        wave_efficiency_boost=lambda **_: True,
        zero_l2_fraction=True,
        cycle_adjust=_routed_bank_cycles,
        search_maxnreg=True,
    ),
)
register_family_cost_hooks(
    "routed_bank_down",
    hooks=FamilyCostHooks(
        workload=lambda **kw: matmul_family_workload(
            kw["family"], kw["inputs"], kw["shape"], kw["attrs"],
            kw["rows"], kw["read_bytes"], kw["write_bytes"], kw["width"],
            routed_bank_mode="single",
        ),
        fidelity_facts=lambda *, implementation, facts: (
            {**facts, "activation_requantization": "lossy_q8_1"}
            if implementation.variant.startswith("dp4a_iq4_xs")
            else facts
        ),
        fidelity_rounding=lambda *, implementation: (
            ("iq4_exact_div", "iq4_round_to_even")
            if implementation.variant.startswith("dp4a_q5_k")
            else ("iq4_exact_div", "iq4_round_to_even", "exact_div")
        ),
        register_floor=lambda *, implementation, **_: 48 if implementation.variant == "simt_iq4_xs_v4" else None,
        zero_l2_fraction=True,
        cycle_adjust=_routed_bank_cycles,
    ),
)
register_family_cost_hooks(
    "staged_routing",
    hooks=FamilyCostHooks(
        memory_adjust=_staged_routing_memory,
        prefer_priority_candidate=_staged_routing_prefer,
    ),
)
register_family_cost_hooks(
    "sparse_experts_gate_up",
    "sparse_experts_down",
    "partitioned_sparse_experts_down",
    hooks=FamilyCostHooks(prefer_priority_candidate=_prefer_priority_in_cost_context),
)
