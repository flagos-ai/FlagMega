# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registry-driven selected-kernel workspace ABI policy."""

from __future__ import annotations

from dataclasses import replace
from math import prod

from flagmega.ir import Candidate, IRModule, Node, tensor_type

_WORKSPACE_CALCULATORS: dict[str, object] = {}


def register_workspace_calculator(*families: str):
    """Register an op-owned workspace reservation callback for one or more kernel families."""
    def _decorator(calculator):
        for family in families:
            existing = _WORKSPACE_CALCULATORS.get(family)
            if existing is not None and existing is not calculator:
                raise ValueError(f"Workspace calculator for {family!r} is already registered.")
            _WORKSPACE_CALCULATORS[family] = calculator
        return calculator

    return _decorator


def attach_workspace_requirements(
    node: Node,
    candidates: tuple[Candidate, ...],
    module: IRModule,
    *,
    mesh_hierarchy: tuple[int, ...],
    topology=None,
) -> tuple[Candidate, ...]:
    """Make internal scratch explicit before candidate selection is frozen."""
    from flagmega.compiler.ops import ensure_triton_op_codegen_loaded

    ensure_triton_op_codegen_loaded()
    result = []
    for candidate in candidates:
        requirements = _requirements(node, candidate, module, mesh_hierarchy, topology)
        result.append(
            replace(candidate, parameters={
                **dict(candidate.parameters),
                "workspaces": requirements,
            })
            if requirements else candidate
        )
    return tuple(result)


def _requirements(node, candidate, module, mesh_hierarchy, topology):
    family = str(candidate.parameters.get("family", ""))
    calculator = _WORKSPACE_CALCULATORS.get(family)
    if calculator is None:
        return ()
    variant = str(candidate.parameters.get("variant", ""))
    mesh_size = prod(mesh_hierarchy)
    values = []

    def workspace(
        name, dtype, shape, alignment=256, *, lifetime="invocation"
    ):
        values.append({
            "name": name,
            "type": tensor_type(dtype, shape),
            "memory_space": "workspace",
            "alignment": alignment,
            "lifetime": lifetime,
        })

    calculator(
        family=family,
        variant=variant,
        module=module,
        node=node,
        mesh_size=mesh_size,
        topology=topology,
        candidate=candidate,
        workspace=workspace,
    )
    return tuple(values)


__all__ = ["attach_workspace_requirements", "register_workspace_calculator"]
