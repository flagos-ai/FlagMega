# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reviewed launch geometries for selected kernels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir import IRModule, LaunchGeometry, TaskLaunchRecipe


def launch_geometry_candidates(
    target,
    module: IRModule,
    node,
    candidates,
    default_candidate: str,
) -> tuple[LaunchGeometry, ...]:
    """Offer target-proven execution variants for one selected kernel.

    The default hook adds no variant: an implementation keeps exactly
    the launch geometry it was reviewed with. A target opts in per
    candidate through ``facts["launch_geometry"]`` (exact warp counts
    and register budgets), and a persistent independent-task mapping
    under a dynamic execution mesh may expose a smaller CTA cap. The
    hook never changes data ownership; the TIR lowering applies the
    selected geometry after the distribution is frozen.
    """
    from flagmega.ir.schemas.execution_mesh import ExecutionMeshKind, KernelProgramKind, effective_execution_mesh

    base = next((candidate for candidate in candidates if candidate.id == default_candidate), None)
    if base is None:
        return ()
    variants: list[LaunchGeometry] = []
    for candidate in candidates:
        declared = candidate.facts.get("launch_geometry")
        if declared is None:
            continue
        if not isinstance(declared, Mapping):
            raise IRSchemaError("launch_geometry facts must be a mapping.")
        required = candidate.parameters.get("compute_num_warps", 1)
        required = required if type(required) is int and required > 0 else 1
        for value in _declared_launch_values(declared, "num_warps"):
            geometry = LaunchGeometry(num_warps=value, base_candidate=candidate.id)
            if geometry.num_warps >= required:
                variants.append(geometry)
        variants.extend(
            LaunchGeometry(maxnreg=value, base_candidate=candidate.id)
            for value in _declared_launch_values(declared, "maxnreg"))
        variants.extend(
            LaunchGeometry(cluster_size=value, base_candidate=candidate.id)
            for value in _declared_launch_values(declared, "cluster_size"))
        for warps, cap in declared.get("warp_register_pairs", ()):
            geometry = LaunchGeometry(num_warps=warps, maxnreg=cap, base_candidate=candidate.id)
            if geometry.num_warps >= required:
                variants.append(geometry)
    mesh = effective_execution_mesh(module, node)
    if mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC:
        from flagmega.abi.package.package_plan import task_recipe
        try:
            recipe = task_recipe(base.parameters, node.type, node_id=node.id)
        except (IRSchemaError, IRVerificationError, KeyError, TypeError, ValueError):
            # A mapping this node type cannot express is not a launch
            # choice; execution planning still reports it in context.
            recipe = None
        if (type(recipe) is TaskLaunchRecipe
                and recipe.program_kind is KernelProgramKind.PERSISTENT):
            mapping = dict(base.parameters["task_mapping"])
            variants.extend(
                LaunchGeometry(
                    task_mapping={**mapping,
                                  "max_ctas": cap},
                    base_candidate=base.id,
                ) for cap in _launch_cta_caps(recipe))
    seen: set[str] = set()
    unique = []
    for geometry in variants:
        identifier = geometry.candidate_id(geometry.base_candidate or base.id)
        if identifier not in seen:
            seen.add(identifier)
            unique.append(geometry)
    return tuple(unique)


def _declared_launch_values(declared: Mapping, name: str) -> tuple:
    values = declared.get(name, ())
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise IRSchemaError(f"launch_geometry.{name} must be a sequence of exact values.")
    return tuple(values)


def _launch_cta_caps(recipe: TaskLaunchRecipe) -> tuple[int, ...]:
    """Smaller caps down to 1/16 of the reviewed grid, then the full domain."""
    effective = recipe.grid_upper_bound[0]
    caps: list[int] = []
    for divisor in (2, 4, 8, 16):
        cap = max(effective // divisor, 1)
        if cap < effective and cap not in caps:
            caps.append(cap)
    tasks = recipe.task_count
    full_grid = tasks if isinstance(tasks, int) else tasks.maximum
    if full_grid is not None and effective < full_grid:
        caps.append(full_grid)
    return tuple(caps)
