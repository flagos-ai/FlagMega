# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton lowering launch."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir.schemas.launch_geometry import LaunchGeometry


def _apply_launch_geometry(module, node, point, selections, candidate_id, parameters):
    """Apply one selected launch variant after data ownership is frozen.

    The launch surface is separate from ``tir.<node>``: a geometry records
    the TIR candidate it was proposed for and only changes launch knobs.
    """
    try:
        record = selections[point.id]
    except KeyError as error:
        raise IRVerificationError(
            f"Launch selection point {point.id!r} has no applied selection.",
            stage=module.stage,
            node_id=node.id,
        ) from error
    if record.candidate_id == "default":
        return {}
    candidate = next((value for value in point.candidates if value.id == record.candidate_id), None)
    if candidate is None:
        raise IRVerificationError(
            f"Launch selection point {point.id!r} has no candidate {record.candidate_id!r}.",
            stage=module.stage,
            node_id=node.id,
        )
    try:
        geometry = LaunchGeometry.from_data(candidate.parameters["geometry"])
    except (KeyError, IRSchemaError) as error:
        raise IRVerificationError(
            f"Launch candidate {record.candidate_id!r} has no valid geometry.",
            stage=module.stage,
            node_id=node.id,
        ) from error
    if geometry.base_candidate is not None and geometry.base_candidate != candidate_id:
        base_selection = selections.get(f"tir.{node.id}")
        if (record.origin == "default-policy" and base_selection is not None
                and base_selection.origin != "default-policy"):
            # The base override takes precedence over an automatic geometry.
            return {}
        raise IRVerificationError(
            f"Launch geometry {record.candidate_id!r} was proposed for candidate "
            f"{geometry.base_candidate!r}, but {point.id!r} resolves to {candidate_id!r}.",
            stage=module.stage,
            node_id=node.id,
        )
    if geometry.num_warps is not None:
        required = parameters.get("compute_num_warps", 1)
        required = required if type(required) is int and required > 0 else 1
        if geometry.num_warps < required:
            raise IRVerificationError(
                f"Launch geometry {record.candidate_id!r} uses {geometry.num_warps} warps, "
                f"below the {required} required by candidate {candidate_id!r}.",
                stage=module.stage,
                node_id=node.id,
            )
    updates: dict[str, object] = {}
    if geometry.num_warps is not None:
        updates["kernel_num_warps"] = geometry.num_warps
    if geometry.maxnreg is not None:
        updates["kernel_maxnreg"] = geometry.maxnreg
    if geometry.cluster_size is not None:
        updates["kernel_cluster_size"] = geometry.cluster_size
    for key, value in updates.items():
        if key in node.metadata and node.metadata[key] != value:
            raise IRVerificationError(
                f"Launch geometry {record.candidate_id!r} conflicts with kernel metadata "
                f"{key}={node.metadata[key]!r}.",
                stage=module.stage,
                node_id=node.id,
            )
    _apply_task_mapping_contract(geometry, module, node, parameters, record)
    if geometry.cluster_size is not None and isinstance(parameters.get("task_mapping"), Mapping):
        from flagmega.ir.schemas.launch_recipe import TASK_LAUNCH_SCHEMA, TaskLaunchRecipe

        current = dict(parameters["task_mapping"])
        if current.get("schema") == TASK_LAUNCH_SCHEMA and "work_size" in current:
            if geometry.cluster_size == 1:
                current.pop("cluster_size", None)
            else:
                current["cluster_size"] = geometry.cluster_size
            try:
                TaskLaunchRecipe.from_data(current)
            except IRSchemaError as error:
                raise IRVerificationError(
                    f"Launch geometry {record.candidate_id!r} has incompatible cluster_size "
                    f"for its task mapping: {error}",
                    stage=module.stage,
                    node_id=node.id,
                ) from error
            parameters["task_mapping"] = current
    return updates


def _apply_task_mapping_contract(geometry, module, node, parameters, record):
    if geometry.task_mapping is not None:
        from flagmega.ir.schemas.execution_mesh import ExecutionMeshKind, effective_execution_mesh
        from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

        mesh = effective_execution_mesh(module, node)
        if mesh is None or mesh.kind is not ExecutionMeshKind.DYNAMIC:
            raise IRVerificationError(
                "A task-mapping launch geometry requires a dynamic execution mesh.",
                stage=module.stage,
                node_id=node.id,
            )
        current = parameters.get("task_mapping")
        if not isinstance(current, Mapping):
            raise IRVerificationError(
                f"Launch geometry {record.candidate_id!r} changes a task mapping the "
                "selected implementation does not own.",
                stage=module.stage,
                node_id=node.id,
            )
        base_mapping = {key: value for key, value in current.items() if key != "max_ctas"}
        variant_mapping = {key: value for key, value in geometry.task_mapping.items() if key != "max_ctas"}
        if base_mapping != variant_mapping:
            raise IRVerificationError(
                f"Launch geometry {record.candidate_id!r} changes more than the CTA cap.",
                stage=module.stage,
                node_id=node.id,
            )
        if set(geometry.task_mapping) != {"schema", "program_kind", "max_ctas", "ctas_per_sm"}:
            try:
                recipe = TaskLaunchRecipe.from_data(geometry.task_mapping)
            except (IRSchemaError, KeyError, TypeError, ValueError) as error:
                raise IRVerificationError(
                    f"Launch geometry {record.candidate_id!r} has an invalid task mapping.",
                    stage=module.stage,
                    node_id=node.id,
                ) from error
            if type(recipe) is not TaskLaunchRecipe:
                raise IRVerificationError(
                    f"Launch geometry {record.candidate_id!r} does not refine the base task mapping.",
                    stage=module.stage,
                    node_id=node.id,
                )
        parameters["task_mapping"] = dict(geometry.task_mapping)
