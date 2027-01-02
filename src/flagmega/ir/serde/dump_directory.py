# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical executable Python serialization for FlagMega IR."""

from __future__ import annotations

from collections.abc import Mapping
from heapq import heappop, heappush
from pathlib import Path

from flagmega.errors import CheckpointError
from flagmega.ir.core.model import (
    IRModule,
    Node,
    SelectionPoint,
    SelectionRecord,
)
from flagmega.ir.core.verify import verify_module


def _load_dump_directory(directory: Path) -> IRModule:
    from flagmega.ir.serde.python_ir import FunctionDumpInfo, _execute_checkpoint
    checkpoints = sorted(path for path in directory.glob("*.py") if not path.name.startswith("."))
    if not checkpoints:
        raise CheckpointError(f"IR dump directory contains no function checkpoints: {directory}.")
    loaded: list[tuple[FunctionDumpInfo, IRModule, Path]] = []
    for checkpoint in checkpoints:
        module, namespace = _execute_checkpoint(checkpoint)
        info = namespace.get("DUMP_INFO")
        if not isinstance(info, FunctionDumpInfo):
            raise CheckpointError(
                f"Function checkpoint {checkpoint} must define DUMP_INFO: fm.FunctionDumpInfo "
                "when loaded as a directory.")
        if len(module.functions) != 1 or module.functions[0].name != info.function_name:
            raise CheckpointError(
                f"Function checkpoint {checkpoint} does not match DUMP_INFO function {info.function_name!r}.")
        loaded.append((info, module, checkpoint))

    first_info, first_module, _ = loaded[0]
    if first_info.function_count != len(loaded):
        raise CheckpointError(
            f"IR dump directory {directory} expected {first_info.function_count} function files, "
            f"found {len(loaded)}.")
    common_info = (
        first_info.module_entry,
        first_info.function_count,
        first_info.module_semantic_hash,
        first_info.node_order,
        first_info.selection_point_order,
        first_info.selection_order,
    )
    common_module = (
        first_module.ir_version,
        first_module.dialect,
        first_module.stage,
        first_module.metadata,
        first_module.constant_recipes,
        first_module.provenance,
        first_module.prim_functions,
        first_module.kernel_definitions,
        first_module.execution_functions,
        first_module.heterogeneous_plans,
        first_module.heterogeneous_programs,
    )
    indices: set[int] = set()
    names: set[str] = set()
    for info, module, checkpoint in loaded:
        if (
            info.module_entry,
            info.function_count,
            info.module_semantic_hash,
            info.node_order,
            info.selection_point_order,
            info.selection_order,
        ) != common_info:
            raise CheckpointError(f"Function checkpoint {checkpoint} has conflicting dump identity/order metadata.")
        if (
            module.ir_version,
            module.dialect,
            module.stage,
            module.metadata,
            module.constant_recipes,
            module.provenance,
            module.prim_functions,
            module.kernel_definitions,
            module.execution_functions,
            module.heterogeneous_plans,
            module.heterogeneous_programs,
        ) != common_module:
            raise CheckpointError(f"Function checkpoint {checkpoint} has conflicting module metadata.")
        if info.function_index in indices or info.function_name in names:
            raise CheckpointError(f"IR dump directory {directory} contains duplicate function identity/index.")
        indices.add(info.function_index)
        names.add(info.function_name)
    if indices != set(range(first_info.function_count)):
        raise CheckpointError(f"IR dump directory {directory} function indices are not contiguous.")

    loaded.sort(key=lambda item: item[0].function_index)
    nodes_by_id: dict[str, Node] = {}
    observed_nodes: list[str] = []
    points_by_id: dict[str, SelectionPoint] = {}
    observed_points: list[str] = []
    selections_by_id: dict[str, SelectionRecord] = {}
    observed_selections: list[str] = []
    functions = []
    for _info, module, checkpoint in loaded:
        functions.append(module.functions[0])
        _merge_unique(nodes_by_id, observed_nodes, module.nodes, lambda value: value.id, checkpoint)
        _merge_unique(
            points_by_id,
            observed_points,
            module.selection_points,
            lambda value: value.id,
            checkpoint,
        )
        _merge_unique(
            selections_by_id,
            observed_selections,
            module.selections,
            lambda value: value.point_id,
            checkpoint,
        )
    if first_info.module_entry not in {function.name for function in functions}:
        raise CheckpointError(
            f"IR dump directory {directory} entry function {first_info.module_entry!r} is missing.")

    merged_metadata = dict(first_module.metadata)
    merged_metadata.pop("_dump_function_fragment", None)
    if merged_metadata.pop("_dump_synthesized_function_signatures", False):
        merged_metadata.pop("function_signatures", None)
    merged = IRModule(
        dialect=first_module.dialect,
        stage=first_module.stage,
        nodes=_topological_nodes(nodes_by_id, first_info.node_order, observed_nodes, directory),
        functions=tuple(functions),
        entry=first_info.module_entry,
        prim_functions=first_module.prim_functions,
        kernel_definitions=first_module.kernel_definitions,
        execution_functions=first_module.execution_functions,
        heterogeneous_plans=first_module.heterogeneous_plans,
        heterogeneous_programs=first_module.heterogeneous_programs,
        metadata=merged_metadata,
        constant_recipes=first_module.constant_recipes,
        selection_points=tuple(
            points_by_id[key]
            for key in _stable_order(points_by_id, first_info.selection_point_order, observed_points)
        ),
        selections=tuple(
            selections_by_id[key]
            for key in _stable_order(selections_by_id, first_info.selection_order, observed_selections)
        ),
        provenance=first_module.provenance,
        ir_version=first_module.ir_version,
    )
    return verify_module(merged)


def _merge_unique(target, observed, values, key_of, checkpoint: Path) -> None:
    for value in values:
        key = key_of(value)
        existing = target.get(key)
        if existing is not None and existing != value:
            raise CheckpointError(f"Function checkpoint {checkpoint} conflicts on shared IR object {key!r}.")
        if existing is None:
            target[key] = value
            observed.append(key)


def _stable_order(values: Mapping[str, object], original: tuple[str, ...], observed: list[str]) -> tuple[str, ...]:
    original_present = [key for key in original if key in values]
    original_set = set(original_present)
    return (*original_present, *(key for key in observed if key not in original_set))


def _topological_nodes(
    nodes: Mapping[str, Node],
    original: tuple[str, ...],
    observed: list[str],
    directory: Path,
) -> tuple[Node, ...]:
    original_rank = {key: index for index, key in enumerate(original)}
    observed_rank = {key: index for index, key in enumerate(observed)}
    indegree = {key: 0 for key in nodes}
    consumers: dict[str, set[str]] = {key: set() for key in nodes}
    for node in nodes.values():
        for input_id in set(node.inputs):
            if input_id not in nodes:
                raise CheckpointError(
                    f"IR dump directory {directory} node {node.id!r} references missing input {input_id!r}.")
            indegree[node.id] += 1
            consumers[input_id].add(node.id)

    ready: list[tuple[int, int, str]] = []
    for key, degree in indegree.items():
        if degree == 0:
            rank = original_rank.get(key)
            heappush(ready, (0 if rank is not None else 1, rank if rank is not None else observed_rank[key], key))
    ordered: list[Node] = []
    while ready:
        _, _, key = heappop(ready)
        ordered.append(nodes[key])
        for consumer in consumers[key]:
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                rank = original_rank.get(consumer)
                heappush(
                    ready,
                    (0 if rank is not None else 1, rank if rank is not None else observed_rank[consumer], consumer),
                )
    if len(ordered) != len(nodes):
        raise CheckpointError(f"IR dump directory {directory} contains a cycle after function merge.")
    return tuple(ordered)
