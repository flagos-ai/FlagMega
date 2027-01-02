# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Immutable module and per-function checkpoint views."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from flagmega.errors import IRSchemaError
from flagmega.ir.core.attributes import _freeze_mapping, _to_data
from flagmega.ir.core.node import Function, Node
from flagmega.ir.core.selection_records import ProvenanceRecord, SelectionPoint, SelectionRecord
from flagmega.ir.schemas.constant_recipe import ConstantRecipe
from flagmega.ir.schemas.execution_mesh import normalize_execution_mesh_metadata

IR_VERSION = 1

if TYPE_CHECKING:
    from flagmega.ir.tir import ExecutionFunction, KernelDefinition, PrimFunction
    from flagmega.ir.tir.heterogeneous import HeterogeneousPlan, HeterogeneousProgram

def _new_semantic_hash_cache():
    from flagmega.ir.core.model import _SemanticHashCache

    return _SemanticHashCache()


def _new_verification_cache():
    from flagmega.ir.core.model import _LocalGraphVerificationCache

    return _LocalGraphVerificationCache()


@dataclass(frozen=True)
class IRModule:
    dialect: str
    stage: str
    nodes: tuple[Node, ...]
    functions: tuple[Function, ...]
    entry: str
    prim_functions: tuple[PrimFunction, ...] = ()
    execution_functions: tuple[ExecutionFunction, ...] = ()
    kernel_definitions: tuple[KernelDefinition, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    constant_recipes: tuple[ConstantRecipe, ...] = ()
    selection_points: tuple[SelectionPoint, ...] = ()
    selections: tuple[SelectionRecord, ...] = ()
    provenance: tuple[ProvenanceRecord, ...] = ()
    ir_version: int = IR_VERSION
    heterogeneous_plans: tuple[HeterogeneousPlan, ...] = ()
    heterogeneous_programs: tuple[HeterogeneousProgram, ...] = ()
    _semantic_hash_cache: Any = field(default_factory=_new_semantic_hash_cache, compare=False, repr=False)
    _verification_cache: Any = field(default_factory=_new_verification_cache, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "functions", tuple(self.functions))
        object.__setattr__(self, "prim_functions", tuple(self.prim_functions))
        object.__setattr__(self, "execution_functions", tuple(self.execution_functions))
        object.__setattr__(self, "heterogeneous_plans", tuple(self.heterogeneous_plans))
        object.__setattr__(self, "heterogeneous_programs", tuple(self.heterogeneous_programs))
        object.__setattr__(self, "kernel_definitions", tuple(self.kernel_definitions))
        object.__setattr__(self, "metadata", _freeze_mapping(normalize_execution_mesh_metadata(self.metadata)))
        object.__setattr__(self, "constant_recipes", tuple(self.constant_recipes))
        object.__setattr__(self, "selection_points", tuple(self.selection_points))
        object.__setattr__(self, "selections", tuple(self.selections))
        object.__setattr__(self, "provenance", tuple(self.provenance))
        if self.ir_version != IR_VERSION:
            raise IRSchemaError(f"Unsupported FlagMega IR version {self.ir_version}; expected {IR_VERSION}.")

    @cached_property
    def node_map(self) -> Mapping[str, Node]:
        # Passes replace the immutable module on edits. Share its index until
        # then, without exposing a mutable backdoor into verification/matching.
        return MappingProxyType({node.id: node for node in self.nodes})

    # The module is immutable, so every derived index is shared for its
    # lifetime like ``node_map``.  Rebuilding them per access turns any
    # per-node lookup inside a pass into a scan of the whole callable table.
    @cached_property
    def function_map(self) -> Mapping[str, Function]:
        return MappingProxyType({function.name: function for function in self.functions})

    @cached_property
    def prim_function_map(self) -> Mapping[str, PrimFunction]:
        return MappingProxyType({function.name: function for function in self.prim_functions})

    @cached_property
    def kernel_callable_map(self) -> Mapping[str, Any]:
        """Kernel contracts, including pre-bufferization legacy PrimFunctions."""
        return MappingProxyType(
            {value.name: value for value in (*self.prim_functions, *self.kernel_definitions)})

    @cached_property
    def execution_function_map(self) -> Mapping[str, ExecutionFunction]:
        return MappingProxyType(
            {function.name: function for function in self.execution_functions})

    @cached_property
    def selection_map(self) -> Mapping[str, SelectionRecord]:
        return MappingProxyType({record.point_id: record for record in self.selections})

    def semantic_data(self) -> dict[str, object]:
        data = {
            "ir_version": self.ir_version,
            "dialect": self.dialect,
            "stage": self.stage,
            "nodes": [node.to_data() for node in self.nodes],
            "functions": [function.to_data() for function in self.functions],
            "entry": self.entry,
            "metadata": _to_data(self.metadata),
            "constant_recipes": [value.to_data() for value in self.constant_recipes],
            "selection_points": [value.to_data() for value in self.selection_points],
            "selections": [value.to_data() for value in self.selections],
        }
        # Backward-compatible additive schema: omitting the empty field keeps
        # existing editable v1 checkpoint hashes stable.
        if self.prim_functions:
            data["prim_functions"] = [value.to_data() for value in self.prim_functions]
        if self.kernel_definitions:
            data["kernel_definitions"] = [value.to_data() for value in self.kernel_definitions]
        if self.execution_functions:
            data["execution_functions"] = [
                value.to_data() for value in self.execution_functions
            ]
        for name in ("heterogeneous_plans", "heterogeneous_programs"):
            if getattr(self, name):
                data[name] = [value.to_data() for value in getattr(self, name)]
        return data

    @cached_property
    def semantic_hash(self) -> str:
        return self._semantic_hash_cache.compute(self)

    def to_data(self) -> dict[str, object]:
        data = self.semantic_data()
        data["provenance"] = [value.to_data() for value in self.provenance]
        return data

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> IRModule:
        from flagmega.ir.tir import tir_from_data

        return cls(
            dialect=str(data["dialect"]),
            stage=str(data["stage"]),
            nodes=tuple(Node.from_data(value) for value in data.get("nodes", ())),
            functions=tuple(Function.from_data(value) for value in data.get("functions", ())),
            entry=str(data["entry"]),
            prim_functions=tuple(tir_from_data(value) for value in data.get("prim_functions", ())),
            kernel_definitions=tuple(tir_from_data(value) for value in data.get("kernel_definitions", ())),
            execution_functions=tuple(
                tir_from_data(value) for value in data.get("execution_functions", ())
            ),
            heterogeneous_plans=tuple(tir_from_data(value) for value in data.get("heterogeneous_plans", ())),
            heterogeneous_programs=tuple(tir_from_data(value) for value in data.get("heterogeneous_programs", ())),
            metadata=data.get("metadata", {}),
            constant_recipes=tuple(ConstantRecipe.from_data(value) for value in data.get("constant_recipes", ())),
            selection_points=tuple(SelectionPoint.from_data(value) for value in data.get("selection_points", ())),
            selections=tuple(SelectionRecord.from_data(value) for value in data.get("selections", ())),
            provenance=tuple(ProvenanceRecord.from_data(value) for value in data.get("provenance", ())),
            ir_version=int(data.get("ir_version", IR_VERSION)),
        )


def function_module(
    module: IRModule,
    function_name: str,
    *,
    include_unreferenced: bool = False,
    preserve_local_unreferenced: bool = False,
) -> IRModule:
    """Return a self-contained module containing one function's node closure.

    Pass dumps use this view so ``Before``/``After`` directories contain one
    executable Python checkpoint per function, matching nncase's dump model.
    """

    try:
        function = module.function_map[function_name]
    except KeyError as error:
        raise IRSchemaError(f"Unknown function {function_name!r} in module {module.entry!r}.") from error
    node_map = module.node_map

    def closure(value: Function) -> set[str]:
        result = set(value.parameters)
        pending = list(value.outputs)
        while pending:
            node_id = pending.pop()
            if node_id in result:
                continue
            try:
                node = node_map[node_id]
            except KeyError as error:
                raise IRSchemaError(
                    f"Function {value.name!r} references missing node {node_id!r}.") from error
            result.add(node_id)
            pending.extend(node.inputs)
        return result

    reachable = closure(function)
    if preserve_local_unreferenced:
        # Explicit diagnostic mode: preserve dead projections beside the live
        # callee values they reference. Executable per-function closure users
        # retain the default behavior.
        from flagmega.ir.serde.print_symbols import function_node_scopes
        scoped = function_node_scopes(module)[function_name]
        reachable.update(node.id for node in scoped)
    if module.constant_recipes:
        # Constant recipes are module-level artifact data.  Keep every exported
        # leaf in each per-function dump so the standalone function checkpoint
        # remains globally verifiable even when a recipe is shared by, or only
        # consumed from, another function.
        reachable.update(
            node.id for node in module.nodes
            if node.op == "builtin.const_asset"
            or (node.op == "tir.buffer" and "constant_recipe" in node.metadata)
        )
    if include_unreferenced and not preserve_local_unreferenced:
        referenced = set().union(*(closure(value) for value in module.functions))
        reachable.update(node_map.keys() - referenced)
    nodes = tuple(node for node in module.nodes if node.id in reachable)
    points = tuple(
        point for point in module.selection_points
        if point.owner is None or point.owner in reachable
    )
    point_ids = {point.id for point in points}
    selections = tuple(record for record in module.selections if record.point_id in point_ids)
    signatures = {
        value.name: {
            "parameters": tuple(node_map[node_id].type for node_id in value.parameters),
            "outputs": tuple(node_map[node_id].type for node_id in value.outputs),
        }
        for value in module.functions
    }
    metadata = dict(module.metadata)
    if "function_signatures" not in metadata:
        metadata["function_signatures"] = signatures
        metadata["_dump_synthesized_function_signatures"] = True
    # ExecutionFunction schedules form one interprocedural closure and are
    # intentionally duplicated in every per-function checkpoint.  Mark the
    # graph view as a fragment so verification can distinguish this explicit
    # dump contract from an accidentally mismatched ordinary module.
    metadata["_dump_function_fragment"] = True
    return IRModule(
        dialect=module.dialect,
        stage=module.stage,
        nodes=nodes,
        functions=(function,),
        entry=function.name,
        prim_functions=module.prim_functions,
        kernel_definitions=module.kernel_definitions,
        execution_functions=module.execution_functions,
        heterogeneous_plans=module.heterogeneous_plans,
        heterogeneous_programs=module.heterogeneous_programs,
        metadata=metadata,
        constant_recipes=module.constant_recipes,
        selection_points=points,
        selections=selections,
        provenance=module.provenance,
        ir_version=module.ir_version,
    )


def remove_unused_nodes(module: IRModule) -> IRModule:
    """Keep function IO, effectful nodes and their transitive dependencies."""
    required = {
        node_id
        for function in module.functions
        for node_id in (*function.parameters, *function.outputs)
    }
    required.update(node.id for node in module.nodes if not node.effect.is_pure)
    node_map = module.node_map
    pending = list(required)
    while pending:
        node_id = pending.pop()
        for input_id in node_map[node_id].inputs:
            if input_id not in required:
                required.add(input_id)
                pending.append(input_id)
    if len(required) == len(module.nodes):
        return module
    representatives: dict[str, str] = {}
    for node in module.nodes:
        if node.id not in required:
            continue
        for key in ("selection_owner_for", "vectorization_root"):
            if key in node.metadata:
                # The last surviving node is the outermost representative in
                # topological order.  This preserves the pre-existing
                # vectorization-owner contract when a rewrite introduces
                # several helpers for the same logical root.
                representatives[str(node.metadata[key])] = node.id
    points = tuple(
        replace(point, owner=representatives[point.owner])
        if point.owner is not None and point.owner not in required and point.owner in representatives
        else point
        for point in module.selection_points
        if point.owner is None or point.owner in required or point.owner in representatives
    )
    point_ids = {point.id for point in points}
    return replace(
        module,
        nodes=tuple(node for node in module.nodes if node.id in required),
        selection_points=points,
        selections=tuple(record for record in module.selections if record.point_id in point_ids),
    )
