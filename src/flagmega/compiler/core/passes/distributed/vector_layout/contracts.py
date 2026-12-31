# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Contracts."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.passes.distributed.vector_layout.dependencies import (
    _find_native_vector_dependencies,
    _find_specialized_vector_boundaries,
    _find_vector_compute_roots,
)
from flagmega.compiler.core.passes.distributed.vector_layout.rewrite import _rewrite_vectorized_nodes
from flagmega.compiler.core.passes.vectorize.contracts import (
    NATIVE_VECTOR_COMPUTE_OPS,
    retained_vectorization_roots,
    vectorization_root,
)
from flagmega.ir import DistributedType, DType, IRModule, Node, TensorType, VectorType, get_definition
from flagmega.ir.types.distributed_inference import tensor_of


def lower_vectorization_contracts(module: IRModule) -> IRModule:
    """Lower typed EGraph layouts to editable semantic schedule contracts.

    Compiler-internal Pack/Unpack nodes are removed, but the selected axes and
    lanes remain first-class metadata.  TIR selection must turn that metadata
    into an executable ``vector_schedule``; lowering rejects a missing one.
    """

    node_ids = {node.id for node in module.nodes}
    # Full configured models retain a large physical propagation graph after
    # distribution; small kernel/unit graphs use the established normalization
    # contract below unchanged.
    large_model = len(module.nodes) > 20_000
    native_vector_ops = NATIVE_VECTOR_COMPUTE_OPS
    native_vector_roots = retained_vectorization_roots(module)
    node_map = module.node_map
    # Constant recipes execute their selected physical Pack/Unpack expression
    # offline. Their internal nodes are storage computations, not removable
    # runtime schedule scaffolding, even when the originating vector root has
    # been retired or a later function ABI exposes an unannotated view of it.
    native_dependencies, distribution_adapters = _find_native_vector_dependencies(
        module, native_vector_ops, node_map, native_vector_roots, large_model
    )
    compute_roots = _find_vector_compute_roots(
        module, distribution_adapters, native_dependencies, native_vector_roots, node_ids
    )
    specialized_boundary_computes, specialized_vector_inputs = _find_specialized_vector_boundaries(module, node_map)
    internal = {
        node.id
        for node in module.nodes
        if node.metadata.get("vectorization_internal") is True and node.op not in distribution_adapters
        and node.id not in compute_roots and node.id not in specialized_boundary_computes.values()
        and node.id not in specialized_vector_inputs and vectorization_root(node) not in native_vector_roots
        and node.id not in native_dependencies
    }
    nodes = _emit_vector_boundary_rewrites(
        module,
        native_vector_roots,
        native_vector_ops,
        distribution_adapters,
        node_map,
        native_dependencies,
        node_ids,
        internal,
        compute_roots,
        specialized_boundary_computes,
        large_model,
    )
    live = {node.id for node in nodes}
    points = tuple(
        replace(point, owner=compute_roots.get(point.owner, point.owner)
                ) if point.owner is not None and compute_roots.get(point.owner, point.owner) in live else point
        for point in module.selection_points
        if point.owner is None or compute_roots.get(point.owner, point.owner) in live)
    point_ids = {point.id for point in points}
    selections = tuple(record for record in module.selections if record.point_id in point_ids)
    return replace(module, nodes=tuple(nodes), selection_points=points, selections=selections)


def _emit_vector_boundary_rewrites(
    module,
    native_vector_roots,
    native_vector_ops,
    distribution_adapters,
    node_map,
    native_dependencies,
    node_ids,
    internal,
    compute_roots,
    specialized_boundary_computes,
    large_model,
):
    nodes: list[Node] = []
    prepared_by_id: dict[str, Node] = {}
    native_producers: dict[str, str] = {}
    for node in module.nodes:
        root = vectorization_root(node)
        if root not in native_vector_roots or node.op not in native_vector_ops:
            continue
        previous = native_producers.get(root)
        if previous is None or node.metadata.get("vectorization_role") == "compute":
            native_producers[root] = node.id

    def prepared_input(value: str) -> Node:
        if value in prepared_by_id:
            return prepared_by_id[value]
        producer_id = native_producers.get(value)
        if producer_id is None or producer_id not in prepared_by_id:
            return module.node_map[value]
        producer = prepared_by_id[producer_id]
        axes = tuple(
            int(axis) for axis in producer.metadata.get(
                "selected_vector_axes",
                producer.metadata.get("vector_axes", ()),
            ))
        if not axes:
            raise ValueError(f"Native vector producer {producer.id!r} has no unpack axes.")
        definition = get_definition("tensors.repack")
        prepared_call = definition.prepare((producer, ), {"axes": axes})
        boundary = Node(
            id=value,
            op="tensors.repack",
            inputs=(producer.id, ),
            type=prepared_call.result_type,
            effect=prepared_call.effect,
            attrs=prepared_call.attrs,
            metadata={
                "introduced_by": "LowerVectorizationContracts",
                "vector_boundary": "native_to_semantic",
            },
        )
        nodes.append(boundary)
        prepared_by_id[value] = boundary
        return boundary

    semantic_boundaries: dict[tuple[str, tuple[int, ...]], Node] = {}

    def semantic_input(value: str) -> Node:
        actual = prepared_input(value)
        if not isinstance(actual.type,
                          (TensorType, DistributedType)) or not isinstance(tensor_of(actual.type).dtype, VectorType):
            return actual
        producer = actual
        visited: set[str] = set()
        # A real Boxing/ShardedView keeps the packed representation of its
        # native producer. It must survive, but a reconstructed scalar
        # semantic consumer needs an Unpack *after* this physical edge.
        # Following SSA (not vectorization_inputs provenance) also handles
        # hash-consed and shared bridges without changing their other uses.
        while producer.op in distribution_adapters and len(producer.inputs) == 1:
            if producer.id in visited:
                raise ValueError(f"Cycle while restoring semantic input {value!r}.")
            visited.add(producer.id)
            producer = prepared_by_id.get(producer.inputs[0], node_map.get(producer.inputs[0]))
            if producer is None:
                raise ValueError(f"Missing native producer for semantic input {value!r}.")
        axes = _semantic_unpack_axes(producer, node_map, native_dependencies, native_vector_ops, native_vector_roots)
        if axes is None:
            return actual
        if not axes:
            raise ValueError(f"Native vector producer {producer.id!r} has no semantic unpack axes.")
        key = (actual.id, axes)
        if key in semantic_boundaries:
            return semantic_boundaries[key]
        definition = get_definition("tensors.repack")
        call = definition.prepare((actual, ), {"axes": axes})
        boundary_id = f"{actual.id}.semantic"
        while boundary_id in node_ids or boundary_id in prepared_by_id:
            boundary_id += ".view"
        boundary = Node(boundary_id, "tensors.repack", (actual.id, ), call.result_type, call.effect, call.attrs,
                        {"introduced_by": "LowerVectorizationContracts", "vector_boundary": "native_to_semantic"})
        nodes.append(boundary)
        prepared_by_id[boundary.id] = boundary
        semantic_boundaries[key] = boundary
        return boundary

    _rewrite_vectorized_nodes(
        module,
        internal,
        distribution_adapters,
        compute_roots,
        node_map,
        prepared_input,
        prepared_by_id,
        nodes,
        specialized_boundary_computes,
        native_vector_roots,
        native_vector_ops,
        native_dependencies,
        large_model,
        semantic_input,
        node_ids,
    )
    return nodes


def _semantic_unpack_axes(producer, node_map, native_dependencies, native_vector_ops, native_vector_roots):
    if (producer.op == "tensors.repack" and "lanes" in producer.attrs and producer.id in native_dependencies
            and isinstance(tensor_of(node_map[producer.inputs[0]].type).dtype, DType)):
        lanes = tensor_of(producer.type).dtype.lanes
        return tuple(producer.attrs.get("axes", (producer.attrs.get("axis", -1),) * len(lanes)))
    if producer.op in native_vector_ops and vectorization_root(producer) in native_vector_roots:
        return tuple(int(axis) for axis in producer.metadata.get("selected_vector_axes",
                                                               producer.metadata.get("vector_axes", ())))
    if producer.op == "builtin.var" and "boundary_unpack_attrs" in producer.metadata:
        attrs = producer.metadata["boundary_unpack_attrs"]
        lanes = tensor_of(producer.type).dtype.lanes
        return tuple(attrs["axes"] if "axes" in attrs else (attrs["axis"],) * len(lanes))
    return None
