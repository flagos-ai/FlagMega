# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rewrite."""

from __future__ import annotations

from dataclasses import replace

from flagmega.ir import DistributedType, Node, TensorType, VectorType, get_definition
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.passes.distributed.vector_layout.compute import _rewrite_vector_compute
from flagmega.passes.vectorize.contracts import vectorization_root

_DISTRIBUTION_ADAPTER_OPS = frozenset({
    "distributed.boxing",
    "distributed.force_boxing",
    "distributed.sharded_view",
})


def _rewrite_vectorized_nodes(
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
):
    for node in module.nodes:
        if node.id in internal:
            continue
        if node.op in distribution_adapters:
            _rewrite_partition_adapter(node, compute_roots, internal, node_map, prepared_input, prepared_by_id, nodes)
            continue
        if node.id in specialized_boundary_computes.values():
            metadata = {
                key: value
                for key, value in node.metadata.items()
                if not str(key).startswith("vectorization_")
                and key not in {"vectorized_from", "vector_axes", "vector_lanes"}
            }
            metadata.update({
                "selected_vectorization": str(node.metadata["vectorization_candidate"]),
                "selected_vector_axes": tuple(int(value) for value in node.metadata["vector_axes"]),
                "selected_vector_lanes": tuple(int(value) for value in node.metadata["vector_lanes"]),
                "prepared_from_vectorization": True,
            })
            prepared = replace(node, metadata=metadata)
            nodes.append(prepared)
            prepared_by_id[prepared.id] = prepared
            continue
        if node.id in specialized_boundary_computes:
            metadata = {
                key: value
                for key, value in node.metadata.items()
                if not str(key).startswith("vectorization_")
                and key not in {"vectorized_from", "vector_axes", "vector_lanes"}
            }
            metadata.update({
                "introduced_by": "LowerVectorizationContracts",
                "vector_boundary": "specialized_semantic_to_logical",
            })
            prepared = replace(node, metadata=metadata)
            nodes.append(prepared)
            prepared_by_id[prepared.id] = prepared
            continue
        current_vector_root = vectorization_root(node)
        if (current_vector_root in native_vector_roots and node.op in native_vector_ops
                and node.metadata.get("vectorization_candidate") is not None):
            prepared = replace(
                node,
                metadata={
                    **dict(node.metadata),
                    "selected_vectorization": str(node.metadata["vectorization_candidate"]),
                    "selected_vector_axes": tuple(int(value) for value in node.metadata["vector_axes"]),
                    "selected_vector_lanes": tuple(int(value) for value in node.metadata["vector_lanes"]),
                    "prepared_from_vectorization": True,
                },
            )
            nodes.append(prepared)
            prepared_by_id[prepared.id] = prepared
            continue
        if (node.op == "builtin.get_item" and len(node.inputs) == 1):
            # Tuple projections are structural even when a function-boundary
            # or combine rewrite preserves the provenance of the semantic op
            # they replaced.  Never reinterpret a tuple input as that op.
            # A combine's value projection still denotes the replaced Add
            # boundary, so publish its vector contract for fused-provider
            # legality checks. Other fields (for example threaded NormStats)
            # remain ordinary structural projections.
            metadata = dict(node.metadata)
            parent = module.node_map[node.inputs[0]]
            candidate = (metadata.get("vectorization_candidate") if parent.op in {
                "ftt.add_norm_stats",
                "ftt.matmul_norm_stats"} and int(node.attrs.get("index", -1)) == 0 else None)
            if candidate is not None:
                metadata.update({
                    "selected_vectorization": str(candidate),
                    "selected_vector_axes": tuple(int(value) for value in metadata["vector_axes"]),
                    "selected_vector_lanes": tuple(int(value) for value in metadata["vector_lanes"]),
                    "prepared_from_vectorization": True,
                })
            prepared = replace(node, metadata=metadata)
            nodes.append(prepared)
            prepared_by_id[prepared.id] = prepared
            continue
        if node.id in native_dependencies:
            # A selected native vector op consumes this exact typed value.
            # Its own semantic provenance may name a different logical root;
            # dependency reachability, rather than that annotation, owns the
            # value's lifetime after AutoDistribution inserts bridge nodes.
            nodes.append(node)
            prepared_by_id[node.id] = node
            continue
        if (
            node.metadata.get("vectorized_from") is not None
            and node.op in {"tensors.unpack", "tensors.bitcast"}
        ):
            # These are explicit scalar/vector representation boundaries in
            # the selected expression. Reconstructing the producer semantic
            # op in their place would erase the boundary and feed a later
            # physical Pack with an already vector-typed value.
            prepared = replace(
                node,
                inputs=tuple(compute_roots.get(value, value) for value in node.inputs),
            )
            nodes.append(prepared)
            prepared_by_id[prepared.id] = prepared
            continue
        if (
            (node.id in native_vector_roots or current_vector_root in native_vector_roots)
            and node.metadata.get("vectorized_from") is not None
        ):
            # Keep the typed-vector result boundary (usually Unpack) as an
            # explicit zero-copy view.  Its native compute node above owns the
            # executable vector schedule.
            nodes.append(node)
            prepared_by_id[node.id] = node
            continue
        vectorized_from = node.metadata.get("vectorized_from")
        if vectorized_from is None:
            _rewrite_unmarked_vector_node(large_model, node, compute_roots, nodes, prepared_by_id, node_map)
            continue
        _rewrite_vector_compute(
            node, vectorized_from, module, compute_roots, semantic_input, large_model, node_ids, prepared_by_id, nodes
        )
        continue


def _rewrite_partition_adapter(node, compute_roots, internal, node_map, prepared_input, prepared_by_id, nodes):
    # Boundary layout propagation retains the replaced expression's
    # provenance. Boxing and ShardedView are real physical edges, not
    # vector compute wrappers: never re-execute that semantic op on
    # an already-computed value (notably partial NormStats).
    prepared = replace(
        node,
        inputs=tuple(compute_roots.get(value, value) for value in node.inputs),
    )
    # A real reshard may sit between a removable schedule Pack and
    # its scalar semantic consumer. Removing only Pack leaves the
    # adapter's vector dtype/shape on a scalar edge. Commute its exact
    # coordinate contract through each removed Pack; Unpack inference
    # scales every split unit, retaining the collective/view itself.
    source_id = node.inputs[0] if len(node.inputs) == 1 else None
    while source_id in internal and node_map[source_id].op == "tensors.pack":
        pack = node_map[source_id]
        axes = pack.attrs.get("axes", (pack.attrs.get("axis", -1), ))
        target_type = get_definition("tensors.unpack").infer_type((prepared, ), {"axes": axes})
        source_id = pack.inputs[0]
        actual = prepared_input(compute_roots.get(source_id, source_id))
        definition = get_definition(node.op)
        attrs = definition.normalize_attrs({**node.attrs, "new_type": target_type})
        prepared = replace(prepared, inputs=(actual.id,),
                           type=definition.infer_type((actual,), attrs), attrs=attrs)
    # Scalarizing a propagated helper (for example a reshape) rewrites
    # the value this adapter reads, but an adapter names one logical
    # tensor on both sides, so it cannot absorb that dtype change.
    # Restoring the vector representation it was typed for is a type
    # invariant of the rewrite above, not a large-model policy: gating
    # it on graph size leaves a reshard relating a vector type to a
    # scalar source, which ``sharded_view_error`` rejects.
    if len(prepared.inputs) == 1:
        source = prepared_by_id.get(prepared.inputs[0], node_map.get(prepared.inputs[0]))
        target_tensor = (
            None if not isinstance(prepared.type, (TensorType, DistributedType))
            else tensor_of(prepared.type)
        )
        source_tensor = (
            None if source is None or not isinstance(source.type, (TensorType, DistributedType))
            else tensor_of(source.type)
        )
        if (
            source is not None
            and source_tensor is not None
            and target_tensor is not None
            and isinstance(target_tensor.dtype, VectorType)
            and not isinstance(source_tensor.dtype, VectorType)
        ):
            axes = tuple(range(
                source_tensor.rank - len(target_tensor.dtype.lanes),
                source_tensor.rank,
            ))
            pack_definition = get_definition("tensors.pack")
            packed = pack_definition.prepare(
                (source,), {"axes": axes, "lanes": target_tensor.dtype.lanes}
            )
            pack_id = f"{prepared.id}.semantic_input.pack"
            pack = Node(
                pack_id,
                "tensors.pack",
                (source.id,),
                packed.result_type,
                packed.effect,
                packed.attrs,
                {"introduced_by": "LowerVectorizationContracts", "vector_boundary": "semantic_to_vector"},
            )
            nodes.append(pack)
            prepared_by_id[pack.id] = pack
            prepared = replace(prepared, inputs=(pack.id,))
    nodes.append(prepared)
    prepared_by_id[prepared.id] = prepared


def _rewrite_unmarked_vector_node(large_model, node, compute_roots, nodes, prepared_by_id, node_map):
    if not large_model:
        prepared = replace(
            node,
            id=compute_roots.get(node.id, node.id),
            inputs=tuple(compute_roots.get(value, value) for value in node.inputs),
        )
        nodes.append(prepared)
        prepared_by_id[prepared.id] = prepared
        return
    semantic_edges: list[str] = []
    for input_index, value in enumerate(node.inputs):
        mapped = compute_roots.get(value, value)
        actual = prepared_by_id.get(mapped)
        if actual is None:
            actual = node_map[value]
        original = node_map[value]
        if not isinstance(actual.type, (TensorType, DistributedType)) or not isinstance(
            original.type, (TensorType, DistributedType)
        ):
            semantic_edges.append(mapped)
            continue
        actual_tensor = tensor_of(actual.type)
        original_tensor = tensor_of(original.type)
        if (
            isinstance(actual_tensor.dtype, VectorType)
            and not isinstance(original_tensor.dtype, VectorType)
        ):
            axes = tuple(int(axis) for axis in original.metadata.get(
                "vector_axes",
                actual.metadata.get("selected_vector_axes", ()),
            ))
            if not axes:
                axes = tuple(range(
                    actual_tensor.rank - len(actual_tensor.dtype.lanes),
                    actual_tensor.rank,
                ))
            definition = get_definition("tensors.unpack")
            unpacked = definition.prepare((actual,), {"axes": axes})
            boundary_id = f"{node.id}.semantic_input{input_index}.unpack"
            boundary = Node(
                boundary_id,
                "tensors.unpack",
                (actual.id,),
                unpacked.result_type,
                unpacked.effect,
                unpacked.attrs,
                {"introduced_by": "LowerVectorizationContracts", "vector_boundary": "vector_to_semantic"},
            )
            nodes.append(boundary)
            prepared_by_id[boundary.id] = boundary
            semantic_edges.append(boundary.id)
        else:
            semantic_edges.append(mapped)
    prepared = replace(
        node,
        id=compute_roots.get(node.id, node.id),
        inputs=tuple(semantic_edges),
    )
    nodes.append(prepared)
    prepared_by_id[prepared.id] = prepared
    return
