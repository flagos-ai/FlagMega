# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compute."""

from __future__ import annotations

from dataclasses import replace

from flagmega.ir import IRModule, Node, VectorType, get_definition
from flagmega.ir.types.distributed_inference import tensor_of


def _rewrite_vector_compute(
    node, vectorized_from, module, compute_roots, semantic_input, large_model, node_ids, prepared_by_id, nodes
):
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
    })
    semantic_op = str(vectorized_from)
    semantic_inputs = _recover_semantic_inputs(
        node,
        module,
        compute_roots=compute_roots,
    )
    semantic_attrs = dict(node.metadata.get("vectorization_attrs", {}))
    input_nodes = tuple(semantic_input(value) for value in semantic_inputs)
    # Vectorization recipes retain the original logical attributes, while
    # the current node carries the packed physical shape used by its
    # vector type. Shape/coordinate attributes must follow that physical
    # tensor when the semantic consumer is reconstructed; otherwise a
    # vector-lane shape is applied once more and reshape/slice inference
    # changes the element count.
    if large_model and semantic_op in {
        "tensors.reshape", "tensors.broadcast_to", "tensors.slice",
        "tensors.slice_to_shape", "tensors.pad",
    }:
        # semantic_input may have inserted an Unpack for a native vector
        # producer. In that case the original scalar shape is required;
        # if the semantic edge remains vector-typed, use the packed shape
        # carried by the current node.
        vector_input = any(
            isinstance(tensor_of(value.type).dtype, VectorType)
            for value in input_nodes
        )
        if vector_input:
            axes = tuple(int(axis) for axis in node.metadata.get("vector_axes", ()))
            lanes = tuple(int(lane) for lane in node.metadata.get("vector_lanes", ()))
            if "shape" in semantic_attrs and axes and lanes:
                shape = list(int(value) for value in semantic_attrs["shape"])
                for axis, lane in zip(axes, lanes, strict=True):
                    if axis < 0:
                        axis += len(shape)
                    if 0 <= axis < len(shape) and shape[axis] % lane == 0:
                        shape[axis] //= lane
                semantic_attrs["shape"] = tuple(shape)
    definition = get_definition(semantic_op)
    normalized_attrs = definition.normalize_attrs(semantic_attrs)
    prepared = replace(
        node,
        id=compute_roots.get(node.id, node.id),
        op=semantic_op,
        inputs=tuple(value.id for value in input_nodes),
        type=definition.infer_type(input_nodes, normalized_attrs),
        effect=definition.infer_effect(input_nodes, normalized_attrs),
        attrs=definition.ir_attrs(normalized_attrs),
        metadata={**metadata, "prepared_from_vectorization": True},
    )
    if node.op == "tensors.slice_to_shape" and tensor_of(prepared.type).shape != tensor_of(node.type).shape:
        # A distributed operand can retain its physical padding when the
        # vectorized compute is reconstructed. Keep the logical crop.
        uncropped = replace(prepared, id=f"{prepared.id}.uncropped.compute")
        while uncropped.id in node_ids or uncropped.id in prepared_by_id:
            uncropped = replace(uncropped, id=f"{uncropped.id}.view")
        nodes.append(uncropped)
        prepared_by_id[uncropped.id] = uncropped
        crop = get_definition(node.op).prepare((uncropped,), node.attrs)
        prepared = replace(node, inputs=(uncropped.id,), type=crop.result_type, attrs=crop.attrs,
                           effect=crop.effect, metadata={"introduced_by": "LowerVectorizationContracts"})
    nodes.append(prepared)
    prepared_by_id[prepared.id] = prepared


def _recover_semantic_inputs(
    root: Node,
    module: IRModule,
    *,
    compute_roots: dict[str, str],
) -> tuple[str, ...]:
    """Recover semantic operands from the selected typed-vector expression.

    ``vectorization_inputs`` is editable provenance, not an IR use-list.  E-graph
    hash-consing may therefore replace an equivalent operand (most visibly a
    splat zero) without rewriting that annotation.  The executable typed-vector
    graph is authoritative: locate the generated compute node and peel only
    compiler-owned Pad/Pack boundaries from each of its real operands.

    This deliberately avoids teaching generic rewriting about target metadata
    keys and keeps every operand that affects liveness represented by a normal
    ``Node.inputs`` edge.
    """

    compute = _referenced_vector_expression(root, module)
    generated = tuple(
        node
        for node in module.nodes
        if node.metadata.get("vectorization_internal") is True
        and str(node.metadata.get("vectorization_semantic_id")) == root.id
    )
    if compute is None and not generated:
        generated = tuple(
            node
            for node in module.nodes
            if node.metadata.get("vectorization_internal") is True
            and node.metadata.get("vectorization_role") == "compute"
            and str(node.metadata.get("vectorization_root")) == root.id
        )
    if compute is None and generated:
        if len(generated) != 1:
            raise ValueError(
                f"Vectorization root {root.id!r} has {len(generated)} generated compute nodes."
            )
        compute = generated[0]
    if compute is None:
        compute = root

    return tuple(
        _peel_vector_operand(value, module, compute_roots=compute_roots, seen=frozenset())
        for value in compute.inputs
    )


def _referenced_vector_expression(root: Node, module: IRModule) -> Node | None:
    """Follow a selected boundary to its nearest semantic vector expression.

    Function-boundary specialization may clone a vectorized compute while
    retaining the original ``vectorization_root`` provenance.  Looking up a
    compute globally by that provenance is then ambiguous and, for a cloned
    result boundary, can peel the compute itself into a single semantic root.
    Propagation creates another case: Pad/Slice/Reshape expressions carry their
    own ``vectorization_semantic_id`` and must not be peeled through to an
    earlier compute.  The real SSA edge remains authoritative, but traversal
    stops at the nearest expression denoting the current semantic boundary.
    """

    from flagmega.passes.distributed.vector_layout.rewrite import _DISTRIBUTION_ADAPTER_OPS

    if (
        root.metadata.get("vectorization_internal") is True
        and root.metadata.get("vectorization_semantic_id") is not None
        and root.op not in _DISTRIBUTION_ADAPTER_OPS
    ):
        return root
    if len(root.inputs) != 1:
        return None
    value_id = root.inputs[0]
    seen: set[str] = set()
    while value_id not in seen:
        seen.add(value_id)
        value = module.node_map[value_id]
        if value.op in _DISTRIBUTION_ADAPTER_OPS and len(value.inputs) == 1:
            # A cloned result may have a real reshard between its native
            # compute and bitcast. The bridge survives lowering, but neither
            # its provenance nor its missing internal flag owns the compute.
            value_id = value.inputs[0]
            continue
        if str(value.metadata.get("vectorization_semantic_id")) == root.id:
            return value
        if (
            value.metadata.get("vectorization_internal") is True
            and value.metadata.get("vectorization_role") == "compute"
        ):
            return value
        if (
            value.metadata.get("vectorization_internal") is not True
            or value.op not in {
                "distributed.sharded_view",
                "tensors.bitcast",
                "tensors.pack",
                "tensors.pad",
                "tensors.slice_to_shape",
                "tensors.unpack",
            }
            or len(value.inputs) != 1
        ):
            return None
        value_id = value.inputs[0]
    raise ValueError(
        f"Cycle while locating generated compute for vectorization root {root.id!r}."
    )


def _peel_vector_operand(
    value_id: str,
    module: IRModule,
    *,
    compute_roots: dict[str, str],
    seen: frozenset[str],
) -> str:
    if value_id in seen:
        raise ValueError(f"Cycle while recovering vector operand {value_id!r}.")
    node = module.node_map[value_id]
    if node.metadata.get("vectorization_internal") is not True:
        return compute_roots.get(value_id, value_id)
    semantic_id = node.metadata.get("vectorization_semantic_id")
    if semantic_id is not None:
        return str(semantic_id)
    if node.metadata.get("vectorization_role") == "compute":
        return str(node.metadata["vectorization_root"])
    if node.op not in {"tensors.pack", "tensors.pad", "tensors.unpack", "tensors.slice_to_shape", "tensors.bitcast"}:
        raise ValueError(
            f"Cannot recover semantic operand through compiler-owned {node.op!r} node {node.id!r}."
        )
    if len(node.inputs) != 1:
        raise ValueError(
            f"Compiler-owned vector boundary {node.id!r} must have one input, got {len(node.inputs)}."
        )
    if node.op == "tensors.bitcast":
        source_dtype = tensor_of(module.node_map[node.inputs[0]].type).dtype
        result_dtype = tensor_of(node.type).dtype
        source_element = source_dtype.elem_type if isinstance(source_dtype, VectorType) else source_dtype
        result_element = result_dtype.elem_type if isinstance(result_dtype, VectorType) else result_dtype
        # Canonical Pack/Unpack views are shape/lane regroupings. A numerical
        # reinterpretation cannot be peeled merely because it carries compiler
        # provenance; it changes the semantic operand's element values.
        if source_element != result_element or not node.effect.is_pure:
            raise ValueError(f"Vector boundary {node.id!r} must preserve element type and have no effects.")
    return _peel_vector_operand(
        node.inputs[0],
        module,
        compute_roots=compute_roots,
        seen=seen | {value_id},
    )
