# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dependencies."""

from __future__ import annotations

from flagmega.compiler.core.passes.core.constants import ConstnessAnalysis
from flagmega.compiler.core.passes.distributed.vector_layout.compute import _referenced_vector_expression
from flagmega.compiler.core.passes.distributed.vector_layout.rewrite import _DISTRIBUTION_ADAPTER_OPS
from flagmega.compiler.core.passes.vectorize.contracts import vectorization_root
from flagmega.ir import VectorType
from flagmega.ir.types.distributed_inference import tensor_of


def _find_native_vector_dependencies(module, native_vector_ops, node_map, native_vector_roots, large_model):
    native_dependencies = set(ConstnessAnalysis.analyze(module).constants)
    distribution_adapters = _DISTRIBUTION_ADAPTER_OPS
    # A selected byte view between native computations is authoritative IR,
    # not a disposable schedule witness. In particular, a scalar Bitcast can
    # hide a vector Reshape from the ordinary internal-dependency walk below.
    view_ops = {"tensors.bitcast", "tensors.reshape", *distribution_adapters}
    for consumer in module.nodes:
        if consumer.op not in native_vector_ops and consumer.op != "tensors.bitcast":
            continue
        for input_id in consumer.inputs:
            current = node_map[input_id]
            chain = set()
            while current.op in view_ops and len(current.inputs) == 1:
                if current.id in chain:
                    raise ValueError(f"Cycle in native layout dependency {input_id!r}.")
                chain.add(current.id)
                current = node_map[current.inputs[0]]
            if current.op in native_vector_ops:
                native_dependencies.update(chain)
                if consumer.op == "tensors.bitcast":
                    # A scalar byte view is an authoritative boundary even
                    # when its consumer is a native quantized GEMV.
                    native_dependencies.add(consumer.id)
    dependency_bridges = frozenset({
        "builtin.get_item",
        "builtin.identity",
        "builtin.tuple",
        # Propagation may emit a physical broadcast without the compiler-internal flag.
        "tensors.broadcast_to",
        *_DISTRIBUTION_ADAPTER_OPS,
    })
    # Native consumers own their physical operand graph even when they were
    # constructed directly and carry no vectorization provenance.
    pending = [
        node.id for node in module.nodes if node.op in native_vector_ops
        or (node.op == "math.block_scaled_matmul" and node.attrs.get("weight_encoding") is not None)
        or vectorization_root(node) in native_vector_roots
        or node.id in native_vector_roots and node.metadata.get("vectorized_from") is not None
        or (
            large_model
            and node.metadata.get("vectorization_propagated") is not None
            and isinstance(tensor_of(node.type).dtype, VectorType)
        )
        or (
            node.metadata.get("vectorized_from") is not None
            and node.op in {"tensors.repack", "tensors.bitcast"}
        )
    ]
    # Retained result/layout boundaries (e.g. Concat of a native result and
    # a packed Slice) also own physical operands. Starting only at native
    # compute would keep the boundary but delete/rename its other inputs.
    visited_dependencies = set(pending)
    while pending:
        current = node_map[pending.pop()]
        for input_id in current.inputs:
            dependency = node_map[input_id]
            is_internal = (dependency.metadata.get("vectorization_internal") is True)
            if is_internal:
                native_dependencies.add(input_id)
            # AutoDistribution is allowed to insert zero-copy views, tuple
            # projections, and a required collective between a selected
            # typed-vector producer and its native consumer.  Those nodes are
            # physical and survive this pass, but must be transparent to the
            # liveness walk so they cannot hide an internal Pack/Reshape.
            if ((is_internal or dependency.op in dependency_bridges) and input_id not in visited_dependencies):
                visited_dependencies.add(input_id)
                pending.append(input_id)
    return native_dependencies, distribution_adapters


def _find_vector_compute_roots(module, distribution_adapters, native_dependencies, native_vector_roots, node_ids):
    compute_roots: dict[str, str] = {}
    for node in module.nodes:
        if node.op in distribution_adapters:
            continue
        if node.metadata.get("vectorization_internal") is not True:
            continue
        if node.id in native_dependencies:
            # This value remains a real typed-vector producer.  Its
            # ``vectorization_semantic_id`` is provenance only and must not
            # redirect physical users to a logical node which is intentionally
            # absent from the selected vector expression.
            continue
        if vectorization_root(node) in native_vector_roots:
            # These operations consume the typed Pack/Unpack expression
            # itself; those nodes are physical IR, not removable schedule
            # scaffolding.
            continue
        semantic_id = node.metadata.get("vectorization_semantic_id")
        if semantic_id is not None and str(semantic_id) not in node_ids:
            compute_roots[node.id] = str(semantic_id)
            continue
        if (node.metadata.get("vectorization_role") == "compute"
                and str(node.metadata.get("vectorization_root")) not in node_ids):
            compute_roots[node.id] = str(node.metadata["vectorization_root"])
    return compute_roots


def _find_specialized_vector_boundaries(module, node_map):
    specialized_boundary_computes: dict[str, str] = {}
    specialized_vector_inputs: set[str] = set()
    for node in module.nodes:
        if (node.metadata.get("vectorized_from") is None or node.metadata.get("cloned_for_function_variant") is None):
            continue
        compute = _referenced_vector_expression(node, module)
        if compute is None:
            continue
        specialized_boundary_computes[node.id] = compute.id
        pending_inputs = list(compute.inputs)
        while pending_inputs:
            input_id = pending_inputs.pop()
            value = node_map[input_id]
            if (value.metadata.get("vectorization_internal") is not True
                    or value.metadata.get("vectorization_role") == "compute" or value.op not in {
                        "distributed.sharded_view",
                        "tensors.bitcast",
                        "tensors.repack",
                        "tensors.pad",
                        "tensors.slice_to_shape",
                    } or input_id in specialized_vector_inputs):
                continue
            specialized_vector_inputs.add(input_id)
            pending_inputs.extend(value.inputs)
    return specialized_boundary_computes, specialized_vector_inputs
