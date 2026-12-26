# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton lowering views."""

from __future__ import annotations

from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, Node
from flagmega.ir.ops.tensors.pack import normalize_axes
from flagmega.ir.ops.tensors.unpack import Unpack
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of


def _lower_structural_node(node, nodes, inputs, module, distribution_adapters):
    if node.op in {"nn.gdn_state_slice", "nn.ple_state_slice", "tir.ref_slice"}:
        from flagmega.ir.schemas.states.gdn import is_ragged_gdn_type

        attrs = {"length": int(node.attrs.get("length", 1)), **node.attrs}
        if node.op == "nn.gdn_state_slice" and is_ragged_gdn_type(node.type):
            attrs["passthrough_fields"] = ("state_slots", "query_start_loc")
        # A reference view is address computation, never a compute
        # kernel or a fresh state allocation. Bufferize owns its spans.
        nodes.append(
            replace(node, op="tir.ref_slice", inputs=inputs, attrs=attrs,
                    metadata={**node.metadata, "lowered_from": node.op}))
        return True
    if node.op in {"distributed.sharded_view", "distributed.boxing"}:
        if len(inputs) != 1:
            raise IRVerificationError(
                f"Distributed adapter {node.id!r} must have exactly one input.",
                stage=module.stage,
                node_id=node.id,
            )
        source_type = module.node_map[node.inputs[0]].type
        distribution_adapters.append({
            "id": node.id,
            "op": node.op,
            "input": node.inputs[0],
            "source_type": source_type,
            "target_type": node.type,
            "consumer": node.metadata.get("consumer"),
            "realization": node.metadata.get("realization"),
        })
        if node.op == "distributed.sharded_view":
            # A sharded view changes only the logical coordinate map.
            # Keep it in graph TIR so bufferization can attach a typed
            # alias to the source MemSpan; executable boxing continues
            # through ordinary candidate lowering below.
            nodes.append(replace(node, inputs=inputs))
            return True
    if node.op == "builtin.call":
        nodes.append(replace(
            node,
            op="tir.call",
            inputs=inputs,
            metadata={**dict(node.metadata), "lowered_from": "builtin.call"},
        ))
        return True
    if node.op == "control.for":
        # Structured graph control is lowered after distribution and
        # preserved as a region marker.  Its body is represented by a
        # reusable function; bufferization/codegen consume the same
        # marker rather than unrolling it into per-iteration calls.
        nodes.append(replace(node, inputs=inputs,
                             metadata={**dict(node.metadata), "lowered_from": "control.for"}))
        return True
    if node.op == "control.bank_get":
        nodes.append(replace(node, op="tir.bank_get", inputs=inputs,
                             metadata={**dict(node.metadata), "lowered_from": "control.bank_get"}))
        return True
    if node.op == "builtin.parameter_bank":
        nodes.append(replace(node, op="tir.parameter_bank", inputs=inputs,
                             metadata={**dict(node.metadata), "lowered_from": "builtin.parameter_bank"}))
        return True
    if node.op == "shapes.dim_as_tensor":
        # A dimension expression stays an expression through TIR; the
        # runtime binding resolves its symbols at the use site.
        nodes.append(replace(node, inputs=inputs))
        return True
    if node.op == "builtin.scalar_const":
        nodes.append(replace(
            node,
            op="tir.scalar_const",
            inputs=inputs,
            metadata={
                **dict(node.metadata),
                "lowered_from": "builtin.scalar_const",
            },
        ))
        return True
    if node.op == "tensors.bitcast":
        # Bitcast is defined as a byte-preserving storage view.  It
        # must share the source MemSpan; proposing a compute kernel
        # here would contradict both its IR semantics and nncase's
        # UnpackToBitcast canonicalization.
        nodes.append(replace(
            node,
            op="tir.buffer_view",
            inputs=inputs,
            attrs={"alias_kind": "vector_reinterpret"},
            metadata={
                **dict(node.metadata),
                "lowered_from": "tensors.bitcast",
            },
        ))
        return True
    if node.op == "tensors.unpack" and _is_zero_copy_unpack(node, module):
        nodes.append(replace(
            node,
            op="tir.buffer_view",
            inputs=inputs,
            attrs={"alias_kind": "vector_reinterpret"},
            metadata={
                **dict(node.metadata),
                "lowered_from": "tensors.unpack",
            },
        ))
        return True
    if node.op == "tensors.pack" and _is_zero_copy_pack(node, module):
        nodes.append(replace(
            node,
            op="tir.buffer_view",
            inputs=inputs,
            attrs={"alias_kind": "vector_reinterpret"},
            metadata={
                **dict(node.metadata),
                "lowered_from": "tensors.pack",
            },
        ))
        return True
    if node.op == "tensors.reshape" and _is_zero_copy_reshape(node, module):
        nodes.append(replace(
            node,
            op="tir.buffer_view",
            inputs=inputs,
            attrs={"alias_kind": "reshape"},
            metadata={
                **dict(node.metadata),
                "lowered_from": "tensors.reshape",
            },
        ))
        return True
    if node.op.startswith("builtin."):
        nodes.append(replace(node, inputs=inputs))
        return True
    return False


def _is_zero_copy_unpack(node: Node, module: IRModule) -> bool:
    """Prove that Unpack is a dense trailing-lane reinterpretation.

    Moving vector lanes into an earlier tensor axis requires a real
    permutation/copy and deliberately falls through to reviewed candidate
    selection.  Only trailing-axis lane folding preserves byte order.
    """

    if len(node.inputs) != 1:
        return False
    source_node = module.node_map[node.inputs[0]]
    source = tensor_of(source_node.type)
    if not isinstance(source.dtype, VectorType):
        return False
    if "axes" in node.attrs:
        raw_axes = tuple(int(value) for value in node.attrs["axes"])
    elif "axis" in node.attrs:
        raw_axes = (int(node.attrs["axis"]),) * len(source.dtype.lanes)
    else:
        return False
    try:
        axes = normalize_axes(raw_axes, source.rank)
        inferred = Unpack.infer_type((source_node,), node.attrs)
    except Exception:
        return False
    return (
        bool(axes)
        and all(axis == source.rank - 1 for axis in axes)
        and inferred == node.type
    )


def _is_zero_copy_pack(node: Node, module: IRModule) -> bool:
    """Prove that Pack only groups dense lanes on the trailing axis."""

    if len(node.inputs) != 1:
        return False
    source = tensor_of(module.node_map[node.inputs[0]].type)
    target = tensor_of(node.type)
    if isinstance(source.dtype, VectorType) or not isinstance(target.dtype, VectorType):
        return False
    raw_axes = node.attrs.get("axes")
    if raw_axes is None:
        raw_axis = node.attrs.get("axis")
        if raw_axis is None:
            return False
        raw_axes = (int(raw_axis),) * len(target.dtype.lanes)
    try:
        axes = normalize_axes(tuple(int(value) for value in raw_axes), source.rank)
    except Exception:
        return False
    return (
        bool(axes)
        and all(axis == source.rank - 1 for axis in axes)
        and source.dtype == target.dtype.elem_type
    )


def _is_zero_copy_reshape(node: Node, module: IRModule) -> bool:
    from flagmega.ir.ops.tensors.reshape import Reshape

    return Reshape.zero_copy_input_index(
        tuple(module.node_map[value] for value in node.inputs), node.attrs, node.type,
    ) == 0
