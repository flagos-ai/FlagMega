# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton lowering views."""

from __future__ import annotations

from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, Node


def _lower_structural_node(node, nodes, inputs, module, distribution_adapters):
    if node.op == "tensors.quantize" and "logical_width" in node.attrs:
        from flagmega.ir import TupleType

        # Pre-encoded operands bind existing byte and scale buffers.
        # Their logical quantization contract travels on the consumer.
        types = tuple(module.node_map[value].type for value in node.inputs)
        nodes.append(replace(node, op="builtin.tuple", inputs=inputs, type=TupleType(types), attrs={}))
        return True
    if node.op == "mem.bank_wait":
        from flagmega.ir import TupleType
        from flagmega.ir.core.node import PURE

        # Bank views bind existing (token, resolved_slots, resident_base, stage_base)
        # buffers without allocating a materialized [E, N, K] weight tensor.
        types = tuple(module.node_map[value].type for value in node.inputs)
        nodes.append(replace(
            node,
            op="builtin.tuple",
            inputs=inputs,
            type=TupleType(types),
            effect=PURE,
            attrs={},
            metadata={**dict(node.metadata), "lowered_from": "mem.bank_wait"},
        ))
        return True
    if node.op in {"nn.gdn_state_slice", "tir.ref_slice"}:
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
    if (
        node.op == "tensors.bitcast"
        or (node.op == "tensors.repack" and "dtype" in node.attrs)
        or _is_zero_copy_vector_repack(node, module)
    ):
        # Bitcast and last-axis contiguous vector pack/unpack are byte-preserving
        # storage views.  They must share the source MemSpan rather than
        # materializing a copy kernel.
        nodes.append(replace(
            node,
            op="tir.buffer_view",
            inputs=inputs,
            attrs={"alias_kind": "vector_reinterpret"},
            metadata={
                **dict(node.metadata),
                "lowered_from": node.op,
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
    if node.op.startswith("builtin.") and node.op != "builtin.fused_region":
        nodes.append(replace(node, inputs=inputs))
        return True
    return False


def _physical_quantized_output_type(node_type, parameters):
    """Pure 1-to-1 physical buffer type lowering for quantized activation kernels."""
    from flagmega.ir import DimConst, DType, QuantizedTensorType, TensorType, TupleType
    from flagmega.ir.types.distributed_inference import broadcast_type

    def _wrap(tensor, placement):
        return broadcast_type(tensor, placement) if placement is not None else tensor

    def _pack_nvfp4(qt: QuantizedTensorType) -> TupleType:
        tokens, k_dim = qt.shape
        k = k_dim.fixed_value
        scale_rows = int(parameters.get("nvfp4_scale_rows", 0))
        if scale_rows > 0 and tokens.is_fixed:
            padded_rows = DimConst(((tokens.fixed_value + scale_rows - 1) // scale_rows) * scale_rows)
            padded_groups = DimConst((((k // 16) + 3) // 4) * 4)
            scale_shape = (padded_rows, padded_groups)
        else:
            scale_shape = (tokens, DimConst(k // 16))
        fields = [
            _wrap(TensorType(DType.UINT8, (tokens, DimConst(k // 2))), qt.placement),
            _wrap(TensorType(DType.UINT8, scale_shape), qt.placement),
        ]
        if parameters.get("per_tensor_scale"):
            fields.append(_wrap(TensorType(DType.FLOAT32, (DimConst(1),)), qt.placement))
        return TupleType(tuple(fields))

    def _pack_q8_1(qt: QuantizedTensorType) -> TupleType:
        tokens, k_dim = qt.shape
        k = k_dim.fixed_value
        return TupleType((
            _wrap(TensorType(DType.UINT8, (tokens, DimConst(k))), qt.placement),
            _wrap(TensorType(DType.FLOAT32, (tokens, DimConst(k // 32))), qt.placement),
        ))

    def _lower_field(field):
        if isinstance(field, QuantizedTensorType):
            if field.encoding.name == "nvfp4":
                return _pack_nvfp4(field)
            if field.encoding.name == "q8_1":
                return _pack_q8_1(field)
        return field

    if isinstance(node_type, QuantizedTensorType):
        return _lower_field(node_type)
    if isinstance(node_type, TupleType) and any(isinstance(f, QuantizedTensorType) for f in node_type.fields):
        return TupleType(tuple(_lower_field(f) for f in node_type.fields))
    return node_type


def _is_zero_copy_reshape(node: Node, module: IRModule) -> bool:
    from flagmega.ir.ops.tensors.reshape import Reshape

    return Reshape.zero_copy_input_index(
        tuple(module.node_map[value] for value in node.inputs), node.attrs, node.type,
    ) == 0


def _is_zero_copy_vector_repack(node: Node, module: IRModule) -> bool:
    if node.op != "tensors.repack" or len(node.inputs) != 1:
        return False
    if not ("axes" in node.attrs or "axis" in node.attrs):
        return False
    from flagmega.ir.core.model import TensorLayout
    from flagmega.ir.ops.tir.buffer_view import _same_physical_tensor_extent
    from flagmega.ir.types import VectorType
    from flagmega.ir.types.distributed_inference import tensor_of
    from flagmega.ir.types.vector_storage import _pack_axes, _unpack_axes

    source_type = module.node_map[node.inputs[0]].type
    target_type = node.type
    source_tensor = tensor_of(source_type)
    target_tensor = tensor_of(target_type)
    if source_tensor.layout != TensorLayout() or target_tensor.layout != TensorLayout():
        return False
    if source_tensor.rank == 0 or all(dim.is_fixed for dim in source_tensor.shape):
        return False
    if "lanes" in node.attrs:
        axes = _pack_axes(node.attrs, len(node.attrs["lanes"]), source_tensor.rank)
    else:
        if not isinstance(source_tensor.dtype, VectorType):
            return False
        axes = _unpack_axes(node.attrs, source_tensor)
    if not axes or any(axis != source_tensor.rank - 1 for axis in axes):
        return False
    return _same_physical_tensor_extent(source_type, target_type)
