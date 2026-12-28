# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Map legacy selected IR and microkernel dispatch to workload dimensions."""

from dataclasses import dataclass
from math import prod

from flagmega.ir import Candidate, IRModule, Node, RefType, TensorType, TupleType, logical_type
from flagmega.ir.schemas.decode_geometry import entry_token_dimension
from flagmega.ir.schemas.shape_bucket import interval_cost_point
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_of


@dataclass(frozen=True)
class CostContext:
    module: IRModule
    target: object
    node: Node
    candidates: tuple[Candidate, ...]


@dataclass(frozen=True)
class Workload:
    read_bytes: int
    write_bytes: int
    macs: int
    rows: int = 1
    width: int = 1
    reduction: int = 1
    routes: int = 1
    activation_bytes: int = 0
    weight_bytes: int = 0


def _shape(value, default_rows=1):
    value = logical_type(value)
    if not isinstance(value, TensorType):
        return ()
    shape = tuple(dim.fixed_value if dim.is_fixed else default_rows for dim in value.shape)
    lanes = getattr(value.dtype, "lane_count", 1)
    return (*shape[:-1], shape[-1] * lanes) if shape else ()


def _bytes(value, rows):
    value = logical_type(value)
    if isinstance(value, TupleType):
        return sum(_bytes(field, rows) for field in value.fields)
    if not isinstance(value, TensorType):
        return 0
    dtype = getattr(value.dtype, "elem_type", value.dtype)
    return prod(_shape(value, rows)) * dtype.itemsize


def _workload(context, family):
    axis = entry_token_dimension(context.module)
    rows = 1 if axis is None or axis.maximum is None else interval_cost_point(axis.minimum or 1, axis.maximum)
    if isinstance(context, CostContext):
        node = context.node
        inputs = tuple(context.module.node_map[name].type for name in node.inputs)
        outputs = (node.type,)
        attrs = node.attrs
    else:
        dispatch = kernel_dispatch_of(context.function)
        params = context.function.parameter_map
        inputs = tuple(params[name].type for name in dispatch.arguments)
        outputs = tuple(params[name].type for name in dispatch.outputs)
        attrs = dispatch.semantic_attrs
    read_bytes = sum(_bytes(value, rows) for value in inputs)
    write_bytes = sum(_bytes(value, rows) for value in outputs)
    shape = _shape(outputs[0], rows) if outputs else ()
    width = shape[-1] if shape else max(1, write_bytes // 4)
    if family in ("block_fp8", "gated_block_fp8", "interleaved_projection", "dense_matmul",
                  "dense_matmul_glu", "swiglu_block_scaled_matmul", "qkv_parallel_linear",
                  "partitioned_linear", "partitioned_block_scaled_linear", "kda_input_projection",
                  "routed_bank_gate_up", "routed_bank_down") and len(inputs) >= 2:
        lhs = _shape(inputs[0], rows)
        weight = _shape(inputs[1], rows)
        reduction = (lhs[-2] if attrs.get("transpose_a") else lhs[-1]) if lhs else 1
        rows = prod(lhs[:-1]) if lhs else 1
        routes = 1
        activation = _bytes(inputs[0], rows)
        weight_bytes = _bytes(inputs[1], rows)
        if family.startswith("routed_bank") and len(shape) >= 2:
            gate_up = family == "routed_bank_gate_up"
            routes = shape[0] if gate_up else (lhs[0] if lhs else 1)
            rows = 1
            banks = _shape(inputs[2], rows)[0]
            bank_weights = inputs[2:4] if gate_up else inputs[2:3]
            weight_bytes = sum(_bytes(value, rows) for value in bank_weights) * routes // max(1, banks)
            read_bytes = weight_bytes + activation
        elif attrs.get("weight_encoding") and len(weight) >= 2:
            width = weight[-2]
        elif family == "dense_matmul_glu" and len(inputs) > 2:
            weight_bytes += _bytes(inputs[2], rows)
        projections = 2 if (
            family in ("routed_bank_gate_up", "dense_matmul_glu", "swiglu_block_scaled_matmul")
            or attrs.get("paired_swiglu")
        ) else 1
        return Workload(read_bytes, write_bytes, rows * width * reduction * routes * projections,
                        rows, width, reduction, routes, activation, weight_bytes)
    if family == "gdn_recurrent" and inputs and isinstance(inputs[0], RefType):
        recurrent = dict(inputs[0].fields).get("recurrent")
        if recurrent is not None:
            state = _bytes(recurrent, rows)
            return Workload(read_bytes + state, write_bytes + state, state * 3 // 4, width=width)
    if family == "greedy_sample" and inputs:
        width = _shape(inputs[0])[-1]
    return Workload(read_bytes, write_bytes, max(1, (read_bytes + write_bytes) // 4), width=width)
