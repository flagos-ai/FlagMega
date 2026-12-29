# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Map legacy selected IR and microkernel dispatch to workload dimensions."""

from dataclasses import dataclass
from math import prod

from flagmega.compiler.core.codegen.triton.cost_hooks import family_cost_hooks
from flagmega.ir import Candidate, IRModule, Node, TensorType, TupleType, logical_type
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


def matmul_family_workload(
    family: str,
    inputs,
    shape,
    attrs,
    rows: int,
    read_bytes: int,
    write_bytes: int,
    width: int,
    *,
    routed_bank_mode: str | None = None,
    extra_weight_input: bool = False,
    dual_projection: bool = False,
) -> Workload | None:
    """Shared workload estimator helper for matrix-multiply and routed-bank families."""
    if len(inputs) < 2:
        return None
    lhs = _shape(inputs[0], rows)
    weight = _shape(inputs[1], rows)
    reduction = (lhs[-2] if attrs.get("transpose_a") else lhs[-1]) if lhs else 1
    rows = prod(lhs[:-1]) if lhs else 1
    routes = 1
    activation = _bytes(inputs[0], rows)
    weight_bytes = _bytes(inputs[1], rows)
    if routed_bank_mode is not None and len(shape) >= 2:
        is_dual = routed_bank_mode == "dual"
        routes = shape[0] if is_dual else (lhs[0] if lhs else 1)
        rows = 1
        banks = _shape(inputs[2], rows)[0]
        bank_weights = inputs[2:4] if is_dual else inputs[2:3]
        weight_bytes = sum(_bytes(value, rows) for value in bank_weights) * routes // max(1, banks)
        read_bytes = weight_bytes + activation
    elif attrs.get("weight_encoding") and len(weight) >= 2:
        width = weight[-2]
    elif extra_weight_input and len(inputs) > 2:
        weight_bytes += _bytes(inputs[2], rows)
    projections = 2 if (dual_projection or attrs.get("paired_swiglu")) else 1
    return Workload(
        read_bytes, write_bytes, rows * width * reduction * routes * projections,
        rows, width, reduction, routes, activation, weight_bytes,
    )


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
    hooks = family_cost_hooks(family)
    if hooks is not None and hooks.workload is not None:
        estimated = hooks.workload(
            family=family, inputs=inputs, outputs=outputs, shape=shape,
            attrs=attrs, rows=rows, read_bytes=read_bytes, write_bytes=write_bytes, width=width,
        )
        if estimated is not None:
            return estimated
    return Workload(read_bytes, write_bytes, max(1, write_bytes // 2), rows, width, 1, 1, 0, read_bytes)
