# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify typed graph bindings and dynamic offset scalars."""

from __future__ import annotations

from flagmega.errors import IRVerificationError
from flagmega.ir.core.model import DistributedType, DType, IRModule, NoneType, RefType, TensorType, TupleType
from flagmega.ir.types.dim_expr import DimExpr, DimVar

_MEMORY_SPACE_METADATA = "bufferization.memory_space"


def _verify_bindings(values, buffers, label):
    for node_id, binding in values:
        if not binding or any(value not in buffers for value in binding):
            raise IRVerificationError(f"{label} {node_id!r} has an invalid buffer binding.")


def _verify_typed_bindings(module, values, buffers, label) -> None:
    """Check graph-value ABI types, independently of selected PrimFunction use.

    A graph parameter may feed a zero-copy distribution view before reaching a
    selected kernel, so PrimFunction formal checks alone cannot validate its
    descriptor.  Every serialized logical binding remains authoritative and
    must agree with the corresponding Python IR type.
    """

    for node_id, binding in values:
        leaves = _buffer_leaf_types(module.node_map[node_id].type)
        if len(leaves) != len(binding):
            raise IRVerificationError(
                f"{label} {node_id!r} type/buffer arity differs."
            )
        for leaf, buffer_id in zip(leaves, binding, strict=True):
            descriptor = buffers[buffer_id]
            tensor = leaf.tensor if isinstance(leaf, DistributedType) else leaf
            shape = tuple(
                dimension.fixed_value if dimension.is_fixed else dimension.maximum
                for dimension in tensor.shape
            )
            expected_distributed = leaf if isinstance(leaf, DistributedType) else None
            if (
                None in shape
                or descriptor.dtype != tensor.dtype
                or descriptor.shape != shape
                or (descriptor.logical_shape is not None and descriptor.logical_shape != tensor.shape)
                or descriptor.distributed_type != expected_distributed
            ):
                raise IRVerificationError(
                    f"{label} {node_id!r} buffer {buffer_id!r} does not match "
                    "its logical IR type."
                )


def _reference_leaf_flags(value_type):
    if isinstance(value_type, TupleType):
        return tuple(flag for field in value_type.fields for flag in _reference_leaf_flags(field))
    return (isinstance(value_type, RefType),) * len(_buffer_leaf_types(value_type))


def _buffer_leaf_types(value_type):
    if isinstance(value_type, NoneType):
        return ()
    if isinstance(value_type, (TensorType, DistributedType)):
        return (value_type,)
    if isinstance(value_type, RefType):
        return tuple(
            leaf
            for _, field_type in value_type.fields
            for leaf in _buffer_leaf_types(field_type)
        )
    if isinstance(value_type, TupleType):
        return tuple(
            leaf
            for field_type in value_type.fields
            for leaf in _buffer_leaf_types(field_type)
        )
    raise IRVerificationError(
        f"Buffer plan cannot bind logical type {type(value_type).__name__}."
    )


def _is_parameter_bank_value(module: IRModule, value_id: str) -> bool:
    """Return whether a value denotes readonly parameter-bank storage."""
    from flagmega.ir.core.model import RefType, logical_type

    node = module.node_map.get(value_id)
    if node is None:
        return False
    value_type = logical_type(node.type)
    return isinstance(value_type, RefType) and value_type.name == "parameter_bank"


def _verify_offset_bindings(descriptor, buffers, functions, scope_values):
    symbols = set()
    pending = [descriptor.mem_span.start]
    while pending:
        value = pending.pop()
        if isinstance(value, DimVar):
            symbols.add(value.symbol)
        elif isinstance(value, DimExpr):
            pending.extend(value.operands)
    bindings = dict(descriptor.offset_bindings)
    if symbols != set(bindings):
        raise IRVerificationError(f"Buffer {descriptor.id!r} offset bindings must exactly bind its MemSpan symbols.")
    if not bindings:
        return
    function = functions.get(descriptor.function)
    if function is None:
        raise IRVerificationError(f"Buffer {descriptor.id!r} offset binding has no owning function.")
    if descriptor.function not in scope_values:
        scope_values[descriptor.function] = {value for _, values in function.values for value in values}
    local_values = scope_values[descriptor.function]
    for symbol, value in bindings.items():
        scalar = buffers.get(value)
        if (scalar is None or scalar.storage != "scalar" or scalar.shape
                or scalar.dtype not in {DType.INT32, DType.INT64}):
            raise IRVerificationError(
                f"Buffer {descriptor.id!r} offset binding {symbol!r} requires an integer scalar buffer.")
        if value not in local_values or scalar.function not in {None, descriptor.function}:
            raise IRVerificationError(f"Buffer {descriptor.id!r} offset binding {symbol!r} is outside its function.")
