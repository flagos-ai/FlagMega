# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The exact type relation shared by shape/dtype-preserving pointwise ops.

Individual binary ops can also opt in to dense FP32 broadcasting.
"""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, DType, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    ParameterInfo,
    ParameterKind,
    tensor_elements,
    tensor_nbytes,
)
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_ir_type, tensor_of


class SameTypePointwiseOp(OpDefinition):
    @classmethod
    def distributed_input_type_tuples(cls, choices, attrs):
        if not choices:
            return
        common = set(choices[0]).intersection(*(set(values) for values in choices[1:]))
        for value in choices[0]:
            if value in common and getattr(value, "partial", None) is None:
                yield (value,) * len(choices)

    @classmethod
    def distributed_output_type_candidates(cls, choices, output_type, attrs):
        return tuple(dict.fromkeys(value for values in choices for value in values
                                   if isinstance(value, DistributedType) and value.partial is None
                                   and value.tensor == tensor_of(output_type)))

    @classmethod
    def infer_distributed_input_types(cls, output_type, logical_input_types, attrs):
        if (not isinstance(output_type, DistributedType) or output_type.partial is not None
                or not logical_input_types
                or any(tensor_of(value) != output_type.tensor for value in logical_input_types)):
            return ()
        return ((output_type,) * len(logical_input_types),)


def pointwise_unary(*, flops=1, inplace=False, dtypes=None, notes=()):
    """Derive the contracts of a shape- and dtype-preserving unary op."""
    return _pointwise(1, flops, inplace, dtypes, notes)


def pointwise_binary(*, flops=1, inplace=False, dtypes=None, notes=(), dense_f32_broadcast=False):
    """Derive the contracts of a binary op with optional dense FP32 broadcasting."""
    return _pointwise(2, flops, inplace, dtypes, notes, dense_f32_broadcast=dense_f32_broadcast)


def _pointwise(arity, flops, inplace, dtypes, notes, *, dense_f32_broadcast=False):
    def decorate(cls):
        parameters = tuple(
            value for value in vars(cls).values()
            if isinstance(value, ParameterInfo) and value.kind is ParameterKind.INPUT
        )
        if len(parameters) != arity or any(value.variadic for value in parameters):
            raise TypeError(f"{cls.__name__} must declare {arity} fixed pointwise operands.")

        @classmethod
        def infer_type(definition, inputs, attrs):
            lhs = parameters[0].type_of(inputs)
            if not dense_f32_broadcast and any(parameter.type_of(inputs) != lhs for parameter in parameters[1:]):
                raise IRSchemaError(
                    f"{definition.op_name} requires identical tensor types; broadcast operands explicitly."
                )
            if dtypes is not None and tensor_of(lhs).dtype not in dtypes:
                raise IRSchemaError(f"{definition.op_name} requires scalar BF16/FP32 elements.")
            if dtypes is not None and isinstance(lhs, DistributedType) and lhs.partial is not None:
                raise IRSchemaError(f"{definition.op_name} requires materialized input.")
            return pointwise_binary_type(lhs, parameters[1].type_of(inputs)) if dense_f32_broadcast else lhs

        @classmethod
        def cost(definition, node):
            tensor = tensor_of(node.type)
            size = tensor_nbytes(tensor)
            if flops is None:
                return OpCost(bytes_written=size, notes=notes)
            elements = tensor_elements(tensor)
            return OpCost(
                flops=None if elements is None else elements * flops,
                bytes_read=None if size is None else size * arity,
                bytes_written=size,
                notes=notes,
            )

        cls.infer_type = infer_type
        cls.cost = cost
        cls.inplace_input_parameters = parameters[:1] if inplace else ()
        cls.sharding_trait = "elementwise"
        return cls

    return decorate


def pointwise_binary_type(lhs, rhs):
    """Keep exact matches and admit rank-one/two dense FP32 broadcasting."""
    if lhs == rhs:
        return lhs
    left, right = tensor_of(lhs), tensor_of(rhs)
    if (left.dtype != right.dtype or left.dtype != DType.FLOAT32
            or left.rank not in (1, 2) or right.rank not in (1, 2)
            or left != tensor_type(left.dtype, left.shape) or right != tensor_type(right.dtype, right.shape)):
        raise IRSchemaError("Pointwise operands need identical types or broadcastable dense FP32 shapes.")
    shapes = [((None,) if value.rank == 1 else ()) + value.shape for value in (left, right)]
    output = []
    for a, b in zip(*shapes, strict=True):
        if a == b:
            output.append(a)
        elif a is None or a.value == 1:
            output.append(b)
        elif b is None or b.value == 1:
            output.append(a)
        else:
            raise IRSchemaError("Pointwise broadcast dimensions differ.")
    result = tensor_type(left.dtype, tuple(dim for dim in output if dim is not None))
    if isinstance(lhs, DistributedType) or isinstance(rhs, DistributedType):
        if not (isinstance(lhs, DistributedType) and isinstance(rhs, DistributedType)
                and lhs.placement == rhs.placement and all_broadcast(lhs) and all_broadcast(rhs)):
            raise IRSchemaError("Pointwise broadcasting requires replicated inputs on one placement.")
        return broadcast_ir_type(result, lhs.placement)
    return result
