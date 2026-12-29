# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyTorch reference evaluator for Qwen3.8 layer semantics."""

from __future__ import annotations

from typing import Any

from flagmega.compiler.core.evaluator.providers.quantized_tensor import QuantizedValue
from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.ir import (
    AnyType,
    CallableType,
    DataType,
    DistributedType,
    DType,
    InvalidType,
    IRType,
    Node,
    NoneType,
    QuantizedTensorType,
    RefType,
    TensorType,
    TupleType,
    VectorType,
    tensor_type,
)


def validate_value_type(
    node: Node,
    value: Any,
    *,
    dimension_bindings: dict[str, int] | None = None,
) -> None:
    """Validate one runtime value and bind repeated dynamic dimensions."""

    _validate_ir_value(
        node.type,
        value,
        node_id=node.id,
        path=node.id,
        dimension_bindings={} if dimension_bindings is None else dimension_bindings,
    )


def _validate_ir_value(
    value_type: IRType,
    value: Any,
    *,
    node_id: str,
    path: str,
    dimension_bindings: dict[str, int],
) -> None:
    if isinstance(value_type, DistributedType):
        # Reference evaluation represents a distributed value by its complete
        # logical tensor; local physical shards belong to target simulation.
        value_type = value_type.tensor
    if isinstance(value_type, (AnyType, RefType)):
        return
    if isinstance(value_type, InvalidType):
        raise EvaluationError(
            f"Node {node_id!r} has invalid result type: {value_type.reason}.",
            node_id=node_id,
        )
    if isinstance(value_type, NoneType):
        if value is not None:
            raise EvaluationError(f"Value {path!r} must be None.", node_id=node_id)
        return
    if isinstance(value_type, CallableType):
        if not callable(value):
            raise EvaluationError(f"Value {path!r} must be callable.", node_id=node_id)
        return
    if isinstance(value_type, TupleType):
        if not isinstance(value, (tuple, list)):
            raise EvaluationError(f"Value {path!r} must be a tuple.", node_id=node_id)
        if not value_type.is_variadic and len(value) != len(value_type.fields):
            raise EvaluationError(
                f"Value {path!r} expects {len(value_type.fields)} fields, got {len(value)}.",
                node_id=node_id,
            )
        if value_type.is_variadic:
            if not value_type.fields:
                return
            field_types = (value_type.fields[0],) * len(value)
        else:
            field_types = value_type.fields
        for index, (field_type, field_value) in enumerate(zip(field_types, value, strict=True)):
            _validate_ir_value(
                field_type,
                field_value,
                node_id=node_id,
                path=f"{path}[{index}]",
                dimension_bindings=dimension_bindings,
            )
        return
    if isinstance(value_type, QuantizedTensorType):
        if not isinstance(value, QuantizedValue) or value.type.encoding != value_type.encoding \
                or value.type.layout != value_type.layout or value.type.logical_dtype != value_type.logical_dtype:
            raise EvaluationError(
                f"Value {path!r} must carry the declared quantized encoding and layout.", node_id=node_id,
            )
        dense_type = tensor_type(DType.FLOAT32, value_type.shape)
        _validate_tensor_value(value.data, path, node_id, dense_type, dimension_bindings)
        return
    if not isinstance(value_type, TensorType):
        return
    _validate_tensor_value(value, path, node_id, value_type, dimension_bindings)


def _validate_tensor_value(value, path, node_id, value_type, dimension_bindings):
    if not hasattr(value, "shape") or not hasattr(value, "dtype"):
        raise EvaluationError(f"Value {path!r} expects a tensor.", node_id=node_id)
    actual_shape = tuple(int(dimension) for dimension in value.shape)
    lanes = value_type.dtype.lanes if isinstance(value_type.dtype, VectorType) else ()
    expected_rank = len(value_type.shape) + len(lanes)
    if len(actual_shape) != expected_rank:
        raise EvaluationError(
            f"Value {path!r} expects rank {expected_rank}, got shape {actual_shape}.",
            node_id=node_id,
        )
    for index, (dimension, actual) in enumerate(
        zip(value_type.shape, actual_shape[: len(value_type.shape)], strict=True)
    ):
        if dimension.value is not None:
            expected = dimension.value
        elif dimension.name is not None:
            expected = dimension_bindings.setdefault(dimension.name, actual)
        else:
            try:
                expected = dimension.evaluate(dimension_bindings)
            except IRSchemaError:
                expected = None
        if dimension.minimum is not None and actual < dimension.minimum:
            raise EvaluationError(
                f"Value {path!r} dimension {index} is {actual}, below {dimension.minimum}.",
                node_id=node_id,
            )
        if dimension.maximum is not None and actual > dimension.maximum:
            raise EvaluationError(
                f"Value {path!r} dimension {index} is {actual}, above {dimension.maximum}.",
                node_id=node_id,
            )
        if expected is not None and actual != expected:
            raise EvaluationError(
                f"Value {path!r} dimension {index} expects {expected}, got {actual}.",
                node_id=node_id,
            )
    if tuple(actual_shape[len(value_type.shape):]) != tuple(lanes):
        raise EvaluationError(
            f"Value {path!r} expects vector lanes {tuple(lanes)}, got "
            f"{actual_shape[len(value_type.shape):]}.",
            node_id=node_id,
        )
    expected_dtype = torch_dtype(value_type.dtype)
    if value.dtype != expected_dtype:
        raise EvaluationError(
            f"Value {path!r} expects dtype {expected_dtype}, got {value.dtype}.",
            node_id=node_id,
        )


def torch_dtype(dtype: DataType):
    torch = _torch()
    if isinstance(dtype, VectorType):
        dtype = dtype.elem_type
    mapping = {
        DType.BOOL: torch.bool,
        DType.INT32: torch.int32,
        DType.INT64: torch.int64,
        DType.UINT8: torch.uint8,
        DType.BFLOAT16: torch.bfloat16,
        DType.FLOAT16: torch.float16,
        DType.FLOAT32: torch.float32,
        DType.FLOAT8_E4M3FN: torch.float8_e4m3fn,
    }
    try:
        return mapping[dtype]
    except KeyError as error:
        raise EvaluationError(f"PyTorch evaluator does not support data type {dtype}.") from error


def physical_shape(value_type: TensorType) -> tuple[int, ...] | None:
    dimensions = tuple(dimension.value for dimension in value_type.shape)
    if any(value is None for value in dimensions):
        return None
    lanes = value_type.dtype.lanes if isinstance(value_type.dtype, VectorType) else ()
    return (*dimensions, *lanes)  # type: ignore[arg-type]


def shape_product(shape: tuple[int, ...]) -> int:
    result = 1
    for dimension in shape:
        result *= dimension
    return result


def _torch():
    try:
        import torch
    except ImportError as error:
        raise EvaluationError("The FlagMega reference evaluator requires PyTorch.") from error
    return torch
