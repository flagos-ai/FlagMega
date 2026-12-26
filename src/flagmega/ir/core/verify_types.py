# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify the structure of graph and recipe value types."""

from __future__ import annotations

from flagmega.errors import IRVerificationError
from flagmega.ir.core.model import (
    AnyType,
    CallableType,
    DistributedType,
    InvalidType,
    NoneType,
    RefType,
    TensorType,
    TupleType,
)
from flagmega.ir.types import MaskVectorType, PointerType, VectorType
from flagmega.ir.types.distributed_type import is_distributable


def _verify_type(value, stage: str, node_id: str) -> None:
    if isinstance(value, InvalidType):
        raise IRVerificationError(
            f"IR contains invalid type: {value.reason}", stage=stage, node_id=node_id
        )
    if isinstance(value, (AnyType, NoneType)):
        return
    if isinstance(value, TensorType):
        _verify_tensor_type(value, stage, node_id)

        return
    if isinstance(value, TupleType):
        for field in value.fields:
            _verify_type(field, stage, node_id)
        return
    if isinstance(value, CallableType):
        _verify_type(value.return_type, stage, node_id)
        for parameter in value.parameters:
            _verify_type(parameter, stage, node_id)
        return
    if isinstance(value, RefType):
        for _, field in value.fields:
            _verify_type(field, stage, node_id)
        return
    if isinstance(value, DistributedType):
        _verify_type(value.tensor, stage, node_id)
        if not is_distributable(value.tensor, value.axis_policies, value.placement):
            raise IRVerificationError(
                "Distributed policies are not legal for the tensor and placement.", stage=stage, node_id=node_id)
        if value.partial is not None and any(axis >= value.placement.rank for axis in value.partial.axes):
            raise IRVerificationError(
                "Distributed partial references an invalid placement axis.", stage=stage, node_id=node_id)
        return


def _verify_tensor_type(value, stage, node_id):
    for dimension in value.shape:
        if dimension.minimum is not None and dimension.minimum < 0:
            raise IRVerificationError(
                f"Tensor dimension {dimension} may be negative.", stage=stage, node_id=node_id)
    if isinstance(value.dtype, VectorType) and any(lane <= 0 for lane in value.dtype.lanes):
        raise IRVerificationError("Vector type lanes must be positive.", stage=stage, node_id=node_id)
    if isinstance(value.dtype, PointerType) and value.rank != 0:
        raise IRVerificationError("Pointer tensors must be scalar ABI handles.", stage=stage, node_id=node_id)
    if isinstance(value.dtype, MaskVectorType) and value.dtype.itemsize <= 0:
        raise IRVerificationError("Mask vector type has no physical storage.", stage=stage, node_id=node_id)
    if value.layout.order and sorted(value.layout.order) != list(range(value.rank)):
        raise IRVerificationError("Tensor layout order must be a rank permutation.", stage=stage, node_id=node_id)
    if value.layout.strides and len(value.layout.strides) != value.rank:
        raise IRVerificationError("Tensor layout strides must match rank.", stage=stage, node_id=node_id)
    if any(lane <= 0 for lane in value.layout.vector_lanes):
        raise IRVerificationError("Tensor vector lanes must be positive.", stage=stage, node_id=node_id)
