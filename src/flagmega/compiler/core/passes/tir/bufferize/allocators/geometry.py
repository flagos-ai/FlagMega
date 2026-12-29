# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Geometry."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from math import prod

from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import (
    _distributed_storage_kind as _distributed_storage_kind,
)
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _tensor_type as _tensor_type
from flagmega.errors import IRVerificationError
from flagmega.ir.core.model import DistributedType, TensorType, logical_type
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import block_owner_count, local_shape, placement_owner_count


def _place_shared_pipeline_workspaces(sizes, transitions, capacity, *, uses=None):
    """Place neighboring stages in disjoint aligned byte intervals when they fit."""
    neighbors = defaultdict(set)
    for left, right in transitions:
        if left != right:
            neighbors[left].add(right)
            neighbors[right].add(left)
    offsets = {}
    uses = uses or {}
    for name in sorted(sizes, key=lambda value: (-uses.get(value, 1), -sizes[value][0])):
        size, alignment = sizes[name]
        occupied = sorted(
            (offsets[other], offsets[other] + sizes[other][0])
            for other in neighbors[name] if other in offsets
        )
        offset = 0
        for start, end in occupied:
            if offset + size <= start:
                break
            offset = _align_up(max(offset, end), alignment)
        offsets[name] = offset if offset + size <= capacity else 0
    return offsets


def _component_shape(
    value_type,
    global_shape,
    storage_kind,
    *,
    distributed_backing_type=None,
):
    if (
        isinstance(value_type, DistributedType)
        and not storage_kind.exposes_logical_coordinates
    ):
        storage_type = distributed_backing_type or value_type
        result = []
        for dimension in local_shape(storage_type):
            extent = dimension.fixed_value if dimension.is_fixed else dimension.maximum
            if extent is None:
                raise IRVerificationError("Distributed buffer component shape requires finite bounds.")
            result.append(int(extent))
        return tuple(result)
    return tuple(global_shape)


def _component_nbytes(
    value_type,
    global_shape,
    storage_kind,
    *,
    distributed_backing_type=None,
):
    shape = _component_shape(
        value_type,
        global_shape,
        storage_kind,
        distributed_backing_type=distributed_backing_type,
    )
    return prod(shape, start=1) * _tensor_type(value_type).dtype.itemsize


def _physical_nbytes(
    value_type,
    global_shape,
    storage,
    role,
    *,
    storage_kind=None,
    distributed_backing_type=None,
):
    kind = (
        _distributed_storage_kind(value_type, storage, role)
        if storage_kind is None
        else DistributedBufferStorageKind(storage_kind)
    )
    component = _component_nbytes(
        value_type,
        global_shape,
        kind,
        distributed_backing_type=distributed_backing_type,
    )
    if isinstance(value_type, DistributedType):
        storage_type = distributed_backing_type or value_type
        if kind is DistributedBufferStorageKind.COMPACT_PER_OWNER:
            return component * placement_owner_count(storage_type)
        if kind is DistributedBufferStorageKind.COMPACT_PER_CHIP:
            return component * block_owner_count(storage_type)
    return component


def _dense_strides(shape: Sequence[int]):
    result = []
    running = 1
    for value in reversed(shape):
        result.append(running)
        running *= value
    return tuple(reversed(result))


def _is_scalar_constant(op, value_type):
    """Whether a value is a rank-zero scalar carried as an immediate.

    A dimension/logical expression is computed where it is used, exactly like
    a scalar constant, so it needs no storage and no pointer formal.
    """
    value_type = logical_type(value_type)
    return op in {
        "builtin.scalar_const", "tir.scalar_const", "shapes.dim_as_tensor",
    } and (isinstance(value_type, TensorType) and value_type.rank == 0)


def _align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment
