# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-owner tensor layouts for SM120 native RMS normalization."""

from flagmega.ir import DistributedType, DType, VectorType, tensor_type
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of


def scale_types(width):
    return (tensor_type(DType.FLOAT32, (width,)),
            tensor_type(VectorType(DType.FLOAT32, (8,)), (width // 8,))) if width % 8 == 0 else (
                tensor_type(DType.FLOAT32, (width,)),
            )


def scale_matches_width(scale_type, width):
    return tensor_of(scale_type) in scale_types(width)


def activation_types(rows, width):
    return (tensor_type(DType.BFLOAT16, (rows, width)),
            tensor_type(VectorType(DType.BFLOAT16, (8,)), (rows, width // 8)))


def activation_geometry(ir_type):
    value = tensor_of(ir_type)
    if value.rank != 2 or not all(dim.is_fixed for dim in value.shape):
        return None
    rows, extent = (dim.fixed_value for dim in value.shape)
    lanes = value.dtype.lane_count if isinstance(value.dtype, VectorType) else 1
    width = extent * lanes
    if rows < 1 or width < 32 or width % 32 or value not in activation_types(rows, width):
        return None
    return rows, width


def stats_type(rows):
    return tensor_type(DType.FLOAT32, (1, rows, 1))


def complete_operands(*types):
    distributed = [value for value in types if isinstance(value, DistributedType)]
    return not distributed or (
        len(distributed) == len(types)
        and all(all_broadcast(value) and value.placement.size == 1 for value in distributed)
        and len({value.placement for value in distributed}) == 1
    )
