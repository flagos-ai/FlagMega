# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent scalar tiles within a fixed, one-owner tensor program."""

from math import prod

from flagmega.ir import DistributedType, TensorType
from flagmega.ir.ops.core import tensor_nbytes
from flagmega.ir.schemas.execution_mesh import effective_execution_mesh
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.vector_storage import axis_lane_products


def _policy_thresholds(context):
    target = getattr(context, "target", None) if context is not None else None
    hardware = getattr(target, "hardware", None) if target is not None else None
    return getattr(hardware, "policy_thresholds", None)


def uses_fixed_tensor_tiles(node, context):
    mesh = effective_execution_mesh(context.module, node)
    thresholds = _policy_thresholds(context)
    min_bytes = getattr(thresholds, "multi_cta_min_bytes", None)
    if min_bytes is None or mesh is None or mesh.shape != (1,) or mesh.mapping != "row_major":
        return False
    sizes = (tensor_nbytes(tensor_of(context.module.node_map[value].type))
             for value in (node.id, *node.inputs)
             if isinstance(context.module.node_map[value].type, (TensorType, DistributedType)))
    return any(size is not None and size >= min_bytes for size in sizes)


def default_tensor_tile(context) -> int:
    thresholds = _policy_thresholds(context)
    return int(getattr(thresholds, "default_tensor_tile", 1024))


def fixed_tensor_tile_count(value, tile, schedule=None):
    tensor = tensor_of(value)
    shape = [dim.fixed_value for dim in tensor.shape]
    if any(extent is None for extent in shape):
        return 0
    lanes = getattr(tensor.dtype, "lane_count", 1)
    if schedule and lanes == 1:
        contract = schedule["contract"]
        for axis, lane in axis_lane_products(contract.get("lanes", ()), contract.get("axes", ())).items():
            shape[axis] = -(-shape[axis] // lane) * lane
    return -(-(prod(shape) * lanes) // tile)


def fixed_concat_tile_count(input_types, tile, schedule=None):
    total = 0
    for value in input_types:
        count = fixed_tensor_tile_count(value, tile, schedule)
        if count <= 0:
            tensor = tensor_of(value)
            if any(not dim.is_fixed for dim in tensor.shape):
                return 0
        total += count
    return total


def fixed_row_tile(outer_rows, context=None, *, min_rows: int | None = None):
    thresholds = _policy_thresholds(context)
    effective_min = int(getattr(thresholds, "row_tile_min_rows", 8)) if min_rows is None else min_rows
    single_max = int(getattr(thresholds, "row_tile_single_max_rows", 4096))
    target_tasks = int(getattr(thresholds, "row_tile_target_tasks", 1024))
    if outer_rows < effective_min:
        return None
    if outer_rows <= single_max:
        return 1
    return -(-outer_rows // target_tasks)


def fixed_tensor_partition(capacity, tile):
    tasks = -(-capacity // tile)
    return {"tasks_per_owner": tasks, "disjoint_writes": True,
            "owner_extent": tasks * tile, "task_extent": tile}


def fixed_row_partition(outer_rows, row_tile):
    tasks = -(-outer_rows // row_tile)
    return {"tasks_per_owner": tasks, "disjoint_writes": True,
            "owner_extent": tasks * row_tile, "task_extent": row_tile}
