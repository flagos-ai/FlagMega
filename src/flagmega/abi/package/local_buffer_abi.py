# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Describe the buffers and memory spaces bound by a kernel call."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from math import gcd, prod

from flagmega.abi.package.call_abi_bindings import LOCAL_BUFFER_ABI_SCHEMA
from flagmega.abi.package.dim_format import emit_dimension
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.errors import CodegenError
from flagmega.ir import (
    DistributedBufferStorageKind,
    VectorType,
    block_owner_axes,
    block_owner_count,
    is_fully_replicated,
    local_shard_descriptor,
    placement_owner_count,
)
from flagmega.ir import local_shape as distributed_local_shape


def describe_local_buffer_abi(
    buffer, plan=None, *, pool_scope_count: int = 1
) -> dict[str, object]:
    """Serialize the per-owner view which an ordinary kernel consumes."""

    # Buffer descriptors are immutable. The same descriptor appears in many
    # formal/actual edges and is independently visited by schedule and runtime
    # binding analyses. Cache the target-independent local-shard derivation,
    # then copy before attaching plan-specific memory-space fields.
    abi = deepcopy(_describe_local_buffer_abi_base(buffer))
    # Effective alignment belongs to the view, not merely its pool. In
    # particular an aligned allocation may have a byte-offset alias.
    start = buffer.mem_span.start
    if not start.is_fixed:
        abi["view_byte_offset"] = start.to_data()
        abi["offset_bindings"] = dict(buffer.offset_bindings)
    abi["alignment_bytes"] = (
        gcd(buffer.mem_span.buffer.alignment, start.fixed_value) if start.is_fixed else 1
    )
    if buffer.component_stride_bytes:
        abi["alignment_bytes"] = gcd(abi["alignment_bytes"], buffer.component_stride_bytes)
    if plan is not None:
        abi["alignment_bytes"] = plan.proven_buffer_alignments[buffer.id]
    return _with_memory_space_abi(abi, buffer, plan, pool_scope_count)


@lru_cache(maxsize=2048)
def _describe_local_buffer_abi_base(buffer) -> dict[str, object]:
    """Derive immutable-buffer local ABI fields without retaining BufferPlan."""

    lane_shape = (
        tuple(buffer.dtype.lanes)
        if isinstance(buffer.dtype, VectorType)
        else ()
    )
    lane_count = prod(lane_shape, start=1)
    scalar_dtype = (
        buffer.dtype.elem_type
        if isinstance(buffer.dtype, VectorType)
        else buffer.dtype
    )
    scalar_strides = tuple(value * lane_count for value in buffer.strides)
    distributed = buffer.distributed_type
    logical_shape = buffer.logical_shape
    if logical_shape is None and distributed is not None:
        logical_shape = distributed.tensor.shape
    logical_fields = (
        {"logical_shape_data": [axis.to_data() for axis in logical_shape]}
        if logical_shape is not None and any(not axis.is_fixed for axis in logical_shape) else {}
    )
    physical_affine = buffer.mem_span.buffer.affine
    if physical_affine is not None:
        base_offset = physical_affine.start_base + (
            buffer.mem_span.start.fixed_value if buffer.mem_span.start.is_fixed else 0
        )
        pool_offset_fields = {
            "pool_byte_offset": base_offset,
            **(
                {
                    "pool_byte_offset_linear": {
                        "symbol": physical_affine.symbol,
                        "stride_bytes": physical_affine.start_stride,
                    }
                }
                if physical_affine.start_stride
                else {}
            ),
        }
    else:
        pool_offset_fields = {
            "pool_byte_offset": buffer.offset if buffer.mem_span.start.is_fixed else buffer.mem_span.buffer.offset,
        }
    if distributed is None:
        return {
            "schema": LOCAL_BUFFER_ABI_SCHEMA,
            "buffer": buffer.id,
            "physical_buffer": buffer.physical_id,
            "storage": buffer.storage,
            **pool_offset_fields,
            "storage_kind": DistributedBufferStorageKind.COMPACT_LOCAL.value,
            "dtype": buffer.dtype.value,
            "scalar_dtype": scalar_dtype.value,
            "scalar_itemsize": scalar_dtype.itemsize,
            "logical_shape": tuple(buffer.shape),
            **logical_fields,
            **({"active_shape_data": logical_fields["logical_shape_data"]} if logical_fields else {}),
            "local_capacity_shape": tuple(buffer.shape),
            "active_shape_expressions": (
                tuple(emit_dimension(axis) for axis in logical_shape)
                if logical_shape is not None else tuple(str(value) for value in buffer.shape)
            ),
            "logical_coordinate_expressions": tuple(f"local_coord_{axis}" for axis in range(len(buffer.shape))),
            "storage_coordinate_expressions": tuple(f"local_coord_{axis}" for axis in range(len(buffer.shape))),
            "storage_strides": tuple(buffer.strides),
            "scalar_storage_strides": scalar_strides,
            "scalar_lane_shape": lane_shape,
            "scalar_lane_count": lane_count,
            "component_stride_elements": 0,
            "component_stride_scalar_elements": 0,
            "owner_count": 1,
            # A plain tensor has no owner-dependent projection: its physical
            # shape is the complete logical tensor.  Calling this coordinate
            # space ``local`` makes a tensor_load into a sharded destination
            # look like a compact-owner remap even though the source pointer
            # is canonical global storage.
            "coordinate_space": "canonical_global",
            "distributed_type": None,
            "distributed_backing_type": None,
        }
    local_shape = tuple(buffer.local_shape)
    backing_type = buffer.distributed_backing_type
    storage_type = backing_type or distributed
    storage_local_shape = tuple(
        value.fixed_value if value.is_fixed else value.maximum
        for value in distributed_local_shape(storage_type)
    )
    if any(value is None for value in storage_local_shape):
        raise CodegenError(
            f"Buffer {buffer.id!r} has an unbounded storage component shape."
        )
    owner_count = placement_owner_count(distributed)
    physical_owner_count = owner_count
    if buffer.distributed_storage_kind is DistributedBufferStorageKind.COMPACT_PER_CHIP:
        physical_owner_count = block_owner_count(storage_type)
    elif (buffer.distributed_storage_kind is DistributedBufferStorageKind.CANONICAL_GLOBAL
          and distributed.placement.physical_level_size("b") == 1
          and is_fully_replicated(distributed)):
        # Each chip has one complete buffer and one local owner. Chip
        # replicas still count toward placement_owner_count.
        physical_owner_count = 1
    coordinate_names = tuple(
        f"shard_coord_{axis}" for axis in range(distributed.placement.rank)
    )
    shard = local_shard_descriptor(distributed, coordinate_names)
    storage_shard = local_shard_descriptor(storage_type, coordinate_names)
    component_stride = (
        buffer.component_stride_bytes // buffer.dtype.itemsize
        if buffer.distributed_storage_kind in {
            DistributedBufferStorageKind.COMPACT_PER_OWNER,
            DistributedBufferStorageKind.COMPACT_PER_CHIP,
        }
        else 0
    )
    owner_index_expression = "shard_index"
    if buffer.distributed_storage_kind is DistributedBufferStorageKind.COMPACT_PER_CHIP:
        owner_index_expression = "0"
        for axis in block_owner_axes(storage_type):
            owner_index_expression = (
                f"({owner_index_expression} * {storage_type.placement.hierarchy[axis]}"
                f" + shard_coord_{axis})"
            )
    return {
        "schema":
        LOCAL_BUFFER_ABI_SCHEMA,
        "buffer":
        buffer.id,
        "physical_buffer":
        buffer.physical_id,
        "storage":
        buffer.storage,
        **pool_offset_fields,
        "storage_kind":
        buffer.distributed_storage_kind.value,
        "dtype":
        buffer.dtype.value,
        "scalar_dtype":
        scalar_dtype.value,
        "scalar_itemsize":
        scalar_dtype.itemsize,
        "logical_shape":
        tuple(buffer.shape),
        **logical_fields,
        **({"active_shape_data": [axis.to_data() for axis in shard.active_shape]} if logical_fields else {}),
        "local_capacity_shape":
        local_shape,
        "active_shape_expressions":
        tuple(emit_dimension(value) for value in shard.active_shape),
        "logical_coordinate_expressions":
        tuple(
            emit_dimension(axis.map_local_to_global(f"local_coord_{index}")) for index, axis in enumerate(shard.axes)),
        "storage_coordinate_expressions":
        tuple(
            emit_dimension(
                semantic_axis.map_local_to_global(f"local_coord_{index}") - storage_axis.map_local_to_global(0))
            for index, (semantic_axis, storage_axis) in enumerate(zip(shard.axes, storage_shard.axes, strict=True))),
        "storage_strides":
        tuple(buffer.strides),
        "scalar_storage_strides":
        scalar_strides,
        "scalar_lane_shape":
        lane_shape,
        "scalar_lane_count":
        lane_count,
        "component_stride_elements":
        component_stride,
        "component_stride_scalar_elements":
        component_stride * lane_count,
        "owner_count":
        physical_owner_count,
        "placement_owner_count": owner_count,
        "owner_index_expression": owner_index_expression,
        "coordinate_space": ("canonical_global" if buffer.distributed_storage_kind.exposes_logical_coordinates else
                             "parent_shard_local" if backing_type is not None else "local"),
        # Complete staged SBP mapping. Renderers derive active extents and
        # local-to-global coordinates from this instead of a layout whitelist.
        "distributed_type":
        plain_package_value(distributed.to_data()),
        "distributed_backing_type": (None if backing_type is None else plain_package_value(backing_type.to_data())),
    }


def _with_memory_space_abi(abi, buffer, plan, pool_scope_count):
    if plan is None:
        return abi
    try:
        space = plan.memory_space_map[buffer.mem_span.buffer.memory_space]
    except KeyError as error:
        raise CodegenError(
            f"Buffer {buffer.id!r} uses an unknown memory space."
        ) from error
    abi["memory_space"] = space.name
    abi["memory_sharing_scope"] = space.sharing_scope.value
    if (
        space.allocation_scope.value == "function"
        and space.kind != "shared"
    ):
        if buffer.function is None:
            raise CodegenError(
                f"Pooled buffer {buffer.id!r} has no owning function."
            )
        abi["pooled"] = True
        if space.sharing_scope.value == "block" and pool_scope_count > 1:
            if (
                buffer.distributed_storage_kind in {
                    DistributedBufferStorageKind.COMPACT_PER_OWNER,
                    DistributedBufferStorageKind.COMPACT_PER_CHIP,
                }
            ):
                raise CodegenError(
                    f"Block-scoped buffer {buffer.id!r} cannot also contain "
                    "all owner components."
                )
            abi["pool_scope"] = "block"
            abi["pool_scope_count"] = pool_scope_count
            abi["pool_scope_stride_bytes"] = plan.function_memory_space_bytes(
                buffer.function, space.name
            )
            abi["pool_scope_index"] = "block_index"
    elif space.allocation_scope.value == "module" and space.kind != "shared":
        abi["pooled"] = True
    return abi
