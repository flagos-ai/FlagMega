# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare access partitions against distributed owner assignments."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flagmega.ir.bufferization import MemorySharingScope
from flagmega.ir.core.memory_effect import MemoryAccessPartitionKind, MemoryEffect, MemoryOwnerAccess
from flagmega.ir.core.model import DistributedType, IRModule
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import ContiguousSplit, SBPSplit, exclusive_transition_axes

if TYPE_CHECKING:
    from flagmega.ir.bufferization.accesses.nodes import _Access


def _resolve_access_partition(
    effect: MemoryEffect,
    node,
    module: IRModule,
) -> tuple[str, object | None]:
    partition = effect.access_partition
    if partition.kind is MemoryAccessPartitionKind.WHOLE_RESOURCE:
        return ("whole", None)
    assert partition.argument_index is not None
    if partition.argument_index >= len(node.inputs):
        # Verification of a selected kernel must reject this eventually.  At
        # planning time an invalid dynamic provider is conservatively treated
        # as the whole resource rather than proving a false disjointness.
        return ("whole", None)
    selector = module.node_map[node.inputs[partition.argument_index]]
    if selector.op in {"builtin.scalar_const", "tir.scalar_const"}:
        value = selector.attrs.get("value")
        if isinstance(value, int) and not isinstance(value, bool):
            return ("static", value)
    return ("symbolic", selector.id)


def _partitions_may_alias(
    lhs: tuple[str, object | None],
    rhs: tuple[str, object | None],
) -> bool:
    # This deliberately mirrors nncase's ResolvedMemoryAccessPartition:
    # distinct compile-time integers prove disjointness; whole-resource and
    # symbolic selectors remain conservative, even when their SSA ids differ.
    return not (
        lhs[0] == rhs[0] == "static"
        and lhs[1] != rhs[1]
    )


def _infer_raw_axis_group(
    previous: _Access,
    current: _Access,
) -> tuple[int, ...] | None:
    producer = previous.distributed_type
    consumer = current.distributed_type
    if (
        producer is None
        or consumer is None
        or producer.placement != consumer.placement
        or producer.partial != consumer.partial
    ):
        return None
    if producer.exclusive is not None and producer.exclusive == consumer.exclusive:
        # E->E values remain on one owner and do not cross an owner boundary.
        return ()
    exclusive_axes = exclusive_transition_axes(producer, consumer)
    if exclusive_axes is not None:
        return exclusive_axes
    # SBP describes ownership of logical coordinates, not ownership of an
    # arbitrary reused arena address. A shifted allocation can make writer
    # owner 0 alias reader owner 1 despite identical SBP. Likewise a compact
    # owner-major array and canonical cyclic storage have different byte maps.
    # The logical owner-map proof below applies only at a common physical
    # origin and in the same coordinate system/owner stride.
    if previous.offset != current.offset:
        return None
    producer_storage = previous.distributed_storage_kind
    consumer_storage = current.distributed_storage_kind
    if producer_storage != consumer_storage and not (
        producer_storage.exposes_logical_coordinates
        and consumer_storage.exposes_logical_coordinates
    ):
        return None
    if (
        producer_storage in {
            DistributedBufferStorageKind.COMPACT_PER_OWNER,
            DistributedBufferStorageKind.COMPACT_PER_CHIP,
        }
        and (previous.nbytes != current.nbytes or previous.owner_stride_bytes != current.owner_stride_bytes)
    ):
        return None
    producer_split = _split_assignments(producer)
    consumer_split = _split_assignments(consumer)
    if producer_split is None or consumer_split is None:
        return None
    producer_assignments, producer_orders = producer_split
    consumer_assignments, consumer_orders = consumer_split
    _collect_axis_assignments(producer, consumer, producer_orders, consumer_orders)
    required: list[int] = []
    for access, distributed in ((previous, producer), (current, consumer)):
        if (
            access.effect.owner_access is MemoryOwnerAccess.PARTIAL_GROUP
            and distributed.partial is not None
        ):
            required.extend(distributed.partial.axes)
    for access, assignments in (
        (previous, producer_assignments),
        (current, consumer_assignments),
    ):
        if (
            access.distributed_storage_kind
            not in {
                DistributedBufferStorageKind.COMPACT_PER_OWNER,
                DistributedBufferStorageKind.COMPACT_PER_CHIP,
            }
            and access.sharing_scope is not MemorySharingScope.BLOCK
        ):
            # The current FlagMega workspace has no nncase-style
            # BlockLocalData pool stride. A canonical/global component is
            # physically shared by owners on every unassigned (broadcast)
            # mesh axis, so those owners must rendezvous before a RAW. Fully
            # sharded or compact-per-owner components remain block-local.
            required.extend(
                axis
                for axis in _block_axes(producer.placement)
                if axis not in assignments
            )
    _reconcile_axis_assignments(producer_assignments, consumer_assignments, required)
    for tensor_axis in range(min(len(producer.axis_policies), len(consumer.axis_policies))):
        producer_order = producer_orders.get(tensor_axis, ())
        consumer_order = consumer_orders.get(tensor_axis, ())
        if (
            producer_order
            and producer_order == consumer_order
            and not _equivalent_split_byte_units(
                producer.axis_policies[tensor_axis],
                consumer.axis_policies[tensor_axis],
                producer,
                consumer,
                tensor_axis,
            )
        ):
            required.extend(producer_order)
    axes = tuple(sorted(set(required)))
    block_axes = _block_axes(producer.placement)
    if any(axis not in block_axes for axis in axes):
        return None
    return axes


def _collect_axis_assignments(producer, consumer, producer_orders, consumer_orders):
    for tensor_axis in range(max(len(producer.axis_policies), len(consumer.axis_policies))):
        producer_order = producer_orders.get(tensor_axis, ())
        consumer_order = consumer_orders.get(tensor_axis, ())
        common = tuple(axis for axis in producer_order if axis in consumer_order)
        if common != tuple(axis for axis in consumer_order if axis in producer_order):
            return None
        removes_axis = any(axis not in consumer_order for axis in producer_order)
        if removes_axis and (
            len(consumer_order) > len(producer_order)
            or producer_order[:len(consumer_order)] != consumer_order
        ):
            return None
        if removes_axis and consumer_order and not _is_prefix_coarsening(
            producer.axis_policies[tensor_axis],
            consumer.axis_policies[tensor_axis],
            producer,
            consumer,
            tensor_axis,
        ):
            return None


def _reconcile_axis_assignments(producer_assignments, consumer_assignments, required):
    for axis in sorted(set(producer_assignments) | set(consumer_assignments)):
        producer_tensor_axis = producer_assignments.get(axis)
        consumer_tensor_axis = consumer_assignments.get(axis)
        if (
            producer_tensor_axis is not None
            and consumer_tensor_axis is not None
            and producer_tensor_axis != consumer_tensor_axis
        ):
            return None
        if producer_tensor_axis is not None and consumer_tensor_axis is None:
            required.append(axis)


def _split_assignments(distributed_type: DistributedType):
    assignments: dict[int, int] = {}
    orders: dict[int, tuple[int, ...]] = {}
    for tensor_axis, policy in enumerate(distributed_type.axis_policies):
        if not isinstance(policy, SBPSplit):
            continue
        axes = tuple(policy.hierarchy_axes)
        if (
            len(set(axes)) != len(axes)
            or any(
                axis >= distributed_type.placement.rank
                or not distributed_type.placement.is_physical_block_axis(axis)
                for axis in axes
            )
        ):
            return None
        orders[tensor_axis] = axes
        for axis in axes:
            if axis in assignments:
                return None
            assignments[axis] = tensor_axis
    return assignments, orders


def _is_prefix_coarsening(
    producer_policy,
    consumer_policy,
    producer_type: DistributedType,
    consumer_type: DistributedType,
    tensor_axis: int,
) -> bool:
    if not isinstance(producer_policy, SBPSplit) or not isinstance(consumer_policy, SBPSplit):
        return False
    producer_index = 0
    for consumer_index, consumer_stage in enumerate(consumer_policy.stages):
        if producer_index >= len(producer_policy.stages):
            return False
        producer_stage = producer_policy.stages[producer_index]
        producer_index += 1
        if producer_stage == consumer_stage:
            continue
        if (
            consumer_index != len(consumer_policy.stages) - 1
            or producer_stage.hierarchy_axes[:len(consumer_stage.hierarchy_axes)]
            != consumer_stage.hierarchy_axes
            or not isinstance(producer_stage.distribution, ContiguousSplit)
            or not isinstance(consumer_stage.distribution, ContiguousSplit)
        ):
            return False
        producer_granularity = producer_stage.distribution.granularity
        consumer_granularity = consumer_stage.distribution.granularity
        if producer_granularity is None or consumer_granularity is None:
            return producer_granularity is consumer_granularity
        if (
            not producer_granularity.is_fixed
            or not consumer_granularity.is_fixed
            or not _same_fixed_axis_byte_extent(
                producer_type, consumer_type, tensor_axis
            )
        ):
            return False
        removed_axes = producer_stage.hierarchy_axes[
            len(consumer_stage.hierarchy_axes):
        ]
        removed_owner_count = 1
        for axis in removed_axes:
            removed_owner_count *= producer_type.placement.hierarchy[axis]
        producer_bytes = (
            producer_granularity.fixed_value
            * producer_type.tensor.dtype.itemsize
            * removed_owner_count
        )
        consumer_bytes = (
            consumer_granularity.fixed_value
            * consumer_type.tensor.dtype.itemsize
        )
        return producer_bytes == consumer_bytes
    return True


def _same_fixed_axis_byte_extent(
    lhs: DistributedType,
    rhs: DistributedType,
    tensor_axis: int,
) -> bool:
    """Compare split-axis units after vector pack/unpack reinterpretation."""

    if (
        tensor_axis >= len(lhs.tensor.shape)
        or tensor_axis >= len(rhs.tensor.shape)
    ):
        return False
    lhs_extent = lhs.tensor.shape[tensor_axis]
    rhs_extent = rhs.tensor.shape[tensor_axis]
    return (
        lhs_extent.is_fixed
        and rhs_extent.is_fixed
        and lhs_extent.fixed_value * lhs.tensor.dtype.itemsize
        == rhs_extent.fixed_value * rhs.tensor.dtype.itemsize
    )


def _equivalent_split_byte_units(
    lhs_policy,
    rhs_policy,
    lhs_type: DistributedType,
    rhs_type: DistributedType,
    tensor_axis: int,
) -> bool:
    """Compare an unchanged split owner map in physical byte coordinates."""

    if lhs_policy == rhs_policy:
        return True
    if (
        not isinstance(lhs_policy, SBPSplit)
        or not isinstance(rhs_policy, SBPSplit)
        or len(lhs_policy.stages) != len(rhs_policy.stages)
        or not _same_fixed_axis_byte_extent(lhs_type, rhs_type, tensor_axis)
    ):
        return False
    for lhs_stage, rhs_stage in zip(
        lhs_policy.stages, rhs_policy.stages, strict=True
    ):
        if lhs_stage.hierarchy_axes != rhs_stage.hierarchy_axes:
            return False
        lhs_distribution = lhs_stage.distribution
        rhs_distribution = rhs_stage.distribution
        if not isinstance(lhs_distribution, ContiguousSplit) or not isinstance(
            rhs_distribution, ContiguousSplit
        ):
            return False
        lhs_granularity = lhs_distribution.granularity
        rhs_granularity = rhs_distribution.granularity
        if lhs_granularity is None or rhs_granularity is None:
            if lhs_granularity is not rhs_granularity:
                return False
            continue
        if not lhs_granularity.is_fixed or not rhs_granularity.is_fixed:
            return False
        if (
            lhs_granularity.fixed_value * lhs_type.tensor.dtype.itemsize
            != rhs_granularity.fixed_value * rhs_type.tensor.dtype.itemsize
        ):
            return False
    return True


def _block_axes(placement) -> tuple[int, ...]:
    return tuple(
        axis for axis in range(placement.rank)
        if placement.is_physical_block_axis(axis)
    )
