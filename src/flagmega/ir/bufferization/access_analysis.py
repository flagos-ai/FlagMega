# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only byte hazards and publication requirements for typed calls."""

from __future__ import annotations

from flagmega.ir.bufferization import MemorySharingScope
from flagmega.ir.bufferization.accesses.nodes import _Access as _Access
from flagmega.ir.bufferization.accesses.nodes import (
    _consumer_preserves_exclusive_blocks as _consumer_preserves_exclusive_blocks,
)
from flagmega.ir.bufferization.accesses.nodes import _expanded_output_effects as _expanded_output_effects
from flagmega.ir.bufferization.accesses.nodes import _merge_access_scope as _merge_access_scope
from flagmega.ir.bufferization.accesses.nodes import _merge_effects as _merge_effects
from flagmega.ir.bufferization.accesses.nodes import _mode_name as _mode_name
from flagmega.ir.bufferization.accesses.nodes import _node_accesses as _node_accesses
from flagmega.ir.bufferization.accesses.partition import _block_axes as _block_axes
from flagmega.ir.bufferization.accesses.partition import _equivalent_split_byte_units as _equivalent_split_byte_units
from flagmega.ir.bufferization.accesses.partition import _infer_raw_axis_group as _infer_raw_axis_group
from flagmega.ir.bufferization.accesses.partition import _is_prefix_coarsening as _is_prefix_coarsening
from flagmega.ir.bufferization.accesses.partition import _partitions_may_alias as _partitions_may_alias
from flagmega.ir.bufferization.accesses.partition import _resolve_access_partition as _resolve_access_partition
from flagmega.ir.bufferization.accesses.partition import _same_fixed_axis_byte_extent as _same_fixed_axis_byte_extent
from flagmega.ir.bufferization.accesses.partition import _split_assignments as _split_assignments
from flagmega.ir.bufferization.accesses.range_overlap import _affine_ranges_may_overlap
from flagmega.ir.bufferization.call_accesses import CallAccessResolver
from flagmega.ir.core.memory_effect import MemoryAccessMode, MemoryAccessScope, MemoryOwnerAccess
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import exclusive_transition_axes


def _conflicts(previous: _Access, current: _Access) -> bool:
    # Two accesses can only conflict when they overlap the same physical
    # bytes.  That test is a handful of comparisons and rejects almost every
    # candidate pair, so it runs before the effect/partition analysis below;
    # the predicate is a conjunction, so the order does not change its result.
    if not (
        previous.storage == current.storage
        and previous.physical_id == current.physical_id
        and _affine_ranges_may_overlap(
            previous.affine_span, current.affine_span,
            previous.offset, previous.nbytes,
            current.offset, current.nbytes,
        )
    ):
        return False
    producer_reads = bool(previous.effect.physical_mode & MemoryAccessMode.READ)
    producer_writes = bool(previous.effect.physical_mode & MemoryAccessMode.WRITE)
    consumer_reads = bool(current.effect.physical_mode & MemoryAccessMode.READ)
    consumer_writes = bool(current.effect.physical_mode & MemoryAccessMode.WRITE)
    requires_synchronization = (
        (producer_writes and consumer_reads)
        or (producer_reads and consumer_writes)
        or (
            producer_writes
            and consumer_writes
            and previous.buffer != current.buffer
        )
    )
    return bool(requires_synchronization and _partitions_may_alias(
        previous.access_partition, current.access_partition
    ))


def _conflict_requirement(
    conflicts: list[tuple[_Access, _Access]],
) -> tuple[str, tuple[int, ...]]:
    """Infer the weakest barrier and owner axis group for all byte hazards.

    This is the executable subset of nncase's ``MemoryEffectAnalyzer`` scope
    rule.  Ordinary storage and a RAW whose producer/consumer retain the exact
    same distributed owner map are block-local.  Reference effects, explicit
    collective/synchronized implementations, and a changed/unknown owner map
    require chip synchronization.  A future axis-group representation can
    refine the latter without weakening this contract.
    """

    requirements = tuple(
        _hazard_requirement(previous, current) for previous, current in conflicts
    )
    if any(scope == "device" for scope, _, _ in requirements):
        return "device", ()
    if all(scope == "block" for scope, _, _ in requirements):
        return "block", ()
    chip = tuple(value for value in requirements if value[0] == "grid")
    placements = {value[2] for value in chip}
    if any(not axes for _, axes, _ in chip) or len(placements) != 1:
        return "grid", ()
    placement = next(iter(placements))
    if placement is None:
        return "grid", ()
    axes = tuple(sorted({axis for _, values, _ in chip for axis in values}))
    block_axes = _block_axes(placement)
    return ("grid", ()) if axes == block_axes else ("grid", axes)


def _hazard_requirement(
    previous: _Access,
    current: _Access,
) -> tuple[str, tuple[int, ...], object | None]:
    producer = previous.distributed_type
    consumer = current.distributed_type
    placement = (
        producer.placement
        if producer is not None and consumer is not None and producer.placement == consumer.placement
        else None
    )
    if _requires_device(previous) or _requires_device(current):
        # One side of the hazard reads or writes a peer chip's instance of these
        # bytes.  Chip-local barriers order nothing across chips, so the event
        # must escalate to a device rendezvous.
        return "device", (), placement
    if previous.effect.access_domain.is_same_fixed_block(
        current.effect.access_domain
    ) and (
        None if producer is None else producer.placement
    ) == (
        None if consumer is None else consumer.placement
    ):
        return "block", (), placement
    if (
        _resolved_scope(previous) is MemoryAccessScope.BLOCK
        and _resolved_scope(current) is MemoryAccessScope.BLOCK
    ):
        # Match nncase's ordering: a physically replicated block-local arena
        # cannot create a cross-block byte hazard, even when the producing op
        # also has collective semantics for another operand or result.
        return "block", (), placement
    exclusive_axes = None
    if producer is not None and consumer is not None:
        exclusive_axes = exclusive_transition_axes(producer, consumer)
    if exclusive_axes is not None:
        # A B/E publication or selection only needs to rendezvous owners on
        # the E axes. This must precede the generic full-chip fallback:
        # canonical/global storage is chip-visible, but E defines the only
        # owner group that writes or consumes the value.
        if exclusive_axes:
            return "grid", exclusive_axes, placement
        return "block", (), placement
    if previous.requires_full_chip or current.requires_full_chip:
        return "grid", (), placement
    producer_reads = bool(previous.effect.physical_mode & MemoryAccessMode.READ)
    producer_writes = bool(previous.effect.physical_mode & MemoryAccessMode.WRITE)
    consumer_reads = bool(current.effect.physical_mode & MemoryAccessMode.READ)
    consumer_writes = bool(current.effect.physical_mode & MemoryAccessMode.WRITE)
    has_raw = producer_writes and consumer_reads
    has_war = producer_reads and consumer_writes
    has_waw = (
        producer_writes
        and consumer_writes
        and previous.buffer != current.buffer
    )
    if has_raw and not has_war and not has_waw:
        axes = _infer_raw_axis_group(previous, current)
        if axes is not None:
            if not axes:
                return "block", (), placement
            return "grid", axes, placement
    if has_war and not has_raw and not has_waw:
        # A WAR is the ownership dual of a RAW: every old reader must finish
        # before a new writer may reuse the byte range.  Reverse the owner-map
        # relation so a broadcast reader followed by an axis-sharded writer,
        # for example, rendezvous only on the newly introduced owner axis.
        axes = _infer_raw_axis_group(current, previous)
        if axes is not None:
            if not axes:
                return "block", (), placement
            return "grid", axes, placement
    return "grid", (), placement


def _requires_device(access: _Access) -> bool:
    """Whether this access reaches another chip's instance of the bytes.

    A typed partial-group access reaches every owner of that group, including
    peer chips. Ordinary local accesses to the same type do not. Storage alone
    cannot establish that distinction.
    """
    if access.effect.scope is MemoryAccessScope.DEVICE:
        return True
    value_type = access.distributed_type
    return (
        access.effect.owner_access is MemoryOwnerAccess.PARTIAL_GROUP
        and value_type is not None
        and value_type.partial is not None
        and any(
            value_type.placement.hierarchy_levels[axis] in {"c", "d"}
            and value_type.placement.hierarchy[axis] > 1
            for axis in value_type.partial.axes
        )
    )


def _resolved_scope(access: _Access) -> MemoryAccessScope:
    if access.effect.scope is not MemoryAccessScope.INFERRED:
        return access.effect.scope
    if access.sharing_scope is MemorySharingScope.BLOCK:
        return MemoryAccessScope.BLOCK
    return (
        MemoryAccessScope.CHIP
        if access.sharing_scope in {
            MemorySharingScope.DIE,
            MemorySharingScope.CHIP,
        }
        or access.is_reference
        # The current NVIDIA workspace is explicitly chip-scoped. Distributed
        # views in that arena are therefore chip-visible unless pure-RAW
        # owner-map inference below proves a block or placement-axis group.
        or access.distributed_type is not None
        or access.distributed_storage_kind
        in {
            DistributedBufferStorageKind.COMPACT_PER_OWNER,
            DistributedBufferStorageKind.COMPACT_PER_CHIP,
        }
        else MemoryAccessScope.BLOCK
    )


def transfer_source_dependencies(module, plan, function_name, calls):
    """Reuse the physical hazard analysis for reads moved to producer tasks.

    Keep every preceding writer, including disjoint portions of one source
    and pooled-storage reuse. A newer local write cannot discharge an older
    cross-owner publication requirement.
    """
    resolver = CallAccessResolver(module, plan, _node_accesses)
    bindings = dict(plan.function_map[function_name].values)
    history = []
    result = {}
    for call in calls:
        accesses = resolver.accesses(function_name, module.node_map[call.call_id], bindings)
        source_spans = tuple(plan.buffer_map[value].physical_access_span for value in call.transfer_sources)
        reads = tuple(access for access in accesses
                      if access.effect.physical_mode & MemoryAccessMode.READ
                      and any(span.may_alias(plan.buffer_map[access.buffer].physical_access_span)
                              for span in source_spans))
        result[call.call_id] = tuple(dict.fromkeys(
            (previous.node, _hazard_requirement(previous, current))
            for previous in history for current in reads
            if _conflicts(previous, current)
        ))
        history.extend(access for access in accesses if access.effect.physical_mode & MemoryAccessMode.WRITE)
    return result
