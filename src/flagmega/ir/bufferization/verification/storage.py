# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate physical allocations and storage descriptors."""

from __future__ import annotations

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization.mem_span import MemSpan
from flagmega.ir.bufferization.memory import AllocationStrategy, MemoryAllocationScope, MemorySharingScope, MemorySpace
from flagmega.ir.bufferization.memory_pool import ExpertBank
from flagmega.ir.bufferization.physical_buffer import PhysicalBuffer
from flagmega.ir.bufferization.verification.bindings import _MEMORY_SPACE_METADATA, _verify_offset_bindings
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind


def _verify_buffer_descriptors(module, plan, spaces, buffers, functions, physical_buffers):

    scope_values = {}
    for descriptor in plan.buffers:
        span = descriptor.mem_span
        _verify_offset_bindings(descriptor, buffers, functions, scope_values)
        if span.start.minimum is None or span.start.minimum < 0:
            raise IRVerificationError(f"Buffer {descriptor.id!r} has invalid physical bounds.")
        if span.size.minimum is None or span.size.minimum < 0:
            raise IRVerificationError(f"Buffer {descriptor.id!r} has invalid physical size.")
        if descriptor.alignment <= 0:
            raise IRVerificationError(f"Buffer {descriptor.id!r} is not aligned.")
        allocation = physical_buffers.get(span.buffer.id)
        if allocation is None:
            raise IRVerificationError(
                f"Buffer {descriptor.id!r} references missing PhysicalBuffer {span.buffer.id!r}."
            )
        if allocation != span.buffer:
            raise IRVerificationError(
                f"Buffer {descriptor.id!r} does not reference the canonical PhysicalBuffer object."
            )
        if span.absolute_start.is_fixed and span.absolute_start.fixed_value % descriptor.alignment:
            raise IRVerificationError(f"Buffer {descriptor.id!r} is not aligned.")
        if not span.is_within(MemSpan(allocation)):
            raise IRVerificationError(
                f"Buffer {descriptor.id!r} MemSpan exceeds PhysicalBuffer {allocation.id!r}."
            )
        _verify_buffer_placement(module, descriptor, allocation, spaces)

        if descriptor.alias is not None:
            try:
                source = buffers[descriptor.alias.source]
            except KeyError as error:
                raise IRVerificationError(
                    f"Buffer {descriptor.id!r} aliases missing {descriptor.alias.source!r}."
                ) from error
            if descriptor.alias.kind.value in {"identity", "inplace", "parameter", "result"}:
                valid_alias = span.must_alias(source.mem_span)
            else:
                valid_alias = span.is_within(source.mem_span)
            if not valid_alias:
                raise IRVerificationError(
                    f"Alias {descriptor.id!r} has an invalid MemSpan relative to {source.id!r}."
                )
            if (descriptor.distributed_storage_kind in {
                        DistributedBufferStorageKind.COMPACT_PER_OWNER,
                        DistributedBufferStorageKind.COMPACT_PER_CHIP,
                    }
                    and source.distributed_storage_kind in {
                        DistributedBufferStorageKind.COMPACT_PER_OWNER,
                        DistributedBufferStorageKind.COMPACT_PER_CHIP,
                    }
                    and descriptor.component_stride_bytes != source.component_stride_bytes):
                raise IRVerificationError(f"Alias {descriptor.id!r} changes its source owner stride.")
        group = (descriptor.rdata_group, descriptor.group_index, descriptor.group_count)
        if any(value is not None for value in group) and not (
            descriptor.storage == "rdata"
            and descriptor.rdata_group is not None
            and descriptor.group_index is not None
            and descriptor.group_count is not None
            and 0 <= descriptor.group_index < descriptor.group_count
        ):
            raise IRVerificationError(f"Buffer {descriptor.id!r} has an invalid rdata group.")


def _verify_buffer_placement(module, descriptor, allocation, spaces):
    if (
        descriptor.distributed_storage_kind
        is DistributedBufferStorageKind.REPLICATED_LOCAL
    ):
        space = spaces.get(allocation.memory_space)
        if (
            space is None
            or space.sharing_scope is not MemorySharingScope.BLOCK
            or space.allocation_scope.value != "function"
            or space.kind == "shared"
        ):
            raise IRVerificationError(
                f"Replicated-local buffer {descriptor.id!r} requires a "
                "non-shared function-scoped block pool."
            )
    if descriptor.distributed_storage_kind is DistributedBufferStorageKind.EXCLUSIVE_LOCAL:
        space = spaces.get(allocation.memory_space)
        if (
            space is None
            or space.sharing_scope is not MemorySharingScope.BLOCK
            or space.allocation_scope.value != "function"
            or space.kind == "shared"
        ):
            raise IRVerificationError(
                f"Exclusive-local buffer {descriptor.id!r} requires a "
                "non-shared function-scoped block pool."
            )
    if (
        descriptor.storage in spaces
        and spaces[descriptor.storage].allocation_scope.value != "external"
    ):
        expected = descriptor.storage
        if allocation.memory_space != expected:
            raise IRVerificationError(
                f"Buffer {descriptor.id!r} uses {allocation.memory_space!r}, expected {expected!r}."
            )
    elif (allocation.memory_space not in spaces or
          spaces[allocation.memory_space].allocation_scope.value != "external"):
        raise IRVerificationError(
            f"External buffer {descriptor.id!r} uses non-external PhysicalBuffer {allocation.id!r}."
        )
    source = module.node_map.get(descriptor.source_node)
    requested = None if source is None else source.metadata.get("bufferization.external_memory_space")
    if (
        spaces[allocation.memory_space].allocation_scope.value == "external"
        and allocation.memory_space != "external"
        and descriptor.alias is None
        and requested != allocation.memory_space
    ):
        raise IRVerificationError("A distinct external parameter space requires an explicit source contract.")
    if requested is not None and (allocation.memory_space != requested or
                                 spaces[allocation.memory_space].allocation_scope.value != "external"):
        raise IRVerificationError("External parameter memory space differs from its source contract.")


def _verify_physical_allocations(module, plan, spaces, functions):
    for allocation in plan.physical_buffers:
        try:
            space = spaces[allocation.memory_space]
        except KeyError as error:
            raise IRVerificationError(
                f"Allocation {allocation.id!r} uses missing memory space {allocation.memory_space!r}."
            ) from error
        if allocation.size.minimum is None or allocation.size.minimum < 0:
            raise IRVerificationError(f"Allocation {allocation.id!r} has invalid bounds.")
        if allocation.start.minimum is None or allocation.start.minimum < 0:
            raise IRVerificationError(f"Allocation {allocation.id!r} has invalid start.")
        if allocation.alignment <= 0:
            raise IRVerificationError(f"Allocation {allocation.id!r} is not aligned.")
        if allocation.start.is_fixed and allocation.start.fixed_value % allocation.alignment:
            raise IRVerificationError(f"Allocation {allocation.id!r} is not aligned.")
        if allocation.start.maximum is None or allocation.size.maximum is None:
            raise IRVerificationError(f"Allocation {allocation.id!r} requires finite byte bounds.")
        if allocation.start.maximum + allocation.size.maximum > space.maximum_bytes:
            raise IRVerificationError(f"Allocation {allocation.id!r} exceeds {space.name!r} capacity.")
        if (
            space.supports_lifetime_reuse
            and space.allocation_scope.value == "function"
            and space.kind != "shared"
        ) and (
            allocation.function not in functions
            or allocation.live_start is None
            or allocation.live_end is None
            or allocation.live_start < 0
            or allocation.live_end < allocation.live_start
        ):
            raise IRVerificationError(
                f"Workspace allocation {allocation.id!r} has no valid function lifetime."
            )
        if allocation.memory_space == "shared" and (
            allocation.function not in module.kernel_callable_map
            or allocation.live_start is None
            or allocation.live_end is None
            or allocation.live_start < 0
            or allocation.live_end < allocation.live_start
            or allocation.role != "microkernel_shared_workspace"
        ):
            raise IRVerificationError(
                f"Shared allocation {allocation.id!r} has no valid PrimFunction lifetime."
            )


def _verify_expert_bank(module, plan):
    request = module.metadata.get("expert_bank")
    expected = None if request is None else ExpertBank.from_data(request)
    if plan.expert_bank != expected:
        raise IRVerificationError("Expert bank plan differs from the module placement binding.")
    if expected is None:
        return
    roots = expected.roots
    entry_inputs = dict(plan.entry_inputs)
    if "stage_base" in entry_inputs or any(
            plan.buffer_map[buffer].storage in roots
            for _, buffers in plan.entry_outputs for buffer in buffers):
        raise IRVerificationError("Expert bank storage may not escape its context.")
    physical_by_root = {name: [] for name in roots}
    for physical in plan.physical_buffers:
        if physical.memory_space in roots:
            physical_by_root[physical.memory_space].append(physical)
    for name, root in roots.items():
        physical_id = f"expert_bank:{name}"
        space = MemorySpace(name, root.provenance, root.alignment, root.nbytes,
                            AllocationStrategy.LINEAR, allocation_scope=MemoryAllocationScope.MODULE)
        expected_physical = PhysicalBuffer(physical_id, name, root.nbytes, root.alignment, role="expert_bank")
        if plan.memory_space_map.get(name) != space or physical_by_root[name] != [expected_physical]:
            raise IRVerificationError(f"Expert bank requires one zero-offset allocation for {name!r}.")
        if name != "stage_base" and entry_inputs.get(name) != (name,):
            raise IRVerificationError(f"Expert bank entry must bind {name!r}.")
    for buffer in plan.buffers:
        if buffer.storage not in roots:
            continue
        root = roots[buffer.storage]
        if (buffer.physical_id != f"expert_bank:{root.name}"
                or (buffer.function != module.entry and root.name != "stage_base")
                or buffer.shape != root.shape or buffer.dtype != DType(root.dtype)
                or buffer.nbytes != root.nbytes or buffer.offset != 0
                or buffer.alignment != root.alignment
                or (buffer.alias is None and (buffer.role != "expert_bank"
                    or root.name != "stage_base" and buffer.id != root.name))
                or (buffer.alias is not None and (root.name == "stage_base"
                    or buffer.alias.kind.value != "view"))):
            raise IRVerificationError(f"Expert bank buffer {buffer.id!r} is not a full typed root.")
    from flagmega.ir.bufferization.contracts import expert_bank_epochs

    epochs = expert_bank_epochs(module, plan)
    if epochs != plan.expert_bank_epochs:
        raise IRVerificationError("Expert bank stage epochs differ from the verified program DAG.")


def _verify_explicit_memory_placements(module, plan, values) -> None:
    """Keep editable placement annotations authoritative after resume.

    ``bufferization.memory_space`` is part of the editable Python IR contract,
    rather than a transient allocator hint.  A resumed/corrupted checkpoint
    must therefore fail when its serialized BufferPlan no longer implements
    the annotated placement.
    """

    buffers = plan.buffer_map
    spaces = plan.memory_space_map
    for node_id, binding in values:
        requested = module.node_map[node_id].metadata.get(
            _MEMORY_SPACE_METADATA
        )
        if requested is None:
            continue
        name = str(requested)
        space = spaces.get(name)
        if (
            space is None
            or not space.supports_lifetime_reuse
            or space.allocation_scope.value != "function"
            or space.kind == "shared"
        ):
            raise IRVerificationError(
                f"Node {node_id!r} requests invalid function memory space "
                f"{name!r}.",
                stage=module.stage,
                node_id=node_id,
            )
        for buffer_id in binding:
            descriptor = buffers[buffer_id]
            if (
                descriptor.storage != name
                or descriptor.mem_span.buffer.memory_space != name
            ):
                raise IRVerificationError(
                    f"Node {node_id!r} requests memory space {name!r}, but "
                    f"buffer {buffer_id!r} is placed in "
                    f"{descriptor.mem_span.buffer.memory_space!r}.",
                    stage=module.stage,
                    node_id=node_id,
                )


def _verify_inplace_memory_domains(module, plan, values) -> None:
    """A resumed optional alias must honor the implicit default domain too."""

    buffers = plan.buffer_map
    spaces = plan.memory_space_map
    default = spaces[plan.default_workspace]
    for node_id, binding in values:
        if _MEMORY_SPACE_METADATA in module.node_map[node_id].metadata:
            continue  # Explicit placement is checked separately.
        for buffer_id in binding:
            descriptor = buffers[buffer_id]
            if (
                descriptor.source_node != node_id
                or descriptor.alias is None
                or descriptor.alias.kind.value != "inplace"
            ):
                continue
            space = spaces.get(descriptor.storage)
            if (
                space is not None
                and space.supports_lifetime_reuse
                and space.allocation_scope.value == "function"
                and space.kind != "shared"
                and (space.kind != default.kind or space.sharing_scope is not default.sharing_scope)
            ):
                raise IRVerificationError(
                    f"In-place result {node_id!r} in {space.name!r} does not "
                    f"preserve the default memory domain {default.name!r}.",
                    stage=module.stage, node_id=node_id,
                )
