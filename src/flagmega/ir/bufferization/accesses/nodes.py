# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Expand operator effects into byte accesses for each physical buffer."""

from __future__ import annotations

from dataclasses import dataclass, replace

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import MemorySharingScope
from flagmega.ir.bufferization.accesses.partition import _resolve_access_partition
from flagmega.ir.bufferization.call_accesses import physical_identity
from flagmega.ir.core.memory_effect import (
    MemoryAccessDomain,
    MemoryAccessMode,
    MemoryAccessScope,
    MemoryEffect,
    MemoryOwnerAccess,
    expand_memory_effect,
)
from flagmega.ir.core.model import DistributedType, IRModule, RefType, TupleType, logical_type
from flagmega.ir.tir.execution.execution_kind import KernelExecutionKind, kernel_execution_kind_for_call
from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import SBP


@dataclass(frozen=True)
class _Access:
    node: str
    buffer: str
    storage: str
    physical_id: str
    offset: int
    nbytes: int
    mode: str
    distributed_type: DistributedType | None
    distributed_storage_kind: DistributedBufferStorageKind
    effect: MemoryEffect
    access_partition: tuple[str, object | None]
    is_reference: bool
    requires_full_chip: bool
    sharing_scope: MemorySharingScope
    owner_stride_bytes: int = 0
    affine_span: tuple[str, int, int, int, int] | None = None


def _node_accesses(module, plan, function_name, node, bindings):
    result: dict[tuple[object, ...], _Access] = {}
    # A cooperative/synchronized-local kernel may execute an internal grid
    # barrier without publishing a value to every placement owner.  Its
    # inter-kernel visibility is still described by typed memory effects and
    # DistributedType owner maps (for example, paged-attention merge only
    # rendezvous over its partial axis).  Only a true collective changes the
    # owner set and therefore forces the conservative full-chip fallback.
    publishes_across_chip = (
        kernel_execution_kind_for_call(module, node)
        is KernelExecutionKind.COLLECTIVE
    )
    dispatch = kernel_dispatch_for_call(module, node)
    effect_map = {} if dispatch is None else dict(dispatch.memory_effect_map)
    has_typed_effects = dispatch is not None and bool(dispatch.memory_effects)

    def add(
        buffer_id,
        effect: MemoryEffect,
        *,
        reference_access=False,
        publishes=False,
        input_access=False,
    ):
        descriptor = plan.buffer_map[buffer_id]
        if descriptor.storage in {"scalar", "rdata"} or descriptor.nbytes == 0:
            return
        # All workspace allocations of one function are ranges in the same
        # pool even when SAT assigns them distinct allocation ids.
        physical_id = physical_identity(plan, function_name, descriptor)
        access_partition = _resolve_access_partition(effect, node, module)
        # The ABI's MemSpan exposes one owner component. Cross-kernel hazards
        # in a shared pool must include all components, including SAT reuse
        # intersecting only a nonzero owner. Keep owner maps for scope proofs;
        # expanding the byte footprint does not itself require a grid barrier.
        access_span = descriptor.physical_access_span
        # Runtime-indexed views retain symbolic MemSpans for alias analysis.
        # Barrier byte ranges conservatively cover their bounded envelope;
        # never pretend a dynamic view begins at the parent's zero offset.
        access_start = access_span.absolute_start.minimum
        access_end = access_span.absolute_end.maximum
        if access_start is None or access_end is None:
            raise IRVerificationError("Synchronization requires bounded memory access spans.")
        access_bytes = access_end - access_start
        key = (
            descriptor.storage,
            physical_id,
            access_start,
            access_bytes,
            access_partition,
            descriptor.component_stride_bytes,
        )
        previous = result.get(key)
        mode = effect.physical_mode
        previous_mode = (
            MemoryAccessMode.NONE
            if previous is None
            else previous.effect.physical_mode
        )
        merged_mode = mode | previous_mode
        merged_effect = MemoryEffect(
            merged_mode,
            _merge_access_scope(
                effect.scope,
                MemoryAccessScope.INFERRED if previous is None else previous.effect.scope,
            ),
            effect.kind if previous is None or effect.kind == previous.effect.kind else "direct",
            effect.access_domain
            if previous is None or effect.access_domain == previous.effect.access_domain
            else MemoryAccessDomain(),
            effect.access_partition
            if previous is None or effect.access_partition == previous.effect.access_partition
            else {},
            effect.owner_access
            if previous is None or effect.owner_access == previous.effect.owner_access
            else MemoryOwnerAccess.PARTIAL_GROUP,
        )
        owner_type = descriptor.distributed_type
        if (input_access and mode & MemoryAccessMode.READ
                and descriptor.distributed_storage_kind is DistributedBufferStorageKind.CANONICAL_GLOBAL
                and owner_type is not None and owner_type.exclusive is not None
                and not _consumer_preserves_exclusive_blocks(owner_type, node.type)):
            # The input's E annotation identifies its writer. Canonical
            # readers executing for non-E outputs also include other blocks.
            exclusive = owner_type.exclusive
            owners = exclusive.owner_coordinates or (0,) * len(exclusive.axes)
            retained = tuple((axis, owner) for axis, owner in zip(exclusive.axes, owners, strict=True)
                             if not owner_type.placement.is_physical_block_axis(axis))
            owner_type = replace(owner_type, exclusive=(
                SBP.exclusive(tuple(axis for axis, _ in retained), tuple(owner for _, owner in retained))
                if retained else None))
            merged_effect = replace(merged_effect, scope=MemoryAccessScope.CHIP)
        result[key] = _Access(
            node.id,
            buffer_id,
            descriptor.storage,
            physical_id,
            access_start,
            access_bytes,
            _mode_name(merged_mode),
            owner_type,
            descriptor.distributed_storage_kind,
            merged_effect,
            access_partition,
            reference_access or bool(previous and previous.is_reference),
            (effect.scope in {MemoryAccessScope.CHIP, MemoryAccessScope.DEVICE}
             or publishes or bool(previous and previous.requires_full_chip)),
            plan.memory_space_map[descriptor.mem_span.buffer.memory_space].sharing_scope,
            descriptor.component_stride_bytes,
            (
                None
                if descriptor.mem_span.buffer.affine is None
                else (
                    descriptor.mem_span.buffer.affine.symbol,
                    descriptor.mem_span.buffer.affine.start_base + (
                        descriptor.mem_span.start.fixed_value if descriptor.mem_span.start.is_fixed else 0
                    ),
                    descriptor.mem_span.buffer.affine.start_stride,
                    descriptor.mem_span.buffer.affine.size_base,
                    descriptor.mem_span.buffer.affine.size_stride,
                )
            ),
        )

    argument_names = (
        tuple(dispatch.arguments)
        if dispatch is not None and len(dispatch.arguments) == len(node.inputs)
        else tuple(f"argument_{index}" for index in range(len(node.inputs)))
    )
    for input_id, argument_name in zip(node.inputs, argument_names, strict=True):
        is_reference = isinstance(
            logical_type(module.node_map[input_id].type), RefType
        )
        effect = effect_map.get(
            argument_name,
            MemoryEffect.NONE if has_typed_effects else MemoryEffect.READ,
        )
        buffers = bindings.get(input_id, ())
        leaf_effects = expand_memory_effect(module.node_map[input_id].type, effect)
        for buffer_id, leaf_effect in zip(buffers, leaf_effects if buffers else (), strict=True):
            if leaf_effect.physical_mode is not MemoryAccessMode.NONE:
                add(
                    buffer_id,
                    leaf_effect,
                    reference_access=is_reference,
                    publishes=publishes_across_chip,
                    input_access=True,
                )
    output_buffers = tuple(bindings.get(node.id, ()))
    output_effects = _expanded_output_effects(
        module,
        node,
        dispatch,
        effect_map,
        has_typed_effects,
        len(output_buffers),
    )
    for buffer_id, output_effect in zip(
        output_buffers, output_effects, strict=True
    ):
        if output_effect.physical_mode is not MemoryAccessMode.NONE:
            add(buffer_id, output_effect, publishes=publishes_across_chip)
    workspace_binding = plan.kernel_call_map.get(node.id)
    if workspace_binding is not None:
        # Invocation lifetime permits SAT reuse, but does not mean all owners
        # have finished reading scratch when one owner returns from the call.
        # Scratch is a mutable ABI buffer, not an SSA output. Include both its
        # writes and final reads so reuse by another scratch or ordinary value
        # observes the arena's real sharing scope (block-local remains local).
        for _, buffer_id in workspace_binding.workspaces:
            add(buffer_id, MemoryEffect.READ_WRITE)
    return tuple(result.values())


def _expanded_output_effects(
    module: IRModule,
    node,
    dispatch,
    effect_map,
    has_typed_effects: bool,
    output_buffer_count: int,
) -> tuple[MemoryEffect, ...]:
    if dispatch is None:
        return (MemoryEffect.WRITE,) * output_buffer_count
    default = MemoryEffect.NONE if has_typed_effects else MemoryEffect.WRITE
    effects = tuple(effect_map.get(name, default) for name in dispatch.outputs)
    primitive = module.kernel_callable_map.get(str(node.attrs.get("callee", "")))
    if primitive is None or len(primitive.output_parameters) != len(effects):
        return (_merge_effects(effects),) * output_buffer_count
    expanded = tuple(
        leaf
        for parameter, effect in zip(
            primitive.output_parameters, effects, strict=True
        )
        for leaf in expand_memory_effect(parameter.type, effect)
    )
    return (
        expanded
        if len(expanded) == output_buffer_count
        else (_merge_effects(effects),) * output_buffer_count
    )


def _merge_access_scope(
    lhs: MemoryAccessScope,
    rhs: MemoryAccessScope,
) -> MemoryAccessScope:
    if MemoryAccessScope.DEVICE in {lhs, rhs}:
        return MemoryAccessScope.DEVICE
    if MemoryAccessScope.CHIP in {lhs, rhs}:
        return MemoryAccessScope.CHIP
    if MemoryAccessScope.BLOCK in {lhs, rhs}:
        return MemoryAccessScope.BLOCK
    return MemoryAccessScope.INFERRED


def _merge_effects(effects: tuple[MemoryEffect, ...]) -> MemoryEffect:
    if not effects:
        return MemoryEffect.WRITE
    result = effects[0]
    for value in effects[1:]:
        result = MemoryEffect(
            result.mode | value.mode,
            _merge_access_scope(result.scope, value.scope),
            result.kind if result.kind == value.kind else "direct",
            result.access_domain if result.access_domain == value.access_domain else MemoryAccessDomain(),
            result.access_partition if result.access_partition == value.access_partition else {},
            result.owner_access if result.owner_access == value.owner_access else MemoryOwnerAccess.PARTIAL_GROUP,
        )
    return result


def _mode_name(mode: MemoryAccessMode) -> str:
    if mode == MemoryAccessMode.READ:
        return "read"
    if mode == MemoryAccessMode.WRITE:
        return "write"
    return "read_write"


def _consumer_preserves_exclusive_blocks(source_type, result_type) -> bool:
    """Private E data is readable only by the blocks that publish it.

    An owner-local read effect describes coordinates within an allocation;
    it does not prove that every executing block owns a populated allocation.
    An E input feeding a non-E result therefore needs chip-wide backing.
    """
    if isinstance(source_type, TupleType):
        return all(_consumer_preserves_exclusive_blocks(field, result_type)
                   for field in source_type.fields)
    if not isinstance(source_type, DistributedType) or source_type.exclusive is None:
        return True
    exclusive = source_type.exclusive
    owners = exclusive.owner_coordinates or (0,) * len(exclusive.axes)
    required = {axis: owner for axis, owner in zip(exclusive.axes, owners, strict=True)
                if source_type.placement.is_physical_block_axis(axis)}
    if not required:
        return True
    if isinstance(result_type, TupleType):
        return bool(result_type.fields) and all(
            _consumer_preserves_exclusive_blocks(source_type, field)
            for field in result_type.fields)
    if (not isinstance(result_type, DistributedType)
            or result_type.placement != source_type.placement
            or result_type.exclusive is None):
        return False
    result_exclusive = result_type.exclusive
    result_owners = result_exclusive.owner_coordinates or (0,) * len(result_exclusive.axes)
    retained = dict(zip(result_exclusive.axes, result_owners, strict=True))
    return all(retained.get(axis) == owner for axis, owner in required.items())
