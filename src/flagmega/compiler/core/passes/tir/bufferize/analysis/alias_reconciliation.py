# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Alias reconciliation."""

from __future__ import annotations

from dataclasses import replace
from math import prod

from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import _dense_strides as _dense_strides
from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import (
    AliasKind,
    BufferDescriptor,
    MemoryAllocationScope,
    MemorySharingScope,
    MemSpan,
    PhysicalBuffer,
)
from flagmega.ir.core.model import DistributedType, Function
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import (
    chip_shared_backing_type,
    is_component_shard_subview,
    is_fully_replicated,
    is_local_shard_subview,
)


class AliasReconciliation:
    def _ensure_sharded_view_backing(
        self,
        source_id: str,
        view_node_id: str,
    ) -> tuple[DistributedBufferStorageKind, DistributedType | None]:
        """Select or materialize the coordinate backing for a shard view.

        PyFTT's semantic ``ShardedView`` may reassign physical block axes
        because every owner writes its disjoint canonical coordinates (or an
        idempotent broadcast replica).  A compact-per-owner descriptor cannot
        represent that contract: its MemSpan exposes only one dense local
        component.  Promote the entire physical alias group to canonical
        logical spans, matching nncase ``EnsureChipLocalShardedBacking``, only
        for complete non-partial values. An unresolved device partial instead
        retains its exact compact component and requires a real chip-shared
        parent backing for a different local mesh.

        A fully broadcast value in a block-scoped pool is different: every
        block already owns a complete logical replica. Preserve that physical
        placement and expose canonical coordinates only inside the replica.
        """

        source = self.descriptors[source_id]
        if source.distributed_type is None:
            # Tensor constants and scalar immediates already expose their
            # complete logical allocation.  Only the distributed view needs
            # the canonical-global annotation.
            return DistributedBufferStorageKind.CANONICAL_GLOBAL, None
        if source.distributed_storage_kind.exposes_logical_coordinates:
            # A previous narrowing/reshape can already expose the complete
            # image inside each block's private replica. Changing its semantic
            # owners does not turn those independent images into shared
            # storage or authorize electing just one block to populate them.
            return source.distributed_storage_kind, None
        view = self.module.node_map[view_node_id]
        target_type = view.type
        source_space = self.options.memory_space_map.get(
            source.mem_span.buffer.memory_space
        )
        if (
            source_space is not None
            and source_space.sharing_scope is MemorySharingScope.BLOCK
            and source_space.allocation_scope is MemoryAllocationScope.FUNCTION
            and source_space.kind != "shared"
            and is_fully_replicated(source.distributed_type)
            and isinstance(target_type, DistributedType)
            and is_local_shard_subview(source.distributed_type, target_type)
        ):
            return DistributedBufferStorageKind.REPLICATED_LOCAL, None
        if isinstance(target_type, DistributedType) and source.distributed_storage_kind in {
            DistributedBufferStorageKind.COMPACT_LOCAL,
            DistributedBufferStorageKind.COMPACT_PER_OWNER,
            DistributedBufferStorageKind.COMPACT_PER_CHIP,
        }:
            storage_type = source.storage_distributed_type
            if (source.distributed_storage_kind is DistributedBufferStorageKind.COMPACT_PER_CHIP
                    and storage_type is not None and source_space is not None
                    and source_space.sharing_scope is MemorySharingScope.CHIP
                    and source_space.kind != 'shared'):
                chip_backing = chip_shared_backing_type(storage_type, target_type.placement)
                if chip_backing is not None and is_component_shard_subview(chip_backing, target_type):
                    # The same complete chip component and MemSpan are read
                    # under the consumer mesh. Only block-B storage coordinates
                    # change; device ownership/reduction and physical strides
                    # remain explicit in the parent backing ABI.
                    return source.distributed_storage_kind, chip_backing
            if (
                storage_type is not None
                and is_component_shard_subview(storage_type, target_type)
            ):
                # Preserve the dense component of the coarser source shard.
                # The target ABI maps its local coordinates relative to this
                # explicit parent origin instead of pretending that the
                # smaller target shard begins at byte zero.
                return source.distributed_storage_kind, storage_type
        if source.distributed_type.partial is not None:
            raise IRVerificationError(
                'Partial view requires the same owner compact backing or a complete chip-shared component.',
                node_id=view_node_id, stage=self.module.stage)
        self._promote_alias_group_to_canonical(source_id, view_node_id)
        return DistributedBufferStorageKind.CANONICAL_GLOBAL, None

    def _promote_alias_group_to_canonical(self, source_id: str, use_node_id: str) -> None:
        """Constrain every producer/view in a MemSpan group before codegen."""
        source = self.descriptors[source_id]
        physical_id = source.physical_id
        aliases = [
            (buffer_id, descriptor)
            for buffer_id, descriptor in self.descriptors.items()
            if descriptor.physical_id == physical_id
        ]
        if not aliases:
            raise IRVerificationError(
                f"Canonical backing source {source_id!r} has no physical alias group.",
                stage=self.module.stage,
                node_id=use_node_id,
            )
        for buffer_id, descriptor in aliases:
            if descriptor.distributed_type is None:
                raise IRVerificationError(
                    f"Canonical backing cannot promote storage shared with non-distributed "
                    f"buffer {buffer_id!r}.",
                    stage=self.module.stage,
                    node_id=use_node_id,
                )

        old_physical = source.mem_span.buffer
        aliases_by_id = dict(aliases)
        canonical_offsets = {}

        def canonical_offset(buffer_id):
            if buffer_id in canonical_offsets:
                return canonical_offsets[buffer_id]
            descriptor = aliases_by_id[buffer_id]
            parent_id = descriptor.alias_of
            if parent_id in aliases_by_id:
                offset = canonical_offset(parent_id)
                node = self.module.node_map.get(descriptor.source_node)
                if node is not None and node.op == "tir.buffer_subspan":
                    from flagmega.ir.ops.tir.buffer_subspan import dense_subspan_offset
                    offset += dense_subspan_offset(aliases_by_id[parent_id].shape, descriptor.shape,
                                                    node.attrs["offsets"], descriptor.dtype.itemsize)
                elif descriptor.mem_span.start != aliases_by_id[parent_id].mem_span.start:
                    raise IRVerificationError(
                        "Canonical promotion requires a typed subspan offset.", node_id=use_node_id
                    )
            else:
                offset = descriptor.byte_offset
            canonical_offsets[buffer_id] = offset
            return offset

        required_size = max(
            canonical_offset(buffer_id)
            + prod(descriptor.shape, start=1) * descriptor.dtype.itemsize
            for buffer_id, descriptor in aliases
        )
        promoted_physical = replace(
            old_physical,
            size=max(old_physical.nbytes, required_size),
        )
        self.physical_buffers[physical_id] = promoted_physical
        for buffer_id, descriptor in aliases:
            logical_nbytes = (
                prod(descriptor.shape, start=1) * descriptor.dtype.itemsize
            )
            promoted_span = MemSpan(
                promoted_physical,
                canonical_offsets[buffer_id],
                logical_nbytes,
            )
            promoted = replace(
                descriptor,
                strides=_dense_strides(descriptor.shape),
                mem_span=promoted_span,
                distributed_storage_kind=(
                    DistributedBufferStorageKind.CANONICAL_GLOBAL
                ),
                distributed_backing_type=None,
                owner_stride_bytes=None,
            )
            self.descriptors[buffer_id] = promoted
            self.alias_analysis.replace_span(buffer_id, promoted_span)

    def _readonly_view_path(self, result: str, parameter: str) -> bool:
        """Reuse a callee's verified full-span view proof at the call boundary."""
        current, visited = result, set()
        while current != parameter:
            if current in visited:
                return False
            visited.add(current)
            alias = self.descriptors[current].alias
            if alias is None or alias.kind not in {AliasKind.VIEW, AliasKind.IDENTITY}:
                return False
            current = alias.source
        return self.descriptors[result].mem_span.must_alias(self.descriptors[parameter].mem_span)

    def _reconcile_call_argument_storage_abi(
        self,
        formal_id: str,
        actual_id: str,
    ) -> None:
        """Promote a chip-local boundary value when the callee needs global coordinates.

        A callee parameter can become canonical after its body exposes a
        sharded view that changes the physical owner axes.  The caller's
        boundary reshard is planned before the call itself and would
        otherwise retain the compact chip-local component selected from its
        role.  Promote that caller alias group before ABI verification so the
        boundary allocation and the finalized formal use one physical
        representation.  This is driven by the formal storage contract and
        applies to every reusable function, independent of model names or
        layer indices.
        """
        formal = self.descriptors[formal_id]
        actual = self.descriptors[actual_id]
        if (
            formal.distributed_storage_kind
            is not DistributedBufferStorageKind.CANONICAL_GLOBAL
            or actual.distributed_storage_kind
            not in {
                DistributedBufferStorageKind.COMPACT_PER_OWNER,
                DistributedBufferStorageKind.COMPACT_PER_CHIP,
            }
            or formal.distributed_type != actual.distributed_type
        ):
            return
        self._promote_alias_group_to_canonical(actual.id, actual.source_node)

    def _promote_workspace_alias_group_to_result(
        self,
        function: Function,
        source: BufferDescriptor,
        result_buffer_id: str,
    ) -> None:
        """Make a view-valued function result caller-owned storage.

        A result can be a zero-copy ``ShardedView``/``BufferView`` of a value
        that was allocated before the planner knew the alias would escape the
        function.  Leaving the physical root in the SAT workspace makes the
        runtime bind the result to the workspace pool and silently ignore the
        caller's output pointer.  Result ownership is a constraint on the
        complete MemSpan alias group: promote every descriptor to one external
        physical root so the producer writes directly into caller storage.
        """

        if (
            source.distributed_type is not None
            and source.distributed_type.partial is None
            and source.distributed_storage_kind
            is not DistributedBufferStorageKind.CANONICAL_GLOBAL
        ):
            # Escaping a function constrains both ownership and coordinates.
            # A local alias may have dense per-owner strides; retaining those
            # after making the allocation caller-owned disagrees with formal
            # parameter ABIs. Refine the complete group so earlier producers
            # write canonical coordinates directly, without a runtime copy or
            # abandoning their in-place alias. Partial components stay distinct.
            self._promote_alias_group_to_canonical(source.id, source.source_node)
            source = self.descriptors[source.id]
        old_physical = source.mem_span.buffer
        if old_physical.memory_space not in self.function_pool_spaces:
            raise IRVerificationError(
                f"Result alias {result_buffer_id!r} cannot promote non-pool "
                f"storage {old_physical.memory_space!r}.",
                stage=self.module.stage,
                node_id=source.source_node,
            )
        aliases = [
            (buffer_id, descriptor)
            for buffer_id, descriptor in self.descriptors.items()
            if descriptor.function == function.name
            and descriptor.physical_id == old_physical.id
        ]
        if not aliases:
            raise IRVerificationError(
                f"Result alias {result_buffer_id!r} has no physical alias group.",
                stage=self.module.stage,
                node_id=source.source_node,
            )
        storage = "output" if function.name == self.module.entry else "return"
        physical = PhysicalBuffer(
            id=f"external:{function.name}:result:{result_buffer_id}",
            memory_space="external",
            size=old_physical.size,
            alignment=old_physical.alignment,
            function=function.name,
            role="function_result",
        )
        if physical.id in self.physical_buffers:
            raise IRVerificationError(
                f"Duplicate result PhysicalBuffer {physical.id!r}.",
                stage=self.module.stage,
                node_id=source.source_node,
            )
        self.physical_buffers.pop(old_physical.id)
        self.physical_buffers[physical.id] = physical
        for buffer_id, descriptor in aliases:
            span = MemSpan(
                physical,
                descriptor.mem_span.byte_offset,
                descriptor.mem_span.size,
            )
            promoted = replace(
                descriptor,
                storage=storage,
                mem_span=span,
                live_start=None,
                live_end=None,
            )
            self.descriptors[buffer_id] = promoted
            self.alias_analysis.replace_span(buffer_id, span)
