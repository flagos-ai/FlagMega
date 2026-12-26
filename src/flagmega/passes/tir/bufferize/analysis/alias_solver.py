# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Solve physical view aliases, ownership, and in-place reuse."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import BufferDescriptor, MemoryAllocationScope, MemorySharingScope
from flagmega.ir.core.model import DistributedType, TensorType, logical_type
from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify
from flagmega.ir.types.distributed_storage import DistributedBufferStorageKind
from flagmega.ir.types.distributed_type import (
    block_owner_count,
    chip_shared_backing_type,
    is_component_shard_subview,
    is_fully_replicated,
    is_local_shard_subview,
)
from flagmega.passes.tir.bufferize.allocators.arena import _component_shape as _component_shape
from flagmega.passes.tir.bufferize.allocators.arena import _dense_strides as _dense_strides
from flagmega.passes.tir.bufferize.analysis.alias_reconciliation import AliasReconciliation
from flagmega.passes.tir.bufferize.analysis.liveness import _descriptor_matches_type as _descriptor_matches_type
from flagmega.passes.tir.bufferize.analysis.liveness import _leaf_types as _leaf_types
from flagmega.passes.tir.bufferize.analysis.liveness import _maximum_shape as _maximum_shape
from flagmega.passes.tir.bufferize.analysis.liveness import _tensor_type as _tensor_type
from flagmega.passes.tir.bufferize.analysis.view_aliases import ViewAliases


class AliasSolver(AliasReconciliation, ViewAliases):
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





    def _named_inplace_alias(
        self,
        function,
        node,
        index,
        last_use,
        output_leaf_ids,
        *,
        result_index=None,
    ):
        if (
            function.name == self.module.entry
            and (
                node.id in output_leaf_ids
                or (
                    result_index is not None
                    and f"{node.id}.{result_index}" in output_leaf_ids
                )
            )
        ):
            return None
        if result_index is None and not isinstance(logical_type(node.type), TensorType):
            return None
        requested_space = self._temporary_memory_space(node)
        semantic_op = self._semantic_op(node)
        if semantic_op == "nn.hyper_inject":
            rows = logical_type(node.type).shape[0]
            if rows.minimum is None or rows.minimum < 2:
                return None
        for input_id in self._named_inplace_inputs(node, result_index):
            values = self.bindings.get(input_id, ())
            if last_use.get(input_id) == index and len(values) == 1:
                source = self.descriptors[values[0]]
                result_type = (node.type.fields[result_index]
                               if result_index is not None else node.type)
                # Named aliases are opportunities, not a promise that every
                # dtype/shape specialization can overwrite this input. A
                # fused output conversion must allocate its own representation.
                if not _descriptor_matches_type(source, result_type):
                    continue
                if self._shares_residual_across_stats_owners(node, source):
                    continue
                if semantic_op in {"nn.hc_pre_norm", "nn.hyper_inject", "nn.ple_gated_short_conv"} and any(
                    self.descriptors[other].mem_span.may_alias(source.mem_span)
                    for value in self._cross_tile_alias_reads(node, semantic_op)
                    for other in self.bindings.get(value, ())
                ):
                    # Other CTAs may still be reading these operands.
                    continue
                if (node.id in output_leaf_ids or (result_index is not None
                                                   and f"{node.id}.{result_index}" in output_leaf_ids)) and any(
                    other.physical_id == source.physical_id and not other.mem_span.must_alias(source.mem_span)
                    for other in self.descriptors.values()
                ):
                    # A borrowed interval cannot become an owning result by
                    # promoting its larger parent allocation to a small ABI.
                    continue
                if (
                    requested_space is not None
                    and source.storage != requested_space.name
                ):
                    continue
                source_space = self.function_pool_spaces.get(source.storage)
                # An unannotated result still requires the default pool's
                # physical domain. Optional in-place reuse cannot inherit
                # a private operand's scope: later ShardedViews may expose
                # this result to other owners. Equal-domain pools remain
                # reusable; parameter ownership is proved independently.
                if (requested_space is None and source_space is not None) and (
                    source_space.kind != self.workspace_space.kind
                    or source_space.sharing_scope is not self.workspace_space.sharing_scope
                ):
                    continue
                writable = self._is_function_pool_storage(source.storage) or (
                    function.name != self.module.entry
                    and source.storage == "parameter"
                    and source.mem_span.buffer.id not in self.non_consumable_physical_buffers
                )
                if writable and self._alias_group_is_dead_after(
                    function.name, source, index, last_use,
                    projected_tuple_fields=semantic_op == "nn.gdn_convolution",
                ):
                    return source.id
        return None

    def _dead_parameter_result_alias(self, function, node, index, last_use, output_leaf_ids, result_index=None):
        """Donate a dead caller-owned tensor to a reusable function's result."""
        # Transactional execution can launch dependent kernels before an
        # earlier CTA has finished reading a parameter. SSA order alone does
        # not prove those readers have retired.
        output_id, value_type = ((node.id, node.type) if result_index is None
                                 else (f"{node.id}.{result_index}", node.type.fields[result_index]))
        result_type = logical_type(value_type)
        if (function.name == self.module.entry or output_id not in output_leaf_ids
                or is_transactional_verify(self.module.metadata)
                or not isinstance(result_type, TensorType) or result_type.rank != 2
                or result_type.shape[0].is_fixed or self._temporary_memory_space(node) is not None
                or not node.effect.is_pure):
            return None
        for parameter in function.parameters:
            bindings = self.bindings.get(parameter, ())
            if len(bindings) != 1 or last_use.get(parameter, index) >= index:
                continue
            source = self.descriptors[bindings[0]]
            if (source.storage == "parameter"
                    and source.physical_id not in self.non_consumable_physical_buffers
                    and _descriptor_matches_type(source, value_type)
                    and self._alias_group_is_dead_after(function.name, source, index - 1, last_use)):
                return source.id
        return None

    @staticmethod
    def _cross_tile_alias_reads(node, semantic_op):
        if semantic_op == "nn.ple_gated_short_conv":
            return node.inputs[:-1]
        return node.inputs[1:]

    def _shares_residual_across_stats_owners(self, node, source):
        if self._semantic_op(node) not in {"ftt.matmul_norm_stats", "ftt.add_norm_stats"}:
            return False
        kind = source.distributed_type
        if kind is None or source.distributed_storage_kind != DistributedBufferStorageKind.CANONICAL_GLOBAL:
            return False
        # Multiple CTAs can read the same residual to produce owner-local
        # statistics. The canonical writer must not overwrite those reads.
        placement = kind.placement
        block_count = prod(extent for extent, level in zip(placement.hierarchy, placement.hierarchy_levels, strict=True)
                           if level == "b")
        return block_owner_count(kind) < block_count

    def _named_inplace_inputs(self, node, result_index) -> tuple[str, ...]:
        """Resolve TIR-owned aliases, with a legacy graph-definition fallback."""

        dispatch = None
        if node.op == "tir.call":
            from flagmega.ir.tir import kernel_dispatch_of

            function = self.module.kernel_callable_map.get(
                str(node.attrs.get("callee", ""))
            )
            dispatch = None if function is None else kernel_dispatch_of(function)
        if dispatch is not None and dispatch.inplace_alias_candidates is not None:
            output_index = 0 if result_index is None else int(result_index)
            if output_index >= len(dispatch.outputs):
                return ()
            output_name = dispatch.outputs[output_index]
            argument_indices = {
                name: index for index, name in enumerate(dispatch.arguments)
            }
            return tuple(
                node.inputs[argument_indices[value.input]]
                for value in dispatch.inplace_alias_candidates
                if value.output == output_name
            )

        semantic_op = self._semantic_op(node)
        if not semantic_op:
            return ()
        from flagmega.ir.ops.core import get_definition

        try:
            definition = get_definition(semantic_op)
        except KeyError:
            return ()
        if result_index is None:
            parameters = definition.inplace_input_parameters
        else:
            output_parameters = definition.inplace_output_parameters
            parameters = (
                ()
                if result_index >= len(output_parameters)
                or output_parameters[result_index] is None
                else (output_parameters[result_index],)
            )
        return tuple(str(parameter.read(node.inputs)) for parameter in parameters)

    def _alias_group_is_dead_after(
        self,
        function_name: str,
        source: BufferDescriptor,
        index: int,
        last_use: Mapping[str, int],
        *,
        projected_tuple_fields: bool = False,
    ) -> bool:
        """Return whether a destructive write can consume ``source``.

        The direct SSA operand may be a short-lived BufferView while another
        logical value backed by the same MemSpan remains live.  In-place
        eligibility therefore belongs to the complete physical alias group,
        not only to ``last_use[input_id]``.  Existing aliases are sufficient:
        any future value has not been defined yet and cannot preserve the old
        contents across this write.
        """

        for descriptor in self.descriptors.values():
            if (
                descriptor.function != function_name
                or not descriptor.mem_span.may_alias(source.mem_span)
            ):
                continue
            live_end = descriptor.live_end
            if live_end is None:
                live_end = last_use.get(descriptor.source_node, index)
            if int(live_end) > index:
                return False
        # Identity-forwarding nodes such as builtin.get_item, tuple assembly,
        # Ref results, and nested-call aliases intentionally reuse an existing
        # buffer id instead of manufacturing another descriptor.  Their SSA
        # liveness is therefore visible only in value->buffer bindings.  A
        # destructive consumer must preserve all of those names as well.
        for value_id, buffer_ids in self.bindings.items():
            if int(last_use.get(value_id, index)) <= index:
                continue
            if projected_tuple_fields and len(buffer_ids) > 1 and value_id not in self.full_value_reads:
                # A projected-only tuple keeps each field live through its own
                # bindings. The tuple's aggregate endpoint is not a read.
                continue
            for buffer_id in buffer_ids:
                descriptor = self.descriptors[buffer_id]
                if (
                    descriptor.function == function_name
                    and descriptor.mem_span.may_alias(source.mem_span)
                ):
                    return False
        return True

    def _token_states(self, node):
        attrs = node.attrs.get("semantic_attrs") or {}
        if node.op == "tir.call":
            from flagmega.ir.tir import kernel_dispatch_of

            function = self.module.kernel_callable_map.get(str(node.attrs.get("callee", "")))
            dispatch = None if function is None else kernel_dispatch_of(function)
            attrs = getattr(dispatch, "semantic_attrs", None) or attrs
        attrs = dict(attrs)
        return any(node.attrs.get(name) or attrs.get(name) for name in ("token_states", "deferred_updates"))
