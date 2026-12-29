# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bind function parameters and instantiate memory pools."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.passes.tir.bufferize.allocators.affine import allocate_affine_pool
from flagmega.compiler.core.passes.tir.bufferize.allocators.arena import _is_scalar_constant as _is_scalar_constant
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _field_binding as _field_binding
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _leaf_types as _leaf_types
from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import AliasKind, MemorySharingScope, MemorySpace, MemSpan, PhysicalBuffer


class ParameterStorage:
    def _bind_existing_storage(
        self, node, metadata_only_structural_values, function, index, last_use, get_items, output_leaf_ids
    ):
        if node.id in self.bindings:
            # Constants and their zero-copy views may be reachable from a
            # reusable callee and its caller after function-boundary
            # propagation.  Reuse only storage that is physically global;
            # overlapping ownership of function-local workspace remains a
            # verifier error instead of silently sharing an allocation.
            descriptors = tuple(self.descriptors[value] for value in self.bindings[node.id])
            if all(value.mem_span.buffer.memory_space not in self.function_pool_spaces for value in descriptors):
                return True
            raise IRVerificationError(
                f"Value {node.id!r} is owned by multiple functions but uses function-local workspace.",
                stage=self.module.stage,
                node_id=node.id,
            )
        if node.id in metadata_only_structural_values:
            # Structural values used exclusively by metadata-only kernel
            # operands carry type/shape information but have no physical
            # executable ABI.  Recording an empty binding avoids forcing
            # their source alias group into canonical-global storage.
            self.bindings[node.id] = ()
            return True
        if node.op in {"control.bank_get", "tir.bank_get"}:
            # A row access is a readonly view selected at runtime: bind it
            # to its fields' rdata group members so the generated code
            # addresses them as "group base + index * per-row stride"
            # rather than copying a row into workspace.
            self.bindings[node.id] = self._plan_bank_row(function, node, index, last_use[node.id])
            return True
        if node.op == "builtin.get_item":
            source, field_index = get_items[node.id]
            self.bindings[node.id] = _field_binding(
                self.bindings[source], self.module.node_map[source].type, field_index
            )
            return True
        if node.op == "builtin.tuple":
            # A tuple is an SSA aggregate, not a tensor-producing
            # operation. Its leaf ABI is exactly the concatenation of its
            # operands' existing buffer identities. Allocating fresh
            # leaves here disconnects a later get_item from the producer
            # that populated the operand (for example packed Q/K/V views).
            ids = tuple(buffer_id for input_id in node.inputs for buffer_id in self.bindings[input_id])
            expected_arity = len(_leaf_types(node.id, node.type))
            if len(ids) != expected_arity:
                raise IRVerificationError(
                    f"Tuple {node.id!r} has {len(ids)} physical leaves; its type requires {expected_arity}.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            self.bindings[node.id] = ids
            return True
        if node.op == "tir.ref_slice":
            self._plan_ref_slice(function, node)
            return True
        if node.op == "tir.buffer_subspan":
            self._plan_tensor_subspan(function, node, index, last_use[node.id])
            return True
        if node.op in {"distributed.sharded_view", "tir.buffer_view"}:
            if len(node.inputs) != 1 or len(self.bindings[node.inputs[0]]) != 1:
                raise IRVerificationError(
                    "A buffer view requires one tensor buffer binding.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            alias_kind = (
                "sharded_view" if node.op == "distributed.sharded_view" else str(node.attrs.get("alias_kind", ""))
            )
            source_id = self.bindings[node.inputs[0]][0]
            sharded_storage_kind = None
            sharded_backing_type = None
            if alias_kind == "sharded_view":
                (
                    sharded_storage_kind,
                    sharded_backing_type,
                ) = self._ensure_sharded_view_backing(source_id, node.id)
            self.bindings[node.id] = self._plan_value(
                function,
                node.id,
                node.type,
                index,
                last_use[node.id],
                output_leaf_ids,
                prefix=node.id,
                alias=source_id,
                role=alias_kind,
                reinterpret=alias_kind in {"vector_reinterpret", "reshape"},
                alias_kind=AliasKind.VIEW,
                distributed_storage_kind=(sharded_storage_kind if alias_kind == "sharded_view" else None),
                distributed_backing_type=(sharded_backing_type if alias_kind == "sharded_view" else None),
                memory_space=self._temporary_memory_space(node),
            )
            return True
        return False

    def _bind_delegated_storage(
        self,
        node,
        function,
        index,
        last_use,
        get_item_users,
        output_leaf_ids,
        function_argument_leaves,
        function_end,
        use_ends,
        call_records,
        lifetimes_by_space,
    ):
        if node.op == "builtin.call" or (
            node.op in {"tir.call", "control.for"} and str(node.attrs.get("callee", "")) in self.module.function_map
        ):
            # A structured loop calls its body region once per iteration,
            # so it needs the same argument/result buffer binding as an
            # ordinary call. Without it the loop has nothing to render.
            call, call_lifetimes = self._plan_call(
                function,
                node,
                index,
                last_use,
                get_item_users,
                output_leaf_ids,
                function_argument_leaves,
                function_end=function_end,
                call_end=use_ends.get(node.id, index),
            )
            call_records.append(call)
            for memory_space, values in call_lifetimes.items():
                lifetimes_by_space[memory_space].extend(values)
            return True
        if _is_scalar_constant(node.op, node.type):
            ids = []
            for buffer_id, value_type, field in _leaf_types(node.id, node.type):
                ids.append(
                    self._add_descriptor(
                        buffer_id,
                        value_type,
                        (),
                        "scalar",
                        node.id,
                        field=field,
                        physical_id=f"scalar:{buffer_id}",
                        function=None,
                        role="immediate",
                    )
                )
            self.bindings[node.id] = tuple(ids)
            return True
        return False

    def _allows_affine_pool(self, space: MemorySpace) -> bool:
        from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify

        if is_transactional_verify(self.module.metadata):
            # Packed verification operands keep their full tile and plane
            # strides at every active token count.
            return False
        if space.sharing_scope is MemorySharingScope.CHIP:
            return True
        if space.sharing_scope is not MemorySharingScope.BLOCK:
            return False
        launch = self.module.metadata.get("launch_contract")
        mesh = launch.get("grid_mesh") if isinstance(launch, Mapping) else None
        if not isinstance(mesh, Mapping):
            return True
        hierarchy = tuple(int(value) for value in mesh.get("hierarchy", ()))
        levels = str(mesh.get("hierarchy_levels", ""))
        if not hierarchy or len(hierarchy) != len(levels):
            return False
        blocks = 1
        for extent, level in zip(hierarchy, levels, strict=True):
            if level == "b":
                blocks *= extent
        return blocks == 1

    def _materialize_function_pools(self, lifetimes_by_space, affine_specs, function, call_records):
        allocation_results = {}
        pool_affines = {}
        affine_placements = {}
        for name, space in self.function_pool_spaces.items():
            lifetimes = tuple(lifetimes_by_space[name])
            avoid = self.reuse_preferences.get((function.name, name), ())
            affine_outcome = (
                allocate_affine_pool(
                    lifetimes,
                    affine_specs[name],
                    space,
                    self.allocator,
                    avoid_reuse=avoid,
                    bytes_budget=self.options.barrier_bytes_budget,
                )
                if self._allows_affine_pool(space)
                else None
            )
            if affine_outcome is not None:
                pool_affine, placements, result = affine_outcome
                pool_affines[name] = pool_affine
                affine_placements.update(placements)
                allocation_results[name] = result
            else:
                allocation_results[name] = self.allocator.allocate(
                    lifetimes,
                    space,
                    avoid_reuse=avoid,
                    bytes_budget=self.options.barrier_bytes_budget,
                )

        for name, result in allocation_results.items():
            self._record_allocation(function.name, name, result)
        offsets = {
            allocation_id: offset for result in allocation_results.values() for allocation_id, offset in result.offsets
        }
        function_allocations: dict[str, list[str]] = {name: [] for name in self.function_pool_spaces}
        for memory_space, lifetimes in lifetimes_by_space.items():
            pool_affine = pool_affines.get(memory_space)
            for lifetime in lifetimes:
                placement = affine_placements.get(lifetime.id)
                nbytes = (
                    placement.size_at(pool_affine.upper_bound)
                    if placement is not None and pool_affine is not None
                    else lifetime.nbytes
                )
                allocation = PhysicalBuffer(
                    lifetime.id,
                    memory_space,
                    nbytes,
                    lifetime.alignment,
                    offsets[lifetime.id],
                    function.name,
                    lifetime.live_start,
                    lifetime.live_end,
                    lifetime.role,
                    affine=placement,
                )
                self.physical_buffers[allocation.id] = allocation
                function_allocations[memory_space].append(allocation.id)
        for buffer_id, descriptor in tuple(self.descriptors.items()):
            if descriptor.function == function.name and self._is_function_pool_storage(descriptor.storage):
                physical = self.physical_buffers[descriptor.mem_span.buffer.id]
                self.descriptors[buffer_id] = replace(
                    descriptor,
                    mem_span=MemSpan(
                        physical,
                        descriptor.mem_span.start,
                        descriptor.mem_span.size,
                    ),
                )
        resolved_calls = tuple(
            replace(
                call,
                memory_pools=tuple(
                    replace(
                        pool,
                        offset=(0 if pool.allocation is None else offsets[pool.allocation]),
                        affine=(None if pool.allocation is None else affine_placements.get(pool.allocation)),
                    )
                    for pool in call.memory_pools
                ),
            )
            for call in call_records
        )
        return allocation_results, pool_affines, function_allocations, resolved_calls
