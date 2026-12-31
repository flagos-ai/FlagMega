# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Plan nested invocation operands, result aliases, and frames."""

from __future__ import annotations

from flagmega.compiler.core.passes.tir.bufferize.allocation import BufferLifetime
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _leaf_types as _leaf_types
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import (
    _top_level_leaf_indices as _top_level_leaf_indices,
)
from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import CallBufferBinding, CallMemoryPoolBinding
from flagmega.ir.bufferization.loop_carry import LoopCarryBinding
from flagmega.ir.core.model import RefType, logical_type


class CallPlanning:
    def _plan_call(
        self,
        function,
        node,
        index,
        last_use,
        get_item_users,
        output_leaf_ids,
        function_argument_leaves,
        *,
        function_end,
        call_end=None,
    ) -> tuple[CallBufferBinding, list[BufferLifetime]]:
        callee_name = str(node.attrs["callee"])
        callee = self.module.function_map[callee_name]
        callee_plan = self.function_plans[callee_name]
        # A For's first three operands are its bounds and its body's first
        # parameter is the induction value, which the loop supplies rather
        # than the caller. Everything after that binds positionally.
        is_loop = node.op == "control.for"
        # The loop's own induction value binds the body's first formal, so it
        # is planned as a scalar the loop produces rather than a caller edge.
        induction = callee.parameters[0] if is_loop else None
        formals = tuple(callee.parameters[1:]) if is_loop else tuple(callee.parameters)
        actuals = tuple(node.inputs[3:]) if is_loop else tuple(node.inputs)
        if len(actuals) != len(formals):
            raise IRVerificationError(
                f"Call {node.id!r} passes {len(actuals)} arguments to @{callee_name}, which requires {len(formals)}.",
                stage=self.module.stage,
                node_id=node.id,
            )
        arguments, carries, actual_node_for_formal = self._bind_call_arguments(
            induction, formals, actuals, node, is_loop, function, index, last_use
        )
        alias_results, view_results, formal_to_actual = self._resolve_call_result_aliases(
            arguments, callee_name, callee_plan, actual_node_for_formal, node, last_use, index, function
        )

        actual_results, ids, formal_results = self._bind_call_results(
            callee_plan,
            node,
            is_loop,
            callee_name,
            function,
            alias_results,
            index,
            last_use,
            get_item_users,
            output_leaf_ids,
            view_results,
            function_argument_leaves,
        )
        loop_carries = []
        if is_loop:
            public_ids = []
            field_indices = _top_level_leaf_indices(node.type)
            carry_position = 0
            for ordinal, ((buffer_id, value_type, field), (_, yielded)) in enumerate(
                zip(_leaf_types(node.id, node.type), actual_results, strict=True)
            ):
                field_index = field_indices[ordinal]
                field_type = node.type.fields[field_index] if field_index is not None else node.type
                if isinstance(logical_type(field_type), RefType):
                    public_ids.append(yielded)
                    continue
                formal, initial, current, staging = carries[carry_position]
                carry_position += 1
                (public,) = self._plan_value(
                    function,
                    node.id,
                    value_type,
                    index,
                    self._field_live_end(node.id, field_index, index, last_use, get_item_users),
                    output_leaf_ids,
                    prefix=buffer_id,
                    field=field,
                    role="loop_result",
                    distributed_storage_kind=self.descriptors[yielded].distributed_storage_kind,
                    distributed_backing_type=self.descriptors[yielded].distributed_backing_type,
                )
                public_ids.append(public)
                loop_carries.append(LoopCarryBinding(formal, initial, current, staging, yielded, public))
            ids = public_ids
        self.bindings[node.id] = tuple(ids)
        lifetimes: dict[str, list[BufferLifetime]] = {name: [] for name in self.function_pool_spaces}
        # A callee's pool frame holds results the caller keeps reading after the
        # call returns.  Reserving it for the call step alone lets the caller
        # place its own buffers inside the frame, on top of data a later step
        # still reads, so the frame stays live until the last use of anything
        # the call produced.
        frame_live_end = max(
            [index, last_use.get(node.id, index)]
            + [last_use.get(user, index) for user in get_item_users.get(node.id, ())]
        )
        # Non-loop calls release scratch after completion. Pools backing
        # formal results stay live through the last use of those results.
        reuse_call_scratch = (function.name == self.module.entry and self.concurrent_programs) or not is_loop
        memory_pools = self._allocate_call_frames(
            callee_plan,
            node,
            function,
            frame_live_end,
            reuse_call_scratch,
            formal_results,
            index,
            call_end,
            callee_name,
            lifetimes,
            function_end,
        )
        return CallBufferBinding(
            node.id,
            function.name,
            callee_name,
            tuple(arguments),
            tuple(actual_results),
            memory_pools=tuple(memory_pools),
            loop_carries=tuple(loop_carries),
        ), lifetimes

    def _bind_call_arguments(self, induction, formals, actuals, node, is_loop, function, index, last_use):
        arguments = []
        carries = []
        actual_node_for_formal: dict[str, str] = {}
        if induction is not None:
            # The induction value is produced by the loop, so its formal is
            # its own actual: one scalar slot the loop writes each iteration.
            for formal in self.bindings.get(induction, ()):
                arguments.append((formal, formal))
                actual_node_for_formal[formal] = induction
        for argument_index, (formal_id, actual_id) in enumerate(zip(formals, actuals, strict=True)):
            if formal_id not in self.bindings or actual_id not in self.bindings:
                # Readonly parameter-bank storage is addressed by row access
                # inside the callee, so neither side owns a planned buffer and
                # there is nothing to bind for this argument position.
                continue
            # Keep distinct names: the pair being iterated is the whole
            # argument list, so rebinding it here would truncate the walk.
            formal_leaves = self.bindings[formal_id]
            actual_leaves = self.bindings[actual_id]
            if len(formal_leaves) != len(actual_leaves):
                raise IRVerificationError(
                    f"Call {node.id!r} argument {actual_id!r} does not match formal {formal_id!r}.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            for formal, actual in zip(formal_leaves, actual_leaves, strict=True):
                self._reconcile_call_argument_storage_abi(formal, actual)
                self._verify_call_argument_physical_abi(node.id, formal, actual)
            if (
                is_loop
                and argument_index < int(node.attrs["iter_count"])
                and not isinstance(logical_type(self.module.node_map[actual_id].type), RefType)
            ):
                current_leaves = []
                for leaf_index, (formal, initial) in enumerate(zip(formal_leaves, actual_leaves, strict=True)):
                    kind = _leaf_types(actual_id, self.module.node_map[actual_id].type)[leaf_index][1]
                    descriptor = self.descriptors[formal]
                    slots = []
                    for role in ("current", "staging"):
                        (slot,) = self._plan_value(
                            function,
                            node.id,
                            kind,
                            index,
                            last_use[node.id],
                            set(),
                            prefix=f"{node.id}.carry{argument_index}.{leaf_index}.{role}",
                            role="loop_carry",
                            memory_space=self.workspace_space,
                            distributed_storage_kind=descriptor.distributed_storage_kind,
                            distributed_backing_type=descriptor.distributed_backing_type,
                            owner_stride_bytes=descriptor.owner_stride_bytes,
                        )
                        self._verify_call_argument_physical_abi(node.id, formal, slot)
                        slots.append(slot)
                    current_leaves.append(slots[0])
                    carries.append((formal, initial, *slots))
                actual_leaves = tuple(current_leaves)
            arguments.extend(zip(formal_leaves, actual_leaves, strict=True))
            actual_node_for_formal.update((formal, actual_id) for formal in formal_leaves)
        return arguments, carries, actual_node_for_formal

    def _resolve_call_result_aliases(
        self, arguments, callee_name, callee_plan, actual_node_for_formal, node, last_use, index, function
    ):
        formal_to_actual = dict(arguments)
        alias_results = {}
        readonly_views = self.readonly_result_views[callee_name]
        view_results = set()
        for result, parameter in callee_plan.result_aliases:
            actual = formal_to_actual[parameter]
            descriptor = self.descriptors[actual]
            actual_node = actual_node_for_formal[parameter]
            readonly_view = (result, parameter) in readonly_views
            if readonly_view:
                view_results.add(result)
            identity_passthrough = result == parameter or readonly_view
            if (
                not identity_passthrough
                and descriptor.storage not in {"parameter", "state"}
                and not self._is_function_pool_storage(descriptor.storage)
            ):
                raise IRVerificationError(
                    f"Call {node.id!r} passes non-writable {descriptor.storage} buffer "
                    f"{actual!r} to destructive result/formal alias {result!r}->{parameter!r}.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            if (
                not identity_passthrough
                and descriptor.storage != "state"
                and last_use.get(actual_node) != index
                # Concurrent entry lifetimes deliberately extend to the
                # final join for allocation. A callee's chosen destructive
                # alias instead carries the all-call-sites ownership proof,
                # including every unordered DAG reader. Do not confuse that
                # conservative allocation interval with observable reads.
                and not (
                    function.name == self.module.entry
                    and self.concurrent_programs
                    and self.descriptors[parameter].mem_span.buffer.id not in self.non_consumable_physical_buffers
                )
            ):
                raise IRVerificationError(
                    f"Call {node.id!r} cannot overwrite still-live argument {actual_node!r}.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            alias_results[result] = actual
        return alias_results, view_results, formal_to_actual

    def _allocate_call_frames(
        self,
        callee_plan,
        node,
        function,
        frame_live_end,
        reuse_call_scratch,
        formal_results,
        index,
        call_end,
        callee_name,
        lifetimes,
        function_end,
    ):
        memory_pools = []
        for pool in callee_plan.memory_pools:
            if not pool.requires_binding:
                continue
            if pool.memory_space not in self.function_pool_spaces:
                raise IRVerificationError(
                    f"Call {node.id!r} requires unavailable function memory space {pool.memory_space!r}.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            allocation = f"callframe:{function.name}:{node.id}:{pool.memory_space}"
            pool_live_end = frame_live_end
            if reuse_call_scratch:
                holds_result = any(
                    self.descriptors[result].mem_span.buffer.memory_space == pool.memory_space
                    for result in formal_results
                )
                pool_live_end = max(index if call_end is None else call_end, frame_live_end if holds_result else index)
            persistent = pool.memory_space in self.persistent_workspace_spaces.get(callee_name, ())
            if persistent:
                # An entry-lived child must remain outside every invocation
                # allocation in each enclosing function, even between calls.
                self.persistent_workspace_spaces.setdefault(function.name, set()).add(pool.memory_space)
            lifetimes[pool.memory_space].append(
                BufferLifetime(
                    allocation,
                    pool.scope_bytes,
                    pool.alignment,
                    0 if persistent else index,
                    function_end if persistent else pool_live_end,
                    "call_memory_pool",
                )
            )
            memory_pools.append(
                CallMemoryPoolBinding(
                    pool.memory_space,
                    allocation,
                    0,
                    pool.scope_bytes,
                )
            )
        return memory_pools

    def _verify_call_argument_physical_abi(
        self,
        call_id: str,
        formal_id: str,
        actual_id: str,
    ) -> None:
        """Require caller storage to match the callee's pointer interpretation."""

        formal = self.descriptors[formal_id]
        actual = self.descriptors[actual_id]
        if (
            formal.dtype != actual.dtype
            or formal.shape != actual.shape
            or formal.strides != actual.strides
            or formal.distributed_type != actual.distributed_type
            or formal.distributed_storage_kind is not actual.distributed_storage_kind
            or formal.distributed_backing_type != actual.distributed_backing_type
            or formal.component_stride_bytes != actual.component_stride_bytes
        ):
            raise IRVerificationError(
                f"Call {call_id!r} actual buffer {actual_id!r} does not match "
                f"formal buffer {formal_id!r} physical ABI "
                "(dtype/shape/stride/distribution/storage kind/backing).",
                stage=self.module.stage,
                node_id=call_id,
            )
