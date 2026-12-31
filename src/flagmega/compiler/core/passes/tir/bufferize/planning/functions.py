# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Plan function values and extend the lifetimes of their storage."""

from __future__ import annotations

from flagmega.compiler.core.passes.tir.bufferize.allocation import BufferLifetime
from flagmega.compiler.core.passes.tir.bufferize.allocators.affine import (
    AffineSizeSpec,
    combine_affine_sizes,
    descriptor_affine_size,
)
from flagmega.compiler.core.passes.tir.bufferize.analysis.graph import function_nodes
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import (
    _function_argument_leaf_requirements as _function_argument_leaf_requirements,
)
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _leaf_types as _leaf_types
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _maximum_shape as _maximum_shape
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import (
    _metadata_only_structural_values as _metadata_only_structural_values,
)
from flagmega.compiler.core.passes.tir.bufferize.planning.banks import _is_parameter_bank
from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import (
    BufferDescriptor,
    CallBufferBinding,
    FunctionBufferPlan,
    FunctionMemoryPool,
    KernelCallBufferBinding,
)
from flagmega.ir.core.model import Function, RefType, TupleType, VectorType, logical_type


class FunctionPlanning:
    def _plan_function(self, function: Function) -> None:
        nodes = function_nodes(self.module, function)
        metadata_only_structural_values = _metadata_only_structural_values(self.module, nodes, function)
        local_index = {node.id: index for index, node in enumerate(nodes)}
        last_use, function_end, use_ends = self._compute_value_lifetimes(function, nodes, local_index)
        get_items = {
            node.id: (node.inputs[0], int(node.attrs["index"])) for node in nodes if node.op == "builtin.get_item"
        }
        get_item_users: dict[tuple[str, int], list[str]] = {}
        for get_item_id, source in get_items.items():
            get_item_users.setdefault(source, []).append(get_item_id)
        output_leaf_ids = self._output_leaf_ids(function, get_items)
        function_argument_leaves = _function_argument_leaf_requirements(
            nodes,
            self.module.node_map,
            frozenset(self.module.function_map),
        )

        self._bind_function_parameters(function)

        lifetimes_by_space: dict[str, list[BufferLifetime]] = {name: [] for name in self.function_pool_spaces}
        call_records: list[CallBufferBinding] = []
        kernel_records: list[KernelCallBufferBinding] = []
        for index, node in enumerate(nodes):
            if node.id in function.parameters or node.op in {
                "builtin.weight",
                "builtin.const_asset",
                "builtin.parameter_bank",
                "tir.parameter_bank",
                "tir.buffer",
            }:
                # A parameter bank is a readonly storage root, like a weight:
                # its Ref value names stored rows rather than aliasing another
                # reference, so it owns no planned buffer of its own.
                continue
            if self._bind_existing_storage(
                node, metadata_only_structural_values, function, index, last_use, get_items, output_leaf_ids
            ):
                continue
            if self._bind_delegated_storage(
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
                continue
            if (self.expert_bank is not None and self.expert_bank.nvfp4 is not None
                    and node.op in {"tir.call", "tir.kernel"}):
                from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call

                dispatch = kernel_dispatch_for_call(self.module, node)
                if dispatch is not None and (
                    dispatch.semantic_op == "mem.bank_stage_async"
                    or (function.name == self.module.entry and dispatch.semantic_op == "nn.routed_experts_gather")
                ):
                    self.bindings[node.id] = (self._bind_expert_bank_root(function, node.id, node.type, "stage_base"),)
                    kernel_record = self._plan_kernel_workspaces(
                        function, node, index, function_end, call_end=use_ends.get(node.id, index)
                    )
                    if kernel_record is not None:
                        kernel_records.append(kernel_record)
                    continue
            ids = []
            if isinstance(node.type, TupleType):
                leaf_offset = 0
                for field_index, field_type in enumerate(node.type.fields):
                    field_leaf_count = len(_leaf_types("field", field_type))
                    next_leaf_offset = leaf_offset + field_leaf_count
                    is_function_argument = any(
                        ordinal in function_argument_leaves.get(node.id, ())
                        for ordinal in range(leaf_offset, next_leaf_offset)
                    )
                    leaf_offset = next_leaf_offset
                    ref_alias = self._ref_alias(node, field_type)
                    if ref_alias is not None:
                        # Ref values are physical identities, not newly
                        # allocated logical tensors.  Forwarding the binding
                        # also makes entry state outputs identical to inputs.
                        ids.extend(ref_alias)
                        continue
                    alias = self._named_inplace_alias(
                        function,
                        node,
                        index,
                        last_use,
                        output_leaf_ids,
                        result_index=field_index,
                    )
                    if alias is None:
                        alias = self._dead_parameter_result_alias(
                            function, node, index, last_use, output_leaf_ids, field_index,
                        )
                    field_ids = self._plan_value(
                        function,
                        node.id,
                        field_type,
                        index,
                        max(use_ends.get(node.id, index),
                            self._field_live_end(node.id, field_index, index, last_use, get_item_users)),
                        output_leaf_ids,
                        prefix=f"{node.id}.{field_index}",
                        field=str(field_index),
                        alias=alias,
                        role=("function_argument" if is_function_argument else None),
                        memory_space=self._temporary_memory_space(node),
                    )
                    ids.extend(field_ids)
            elif isinstance(logical_type(node.type), RefType):
                ref_alias = self._ref_alias(node, node.type)
                if ref_alias is None:
                    raise IRVerificationError(
                        f"Ref value {node.id!r} has no reference identity source.",
                        stage=self.module.stage,
                        node_id=node.id,
                    )
                # A state update returns the same physical reference.  Forward
                # its leaf bindings verbatim so function result_aliases and
                # nested CallBufferBinding edges preserve the MemSpan identity.
                ids.extend(ref_alias)
            else:
                alias = self._named_inplace_alias(function, node, index, last_use, output_leaf_ids)
                if alias is None:
                    alias = self._dead_parameter_result_alias(function, node, index, last_use, output_leaf_ids)
                ids.extend(
                    self._plan_value(
                        function,
                        node.id,
                        node.type,
                        index,
                        last_use[node.id],
                        output_leaf_ids,
                        prefix=node.id,
                        alias=alias,
                        role=("function_argument" if function_argument_leaves.get(node.id) else None),
                        memory_space=self._temporary_memory_space(node),
                    )
                )
            self.bindings[node.id] = tuple(ids)
            kernel_record = self._plan_kernel_workspaces(
                function, node, index, function_end, call_end=use_ends.get(node.id, index)
            )
            if kernel_record is not None:
                kernel_records.append(kernel_record)

        # Build one lifetime per physical allocation.  Alias chains extend the
        # root interval instead of creating overlapping rectangles. Identity-
        # forwarded Ref/call results do not create descriptors, so collect
        # physical uses from every resolved value binding as well as SSA ids.
        affine_specs = self._extend_physical_lifetimes(
            nodes, function, use_ends, function_end, lifetimes_by_space, call_records
        )

        allocation_results, pool_affines, function_allocations, resolved_calls = self._materialize_function_pools(
            lifetimes_by_space, affine_specs, function, call_records
        )
        # A readonly parameter bank contributes no buffer, so it does not
        # appear in the physical parameter list at all.
        parameters = tuple(
            (node_id, self.bindings[node_id]) for node_id in function.parameters if node_id in self.bindings
        )
        outputs = tuple((node_id, self.bindings[node_id]) for node_id in function.outputs)
        parameter_ids = {value for _, values in parameters for value in values}
        result_ids = {value for _, values in outputs for value in values}
        result_aliases = tuple(
            (result, parameter)
            for result in sorted(result_ids)
            for parameter in sorted(parameter_ids)
            if self.descriptors[result].mem_span.must_alias(self.descriptors[parameter].mem_span)
        )
        self.readonly_result_views[function.name] = frozenset(
            (result, parameter)
            for result, parameter in result_aliases
            if result != parameter
            and all(node.effect.is_pure for node in nodes)
            and self._readonly_view_path(result, parameter)
        )
        self.function_plans[function.name] = FunctionBufferPlan(
            name=function.name,
            parameters=parameters,
            outputs=outputs,
            memory_pools=(
                FunctionMemoryPool(
                    name,
                    allocation_results[name].pool_bytes,
                    max(
                        (value.alignment for value in lifetimes_by_space[name]),
                        default=space.granularity,
                    ),
                    tuple(function_allocations[name]),
                    affine=pool_affines.get(name),
                )
                for name, space in self.function_pool_spaces.items()
            ),
            calls=resolved_calls,
            kernel_calls=tuple(kernel_records),
            result_aliases=result_aliases,
            values=tuple((node.id, self.bindings[node.id]) for node in nodes if self.bindings.get(node.id)),
        )

    def _compute_value_lifetimes(self, function, nodes, local_index):
        from flagmega.compiler.core.passes.tir.bufferize.analysis.program_lifetimes import program_use_ends

        use_ends = program_use_ends(self.module, function, nodes)
        function_end = len(nodes)
        concurrent_entry = function.name == self.module.entry and self.concurrent_programs
        last_use = {node.id: use_ends.get(node.id, index) for index, node in enumerate(nodes)}
        for index, node in enumerate(nodes):
            for input_id in node.inputs:
                if input_id in local_index:
                    last_use[input_id] = max(last_use[input_id], use_ends.get(node.id, index))
        if concurrent_entry:
            # Returned aliases remain observable after all programs finish.
            for output_id in function.outputs:
                last_use[output_id] = function_end
        # A view op aliases its source's storage rather than copying it, so the
        # source is still being read wherever the view is read.  Propagate each
        # view's last use back to its source until it settles; without this a
        # row access dies at its own get_items while the call consuming those
        # views runs later, and that call's pool frame may be placed over the
        # bytes it is reading.
        aliasing = {"builtin.get_item", "builtin.tuple"}
        for _ in range(len(nodes)):
            changed = False
            for node in nodes:
                if node.op not in aliasing:
                    continue
                reach = last_use.get(node.id)
                if reach is None:
                    continue
                for input_id in node.inputs:
                    if input_id in local_index and last_use[input_id] < reach:
                        last_use[input_id] = reach
                        changed = True
            if not changed:
                break
        for output_id in function.outputs:
            last_use[output_id] = function_end
        return last_use, function_end, use_ends

    def _bind_function_parameters(self, function):
        for parameter_id in function.parameters:
            if parameter_id in self.bindings and self.module.node_map[parameter_id].op != "builtin.var":
                continue
            node = self.module.node_map[parameter_id]
            if function.name == self.module.entry and parameter_id in self.bank_roots and parameter_id != "stage_base":
                self.bindings[node.id] = (self._bind_expert_bank_root(function, node.id, node.type, node.id),)
                self.non_consumable_physical_buffers.add(f"expert_bank:{node.id}")
                continue
            if _is_parameter_bank(logical_type(node.type)):
                # Readonly bank storage is addressed by row access inside the
                # callee, exactly as a weight root is in its own function, so
                # it owns no planned buffer on either side of the call.
                continue
            ids = []
            for buffer_id, value_type, field in _leaf_types(node.id, node.type):
                shape = _maximum_shape(value_type, self.module.stage, node.id)
                # A rank-zero tensor of vectors still owns all element lanes
                # in memory; it cannot be passed as one scalar SSA value.
                scalar = not shape and not isinstance(logical_type(value_type).dtype, VectorType)
                storage = (
                    "scalar"
                    if scalar
                    else (
                        "state"
                        if isinstance(logical_type(node.type), RefType) and function.name == self.module.entry
                        else "input"
                        if function.name == self.module.entry
                        else "parameter"
                    )
                )
                ids.append(
                    self._add_descriptor(
                        buffer_id,
                        value_type,
                        shape,
                        storage,
                        node.id,
                        field=field,
                        physical_id=f"external:{function.name}:{buffer_id}",
                        function=function.name,
                        role="scalar_parameter" if scalar else "parameter",
                        alignment=self._required_alignment(node.id, leaf=buffer_id),
                    )
                )
            self.bindings[node.id] = tuple(ids)

            if node.id in self.non_consumable_parameters[function.name]:
                self.non_consumable_physical_buffers.update(self.descriptors[value].mem_span.buffer.id for value in ids)

    def _extend_physical_lifetimes(self, nodes, function, use_ends, function_end, lifetimes_by_space, call_records):
        physical_use_end: dict[str, int] = {}
        for use_index, node in enumerate(nodes):
            if node.op == "builtin.get_item":
                # Projection is an SSA binding operation, not a read of every
                # field in the tuple. Consumers of the projected binding carry
                # the selected field's real physical use.
                continue
            for input_id in node.inputs:
                for buffer_id in self.bindings.get(input_id, ()):
                    descriptor = self.descriptors[buffer_id]
                    if descriptor.function == function.name and self._is_function_pool_storage(descriptor.storage):
                        physical_use_end[descriptor.mem_span.buffer.id] = max(
                            physical_use_end.get(descriptor.mem_span.buffer.id, 0), use_ends.get(node.id, use_index)
                        )
        for output_id in function.outputs:
            for buffer_id in self.bindings[output_id]:
                descriptor = self.descriptors[buffer_id]
                if descriptor.function == function.name and self._is_function_pool_storage(descriptor.storage):
                    physical_use_end[descriptor.mem_span.buffer.id] = function_end
        physical_descriptors: dict[str, list[BufferDescriptor]] = {}
        for descriptor in self.descriptors.values():
            if descriptor.function == function.name and self._is_function_pool_storage(descriptor.storage):
                physical_descriptors.setdefault(descriptor.mem_span.buffer.id, []).append(descriptor)
        affine_specs: dict[str, dict[str, AffineSizeSpec]] = {name: {} for name in self.function_pool_spaces}
        for call in call_records:
            callee_plan = self.function_plans[call.callee]
            for pool in call.memory_pools:
                if pool.allocation is None:
                    continue
                callee_pool = callee_plan.memory_pool_map[pool.memory_space]
                if callee_pool.affine is not None:
                    affine_specs[pool.memory_space][pool.allocation] = AffineSizeSpec(
                        callee_pool.affine.symbol,
                        callee_pool.affine.lower_bound,
                        callee_pool.affine.upper_bound,
                        callee_pool.affine.fixed_bytes,
                        callee_pool.affine.linear_bytes,
                    )
        for physical_id, values in physical_descriptors.items():
            memory_space = values[0].mem_span.buffer.memory_space
            max_nbytes = max(value.mem_span.buffer.nbytes for value in values)
            affine_specs[memory_space][physical_id] = combine_affine_sizes(
                tuple(descriptor_affine_size(value) for value in values),
                max_nbytes,
            )
            lifetimes_by_space[memory_space].append(
                BufferLifetime(
                    physical_id,
                    max_nbytes,
                    max(value.alignment for value in values),
                    min(int(value.live_start) for value in values),
                    max(
                        max(int(value.live_end) for value in values),
                        physical_use_end.get(physical_id, 0),
                        self.completion_ends.get(physical_id, 0),
                    ),
                )
            )

        if self.completion_ends:
            from flagmega.compiler.core.passes.tir.bufferize.analysis.completion_lifetimes import (
                verify_completion_capacity,
            )

            verify_completion_capacity(lifetimes_by_space, self.function_pool_spaces)
        return affine_specs
