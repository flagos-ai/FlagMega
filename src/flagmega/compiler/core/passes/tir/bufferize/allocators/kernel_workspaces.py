# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Kernel workspaces."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise

from flagmega.compiler.core.passes.tir.analysis.shared_workspace import shared_workspace_buffer_id
from flagmega.compiler.core.passes.tir.bufferize.allocation import BufferLifetime, usable_capacity
from flagmega.compiler.core.passes.tir.bufferize.allocators.geometry import (
    _dense_strides,
    _place_shared_pipeline_workspaces,
)
from flagmega.compiler.core.passes.tir.bufferize.analysis.graph import callee_first_functions, function_nodes
from flagmega.compiler.core.passes.tir.bufferize.analysis.liveness import _finite_dimension as _finite_dimension
from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import BufferDescriptor, KernelCallBufferBinding, MemSpan, PhysicalBuffer
from flagmega.ir.core.model import Function


class KernelWorkspaceAllocator:
    def _plan_prim_function_shared_workspaces(self) -> None:
        """Lay out each kernel's workspaces, then separate neighboring stages."""

        from flagmega.ir.tir import kernel_dispatch_of

        functions = {}
        for function in self.module.kernel_callable_map.values():
            dispatch = kernel_dispatch_of(function)
            if dispatch is not None and dispatch.shared_workspace_buffers:
                functions[function.name] = dispatch
        if not functions:
            return
        if self.shared_space is None:
            raise IRVerificationError(
                "Selected microkernel shared workspaces have no 'shared' memory space."
            )
        if not self.shared_space.supports_lifetime_reuse:
            raise IRVerificationError("Shared memory must support lifetime allocation.")

        allocations = {}
        for name, dispatch in functions.items():
            buffers = dispatch.shared_workspace_buffers
            lifetimes = tuple(
                BufferLifetime(
                    value.mem_span.buffer.id,
                    _finite_dimension(
                        value.mem_span.size,
                        f"@{name} shared workspace {value.name!r} size",
                    ),
                    value.mem_span.buffer.alignment,
                    0,
                    0,
                    "microkernel_shared_workspace",
                )
                for value in buffers
            )
            allocated = self.allocator.allocate(lifetimes, self.shared_space)
            self._record_allocation(name, self.shared_space.name, allocated)
            allocations[name] = (lifetimes, allocated)

        bases = self._shared_pipeline_bases(functions, allocations)
        for name, dispatch in functions.items():
            lifetimes, allocated = allocations[name]
            offsets = allocated.offset_map
            for value, lifetime in zip(dispatch.shared_workspace_buffers, lifetimes, strict=True):
                physical = PhysicalBuffer(
                    lifetime.id,
                    self.shared_space.name,
                    lifetime.nbytes,
                    max(self.shared_space.granularity, lifetime.alignment),
                    bases.get(name, 0) + offsets[lifetime.id],
                    name,
                    lifetime.live_start,
                    lifetime.live_end,
                    lifetime.role,
                )
                if physical.id in self.physical_buffers:
                    raise IRVerificationError(
                        f"Duplicate shared PhysicalBuffer {physical.id!r}."
                    )
                self.physical_buffers[physical.id] = physical
                shape = tuple(
                    _finite_dimension(
                        dimension,
                        f"@{name} shared workspace {value.name!r} dimension",
                    )
                    for dimension in value.dimensions
                )
                descriptor_id = shared_workspace_buffer_id(name, value.name)
                descriptor = BufferDescriptor(
                    id=descriptor_id,
                    dtype=value.elem_type,
                    shape=shape,
                    logical_shape=(tuple(value.dimensions) if any(not axis.is_fixed for axis in value.dimensions)
                                   else None),
                    strides=_dense_strides(shape),
                    storage="shared",
                    alignment=physical.alignment,
                    mem_span=MemSpan(physical, 0, lifetime.nbytes),
                    source_node=name,
                    function=name,
                    live_start=0,
                    live_end=0,
                    role="microkernel_shared_workspace",
                )
                self.descriptors[descriptor_id] = descriptor
                self.alias_analysis.define_span(descriptor_id, descriptor.mem_span)

    def _shared_pipeline_bases(self, dispatches, allocations):
        if self.concurrent_programs or self.module.entry not in self.module.function_map:
            return {}
        # Keep one aligned layout per callable. Inline the call order for
        # adjacency only, so a reusable function keeps the same device ABI.
        orders = {}
        for function in callee_first_functions(self.module):
            order = []
            for node in function_nodes(self.module, function):
                if node.op == "control.for":
                    return {}
                if node.op not in {"tir.call", "builtin.call"}:
                    continue
                callee = str(node.attrs.get("callee", ""))
                if callee in dispatches:
                    order.append(callee)
                else:
                    order.extend(orders.get(callee, ()))
            orders[function.name] = order
        sequence = orders[self.module.entry]
        sizes = {}
        for name in dict.fromkeys(sequence):
            dispatch = dispatches[name]
            pipeline = None if dispatch.microkernel is None else dispatch.microkernel.transfer_pipeline
            if pipeline is None or pipeline.auxiliary_consumer is not None:
                return {}
            lifetimes, allocation = allocations[name]
            alignment = max(self.shared_space.granularity, *(value.alignment for value in lifetimes))
            sizes[name] = (allocation.pool_bytes, alignment)
        # Reserve space for the target's pipe state and CTA handoffs.
        reserve = 8192 + 96 * len(sequence)
        return _place_shared_pipeline_workspaces(
            sizes, pairwise(sequence), usable_capacity(self.shared_space) - reserve,
            uses=Counter(sequence),
        )

    def _plan_kernel_workspaces(
        self,
        function: Function,
        node,
        index: int,
        function_end: int,
        *,
        call_end: int | None = None,
    ) -> KernelCallBufferBinding | None:
        from flagmega.ir.tir import WorkspaceLifetime, kernel_dispatch_for_call

        dispatch = kernel_dispatch_for_call(self.module, node)
        if dispatch is None:
            return None
        bindings = []
        for requirement in dispatch.workspaces:
            if requirement.memory_space not in self.function_pool_spaces:
                raise IRVerificationError(
                    f"Kernel call {node.id!r} requests unsupported caller scratch space "
                    f"{requirement.memory_space!r}.",
                    stage=self.module.stage,
                    node_id=node.id,
                )
            persistent = requirement.lifetime is WorkspaceLifetime.PERSISTENT_ZEROED
            if persistent:
                self.persistent_workspace_spaces.setdefault(function.name, set()).add(requirement.memory_space)
            actuals = self._plan_value(
                function,
                node.id,
                requirement.type,
                0 if persistent else index,
                (
                    index if call_end is None else call_end
                ) if requirement.lifetime is WorkspaceLifetime.INVOCATION else function_end,
                set(),
                prefix=f"{node.id}.workspace.{requirement.name}",
                alignment=requirement.alignment,
                role=requirement.lifetime.buffer_role,
                memory_space=self.function_pool_spaces[requirement.memory_space],
            )
            if len(actuals) != 1:
                raise IRVerificationError(
                    f"Kernel call {node.id!r} workspace {requirement.name!r} "
                    "must lower to one physical buffer."
                )
            bindings.append((requirement.name, actuals[0]))
        return KernelCallBufferBinding(
            node.id,
            function.name,
            str(node.attrs["callee"]),
            tuple(bindings),
        )
