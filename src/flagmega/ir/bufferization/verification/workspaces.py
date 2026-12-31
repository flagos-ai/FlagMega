# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify function pools and kernel shared workspaces."""

from __future__ import annotations

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization.plan import BufferPlan
from flagmega.ir.bufferization.verification.bindings import _buffer_leaf_types
from flagmega.ir.core.model import IRModule


def _verify_function_pools(plan, function, abi, allocations):
    listed_allocations = tuple(
        allocation
        for pool in abi.memory_pools
        for allocation in pool.allocations
    )
    if len(set(listed_allocations)) != len(listed_allocations):
        raise IRVerificationError(
            f"@{function.name} lists one PhysicalBuffer in multiple memory pools."
        )
    expected_allocations = {
        allocation.id
        for allocation in plan.physical_buffers
        if allocation.function == function.name
        and plan.memory_space_map[allocation.memory_space].allocation_scope.value
        == "function"
        and plan.memory_space_map[allocation.memory_space].kind != "shared"
    }
    if set(listed_allocations) != expected_allocations:
        raise IRVerificationError(
            f"@{function.name} memory-pool allocation closure differs from its "
            "PhysicalBuffers."
        )
    for pool in abi.memory_pools:
        space = plan.memory_space_map.get(pool.memory_space)
        if (
            space is None
            or space.allocation_scope.value != "function"
            or space.kind == "shared"
        ):
            raise IRVerificationError(
                f"@{function.name} pool {pool.memory_space!r} is not a "
                "function-scoped runtime memory space."
            )
        if pool.affine is not None and pool.scope_bytes != pool.affine.nbytes_for(pool.affine.upper_bound):
            raise IRVerificationError(
                f"@{function.name} affine pool {pool.memory_space!r} upper bound disagrees with scope_bytes."
            )
        for allocation_id in pool.allocations:
            allocation = allocations.get(allocation_id)
            if (
                allocation is None
                or allocation.function != function.name
                or allocation.memory_space != pool.memory_space
            ):
                raise IRVerificationError(
                    f"@{function.name} pool {pool.memory_space!r} references "
                    f"invalid allocation {allocation_id!r}."
                )
            if allocation.offset + allocation.nbytes > pool.scope_bytes:
                raise IRVerificationError(
                    f"@{function.name} allocation {allocation_id!r} exceeds "
                    f"its {pool.memory_space!r} pool."
                )
            if allocation.alignment > pool.alignment:
                raise IRVerificationError(
                    f"@{function.name} allocation {allocation_id!r} exceeds "
                    f"its {pool.memory_space!r} base alignment."
                )
            if pool.affine is not None:
                pa = allocation.affine
                if (
                    pa is None
                    or pa.symbol != pool.affine.symbol
                    or allocation.offset != pa.start_at(pool.affine.upper_bound)
                    or allocation.nbytes != pa.size_at(pool.affine.upper_bound)
                    or not pool.affine.contains(pa)
                ):
                    raise IRVerificationError(
                        f"@{function.name} allocation {allocation_id!r} violates its affine "
                        f"{pool.memory_space!r} pool bounds."
                    )
            elif allocation.affine is not None:
                raise IRVerificationError(
                    f"@{function.name} allocation {allocation_id!r} carries affine bounds in a static pool."
                )
    for allocation_id in listed_allocations:
        allocation = allocations.get(allocation_id)
        if allocation is None or allocation.function != function.name:
            raise IRVerificationError(
                f"@{function.name} references invalid allocation {allocation_id!r}."
            )


def _verify_prim_function_abis(module: IRModule, plan: BufferPlan) -> None:
    from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call
    from flagmega.ir.tir.kernels.prim_function import PrimParameterRole

    descriptors = plan.buffer_map
    for graph_function in module.functions:
        function_plan = plan.function_map[graph_function.name]
        values = dict(function_plan.values)
        kernel_calls = {value.call: value for value in function_plan.kernel_calls}
        for node_id, actual_results in values.items():
            node = module.node_map[node_id]
            if kernel_dispatch_for_call(module, node) is None:
                continue
            primitive = module.kernel_callable_map[str(node.attrs["callee"])]
            for formal, actual_node in zip(primitive.runtime_parameters, node.inputs, strict=True):
                if formal.role is PrimParameterRole.METADATA:
                    if formal.buffers:
                        raise IRVerificationError(
                            f"Kernel call {node.id!r} metadata input "
                            f"{formal.name!r} unexpectedly owns buffers."
                        )
                    continue
                if not _buffer_leaf_types(formal.type):
                    if formal.buffers:
                        raise IRVerificationError(
                            f"Kernel call {node.id!r} non-physical input "
                            f"{formal.name!r} unexpectedly owns buffers."
                        )
                    continue
                try:
                    actual = values[actual_node]
                except KeyError as error:
                    raise IRVerificationError(
                        f"Kernel call {node.id!r} input {actual_node!r} has no physical binding."
                    ) from error
                _verify_formal_buffers(formal.buffers, actual, descriptors, node.id, formal.name)
            formal_outputs = tuple(
                buffer
                for parameter in primitive.output_parameters
                for buffer in parameter.buffers
            )
            _verify_formal_buffers(
                formal_outputs,
                actual_results,
                descriptors,
                node.id,
                "results",
            )
            workspace_record = kernel_calls[node.id]
            for parameter, (formal_name, actual_id) in zip(
                primitive.workspaces,
                workspace_record.workspaces, strict=True,
            ):
                if parameter.name != formal_name:
                    raise IRVerificationError(
                        f"Kernel call {node.id!r} workspace formal order differs."
                    )
                _verify_formal_buffers(
                    parameter.buffers,
                    (actual_id,),
                    descriptors,
                    node.id,
                    parameter.name,
                )


def _verify_prim_function_shared_workspaces(module: IRModule, plan: BufferPlan) -> None:
    from flagmega.ir.bufferization.contracts import (
        shared_workspace_buffer_id,
    )
    from flagmega.ir.tir import kernel_dispatch_of

    descriptors = plan.buffer_map
    physical_buffers = plan.physical_buffer_map
    expected_ids = set()
    for function in (*module.prim_functions, *module.kernel_definitions):
        dispatch = kernel_dispatch_of(function)
        if dispatch is None:
            continue
        for buffer in dispatch.shared_workspace_buffers:
            descriptor_id = shared_workspace_buffer_id(function.name, buffer.name)
            expected_ids.add(descriptor_id)
            descriptor = descriptors.get(descriptor_id)
            physical = physical_buffers.get(buffer.mem_span.buffer.id)
            if (
                descriptor is None
                or descriptor.storage != "shared"
                or descriptor.function != function.name
                or descriptor.role != "microkernel_shared_workspace"
                or (descriptor.logical_shape is not None and descriptor.logical_shape != buffer.dimensions)
                or descriptor.mem_span.buffer != physical
                or buffer.mem_span.buffer != physical
                or buffer.mem_span.start != descriptor.mem_span.start
                or buffer.mem_span.size != descriptor.mem_span.size
            ):
                raise IRVerificationError(
                    f"PrimFunction @{function.name} shared workspace {buffer.name!r} "
                    "does not match its buffer-plan allocation."
                )
    actual_ids = {
        value.id for value in plan.buffers
        if value.role == "microkernel_shared_workspace"
    }
    if actual_ids != expected_ids:
        raise IRVerificationError(
            "Buffer plan shared workspace set differs from selected PrimFunctions."
        )


def _verify_formal_buffers(formals, actual_ids, descriptors, call_id, label) -> None:
    if not formals or len(formals) != len(actual_ids):
        raise IRVerificationError(
            f"Kernel call {call_id!r} {label} formal/actual buffer arity differs."
        )
    for formal, actual_id in zip(formals, actual_ids, strict=True):
        actual = descriptors[actual_id]
        shape = tuple(
            value.fixed_value if value.is_fixed else value.maximum
            for value in formal.dimensions
        )
        if (
            actual.dtype != formal.elem_type
            or actual.shape != shape
            or actual.alignment < formal.mem_span.buffer.alignment
            or actual.distributed_type != formal.distributed_type
            or actual.distributed_storage_kind != formal.distributed_storage_kind
            or actual.distributed_backing_type
            != formal.distributed_backing_type
            or actual.component_stride_bytes != formal.component_stride_bytes
            or actual.strides != tuple(value.fixed_value for value in formal.strides)
        ):
            raise IRVerificationError(
                f"Kernel call {call_id!r} {label} buffer {actual_id!r} does not match "
                f"formal {formal.name!r}."
            )
