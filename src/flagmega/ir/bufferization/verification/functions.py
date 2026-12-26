# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify reusable function signatures, calls, and frames."""

from __future__ import annotations

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization.plan import BufferPlan
from flagmega.ir.bufferization.verification.bindings import (
    _is_parameter_bank_value,
    _reference_leaf_flags,
    _verify_bindings,
    _verify_typed_bindings,
)
from flagmega.ir.bufferization.verification.storage import (
    _verify_explicit_memory_placements,
    _verify_inplace_memory_domains,
)
from flagmega.ir.bufferization.verification.workspaces import _verify_function_pools
from flagmega.ir.core.model import IRModule


def _verify_function_abis(module: IRModule, plan: BufferPlan) -> None:
    from flagmega.ir.tir import kernel_dispatch_for_call

    buffers = plan.buffer_map
    allocations = plan.physical_buffer_map
    for function in module.functions:
        abi = plan.function_map[function.name]
        default_pool = abi.memory_pool_map.get(plan.default_workspace)
        if default_pool is None:
            raise IRVerificationError(
                f"@{function.name} has no default {plan.default_workspace!r} memory pool."
            )
        # Readonly parameter-bank storage is addressed by row access inside the
        # function, so it contributes no physical buffer and is absent from the
        # ABI. The remaining parameters must still keep their graph order.
        physical = tuple(
            value for value in function.parameters
            if not _is_parameter_bank_value(module, value)
        )
        if tuple(value for value, _ in abi.parameters) != physical:
            raise IRVerificationError(f"@{function.name} parameter ABI is out of order.")
        if tuple(value for value, _ in abi.outputs) != function.outputs:
            raise IRVerificationError(f"@{function.name} result ABI is out of order.")
        _verify_bindings(abi.parameters, buffers, f"@{function.name} parameter")
        _verify_bindings(abi.outputs, buffers, f"@{function.name} result")
        _verify_bindings(abi.values, buffers, f"@{function.name} value")
        _verify_typed_bindings(module, abi.parameters, buffers, f"@{function.name} parameter")
        _verify_typed_bindings(module, abi.outputs, buffers, f"@{function.name} result")
        _verify_typed_bindings(module, abi.values, buffers, f"@{function.name} value")
        _verify_function_subspans(module, function, abi, buffers)

        _verify_explicit_memory_placements(module, plan, abi.values)
        _verify_inplace_memory_domains(module, plan, abi.values)
        if len(dict(abi.values)) != len(abi.values):
            raise IRVerificationError(f"@{function.name} value bindings contain duplicate nodes.")
        expected_kernel_calls = tuple(
            node_id
            for node_id, _ in abi.values
            if kernel_dispatch_for_call(module, module.node_map[node_id]) is not None
        )
        if tuple(value.call for value in abi.kernel_calls) != expected_kernel_calls:
            raise IRVerificationError(
                f"@{function.name} kernel-call workspace ABIs are missing or out of order."
            )
        _verify_function_pools(plan, function, abi, allocations)

        for result, parameter in abi.result_aliases:
            parameter_ids = {value for _, values in abi.parameters for value in values}
            result_ids = {value for _, values in abi.outputs for value in values}
            if result not in result_ids or parameter not in parameter_ids:
                raise IRVerificationError(f"@{function.name} result alias references a missing buffer.")
            if not buffers[result].mem_span.must_alias(buffers[parameter].mem_span):
                raise IRVerificationError(f"@{function.name} result alias has a different MemSpan.")
        _verify_function_calls(module, plan, function, abi, buffers, allocations)


def _verify_function_calls(module, plan, function, abi, buffers, allocations):
    from flagmega.ir.tir import kernel_dispatch_for_call

    for call in abi.calls:
        if call.caller != function.name or call.callee not in plan.function_map:
            raise IRVerificationError(f"Call ABI {call.call!r} has invalid ownership.")
        callee = plan.function_map[call.callee]
        expected_arguments = tuple(
            value for _, values in callee.parameters for value in values
        )
        expected_results = tuple(
            value for _, values in callee.outputs for value in values
        )
        if tuple(formal for formal, _ in call.arguments) != expected_arguments:
            raise IRVerificationError(f"Call {call.call!r} formal argument ABI is out of order.")
        if tuple(formal for formal, _ in call.results) != expected_results:
            raise IRVerificationError(f"Call {call.call!r} formal result ABI is out of order.")
        expected_pools = {
            pool.memory_space: pool
            for pool in callee.memory_pools
            if pool.requires_binding
        }
        if set(call.memory_pool_map) != set(expected_pools):
            raise IRVerificationError(
                f"Call {call.call!r} memory-pool frame set differs from @{call.callee}."
            )
        _verify_call_frames(call, function, allocations, expected_pools)

        bound_spans = {}
        for formal, actual in (*call.arguments, *call.results):
            if formal not in buffers or actual not in buffers:
                raise IRVerificationError(f"Call {call.call!r} binding references a missing buffer.")
            formal_span = buffers[formal].mem_span
            actual_span = buffers[actual].mem_span
            aliases = bound_spans.setdefault(formal_span.buffer.id, [])
            for previous_formal, previous_actual in aliases:
                if formal_span.must_alias(previous_formal) and not actual_span.must_alias(previous_actual):
                    raise IRVerificationError(
                        f"Call {call.call!r} binds aliased callee spans to different caller spans."
                    )
            aliases.append((formal_span, actual_span))
    for call in abi.kernel_calls:
        node = module.node_map[call.call]
        dispatch = kernel_dispatch_for_call(module, node)
        if (
            call.caller != function.name
            or dispatch is None
            or call.callee != str(node.attrs.get("callee", ""))
        ):
            raise IRVerificationError(
                f"Kernel call workspace ABI {call.call!r} has invalid ownership."
            )
        primitive = module.kernel_callable_map[call.callee]
        expected = tuple(value.name for value in primitive.workspaces)
        if tuple(formal for formal, _ in call.workspaces) != expected:
            raise IRVerificationError(
                f"Kernel call {call.call!r} workspace ABI is out of order."
            )
        if len(dict(call.workspaces)) != len(call.workspaces):
            raise IRVerificationError(
                f"Kernel call {call.call!r} has duplicate workspace bindings."
            )
        workspace_roles = {req.name: req.lifetime.buffer_role for req in dispatch.workspaces}
        for parameter, (formal, actual_id) in zip(primitive.workspaces, call.workspaces, strict=True):
            actual = buffers.get(actual_id)
            if (
                formal != parameter.name
                or actual is None
                or actual.function != function.name
                or actual.source_node != call.call
                or actual.storage != parameter.memory_space
                or actual.role != workspace_roles.get(formal, "kernel_workspace")
                or actual.mem_span.buffer.memory_space != parameter.memory_space
            ):
                raise IRVerificationError(
                    f"Kernel call {call.call!r} workspace {formal!r} has an invalid allocation."
                )


def _verify_call_frames(call, function, allocations, expected_pools):
    for memory_space, pool in call.memory_pool_map.items():
        callee_pool = expected_pools[memory_space]
        if pool.scope_bytes != callee_pool.scope_bytes:
            raise IRVerificationError(
                f"Call {call.call!r} has the wrong {memory_space!r} frame size."
            )
        if pool.allocation is None:
            raise IRVerificationError(
                f"Call {call.call!r} is missing its {memory_space!r} frame."
            )
        allocation = allocations.get(pool.allocation)
        if (
            allocation is None
            or allocation.role not in {"call_workspace", "call_memory_pool"}
            or allocation.function != function.name
            or allocation.memory_space != memory_space
            or allocation.nbytes != pool.scope_bytes
        ):
            raise IRVerificationError(
                f"Call {call.call!r} has an invalid {memory_space!r} frame."
            )
        if pool.offset != allocation.offset:
            raise IRVerificationError(
                f"Call {call.call!r} {memory_space!r} frame offset is inconsistent."
            )
        if pool.affine != allocation.affine:
            raise IRVerificationError(
                f"Call {call.call!r} {memory_space!r} affine frame differs from its allocation."
            )
        if pool.affine is not None and (
            callee_pool.affine is None
            or pool.affine.symbol != callee_pool.affine.symbol
            or pool.affine.size_base != callee_pool.affine.fixed_bytes
            or pool.affine.size_stride != callee_pool.affine.linear_bytes
        ):
            raise IRVerificationError(
                f"Call {call.call!r} {memory_space!r} affine frame size differs from @{call.callee}."
            )


def _verify_function_subspans(module, function, abi, buffers):
    values = dict(abi.values)
    for node_id, buffer_ids in abi.values:
        node = module.node_map[node_id]
        if node.op != "tir.buffer_subspan":
            continue
        from flagmega.ir.ops.tir.buffer_subspan import dense_subspan_offset

        [view_id] = buffer_ids
        [parent_id] = values[node.inputs[0]]
        view, parent = buffers[view_id], buffers[parent_id]
        offset = dense_subspan_offset(parent.component_shape, view.component_shape, node.attrs["offsets"],
                                       parent.dtype.itemsize)
        if (view.alias_of != parent_id or view.physical_id != parent.physical_id
                or view.distributed_storage_kind != parent.distributed_storage_kind
                or not view.mem_span.start.equivalent(parent.mem_span.start + offset)
                or view.component_stride_bytes != parent.component_stride_bytes):
            raise IRVerificationError(f"Tensor subspan {node_id!r} does not match its source storage interval.")
    parameter_spans = {
        buffers[value].physical_id: buffers[value].mem_span
        for _, values in abi.parameters
        for value in values
    }
    for node_id, values in abi.outputs:
        for value, is_reference in zip(values, _reference_leaf_flags(module.node_map[node_id].type), strict=True):
            span = buffers[value].mem_span
            parent = parameter_spans.get(span.buffer.id)
            if parent is not None and not span.must_alias(parent):
                raise IRVerificationError(
                    f"@{function.name} {'reference' if is_reference else 'tensor'} subspan result {value!r} "
                    "cannot be represented by the identity-only "
                    "result alias ABI. Consume the view within its function or pass it as an argument.")
