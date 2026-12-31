# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Concrete call-site ABI for bufferized Triton execution functions.

ExecutionFunction owns op/call order and formal/actual edges, KernelDefinition
owns kernel semantics, and BufferPlan owns physical storage. The high-level graph
is retained for edit/resume but is not the executable schedule.
"""

from __future__ import annotations

from flagmega.abi.memory.pool_abi import memory_scope_counts
from flagmega.abi.package.call_abi_bindings import CALL_ABI_SCHEMA as CALL_ABI_SCHEMA
from flagmega.abi.package.call_abi_bindings import FUNCTION_CALL_ABI_SCHEMA as FUNCTION_CALL_ABI_SCHEMA
from flagmega.abi.package.call_abi_bindings import LOCAL_BUFFER_ABI_SCHEMA as LOCAL_BUFFER_ABI_SCHEMA
from flagmega.abi.package.call_abi_bindings import _function_value_binding
from flagmega.abi.package.kernel_call_abi import _symbolic_program_launches
from flagmega.abi.package.kernel_call_abi import describe_kernel_call_abis as describe_kernel_call_abis
from flagmega.abi.package.local_buffer_abi import describe_local_buffer_abi as describe_local_buffer_abi
from flagmega.abi.package.package_plan import plain_package_value as plain_package_value
from flagmega.abi.package.transfer_call_abi import _nested_event as _nested_event
from flagmega.abi.package.transfer_call_abi import _transfer_pipeline_abi as _transfer_pipeline_abi
from flagmega.errors import CodegenError
from flagmega.ir import IRModule, execution_calls_of, verify_buffer_plan
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import Dimension


def describe_function_call_abi(
    module: IRModule,
    *,
    function_name: str | None = None,
) -> dict[str, object]:
    """Describe one bufferized function without reconstructing model roles.

    The ordered event stream contains only executable kernel calls and nested
    function calls. Ordinary graph/view nodes remain represented by the
    value-to-buffer bindings in ``FunctionBufferPlan``.
    """

    plan = verify_buffer_plan(module)
    function_name = module.entry if function_name is None else str(function_name)
    try:
        function = module.function_map[function_name]
        function_plan = plan.function_map[function_name]
    except KeyError as error:
        raise CodegenError(
            f"Cannot describe call ABI for unknown function {function_name!r}."
        ) from error

    kernel_calls = describe_kernel_call_abis(
        module, function_name=function_name
    )
    pool_scope_counts = memory_scope_counts(module, plan)
    kernel_by_id = {str(value["call"]): value for value in kernel_calls}
    nested_by_id = {value.call: value for value in function_plan.calls}
    events: list[dict[str, object]] = []
    execution = module.execution_function_map.get(function_name)
    if execution is None:
        for node in function_nodes(module, function):
            kernel = kernel_by_id.get(node.id)
            if kernel is not None:
                events.append({
                    "kind": "kernel_call",
                    "call": node.id,
                    "execution_kind": kernel["execution_kind"],
                })
                continue
            nested = nested_by_id.get(node.id)
            if nested is not None:
                events.append(_nested_event(
                    plan,
                    nested.call,
                    nested.callee,
                    nested.arguments,
                    nested.results,
                    nested.memory_pools,
                    pool_scope_counts,
                ))
    else:
        for call in execution_calls_of(execution):
            kernel = kernel_by_id.get(call.call_id)
            if kernel is not None:
                events.append({
                    "kind": "kernel_call",
                    "call": call.call_id,
                    "execution_kind": kernel["execution_kind"],
                })
                continue
            if call.callee not in module.execution_function_map:
                raise CodegenError(
                    f"Execution call {call.call_id!r} references non-executable "
                    f"callee @{call.callee}."
                )
            events.append(_nested_event(
                plan,
                call.call_id,
                call.callee,
                tuple((value.formal, value.actual) for value in call.arguments),
                tuple((value.formal, value.actual) for value in call.results),
                call.memory_pools,
                pool_scope_counts,
            ))

    described_kernel_ids = set(kernel_by_id)
    event_kernel_ids = {
        str(value["call"])
        for value in events
        if value["kind"] == "kernel_call"
    }
    described_nested_ids = (
        set(nested_by_id)
        if execution is None
        else {
            call.call_id
            for call in execution_calls_of(execution)
            if call.callee in module.execution_function_map
        }
    )
    event_nested_ids = {
        str(value["call"])
        for value in events
        if value["kind"] == "function_call"
    }
    if (
        event_kernel_ids != described_kernel_ids
        or event_nested_ids != described_nested_ids
    ):
        raise CodegenError(
            f"Function @{function_name} executable event order is incomplete: "
            f"kernels={sorted(described_kernel_ids - event_kernel_ids)}, "
            f"calls={sorted(described_nested_ids - event_nested_ids)}."
        )

    launches = _symbolic_program_launches(module, function_name)
    return {
        "schema": FUNCTION_CALL_ABI_SCHEMA,
        **({"program_launches": launches} if launches else {}),
        **({"loop_buffers": {
            buffer_id: {"actual": buffer_id, "abi": describe_local_buffer_abi(
                plan.buffer_map[buffer_id], plan, pool_scope_count=pool_scope_counts.get(
                    plan.buffer_map[buffer_id].mem_span.buffer.memory_space, 1))}
            for call in function_plan.calls for carry in call.loop_carries
            for buffer_id in (carry.initial,carry.current,carry.staging,carry.yielded,carry.result)
        }} if any(call.loop_carries for call in function_plan.calls) else {}),
        "function": function_name,
        "calling_convention": str(
            (execution.attrs if execution is not None else function.attrs).get(
                "calling_convention",
                "entry" if function_name == module.entry else "device",
            )
        ),
        "noinline": bool(
            (execution.attrs if execution is not None else function.attrs).get(
                "noinline", False
            )
        ),
        "reusable": bool(
            (execution.attrs if execution is not None else function.attrs).get(
                "reusable", False
            )
        ),
        "parameters": [
            _function_value_binding(plan, name, buffers, pool_scope_counts)
            for name, buffers in function_plan.parameters
        ],
        "outputs": [
            _function_value_binding(plan, name, buffers, pool_scope_counts)
            for name, buffers in function_plan.outputs
        ],
        "result_aliases": [
            {"result": result, "parameter": parameter}
            for result, parameter in function_plan.result_aliases
        ],
        "memory_pools": [
            {
                **pool.to_data(),
                "scope_count": pool_scope_counts.get(pool.memory_space, 1),
            }
            for pool in function_plan.memory_pools
        ],
        "kernel_calls": list(kernel_calls),
        "events": events,
    }


def dynamic_grid_expressions(recipe: TaskLaunchRecipe) -> list[object] | None:
    from flagmega.ir.types.dim_expr import ceil_div

    tasks = recipe.task_count
    if isinstance(tasks, Dimension) and not tasks.is_fixed:
        if recipe.cluster_size > 1:
            tasks = ceil_div(tasks, recipe.cluster_size) * recipe.cluster_size
        return [tasks.to_data(), 1, 1]
    return None


__all__ = [
    "CALL_ABI_SCHEMA",
    "FUNCTION_CALL_ABI_SCHEMA",
    "LOCAL_BUFFER_ABI_SCHEMA",
    "describe_function_call_abi",
    "describe_kernel_call_abis",
    "describe_local_buffer_abi",
]
