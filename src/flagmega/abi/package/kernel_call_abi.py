# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Describe call-site launch geometry and formal/actual bindings."""

from __future__ import annotations

from flagmega.abi.memory.pool_abi import memory_scope_counts
from flagmega.abi.memory.readonly_scalars import annotate_readonly_scalars
from flagmega.abi.package.call_abi_bindings import CALL_ABI_SCHEMA
from flagmega.abi.package.distributed_abi import kernel_execution_kind
from flagmega.abi.package.local_buffer_abi import describe_local_buffer_abi
from flagmega.abi.package.package_plan import plain_package_value
from flagmega.abi.package.transfer_call_abi import _transfer_pipeline_abi
from flagmega.abi.programs.kernel_dispatch import selected_kernel_node
from flagmega.errors import CodegenError
from flagmega.ir import (
    IRModule,
    RefType,
    execution_calls_of,
    kernel_dispatch_for_call,
    kernel_dispatch_of,
    verify_buffer_plan,
)
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import Dimension


def _symbolic_program_launches(module, function_name):
    from flagmega.abi.package.call_abi import dynamic_grid_expressions

    launches = []
    for program in module.metadata.get("kernel_program_partition", ()):
        if program.get("function", module.entry) != function_name or "launch_recipe" not in program:
            continue
        recipe = TaskLaunchRecipe.from_data(program["launch_recipe"])
        grid = dynamic_grid_expressions(recipe)
        token_rows = getattr(recipe, "token_rows", None)
        if isinstance(recipe.work_size, Dimension) or isinstance(token_rows, Dimension):
            launches.append({
                "symbol": program["symbol"],
                "grid": list(recipe.grid_upper_bound),
                "launch_recipe": recipe.to_data(),
                **({"dynamic_grid_expressions": grid} if grid is not None else {}),
            })
    return launches


def describe_kernel_call_abis(
    module: IRModule,
    *,
    function_name: str | None = None,
) -> tuple[dict[str, object], ...]:
    """Bind every selected kernel call to its actual physical buffers.

    The result follows execution order and deliberately includes collectives. An
    ordinary call receives local buffer domains regardless of its
    ``DistributedType``; only ``execution_kind`` determines whether owners
    must communicate.
    """

    plan = verify_buffer_plan(module)
    pool_scope_counts = memory_scope_counts(module, plan)
    function_name = module.entry if function_name is None else str(function_name)
    execution = module.execution_function_map.get(function_name)
    if execution is not None:
        return annotate_readonly_scalars(tuple(
            _execution_kernel_call_abi(
                module, plan, call, pool_scope_counts
            )
            for call in execution_calls_of(execution)
            if call.callee in module.kernel_callable_map
        ), module, plan)
    try:
        graph_function = module.function_map[function_name]
        function_plan = plan.function_map[function_name]
    except KeyError as error:
        raise CodegenError(
            f"Cannot describe kernel calls for unknown function {function_name!r}."
        ) from error
    values = dict(function_plan.values)
    workspace_calls = plan.kernel_call_map
    calls: list[dict[str, object]] = []
    graph_nodes = {node.id for node in function_nodes(module, graph_function)}
    for node in module.nodes:
        if node.id not in graph_nodes:
            continue
        dispatch = kernel_dispatch_for_call(module, node)
        if dispatch is None:
            continue
        selected = selected_kernel_node(module, node)
        try:
            primitive = module.kernel_callable_map[str(node.attrs["callee"])]
        except KeyError as error:
            raise CodegenError(
                f"Kernel call {node.id!r} references a missing PrimFunction."
            ) from error

        inputs: list[dict[str, object]] = []
        for formal, actual_node_id in zip(
            primitive.runtime_parameters, node.inputs, strict=True
        ):
            actual_buffers = (
                ()
                if formal.role.value == "metadata"
                else values.get(actual_node_id, ())
            )
            inputs.append(
                _bind_parameter(
                    plan,
                    node.id,
                    formal,
                    actual_node_id,
                    actual_buffers,
                    pool_scope_counts,
                )
            )

        output_buffer_ids = values.get(node.id, ())
        outputs: list[dict[str, object]] = []
        cursor = 0
        for formal in primitive.output_parameters:
            count = len(formal.buffers)
            actual_buffers = output_buffer_ids[cursor : cursor + count]
            cursor += count
            outputs.append(
                _bind_parameter(
                    plan,
                    node.id,
                    formal,
                    node.id,
                    actual_buffers,
                    pool_scope_counts,
                )
            )
        if cursor != len(output_buffer_ids):
            raise CodegenError(
                f"Kernel call {node.id!r} binds {len(output_buffer_ids)} result "
                f"buffers, but @{primitive.name} consumes {cursor}."
            )

        workspaces: list[dict[str, object]] = []
        workspace_binding = workspace_calls.get(node.id)
        workspace_map = (
            {} if workspace_binding is None else dict(workspace_binding.workspaces)
        )
        for formal in primitive.workspaces:
            try:
                actual_id = workspace_map[formal.name]
            except KeyError as error:
                raise CodegenError(
                    f"Kernel call {node.id!r} has no actual workspace for "
                    f"formal {formal.name!r}."
                ) from error
            workspaces.append(
                _bind_parameter(
                    plan,
                    node.id,
                    formal,
                    actual_id,
                    (actual_id,),
                    pool_scope_counts,
                )
            )

        parameters = selected.attrs["parameters"]
        facts = selected.attrs["facts"]
        calls.append(
            {
                "schema": CALL_ABI_SCHEMA,
                "call": node.id,
                "callee": primitive.name,
                "semantic_op": selected.attrs["semantic_op"],
                "implementation": selected.attrs["candidate"],
                "family": str(parameters["family"]),
                "variant": str(parameters["variant"]),
                "execution_kind": kernel_execution_kind(
                    str(selected.attrs["semantic_op"]), facts
                ).value,
                "inputs": inputs,
                "outputs": outputs,
                "workspaces": workspaces,
                "semantic_attrs": plain_package_value(
                    selected.attrs.get("semantic_attrs", {})
                ),
                "parameters": plain_package_value(parameters),
                "facts": plain_package_value(facts),
                **_transfer_pipeline_abi(
                    dispatch, dispatch.shared_workspace_buffers
                ),
            }
        )
    return annotate_readonly_scalars(tuple(calls), module, plan)


def _execution_kernel_call_abi(
    module, plan, call, pool_scope_counts
) -> dict[str, object]:
    try:
        primitive = module.kernel_callable_map[call.callee]
    except KeyError as error:
        raise CodegenError(
            f"Kernel execution call {call.call_id!r} references missing "
            f"PrimFunction @{call.callee}."
        ) from error
    dispatch = kernel_dispatch_of(primitive)
    if dispatch is None or dispatch.microkernel is None:
        raise CodegenError(
            f"Kernel execution call {call.call_id!r} has no single selected "
            "KernelDispatch."
        )

    def bind_group(parameters, bindings, group):
        by_formal = {value.formal: value.actual for value in bindings}
        result = []
        for parameter in parameters:
            try:
                actuals = tuple(
                    by_formal[buffer.name] for buffer in parameter.buffers
                )
            except KeyError as error:
                raise CodegenError(
                    f"Kernel execution call {call.call_id!r} has no {group} "
                    f"binding for {error.args[0]!r}."
                ) from error
            result.append(_bind_parameter(
                plan,
                call.call_id,
                parameter,
                call.call_id,
                actuals,
                pool_scope_counts,
            ))
        expected = {
            buffer.name for parameter in parameters for buffer in parameter.buffers
        }
        if set(by_formal) != expected:
            raise CodegenError(
                f"Kernel execution call {call.call_id!r} {group} ABI differs "
                f"from @{primitive.name}."
            )
        return result

    selection = dispatch.microkernel
    parameters = dispatch.resolved_parameters
    facts = dispatch.resolved_facts
    return {
        "schema": CALL_ABI_SCHEMA,
        "call": call.call_id,
        "callee": primitive.name,
        "semantic_op": dispatch.semantic_op,
        "implementation": selection.implementation,
        "family": selection.family,
        "variant": selection.variant,
        "execution_kind": kernel_execution_kind(
            dispatch.semantic_op, facts
        ).value,
        "inputs": bind_group(
            primitive.runtime_parameters, call.arguments, "input"
        ),
        "outputs": bind_group(
            primitive.output_parameters, call.results, "output"
        ),
        "workspaces": bind_group(
            primitive.workspaces, call.workspaces, "workspace"
        ),
        "semantic_attrs": plain_package_value(dispatch.semantic_attrs),
        "parameters": plain_package_value(parameters),
        "facts": plain_package_value(facts),
        **_transfer_pipeline_abi(dispatch, call.shared_workspace_buffers),
    }


def _bind_parameter(
    plan,
    call_id,
    formal,
    actual_node_id,
    actual_buffer_ids,
    pool_scope_counts,
):
    if len(actual_buffer_ids) != len(formal.buffers):
        raise CodegenError(
            f"Kernel call {call_id!r} formal {formal.name!r} binds "
            f"{len(actual_buffer_ids)} buffers, expected {len(formal.buffers)}."
        )
    buffers = []
    for formal_buffer, actual_id in zip(
        formal.buffers, actual_buffer_ids, strict=True
    ):
        try:
            actual = plan.buffer_map[actual_id]
        except KeyError as error:
            raise CodegenError(
                f"Kernel call {call_id!r} references missing buffer {actual_id!r}."
            ) from error
        buffers.append(
            {
                "formal": formal_buffer.name,
                "actual": actual_id,
                "abi": describe_local_buffer_abi(
                    actual,
                    plan,
                    pool_scope_count=pool_scope_counts.get(
                        actual.mem_span.buffer.memory_space, 1
                    ),
                ),
            }
        )
    return {
        "formal": formal.name,
        "role": formal.role.value,
        "actual_value": actual_node_id,
        "buffers": buffers,
        **({"type": plain_package_value(formal.type.to_data())}
           if not buffers or isinstance(formal.type, RefType) else {}),
    }
