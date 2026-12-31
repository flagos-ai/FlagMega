# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lower graph call order to first-class bufferized execution functions."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.passes.tir.lowering.materialize_execution_calls import (
    _execution_dependencies,
    _kernel_call,
    _kernel_primitive,
)
from flagmega.compiler.core.passes.tir.lowering.materialize_execution_calls import _nested_call as _nested_call
from flagmega.errors import IRVerificationError
from flagmega.ir import (
    ExecutionFunction,
    IRModule,
    KernelDefinition,
    KernelInvoke,
    PrimFunctionCall,
    Sequential,
    kernel_dispatch_of,
    verify_buffer_plan,
)
from flagmega.ir.core.graph_walk import callee_first_functions, function_nodes
from flagmega.ir.tir import For, LoopMode, Range, ValueRef
from flagmega.ir.types.dim_expr import DimVar, dim


def materialize_execution_functions(module: IRModule) -> IRModule:
    """Create function-level op/call schedules fixed by Bufferize.

    This is deliberately a TIR pass rather than a codegen descriptor builder.
    Every call stores its concrete caller/callee buffer edges and caller-owned
    Shared views, so synchronization and transfer-pipeline passes operate on
    editable IR and codegen only renders that IR.
    """

    if module.execution_functions:
        raise IRVerificationError(
            "MaterializeExecutionFunctions requires an unmaterialized module; "
            "resume from its output stage to edit an existing schedule.",
            stage=module.stage,
        )
    plan = verify_buffer_plan(module)
    result: dict[str, ExecutionFunction] = {}
    for graph_function in callee_first_functions(module):
        function_plan = plan.function_map[graph_function.name]
        values = dict(function_plan.values)
        nested = {value.call: value for value in function_plan.calls}
        kernel_workspaces = {
            value.call: value for value in function_plan.kernel_calls
        }
        nodes = function_nodes(module, graph_function)
        executable_ids = frozenset(
            node.id
            for node in nodes
            if node.id in nested or _kernel_primitive(module, node) is not None
        )
        dependencies = _execution_dependencies(nodes, executable_ids)
        calls: list[PrimFunctionCall | KernelInvoke] = []
        for node in nodes:
            if node.op == "control.for":
                # The loop body is an ordinary callee: build the same nested
                # call an unrolled chain would, and put it in the region body
                # so one iteration executes exactly one layer.
                record = nested.get(node.id)
                body = Sequential()
                if record is not None:
                    try:
                        callee = result[record.callee]
                    except KeyError as error:
                        raise IRVerificationError(
                            f"ExecutionFunction @{graph_function.name} loops over "
                            f"unmaterialized @{record.callee}.",
                            stage=module.stage,
                            node_id=node.id,
                        ) from error
                    region = module.function_map[str(node.attrs["callee"])]
                    body = Sequential((_nested_call(
                        graph_function.name, node, record, callee,
                        dependencies[node.id],
                        induction=region.parameters[0] if region.parameters else None,
                    ),))
                calls.append(_structured_for(module, node, values, body))
                continue
            primitive = _kernel_primitive(module, node)
            dispatch = None if primitive is None else kernel_dispatch_of(primitive)
            if primitive is not None and dispatch is not None:
                calls.append(_kernel_call(
                    module,
                    graph_function.name,
                    node,
                    primitive,
                    dispatch,
                    values,
                    kernel_workspaces.get(node.id),
                    dependencies[node.id],
                ))
                continue
            nested_call = nested.get(node.id)
            if nested_call is not None:
                try:
                    callee = result[nested_call.callee]
                except KeyError as error:
                    raise IRVerificationError(
                        f"ExecutionFunction @{graph_function.name} calls "
                        f"unmaterialized @{nested_call.callee}.",
                        stage=module.stage,
                        node_id=node.id,
                    ) from error
                calls.append(_nested_call(
                    graph_function.name,
                    node,
                    nested_call,
                    callee,
                    dependencies[node.id],
                ))

        parameters = tuple(
            buffer_id
            for _, buffer_ids in function_plan.parameters
            for buffer_id in buffer_ids
        )
        # Logical tuple fields retain their mapping in FunctionBufferPlan;
        # the physical orchestration ABI binds each result only once.
        outputs = tuple(dict.fromkeys(
            buffer_id
            for _, buffer_ids in function_plan.outputs
            for buffer_id in buffer_ids
        ))
        written = {value for call in calls for value in getattr(call, "writes", ())}
        sources = {value for call in calls for value in getattr(call, "transfer_sources", ())}
        result[graph_function.name] = ExecutionFunction(
            graph_function.name,
            parameters,
            outputs,
            Sequential(tuple(calls)),
            attrs={
                **dict(graph_function.attrs),
                "written_parameters": tuple(_affected_parameters(plan, parameters, written)),
                "transfer_source_parameters": tuple(_affected_parameters(plan, parameters, sources)),
            },
        )
    return replace(
        module,
        # Kernel contracts survive, executable per-op functions do not. This
        # happens before synchronization/transfer lowering so only the real
        # function body can establish a P/C region or drain boundary.
        prim_functions=tuple(value for value in module.prim_functions if kernel_dispatch_of(value) is None),
        kernel_definitions=(*module.kernel_definitions, *(KernelDefinition(
            value.name, value.module_kind, value.parameters, kernel_dispatch_of(value),
            value.results, value.attrs,
        ) for value in module.prim_functions if kernel_dispatch_of(value) is not None)),
        execution_functions=tuple(
            result[function.name] for function in module.functions
        ),
    )


def _affected_parameters(plan, parameters, accesses):
    # A subspan write/transfer reads or modifies its parent's storage even
    # though the two logical buffer ids differ. Index by allocation to keep
    # this closure linear for ordinary non-aliasing function parameters.
    spans_by_allocation = {}
    for value in accesses:
        span = plan.buffer_map[value].physical_access_span
        spans_by_allocation.setdefault(span.buffer.id, []).append(span)
    for value in parameters:
        span = plan.buffer_map[value].physical_access_span
        if any(span.may_alias(access) for access in spans_by_allocation.get(span.buffer.id, ())):
            yield value


def _structured_for(module, node, values, body=None):
    """Keep a graph For as one TIR region marker; never unroll its calls."""
    bounds = [module.node_map[value] for value in node.inputs[:3]]
    if any(value.op not in {"tir.scalar_const", "builtin.scalar_const"} for value in bounds):
        raise IRVerificationError("TIR For lowering requires constant loop bounds.", node_id=node.id)
    lower, upper, step = (int(value.attrs["value"]) for value in bounds)
    region = module.function_map[str(node.attrs["callee"])]
    iter_count = int(node.attrs["iter_count"])
    iter_args = tuple(
        ValueRef(value, module.node_map[value].type)
        for value in node.inputs[3:3 + iter_count]
    )
    yields = tuple(
        ValueRef(value, module.node_map[value].type)
        for value in region.outputs
    )
    from math import prod

    from flagmega.ir import BarrierScope
    from flagmega.ir.tir.pipeline.loop_carry import LoopCarry
    plan = verify_buffer_plan(module)
    record = plan.call_map[node.id]
    carries = tuple(LoopCarry(**value.to_data()) for value in record.loop_carries)
    scope = BarrierScope.BLOCK
    if carries:
        from flagmega.compiler.core.passes.tir.bufferize.synchronization import _node_accesses, _requires_device
        from flagmega.ir.bufferization.call_accesses import CallAccessResolver
        resolver = CallAccessResolver(module, plan, _node_accesses)
        accesses = resolver.accesses(record.caller, node, dict(plan.function_map[record.caller].values))
        if any(_requires_device(access) for access in accesses):
            scope = BarrierScope.DEVICE
        elif any(
            plan.memory_space_map[plan.buffer_map[buffer].mem_span.buffer.memory_space].sharing_scope.value != "block"
            and (
                plan.buffer_map[buffer].distributed_type is not None
                and prod(
                    size
                    for size, level in zip(
                        plan.buffer_map[buffer].distributed_type.placement.hierarchy,
                        plan.buffer_map[buffer].distributed_type.placement.hierarchy_levels,
                        strict=True,
                    )
                    if level == "b"
                )
                > 1
            )
            for carry in carries
            for buffer in (carry.initial, carry.current, carry.staging, carry.yielded, carry.result)
        ):
            scope = BarrierScope.CHIP
    return For(
        loop_var=DimVar(f"{node.id}_iv", lower, max(lower, upper - step)),
        domain=Range(dim(lower), dim(upper), dim(step)),
        mode=LoopMode.SERIAL,
        body=Sequential() if body is None else body,
        iter_args=iter_args,
        yield_values=yields,
        body_function=str(node.attrs["callee"]),
        carry_bindings=carries,
        carry_scope=scope,
        call_id=node.id,
    )


__all__ = ["materialize_execution_functions"]
