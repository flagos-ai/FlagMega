# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Materialize kernel and function invocations with execution dependencies."""

from __future__ import annotations

from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import (
    ExecutionFunction,
    IRModule,
    KernelInvoke,
    MemoryPoolFrame,
    MemSpan,
    PrimCallBinding,
    PrimFunctionCall,
    kernel_dispatch_of,
)
from flagmega.ir.core.memory_effect import MemoryAccessMode, expand_memory_effect


def _kernel_call(
    module,
    function_name,
    node,
    primitive,
    dispatch,
    values,
    workspace_record,
    dependencies,
) -> KernelInvoke:
    arguments: list[PrimCallBinding] = []
    actuals_by_parameter: dict[str, tuple[str, ...]] = {}
    for parameter, actual_value in zip(
        primitive.runtime_parameters, node.inputs, strict=True
    ):
        actual_buffers = (
            ()
            if parameter.role.value == "metadata"
            else tuple(values.get(actual_value, ()))
        )
        if len(actual_buffers) != len(parameter.buffers):
            raise IRVerificationError(
                f"Kernel call {node.id!r} parameter {parameter.name!r} has "
                f"{len(actual_buffers)} actual buffers, expected "
                f"{len(parameter.buffers)}.",
                stage=module.stage,
                node_id=node.id,
            )
        actuals_by_parameter[parameter.name] = actual_buffers
        arguments.extend(
            PrimCallBinding(formal.name, actual)
            for formal, actual in zip(
                parameter.buffers, actual_buffers, strict=True
            )
        )

    result_actuals = tuple(values.get(node.id, ()))
    result_formals = tuple(
        buffer
        for parameter in primitive.output_parameters
        for buffer in parameter.buffers
    )
    if len(result_actuals) != len(result_formals):
        raise IRVerificationError(
            f"Kernel call {node.id!r} result buffer arity differs from "
            f"@{primitive.name}.",
            stage=module.stage,
            node_id=node.id,
        )
    results = tuple(
        PrimCallBinding(formal.name, actual)
        for formal, actual in zip(result_formals, result_actuals, strict=True)
    )
    cursor = 0
    for parameter in primitive.output_parameters:
        count = len(parameter.buffers)
        actuals_by_parameter[parameter.name] = result_actuals[cursor:cursor + count]
        cursor += count

    workspace_map = (
        {} if workspace_record is None else dict(workspace_record.workspaces)
    )
    workspaces: list[PrimCallBinding] = []
    for parameter in primitive.workspaces:
        parameter_actuals = []
        for formal in parameter.buffers:
            try:
                actual = workspace_map[parameter.name]
            except KeyError as error:
                raise IRVerificationError(
                    f"Kernel call {node.id!r} has no workspace binding for "
                    f"{parameter.name!r}.",
                    stage=module.stage,
                    node_id=node.id,
                ) from error
            workspaces.append(PrimCallBinding(formal.name, actual))
            parameter_actuals.append(actual)
        actuals_by_parameter[parameter.name] = tuple(parameter_actuals)

    def resolve_effect(names, mode) -> tuple[str, ...]:
        return tuple(dict.fromkeys(
            actual
            for name in names
            for actual, effect in zip(
                actuals_by_parameter.get(name, ()),
                expand_memory_effect(primitive.parameter_map[name].type, dispatch.memory_effect_map[name]),
                strict=True,
            )
            if effect.physical_mode & mode
        ))

    transfer_sources: list[str] = []
    pipeline = (
        None if dispatch.microkernel is None
        else dispatch.microkernel.transfer_pipeline
    )
    if pipeline is not None:
        for channel in pipeline.channels:
            for argument_index in channel.source_argument_indices:
                parameter_name = dispatch.arguments[argument_index]
                actuals = actuals_by_parameter[parameter_name]
                if channel.inplace_partition is not None:
                    leaf_index, _ = channel.inplace_partition.source_leaf(primitive.parameter_map[parameter_name].type)
                    actuals = (actuals[leaf_index],)
                transfer_sources.extend(actuals)
        for argument_index in pipeline.producer_read_argument_indices:
            parameter_name = dispatch.arguments[argument_index]
            transfer_sources.extend(actuals_by_parameter[parameter_name])

    shared = tuple(
        _caller_shared_buffer(function_name, node.id, value)
        for value in dispatch.shared_workspace_buffers
    )
    return KernelInvoke(
        call_id=node.id,
        kernel=primitive.name,
        arguments=tuple(arguments),
        results=results,
        workspaces=tuple(workspaces),
        shared_workspace_buffers=shared,
        transfer_sources=tuple(dict.fromkeys(transfer_sources)),
        reads=resolve_effect(dispatch.reads, MemoryAccessMode.READ),
        writes=resolve_effect(dispatch.writes, MemoryAccessMode.WRITE),
        effect_kind=node.effect.kind.value,
        effect_resource=node.effect.resource,
        dependencies=dependencies,
    )


def _nested_call(
    function_name, node, record, callee, dependencies, *, induction=None
) -> PrimFunctionCall:
    argument_map = dict(record.arguments)
    result_map = {}
    for formal, actual in record.results:
        if formal in result_map and result_map[formal] != actual:
            raise IRVerificationError(
                f"Call {node.id!r} binds physical result {formal!r} to different caller buffers."
            )
        result_map[formal] = actual
    # A loop's induction value is produced by the loop itself, so its formal
    # is its own actual rather than a caller-side buffer.
    arguments = tuple(
        PrimCallBinding(
            formal,
            formal if formal == induction else argument_map[formal],
        )
        for formal in callee.parameters
    )
    results = tuple(
        PrimCallBinding(formal, result_map[formal])
        for formal in callee.results
    )
    written_formals = set(callee.attrs.get("written_parameters", ()))
    source_formals = set(callee.attrs.get("transfer_source_parameters", ()))
    writes = tuple(dict.fromkeys((
        *(argument_map[value] for value in callee.parameters if value in written_formals),
        *(result_map[value] for value in callee.results),
    )))
    shared = tuple(
        _caller_shared_buffer(function_name, node.id, buffer)
        for call in callee.body.fields
        for buffer in _call_shared_buffers(call)
    )
    return PrimFunctionCall(
        call_id=node.id,
        callee=record.callee,
        arguments=arguments,
        results=results,
        shared_workspace_buffers=shared,
        transfer_sources=tuple(
            argument_map[value]
            for value in callee.parameters
            if value in source_formals
        ),
        reads=tuple(value.actual for value in arguments),
        writes=writes,
        effect_kind=node.effect.kind.value,
        effect_resource=node.effect.resource,
        memory_pools=tuple(
            MemoryPoolFrame(
                pool.memory_space,
                pool.allocation,
                pool.offset,
                pool.scope_bytes,
            )
            for pool in record.memory_pools
        ),
        dependencies=dependencies,
    )


def _kernel_primitive(module: IRModule, node):
    if node.op != "tir.call":
        return None
    primitive = module.kernel_callable_map.get(str(node.attrs.get("callee", "")))
    if primitive is None or kernel_dispatch_of(primitive) is None:
        return None
    return primitive


def _execution_dependencies(nodes, executable_ids) -> dict[str, tuple[str, ...]]:
    """Lower SSA and resource-effect order to explicit execution edges.

    Physical buffers cannot define this relation: bufferization intentionally
    aliases views and in-place call results.  The graph is consulted exactly
    once here, while it still owns SSA semantics.  Later TIR passes, editable
    dumps, verification, and codegen consume only these call-id edges.
    """

    node_map = {node.id: node for node in nodes}
    memo: dict[str, tuple[str, ...]] = {}

    def nearest_executable(node_id: str) -> tuple[str, ...]:
        if node_id in executable_ids:
            return (node_id,)
        if node_id in memo:
            return memo[node_id]
        node = node_map.get(node_id)
        if node is None:
            return ()
        result = tuple(dict.fromkeys(
            dependency
            for input_id in node.inputs
            for dependency in nearest_executable(input_id)
        ))
        memo[node_id] = result
        return result

    result: dict[str, tuple[str, ...]] = {}
    last_writer: dict[str, str] = {}
    readers: dict[str, list[str]] = {}
    for node in nodes:
        if node.id not in executable_ids:
            continue
        required = [
            dependency
            for input_id in node.inputs
            for dependency in nearest_executable(input_id)
            if dependency != node.id
        ]
        resource = node.effect.resource
        kind = node.effect.kind.value
        if resource is not None:
            writer = last_writer.get(resource)
            if writer is not None:
                required.append(writer)
            if kind in {"write", "read_write"}:
                required.extend(readers.get(resource, ()))
                readers[resource] = []
                last_writer[resource] = node.id
            elif kind == "read":
                readers.setdefault(resource, []).append(node.id)
        result[node.id] = tuple(dict.fromkeys(required))
    return result


def _call_shared_buffers(statement) -> tuple:
    if isinstance(statement, (PrimFunctionCall, KernelInvoke)):
        return statement.shared_workspace_buffers
    # Existing edited schedule checkpoints may already contain a pipeline
    # region. Its consumer view owns the semantic call once.
    from flagmega.ir import PipelineStage, ProducerConsumerRegion, execution_calls_of
    if isinstance(statement, PipelineStage):
        return statement.operation.shared_workspace_buffers
    if isinstance(statement, ProducerConsumerRegion):
        temporary = ExecutionFunction("_region", (), (), statement.consume_body)
        return tuple(
            buffer
            for call in execution_calls_of(temporary)
            for buffer in call.shared_workspace_buffers
        )
    return ()


def _caller_shared_buffer(function_name: str, call_id: str, buffer):
    physical = replace(
        buffer.mem_span.buffer,
        id=f"execution:{function_name}:{call_id}:{buffer.mem_span.buffer.id}",
        function=function_name,
    )
    return replace(
        buffer,
        name=f"{call_id}.{buffer.name}",
        mem_span=MemSpan(physical, buffer.mem_span.start, buffer.mem_span.size),
    )
