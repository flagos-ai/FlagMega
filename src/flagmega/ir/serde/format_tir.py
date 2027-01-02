# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compact nncase-style diagnostic printers for FlagMega IR and TIR."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.ir.core.model import (
    IRModule,
)
from flagmega.ir.types import DType

_DTYPE_DISPLAY_NAMES = {
    DType.BOOL: "bool",
    DType.INT32: "i32",
    DType.INT64: "i64",
    DType.BFLOAT16: "bf16",
    DType.FLOAT16: "f16",
    DType.FLOAT32: "f32",
    DType.FLOAT8_E4M3FN: "F8_E4M3",
    DType.UINT8: "U8",
}


from flagmega.ir.serde.format_types import _data_type_text, _script_type_text, _value_text


def _append_buffer_plan(lines: list[str], module: IRModule) -> None:
    data = module.metadata.get("buffer_plan")
    if not isinstance(data, Mapping):
        return
    from flagmega.ir.bufferization import (
        BUFFER_PLAN_SCHEMA,
        BufferPlan,
    )

    if data.get("schema") != BUFFER_PLAN_SCHEMA:
        return
    plan = BufferPlan.from_data(data)
    lines.extend(("", f"// buffer allocation: {plan.optimization_level} ({plan.allocator})"))
    for record in plan.allocation_records:
        objectives = ", ".join(
            f"{name}={value} [{status}, bound={bound}]"
            for name, status, value, bound in record.objectives
        )
        lines.append(f"// @{record.function}/{record.memory_space}: {record.status}"
                     + (f"; {objectives}" if objectives else ""))
    lines.extend(("", "// physical buffers"))
    for physical in plan.physical_buffers:
        lifetime = (
            ""
            if physical.live_start is None
            else f", Lifetime: [{physical.live_start}, {physical.live_end}]"
        )
        owner = "" if physical.function is None else f", Function: @{physical.function}"
        lines.append(
            f"T.PhysicalBuffer({physical.id!r}, Location: {physical.memory_space}, "
            f"Start: {physical.start}, Size: {physical.size}, Alignment: {physical.alignment}"
            f"{owner}{lifetime}, Role: {physical.role})"
        )
    lines.extend(("", "// logical buffer views"))
    for buffer in plan.buffers:
        dimensions = ",".join(str(value) for value in buffer.shape)
        logical_type = (
            _script_type_text(buffer.distributed_type)
            if buffer.distributed_type is not None
            else f"{_data_type_text(buffer.dtype)}[{dimensions}]"
        )
        strides = ",".join(str(value) for value in buffer.strides)
        alias = (
            ""
            if buffer.alias is None
            else f", Alias: {buffer.alias.kind.value}(%{buffer.alias.source})"
        )
        owner = "" if buffer.function is None else f", Function: @{buffer.function}"
        distributed_storage = (
            ""
            if buffer.distributed_storage_kind.value == "compact_local"
            else (
                ", DistributedStorage: "
                f"{buffer.distributed_storage_kind.value}"
            )
        )
        distributed_backing = (
            ""
            if buffer.distributed_backing_type is None
            else (
                ", DistributedBacking: "
                f"{_script_type_text(buffer.distributed_backing_type)}"
            )
        )
        lines.append(
            f"T.Buffer({logical_type}, "
            f"MemSpan: T.MemSpan({buffer.mem_span.buffer.id!r}, "
            f"Start: {buffer.mem_span.start}, Size: {buffer.mem_span.size}), "
            f"Strides: [{strides}], Storage: {buffer.storage}, Alignment: {buffer.alignment}"
            f"{distributed_storage}{distributed_backing}{owner}{alias}, Role: {buffer.role}) // %{buffer.id}"
        )
    kernel_calls = tuple(
        value
        for function in plan.functions
        for value in function.kernel_calls
        if value.workspaces
    )
    if kernel_calls:
        lines.extend(("", "// selected-kernel workspace call ABI"))
        for call in kernel_calls:
            bindings = ", ".join(
                f"%{formal} -> %{actual}" for formal, actual in call.workspaces
            )
            lines.append(
                f"T.KernelCallWorkspace({call.call!r}, Caller: @{call.caller}, "
                f"Callee: @{call.callee}, Bindings: [{bindings}])"
            )


def _append_prim_functions(lines: list[str], module: IRModule) -> None:
    for kernel in module.kernel_definitions:
        parameters = ", ".join(
            f"%{value.name}: {_script_type_text(value.type)} [{value.role.value}]"
            for value in kernel.parameters
        )
        lines.extend(("", f'T.KernelDef("{kernel.name}", kind={kernel.module_kind!r}, {parameters}) {{'))
        _print_tir_stmt(lines, kernel.dispatch, 2)
        lines.append("}")
    if not module.prim_functions:
        return
    for function in module.prim_functions:
        parameters = ", ".join(
            f"%{value.name}: {_script_type_text(value.type)} "
            f"[{value.role.value}"
            f"{'' if value.memory_space is None else ', ' + value.memory_space}]"
            for value in function.parameters
        )
        lines.extend(("", f'T.PrimFunc("{function.name}", kind={function.module_kind!r}, {parameters}) {{'))
        _print_tir_stmt(lines, function.body, 2)
        bindings = ", ".join(
            f"{_tir_value_text(value.value)} -> %{value.storage}"
            for value in function.results.values
        )
        lines.append(f"  T.Return({bindings})")
        lines.append("}")


def _append_execution_functions(lines: list[str], module: IRModule) -> None:
    for function in module.execution_functions:
        parameters = ", ".join(f"%{value}" for value in function.parameters)
        results = ", ".join(f"%{value}" for value in function.results)
        lines.extend((
            "",
            f'T.ExecutionFunc("{function.name}", [{parameters}]) -> [{results}] {{',
        ))
        _print_tir_stmt(lines, function.body, 2)
        lines.append("}")
    for plan in module.heterogeneous_plans:
        lines.extend(("", f'T.HeterogeneousPlan("{plan.name}", protocol={plan.protocol!r}, slots={plan.slots}) {{'))
        for value in plan.placements:
            lines.append(
                f"  {value.source_function}/{value.call_id}: {value.domain}, "
                f"implementation={value.implementation!r}, projections={value.projections}"
            )
        for value in plan.resources:
            lines.append(
                f"  resource {value.name}: {_script_type_text(value.type)}@{value.memory_space}, "
                f"alignment={value.alignment}, lifetime={value.lifetime.value}"
            )
        lines.append("}")
    for program in module.heterogeneous_programs:
        launch = program.launch
        lines.extend(
            (
                "",
                f'T.HeterogeneousProgram("{program.name}", plan={program.plan!r}) {{',
                f"  launch host={launch.host_entry}, device={launch.device_entry}, epoch={launch.epoch_resource}",
            )
        )
        for exchange in program.exchanges:
            if exchange.kind == "value_exchange":
                lines.append(
                    f"  value_exchange {exchange.name}: {exchange.producer_domain}/{exchange.producer} -> "
                    f"{exchange.consumer_domain}/{exchange.consumer}, word={exchange.state_word.to_data()!r}, "
                    f"values={[value.name for value in exchange.values]!r}"
                )
            else:
                lines.append(
                    f"  exchange {exchange.name}: source={exchange.source_function}/{exchange.origin_call_id}, "
                    f"projection={exchange.projection}, slot_stride_bytes={exchange.slot_stride_bytes}"
                )
        for worker in program.functions:
            lines.append(
                f"  worker {worker.function.name} domain={worker.domain} "
                f"source={worker.source_function} phases={worker.phase_count} {{"
            )
            _print_tir_stmt(lines, worker.function.body, 4)
            lines.append("  }")
        lines.append(f"  drain after={program.drain.after!r}, epoch={program.drain.epoch_resource}")
        lines.append("}")


def _print_kernel_dispatch(lines: list[str], statement, prefix: str) -> None:
    arguments = ", ".join(f"%{value}" for value in statement.arguments)
    outputs = ", ".join(f"%{value}" for value in statement.outputs)
    microkernel = (
        None
        if statement.microkernel is None
        else statement.microkernel.implementation
    )
    workspaces = ", ".join(
        f"%{value.name}: {_script_type_text(value.type)}@{value.memory_space}"
        for value in statement.workspaces
    )
    shared_workspaces = ", ".join(
        f"%{value.name}: {_script_type_text(value.type)}@shared"
        for value in statement.shared_workspace_buffers
    )
    alias_text = ""
    if statement.inplace_alias_candidates is not None:
        aliases = ", ".join(
            f"%{value.output} <- %{value.input}"
            for value in statement.inplace_alias_candidates
        )
        alias_text = f"InplaceAliases: [{aliases}], "
    lines.append(
        f"{prefix}T.Kernel(SemanticOp: {statement.semantic_op!r}, "
        f"SemanticCandidate: {statement.semantic_candidate!r}, "
        f"MicroKernel: {microkernel!r}, "
        f"Parameters: {_value_text(statement.resolved_parameters, script=True)}, Inputs: [{arguments}], "
        f"Workspaces: [{workspaces}], SharedWorkspaces: [{shared_workspaces}], "
        f"{alias_text}"
        f"Reads: {list(statement.reads)!r}, "
        f"Writes: {list(statement.writes)!r}) -> ({outputs})"
    )


def _print_worker_statement(lines: list[str], statement, indent: int) -> None:
    from flagmega.ir.tir.heterogeneous import ChannelBarrier, KernelPhaseInvoke, WorkerCall

    prefix = " " * indent
    if isinstance(statement, KernelPhaseInvoke):
        lines.append(
            f"{prefix}{statement.call_id}: T.KernelPhase({statement.phase!r}, "
            f"origin={statement.origin_call_id!r}, projection={statement.projection}, "
            f"exchange={statement.exchange!r}, after={statement.dependencies!r})"
        )
        return
    if isinstance(statement, ChannelBarrier):
        ranges = tuple(
            (value.storage, value.physical_id, value.offset, value.nbytes, value.mode)
            for value in statement.ranges
        )
        lines.append(
            f"{prefix}{statement.call_id}: T.ChannelBarrier({statement.event!r}, exchange={statement.exchange!r}, "
            f"sequence={statement.sequence}, epoch={statement.epoch_resource!r}, "
            f"after={statement.after!r}, ranges={ranges!r})"
        )
        return
    if isinstance(statement, WorkerCall):
        lines.append(f"{prefix}T.WorkerCall(phase_offset={statement.phase_offset}) {{")
        _print_tir_stmt(lines, statement.invocation, indent + 2)
        lines.append(prefix + "}")
        return


def _print_tir_stmt(lines: list[str], statement, indent: int) -> None:
    from flagmega.ir.tir.heterogeneous import ChannelBarrier, KernelPhaseInvoke, WorkerCall

    if isinstance(statement, (KernelPhaseInvoke, ChannelBarrier, WorkerCall)):
        _print_worker_statement(lines, statement, indent)
    else:
        _print_common_tir_stmt(lines, statement, indent)


def _print_common_tir_stmt(lines: list[str], statement, indent: int) -> None:
    from flagmega.ir.tir import (
        Barrier,
        Block,
        BufferStore,
        Evaluate,
        For,
        IfThenElse,
        KernelDispatch,
        KernelInvoke,
        Let,
        PipelineDrain,
        PipelineHandoff,
        PipelineStage,
        PrimFunctionCall,
        ProducerConsumerRegion,
        Sequential,
    )
    prefix = " " * indent
    if isinstance(statement, Sequential):
        for field in statement.fields:
            _print_tir_stmt(lines, field, indent)
        return
    if isinstance(statement, KernelDispatch):
        _print_kernel_dispatch(lines, statement, prefix)
        return
    if isinstance(statement, ProducerConsumerRegion):
        lines.append(f"{prefix}T.ProducerConsumerRegion {{")
        lines.append(f"{prefix}  produce:")
        _print_tir_stmt(lines, statement.produce_body, indent + 4)
        lines.append(f"{prefix}  consume:")
        _print_tir_stmt(lines, statement.consume_body, indent + 4)
        lines.append(f"{prefix}}}")
        return
    if isinstance(statement, (PrimFunctionCall, KernelInvoke)):
        def bindings(values):
            return ", ".join(
                f"%{value.formal} -> %{value.actual}" for value in values
            )

        shared = ", ".join(
            f"%{value.name}@{value.mem_span.absolute_start}:"
            f"{value.mem_span.absolute_end}"
            for value in statement.shared_workspace_buffers
        )
        pools = ", ".join(
            f"{value.memory_space}=%{value.allocation}"
            f"[{value.offset}:{value.offset + value.nbytes}]"
            for value in statement.memory_pools
        )
        operation = {KernelInvoke: "Invoke"}.get(type(statement), "Call")
        lines.append(
            f"{prefix}T.{operation}({statement.call_id!r}, @{statement.callee}, "
            f"Args: [{bindings(statement.arguments)}], "
            f"Results: [{bindings(statement.results)}], "
            f"Workspaces: [{bindings(statement.workspaces)}], "
            f"MemoryPools: [{pools}], "
            f"DependsOn: {list(statement.dependencies)!r}, "
            f"Shared: [{shared}], TransferSources: "
            f"{list(statement.transfer_sources)!r})"
        )
        return
    if isinstance(statement, Barrier):
        ranges = ", ".join(
            f"{value.storage}:{value.physical_id}[{value.offset}:"
            f"{value.offset + value.nbytes}]/{value.mode}"
            for value in statement.ranges
        )
        lines.append(
            f"{prefix}T.Barrier({statement.scope.value.title()}, "
            f"After: {list(statement.after)!r}, Before: "
            f"{statement.before!r}, Hazards: {list(statement.hazards)!r}, "
            f"Ranges: [{ranges}])"
        )
        return
    if isinstance(statement, PipelineStage):
        lines.append(f"{prefix}T.PipelineStage({statement.stage_id!r}) {{")
        _print_tir_stmt(lines, statement.operation, indent + 2)
        lines.append(f"{prefix}}}")
        return
    if isinstance(statement, PipelineDrain):
        suffix = ", ArenaReuse" if statement.arena_reuse else ""
        lines.append(f"{prefix}T.PipelineDrain({statement.stage_id!r}{suffix})")
        return
    if isinstance(statement, PipelineHandoff):
        lines.append(f"{prefix}T.PipelineHandoff({statement.handoff_id!r})")
        return
    if isinstance(statement, BufferStore):
        indices = ", ".join(str(value) for value in statement.indices)
        lines.append(f"{prefix}{statement.buffer.name}[{indices}] = {_tir_value_text(statement.value)}")
        return
    if isinstance(statement, Evaluate):
        lines.append(f"{prefix}T.Evaluate({_tir_value_text(statement.value)})")
        return
    if isinstance(statement, For):
        lines.append(
            f"{prefix}for {statement.loop_var} in T.Range({statement.domain.start}, "
            f"{statement.domain.stop}, {statement.domain.step}) [{statement.mode.value}, "
            f"{statement.partition.value}]:"
        )
        _print_tir_stmt(lines, statement.body, indent + 2)
        return
    if isinstance(statement, Let):
        lines.append(f"{prefix}with T.Let({statement.var.name} = {_tir_value_text(statement.value)}):")
        _print_tir_stmt(lines, statement.body, indent + 2)
        return
    if isinstance(statement, IfThenElse):
        lines.append(f"{prefix}if {_tir_value_text(statement.condition)}:")
        _print_tir_stmt(lines, statement.then_body, indent + 2)
        if statement.else_body.fields:
            lines.append(f"{prefix}else:")
            _print_tir_stmt(lines, statement.else_body, indent + 2)
        return
    if isinstance(statement, Block):
        reads = ", ".join(_tir_region_text(value) for value in statement.reads)
        writes = ", ".join(_tir_region_text(value) for value in statement.writes)
        lines.append(f"{prefix}with T.Block({statement.name!r}, reads=[{reads}], writes=[{writes}]):")
        _print_tir_stmt(lines, statement.init_body, indent + 2)
        _print_tir_stmt(lines, statement.body, indent + 2)
        return
    lines.append(f"{prefix}T.{type(statement).__name__}(...)")


def _tir_value_text(value) -> str:
    from flagmega.ir.tir import Binary, Buffer, BufferLoad, BufferTuple, Immediate, ScalarVar, ValueRef

    if isinstance(value, Buffer):
        return (
            f"T.Buffer({value.name!r}, {_data_type_text(value.elem_type)}"
            f"[{','.join(str(item) for item in value.dimensions)}], "
            f"T.MemSpan({value.mem_span.buffer.id!r}, {value.mem_span.start}, {value.mem_span.size}))"
        )
    if isinstance(value, BufferLoad):
        return f"{value.buffer.name}[{', '.join(str(item) for item in value.indices)}]"
    if isinstance(value, BufferTuple):
        return "(" + ", ".join(_tir_value_text(item) for item in value.buffers) + ")"
    if isinstance(value, ScalarVar):
        return f"%{value.name}"
    if isinstance(value, ValueRef):
        return f"%{value.name}"
    if isinstance(value, Immediate):
        return repr(value.value)
    if isinstance(value, Binary):
        return f"({_tir_value_text(value.lhs)} {value.op} {_tir_value_text(value.rhs)})"
    return str(value)


def _tir_region_text(value) -> str:
    ranges = ", ".join(f"{item.start}:{item.stop}:{item.step}" for item in value.region)
    return f"{value.buffer.name}[{ranges}]"
