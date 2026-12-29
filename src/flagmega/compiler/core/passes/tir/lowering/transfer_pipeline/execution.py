# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execution."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.producer import (
    _append_unique,
    _build_producer,
    _rewrite_consumer,
    _source_publication_paths,
)
from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.shared_memory import (
    _contains_region,
    _fixed_shared_range,
    _Owner,
    _shared_synchronization,
)
from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.walk import (
    _execution_order,
    _statement_shared_buffers,
    _statement_writes,
    _validate_structured_pipeline_placement,
    _writes_transfer_source,
)
from flagmega.errors import IRVerificationError
from flagmega.ir import verify_buffer_plan
from flagmega.ir.core.model import IRModule
from flagmega.ir.tir import (
    Barrier,
    ExecutionFunction,
    KernelInvoke,
    PipelineDrain,
    PipelineHandoff,
    PipelineStage,
    PrimFunctionCall,
    ProducerConsumerRegion,
    Sequential,
    execution_calls_of,
)
from flagmega.ir.tir.pipeline.pipeline_readiness import _publication_barrier_indices, _readonly_buffers
from flagmega.ir.tir.pipeline.transfer_pipeline_regions import (
    _call_has_direct_transfer_pipeline as _call_has_direct_transfer_pipeline,
)
from flagmega.ir.tir.pipeline.transfer_pipeline_regions import _single_kernel_dispatch as _single_kernel_dispatch
from flagmega.ir.tir.pipeline.transfer_pipeline_regions import _transfer_pipeline as _transfer_pipeline
from flagmega.ir.tir.pipeline.transfer_pipeline_regions import program_host_functions as program_host_functions


def _pipeline_execution_functions(module: IRModule) -> frozenset[str]:
    host_functions = program_host_functions(module)
    result = {
        function.name
        for function in module.execution_functions
        if any(
            _call_has_direct_transfer_pipeline(call, module)
            for call in execution_calls_of(function)
        )
    }
    changed = True
    while changed:
        changed = False
        for function in module.execution_functions:
            if function.name in result or function.name in host_functions:
                continue
            if any(
                call.callee in result
                for call in execution_calls_of(function)
            ):
                result.add(function.name)
                changed = True
    return frozenset(result - host_functions)


def _staggered_shared(module):
    pipelines = tuple(
        (dispatch, pipeline)
        for kernel in module.kernel_callable_map.values()
        if (dispatch := _single_kernel_dispatch(kernel)) is not None
        and (pipeline := _transfer_pipeline(dispatch)) is not None
    )
    return all(pipeline.auxiliary_consumer is None for _, pipeline in pipelines) and any(
        dispatch.shared_workspace_buffers and min(
            buffer.mem_span.absolute_start.fixed_value for buffer in dispatch.shared_workspace_buffers
        ) > 0
        for dispatch, _ in pipelines
    )


def _lower_execution_function(
    function: ExecutionFunction,
    module: IRModule,
    pipeline_functions: frozenset[str],
    *,
    repeated: bool = False,
    lowered_callees=None,
) -> ExecutionFunction:
    from flagmega.ir.bufferization.access_analysis import transfer_source_dependencies

    if _contains_region(function.body):
        raise IRVerificationError(
            f"ExecutionFunction @{function.name} already contains a "
            "producer/consumer region."
        )
    calls = _straight_line_calls(
        function.body, function.name, module, pipeline_functions
    )
    execution_order = _execution_order(function.body)
    pipeline_calls = tuple(
        call
        for call in calls
        if _is_pipeline_call(call, module, pipeline_functions)
    )
    if not pipeline_calls:
        return function
    stages = {
        id(call): PipelineStage(
            f"{function.name}_transfer_stage_{index}", call
        )
        for index, call in enumerate(pipeline_calls)
    }
    owners = _execution_shared_owners(
        execution_order, stages, module, pipeline_functions, function.name
    )
    plan = verify_buffer_plan(module) if "buffer_plan" in module.metadata else None
    staggered = plan is not None and _staggered_shared(module)
    drains, consumer_after, producer_before = _shared_synchronization(
        owners, function.name,
        # A repeated function's arena users wrap around: the next execution's
        # first producer refills bytes this one's last consumer still reads.
        repeated=repeated,
        staggered=staggered,
    )
    source_spans = (
        {} if plan is None
        else {value.id: value.physical_access_span for value in plan.buffers}
    )
    readonly = frozenset()
    if plan is not None and lowered_callees:
        readonly = _readonly_buffers(module, plan)
    source_barrier_indices = _add_execution_source_handoffs(
        execution_order,
        stages,
        consumer_after,
        producer_before,
        function.name,
        source_spans,
        None if plan is None else transfer_source_dependencies(module, plan, function.name, calls),
        lowered_callees=lowered_callees if not repeated else None,
        readonly=readonly,
    )
    consumer = _rewrite_consumer(
        function.body, stages, drains, consumer_after
    )
    producer = _build_producer(
        function.body, stages, drains, producer_before,
        source_barrier_paths=_source_publication_paths(
            function.body, execution_order, stages, source_spans,
            source_barrier_indices, repeated=repeated,
        ),
    )
    return replace(
        function,
        body=Sequential((ProducerConsumerRegion(
            producer, consumer
        ),)),
    )


def _straight_line_calls(
    body: Sequential,
    function_name: str,
    module: IRModule,
    pipeline_functions: frozenset[str],
):
    _validate_structured_pipeline_placement(
        body,
        lambda call: (
            isinstance(call, (PrimFunctionCall, KernelInvoke))
            and _is_pipeline_call(call, module, pipeline_functions)
        ),
        function_name,
        "ExecutionFunction",
    )
    return tuple(
        statement
        for statement in _execution_order(body)
        if isinstance(statement, (PrimFunctionCall, KernelInvoke))
    )


def _is_pipeline_call(call, module, pipeline_functions) -> bool:
    return (
        call.callee in pipeline_functions
        or _call_has_direct_transfer_pipeline(call, module)
    )


def _execution_shared_owners(
    execution_order,
    stages,
    module,
    pipeline_functions,
    function_name,
):
    owners = []
    for statement in execution_order:
        stage = stages.get(id(statement))
        buffers = _statement_shared_buffers(statement)
        if stage is not None:
            call = statement
            primitive = module.kernel_callable_map.get(call.callee)
            dispatch = (
                None if primitive is None else _single_kernel_dispatch(primitive)
            )
            pipeline = None if dispatch is None else _transfer_pipeline(dispatch)
            if pipeline is not None:
                buffers = tuple(
                    buffers[index]
                    for index in pipeline.shared_workspace_indices
                )
            elif call.callee not in pipeline_functions:
                raise IRVerificationError(
                    f"Pipeline call {call.call_id!r} in @{function_name} has "
                    "no direct or interprocedural transfer contract."
                )
            if not buffers:
                raise IRVerificationError(
                    f"Transfer-pipeline stage {stage.stage_id!r} in "
                    f"@{function_name} has no caller-owned Shared workspace "
                    "after Bufferize."
                )
        ranges = tuple(
            _fixed_shared_range(buffer, function_name) for buffer in buffers
        )
        if ranges:
            owners.append(_Owner(statement, stage, ranges))
    return tuple(owners)


def _add_execution_source_handoffs(
    execution_order,
    stages,
    consumer_after,
    producer_before,
    function_name,
    source_spans,
    source_requirements=None,
    *,
    lowered_callees=None,
    readonly=frozenset(),
):
    publication_indices = set()
    handoff_index = sum(len(values) for values in consumer_after.values())
    call_indices = {value.call_id: index for index, value in enumerate(execution_order)
                    if isinstance(value, (PrimFunctionCall, KernelInvoke))}
    for index, statement in enumerate(execution_order):
        stage = stages.get(id(statement))
        call = statement if isinstance(statement, (PrimFunctionCall, KernelInvoke)) else None
        if stage is None or not call.transfer_sources:
            continue
        sources = set(call.transfer_sources)
        requirements = (
            tuple((predecessor.call_id, ("block", (), None))
                  for predecessor in execution_order[:index]
                  if isinstance(predecessor, (PrimFunctionCall, KernelInvoke))
                  and _writes_transfer_source(sources, _statement_writes(predecessor), source_spans))
            if source_requirements is None else source_requirements[call.call_id]
        )
        release_index = None
        for predecessor_id, requirement in requirements:
            if lowered_callees and _callee_publishes_sources(
                lowered_callees.get(call.callee), call, sources - readonly, source_spans, requirement
            ):
                continue
            predecessor_index = call_indices[predecessor_id]
            predecessor = execution_order[predecessor_index]
            if id(predecessor) in stages and requirement[0] == "block":
                ready = predecessor_index
            else:
                publication = _publication_barrier_indices(
                    execution_order, predecessor_index + 1, index, requirement
                )
                ready = None if publication is None else publication[-1]
                if ready is None:
                    scope = "Block" if requirement[0] == "block" else "Chip"
                    raise IRVerificationError(
                        f"Transfer-pipeline stage {stage.stage_id!r} in @{function_name} "
                        f"reads a source after {predecessor_id!r} without an effective "
                        f"{scope} barrier (source publication barrier required)."
                    )
                publication_indices.update(publication)
            release_index = ready if release_index is None else max(release_index, ready)
        if release_index is not None:
            handoff = PipelineHandoff(f"{function_name}_source_handoff_{handoff_index}")
            handoff_index += 1
            _append_unique(consumer_after[id(execution_order[release_index])], handoff)
            _append_unique(producer_before[id(call)], handoff)
    return frozenset(publication_indices)


def _callee_publishes_sources(callee, call, sources, spans, requirement):
    """Check that the callee acquires the required scope before each mutable read."""
    if callee is None or not sources or len(callee.body.fields) != 1:
        return False
    region = callee.body.fields[0]
    if not isinstance(region, ProducerConsumerRegion):
        return False
    order = region.produce_body.fields
    if any(not isinstance(item, (Barrier, PipelineStage, PipelineHandoff, PipelineDrain))
           for item in order):
        return False
    covered = set()
    for index, item in enumerate(order):
        if not isinstance(item, PipelineStage):
            continue
        if not isinstance(item.operation, KernelInvoke):
            return False
        for edge in call.arguments:
            if edge.actual not in sources or not _writes_transfer_source(
                {edge.formal}, item.operation.transfer_sources, spans
            ):
                continue
            if _publication_barrier_indices(order, 0, index, requirement) is None:
                return False
            covered.add(edge.actual)
    return covered == sources


def _first_publication(order, start, end, requirement):
    indices = _publication_barrier_indices(order, start, end, requirement)
    return None if indices is None else indices[-1]
