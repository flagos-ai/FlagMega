# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lower typed transfer contracts to explicit producer/consumer TIR regions."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.execution import (
    _add_execution_source_handoffs as _add_execution_source_handoffs,
)
from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.execution import (
    _lower_execution_function,
    _staggered_shared,
)
from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.execution import (
    _pipeline_execution_functions as _pipeline_execution_functions,
)
from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.producer import _build_producer as _build_producer
from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.producer import (
    _producer_needs_source_barriers as _producer_needs_source_barriers,
)
from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.shared_memory import _ByteRange as _ByteRange
from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.shared_memory import _lower_function
from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.shared_memory import _Owner as _Owner
from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.shared_memory import (
    _shared_synchronization as _shared_synchronization,
)
from flagmega.errors import IRVerificationError
from flagmega.ir.core.model import IRModule
from flagmega.ir.tir import Barrier, For, Sequential, execution_calls_of
from flagmega.ir.tir.pipeline.pipeline_readiness import _repeated_execution_functions
from flagmega.ir.tir.pipeline.transfer_pipeline_regions import (
    _call_has_direct_transfer_pipeline as _call_has_direct_transfer_pipeline,
)
from flagmega.ir.tir.pipeline.transfer_pipeline_regions import _single_kernel_dispatch as _single_kernel_dispatch
from flagmega.ir.tir.pipeline.transfer_pipeline_regions import _transfer_pipeline as _transfer_pipeline
from flagmega.ir.tir.pipeline.transfer_pipeline_regions import (
    _verify_publication_accesses as _verify_publication_accesses,
)
from flagmega.ir.tir.pipeline.transfer_pipeline_regions import program_host_functions as program_host_functions
from flagmega.ir.tir.pipeline.transfer_pipeline_regions import verify_program_publication as verify_program_publication


def native_program_function(module, function, request):
    """Lower one verified contiguous native program with a fresh pipe arena."""
    owned = set(request['calls'])
    selected, pending = [], []
    for statement in function.body.fields:
        if isinstance(statement, Barrier):
            pending.append(statement)
            continue
        identity = (f'{function.name}.{statement.call_id}_iv' if isinstance(statement, For)
                    else getattr(statement, 'call_id', None))
        if identity in owned:
            selected.extend((*pending, statement))
        pending = []
    if not selected:
        raise IRVerificationError('Native program has no complete physical call span.')
    local = replace(function, body=Sequential(tuple(selected)))
    return _lower_execution_function(local, module, _pipeline_execution_functions(module), repeated=False)


def lower_transfer_pipeline_regions(module: IRModule) -> IRModule:
    """Materialize every selected transfer pipeline after Bufferize.

    KernelInvoke operations share their containing execution function's
    region. KernelDefinition contracts never receive regions or lifetimes.
    Explicitly authored/legacy PrimFunctions with straight-line dispatches
    retain support, with the same Shared drain/handoff rules. A pipeline below
    structured control flow requires explicit task control-flow lowering.
    """

    host_functions = program_host_functions(module)
    if host_functions:
        verify_program_publication(module, host_functions)
    pipeline_functions = _pipeline_execution_functions(module)
    repeated = _repeated_execution_functions(module)
    lowered = {}

    def lower(function):
        if function.name not in lowered:
            if function.name in pipeline_functions:
                for call in execution_calls_of(function):
                    if call.callee in pipeline_functions:
                        lower(module.execution_function_map[call.callee])
                function = _lower_execution_function(
                    function, module, pipeline_functions, repeated=function.name in repeated,
                    lowered_callees=lowered,
                )
            lowered[function.name] = function
        return lowered[function.name]

    execution_functions = tuple(lower(function) for function in module.execution_functions)
    functions = tuple(_lower_function(function) for function in module.prim_functions)
    if (
        all(before is after for before, after in zip(module.prim_functions, functions, strict=True))
        and all(
            before is after
            for before, after in zip(
                module.execution_functions, execution_functions, strict=True
            )
        )
    ):
        return module
    result = replace(
        module,
        prim_functions=functions,
        execution_functions=execution_functions,
    )
    if "buffer_plan" in module.metadata and _staggered_shared(module):
        from flagmega.compiler.core.passes.tir.lowering.route_pipeline_readiness import route_pipeline_arena_readiness

        result = route_pipeline_arena_readiness(result, pipeline_functions, repeated=repeated)
    return result


__all__ = ["lower_transfer_pipeline_regions"]
