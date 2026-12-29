# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verification of structured ProgramExecution DAGs and domain boundaries."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.ir.schemas.program_execution import (
    CallInvocation,
    GraphCaptureRegion,
    HostActionInvocation,
    LoopInvocation,
    ProgramExecution,
    ProgramInvocation,
    TransferInvocation,
    execution_item_identity,
    loop_invocation,
)


def _step_id(step) -> str:
    if isinstance(step, ProgramInvocation):
        return step.symbol
    if isinstance(step, (CallInvocation, LoopInvocation)):
        return step.call
    return step.name


def _verify_transfer_buffers(step: TransferInvocation, valid_buffers) -> None:
    if valid_buffers is None:
        return
    for buf in (step.src_buffer, step.dst_buffer):
        if buf not in valid_buffers:
            raise IRVerificationError(f'Transfer {step.name!r} references unknown buffer {buf!r}.')


def _verify_region_steps(region: GraphCaptureRegion, seen_ids: set[str], valid_buffers) -> set[str]:
    region_seen: set[str] = set()
    for inner in region.steps:
        sid = _step_id(inner)
        if sid in region_seen or sid in seen_ids:
            raise IRVerificationError(f'Duplicate step id {sid!r} in region {region.name!r}.')
        if isinstance(inner, ProgramInvocation):
            if inner.device_domain is not None and inner.device_domain != region.device_domain:
                raise IRVerificationError(
                    f'Program {sid!r} on domain {inner.device_domain!r} cannot execute inside '
                    f'GraphCaptureRegion {region.name!r} owned by {region.device_domain!r}.'
                )
        elif isinstance(inner, TransferInvocation):
            if region.device_domain not in {inner.src_device_domain, inner.dst_device_domain}:
                raise IRVerificationError(
                    f'Transfer {sid!r} ({inner.src_device_domain!r} -> {inner.dst_device_domain!r}) '
                    f'is unrelated to GraphCaptureRegion {region.name!r} ({region.device_domain!r}).'
                )
            _verify_transfer_buffers(inner, valid_buffers)
        for dep in inner.depends_on:
            if dep == sid or (dep not in region_seen and dep not in seen_ids):
                raise IRVerificationError(
                    f'Step {sid!r} depends on missing or non-topological predecessor {dep!r}.'
                )
        region_seen.add(sid)
    return region_seen


def verify_execution_dag(
    execution: ProgramExecution,
    *,
    valid_buffers: set[str] | frozenset[str] | None = None,
) -> None:
    """Validate unique topological step IDs, acyclic depends_on edges, and region domains."""
    for fn in execution.functions:
        seen_ids: set[str] = set()
        for step in fn.steps:
            if isinstance(step, GraphCaptureRegion):
                if step.name in seen_ids:
                    raise IRVerificationError(f'Duplicate graph region {step.name!r} in {fn.function!r}.')
                seen_ids.add(step.name)
                seen_ids.update(_verify_region_steps(step, seen_ids, valid_buffers))
                continue
            sid = _step_id(step)
            if sid in seen_ids:
                raise IRVerificationError(f'Duplicate step id {sid!r} in {fn.function!r}.')
            for dep in getattr(step, 'depends_on', ()):
                if dep == sid or dep not in seen_ids:
                    raise IRVerificationError(
                        f'Step {sid!r} depends on missing or non-topological predecessor {dep!r}.'
                    )
            if isinstance(step, TransferInvocation):
                _verify_transfer_buffers(step, valid_buffers)
            seen_ids.add(sid)


def verify_program_execution(module):
    data = module.metadata.get('kernel_program_execution')
    requests = module.metadata.get('kernel_program_partition', ())
    if data is None:
        if isinstance(requests, (tuple, list)) and any(isinstance(p, Mapping) and 'function' in p for p in requests):
            raise IRVerificationError('Scoped programs require a structured execution plan.', stage=module.stage)
        return None

    def fail(message):
        raise IRVerificationError('Structured execution ' + message, stage=module.stage)

    try:
        plan = ProgramExecution.from_data(data)
    except IRSchemaError as error:
        fail(str(error))
    fragment = module.metadata.get('_dump_function_fragment') is True
    graph_names = set(module.function_map)
    declared_names = graph_names
    if fragment:
        signatures = module.metadata.get('function_signatures')
        if (len(graph_names) != 1 or not isinstance(signatures, Mapping)
                or not graph_names.issubset(signatures)
                or plan.entry not in signatures):
            fail('dump fragment requires complete function signatures.')
        declared_names = set(signatures)
    elif plan.entry != module.entry:
        fail('entry differs from the typed module.')
    if not isinstance(requests, (tuple, list)) or not requests:
        fail('requires scoped program definitions.')
    programs = {}
    for request in requests:
        if (not isinstance(request, Mapping) or not isinstance(request.get('symbol'), str)
                or request['symbol'] in programs or not isinstance(request.get('function'), str)
                or request['function'] not in declared_names
                or not isinstance(request.get('calls'), (tuple, list)) or not request['calls']):
            fail('has invalid or duplicate scoped program definitions.')
        tasks = request.get('tasks_per_owner', 1)
        if ('depends_on' in request or type(tasks) is not int or tasks < 1
                or (tasks > 1 and (request.get('program_kind') != 'ordinary'
                                   or request.get('requires_grid_wide_sync', False) is not False))):
            fail('requires serial invocation order and each selected program task contract.')
        programs[request['symbol']] = request
    functions = {f.function: f for f in plan.functions}
    from flagmega.ir.core.graph_walk import function_nodes
    used = set()
    _verify_program_function_steps(plan, declared_names, fail, module, function_nodes, programs, used, functions)
    if used != set(programs):
        fail('contains unreferenced program definitions.')
    _verify_program_call_closure(fail, functions, plan)
    valid_buffers = None if fragment else set(module.node_map)
    verify_execution_dag(plan, valid_buffers=valid_buffers)
    return plan


def _verify_program_call_closure(fail, functions, plan):
    visited, active = set(), set()

    def visit(name):
        if name in active:
            fail('does not permit a recursive invocation graph.')
        if name in visited:
            return
        active.add(name)
        for step in functions[name].steps:
            if isinstance(step, (CallInvocation, LoopInvocation)):
                visit(step.callee)
        active.remove(name)
        visited.add(name)
    visit(plan.entry)
    if visited != set(functions):
        fail('contains unreachable function definitions.')


def _verify_program_function_steps(plan, declared_names, fail, module, function_nodes, programs, used, functions):
    for function in plan.functions:
        if function.function not in declared_names:
            fail('references an unknown typed function.')
        local = function.function in module.function_map
        nodes = (tuple(n for n in function_nodes(module, module.function_map[function.function])
                       if n.op in {'tir.call', 'control.for'}) if local else ())
        by_id = {n.id: n for n in nodes}
        actual = []
        for step in function.steps:
            if isinstance(step, (TransferInvocation, HostActionInvocation)):
                continue
            if isinstance(step, GraphCaptureRegion):
                for inner in step.steps:
                    if isinstance(inner, ProgramInvocation):
                        request = programs.get(inner.symbol)
                        if request is None or request['function'] != function.function or inner.symbol in used:
                            fail('program reference disagrees with its function scope or repeats a definition.')
                        used.add(inner.symbol)
                        actual.extend(request['calls'])
                continue
            if isinstance(step, ProgramInvocation):
                request = programs.get(step.symbol)
                if request is None or request['function'] != function.function or step.symbol in used:
                    fail('program reference disagrees with its function scope or repeats a definition.')
                used.add(step.symbol)
                actual.extend(request['calls'])
                continue
            if step.callee not in functions:
                fail('call reference differs from its typed invocation or callee scope.')
            if not local:
                continue
            node = by_id.get(step.call)
            if node is None or str(node.attrs.get('callee', '')) != step.callee:
                fail('call reference differs from its typed invocation or callee scope.')
            if isinstance(step, LoopInvocation):
                if node.op != 'control.for' or step != loop_invocation(module, node):
                    fail('loop bounds or kind differ from the typed For.')
            elif node.op != 'tir.call' or step.callee not in declared_names:
                fail('function invocation differs from its typed call.')
            actual.append(execution_item_identity(function.function, node))
        expected = [execution_item_identity(function.function, n) for n in nodes]
        if local and actual != expected:
            fail('must preserve every scoped executable item in its original order.')


__all__ = ['verify_execution_dag', 'verify_program_execution']
