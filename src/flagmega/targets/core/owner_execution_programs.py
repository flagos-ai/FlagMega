# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner execution programs."""
from dataclasses import replace

from flagmega.abi.package.package_plan import task_recipe as task_recipe
from flagmega.abi.package.package_plan import verify_program_mesh
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.schemas.execution_mesh import (
    ExecutionMeshKind,
    KernelProgramKind,
)


def _tile_one_owner_programs(module, target, kernels):
    """Cut independent task programs before memory planning."""
    from flagmega.ir.schemas.program_execution import FunctionProgramExecution, ProgramExecution, ProgramInvocation
    from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call

    requests = module.metadata['kernel_program_partition']
    structured = 'kernel_program_execution' in module.metadata
    if _has_nonserial_dependencies(requests):
        return module
    catalog = target.implementation_catalog("triton")
    catalog = catalog() if callable(catalog) else catalog
    if catalog is None:
        return module
    machine = getattr(target, 'machine', None)
    capability = getattr(machine, 'capability', None)
    topology = getattr(machine, 'topology', None)
    tasks = {}
    by_id = {node.id: node for node in kernels}
    vectorized = set()
    q8_requested = module.metadata.get("q8_schedule", {}).get("requested") == "vectorized"
    phased = _plan_one_owner_kernels(
        kernels, kernel_dispatch_for_call, module, catalog, q8_requested, capability, topology, tasks, vectorized
    )
    if not tasks:
        return module

    programs = []
    replacements = {}
    vectorized_calls = []
    changed = False
    for request in requests:
        calls = tuple(request['calls'])
        owner_count, tiled_calls = _tiled_calls_for_request(request, calls, tasks, target)
        if ('tasks_per_owner' in request or 'launch_recipe' in request
                or not owner_count
                or request.get('requires_grid_wide_sync') is not None
                or not tiled_calls):
            programs.append(dict(request))
            continue
        mesh_fields = {}
        if 'execution_mesh' in request:
            mesh, placement = verify_program_mesh(module, request)
            if (mesh.kind is not ExecutionMeshKind.FIXED or mesh.fixed_size != owner_count
                    or mesh.mapping != 'row_major' or placement.physical_level_size('b') != owner_count):
                programs.append(dict(request))
                continue
            mesh_fields['program_kind'] = KernelProgramKind.ORDINARY.value
        changed = True
        first_part = len(programs)
        start = 0
        for index, call in enumerate(calls):
            if call not in tiled_calls:
                continue
            if start < index:
                programs.append(dict(request, symbol=f"{request['symbol']}_part_{start}", calls=calls[start:index]))
            cut = tasks[call]
            node = by_id[call]
            suffix = 'gemv' if cut.symbol_kind == 'prepared_gemv' else cut.symbol_kind
            symbol = f"{request['symbol']}_{suffix}_{index}"
            call_fields = dict(mesh_fields)
            if structured or cut.symbol_kind != 'gemv' or cut.requires_grid_wide_sync:
                call_fields['requires_grid_wide_sync'] = cut.requires_grid_wide_sync
            cap = cut.default_maxnreg
            if cut.symbol_kind == 'recurrent':
                symbol = node.metadata.get('kernel_program_symbol') or symbol
                cap = node.metadata.get('kernel_maxnreg', cap)
            elif cut.symbol_kind in ('greedy_sample', 'ascend_greedy_sample') and len(calls) == 1:
                symbol = request['symbol']
            compile_fields = {'maxnreg': cap} if cap is not None and 'maxnreg' not in request else {}
            programs.append(dict(request, symbol=symbol, calls=(call,),
                                 grid=(owner_count * cut.task_count, 1, 1), num_warps=cut.num_warps,
                                 tasks_per_owner=cut.task_count, **call_fields, **compile_fields))
            if call in vectorized:
                vectorized_calls.append(call)
            start = index + 1
        if start < len(calls):
            programs.append(dict(request, calls=calls[start:]))
        replacements[request['symbol']] = tuple(ProgramInvocation(p['symbol']) for p in programs[first_part:])
    if not changed:
        return module
    metadata = {**module.metadata, "kernel_program_partition": programs}
    _finish_structured_owner_programs(
        structured,
        ProgramExecution,
        metadata,
        replacements,
        ProgramInvocation,
        phased,
        programs,
        module,
        FunctionProgramExecution,
    )
    if vectorized_calls:
        metadata["q8_schedule"] = {
            "requested": "vectorized", "resolved": "vectorized", "vectorized_calls": vectorized_calls,
        }
    return replace(module, metadata=metadata)


def _tiled_calls_for_request(request, calls, tasks, target):
    tiled_calls = {
        call for call in calls if call in tasks and (
            tasks[call].symbol_kind in (
                "ascend_rows", "ascend_greedy_sample", "rms_norm_rope", "gqa_split_kv", "qsa",
            ) and request["num_warps"] == 32 and getattr(target, "codegen_platform", None) == "ascend"
            or request["num_warps"] in (4, tasks[call].num_warps)
        )
    }
    base_grid = tuple(request.get('grid', ()))
    owner_count = base_grid[0] if len(base_grid) == 3 and base_grid[1:] == (1, 1) else 0
    if owner_count != 1:
        tiled_calls = {call for call in tiled_calls if tasks[call].symbol_kind in ('int8_gemv', 'nvfp4_gemv')}
    return owner_count, tiled_calls


def _has_nonserial_dependencies(requests):
    has_dependencies = any('depends_on' in req for req in requests)
    return has_dependencies and any(
        tuple(req.get("depends_on", (None,))) != (() if i == 0 else (requests[i - 1]["symbol"],))
        for i, req in enumerate(requests)
    )


def _plan_one_owner_kernels(
    kernels, kernel_dispatch_for_call, module, catalog, q8_requested, capability, topology, tasks, vectorized
):
    phased = False
    for node in kernels:
        dispatch = kernel_dispatch_for_call(module, module.node_map[node.id])
        if dispatch is None or dispatch.microkernel is None:
            continue
        implementation = catalog.implementation(dispatch.microkernel.implementation)
        if implementation is None:
            continue
        q8_vectorized = q8_requested and dispatch.semantic_attrs.get('weight_encoding') == 'Q8_0'
        cut = implementation.plan_task_launch(
            semantic_attrs=dispatch.semantic_attrs, resolved_parameters=dispatch.resolved_parameters,
            result_type=node.type, input_types=tuple(module.node_map[value].type for value in node.inputs),
            capability=capability, topology=topology, requested_warps=node.metadata.get('kernel_num_warps'),
            q8_vectorized=q8_vectorized, workspaces=dispatch.workspaces,
        )
        if cut is not None and (cut.symbol_kind in ('recurrent', 'q8_prepare', 'router_logits')
                                or node.metadata.get('kernel_program_kind') in (None, 'ordinary')):
            tasks[node.id] = cut
            phased |= (implementation.facts.get('phased_whole_head') is True
                       or implementation.facts.get('phased_qsa') is True
                       or cut.symbol_kind in ('greedy_sample', 'ascend_greedy_sample', 'sm90_pdl_gemv'))
            if q8_vectorized:
                vectorized.add(node.id)
    return phased


def _finish_structured_owner_programs(
    structured,
    program_execution_type,
    metadata,
    replacements,
    invocation_type,
    phased,
    programs,
    module,
    function_execution_type,
):
    if structured:
        plan = program_execution_type.from_data(metadata['kernel_program_execution'])
        functions = tuple(replace(function, steps=tuple(
            new_step for step in function.steps for new_step in (
                replacements.get(step.symbol, (step,)) if isinstance(step, invocation_type) else (step,)
            ))) for function in plan.functions)
        metadata['kernel_program_execution'] = replace(plan, functions=functions).to_data()
    elif phased:
        # A serial root partition needs the structured ABI for phased device launches.
        for program in programs:
            program.pop('depends_on', None)
            program['function'] = module.entry
        steps = tuple(invocation_type(program['symbol']) for program in programs)
        metadata['kernel_program_execution'] = program_execution_type(
            module.entry, (function_execution_type(module.entry, steps),)
        ).to_data()
    else:
        for index, program in enumerate(programs):
            program['depends_on'] = () if index == 0 else (programs[index - 1]['symbol'],)


def _region_members(module, node, kernels):
    if node.id in kernels:
        return (kernels[node.id],)
    callee = module.function_map.get(str(node.attrs.get('callee', '')))
    if callee is None:
        return ()
    return tuple(member for child in function_nodes(module, callee)
                 if child.op in {'tir.call', 'control.for'}
                 for member in _region_members(module, child, kernels))
