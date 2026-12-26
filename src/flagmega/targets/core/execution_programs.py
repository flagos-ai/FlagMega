# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execution programs."""
from collections.abc import Mapping
from dataclasses import replace

from flagmega.abi.package.package_plan import selected_task_recipe
from flagmega.abi.package.package_plan import task_recipe as task_recipe
from flagmega.abi.programs.composition import independent_vector_core_tasks as ascend_sibling_tasks
from flagmega.abi.programs.contracts import is_bounded_pdl_bucket
from flagmega.errors import IRVerificationError
from flagmega.ir import TupleType
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.schemas.execution_mesh import (
    ExecutionMesh,
    ExecutionMeshKind,
    KernelProgramKind,
    effective_execution_mesh,
    placement_for_execution_mesh,
)
from flagmega.ir.types.distributed_type import placement_from_data

# These Ascend templates use vector operations and no workspace.


def _merge_ascend_siblings(module):
    """Pair adjacent independent calls before the buffer planner assigns storage."""
    from flagmega.ir.schemas.program_execution import ProgramExecution, ProgramInvocation

    requests = {request["symbol"]: request for request in module.metadata["kernel_program_partition"]}
    execution = ProgramExecution.from_data(module.metadata["kernel_program_execution"])
    merged = {}

    def can_merge(request, tasks):
        mesh = request["execution_mesh"]
        return (len(request["calls"]) == 1 and request["program_kind"] == "ordinary"
                and tuple(request["grid"]) == (tasks, 1, 1) and mesh["kind"] == "fixed"
                and mesh["mapping"] == "row_major" and tuple(mesh["shape"]) == (1,)
                and "launch_recipe" not in request and not request.get("requires_grid_wide_sync")
                and request.get("tasks_per_owner", 1) == tasks)

    def compatible(first, second):
        if len(first["calls"]) != 1 or len(second["calls"]) != 1:
            return None
        settings = ("num_warps", "maxnreg", "enable_static_shared", "execution_mesh", "data_placement")
        if any(first.get(key) != second.get(key) for key in settings):
            return None
        tasks = ascend_sibling_tasks(module, (*first["calls"], *second["calls"]),
                                     module.function_map[first["function"]])
        if tasks is None or not (can_merge(first, tasks[0]) and can_merge(second, tasks[1])):
            return None
        return max(tasks)

    functions = []
    for function in execution.functions:
        steps = []
        for step in function.steps:
            if (steps and isinstance(steps[-1], ProgramInvocation) and isinstance(step, ProgramInvocation)
                    and steps[-1].symbol not in merged):
                first, second = requests[steps[-1].symbol], requests[step.symbol]
                tasks = compatible(first, second)
                if tasks is not None:
                    merged[first["symbol"]] = {**first, "calls": (*first["calls"], *second["calls"]),
                                               "grid": (tasks, 1, 1), "requires_grid_wide_sync": False}
                    if tasks > 1:
                        merged[first["symbol"]]["tasks_per_owner"] = tasks
                    del requests[second["symbol"]]
                    continue
            steps.append(step)
        functions.append(replace(function, steps=tuple(steps)))
    if not merged:
        return module
    requests.update(merged)
    return replace(
        module,
        metadata={
            **module.metadata,
            "kernel_program_partition": tuple(requests.values()),
            "kernel_program_execution": replace(execution, functions=tuple(functions)).to_data(),
        },
    )


def plan_execution_programs(module, target, kernels):
    """Keep legacy uniform search, applying explicit execution edits as cuts.

    Requests are attached before buffer planning so memory lifetimes and
    synchronization see the same launch boundaries as the renderer.
    """
    from flagmega.targets.core.execution_program_units import _isolated_native, _root_unit
    from flagmega.targets.core.owner_execution_programs import _tile_one_owner_programs

    capability = getattr(getattr(target, "machine", None), "capability", None)
    if (getattr(target, "codegen_platform", None) == "nvidia" and getattr(capability, "supports_pdl", False)
            and getattr(capability, "compute_major", 0) >= 9
            and is_bounded_pdl_bucket(module.metadata)):
        module = replace(module, metadata={**module.metadata, "nvidia_pdl": True})
    if 'kernel_program_partition' in module.metadata:
        return _tile_one_owner_programs(module, target, kernels)
    ordinary_decode = getattr(target, "ordinary_decode", False)
    sm90_pdl = bool(module.metadata.get("sm90_pdl_ordinary_decode")
                    or getattr(target, "sm90_pdl_ordinary_decode", False))
    single_cta_diagnostic = getattr(target, "single_cta_diagnostic", False)
    ordinary = ordinary_decode or sm90_pdl or single_cta_diagnostic
    isolated = {node.id for node in kernels if _isolated_native(node)}
    if (
        not ordinary
        and not isolated
        and not any(effective_execution_mesh(module, node) is not None for node in module.nodes)
    ):
        return module
    launch = module.metadata.get('launch_contract', {})
    data = launch.get('grid_mesh')
    if data is None and ordinary:
        data = target.distributed_placements(module)[0].to_data()
    if data is None and isolated:
        placements = {(node.type.fields[0] if isinstance(node.type, TupleType) else node.type).placement
                      for node in kernels if node.id in isolated}
        if len(placements) == 1:
            data = next(iter(placements)).to_data()
    if not isinstance(data, Mapping):
        raise IRVerificationError('Execution mesh edits require a selected data placement.', stage=module.stage)
    placement = placement_from_data(data)
    default = ExecutionMesh.fixed(tuple(size for size, level in zip(
        placement.hierarchy, placement.hierarchy_levels, strict=True) if level == 'b') or (1,))
    by_id = {node.id: node for node in kernels}
    from flagmega.ir.schemas.program_execution import (
        CallInvocation,
        FunctionProgramExecution,
        LoopInvocation,
        ProgramExecution,
        ProgramInvocation,
    )
    programs = []
    functions, active = {}, set()
    structured = ordinary or bool(isolated)

    emit_group = _group_program_emitter(placement, isolated, target, module, programs, sm90_pdl, ProgramInvocation)

    def plan_function(name):
        nonlocal structured
        if name in active:
            raise IRVerificationError('Structured execution cannot plan recursive functions.', stage=module.stage)
        if name in functions:
            return
        active.add(name)
        functions[name] = None
        steps, group = [], None
        for node in function_nodes(module, module.function_map[name]):
            unit = _root_unit(module, node, by_id, default, name, structured=ordinary)
            if unit is None:
                continue
            if isinstance(unit, (LoopInvocation, CallInvocation)):
                structured = True
                if group is not None:
                    steps.append(emit_group(name, group))
                    group = None
                steps.append(unit)
                plan_function(unit.callee)
                continue
            group = _extend_program_group(
                unit, ordinary, isolated, target, name, module,
                ordinary_decode or single_cta_diagnostic, group, steps, emit_group
            )
        if group is not None:
            steps.append(emit_group(name, group))
        functions[name] = FunctionProgramExecution(name, tuple(steps))
        active.remove(name)

    plan_function(module.entry)
    if not programs:
        raise IRVerificationError("Execution mesh edits produced no executable programs.", stage=module.stage)
    metadata = _finish_program_plan_metadata(
        programs,
        kernels,
        module,
        ordinary_decode,
        sm90_pdl,
        launch,
        ordinary,
        isolated,
        data,
        ProgramExecution,
        functions,
        structured,
    )
    module = _tile_one_owner_programs(replace(module, metadata=metadata), target, kernels)
    if ordinary_decode and target.codegen_platform == "ascend" and target.codegen_architecture == "c220":
        module = _merge_ascend_siblings(module)
    return module


def _finish_program_plan_metadata(
    programs,
    kernels,
    module,
    ordinary_decode,
    sm90_pdl,
    launch,
    ordinary,
    isolated,
    data,
    program_execution_type,
    functions,
    structured,
):
    if not structured and len(programs) > 1:
        from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call

        # Each launch needs its own transfer arena and the host publication
        # checks when selected pipeline calls span a partitioned entry.
        structured = any(
            dispatch is not None
            and dispatch.microkernel is not None
            and dispatch.microkernel.transfer_pipeline is not None
            for node in kernels
            for dispatch in (kernel_dispatch_for_call(module, module.node_map[node.id]),)
        )
    metadata = {**module.metadata, 'kernel_program_partition': programs}
    if ordinary_decode and metadata.get("expert_bank", {}).get("nvfp4") is not None:
        metadata.update(nvfp4_expert_cache=True, nvfp4_routed_full_k=True)
    if ordinary_decode:
        metadata['sm120_ordinary_decode'] = True
    if sm90_pdl:
        metadata['sm90_pdl_ordinary_decode'] = True
    if launch.get('grid_mesh') is None and (ordinary or isolated):
        metadata['launch_contract'] = {**launch, 'grid_mesh': data}
    if structured:
        metadata['kernel_program_execution'] = program_execution_type(module.entry, tuple(functions.values())).to_data()
    else:
        # Uniform fixed regions retain their existing flat invocation ABI.
        metadata['kernel_program_partition'] = [{k: v for k, v in p.items() if k != 'function'} for p in programs]
    return metadata


def _group_program_emitter(placement, isolated, target, module, programs, sm90_pdl, invocation_type):
    def emit_group(function, group):
        mesh, nodes = group['mesh'], group['nodes']
        domain = placement_for_execution_mesh(placement, mesh)
        defaults = nodes[0].attrs["parameters"] if nodes[0].id in isolated else {}
        warps = group['key'][2] or defaults.get("num_warps") or target.plan_launch(module, nodes)['num_warps']
        recipe = selected_task_recipe(nodes[0]) if mesh.kind is ExecutionMeshKind.DYNAMIC else None
        symbol = f'flagmega_{module.entry}_program_{len(programs)}'
        maxnreg = group['key'][3]
        if maxnreg is None and mesh.kind is ExecutionMeshKind.DYNAMIC and len(nodes) == 1:
            if nodes[0].op == 'tir.kernel':
                maxnreg = nodes[0].attrs.get('parameters', {}).get('maxnreg')
            else:
                from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call
                dispatch = kernel_dispatch_for_call(module, nodes[0])
                if dispatch is not None:
                    maxnreg = dispatch.resolved_parameters.get('maxnreg')
        programs.append({
            'symbol': symbol,
            'function': function,
            'calls': tuple(group['calls']),
            'num_warps': warps,
            'grid': recipe.grid_upper_bound if recipe else group['key'][4] or (domain.physical_level_size('b'), 1, 1),
            'execution_mesh': mesh.to_data(),
            'program_kind': group['kind'].value,
            **({'launch_pdl': True} if sm90_pdl else {}),
            'data_placement': domain.to_data(),
            **({'maxnreg': maxnreg} if maxnreg is not None else {}),
            **({'launch_recipe': recipe.to_data()} if recipe is not None else {}),
            **({'enable_static_shared': group['key'][5]} if group['key'][5] is not None else {}),
        })
        return invocation_type(symbol)
    return emit_group


def _extend_program_group(unit, ordinary, isolated, target, name, module, isolate_calls, group, steps, emit_group):
    identity, (mesh, kind, requested_warps, maxnreg, geometry, static_shared), members = unit
    if ordinary or identity in isolated:
        kind = KernelProgramKind.ORDINARY
    # Native phase entries and independent tiles own their launches.
    # Compatible fixed single-CTA calls can share the entry launch.
    single_cta_entry = (ordinary and target.codegen_platform not in {"ascend", "iluvatar"}
                        and name == module.entry and identity not in isolated
                        and mesh.fixed_size == 1 and geometry in (None, (1, 1, 1)))
    if single_cta_entry:
        geometry = (1, 1, 1)
        requested_warps = requested_warps or target.plan_launch(module, members)['num_warps']
    key = (mesh.fusion_key, kind, requested_warps, maxnreg, geometry, static_shared,
           identity if (isolate_calls and not single_cta_entry) or identity in isolated else None)
    if group is None or mesh.fusion_key is None or group['key'] != key:
        if group is not None:
            steps.append(emit_group(name, group))
        group = {'key': key, 'mesh': mesh, 'kind': kind, 'nodes': [], 'calls': []}
    group['nodes'].extend(members)
    group['calls'].append(identity)
    return group
