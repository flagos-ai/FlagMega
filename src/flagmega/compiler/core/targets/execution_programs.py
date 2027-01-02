# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execution programs."""
from collections.abc import Mapping
from dataclasses import replace

from flagmega.abi.package.package_plan import selected_task_recipe
from flagmega.abi.package.package_plan import task_recipe as task_recipe
from flagmega.abi.package.provider import layout_flag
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
from flagmega.ir.schemas.program_order import module_stream_schedule, program_ancestors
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


def _resolve_grid_mesh_data(module, target, kernels, launch, ordinary, isolated, has_concurrent_streams):
    data = launch.get('grid_mesh')
    if data is None and (ordinary or has_concurrent_streams):
        data = target.distributed_placements(module)[0].to_data()
    if data is None and isolated:
        placements = {(node.type.fields[0] if isinstance(node.type, TupleType) else node.type).placement
                      for node in kernels if node.id in isolated}
        if len(placements) == 1:
            data = next(iter(placements)).to_data()
    if not isinstance(data, Mapping):
        raise IRVerificationError('Execution mesh edits require a selected data placement.', stage=module.stage)
    return data


def plan_execution_programs(module, target, kernels):
    """Keep legacy uniform search, applying explicit execution edits as cuts.

    Requests are attached before buffer planning so memory lifetimes and
    synchronization see the same launch boundaries as the renderer.
    """
    from flagmega.compiler.core.targets.execution_program_units import _isolated_native, _root_unit
    from flagmega.compiler.core.targets.owner_execution_programs import _tile_one_owner_programs

    capability = getattr(getattr(target, "machine", None), "capability", None)
    binding = module.metadata.get("shape_bucket_binding")
    static_pdl_kernels = any(
        isinstance(node.attrs.get("parameters"), Mapping)
        and node.attrs["parameters"].get("supports_static_pdl")
        for node in kernels
    )
    if (getattr(capability, "supports_pdl", False)
            and getattr(capability, "compute_major", 0) >= 9
            and (is_bounded_pdl_bucket(module.metadata)
                 or (static_pdl_kernels and (binding is None or binding.get("is_static_point") is True)))):
        module = replace(module, metadata={**module.metadata, "nvidia_pdl": True})
    if 'kernel_program_partition' in module.metadata:
        return _tile_one_owner_programs(module, target, kernels)
    ordinary_decode = getattr(target, "ordinary_decode", False)
    single_cta_diagnostic = getattr(target, "single_cta_diagnostic", False)
    ordinary = ordinary_decode or single_cta_diagnostic
    isolated = {node.id for node in kernels if _isolated_native(node)}
    stream_schedule = module_stream_schedule(module)
    has_concurrent_streams = stream_schedule is not None and stream_schedule.stream_count > 1
    stream_entries = {} if stream_schedule is None else stream_schedule.entry_map
    if (
        not ordinary
        and not isolated
        and not has_concurrent_streams
        and not any(effective_execution_mesh(module, node) is not None for node in module.nodes)
    ):
        return module
    launch = module.metadata.get('launch_contract', {})
    data = _resolve_grid_mesh_data(module, target, kernels, launch, ordinary, isolated, has_concurrent_streams)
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
    structured = ordinary or bool(isolated) or (
        module.metadata.get("single_gpu_ordinary_decode") is True
        and layout_flag(module.metadata, "bounded_programmatic_launch")
    )
    stream_ctx = _build_stream_call_context(module, by_id, stream_entries) if has_concurrent_streams else None

    emit_group = _group_program_emitter(placement, isolated, target, module, programs, ProgramInvocation)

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
                ordinary_decode or single_cta_diagnostic, group, steps, emit_group,
                stream_ctx=stream_ctx,
            )
        if group is not None:
            steps.append(emit_group(name, group))
        functions[name] = FunctionProgramExecution(name, tuple(steps))
        active.remove(name)

    plan_function(module.entry)
    if not programs:
        raise IRVerificationError("Execution mesh edits produced no executable programs.", stage=module.stage)
    if stream_ctx is not None and not structured:
        _attach_stream_program_dependencies(module, programs, stream_ctx)
    metadata = _finish_program_plan_metadata(
        programs,
        kernels,
        module,
        ordinary_decode,
        launch,
        ordinary,
        isolated,
        data,
        ProgramExecution,
        functions,
        structured,
    )
    module = _tile_one_owner_programs(replace(module, metadata=metadata), target, kernels)
    if ordinary_decode and getattr(target, "merge_independent_vector_siblings", False):
        module = _merge_ascend_siblings(module)
    return module


def _finish_program_plan_metadata(
    programs,
    kernels,
    module,
    ordinary_decode,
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
    if launch.get('grid_mesh') is None and (ordinary or isolated):
        metadata['launch_contract'] = {**launch, 'grid_mesh': data}
    if structured:
        metadata['kernel_program_execution'] = program_execution_type(module.entry, tuple(functions.values())).to_data()
    else:
        # Uniform fixed regions retain their existing flat invocation ABI.
        metadata['kernel_program_partition'] = [{k: v for k, v in p.items() if k != 'function'} for p in programs]
    return metadata


def _group_program_emitter(placement, isolated, target, module, programs, invocation_type):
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
            'data_placement': domain.to_data(),
            **({'maxnreg': maxnreg} if maxnreg is not None else {}),
            **({'launch_recipe': recipe.to_data()} if recipe is not None else {}),
            **({'enable_static_shared': group['key'][5]} if group['key'][5] is not None else {}),
        })
        return invocation_type(symbol)
    return emit_group


def _stream_binding_for_call(call_id: str, stream_entries):
    if not stream_entries:
        return None
    binding = stream_entries.get(call_id)
    if binding is not None:
        return binding
    base, sep, _ = call_id.partition(".vectorized.")
    return stream_entries.get(base) if sep else None


def _build_stream_call_context(module, by_id, stream_entries):
    """Precompute call-level dataflow and cross-stream fork/join boundaries."""
    call_inputs: dict[str, frozenset[str]] = {}
    consumers: dict[str, set[str]] = {cid: set() for cid in by_id}
    lanes: dict[str, tuple[str, int] | None] = {}
    bindings: dict[str, object] = {}

    for cid in by_id:
        binding = _stream_binding_for_call(cid, stream_entries)
        bindings[cid] = binding
        lanes[cid] = (
            None
            if binding is None
            else (binding.device_domain, binding.queue_kind.value, binding.stream_index)
        )
        direct: set[str] = set()
        if cid in module.node_map:
            stack = list(module.node_map[cid].inputs)
            visited: set[str] = set()
            while stack:
                inp = stack.pop()
                if inp in visited or inp not in module.node_map:
                    continue
                visited.add(inp)
                if inp in by_id:
                    direct.add(inp)
                else:
                    stack.extend(module.node_map[inp].inputs)
        call_inputs[cid] = frozenset(direct)
        for dep in direct:
            consumers[dep].add(cid)

    fork_calls = frozenset(
        cid for cid, cons in consumers.items()
        if any(lanes.get(other) is not None and lanes.get(other) != lanes.get(cid) for other in cons)
    )
    entry_lanes = {
        nid: (entry.device_domain, entry.queue_kind.value, entry.stream_index)
        for nid, entry in stream_entries.items()
    }
    cross_lane_inputs = frozenset(
        cid for cid, deps in call_inputs.items()
        if any(lanes.get(dep) is not None and lanes.get(dep) != lanes.get(cid) for dep in deps)
        or (
            bindings.get(cid) is not None
            and any(
                entry_lanes.get(dep) is not None and entry_lanes.get(dep) != lanes.get(cid)
                for dep in bindings[cid].depends_on
            )
        )
    )
    return {
        "entries": stream_entries,
        "bindings": bindings,
        "lanes": lanes,
        "call_inputs": call_inputs,
        "fork_calls": fork_calls,
        "cross_lane_inputs": cross_lane_inputs,
    }


def _extend_program_group(
    unit, ordinary, isolated, target, name, module, isolate_calls, group, steps, emit_group,
    *, stream_ctx=None,
):
    identity, (mesh, kind, requested_warps, maxnreg, geometry, static_shared), members = unit
    if ordinary or identity in isolated:
        kind = KernelProgramKind.ORDINARY
    # Native phase entries and independent tiles own their launches.
    # Compatible fixed single-CTA calls can share the entry launch.
    single_cta_entry = ((ordinary or (module.metadata.get("single_gpu_ordinary_decode") is True
                                      and module.metadata.get("nvidia_pdl") is True))
                        and getattr(target, "merge_single_cta_entry", True)
                        and name == module.entry and identity not in isolated
                        and mesh.fixed_size == 1 and geometry in (None, (1, 1, 1)))
    if single_cta_entry:
        geometry = (1, 1, 1)
        requested_warps = requested_warps or target.plan_launch(module, members)['num_warps']
    stream_key = None if stream_ctx is None else stream_ctx["lanes"].get(identity)
    binding = None if stream_ctx is None else stream_ctx["bindings"].get(identity)
    binding_node = None if binding is None else binding.node_id
    mesh_key = ("single_cta_entry",) if single_cta_entry else mesh.fusion_key
    key = (mesh_key, kind, requested_warps, maxnreg, geometry, static_shared,
           stream_key,
           identity if (isolate_calls and not single_cta_entry) or identity in isolated else None)
    must_split = group is None or mesh_key is None or group['key'] != key
    if not must_split and stream_ctx is not None:
        same_scheduled_node = binding_node is not None and binding_node == group['last_binding_node']
        if (
            group['has_fork_output']
            or (identity in stream_ctx['cross_lane_inputs'] and not same_scheduled_node)
            or (
                group['has_cross_lane_input']
                and not same_scheduled_node
                and not (stream_ctx['call_inputs'].get(identity, frozenset()) & group['call_set'])
            )
        ):
            must_split = True
    if must_split:
        if group is not None:
            steps.append(emit_group(name, group))
        group = {
            'key': key, 'mesh': mesh, 'kind': kind, 'nodes': [], 'calls': [],
            'call_set': set(), 'has_fork_output': False, 'has_cross_lane_input': False,
            'last_binding_node': None,
        }
    group['nodes'].extend(members)
    group['calls'].append(identity)
    group['call_set'].add(identity)
    group['last_binding_node'] = binding_node
    if stream_ctx is not None:
        if identity in stream_ctx['fork_calls']:
            group['has_fork_output'] = True
        if identity in stream_ctx['cross_lane_inputs']:
            group['has_cross_lane_input'] = True
    return group


def _attach_stream_program_dependencies(module, programs, stream_ctx) -> None:
    """Populate explicit ``depends_on`` edges on partitioned programs from IR dataflow & StreamSchedule."""
    stream_entries = stream_ctx["entries"]
    call_inputs = stream_ctx["call_inputs"]
    owner: dict[str, str] = {}
    order: dict[str, int] = {}
    for idx, program in enumerate(programs):
        symbol = program["symbol"]
        order[symbol] = idx
        for call_id in program["calls"]:
            owner[call_id] = symbol

    lane_history: dict[tuple[str, str, int], list[tuple[float, str]]] = {}
    eps = 1e-6
    for program in programs:
        symbol = program["symbol"]
        my_idx = order[symbol]
        dep_set: set[str] = set()

        scheduled_bindings = [stream_entries[cid] for cid in program["calls"] if cid in stream_entries]
        for call_id in program["calls"]:
            for inp in call_inputs.get(call_id, ()):
                dep_sym = owner.get(inp)
                if dep_sym is not None and dep_sym != symbol and order[dep_sym] < my_idx:
                    dep_set.add(dep_sym)
        for binding in scheduled_bindings:
            for dep_node in binding.depends_on:
                dep_sym = owner.get(dep_node)
                if dep_sym is not None and dep_sym != symbol and order[dep_sym] < my_idx:
                    dep_set.add(dep_sym)

        if scheduled_bindings:
            min_start = min(b.start_us for b in scheduled_bindings)
            max_end = max(b.end_us for b in scheduled_bindings)
            lanes = {(b.device_domain, b.queue_kind.value, b.stream_index) for b in scheduled_bindings}
            for lane in lanes:
                for prev_end, prev_sym in reversed(lane_history.get(lane, ())):
                    if prev_end <= min_start + eps:
                        if prev_sym != symbol and order[prev_sym] < my_idx:
                            dep_set.add(prev_sym)
                        break
                lane_history.setdefault(lane, []).append((max_end, symbol))

        program["depends_on"] = tuple(sorted(dep_set, key=order.__getitem__))

    program_ancestors(programs)
