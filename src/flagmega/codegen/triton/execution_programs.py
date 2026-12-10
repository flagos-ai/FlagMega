# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form execution programs from edited IR, before allocation and scheduling."""
from collections.abc import Mapping
from dataclasses import replace
from math import prod

from flagmega.errors import IRVerificationError
from flagmega.ir import DistributedType, TupleType, local_tensor_type
from flagmega.ir.distributed_type import placement_from_data
from flagmega.ir.execution_mesh import (
    ExecutionMesh, ExecutionMeshKind, KernelProgramKind, effective_execution_mesh,
    node_execution_mesh, placement_for_execution_mesh,
)
from flagmega.passes.functions.graph import function_nodes
from flagmega.ir.launch_recipe import TaskLaunchRecipe


def _tile_one_owner_programs(module, target, kernels):
    """Cut independent GEMVs and whole-head recurrence before memory planning."""
    from flagmega.codegen.triton.candidates import gdn_head_cta
    from flagmega.codegen.triton.kernel_programs import native_gemv_task_geometry, q8_k256_tile
    from flagmega.ir.program_execution import ProgramExecution, ProgramInvocation
    from flagmega.ir.tir.kernel_dispatch import kernel_dispatch_for_call
    from flagmega.ir.types.data_type import DType, VectorType

    requests = module.metadata['kernel_program_partition']
    structured = 'kernel_program_execution' in module.metadata
    native_bank = (getattr(target, 'codegen_architecture', None) == 'sm120'
                   and module.metadata.get('expert_bank') is not None)
    has_dependencies = any('depends_on' in req for req in requests)
    if (module.metadata.get('tokens_per_call') != 1
            or (has_dependencies and any(
                tuple(req.get('depends_on', (None,))) != (() if i == 0 else (requests[i - 1]['symbol'],))
                for i, req in enumerate(requests)))):
        return module
    tasks = {}
    recurrence_symbols = {}
    vectorized = set()
    q8_schedule = module.metadata.get("q8_schedule", {})
    for node in kernels:
        dispatch = kernel_dispatch_for_call(module, module.node_map[node.id])
        if (native_bank and dispatch is not None
                and dispatch.microkernel.implementation == gdn_head_cta.SM120_IMPLEMENTATION.id):
            tasks[node.id] = (gdn_head_cta.VALUE_HEADS, dispatch.resolved_parameters['num_warps'])
            recurrence_symbols[node.id] = node.metadata.get('kernel_program_symbol', f'{node.id}_head_cta')
            continue
        if dispatch is None or dispatch.microkernel.family != 'block_fp8' or dispatch.microkernel.variant != 'simt':
            continue
        if node.metadata.get('kernel_program_kind') not in (None, 'ordinary'):
            continue
        result = local_tensor_type(node.type) if isinstance(node.type, DistributedType) else node.type
        if len(result.shape) != 2 or any(not dim.is_fixed for dim in result.shape):
            continue
        rows, width = (dim.fixed_value for dim in result.shape)
        width *= prod(dispatch.semantic_attrs.get('output_lanes', ()))
        encoding = dispatch.semantic_attrs.get('weight_encoding')
        if not native_bank and encoding not in ('Q6_K', 'Q5_K'):
            continue
        k = None
        if encoding == "Q8_0" and q8_schedule.get("requested") == "vectorized":
            value = module.node_map[node.inputs[0]].type
            if isinstance(value, DistributedType):
                value = local_tensor_type(value)
            output_dtype = result.dtype.elem_type if isinstance(result.dtype, VectorType) else result.dtype
            if (len(value.shape) == 2 and all(d.is_fixed for d in value.shape)
                    and value.shape[0].fixed_value == 1
                    and value.dtype in (DType.BFLOAT16, DType.FLOAT32)
                    and output_dtype in (DType.BFLOAT16, DType.FLOAT32)):
                k = value.shape[1].fixed_value
        tile = q8_k256_tile(width, k) if rows == 1 else None
        params = dispatch.resolved_parameters
        geometry = native_gemv_task_geometry(encoding, rows, width, params['tile_n'],
                                             q8_k=k if tile is not None else None,
                                             q5_tile=params.get('dp4a_tile_n'),
                                             q5_warps=params.get('dp4a_warps'))
        if geometry is not None and node.metadata.get('kernel_num_warps', geometry[1]) == geometry[1]:
            tasks[node.id] = geometry
            if tile is not None:
                vectorized.add(node.id)
    if not tasks:
        return module

    programs = []
    replacements = {}
    vectorized_calls = []
    changed = False
    for request in requests:
        calls = tuple(request['calls'])
        tiled_calls = {call for call in calls if call in tasks and request['num_warps'] in (4, tasks[call][1])}
        if ('tasks_per_owner' in request or 'launch_recipe' in request
                or tuple(request.get('grid', ())) != (1, 1, 1)
                or request.get('requires_grid_wide_sync') is not None
                or not tiled_calls):
            programs.append(dict(request))
            continue
        mesh_fields = {}
        if 'execution_mesh' in request:
            mesh, placement = verify_program_mesh(module, request)
            if (mesh.kind is not ExecutionMeshKind.FIXED or mesh.fixed_size != 1 or mesh.mapping != 'row_major'
                    or placement.physical_level_size('b') != 1):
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
            task_count, warps = tasks[call]
            symbol = f"{request['symbol']}_gemv_{index}"
            call_fields = {**mesh_fields, **({'requires_grid_wide_sync': False} if structured else {})}
            if call in recurrence_symbols:
                symbol = recurrence_symbols[call]
                call_fields = {**mesh_fields, 'requires_grid_wide_sync': False}
            compile_fields = (
                {'maxnreg': 64}
                if not native_bank and getattr(target, 'codegen_architecture', None) == 'sm90'
                and 'maxnreg' not in request
                else {}
            )
            programs.append(dict(request, symbol=symbol, calls=(call,),
                                 grid=(task_count, 1, 1), num_warps=warps, tasks_per_owner=task_count,
                                 **call_fields, **compile_fields))
            if call in vectorized:
                vectorized_calls.append(call)
            start = index + 1
        if start < len(calls):
            programs.append(dict(request, calls=calls[start:]))
        replacements[request['symbol']] = tuple(ProgramInvocation(p['symbol']) for p in programs[first_part:])
    if not changed:
        return module
    metadata = {**module.metadata, 'kernel_program_partition': programs}
    if structured:
        plan = ProgramExecution.from_data(metadata['kernel_program_execution'])
        functions = tuple(replace(function, steps=tuple(
            new_step for step in function.steps for new_step in (
                replacements.get(step.symbol, (step,)) if isinstance(step, ProgramInvocation) else (step,)
            ))) for function in plan.functions)
        metadata['kernel_program_execution'] = replace(plan, functions=functions).to_data()
    else:
        for index, program in enumerate(programs):
            program['depends_on'] = () if index == 0 else (programs[index - 1]['symbol'],)
    if vectorized_calls:
        metadata["q8_schedule"] = {
            "requested": "vectorized", "resolved": "vectorized", "vectorized_calls": vectorized_calls,
        }
    return replace(module, metadata=metadata)


def selected_task_recipe(node):
    return task_recipe(node.attrs.get('parameters', {}), node.type, node_id=node.id)


def task_recipe(parameters, result_type, *, node_id=None):
    mapping = parameters.get('task_mapping')
    if mapping is None:
        return None
    # Implementations may own an explicit task domain independently of the
    # public tensor representation (for example scalar rows of packed GEMV).
    if isinstance(mapping, Mapping) and 'work_size' in mapping:
        return TaskLaunchRecipe.from_data(mapping)
    if (not isinstance(mapping, Mapping) or set(mapping) != {'schema', 'program_kind', 'max_ctas', 'ctas_per_sm'}
            or mapping.get('schema') != 'flagmega.independent-linear-tiles/v1'):
        raise IRVerificationError('Selected task mapping has an unsupported contract.', node_id=node_id)
    tensor = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    if any(not dim.is_fixed for dim in tensor.shape):
        raise IRVerificationError('Selected linear tiles require statically bounded task coverage.', node_id=node_id)
    from flagmega.codegen.triton.vectorization import elementwise_work_size
    work_size = elementwise_work_size(tensor, parameters['vector_schedule']['contract'])
    tile = parameters['vector_schedule']['physical']['elements_per_program']
    return TaskLaunchRecipe(work_size, tile, mapping['program_kind'], mapping['max_ctas'], mapping['ctas_per_sm'])


def _region_members(module, node, kernels):
    if node.id in kernels:
        return (kernels[node.id],)
    callee = module.function_map.get(str(node.attrs.get('callee', '')))
    if callee is None:
        return ()
    return tuple(member for child in function_nodes(module, callee)
                 if child.op in {'tir.call', 'control.for'}
                 for member in _region_members(module, child, kernels))


def _execution_policy(module, node, default):
    mesh = effective_execution_mesh(module, node) or default
    if node_execution_mesh(node) is None and mesh.kind is ExecutionMeshKind.FIXED:
        # Boundary planners can introduce a selected kernel in a different
        # owner domain without a user policy annotation. Its typed result
        # fixes those owners; a module default is only an inherited choice.
        def result_placements(value):
            if isinstance(value, DistributedType):
                return (value.placement,)
            if isinstance(value, TupleType):
                return tuple(p for field in value.fields for p in result_placements(field))
            return ()
        placements = result_placements(node.type)
        if placements and all(p == placements[0] for p in placements):
            shape = tuple(size for size, level in zip(placements[0].hierarchy,
                          placements[0].hierarchy_levels, strict=True) if level == 'b') or (1,)
            if mesh.shape != shape:
                mesh = ExecutionMesh.fixed(shape)
    kind = KernelProgramKind(node.metadata.get('kernel_program_kind', module.metadata.get('kernel_program_kind',
        'ordinary' if mesh.kind is ExecutionMeshKind.DYNAMIC else 'persistent')))
    warps = node.metadata.get('kernel_num_warps')
    if warps is not None and (type(warps) is not int or warps not in (1, 2, 4, 8, 16, 32)):
        raise IRVerificationError('kernel_num_warps must be a supported positive power of two.',
                                  stage=module.stage, node_id=node.id)
    maxnreg = node.metadata.get('kernel_maxnreg')
    if maxnreg is not None and (type(maxnreg) is not int or maxnreg < 8 or maxnreg > 256 or maxnreg % 8):
        raise IRVerificationError('kernel_maxnreg must be a multiple of eight in [8, 256].',
                                  stage=module.stage, node_id=node.id)
    from flagmega.ir.tir.kernel_dispatch import kernel_dispatch_for_call
    dispatch = kernel_dispatch_for_call(module, node)
    parameters = dispatch.parameters if dispatch is not None else node.attrs.get('parameters', {})
    if parameters.get('variant') == 'warp_row_v1':
        if mesh.kind is not ExecutionMeshKind.DYNAMIC or kind is not KernelProgramKind.ORDINARY:
            raise IRVerificationError('warp_row_v1 requires an ordinary dynamic execution mesh.',
                                      stage=module.stage, node_id=node.id)
        return mesh, kind, parameters['num_warps'], parameters['maxnreg'], None, False
    geometry = parameters.get('program_grid')
    if geometry is not None:
        geometry = tuple(geometry)
        expected = (*mesh.shape, *(1 for _ in range(3 - len(mesh.shape)))) if mesh.kind is ExecutionMeshKind.FIXED else ()
        if (len(geometry) != 3 or any(type(v) is not int or v <= 0 for v in geometry)
                or geometry != expected or parameters.get('program_owner_mapping') != 'x-fast'):
            raise IRVerificationError('Explicit fixed grid differs from its declared physical mesh/mapping.',
                                      stage=module.stage, node_id=node.id)
    static_shared = node.metadata.get("kernel_enable_static_shared")
    from .iq4_q8_sm120 import ORDINARY_VARIANTS
    if parameters.get("variant") in ORDINARY_VARIANTS:
        warps = parameters["num_warps"] if warps is None else warps
        maxnreg = parameters["maxnreg"] if maxnreg is None else maxnreg
        static_shared = parameters["enable_static_shared"] if static_shared is None else static_shared
    if static_shared is not None and type(static_shared) is not bool:
        raise IRVerificationError("kernel_enable_static_shared must be a strict bool.", node_id=node.id)
    return mesh, kind, warps, maxnreg, geometry, static_shared


def _isolated_native(node):
    from flagmega.codegen.triton.candidates.gdn_sm120 import VARIANTS
    from flagmega.codegen.triton.norm_q8_sm120_metadata import native_norm_entry

    parameters = node.attrs.get("parameters", {})
    return (parameters.get("variant") in (*VARIANTS, "sm120_two_pass")
            or parameters.get("family") in {"gqa_decode_attn", "gdn_fused_q8"}
            or native_norm_entry(parameters) is not None)


def _root_unit(module, node, kernels, default, function_name=None, *, structured=False):
    if node.id in kernels:
        return node.id, _execution_policy(module, node, default), (kernels[node.id],)
    if node.op not in {'tir.call', 'control.for'}:
        return None
    members = _region_members(module, node, kernels)
    if not members:
        raise IRVerificationError('Execution region has no selected call closure.', stage=module.stage, node_id=node.id)
    policies = tuple(_execution_policy(module, member, default) for member in members)
    first = policies[0]
    explicit = node_execution_mesh(node)
    if explicit is not None and any(explicit != policy[0] for policy in policies):
        raise IRVerificationError('Execution region policy differs from its call closure; replan distribution.',
                                  stage=module.stage, node_id=node.id)
    if (structured or first[0].fusion_key is None or any(policy != first for policy in policies[1:])
            or any(_isolated_native(member) for member in members)):
        from flagmega.ir.program_execution import CallInvocation, loop_invocation
        return (loop_invocation(module, node) if node.op == 'control.for'
                else CallInvocation(node.id, str(node.attrs['callee'])))
    # Match the typed For identity used by describe_function_schedule. Preserve
    # the complete region, its backedge and its invocation count; no unrolling.
    identity = f'{function_name or module.entry}.{node.id}_iv' if node.op == 'control.for' else node.id
    return identity, first, members


def plan_execution_programs(module, target, kernels):
    """Keep legacy uniform search, applying explicit execution edits as cuts.

    Requests are attached before buffer planning so memory lifetimes and
    synchronization see the same launch boundaries as the renderer.
    """
    if 'kernel_program_partition' in module.metadata:
        return _tile_one_owner_programs(module, target, kernels)
    ordinary_decode = getattr(target, "ordinary_decode", False)
    isolated = {node.id for node in kernels if _isolated_native(node)}
    if not ordinary_decode and not isolated and not any(effective_execution_mesh(module, node) is not None for node in module.nodes):
        return module
    launch = module.metadata.get('launch_contract', {})
    data = launch.get('grid_mesh')
    if data is None and ordinary_decode:
        data = target.distributed_placements(module)[0].to_data()
    if data is None and isolated:
        placements = {node.type.fields[0].placement for node in kernels if node.id in isolated}
        if len(placements) == 1:
            data = next(iter(placements)).to_data()
    if not isinstance(data, Mapping):
        raise IRVerificationError('Execution mesh edits require a selected data placement.', stage=module.stage)
    placement = placement_from_data(data)
    default = ExecutionMesh.fixed(tuple(size for size, level in zip(
        placement.hierarchy, placement.hierarchy_levels, strict=True) if level == 'b') or (1,))
    by_id = {node.id: node for node in kernels}
    from flagmega.ir.program_execution import (
        CallInvocation, LoopInvocation, ProgramInvocation, FunctionProgramExecution, ProgramExecution,
    )
    programs = []
    functions, active = {}, set()
    structured = ordinary_decode or bool(isolated)

    def emit_group(function, group):
        mesh, nodes = group['mesh'], group['nodes']
        domain = placement_for_execution_mesh(placement, mesh)
        defaults = nodes[0].attrs["parameters"] if nodes[0].id in isolated else {}
        warps = group['key'][2] or defaults.get("num_warps") or target.plan_launch(module, nodes)['num_warps']
        recipe = selected_task_recipe(nodes[0]) if mesh.kind is ExecutionMeshKind.DYNAMIC else None
        symbol = f'flagmega_{module.entry}_program_{len(programs)}'
        maxnreg = group['key'][3]
        if maxnreg is None and module.metadata.get('r004_native_model_request') is not None:
            from flagmega.rules.ntt.r004_native_model import native_model_request
            from flagmega.ir.ops.math._iq4_q8 import OPS
            from flagmega.ir.tir.kernel_dispatch import kernel_dispatch_for_call
            native_model_request(module)
            # Q8 entries carry their already qualified 80/96/104 options.
            # Every ordinary neighbour keeps the frozen cap80 after rebuild.
            dispatches = (kernel_dispatch_for_call(module,n) for n in nodes)
            q8 = any((d.parameters if d is not None else n.attrs.get('parameters', {})).get('family')
                     in OPS.values() for n,d in zip(nodes,dispatches,strict=True))
            if not q8:
                maxnreg = 80
        from flagmega.rules.ntt.mtp4_gdn_cooperative import cooperative_program_options
        cooperative = cooperative_program_options(module, function, nodes)
        symbol = cooperative.get('symbol', symbol)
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
            **cooperative,
        })
        return ProgramInvocation(symbol)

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
            unit = _root_unit(module, node, by_id, default, name, structured=ordinary_decode)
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
            identity, (mesh, kind, requested_warps, maxnreg, geometry, static_shared), members = unit
            if ordinary_decode or identity in isolated:
                kind = KernelProgramKind.ORDINARY
            # Native phase entries and independent tiles own their launches.
            # Compatible fixed single-CTA calls can share the entry launch.
            single_cta_entry = (ordinary_decode and name == module.entry and identity not in isolated
                                and mesh.fixed_size == 1 and geometry in (None, (1, 1, 1)))
            if single_cta_entry:
                geometry = (1, 1, 1)
                requested_warps = requested_warps or target.plan_launch(module, members)['num_warps']
            key = (mesh.fusion_key, kind, requested_warps, maxnreg, geometry, static_shared,
                   identity if (ordinary_decode and not single_cta_entry) or identity in isolated else None)
            if group is None or mesh.fusion_key is None or group['key'] != key:
                if group is not None:
                    steps.append(emit_group(name, group))
                group = {'key': key, 'mesh': mesh, 'kind': kind, 'nodes': [], 'calls': []}
            group['nodes'].extend(members)
            group['calls'].append(identity)
        if group is not None:
            steps.append(emit_group(name, group))
        functions[name] = FunctionProgramExecution(name, tuple(steps))
        active.remove(name)

    plan_function(module.entry)
    if not programs:
        raise IRVerificationError('Execution mesh edits produced no executable programs.', stage=module.stage)
    metadata = {**module.metadata, 'kernel_program_partition': programs}
    if ordinary_decode:
        metadata['sm120_ordinary_decode'] = True
    if launch.get('grid_mesh') is None and (ordinary_decode or isolated):
        metadata['launch_contract'] = {**launch, 'grid_mesh': data}
    if structured:
        metadata['kernel_program_execution'] = ProgramExecution(module.entry, tuple(functions.values())).to_data()
    else:
        # Uniform fixed regions retain their existing flat invocation ABI.
        metadata['kernel_program_partition'] = [{k: v for k, v in p.items() if k != 'function'} for p in programs]
    return _tile_one_owner_programs(replace(module, metadata=metadata), target, kernels)


def verify_program_mesh(module, request):
    """A request cannot merge dynamic calls or reinterpret stale owner types."""
    from flagmega.codegen.triton.paged_attention_mesh import ATTENTION_HEADS, ATTENTION_MESH
    from flagmega.ir.execution_mesh import execution_mesh
    mesh = execution_mesh(request['execution_mesh'])
    domain = placement_from_data(request['data_placement'])
    if mesh.kind is ExecutionMeshKind.DYNAMIC and len(request['calls']) != 1:
        raise IRVerificationError('Dynamic programs never fuse with other kernel calls.', stage=module.stage)
    if 'launch_recipe' in request:
        from flagmega.rules.ntt.mtp4_gdn_cooperative import verify_cooperative_request
        recipe = TaskLaunchRecipe.from_data(request['launch_recipe'])
        if not verify_cooperative_request(module, request) and (
                mesh.kind is not ExecutionMeshKind.DYNAMIC or recipe.program_kind.value != request['program_kind']
                or tuple(request.get('grid', ())) != recipe.grid_upper_bound
                or domain.physical_level_size('b') != 1):
            raise IRVerificationError('Dynamic launch recipe differs from its program/data contract.', stage=module.stage)
    # The attention program adds a task axis to the execution mesh while
    # its callees and allocated data retain the original context owners.
    owner_mesh = mesh
    if mesh == ATTENTION_MESH and request.get("tasks_per_owner") == ATTENTION_HEADS:
        owner_mesh = ExecutionMesh.fixed(mesh.shape[:-1], axes=mesh.axes[:-1])
    if mesh.kind is ExecutionMeshKind.FIXED and domain.physical_level_size('b') != owner_mesh.fixed_size:
        raise IRVerificationError('Program data mapping differs from its fixed execution mesh.', stage=module.stage)

    def placements(value):
        if isinstance(value, DistributedType):
            return (value.placement,)
        if isinstance(value, TupleType):
            return tuple(p for field in value.fields for p in placements(field))
        return ()

    if mesh.kind is ExecutionMeshKind.FIXED and mesh.mapping == 'x-fast':
        expected = (*mesh.shape, *(1 for _ in range(3-len(mesh.shape))))
        if not 1 <= len(mesh.shape) <= 3 or tuple(request.get('grid', ())) != expected:
            raise IRVerificationError('x-fast program grid differs from its fixed mesh.',stage=module.stage)
    function_name = request.get('function', module.entry)
    if function_name not in module.function_map:
        raise IRVerificationError('Execution program references an unknown function scope.', stage=module.stage)
    owned = function_nodes(module, module.function_map[function_name])
    owned_ids = {n.id for n in owned}
    for call in request['calls']:
        node = module.node_map.get(call)
        if node is None:
            node = next((n for n in owned
                         if n.op == 'control.for' and call == f'{function_name}.{n.id}_iv'), None)
        if node is None or node.id not in owned_ids:
            raise IRVerificationError('Execution program references an unknown scoped call.', stage=module.stage)
        explicit = node_execution_mesh(node)
        if explicit is not None and explicit != owner_mesh:
            raise IRVerificationError('Program mesh differs from its call policy; resume before distribution.',
                                      stage=module.stage, node_id=call)
        kind = node.metadata.get('kernel_program_kind')
        if kind is not None and kind != request['program_kind']:
            raise IRVerificationError('Program kind differs from its explicit call policy.', stage=module.stage, node_id=call)
        if any(p != domain for p in placements(node.type)):
            raise IRVerificationError('Program owner ABI is stale; resume before distribution and allocation.',
                                      stage=module.stage, node_id=call)
    return mesh, domain
