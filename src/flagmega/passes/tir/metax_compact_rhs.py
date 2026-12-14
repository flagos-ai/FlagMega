# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fold a private constant-axis packed broadcast into a typed multiply input."""
from collections import Counter
from dataclasses import replace

from flagmega.codegen.triton.programs.kernel_dispatch import selected_kernel_nodes
from flagmega.ir import verify_buffer_plan, verify_module
from flagmega.ir.distributed_inference import all_broadcast, tensor_of
from flagmega.ir.model import DistributedType, TensorType
from flagmega.ir.types import VectorType
from flagmega.passes.functions import function_nodes

COMPACT_MUL = 'math.compact_rhs_mul'


def _shape(value):
    ty = tensor_of(value)
    if not isinstance(ty, TensorType) or any(not dim.is_fixed for dim in ty.shape):
        return ()
    if ty.layout.strides or ty.layout.order or ty.layout.vector_lanes or ty.layout.tag != 'dense':
        return ()
    return tuple(dim.fixed_value for dim in ty.shape)


def fold_private_compact_rhs(module, target, *, allow_slot_reuse=False):
    from flagmega.stages import get_stage

    provisional = module
    for name in ('plan-function-memory', 'bufferize', 'materialize-execution-functions', 'plan-memory-synchronization'):
        if name == 'plan-function-memory':
            provisional = replace(target.bufferization_policy.plan_function_memory(provisional), stage='memory_placed_tir')
        else:
            provisional = get_stage(name).run(provisional, target)
    events = provisional.metadata['memory_synchronization']['events']
    plan = verify_buffer_plan(provisional)
    war = {e[k] for e in events if 'READ->WRITE' in e['hazards'] for k in ('after','before')}
    nodes = module.node_map
    defs = module.kernel_callable_map
    uses = Counter(x for n in module.nodes for x in n.inputs)
    scopes = {}
    for f in module.functions:
        uses.update((*f.parameters, *f.outputs))
        for n in function_nodes(module, f):
            scopes.setdefault(n.id, set()).add(f.name)

    def dispatch(n):
        return defs[n.attrs['callee']].dispatch if n.op == 'tir.call' and n.attrs['callee'] in defs else None

    if allow_slot_reuse:
        from flagmega.ir.memory_effect import MemoryAccessMode as Mode
        from flagmega.passes.tir.bufferize.call_accesses import CallAccessResolver
        from flagmega.passes.tir.bufferize.synchronization import _node_accesses, _plan_memory_synchronization
        resolver = CallAccessResolver(provisional, plan, _node_accesses)
        conflicts = {}
        _plan_memory_synchronization(provisional, plan, observed_conflicts=conflicts)

        def root(buffer):
            b = plan.buffer_map[buffer]
            while b.alias is not None:
                b = plan.buffer_map[b.alias.source]
            return b

        def private_reuse_proof(mul, source, removed, materialized):
            scope, = scopes[mul.id]
            ids = {n.id for n in removed}
            roots = {n.id for n in materialized}
            private = roots | {source.id}
            bindings = dict(plan.function_map[scope].values)
            calls = [(n.id, resolver.accesses(scope, n, bindings))
                     for n in function_nodes(provisional, provisional.function_map[scope])
                     if n.op in ('tir.call','tir.kernel','control.for')]
            for b in plan.buffers:
                if root(b.id).id in private and b.id not in private | ids:
                    return False
            accesses = [a for _, aa in calls for a in aa]
            for a in accesses:
                b = root(a.buffer)
                if b.id not in private:
                    continue
                if (a.is_reference or b.role != 'temporary' or b.storage != 'workspace'
                        or b.function != scope or (a.effect.physical_mode & Mode.WRITE and a.node != b.source_node)
                        or (a.effect.physical_mode & Mode.READ and a.node not in ids | {mul.id})):
                    return False
            material_writes = {a.node for a in accesses if root(a.buffer).id in roots and a.effect.physical_mode & Mode.WRITE}
            if material_writes != roots:
                return False
            # Check concrete access pairs, not the representative `after` of
            # a barrier: one event may encode multiple preceding hazards.
            for (owner,before), pairs in conflicts.items():
                if owner != scope:
                    continue
                for a,b in pairs:
                    if not ({a.node,b.node} & ids):
                        continue
                    ra, rb = root(a.buffer), root(b.buffer)
                    if a.is_reference or b.is_reference:
                        return False
                    old_reads = a.effect.physical_mode & Mode.READ
                    new_writes = b.effect.physical_mode & Mode.WRITE
                    if old_reads and new_writes and ra.id != rb.id:
                        if not ({ra.id,rb.id} & roots) or ra.physical_id == rb.physical_id:
                            return False
                        if any(x.role != 'temporary' or x.storage != 'workspace' or x.function != scope for x in (ra,rb)):
                            return False
                        if max(ra.live_start,rb.live_start) < min(ra.live_end,rb.live_end):
                            return False
            return True

    dead = set()
    changes = {}
    variants = {}
    reproved = []
    for mul in module.nodes:
        mm = dispatch(mul)
        if (mm is None or mm.semantic_op != 'math.vectorized_binary' or mm.semantic_attrs.get('binary_op') != 'mul'
                or set(mm.semantic_attrs) != {'binary_op','rhs_pack'} or mm.inplace_alias_candidates
                or mm.microkernel.family != 'elementwise' or mm.microkernel.variant != 'mul'):
            continue
        lhs, view = (nodes[i] for i in mul.inputs)
        if view.op != 'distributed.sharded_view' or len(view.inputs) != 1:
            continue
        unpack = nodes[view.inputs[0]]
        ud = dispatch(unpack)
        if ud is None or ud.semantic_op != 'tensors.unpack' or tuple(ud.semantic_attrs['axes']) != (0,):
            continue
        broadcast = nodes[unpack.inputs[0]]
        bd = dispatch(broadcast)
        if bd is None or bd.semantic_op != 'tensors.broadcast_to':
            continue
        reshape = nodes[broadcast.inputs[0]]
        if reshape.op != 'tir.buffer_view' or reshape.attrs.get('alias_kind') != 'reshape' or len(reshape.inputs) != 1:
            continue
        source = nodes[reshape.inputs[0]]
        out, shape, expanded = _shape(mul.type), _shape(view.type), _shape(broadcast.type)
        v = tensor_of(source.type).dtype
        result_dtype = tensor_of(mul.type).dtype
        if (not isinstance(v, VectorType) or len(v.lanes) != 1 or v.elem_type.value != 'float32'
                or not isinstance(result_dtype, VectorType) or result_dtype.elem_type != v.elem_type
                or _shape(source.type) != (1,) or _shape(reshape.type) != (1,1)
                or len(expanded) != 2 or expanded[0] != 1 or expanded[1] <= 1
                or shape != (v.lanes[0],expanded[1]) or _shape(unpack.type) != shape
                or out != (shape[0],shape[1]//result_dtype.lanes[0]) or len(result_dtype.lanes) != 1
                or shape[1] != out[1]*result_dtype.lanes[0] or lhs.type != mul.type):
            continue
        if (any(tensor_of(n.type).dtype != v for n in (reshape,broadcast))
                or any(tensor_of(n.type).dtype != v.elem_type for n in (unpack,view))
                or tuple(mm.semantic_attrs['rhs_pack']['axes']) != (1,)
                or tuple(mm.semantic_attrs['rhs_pack']['lanes']) != result_dtype.lanes
                or set(mm.semantic_attrs['rhs_pack']) != {'axes','lanes'}
                or any(not isinstance(n.type, DistributedType) or not all_broadcast(n.type) for n in (source,reshape,broadcast,unpack))
                or len(scopes[mul.id]) != 1
                or any(not n.effect.is_pure or scopes[n.id] != scopes[mul.id] for n in (source,reshape,broadcast,unpack,view))):
            continue
        removed = (reshape,broadcast,unpack,view)
        if any(uses[n.id] != 1 for n in removed):
            continue
        reused = any(n.id in war for n in removed)
        if reused and (not allow_slot_reuse or not private_reuse_proof(mul, source, removed, (broadcast,unpack))):
            continue
        if any(plan.buffer_map[n.id].alias is not None for n in (source,broadcast,unpack)):
            continue
        required_edges = {(source.id,broadcast.id),(broadcast.id,unpack.id),(unpack.id,mul.id)}
        if not required_edges <= {(e['after'],e['before']) for e in events if e['scope']=='grid' and ('WRITE->READ' in e['hazards'] if reused else tuple(e['hazards'])==('WRITE->READ',))}:
            continue
        definition = defs[mul.attrs['callee']]
        name = definition.name + '_compact_rhs'
        options = dict(mm.microkernel.parameters)
        dist = dict(options['distribution'])
        dist['input_types'] = (lhs.type,source.type)
        options.update(distribution=dist, compact_rhs_axis=0)
        variants[name] = replace(definition, name=name,
            parameters=tuple(replace(p,type=source.type) if p.name=='rhs' else p for p in definition.parameters),
            dispatch=replace(mm, semantic_op=COMPACT_MUL, semantic_attrs={}, microkernel=replace(mm.microkernel,parameters=options)))
        changes[mul.id] = replace(mul, inputs=(lhs.id,source.id), attrs={'callee':name})
        dead.update(n.id for n in removed)
        if reused:
            reproved.append((source.id, mul.id))
    if not changes:
        return module
    part = tuple(p for p in module.metadata['kernel_program_partition'] if not dead.intersection(p['calls']))
    keep = {p['symbol'] for p in part}
    execution = module.metadata['kernel_program_execution']
    execution = {**execution,'functions':tuple({**f,'steps':tuple(s for s in f['steps']
        if s['kind']!='program' or s['symbol'] in keep)} for f in execution['functions'])}
    points = tuple(p for p in module.selection_points if p.owner not in dead)
    ids = {p.id for p in points}
    result = replace(module, nodes=tuple(changes.get(n.id,n) for n in module.nodes if n.id not in dead),
        kernel_definitions=(*module.kernel_definitions,*variants.values()), selection_points=points,
        selections=tuple(s for s in module.selections if s.point_id in ids),
        metadata={**module.metadata,'kernel_program_partition':part,'kernel_program_execution':execution, **({'compact_rhs_replanned':tuple(reproved)} if reproved else {})})
    return verify_module(replace(result,metadata={**result.metadata,
        'codegen_package_plan':target.plan_codegen_package(result,selected_kernel_nodes(result))}))
