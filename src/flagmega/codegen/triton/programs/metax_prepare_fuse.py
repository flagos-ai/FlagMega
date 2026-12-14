# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse private complete Q8_0 groups into an ordinary owner-local producer."""
from math import prod

from flagmega.ir import verify_buffer_plan
from flagmega.ir.memory_effect import MemoryAccessMode as Mode
from flagmega.ir.program_execution import ProgramInvocation
from flagmega.passes.tir.bufferize.call_accesses import CallAccessResolver
from flagmega.passes.tir.bufferize.synchronization import _node_accesses
from flagmega.codegen.triton.programs.metax_routed_pair import _overlap


def _complete_owner_tiles(out, call, launch):
    # Canonical row-major physical coordinates. Last-axis granularity and
    # all local/whole row strides must preserve the native 32-scalar group.
    typ = out.distributed_type
    data = typ.to_data()
    lanes = prod(data['tensor']['dtype']['lanes'])
    shape = tuple(x['value'] for x in data['tensor']['shape'])
    local = tuple(out.local_shape)
    if any(p.get('kind') != 'split' or len(p.get('stages',())) != 1 for p in data['axis_policies']):
        return False
    stages = [p['stages'][0] for p in data['axis_policies']]
    axes = [i for s in stages for i in s['hierarchy_axes']]
    return (out.distributed_storage_kind.value == 'canonical_global' and not out.component_stride_bytes
            and sorted(axes) == list(range(len(typ.placement.hierarchy)))
            and all(s['distribution']['kind'] == 'contiguous' and
                    s['distribution']['granularity']['value'] == n and
                    n * prod(typ.placement.hierarchy[i] for i in s['hierarchy_axes']) == full
                    for s,n,full in zip(stages,local,shape,strict=True))
            and local[-1]*lanes % 32 == 0 and shape[-1]*lanes % 32 == 0
            and prod(local)*lanes == call['tile'] == call['local_capacity']
            and list(launch['grid']) == [prod(typ.placement.hierarchy),1,1])


def select_prepare_fusions(module, builder):
    if module.metadata.get('metax_prepare_fuse') is not True:
        return {}
    plan=verify_buffer_plan(module)
    resolver=CallAccessResolver(module,plan,_node_accesses)
    result={}
    for f in builder.functions.values():
        if f.function == module.entry:
            continue
        binding=dict(plan.function_map[f.function].values)
        for a,b in zip(f.steps,f.steps[1:]):
            if (not all(isinstance(x,ProgramInvocation) for x in (a,b))
                    or any(len(builder.templates[x.symbol]) != 1 for x in (a,b))):
                continue
            (pa,la),=builder.templates[a.symbol]
            (pb,lb),=builder.templates[b.symbol]
            if (la['num_warps'] != 4 or lb['num_warps'] != 4 or pa['signature_arguments'] != pb['signature_arguments']
                    or any(len(p['render_calls']) != 1 or len(p['entry_events']) != 1
                           or p.get('device_functions') or p.get('mesh_context') or p.get('pipeline_schedule') for p in (pa,pb))):
                continue
            ca,=pa['render_calls']; cb,=pb['render_calls']
            if (ca['semantic_op'] != 'math.vectorized_binary' or ca['variant'] != 'mul' or not ca.get('fusion_value')
                    or cb['family'] != 'ggml_prepare_activation' or cb['leaf']['mode'] != 'q8_0_f16_scale'
                    or ca['signature'] != cb['signature'] or ca['result'] != cb['operands']['x']):
                continue
            ea,=pa['entry_events']; eb,=pb['entry_events']
            if ea['arguments'] != eb['arguments'] or any(e.get('barrier_before') or e.get('participation_active')!='True' for e in (ea,eb)):
                continue
            na,nb=(module.node_map[c['call']] for c in (ca,cb))
            if not (na.effect.is_pure and nb.effect.is_pure):
                continue
            bridge=plan.buffer_map[na.id]; dst=plan.buffer_map[nb.id]
            if (bridge.alias is not None or dst.alias is not None or bridge.role!='temporary' or dst.role!='temporary'
                    or bridge.physical_access_span.nbytes != dst.physical_access_span.nbytes
                    or not _complete_owner_tiles(bridge,ca,la)):
                continue
            aa,bb=(resolver.accesses(f.function,n,binding) for n in (na,nb))
            writes=[w for w in bb if w.effect.physical_mode & Mode.WRITE]
            if len(writes)!=1 or any(_overlap(u,writes[0]) for u in aa):
                continue
            aliases={na.id}
            for value in plan.buffers:
                p=value
                while p.alias is not None:
                    p=plan.buffer_map[p.alias.source]
                if p.id == na.id:
                    aliases.add(value.id)
            if any(node.op in ('tir.call','tir.kernel','control.for') and node.id != nb.id
                   and aliases.intersection(node.inputs) for node in module.nodes):
                continue
            frames=[r for r in plan.call_map.values() if r.callee == f.function]
            if not frames or any(r.caller != module.entry or any(_overlap(u,w) for u in resolver.instantiate(
                        r.caller,module.node_map[r.call],aa) for w in resolver.instantiate(r.caller,module.node_map[r.call],writes)) for r in frames):
                continue
            # Only the private source RAW may disappear. Do not absorb a
            # prepare-side WAR/WAW or any other entry boundary requirement.
            events=[x for x in module.metadata['memory_synchronization']['events'] if x['before']==nb.id]
            if len(events)!=1 or tuple(events[0]['hazards'])!=('WRITE->READ',) or events[0]['after']!=na.id:
                continue
            program={**pa,'render_calls':[{**ca,'metax_prepare_to':cb['operands']['result']}]}
            launch={**la,'logical_symbol':a.symbol,'metax_rematerialized_programs':[a.symbol,b.symbol],
                    'calls':[na.id,nb.id], 'prepare_fuse_proof':{'frames':[r.call for r in frames], 'groups':ca['tile']//32}}
            result[(a.symbol,b.symbol)]=(program,launch)
    return result
