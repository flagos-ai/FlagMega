# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Proof for adjacent compact ordinary producer-consumer regions."""
from itertools import combinations, product
from math import prod

from flagmega.errors import CodegenError
from flagmega.ir import MemoryAccessMode as Mode, kernel_dispatch_of, local_shard_descriptor, verify_buffer_plan
from flagmega.ir.program_execution import ProgramInvocation, verify_program_execution
from flagmega.passes.tir.bufferize.synchronization import CallAccessResolver, _node_accesses
from flagmega.codegen.triton.abi.call_abi import describe_local_buffer_abi
from flagmega.codegen.triton.renderers.distributed.boxing import _distributed_writer_election

FLAG = 'metax_compact_ordinary_regions'
KEY = 'metax_compact_ordinary_region'


def _span(a):
    return a.physical_id, a.offset, a.nbytes


def _overlaps(a, b):
    return (a.physical_id == b.physical_id and max(a.offset, b.offset) <
            min(a.offset+a.nbytes, b.offset+b.nbytes))


def _only_edge(a, b, bridge):
    for e in (*a,*b):
        if (e.effect.physical_mode not in (Mode.READ, Mode.WRITE) or e.is_reference
                or e.sharing_scope.value != 'chip' or e.owner_stride_bytes or e.nbytes <= 0
                or e.effect.kind.value != 'direct' or e.effect.owner_access.value != 'local'
                or e.effect.access_domain.kind.value != 'all_blocks' or e.effect.field_effects):
            return False
    aw = [e for e in a if e.effect.physical_mode == Mode.WRITE]
    bw = [e for e in b if e.effect.physical_mode == Mode.WRITE]
    if len(aw) != 1 or len(bw) != 1 or aw[0].buffer != bridge:
        return False
    # Every physical write/overlap, including WAR, WAW and intra-call aliasing.
    allowed = 0
    for x, y in combinations((*a,*b),2):
        if (x.effect.physical_mode|y.effect.physical_mode)&Mode.WRITE and _overlaps(x,y):
            if x is aw[0] and y.buffer == bridge and y.effect.physical_mode == Mode.READ and _span(x)==_span(y):
                allowed += 1
            else:
                return False
    return allowed == 1


def _owner_geometry(desc, abi):
    t = desc.distributed_type
    if (desc.alias is not None or t is None or t.partial is not None or t.exclusive is not None
            or t.placement.hierarchy_levels != 'bb' or abi['storage_kind'] != 'canonical_global'
            or abi['coordinate_space'] != 'canonical_global' or abi.get('view_byte_offset') is not None
            or abi.get('pool_scope_stride_bytes') or abi['memory_sharing_scope'] != 'chip'
            or len(desc.shape) != 2 or desc.shape[0] != 1 or desc.strides[-1] != 1):
        return None
    e = _distributed_writer_election(abi)
    if e.split_axes != (1,) or len(e.redundant) != 1 or e.redundant[0][0] != 0:
        return None
    y,x = e.hierarchy
    if min(x,y) <= 1:
        return None
    shift = e.redundant[0][2]
    slices = []
    for i in range(x):
        shard=local_shard_descriptor(t,((shift+i)%y,i))
        ss=shard.axes[-1].local_slice
        if ss is None or ss.step != 1 or ss.stop <= ss.start or shard.active_shape != shard.local_capacity_shape:
            return None
        slices.append((ss.start,ss.stop))
    if (slices[0][0]!=0 or slices[-1][1]!=desc.shape[-1]
            or any(a[1]!=b[0] for a,b in zip(slices,slices[1:]))):
        return None
    return e, tuple(slices)


def _renderer_supported(a,b):
    # Render-capability checks, not graph selection: the only reviewed access
    # adapters here are a canonical identity copy and a local row consumer.
    return (a['implementation']=='tir.distributed_boxing.gather_reduce_scatter'
            and a.get('mode')=='canonical_copy' and not a.get('reduction')
            and len(a.get('leaves',()))==1 and not a['leaves'][0].get('remote_source')
            and not a['leaves'][0].get('fusion_post_lines')
            and b['implementation']=='tir.norm_apply.local')


def select_compact(module, requests, templates):
    enabled = module.metadata.get(FLAG,False)
    if type(enabled) is not bool or (enabled and (module.metadata.get('target')!='metax-c550'
                                      or module.metadata.get('floating_point_contract')!='strict'
                                      or module.stage!='bufferized_tir')):
        raise CodegenError('Compact ordinary regions require terminal strict C550.')
    if not enabled:
        return {}
    bp = verify_buffer_plan(module)
    execs = verify_program_execution(module)
    by = {r['symbol']:r for r in requests}
    resolver = CallAccessResolver(module,bp,_node_accesses)
    result = {}
    for fn in execs.functions:
        if fn.function == module.entry:
            continue
        binding = dict(bp.function_map[fn.function].values)
        def access(cid):
            return resolver.accesses(fn.function,module.node_map[cid],binding)
        for a,b in zip(fn.steps,fn.steps[1:]):
            if not isinstance(a,ProgramInvocation) or not isinstance(b,ProgramInvocation):
                continue
            if len(templates[a.symbol])!=1 or len(templates[b.symbol])!=1:
                continue
            (pa,la),(pb,lb) = templates[a.symbol][0],templates[b.symbol][0]
            if (la['grid']!=lb['grid'] or la['num_warps']!=lb['num_warps'] or any(
                    k.get('requires_grid_wide_sync') or any(n in k for n in ('kernel_phase','execution_mesh','depends_on','launch_recipe','task_owner_partition'))
                    for k in (la,lb)) or any(len(p['render_calls'])!=1 or len(p['entry_events'])!=1
                    or p.get('device_functions') or p.get('pipeline_schedule') or p.get('mesh_context')
                    or p.get('tasks_per_owner',1)!=1 for p in (pa,pb))
                    or any(pa[k]!=pb[k] for k in ('signature_arguments','typed_signature_arguments','signature'))):
                continue
            ca,cb=pa['render_calls'][0],pb['render_calls'][0]
            if any(e['kind']!='tir.kernel_call' or e['call']!=c['call'] or e['symbol']!=c['symbol'] or e.get('barrier_before')
                   or e.get('participation_active')!='True' for e,c in zip((pa['entry_events'][0],pb['entry_events'][0]),(ca,cb))):
                continue
            if any(c.get(k) for c in (ca,cb) for k in ('workspaces','shared_workspaces','pipeline_channels',
                        'internal_grid_barriers','descriptor_parameters','host_tensor_descriptor_requests')):
                continue
            out=[v for arg in ca['outputs'] for v in arg.get('buffers',())]
            incoming=[v for arg in cb['inputs'] for v in arg.get('buffers',())]
            dst=[v for arg in cb['outputs'] for v in arg.get('buffers',())]
            if len(out)!=1 or len(dst)!=1:
                continue
            edge=out[0]['actual']
            same=[v for v in incoming if v['actual']==edge]
            if len(same)!=1:
                continue
            roles=[v for c in (ca,cb) for side in ('inputs','outputs') for arg in c[side] for v in arg.get('buffers',())]
            if any(bp.buffer_map[v['actual']].alias is not None or v['abi'].get('view_byte_offset') is not None
                   or v['abi'].get('pool_scope_stride_bytes') for v in roles):
                continue
            if any(not all(v['abi'].get(k)==describe_local_buffer_abi(bp.buffer_map[v['actual']]).get(k) for k in
                       ('distributed_type','coordinate_space','logical_shape','local_capacity_shape','scalar_storage_strides','physical_buffer'))
                   for v in (out[0],same[0],dst[0])):
                continue
            geo=[_owner_geometry(bp.buffer_map[v['actual']],v['abi']) for v in (out[0],same[0],dst[0])]
            if geo[0] is None or not geo[0]==geo[1]==geo[2]:
                continue
            election,slices=geo[0]
            y,x=election.hierarchy
            if list(la['grid'])!=[y*x,1,1] or any(c['writer_active']!=election.predicate() for c in (ca,cb)):
                continue
            nodes=[module.node_map[c['call']] for c in (ca,cb)]
            ds=[kernel_dispatch_of(module.kernel_callable_map[n.attrs['callee']]) for n in nodes]
            if any(n.op!='tir.call' or n.effect.kind.value!='pure' or d.effect_kind!='pure' or d.effect_resource is not None
                   or d.microkernel is None or d.microkernel.implementation!=c['implementation']
                   for n,d,c in zip(nodes,ds,(ca,cb))):
                continue
            if not _renderer_supported(ca,cb):
                continue
            aa,bb=map(access,(ca['call'],cb['call']))
            if not _only_edge(aa,bb,edge):
                continue
            # The handoff value has no other reader. Unknown aliases observing
            # the same bytes before a complete overwrite are rejected as well.
            bridge=next(e for e in aa if e.buffer==edge)
            flat=[cid for st in fn.steps if isinstance(st,ProgramInvocation) for cid in by[st.symbol]['calls']]
            if len(flat)!=len(set(flat)):
                continue
            rest=flat[flat.index(cb['call'])+1:]
            if any(e.buffer==edge for cid in flat if cid not in (ca['call'],cb['call']) for e in access(cid)):
                continue
            def clean_epoch(probe, forward):
                for es in forward:
                    if any(_overlaps(e,probe) and e.effect.physical_mode&Mode.READ for e in es):
                        return False
                    if any(e.physical_id==probe.physical_id and e.effect.physical_mode==Mode.WRITE
                           and e.offset<=probe.offset and e.offset+e.nbytes>=probe.offset+probe.nbytes for e in es):
                        return True
                return True
            if not clean_epoch(bridge,map(access,rest)) or any(not isinstance(s,ProgramInvocation) for s in fn.steps):
                continue
            if any(any(edge in item for item in (*fr.arguments,*fr.results)) for fr in bp.call_map.values()):
                continue
            frames=[fr for fr in bp.call_map.values() if fr.callee==fn.function]
            def safe_frame(fr):
                if fr.caller!=module.entry:
                    return False
                sub=lambda es:resolver.instantiate(fr.caller,module.node_map[fr.call],es)
                ax,bx=map(sub,(aa,bb))
                w=next(e for e in ax if e.effect.physical_mode==Mode.WRITE)
                return (_only_edge(ax,bx,w.buffer) and clean_epoch(w,(sub(access(cid)) for cid in rest)))
            if not frames or not all(map(safe_frame,frames)):
                continue
            shift=election.redundant[0][2]
            proof=dict(hierarchy=[y,x], shift=shift, owners=[x*((shift+i)%y)+i for i in range(x)],
                       handoff_bytes=bridge.nbytes, frames=[fr.call for fr in frames])
            events=[pa['entry_events'][0],dict(kind='barrier',scope='block'),pb['entry_events'][0]]
            p={**pb,'render_calls':[ca,cb],'entry_events':events, KEY:proof}
            l={**lb,'grid':[x,1,1],'logical_symbol':b.symbol,KEY:proof,
               'metax_rematerialized_programs':[a.symbol,b.symbol], 'calls':[*la['calls'],*lb['calls']]}
            result[(a.symbol,b.symbol)]=(p,l)
    if not result:
        raise CodegenError('No proved compact ordinary region in the typed program.')
    return result
