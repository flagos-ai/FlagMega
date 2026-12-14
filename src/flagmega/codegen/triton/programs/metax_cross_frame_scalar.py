# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rematerialize only an adjacent, physically matched cross-frame statistic."""
from math import prod
from flagmega.errors import CodegenError
from flagmega.ir import verify_buffer_plan, MemoryAccessMode as M, kernel_dispatch_of
from flagmega.ir.program_execution import CallInvocation, ProgramInvocation, verify_program_execution
from flagmega.passes.tir.bufferize.synchronization import CallAccessResolver, _node_accesses
from flagmega.codegen.triton.abi.function_pool_abi import CALL_RECORD, OFFSET_TABLE, pool_parameter

FLAG = 'metax_cross_frame_scalar'
KEY = 'metax_cross_frame_scalar_envelope'


def span(a):
    return a.physical_id, a.offset, a.nbytes


def hits(a,b):
    return a.physical_id==b.physical_id and max(a.offset,b.offset)<min(a.offset+a.nbytes,b.offset+b.nbytes)


def safe_access(accesses):
    return all(x.effect.physical_mode in (M.READ,M.WRITE) and not x.is_reference and x.nbytes>0
               and x.sharing_scope.value=='chip' and not x.owner_stride_bytes and x.effect.kind.value=='direct'
               and not x.effect.field_effects for x in accesses)


def project(builder, descriptor):
    m=builder.module
    if FLAG not in m.metadata:
        return
    if m.metadata[FLAG] is not True or m.metadata.get('metax_compact_ordinary_regions') is not True or (
            descriptor['platform'],descriptor['target_architecture'],m.metadata.get('target'),m.metadata.get('floating_point_contract')) != ('metax','c550','metax-c550','strict'):
        raise CodegenError('Cross-frame scalar requires opted-in strict C550 compact regions.')
    execution=verify_program_execution(m)
    fns={f.function:f.steps for f in execution.functions}
    bp=verify_buffer_plan(m); rs=CallAccessResolver(m,bp,_node_accesses)
    progs={p['symbol']:p for p in builder.programs}
    offsets,=descriptor['function_offset_tables']; values=offsets['values']
    root=descriptor['signature_arguments']; workspace=root.index('workspace'); table=root.index(OFFSET_TABLE)
    def local(fn, c):
        return rs.accesses(fn,m.node_map[c['call']],dict(bp.function_map[fn].values))
    def inst(fr, a):
        return rs.instantiate(fr.caller,m.node_map[fr.call],a)
    def row_records(row,fr,p):
        return dict(zip(p['signature_arguments'],row['argument_bindings'],strict=True))
    roots=fns[m.entry]; adj={(a.call,b.call) for a,b in zip(roots,roots[1:]) if isinstance(a,CallInvocation) and isinstance(b,CallInvocation)}
    selected=[]
    for i,(a,b) in enumerate(zip(builder.launches,builder.launches[1:])):
        if ('metax_compact_ordinary_region' not in b or len(a['call_path'])!=1 or len(b['call_path'])!=1
                or (a['call_path'][0],b['call_path'][0]) not in adj):
            continue
        pa,pb=progs[a['entry_symbol']],progs[b['entry_symbol']]
        fa,fb=(bp.call_map[r['call_path'][0]] for r in (a,b))
        if fa.callee!=fb.callee or any(p.get('scoped_entry_arguments') or p.get('device_functions') or p.get('pipeline_schedule') for p in (pa,pb)):
            continue
        steps=fns[fa.callee]
        if (not all(isinstance(s,ProgramInvocation) for s in steps) or steps[-1].symbol!=a['entry_symbol']
                or steps[0].symbol!=b['metax_rematerialized_programs'][0]
                or len(pa['render_calls'])!=1 or len(pb['render_calls'])!=2
                or a.get('requires_grid_wide_sync') or a.get('kernel_phase')):
            continue
        stat,=pa['render_calls']; copy, consumer=pb['render_calls']
        if (stat.get('implementation')!='tir.norm_stats.local' or stat.get('use_mean') is not False
                or stat.get('outer_capacity')!=1 or stat.get('norm_stats_reduction_algorithm')!='tree'
                or stat.get('ordered_tree') or stat.get('norm_stats_reduction_layout')!='default'
                or stat.get('writer_active')!='(shard_y == 0) & (shard_x == 0)'
                or stat.get('participation_active')!=stat.get('writer_active')
                or not any(e.get('participation_active')==stat['writer_active'] and not e.get('barrier_before') for e in pa['entry_events'])
                or consumer.get('use_mean') is not False or 'stats_square_sum_offset' not in consumer):
            continue
        n=m.node_map[stat['call']]; d=kernel_dispatch_of(m.kernel_callable_map[n.attrs['callee']]);
        if n.effect.kind.value!='pure' or d.effect_kind!='pure' or d.effect_resource is not None or d.workspaces or d.inplace_alias_candidates:
            continue
        base, acopy, acon=(local(fa.callee,c) for c in (stat,copy,consumer))
        if len(base)!=2 or not safe_access((*base,*acopy,*acon)):
            continue
        if tuple(x.effect.physical_mode for x in base)!=(M.READ,M.WRITE) or base[1].nbytes!=4 or base[0].nbytes>8192:
            continue
        def abis(c,side):return [v['abi'] for arg in c[side] for v in arg.get('buffers',())]
        st=abis(stat,'inputs')+abis(stat,'outputs'); cs=[v['abi'] for x in consumer['inputs'] if x['formal']=='stats' for v in x['buffers']]
        if len(st)!=2 or len(cs)!=1 or any(x['storage_kind']!='canonical_global' or x.get('view_byte_offset') is not None
                or x.get('pool_scope_stride_bytes') or not x.get('distributed_type') or x['distributed_type'].get('exclusive') is not None
                or x['distributed_type'].get('partial') is not None or any(y['kind']!='broadcast' for y in x['distributed_type']['axis_policies'])
                for x in (*st,*cs)):
            continue
        # Read-only full-span return reinterpretation may erase distribution,
        # never bytes/order. Scalar bindings themselves must not alias.
        hidden=bp.buffer_map[st[0]['buffer']]; alias=hidden.alias
        if alias is not None:
            parent=bp.buffer_map[alias.source]
            if (alias.kind.value!='view' or hidden.mem_span!=parent.mem_span or hidden.dtype!=parent.dtype
                    or hidden.shape!=parent.shape or hidden.strides!=parent.strides or parent.alias is not None):
                continue
        if any(bp.buffer_map[x['buffer']].alias is not None for x in (st[1],cs[0])) or not scalar_publication(st[1],cs[0]):
            continue
        src,pub=inst(fa,base); aa,bb=(inst(fb,x) for x in (acopy,acon)); merged=(*aa,*bb)
        if any(e.physical_id!='workspace:@'+m.entry or bp.buffer_map[e.buffer].alias is not None for e in (src,pub)) or hits(src,pub):
            continue
        if len([e for e in aa if span(e)==span(src) and e.effect.physical_mode==M.READ])!=1 or len([e for e in bb if span(e)==span(pub) and e.effect.physical_mode==M.READ])!=1:
            continue
        if any(hits(e,src) and e.effect.physical_mode&M.WRITE for e in merged) or any(hits(e,pub) and (span(e)!=span(pub) or e.effect.physical_mode!=M.READ) for e in merged):
            continue
        if list(b['grid'])!=[len(b['metax_compact_ordinary_region']['owners']),1,1] or a['num_warps']!=b['num_warps']:
            continue
        # Resolve the two pointers from current function ABI entries; no guessed
        # previous-layer stride, names, or extra scalar slot.
        abi=builder.definitions[fb.callee]['function_pool_abi']; bd=abi['bindings'];
        names=[next(x for x in merged if span(x)==span(t)).buffer for t in (src,pub)]
        formal=[]
        for target in names:
            fs=[x for x,y in fb.arguments if y==target]
            if len(fs)!=1:break
            formal.append(fs[0])
        if len(formal)!=2:
            continue
        # function_pool ABI keys are typed runtime parameter names, resolved
        # from the recorded call edges; validate the scalar columns explicitly.
        lookup={item['formal']: item for item in bd}
        abi_bindings=builder.bindings[fb.callee]['arguments']
        arg_names={x['buffer']:x['name'] for x in abi_bindings}
        try: h,k=(lookup[arg_names[x]] for x in formal)
        except KeyError: continue
        args=row_records(b,fb,pb); rid=args[CALL_RECORD]
        if (rid['kind']!='immediate' or args[OFFSET_TABLE]!={'kind':'argument','source':table}
                or args[pool_parameter('workspace')]!={'kind':'argument','source':workspace}):
            continue
        hs,ks=(v.get('record_column') for v in (h,k)); r=rid['value']
        if not table_matches(values, abi['record_width'], r, (hs,ks), (src.offset,pub.offset)):
            continue
        if h.get('storage')!='workspace' or k.get('storage')!='workspace':
            continue
        if any(v.get('byte_offset') or v.get('record_affine') or v.get('row_stride_bytes')
               or v.get('scalar_dtype')!='float32' for v in (h,k)):
            continue
        if len([e for e in merged if hits(e,pub)])!=1:
            continue
        selected.append((i,pa,pb,stat,hs,ks,src.offset,pub.offset))
    if not selected:
        raise CodegenError('No proved cross-frame scalar rematerialization.')
    _apply(builder, selected)


def scalar_publication(src, consumer):
    # No physical owner identity escapes: a single canonical replicated value
    # in one chip, not a per-owner slot, and every live load was identified.
    def eligible(x):
        t=x['distributed_type'];p=t['placement']
        return (x['scalar_dtype']=='float32' and x['scalar_lane_count']==1
                and prod(x['logical_shape'])==1 and x['storage_kind']=='canonical_global'
                and x['coordinate_space']=='canonical_global' and x['memory_sharing_scope']=='chip'
                and t['partial'] is None and t['exclusive'] is None
                and p['hierarchy_levels']=='b'*len(p['hierarchy'])
                and all(v['kind']=='broadcast' for v in t['axis_policies']))
    return eligible(src) and eligible(consumer) and src['distributed_type']==consumer['distributed_type']


def table_matches(values, width, record, columns, expected):
    return (type(record) is int and record >= 0
            and all(type(c) is int and 0 <= c < width and record+c < len(values) for c in columns)
            and tuple(values[record+c] for c in columns) == expected)


def _apply(builder, selected):
    if any(x[1] != selected[0][1] or x[2] != selected[0][2] or x[3] != selected[0][3] for x in selected):
        raise CodegenError('Cross-frame scalar cannot share different producer or consumer semantics.')
    columns={(x[4],x[5]) for x in selected}
    syms={x[2]['symbol'] for x in selected}
    if len(columns)!=1 or len(syms)!=1:
        raise CodegenError('Cross-frame scalar requires one proved consumer signature and column pair.')
    hs,ks=columns.pop(); old=syms.pop()
    pa,pb,stat=selected[0][1:4]; new=builder.fresh_symbol('_fm_cross_frame_scalar_')
    stat={**stat,'symbol':stat['symbol']+'_cross_frame','metax_cross_frame_scalar':True,
          'writer_active':'(tl.program_id(0) == 0)'}
    copy,norm=pb['render_calls'];norm={**norm,'metax_cross_frame_scalar':True,'signature':norm['signature']+', _fm_scalar'}
    call=f"{stat['symbol']}(({pool_parameter('workspace')}.to(tl.pointer_type(tl.uint8)) + tl.load({OFFSET_TABLE} + {CALL_RECORD} + {hs})).to(tl.pointer_type(tl.float32)), ({pool_parameter('workspace')}.to(tl.pointer_type(tl.uint8)) + tl.load({OFFSET_TABLE} + {CALL_RECORD} + {ks})).to(tl.pointer_type(tl.float32)))"
    events=[dict(kind='metax_local_scalar',expression=call),*pb['entry_events'][:-1],
            {**pb['entry_events'][-1],'arguments':pb['entry_events'][-1]['arguments']+', _fm_scalar'}]
    builder.programs.append({**pb,'symbol':new,'render_calls':[stat,copy,norm],'entry_events':events})
    launches=list(builder.launches)
    for i,_,_,_,_,_,ho,so in reversed(selected):
        a,b=launches[i:i+2];launches[i:i+2]=[{**b,'entry_symbol':new,'logical_symbol':b.get('logical_symbol',old),
                                      KEY:dict(previous_path=a['call_path'],previous_symbol=a['entry_symbol'],
                                               hidden_byte=ho,scalar_byte=so)}]
    builder.launches=launches


def fold_envelopes(module, instances, rows):
    proof={tuple(r['call_path']):r[KEY] for r in rows if KEY in r}
    if not proof:
        return instances
    if module.metadata.get(FLAG) is not True:
        raise CodegenError('Cross-frame scalar envelope lacks terminal opt-in.')
    out=[]
    for fn,path,envelope in instances:
        p=proof.get(path)
        if p is not None and len(envelope)==2 and all(isinstance(x,str) for x in envelope):
            if not out or out[-1][1]!=tuple(p['previous_path']) or out[-1][2]!=(p['previous_symbol'],):
                raise CodegenError('Cross-frame scalar moved a nonadjacent effect.')
            of,op,oe=out.pop()
            envelope=((of,op,oe[0]),*envelope)
            del proof[path]
        out.append((fn,path,envelope))
    if proof:
        raise CodegenError('Cross-frame scalar rebind does not cover the typed schedule.')
    return out
