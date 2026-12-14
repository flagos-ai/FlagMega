# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Proof-directed rematerialization of two redundant Main PLE copies."""
from flagmega.errors import CodegenError


def require(ok, why):
    if not ok:
        raise CodegenError('NextN PLE: '+why)


def shape(x, dims, strides, *, storage='canonical_global'):
    return (tuple(x['logical_shape']),tuple(x['scalar_storage_strides']),x['scalar_dtype'],x['storage_kind']) == (dims,strides,'float32',storage) and not x.get('view_byte_offset') and not x.get('pool_scope_stride_bytes')


def local_program(p, sig):
    return (p['owning_function']=='main' and len(p['signature_arguments'])==1
            and all(e.get('arguments')==p['signature_arguments'][0] for e in p['entry_events'] if e.get('kind')!='barrier')
            and not any(p.get(k) for k in ('device_functions','pipeline_schedule','scoped_entry_arguments','distributed_entry'))
            and all(e.get('trace_site') is None for e in p['entry_events']))


def project(d, launches, defs, launch_spans, overlap, Mode):
    report=[]
    for pname, cnames, kind in [('n250.vectorized.pack0',('n250.vectorized.compute',),'broadcast'),
                               ('n271.vectorized.pack1.propagated.pack',('n271.vectorized.compute','n272.vectorized.compute'),'concat')]:
        indexes=[i for i,(a,b) in enumerate(zip(launches,launches[1:])) if a['calls']==[pname] and tuple(b['calls'])==cnames]
        require(len(indexes)==1, f'expected one adjacent pair for {pname}')
        i=indexes[0]; a,b=launches[i:i+2]; p,q=(defs[l['entry_symbol']] for l in (a,b))
        require(all(l['grid']==[32,1,1] and l['num_warps']==4 and l['invocation_kind']=='program' and not l['call_path'] and not l['requires_grid_wide_sync'] and not l.get('kernel_phase') for l in (a,b)),f'launch ABI for {pname}')
        require(a['argument_bindings']==b['argument_bindings'] and a['dynamic_argument_indices']==b['dynamic_argument_indices'] and local_program(p,'workspace') and local_program(q,'workspace'),f'workspace ABI for {pname}')
        ca,=p['render_calls']; cb,*rest=q['render_calls']; require((ca['family'],cb['family'])==('broadcast_to' if kind=='broadcast' else 'concat','elementwise') and ca['signature']==cb['signature']=='workspace' and cb['tile']==128 and cb['local_capacity']==768,f'leaf ABI for {pname}')
        role='lhs' if kind=='broadcast' else 'rhs'
        require(cb['variant']==('mul' if kind=='broadcast' else 'add') and cb[role]==ca['result'] and not cb.get('fusion_lines'),f'copy reader for {pname}')
        args=[next(iter(x['buffers']))['abi'] for x in ca['inputs']]; dst=ca['outputs'][0]['buffers'][0]['abi']; src=next(x['buffers'][0]['abi'] for x in cb['inputs'] if x['formal']==role)
        producer_ptrs=[ca['source']] if kind=='broadcast' else [x['source'] for x in ca['entries']]
        require(shape(src,(3,4,512),(8192,2048,4)) and src['physical_buffer']==dst['physical_buffer'],f'contiguous copy view for {pname}')
        if kind=='broadcast':
            require(not rest and len(args)==1 and shape(args[0],(3,4,1),(4,1,1)) and shape(dst,(3,4,512),(8192,2048,4)), 'broadcast geometry')
        else:
            require(len(rest)==1 and len(args)==3 and all(shape(x,(2048,),(4,)) for x in args) and shape(dst,(6144,),(4,)) and ca['semantic_attrs']['axis']==0 and all(x['capacity']==8192 for x in ca['entries']), 'three-row concat geometry')
        aa,ap=launch_spans(a); bb,bp=launch_spans(b); require(aa and bb and ap and bp,f'missing pure access contract for {pname}')
        writes=[x for x in aa if x.effect.physical_mode & Mode.WRITE]; reads=[x for x in aa if x.effect.physical_mode & Mode.READ];
        require(len(writes)==1 and len(reads)==len(args) and all(x.effect.physical_mode==Mode.READ for x in reads),f'copy memory effects for {pname}')
        w=writes[0]; conflict=[x for x in bb if overlap(x,w)]; require(conflict and all(x.effect.physical_mode==Mode.READ and x.offset>=w.offset and x.offset+x.nbytes<=w.offset+w.nbytes for x in conflict), f'copy extent for {pname}')
        require(not any(overlap(x,y) for x in reads for y in bb if y.effect.physical_mode & Mode.WRITE),f'input/epilogue write overlap for {pname}')
        # A physical slot may be reused, but no other launch may read the
        # erased logical storage id, including its typed views.
        for l in launches[:i]+launches[i+2:]:
            candidates=(buf['abi'] for call in defs[l['entry_symbol']]['render_calls'] for port in call.get('inputs',()) for buf in port['buffers'])
            require(not any(v.get('physical_buffer')==dst['physical_buffer'] for v in candidates),f'escaping typed reader for {pname}: {l["calls"]}')
        name='flagmega_ple_fold_'+kind
        cq={**cb,'metax_nextn_projection_schedule_ple_copy':[kind,*producer_ptrs]}
        new={**q,'symbol':name,'render_calls':[cq,*rest]}; d['programs'].append(new); defs[name]=new
        launches[i:i+2]=[{**b,'entry_symbol':name,'calls':a['calls']+b['calls'],'metax_nextn_projection_schedule_copy_fold':{'kind':kind,'typed_physical_input':src['physical_buffer'],'logical_phases':[pname,*cnames]}}]
        report.append(name)
    require(len(report)==2,'fold inventory')
