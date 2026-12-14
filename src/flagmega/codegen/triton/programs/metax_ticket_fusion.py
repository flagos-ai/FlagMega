"""C550 last-arrival fusion over verified disjoint launch frames."""
from flagmega.errors import CodegenError
from flagmega.ir.metax_ticket_layout import (
    BANK_WORDS, GDN_CONV, GDN_HEAD, MOE_EXPERT, MOE_ROUTER, MOE_SHARED, bounds, validate_layout,
)


def project_b2(descriptor, module):
    if (module.metadata.get('speculative_decode_phase'), module.metadata.get('speculative_draft_steps')) != ('round', 2):
        return
    validate_layout()
    args = descriptor['runtime_binding']['arguments']
    ticket = [i for i, arg in enumerate(args) if arg['buffer'] == 'hc_tickets']
    if len(ticket) != 1:
        raise CodegenError('B2 needs the typed runtime-owned ticket bank.')
    from flagmega.ir import verify_buffer_plan
    state = verify_buffer_plan(module).buffer_map['hc_tickets']
    if state.dtype.value != 'int32' or state.shape != (BANK_WORDS,):
        raise CodegenError('Ticket bank mismatch: expected 256 i32 words.')
    kernels = descriptor['kernels']
    defs = {p['symbol']: p for p in descriptor['programs']}
    merged = {}
    out = []
    matched = set()
    i = 0
    while i < len(kernels):
        p = kernels[i]
        q = kernels[i + 1] if i + 1 < len(kernels) else None
        if not (q and p['grid'] == [283,1,1] and q['grid'] == [65,1,1] and p['call_path'] == q['call_path']
                and len(p['call_path']) == 1 and p['call_path'][0].endswith('_ffn')
                and tuple(p['calls']) == ('n194','n199','n198') and tuple(q['calls']) == ('n200','n195','n196')):
            out.append(p)
            i += 1
            continue
        w, v = (defs[k['entry_symbol']] for k in (p,q))
        if (p['argument_bindings'] != q['argument_bindings'] or p['dynamic_argument_indices'] != q['dynamic_argument_indices']
                or p['num_warps'] != 4 or q['num_warps'] != 4
                or (p.get('num_stages',1), q.get('num_stages',1)) != (1,1)
                or w['typed_signature_arguments'] != v['typed_signature_arguments']):
            raise CodegenError('B2 consumers have different verified call ABI or geometry.')
        ab = w['entry_events']; cd = v['entry_events']
        interval = lambda seq: [(e['cta_begin'],e['cta_end']) for e in seq]
        if interval(ab) != [(0,24),(24,280),(280,283)] or interval(cd) != [(0,1),(1,65)] or not cd[0].get('symbol'):
            raise CodegenError('B2 requires exact physical ownership, expected router singleton.')
        key = p['entry_symbol'], q['entry_symbol']
        if key not in merged:
            name = f'flagmega_moe_prepare_last_arrival_{len(merged)}'
            merged[key] = name
            arg = '_ticket_last_arrival_tickets'
            signature = [*w['typed_signature_arguments'], arg]
            fns = [*({**c,'metax_nextn_router_pair':True} if c['call']=='n199' else c for c in w['render_calls']), *({**c, 'metax_grouped_moe_volatile_router': True} if c['family']=='decode_router_batch' else c for c in v['render_calls'])]
            handoff = {'counter':arg, 'offset': MOE_ROUTER.start, 'mask':255, 'consumer':cd[0]}
            descriptor['programs'].append({**w,'symbol':name,'render_calls':fns,
                'entry_events':[ab[0],{**ab[1], 'last_arrival':handoff},ab[2],{**cd[1],'cta_begin':283,'cta_end':347}],
                'signature_arguments':[*w['signature_arguments'],arg], 'typed_signature_arguments':signature,
                'signature':',\n    '.join(signature)})
        matched.add(p['call_path'][0])
        name = merged[key]
        out.append({**{k:v for k,v in p.items() if k != 'metax_independent_launch_proof'},
            'grid':[347,1,1], 'entry_symbol':name, 'calls':[*p['calls'],*q['calls']],
            'argument_bindings':[*p['argument_bindings'],dict(kind='pointer',source=ticket[0],byte_offset=0,dtype='int32',scope_stride_bytes=0)],
            'stateful_last_arrival':dict(ticket_range=bounds(MOE_ROUTER),participants=256,producer='n199',consumer='n200', no_spin=True,
                                        cta_intervals=[[0,24],[24,280],[280,283],[283,347]])})
        i += 2
    if matched != {f'verify_layer_{i}_ffn' for i in range(1,40)}:
        raise CodegenError(f'B2 expected all 39 comparable FFN wrappers, got {len(matched)}.')
    descriptor['kernels'] = out
    if module.metadata.get('metax_grouped_moe_router_tickets') is True:
        project_g1(descriptor, module.metadata.get('metax_grouped_moe_g1_fusion') is True, module.metadata.get('metax_gdn_qkv_conv_fusion') is True,
                   module.metadata.get('metax_grouped_moe_g1_stream', False))
    if module.metadata.get('metax_grouped_moe_q48_fusion') is True:
        project_q48(descriptor,module,ticket[0])
    if module.metadata.get('metax_grouped_moe_q48'):
        project_grouped_moe_q48(descriptor, module.metadata['metax_grouped_moe_q48'], ticket[0])
    if module.metadata.get('metax_nextn_router_topk') is True:
        project_moe_schedule_topk(descriptor)
    if module.metadata.get('metax_moe_down_nw2') is True:
        project_nw2(descriptor)
    if module.metadata.get('metax_nextn_moe_pair') is True:
        project_draft_q5(descriptor)
    if module.metadata.get('metax_gdn_qkv_conv_fusion') is True:
        project_conv(descriptor, module)
    if module.metadata.get('metax_hc_up_nw8') is True:
        project_hcup_nw8(descriptor, module.metadata.get('metax_gdn_qkv_conv_fusion') is True)

    if module.metadata.get('metax_grouped_moe_inline_iq4') is True:
        project_inline(descriptor, module)




def project_g1(descriptor, fused_router=False, dense=False, stream=False):
    """Project exact standalone MoE frames, and exact dense GDN only with bank256 ABI."""
    if type(stream) is not bool or (stream and not (fused_router and dense)):
        raise CodegenError('G1 streaming requires the exact paged GDN ring contract.')
    eligible = {('n302','n305')} | ({('n174','n177')} if dense else set())
    defs = {p['symbol']:p for p in descriptor['programs']}
    kernels = descriptor['kernels']; merged = {}; out = []; count = 0; i = 0
    while i < len(kernels):
        p = kernels[i]; q = kernels[i+1] if i+1 < len(kernels) else None
        if not (q and p['grid']==[256,1,1] and q['grid']==[96,1,1]
                and p['call_path']==q['call_path'] and (*p['calls'], *q['calls']) in eligible):
            out.append(p); i+=1; continue
        w,v = defs[p['entry_symbol']],defs[q['entry_symbol']]
        if p['argument_bindings']!=q['argument_bindings'] or w['signature_arguments']!=v['signature_arguments']:
            raise CodegenError('G1 call signatures differ.')
        d,g = w['render_calls'][0],v['render_calls'][0]; a,b = d['leaf'],g['leaf']
        if (d['family'],g['family'])!=('decode_delta_recurrence_ring_batch','decode_gdn_gated_rms_prepare_batch') or (a['rows'],b['rows'],a['heads_v'],b['heads'],b['width'],b['compact_q8_elements'])!=(3,3,32,32,128,4096) or not a.get('head_half_rows'):
            raise CodegenError('G1 geometry lacks an exact ticket handoff contract.')
        t, = [x for x in w['signature_arguments'] if x.endswith('_hc_tickets')]
        key = p['entry_symbol'],q['entry_symbol']
        if key not in merged:
            name = 'flagmega_gdn_last_arrival_'+str(len(merged)); merged[key]=name
            ev, = w['entry_events']; e2,=v['entry_events']
            h=dict(counter=t,offset=GDN_HEAD.start,mask=7,head_shards=8,consumer=e2)
            tune = {'metax_grouped_moe_g1_stream': True} if stream and p['calls'] == ['n302'] else {}
            descriptor['programs'].append({**w,'symbol':name,'num_warps':4,
              'render_calls':[{**d,'metax_grouped_moe_g1_fusion':fused_router,**tune},{**g,'metax_grouped_moe_router_tickets':True,'metax_grouped_moe_g1_fusion':fused_router,**tune}],
              'entry_events':[{**ev,'cta_begin':0,'cta_end':256,'last_arrival':h}]})
        out.append({**p,'entry_symbol':merged[key],'calls':[*p['calls'],*q['calls']],'num_stages':1,
            'stateful_last_arrival':dict(ticket_range=bounds(GDN_HEAD),participants=8,groups=32,producer=p['calls'][0],consumer=q['calls'][0],no_spin=True)})
        i+=2;count+=1
    if count!=(30 if dense else 28):raise CodegenError(f'G1 exact frame count mismatch: {count}.')
    descriptor['kernels']=out


def project_inline(descriptor, module):
    """Internalize the two FP32 projections only at their single typed reader."""
    nodes = module.node_map
    for producer in ('n205','n206'):
        if [n.id for n in module.nodes if producer in n.inputs] != ['n207'] or any(producer in f.outputs for f in module.functions):
            raise CodegenError('IQ4 gate/up has an escaping consumer.')
    if tuple(nodes['n207'].inputs) != ('n205','n206'):
        raise CodegenError('IQ4 paired writeback / quant ABI changed.')
    defs = {p['symbol']: p for p in descriptor['programs']}
    marked = {}; active = set(); consumes = set()
    for launch in descriptor['kernels']:
        path = launch['call_path']
        if len(path) != 1 or not path[0].startswith('verify_layer_') or not path[0].endswith('_ffn') or path[0]=='verify_layer_0_ffn':
            continue
        if launch['calls']==['n205','n206'] and launch['grid']==[384,1,1] and launch['num_warps']==4:
            active.add(path[0]); marked.setdefault(launch['entry_symbol'],('n205','metax_grouped_moe_inline_iq4'))
        if 'n207' in launch['calls'] and launch['grid']==[60,1,1] and launch['num_warps']==1:
            consumes.add(path[0]);marked.setdefault(launch['entry_symbol'],('n207','metax_grouped_moe_quant_only'))
    if len(active)!=39 or active!=consumes or len(marked)!=2:
        raise CodegenError('Inline IQ4 expects 39 exact paired-M3 wrappers and one 60-CTA consumer.')
    for symbol,(call,flag) in marked.items():
        spec=defs[symbol]; count=0; calls=[]
        for c in spec['render_calls']:
            if c['call']==call:
                if flag=='metax_grouped_moe_inline_iq4' and not (c.get('metax_grouped_moe_iq4_thin') and c.get('metax_soa_panel16') and c.get('second_routed')):
                    raise CodegenError('Inline activation requires the sealed paired IQ4 variant.')
                c={**c,flag:True}; count+=1
            calls.append(c)
        spec['render_calls']=calls
        if count!=1:raise CodegenError('Expected a single selected typed operand writer/reader.')


def project_q48(descriptor, module, ticket_source):
    """Build the tested asymmetric FFN packet over exact bound call frames."""
    import json, re
    nodes = module.node_map
    for val, reader in (('n195','n204'),('n196','n204'),('n205','n207'),('n206','n207')):
        if [n.id for n in module.nodes if val in n.inputs] != [reader] or any(val in f.outputs for f in module.functions):
            raise CodegenError('Q48 float intermediate escaped the matched consumer.')
    defs = {p['symbol']:p for p in descriptor['programs']}; launches=descriptor['kernels']; out=[]; names={}; affected=set()
    def add(p):
        if p['symbol'] not in defs:
            descriptor['programs'].append(p); defs[p['symbol']]=p
        return p['symbol']
    def split_sources(base, extra, spec, source):
        # Recover operand identities from equal full physical bindings, never cached offsets.
        key=lambda d:json.dumps(d,sort_keys=True)
        bmap={key(b):n for b,n in zip(base['argument_bindings'],spec['signature_arguments'],strict=True)}
        return dict(zip(source['signature_arguments'],[bmap[key(x)] for x in extra['argument_bindings']],strict=True))
    def replace_arguments(e, remap):
        return {**e,'arguments':re.sub(r'\b[A-Za-z_]\w*\b',lambda m:remap.get(m.group(),m.group()),e['arguments'])}
    i=0
    while i<len(launches):
        v=launches[i]; path=v['call_path']
        if not (len(path)==1 and path[0].startswith('verify_layer_') and path[0].endswith('_ffn') and v['grid'][0] in (331,347)):
            out.append(v);i+=1;continue
        layer0=path==['verify_layer_0_ffn']; ix=2 if layer0 else 1
        if i+ix+1>=len(launches):raise CodegenError('Missing Q48 routed successors.')
        r,q=launches[i+ix:i+ix+2]; t=launches[i+1] if layer0 else None
        if not (r['call_path']==q['call_path']==path and r['calls']==(['n205','n206','n232'] if layer0 else ['n205','n206']) and r['grid'][0]==(408 if layer0 else 384) and q['calls']==['n207','n204'] and q['grid']==[60,1,1] and q['num_warps']==1):
            raise CodegenError('Q48 adjacent per-layer producer/consumer geometry mismatch.')
        sp,rs,qs=(defs[x['entry_symbol']] for x in (v,r,q)); e0,e1=qs['entry_events'];
        if [(x['cta_begin'],x['cta_end']) for x in (e0,e1)]!=[(0,48),(48,60)]: raise CodegenError('Q48 exact source SwiGLU interval required.')
        em=split_sources(v,q,sp,qs); finish=replace_arguments(e1,em)
        quant_calls = [c for c in qs['render_calls'] if c['call']=='n207']; shared_calls=[c for c in qs['render_calls'] if c['call']=='n204']
        quant,=quant_calls; shared,=shared_calls
        if not (quant['leaf'].get('compact_q8k_ieee') and shared['leaf'].get('q8_tile128_single_wave')):raise CodegenError('Q48 changed numerical ABI.')
        ev=list(sp['entry_events']); sc=list(sp['render_calls']); binding=list(v['argument_bindings']); name=sp['symbol']+'_q48'; sig=list(sp['typed_signature_arguments']); sn=list(sp['signature_arguments'])
        if layer0:
            if t['call_path']!=path or t['calls']!=['n200','n195','n196'] or t['grid']!=[65,1,1]:raise CodegenError('Layer-0 TopK/PLE siblings not proven.')
            top=defs[t['entry_symbol']]; u,z=top['entry_events']; mp=split_sources(v,t,sp,top); u=replace_arguments(u,mp); z=replace_arguments(z,mp)
            tick='_q48_tickets'; bn=dict(kind='pointer',source=ticket_source,byte_offset=0,dtype='int32',scope_stride_bytes=0); sig.append(tick); sn.append(tick); binding.append(bn)
            ev[1]={**ev[1], 'last_arrival':{'counter':tick,'offset': MOE_ROUTER.start,'mask':255,'consumer':u}}
            ev=[*ev[:3],{**z,'cta_begin':283,'cta_end':347},{**ev[3],'cta_begin':347,'cta_end':395}]
            sc += [{**a,'metax_grouped_moe_volatile_router':True} if a['family']=='decode_router_batch' else a for a in top['render_calls']]
        else:
            if len(ev)!=4 or ev[-1]['cta_begin']!=283 or ev[-1]['cta_end']!=347 or 'last_arrival' not in ev[1]:raise CodegenError('Expected certified B2 packet geometry.')
            tick=ev[1]['last_arrival']['counter']
        # Both projections publish before the last of four participants
        # consumes the 32 shared rows. Preserve the certified packet geometry.
        arrival = dict(counter=tick, offset=MOE_SHARED.start, mask=3,
                       counter_pid='(_fm_pid & 31) // 2', consumer_grid=16, consumer=finish)
        ev[3] = {**ev[3], 'last_arrival': arrival}
        sc += [{**shared,'metax_grouped_moe_shared_ticket': True}]
        spname=add({**sp,'symbol':name,'signature':',\n    '.join(sig),'signature_arguments':sn,'typed_signature_arguments':sig,'entry_events':ev,'render_calls':sc})
        pro_calls=[]
        for c in rs['render_calls']:
            if c['call']=='n205':
                if not (c.get('metax_soa_panel16') and c.get('metax_grouped_moe_iq4_thin')):raise CodegenError('Inline Q48 requires header-packed paired IQ4.')
                c = {**c, 'metax_grouped_moe_inline_iq4': True}
            pro_calls.append(c)
        rname=add({**rs,'symbol':rs['symbol']+'_q48','render_calls':pro_calls})
        qname=add({**qs,'symbol':qs['symbol']+'_q48','entry_events':[e0],'render_calls':[{**quant,'metax_grouped_moe_quant_only':True}]})
        maincalls=[*v['calls'],*(t['calls'] if layer0 else ()), 'n204']; out.extend(({**{k:a for k,a in v.items() if k!='metax_independent_launch_proof'},'entry_symbol':spname,'grid':[395 if layer0 else 347,1,1],'argument_bindings':binding,'calls':maincalls,'stateful_last_arrival':{'ticket_range': bounds(MOE_SHARED),'participants':4,'producer':'n195+n196','consumer':'n204','no_spin':True}}, {**r,'entry_symbol':rname}, {**{k:a for k,a in q.items() if k!='metax_independent_launch_proof'},'entry_symbol':qname,'grid':[48,1,1],'calls':['n207']}));affected.add(path[0]);i+=ix+2
    if affected!={f'verify_layer_{i}_ffn' for i in range(40)}:raise CodegenError(f'Q48 requires all 40 FFN layers, got {len(affected)}.')
    descriptor['kernels']=out


def project_moe_schedule_topk(descriptor):
    defs={p['symbol']:p for p in descriptor['programs']}
    hits=set()
    for k in descriptor['kernels']:
        ids=tuple(k['calls'])
        if ids not in {('n56','n51','n52'),('n127','n122','n123')}:
            continue
        p=defs[k['entry_symbol']]; c,*siblings=p['render_calls']
        if (k['call_path'] or k['grid']!=[65,1,1] or k['num_warps']!=4
                or c['family']!='decode_router_batch' or c['call']!=ids[0]
                or [(e['cta_begin'],e['cta_end']) for e in p['entry_events']]!=[(0,1),(1,33),(33,65)]):
            raise CodegenError('Draft TopK requires the exact 65-CTA standalone wrapper.')
        p['render_calls']=[{**c,'metax_nextn_router_topk':True},*siblings]
        hits.add(ids[0])
    if hits!={'n56','n127'}: raise CodegenError('Missing exact draft TopK launch.')


def project_grouped_moe_q48(descriptor, variant, ticket_source):
    import ast
    if variant not in ('12div','ticket'):
        raise CodegenError('Unknown Grouped MoE Q48 mode.')
    defs={p['symbol']:p for p in descriptor['programs']}; out=[]; names={}; seen=set()
    old=descriptor['kernels']; i=0
    while i<len(old):
        k=old[i]
        if (k['calls'] not in (['n205','n206'],['n205','n206','n232']) or len(k['call_path'])!=1
                or not k['call_path'][0].endswith('_ffn')):
            out.append(k); i+=1; continue
        q=old[i+1]; p=defs[k['entry_symbol']]; qp=defs[q['entry_symbol']]; qc,=qp['render_calls']; qe,=qp['entry_events']
        l0=k['call_path']==['verify_layer_0_ffn']
        pc,*siblings=p['render_calls']; pe,*rest=p['entry_events']
        if (q['call_path']!=k['call_path'] or q['calls']!=['n207'] or q['grid']!=[48,1,1] or q['num_warps']!=1
                or k['grid']!=[408 if l0 else 384,1,1] or k['num_warps']!=4
                or pc['call']!='n205' or not pc.get('metax_grouped_moe_inline_iq4') or not pc.get('metax_soa_panel16')
                or not qc.get('metax_grouped_moe_quant_only') or qc['signature']!='workspace'
                or pc['operands']['result']!=qc['operands']['gate'] or bool(rest)!=l0):
            raise CodegenError('Grouped MoE requires exact adjacent grouped-p16 Q48 dataflow.')
        seen.add(k['call_path'][0]); qs=qp['symbol']; ps=p['symbol']
        if variant=='12div':
            if qs not in names:
                qp['entry_events']=[{**qe,'cta_end':12}]
                qp['render_calls']=[{**qc,'metax_grouped_moe_q48':'12div'}]; qp['num_warps']=4
                names[qs]=qs
            out += [k,{**q,'grid':[12,1,1],'num_warps':4,'num_stages':1,'metax_grouped_moe_q48':'12div'}]
        else:
            if ps not in names:
                # Reuse the producer's fully bound workspace view and its typed table operand.
                code='f('+pe['arguments']+')'; workspace=ast.get_source_segment(code,ast.parse(code,mode='eval').body.args[0])
                expert=pc['operands']['expert_table'].replace('workspace', '('+workspace+')')
                if 'workspace' not in pc['operands']['expert_table'] or not workspace:
                    raise CodegenError('Cannot bind the Grouped MoE table to the producer workspace.')
                tick='_grouped_moe_tickets'; signature=[*p['signature_arguments'],tick]; typed=[*p['typed_signature_arguments'],tick]
                h=dict(counter=tick,offset=MOE_EXPERT.start,mask=7,counter_pid='_fm_pid >> 3',consumer_grid=48,consumer={**qe,'arguments':workspace+', '+expert})
                name=ps+'_p16ticket'; names[ps]=name
                descriptor['programs'].append({**p,'symbol':name,'signature_arguments':signature,'typed_signature_arguments':typed,
                    'signature':',\n    '.join(typed),'render_calls':[pc,*siblings,{**qc,'metax_grouped_moe_q48':'ticket'}],
                    'entry_events':[{**pe,'cta_begin':0,'cta_end':384,'last_arrival':h},*rest]})
            binding=dict(kind='pointer',source=ticket_source,byte_offset=0,dtype='int32',scope_stride_bytes=0)
            out.append({**{f:v for f,v in k.items() if f!='metax_independent_launch_proof'},'entry_symbol':names[ps],
                        'calls':[*k['calls'],'n207'],'argument_bindings':[*k['argument_bindings'],binding],
                        'stateful_last_arrival':dict(ticket_range=bounds(MOE_EXPERT),participants=8,groups=48,producer='n205+n206',consumer='n207',no_spin=True)})
        i+=2
    if seen!={f'verify_layer_{i}_ffn' for i in range(40)}:
        raise CodegenError(f'Grouped MoE expected 40 FFN frames, got {len(seen)}.')
    descriptor['kernels']=out


def project_nw2(descriptor):
    defs={p['symbol']:p for p in descriptor['programs']}; seen=set(); count=0
    for launch in descriptor['kernels']:
        if not (launch['calls']==['n209','n208'] and launch['grid']==[896,1,1] and len(launch['call_path'])==1 and launch['call_path'][0].endswith('_ffn')):
            continue
        name=launch['entry_symbol']; prog=defs[name]; count+=1
        if name not in seen:
            a,b=prog['render_calls']; e0,e1=prog['entry_events'];
            if not (a['leaf']['encoding']=='Q4_K' and b['leaf']['encoding']=='Q8_0' and a.get('metax_soa_panel16') and b.get('metax_soa_panel16') and e0['cta_end']==768 and e1['cta_end']==896 and (a['leaf']['k'],b['leaf']['k'],a['leaf']['n'],b['leaf']['n'],a['leaf']['batch'],b['leaf']['batch'])==(512,512,2048,2048,3,3)):
                raise CodegenError('NW2 mixed down operands do not match.')
            prog['render_calls']=[{**a,'metax_moe_down_q4_nw2':True},{**b,'metax_moe_down_q8_shared_nw2':True}]
            prog['entry_events']=[{**e0,'cta_end':1536},{**e1,'cta_begin':1536,'cta_end':1664}]
            prog['num_warps']=2;seen.add(name)
        launch['num_warps']=2;launch['grid']=[1664,1,1]
        pr=launch['metax_independent_launch_proof'];launch['metax_independent_launch_proof']={**pr,'grids':[1536,128],'cta_intervals':[[0,1536],[1536,1664]]}
    if count!=40:raise CodegenError(f'Expected precise 40 NW2 down frames, got {count}.')


def project_draft_q5(descriptor):
    defs={x['symbol']:x for x in descriptor['programs']}; expected={('n60','n61'),('n131','n132'),('n64','n63'),('n135','n134')}; seen=set()
    for k in descriptor['kernels']:
        ids=tuple(k['calls'])
        if ids not in expected: continue
        p=defs[k['entry_symbol']]; a,b=p['render_calls']; u,v=p['entry_events']; gate=ids in {('n60','n61'),('n131','n132')}; z,w=a['leaf'],b['leaf']; desired=(2048,512) if gate else (512,2048)
        if (k['call_path'] or k['num_warps']!=4 or k['grid']!=([1024,1,1] if gate else [1152,1,1]) or
            a.get('metax_soa_panel16') or b.get('metax_soa_panel16') or any(x['encoding']!='Q5_K' or (x['k'],x['n'])!=desired or x.get('batch')!=1 for x in (z,w))):raise CodegenError('Unverified draft Q5 geometry')
        if gate:
            def weight_offset(c):
                w, = next(x['buffers'] for x in c['inputs'] if x['formal']=='weight')
                return w['abi']['pool_byte_offset']
            aw,bw=weight_offset(a),weight_offset(b)
            if bw-aw!=184549376 or a['operands']['ids']!=b['operands']['ids'] or a['operands']['x']!=b['operands']['x']:
                raise CodegenError('Unsealed gate+up Q5 contiguous projection layout.')
            fields=[{**a,'metax_nextn_moe_pair':'gate','metax_nextn_moe_pair_result':b['operands']['result'],'metax_nextn_weight_stride':bw-aw}]
            events=[{**u,'cta_end':512}]; grids=[512]
        else:
            fields=[{**a,'metax_nextn_moe_pair':'down'},{**b,'metax_nextn_moe_pair':'shared'}]
            events=[{**u,'cta_end':512},{**v,'cta_begin':512,'cta_end':640}]; grids=[512,128]
        p['render_calls']=fields; p['entry_events']=events
        k['grid']=[sum(grids),1,1]; k.pop('metax_independent_launch_proof',None)
        k['metax_nextn_q5_pair_contract']=dict(disjoint_ranges=[[x['cta_begin'],x['cta_end']] for x in events],parallel_projection=gate,logical_calls=list(ids))
        seen.add(ids)
    if seen!=expected:raise CodegenError('Four exact draft wrappers required.')


def project_hcup_nw8(descriptor, dense_dual=False):
    """Enable eight waves only for exact standalone standalone HC-Up shapes."""
    from collections import Counter
    defs = {p['symbol']: p for p in descriptor['programs']}
    expected = {'n190': 40, 'n291': 28, 'n163': 2}
    seen = Counter()
    programs = set()
    for k in descriptor['kernels']:
        if len(k['calls']) != 1 or k['calls'][0] not in expected or not k['call_path']:
            continue
        p = defs[k['entry_symbol']]
        calls = p['render_calls']
        if len(calls) != 1 or calls[0]['family'] != 'decode_hc_low_up_collapse_prepare_batch':
            continue
        c, = calls
        if (k['grid'] != [64, 1, 1] or k['num_warps'] != 4 or k.get('num_stages', 1) != 1
                or not c.get('metax_hc_up_panel16') or not c.get('metax_soa_panel16')
                or len(p['entry_events']) != 1 or 'metax_independent_launch_proof' in k
                or ('tickets' in c['operands']) != (k['calls'][0] == 'n291' or dense_dual and k['calls'][0] == 'n163')):
            raise CodegenError('Eight-wave HC Up requires the exact standalone verification HC-Up ABI.')
        seen[k['calls'][0]] += 1
        programs.add(p['symbol'])
        k['num_warps'] = 8
    if dict(seen) != expected or len(programs) != 3:
        raise CodegenError(f'Eight-wave HC Up HC-Up launch inventory mismatch: {seen}')
    for symbol in programs:
        p = defs[symbol]
        p['num_warps'] = 8
        p['render_calls'] = [{**p['render_calls'][0], 'metax_hc_up_nw8': True}]


def project_conv(descriptor,module):
    import ast
    from flagmega.ir import verify_buffer_plan
    bank = verify_buffer_plan(module).buffer_map['hc_tickets']
    ticket_sources = [i for i, a in enumerate(descriptor['runtime_binding']['arguments']) if a['buffer']=='hc_tickets']
    if (bank.shape, bank.dtype.value, bank.storage)!=( (BANK_WORDS,), 'int32', 'input') or len(ticket_sources)!=1:
        raise CodegenError('ConvNorm requires an exclusive external i32[256] parent bank.')
    mode = module.metadata.get('metax_nextn_q5_header', False)
    if type(mode) is not bool:
        raise CodegenError('Q5 header BYTEPERM requires a boolean opt-in')
    defs={p['symbol']:p for p in descriptor['programs']}; kernels=descriptor['kernels'];out=[]; seen={}; i=0; hits=0
    def split(txt):
        # Each existing event already carries fully checked TIR view expressions.
        e=ast.parse('probe('+txt+')',mode='eval').body
        return [ast.get_source_segment('probe('+txt+')',x) for x in e.args]
    while i<len(kernels):
        p=kernels[i]; q=kernels[i+1] if i+1<len(kernels) else None
        if not (q and len(p['calls'])==2 and len(q['calls'])==1 and p['call_path']==q['call_path'] and p['grid']==[388,1,1] and q['grid']==[192,1,1] and defs[q['entry_symbol']]['render_calls'][0]['family']=='decode_shift_conv_norm_ring_batch'):
            out.append(p);i+=1;continue
        w,v=defs[p['entry_symbol']],defs[q['entry_symbol']]; ca,ba=w['render_calls']; conv,=v['render_calls']; ea,eb=w['entry_events']; e2,=v['entry_events'];
        if (ca['leaf']['n'],ca['leaf']['k'],ca['leaf']['batch'])!=(12288,2048,3) or not ca.get('metax_soa_panel16') or not ca.get('metax_dense_q5_split2') or (conv['leaf']['width'],conv['leaf']['heads'],conv['leaf']['rows'],conv['leaf']['slots'])!=(8192,32,3,4) or conv['operands']['x']!=ca['operands']['result']:
            raise CodegenError('GDN QKV/Conv fusion requires matching Q5 panel ownership and exact live Conv operands.')
        readers=[x for x in module.nodes if ca['call'] in x.inputs]
        if len(readers)!=2 or conv['call'] not in {x.id for x in readers} or not any(
                x['call'] in {y.id for y in readers} and x['family']=='decode_gdn_gated_rms_prepare_batch'
                for d in defs.values() for x in d['render_calls']):
            raise CodegenError('Unverified live QKV reader.')
        ticket=[n for n in v['signature_arguments'] if n.endswith('_hc_tickets')];
        if len(ticket)!=1 or q['argument_bindings'][v['signature_arguments'].index(ticket[0])] != dict(kind='pointer',source=ticket_sources[0],byte_offset=0,dtype='int32',scope_stride_bytes=0):
            raise CodegenError('QKVConv ticket pointer must address the unshifted i32[256] bank.')
        a0,a1=split(ea['arguments']); b0,b1=split(eb['arguments']); wc,cw,state,layer,slot=split(e2['arguments']);
        # Compute remap by exact physical argument equality, not by textual offsets.
        import json,re
        def key(x):return json.dumps(x,sort_keys=True)
        bm={key(b):n for b,n in zip(q['argument_bindings'],v['signature_arguments'],strict=True)}
        mp={n:bm[key(b)] for b,n in zip(p['argument_bindings'],w['signature_arguments'],strict=True)}
        rename=lambda a:re.sub(r'[A-Za-z_]\w*',lambda m:mp.get(m.group(),m.group()),a)
        if rename(a0)!=wc:raise CodegenError('QKV workspace and existing Conv view have different owners.')
        extra=[cw,state,layer,slot,ticket[0]]; name='flagmega_gdn_qkv_conv_'+str(len(seen)); pk=(p['entry_symbol'],q['entry_symbol'])
        if pk not in seen:
            d={**v,'symbol':name,'render_calls':[{**ca,'metax_gdn_qkv_conv_fusion':conv['operands'],'metax_nextn_q5_header': mode and p['calls'][0] == 'n296'},ba], 'entry_events':[{**ea,'arguments':', '.join([rename(a0),rename(a1),*extra])},{**eb,'arguments':', '.join([rename(b0),rename(b1)])}]}
            descriptor['programs'].append(d); seen[pk]=name
        out.append({**p,'entry_symbol':seen[pk],'calls':[*p['calls'],*q['calls']],'argument_bindings':q['argument_bindings'],'dynamic_argument_indices':q['dynamic_argument_indices'],'stateful_last_arrival':dict(ticket_range=bounds(GDN_CONV),participants=4,groups=32,producer=p['calls'][0],consumer=q['calls'][0],no_spin=True)})
        hits+=1;i+=2
    if hits!=30:raise CodegenError(f'GDN QKV/Conv fusion needs 30 exact frames; saw {hits}.')
    descriptor['kernels']=out
