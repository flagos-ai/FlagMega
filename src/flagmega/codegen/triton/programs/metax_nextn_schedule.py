# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Late TIR schedule projection for checkpoint-specific C550 handoffs."""
from flagmega.errors import CodegenError
from flagmega.ir.metax_ticket_layout import BANK_WORDS, NEXTN_SWIGLU, bounds


def project(module, desc, launches, table, launch_spans, bind_group, overlap, Mode):
    from flagmega.ir import verify_buffer_plan
    bank = verify_buffer_plan(module).buffer_map.get('hc_tickets')
    if bank is None or (bank.dtype.value, bank.shape) != ('int32', (BANK_WORDS,)):
        raise CodegenError('NextN HC Up/prepare fusion requires the 256-word runtime ticket bank')
    ticket, = [i for i, a in enumerate(desc['runtime_binding']['arguments']) if a['buffer'] == 'hc_tickets']
    pointer = dict(kind='pointer', source=ticket, byte_offset=0, dtype='int32', scope_stride_bytes=0)
    seen, names, result = [], {}, []
    i = 0
    while i < len(launches):
        a = launches[i]
        b = launches[i + 1] if i + 1 < len(launches) else None
        pair = None if not b or len(a['calls']) != 1 or len(b['calls']) != 1 else (a['calls'][0], b['calls'][0])
        if pair not in {('n71', 'n72'), ('n142', 'n143')}:
            result.append(a)
            i += 1
            continue
        g1, g2 = [256,1,1], [8,1,1]
        if not (a['grid'] == g1 and b['grid'] == g2):
            raise CodegenError(f'NextN HC Up/prepare {pair}: Unexpected physical grids.')
        if not (not a['call_path'] and not b['call_path']):
            raise CodegenError(f'NextN HC Up/prepare {pair}: Expected root launches.')
        packs = []
        for l in (a,b):
            p = table[l['entry_symbol']]
            c, = p['render_calls']; e, = p['entry_events']
            if not (l['invocation_kind'] == 'program' and not l['requires_grid_wide_sync'] and not l.get('kernel_phase')):
                raise CodegenError(f'NextN HC Up/prepare {pair}: Expected an ordinary program invocation.')
            if not (l['num_warps'] == 4 and l.get('num_stages',1) == 1):
                raise CodegenError(f'NextN HC Up/prepare {pair}: Expected four waves and one stage.')
            if not (not any(p.get(k) for k in ('device_functions','pipeline_schedule','scoped_entry_arguments','distributed_entry','device_context_abi'))):
                raise CodegenError(f'NextN HC Up/prepare {pair}: Unsupported program ABI.')
            if not (e['kind'] == 'tir.kernel_call' and e['participation_active'] == 'True' and not e.get('barrier_before') and e.get('trace_site') is None):
                raise CodegenError(f'NextN HC Up/prepare {pair}: Expected a direct untraced leaf call.')
            packs.append((l,(p,e,c,(),0)))
        (_, (p,e,c,_,_)), (_, (_,f,d,_,_)) = packs
        u,v = c['leaf'], d['leaf']
        sa,pa = launch_spans(a); sb,pb = launch_spans(b)
        if not (sa and sb and pa and pb):
            raise CodegenError(f'NextN HC Up/prepare {pair}: Missing verified physical bindings.')
        conflicts = [(s,t) for s in sa for t in sb if overlap(s,t) and (s.effect.physical_mode | t.effect.physical_mode) & Mode.WRITE]
        if not (len(conflicts) == 1):
            raise CodegenError(f'NextN HC Up/prepare {pair}: Expected exactly one cross-launch hazard.')
        s,t = conflicts[0]
        if not (s.effect.physical_mode == Mode.WRITE and t.effect.physical_mode == Mode.READ):
            raise CodegenError(f'NextN HC Up/prepare {pair}: Expected a producer write and consumer read.')
        if not ((s.physical_id,s.offset,s.nbytes) == (t.physical_id,t.offset,t.nbytes)):
            raise CodegenError(f'NextN HC Up/prepare {pair}: Producer and consumer must share the exact span.')
        if not (s.nbytes == 8192):
            raise CodegenError(f'NextN HC Up/prepare {pair}: Expected an 8192-byte activation.')
        for stage in (sa,sb):
            if not (not any(overlap(x,y) for x in stage for y in stage if x.effect.physical_mode == Mode.WRITE and y.effect.physical_mode == Mode.READ)):
                raise CodegenError(f'NextN HC Up/prepare {pair}: Unexpected alias within a stage.')
        if not ((c['family'],d['family']) == ('decode_hc_low_up_collapse_prepare_batch','ggml_prepare_activation')):
            raise CodegenError(f'NextN HC Up/prepare {pair}: Unexpected HC Up/prepare operation pair.')
        if not (c['metax_hc_up_dual'] and u['batch'] == 1 and u['modes'] == ['none'] and not u['emit_inject']):
            raise CodegenError(f'NextN HC Up/prepare {pair}: Unsupported producer tile contract.')
        if not ((v['mode'],v['group'],v['length'],v['compact_q8k_elements']) == ('q8_k_signed_max_f32_scale',256,2048,2048)):
            raise CodegenError(f'NextN HC Up/prepare {pair}: Unsupported activation quantization contract.')
        sig, typed, bindings, dyn, (ea, eb) = bind_group(packs)
        name = names.get(pair)
        if name is None:
            name = names[pair] = 'flagmega_nextn_' + '_'.join(pair)
            es = {**e, 'arguments': ea, 'cta_begin':0, 'cta_end': g1[0]}
            fs = {**f, 'arguments':eb}
            es['last_arrival'] = dict(counter='_decode_dual_tickets', offset=NEXTN_SWIGLU.start, mask=31,
                counter_pid='_fm_pid // 32', consumer_grid=8, consumer=fs)
            c = {**c,'decode_dual_head':True}
            d = {**d,'decode_dual_head':True}
            td = [*typed,'_decode_dual_tickets']
            prog = {**p,'symbol':name,'signature_arguments':[*sig,'_decode_dual_tickets'], 'typed_signature_arguments':td,
                'signature':',\n    '.join(td),'scalar_arguments':[n for n,t in zip(sig,typed,strict=True) if n != t],
                'render_calls':[c,d], 'entry_events':[es]}
            desc['programs'].append(prog)
            table[name] = prog
        proof = dict(ticket_range=bounds(NEXTN_SWIGLU),participants=32,
                     no_spin=True, producer_path=a['call_path'], consumer_path=b['call_path'])
        result.append({**a,'entry_symbol':name,'calls':[*a['calls'],*b['calls']],
                       'argument_bindings':[*bindings,pointer], 'dynamic_argument_indices':[*dyn,len(bindings)], 'num_warps':4, 'num_stages':1,
                       'metax_nextn_schedule_proof':proof})
        seen.append(pair)
        i += 2
    if len(seen) != 2:
        raise CodegenError(f'NextN HC Up/prepare fusion matched {len(seen)} verified launch pairs, got {seen}')
    launches[:] = result
