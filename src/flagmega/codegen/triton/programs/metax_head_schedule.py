# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed serialized-graph, non-spinning producer/finalizer handoff."""
from flagmega.errors import CodegenError
from flagmega.ir.metax_ticket_layout import (
    BANK_WORDS, HEAD_EPOCH, HEAD_EXTRA_CREDITS, HEAD_FINALIZE, HEAD_PARTICIPANTS,
)


def need(ok, message):
    if not ok:
        raise CodegenError('Head ticket fusion: ' + message)


def bank(module, d, start, end):
    from flagmega.ir import verify_buffer_plan
    p=verify_buffer_plan(module).buffer_map['hc_tickets']; args=d['runtime_binding']['arguments']
    need((p.shape,p.dtype.value,p.storage)==((BANK_WORDS,),'int32','input'),'expected stable i32[256] ticket bank')
    idx,=[i for i,v in enumerate(args) if v['buffer']=='hc_tickets']
    for l in d['kernels']:
        for key in ('stateful_last_arrival','metax_nextn_schedule_proof','metax_head_schedule_arrival'):
            rng=l.get(key,{}).get('ticket_range')
            need(rng is None or max(rng[0],start)>=min(rng[1],end),'ticket slice overlap')
    return {'kind':'argument','source':idx}


def project_heads(module,d):
    expected={'n74':('draft_token_0',HEAD_FINALIZE[0],1),'n145':('draft_token_1',HEAD_FINALIZE[1],1),'n792':('target_tokens',HEAD_FINALIZE[2],3)}
    ticket=bank(module, d, HEAD_FINALIZE.start, HEAD_FINALIZE.stop); ks=d['kernels']; ps={p['symbol']:p for p in d['programs']}; out=[]; removed=set(); hits=set(); i=0
    while i<len(ks):
        a=ks[i]; n,=a['calls'] if len(a['calls'])==1 else ('',)
        if n not in expected:
            out.append(a); i+=1; continue
        nextid,word,rows=expected[n]; b=ks[i+1]; pa,pb=(ps[z['entry_symbol']] for z in (a,b))
        need(a['grid']==[832,1,1] and b['grid']==[1,1,1] and b['calls']==[nextid] and b['kernel_phase']=='finalize' and all(z['num_warps']==4 and not z['call_path'] and not z['requires_grid_wide_sync'] for z in (a,b)), n+' geometry')
        need(a['argument_bindings']==b['argument_bindings'] and pa['signature_arguments']==pb['signature_arguments'] and pa['typed_signature_arguments']==pb['typed_signature_arguments'] and 'hc_tickets' in pa['signature_arguments'] and a['argument_bindings'][pa['signature_arguments'].index('hc_tickets')]==ticket,n+' ABI')
        c,=pa['render_calls']; f,=pb['render_calls']; ep,=pa['entry_events']; ef,=pb['entry_events']; h=c['metax_persistent_head'];
        need(c['family']=='ggml_matvec_batch' and c['leaf']['encoding']=='Q6_K' and c['leaf']['batch']==rows and h['grid']==832 and h['emit_logits'] is False and f['family']=='greedy_sample' and f['result_capacity']==rows and f['metax_persistent_finalize']==832,n+' typed Head pair')
        need(all(f[key]==h[key] for key in ('partial_max','partial_index')) and c['operands']['result']==f['logits'] and not ep.get('trace_site') and not ef.get('trace_site'),n+' partial identity')
        name='flagmega_head_ticket_'+n; pa={**pa,'symbol':name,'render_calls':[c,{**f,'metax_head_schedule_volatile_finalize':True}],'metax_head_schedule_head_tail':dict(counter='hc_tickets',word=word, consumer=ef, extra_credits=HEAD_EXTRA_CREDITS, epoch_mask=HEAD_EPOCH - 1)}
        d['programs'].append(pa); removed.update((a['entry_symbol'],b['entry_symbol'])); hits.add(n)
        out.append({**a,'entry_symbol':name,'calls':[*a['calls'],*b['calls']],'metax_head_schedule_arrival':{'ticket_range':[word,word+1],'participants':HEAD_PARTICIPANTS,'extra_credits_first':HEAD_EXTRA_CREDITS,'epoch':HEAD_EPOCH,'no_spin':True}}); i+=2
    need(hits==expected.keys(),'head pair inventory'); d['kernels']=out; d['programs']=[p for p in d['programs'] if p['symbol'] not in removed]
