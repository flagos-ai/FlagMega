# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Guard sealed K2 cache repair by its committed positions (not host budget)."""
import re
from flagmega.errors import CodegenError


def require(value, message):
    if not value:
        raise CodegenError('Catchup position guard: '+message)


def project(module, d):
    require((module.metadata.get('speculative_decode_phase'), module.metadata.get('speculative_draft_steps'))==('round',2),'K2 only')
    from flagmega.ir import verify_buffer_plan
    plan=verify_buffer_plan(module)
    parent=plan.buffer_map['n798.0']; pos=plan.buffer_map['n802']
    require((pos.shape,pos.dtype.value,pos.storage)==((2,),'int32','workspace') and parent.shape==(3,) and pos.offset==parent.offset+4,'expected canonical positions[1:3]')
    specs={('n812','n814'):([128,1,1],64), ('n815',):([256,1,1],128), ('n818',):([8,2,1],4), ('n821',):([34,1,1],17), ('n822',):([512,1,1],256), ('n826','n825'):([80,1,1],(32,8)), ('n827','n828'):([64,1,1],None)}
    ks=d['kernels']; defs={p['symbol']:p for p in d['programs']}; begin=len(ks)-8
    require([tuple(x['calls']) for x in ks[begin:]]==[*specs,('n830',)] and 'n798' in ks[begin-1]['calls'],'catch-up must be the sole final receiver of the committed positions')
    writer=defs[ks[-1]['entry_symbol']]['render_calls'][0]; witness=writer['operands']['positions']
    require(writer['family']=='decode_qsa_cache_write_batch' and writer['leaf']['rows']==2 and re.fullmatch(r'\(workspace\.to\(tl\.pointer_type\(tl\.int32\)\) \+ '+str(pos.offset//4)+r'\)',witness), 'cache writer must use the exact same committed position pair')
    # These intermediate calls are pure; their workspace outputs can only feed subsequent
    # repair operations. Prove the tail is not returning any of those workspace buffers.
    require(all(module.node_map[c].effect.is_pure for key in specs for c in key),'catch-up intermediates must be pure workspace writes')
    root_outputs={bid for _, ids in plan.entry_outputs for bid in ids}
    require(not root_outputs.intersection({'n812','n814','n815','n818.0','n818.1','n821','n822.0','n822.1','n825','n826','n827','n828'}),'catch-up temporary escapes')
    for launch in ks[begin:-1]:
        key=tuple(launch['calls']); grid,row_width=specs[key]; p=defs[launch['entry_symbol']]
        require(launch['grid']==grid and launch['num_warps']==4 and not launch['call_path'] and not launch['requires_grid_wide_sync'] and p['owning_function']=='main','catch-up launch geometry changed')
        require(not any(p.get(k) for k in ('scoped_entry_arguments','pipeline_schedule','device_functions')),'catch-up must be ordinary')
        if 'workspace' in p['signature_arguments']:
            work='workspace'
        else:
            # In the trimmed program the typed root workspace is the only pointer used
            # as `workspace` by the second (rdata+workspace) call argument.
            choices=[n for n,x in zip(p['signature_arguments'], launch['argument_bindings'],strict=True) if x=={'kind':'argument','source':25}]
            require(len(choices)==1,'cannot identify root workspace')
            work=choices[0]
        mapping=dict(base=work, word=pos.offset//4, divisor=row_width if type(row_width) is int else None)
        if type(row_width) is tuple:
            require(len(p['entry_events'])==2 and all('cta_begin' in e for e in p['entry_events']),'index and prepare CTA ranges changed')
            require([(e['cta_begin'],e['cta_end']) for e in p['entry_events']]==[(0,64),(64,80)],'index and prepare intervals changed')
            mapping['branches']=row_width
        if key == ('n822',) and p['render_calls'][0].get('metax_hc_q5_panel16_up') and p['render_calls'][0].get('metax_soa_panel16'):
            # An NW8 tile computes both tokens instead of owning one token per CTA.
            # Preserve independent committed-position guards inside the tile.
            launch.update(grid=[64,1,1], num_warps=8)
            p['num_warps']=8
            p['render_calls'][0]['metax_hc_up_position_guard']=(work,pos.offset//4)
            launch['metax_catchup_schedule_gate']={'positions':'n802','owner_divisor':None,'no_extra_launch':True}
        else:
            p['metax_catchup_schedule_gate']=mapping
            launch['metax_catchup_schedule_gate']={'positions':'n802','owner_divisor':row_width,'no_extra_launch':True}
