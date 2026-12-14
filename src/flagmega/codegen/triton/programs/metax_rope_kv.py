"""Rematerialize a private key RoPE into an ordinary paged KV writer."""
from flagmega.ir import verify_buffer_plan
from flagmega.ir.memory_effect import MemoryAccessMode as Mode
from flagmega.ir.program_execution import ProgramInvocation
from flagmega.passes.tir.bufferize.call_accesses import CallAccessResolver
from flagmega.passes.tir.bufferize.synchronization import _node_accesses
from flagmega.codegen.triton.programs.metax_routed_pair import _overlap, _independent


def select_rope_writes(module, builder, reserved):
    if module.metadata.get('metax_rope_kv_write') is not True:
        return set(), {}
    plan = verify_buffer_plan(module)
    resolver = CallAccessResolver(module, plan, _node_accesses)
    erased, replacements = set(), {}
    for name, f in builder.functions.items():
        if name == module.entry:
            continue
        binding=dict(plan.function_map[name].values)
        def simple(st):
            if not isinstance(st, ProgramInvocation) or st.symbol in reserved or builder.program_controls.get((name,st.symbol)):
                return None
            candidates=builder.templates[st.symbol]
            if len(candidates)!=1:
                return None
            p,k=candidates[0]
            if (len(k['calls'])!=1 or len(p['render_calls'])!=1 or len(p['entry_events'])!=1
                    or p.get('device_functions') or p.get('mesh_context') or p.get('pipeline_schedule')
                    or k['num_warps']!=4 or k['requires_grid_wide_sync']):
                return None
            c,=p['render_calls']; e,=p['entry_events']
            if e.get('barrier_before') or e.get('participation_active')!='True':
                return None
            return p,k,c,e,module.node_map[k['calls'][0]]
        for a,mid,b in zip(f.steps,f.steps[1:],f.steps[2:]):
            rows=[simple(st) for st in (a,mid,b)]
            if not all(rows): continue
            (_,ka,ca,ea,na),(_,_,_,_,nm),(pb,kb,cb,eb,nb)=rows
            if (ca['family']!='decode_position_rope' or cb['family']!='decode_paged_kv_write'
                    or not na.effect.is_pure or not nm.effect.is_pure or nb.inputs[0]!=na.id
                    or na.inputs[1]!=nb.inputs[2] or eb['arguments'][:len(ea['arguments'])+2]!=ea['arguments']+', '
                    or cb['signature'][:len(ca['signature'])+2]!=ca['signature']+', '): continue
            aa,cc=ca['leaf'],cb['leaf']; src,bridge=(plan.buffer_map[n] for n in (na.inputs[0],na.id))
            if (aa['width']!=256 or aa['block']!=256 or cc['width']!=aa['width'] or aa['rows']!=cc['heads']
                    or ka['grid']!=kb['grid'] or list(kb['grid'])!=[cc['heads'],1,1]
                    or not 0<aa['rotary']<=256 or aa['rotary']%2
                    or src.dtype.value!='float32' or bridge.dtype.value!='float32'
                    or any(x.alias is not None or x.role!='temporary' or x.storage!='workspace'
                           or x.component_stride_bytes or x.distributed_storage_kind.value!='canonical_global'
                           for x in (src,bridge))): continue
            aliases={na.id}
            for d in plan.buffers:
                x=d
                while x.alias is not None: x=plan.buffer_map[x.alias.source]
                if x.id==na.id: aliases.add(d.id)
            if any(n.id!=nb.id and n.op not in ('tir.buffer_view','tir.buffer_subspan') and aliases.intersection(n.inputs)
                   for n in module.nodes) or aliases.intersection(module.function_map[name].outputs): continue
            if src.id not in module.node_map or not module.node_map[src.id].attrs.get('callee','').startswith('kernel_decode_grouped_rms_'):
                continue
            ar,mr,br=[resolver.accesses(name,n,binding) for n in (na,nm,nb)]
            key_reads=[v for v in br if v.buffer==na.id]
            writes=[v for v in ar if v.effect.physical_mode & Mode.WRITE]
            if len(writes)!=1 or len(key_reads)!=1 or not _overlap(writes[0],key_reads[0]):continue
            # Move only the old pure reads past the intervening value producer;
            # remove the bridge write and its unique consumer read. No other
            # physical ranges may be involved in the erased ordering edge.
            def legal(ar,mr,br):
                rr=[v for v in ar if not v.effect.physical_mode & Mode.WRITE]
                ww=[v for v in br if v.effect.physical_mode & Mode.WRITE]
                return (_independent(ar,mr) and not any(_overlap(x,y) for x in rr for y in ww)
                        and not any(_overlap(x,y) for x in ar if x.effect.physical_mode & Mode.WRITE
                                    for y in br if y.buffer!=na.id))
            frames=[r for r in plan.call_map.values() if r.callee==name]
            if not legal(ar,mr,br) or not frames or any(r.caller!=module.entry or not legal(*(
                resolver.instantiate(r.caller,module.node_map[r.call],xs) for xs in (ar,mr,br))) for r in frames): continue
            # Incoming Chip boundaries remain same-stream launches. Inline
            # controls/external events were already excluded by simple().
            patched={**cb,'rope_key':{'x':ca['operands']['x'],'rotary':aa['rotary'],'theta_coefficient':aa['theta_coefficient']}}
            replacements[b.symbol]=({**pb,'render_calls':[patched]},
                 {**kb,'logical_symbol':b.symbol,'calls':[na.id,nb.id],
                  'rope_kv_proof':{'frames':[r.call for r in frames],'bridge':na.id,'crossed':[nm.id]}})
            erased.add(a.symbol);reserved.update((a.symbol,b.symbol))
    return erased,replacements
