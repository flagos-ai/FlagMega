# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fold a pure RMS → sigmoid gate/mul → Q8_0 preparation chain before allocation."""
from collections import Counter
from dataclasses import replace
from math import prod

from flagmega.codegen.triton.programs.kernel_dispatch import selected_kernel_nodes
from flagmega.ir import verify_module
from flagmega.ir.distributed_inference import all_broadcast, tensor_of
from flagmega.ir.model import DistributedType
from flagmega.passes.functions import function_nodes


def _shape(ty, dtype='float32'):
    t=tensor_of(ty)
    if (t.dtype.value!=dtype or t.layout.strides or t.layout.order or t.layout.vector_lanes
            or any(not d.is_fixed for d in t.shape)):
        return ()
    return tuple(d.fixed_value for d in t.shape)


def fold(module,target):
    nodes=module.node_map; defs=module.kernel_callable_map
    changes={}; dead=set(); variants={}; proofs=[]
    uses=Counter(i for n in module.nodes for i in n.inputs)
    for f in module.functions:
        uses.update((*f.parameters,*f.outputs))
    partition=module.metadata['kernel_program_partition']; execs=module.metadata['kernel_program_execution']
    by={p['symbol']:p for p in partition}
    def dispatch(n):
        return defs[n.attrs['callee']].dispatch if n.op=='tir.call' and n.attrs['callee'] in defs else None
    def trace(value):
        views=[]
        while value.op in ('tir.buffer_view','distributed.sharded_view') and len(value.inputs)==1:
            if value.op=='tir.buffer_view' and value.attrs.get('alias_kind') not in ('reshape','vector_reinterpret'):
                break
            if not value.effect.is_pure:
                break
            views.append(value); value=nodes[value.inputs[0]]
        return value,views
    replacements={}
    packed = {n: (size, consumers) for n, size, consumers in module.metadata.get('compact_q8_applied', ())}
    for fn in execs['functions']:
        if target.compact_q8 and fn['function'] != 'decode_gdn':
            continue
        names={n.id for n in function_nodes(module,module.function_map[fn['function']])}
        for a,b,c in zip(fn['steps'],fn['steps'][1:],fn['steps'][2:]):
            if any(s['kind']!='program' or len(by[s['symbol']]['calls'])!=1 for s in (a,b,c)):
                continue
            r,g,p=(nodes[by[s['symbol']]['calls'][0]] for s in (a,b,c)); rd,gd,pd=map(dispatch,(r,g,p))
            if (not all((rd,gd,pd)) or any(not n.effect.is_pure for n in (r,g,p))
                    or rd.semantic_op!='nn.decode_grouped_rms' or gd.semantic_op!='math.vectorized_binary'
                    or pd.semantic_op!='nn.ggml_prepare_activation' or pd.semantic_attrs.get('mode')!='q8_0_f16_scale'
                    or gd.semantic_attrs.get('binary_op')!='mul' or set(gd.semantic_attrs)!={'binary_op','pre_ops'}):
                continue
            pre=gd.semantic_attrs['pre_ops']
            if set(pre)!={'rhs'} or len(pre['rhs'].nodes)!=2:
                continue
            op=pre['rhs'].nodes[-1]
            if op.op!='math.vectorized_unary' or op.attrs.get('unary_op')!='sigmoid':
                continue
            root,vr=trace(nodes[g.inputs[0]]); root2,vg=trace(nodes[p.inputs[0]])
            if root.id!=r.id or root2.id!=g.id or not all(uses[n.id]==1 and n.id in names for n in (r,g,*vr,*vg)):
                continue
            shp=_shape(r.type); dt=g.type
            pp=pd.microkernel.parameters
            compact=pp.get('compact_q8_elements', 0)
            if target.compact_q8 and (p.id not in packed or compact != packed[p.id][0]
                    or not compact or not pp.get('compact_q8_cuda_round') or not target.compact_q8_integer):
                continue
            result_ok = (_shape(p.type, 'uint8') == (compact+compact//16,) and compact == prod(shp)
                         if compact else _shape(p.type) == (prod(shp),))
            if (len(shp)!=2 or shp[1]%32 or shp[1]&(shp[1]-1) or _shape(nodes[r.inputs[0]].type)!=shp
                    or _shape(nodes[r.inputs[1]].type)!=(shp[1],) or not result_ok
                    or not isinstance(dt,DistributedType) or not all(isinstance(t,DistributedType) and all_broadcast(t) for t in (r.type,p.type))):
                continue
            gate=nodes[g.inputs[1]]; data=dt.to_data()
            lane=prod(data['tensor']['dtype'].get('lanes',()))
            if (gate.type!=dt or data['tensor']['dtype'].get('elem_type')!='float32' or len(data['axis_policies'])!=1
                    or _shape(dt,dt.tensor.dtype.value)!=(prod(shp)//lane,)):
                continue
            policy=data['axis_policies'][0]; stages=policy.get('stages',())
            if (policy['kind']!='split' or len(stages)!=1 or stages[0]['distribution']['kind']!='contiguous'
                    or stages[0]['distribution']['granularity']['value']*lane!=shp[1]
                    or tuple(stages[0]['hierarchy_axes'])!=tuple(range(len(dt.placement.hierarchy)))
                    or prod(dt.placement.hierarchy)!=shp[0]
                    or tuple(by[a['symbol']]['grid'])!=(shp[0],1,1) or tuple(by[b['symbol']].get('grid',(shp[0],1,1)))!=(shp[0],1,1)):
                continue
            # Keep the complete gate view/subspan chain. Its canonicalized
            # contiguous scalar layout is verified again by the renderer.
            defn=defs[r.attrs['callee']]; name=defn.name+'_gated_prepare'
            form={x.name:x for x in defn.parameters}; mp=rd.microkernel
            variants[name]=replace(defn,name=name,parameters=(form['x'],form['weight'],replace(form['x'],name='gate',type=gate.type),replace(form['result'],type=p.type)),
                results=defs[p.attrs['callee']].results,dispatch=replace(rd,arguments=('x','weight','gate'),reads=('x','weight','gate'),
                    memory_effects=(*rd.memory_effects,('gate',dict(rd.memory_effects)['x'])),
                    microkernel=replace(mp,parameters={**mp.parameters,'gated_prepare':True,
                         **({k:pp[k] for k in ('compact_q8_elements','compact_q8_cuda_round')} if compact else {}),
                        'distribution':{**mp.parameters['distribution'],
                            'input_types':(form['x'].type,form['weight'].type,gate.type),'output_type':p.type}})))
            # Reuse the final observable SSA id. The old private values and
            # their views do not enter the allocator at all.
            changes[p.id]=replace(p,inputs=(*r.inputs,gate.id),attrs={'callee':name})
            dead.update(n.id for n in (r,g,*vr,*vg)); replacements[c['symbol']]=by[a['symbol']]['grid']; proofs.append((r.id,g.id,p.id))
    if not changes:
        return module
    part=tuple({**p,'grid':replacements.get(p['symbol'],p.get('grid'))} if p['symbol'] in replacements else p
               for p in partition if not dead.intersection(p['calls']))
    keep={p['symbol'] for p in part}; execution={**execs,'functions':tuple({**f,'steps':tuple(s for s in f['steps'] if s['kind']!='program' or s['symbol'] in keep)} for f in execs['functions'])}
    points=tuple(v for v in module.selection_points if v.owner not in dead and v.owner not in changes); ids={v.id for v in points}
    result=replace(module,nodes=tuple(changes.get(n.id,n) for n in module.nodes if n.id not in dead),
        kernel_definitions=(*module.kernel_definitions,*variants.values()),selection_points=points,
        selections=tuple(s for s in module.selections if s.point_id in ids),
        metadata={**module.metadata,'kernel_program_partition':part,'kernel_program_execution':execution,'gated_prepare_proof':tuple(proofs)})
    return verify_module(replace(result,metadata={**result.metadata,'codegen_package_plan':target.plan_codegen_package(result,selected_kernel_nodes(result))}))
