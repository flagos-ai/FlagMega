# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rematerialize an explicit private BF16 round-trip at a native dot's load."""
from collections import Counter
from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import verify_module
from flagmega.ir.ops.core import get_definition
from flagmega.passes.functions import function_nodes


def fuse_native_bf16_input(module):
    if module.stage != 'imported':
        raise IRVerificationError('Native BF16 input fusion must run on imported SSA.',stage=module.stage)
    uses=Counter(v for n in module.nodes for v in n.inputs)
    uses.update(v for f in module.functions for v in (*f.parameters,*f.outputs))
    owners={n.id:set() for n in module.nodes}
    for f in module.functions:
        for n in function_nodes(module,f): owners[n.id].add(f.name)
    mapping, consumed, decisions = {}, set(), []
    for n in module.nodes:
        if n.op not in ('nn.ggml_matvec','nn.ggml_routed_matvec') or n.attrs.get('encoding')!='BF16':continue
        p=module.node_map[n.inputs[0]]
        if p.op!='nn.ggml_prepare_activation' or p.attrs.get('mode')!='round_bf16':continue
        x=module.node_map[p.inputs[0]]
        # This producer/consumer pair operates on tensors, never Ref/views of
        # mutable state. Reject an intervening effect conservatively, including
        # effectful call boundaries that might change an aliased source field.
        scope=owners[n.id]
        span=[]
        start=False
        for z in module.nodes:
            if z.id==n.id:break
            if start and owners[z.id]&scope:span.append(z)
            if z.id==p.id:start=True
        if (not n.effect.is_pure or not p.effect.is_pure or not x.effect.is_pure or uses[p.id]!=1
                or not scope or scope!=owners[p.id] or len(scope)!=1 or not start
                or any(not z.effect.is_pure for z in span)
                or getattr(x.type,'layout',None)!=getattr(p.type,'layout',None)
                or x.type!=p.type):
            decisions.append((p.id,n.id,'reject-observable-or-layout'))
            continue
        operands=(x,*(module.node_map[v] for v in n.inputs[1:]))
        defn=get_definition(n.op)
        body=defn.prepare(operands,{**n.attrs,'load_rounding':'bf16'})
        if body.result_type!=n.type or body.effect!=n.effect:
            raise IRVerificationError('Fused native projection changed public semantics.',node_id=n.id)
        mapping[n.id]=replace(n,inputs=tuple(v.id for v in operands),attrs=body.attrs)
        consumed.add(p.id); decisions.append((p.id,n.id,'accepted'))
    return verify_module(replace(module,nodes=tuple(mapping.get(n.id,n) for n in module.nodes if n.id not in consumed),
        metadata={**module.metadata,'native_bf16_input_fusion':{'schema':'flagmega.native-bf16-input/v1',
                  'accepted':len(consumed),'decisions':tuple(decisions)}}))
