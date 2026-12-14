# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Introduce a private packed q/scale ABI before physical lifetime planning."""
from collections import defaultdict
from dataclasses import replace

from flagmega.codegen.triton.programs.kernel_dispatch import selected_kernel_nodes
from flagmega.ir import verify_module
from flagmega.ir.distributed_inference import all_broadcast, tensor_of
from flagmega.ir.dim_expr import DimConst
from flagmega.ir.model import DType, DistributedType, TensorType, TupleType
from flagmega.passes.functions import function_nodes


def _shape(t):
    if not isinstance(t, DistributedType) or not all_broadcast(t) or t.partial is not None or t.exclusive is not None:
        return ()
    value = tensor_of(t)
    if (not isinstance(value, TensorType) or len(value.shape) not in (1, 2, 3)
            or not all(dim.is_fixed for dim in value.shape) or value.dtype != DType.FLOAT32
            or value.layout.strides or value.layout.order or value.layout.vector_lanes or value.layout.tag != 'dense'):
        return ()
    return tuple(dim.fixed_value for dim in value.shape)


def _fold_original(module,target):
    users=defaultdict(list); scopes=defaultdict(set); exposed=set()
    for f in module.functions:
        exposed.update((*f.parameters,*f.outputs))
        for n in function_nodes(module,f):scopes[n.id].add(f.name)
    for n in module.nodes:
        for i in n.inputs:users[i].append(n)
    def definition(n):
        return module.kernel_callable_map.get(n.attrs.get('callee')) if n.op=='tir.call' and n.effect.is_pure else None
    variants={}; changes={}; applied=[]; rejected=[]
    for n in module.nodes:
        d=definition(n)
        if d is None or d.dispatch.semantic_op != 'nn.ggml_prepare_activation':
            continue
        mode = d.dispatch.semantic_attrs.get('mode')
        kquant = mode == 'q8_k_signed_max_f32_scale'
        if mode != 'q8_0_f16_scale' and not (
                kquant and module.metadata.get('codegen_backend') == 'triton-tle'
                and module.metadata.get('metax_readonly_layout') is True):
            continue
        shape = _shape(n.type)
        k = shape[-1] if shape else 0
        if not k or k%256 or n.id in exposed or len(scopes[n.id])!=1 or not users[n.id]:
            rejected.append((n.id,'not private canonical complete Q8 rows'));continue
        if kquant:
            allowed_ops = {'nn.ggml_matvec', 'nn.ggml_matvec_batch', 'nn.ggml_routed_matvec',
                           'nn.ggml_routed_matvec_batch', 'nn.ggml_grouped_matvec_batch'}
            encodings = {'Q4_K', 'Q5_K', 'Q6_K', 'IQ4_XS'}
            element_key, padding = 'compact_q8k_elements', k // 8
        else:
            allowed_ops = {'nn.ggml_matvec_batch' if len(shape) == 2 else 'nn.ggml_matvec'}
            encodings = {'Q8_0'}
            element_key, padding = 'compact_q8_elements', k // 16
        consumer_inputs = [(u, n) for u in users[n.id]]
        aliases = []
        if kquant:
            consumer_inputs = []
            for u in users[n.id]:
                alias_shape = _shape(u.type)
                if (u.op == 'tir.buffer_view' and u.attrs.get('alias_kind') == 'reshape'
                        and u.inputs == (n.id,) and u.id not in exposed and scopes[u.id] == scopes[n.id]
                        and alias_shape and alias_shape[-1] == k and users[u.id]):
                    aliases.append(u)
                    consumer_inputs.extend((user, u) for user in users[u.id])
                else:
                    consumer_inputs.append((u, n))
        consumers = []
        for u, activation in consumer_inputs:
            ud = definition(u)
            if (ud is None or ud.dispatch.semantic_op not in allowed_ops
                    or ud.dispatch.semantic_attrs.get('encoding') not in encodings
                    or ud.dispatch.semantic_attrs.get('k') != k
                    or ud.dispatch.semantic_attrs.get('load_rounding', 'none') != 'none'
                    or u.inputs.count(activation.id) != 1 or u.inputs[0] != activation.id or scopes[u.id] != scopes[n.id]
                    or ud.dispatch.microkernel.parameters.get('row_panels', 1) != 1):
                break
            consumers.append((u, ud, activation))
        else:
            ty = replace(n.type, tensor=replace(n.type.tensor, dtype=DType.UINT8,
                         shape=(*n.type.tensor.shape[:-1], DimConst(k + padding))))
            packed_types = {n.id: ty}
            for alias in aliases:
                packed = replace(alias.type, tensor=replace(alias.type.tensor, dtype=DType.UINT8,
                                 shape=(*alias.type.tensor.shape[:-1], DimConst(k + padding))))
                packed_types[alias.id] = packed
                changes[alias.id] = replace(alias, type=packed)
            for node, old, formal, compact_type in [(n, d, 'result', ty), *(
                    (u, v, 'x', packed_types[activation.id]) for u, v, activation in consumers)]:
                disp = old.dispatch
                mp = disp.microkernel
                name = f'{old.name}_{element_key}_{k}' if kquant else f'{old.name}_compact_q8_{k}'
                dist = mp.parameters['distribution']
                dist = ({**dist, 'output_type': compact_type} if formal == 'result' else
                        {**dist, 'input_types': (compact_type, *dist['input_types'][1:])})
                results = old.results
                if formal == 'result':
                    results = replace(results, values=tuple(
                        replace(v, value=replace(v.value, value_type=compact_type)) for v in results.values))
                params = {**mp.parameters, 'distribution': dist, element_key: k}
                if not kquant and formal == 'result' and target.compact_q8_cuda_round:
                    params['compact_q8_cuda_round'] = True
                if not kquant and formal == 'x' and target.compact_q8_integer:
                    params['compact_q8_integer'] = True
                variants[name] = replace(old, name=name, results=results,
                    parameters=tuple(replace(x, type=compact_type) if x.name == formal else x for x in old.parameters),
                    dispatch=replace(disp, microkernel=replace(mp, parameters=params)))
                changes[node.id] = replace(node, type=compact_type if formal == 'result' else node.type,
                                           attrs={**node.attrs, 'callee': name})
            applied.append((n.id, k, tuple(u.id for u, _, _ in consumers)))
            continue
        rejected.append((n.id, 'consumer is not an ABI-compatible same-scope Q8 call'))
    if not changes:return module
    result=replace(module,nodes=tuple(changes.get(n.id,n) for n in module.nodes),kernel_definitions=(*module.kernel_definitions,*variants.values()),
        metadata={**module.metadata,'compact_q8_applied':tuple(applied),'compact_q8_rejected':tuple(rejected)})
    return verify_module(replace(result,metadata={**result.metadata,
        'codegen_package_plan':target.plan_codegen_package(result,selected_kernel_nodes(result))}))


_SINGLE_MODE_FIELDS = {
    'nn.decode_hc_norm_prepare_batch': 1,
    'nn.decode_hc_add_norm_prepare_batch': 1,
    'nn.decode_hc_moe_norm_prepare_batch': 1,
    'nn.decode_hc_low_prepare_batch': 0,
    'nn.decode_hc_down_low_prepare_batch': 0,
    'nn.decode_gdn_gated_rms_prepare_batch': 0,
    'nn.decode_swiglu_prepare_batch': 0,
}
_COLLAPSE = {'nn.decode_hc_collapse_prepare_batch', 'nn.decode_hc_up_collapse_prepare_batch',
             'nn.decode_hc_low_up_collapse_prepare_batch'}
_DENSE = {'nn.ggml_matvec', 'nn.ggml_matvec_batch',
          'nn.decode_hc_down_low_prepare_batch', 'nn.decode_hc_up_collapse_prepare_batch'}
_ROUTED = {'nn.ggml_routed_matvec', 'nn.ggml_routed_matvec_batch', 'nn.ggml_grouped_matvec_batch'}


def _fold_fused(module, target):
    users = defaultdict(list)
    scopes = defaultdict(set)
    exposed = set()
    for fn in module.functions:
        exposed.update((*fn.parameters, *fn.outputs))
        for node in function_nodes(module, fn):
            scopes[node.id].add(fn.name)
    for node in module.nodes:
        for value in node.inputs:
            users[value].append(node)
    readonly = module.metadata.get('metax_readonly_layout') is True
    changes, variants = {}, {}
    applied, rejected = [], []
    for original in module.nodes:
        node = changes.get(original.id, original)
        callee_name = node.attrs.get('callee')
        callee = (variants.get(callee_name) or module.kernel_callable_map.get(callee_name)) if node.op == 'tir.call' else None
        if callee is None or callee.dispatch is None or not node.effect.is_pure:
            continue
        dispatch = callee.dispatch
        op, attrs = dispatch.semantic_op, dispatch.semantic_attrs
        if op in _COLLAPSE:
            modes = tuple(enumerate(attrs['modes']))
        elif op in _SINGLE_MODE_FIELDS:
            modes = ((_SINGLE_MODE_FIELDS[op], attrs['mode']),)
        else:
            continue
        if len(scopes[node.id]) != 1 or node.id in exposed:
            continue
        tuple_result = isinstance(node.type, TupleType)
        if tuple_result and any(user.op != 'builtin.get_item' for user in users[node.id]):
            continue
        field_types = list(node.type.fields) if tuple_result else [node.type]
        params = dict(dispatch.microkernel.parameters)
        descriptors = []
        for field, mode in modes:
            kquant = mode == 'q8_k_signed_max_f32_scale'
            if mode != 'q8_0_f16_scale' and not (kquant and readonly):
                continue
            selected = ([u for u in users[node.id] if u.attrs['index'] == field] if tuple_result else [node])
            if not selected or any(u.id in exposed or scopes[u.id] != scopes[node.id] for u in selected):
                continue
            shape = _shape(field_types[field])
            k = shape[-1] if shape else 0
            if not k or k % 256 or (kquant and (k < 256 or k > 8192 or k & (k - 1))):
                rejected.append((node.id, field, 'ineligible field geometry'))
                continue
            key = 'compact_q8k_elements' if kquant else 'compact_q8_elements'
            stride = k + k // (8 if kquant else 16)
            encoded = {'Q4_K', 'Q5_K', 'Q6_K', 'IQ4_XS'} if kquant else {'Q8_0'}
            consumers = {}
            for value in selected:
                for original_user in users[value.id]:
                    user = changes.get(original_user.id, original_user)
                    reader_name = user.attrs.get('callee')
                    reader = (variants.get(reader_name) or module.kernel_callable_map.get(reader_name)) if user.op == 'tir.call' else None
                    if reader is None or reader.dispatch is None or not user.effect.is_pure:
                        consumers = None
                        break
                    rd = reader.dispatch
                    a = rd.semantic_attrs
                    if (rd.semantic_op not in (_DENSE | _ROUTED if kquant else _DENSE)
                            or a.get('encoding') not in encoded or a.get('k') != k
                            or a.get('load_rounding', 'none') != 'none' or user.inputs[0] != value.id
                            or user.inputs.count(value.id) != 1 or scopes[user.id] != scopes[node.id]
                            or rd.microkernel.parameters.get('row_panels', 1) != 1):
                        consumers = None
                        break
                    consumers[user.id] = (user, reader)
                if consumers is None:
                    break
            if not consumers:
                rejected.append((node.id, field, 'no closed same-scope compact reader set'))
                continue
            ty = field_types[field]
            ty = replace(ty, tensor=replace(ty.tensor, dtype=DType.UINT8,
                         shape=(*ty.tensor.shape[:-1], DimConst(stride))))
            field_types[field] = ty
            if tuple_result:
                changes.update((u.id, replace(u, type=ty)) for u in selected)
            if not kquant and target.compact_q8_cuda_round:
                params['compact_q8_cuda_round'] = True
            descriptors.append((field, key, k))
            for user, reader in consumers.values():
                rd = reader.dispatch
                mp = rd.microkernel
                newname = f'{reader.name}_{key}_{k}'
                dist = {**mp.parameters['distribution'], 'input_types': (ty, *mp.parameters['distribution']['input_types'][1:])}
                opts = {**mp.parameters, 'distribution': dist, key: k}
                if not kquant and target.compact_q8_integer:
                    opts['compact_q8_integer'] = True
                variants[newname] = replace(reader, name=newname,
                    parameters=tuple(replace(x, type=ty) if x.name == 'x' else x for x in reader.parameters),
                    dispatch=replace(rd, microkernel=replace(mp, parameters=opts)))
                changes[user.id] = replace(user, attrs={**user.attrs, 'callee': newname})
            applied.append((node.id, field, key, k, tuple(consumers)))
        if not descriptors:
            continue
        typ = TupleType(tuple(field_types)) if tuple_result else field_types[0]
        params.update(compact_producer_fields=tuple(descriptors), distribution={**params['distribution'], 'output_type': typ})
        if (module.metadata.get('codegen_backend') == 'triton-tle'
                and getattr(target, 'name', None) == 'metax-c550' and params.get('compact_q8_cuda_round')
                and tuple(descriptors) == ((1, 'compact_q8_elements', 8192),)
                and params.get('decode_leaf_grid') == (12, 1, 1)
                and op == 'nn.decode_hc_add_norm_prepare_batch'):
            params['hc_norm_split_prepare'] = True
        results = replace(callee.results, values=tuple(
            replace(value, value=replace(value.value, value_type=type_))
            for value, type_ in zip(callee.results.values, field_types, strict=True)))
        suffix = '_'.join(f'{field}_{key}_{k}' for field, key, k in descriptors)
        name = f'{callee.name}_fused_{suffix}'
        storage_types = {value.storage: type_ for value, type_ in zip(results.values, field_types, strict=True)}
        parameters = tuple(replace(p, type=storage_types[p.name]) if p.name in storage_types else p
                           for p in callee.parameters)
        variants[name] = replace(callee, name=name, results=results, parameters=parameters,
            dispatch=replace(dispatch, microkernel=replace(dispatch.microkernel, parameters=params)))
        changes[node.id] = replace(node, type=typ, attrs={**node.attrs, 'callee': name})
    if not changes:
        return module
    names = module.kernel_callable_map
    result = replace(module, nodes=tuple(changes.get(n.id, n) for n in module.nodes),
        kernel_definitions=(*module.kernel_definitions, *(v for k, v in variants.items() if k not in names)),
        metadata={**module.metadata, 'compact_fused_applied': tuple(applied), 'compact_fused_rejected': tuple(rejected)})
    return verify_module(replace(result, metadata={**result.metadata,
        'codegen_package_plan': target.plan_codegen_package(result, selected_kernel_nodes(result))}))


def fold(module, target):
    return _fold_fused(_fold_original(module, target), target)
