# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Project CTA-owned dense NextN concat directly into compact Q8_K preparation."""


def project_concat_q8k(module, descriptor, launches, table, launch_spans, overlap, mode):
    if (module.metadata.get('speculative_decode_phase'), module.metadata.get('speculative_draft_steps')) != ('round', 2):
        return
    i = 0
    while i + 1 < len(launches):
        first, second = launches[i:i+2]
        i += 1
        if any(l['call_path'] or l['invocation_kind'] != 'program' or l['requires_grid_wide_sync'] or
               l.get('kernel_phase') or l.get('num_warps') != 4 or l.get('num_stages', 1) != 1 or
               len(l['calls']) != 1 for l in (first, second)):
            continue
        a, b = (table.get(l['entry_symbol']) for l in (first, second))
        if any(p is None or len(p['entry_events']) != 1 or len(p['render_calls']) != 1 or
               any(p.get(k) for k in ('device_functions', 'pipeline_schedule', 'scoped_entry_arguments',
                                     'distributed_entry', 'device_context_abi')) for p in (a, b)):
            continue
        if first['argument_bindings'] != second['argument_bindings'] or a['signature_arguments'] != b['signature_arguments']:
            continue
        ca, cb = a['render_calls'][0], b['render_calls'][0]
        if (ca['family'], cb['family']) != ('concat', 'ggml_prepare_activation'):
            continue
        if any(e['kind'] != 'tir.kernel_call' or e.get('barrier_before') or e.get('trace_site') is not None or
               e.get('participation_active') != 'True' or e.get('metax_reg_out') for e in (a['entry_events'][0], b['entry_events'][0])):
            continue
        if (ca['signature'], cb['signature'], a['entry_events'][0]['arguments'], b['entry_events'][0]['arguments']) != ('workspace',)*4:
            continue
        x, y = [p['buffers'][0]['abi'] for p in ca['inputs']] if len(ca['inputs']) == 2 else ({}, {})
        z = ca['outputs'][0]['buffers'][0]['abi']
        src = cb['inputs'][0]['buffers'][0]['abi']
        shape = tuple(x.get('logical_shape', ()))
        rows = {(4,2048):4, (2,4,2048):8}.get(shape)
        leaf = cb['leaf']
        if (rows is None or ca['semantic_attrs'].get('axis') != len(shape)-1 or ca['mesh_programs'] != 32 or
                ca['tile'] != 128 or ca['result'] != cb['operands']['x'] or
                first['grid'] != [32,1,1] or second['grid'] != [rows*16,1,1] or
                (leaf.get('mode'), leaf.get('group'), leaf.get('length'), leaf.get('compact_q8k_elements')) !=
                ('q8_k_signed_max_f32_scale', 256, rows*4096, 4096)):
            continue
        for abi, dims in ((x,shape),(y,shape),(z,(*shape[:-1],4096)),(src,(rows,4096))):
            strides = [1]
            for extent in reversed(dims[1:]):
                strides.append(extent*strides[-1])
            if (tuple(abi.get('logical_shape', ())) != dims or tuple(abi.get('scalar_storage_strides', ())) != tuple(reversed(strides))
                    or abi.get('dtype') != 'float32' or abi.get('storage_kind') != 'canonical_global'
                    or abi.get('view_byte_offset') or abi.get('pool_scope_stride_bytes')):
                break
        else:
            if z['physical_buffer'] != src['physical_buffer']:
                continue
            sa, pa = launch_spans(first)
            sb, pb = launch_spans(second)
            if not (sa and sb and pa and pb):
                continue
            # With one CTA per quant block, never permit input/output overlap
            # within an original stage: there is no ordering across blocks.
            if any(overlap(u, v) for spans in (sa, sb) for u in spans for v in spans
                   if u.effect.physical_mode & mode.WRITE and v.effect.physical_mode & mode.READ):
                continue
            conflicts = [(u,v) for u in sa for v in sb if overlap(u,v) and
                         (u.effect.physical_mode | v.effect.physical_mode) & mode.WRITE]
            if not conflicts or any(u.effect.physical_mode != mode.WRITE or v.effect.physical_mode != mode.READ
                                    or (u.physical_id, u.offset, u.nbytes) != (v.physical_id, v.offset, v.nbytes)
                                    for u,v in conflicts):
                continue
            entry = 'flagmega_main_concat_q8k_' + str(len(descriptor['programs']))
            call = {**cb, 'metax_main_concat_q8k_inputs': [e['source'] for e in ca['entries']]}
            descriptor['programs'].append({**b, 'symbol':entry, 'render_calls':[call]})
            launches[i-1:i+1] = [{**second, 'entry_symbol':entry, 'calls':first['calls']+second['calls'],
                                  'num_stages':1, 'metax_main_concat_q8k':{'rows':rows,'blocks_per_row':16}}]
