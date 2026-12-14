# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Project adjacent independent routed matvecs into one ordinary launch."""
from flagmega.ir import verify_buffer_plan
from flagmega.ir.memory_effect import MemoryAccessMode as Mode
from flagmega.ir.program_execution import ProgramInvocation
from flagmega.passes.tir.bufferize.call_accesses import CallAccessResolver
from flagmega.passes.tir.bufferize.synchronization import _node_accesses


def _overlap(a, b):
    return (a.storage == b.storage and a.physical_id == b.physical_id
            and max(a.offset,b.offset) < min(a.offset+a.nbytes,b.offset+b.nbytes))


def _independent(a, b):
    return not any(_overlap(x,y) and (x.effect.physical_mode | y.effect.physical_mode) & Mode.WRITE
                   for x in a for y in b)


def select_routed_pairs(module, builder):
    routed = module.metadata.get('metax_routed_pair') is True
    dense = module.metadata.get('metax_dense_q8_pair') is True
    soa_pair = module.metadata.get('metax_soa_batch_pair') is True
    if not (routed or dense or soa_pair):
        return {}
    plan = verify_buffer_plan(module)
    resolver = CallAccessResolver(module, plan, _node_accesses)
    result = {}
    used = set()
    for f in builder.functions.values():
        if f.function == module.entry and not soa_pair:
            continue
        for a,b in zip(f.steps, f.steps[1:]):
            if (not all(isinstance(x,ProgramInvocation) for x in (a,b)) or {a.symbol,b.symbol} & used
                    or any(len(builder.templates[x.symbol]) != 1 for x in (a,b))):
                continue
            (pa,la), = builder.templates[a.symbol]
            (pb,lb), = builder.templates[b.symbol]
            if (la['grid'] != lb['grid'] or la['num_warps'] != 4 or lb['num_warps'] != 4
                    or pa['signature_arguments'] != pb['signature_arguments']
                    or any(len(p['render_calls']) != 1 or len(p['entry_events']) != 1
                           or p.get('device_functions') or p.get('mesh_context') or p.get('pipeline_schedule') for p in (pa,pb))):
                continue
            ca, = pa['render_calls']; cb, = pb['render_calls']
            if ca.get('metax_soa_weights') or cb.get('metax_soa_weights'):
                if not soa_pair:
                    continue
                pair = _select_soa_pair(module, plan, resolver, f, a, b, pa, pb, la, ca, cb)
                if pair is not None:
                    result[(a.symbol, b.symbol)] = pair
                    used.update((a.symbol, b.symbol))
                continue
            if f.function == module.entry:
                continue
            is_dense = ca['family'] == 'ggml_matvec'
            if (ca['family'] not in ('ggml_matvec','ggml_routed_matvec') or ca['family'] != cb['family']
                    or ca['leaf'] != cb['leaf'] or ca['operands']['x'] != cb['operands']['x']):
                continue
            if is_dense:
                # The compact integer leaf has its own single-output store path;
                # it never consumes second_routed. Leave both launches intact.
                if (not dense or ca['leaf'].get('encoding') != 'Q8_0' or not ca['leaf'].get('q8_scale_blocks')
                        or ca['leaf'].get('compact_q8_integer')
                        or ca['leaf'].get('rows_per_cta',4) != 4 or ca['leaf'].get('row_panels',1) != 1):
                    continue
            elif (not routed or ca['family'] != 'ggml_routed_matvec' or ca['leaf'].get('encoding') != 'IQ4_XS'
                  or not ca['leaf'].get('iq4xs_header_words') or ca['leaf'].get('distinct_inputs')
                  or ca['operands']['ids'] != cb['operands']['ids']):
                continue
            ea, = pa['entry_events']; eb, = pb['entry_events']
            if any(e.get('participation_active') != 'True' or e.get('barrier_before') for e in (ea,eb)):
                continue
            na,nb = (module.node_map[c['call']] for c in (ca,cb))
            if not (na.effect.is_pure and nb.effect.is_pure and na.inputs[0] == nb.inputs[0]
                    and (is_dense or na.inputs[2] == nb.inputs[2]) and na.inputs[1] != nb.inputs[1]):
                continue
            binding = dict(plan.function_map[f.function].values)
            aa,bb = (resolver.accesses(f.function,n,binding) for n in (na,nb))
            if not _independent(aa,bb):
                continue
            frames = [r for r in plan.call_map.values() if r.callee == f.function]
            if not frames or any(r.caller != module.entry or not _independent(
                    resolver.instantiate(r.caller,module.node_map[r.call],aa),
                    resolver.instantiate(r.caller,module.node_map[r.call],bb)) for r in frames):
                continue
            # Both calls use formal frame pointers. Keep one entry event and
            # preserve both existing output addresses and graph-level logical calls.
            # These function calls have exactly workspace and one weight
            # formal. The workspace expression (including its offset-table
            # lookup) must be identical in both frames.
            if ca['signature'].split(', ')[0] != cb['signature'].split(', ')[0]:
                continue
            marker = '.to(tl.pointer_type(tl.uint8)), '
            workspace_a, sep_a, weight_a = ea['arguments'].partition(marker)
            workspace_b, sep_b, weight_b = eb['arguments'].partition(marker)
            if not sep_a or not sep_b or workspace_a != workspace_b or not weight_a or not weight_b:
                continue
            merged = {**ca, 'signature': ca['signature'] + ', _fm_pair_weight',
                      'second_routed': {**cb['operands'], 'weight': '_fm_pair_weight'}}
            event = {**ea, 'arguments': ea['arguments'] + ', ' + weight_b}
            proof = {'inputs': [na.inputs[0]] if is_dense else [na.inputs[0],na.inputs[2]], 'frames': [r.call for r in frames]}
            program = {**pa,'render_calls':[merged],'entry_events':[event]}
            launch = {**la,'logical_symbol':a.symbol,'metax_rematerialized_programs':[a.symbol,b.symbol],
                      'calls':[na.id,nb.id],('dense_q8_pair_proof' if is_dense else 'routed_pair_proof'):proof}
            result[(a.symbol,b.symbol)] = (program,launch)
            used.update((a.symbol,b.symbol))
    return result


def _select_soa_pair(module, plan, resolver, function, a, b, pa, pb, la, ca, cb):
    """Merge adjacent same-shape readers over one activation and route set."""
    family = ca['family']
    routed = family == 'ggml_routed_matvec_batch'
    if (family not in ('ggml_matvec_batch', 'ggml_routed_matvec_batch') or family != cb['family']
            or not ca.get('metax_soa_weights') or not cb.get('metax_soa_weights')
            or ca['metax_soa_weights'] != cb['metax_soa_weights'] or ca['leaf'] != cb['leaf']):
        return None
    leaf = ca['leaf']
    encoding = leaf['encoding']
    if encoding == 'Q5_K' and module.metadata.get('metax_soa_panel16') is True:
        # Q5_K gate/up and key/value are separate in the bounded recipe;
        # materializing two readers in one wrapper exceeded 100 mtregs.
        return None
    virtual = module.metadata.get('metax_q8_virtual_pair') is True and not routed and encoding == 'Q8_0'
    xpose = (module.metadata.get('metax_q8_xpose_pair') is True and not routed
             and encoding == 'Q8_0' and (leaf['n'], leaf['k']) == (512, 2048)
             and leaf.get('batch', 1) in (1, 2, 3, 4))
    mma = ca.get('metax_soa_mma') is True
    if mma != (cb.get('metax_soa_mma') is True) or (mma and ca.get('metax_mma_panels') != cb.get('metax_mma_panels')):
        return None
    if routed:
        if (encoding not in (('IQ4_XS',) if mma else ('IQ4_XS', 'Q5_K')) or not leaf.get('compact_q8k_elements')
                or leaf.get('distinct_inputs') or ca['operands']['ids'] != cb['operands']['ids']):
            return None
    elif not ((encoding == 'Q8_0' and leaf.get('compact_q8_integer'))
              or (not mma and encoding == 'Q5_K' and leaf.get('compact_q8k_elements'))):
        return None
    if (ca['operands']['x'] != cb['operands']['x']
            or ca.get('metax_mma_expert_table') != cb.get('metax_mma_expert_table')):
        return None
    ea, = pa['entry_events']
    eb, = pb['entry_events']
    if any(event.get('participation_active') != 'True' or event.get('barrier_before') for event in (ea, eb)):
        return None
    na, nb = (module.node_map[call['call']] for call in (ca, cb))
    if (not na.effect.is_pure or not nb.effect.is_pure or na.inputs[0] != nb.inputs[0]
            or na.inputs[1] == nb.inputs[1] or routed and na.inputs[2] != nb.inputs[2]):
        return None
    # Restrict the opt-in to expert gate/up pairs. Other same-shape
    # projections need their own numerical qualification with the MMA reader.
    first, second = (name.split('.reshard', 1)[0] for name in (na.inputs[1], nb.inputs[1]))
    suffix = 'exps' if routed else 'shexp'
    if f'_ffn_gate_{suffix}_weight' not in first or f'_ffn_up_{suffix}_weight' not in second:
        return None
    if first.replace(f'_ffn_gate_{suffix}_weight', f'_ffn_up_{suffix}_weight') != second:
        return None
    binding = dict(plan.function_map[function.function].values)
    aa, bb = (resolver.accesses(function.function, node, binding) for node in (na, nb))
    if not _independent(aa, bb):
        return None
    frames = [frame for frame in plan.call_map.values() if frame.callee == function.function]
    if function.function != module.entry and (not frames or any(frame.caller != module.entry or not _independent(
            resolver.instantiate(frame.caller, module.node_map[frame.call], aa),
            resolver.instantiate(frame.caller, module.node_map[frame.call], bb)) for frame in frames)):
        return None
    if ea['arguments'] == eb['arguments'] and ca['signature'] == cb['signature']:
        signature, arguments = ca['signature'], ea['arguments']
        second_weight = cb['operands']['weight']
    else:
        marker = '.to(tl.pointer_type(tl.uint8)), '
        ws_a, sep_a, weight_a = ea['arguments'].partition(marker)
        ws_b, sep_b, weight_b = eb['arguments'].partition(marker)
        if not (sep_a and sep_b and ws_a == ws_b and weight_a and weight_b
                and ca['signature'].split(', ')[0] == cb['signature'].split(', ')[0]):
            return None
        signature = ca['signature'] + ', _fm_pair_weight'
        arguments = ea['arguments'] + ', ' + weight_b
        second_weight = '_fm_pair_weight'
    if mma or virtual or xpose:
        # When only dense transpose is opted in, keep the two independent
        # leaves; the dense body does not write a second output.
        if not routed and ca.get('metax_dense_xpose') and not (virtual or xpose):
            return None
        merged = {**ca, 'signature': signature, 'metax_soa_mma': mma and not (virtual or xpose),
                  **({'metax_q8_virtual_pair': True} if virtual else {}),
                  **({'metax_q8_xpose_pair': True} if xpose else {}),
                  'second_routed': {**cb['operands'], 'weight': second_weight},
                  'second_soa_weights': cb['metax_soa_weights'],
                  **({'metax_soa_second_reader_roots': cb['metax_soa_reader_roots'],
                      'metax_soa_second_reader_call': cb['call']}
                     if 'metax_soa_reader_roots' in cb else {})}
        program = {**pa, 'render_calls': [merged], 'entry_events': [{**ea, 'arguments': arguments}]}
    else:
        # Both leaves use the same native PID geometry, but cover disjoint
        # outputs. Retain their exact (unpaired) reductions and source ABIs.
        # This removes one launch without selecting a different dot algorithm.
        # The second leaf still owns its own LDS staging (unlike MMA pairing).
        program = {**pa, 'render_calls': [ca, cb], 'entry_events': [ea, eb],
                   'metax_batch_pair_ordered': True}
    proof = {'inputs': [na.inputs[0], na.inputs[2]] if routed else [na.inputs[0]],
             'weights': [na.inputs[1], nb.inputs[1]], 'frames': [frame.call for frame in frames]}
    launch = {**la, 'logical_symbol': a.symbol, 'metax_rematerialized_programs': [a.symbol, b.symbol],
              'calls': [na.id, nb.id], 'metax_soa_batch_pair_proof': proof}
    return program, launch
