# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Experimental ordinary rematerialization of a privately consumed scalar."""
from flagmega.errors import CodegenError
from flagmega.ir import MemoryAccessMode as Mode, verify_buffer_plan
from flagmega.ir.program_execution import ProgramInvocation, verify_program_execution
from flagmega.passes.tir.bufferize.synchronization import CallAccessResolver, _node_accesses

FLAG = 'metax_rematerialize_scalar'


def _overlap(a, b):
    return (a.physical_id == b.physical_id and max(a.offset, b.offset) <
            min(a.offset + a.nbytes, b.offset + b.nbytes))


def _range(a):
    return (a.physical_id, a.offset, a.nbytes)


def _prove(access_a, access_b):
    """Physical footprint proof, also applied after every frame instantiation."""
    reads = [a for a in access_a if a.effect.physical_mode == Mode.READ]
    writes = [a for a in access_a if a.effect.physical_mode == Mode.WRITE]
    if len(reads) != 1 or len(writes) != 1 or len(access_a) != 2:
        return False
    src, scalar = reads[0], writes[0]
    if (not 0 < src.nbytes <= 1024 or src.owner_stride_bytes != 4 or scalar.nbytes != 4
            or scalar.owner_stride_bytes or scalar.storage != 'workspace' or src.storage != 'workspace'
            or src.sharing_scope.value != 'chip' or scalar.sharing_scope.value != 'chip'
            or src.is_reference or scalar.is_reference or _overlap(src, scalar)):
        return False
    hits = [a for a in access_b if _overlap(a,scalar)]
    if (len(hits) != 1 or hits[0].effect.physical_mode != Mode.READ or _range(hits[0]) != _range(scalar)
            or hits[0].buffer != scalar.buffer or any(a.is_reference for a in access_b)
            or any(_overlap(a, src) and a.effect.physical_mode & Mode.WRITE for a in access_b)):
        return False
    # The scalar stays canonical and has its original one writer; readers
    # outside the region still happen after kernel completion. A later alias
    # cannot justify moving the publication earlier (we never move it earlier).
    return True


def select(module, requests, templates):
    if module.metadata.get(FLAG) is not True:
        return {}
    if module.metadata.get('target') != 'metax-c550' or module.metadata.get('floating_point_contract') != 'strict':
        raise CodegenError('Scalar rematerialization requires strict ordinary C550.')
    bp = verify_buffer_plan(module)
    finder = CallAccessResolver(module, bp, _node_accesses)
    chosen = {}
    execution = verify_program_execution(module)
    adjacent = {(f.function,a.symbol,b.symbol) for f in execution.functions for a,b in zip(f.steps,f.steps[1:])
                if isinstance(a,ProgramInvocation) and isinstance(b,ProgramInvocation)}
    for a,b in zip(requests, requests[1:]):
        if (a['function'] != b['function'] or a['function'] == module.entry
                or (a['function'],a['symbol'],b['symbol']) not in adjacent):
            continue
        fn = a['function']
        if len(templates[a['symbol']]) != 1 or len(templates[b['symbol']]) != 1:
            continue
        (pa,la), (pb,lb) = (templates[k['symbol']][0] for k in (a,b))
        if (len(pa['render_calls']) != 1 or len(pb['render_calls']) != 1 or la['grid'] != lb['grid']
                or la['num_warps'] != lb['num_warps'] or any(x.get('requires_grid_wide_sync') or x.get('kernel_phase')
                                                         for x in (la,lb))
                or any(x.get('device_functions') or x.get('pipeline_schedule') or x.get('tasks_per_owner',1)!=1
                       or len(x['entry_events'])!=1 or x['entry_events'][0]['kind']!='tir.kernel_call'
                       or x['entry_events'][0].get('barrier_before')
                       or x['entry_events'][0].get('participation_active')!='True' for x in (pa,pb))):
            continue
        ca, cb = pa['render_calls'][0], pb['render_calls'][0]
        leaves = ca.get('leaves', ())
        # Renderer interface support is independent of dependency selection:
        # any verified typed scalar producer with this reusable Boxing leaf
        # and consumer with the scalar-stat slot can participate.
        if len(leaves)!=1 or 'stats_square_sum_offset' not in cb or cb.get('use_mean') is not False:
            continue
        leaf, = leaves
        if (leaf.get('remote_source') or leaf.get('capacity')!=1 or leaf.get('tile')!=1 or not leaf.get('reduction')
                or leaf.get('output_type')!='tl.float32' or leaf.get('accumulator_type')!='tl.float32'
                or leaf.get('owner_stride')!=1 or not 0 < leaf.get('partial_owner_count',0) <=256
                or leaf.get('partial_owner_count') != leaf.get('partial_owner_tile')
                or leaf.get('writer_active') in (None,'True','False') or ca['arguments']!=['workspace']
                or any(c.get('internal_grid_barriers') or c.get('descriptor_parameters') for c in (ca,cb))):
            continue
        scope = dict(bp.function_map[fn].values)
        aa,bb=(finder.accesses(fn,module.node_map[c['call']],scope) for c in (ca,cb))
        if not _prove(aa,bb):
            continue
        scalar=next(x for x in aa if x.effect.physical_mode==Mode.WRITE)
        src=next(x for x in aa if x.effect.physical_mode==Mode.READ)
        a_desc, b_desc = (bp.buffer_map[x.buffer] for x in (src,scalar))
        from math import prod
        sd, dd = a_desc.distributed_type, b_desc.distributed_type
        if (sd is None or dd is None or any(x.alias is not None for x in (a_desc,b_desc))
                or sd.partial is None or sd.partial.reduce_op.value != 'sum' or dd.partial is not None
                or sd.placement != dd.placement or sd.exclusive is not None or dd.exclusive is not None
                or sd.partial.axes != tuple(range(len(sd.placement.hierarchy)))
                or sd.placement.hierarchy_levels != 'b'*len(sd.placement.hierarchy)
                or prod(sd.placement.hierarchy)*4 != src.nbytes or list(lb['grid']) != [prod(sd.placement.hierarchy),1,1]):
            continue
        readers=[c for c in cb['inputs'] if c['formal']=='stats']
        if len(readers)!=1 or [x['abi']['buffer'] for x in readers[0]['buffers']]!=[scalar.buffer]:
            continue
        if pa['signature_arguments']!=pb['signature_arguments'] or pa['typed_signature_arguments']!=pb['typed_signature_arguments']:
            continue
        frames=[]
        for frame in bp.call_map.values():
            if frame.callee!=fn:
                continue
            if frame.caller!=module.entry:
                break
            node=module.node_map[frame.call]
            aa2,bb2=(finder.instantiate(frame.caller,node,x) for x in (aa,bb))
            if not _prove(aa2,bb2):
                break
            frames.append(frame.call)
        else:
            if not frames:
                continue
            # A single writer of the exact canonical scalar is retained by the
            # original leaf predicate. Its local return replaces only the load.
            helper=ca['symbol']+'_rematerialize'
            ap={**ca,'metax_local_scalar':helper}
            bp2={**cb,'metax_local_scalar':helper}
            group=[a['symbol'],b['symbol']]
            merged={**pb,'render_calls':[ap,bp2]}
            row={**lb,'logical_symbol':b['symbol'],'metax_rematerialized_programs':group,
                 'calls':[*a['calls'],*b['calls']]}
            chosen[(a['symbol'],b['symbol'])]=(merged,row)
    if not chosen:
        raise CodegenError('No strictly proved ordinary scalar rematerialization boundary.')
    return chosen


def transformed_instances(module, instances, rows):
    groups = {(tuple(row['call_path']), tuple(row['metax_rematerialized_programs']))
              for row in rows if 'metax_rematerialized_programs' in row}
    if module.metadata.get(FLAG) is not True and module.metadata.get('metax_compact_ordinary_regions') is not True and groups:
        raise CodegenError('Unexpected scalar rematerialization envelope.')
    seq = []
    i = 0
    while i < len(instances):
        fn, path, sym = instances[i]
        if i+1 < len(instances):
            nf, np, ns = instances[i+1]
            key = (path,(sym,ns))
            if (nf,np)==(fn,path) and key in groups:
                groups.remove(key)
                seq.append((fn,path,(sym,ns)))
                i+=2
                continue
        seq.append((fn,path,(sym,)))
        i+=1
    if groups:
        raise CodegenError('Invalid scalar rematerialization envelope.')
    return seq
