# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
# Derived from FlagTree; see LICENSE.metax-upstream.txt.
"""Physical launch boundaries for calls with an explicit workspace phase ABI.

This is deliberately a small allowlist, not a generic barrier-removal pass.
Every supported template stores its cross-phase state in existing buffers;
QKV additionally keeps the old sequence-length epoch alive until all writes
finish. The structured runner launches these entries on the same stream.
"""
from copy import deepcopy

from flagmega.errors import CodegenError


_PHASES = {
    ('greedy_sample', 'distributed_argmax'): ('partials', 'finalize'),
    ('qkv_rope_with_cache', 'decode'): ('write', 'advance'),
    ('gather_reduce_qkv_rope_with_cache', 'decode'): ('write', 'advance'),
}


def physical_kernel_phases(program, launch, *, platform):
    if platform != 'metax':
        return ((program, launch),)
    calls, events = program['render_calls'], program['entry_events']
    if not launch['requires_grid_wide_sync'] and not any(
            (c['family'], c['variant']) in (*_PHASES, ('paged_attention_combine', 'decode')) for c in calls):
        return ((program, launch),)
    if (len(calls) != 1 or len(events) != 1 or program['device_functions']
            or program.get('pipeline_schedule') or launch.get('launch_recipe')
            or events[0]['kind'] != 'tir.kernel_call' or events[0].get('barrier_before')
            or events[0].get('participation_active') != 'True'):
        raise CodegenError('MetaX phase splitting requires one unpredicated workspace-backed call.')
    call = calls[0]
    identity = f"tir.{call['family']}.{call['variant']}"
    if call.get('implementation') != identity:
        raise CodegenError('MetaX phase ABI requires the reviewed implementation identity.')
    buffers = [b['abi'] for role in ('inputs', 'outputs', 'workspaces')
               for arg in call.get(role, ()) for b in arg['buffers']]
    if (not buffers or any(x.get('pool_scope_stride_bytes') or x.get('view_byte_offset') is not None
                           or x.get('memory_sharing_scope') != 'chip' for x in buffers)):
        raise CodegenError('MetaX phases cannot publish CTA-private or dynamically sliced buffers.')
    if identity == 'tir.greedy_sample.distributed_argmax':
        partials = {a['formal']: a['buffers'] for a in call.get('workspaces', ())}
        if set(partials) != {'partial_max', 'partial_index'} or any(
                len(parts) != 1 or parts[0]['abi']['storage'] != 'workspace'
                or not parts[0]['abi']['pooled'] for parts in partials.values()):
            raise CodegenError('MetaX argmax requires two published global partial buffers.')
    # Boxing consumes global partials produced by the preceding launch. Its
    # grid_sync capability requirement describes that incoming completion;
    # the gather template itself has no internal rendezvous.
    if ((call['family'], call['variant']) in {
            ('distributed_boxing', 'gather_reduce_scatter'), ('paged_attention_combine', 'decode')}
            and call.get('internal_grid_barriers') == 0):
        if call['family'] == 'paged_attention_combine':
            verify_combine_writer(call, launch)
        return ((program, {**launch, 'requires_grid_wide_sync': False}),)
    phases = _PHASES.get((call['family'], call['variant']))
    if phases is None or call.get('internal_grid_barriers', call.get('facts', {}).get('internal_grid_barriers')) != 1:
        raise CodegenError(f"No kernel-boundary phase ABI for {call['family']}/{call['variant']}.")
    result = []
    for phase in phases:
        physical = deepcopy(program)
        physical.update(symbol=f"{program['symbol']}__{phase}", logical_symbol=program['symbol'])
        physical['render_calls'][0]['kernel_phase'] = phase
        physical['entry_events'][0]['symbol'] += '__' + phase
        result.append((physical, {**launch, 'symbol': physical['symbol'],
                                 'requires_grid_wide_sync': False, 'kernel_phase': phase,
                                 'logical_symbol': program['symbol']}))
    return tuple(result)


def verify_combine_writer(call, launch):
    """Reuse the canonical writer proof of the full-grid typed renderer.

    No source index or writer mask is parsed; host phases do not remap CTAs.
    The portable combine renderer checks its split axis and derives all
    owner coordinates, masks and stores from the verified buffer ABI.
    """
    outputs = call.get('outputs', ())
    if len(outputs) != 1 or len(outputs[0]['buffers']) != 1:
        raise CodegenError('MetaX combine needs one typed output buffer.')
    result = outputs[0]['buffers'][0]['abi']
    dist = result.get('distributed_type')
    if result.get('memory_sharing_scope') != 'chip' or result.get('storage_kind') != 'canonical_global':
        raise CodegenError('MetaX combine requires canonical chip-local output.')
    if dist is None:
        if launch['grid'] != [1, 1, 1]:
            raise CodegenError('MetaX combine cannot replicate an untyped output across blocks.')
        return
    from math import prod
    placement = dist['placement']
    hierarchy = placement['hierarchy']
    if (not hierarchy or any(type(x) is not int or x < 1 for x in hierarchy)
            or placement['hierarchy_levels'] != 'b' * len(hierarchy)
            or launch['grid'] != [prod(hierarchy), 1, 1]
            or dist.get('partial') is not None):
        raise CodegenError('MetaX combine requires its complete verified block-only output mesh.')
