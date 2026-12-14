# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional C550 ordinary host regions. Does not fuse or skip launches."""
from collections.abc import Mapping
from itertools import groupby

from flagmega.ir.program_execution import CallInvocation, ProgramInvocation, verify_program_execution

from flagmega.errors import CodegenError
from flagmega.ir import MemoryAccessMode, verify_buffer_plan
from flagmega.passes.tir.bufferize.synchronization import (
    CallAccessResolver, _hazard_requirement, _node_accesses, plan_memory_synchronization,
)

FLAG = 'metax_no_graph_regions'
SCHEMA = 'flagmega.metax-ordinary-regions/v1'


def _plain(x):
    if isinstance(x, Mapping):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def describe_regions(module, desc):
    """Preserve structured calls as host regions, or find one direct-root cut."""
    if (module.stage != 'bufferized_tir' or module.metadata.get('floating_point_contract') != 'strict'
            or (desc.get('platform'), desc.get('target_architecture')) != ('metax', 'c550')
            or desc.get('kernel_program_schema') != 'flagmega.kernel-programs/v6-structured'):
        raise CodegenError('C550 dual-region plan requires verified strict ordinary terminal IR.')
    plan = verify_buffer_plan(module)
    sync = _plain(plan_memory_synchronization(module, plan).to_data())
    if sync != _plain(module.metadata.get('memory_synchronization')) or any(
            event['scope'] == 'device' for event in sync['events']):
        raise CodegenError('C550 dual-region plan has stale synchronization or device effects.')
    rows = desc['kernels']
    if len(rows) < 2 or any(row.get('invocation_kind') != 'program'
                            or row.get('requires_grid_wide_sync') is not False
                            or row.get('stream_index') is not None or row.get('launch_recipe')
                            for row in rows):
        raise CodegenError('C550 host regions require ordinary sequential program invocations.')
    execution = verify_program_execution(module)
    functions = {f.function: f.steps for f in execution.functions}
    requests = {p['symbol']: p for p in module.metadata['kernel_program_partition']}
    resolver = CallAccessResolver(module, plan, _node_accesses)
    instances = []

    def walk(fn, path=()):
        for step in functions[fn]:
            if isinstance(step, CallInvocation):
                binding = plan.call_map.get(step.call)
                if binding is None or (binding.caller, binding.callee) != (fn, step.callee):
                    raise CodegenError('C550 host region caller-frame identity mismatch.')
                walk(step.callee, (*path, step.call))
            elif isinstance(step, ProgramInvocation):
                instances.append((fn, path, step.symbol))
            else:
                raise CodegenError('C550 host regions do not yet support loop-carried invocations.')

    walk(module.entry)
    from flagmega.codegen.triton.programs.metax_scalar_rematerialization import transformed_instances
    instances = transformed_instances(module, instances, rows)
    if 'metax_cross_frame_scalar' in module.metadata or any('metax_cross_frame_scalar_envelope' in r for r in rows):
        from flagmega.codegen.triton.programs.metax_cross_frame_scalar import fold_envelopes
        instances = fold_envelopes(module, instances, rows)
    effects, phases = [], []
    key = lambda row: (tuple(row['call_path']), row.get('logical_symbol', row['entry_symbol']))
    row_groups = tuple((k, tuple(v)) for k, v in groupby(rows, key))
    if len(row_groups) != len(instances):
        raise CodegenError('C550 physical rows do not cover the typed program execution exactly.')
    physical_start = 0
    for (fn, path, envelope), ((actual_path, actual_symbol), group) in zip(instances, row_groups, strict=True):
        symbol = envelope[-1]
        calls = tuple(call for member in envelope if isinstance(member, str) for call in requests[member]['calls'])
        phase_names = tuple(row.get('kernel_phase') for row in group)
        if ((actual_path, actual_symbol) != (path, symbol)
                or any(tuple(row['calls']) != calls for row in group)
                or phase_names not in ((None,), ('partials', 'finalize'), ('write',), ('write', 'advance'))):
            raise CodegenError('C550 physical phase order or program identity changed.')
        if len(group) > 1 or phase_names != (None,):
            phases.append(dict(path=list(path), program=symbol, physical_phases=list(phase_names),
                               proof='verified kernel phase ABI, indivisible host region'))
        bindings = dict(plan.function_map[fn].values)
        access = tuple(a for call in calls for a in resolver.accesses(fn, module.node_map[call], bindings))
        for call in reversed(path):
            access = resolver.instantiate(plan.call_map[call].caller, module.node_map[call], access)
        for moved in (item for item in envelope if not isinstance(item, str)):
            old_fn, old_path, old_symbol = moved
            extra = tuple(a for cid in requests[old_symbol]['calls'] for a in resolver.accesses(
                old_fn, module.node_map[cid], dict(plan.function_map[old_fn].values)))
            for caller in reversed(old_path):
                extra = resolver.instantiate(plan.call_map[caller].caller, module.node_map[caller], extra)
            access = (*extra, *access)
        if not access or any(a.offset < 0 or a.nbytes <= 0 for a in access):
            raise CodegenError('C550 host region requires bounded physical effects for each invocation.')
        # Keep a conservative logical-call envelope for physical phases. No
        # host cut splits the envelope or treats its writes as duplicated.
        effects.append((physical_start, path, access))
        physical_start += len(group)

    def dependencies(effect_regions):
        by_pool = {}
        for (idx, path, accesses), region in zip(effects, effect_regions, strict=True):
            for a in accesses:
                by_pool.setdefault(a.physical_id, []).append((idx, region, a))
        witnesses, raw = set(), False
        for pool, records in by_pool.items():
            # Scan in physical-address order, not quadratic across all roots.
            records.sort(key=lambda r: r[2].offset)
            for i, x in enumerate(records):
                for j in range(i + 1, len(records)):
                    y = records[j]
                    if y[2].offset >= x[2].offset + x[2].nbytes:
                        break
                    if x[1] == y[1]:
                        continue
                    (li, lr, a), (ri, rr, b) = (x,y) if x[0] < y[0] else (y,x)
                    aw, bw = (bool(v.effect.physical_mode & MemoryAccessMode.WRITE) for v in (a,b))
                    if not (aw or bw):
                        continue
                    scope = _hazard_requirement(a,b)[0]
                    if scope == 'device' or any(v.sharing_scope.value == 'block' for v in (a,b)):
                        raise CodegenError('C550 publication cannot hand off peer or CTA-private bytes.')
                    raw |= aw and bool(b.effect.physical_mode & MemoryAccessMode.READ)
                    lo, hi = max(a.offset,b.offset), min(a.offset+a.nbytes,b.offset+b.nbytes)
                    witnesses.add((li,ri,a.storage,pool,lo,hi-lo,a.mode,b.mode,scope))
        return [list(w) for w in sorted(witnesses)] if raw else []

    if any(path for _, path, _ in effects):
        paths = [path for _, path, _ in effects]
        region_ids, boundaries, path_groups = [], [0], []
        prev = paths[0]
        for start, path, _ in effects:
            if path != prev:
                boundaries.append(start)
                path_groups.append(list(prev))
                prev = path
            region_ids.append(len(boundaries)-1)
        path_groups.append(list(prev))
        live = dependencies(region_ids)
    else:
        for cut in range(1, len(effects)):
            live = dependencies([int(i >= cut) for i in range(len(effects))])
            if live:
                break
        boundaries, path_groups = [0, cut], [[], []]
    if not live:
        raise CodegenError('C550 host region plan found no physical producer/consumer cut.')
    def region(start, end, path):
        return dict(mode='ordinary', path=path, start=start, stop=end, launches=[
            {k: _plain(row[k]) for k in ('symbol', 'entry_symbol', 'grid', 'num_warps', 'argument_bindings')}
            for row in rows[start:end]])
    return dict(schema=SCHEMA, stream_policy='same-current-stream/noncapture',
                regions=[region(a,b,p) for a,b,p in zip(boundaries, (*boundaries[1:],len(rows)),path_groups,strict=True)],
                wave_size=64, launch_count=len(rows), boundary_effects=live, phase_envelopes=phases,
                counts=dict(ordinary=len(rows), cooperative=0))


def verify_regions(module, descriptor):
    """Do not use a manifest's self-authored proof or altered ABI."""
    from flagmega.codegen.triton.tir_package import describe_tir_package
    actual = descriptor.get(FLAG)
    if module.metadata.get(FLAG) is not True:
        if FLAG in descriptor or FLAG in module.metadata:
            raise CodegenError('C550 dual-region option differs between IR and artifact.')
        return None
    rebuilt = describe_tir_package(module, specialize_readonly_layout=True)
    expected = rebuilt[FLAG]
    import json
    fields = ('kernels', 'kernel_program_schema', 'signature_arguments', 'runtime_binding',
              'triton_readonly_device_layout', 'function_offset_tables')
    if (json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True)
            or any(json.dumps(_plain(descriptor.get(k)), sort_keys=True)
                   != json.dumps(_plain(rebuilt.get(k)), sort_keys=True) for k in fields)):
        raise CodegenError('C550 dual-region artifact differs from its verified physical plan.')
    return expected
