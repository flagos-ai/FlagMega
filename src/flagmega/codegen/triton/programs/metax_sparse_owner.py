# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""C550 compact launch for the reviewed ordinary paged-attention combine."""
from itertools import combinations
from math import prod

from flagmega.ir import kernel_dispatch_of, verify_buffer_plan
from flagmega.passes.tir.bufferize.synchronization import CallAccessResolver, _node_accesses

KEY = 'metax_sparse_owner_projection'
FLAG = 'metax_sparse_owner_grid'


def plan_sparse_owner_grid(descriptor, *, enabled=False):
    """Legacy descriptor-only entry cannot authorize physical projection."""
    return None


def _head_partition(dist, hierarchy):
    if not dist or dist['placement'].get('hierarchy_levels') != 'bb' or tuple(
            dist['placement']['hierarchy']) != hierarchy or dist.get('exclusive') is not None:
        return False
    policies = dist['axis_policies']
    if len(policies) != 3 or policies[0]['kind'] != 'broadcast' or policies[2]['kind'] != 'broadcast':
        return False
    stages = policies[1].get('stages', ())
    return (policies[1]['kind'] == 'split' and len(stages) == 1
            and tuple(stages[0]['hierarchy_axes']) == (1,)
            and stages[0]['distribution'] == {'kind': 'contiguous', 'granularity': {'kind': 'fixed', 'value': 1}})


def project_combine(module, function, program, launch, buffer_plan=None):
    """Prove the real selected one-call kernel before projecting either consumer."""
    from flagmega.codegen.triton.renderers.distributed.boxing import _WriterElection, _distributed_writer_election
    if (len(program['render_calls']) != 1 or len(program['entry_events']) != 1 or program['device_functions']
            or program.get('pipeline_schedule') or program.get('mesh_context') or program.get('scoped_entry_arguments')
            or program.get('tasks_per_owner', 1) != 1 or launch.get('requires_grid_wide_sync')
            or any(k in launch for k in ('launch_recipe', 'depends_on', 'execution_mesh', 'task_owner_partition'))):
        return None
    c, = program['render_calls']; event, = program['entry_events']
    if (c['implementation'] != 'tir.paged_attention_combine.decode' or c['semantic_op'] != 'ftt.paged_attention_combine'
            or (c['family'], c['variant']) != ('paged_attention_combine', 'decode')
            or event['kind'] != 'tir.kernel_call' or event['symbol'] != c['symbol'] or event['call'] != c['call']
            or event.get('barrier_before') or event.get('participation_active') != 'True'
            or any(c.get(k) for k in ('workspaces', 'shared_workspaces', 'descriptor_parameters', 'pipeline_channels',
                                     'internal_grid_barriers', 'host_tensor_descriptor_requests'))):
        return None
    e = c.get('canonical_writer_election')
    if type(e) is not _WriterElection or len(e.hierarchy) != 2 or e.split_axes != (1,) or len(e.redundant) != 1:
        return None
    y, x = e.hierarchy
    axis, _, shift = e.redundant[0]
    if (axis != 0 or min(y,x) <= 1 or launch['grid'] != [y*x,1,1]
            or c.get('writer_active') != e.predicate() or c['context_shards'] != y
            or tuple(c['semantic_attrs']['layout']) != ('seq','head','dim')
            or c['semantic_attrs']['split_hierarchy_axis'] != 0):
        return None
    n = module.node_map.get(c['call'])
    if n is None or n.op != 'tir.call' or n.effect.kind.value != 'pure':
        return None
    dispatch = kernel_dispatch_of(module.kernel_callable_map[n.attrs['callee']])
    names = ('max_state','sum_state','acc_state')
    if (dispatch is None or dispatch.microkernel is None
            or dispatch.microkernel.implementation != c['implementation'] or dispatch.microkernel.requires
            or dispatch.effect_kind != 'pure' or dispatch.effect_resource is not None or dispatch.workspaces
            or dispatch.inplace_alias_candidates or tuple(dispatch.reads) != names or tuple(dispatch.writes) != ('result',)):
        return None
    roles = (*c['inputs'], *c['outputs'])
    if tuple(a['formal'] for a in roles) != (*names,'result') or any(len(a['buffers']) != 1 for a in roles):
        return None
    bs = [a['buffers'][0] for a in roles]
    plan = buffer_plan if buffer_plan is not None else verify_buffer_plan(module)
    resolver = CallAccessResolver(module, plan, _node_accesses)
    raw_accesses = resolver.accesses(function, n, dict(plan.function_map[function].values))
    accesses = {a.buffer: a for a in raw_accesses}
    if set(accesses) != {b['actual'] for b in bs} or len(raw_accesses) != 4 or len(accesses) != 4:
        return None
    from flagmega.codegen.triton.abi.call_abi import describe_local_buffer_abi
    output_abi = describe_local_buffer_abi(plan.buffer_map[bs[-1]['actual']])
    if e != _distributed_writer_election(output_abi):
        return None
    output_shape = bs[-1]['abi']['logical_shape']
    output_lanes = bs[-1]['abi']['scalar_lane_count']
    for b, reduction, mode in zip(bs, ('max','sum','sum',None), ('read','read','read','write'), strict=True):
        abi = b['abi']; d = abi.get('distributed_type'); a = accesses[b['actual']]
        rebuilt = describe_local_buffer_abi(plan.buffer_map[b['actual']])
        for field in ('distributed_type', 'logical_shape', 'local_capacity_shape', 'scalar_storage_strides',
                      'active_shape_expressions', 'storage_kind', 'physical_buffer'):
            if abi.get(field) != rebuilt.get(field):
                return None
        if (not _head_partition(d,e.hierarchy) or abi['memory_sharing_scope'] != 'chip' or a.sharing_scope.value != 'chip'
                or a.mode != mode or a.is_reference or a.owner_stride_bytes and reduction is None
                or a.effect.kind.value != 'direct' or a.effect.owner_access.value != ('partial_group' if reduction else 'local')
                or a.effect.access_domain.kind.value != 'all_blocks' or a.effect.field_effects or a.requires_full_chip
                or abi.get('view_byte_offset') is not None or abi.get('pool_scope_stride_bytes')
                or plan.buffer_map[b['actual']].alias is not None
                or abi.get('owner_count') != x*y or abi.get('placement_owner_count') != x*y):
            return None
        shape = abi['logical_shape']; local = abi['local_capacity_shape']; part = d.get('partial')
        if (len(shape) != 3 or min(shape) <= 0 or shape[1] != x or tuple(local) != (shape[0],1,shape[2])
                or any(str(n) != s for n,s in zip(local,abi['active_shape_expressions'],strict=True))):
            return None
        lanes = abi['scalar_lane_count']; per = prod(local)*lanes
        dims = (*((shape if reduction is None else local)[:-1]),
                (shape if reduction is None else local)[-1] * lanes)
        if tuple(abi['scalar_storage_strides']) != (dims[1]*dims[2], dims[2], lanes):
            return None
        if reduction:
            expected_dim = output_shape[2]*output_lanes if b['formal'] == 'acc_state' else 1
            if (shape != (output_shape[0], x, expected_dim) or lanes != 1 or abi['scalar_dtype'] != 'float32'
                    or not part or tuple(part['axes']) != (0,) or part['reduce_op'] != reduction
                    or abi['storage_kind'] != 'compact_per_owner' or abi['component_stride_scalar_elements'] != per
                    or a.nbytes != per*x*y*abi['scalar_itemsize']):
                return None
        elif (part is not None or abi['storage_kind'] != 'canonical_global' or abi['coordinate_space'] != 'canonical_global'
              or c['local_capacity'] != per or a.nbytes != per*x*abi['scalar_itemsize']):
            return None
    for a,b in combinations(accesses.values(),2):
        if a.physical_id == b.physical_id and a.storage == b.storage and max(a.offset,b.offset) < min(a.offset+a.nbytes,b.offset+b.nbytes):
            return None
    proof = dict(kind='canonical-combine-writer/v1', logical_shape=[y,x], shift=shift,
                 offsets=[x*((shift+p)%y)+p for p in range(x)])
    return ({**program, KEY:proof}, {**launch, KEY:proof, 'grid':[x,1,1]})


def verify_sparse_sources(artifact, module, codegen):
    """Re-render this opt-in artifact before loading generated Python."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from flagmega.artifacts.program_sources import program_source_records
    from flagmega.artifacts.manifest import resolve_artifact_path
    from flagmega.codegen.triton import render_triton_package
    from flagmega.errors import ArtifactError, CodegenError

    if module.metadata.get(FLAG) is not True and module.metadata.get('metax_compact_ordinary_regions') is not True:
        raise ArtifactError('C550 projection requires its verified terminal option.')
    with TemporaryDirectory(prefix='flagmega-sparse-verify-') as staging:
        try:
            rebuilt = render_triton_package(module, staging)
        except CodegenError as error:
            raise ArtifactError('Unable to reproduce the sparse C550 artifact.') from error
        if (codegen.get('kernels') != rebuilt.get('kernels')
                or codegen.get('source_sha256') != rebuilt.get('source_sha256')
                or resolve_artifact_path(artifact, codegen['source']).read_bytes()
                   != (Path(staging) / rebuilt['source']).read_bytes()):
            raise ArtifactError('Sparse C550 source or invocation differs from verified TIR.')
        actual = {row['symbol']: row for row in program_source_records(codegen)}
        expected = {row['symbol']: row for row in program_source_records(rebuilt)}
        if actual.keys() != expected.keys() or any(
                actual[name]['source_sha256'] != r['source_sha256']
                or resolve_artifact_path(artifact, actual[name]['source']).read_bytes()
                   != (Path(staging) / r['source']).read_bytes() for name,r in expected.items()):
            raise ArtifactError('Sparse C550 split source differs from verified TIR.')
