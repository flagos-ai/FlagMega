# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Double ordinary workgroups for a proved wide full-K independent row GEMV."""
from itertools import product
from math import prod

from flagmega.errors import CodegenError
from flagmega.ir import DistributedType, local_shard_descriptor, type_from_data
from flagmega.ir.distributed_type import BlockCyclicSplit, SBPSplit

FLAG = 'metax_wide_dense_tasks'
COUNT = 'metax_wide_dense_task_count'
WIDE_TASK_COUNT = 2


def task_count(metadata, *, error=CodegenError):
    """Keep legacy explicit 2 equivalent to the enabled default, not a tuning knob."""
    enabled = metadata.get(FLAG, False)
    count = metadata.get(COUNT, WIDE_TASK_COUNT)
    if type(enabled) is not bool:
        raise error(f'C550 {FLAG} must be a boolean.')
    if type(count) is not int or count != WIDE_TASK_COUNT or (COUNT in metadata and not enabled):
        raise error(f'C550 {COUNT} requires enabled wide tasks and count {WIDE_TASK_COUNT}.')
    return WIDE_TASK_COUNT if enabled else 1


def _is_pointwise_roundtrip(call):
    attrs = call['semantic_attrs']
    ops = attrs.get('post_ops', ())
    if attrs.get('output_data_type') != 'bfloat16' or len(ops) != 1:
        return False
    graph = ops[0].get('$fusion', {})
    nodes = graph.get('nodes', ())
    if len(nodes) != 2:
        return False
    src, cast = nodes
    a, b = src['type'], cast['type']
    return (src['op'] == 'builtin.var' and cast['op'] == 'tensors.cast'
            and list(cast['inputs']) == [src['id']] and graph['output'] == cast['id']
            and cast['effect']['kind'] == 'pure' and a['shape'] == b['shape']
            and a['layout'] == b['layout'] and a['dtype'].get('lanes') == b['dtype'].get('lanes')
            and a['dtype'].get('elem_type') == 'bfloat16' and b['dtype'].get('elem_type') == 'float32')


def project_wide_dense(module, program, launch):
    tasks = task_count(module.metadata)
    if tasks == 1:
        return program, launch
    if module.metadata.get('floating_point_contract') != 'strict':
        raise CodegenError('Wide C550 tasks require strict floating point.')
    calls = program['render_calls']
    if (len(calls) != 1 or calls[0]['family'] != 'dense_matmul'
            or calls[0]['variant'] != 'packed_k_major_gemv'):
        return program, launch
    call, = calls
    n, tile = call['local_n_capacity'], call['tile_n']
    if n < 8 * tile:
        return program, launch
    ev = program['entry_events']
    if (len(ev) != 1 or ev[0]['kind'] != 'tir.kernel_call' or ev[0].get('barrier_before')
            or ev[0].get('participation_active') != 'True' or program['device_functions']
            or program.get('pipeline_schedule') or launch.get('requires_grid_wide_sync')
            or launch.get('launch_recipe') or launch.get('task_owner_partition')
            or call['local_m_capacity'] != 1 or call['block_k'] != 64
            or call['local_k_capacity'] != call['global_k_size'] or not call['global_k_size'] % 64 == 0
            or call.get('weight_tile_prefetch')
            or (call.get('fusion_post_lines') and not _is_pointwise_roundtrip(call))
            or any(call.get(x) for x in ('workspaces','shared_workspaces','descriptor_parameters','pipeline_channels'))):
        raise CodegenError('Wide C550 task partition is not an independent full-K row GEMV.')
    inputs = [b['abi'] for entry in call['inputs'] for b in entry['buffers']]
    outs = [b['abi'] for entry in call['outputs'] for b in entry['buffers']]
    if (len(inputs) != 2 or len(outs) != 1 or any(
            a.get('memory_sharing_scope') != 'chip' or a.get('pool_scope_stride_bytes')
            or a.get('view_byte_offset') is not None or a.get('alias') for a in (*inputs,*outs))
            or [x['storage'] for x in inputs] != ['workspace','rdata'] or outs[0]['storage'] != 'output'
            or outs[0]['storage_kind'] != 'canonical_global'):
        raise CodegenError('Wide C550 tasks require a separate canonical output, readonly weights and chip-local roots.')
    abi, = outs
    dt = type_from_data(abi['distributed_type'])
    if not isinstance(dt,DistributedType) or dt.partial is not None or dt.exclusive is not None:
        raise CodegenError('Wide C550 tasks require a fully published output distribution.')
    hierarchy = dt.placement.hierarchy
    owners = prod(hierarchy)
    policy = dt.axis_policies[-1]
    if (dt.placement.hierarchy_levels != 'b'*len(hierarchy) or launch['grid'] != [owners,1,1]
            or not isinstance(policy, SBPSplit) or len(policy.stages)!=1):
        raise CodegenError('Wide C550 tasks require an ordinary complete one-dimensional row grid.')
    stage, = policy.stages
    if (stage.hierarchy_axes != tuple(range(len(hierarchy))) or not isinstance(stage.distribution, BlockCyclicSplit)
            or stage.distribution.block_size != 1 or dt.tensor.shape[0].fixed_value != 1):
        raise CodegenError('Wide C550 tasks require verified disjoint block-cyclic row owners.')
    lanes = abi['scalar_lane_count']
    expected = dt.tensor.shape[-1].fixed_value * lanes
    coverage = set()
    for coords in product(*(range(x) for x in hierarchy)):
        shard = local_shard_descriptor(dt, coords)
        capacity = shard.local_capacity_shape[-1].fixed_value * lanes
        active = shard.active_shape[-1].fixed_value
        if capacity != n:
            raise CodegenError('Wide C550 tasks cannot prove the local row tile capacity.')
        for i in range(active):
            row = shard.axes[-1].map_local_to_global(i).fixed_value * lanes
            for idx in range(row,row+lanes):
                if idx in coverage:
                    raise CodegenError('Wide C550 tasks overlap canonical output rows.')
                coverage.add(idx)
    if len(coverage) != expected or min(coverage) != 0 or max(coverage) != expected-1:
        raise CodegenError('Wide C550 tasks do not completely cover the canonical output.')
    # Mapping tile→tile%tasks retains the exact original tile boundaries. The final
    # partial tile still uses the unchanged local/physical tail mask.
    return ({**program,'tasks_per_owner':tasks,'render_calls':[{**call, 'metax_wide_dense_tasks':tasks}]},
            {**launch,'grid':[owners*tasks,1,1]})
