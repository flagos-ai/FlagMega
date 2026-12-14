# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from flagmega.codegen.triton.programs.metax_dense_tasks import FLAG, project_wide_dense
from flagmega.errors import CodegenError
from flagmega.ir import DistributedType, Placement, SBP, tensor_type


def _parts():
    dt = DistributedType(tensor_type('float32', (1, 1023)),
                         (SBP.broadcast(), SBP.split_block_cyclic((0, 1), 1)), Placement((2, 2), 'yx', 'bb'))
    def b(storage, **kw): return {'abi': dict(storage=storage, memory_sharing_scope='chip', **kw)}
    call = dict(family='dense_matmul', variant='packed_k_major_gemv', local_n_capacity=256, tile_n=32,
                local_m_capacity=1, block_k=64, local_k_capacity=128, global_k_size=128,
                inputs=[{'buffers':[b('workspace'),b('rdata')]}],
                outputs=[{'buffers':[b('output', storage_kind='canonical_global', distributed_type=dt.to_data(), scalar_lane_count=1)]}])
    p = dict(render_calls=[call], entry_events=[{'kind':'tir.kernel_call','participation_active':'True'}], device_functions=[])
    return SimpleNamespace(metadata={FLAG:True, 'floating_point_contract':'strict'}), p, {'grid':[4,1,1]}


def test_two_tasks_keep_tail_and_original_k_partitions():
    m, p, launch = _parts()
    out, grid = project_wide_dense(m, p, launch)
    assert grid['grid'] == [8,1,1]
    assert out['tasks_per_owner'] == 2
    assert out['render_calls'][0] == {**p['render_calls'][0], FLAG:2}
    m.metadata.clear()
    assert project_wide_dense(m, p, launch) == (p, launch)


def test_real_vocab_tail_tile_partition():
    from flagmega.codegen.triton.programs.metax_dense_tasks import COUNT, task_count

    assert task_count({}) == task_count({FLAG: False}) == 1
    tasks = task_count({FLAG: True})
    assert task_count({FLAG: True, COUNT: 2}) == tasks == 2
    # Original row tiles are unchanged; the original 592/600 active-lane masks
    # still clip padded lanes. Last tile belongs to exactly one task.
    for active in (592, 600):
        rows = [row for t in range(tasks) for start in range(t * 64, 600, tasks * 64)
                for row in range(start, min(start + 64, active))]
        assert sorted(rows) == list(range(active))


@pytest.mark.parametrize('count', [1, 3, 4, 8, 16, False, 2.0, '2', None])
def test_unqualified_count_rejected(count):
    from flagmega.codegen.triton.programs.metax_dense_tasks import COUNT, task_count

    with pytest.raises(CodegenError, match=COUNT):
        task_count({FLAG: True, COUNT: count})
    with pytest.raises(CodegenError, match='enabled'):
        task_count({COUNT: 2})


@pytest.mark.parametrize('tasks,tile_stride,mesh', [
    (4, 4, {}), (8, 8, {}), (1, 2, {}), (2, 4, {}), (True, None, {}), (2, 2.0, {}),
    (2, 2, {'tasks_per_owner': 8}),
])
def test_ordinary_renderer_rejects_unqualified_task_descriptors(tasks, tile_stride, mesh):
    from flagmega.codegen.triton.programs.metax_ordinary import validate_ordinary_descriptor
    from flagmega.codegen.triton.tir_package import prepare_tir_package, render_tir_package

    _, program, _ = _parts()
    program.update(tasks_per_owner=tasks, mesh_context=mesh)
    if tile_stride is not None:
        program['render_calls'][0][FLAG] = tile_stride
    # Reject even a directly supplied pre-rendered namespace, not just IR
    # processed by the wide task projector.
    program['rendered_source'] = 'pass\n'
    descriptor = dict(platform='metax', target_architecture='c550', programs=[program])
    with pytest.raises(CodegenError, match='tasks'):
        validate_ordinary_descriptor(descriptor)
    for render in (prepare_tir_package, render_tir_package):
        with pytest.raises(CodegenError, match='tasks'):
            render(descriptor, 'test')


@pytest.mark.parametrize('bad', ['grid', 'overlap-or-replica', 'scope', 'cross-k', 'barrier'])
def test_not_a_known_independent_row_domain_rejected(bad):
    m, p, launch = _parts()
    c = p['render_calls'][0]
    if bad == 'grid': launch['grid'][0] = 5
    if bad == 'overlap-or-replica': c['outputs'][0]['buffers'][0]['abi']['distributed_type']['axis_policies'][1]['stages'][0]['hierarchy_axes'] = [0]
    if bad == 'scope': c['inputs'][0]['buffers'][0]['abi']['pool_scope_stride_bytes'] = 64
    if bad == 'cross-k': c['block_k'] = 128
    if bad == 'barrier': p['entry_events'][0]['barrier_before'] = True
    with pytest.raises(CodegenError, match='Wide C550 tasks|Wide C550 task'):
        project_wide_dense(m, p, launch)
