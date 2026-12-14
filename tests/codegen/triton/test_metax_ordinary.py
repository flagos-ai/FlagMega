# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""No GPU required: compile semantic IR, render real C550 sources, prove layout."""
import ast
from pathlib import Path

import numpy as np
import pytest

from flagmega import ir as fm
from flagmega.codegen.triton import render_triton_package
from flagmega.codegen.triton.programs.metax_ordinary import validate_ordinary_descriptor, validate_ordinary_source
from flagmega.codegen.triton.layout.metax_readonly_layout import select_owner_major
from flagmega.compiler import Compiler
from flagmega.errors import CodegenError
from flagmega.options import CompileOptions


class AddGraph(fm.Module):
    def __init__(self, shape):
        super().__init__(dialect='high_level', stage='imported', entry='main')
        self.shape = shape

    def forward(self):
        t = fm.tensor_type('bfloat16', self.shape)
        x, y = (self.input(n, t, id=n) for n in ('x', 'y'))
        out = fm.F.math.add(x, y, name='output')
        self.function('main', (x, y), (out,))


@pytest.mark.parametrize('shape,want_grid', [((3, 17), 1), ((128, 128), 32)])
def test_c550_real_cpu_codegen_and_ordered_pointer_abi(tmp_path, shape, want_grid):
    c = Compiler(CompileOptions(target="metax-c550"))
    result = c.compile(AddGraph(shape).build()).module
    d = render_triton_package(result, tmp_path)
    assert d['platform'] == 'metax' and d['target_architecture'] == 'c550'
    launch, = d['kernels']
    assert launch['requires_grid_wide_sync'] is False
    assert launch['grid'] == [want_grid, 1, 1] and launch['num_warps'] == 4
    assert launch['argument_bindings'] == [dict(kind='argument', source=i) for i in range(3)]
    src = (tmp_path / d['source']).read_text()
    assert 'tl.load(' in src and 'tl.store(' in src
    assert 'triton.flagmega' not in src and 'experimental.tle' not in src
    ast.parse(src)
    for rec in d['program_sources']:
        assert not Path(rec['source']).is_absolute()
        validate_ordinary_source((tmp_path / rec['source']).read_text())
    if want_grid > 1:
        assert 'shard_coord0 = (tl.program_id(0).to(tl.int64) // 8) % 4' in src
        assert 'shard_coord1 = (tl.program_id(0).to(tl.int64) // 1) % 8' in src
        owners = np.arange(want_grid)
        assert np.array_equal((owners // 8 % 4) * 8 + owners % 8, owners)


def test_metax_mesh_render_does_not_replace_nvidia_or_amd_coordinates():
    from flagmega.codegen.triton.templates import TritonTemplateRegistry
    r = TritonTemplateRegistry()
    material = dict(distributed_entry=True, mesh_hierarchy=(4, 8), mesh_rank=2, mesh_levels=('b', 'b'),
                    mesh_axes=(('y', 4), ('x', 8)), mesh_axis_names=('y', 'x'), mesh_axis_sources=('block', 'block'),
                    mesh_coordinate_strides=(8, 1))
    tmp = r.environment.from_string('{% import "entrypoints/_common.py.jinja" as e with context %}{{ e.mesh_coordinates() }}')
    assert 'program_id' in tmp.render(**material, platform='metax', target_architecture='c550')
    for platform, arch in [('nvidia', 'sm90'), ('amd', 'gfx1100'), ('metax', 'other')]:
        assert 'tle.shard_id' in tmp.render(**material, platform=platform, target_architecture=arch)


def test_c550_readonly_proven_permutation_and_incompatible_consumer(monkeypatch):
    from .test_corex_readonly_layout import _selection_case
    from copy import deepcopy
    module, call = _selection_case(typed=True)
    call.update(variant='packed_k_major_gemv', packed_layout='k_major_n8_k16')
    another = deepcopy(call)
    with pytest.raises(CodegenError, match='cannot escape'):
        select_owner_major(module, [call])
    # Existing CoreX fixture returns its weight; for the positive selection
    # isolate the planner input to model an otherwise internal allocation.
    from dataclasses import replace
    proof = replace(fm.verify_buffer_plan(module), entry_outputs=())
    monkeypatch.setattr('flagmega.codegen.triton.layout.metax_readonly_layout.verify_buffer_plan', lambda _: proof)
    out = select_owner_major(module, [call])
    rec, = out['buffers']
    shape = rec['shape']
    data = np.arange(rec['nbytes'], dtype=np.uint32).astype(np.uint8).reshape(shape)
    perm = data.transpose(rec['axes']).copy()
    assert 'RDATA.to(tl.pointer_type(tl.bfloat16))' in call['weight']
    assert '* 65536' in call['weight']
    assert np.array_equal(perm[7, 9], data[9, 7])
    assert np.array_equal(perm.transpose(rec['axes']), data)
    another['variant'] = 'unproved'
    with pytest.raises(CodegenError, match='incompatible consumer'):
        select_owner_major(module, [call, another])


@pytest.mark.parametrize('num_warps', [1, 2, 4, 8])
def test_c550_admits_standalone_wave_counts(num_warps):
    validate_ordinary_descriptor({'kernels': [{'num_warps': num_warps}]})


@pytest.mark.parametrize('num_warps', [0, 3, 16])
def test_c550_rejects_unqualified_standalone_wave_counts(num_warps):
    with pytest.raises(CodegenError, match='wave geometry'):
        validate_ordinary_descriptor({'kernels': [{'num_warps': num_warps}]})


@pytest.mark.parametrize('feature', ['requires_grid_wide_sync', 'launch_recipe', 'depends_on', 'maxnreg'])
def test_invalid_launch_feature_rejected(feature):
    with pytest.raises(CodegenError, match='ordinary'):
        validate_ordinary_descriptor(dict(kernels=[{feature: True, 'num_warps': 4}]))


@pytest.mark.parametrize('src', ['import triton.experimental.tle.language as tle',
                                'def bad():\n    tl.make_tensor_descriptor()\n',
                                'def bad():\n    grid_barrier()\n'])
def test_unsupported_template_cannot_publish_on_c550(src):
    with pytest.raises(CodegenError, match='unsupported'):
        validate_ordinary_source(src)
