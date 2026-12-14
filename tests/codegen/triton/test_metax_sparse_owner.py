# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Actual standalone selected combine and physical launch/source closure."""
from copy import deepcopy
import hashlib

import pytest

from flagmega import ir
from flagmega.artifacts import write_artifact, load_artifact
from flagmega.codegen.triton.programs.metax_sparse_owner import KEY, plan_sparse_owner_grid, project_combine, verify_sparse_sources
from flagmega.codegen.triton.tir_package import describe_tir_package, prepare_tir_package
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError
from flagmega.importer import import_qwen3_model
from flagmega.options import CompileOptions


@pytest.fixture(scope='module')
def compiled():
    from tests.qwen3.helpers import full_checkpoint_wmma
    from dataclasses import replace
    cp = full_checkpoint_wmma(num_hidden_layers=1, hidden=2048, intermediate=6144,
                              num_attention_heads=16, num_key_value_heads=8, head_dim=128, vocab=256)
    m = import_qwen3_model(cp)
    m = replace(m, metadata={**m.metadata, 'floating_point_contract':'strict'})
    off = Compiler(CompileOptions(target='metax-c550', placement=ir.Placement((16,16),'yx','bb'))).compile(m).module
    on = replace(off, metadata={**off.metadata, 'metax_sparse_owner_grid': True})
    return cp, off, on



def _combine(d):
    return next(p for p in d['programs'] if any(c['family']=='paged_attention_combine' for c in p['render_calls']))


def test_selected_same_writer_election_entry_and_helper(compiled):
    _, off, on = compiled
    a, b = [describe_tir_package(m) for m in (off,on)]
    assert len(a['kernels']) == len(b['kernels'])
    _, row = next((old,new) for old,new in zip(a['kernels'],b['kernels'],strict=True) if KEY in new)
    # Independently frozen v7 observed owners, not recomputing the planner formula.
    owners = [32,49,66,83,100,117,134,151,168,185,202,219,236,253,14,31]
    assert row[KEY]['offsets'] == owners
    assert row['grid'] == [16,1,1]
    before = _combine(prepare_tir_package(a,'test'))['rendered_source']
    after = _combine(prepare_tir_package(b,'test'))['rendered_source']
    assert before.count('shard_coord0 = (tl.program_id(0).to(tl.int64) // 16) % 16') == 2
    assert after.count('shard_coord0 = (2 + tl.program_id(0).to(tl.int64)) % 16') == 2
    assert after.count('shard_coord1 = tl.program_id(0).to(tl.int64)') == 2
    assert '(shard_y == (2 + shard_x) % 16)' in before and '(shard_y == (2 + shard_x) % 16)' in after
    assert [k for k in a['kernels'] if k['entry_symbol'] != row['entry_symbol']] == [k for k in b['kernels'] if KEY not in k]


@pytest.mark.parametrize('mut', ['active', 'ordinal', 'side_effect', 'incompatible_input', 'unsigned', 'cooperative'])
def test_actual_selected_combine_fallback(compiled, mut):
    _, off, _ = compiled
    d = describe_tir_package(off); p = deepcopy(_combine(d))
    launch = deepcopy(next(k for k in d['kernels'] if k['entry_symbol']==p['symbol']))
    c = p['render_calls'][0]
    assert project_combine(off,p['owning_function'],p,launch) is not None
    if mut == 'active':
        c['outputs'][0]['buffers'][0]['abi']['active_shape_expressions'] = ('1','0','16')
    elif mut == 'ordinal':
        election = c['canonical_writer_election']
        c['canonical_writer_election'] = election._replace(redundant=((0,1,3),))
        c['writer_active'] = c['canonical_writer_election'].predicate()
    elif mut == 'side_effect':
        c['workspaces'] = ['hidden']
    elif mut == 'incompatible_input':
        c['inputs'][0]['buffers'][0]['abi']['distributed_type']['partial']['axes'] = [1]
    elif mut == 'unsigned':
        c['canonical_writer_election'] = {'hierarchy':[16,16],'shift':2}
    else:
        launch['requires_grid_wide_sync'] = True
    assert project_combine(off,p['owning_function'],p,launch) is None
    assert plan_sparse_owner_grid(p,enabled=True) is None


def test_source_recheck_fails_if_matching_grid_but_different_mapping(tmp_path, compiled):
    cp, _, on = compiled
    path = write_artifact(on, tmp_path/'artifact', target='metax-c550', checkpoint=cp, emit_executable=True)
    manifest, m = load_artifact(path)
    d = deepcopy(manifest['codegen'])
    source = path / d['source']
    original = source.read_text()
    changed = original.replace('(2 + tl.program_id(0)', '(3 + tl.program_id(0)')
    assert changed != original
    source.write_text(changed)
    d['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    with pytest.raises(ArtifactError,match='source or invocation'):
        verify_sparse_sources(path,m,d)
