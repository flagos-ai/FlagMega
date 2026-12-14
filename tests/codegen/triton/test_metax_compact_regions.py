# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical regression on real terminal checkpoints; optional local corpus."""
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path

import pytest

from flagmega.codegen.triton.programs.metax_compact_regions import FLAG, KEY, _only_edge
from flagmega.codegen.triton.programs.metax_sparse_owner import verify_sparse_sources
from flagmega.codegen.triton.tir_package import describe_tir_package, render_tir_package
from flagmega.errors import ArtifactError, CodegenError
from flagmega.ir import load_module, verify_buffer_plan
from flagmega.passes.tir.bufferize.synchronization import CallAccessResolver, _node_accesses


def _artifact_path(env):
    if env not in os.environ:
        return None
    raw = os.environ[env]
    path = Path(raw)
    if not raw or not (path / 'ir/final.py').is_file() or not (path / 'artifact.json').is_file():
        pytest.fail(f'{env} must point to a valid C550 artifact directory.')
    return path


@pytest.fixture(scope='module')
def inputs():
    names = ('FLAGMEGA_COMPACT_344_ARTIFACT', 'FLAGMEGA_COMPACT_316_ARTIFACT')
    paths = [_artifact_path(name) for name in names]
    if all(path is None for path in paths):
        pytest.skip(f'set both {names[0]} and {names[1]}')
    if any(path is None for path in paths):
        pytest.fail(f'set both {names[0]} and {names[1]}')
    return [(path, load_module(path / 'ir/final.py')) for path in paths]


def test_exact_compact_real_invocations_and_off_sources(inputs):
    for (p,m), before, after in zip(inputs,(344,316),(316,288),strict=True):
        verify_sparse_sources(p,m,json.loads((p/'artifact.json').read_bytes())['codegen'])
        flagged=replace(m,metadata={**m.metadata,FLAG:True})
        a,b=(describe_tir_package(x,specialize_readonly_layout=True) for x in (m,flagged))
        assert len(a['kernels'])==before and len(b['kernels'])==after
        assert a['triton_readonly_device_layout']==b['triton_readonly_device_layout']
        assert a['function_offset_tables']==b['function_offset_tables']
        aa={(r['entry_symbol'],tuple(r['call_path'])):r for r in a['kernels']}
        compact=[]
        for r in b['kernels']:
            x=aa[(r['entry_symbol'],tuple(r['call_path']))]
            assert not r['requires_grid_wide_sync'] and r['argument_bindings']==x['argument_bindings']
            if KEY in r:
                compact.append(r)
                assert r['grid']==[16,1,1] and r[KEY]['handoff_bytes']==8192
                assert tuple(r[KEY]['owners'])==tuple(((2+i)%16)*16+i for i in range(16))
            else:
                assert {k:v for k,v in r.items() if k!='symbol'}=={k:v for k,v in x.items() if k!='symbol'}
        assert len(compact)==28 and len(Counter(tuple(r['call_path']) for r in compact))==28
        src=render_tir_package(b,'test'); compile(src,'compact','exec')


def test_real_frame_extra_reader_alias_rejected(inputs):
    _,m=inputs[0]
    u=replace(m,metadata={**m.metadata,FLAG:True}); desc=describe_tir_package(u)
    cr=next(r for r in desc['kernels'] if KEY in r)
    p=verify_buffer_plan(m); fr=p.call_map[cr['call_path'][0]]; f=fr.callee
    resolver=CallAccessResolver(m,p,_node_accesses)
    a,b=(resolver.accesses(f,m.node_map[n],dict(p.function_map[f].values)) for n in cr['calls'])
    aa,bb=(resolver.instantiate(fr.caller,m.node_map[fr.call],x) for x in (a,b))
    e=next(x for x in aa if x.mode=='write'); r=next(x for x in bb if x.buffer==e.buffer)
    assert _only_edge(aa,bb,e.buffer)
    assert not _only_edge(aa,(*bb,r),e.buffer)
    assert not _only_edge(aa,tuple(replace(x,offset=x.offset+4) if x is r else x for x in bb),e.buffer)
    assert not _only_edge(aa,tuple(replace(x,owner_stride_bytes=16) if x is r else x for x in bb),e.buffer)
    with pytest.raises(CodegenError,match='strict C550'):
        describe_tir_package(replace(u,metadata={**u.metadata,'target':'nvidia-sm90'}))


def test_real_artifact_rejects_forged_owner_and_source(tmp_path):
    env = 'FLAGMEGA_COMPACT_REGION_TEST_ARTIFACT'
    artifact = _artifact_path(env)
    if artifact is None:
        pytest.skip(f'set {env} to a C550 compact artifact')
    module = load_module(artifact / 'ir/final.py')
    codegen = json.loads((artifact / 'artifact.json').read_bytes())['codegen']
    verify_sparse_sources(artifact, module, codegen)

    from copy import deepcopy

    forged = deepcopy(codegen)
    row = next(row for row in forged['kernels'] if KEY in row)
    row[KEY]['owners'][0] ^= 1
    with pytest.raises(ArtifactError, match='differs'):
        verify_sparse_sources(artifact, module, forged)

    # Preserve original bytes; the validator must fail on the changed module
    # source before trying to read any split source from this alternate root.
    source = codegen['source']
    (tmp_path / source).write_bytes((artifact / source).read_bytes() + b'\n# changed\n')
    with pytest.raises(ArtifactError, match='differs'):
        verify_sparse_sources(tmp_path, module, codegen)
