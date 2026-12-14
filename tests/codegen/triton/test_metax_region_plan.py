# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU verification of the opt-in no-Graph region consumer."""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import json

import pytest

from flagmega.artifacts import write_artifact
from flagmega.codegen.triton.programs.metax_region_plan import FLAG, verify_regions
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError, CodegenError, RuntimeContractError, StageError
from flagmega.ir import emit_module, load_module
from flagmega.options import CompileOptions
from flagmega.runtime import load
from flagmega.targets.metax import MetaxC550Options
from flagmega.runtime.metax_region_launch import launch_regions
from tests.passes.tir.test_metax_local_regions import _build_two_add_imported


def _compiler():
    return Compiler(CompileOptions(target='metax-c550'))


def _with_regions(module):
    # Exercise the original standalone region-plan contract independently of
    # the complete ordinary-fast recipe (which needs a larger model).
    return replace(module, metadata={**module.metadata, FLAG: True})


@pytest.fixture
def pair():
    graph = _build_two_add_imported(128)
    off = _compiler().compile(graph).module
    return off, _with_regions(off)


def test_real_compile_and_loader_preserve_ordinary_sources(tmp_path, pair):
    models = []
    for i, ir in enumerate(pair):
        p = write_artifact(ir, tmp_path / str(i), target='metax-c550', emit_executable=True)
        manifest = json.loads((p / 'artifact.json').read_text())
        models.append((load(p), manifest['codegen'], (p / manifest['codegen']['source']).read_bytes()))
    (base, a, s0), (new, b, s1) = models
    assert FLAG not in a and base._metax_no_graph_regions is None
    assert new._metax_no_graph_regions == b[FLAG]
    assert b[FLAG]['launch_count'] == 2 and a['kernels'] == b['kernels'] and s0 == s1
    assert [(r['mode'], r['start'], r['stop']) for r in b[FLAG]['regions']] == [('ordinary',0,1), ('ordinary',1,2)]
    assert b[FLAG]['boundary_effects'] == [[0,1,'workspace','workspace:@main',0,256,'write','read','grid']]
    assert set(pair[1].metadata) - set(pair[0].metadata) == {FLAG}
    # An artifact without a verified region plan cannot bind prebound replay.
    from flagmega.runtime.module import GeneratedTirPagedAttentionModelModule

    with pytest.raises(RuntimeContractError, match='verified noncapture artifact'):
        GeneratedTirPagedAttentionModelModule.bind_metax_replay(base, None, None, None, None)
    for artifact, add in [(tmp_path / '0', True), (tmp_path / '1', False)]:
        manifest_path = artifact / 'artifact.json'
        manifest = json.loads(manifest_path.read_text())
        if add:
            manifest['codegen'][FLAG] = b[FLAG]
        else:
            del manifest['codegen'][FLAG]
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(ArtifactError, match='region artifact|region option'):
            load(artifact)


def test_nested_model_preserves_every_physical_phase(tmp_path):
    from flagmega.importer import import_qwen3_model
    from tests.qwen3.helpers import full_checkpoint

    ck = full_checkpoint(num_hidden_layers=2)
    ir = import_qwen3_model(ck)
    ir = replace(ir, metadata={**ir.metadata, 'floating_point_contract': 'strict'})
    off = _compiler().compile(ir).module
    on = _with_regions(off)
    a, b = (describe_tir_package(m, specialize_readonly_layout=True) for m in (off, on))
    assert a['kernels'] == b['kernels'] and a['programs'] == b['programs']
    plan = b[FLAG]
    assert len(plan['regions']) == 4
    assert plan['counts'] == {'ordinary': len(a['kernels']), 'cooperative': 0}
    assert [x['physical_phases'] for x in plan['phase_envelopes']] == [
        ['write'], ['write', 'advance'], ['partials', 'finalize']]
    assert all(r['path'] == b['kernels'][r['start']]['call_path'] for r in plan['regions'])
    assert verify_regions(on, b) == plan
    wrong = deepcopy(b)
    wrong['kernels'][plan['regions'][1]['start']]['call_path'] = ['bogus']
    with pytest.raises(CodegenError, match='differs'):
        verify_regions(on, wrong)


def test_resume_and_incompatible_final_plan(tmp_path, pair):
    early = _compiler().compile(_build_two_add_imported(128), stop_after='select-microkernels').module
    p = emit_module(early, tmp_path / 'early.py')
    final = _compiler().compile(load_module(p)).module
    assert describe_tir_package(_with_regions(final))[FLAG] == describe_tir_package(pair[1])[FLAG]
    assert _compiler().compile(final).module == final
    with pytest.raises(StageError, match='Saved final C550 plan'):
        _compiler().compile(pair[1])
    with pytest.raises(ValueError, match='does not accept target_options'):
        CompileOptions(target='nvidia-sm90', target_options=MetaxC550Options(mode='prebound'))
    # A compact owner-major slice in chip-visible workspace is not CTA-private.
    assert describe_tir_package(_with_regions(_compiler().compile(_build_two_add_imported(1024)).module))[FLAG]['launch_count'] == 2


def test_stale_sync_and_artifact_tampering_fail_closed(pair):
    ir = pair[1]
    d = describe_tir_package(ir, specialize_readonly_layout=True)
    for field in ('binding', 'cooperative', 'cut'):
        x = deepcopy(d)
        if field == 'binding':
            x['kernels'][0]['argument_bindings'][0]['source'] = 3
        elif field == 'cooperative':
            x[FLAG]['regions'][0]['mode'] = 'cooperative'
        else:
            x[FLAG]['regions'][0]['stop'] = 2
        with pytest.raises(CodegenError, match='differs'):
            verify_regions(ir, x)
    altered = replace(ir, metadata={**ir.metadata, 'memory_synchronization': {'events': [],
                                                                              'schema': 'invalid'}})
    with pytest.raises(CodegenError, match='stale synchronization'):
        describe_tir_package(altered)


def test_runtime_consumes_both_regions_on_exact_stream_and_refuses_unknown_capture(pair):
    plan = describe_tir_package(pair[1])[FLAG]
    calls = []
    class Kernel:
        def __init__(self, i): self.i = i
        def launch(self, *args, stream): calls.append((self.i, args, stream))
    api = SimpleNamespace(device=lambda _: nullcontext(), is_current_stream_capturing=lambda: False,
                          current_stream=lambda _: SimpleNamespace(cuda_stream=17))
    def run(stream=None):
        launch_regions(plan, (Kernel(0), Kernel(1)), SimpleNamespace(cuda=api), 'cuda:0', ('roots',), (), stream=stream)
    run()
    assert calls == [(0, ('roots',),17), (1, ('roots',),17)]
    calls.clear()
    with pytest.raises(RuntimeContractError, match='current stream'):
        run(1)
    for bad in (True, None):
        api.is_current_stream_capturing = lambda: bad
        with pytest.raises(RuntimeContractError, match='noncapturing'):
            run()
    assert calls == []
    api.is_current_stream_capturing = lambda: False
    for invalid in ([], [{**plan['regions'][1], 'start': 0}], [*plan['regions'], plan['regions'][-1]]):
        with pytest.raises(RuntimeContractError, match='cover'):
            launch_regions({**plan, 'regions': invalid}, (Kernel(0), Kernel(1)),
                           SimpleNamespace(cuda=api), 'cuda:0', (), (), stream=None)
        assert calls == []
