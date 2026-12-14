# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Real hosted decode phases; no SDK device execution in this test."""
import ast
import json
import sys

import pytest

from flagmega.artifacts import write_artifact
from flagmega.codegen.triton.programs.kernel_phases import physical_kernel_phases, verify_combine_writer
from flagmega.compiler import Compiler
from flagmega.errors import CodegenError
from flagmega.importer import import_qwen3_model
from flagmega.options import CompileOptions
from flagmega.runtime import load


def test_tiny_qwen_compiles_emits_and_loads_standalone(tmp_path):
    from tests.qwen3.helpers import full_checkpoint

    ck = full_checkpoint(num_hidden_layers=2)
    ir = Compiler(CompileOptions(target='metax-c550')).compile(import_qwen3_model(ck)).module
    path = write_artifact(ir, tmp_path / 'qwen3', target='metax-c550', checkpoint=ck, emit_executable=True)
    d = json.loads((path / 'artifact.json').read_bytes())['codegen']
    ks = d['kernels']
    assert all(not x['requires_grid_wide_sync'] for x in ks)
    assert [x['kernel_phase'] for x in ks if 'kernel_phase' in x] == ['write','write','advance','partials','finalize']
    assert ks[-2]['call_path'] == ks[-1]['call_path'] == []
    advance = next(i for i,x in enumerate(ks) if x.get('kernel_phase') == 'advance')
    assert ks[advance-1]['kernel_phase'] == 'write'
    assert ks[advance]['call_path'] == ks[advance-1]['call_path']
    for row in ks:
        assert row['num_warps'] == 4
    source = (path / d['source']).read_text()
    assert 'triton.flagmega' not in source and 'tle.distributed_barrier' not in source
    assert '__partials(' in source and '__write(' in source and '__advance(' in source
    ast.parse(source)
    obj = load(path)
    assert obj.state_config.num_layers == 2
    assert obj.__class__.__module__.startswith('flagmega.')
    assert 'triton.flagmega' not in sys.modules


def test_bad_phase_effects_and_writer_rejected():
    call = {'family':'greedy_sample','variant':'distributed_argmax','implementation':'tir.greedy_sample.distributed_argmax',
            'internal_grid_barriers':1, 'inputs':[{'buffers':[{'abi':{'memory_sharing_scope':'block'}}]}]}
    p = {'render_calls':[call], 'entry_events':[{'kind':'tir.kernel_call','participation_active':'True'}], 'device_functions':[]}
    with pytest.raises(CodegenError,match='CTA-private'):
        physical_kernel_phases(p, {'requires_grid_wide_sync':True}, platform='metax')
    with pytest.raises(CodegenError,match='unpredicated'):
        physical_kernel_phases({**p,'entry_events':p['entry_events']*2},{'requires_grid_wide_sync':True},platform='metax')
    a = dict(storage_kind='canonical_global', memory_sharing_scope='chip', distributed_type={
        'placement': {'hierarchy': [4, 8], 'hierarchy_levels': 'bb'}, 'partial': None})
    c = {'outputs': [{'buffers': [{'abi': a}]}]}
    verify_combine_writer(c, {'grid': [32, 1, 1]})
    with pytest.raises(CodegenError, match='complete verified block-only'):
        verify_combine_writer(c, {'grid': [8, 1, 1]})
    with pytest.raises(CodegenError, match='canonical chip-local'):
        verify_combine_writer({'outputs': [{'buffers': [{'abi': {**a, 'storage_kind': 'compact_local'}}]}]},
                              {'grid': [32, 1, 1]})
