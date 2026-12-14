# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional full-model CPU qualification against both frozen ordinary artifacts."""
from dataclasses import replace
import json
import os
from pathlib import Path

import pytest

from flagmega import Compiler, CompileOptions, ir
from flagmega.artifacts import write_artifact
from flagmega.codegen.triton import render_triton_package
from flagmega.codegen.triton.programs.metax_dense_tasks import COUNT
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.errors import ArtifactError, CodegenError, IRVerificationError, StageError
from flagmega.options import parse_placement
from flagmega.targets.metax import MetaxC550Options


@pytest.fixture(scope='module')
def reference():
    names = ('FLAGMEGA_C550_STRICT_IR', 'FLAGMEGA_C550_GRAPH_ARTIFACT', 'FLAGMEGA_C550_PREBOUND_ARTIFACT')
    inputs = {}
    for name in names:
        if name in os.environ:
            value = os.environ[name]
            path = Path(value)
            required = path if name == names[0] else path / 'artifact.json'
            if not value or not required.is_file():
                pytest.fail(f'{name} does not identify a valid qualification input.')
            inputs[name] = path
    if not inputs:
        pytest.skip(f'provide the three external inputs: {", ".join(names)}')
    if len(inputs) != len(names):
        pytest.fail(f'provide all three qualification inputs: {", ".join(names)}')
    return ir.load_module(inputs[names[0]]), dict(zip(('graph', 'prebound'), (inputs[k] for k in names[1:]), strict=True))


def _compiler(mode):
    return Compiler(CompileOptions(target='metax-c550', codegen_backend='triton',
                                   placement=parse_placement('yx=16x16/bb'),
                                   target_options=MetaxC550Options(mode=mode)))


def test_ordinary_fast_preserves_each_qualified_artifact_and_final_resume(reference, tmp_path):
    checkpoint, gold = reference
    for mode, other in [('graph', 'prebound'), ('prebound', 'graph')]:
        compiler = _compiler(mode)
        terminal = compiler.compile(checkpoint).module
        dest = tmp_path / mode
        descriptor = render_triton_package(terminal, dest)
        expected = json.loads((gold[mode] / 'artifact.json').read_bytes())
        assert terminal.semantic_hash == expected['semantic_hash']
        assert json.loads(json.dumps(descriptor)) == expected['codegen']
        assert ('metax_no_graph_regions' in descriptor) == (mode == 'prebound')
        assert len(descriptor['kernels']) == 261 and len(descriptor['program_sources']) == 19
        assert all(row['requires_grid_wide_sync'] is False for row in descriptor['kernels'])
        path = ir.emit_module(terminal, dest / 'final.py')
        assert path.read_bytes() == (gold[mode] / 'ir/final.py').read_bytes()
        assert path.with_suffix('.script').read_bytes() == (gold[mode] / 'ir/final.script').read_bytes()
        for name in [descriptor['source'], *(row['source'] for row in descriptor['program_sources'])]:
            assert (dest / name).read_bytes() == (gold[mode] / name).read_bytes()
        with pytest.raises(StageError, match='requested preset or launch mode'):
            _compiler(other).compile_checkpoint(path)
        assert compiler.compile_checkpoint(path).module.semantic_hash == terminal.semantic_hash


@pytest.mark.parametrize('mode', ['graph', 'prebound'])
def test_real_final_ordinary_plan_rejects_unqualified_task_overrides(reference, tmp_path, mode):
    _, gold = reference
    terminal = ir.load_module(gold[mode] / 'ir/final.py')
    compiler = _compiler(mode)
    for count in (4, 8, True, 2.0):
        forged = replace(terminal, metadata={**terminal.metadata, COUNT: count})
        path = ir.emit_module(forged, tmp_path / f'count-{count!r}.py')
        with pytest.raises(IRVerificationError, match=COUNT):
            compiler.compile_checkpoint(path)
        with pytest.raises(CodegenError, match=COUNT):
            describe_tir_package(forged)
        with pytest.raises(CodegenError, match=COUNT):
            render_triton_package(forged, tmp_path / 'source')
        with pytest.raises(ArtifactError, match=COUNT):
            write_artifact(forged, tmp_path / 'artifact', target='metax-c550', emit_executable=True)
        assert not (tmp_path / 'artifact').exists()
        assert not (tmp_path / 'source' / 'generated_kernels.py').exists()

    # Historical, correctly enabled explicit 2 is not a different schedule.
    explicit = replace(terminal, metadata={**terminal.metadata, COUNT: 2})
    assert compiler.compile(explicit).module == explicit
    assert describe_tir_package(explicit) == describe_tir_package(terminal)
