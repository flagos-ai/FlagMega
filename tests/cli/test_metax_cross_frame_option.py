# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega.artifacts import write_artifact
from flagmega.codegen.triton.tir_package import describe_tir_package
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError, CodegenError, IRVerificationError
from flagmega.options import CompileOptions
from tests.passes.tir.test_metax_local_regions import _build_two_add_imported


@pytest.mark.parametrize('key,value', [
    ('metax_block_value_forwarding', True),
    ('metax_periodic_frame', True),
    ('metax_attention_index_width', True),
    ('metax_attention_single_tile', True),
    ('metax_single_scalar_worker', True),
    ('metax_glu_row_tasks', 2),
    ('metax_glu_row_tasks', True),
])
def test_retired_tuning_has_no_silent_fallback(key, value, tmp_path):
    compiler = Compiler(CompileOptions(target='metax-c550'))
    module = compiler.compile(_build_two_add_imported(128)).module
    forged = replace(module, metadata={**module.metadata, key: value})
    with pytest.raises(IRVerificationError, match=key):
        compiler.compile(forged, stop_after='bufferized_tir')
    with pytest.raises(CodegenError, match=key):
        describe_tir_package(forged)
    with pytest.raises(ArtifactError, match=key):
        write_artifact(forged, tmp_path / 'artifact', target='metax-c550', emit_executable=True)
    assert not (tmp_path / 'artifact').exists()


def test_explicitly_disabled_legacy_marker_preserves_stock_descriptor():
    compiler = Compiler(CompileOptions(target='metax-c550'))
    module = compiler.compile(_build_two_add_imported(128)).module
    off = replace(module, metadata={**module.metadata, 'metax_glu_row_tasks': 1, 'metax_single_scalar_worker': False})
    assert describe_tir_package(off) == describe_tir_package(module)
