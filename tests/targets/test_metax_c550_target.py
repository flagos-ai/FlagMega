# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import ast
import sys
from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.codegen.triton.programs.metax_dense_tasks import COUNT, FLAG
from flagmega.codegen.triton.tir_package import describe_tir_package, render_tir_package
from flagmega.compiler import Compiler
from flagmega.errors import CodegenError, IRSchemaError, IRVerificationError
from flagmega.options import CompileOptions
from flagmega.targets import MetaxC550Capability, get_target
from flagmega.targets.metax import MetaxC550Options
from flagmega.targets.portable_triton_implementations import portable_triton_implementation_model


def tiny_matmul():
    builder = fm.IRBuilder(dialect='high_level', stage='imported')
    x_ty = fm.tensor_type('bfloat16', (1, 128))
    w_ty = fm.tensor_type('bfloat16', (128, 128))
    x = builder.var('x', x_ty, id='x')
    w = builder.weight('w', w_ty, source='memory', key='w', id='w')
    y = builder.call('math.matmul', (x, w), x_ty, id='y',
                     attrs={'transpose_a': False, 'transpose_b': True})
    builder.function('main', (x,), (y,))
    return builder.build(entry='main')


def test_portable_c550_capability_registered_without_sdk():
    target = get_target('metax-c550')
    cap = target.capability
    assert (target.codegen_platform, target.codegen_architecture, cap.warp_size) == ('metax', 'c550', 64)
    assert cap.supports(()) and not cap.supports(('cooperative_grid', 'grid_sync'))
    assert not cap.supports(('tma', 'async_copy', 'tensor_descriptor', 'mma_v3', 'fp8_mma'))
    assert MetaxC550Capability.from_data(cap.to_data()) == cap
    with pytest.raises(IRSchemaError):
        MetaxC550Capability.from_data({**cap.to_data(), 'warp_size': 32})
    assert target.recipe is None
    configured = target.with_target_options(MetaxC550Options(mode='prebound'))
    assert configured.recipe.requires_regions and target.recipe is None
    assert get_target('nvidia-sm90').capability.supports(('cooperative_grid', 'tma'))


def test_c550_catalog_excludes_unproved_devices_and_altered_implementations():
    target = get_target('metax-c550')
    model = target.triton_implementation_model
    for entry in model.implementations:
        assert not entry.requires and entry.transfer_pipeline is None and not entry.shared_workspaces
    # Host-lowered phases retain the logical program's dependency facts;
    # their availability is not a grant of device-wide barrier capability.
    portable = portable_triton_implementation_model()
    for name, barriers in [('tir.greedy_sample.distributed_argmax', 1),
                           ('tir.qkv_rope_with_cache.decode', 1),
                           ('tir.paged_attention_combine.decode', 0)]:
        impl = model.implementation(name)
        assert impl is not None and impl.facts.get('internal_grid_barriers', 0) == barriers
        assert impl.facts == portable.implementation(name).facts
    for name in ('tir.update_paged_attention_kv_cache.decode', 'tir.paged_attention_gated_combine.decode',
                 'tir.dense_matmul.tensor_descriptor_gemv'):
        assert portable.implementation(name) is not None and model.implementation(name) is None
    i = portable.implementations[0]
    altered = replace(i, facts={**i.facts, 'portable_triton': True, 'internal_grid_barriers': 2})
    with pytest.raises(IRVerificationError, match='Unreviewed'):
        target.machine.triton_implementation_model(replace(portable, implementations=(altered, *portable.implementations[1:])))


def test_c550_tiny_matmul_compile_resume_and_render(tmp_path):
    # Hook/option disabled: no dependence on the experimental B1 pass.
    had_torch = 'torch' in sys.modules
    compiler = Compiler(CompileOptions(target='metax-c550', codegen_backend='triton'))
    final = compiler.compile(tiny_matmul()).module
    early = compiler.compile(tiny_matmul(), stop_after='select-microkernels').module
    path = tmp_path / 'selected.py'
    fm.emit_module(early, path)
    resumed = compiler.compile_checkpoint(path).module
    assert final.semantic_hash == resumed.semantic_hash and resumed.stage == 'bufferized_tir'
    assert 'metax_block_local_regions' not in resumed.metadata
    descriptor = describe_tir_package(resumed)
    assert (descriptor['platform'], descriptor['target_architecture']) == ('metax', 'c550')
    kernel, = descriptor['kernels']
    assert kernel['grid'] == [32, 1, 1] and kernel['num_warps'] == 4
    assert kernel['requires_grid_wide_sync'] is False
    source = render_tir_package(descriptor, 'metax-test')
    assert ast.parse(source) and 'import triton' in source and 'grid_barrier(' not in source
    assert ('torch' in sys.modules) == had_torch


def test_stock_terminal_does_not_ignore_invalid_wide_tasks_metadata(tmp_path):
    compiler = Compiler(CompileOptions(target='metax-c550'))
    terminal = compiler.compile(tiny_matmul()).module
    assert compiler.compile(terminal).module == terminal
    for key, value in ((COUNT, 2), (COUNT, 4), (FLAG, 'True')):
        forged = replace(terminal, metadata={**terminal.metadata, key: value})
        path = fm.emit_module(forged, tmp_path / 'invalid.py')
        with pytest.raises(IRVerificationError, match=key):
            compiler.compile_checkpoint(path)
        with pytest.raises(CodegenError, match=key):
            describe_tir_package(forged)
