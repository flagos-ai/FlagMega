# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Communication handles are runtime data, independent of the compiled kernel."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.devices import is_nvidia_sm90

pytestmark = pytest.mark.requires_flagcx


_REPO_ROOT = Path(__file__).resolve().parents[3]
_PROBE_MODULE = 'tests.features.distributed.test_flagcx_collectives'


def _compile_context(package_path, memory, communication, mode_token):
    import torch
    from flagmega.abi.programs.contracts import program_source_records
    from flagmega.runtime.core.loader import _load_program_sources
    from flagmega.runtime.core.tensor_abi import _torch_dtype
    from flagmega.runtime.hal.nvidia.launch import compilation_options
    from flagmega.runtime.backends.triton.prepared import ResourceContract

    path = Path(package_path)
    package = json.loads((path / 'codegen.json').read_text())
    generated = _load_program_sources(path, package, program_source_records(package), "_context_cache_probe")
    values = {}
    for arg in package['runtime_binding']['arguments']:
        values[arg['name']] = torch.empty(256, dtype=_torch_dtype(torch, package['test_argument_dtypes'][arg['name']]),
                                          device='cuda')
    for pool in package['runtime_binding']['pools']:
        values[pool['name']] = torch.empty(256, dtype=torch.uint8, device='cuda')
    values['device_mem_ptr'] = int(memory)
    values['device_comm_ptr'] = int(communication)
    values['device_context_mode'] = bool(int(mode_token))
    arguments = tuple(values[name] for name in package['signature_arguments'])
    contract = ResourceContract(compute_num_warps=package['num_warps'], resident_blocks_per_sm=1)
    kernel = getattr(generated, package['symbol']).run(*arguments, grid=tuple(package['grid']), warmup=True,
                                                       **compilation_options(contract))
    address_literals = any(str(value) in kernel.asm['ptx'] for value in (int(memory), int(communication)))
    # The fake handles are compilation inputs only: never launch this kernel.
    print(
        json.dumps({
            'kernel_hash': kernel.hash, 'constants': [int(memory), int(communication)], 'address_literals':
            address_literals
        }), flush=True)


def _package(tmp_path):
    from flagmega.compiler.core.codegen.triton import render_triton_package
    from flagmega.ir import verify_buffer_plan

    from flagmega.compiler.core.codegen.triton.tests.kernels.distributed_boxing.test_cross_chip_runtime import cross_chip_module

    module = cross_chip_module("split_c")
    package = render_triton_package(module, tmp_path)
    plan = verify_buffer_plan(module)
    package['test_argument_dtypes'] = {
        arg['name']: plan.buffer_map[arg['buffer']].dtype.value
        for arg in package['runtime_binding']['arguments']
    }
    (tmp_path / 'codegen.json').write_text(json.dumps(package) + '\n')
    return package


def test_generated_handle_arguments_have_a_runtime_abi(tmp_path):
    from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources

    package = _package(tmp_path)
    assert package.get('device_context_abi') == 'runtime-handles/v2'
    assert 'device_dptr' not in package['signature_arguments']
    assert 'device_mem_ptr' in package['signature_arguments']
    assert 'device_comm_ptr' in package['signature_arguments']
    assert 'device_context_mode' in package['signature_arguments']
    source = read_program_sources(tmp_path, package)
    assert 'device_context_mode: tl.constexpr' in source
    assert 'device_dptr: tl.constexpr' not in source


@pytest.mark.gpu
def test_context_addresses_do_not_recompile_the_same_generated_kernel(tmp_path):
    pytest.importorskip('torch')
    if not is_nvidia_sm90():
        pytest.skip('SM90 CUDA is required')
    _package(tmp_path)
    hashes = []
    for base in (0x7F1000000000, 0x7F2000000000):
        result = subprocess.run(
            [sys.executable, '-m', _PROBE_MODULE,
             str(tmp_path),
             str(base + 0x1000),
             str(base + 0xE00), '0'], cwd=_REPO_ROOT, capture_output=True, text=True, timeout=120, check=False,
            env=dict(os.environ, FLAGTREE_LITE_DIST='0'))
        assert result.returncode == 0, result.stdout + result.stderr
        report = json.loads(result.stdout.splitlines()[-1])
        assert not report['address_literals'], 'Process addresses leaked into PTX constants'
        hashes.append(report['kernel_hash'])
    assert hashes[0] == hashes[1], 'The same kernel was specialized on process-local communication addresses'


@pytest.mark.gpu
def test_injected_context_mode_has_a_distinct_compilation_identity(tmp_path):
    pytest.importorskip('torch')
    if not is_nvidia_sm90():
        pytest.skip('SM90 CUDA is required')
    _package(tmp_path)
    reports = []
    for mode in ('0', '1'):
        # A compile-only control for the ABI discriminator. Keep the backend
        # fixed so unrelated injected-parameter passes cannot hide a missing
        # discriminator in the generated signature. Never execute fake handles.
        result = subprocess.run([
            sys.executable, '-m', _PROBE_MODULE,
            str(tmp_path),
            str(0x7F1000001000),
            str(0x7F1000000E00), mode
        ], cwd=_REPO_ROOT, capture_output=True, text=True, timeout=120, check=False,
                                env=dict(os.environ, FLAGTREE_LITE_DIST='0',
                                         TRITON_CACHE_DIR=str(tmp_path / f'cache-{mode}')))
        assert result.returncode == 0, result.stdout + result.stderr
        reports.append(json.loads(result.stdout.splitlines()[-1]))
    assert reports[0]['kernel_hash'] != reports[1]['kernel_hash'], reports


@pytest.mark.parametrize('names', [('device_mem_ptr', 'device_comm_ptr'), ('device_context_mode', 'device_dptr')])
def test_user_tensor_names_cannot_shadow_runtime_handles(tmp_path, names):
    from flagmega import ir as fm
    from flagmega.compiler.core.codegen.triton import render_triton_package
    from flagmega.compiler import Compiler

    tensor = fm.tensor_type('bfloat16', (1, 512))
    mesh = fm.Placement((4, 1), 'cx', 'cb')
    shard = fm.DistributedType(tensor, (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, ), 128)), mesh)

    class Graph(fm.Module):

        def forward(self):
            x = self.input(names[0], tensor, id=names[0])
            y = self.input(names[1], tensor, id=names[1])
            a, b = (fm.F.distributed.boxing(value, shard) for value in (x, y))
            result = fm.F.distributed.boxing(fm.F.math.add(a, b), tensor)
            self.function('main', (x, y), (result, ))

    module = Compiler().compile(
        Graph(dialect='distributed', stage='distribute', entry='main',
              metadata={'auto_distribution': {'placement': mesh.to_data()}}).build()).module
    package = render_triton_package(module, tmp_path)
    signature = package['signature_arguments']
    assert len(signature) == len(set(signature))
    assert {'device_mem_ptr', 'device_comm_ptr'} <= set(signature)
    assert all(arg['name'] not in ('device_mem_ptr', 'device_comm_ptr', 'device_context_mode', 'device_dptr')
               for arg in package['runtime_binding']['arguments'])


def test_host_descriptor_cannot_shadow_a_runtime_handle(tmp_path):
    from dataclasses import replace

    from flagmega.compiler.core.codegen.triton import render_triton_package
    from flagmega.abi.package.package_plan import plain_package_value
    from flagmega.errors import CodegenError

    from flagmega.compiler.core.codegen.triton.tests.kernels.distributed_boxing.test_cross_chip_runtime import cross_chip_module
    from flagmega.runtime.core.tests.descriptors.helpers import single_spec

    module = cross_chip_module("split_c")
    package_plan = plain_package_value(module.metadata['codegen_package_plan'])
    package_plan['host_tensor_descriptor_specs'] = [single_spec(name='device_mem_ptr', source='workspace')]
    module = replace(module, metadata={**dict(module.metadata), 'codegen_package_plan': package_plan})
    with pytest.raises(CodegenError, match='unique argument names'):
        render_triton_package(module, tmp_path)


if __name__ == '__main__':
    _compile_context(*sys.argv[1:])
