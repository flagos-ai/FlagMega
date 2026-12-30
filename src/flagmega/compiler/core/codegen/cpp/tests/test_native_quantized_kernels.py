# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execute native packed C++ kernels on CPU, preserving their descriptor ABI."""
import ctypes
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pytest
import flagmega.compiler.core.codegen.cpp as cpp_codegen
from flagmega.compiler.core.codegen.categories import KERNEL_FAMILY_CATEGORIES
from flagmega.compiler.core.codegen.cpp.build import cpp_include_flags
from flagmega.compiler.core.codegen.cpp.templates import CppTemplateRegistry

FTT_INCLUDE = Path(cpp_codegen.__file__).parent / 'ftt/include'
LUT = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
pytestmark = pytest.mark.skipif(shutil.which('c++') is None, reason='A host C++ compiler is required')
_arm_host_only = pytest.mark.skipif(platform.machine() not in ('aarch64', 'arm64'), reason='ARM native kernel host build')


def bf16(value):
    value = np.asarray(value, np.float32)
    bits = value.view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def f32(value):
    return (np.asarray(value, np.uint16).astype(np.uint32) << 16).view(np.float32)


def packed_rows(encoding, rows=4, blocks=2):
    """Independent packing oracle with distinct rows, scales and both nibbles."""
    rng = np.random.default_rng(613)
    size = {'IQ4_XS': 136, 'Q4_K': 144, 'Q4_0': 18, 'Q4_1': 20, 'Q6_K': 210}[encoding]
    elements = {'IQ4_XS': 256, 'Q4_K': 256, 'Q4_0': 32, 'Q4_1': 32, 'Q6_K': 256}[encoding]
    blocks = blocks * 512 // (elements * 2)
    packed = np.zeros((rows, blocks, size), np.uint8)
    decoded = np.empty((rows, blocks, elements), np.float32)
    for row in range(rows):
        for block in range(blocks):
            data = packed[row, block]
            d = np.float16((row + block + 1) / 1024)
            data[:2] = np.frombuffer(d.tobytes(), np.uint8)
            if encoding in ('Q4_0', 'Q4_1'):
                codes = rng.integers(0, 16, (32, ), dtype=np.uint8)
                payload = codes[:16] | (codes[16:] << 4)
                if encoding == 'Q4_0':
                    data[2:] = payload
                    decoded[row, block] = np.float32(d) * (codes.astype(np.float32) - 8)
                else:
                    minimum = np.float16(-0.5 * (row + 1))
                    data[2:4] = np.frombuffer(minimum.tobytes(), np.uint8)
                    data[4:] = payload
                    decoded[row, block] = np.float32(d) * codes + np.float32(minimum)
                continue
            if encoding == 'Q6_K':
                data[:2] = 0
                codes = rng.integers(0, 64, (16, 16), dtype=np.uint8)
                scales = rng.integers(-128, 128, 16, dtype=np.int8)
                for g in range(16):
                    half, rest = g // 8, (g % 8) * 16
                    sub, part = rest // 32, (rest % 32) // 16
                    start = half*64 + (sub%2)*32 + part*16
                    data[start:start+16] |= (codes[g] & 15) << (4*(sub//2))
                    data[128+half*32+part*16:128+half*32+(part+1)*16] |= (codes[g] >> 4) << (2*sub)
                data[192:208] = scales.view(np.uint8)
                data[208:210] = np.frombuffer(d.tobytes(), np.uint8)
                decoded[row, block] = (np.float32(d)*scales.astype(np.float32)[:, None]
                                       * (codes.astype(np.float32)-32)).reshape(-1)
                continue
            codes = rng.integers(0, 16, (8, 32), dtype=np.uint8)
            if encoding == 'IQ4_XS':
                scales = np.array([-32, -17, -1, 0, 1, 15, 30, 31], np.int32)
                scales = np.roll(scales, row + block)
                unsigned = scales + 32
                high = sum(int(unsigned[g] >> 4) << (2*g) for g in range(8))
                data[2:4] = np.frombuffer(np.uint16(high).tobytes(), np.uint8)
                for g in range(8):
                    data[4 + g//2] |= np.uint8((unsigned[g] & 15) << (4*(g%2)))
                    data[8 + g*16:8 + (g+1)*16] = codes[g, :16] | (codes[g, 16:] << 4)
                decoded[row, block] = (np.float32(d) * scales[:, None] * LUT[codes]).reshape(-1)
            else:
                dmin = np.float16((row + 1) / 2048)
                data[2:4] = np.frombuffer(dmin.tobytes(), np.uint8)
                scales = rng.integers(0, 64, 8, dtype=np.uint8)
                mins = rng.integers(0, 64, 8, dtype=np.uint8)
                for g in range(4):
                    data[4+g] = scales[g] | ((scales[g+4] >> 4) << 6)
                    data[8+g] = mins[g] | ((mins[g+4] >> 4) << 6)
                    data[12+g] = (scales[g+4] & 15) | ((mins[g+4] & 15) << 4)
                for g in range(4):
                    data[16 + g*32:16 + (g+1)*32] = codes[2*g] | (codes[2*g+1] << 4)
                decoded[row, block] = (np.float32(d) * scales[:, None] * codes - np.float32(dmin) * mins[:, None]).reshape(-1)
    return packed.reshape(rows, -1), decoded.reshape(rows, -1)


def render(call, types, mesh=(2,)):
    # These hand-built host fixtures place disjoint feature shards explicitly;
    # normal descriptors instead derive the predicate from their physical ABI.
    if call['family'] == 'embedding' and 'outputs' not in call:
        call = dict(call, writer_active='True')
    category = KERNEL_FAMILY_CATEGORIES[call['family']]
    return CppTemplateRegistry().render(f"kernels/{category}/{call['family']}/{call['variant']}.cpp.jinja", {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': list(mesh), 'distributed_entry': True, 'block_threads': 4,
        'grid_barrier_axis_groups': [], 'grid_total_blocks': int(np.prod(mesh)),
    })


def library(tmp_path, body, types, mesh=(2,), phases=('kernel',), extra='', flags=(), arch='FTT_ARCH_ILUVATAR'):
    tmp_path.mkdir(exist_ok=True)
    body = re.sub(r'ftt::arch::mesh_shard_id<(\d+)>\([^)]*\)', r'test_shard[\1]', body)
    body = body.replace('ftt::arch::thread_id()', 'test_thread')
    parameters = ', '.join(f'{typ} *{name}' for name, typ in types.items())
    phase_calls = '\n'.join(f'''for (int shard = 0; shard < {int(np.prod(mesh))}; ++shard) {{
        {' '.join(f'test_shard[{i}] = (shard / {int(np.prod(mesh[i+1:]))}) % {m};' for i,m in enumerate(mesh))}
        for (test_thread = 0; test_thread < 4; ++test_thread) {phase}({', '.join(types)});
    }}''' for phase in phases)
    source = f'''#include <cmath>
#include <cstdint>
#include <utility>
struct float4 {{ float x,y,z,w; }};
#include <ftt/ftt.h>
static ftt::dim_t test_shard[{len(mesh)}];
static ftt::dim_t test_thread;
static unsigned int _ftt_grid_barrier_counters[2];
{body}
extern "C" void run({parameters}) {{ {phase_calls} }}
{extra}
'''
    cpp = tmp_path / 'native.cpp'
    cpp.write_text(source)
    so = tmp_path / 'native.so'
    subprocess.run([os.environ.get('FLAGMEGA_CPU_CXX', 'c++'), '-std=c++17', '-O1', '-shared', '-fPIC', f'-D{arch}', *cpp_include_flags(), *flags, str(cpp), '-o', str(so)], check=True, capture_output=True, text=True)
    return ctypes.CDLL(str(so))


def worker_library(tmp_path, template, call, types, defines=(), arch='FTT_ARCH_ILUVATAR', threads=4):
    """Render a cpu_worker kernel and call it from one OpenMP team (four threads by default)."""
    body = CppTemplateRegistry().render(template, {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': threads, 'distributed_entry': False,
    })
    parameters = ', '.join(f'{typ} *{name}' for name, typ in types.items())
    extra = f'''#include <omp.h>
extern "C" void run_team({parameters}) {{
#pragma omp parallel num_threads({threads})
    {{ kernel({', '.join(types)}); }}
}}'''
    return library(tmp_path, '#include <omp.h>\n' + body, types, mesh=(1,), phases=(), extra=extra,
                   flags=(*omp_flags(), *defines), arch=arch)


def omp_flags():
    if platform.system() != 'Darwin':
        return ('-fopenmp',)
    libomp = Path('/opt/homebrew/opt/libomp')
    if not libomp.is_dir():
        pytest.skip('libomp is required for the OpenMP team test')
    return ('-Xpreprocessor', '-fopenmp', f'-I{libomp / "include"}', f'-L{libomp / "lib"}', '-lomp')


def run(lib, *arrays):
    lib.run(*(a.ctypes.data_as(ctypes.c_void_p) for a in arrays))


def silu(values):
    return values / (1.0 + np.exp(-values))


def round_bf16(values):
    return f32(bf16(values))


def pack_expert_bank(gate_packed, up_packed, down_packed, experts):
    """Numpy twin of the importer's packed bank: per expert, I (gate_i | up_i)
    row pairs then H down rows."""
    gate = gate_packed.reshape(experts, -1, gate_packed.shape[-1])
    up = up_packed.reshape(experts, -1, up_packed.shape[-1])
    pairs = np.stack((gate, up), axis=2).reshape(experts, -1)
    return np.concatenate((pairs, down_packed.reshape(experts, -1)), axis=1)
