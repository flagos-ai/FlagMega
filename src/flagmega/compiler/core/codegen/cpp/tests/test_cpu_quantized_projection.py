# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execute native packed C++ kernels on CPU, preserving their descriptor ABI."""
import ctypes
import platform
import numpy as np
import pytest
from flagmega.compiler.core.codegen.cpp.templates import CppTemplateRegistry
from flagmega.compiler.core.codegen.cpp.tests.test_native_quantized_kernels import pytestmark as pytestmark
from flagmega.compiler.core.codegen.cpp.tests.test_native_quantized_kernels import _arm_host_only as _arm_host_only
from flagmega.compiler.core.codegen.cpp.tests.test_native_quantized_kernels import FTT_INCLUDE as FTT_INCLUDE
from flagmega.compiler.core.codegen.cpp.tests.test_native_quantized_kernels import LUT as LUT
from flagmega.compiler.core.codegen.cpp.tests.test_native_quantized_kernels import bf16, f32, packed_rows, render, library, worker_library, run


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K', 'Q4_0', 'Q4_1', 'Q6_K'])
@_arm_host_only
def test_cpu_worker_projection_team_covers_every_row_once(tmp_path, encoding):
    packed, decoded = packed_rows(encoding, rows=41)
    source = bf16(np.random.default_rng(72).normal(0, 0.04, 512))
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'result': 'float'}
    call = dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
                local_n_capacity=41, active_n='41', n_mask='local_n_offsets < 41', k=512,
                weight_encoding=encoding, weight_row_offset=f'local_n_offsets * {packed.shape[1]}',
                destination_offset='local_n_offsets')
    lib = worker_library(tmp_path, 'kernels/quantized/block_fp8/platforms/cpu_worker/simt.cpp.jinja', call, types)
    actual = np.full(41, np.nan, np.float32)
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (source, packed, actual)))
    np.testing.assert_allclose(actual, decoded @ f32(source), rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K', 'Q4_0', 'Q4_1', 'Q6_K'])
@_arm_host_only
def test_cpu_worker_glu_team_matches_scalar_reference(tmp_path, encoding):
    packed, decoded = packed_rows(encoding, rows=25)
    up = packed[::-1].copy()
    up_decoded = decoded[::-1].copy()
    source = bf16(np.random.default_rng(72).normal(0, 0.04, 512))
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'up': 'unsigned char',
             'result': 'ftt::bfloat16_t'}
    call = dict(family='matmul_glu', variant='simt', value='value', gate_weight='weight', up_weight='up',
                result='result', local_n_capacity=25, active_n='25', n_mask='local_n_offsets < 25', k=512,
                weight_encoding=encoding, weight_row_offset=f'local_n_offsets * {packed.shape[1]}',
                up_weight_row_offset=f'local_n_offsets * {packed.shape[1]}', destination_offset='local_n_offsets')
    lib = worker_library(tmp_path, 'kernels/quantized/matmul_glu/platforms/cpu_worker/simt.cpp.jinja', call, types)
    actual = np.full(25, 0x7fc0, np.uint16)
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (source, packed, up, actual)))
    gate = decoded @ f32(source)
    np.testing.assert_array_equal(actual, bf16(gate / (1 + np.exp(-gate)) * (up_decoded @ f32(source))))


def int8_oracle(decoded, source, k):
    """q8_0: each 32-element block is round(x * 127 / max|x|) with one fp32 scale."""
    x = f32(source[:k])
    scale = np.zeros(k // 32, np.float64)
    for block in range(k // 32):
        part = x[32 * block:32 * block + 32]
        largest = part[np.argmax(np.abs(part))]
        inverse = np.float32(127) / largest if largest != 0 else np.float32(0)
        scale[block] = largest / np.float32(127)
        x[32 * block:32 * block + 32] = np.rint(part * inverse)
    weight = decoded[:, :k].astype(np.float64)
    return sum(scale[block] * (weight[:, 32 * block:32 * block + 32] @ x[32 * block:32 * block + 32].astype(np.float64))
               for block in range(k // 32))


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.skipif(platform.machine() != 'aarch64', reason='NEON int8 build')
@pytest.mark.parametrize('encoding', ['Q4_0', 'Q4_1', 'Q6_K'])
@pytest.mark.parametrize('k', [512, 500])
def test_int8_activation_build_matches_q8_block_scheme(tmp_path, encoding, k):
    packed, decoded = packed_rows(encoding, rows=41)
    source = bf16(np.random.default_rng(72).normal(0, 0.04, 512))
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'result': 'float'}
    call = dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
                local_n_capacity=41, active_n='41', n_mask='local_n_offsets < 41', k=k,
                weight_encoding=encoding, weight_row_offset=f'local_n_offsets * {packed.shape[1]}',
                destination_offset='local_n_offsets')
    lib = worker_library(tmp_path, 'kernels/quantized/block_fp8/platforms/cpu_worker/simt.cpp.jinja', call, types,
                         defines=('-DFTT_CPU_INT8_ACTIVATIONS',))
    actual = np.full(41, np.nan, np.float32)
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (source, packed, actual)))
    # A k that is not a multiple of 32 keeps the fp32 path.
    expected = int8_oracle(decoded, source, k) if k % 32 == 0 else decoded[:, :k] @ f32(source[:k])
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@_arm_host_only
def test_cpu_worker_embedding_team_decodes_native_and_dense_rows(tmp_path):
    packed, decoded = packed_rows('Q6_K', rows=6)
    types = {'indices': 'int', 'weight': 'unsigned char', 'result': 'ftt::bfloat16_t'}
    call = dict(family='embedding', variant='decode', indices='indices', weight='weight', result='result',
                rows=3, row_active='embedding_row < 3', indices_offset='embedding_row',
                writer_active='True', vocab_size=6, padding_idx=0, local_capacity=512, active='512',
                weight_encoding='Q6_K',
                native_weight_row_offset=f'token_id * {packed.shape[1]}', global_feature='local_offsets',
                weight_offset='0', result_offset='embedding_row * 512 + local_offsets')
    lib = worker_library(tmp_path, 'kernels/embedding/embedding/platforms/cpu_worker/decode.cpp.jinja', call, types)
    ids = np.array([5, 0, 2], np.int32)
    actual = np.full((3, 512), 0x7fc0, np.uint16)
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (ids, packed, actual)))
    expected = bf16(decoded[ids])
    expected[1] = 0
    np.testing.assert_array_equal(actual, expected)
    dense = bf16(np.arange(42, dtype=np.float32).reshape(6, 7) / 16).view(np.uint16).reshape(-1)
    types['weight'] = 'ftt::bfloat16_t'
    call.update(weight_encoding=None, weight_offset='shard_index * 21 + token_id * 7 + local_offsets',
                local_capacity=7, active='7', result_offset='embedding_row * 7 + local_offsets')
    lib = worker_library(tmp_path / 'dense', 'kernels/embedding/embedding/platforms/cpu_worker/decode.cpp.jinja', call, types)
    actual = np.full((3, 7), 0x7fc0, np.uint16)
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (ids, dense, actual)))
    expected = f32(dense).reshape(6, 7)[ids].copy()
    expected[1] = 0
    np.testing.assert_array_equal(actual, bf16(expected))


@_arm_host_only
def test_cpu_worker_embedding_prefetches_future_rows(tmp_path):
    """The native embedding gather must software-prefetch a future row so the
    random PLE table lookup pipelines TLB/fault latency (qwen4 ple_embedding)."""
    template = 'kernels/embedding/embedding/platforms/cpu_worker/decode.cpp.jinja'
    packed, decoded = packed_rows('Q6_K', rows=6)
    row_bytes = packed.shape[1]
    types = {'indices': 'int', 'weight': 'unsigned char', 'result': 'ftt::bfloat16_t'}
    call = dict(family='embedding', variant='decode', indices='indices', weight='weight', result='result',
                rows=6, row_active='embedding_row < 6', indices_offset='embedding_row',
                writer_active='True', vocab_size=6, padding_idx=0, local_capacity=512, active='512',
                weight_encoding='Q6_K',
                native_weight_row_offset=f'token_id * {row_bytes}', global_feature='local_offsets',
                weight_offset='0', result_offset='embedding_row * 512 + local_offsets',
                prefetch_distance=2, prefetch_indices_offset='(embedding_row + 2)',
                prefetch_row_active='pf_row < 6', prefetch_row_offset=f'pf_token_id * {row_bytes}')
    body = CppTemplateRegistry().render(template, {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': 4, 'distributed_entry': False,
    })
    assert '__builtin_prefetch' in body
    ids = np.array([5, 0, 2, 3, 1, 4], np.int32)
    actual = np.full((6, 512), 0x7fc0, np.uint16)
    lib = worker_library(tmp_path, template, call, types, arch='FTT_ARCH_CPU',
                         defines=('-std=c++20', '-march=armv8-a', '-ffp-contract=off', '-DFTT_CPU_NO_SVE_DOT'))
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (ids, packed, actual)))
    expected = bf16(decoded[ids])
    expected[1] = 0
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K', 'Q4_0', 'Q4_1', 'Q6_K'])
@_arm_host_only
def test_native_embedding_decodes_all_groups_and_batched_ids(tmp_path, encoding):
    packed, decoded = packed_rows(encoding)
    types = {'indices': 'int', 'weight': 'unsigned char', 'result': 'ftt::bfloat16_t'}
    call = dict(family='embedding', variant='decode', indices='indices', weight='weight', result='result',
                rows=3, row_active='embedding_row < 3', indices_offset='embedding_row',
                vocab_size=4, padding_idx=0, local_capacity=256, active='256',
                weight_encoding=encoding, weight_hidden=512, weight_block_bytes=packed.shape[1]//2,
                weight_row_bytes=packed.shape[1], global_feature='shard_index * 256 + local_offsets',
                weight_offset='token_id * 512 + shard_index * 256 + local_offsets',
                result_offset='embedding_row * 512 + shard_index * 256 + local_offsets')
    lib = library(tmp_path, render(call, types), types)
    ids = np.array([3, 0, 1], np.int32)
    actual = np.full((3, 512), 0x7fc0, np.uint16)
    run(lib, ids, packed, actual)
    expected = bf16(decoded[ids])
    expected[1] = 0
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K', 'Q4_0', 'Q4_1', 'Q6_K'])
@pytest.mark.parametrize('glu', [False, True])
@_arm_host_only
def test_native_projections_use_global_rows_and_output_dtype(tmp_path, encoding, glu):
    packed, decoded = packed_rows(encoding, rows=6)
    up = packed[::-1].copy()
    up_decoded = decoded[::-1].copy()
    source = bf16(np.random.default_rng(72).normal(0, 0.04, 512))
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char'}
    call = dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
                local_n_capacity=4, active_n='3', n_mask='local_n_offsets < 3', k=512,
                weight_encoding=encoding, weight_row_offset=f'(shard_index * 3 + local_n_offsets) * {packed.shape[1]}',
                destination_offset='shard_index * 3 + local_n_offsets')
    if glu:
        call.update(family='matmul_glu', gate_weight='weight', up_weight='up',
                    up_weight_row_offset=call['weight_row_offset'], gate_clamp_max='None', up_clamp='None')
        types['up'] = 'unsigned char'
    types['result'] = 'ftt::bfloat16_t' if glu else 'float'
    lib = library(tmp_path, render(call, types), types)
    actual = np.full(6, 0x7fc0, np.uint16) if glu else np.full(6, np.nan, np.float32)
    run(lib, source, packed, *((up,) if glu else ()), actual)
    expected = decoded @ f32(source)
    if glu:
        expected = expected / (1 + np.exp(-expected)) * (up_decoded @ f32(source))
        np.testing.assert_array_equal(actual, bf16(expected))
    else:
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


@_arm_host_only
def test_quantized_half_decode_preserves_subnormals_and_special_values(tmp_path):
    body = '#include <ftt/quantized_ops.h>'
    types = {}
    extra = '''extern "C" void decode_half(const unsigned char *source, float *output) {
        for (int i=0;i<65536;++i) output[i] = ftt::quantized::load_f16(source + 2*i);
    }'''
    lib = library(tmp_path, body, types, mesh=(1,), phases=(), extra=extra)
    source = np.arange(65536, dtype=np.uint16)
    actual = np.zeros(65536, np.float32)
    lib.decode_half(source.ctypes.data_as(ctypes.c_void_p), actual.ctypes.data_as(ctypes.c_void_p))
    expected = source.view(np.float16).astype(np.float32)
    np.testing.assert_array_equal(actual, expected)


@_arm_host_only
def test_ordinary_embedding_preserves_batched_row_and_local_table_addresses(tmp_path):
    types = {'indices':'int', 'weight':'ftt::bfloat16_t', 'result':'ftt::bfloat16_t'}
    call = dict(family='embedding', variant='decode', indices='indices', weight='weight', result='result',
                rows=3, row_active='embedding_row < 3', indices_offset='embedding_row',
                vocab_size=4, padding_idx=0, local_capacity=8, active='7', weight_encoding=None,
                weight_offset='shard_index * 28 + token_id * 7 + local_offsets',
                result_offset='embedding_row * 14 + shard_index * 7 + local_offsets')
    lib = library(tmp_path, render(call,types), types)
    ids = np.array([3,0,1],np.int32)
    canonical = bf16(np.arange(56,dtype=np.float32).reshape(4,14)/16)
    weight = np.stack([canonical[:,:7],canonical[:,7:]])
    result = np.full((3,14),0x7fc0,np.uint16)
    run(lib,ids,weight,result)
    expected = canonical[ids].copy()
    expected[1] = 0
    np.testing.assert_array_equal(result,expected)


@pytest.mark.parametrize('encoding',['IQ4_XS','Q4_K','Q4_0','Q4_1','Q6_K'])
@_arm_host_only
def test_native_linear_rounds_at_bf16_destination_only(tmp_path,encoding):
    packed, decoded = packed_rows(encoding,rows=6)
    source = bf16(np.random.default_rng(915).normal(0,0.04,512))
    types = {'value':'ftt::bfloat16_t','weight':'unsigned char','result':'ftt::bfloat16_t'}
    call = dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
                local_n_capacity=3, active_n='3', n_mask='local_n_offsets < 3', k=512,
                weight_encoding=encoding, weight_row_offset=f'(shard_index*3+local_n_offsets)*{packed.shape[1]}',
                destination_offset='shard_index*3+local_n_offsets')
    lib = library(tmp_path,render(call,types),types)
    result = np.zeros(6,np.uint16)
    run(lib,source,packed,result)
    np.testing.assert_array_equal(result,bf16(decoded @ f32(source)))


@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K', 'Q4_0', 'Q4_1', 'Q6_K'])
@_arm_host_only
def test_native_decoders_match_gguf_reference_layout(tmp_path, encoding):
    """gguf-py mirrors llama.cpp: an independent oracle for the on-disk nibble layout."""
    gguf = pytest.importorskip("gguf")
    torch = pytest.importorskip("torch")
    from flagmega.ir.formats.quantized import decode_native_rows
    qtype = gguf.GGMLQuantizationType[encoding]
    elements, size = gguf.quants.GGML_QUANT_SIZES[qtype]
    rng = np.random.default_rng(int(qtype))
    if encoding in ('Q4_0', 'Q4_1'):
        packed = gguf.quants.quantize(rng.normal(0, 0.05, (6, 512)).astype(np.float32), qtype)
    else:
        packed = rng.integers(0, 256, (6, 512 // elements * size), dtype=np.uint8)
        for block in packed.reshape(-1, size):
            block[:2] = np.array([1 / 2048], np.float16).view(np.uint8)
            if encoding == 'Q6_K':
                block[208:210] = block[:2]
            if encoding == 'Q4_K':
                block[2:4] = np.array([1 / 4096], np.float16).view(np.uint8)
    expected = gguf.quants.dequantize(packed.reshape(-1, size), qtype).reshape(6, 512)
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(decode_native_rows(torch.from_numpy(packed), encoding).numpy(), expected, rtol=1e-6, atol=0)
    embedding = dict(family='embedding', variant='decode', indices='indices', weight='weight', result='result',
                     rows=3, row_active='embedding_row < 3', indices_offset='embedding_row', vocab_size=6, padding_idx=0,
                     local_capacity=256, active='256', weight_encoding=encoding, weight_hidden=512,
                     weight_block_bytes=size * 256 // elements, weight_row_bytes=packed.shape[1],
                     global_feature='shard_index * 256 + local_offsets',
                     weight_offset='token_id * 512 + shard_index * 256 + local_offsets',
                     result_offset='embedding_row * 512 + shard_index * 256 + local_offsets')
    types = {'indices': 'int', 'weight': 'unsigned char', 'result': 'ftt::bfloat16_t'}
    ids = np.array([5, 2, 3], np.int32)
    actual = np.full((3, 512), 0x7fc0, np.uint16)
    # Separate directories: dlopen reuses an already-loaded image with the same path.
    run(library(tmp_path / 'embedding', render(embedding, types), types), ids, packed, actual)
    np.testing.assert_array_equal(actual, bf16(expected[ids]))
    projection = dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
                      local_n_capacity=3, active_n='3', n_mask='local_n_offsets < 3', k=512,
                      weight_encoding=encoding, weight_row_offset=f'(shard_index*3+local_n_offsets)*{packed.shape[1]}',
                      destination_offset='shard_index*3+local_n_offsets')
    source = bf16(np.random.default_rng(915).normal(0, 0.04, 512))
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'result': 'float'}
    logits = np.full(6, np.nan, np.float32)
    run(library(tmp_path / 'projection', render(projection, types), types), source, packed, logits)
    np.testing.assert_allclose(logits, expected @ f32(source), rtol=2e-5, atol=2e-6)
