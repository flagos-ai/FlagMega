# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execute native packed C++ kernels on CPU, preserving their descriptor ABI."""
import ctypes
import platform
import re
import numpy as np
import pytest
from flagmega.codegen.cpp.templates import CppTemplateRegistry
from tests.codegen.cpp.test_native_quantized_kernels import pytestmark as pytestmark
from tests.codegen.cpp.test_native_quantized_kernels import _arm_host_only as _arm_host_only
from tests.codegen.cpp.test_native_quantized_kernels import FTT_INCLUDE as FTT_INCLUDE
from tests.codegen.cpp.test_native_quantized_kernels import LUT as LUT
from tests.codegen.cpp.test_native_quantized_kernels import bf16, f32, packed_rows, library, worker_library


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
def test_cpu_worker_reduce_sum_local_matches_reference(tmp_path):
    """Owner-local sum over a middle axis (Qwen4 hyper-connection stream mix):
    each output row accumulates `capacity` strided source elements in fp32.
    Regression: reduce_sum/local had no cpu_worker template."""
    capacity, features = 4, 8
    rng = np.random.default_rng(5)
    value = rng.normal(0, 1, (capacity, features)).astype(np.float32)
    types = {'value': 'float', 'result': 'float'}
    call = dict(family='reduce_sum', variant='local', symbol='kernel', arguments=['value', 'result'],
                source='value.to(tl.pointer_type(tl.float32))', result='result.to(tl.pointer_type(tl.float32))',
                source_offset='(_fm_offsets) * 8 + (_fm_row)', result_offset='(_fm_row)',
                rows=features, capacity=capacity, tile=4,
                active='((_fm_offsets) < (4)) & ((_fm_row) < (8))',
                outer_active='((_fm_row) < (8))', writer_active='True', identity=False, scalar_value=None)
    lib = worker_library(tmp_path, 'kernels/elementwise/reduce_sum/platforms/cpu_worker/local.cpp.jinja', call, types,
                         arch='FTT_ARCH_CPU', defines=('-std=c++20',))
    result = np.full(features, np.nan, np.float32)
    lib.run_team(value.ctypes.data_as(ctypes.c_void_p), result.ctypes.data_as(ctypes.c_void_p))
    np.testing.assert_allclose(result, value.sum(axis=0), rtol=1e-5, atol=1e-6)


def _pack_k_major_n8_k16(weight):
    """Scatter a logical [N, K] weight into the k_major_n8_k16 BF16 payload order."""
    n, k = weight.shape
    k_stride = ((n + 7) // 8) * 128
    packed = np.zeros(((k + 15) // 16) * k_stride, np.uint16)
    bits = bf16(weight)
    for row in range(n):
        for col in range(k):
            offset = (col // 16) * k_stride + (row // 8) * 128 + (row % 8) * 16 + (col % 16)
            packed[offset] = bits[row, col]
    return packed


def _dense_multi_row_call(m, n, k):
    k_stride = ((n + 7) // 8) * 128
    return dict(
        family='dense_matmul', variant='packed_k_major_gemv',
        source='value', weight='weight', result='result',
        local_m_capacity=m, local_n_capacity=n, local_k_capacity=k,
        global_n='dense_local_n_offsets', global_k='dense_local_k_offsets',
        weight_offset=(f'((dense_global_k // 16) * {k_stride}) + ((dense_global_n // 8) * 128)'
                       f' + ((dense_global_n % 8) * 16) + (dense_global_k % 16)'),
        source_offset=f'(dense_local_m * {k}) + dense_local_k_offsets',
        result_offset=f'(dense_local_m * {n}) + dense_local_n_offsets',
        result_active=f'(dense_local_m < {m}) and (dense_local_n_offsets < {n})',
        source_active=f'(dense_local_m < {m}) and (dense_local_k_offsets < {k})',
        weight_k_lane=16, k_predicate_redundant=False,
    )


@pytest.mark.skipif(platform.machine().lower() not in {'arm64', 'aarch64'},
                    reason='The packed lane dot needs AArch64 NEON')
@pytest.mark.parametrize('m,n,k', [(8, 16, 32), (5, 13, 48)])
def test_cpu_worker_dense_matmul_multi_row_uses_packed_dot(tmp_path, m, n, k):
    """The multi-token BF16 GEMV must reuse each 4-row weight group across all
    token rows through the packed vector dot, not re-read the weight per token
    in a scalar element loop (the qwen4 output_hc mixer prefill bottleneck)."""
    template = 'kernels/matmul/dense_matmul/platforms/cpu_worker/packed_k_major_gemv.cpp.jinja'
    call = _dense_multi_row_call(m, n, k)
    types = {'value': 'ftt::bfloat16_t', 'weight': 'ftt::bfloat16_t', 'result': 'ftt::bfloat16_t'}
    body = CppTemplateRegistry().render(template, {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': 4, 'distributed_entry': False,
    })
    assert 'PackedDot' in body
    assert 'cpu_bf16_mul_rno' not in body

    rng = np.random.default_rng(7)
    weight = rng.normal(0, 0.05, (n, k)).astype(np.float32)
    source = rng.normal(0, 0.5, (m, k)).astype(np.float32)
    packed = _pack_k_major_n8_k16(weight)
    value = bf16(source)
    result = np.full(m * n, 0x7fc0, np.uint16)
    lib = worker_library(tmp_path, template, call, types, arch='FTT_ARCH_CPU',
                         defines=('-std=c++20', '-march=armv8-a', '-ffp-contract=off', '-DFTT_CPU_NO_SVE_DOT'))
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (value, packed, result)))
    expected = f32(value).astype(np.float64) @ f32(bf16(weight)).astype(np.float64).T
    np.testing.assert_allclose(f32(result).reshape(m, n), expected, rtol=3e-2, atol=3e-2)


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('template,call,types', [
    ('kernels/quantized/block_fp8/platforms/cpu_worker/simt.cpp.jinja',
     dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
          local_n_capacity=32, active_n='32', n_mask='local_n_offsets < 32', k=512,
          weight_encoding='Q4_0', weight_row_offset='local_n_offsets * 288',
          destination_offset='local_n_offsets'),
     {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'result': 'float'}),
    ('kernels/moe/quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja',
     dict(family='quantized_moe_decode', variant='gemv', value='value', router_weight='router_weight',
          gate_weight='gate_weight', up_weight='up_weight', down_weight='down_weight', result='result',
          experts=8, top_k=4, hidden=256, intermediate=256,
          gate_row_bytes=144, down_row_bytes=144,
          router_groups=2, gateup_groups=256, hidden_groups=64,
          weight_encoding='Q4_0', down_weight_encoding='Q4_0', destination_offset='0'),
     {'value': 'ftt::bfloat16_t', 'router_weight': 'float', 'gate_weight': 'unsigned char',
      'up_weight': 'unsigned char', 'down_weight': 'unsigned char', 'result': 'float'}),
], ids=['block_fp8_gemv', 'quantized_moe_gemv'])
def test_cpu_worker_weight_stream_prefetch_distance_is_tunable(template, call, types):
    """The weight-row prefetches must take their distance from
    ftt::quantized::prefetch_distance() (FTT_PF_BYTES, default the measured
    8 KiB recovery point), not the hardcoded 4 KiB that leaves the file
    mapping's DRAM latency and page walks exposed."""
    body = CppTemplateRegistry().render(template, {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': 4, 'distributed_entry': False,
    })
    if call['family'] == 'quantized_moe_decode':
        assert 'ftt::kernels::worker_moe_decode<' in body
        assert '#include <ftt/kernels/worker_moe_decode.h>' in body
        body = (FTT_INCLUDE / 'ftt/kernels/worker_moe_decode.h').read_text()
    assert 'prefetch_distance()' in body
    assert re.search(r'prefetch_bytes\([^)]*\+ *4096', body) is None


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.skipif(platform.machine() != 'aarch64', reason='NEON int8 build')
@pytest.mark.parametrize('r', [2, 4])
def test_native_dot_rows_q6_k_is_bitwise_per_row_dot(tmp_path, r):
    """dot_rows interleaves the rows' accumulator chains for ILP; per row the
    superblock order and the two per-lane fp32 accumulators stay dot()'s, so a
    group's outputs must equal that row's dot() bit for bit."""
    packed, _ = packed_rows('Q6_K', rows=8)
    source = bf16(np.random.default_rng(71).normal(0, 0.04, 512))
    types = {'source': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'rows': 'float', 'scalar': 'float'}
    body = f'''#include <ftt/quantized_ops.h>
static void kernel(ftt::bfloat16_t *source, unsigned char *weight, float *rows, float *scalar) {{
    const auto prepared = ftt::quantized::prepare<ftt::quantized::encoding::q6_k>(source, 512LL);
    ftt::quantized::dot_rows<ftt::quantized::encoding::q6_k, {r}>(
        prepared, weight, 420LL, 512LL, rows);
    for (int row = 0; row < {r}; ++row)
        scalar[row] = ftt::quantized::dot<ftt::quantized::encoding::q6_k>(
            prepared, weight + row * 420LL, 512LL);
}}'''
    lib = library(tmp_path, body, types, mesh=(1,), flags=('-DFTT_CPU_INT8_ACTIVATIONS',))
    got = np.full(r, np.nan, np.float32)
    want = np.full(r, np.nan, np.float32)
    lib.run(*(a.ctypes.data_as(ctypes.c_void_p) for a in (source, packed.reshape(-1), got, want)))
    np.testing.assert_array_equal(got, want)


def _projection_call(n, encoding, row_bytes):
    return dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
                local_n_capacity=n, active_n=str(n), n_mask=f'local_n_offsets < {n}', k=512,
                weight_encoding=encoding, weight_row_offset=f'local_n_offsets * {row_bytes}',
                destination_offset='local_n_offsets')


@pytest.mark.parametrize('n,encoding,cursor', [
    (41, 'Q4_0', 'local_n_offsets_cursor'),       # scalar decode rows (qkv / z / out_proj / hc sites)
    (65536, 'Q6_K', 'ftt_bfp_group_cursor'),      # 4-row groups (the logits site)
], ids=['scalar_rows', 'q6_k_groups'])
def test_cpu_worker_decode_projection_uses_balanced_loop(n, encoding, cursor):
    """Decode (m=1) projection rows go through ftt::balanced::cursor so the
    tail of every event is drained by the faster cores instead of waiting for
    the 2.2 GHz pair under a fixed static split."""
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'result': 'float'}
    body = CppTemplateRegistry().render('kernels/quantized/block_fp8/platforms/cpu_worker/simt.cpp.jinja', {
        'render_calls': [dict(_projection_call(n, encoding, 288), symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': 4, 'distributed_entry': False,
    })
    assert '#include <ftt/balanced_loop.h>' in body
    assert f'ftt::balanced::cursor {cursor}(' in body
    assert 'schedule(static)' not in body


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('tail', ['0', '50', '90'])
@pytest.mark.parametrize('encoding', ['Q4_0', 'Q6_K'])
@_arm_host_only
def test_cpu_worker_balanced_projection_covers_every_row_each_launch(tmp_path, monkeypatch, encoding, tail):
    """With a shared tail the team must still write every row, and the tail
    word must restart on the next launch of the same site (epoch), not stay
    drained from the previous one."""
    monkeypatch.setenv('FTT_CPU_BALANCE_TAIL', tail)
    packed, decoded = packed_rows(encoding, rows=41)
    source = bf16(np.random.default_rng(73).normal(0, 0.04, 512))
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'result': 'float'}
    lib = worker_library(tmp_path, 'kernels/quantized/block_fp8/platforms/cpu_worker/simt.cpp.jinja',
                         _projection_call(41, encoding, packed.shape[1]), types)
    expected = decoded @ f32(source)
    first = None
    for _launch in range(3):
        actual = np.full(41, np.nan, np.float32)
        lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (source, packed, actual)))
        assert not np.isnan(actual).any(), f'rows left unwritten: {np.flatnonzero(np.isnan(actual))}'
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
        if first is None:
            first = actual.copy()
        np.testing.assert_array_equal(actual, first)


@pytest.mark.skipif(platform.system() == "Windows", reason="OpenMP host build")
def test_cpu_worker_unpacked_dense_gemv_keeps_each_dot_on_one_worker(tmp_path):
    from flagmega.codegen.cpp.templates import CppKernelTemplateSpec

    rows, outputs, features = 3, 9, 17
    rng = np.random.default_rng(9)
    source = rng.integers(-3, 4, size=(rows, features)).astype(np.float32)
    weight = rng.integers(-3, 4, size=(outputs, features)).astype(np.float32)
    result = np.full((rows, outputs), np.nan, np.float32)
    call = dict(
        family="dense_matmul", variant="gemv", source="value", weight="weight", result="result",
        local_m_capacity=rows, local_n_capacity=outputs, local_k_capacity=features,
        global_n="dense_local_n_offsets", global_k="dense_local_k_offsets",
        source_offset=f"dense_local_m * {features} + dense_global_k",
        weight_offset=f"dense_global_n * {features} + dense_global_k",
        result_offset=f"dense_local_m * {outputs} + dense_global_n",
        result_active="True", source_active="True", k_streams=8,
    )
    spec = CppKernelTemplateSpec("dense_matmul", "gemv", "cpu_worker")
    template = CppTemplateRegistry().resolve(spec)
    assert "/platforms/cpu_worker/" in template
    lib = worker_library(
        tmp_path, template, call, {"value": "float", "weight": "float", "result": "float"},
        arch="FTT_ARCH_CPU", defines=("-std=c++20",),
    )
    lib.run_team(*(array.ctypes.data_as(ctypes.c_void_p) for array in (source, weight, result)))
    np.testing.assert_array_equal(result, source @ weight.T)


@pytest.mark.skipif(platform.system() == "Windows", reason="OpenMP host build")
def test_cpu_worker_broadcast_preserves_fused_rounding(tmp_path):
    from flagmega.codegen.cpp.fusion import validate_call

    source = np.array([1.01, -0.57, 2.17], np.float32)
    result = np.full(6, np.nan, np.float32)
    call = dict(
        family="broadcast_to", variant="local", source="value", result="result",
        capacity=6, active="True", writer_active="True",
        source_offset="_fm_offsets % 3", result_offset="_fm_offsets",
        fusion_lines=("base_result = lhs_value.to(tl.bfloat16)",
                      "post_result_0 = base_result.to(tl.float32)"),
        fusion_value="post_result_0",
    )
    validate_call(call)
    lib = worker_library(
        tmp_path, "kernels/tensor/broadcast_to/platforms/cpu_worker/local.cpp.jinja",
        call, {"value": "float", "result": "float"}, arch="FTT_ARCH_CPU", defines=("-std=c++20",),
    )
    lib.run_team(*(array.ctypes.data_as(ctypes.c_void_p) for array in (source, result)))
    np.testing.assert_array_equal(result, np.tile(f32(bf16(source)), 2))


@pytest.mark.skipif(platform.system() == "Windows", reason="OpenMP host build")
@pytest.mark.parametrize("encoding", [None, "Q8_0"])
def test_cpu_worker_embedding_respects_weight_storage(tmp_path, encoding):
    codes = np.arange(-32, 32, dtype=np.int8).reshape(2, 32)
    values = codes.astype(np.float32) / 2
    ids = np.array([1, 0], np.int32)
    result = np.full_like(values, np.nan)
    weight = values
    element_type = "float"
    if encoding is not None:
        weight = np.empty((2, 34), np.uint8)
        weight[:, :2] = np.frombuffer(np.float16(0.5).tobytes(), np.uint8)
        weight[:, 2:] = codes.view(np.uint8)
        element_type = "unsigned char"
    call = dict(
        family="embedding", variant="decode", indices="ids", weight="weight", result="result",
        rows=2, row_active="True", indices_offset="embedding_row", writer_active="True",
        vocab_size=2, padding_idx=-1, local_capacity=32, active="32", weight_encoding=encoding,
        native_weight_row_offset=None if encoding is None else "token_id * 34",
        global_feature="local_offsets", weight_offset="token_id * 32 + local_offsets",
        result_offset="embedding_row * 32 + local_offsets",
    )
    lib = worker_library(
        tmp_path, "kernels/embedding/embedding/platforms/cpu_worker/decode.cpp.jinja",
        call, {"ids": "int", "weight": element_type, "result": "float"},
        arch="FTT_ARCH_CPU", defines=("-std=c++20",),
    )
    lib.run_team(*(array.ctypes.data_as(ctypes.c_void_p) for array in (ids, weight, result)))
    np.testing.assert_array_equal(result, values[ids])
