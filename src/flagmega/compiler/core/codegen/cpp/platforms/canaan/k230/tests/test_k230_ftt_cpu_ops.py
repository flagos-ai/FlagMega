# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import flagmega
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import cpp_include_flags

OPS_ROOT = Path(flagmega.__file__).resolve().parent / "compiler/ops"
CPU_SOURCES = (
    "attention/rotary_embedding/kernel.cpp",
    "attention/qkv_rope_with_cache/kernel.cpp",
    "elementwise/elementwise/add.cpp",
    "embedding/embedding/kernel.cpp",
    "matmul/matmul_glu/kernel.cpp",
    "norm/norm_apply/kernel.cpp",
    "norm/norm_stats/kernel.cpp",
    "norm/rms_norm/kernel.cpp",
    "sampling/greedy_sample/kernel.cpp",
)


def _op_path(relative):
    domain, path = relative.split("/", 1)
    return OPS_ROOT / domain / f"codegen/cpp/include/ftt/ops/{domain}/platforms/canaan/k230" / path


def test_cpu_op_sources_have_no_ggml_headers():
    sources = (*CPU_SOURCES, *(source.replace(".cpp", ".h") for source in CPU_SOURCES),
               "attention/cache.h", "attention/cache_detail.h", "attention/cache_rows.h",
               "attention/paged_attention/kernel.cpp", "attention/paged_attention/kernel.h",
               "attention/paged_attention/rows.cpp", "attention/paged_attention/rows.h",
               "attention/qkv_rope_with_cache/rows.h", "attention/rotary_embedding/rows.h",
               "norm/norm_stats/detail.h")
    ggml_include = re.compile(r'^\s*#\s*include\s*[<"](?:ggml[^>"]*\.h|vec\.h)[>"]', re.MULTILINE)
    offenders = [source for source in sources if ggml_include.search(_op_path(source).read_text())]
    assert offenders == []


@pytest.fixture(scope="module")
def cpu_ops(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for the K230 host C++ tests")
    work = tmp_path_factory.mktemp("k230_cpu_ops")
    shim = work / "cpu_ops.cpp"
    headers = [f'#include <ftt/ops/{domain}/platforms/canaan/k230/{path}>' for domain, path in (
        source.replace(".cpp", ".h").split("/", 1) for source in CPU_SOURCES
    )]
    shim.write_text("\n".join(headers) + '''
#include <ftt/arch/riscv64/primitive_ops.h>
#include <ftt/ops/attention/platforms/canaan/k230/qkv_rope_with_cache/rows.h>
#include <ftt/ops/attention/platforms/canaan/k230/rotary_embedding/rows.h>
#include <type_traits>

using namespace flagmega_k230_cpu;
static_assert(std::is_same_v<decltype(CacheView::kv_caches), uint16_t *>);

static void widen_f16_row(const uint16_t *input, float *output, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        output[i] = ftt::f16_to_f32(input[i]);
    }
}

extern "C" {
auto * cpu_add = &add_f32;
auto * cpu_norm_stats = &norm_stats_f32;
auto * cpu_norm_apply = &norm_apply_f32;
auto * cpu_rms_norm = &rms_norm_f32;
auto * cpu_rotary = &rotary_f32;
auto * cpu_qkv_rope_cache = &qkv_rope_cache_f32;
auto * cpu_rotary_rows = &rotary_rows_f32;
auto * cpu_qkv_rope_cache_rows = &qkv_rope_cache_rows_f32;
auto * cpu_silu_product = &silu_product_f32;
auto * cpu_greedy = &greedy_f32;
auto * cpu_embedding = &embedding_iq4_f32;
auto * cpu_narrow_f16 = &ftt::riscv64::narrow_f16_row;
auto * cpu_widen_f16 = &widen_f16_row;
}
''')
    library = work / "cpu_ops.so"
    result = subprocess.run([
        compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-fPIC", "-shared", "-Wl,--no-undefined",
        *cpp_include_flags(), str(shim), *(str(_op_path(source)) for source in CPU_SOURCES),
        "-o", str(library),
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return ctypes.CDLL(str(library))


F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
U16 = np.ctypeslib.ndpointer(dtype=np.uint16, flags="C_CONTIGUOUS")
I32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
U8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
Int64 = ctypes.c_int64
Int32 = ctypes.c_int32
Float = ctypes.c_float


def _entry(library, name, *args):
    return ctypes.CFUNCTYPE(None, *args).in_dll(library, f"cpu_{name}")


def test_add(cpu_ops):
    lhs = np.array([[1, 2, 2**-149, -0.0], [-3, 4, -2**-149, -0.0]], dtype=np.float32)
    rhs = np.array([[1, -2, 2**-149, 0.0], [5, -2, 0.0, -0.0]], dtype=np.float32)
    output = np.empty_like(lhs)
    add = _entry(cpu_ops, "add", F32, F32, Int64, F32)
    add(lhs, rhs, lhs.size, output)
    np.testing.assert_array_equal(output.view(np.uint32), (lhs + rhs).view(np.uint32))


def _mean_squares(input):
    # Square in FP32, then accumulate from left to right in FP64.
    squares = np.multiply(input, input)
    return (np.cumsum(squares, axis=-1, dtype=np.float64)[..., -1] / input.shape[-1]).astype(np.float32)


def _normalized(input, stats, epsilon, weight):
    return (input * (np.float32(1) / np.sqrt(stats + epsilon))[..., None]) * weight


def test_normalization(cpu_ops):
    rng = np.random.default_rng(230)
    rows, columns = 4, 131
    values = rng.normal(size=(rows, columns)).astype(np.float32)
    values[0, :4] = [4096, 1, 1, -0.0]
    values[-1] = np.float32(-0.0)
    weight = rng.uniform(0.1, 2, columns).astype(np.float32)
    bias = np.zeros(columns, dtype=np.float32)
    epsilon = np.float32(1e-5)
    stats = np.empty(rows, dtype=np.float32)
    output = np.empty_like(values)

    _entry(cpu_ops, "norm_stats", F32, Int64, Int64, F32)(values, rows, columns, stats)
    np.testing.assert_array_equal(stats.view(np.uint32), _mean_squares(values).view(np.uint32))

    supplied = stats + np.float32(0.5)
    apply = _entry(cpu_ops, "norm_apply", F32, F32, F32, F32, Int64, Int64, Float, F32)
    apply(values, supplied, weight, bias, rows, columns, epsilon, output)
    np.testing.assert_array_equal(output.view(np.uint32),
                                  _normalized(values, supplied, epsilon, weight).view(np.uint32))

    weight_bias = np.float32(-0.25)
    rms = _entry(cpu_ops, "rms_norm", F32, F32, Int64, Int64, Float, F32, Float)
    rms(values, weight, rows, columns, epsilon, output, weight_bias)
    np.testing.assert_array_equal(output.view(np.uint32),
                                  _normalized(values, stats, epsilon, weight + weight_bias).view(np.uint32))

    # Signed-zero contract: rms_norm applies `weight + (+0.0)` (-0.0 + +0.0 == +0.0),
    # while norm_apply multiplies directly by `scale` (-0.0 preserved).
    sz_in = np.ones((1, 4), dtype=np.float32)
    sz_stats = np.ones((1,), dtype=np.float32)
    sz_w = np.full((4,), np.float32(-0.0), dtype=np.float32)
    sz_zero_bias = np.zeros((4,), dtype=np.float32)
    sz_rms_out = np.empty_like(sz_in)
    sz_apply_out = np.empty_like(sz_in)
    rms(sz_in, sz_w, 1, 4, epsilon, sz_rms_out, np.float32(0.0))
    apply(sz_in, sz_stats, sz_w, sz_zero_bias, 1, 4, epsilon, sz_apply_out)
    np.testing.assert_array_equal(sz_rms_out.view(np.uint32), np.zeros((1, 4), dtype=np.uint32))
    np.testing.assert_array_equal(sz_apply_out.view(np.uint32), np.full((1, 4), 0x80000000, dtype=np.uint32))


def test_fp16_conversion(cpu_ops):
    half = np.arange(2**16, dtype=np.uint16)
    wide = np.empty(half.size, dtype=np.float32)
    _entry(cpu_ops, "widen_f16", U16, F32, ctypes.c_size_t)(half, wide, half.size)
    finite_or_inf = ~np.isnan(half.view(np.float16))
    expected_wide = half.view(np.float16).astype(np.float32)
    np.testing.assert_array_equal(wide[finite_or_inf].view(np.uint32), expected_wide[finite_or_inf].view(np.uint32))
    np.testing.assert_array_equal(np.isnan(wide), ~finite_or_inf)

    # Test both sides of every positive FP16 rounding boundary and the exact midpoint.
    representable = expected_wide[:0x7c00]
    midpoints = np.r_[(representable[1:] + representable[:-1]) * np.float32(0.5), np.float32(65520)]
    boundaries = np.concatenate([representable, midpoints, np.nextafter(midpoints, np.float32(0)),
                                 np.nextafter(midpoints, np.float32(np.inf)), [np.float32(np.inf)]])
    nan = np.array([0x7f800001, 0x7fc20000, 0xff800001, 0xffc20000], dtype=np.uint32).view(np.float32)
    values = np.concatenate([boundaries, -boundaries, nan])
    with np.errstate(over="ignore", invalid="ignore"):
        expected = values.astype(np.float16).view(np.uint16)
    expected[-4:] = [0x7e00, 0x7e00, 0xfe00, 0xfe00]
    actual = np.empty(values.size, dtype=np.uint16)
    _entry(cpu_ops, "narrow_f16", F32, U16, ctypes.c_size_t)(values, actual, actual.size)
    np.testing.assert_array_equal(actual, expected)


class CacheConfig(ctypes.Structure):
    _fields_ = [(name, Int64) for name in ("num_layers", "num_kv_heads", "head_dim", "block_size", "num_blocks")]


class CacheView(ctypes.Structure):
    _fields_ = [("kv_caches", ctypes.POINTER(ctypes.c_uint16)),
                ("query_start_loc", ctypes.POINTER(Int32)), ("seq_lens", ctypes.POINTER(Int32)),
                ("slot_mapping", ctypes.POINTER(Int64)), ("block_table", ctypes.POINTER(Int32))]


def _rotate(values, cosine, sine):
    first, second = np.split(values, 2, axis=-1)
    return np.concatenate([first * cosine - second * sine, first * sine + second * cosine], axis=-1)


@pytest.mark.parametrize(("rows", "advance"), [(1, False), (3, True)])
def test_rotary_and_qkv_cache(cpu_ops, rows, advance):
    rng = np.random.default_rng(31)
    blocks, layers, block_size, kv_heads, width, heads = 3, 2, 4, 2, 8, 4
    config = CacheConfig(layers, kv_heads, width, block_size, blocks)
    cache = np.full((blocks, layers, 2, block_size, kv_heads, width), 0x3c00, dtype=np.uint16)
    block_table = (Int32 * blocks)(2, 0, 1)
    position, layer = 7, 1
    sequence = (Int32 * 1)(position)
    slot = (Int64 * 1)(-1)
    starts = (Int32 * 2)(-1, -1)
    state = CacheView(cache.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), starts, sequence, slot, block_table)
    cosine = np.empty((rows, width), dtype=np.float32)
    sine = np.empty_like(cosine)
    theta = np.float32(10000)
    state_ptr, config_ptr = ctypes.POINTER(CacheView), ctypes.POINTER(CacheConfig)
    if rows == 1:
        _entry(cpu_ops, "rotary", state_ptr, config_ptr, Float, F32, F32)(state, config, theta, cosine, sine)
    else:
        rotary = _entry(cpu_ops, "rotary_rows", state_ptr, config_ptr, Float, Int64, F32, F32)
        rotary(state, config, theta, rows, cosine, sine)
    half = width // 2
    positions = np.arange(position, position + rows, dtype=np.float32)
    angles = positions[:, None] * theta ** (-2 * np.arange(half, dtype=np.float32) / width)
    np.testing.assert_allclose(cosine, np.tile(np.cos(angles), (1, 2)), atol=1e-7, rtol=1e-6)
    np.testing.assert_allclose(sine, np.tile(np.sin(angles), (1, 2)), atol=1e-7, rtol=1e-6)

    query = rng.normal(size=(rows, heads, width)).astype(np.float32)
    key = rng.normal(size=(rows, kv_heads, width)).astype(np.float32)
    value = rng.normal(size=key.shape).astype(np.float32)
    value[0, 0] = [-0.0, 2**-25, 2**-24, 3 * 2**-25, 2**-14, 65504, 65520, -2**-24]
    q_scale = rng.uniform(0.4, 1.5, width).astype(np.float32)
    k_scale = rng.uniform(0.4, 1.5, width).astype(np.float32)
    bias = np.zeros(width, dtype=np.float32)
    q_stats, k_stats = _mean_squares(query), _mean_squares(key)
    q_eps, k_eps = np.float32(1e-5), np.float32(1e-3)
    output = np.empty_like(query)
    inputs = (query, key, value, q_scale, k_scale, bias, bias, cosine, sine, q_stats, k_stats, state, config)
    inputs_types = (*([F32] * 11), state_ptr, config_ptr)
    controls = (heads, layer, advance, q_eps, k_eps, output)
    control_types = (Int64, Int32, ctypes.c_bool, Float, Float, F32)
    if rows == 1:
        fused = _entry(cpu_ops, "qkv_rope_cache", *inputs_types, *control_types)
        fused(*inputs, *controls)
    else:
        fused = _entry(cpu_ops, "qkv_rope_cache_rows", *inputs_types, Int64, *control_types)
        fused(*inputs, rows, *controls)
    cos_half, sin_half = cosine[:, None, :half], sine[:, None, :half]
    expected_query = _rotate(_normalized(query, q_stats, q_eps, q_scale), cos_half, sin_half)
    np.testing.assert_array_equal(output, expected_query)
    expected = np.full_like(cache, 0x3c00)
    expected_key = _rotate(_normalized(key, k_stats, k_eps, k_scale), cos_half, sin_half)
    with np.errstate(over="ignore"):
        value_bits = value.astype(np.float16).view(np.uint16)
    key_bits = expected_key.astype(np.float16).view(np.uint16)
    for row in range(rows):
        page, offset = divmod(position + row, block_size)
        expected[block_table[page], layer, 0, offset] = key_bits[row]
        expected[block_table[page], layer, 1, offset] = value_bits[row]
    np.testing.assert_array_equal(cache, expected)
    assert (sequence[0], slot[0], list(starts)) == (position + rows * advance, position, [0, rows])


def test_silu_product(cpu_ops):
    gate = np.linspace(-20, 20, 35, dtype=np.float32).reshape(5, 7)
    gate[0, :4] = [-100, -0.0, 0.0, 100]
    up = np.linspace(-2, 3, gate.size, dtype=np.float32).reshape(gate.shape)
    output = np.empty_like(gate)
    glu = _entry(cpu_ops, "silu_product", F32, F32, Int64, F32)
    with np.errstate(over="ignore"):
        expected = (gate / (np.float32(1) + np.exp(-gate))) * up
    glu(gate, up, gate.size, output)
    # The x86 SIMD approximation and NumPy's exp have separate FP32 rounding.
    np.testing.assert_array_max_ulp(output, expected, maxulp=4)
    glu(gate, up, gate.size, gate)
    np.testing.assert_array_equal(gate, output)


def test_greedy(cpu_ops):
    logits = np.array([[-1, 3, 3, 1], [-np.inf, -np.inf, -np.inf, -np.inf],
                       [1, 2, np.nan, np.nan], [np.nan, 1, np.inf, 2]], dtype=np.float32)
    output = np.empty(logits.shape[0], dtype=np.int32)
    _entry(cpu_ops, "greedy", F32, Int64, Int64, I32)(logits, *logits.shape, output)
    np.testing.assert_array_equal(output, np.argmax(logits, axis=1))


def test_iq4_xs_embedding(cpu_ops):
    rng = np.random.default_rng(44)
    vocabulary, blocks, groups, lanes = 3, 2, 8, 32
    pack_shape = (vocabulary, blocks)
    scale_bits = np.array([[0x0001, 0x03ff], [0x8000, 0x0400], [0x7bff, 0xbc00]], dtype="<u2")
    scales = rng.integers(0, 64, (*pack_shape, groups), dtype=np.uint8)
    scales[..., :3] = [0, 32, 63]
    codes = rng.integers(0, 16, (*pack_shape, groups, lanes), dtype=np.uint8)
    quants = codes[..., :16] | (codes[..., 16:] << 4)
    high_scale = np.sum((scales.astype("<u2") >> 4) << (2 * np.arange(groups, dtype="<u2")), axis=-1).astype("<u2")
    low_scale = (scales[..., ::2] & 15) | ((scales[..., 1::2] & 15) << 4)
    weights = np.concatenate([scale_bits.view(np.uint8).reshape(*pack_shape, 2),
                              high_scale.view(np.uint8).reshape(*pack_shape, 2), low_scale,
                              quants.reshape(*pack_shape, groups * 16)], axis=-1)
    levels = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
    group_scales = scale_bits.view("<f2").astype(np.float32)[..., None] * (scales.astype(np.float32) - 32)
    width = blocks * groups * lanes
    table = (group_scales[..., None] * levels[codes]).reshape(vocabulary, width)

    ids = np.array([2, 0, 2, 1], dtype=np.int32)
    output = np.empty((ids.size, width), dtype=np.float32)
    embed = _entry(cpu_ops, "embedding", U8, ctypes.c_size_t, Int64, Int64, I32, Int64, F32)
    embed(weights, weights.nbytes, vocabulary, width, ids, ids.size, output)
    np.testing.assert_array_equal(output.view(np.uint32), table[ids].view(np.uint32))


def test_k230_fast_math_macro_include_order_and_conflict(tmp_path):
    import os

    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for arch_types include-order tests")

    # 1. Canaan header first with legacy -DFLAGMEGA_K230_FAST_MATH=1 forwards FLAGMEGA_FAST_MATH=1
    #    so both rvv_math_policy and k230_math_policy resolve to fast (and DeltaState is 2 bytes on RVV+Zvfh).
    canaan_first = tmp_path / "math_policy_canaan_first.cpp"
    canaan_first.write_text(
        "#include <ftt/arch/canaan/arch_types.h>\n"
        "#include <ftt/arch/riscv64/arch_types.h>\n"
        "#include <ftt/ops/recurrent/platforms/riscv64/rvv/gdn.h>\n"
        "static_assert(ftt::canaan::k230_math_policy == ftt::math_policy::fast);\n"
        "static_assert(ftt::riscv64::rvv_math_policy == ftt::math_policy::fast);\n"
        "#if !defined(FLAGMEGA_FAST_MATH) || !FLAGMEGA_FAST_MATH\n"
        '#error "FLAGMEGA_K230_FAST_MATH=1 must forward FLAGMEGA_FAST_MATH=1"\n'
        "#endif\n"
        "#if defined(__riscv_vector) && defined(__riscv_zvfh)\n"
        "static_assert(ftt::ops::recurrent::rvv::gdn_math_policy == ftt::math_policy::fast);\n"
        "static_assert(sizeof(ftt::ops::recurrent::rvv::DeltaState) == 2);\n"
        "#endif\n"
        "int main() { return 0; }\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        [compiler, "-std=c++17", "-DFLAGMEGA_K230_FAST_MATH=1", *cpp_include_flags(), "-fsyntax-only", str(canaan_first)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr

    # 2. Shared header BEFORE canaan/arch_types.h with ONLY -DFLAGMEGA_K230_FAST_MATH=1 must hard-fail
    #    rather than silently resolving rvv_math_policy=exact or 4-byte DeltaState.
    for name, includes in (
        (
            "riscv_first_only_k230_macro",
            "#include <ftt/arch/riscv64/arch_types.h>\n"
            "#include <ftt/arch/canaan/arch_types.h>\n",
        ),
        (
            "gdn_first_only_k230_macro",
            "#include <ftt/ops/recurrent/platforms/riscv64/rvv/gdn.h>\n"
            "#include <ftt/arch/canaan/arch_types.h>\n",
        ),
    ):
        probe = tmp_path / f"{name}.cpp"
        probe.write_text(includes + "int main() { return 0; }\n", encoding="utf-8")
        bad = subprocess.run(
            [compiler, "-std=c++17", "-DFLAGMEGA_K230_FAST_MATH=1", *cpp_include_flags(), "-fsyntax-only", str(probe)],
            capture_output=True,
            text=True,
        )
        assert bad.returncode != 0
        assert "requires -DFLAGMEGA_FAST_MATH=1" in (bad.stdout + bad.stderr)

    # 3. Shared gdn.h BEFORE canaan/arch_types.h with BOTH aliases succeeds and agrees on fast + 2-byte DeltaState.
    both_macros = tmp_path / "math_policy_gdn_first_both.cpp"
    both_macros.write_text(
        "#include <ftt/ops/recurrent/platforms/riscv64/rvv/gdn.h>\n"
        "#include <ftt/arch/canaan/arch_types.h>\n"
        "static_assert(ftt::canaan::k230_math_policy == ftt::math_policy::fast);\n"
        "static_assert(ftt::riscv64::rvv_math_policy == ftt::math_policy::fast);\n"
        "#if defined(__riscv_vector) && defined(__riscv_zvfh)\n"
        "static_assert(ftt::ops::recurrent::rvv::gdn_math_policy == ftt::math_policy::fast);\n"
        "static_assert(sizeof(ftt::ops::recurrent::rvv::DeltaState) == 2);\n"
        "#endif\n"
        "int main() { return 0; }\n",
        encoding="utf-8",
    )
    ok_both = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-DFLAGMEGA_K230_FAST_MATH=1",
            "-DFLAGMEGA_FAST_MATH=1",
            *cpp_include_flags(),
            "-fsyntax-only",
            str(both_macros),
        ],
        capture_output=True,
        text=True,
    )
    assert ok_both.returncode == 0, ok_both.stdout + ok_both.stderr

    rvv_cxx = os.environ.get("K230_RISCV_CXX") or shutil.which("riscv64-unknown-linux-gnu-g++")
    if rvv_cxx:
        rvv_compilers = [
            [rvv_cxx, "-std=c++17", "-march=rv64gcv_zvfh", "-mabi=lp64d"],
        ]
        clang = shutil.which("clang++")
        toolchain_root = Path(rvv_cxx).resolve().parent.parent
        sysroot = toolchain_root / "sysroot"
        if clang and sysroot.is_dir():
            rvv_compilers.append([
                clang,
                "--target=riscv64-unknown-linux-gnu",
                f"--gcc-toolchain={toolchain_root}",
                f"--sysroot={sysroot}",
                "-std=c++17",
                "-march=rv64gcv_zvfh",
                "-mabi=lp64d",
            ])
        for cmd_prefix in rvv_compilers:
            for src, flags in (
                (canaan_first, ["-DFLAGMEGA_K230_FAST_MATH=1"]),
                (both_macros, ["-DFLAGMEGA_K230_FAST_MATH=1", "-DFLAGMEGA_FAST_MATH=1"]),
            ):
                rvv_res = subprocess.run(
                    [*cmd_prefix, *flags, *cpp_include_flags(), "-fsyntax-only", str(src)],
                    capture_output=True,
                    text=True,
                )
                assert rvv_res.returncode == 0, rvv_res.stdout + rvv_res.stderr
            for bad_name in ("riscv_first_only_k230_macro", "gdn_first_only_k230_macro"):
                rvv_bad = subprocess.run(
                    [*cmd_prefix, "-DFLAGMEGA_K230_FAST_MATH=1", *cpp_include_flags(), "-fsyntax-only",
                     str(tmp_path / f"{bad_name}.cpp")],
                    capture_output=True,
                    text=True,
                )
                assert rvv_bad.returncode != 0
                assert "requires -DFLAGMEGA_FAST_MATH=1" in (rvv_bad.stdout + rvv_bad.stderr)

    # 4. Conflicting macro definitions fail immediately.
    conflict = tmp_path / "math_policy_conflict.cpp"
    conflict.write_text("#include <ftt/arch/canaan/arch_types.h>\nint main() { return 0; }\n", encoding="utf-8")
    res = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-DFLAGMEGA_K230_FAST_MATH=0",
            "-DFLAGMEGA_FAST_MATH=1",
            *cpp_include_flags(),
            "-fsyntax-only",
            str(conflict),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "Conflicting FLAGMEGA_K230_FAST_MATH and FLAGMEGA_FAST_MATH" in (res.stdout + res.stderr)


def test_paged_attention_runs_without_ggml(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for standalone paged_attention test")
    probe = tmp_path / "paged_attn_probe.cpp"
    probe.write_text(
        """
#include <flagmega/platforms/canaan/k230/cpu_helpers.h>
#include <ftt/dtype.h>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

int main() {
    using namespace flagmega_k230_cpu;
    CacheConfig cfg{1, 1, 8, 4, 2};
    const int64_t heads = 2;
    const float scale = 1.0f / std::sqrt(float(cfg.head_dim));
    Attention attn(cfg, heads, scale, 3);
    assert(attn.staging_bytes() == 0);
    assert(attn.workspace_bytes() > 0);

    std::vector<uint16_t> kv(size_t(cfg.num_blocks) * cfg.num_layers * 2 * cfg.block_size * cfg.num_kv_heads * cfg.head_dim, 0);
    for (int pos = 0; pos < 5; ++pos) {
        for (int d = 0; d < cfg.head_dim; ++d) {
            const size_t base = size_t(((pos / cfg.block_size) * cfg.num_layers * 2) * cfg.block_size + (pos % cfg.block_size)) * cfg.head_dim;
            const size_t vbase = size_t(((pos / cfg.block_size) * cfg.num_layers * 2 + 1) * cfg.block_size + (pos % cfg.block_size)) * cfg.head_dim;
            kv[base + d] = ftt::f32_to_f16(0.1f * float(pos + 1) + 0.05f * float(d));
            kv[vbase + d] = ftt::f32_to_f16(float(pos + 1) + 0.25f * float(d));
        }
    }
    int32_t block_table[2] = {0, 1};
    int32_t starts_1[2] = {0, 1};
    int32_t seq_1[1] = {3};
    int64_t slot_1[1] = {2};
    CacheView view1{kv.data(), starts_1, seq_1, slot_1, block_table};

    std::vector<float> q(size_t(3) * heads * cfg.head_dim, 0.25f);
    std::vector<float> out1(size_t(heads) * cfg.head_dim, 0.0f);
    void * ws = std::aligned_alloc(64, (attn.workspace_bytes() + 63) / 64 * 64);
    assert(ws != nullptr);
    attn.run(q.data(), view1, 0, out1.data(), ws, attn.workspace_bytes());
    for (float v : out1) { assert(std::isfinite(v) && v > 0.0f); }

    int32_t starts_3[2] = {0, 3};
    int32_t seq_3[1] = {5};
    int64_t slot_3[1] = {2};
    CacheView view3{kv.data(), starts_3, seq_3, slot_3, block_table};
    std::vector<float> out3(size_t(3) * heads * cfg.head_dim, 0.0f);
    attention_rows_f32(attn, q.data(), 3, heads, view3, cfg, 0, out3.data(), ws, attn.workspace_bytes());
    // Row 0 of multi-row call at base=2 must match single-row call at base=2.
    for (size_t i = 0; i < out1.size(); ++i) {
        assert(std::fabs(out3[i] - out1[i]) < 1e-6f);
    }

    // Two-key F64 cancellation fixture: products [2^26, 1, -2^26, 0] must sum to 1 in F64
    // (whereas an F32 accumulator loses +1 and collapses to 0, yielding equal softmax weights 0.5/0.5).
    {
        CacheConfig ccfg{1, 1, 4, 4, 1};
        Attention cattn(ccfg, 1, 1.0f, 1);
        std::vector<uint16_t> ckv(2 * 4 * 4, 0);
        // Key 0: [2^14, 1, -2^14, 0], Value 0: [1, 0, 0, 0]
        // Key 1: [0, 0, 0, 0],        Value 1: [0, 1, 0, 0]
        ckv[0] = ftt::f32_to_f16(16384.0f);
        ckv[1] = ftt::f32_to_f16(1.0f);
        ckv[2] = ftt::f32_to_f16(-16384.0f);
        ckv[16] = ftt::f32_to_f16(1.0f);
        ckv[21] = ftt::f32_to_f16(1.0f);
        int32_t cbt[1] = {0}, cstarts[2] = {0, 1}, cseq[1] = {2};
        int64_t cslot[1] = {1};
        CacheView cview{ckv.data(), cstarts, cseq, cslot, cbt};
        float cq[4] = {4096.0f, 1.0f, 4096.0f, 0.0f};
        float cout[4] = {};
        void * cws = std::aligned_alloc(64, (cattn.workspace_bytes() + 63) / 64 * 64);
        assert(cws != nullptr);
        cattn.run(cq, cview, 0, cout, cws, cattn.workspace_bytes());
        const float expected_w0 = std::exp(1.0f) / (std::exp(1.0f) + 1.0f);
        assert(std::fabs(cout[0] - expected_w0) < 2e-3f);
        assert(std::fabs(cout[1] - (1.0f - expected_w0)) < 2e-3f);
        std::free(cws);
    }
    std::free(ws);
    return 0;
}
""",
        encoding="utf-8",
    )
    cpu_helpers = Path(flagmega.__file__).resolve().parent / "runtime/native/canaan/k230/cpu_helpers.cpp"
    binary = tmp_path / "paged_attn_probe"
    res = subprocess.run(
        [
            compiler, "-std=c++17", "-O2", "-ffp-contract=off",
            *cpp_include_flags(), str(probe), str(cpu_helpers), "-o", str(binary), "-lm",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
