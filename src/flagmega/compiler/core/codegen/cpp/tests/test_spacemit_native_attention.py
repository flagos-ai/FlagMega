# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import pytest


from flagmega.compiler.core.codegen.cpp.tests.test_spacemit_native_team import k3_native_flags  # noqa: F401


def test_k3_fp16_attention_weights_and_key_packing(tmp_path, monkeypatch, k3_native_flags):  # noqa: F811
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import cpp_include_flags

    flags, libraries = k3_native_flags
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "fp16_attention.cc", tmp_path / "fp16_attention"
    source.write_text(r"""
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;
using namespace group8_attention;

int main(int argc, char **argv) {
    assert(argc == 2);
    constexpr Index tokens = score_tile + 5;
    alignas(64) _Float16 cache[tokens][2 * width];
    Index positions[tokens];
    Workspace work;
    for (Index i = 0; i < tokens; ++i) {
        positions[i] = (tokens - 1 - i) * 2 * width;
        for (Index j = 0; j < width; ++j) {
            cache[i][j] = _Float16(float((i * 31 + j * 13) % 47 - 23) / 32);
            cache[i][width + j] = _Float16(float((i * 19 + j * 23) % 53 - 26) / 64);
        }
    }
    for (Index h = 0; h < group; ++h)
        for (Index j = 0; j < width; ++j)
            work.query[h * width + j] = float((h * 17 + j * 7) % 19 - 9) / 16;
    constexpr float scale = 0.0625f;
    float result[group * width];
#if defined(FTT_SPACEMIT_SPERT)
    assert(attention_pv_f16_enabled() == (argv[1][0] == '1'));
    auto *stream = ftt::arch::a100_stream();
    assert(stream);
    const auto compute = [&](Index, Index, spert::Context *) {
        const ftt::arch::spacemit::binding binding(ftt::arch::spacemit::host_policy);
        alignas(64) _Float16 packed[score_tile * width];
        pack_half_tile(packed, score_tile, width, [&](Index row, Index col) {
            return (&cache[0][0])[positions[row] + col];
        });
        for (Index t = 0; t < score_tile; ++t)
            for (Index j = 0; j < width; ++j)
                assert(packed[j / 8 * score_tile * 8 + t * 8 + j % 8]
                       == cache[tokens - 1 - t][j]);
        std::fill_n(work.partial.maximum, group, -std::numeric_limits<float>::infinity());
        std::fill_n(work.partial.sum, group, 0.f);
        for (auto &row : work.partial.value)
            std::fill_n(row, width, std::numeric_limits<float>::quiet_NaN());
        accumulate_tile_f16(work, &cache[0][0], width, positions, tokens, scale);
    };
    auto job = ftt::arch::launch_a100(*stream, 0, 1, compute, ftt::arch::resident_dispatch);
    assert(job.sync() == spert::Status::Ok);
    for (Index h = 0; h < group; ++h)
        for (Index j = 0; j < width; ++j)
            result[h * width + j] = work.partial.value[h][j] / work.partial.sum[h];
#else
    const auto tensor = [](float *data) {
        return Tensor(reinterpret_cast<Byte *>(data), Type::f32, {1, group, width}, {group * width, width, 1});
    };
    float gate[group * width]{};
    const Tensor kv(reinterpret_cast<Byte *>(cache), Type::f16, {tokens, 1, 2, 1, 1, width},
                    {2 * width, 2 * width, width, width, width, 1});
    attention_group8_decode(tensor(work.query), kv, tensor(gate), tensor(result), positions, &tokens,
                            tokens, 1, group, scale);
    for (auto &v : result) v *= 2.f; // Undo the sigmoid gate at zero.
#endif
    for (Index h = 0; h < group; ++h) {
        float weights[tokens], total = 0.f;
        for (Index t = 0; t < tokens; ++t) {
            float dot = 0.f;
            for (Index j = 0; j < width; ++j)
                dot = std::fma(work.query[h * width + j], float(cache[tokens - 1 - t][j]), dot);
            weights[t] = std::exp(dot * scale);
            total += weights[t];
        }
        for (Index j = 0; j < width; ++j) {
            float expected = 0.f;
            for (Index t = 0; t < tokens; ++t)
                expected = std::fma(weights[t], float(cache[tokens - 1 - t][width + j]), expected);
            assert(std::abs(result[h * width + j] - expected / total) < 2e-4f);
        }
    }
}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, *cpp_include_flags(), str(source), "-o", str(binary), *libraries], check=True)
    monkeypatch.delenv("FLAGMEGA_K3_ATTN_REDUCE", raising=False)
    monkeypatch.setenv("FLAGMEGA_K3_ATTN_IME2", "1")
    monkeypatch.delenv("FLAGMEGA_K3_ATTN_PV_F16", raising=False)
    subprocess.run([str(binary), "0"], check=True, timeout=30)
    for mode in ("0", "1"):
        monkeypatch.setenv("FLAGMEGA_K3_ATTN_PV_F16", mode)
        subprocess.run([str(binary), mode], check=True, timeout=30)


def test_k3_dense_matmul_transposed_f32_decode_matches_reference(tmp_path):
    """Unpacked transposed FP32 GEMV/small-batch path matches scalar reference."""
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import cpp_include_flags

    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source = tmp_path / "f32_gemv.cc"
    binary = tmp_path / "f32_gemv"
    source.write_text("""
#include <cassert>
#include <cmath>
#include <vector>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>

using namespace ftt::kernels::strided;

int main() {
    for (Index rows : {Index(1), Index(2), Index(4)}) {
        constexpr Index cols = 67, width = 256;
        std::vector<float> a(rows * width), b(cols * width), out(rows * cols, 0.f);
        for (Index i = 0; i < rows * width; ++i) a[i] = ((i * 17 % 97) - 48) * 0.031f;
        for (Index i = 0; i < cols * width; ++i) b[i] = ((i * 13 % 89) - 44) * 0.029f;
        const Tensor ta(reinterpret_cast<Byte *>(a.data()), Type::f32, {rows, width}, {width, 1});
        const Tensor tb(reinterpret_cast<Byte *>(b.data()), Type::f32, {cols, width}, {width, 1});
        const Tensor to(reinterpret_cast<Byte *>(out.data()), Type::f32, {rows, cols}, {cols, 1});
        hc_projection({ta, tb}, {to});
        for (Index r = 0; r < rows; ++r) {
            for (Index c = 0; c < cols; ++c) {
                float expected = 0.f;
                for (Index k = 0; k < width; ++k) expected += a[r * width + k] * b[c * width + k];
                assert(std::abs(out[r * cols + c] - expected) < 1e-3f);
            }
        }
    }
    return 0;
}
""")
    subprocess.run([
        compiler, "-std=c++20", "-O2", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
        *cpp_include_flags(), str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)
