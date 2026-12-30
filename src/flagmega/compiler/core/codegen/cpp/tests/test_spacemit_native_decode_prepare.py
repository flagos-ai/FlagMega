# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import pytest


from flagmega.compiler.core.codegen.cpp.tests.test_spacemit_native_team import k3_native_flags  # noqa: F401


def test_k3_decode_prepare_parity(tmp_path, monkeypatch, k3_native_flags):  # noqa: F811
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import cpp_include_flags

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "prepare.cc", tmp_path / "prepare"
    source.write_text(r"""
#include <cassert>
#include <numeric>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

void check_q8_tail_extremes() {
    Q8PanelV2 weights{};
    ActivationBlock a{};
    std::fill_n(a.qs, 32, std::int8_t(-128));
    a.scale = 0.25f;
    float out[4]{};
    for (int lane = 0; lane < 4; ++lane) {
        weights.scale[lane] = _Float16(0.5f);
        for (int half = 0; half < 2; ++half)
            std::fill_n(weights.qs[0][half][lane], 16, std::int8_t(-128 + lane));
    }
    q8_hc_down_tail(&weights, &a, 1, 4, out);
    for (int lane = 0; lane < 4; ++lane)
        assert(out[lane] == 512.f * (128 - lane));
}

void check_q8() {
    check_q8_tail_extremes();
    constexpr int blocks = 64, tiles = 32, cols = tiles * q8_panel_n;
    std::vector<Q8PanelV2> weights(tiles * blocks);
    for (int t = 0; t < tiles; ++t)
        for (int b = 0; b < blocks; ++b)
            for (int n = 0; n < q8_panel_n; ++n) {
                auto &w = weights[t * blocks + b];
                w.scale[n] = _Float16(0.0078125f * (1 + (t + b + n) % 13));
                auto &row = w.qs[n / 8];
                for (int j = 0; j < 32; ++j)
                    row[j / 16][n % 8][j % 16] = (t + 3 * b + 7 * n + j) % 19 - 9;
            }
    std::array<ActivationBlock, blocks> a{}, reference{};
    std::array<float, blocks * 32> x;
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 29) - 14) / 32;
    const Tensor input(reinterpret_cast<Byte *>(x.data()), Type::f32, {1, blocks * 32}, {blocks * 32, 1});
    const auto quantized = quantize(input, false, "");
    std::copy(quantized.begin(), quantized.end(), reference.begin());
    std::array<float, cols> actual{}, expected{};
    const auto unused = [](auto, auto, auto) { std::abort(); };
    q8_matmul(nullptr, weights.data(), 0, reference.data(), 1, cols, blocks, expected.data(), unused);
    const auto main_thread = std::this_thread::get_id();
    int prepared = 0;
    const auto prepare = [&] {
        assert(std::this_thread::get_id() == main_thread);
        ++prepared;
        const auto values = quantize(input, false, "");
        std::copy(values.begin(), values.end(), a.begin());
    };
    try {
        q8_matmul(nullptr, weights.data(), 0, a.data(), 1, cols, blocks, actual.data(), unused,
                  [] { throw std::runtime_error("q8 prepare"); });
        std::abort();
    } catch (const std::runtime_error &error) {
        assert(std::string_view(error.what()) == "q8 prepare");
    }
    assert(std::all_of(actual.begin(), actual.end(), [](float v) { return v == 0; }));
    q8_matmul(nullptr, weights.data(), 0, a.data(), 1, cols, blocks, actual.data(), unused, prepare);
    assert(prepared == 1 && actual == expected);

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    auto *stream = ftt::arch::a100_stream();
    assert(stream);
    const ftt::arch::spacemit::binding policy(ftt::arch::spacemit::host_policy);
    const auto activate = [](const float *g, const float *u, ActivationBlock &dst) {
        float hidden[q8_panel_n];
        q4_scalar_gate_activation(g, u, hidden);
        q8_quantize_f32_block(hidden, dst);
    };
    std::array<float, 2048> shared_actual{}, shared_expected{};
    assert(q8_shared_mlp_row(weights.data(), weights.data(), weights.data(),
                             reference.data(), shared_expected.data(), activate));
    a = {};
    assert(q8_shared_mlp_row(weights.data(), weights.data(), weights.data(),
                             a.data(), shared_actual.data(), activate, prepare));
    assert(prepared == 2 && shared_actual == shared_expected);

    std::array<int, 8> calls{};
    shared_actual.fill(0.f);
    assert(q8_shared_mlp_row(weights.data(), weights.data(), weights.data(),
                             a.data(), nullptr, activate, nullptr,
                             [&](int first, int count, const float *tile) {
        assert(first % 256 == 0 && count == 256);
        ++calls[first / 256];
        for (int i = 0; i < count; ++i) shared_actual[first + i] = tile[i] * 0.5f;
    }));
    for (auto count : calls) assert(count == 1);
    for (int i = 0; i < 2048; ++i) assert(shared_actual[i] == shared_expected[i] * 0.5f);

    constexpr int width = 2048, up_blocks = 8, up_cols = 4 * width;
    std::vector<float> streams(up_cols), logits(up_cols), scale(width), mix(width);
    for (int i = 0; i < up_cols; ++i) streams[i] = float(i % 41 - 20) / 32;
    for (int i = 0; i < width; ++i) scale[i] = float(i % 13 + 1) / 8;
    q8_matmul(nullptr, weights.data(), 0, reference.data(), 1, up_cols, up_blocks, logits.data(), unused);
    const auto sigmoid = [](float *gate, int count) {
        for (int i = 0; i < count; ++i) gate[i] = 1.f / (1.f + std::exp(-gate[i]));
    };
    sigmoid(logits.data(), up_cols);
    assert(!std::equal(logits.begin(), logits.begin() + width, logits.begin() + width));
    const auto original = streams;
    for (int mode = 0; mode < 3; ++mode) {
        const bool uniform = mode == 2;
        const auto *scales = mode == 1 ? scale.data() : nullptr;
        std::copy(original.begin(), original.end(), streams.begin());
        auto *out = uniform ? streams.data() : mix.data();
        a = {};
        assert(q8_hc_up_pre_mix_row(weights.data(), a.data(), streams.data(), scales,
                                    uniform, 0.5f, out, sigmoid, prepare));
        for (int col = 0; col < width; ++col) {
            float sum = 0;
            for (int s = 0; s < 4; ++s) sum = std::fma(original[s * width + col], logits[s * width + col], sum);
            const float expected = sum * (uniform ? 0.5f : scales ? scales[col] : 1.f);
            assert(std::abs(out[col] - expected) < 2e-6f);
        }
        if (uniform) assert(std::equal(streams.begin() + width, streams.end(), original.begin() + width));
    }
    assert(prepared == 5);
    shared_actual.fill(0.f);
    assert(ftt::arch::run_in_a100_team(stream, [&] {
        const ftt::arch::spacemit::binding policy(ftt::arch::spacemit::host_policy);
        assert(q8_shared_mlp_row(weights.data(), weights.data(), weights.data(),
                                 reference.data(), shared_actual.data(), activate));
    }));
    assert(shared_actual == shared_expected);
#endif
}

void check_q4() {
    using namespace routed_q4;
    constexpr int gate_blocks = 1, gate_tiles = inner / q4_panel_n;
    std::vector<Q4PanelV2> gate(gate_tiles * gate_blocks), up(gate.size()), down(down_tiles * down_blocks);
    const auto fill = [](auto &bank, int seed) {
        for (std::size_t t = 0; t < bank.size(); ++t) {
            auto &w = bank[t];
            for (int n = 0; n < q4_panel_n; ++n) {
                w.d[n] = _Float16(0.0009765625f * (1 + (t + n + seed) % 3));
                w.dmin[n] = _Float16(0.0009765625f);
                for (int g = 0; g < 8; ++g) {
                    w.scale[g][n] = 1 + (n + g + t) % 3;
                    w.min[g][n] = 1 + (n + t) % 5;
                    for (int j = 0; j < 16; ++j) w.qs[g][n][j] = (t + 7 * n + 3 * j + 5 * g + seed) % 256;
                }
            }
        }
    };
    fill(gate, 1);
    fill(up, 2);
    fill(down, 3);
    const Q4Bank g{nullptr, gate.data(), 0, 0}, u{nullptr, up.data(), 0, 0}, d{nullptr, down.data(), 0, 0};
    const std::array<std::int64_t, routes> experts{};
    const std::array<float, routes> route_weights{0.125f, 0.25f, 0.375f, 0, 0.0625f, 0, 0.125f, 0.0625f};
    std::array<ActivationBlock, 8 * gate_blocks> a{}, reference{};
    std::array<float, gate_blocks * 256> x;
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 31) - 15) / 32;
    const Tensor input(reinterpret_cast<Byte *>(x.data()), Type::f32, {1, gate_blocks * 256}, {gate_blocks * 256, 1});
    const auto quantized = quantize(input, true, "q8_1_rne_hp");
    std::copy(quantized.begin(), quantized.end(), reference.begin());
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    auto *stream = ftt::arch::a100_stream();
    assert(stream);
    const auto check_prepacked = [&](std::int64_t first, std::int64_t, spert::Context *ctx) {
        constexpr int blocks = 8;
        const auto shared = ctx->shared_buffer();
        constexpr auto packed_bytes = blocks * 8 * sizeof(ftt::k3::PackedQ4Act);
        constexpr auto weight_bytes = blocks * sizeof(Q4PanelV2);
        static_assert(packed_bytes % alignof(Q4PanelV2) == 0);
        assert(shared.data && shared.size >= packed_bytes + weight_bytes);
        auto *prepacked = static_cast<ftt::k3::PackedQ4Act *>(shared.data);
        auto *staged = reinterpret_cast<Q4PanelV2 *>(static_cast<std::byte *>(shared.data) + packed_bytes);
        std::array<ActivationBlock, blocks * 8> input;
        for (int i = 0; i < blocks * 8; ++i) {
            input[i] = reference[i % reference.size()];
            input[i].qs[i % 32] = (i % 2) ? -128 : 127;
            input[i].sum = std::accumulate(std::begin(input[i].qs), std::end(input[i].qs), 0);
            input[i].scale *= float(i + 1) / 53;
        }
        ftt::k3::pack_q4_act_tcm(input.data(), prepacked, input.size());
        for (int tile = int(first); tile < int(down.size() / blocks); tile += 8) {
            float want[q4_panel_n], got[q4_panel_n];
            ftt::k3::memcpy_tcm_u4(staged, down.data() + tile * blocks, weight_bytes);
            ftt::k3::q4_ime2_dot_tcm(staged, input.data(), blocks, want);
            ftt::k3::q4_ime2_dot_tcm_prepacked(staged, prepacked, blocks, got);
            assert(std::memcmp(want, got, sizeof(want)) == 0);
        }
    };
    auto work = ftt::arch::launch_a100(*stream, 0, 8, check_prepacked, ftt::arch::resident_dispatch);
    assert(work.sync() == spert::Status::Ok);
#endif
    std::array<float, columns> actual{}, expected{};
    q4_routed_moe_decode(g, u, d, reference.data(), gate_blocks, {experts.data(), experts.size()}, {route_weights.data(), route_weights.size()}, expected.data());
    const auto main_thread = std::this_thread::get_id();
    int prepared = 0;
    std::atomic<int> batches{0};
    const auto activate = [&](const float *gate, const float *up, float *hidden, int count) {
        assert(count == 128);
        ++batches;
        for (int i = 0; i < count; i += q4_panel_n) q4_scalar_gate_activation(gate + i, up + i, hidden + i);
    };
    try {
        q4_routed_moe_decode(g, u, d, a.data(), gate_blocks, {experts.data(), experts.size()}, {route_weights.data(), route_weights.size()}, actual.data(), activate,
                             [] { throw std::runtime_error("q4 prepare"); });
        std::abort();
    } catch (const std::runtime_error &error) {
        assert(std::string_view(error.what()) == "q4 prepare");
    }
    assert(batches == 0);
    q4_routed_moe_decode(g, u, d, a.data(), gate_blocks, {experts.data(), experts.size()}, {route_weights.data(), route_weights.size()}, actual.data(), activate, [&] {
        assert(std::this_thread::get_id() == main_thread);
        ++prepared;
        const auto values = quantize(input, true, "q8_1_rne_hp");
        std::copy(values.begin(), values.end(), a.begin());
    });
    assert(prepared == 1 && batches == routes * inner / 128 && actual == expected);
    assert(std::any_of(actual.begin(), actual.end(), [](float v) { return std::isfinite(v) && v != 0; }));
}

int main() {
    check_q8();
    check_q4();
}
""")
    flags, libraries = k3_native_flags
    monkeypatch.delenv("FLAGMEGA_K3_ROUTED_EXPERT_STREAM", raising=False)
    monkeypatch.setenv("FLAGMEGA_K3_A100_TEAM", "1")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, *cpp_include_flags(), str(source), "-o", str(binary), *libraries], check=True)
    monkeypatch.delenv("FLAGMEGA_K3_Q4_PREPACK", raising=False)
    monkeypatch.delenv("FLAGMEGA_K3_SHARED_GATE_BURST", raising=False)
    subprocess.run([str(binary)], check=True, timeout=30)
    if flags:
        monkeypatch.setenv("FLAGMEGA_K3_Q4_PREPACK", "1")
        monkeypatch.setenv("FLAGMEGA_K3_SHARED_GATE_BURST", "2")
        subprocess.run([str(binary)], check=True, timeout=30)


def test_k3_q8_f32_a100_quant_matches_prequantized_projection(tmp_path, monkeypatch, k3_native_flags):  # noqa: F811
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import cpp_include_flags

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "q8_quant.cc", tmp_path / "q8_quant"
    source.write_text(r"""
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    for (int blocks : {64, 128}) {
        const int k = blocks * 32, cols = 32 * 25 - 7;
        std::vector<Q8PanelV2> weights(25 * blocks);
        std::vector<float> x(k), expected(cols), actual(cols + 2, -1);
        for (int j = 32; j < k; ++j)
            x[j] = (j / 32 % 2 ? 1.f : 0.013f) * ((j - 16) % 32 - 16);
        x[32] = 127.f;
        x[33] = 2.5f;
        x[34] = -1.5f;
        for (int b = 0; b < int(weights.size()); ++b)
            for (int n = 0; n < q8_panel_n; ++n) {
                weights[b].scale[n] = _Float16((1 + (b + n) % 13) * 0.00097f);
                for (int j = 0; j < 32; ++j)
                    weights[b].qs[n / 8][j / 16][n % 8][j % 16] = (b + n * 3 + j * 5) % 21 - 10;
            }
        const Tensor input(reinterpret_cast<Byte *>(x.data()), Type::f32, {1, k}, {k, 1});
        const auto activation = quantize(input, false, "q8_0_rne_f32");
        const auto unused = [](auto, auto, auto) { std::abort(); };
        q8_matmul(nullptr, weights.data(), 0, activation.data(), 1, cols, blocks, expected.data(), unused);
        const auto check = [&] {
            q8_matmul_f32_a100_quant(weights.data(), x.data(), cols, blocks, actual.data() + 1);
        };
        check();
        assert(actual.front() == -1 && actual.back() == -1);
        assert(std::equal(expected.begin(), expected.end(), actual.begin() + 1));
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
        std::fill(actual.begin() + 1, actual.end() - 1, 0.f);
        assert(ftt::arch::run_in_a100_team(ftt::arch::a100_stream(), check));
        assert(std::equal(expected.begin(), expected.end(), actual.begin() + 1));
#endif
    }
}
""")
    flags, libraries = k3_native_flags
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, *cpp_include_flags(), str(source), "-o", str(binary), *libraries], check=True)
    monkeypatch.setenv("FLAGMEGA_K3_A100_TEAM", "1")
    monkeypatch.delenv("FLAGMEGA_K3_Q8_SHARE", raising=False)
    subprocess.run([str(binary)], check=True, timeout=30)
