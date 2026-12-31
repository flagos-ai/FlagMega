/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/hexagon/ukernels_projection.h>
#include <ftt/arch/spacemit/primitive_ops_policy.h>
#include <ftt/ops/matmul/ggml_projection.h>
#include <ftt/ops/attention/online_attention.h>
#include <ftt/ops/recurrent/recurrent_rows.h>
#include <ftt/ops/moe/routed_ggml.h>

template<class Arch>
void check_projection() {
    constexpr ftt::dim_t width = 32;
    uint8_t weights[3][34]{};
    float x[2][width], output[2][3]{{-1, -1, -1}, {-1, -1, -1}};
    for (int col = 0; col < 3; ++col) {
        ftt::quant::detail::write_u16(weights[col], ftt::f32_to_f16(float(col + 1)));
        for (int lane = 0; lane < width; ++lane) weights[col][lane + 2] = lane % 2 ? 1 : 255;
    }
    for (int lane = 0; lane < width; ++lane) {
        x[0][lane] = lane % 2 ? 1 : -1;
        x[1][lane] = x[0][lane] / 2;
    }
    ftt::kernels::ggml_projection<Arch, ftt::quant::q8_0, ftt::kernels::activation_format::fp16>(
        2, 3, width, [&](auto row, auto k) { return x[row][k]; },
        [&](auto col) { return weights[col]; }, [](auto col) { return col != 1; },
        [&](auto row, auto col, auto value) { output[row][col] = value; });
    assert(output[0][0] == 32 && output[0][1] == -1 && output[0][2] == 96);
    assert(output[1][0] == 16 && output[1][1] == -1 && output[1][2] == 48);
}

template<class Arch>
void check_attention() {
    const float cache[3][4]{{1, 0, 5, 0}, {0, 1, 0, 6}, {1, 0, 7, 0}};
    float maximum, sum, out[2];
    ftt::kernels::online_attention<Arch, 2, 2, true>(
        [](auto i) { return i == 0 ? 2.f : 0.f; }, [&](auto t) { return cache[t]; }, 0, 3, 2, 0.5f,
        maximum, sum, [&](auto i, auto value) { out[i] = value; });
    const auto p = ftt::f16_to_f32(ftt::f32_to_f16(__builtin_expf(-1)));
    assert(maximum == 1.f && sum == 2.f + p);
    assert(out[0] == 12.f && out[1] == 6.f * p);
}

template<class Arch>
void check_recurrent() {
    const float qkv[]{1.f, 0.f, 1.f, 0.f, 4.f};
    const float gates[]{.5f, .5f};
    float state[]{2.f, 4.f}, core{};
    ftt::kernels::gdn_rows<Arch, 2>(qkv, state, &core, gates, 1, 1, 1, 1, false, 1e-6f, false, 1.f);
    assert(state[0] == 2.5f && state[1] == 2.f && core == 2.5f);
}

template<class Arch>
void check_routing() {
    constexpr int width = 32;
    float x[width], router[2][width]{}, shared[width]{}, out[width], scratch[2 * 2 + width];
    uint8_t weights[2 * width][34]{};
    for (int i = 0; i < width; ++i) {
        x[i] = .5f;
        router[1][i] = .25f;
        ftt::quant::detail::write_u16(weights[width + i], ftt::f32_to_f16(1.f / width));
        for (int k = 0; k < width; ++k) weights[width + i][2 + k] = 1;
    }
    using Q8 = ftt::quant::q8_0;
    ftt::kernels::routed_ggml_token<Arch, Q8, Q8, Q8, true>(
        x, router[0], weights[0], weights[0], weights[0], shared, nullptr, out,
        width, 2, width, 1, true, false, nullptr, 1.f, [&](unsigned, auto) { return scratch; });
    for (const float value : out)
        assert(__builtin_fabsf(value - .25f * ftt::sigmoid(.5f)) < 1e-6f);
}

// The host test double models a microkernel with a different tile geometry.
// It exercises the portable packing, scaling, tail masks and K accumulation.
struct scalar_i8_tile {
    static constexpr int extent = 4, depth = 8;
    int8_t activations[extent][depth], weights[depth][extent];
    int32_t accumulators[extent][extent];
    void set_activation(int row, int col, int8_t code) { activations[row][col] = code; }
    void set_weight(int row, int col, int8_t code) { weights[row][col] = code; }
    int configure_column(int, int, int) { return 1; }
    void multiply() {
        for (int row = 0; row < extent; ++row)
            for (int col = 0; col < extent; ++col) {
                auto &value = accumulators[row][col];
                value = 0;
                for (int k = 0; k < depth; ++k) value += int(activations[row][k]) * int(weights[k][col]);
            }
    }
    int result(int row, int col) const { return accumulators[row][col]; }
};

void check_fixed_point_tiling() {
    scalar_i8_tile tile;
    float out[5][5]{};
    ftt::kernels::ggml_i8_tiles(tile, 5, 5, 16, [](auto row, auto k) { return float(row + 1) * (k % 2 ? 1 : -1); },
        [](auto col, auto k) { return float(col + 1) * (k % 2 ? 1 : -1); },
        [](auto col) { return col != 3; }, [&](auto row, auto col, float value) { out[row][col] = value; });
    for (int row = 0; row < 5; ++row)
        for (int col = 0; col < 5; ++col) {
            const float expected = col == 3 ? 0.f : float(16 * (row + 1) * (col + 1));
            assert(__builtin_fabsf(out[row][col] - expected) < 0.0001f);
        }
}

extern "C" int main() {
    check_projection<ftt::arch::hexagon::policy>();
    check_projection<ftt::arch::spacemit::policy>();
    check_attention<ftt::arch::hexagon::policy>();
    check_attention<ftt::arch::spacemit::policy>();
    check_recurrent<ftt::arch::hexagon::policy>();
    check_recurrent<ftt::arch::spacemit::policy>();
    check_fixed_point_tiling();
    check_routing<ftt::arch::hexagon::policy>();
    check_routing<ftt::arch::spacemit::policy>();
    return 0;
}
