# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import platform
from pathlib import Path

import pytest


from flagmega.compiler.core.codegen.cpp.tests.spacemit_support import _compile


def test_ime2_tiny_weights_remain_eligible(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <limits>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>

int main() {
    using namespace ftt::kernels::strided::dense;
    std::uint16_t bf16[] = {0x3f80, 1, 0x8001, 0};
    float f32[] = {1.f, 0x1p-100f, -0x1p-100f, 0.f};
    assert(ime2_weight_scale(bf16, 4) == 0x1p14f);
    assert(ime2_weight_scale(f32, 4) == 0x1p14f);
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float huge = std::numeric_limits<float>::max();
    assert(ime2_input_scale(tiny) == 0x1p100f);
    assert(ime2_input_scale(0.f) == 1.f);
    assert(ime2_input_scale(huge) == 0x1p-113f);
    assert(huge * ime2_input_scale(huge) <= 65504.f);
    assert(ime2_input_scale(INFINITY) == 0.f);
    assert(ime2_input_scale(NAN) == 0.f);
    float x[2 * 128]{};
    x[1] = tiny;
    x[128 + 63] = -0x1p-120f;
    x[128 + 127] = -0x1p80f;
    assert(ime2_activation_scale(x, 128, 2, 0, 64) == 0x1p100f);
    assert(ime2_activation_scale(x, 128, 2, 64, 64) == 0x1p-66f);
    assert(std::abs(x[255] * ime2_activation_scale(x, 128, 2, 64, 64)) == 0x1p14f);
    assert(ime2_activation_scale(x, 128, 1, 64, 64) == 1.f);
    x[2] = NAN;
    assert(ime2_activation_scale(x, 128, 2, 0, 64) == 0.f);
    assert(ime2_activation_scale(x, 128, 2, 64, 64) == 0x1p-66f);
    x[2] = -INFINITY;
    assert(ime2_activation_scale(x, 128, 2, 0, 64) == 0.f);
    bf16[0] = 0x7fc0;
    f32[0] = INFINITY;
    assert(ime2_weight_scale(bf16, 4) == 0.f);
    assert(ime2_weight_scale(f32, 4) == 0.f);
}
""")


def test_bf16_and_f32_gate_scan_rows(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <vector>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    constexpr int rows = 16;
    for (auto [k, n] : {std::pair{8192, 260}, std::pair{256, 8192}, std::pair{2048, 128}}) {
        std::vector<std::uint16_t> weights(k * n), packed(k * n);
        std::vector<float> x(rows * k), y(rows * n), scanned(n), packed_y(rows * n);
        for (Index i = 0; i < k * n; ++i) weights[i] = 0x3c80 + i % 251;
        for (Index i = 0; i < rows * k; ++i) x[i] = float(i % 37 - 18) / 19.f;
        for (int col = 0; col < n; col += dense::panel_n)
            dense::pack_dense(packed.data() + col * k, weights.data() + col * k, k,
                              std::min(dense::panel_n, n - col));
        const dense::BF16PanelV2 panel{packed.data(), k, n};
        auto bytes = [](auto &v) { return reinterpret_cast<Byte *>(v.data()); };
        const Tensor w(bytes(weights), Type::bf16, {n, k}, {k, 1});
        matmul({Tensor(bytes(x), Type::f32, {rows, k}, {k, 1}), w},
               {Tensor(bytes(y), Type::f32, {rows, n}, {n, 1})}, false, true);
        dense::linear(panel, x.data(), packed_y.data(), rows);
        assert(packed_y == y);
        for (int r = 0; r < rows; ++r) {
            matmul({Tensor(bytes(x) + r * k * 4, Type::f32, {1, k}, {k, 1}), w},
                   {Tensor(bytes(scanned), Type::f32, {1, n}, {n, 1})}, false, true);
            assert(std::equal(scanned.begin(), scanned.end(), y.begin() + r * n));
            dense::linear(panel, x.data() + r * k, scanned.data(), 1);
            assert(std::equal(scanned.begin(), scanned.end(), packed_y.begin() + r * n));
        }
    }
    constexpr int k = 2048;
    std::vector<float> x(rows * k), w(k), y(rows);
    for (Index i = 0; i < rows * k; ++i) x[i] = float(i % 19 - 9) / 7.f;
    for (Index i = 0; i < k; ++i) w[i] = float(i % 29 - 14) / 13.f;
    dense::f32_gate(x.data(), w.data(), y.data(), rows, k);
    for (int r = 0; r < rows; ++r) {
        float expected;
        dense::f32_gate(x.data() + r * k, w.data(), &expected, 1, k);
        assert(expected == y[r]);
    }
}
""")


def test_layer_half_ple_decode_matches_prefill(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <cstring>
#include <vector>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    constexpr Index tokens = 16, groups = 4, width = 2048;
    constexpr float ke = 1e-6f, qe = 1e-5f, epsilon = 1e-6f, scale = 0.125f;
    using Data = std::vector<float>;
    const auto tensor = [](Data &v, auto shape, auto stride, Index offset = 0) {
        return Tensor(reinterpret_cast<Byte *>(v.data() + offset), Type::f32, shape, stride);
    };
    const auto matrix = [&](Data &v, Index rows, Index cols, Index offset = 0) {
        return tensor(v, std::initializer_list<Index>{rows, cols},
                      std::initializer_list<Index>{cols, 1}, offset);
    };
    const auto values = [](Index count, unsigned state) {
        Data data(count);
        for (auto &x : data) {
            state = 1664525u * state + 1013904223u;
            x = float(int(state >> 16) - 32768) / 32768.f;
        }
        return data;
    };
    auto k = values(tokens * groups * width, 9), q = values(k.size(), 17);
    auto kw = values(groups * width, 103), qw = values(groups * width, 211);
    auto v = values(tokens * width, 67), vw = values(groups * width, 71);
    for (Index i = 0; i < tokens; ++i) v[i * width] = -0.f;
    Data one(width, 1.f), dot_scale{scale}, a(k.size()), b(k.size()), product(k.size());
    Data dot(tokens * groups), gate(dot.size()), raw(k.size()), norm(k.size());
    const auto unit = matrix(one, 1, width);
    const auto shapes = std::initializer_list<Index>{tokens, groups, width};
    const auto strides = std::initializer_list<Index>{groups * width, width, 1};
    const auto weights = [&](Data &w) {
        return tensor(w, std::initializer_list<Index>{1, groups, width}, strides);
    };
    const auto kt = tensor(k, shapes, strides), qt = tensor(q, shapes, strides);
    const auto at = tensor(a, shapes, strides), bt = tensor(b, shapes, strides);
    const auto pt = tensor(product, shapes, strides);
    rms_norm_mul({kt, weights(kw), unit}, {at}, ke);
    rms_norm_mul({qt, weights(qw), unit}, {bt}, qe);
    mul({at, bt}, {pt});
    const auto dt = matrix(dot, tokens, groups), gt = matrix(gate, tokens, groups);
    reduce_sum({pt}, {dt}, {-1});
    mul({dt, matrix(dot_scale, 1, 1)}, {dt});
    ple_gate({dt}, {gt});
    const auto scalar_gate = tensor(gate, std::initializer_list<Index>{tokens, groups, 1},
                                    std::initializer_list<Index>{groups, 1, 1});
    const auto vt = tensor(v, std::initializer_list<Index>{tokens, 1, width},
                          std::initializer_list<Index>{width, width, 1});
    const auto rt = tensor(raw, shapes, strides), nt = tensor(norm, shapes, strides);
    mul({scalar_gate, vt}, {rt});
    rms_norm_mul({rt, weights(vw), unit}, {nt}, epsilon);

    Data decode_gate(groups), decode_raw(groups * width), decode_norm(groups * width);
    const auto dg = matrix(decode_gate, 1, groups);
    for (Index t = 0; t < tokens; ++t) {
        ple_grouped_gate({matrix(k, groups, width, t * groups * width),
                          matrix(q, groups, width, t * groups * width),
                          weights(kw), weights(qw)}, {dg}, ke, qe, scale);
        ple_gated_norm({dg, matrix(v, 1, width, t * width), weights(vw)},
                       {matrix(decode_raw, groups, width), matrix(decode_norm, groups, width)}, epsilon);
        const auto exact = [t](const Data &step, const Data &batch) {
            assert(std::memcmp(step.data(), batch.data() + t * step.size(),
                               step.size() * sizeof(float)) == 0);
        };
        exact(decode_gate, gate);
        exact(decode_raw, raw);
        exact(decode_norm, norm);
    }
}
""")


def test_rotary_prefill_shares_prepared_phases_with_workers(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAGMEGA_K3_THREADS", "16")
    _compile(tmp_path, """
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>

int main() {
    using namespace ftt::kernels::strided;
    constexpr Index rows = 16, dim = 64;
    std::int32_t position = 5;
    std::array<float, rows * dim> cosine{}, sine{};
    Tensor length(reinterpret_cast<Byte *>(&position), Type::i32, {1}, {1});
    Tensor c(reinterpret_cast<Byte *>(cosine.data()), Type::f32, {rows, dim}, {dim, 1});
    Tensor s(reinterpret_cast<Byte *>(sine.data()), Type::f32, {rows, dim}, {dim, 1});

    rotary({c, s, length}, {c, s}, dim, 10000., 0.5f);
    std::array<float, rows * dim> serial_cosine{}, serial_sine{};
    Tensor reference_c(reinterpret_cast<Byte *>(serial_cosine.data()), Type::f32, {rows, dim}, {dim, 1});
    Tensor reference_s(reinterpret_cast<Byte *>(serial_sine.data()), Type::f32, {rows, dim}, {dim, 1});
    // Nested work stays on one worker, which prepares and reads its own table.
    ftt::arch::parallel_for_x100(0, 2, [&](Index worker) {
        if (worker == 0) rotary({c, s, length}, {reference_c, reference_s}, dim, 10000., 0.5f);
    });
    if (cosine != serial_cosine || sine != serial_sine) return 1;
    if (cosine.front() == 0.f || sine.front() == 0.f) return 2;
}
""")


@pytest.mark.skipif(platform.machine() != "riscv64", reason="requires RVV hardware")
def test_rvv_exp_and_sigmoid_accuracy(tmp_path):
    model = Path("/proc/device-tree/model")
    if not model.is_file() or b"K3" not in model.read_bytes().upper():
        pytest.skip("requires a SpacemiT K3")
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    float input[128], exp_result[128], sigmoid_result[128];
    constexpr Index steps = 1 << 20;
    for (Index i = 0; i <= steps;) {
        const auto vl = __riscv_vsetvl_e32m4(std::min<Index>(128, steps + 1 - i));
        for (Index j = 0; j < Index(vl); ++j) input[j] = 87.f * float(i + j) / steps;
        const auto magnitude = __riscv_vle32_v_f32m4(input, vl);
        __riscv_vse32_v_f32m4(exp_result, ftt::riscv64::exp_negative_rvv(magnitude, vl), vl);
        for (Index j = 0; j < Index(vl); ++j) input[j] = 160.f * float(i + j) / steps - 80.f;
        __riscv_vse32_v_f32m4(sigmoid_result, ftt::riscv64::sigmoid_rvv(__riscv_vle32_v_f32m4(input, vl), vl), vl);
        for (Index j = 0; j < Index(vl); ++j) {
            const float exp_input = 87.f * float(i + j) / steps;
            const auto exp_ref = std::exp(-double(exp_input));
            const auto sigmoid_ref = 1 / (1 + std::exp(-double(input[j])));
            assert(std::abs(exp_result[j] / exp_ref - 1) < 3e-6);
            assert(std::abs(sigmoid_result[j] - sigmoid_ref) < 1e-5);
        }
        i += Index(vl);
    }
}
""", native_k3=True)


def test_dense_q8_panel_tag(tmp_path):
    _compile(tmp_path, """
#include <cassert>
#include <ftt/arch/spacemit/quant_codec_panels.h>

int main() {
    using namespace ftt::k3;
    Q8PanelV2 packed{};
    dense::BF16Ime2Panel descriptor{};
    assert(unwrap_dense_q8_panel(tag_dense_q8_panel(&packed)) == &packed);
    assert(!unwrap_dense_q8_panel(&packed));
    assert(!unwrap_dense_q8_panel(nullptr));
    assert(!unwrap_dense_q8_panel(dense::tag_bf16_ime2(&descriptor)));
}
""")
