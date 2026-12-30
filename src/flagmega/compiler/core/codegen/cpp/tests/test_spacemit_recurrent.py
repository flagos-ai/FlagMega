# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import platform
from pathlib import Path



from flagmega.compiler.core.codegen.cpp.tests.spacemit_support import _compile


def test_gdn_and_rope_decode_scan_parity(tmp_path):
    model = Path("/proc/device-tree/model")
    native_k3 = platform.machine() == "riscv64" and model.is_file() and b"K3" in model.read_bytes().upper()
    _compile(tmp_path, """
#include <cassert>
#include <cstring>
#include <vector>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>

using namespace ftt::kernels::strided;
using Data = std::vector<float>;

Tensor tensor(Data &v, std::initializer_list<Index> shape, std::initializer_list<Index> strides, Index offset = 0) {
    return Tensor(reinterpret_cast<Byte *>(v.data() + offset), Type::f32, shape, strides);
}

Tensor matrix(Data &v, Index rows, Index width, Index row = 0) {
    return tensor(v, {rows, width}, {width, 1}, row * width);
}

Data values(Index size, unsigned seed) {
    Data v(size);
    for (auto &x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = float(int(seed >> 16) - 32768) / 65536.f;
    }
    return v;
}

void exact(const Data &a, const Data &b) {
    assert(a.size() == b.size());
    assert(std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); }));
    assert(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

constexpr Index rows = 16;

void convolution(Index width, Index lanes) {
    const Index groups = width / lanes;
    auto x = values(rows * width, 1), weights = values(width * 4, 2), initial = values(3 * width, 3);
    const auto history = [&](Data &v) { return tensor(v, {1, groups, 3, lanes}, {3 * width, 3 * lanes, lanes, 1}); };
    const auto w = tensor(weights, {width, 1, 4}, {4, 4, 1});
    auto packed_w = w;
    Data packed(weights.size());
    if (lanes == 8) {
        for (Index channel = 0; channel < width; channel += lanes)
            for (Index tap = 0; tap < 4; ++tap)
                for (Index lane = 0; lane < lanes; ++lane)
                    packed[channel * 4 + tap * lanes + lane] = weights[(channel + lane) * 4 + tap];
        packed_w.panel = reinterpret_cast<const Byte *>(packed.data());
    }
    const auto nil = Tensor::scalar(0);
    for (auto order : {"chronological", "current_first"}) {
        Data batch(rows * width), scan(batch.size()), batch_history = initial, scan_history = initial;
        auto hb = history(batch_history), hs = history(scan_history);
        gdn_convolution({matrix(x, rows, width), hb, nil, w}, {matrix(batch, rows, width), hb}, 4, order);
        for (Index row = 0; row < rows; ++row)
            gdn_convolution({matrix(x, 1, width, row), hs, nil, packed_w}, {matrix(scan, 1, width, row), hs}, 4, order);
        exact(batch, scan);
        exact(batch_history, scan_history);
    }
}

void rope() {
    constexpr Index heads = 4, width = 256, packed = heads * width;
    auto x = values(rows * packed * 2, 4), weights = values(width, 5);
    auto cos = values(rows * 64, 6), sin = values(rows * 64, 7);
    Data batch(rows * packed), scan(batch.size());
    const auto run = [&](Index count, Index row, Data &out) {
        norm_rope({tensor(x, {count, heads, width}, {2 * packed, 2 * width, 1}, 2 * row * packed),
                   tensor(weights, {width}, {1}), matrix(cos, count, 64, row), matrix(sin, count, 64, row)},
                  {tensor(out, {count, heads, width}, {packed, width, 1}, row * packed)}, 1e-6f, 128, .25f);
    };
    run(rows, 0, batch);
    for (Index row = 0; row < rows; ++row) run(1, row, scan);
    exact(batch, scan);
}

void recurrent(bool preprojected) {
    constexpr Index kh = 16, vh = 32, kd = 33, vd = 35, width = (2 * kh * kd + vh * vd);
    constexpr Index projection = 137;
    auto qkv = values(rows * width, 8), z = values(rows * vh * vd, 9), initial = values(vh * kd * vd, 10);
    auto x = values(rows * projection, 11), b = values(vh * (preprojected ? rows : projection), 12);
    auto a = values(b.size(), 13), log = values(vh, 14), bias = values(vh, 15), weight = values(vd, 16);
    const auto nil = Tensor::scalar(0);
    const auto gates = [&](Data &v, Index count, Index row) {
        return preprojected ? matrix(v, count, vh, row) : matrix(v, vh, projection);
    };
    const auto run = [&](Index count, Index row, Data &state, Data &out) {
        const auto st = tensor(state, {vh, kd, vd}, {kd * vd, vd, 1});
        gdn_recurrent({nil, st, matrix(qkv, count, width, row), matrix(z, count, vh * vd, row),
                       matrix(x, count, projection, row), gates(b, count, row), gates(a, count, row),
                       tensor(log, {vh}, {1}), tensor(bias, {vh}, {1}), tensor(weight, {vd}, {1})},
                      {matrix(out, count, vh * vd, row), nil, st}, kh, vh, kd, vd, 1e-6f, 1e-6f,
                      "grouped", "silu", "add", preprojected);
    };
    Data x100(rows * vh * vd), batch(x100.size()), scan(x100.size());
    auto x100_state = initial, batch_state = initial, scan_state = initial;
    setenv("FLAGMEGA_K3_GDN_A100_HEADS", "0", 1);
    run(rows, 0, x100_state, x100);
    unsetenv("FLAGMEGA_K3_GDN_A100_HEADS");
    run(rows, 0, batch_state, batch);
    setenv("FLAGMEGA_K3_GDN_A100_HEADS", "8", 1);
    for (Index row = 0; row < rows; ++row) run(1, row, scan_state, scan);
    exact(x100, batch);
    exact(x100_state, batch_state);
    exact(batch, scan);
    exact(batch_state, scan_state);
}

int main() {
#if defined(FTT_SPACEMIT_SPERT)
    assert(ftt::arch::a100_stream());
    setenv("FLAGMEGA_K3_THREADS", "8", 1);
#else
    setenv("FLAGMEGA_K3_THREADS", "16", 1);
#endif
    convolution(1152, 16);
    convolution(1160, 8);
    rope();
    recurrent(true);
    recurrent(false);
}
""", native_k3=native_k3)


def test_k3_gdn_prefill_state_is_reused_by_decode(tmp_path):
    model = Path("/proc/device-tree/model")
    native_k3 = platform.machine() == "riscv64" and model.is_file() and b"K3" in model.read_bytes().upper()
    _compile(tmp_path, r"""
#include <cassert>
#include <vector>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    constexpr Index rows = 64, kh = 16, vh = 32, dim = 128, matrix = dim * dim;
    constexpr Index q_width = kh * dim, v_width = vh * dim, width = 2 * q_width + v_width;
    using Data = std::vector<float>;
    Data state(vh * matrix), qkv((rows + 1) * width), z((rows + 1) * v_width);
    Data gate((rows + 1) * vh), log(vh), bias(vh), weights(dim, 1.f), output(z.size());
    const auto tensor = [](Data &data, std::initializer_list<Index> shape, std::initializer_list<Index> strides,
                           Index offset = 0) {
        return Tensor(reinterpret_cast<Byte *>(data.data() + offset), Type::f32, shape, strides);
    };
    const auto recurrent = tensor(state, {vh, dim, dim}, {matrix, dim, 1});
    const auto nil = Tensor::scalar(0);
    for (Index token = 0; token <= rows; ++token) {
        for (Index head = 0; head < kh; ++head) {
            qkv[token * width + head * dim] = 1.f;
            qkv[token * width + q_width + head * dim] = 1.f;
        }
    }
    for (Index head = 0; head < vh; ++head)
        qkv[(rows - 1) * width + 2 * q_width + head * dim] = (head + 1) / 8.f;
    const auto run = [&](Index count, Index start) {
        const auto gates = tensor(gate, {count, vh}, {vh, 1}, start * vh);
        const auto inputs = tensor(qkv, {count, width}, {width, 1}, start * width);
        const auto logits = tensor(z, {count, v_width}, {v_width, 1}, start * v_width);
        const auto out = tensor(output, {count, v_width}, {v_width, 1}, start * v_width);
        gdn_recurrent({nil, recurrent, inputs, logits, nil, gates, gates, tensor(log, {vh}, {1}),
                       tensor(bias, {vh}, {1}), tensor(weights, {dim}, {1})},
                      {out, nil, recurrent}, kh, vh, dim, dim, 1e-6f, 1e-6f,
                      "grouped", "sigmoid", "add", true);
    };
    const auto check = [&](float scale) {
        for (Index head = 0; head < vh; ++head) {
#if defined(FTT_SPACEMIT_SPERT) && defined(FTT_SPACEMIT_IME2) && defined(FTT_RVV) && defined(__riscv_zvfh)
            _Float16 value;
            std::memcpy(&value, reinterpret_cast<const Byte *>(state.data()) + head * matrix * sizeof(value),
                        sizeof(value));
#else
            const float value = state[head * matrix];
#endif
            assert(std::abs(float(value) - (head + 1) * scale) < 1e-5f);
        }
    };
    setenv("FLAGMEGA_K3_GDN_FP16_STATE", "1", 1);
    // An uneven split exercises both odd-sized A100 slices and the X100 tail.
    setenv("FLAGMEGA_K3_GDN_A100_HEADS", "31", 1);
    run(rows, 0);
    check(1.f / 16);
    run(1, rows);
    check(1.f / 64);
    assert(std::all_of(output.begin(), output.end(), [](float value) { return std::isfinite(value); }));
}
""", native_k3=native_k3)


def test_fp16_gdn_step_matches_widen_update_then_narrow(tmp_path):
    model = Path("/proc/device-tree/model")
    native_k3 = platform.machine() == "riscv64" and model.is_file() and b"K3" in model.read_bytes().upper()
    _compile(tmp_path, r"""
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    constexpr Index width = 128, size = width * width;
    std::array<_Float16, size> packed{};
    std::array<float, size> wide{};
    std::array<float, width> q, k, v, y, expected, delta;
    for (Index i = 0; i < size; ++i) packed[i] = _Float16(float(i % 29 - 14) / 80.f);
    for (Index i = 0; i < width; ++i) {
        q[i] = float(i % 13 - 6) / 70.f;
        k[i] = float(i % 11 - 5) / 60.f;
        v[i] = float(i % 17 - 8) / 45.f;
    }
    for (float decay : {1.f, .87f, .13f, 0.f}) {
        for (Index i = 0; i < size; ++i) wide[i] = float(packed[i]);
        gdn_step(wide.data(), q.data(), k.data(), v.data(), .91f, decay, expected.data(), delta.data(),
                 width, width, true, true);
        gdn_step_fp16(packed.data(), q.data(), k.data(), v.data(), .91f, decay, y.data());
        for (Index i = 0; i < width; ++i) {
            assert(std::isfinite(y[i]));
            assert(std::abs(y[i] - expected[i]) < 1e-6f);
        }
        for (Index i = 0; i < size; ++i)
            assert(std::abs(float(packed[i]) - float(_Float16(wide[i]))) <= 0x1p-13f);
    }
}
""", native_k3=native_k3)
