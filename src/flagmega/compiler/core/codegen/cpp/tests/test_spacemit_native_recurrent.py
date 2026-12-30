# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import pytest


from flagmega.compiler.core.codegen.cpp.tests.test_spacemit_native_team import k3_native_flags  # noqa: F401


def test_k3_super_worker_projection_interfaces(tmp_path, k3_native_flags):  # noqa: F811
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import cpp_include_flags

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "super_worker_projections.cc", tmp_path / "super_worker_projections"
    source.write_text(r"""
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    const ftt::arch::spacemit::binding policy(ftt::arch::spacemit::host_policy);
    static_assert(dense_f32_type == Type::f32 && dense_bf16_type == Type::bf16);
    constexpr int k = 2048, n0 = 128, n1 = 512;
    std::vector<float> x(k), f32(4 * k);
    std::vector<std::uint16_t> w0(n0 * k), w1(n1 * k), packed1(n1 * k);
    for (int i = 0; i < k; ++i) x[i] = float(i % 9 - 4) / 32;
    for (int i = 0; i < n0 * k; ++i)
        w0[i] = std::bit_cast<std::uint32_t>(float(i % 13 - 6) / 32) >> 16;
    for (int i = 0; i < n1 * k; ++i)
        w1[i] = std::bit_cast<std::uint32_t>(float(i % 19 - 9) / 64) >> 16;
    for (int i = 0; i < 4 * k; ++i) f32[i] = dense::expand(w0[i]);
    float tail[4], reference[4];
    dense::bf16_decode_chunk<false>(w0.data(), x.data(), reference, k, 4, 0, 4);
    dense::bf16_outer32_tail_host(w0.data(), Type::bf16, x.data(), tail, 4, k);
    assert(std::equal(tail, tail + 4, reference));
    dense::bf16_outer32_tail_host(f32.data(), Type::f32, x.data(), tail, 4, k);
    assert(std::equal(tail, tail + 4, reference));

    constexpr auto blocks = q8_hc_down_blocks;
    std::vector<ActivationBlock> a(blocks);
    std::vector<Q8PanelV2> packed((q8_hc_down_cols / q8_panel_n + 1) * blocks);
    std::vector<std::uint8_t> compact(4 * blocks * q8_block_bytes);
    for (int i = 0; i < int(compact.size()); ++i) compact[i] = std::uint8_t(i * 13);
    for (int n = 0; n < 4; ++n) {
        for (int b = 0; b < blocks; ++b) {
            const _Float16 scale = _Float16((n + b % 7 + 1) / 128.f);
            std::memcpy(compact.data() + (n * blocks + b) * q8_block_bytes, &scale, sizeof(scale));
        }
    }
    for (int b = 0; b < blocks; ++b) {
        a[b].scale = float(b % 5 + 1) / 64;
        for (int j = 0; j < 32; ++j) a[b].qs[j] = std::int8_t(b * 3 + j * 11);
        pack_q8(packed[q8_hc_down_cols / q8_panel_n * blocks + b],
                compact.data() + b * q8_block_bytes, blocks * q8_block_bytes, 4);
    }
    q8_hc_down_tail(packed.data() + q8_hc_down_cols / q8_panel_n * blocks, a.data(), blocks, 4, reference);
    q8_hc_down_compact_tail(compact.data(), a.data(), blocks, 4, tail);
    assert(std::equal(tail, tail + 4, reference));
    q8_hc_down_tail_host(packed.data(), a.data(), q8_hc_down_cols + 4, tail);
    assert(std::equal(tail, tail + 4, reference));

    std::vector<Q8PanelV2> registered((q8_hc_down_panel_bytes + compact.size() + sizeof(Q8PanelV2) - 1)
                                      / sizeof(Q8PanelV2));
    std::memcpy(reinterpret_cast<Byte *>(registered.data()) + q8_hc_down_panel_bytes,
                compact.data(), compact.size());
    Q8CompactTailRegistration registration;
    registration.attach(registered.data(), q8_hc_down_panel_bytes + compact.size(), q8_hc_down_cols + 4, blocks);
    assert(q8_hc_down_compact_tail_ptr(registered.data(), q8_hc_down_cols + 4, blocks));
    q8_hc_down_tail_host(registered.data(), a.data(), q8_hc_down_cols + 4, tail);
    assert(std::equal(tail, tail + 4, reference));

    for (int n = 0; n < n1; n += dense::panel_n)
        dense::pack_dense(packed1.data() + n * k, w1.data() + n * k, k, dense::panel_n);
    std::vector<float> y0(n0, -1), y1(n1, -1), r0(n0), r1(n1);
    const bool ran = dense::bf16_decode_pair_rows(w0.data(), nullptr, Type::bf16, n0, y0.data(),
                                                  nullptr, packed1.data(), Type::bf16, n1, y1.data(), x.data(), k);
#if defined(FTT_SPACEMIT_SUPER_WORKERS)
    assert(ran);
#else
    assert(!ran);
#endif
    if (!ran) {
        assert(std::all_of(y0.begin(), y0.end(), [](float v) { return v == -1.f; }));
        assert(std::all_of(y1.begin(), y1.end(), [](float v) { return v == -1.f; }));
        dense::bf16_decode_rows(w0.data(), x.data(), y0.data(), k, n0);
        dense::bf16_decode_rows(w1.data(), x.data(), y1.data(), k, n1);
    }
    dense::bf16_decode_rows(w0.data(), x.data(), r0.data(), k, n0);
    dense::bf16_decode_rows(w1.data(), x.data(), r1.data(), k, n1);
    assert(y0 == r0 && y1 == r1);
}
""")
    flags, libraries = k3_native_flags
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, *cpp_include_flags(), str(source), "-o", str(binary), *libraries], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)


def test_k3_gdn_decode_convolution_and_fp16_step(tmp_path, monkeypatch, k3_native_flags):  # noqa: F811
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import cpp_include_flags

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "gdn_decode.cc", tmp_path / "gdn_decode"
    source.write_text(r"""
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    constexpr Index width = 8192;
    std::vector<float> x(width), history(3 * width), weights(4 * width), packed(4 * width);
    std::vector<float> next(history.size()), expected_next(history.size()), out(width), expected(width), sums(width);
    for (Index c = 0; c < width; ++c) {
        x[c] = float((c * 17 + c / 8) % 199 - 99) / 103;
        const Index h = c / 8 * 24 + c % 8, w = c / 8 * 32 + c % 8;
        for (Index j = 0; j < 4; ++j) {
            weights[4 * c + j] = packed[w + j * 8] = float((c * 3 + j * 31) % 89 - 44) / 43;
            if (j < 3) history[h + j * 8] = float((c * 19 + j * 23) % 131 - 65) / 47;
        }
        expected_next[h] = history[h + 8];
        expected_next[h + 8] = history[h + 16];
        expected_next[h + 16] = x[c];
    }
    const auto data = [](auto &v) { return reinterpret_cast<Byte *>(v.data()); };
    const Tensor input(data(x), Type::f32, {1, width}, {width, 1});
    const Tensor output(data(out), Type::f32, {1, width}, {width, 1});
    const Tensor past(data(history), Type::f32, {1, width / 8, 3, 8}, {3 * width, 24, 8, 1});
    Tensor updated = past;
    updated.data = data(next);
    const Tensor weight(data(weights), Type::f32, {width, 1, 4}, {4, 4, 1}, data(packed));
    const auto nil = Tensor::scalar(0);
    for (const std::string_view order : {"chronological", "current_first"}) {
        for (Index c = 0; c < width; ++c) {
            const Index h = c / 8 * 24 + c % 8;
            float sum = 0.f;
            for (Index j = 0; j < 4; ++j) {
                const Index tap = order == "current_first" ? (j + 3) % 4 : j;
                sum = std::fma(tap == 3 ? x[c] : history[h + tap * 8], weights[4 * c + tap], sum);
            }
            sums[c] = sum;
        }
        const auto reference = [&](Index item) {
            constexpr Index tile = 1024;
            sigmoid_range<true>(sums.data() + item * tile, expected.data() + item * tile, tile);
        };
        if (!ftt::arch::parallel_for_a100(0, width / 1024, reference))
            for (Index i = 0; i < width / 1024; ++i) reference(i);
        gdn_convolution({input, past, nil, weight}, {output, updated}, 4, order);
        assert(std::memcmp(out.data(), expected.data(), width * sizeof(float)) == 0);
        assert(std::memcmp(next.data(), expected_next.data(), next.size() * sizeof(float)) == 0);
    }

    const auto check_step = [](int, int, auto *) {
        constexpr Index dim = 128;
        constexpr float beta = 0.84f, decay = 0.93f;
        std::vector<_Float16> state(dim * dim);
        float q[dim], k[dim], v[dim], out[dim];
        for (int seed : {1, 11, 53}) {
            float square = 0.f;
            for (Index i = 0; i < dim; ++i) {
                k[i] = float((i * 17 + seed) % 89 - 44);
                square = std::fma(k[i], k[i], square);
                q[i] = float((i * 7 + seed) % 67 - 33) / 221;
                v[i] = float((i * 13 + seed) % 79 - 39) / 55;
            }
            for (auto &value : k) value /= std::sqrt(square);
            for (Index i = 0; i < dim * dim; ++i)
                state[i] = _Float16(float((i * 31 + i / dim * seed) % 251 - 125) / 149);
            const auto original = state;
            ftt::arch::spacemit::gdn_step_fp16(state.data(), q, k, v, beta, decay, out);
            for (Index j = 0; j < dim; ++j) {
                float projection = 0.f, expected = 0.f;
                for (Index i = 0; i < dim; ++i)
                    projection = std::fma(k[i], float(original[i * dim + j]), projection);
                const float delta = beta * (v[j] - decay * projection);
                for (Index i = 0; i < dim; ++i) {
                    const float next = std::fma(k[i], delta, decay * float(original[i * dim + j]));
                    assert(std::abs(float(state[i * dim + j]) - next) < 1e-3f);
                    expected = std::fma(q[i], next, expected);
                }
                assert(std::abs(out[j] - expected) < 1e-3f);
            }
        }
    };
#if defined(FTT_SPACEMIT_SPERT)
    auto *stream = ftt::arch::a100_stream();
    assert(stream);
    auto work = ftt::arch::launch_a100(*stream, 0, 1, check_step, ftt::arch::resident_dispatch);
    assert(work.sync() == spert::Status::Ok);
#else
    check_step(0, 0, static_cast<void *>(nullptr));
#endif
}
""")
    flags, libraries = k3_native_flags
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, *cpp_include_flags(), str(source), "-o", str(binary), *libraries], check=True)
    monkeypatch.setenv("FLAGMEGA_K3_GDN_CONV_A100", "1")
    subprocess.run([str(binary)], check=True, timeout=30)


@pytest.mark.parametrize(("rows", "wide"), [(1, False), (3, False), (1, True)])
def test_k3_gdn_conv_recurrent_out_matches_separate_ops(tmp_path, monkeypatch, k3_native_flags, rows, wide):  # noqa: F811
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import cpp_include_flags

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    flags, libraries = k3_native_flags
    source, binary = tmp_path / "gdn_super_worker.cc", tmp_path / "gdn_super_worker"
    source.write_text(r"""
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;
using Data = std::vector<float>;

int main() {
    constexpr bool wide = TEST_WIDE;
    constexpr Index rows = TEST_ROWS, kh = wide ? 16 : 2, vh = wide ? 32 : 4;
    constexpr Index kd = wide ? 128 : 8, vd = kd, cols = wide ? 2048 : 9;
    constexpr Index width = 2 * kh * kd + vh * vd, v_width = vh * vd;
    constexpr Index blocks = v_width / 32, w_stride = blocks * q8_block_bytes;
    const auto values = [](Index size, int salt) {
        Data v(size);
        for (Index i = 0; i < size; ++i) v[i] = float((i * salt + 11) % 31 - 15) / 32;
        return v;
    };
    const auto tensor = [](Data &v, std::initializer_list<Index> shape, std::initializer_list<Index> stride) {
        return Tensor(reinterpret_cast<Byte *>(v.data()), Type::f32, shape, stride);
    };
    auto x = values(rows * width, 7), history = values(3 * width, 13), cw = values(4 * width, 3);
    auto state = values(vh * kd * vd, 5), z = values(rows * v_width, 19);
    auto b = values(rows * vh, 11), a = values(rows * vh, 17);
    auto log = values(vh, 23), bias = values(vh, 29), rw = values(vd, 9);
    Data conv(rows * width), rec(rows * v_width), output(rows * cols), ref(output.size());
    Data conv_next(history.size()), conv_ref(history.size()), rec_next(state.size()), rec_ref(state.size());
    std::vector<Byte> qw(cols * w_stride);
    for (Index n = 0; n < cols; ++n) {
        for (Index b = 0; b < blocks; ++b) {
            auto *block = qw.data() + n * w_stride + b * q8_block_bytes;
            const _Float16 scale = _Float16((n % 17 + b % 5 + 1) / 128.f);
            std::memcpy(block, &scale, sizeof(scale));
            for (int k = 0; k < 32; ++k) block[2 + k] = Byte(n * 9 + k * 17 + b * 21);
        }
    }
    std::vector<Q8PanelV2> packed;
    Data packed_conv;
    if constexpr (wide) {
        packed.resize(cols / q8_panel_n * blocks);
        for (Index n = 0; n < cols; n += q8_panel_n)
            for (Index b = 0; b < blocks; ++b)
                pack_q8(packed[n / q8_panel_n * blocks + b],
                        qw.data() + n * w_stride + b * q8_block_bytes, w_stride, q8_panel_n);
        packed_conv.resize(cw.size());
        for (Index n = 0; n < width; n += 8)
            for (Index tap = 0; tap < 4; ++tap)
                for (Index lane = 0; lane < 8; ++lane)
                    packed_conv[n * 4 + tap * 8 + lane] = cw[(n + lane) * 4 + tap];
    }
    const auto matrix = [&](Data &v, Index cols) { return tensor(v, {rows, cols}, {cols, 1}); };
    const auto history_tensor = [&](Data &v) { return tensor(v, {1, width / 8, 3, 8}, {3 * width, 24, 8, 1}); };
    const auto state_tensor = [&](Data &v) { return tensor(v, {vh, kd, vd}, {kd * vd, vd, 1}); };
    const Tensor nil = Tensor::scalar(0), weights(qw.data(), Type::u8, {cols, w_stride}, {w_stride, 1},
                                                  wide ? reinterpret_cast<const Byte *>(packed.data()) : nullptr);
    const auto conv_x = matrix(x, width), h = history_tensor(history);
    auto w = tensor(cw, {width, 1, 4}, {4, 4, 1});
    if constexpr (wide) w.panel = reinterpret_cast<const Byte *>(packed_conv.data());
    const auto rec_state = state_tensor(rec_next), ref_state = state_tensor(rec_ref);
    const bool half_state = gdn_use_half_state(rec_state, rec_state, wide);
    if (half_state) {
        for (Index head = 0; head < vh; ++head) {
            auto *half = reinterpret_cast<_Float16 *>(gdn_half_head(ref_state, head * kd * vd));
            for (Index i = 0; i < kd * vd; ++i) half[i] = _Float16(state[head * kd * vd + i]);
        }
        std::memcpy(rec_next.data(), rec_ref.data(), state.size() * sizeof(float));
    }
    const auto st = state_tensor(state), gate = matrix(z, v_width), at = matrix(a, vh), bt = matrix(b, vh);
    const auto al = tensor(log, {vh}, {1}), dt = tensor(bias, {vh}, {1}), norm = tensor(rw, {vd}, {1});
    for (auto order : {"chronological", "current_first"}) {
        gdn_convolution({conv_x, h, nil, w}, {matrix(conv, width), history_tensor(conv_ref)}, 4, order);
        gdn_recurrent({nil, half_state ? ref_state : st, matrix(conv, width), gate, nil, bt, at, al, dt, norm},
                      {matrix(rec, v_width), nil, ref_state}, kh, vh, kd, vd,
                      1e-6f, 1e-6f, "grouped", "silu", "add", true);
        quantized_matmul({matrix(rec, v_width), weights}, {matrix(ref, cols)}, "Q8_0", "q8_0_rne_f32");
        const auto fused = [&] {
            gdn_conv_recurrent_out({conv_x, h, nil, w, nil, half_state ? rec_state : st,
                                    gate, nil, bt, at, al, dt, norm, weights},
                                   {history_tensor(conv_next), rec_state, matrix(output, cols)},
                                   4, order, kh, vh, kd, vd, 1e-6f, 1e-6f, "grouped", "silu", "add", true);
        };
#if defined(FTT_SPACEMIT_SPERT)
        if (ftt::arch::a100_team_enabled()) {
            assert(ftt::arch::run_in_a100_team(ftt::arch::a100_stream(), fused));
        } else
#endif
        fused();
        assert(conv_next == conv_ref && output == ref);
        assert(std::memcmp(rec_next.data(), rec_ref.data(), state.size() * sizeof(float)) == 0);
    }
}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    f"-DTEST_ROWS={rows}", f"-DTEST_WIDE={int(wide)}", *flags, *cpp_include_flags(),
                    str(source), "-o", str(binary), *libraries], check=True)
    monkeypatch.setenv("FLAGMEGA_K3_GDN_FP16_STATE", "1")
    monkeypatch.setenv("FLAGMEGA_K3_A100_TEAM", "0")
    monkeypatch.setenv("FLAGMEGA_K3_GDN_CONV_A100", "1")
    monkeypatch.setenv("FLAGMEGA_K3_Q8_TCM_TILES", "4")
    subprocess.run([str(binary)], check=True, timeout=30)
    if flags and wide:
        monkeypatch.setenv("FLAGMEGA_K3_A100_TEAM", "1")
        subprocess.run([str(binary)], check=True, timeout=30)
        monkeypatch.setenv("FLAGMEGA_K3_GDN_CONV_A100", "0")
        subprocess.run([str(binary)], check=True, timeout=30)
