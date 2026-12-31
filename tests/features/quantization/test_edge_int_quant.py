# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import pytest


from flagmega.compiler.core.codegen.cpp.tests.test_spacemit_native_team import k3_native_flags  # noqa: F401


def test_k3_mlp_hc_prepare_eight_matches_four(tmp_path, monkeypatch, k3_native_flags):
    import shutil
    import subprocess

    import numpy as np

    from flagmega.compiler.core.codegen.cpp.build import cpp_include_flags

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    flags, libraries = k3_native_flags
    source, binary = tmp_path / "mlp_hc.cc", tmp_path / "mlp_hc"
    source.write_text(r"""
#include <cassert>
#include <fstream>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main(int argc, char **argv) {
    assert(argc == 2);
    constexpr int width = 2048, count = 4 * width;
    constexpr float epsilon = 1e-6f;
    std::ofstream output(argv[1], std::ios::binary);
    const auto write = [&](const auto &values) {
        output.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    };
    std::array<float, count> src, injected, normalized, vector_mul;
    std::array<float, width> branch, scale, bias;
    for (int i = 0; i < count; ++i) {
        src[i] = float((i * 3 + i / width) % 19 - 9) / 32;
        vector_mul[i] = 0.5f + float(i % 29 + 8 * (i / 1024)) / 64;
    }
    for (int j = 0; j < width; ++j) {
        branch[j] = float(j % 11 - 5) / 32;
        scale[j] = 0.5f + float(j % 13) / 32 + float(j / 1024) * 0.75f;
        bias[j] = 0.125f + float(j % 7) / 64 + float(j / 1024) * 0.25f;
    }
    std::array<float, 4> scalar_mul{0.5f, 0.75f, 1.f, 1.25f};
    std::array<float, 4> inject_logits{}, inject_scales{0.25f, 0.5f, 0.75f, 1.f};
    float one = 1.f;
    const auto x = super_f32(src.data(), {1, 4, width}, {count, width, 1});
    const auto post = super_f32(injected.data(), {1, 4, width}, {count, width, 1});
    const auto b = super_f32(branch.data(), {1, width}, {width, 1});
    const auto s = super_f32(scale.data(), {width}, {1});
    const auto shift = super_f32(bias.data(), {width}, {1});
    const auto logits = super_f32(inject_logits.data(), {1, 4}, {4, 1});
    const auto s1 = super_f32(&one, {1}, {1});
    const auto s2 = super_f32(inject_scales.data(), {4}, {1});
    const auto beta = hc_injection_weights(logits, s1, s2, 0);
    for (bool scalar : {false, true}) {
        const auto mul = scalar ? super_f32(scalar_mul.data(), {1, 4, 1}, {4, 1, 1})
                                : super_f32(vector_mul.data(), {1, 4, width}, {count, width, 1});
        const RmsNormMul affine(mul, s, &shift, width, false, false);
        std::array<ActivationBlock, count / 32> activation;
        mlp_hc_prepare(x, b, post, affine, beta, epsilon, activation.data(), normalized.data());
        write(injected);
        write(normalized);
        for (int i = 0; i < count; ++i)
            normalized[i] = activation[i / 32].scale * activation[i / 32].qs[i % 32];
        write(normalized);
#ifdef FTT_SPACEMIT_SUPER_WORKERS
        assert(ftt::arch::a100_stream());
        constexpr int crop = 256, down_cols = 260;
        const auto make_weights = [](int k, int n) {
            std::vector<Q8PanelV2> weights((n + q8_panel_n - 1) / q8_panel_n * (k / 32));
            for (std::size_t tile = 0; tile < weights.size(); ++tile) {
                auto &w = weights[tile];
                for (int col = 0; col < q8_panel_n; ++col) {
                    w.scale[col] = _Float16(0.0009765625f);
                    for (int j = 0; j < 32; ++j)
                        w.qs[col / 8][j / 16][col % 8][j % 16] = int((tile + col * 3 + j * 7) % 19) - 9;
                }
            }
            return weights;
        };
        const auto down_weights = make_weights(count, down_cols), up_weights = make_weights(crop, count);
        const auto *down_tag = static_cast<const Byte *>(tag_dense_q8_panel(down_weights.data()));
        const auto *up_tag = static_cast<const Byte *>(tag_dense_q8_panel(up_weights.data()));
        const Tensor down_w(nullptr, Type::bf16, {down_cols, count}, {count, 1}, down_tag);
        const Tensor up_w(nullptr, Type::bf16, {count, crop}, {crop, 1}, up_tag);
        std::array<float, width> mixed;
        std::array<float, down_cols> projected;
        std::array<float, crop> slice;
        slice.fill(0.5f);
        const auto slice_scale = super_f32(slice.data(), {crop}, {1});
        const auto out = super_f32(mixed.data(), {1, width}, {width, 1});
        const auto down = super_f32(projected.data(), {1, down_cols}, {down_cols, 1});
        mlp_hc_pre_block({down_w, up_w, slice_scale, x, b, logits, s1, s2, mul, s, shift},
                         {out, down, post}, epsilon, false);
        write(mixed);
        write(projected);
        write(injected);
#endif
    }
    assert(output);
}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, *cpp_include_flags(), str(source), "-o", str(binary), *libraries], check=True)
    outputs = []
    for prep8, threads in [("0", "16"), ("1", "16"), ("1", "1")]:
        monkeypatch.setenv("FLAGMEGA_K3_MLP_HC_PREP8", prep8)
        monkeypatch.setenv("FLAGMEGA_K3_THREADS", threads)
        result = tmp_path / f"prepare-{prep8}-{threads}.bin"
        subprocess.run([str(binary), str(result)], check=True, timeout=30)
        outputs.append(np.fromfile(result, dtype=np.float32))
    assert outputs[0].size > 0
    assert np.isfinite(outputs[0]).all()
    np.testing.assert_allclose(outputs[1], outputs[0], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(outputs[2], outputs[0])


@pytest.mark.parametrize("asan", [False, True], ids=["regular", "asan"])
def test_k3_bf16_outer_panels_decode_and_prefill(tmp_path, monkeypatch, k3_native_flags, asan):
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import cpp_include_flags

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    flags, libraries = k3_native_flags
    if asan and not flags:
        pytest.skip("requires native IME2")
    sanitizer = ["-fsanitize=address", "-fno-omit-frame-pointer"] if asan else []
    source, binary = tmp_path / "bf16_outer.cc", tmp_path / "bf16_outer"
    source.write_text(r"""
#include <cassert>
#if defined(FTT_SPACEMIT_IME2)
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    for (auto [k, n, lanes] : {std::tuple{256, 8192, 32}, std::tuple{8192, 260, 32},
                               std::tuple{2048, 128, 16}, std::tuple{2048, 512, 32}}) {
        const int full = n / lanes * lanes;
        const std::size_t size = std::size_t(k) * n;
        std::vector<std::uint16_t> raw(size);
        std::vector<_Float16> packed(dense::bf16_ime2_panel_bytes(k, n) / sizeof(_Float16));
        for (int col = 0; col < n; ++col) {
            for (int j = 0; j < k; ++j) {
                const float weight = float((col * 11 + j * 7 + col / 17) % 53 - 26) / 128;
                raw[col * k + j] = std::bit_cast<std::uint32_t>(weight) >> 16;
            }
        }
        assert(packed.size() == size);
        assert(dense::bf16_ime2_tile_width(k, n) == lanes);
        const float scale = dense::bf16_ime2_weight_scale(raw.data(), k, n);
        const float inverse = 1 / scale;
        for (int col = 0; col < n; col += lanes) {
            const int count = std::min(lanes, n - col);
            dense::pack_bf16_ime2_tile(packed.data() + col * k, raw.data() + col * k, k, lanes, count, scale);
            for (int j = 0; j < k; ++j) {
                for (int lane = 0; lane < count; ++lane) {
                    const auto offset = col < full ? (j / 8 * lanes + lane) * 8 + j % 8 : lane * k + j;
                    const auto value = float(packed[col * k + offset]) * (col < full ? inverse : 1.f);
                    assert(value == dense::expand(raw[(col + lane) * k + j]));
                }
            }
        }
        const dense::BF16Ime2Panel descriptor{packed.data(), raw.data(), inverse};
        const auto *tagged = dense::tag_bf16_ime2(&descriptor);
        const dense::BF16PanelV2 panel{tagged, k, n};
        const auto ime2 = dense::ime2_weights(panel);
        assert(panel.ime2 == &descriptor && ime2.data == packed.data() && ime2.output_scale == inverse);
#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
        assert(ftt::arch::a100_stream());
        // Inline RVV asm is invisible to ASan. Put a guard page directly
        // after the padded activation buffer to check the actual loads.
        constexpr int padding = 64;
        const long page = sysconf(_SC_PAGESIZE);
        assert(page > 0);
        const std::size_t input_bytes = (k + padding) * sizeof(_Float16);
        const std::size_t mapped_bytes = (input_bytes + page - 1) / page * page;
        auto *mapping = static_cast<char *>(mmap(nullptr, mapped_bytes + page, PROT_READ | PROT_WRITE,
                                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        assert(mapping != MAP_FAILED && mprotect(mapping + mapped_bytes, page, PROT_NONE) == 0);
        auto *input = reinterpret_cast<_Float16 *>(mapping + mapped_bytes - input_bytes);
        std::fill_n(input, k + padding, _Float16(1));
        std::vector<float> x(k), worker_out(n, -1.f), reference(full);
        for (int j = 0; j < k; ++j) x[j] = float(j % 31 - 15) / 32;
        dense::bf16_decode_chunk<false>(raw.data(), x.data(), reference.data(), k, n, 0, full);
        float input_inverse = 0.f;
        auto direct_dot = [&](int id, int, spert::Context *) {
            assert(id == 0);
            input_inverse = ftt::k3::bf16_ime2_pack_input(input, x.data(), k, dense::ime2_activation_scale(x.data(), k, 1, 0, k));
            assert(std::all_of(input + k, input + k + padding, [](_Float16 v) { return v == 0; }));
            std::vector<float> actual(lanes);
            const int half = k / 2;
            const auto dot = [&]<int Width> {
                ftt::k3::bf16_ime2_decode_dot<Width>(input, ime2.data, actual.data(), half, inverse * input_inverse);
                ftt::k3::bf16_ime2_decode_dot<Width>(input + half, ime2.data + half * Width, actual.data(),
                                                   half, inverse * input_inverse, true);
            };
            if (lanes == 16) dot.template operator()<16>();
            else dot.template operator()<32>();
            assert(std::equal(actual.begin(), actual.end(), reference.begin()));
        };
        auto direct = ftt::arch::launch_a100(*ftt::arch::a100_stream(), 0, 1, direct_dot, ftt::arch::resident_dispatch);
        assert(direct.sync() == spert::Status::Ok);
        dense::DenseCopyRing ring(true);
        for (bool preconverted : {true, false}) {
            std::fill(worker_out.begin(), worker_out.end(), -1.f);
            auto run_worker = [&](int id, int, spert::Context *ctx) {
                dense::bf16_outer32_worker_f16(id, ctx, ring, tagged, x.data(),
                    preconverted ? input : nullptr, input_inverse, worker_out.data(), n, k);
            };
            auto work = ftt::arch::launch_a100(*ftt::arch::a100_stream(), 0, ftt::arch::a100_workers,
                                               run_worker, ftt::arch::resident_dispatch);
            assert(work.sync() == spert::Status::Ok);
            assert(std::equal(reference.begin(), reference.end(), worker_out.begin()));
            assert(std::all_of(worker_out.begin() + full, worker_out.end(), [](float v) { return v == -1.f; }));
        }
        assert(munmap(mapping, mapped_bytes + page) == 0);
        if (TEST_ASAN) continue;
#endif
        if (full < n) {
            std::vector<float> ones(k, 1.f), actual(n - full), expected(n - full);
            dense::bf16_outer32_tail_host(ime2.data + full * k, ones.data(), actual.data(), n - full, k);
            dense::bf16_outer32_tail_host(raw.data() + full * k, Type::bf16, ones.data(), expected.data(), n - full, k);
            assert(actual == expected);
        }
        for (int rows : {1, 3, 32, 64}) {
            std::vector<float> x(rows * k), actual(rows * n), expected(rows * n);
            for (int i = 0; i < rows * k; ++i) x[i] = float((i * 3 + i / k) % 17 - 8) / 32;
            for (int r = 0; r < rows; ++r)
                for (int col = 0; col < n; ++col)
                    for (int j = 0; j < k; ++j)
                        expected[r * n + col] += x[r * k + j] * dense::expand(raw[col * k + j]);
            const auto bytes = [](auto *p) { return reinterpret_cast<Byte *>(p); };
            const Tensor a(bytes(x.data()), Type::f32, {rows, k}, {k, 1});
            const Tensor w(bytes(raw.data()), Type::bf16, {n, k}, {k, 1},
                           reinterpret_cast<const Byte *>(tagged));
            const Tensor y(bytes(actual.data()), Type::f32, {rows, n}, {n, 1});
            hc_projection({a, w}, {y});
            assert(actual == expected);
            dense::linear(panel, x.data(), actual.data(), rows, dense::Prefill::rvv);
            assert(actual == expected);
            if (rows == 1 && n == 8192) {
                constexpr int width = 2048;
                std::vector<float> streams(n), scales(width), mix(width);
                for (int i = 0; i < n; ++i) streams[i] = float(i % 37 - 18) / 16;
                for (int i = 0; i < width; ++i) scales[i] = float(i % 11 + 1) / 8;
                const auto sigmoid = [](float *gate, int count) {
                    for (int i = 0; i < count; ++i) gate[i] = 1.f / (1.f + std::exp(-gate[i]));
                };
                const auto original = streams;
                for (int mode = 0; mode < 3; ++mode) {
                    const auto *scale = mode == 1 ? scales.data() : nullptr;
                    const bool uniform = mode == 2;
                    std::copy(original.begin(), original.end(), streams.begin());
                    auto *out = uniform ? streams.data() : mix.data();
                    dense::bf16_hc_up_pre_mix_outer128(panel, x.data(), streams.data(), scale,
                                                       uniform, 0.25f, out, sigmoid);
                    for (int col = 0; col < width; ++col) {
                        float sum = 0;
                        for (int stream = 0; stream < 4; ++stream) {
                            const int i = stream * width + col;
                            sum = std::fma(original[i], 1.f / (1.f + std::exp(-expected[i])), sum);
                        }
                        const float want = sum * (uniform ? 0.25f : scale ? scale[col] : 1.f);
                        assert(std::abs(out[col] - want) < 2e-6f);
                    }
                    if (uniform) assert(std::equal(streams.begin() + width, streams.end(), original.begin() + width));
                }
            }
        }
    }

#if defined(FTT_SPACEMIT_IME2) && defined(FTT_SPACEMIT_SPERT) && defined(FTT_RVV)
    if (TEST_ASAN) return 0;
    constexpr int pair_k = 2048;
    std::vector<float> input(pair_k);
    for (int k = 0; k < pair_k; ++k) input[k] = float(k % 19 - 9) / 16;
    std::vector<std::uint16_t> raw_key(pair_k * 128), index_query(pair_k * 512);
    std::vector<_Float16> packed_key(raw_key.size()), packed_query(index_query.size());
    const auto prepare = [&](auto &raw, auto &packed, int n) {
        const int width = dense::bf16_ime2_tile_width(pair_k, n);
        for (std::size_t i = 0; i < raw.size(); ++i)
            raw[i] = std::bit_cast<std::uint32_t>(float(int(i % 31) - 15) / 64) >> 16;
        const float scale = dense::bf16_ime2_weight_scale(raw.data(), pair_k, n);
        for (int col = 0; col < n; col += width)
            dense::pack_bf16_ime2_tile(packed.data() + col * pair_k, raw.data() + col * pair_k,
                                       pair_k, width, width, scale);
        return dense::BF16Ime2Panel{packed.data(), raw.data(), 1 / scale};
    };
    const auto key = prepare(raw_key, packed_key, 128), query = prepare(index_query, packed_query, 512);
    const auto *k_tag = dense::tag_bf16_ime2(&key), *q_tag = dense::tag_bf16_ime2(&query);
    const ftt::arch::spacemit::binding policy(ftt::arch::spacemit::host_policy);
    std::vector<float> key_out(128), query_out(512), key_ref(128), query_ref(512);
    assert(dense::bf16_decode_pair_rows(raw_key.data(), k_tag, Type::bf16, 128, key_out.data(),
        index_query.data(), q_tag, Type::bf16, 512, query_out.data(), input.data(), pair_k));
    dense::bf16_decode_chunk<false>(raw_key.data(), input.data(), key_ref.data(), pair_k, 128, 0, 128);
    dense::bf16_decode_chunk<false>(index_query.data(), input.data(), query_ref.data(), pair_k, 512, 0, 512);
    assert(key_out == key_ref && query_out == query_ref);
#endif

    constexpr int k = 2048, n = 256;
    std::vector<float> raw(n * k), packed(n * k), x(k), actual(n), expected(n);
    for (int i = 0; i < k; ++i) x[i] = float(i % 23 - 11) / 32;
    for (int col = 0; col < n; ++col) {
        for (int j = 0; j < k; ++j) {
            raw[col * k + j] = float((col + 13 * j) % 31 - 15) / 64;
            expected[col] += x[j] * raw[col * k + j];
        }
    }
    for (int col = 0; col < n; col += dense::F32Panel::width)
        dense::pack_dense(packed.data() + col * k, raw.data() + col * k, k, dense::F32Panel::width);
    dense::f32_decode_rows({packed.data(), k, n}, x.data(), actual.data());
    assert(actual == expected);
    std::fill(actual.begin(), actual.end(), 0.f);
    int finish_calls = 0;
    dense::f32_decode_rows_and_finish({packed.data(), k, n}, x.data(), actual.data(), [&] {
        assert(actual == expected);
        ++finish_calls;
    });
    assert(finish_calls == 1);
}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    *flags, *sanitizer, f"-DTEST_ASAN={int(asan)}", *cpp_include_flags(),
                    str(source), "-o", str(binary), *libraries], check=True)
    monkeypatch.delenv("FLAGMEGA_K3_BF16_OUTER_KCHUNK", raising=False)
    monkeypatch.delenv("FLAGMEGA_K3_BF16_IME2_FP16", raising=False)
    monkeypatch.delenv("FLAGMEGA_K3_ROUTER_CHUNK", raising=False)
    subprocess.run([str(binary)], check=True, timeout=30)
    if flags and not asan:
        monkeypatch.setenv("FLAGMEGA_K3_BF16_IME2_FP16", "0")
        monkeypatch.setenv("FLAGMEGA_K3_BF16_OUTER_KCHUNK", "1024")
        monkeypatch.setenv("FLAGMEGA_K3_ROUTER_CHUNK", "1024")
        subprocess.run([str(binary)], check=True, timeout=30)


def test_k3_q8_quantizer_and_tail_columns(tmp_path, k3_native_flags):
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import cpp_include_flags

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    source, binary = tmp_path / "q8_tail.cc", tmp_path / "q8_tail"
    source.write_text(r"""
#include <cassert>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;
int main() {
    alignas(64) float x[32];
    constexpr int blocks = q8_hc_down_blocks, cols = 260, stride = blocks * q8_block_bytes;
    std::vector<ActivationBlock> a(blocks);
    for (int k = 0; k < blocks; ++k) {
        for (int j = 0; j < 32; ++j) {
            x[j] = k == 0 ? 0.f : k == 1 ? float(j - 16) + 0.5f
                                         : float((k * 19 + j * 13) % 47 - 23) / (3 + k % 7);
        }
        if (k == 1) x[31] = 127.f; // Both signs of ties, with a scale of exactly one.
        a[k].sum = 17;
        q8_quantize_f32_block(x, a[k]);
        float peak = 0.f;
        for (float value : x) peak = std::max(peak, std::abs(value));
        const float scale = peak / 127;
        const float inverse = scale ? 1 / scale : 0;
        assert(std::bit_cast<std::uint32_t>(scale) == std::bit_cast<std::uint32_t>(a[k].scale) && a[k].sum == 0);
        for (int j = 0; j < 32; ++j) assert(a[k].qs[j] == int(std::nearbyint(x[j] * inverse)));
    }

    a[0].scale = 1.f;
    std::fill_n(a[0].qs, 32, -128);
    const auto bytes = q8_hc_down_panel_bytes + 4 * stride;
    std::vector<Q8PanelV2> packed((bytes + sizeof(Q8PanelV2) - 1) / sizeof(Q8PanelV2));
    auto *tail = reinterpret_cast<std::uint8_t *>(packed.data()) + q8_hc_down_panel_bytes;
    for (int col = 0; col < 4; ++col) {
        for (int k = 0; k < blocks; ++k) {
            auto *b = tail + col * stride + k * q8_block_bytes;
            const _Float16 scale = float(1 + (col + k) % 5) / 32;
            std::memcpy(b, &scale, sizeof(scale));
            for (int j = 0; j < 32; ++j) b[j + 2] = k ? std::uint8_t((col * 7 + k * 3 + j) % 29 - 14) : 128;
        }
    }
    auto *last = packed.data() + 8 * blocks;
    for (int k = 0; k < blocks; ++k) pack_q8(last[k], tail + k * q8_block_bytes, stride, 4);

    const auto check = [&] {
        float expected[4], got[4]{};
        q8_hc_down_tail_host(packed.data(), a.data(), cols, expected);
        for (int col = 3; col >= 0; --col) q8_hc_down_tail_col_worker(col, packed.data(), a.data(), cols, got);
        q8_hc_down_tail_col_worker(4, packed.data(), a.data(), cols, got);
        assert(std::equal(std::begin(expected), std::end(expected), got));
        for (int col = 0; col < 4; ++col) {
            float scalar = 0.f;
            for (int k = 0; k < blocks; ++k) {
                const auto *b = tail + col * stride + k * q8_block_bytes;
                _Float16 scale;
                std::memcpy(&scale, b, sizeof(scale));
                int dot = 0;
                for (int j = 0; j < 32; ++j) dot += a[k].qs[j] * std::int8_t(b[j + 2]);
                scalar = std::fma(float(dot), a[k].scale * float(scale), scalar);
            }
            assert(scalar == got[col]);
        }
    };
    check();
    Q8CompactTailRegistration registration;
    registration.attach(packed.data(), bytes, cols, blocks);
    check();
}
""")
    flags, libraries = k3_native_flags
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    "-DFTT_SPACEMIT_SUPER_WORKERS", *flags, *cpp_include_flags(), str(source), "-o", str(binary),
                    *libraries], check=True)
    subprocess.run([str(binary)], check=True, timeout=20)
