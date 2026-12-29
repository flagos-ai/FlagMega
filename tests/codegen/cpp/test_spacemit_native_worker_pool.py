# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import pytest



def test_k3_q8_tcm_decode_handles_uneven_tiles_and_tails(tmp_path, monkeypatch):
    import platform
    import subprocess
    from pathlib import Path

    from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.compiler.core.codegen.cpp.platforms.spacemit.k3.build import ISA

    model = Path("/proc/device-tree/model")
    if platform.machine() != "riscv64" or not model.is_file() or b"K3" not in model.read_bytes().upper():
        pytest.skip("requires a native SpacemiT K3 board")

    source = tmp_path / "q8_tcm.cc"
    binary = tmp_path / "q8_tcm"
    source.write_text("""
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
#include <vector>

using namespace ftt::kernels::strided;

int main() {
    auto *stream = ftt::arch::a100_stream();
    if (!stream) return 1;
    std::atomic<int> ready{0};
    auto probe = [&](std::int64_t, std::int64_t, spert::Context *ctx) {
        const auto shared = ctx->shared_buffer();
        if (!shared.data || shared.size < 64 * (sizeof(ActivationBlock) + 4 * sizeof(Q8PanelV2))) return;
        std::array<std::uint8_t, 8195> input;
        for (std::size_t i = 0; i < input.size(); ++i) input[i] = i % 251;
        auto *staged = static_cast<std::uint8_t *>(shared.data);
        for (int bytes : {2051, 4095, 4096, 4097, 8195}) {
            for (bool hint : {false, true}) {
                staged[bytes] = 255;
                if (hint) tcm_copy_rvv<true, false>(staged, input.data(), bytes, true);
                else tcm_copy_rvv<false, false>(staged, input.data(), bytes, true);
                if (staged[bytes] != 255 || !std::equal(input.begin(), input.begin() + bytes, staged)) return;
                std::array<std::uint8_t, 8196> result{};
                result[bytes] = 255;
                memcpy_tcm_store_u4(result.data(), staged, bytes, hint);
                if (result[bytes] != 255 || !std::equal(input.begin(), input.begin() + bytes, result.begin())) return;
            }
        }
        ++ready;
    };
    if (ftt::arch::launch_a100(*stream, 0, 8, probe, ftt::arch::resident_dispatch).sync() != spert::Status::Ok
        || ready != 8) return 2;

    constexpr int rows = 16;
    for (const auto blocks : {64, 67, 128, 256, 384}) {
        std::vector<ActivationBlock> a(rows * blocks);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < blocks; ++k) {
                auto &block = a[r * blocks + k];
                block.scale = 0.125f + 0.003731f * ((r + k) % 13);
                for (int j = 0; j < 32; ++j) block.qs[j] = (r + k + 3 * j) % 19 - 9;
            }
        }
        for (const auto tiles : {1, 5, 7, 8, 9, 16, 31, 32, 35, 64}) {
            if (tiles == 64 && blocks != 128) continue;
            const bool hc_down = tiles == 9 && blocks == 256;
            const int cols = hc_down ? 260 : tiles * q8_panel_n - (tiles == 64 ? 0 : 7);
            const auto stride = blocks * 34;
            std::vector<std::uint8_t> discarded(hc_down ? cols * stride : 0);
            std::vector<Q8PanelV2> weights(tiles * blocks);
            std::vector<float> out(cols + 2, -12345.f);
            for (int t = 0; t < tiles; ++t) {
                for (int k = 0; k < blocks; ++k) {
                    auto &panel = weights[t * blocks + k];
                    for (int n = 0; n < q8_panel_n; ++n) {
                        panel.scale[n] = static_cast<_Float16>(0.0234f + 0.00113f * ((t + n + k) % 11));
                        for (int j = 0; j < 32; ++j)
                            panel.qs[n / 8][j / 16][n % 8][j % 16] = (t + 2 * n + k + 5 * j) % 23 - 11;
                    }
                }
            }
            const auto unused = [](auto, auto, auto) { std::abort(); };
            q8_matmul(hc_down ? discarded.data() : nullptr, weights.data(), stride,
                      a.data(), 1, cols, blocks, out.data() + 1, unused);
            if (out.front() != -12345.f || out.back() != -12345.f) return 3;
            // The K-split path folds stored products, while the other decode
            // paths fuse each product into the running sum.
            const bool split_k = tiles < 8 && blocks >= 64 && !hc_down;
            const auto check_decode = [&](const ActivationBlock *activation, const float *actual) {
                for (int col = 0; col < cols; ++col) {
                    float expected = 0;
                    const int n = col % q8_panel_n;
                    for (int k = 0; k < blocks; ++k) {
                        const auto &w = weights[col / q8_panel_n * blocks + k];
                        int dot = 0;
                        for (int j = 0; j < 32; ++j)
                            dot += activation[k].qs[j] * w.qs[n / 8][j / 16][n % 8][j % 16];
                        const float scale = activation[k].scale * float(w.scale[n]);
                        expected = split_k ? expected + float(dot) * scale : std::fma(float(dot), scale, expected);
                    }
                    if (actual[col] != expected) return false;
                }
                return true;
            };
            if (!check_decode(a.data(), out.data() + 1)) return 4;
            std::vector<ActivationBlock> deferred(blocks);
            int prepared = 0;
            q8_matmul(hc_down ? discarded.data() : nullptr, weights.data(), stride,
                      deferred.data(), 1, cols, blocks, out.data() + 1, unused, [&] {
                ++prepared;
                std::copy_n(a.data(), blocks, deferred.data());
            });
            if (prepared != 1 || !check_decode(a.data(), out.data() + 1)) return 7;
            if (hc_down) {
                const auto tail_bytes = q8_hc_down_tail_bytes(cols, blocks);
                const auto extra = (tail_bytes + sizeof(Q8PanelV2) - 1) / sizeof(Q8PanelV2);
                auto compact = weights;
                compact.resize(compact.size() + extra);
                auto *tail = reinterpret_cast<std::uint8_t *>(compact.data()) + q8_hc_down_panel_bytes;
                for (int n = 0; n < cols - q8_hc_down_cols; ++n) {
                    for (int k = 0; k < blocks; ++k) {
                        const auto &panel = weights[8 * blocks + k];
                        std::memcpy(tail, panel.scale + n, 2);
                        std::memcpy(tail + 2, panel.qs[0][0][n], 16);
                        std::memcpy(tail + 18, panel.qs[0][1][n], 16);
                        tail += 34;
                    }
                }
                Q8CompactTailRegistration registration;
                registration.attach(compact.data(), q8_hc_down_panel_bytes + tail_bytes, cols, blocks);
                if (!q8_hc_down_compact_tail_ptr(compact.data(), cols, blocks)) return 8;
                q8_matmul(nullptr, compact.data(), 0, a.data(), 1, cols, blocks, out.data() + 1, unused);
                if (!check_decode(a.data(), out.data() + 1)) return 9;
            }
            if (tiles != 9) continue;
            std::vector<float> scan(rows * cols), single(cols);
            q8_matmul(nullptr, weights.data(), 0, a.data(), rows, cols, blocks, scan.data(), unused);
            for (int r = 0; r < rows; ++r) {
                const auto *activation = a.data() + r * blocks;
                q8_matmul(nullptr, weights.data(), 0, activation, 1, cols, blocks, single.data(), unused);
                if (!check_decode(activation, single.data())) return 5;
                for (int t = 0; t < tiles; ++t) {
                    float reference[q8_panel_n];
                    q8_dot(weights.data() + t * blocks, activation, blocks, reference);
                    const int col = t * q8_panel_n;
                    if (!std::equal(reference, reference + std::min(q8_panel_n, cols - col),
                                    scan.data() + r * cols + col)) return 6;
                }
            }
        }
    }
}
""")
    subprocess.run([
        "g++", "-std=c++20", "-fno-fast-math", "-ffp-contract=off", "-O3", "-pthread",
        f"-march={ISA}", "-DFTT_ARCH_SPACEMIT_K3", "-DFTT_SPACEMIT_IME2", "-DFTT_SPACEMIT_SPERT",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-lspert", "-ldl", "-o", str(binary),
    ], check=True)
    monkeypatch.delenv("FLAGMEGA_K3_Q8_SHARE", raising=False)
    monkeypatch.setenv("FLAGMEGA_K3_Q8_TCM_STAGGER", "1")
    monkeypatch.delenv("FLAGMEGA_K3_Q8_TCM_TILES", raising=False)
    monkeypatch.delenv("FLAGMEGA_K3_Q8_HC_DOWN_CHUNK", raising=False)
    monkeypatch.delenv("FLAGMEGA_K3_Q8_HC_DOWN_SINGLE_BURST", raising=False)
    subprocess.run([str(binary)], check=True, timeout=30)


def test_k3_hybrid_pool_visits_every_task_and_recovers_after_exception(tmp_path):
    import shutil
    import subprocess

    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR

    source = tmp_path / "hybrid_pool.cc"
    source.write_text("""
#include <ftt/arch/spacemit/primitive_ops_threads.h>

int main() {
    std::array<std::atomic<int>, 33> counts{};
    try {
        ftt::arch::parallel_for_all_16(33, [](std::int64_t i) {
            if (i == 13) throw std::runtime_error("worker");
        });
        return 1;
    } catch (const std::runtime_error &) {
    }
    ftt::arch::parallel_for_all_16(33, [&](std::int64_t i) {
        ftt::arch::parallel_for_all_16(2, [&](std::int64_t) { ++counts.at(i); });
    });
    for (auto &count : counts) if (count != 2) return 2;
}
""")
    binary = tmp_path / "hybrid_pool"
    subprocess.run([
        compiler, "-std=c++20", "-pthread", "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)


def test_k3_reduce_sum_supports_output_aliasing_first_row(tmp_path):
    import shutil
    import subprocess

    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR

    source = tmp_path / "reduce_alias.cc"
    source.write_text("""
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    std::array<float, 4 * 2048> x{};
    for (Index i = 0; i < 4; ++i) std::fill_n(x.data() + i * 2048, 2048, float(i + 1));
    auto *data = reinterpret_cast<Byte *>(x.data());
    const Tensor input(data, Type::f32, {1, 4, 2048}, {8192, 2048, 1});
    const Tensor output(data, Type::f32, {1, 2048}, {2048, 1});
    reduce_sum({input}, {output}, {1});
    if (std::any_of(x.begin(), x.begin() + 2048, [](float v) { return v != 10.f; })) return 1;
}
""")
    binary = tmp_path / "reduce_alias"
    subprocess.run([
        compiler, "-std=c++20", "-pthread", "-DFTT_ARCH_SPACEMIT_K3", "-I", str(FTT_INCLUDE_DIR),
        str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)
