/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/elementwise/strided_elementwise.h>
#include <ftt/quant/projection_panels.h>
#include <cstdlib>
#include <cstring>
#include <type_traits>

// Match the first two entries of the Tensor Type enum in kernels.h.
namespace ftt::kernels::strided {
using quant::projection::ActivationBlock;
using quant::projection::Q4PanelV2;
using quant::projection::Q8PanelV2;
using quant::projection::Q8CompactTailRegistration;
using quant::projection::q8_hc_down_tail_bytes;
using quant::projection::q8_hc_down_panel_bytes;
using quant::projection::q8_hc_down_cols;
using quant::projection::q8_hc_down_blocks;
using quant::projection::q8_block_bytes;
using quant::projection::q8_hc_down_compact_tail_ptr;
using quant::projection::unwrap_dense_q8_panel;
using quant::projection::pack_q4;
using quant::projection::pack_q8;
using quant::projection::pack_dense_q8_tile;
using quant::projection::pack_dense_q8_tail;
using quant::projection::q4_panel_n;
using quant::projection::q8_panel_n;
using quant::projection::panel_n;
using quant::projection::tile_m;
using quant::projection::tag_dense_q8_panel;
inline constexpr auto dense_f32_type = Type::f32;
inline constexpr auto dense_bf16_type = Type::bf16;
namespace dense {
using namespace quant::projection::dense;


inline float f32_dot(const float *x, const float *w, int first, int end) noexcept {
    float sum = 0;
    for (int i = first; i < end; ++i) sum += x[i] * w[i];
    return sum;
}


template<int Rows, class Weight>
void scalar_tile(const float *x, const Weight *w, float *y, int k, int n, int lanes,
              int first_k, int last_k, int first_lane = 0, int end_lane = -1) noexcept {
    const int end = end_lane < 0 ? lanes : end_lane;
    for (int row = 0; row < Rows; ++row) {
        for (int col = first_lane; col < end; ++col) {
            float sum = 0;
            for (int i = first_k; i < last_k; ++i) {
                const auto value = w[std::size_t(i) * lanes + col];
                if constexpr (std::is_same_v<Weight, float>) sum += x[row * k + i] * value;
                else sum += x[row * k + i] * expand(value);
            }
            y[row * n + col] = sum;
        }
    }
}

template<bool Packed>
inline void bf16_decode_chunk(const std::uint16_t *w, const float *x, float *y, int k, int n, int col, int end);

template<class Weight>
void scalar_rows(const DensePanel<Weight> &panel, const float *x, float *y,
              int rows, int first_col, int last_col) noexcept {
    if constexpr (std::is_same_v<Weight, std::uint16_t>) {
        if (panel.ime2) {
            const auto weight = ime2_weights(panel);
            for (int col = first_col; col < last_col; col += weight.tile_width) {
                const int lanes = std::min(weight.tile_width, last_col - col);
                for (int row = 0; row < rows; ++row) {
                    auto *out = y + std::size_t(row) * panel.n;
                    const auto *input = x + std::size_t(row) * panel.k;
                    const auto *policy = schedule::active;
                    if (col < panel.n - weight.canonical_tail && lanes == weight.tile_width &&
                        policy && policy->panel_f16 && policy->panel_f16(
                            weight.tile(col, panel.k, 0, lanes), input, panel.k, lanes, out + col, weight.output_scale))
                        continue;
                    bf16_decode_chunk<false>(panel.ime2->canonical, input, out, panel.k, panel.n, col, col + lanes);
                }
            }
            return;
        }
    }
    const int tile_width = panel.tile_width();
    for (int col = first_col; col < last_col; col += tile_width) {
        const auto *w = panel.tile(col);
        const int lanes = std::min(tile_width, panel.n - col);
        if constexpr (std::is_same_v<Weight, std::uint16_t>) {
            if (panel.canonical_tail(col)) {
                for (int row = 0; row < rows; ++row)
                    bf16_decode_chunk<false>(w, x + std::size_t(row) * panel.k,
                        y + std::size_t(row) * panel.n + col, panel.k, lanes, 0, lanes);
                continue;
            }
        }
        int row = 0;
        for (; row + 3 < rows; row += 4)
            scalar_tile<4>(x + std::size_t(row) * panel.k, w, y + std::size_t(row) * panel.n + col,
                        panel.k, panel.n, lanes, 0, panel.k);
        for (; row < rows; ++row)
            scalar_tile<1>(x + std::size_t(row) * panel.k, w, y + std::size_t(row) * panel.n + col,
                        panel.k, panel.n, lanes, 0, panel.k);
    }
}

// Measure the active K slice only. IME2 calls this on complete 64-value
// groups on A100. The scalar path also serves host-side layout tests.
inline float ime2_activation_scale(const float *x, int k, int rows, int first, int count) noexcept {
    float peak = 0.f;
    for (int row = 0; row < rows; ++row) {
        const auto *src = x + std::size_t(row) * k + first;
        for (int i = 0; i < count; ++i) {
            const float magnitude = std::abs(src[i]);
            if (!std::isfinite(magnitude)) return 0;
            peak = std::max(peak, magnitude);
        }
    }
    return ime2_input_scale(peak);
}


using DenseContext = void;

// A100 and X100 use disjoint logical ranges. A failed stream submission is
// joined before the caller recomputes the complete range with the host pool.
template<class Task>
void dense_parallel(const Task &task, int workers = 16) {
    const auto invoke = [&](int worker, DenseContext *ctx) {
        if constexpr (std::is_invocable_v<const Task &, int, DenseContext *>) task(worker, ctx);
        else task(worker);
    };
    const auto host = [&](int worker) { invoke(worker, nullptr); };
    if (auto *worker = schedule::team()) {
        worker->run_parallel(workers, [&](int first, int last) {
            for (int i = first; i < last; ++i) {
                host(i);
            }
        });
        return;
    }
    schedule::parallel_combined(0, workers, host);
}


template<bool Packed>
inline void bf16_decode_chunk(const std::uint16_t *w, const float *x, float *y, int k, int n, int col, int end) {
    if constexpr (Packed) {
        for (int tile = col / quant::projection::dense::panel_n * quant::projection::dense::panel_n; tile < end; tile += quant::projection::dense::panel_n) {
            const int lanes = std::min(quant::projection::dense::panel_n, n - tile);
            scalar_tile<1>(x, w + std::size_t(tile) * k, y + tile, k, n, lanes, 0, k,
                        std::max(0, col - tile), std::min(lanes, end - tile));
        }
    } else {
        for (; col < end; ++col) {
            const auto *row = w + std::size_t(col) * k;
            float sum = 0;
            for (int i = 0; i < k; ++i) sum += x[i] * expand(row[i]);
            y[col] = sum;
        }
    }
}

template<bool Packed = false>
inline void bf16_decode_rows(const std::uint16_t *w, const float *x, float *y, int k, int n) {
    static const char *const configured = std::getenv("FLAGMEGA_K3_BF16_A100_ONLY");
    static const double share = schedule::work_share("FLAGMEGA_K3_BF16_X100_SHARE", 0);
    const int requested_host = schedule::team() || (configured && std::string_view(configured) == "1")
        ? 0 : int(n * share);
    const int host_cols = Packed ? requested_host / quant::projection::dense::panel_n * quant::projection::dense::panel_n : requested_host;
    const int a100_cols = n - host_cols;
    dense_parallel([&](int worker, [[maybe_unused]] DenseContext *ctx) {
        const auto split = [&](int i) {
            const int col = i <= 8 ? a100_cols * i / 8 : a100_cols + host_cols * (i - 8) / 8;
            if constexpr (Packed) return i == 16 || col == n ? n : col / quant::projection::dense::panel_n * quant::projection::dense::panel_n;
            return col;
        };
        int col = split(worker);
        const int end = split(worker + 1);
        bf16_decode_chunk<Packed>(w, x, y, k, n, col, end);
    }, host_cols ? 16 : 8);
}



inline void bf16_outer32_tail_host(const void *raw_w, Type w_type, const float *x,
                                   float *out_tail, int tail_cols, int k_len);

inline void bf16_decode_outer(BF16PanelV2 panel, const float *x, float *y) {
    constexpr int workers = 8;
    const int lanes = panel.outer_width, tiles = panel.n / lanes;
    const int tail_col = tiles * lanes;
    const auto compute_tail = [&] {
        if (tail_col < panel.n)
            bf16_outer32_tail_host(panel.tile(tail_col), dense_bf16_type, x, y + tail_col,
                                   panel.n - tail_col, panel.k);
    };
    const auto task = [&](int worker, [[maybe_unused]] DenseContext *ctx) __attribute__((flatten)) {
        const int first = worker * tiles / workers * lanes;
        const int end = (worker + 1) * tiles / workers * lanes;
        scalar_rows(panel, x, y, 1, first, end);
        std::atomic_signal_fence(std::memory_order_acq_rel);
    };
    schedule::parallel_combined(0, workers, [&](int id) { task(id, nullptr); });
    compute_tail();
}

template<class Weight>
inline void dense_tail_rows(const Weight *w, const float *x, float *out, int cols, int k) {
    for (int first = 0; first < cols; first += 4) {
        const int count = std::min(4, cols - first);
        float acc[4]{};
        for (int i = 0; i < k; ++i) {
            const float input = x[i];
            for (int n = 0; n < count; ++n) {
                const auto weight = w[std::size_t(first + n) * k + i];
                if constexpr (std::is_same_v<Weight, float>) acc[n] += input * weight;
                else acc[n] += input * expand(weight);
            }
        }
        std::copy_n(acc, count, out + first);
    }
}

inline float bf16_ime2_tail_dot(const _Float16 *w, const _Float16 *x, int k) {
    float sum = 0.f;
    for (int i = 0; i < k; ++i) sum = std::fma(float(w[i]), float(x[i]), sum);
    return sum;
}

inline void bf16_outer32_tail_host(const void *raw_w, Type w_type, const float *x,
                                   float *out_tail, int tail_cols, int k_len) {
    if (w_type == dense_bf16_type)
        dense_tail_rows(static_cast<const std::uint16_t *>(raw_w), x, out_tail, tail_cols, k_len);
    else if (w_type == dense_f32_type)
        dense_tail_rows(static_cast<const float *>(raw_w), x, out_tail, tail_cols, k_len);
}

inline void bf16_outer32_tail_host(const _Float16 *w, const float *x,
                                   float *out_tail, int tail_cols, int k_len) {
    for (int col = 0; col < tail_cols; ++col) {
        float sum = 0.f;
        for (int i = 0; i < k_len; ++i) sum = std::fma(float(w[std::size_t(col) * k_len + i]), x[i], sum);
        out_tail[col] = sum;
    }
}

// The fused entry point can select the packed tail without exposing the layout.
inline void bf16_outer32_tail_host(BF16PanelV2 panel, const float *x, float *out_tail,
                                   int first_col, int tail_cols) {
    bf16_outer32_tail_host(panel.tile(first_col), dense_bf16_type, x, out_tail, tail_cols, panel.k);
}


template<class ApplySigmoid>
[[gnu::noinline]] inline void bf16_hc_up_apply_sigmoid(ApplySigmoid &apply, float *gate, int count) {
    apply(gate, count);
    std::atomic_signal_fence(std::memory_order_acq_rel);
}

using HcContext = void;
class DenseCopyRing;

template<class ApplySigmoid>
[[gnu::noinline]] inline void bf16_hc_up_pre_mix_slice(
    int id, [[maybe_unused]] HcContext *ctx, [[maybe_unused]] DenseCopyRing *ring,
    BF16PanelV2 panel, const float *x, const float *streams, const float *scale,
    bool uniform_scale, float uniform_alpha, float *out, ApplySigmoid apply_sigmoid) {
    constexpr int width = 2048, k = 256, lanes = 128, columns = 2 * lanes;
    const int col = id * columns;
    alignas(64) float gate[columns];
    float sum[columns]{};
    for (int s = 0; s < 4; ++s) {
        const auto *w = panel.tile(s * width + col);
        if (panel.ime2) {
            bf16_decode_chunk<false>(w, x, gate, k, columns, 0, columns);
        } else {
            scalar_tile<1>(x, w, gate, k, lanes, lanes, 0, k);
            scalar_tile<1>(x, w + lanes * k, gate + lanes, k, lanes, lanes, 0, k);
        }
        bf16_hc_up_apply_sigmoid(apply_sigmoid, gate, columns);
        for (int j = 0; j < columns; ++j)
            sum[j] = std::fma(streams[s * width + col + j], gate[j], sum[j]);
    }
    for (int j = 0; j < columns; ++j)
        out[col + j] = sum[j] * (uniform_scale ? uniform_alpha : scale ? scale[col + j] : 1.f);
    std::atomic_signal_fence(std::memory_order_acq_rel);
}


template<class ApplySigmoid>
inline void bf16_hc_up_pre_mix_outer128(BF16PanelV2 panel, const float *x, const float *streams,
                                        const float *scale, bool uniform_scale, float uniform_alpha,
                                        float *out, ApplySigmoid apply_sigmoid) {
    DenseCopyRing *ring = nullptr;
    dense_parallel([&](int id, DenseContext *ctx) {
        bf16_hc_up_pre_mix_slice(id, ctx, ring, panel, x, streams, scale,
                                 uniform_scale, uniform_alpha, out, apply_sigmoid);
        std::atomic_signal_fence(std::memory_order_acq_rel);
    }, 8);
}

inline void f32_gate(const float *x, const float *w, float *y, int rows, int k) {
    if (rows < 32) {
        schedule::parallel_host(0, rows, [&](int row) {
            y[row] = f32_dot(x + std::size_t(row) * k, w, 0, k);
        });
        return;
    }
    const int workers = rows >= 64 ? 8 : 16;
    dense_parallel([&](int worker) {
        for (int row = rows * worker / workers; row < rows * (worker + 1) / workers; ++row)
            y[row] = f32_dot(x + std::size_t(row) * k, w, 0, k);
    }, workers);
}

// Dense 32-lane router panels, one activation row.
template<class OnWorker0>
inline void f32_decode_rows_impl(F32Panel panel, const float *x, float *y, OnWorker0 on_worker0) {
    constexpr bool finish = !std::is_same_v<OnWorker0, std::nullptr_t>;
    constexpr int tile_width = F32Panel::width;
    const int k = panel.k, n = panel.n;
    static const double share = schedule::work_share("FLAGMEGA_K3_ROUTER_X100_SHARE", 0);
    static const bool a100_only = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_ROUTER_A100_ONLY");
        return setting && std::string_view(setting) == "1";
    }();
    constexpr int workers = schedule::accelerator_workers;
    const int a100_tiles = finish || schedule::team() || a100_only ? workers
                         : workers - int(std::lround(workers * share));
    const auto task = [&](int worker, [[maybe_unused]] DenseContext *ctx) __attribute__((flatten)) {
        const int tile = worker < workers ? worker : a100_tiles + worker - workers;
        const int col = tile * tile_width;
        if (worker < a100_tiles || worker >= workers)
            scalar_tile<1>(x, panel.tile(col), y + col, k, n, tile_width, 0, k);
        std::atomic_signal_fence(std::memory_order_acq_rel);
    };
    dense_parallel(task, 2 * workers - a100_tiles);
    if constexpr (finish) schedule::single(on_worker0);
}

inline void f32_decode_rows(F32Panel panel, const float *x, float *y) {
    f32_decode_rows_impl(panel, x, y, nullptr);
}

// The epilogue runs once with the complete router row visible.
template<class OnWorker0>
inline void f32_decode_rows_and_finish(F32Panel panel, const float *x, float *y, OnWorker0 on_worker0) {
    f32_decode_rows_impl(panel, x, y, on_worker0);
}

enum class Prefill { rvv, single_f16, dual_f16 };

template<class Weight>
void linear(DensePanel<Weight> panel, const float *x, float *y, int rows,
            [[maybe_unused]] Prefill precision = Prefill::single_f16,
            [[maybe_unused]] int host_rows = -1, [[maybe_unused]] bool use_tcm = true) {
    const int k = panel.k, n = panel.n;
    if (rows <= 0 || n <= 0) return;
    if (k == 0) {
        schedule::single([&] { std::fill_n(y, std::size_t(rows) * n, 0.f); });
        return;
    }
    if constexpr (std::is_same_v<Weight, std::uint16_t>) {
        if (panel.ime2 && rows < 32) {
            const auto tile = ime2_weights(panel).tile_width;
            const int tiles = (n + tile - 1) / tile;
            const auto run = [&](int index) {
                const int first = index * tile;
                scalar_rows(panel, x, y, rows, first, std::min(n, first + tile));
            };
            if (!schedule::parallel_accelerator(0, tiles, run)) schedule::parallel_combined(0, tiles, run);
            return;
        }
        if (rows < 32 && (ime2_bf16_shape(k, n) || panel.outer_width)) {
            for (int row = 0; row < rows; ++row) {
                const auto *input = x + std::size_t(row) * k;
                auto *output = y + std::size_t(row) * n;
                if (panel.outer_width) bf16_decode_outer(panel, input, output);
                else bf16_decode_rows<true>(panel.data, input, output, k, n);
            }
            return;
        }
    }
    if (rows > 1 && rows < 32) {
        for (int row = 0; row < rows; ++row)
            linear(panel, x + std::size_t(row) * k, y + std::size_t(row) * n, 1, precision, host_rows, use_tcm);
        return;
    }
    constexpr int tile_width = DensePanel<Weight>::width;
    if constexpr (std::is_same_v<Weight, float>) {
        if (rows == 1 && router_shape(k, n)) {
            f32_decode_rows(panel, x, y);
            return;
        }
    }
    if (rows == 1 && n <= 512 && k >= 1024) {
        constexpr int splits = 16;
        alignas(64) float local_partials[splits * 512];
        auto *worker = schedule::team();
        auto partials = worker ? worker->shared_scratch<float>(splits * n, 1)
                               : ftt::span<float>(local_partials, splits * n);
        // X100 cores have higher clocks. Split K so even a single short N
        // projection has work for all cores, including a compact N tail.
        const auto split = [k](int worker) {
            return 4 * ((k / 4) * (worker * 8 + 2 * std::max(0, worker - 8)) / 144);
        };
        dense_parallel([&](int worker) {
            auto *out = partials.data() + worker * n;
            const int first = split(worker), end = worker == 15 ? k : split(worker + 1);
            for (int col = 0; col < n; col += tile_width)
                scalar_tile<1>(x, panel.tile(col), out + col, k, n, std::min(tile_width, n - col), first, end);
        });
        const auto merge = [&](int first, int end) {
            for (int col = first; col < end; ++col) {
                float sum = 0;
                for (int i = 0; i < splits; ++i) sum += partials[i * n + col];
                y[col] = sum;
            }
        };
        if (worker) worker->run_parallel(n, merge);
        else merge(0, n);
        return;
    }
    const int panel_width = panel.tile_width();
    const int tiles = (n + panel_width - 1) / panel_width;
    const int workers = rows >= 64 ? 8 : 16;
    dense_parallel([&](int worker) {
        if (rows > 1 && tiles <= workers) {
            const int first = rows * worker / workers, end = rows * (worker + 1) / workers;
            scalar_rows(panel, x + std::size_t(first) * k, y + std::size_t(first) * n, end - first, 0, n);
        } else {
            const int first = tiles * worker / workers * panel_width;
            const int end = std::min(n, tiles * (worker + 1) / workers * panel_width);
            scalar_rows(panel, x, y, rows, first, end);
        }
    }, workers);
}
inline bool bf16_decode_pair_rows(const void *first, const void *first_panel, Type first_type, int cols0, float *out0,
                                  const void *second, const void *second_panel, Type second_type, int cols1,
                                  float *out1, const float *x, int width) {
    if (!schedule::active || !schedule::active->panel_f16) return false;
    if ((!first && !first_panel) || (!second && !second_panel)) return false;
    const auto project = [&](const void *weight, const void *panel, Type type, int cols, float *out) {
        if (type == Type::bf16) {
            if (panel) linear(BF16PanelV2{static_cast<const uint16_t *>(panel), width, cols}, x, out, 1);
            else bf16_decode_rows(static_cast<const uint16_t *>(weight), x, out, width, cols);
        } else {
            if (panel) linear(F32Panel{static_cast<const float *>(panel), width, cols}, x, out, 1);
            else schedule::parallel_all(cols, [&](int col) {
                out[col] = f32_dot(x, static_cast<const float *>(weight) + std::size_t(col) * width, 0, width);
            });
        }
    };
    project(first, first_panel, first_type, cols0, out0);
    project(second, second_panel, second_type, cols1, out1);
    return true;
}

} // namespace dense
} // namespace ftt::kernels::strided
