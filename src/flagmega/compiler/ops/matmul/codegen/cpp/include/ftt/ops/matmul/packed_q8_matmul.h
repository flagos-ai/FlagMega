/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/matmul/panel_matmul.h>
#include <atomic>
#include <cstring>

namespace ftt::kernels::strided {
// The caller owns the activation buffer and fills it from prepare(). The
// dispatch releases its copy-ring turn before waiting on that publication.
// During standalone overlap prepare() runs on X100 while A100 is occupied.
template<class Prepare>
class ActivationReady {
public:
    explicit ActivationReady(Prepare &prepare) : prepare_(prepare) {}

    bool enabled() const {
        if constexpr (std::is_same_v<Prepare, std::nullptr_t>) return false;
        else if constexpr (std::is_pointer_v<Prepare>) return prepare_ != nullptr;
        else return true;
    }

    void run() {
        if constexpr (!std::is_same_v<Prepare, std::nullptr_t>) {
            if (!enabled() || ready_.load(std::memory_order_relaxed)) return;
#if defined(__cpp_exceptions)
            try {
#endif
                // A resident-team caller supplies a collective preparation,
                // just as it would when quantizing before the projection.
                prepare_();
#if defined(__cpp_exceptions)
            } catch (...) {
                failed_.store(true, std::memory_order_release);
                ready_.store(true, std::memory_order_release);
                throw;
            }
#endif
            ready_.store(true, std::memory_order_release);
        }
    }

    bool wait() const {
        while (!ready_.load(std::memory_order_acquire)) schedule::pause();
        return !failed_.load(std::memory_order_acquire);
    }

private:
    Prepare &prepare_;
    std::atomic<bool> ready_{false};
    std::atomic<bool> failed_{false};
};

static_assert(sizeof(ActivationBlock) == 40 && offsetof(ActivationBlock, scale) == 32);


[[gnu::noinline]] inline void q8_dot(const Q8PanelV2 *panels, const ActivationBlock *a,
                                    std::int64_t blocks, float *out) {
    if (const auto *policy = schedule::active; policy && policy->panel_q8 &&
        policy->panel_q8(panels, a, blocks, out)) return;
    std::fill_n(out, q8_panel_n, 0.f);
    for (std::int64_t k = 0; k < blocks; ++k) {
        const auto &panel = panels[k];
        for (int n = 0; n < q8_panel_n; ++n) {
            int dot = 0;
            for (int j = 0; j < 16; ++j) {
                dot += a[k].qs[j] * panel.qs[n / 8][0][n % 8][j]
                     + a[k].qs[j + 16] * panel.qs[n / 8][1][n % 8][j];
            }
            const float product = float(dot) * (a[k].scale * float(panel.scale[n]));
            out[n] += product;
        }
    }
}


// Each worker stages one tile from each projection per burst and reuses
// its activation panel across both projections and all its tiles.
template<class Store>
inline bool q8_project_pair_row(const Q8PanelV2 *first, const Q8PanelV2 *second, const ActivationBlock *a,
                                std::int64_t blocks, std::int64_t tiles, Store store) {
    schedule::parallel_for(tiles, [&](std::int64_t tile) {
        float y0[q8_panel_n], y1[q8_panel_n];
        q8_dot(first + tile * blocks, a, blocks, y0);
        q8_dot(second + tile * blocks, a, blocks, y1);
        store(tile * q8_panel_n, y0, y1);
    });
    return true;
}


// The packed tail holds one 16-byte slice per K half and output lane.
inline void q8_hc_down_tail_range(const Q8PanelV2 *panels, const ActivationBlock *a,
                                  std::int64_t blocks, int first, int end, float *out) {
    for (int n = first; n < end; ++n) {
        float acc = 0.f;
        for (std::int64_t k = 0; k < blocks; ++k) {
            const auto &panel = panels[k];
            const auto &weights = panel.qs[n / 8];
            const auto *low = weights[0][n % 8];
            const auto *high = weights[1][n % 8];
            int dot = 0;
            for (int j = 0; j < 16; ++j) dot += a[k].qs[j] * low[j] + a[k].qs[j + 16] * high[j];
            acc = std::fma(float(dot), a[k].scale * float(panel.scale[n]), acc);
        }
        out[n] = acc;
    }
}

inline void q8_hc_down_tail(const Q8PanelV2 *panels, const ActivationBlock *a,
                            std::int64_t blocks, int lanes, float *out) {
    q8_hc_down_tail_range(panels, a, blocks, 0, lanes, out);
}

template<int Lanes>
inline void q8_hc_down_compact_group(const std::uint8_t *tail, const ActivationBlock *a,
                                     std::int64_t blocks, float *out) {
    float acc[Lanes]{};
    for (std::int64_t k = 0; k < blocks; ++k) {
        const auto &input = a[k];
        const auto *base = tail + k * q8_block_bytes;
        for (int n = 0; n < Lanes; ++n) {
            const auto *block = base + n * blocks * q8_block_bytes;
            _Float16 scale;
            std::memcpy(&scale, block, sizeof(scale));
            const auto *weights = reinterpret_cast<const std::int8_t *>(block + sizeof(scale));
            int dot = 0;
            for (int j = 0; j < 32; ++j) dot += input.qs[j] * weights[j];
            acc[n] = std::fma(float(dot), input.scale * float(scale), acc[n]);
        }
    }
    std::copy_n(acc, Lanes, out);
}

inline void q8_hc_down_compact_tail(const std::uint8_t *tail, const ActivationBlock *a,
                                    std::int64_t blocks, int lanes, float *out) {
    for (; lanes >= 4; lanes -= 4) {
        q8_hc_down_compact_group<4>(tail, a, blocks, out);
        tail += 4 * blocks * q8_block_bytes;
        out += 4;
    }
    switch (lanes) {
    case 3: q8_hc_down_compact_group<3>(tail, a, blocks, out); break;
    case 2: q8_hc_down_compact_group<2>(tail, a, blocks, out); break;
    case 1: q8_hc_down_compact_group<1>(tail, a, blocks, out); break;
    default: break;
    }
}

inline void q8_hc_down_tail_host(const Q8PanelV2 *packed, const ActivationBlock *a, int cols, float *out) {
    constexpr int blocks = q8_hc_down_blocks;
    const int lanes = cols - q8_hc_down_cols;
    if (lanes <= 0) return;
    if (const auto *tail = q8_hc_down_compact_tail_ptr(packed, cols, blocks))
        q8_hc_down_compact_tail(tail, a, blocks, lanes, out);
    else
        q8_hc_down_tail(packed + (q8_hc_down_cols / q8_panel_n) * blocks, a, blocks, lanes, out);
}

// out_tail points to the beginning of the tail, and each worker owns one slot.
inline void q8_hc_down_tail_col_worker(int col_idx, const Q8PanelV2 *packed, const ActivationBlock *a,
                                       int cols, float *out_tail) {
    constexpr int blocks = q8_hc_down_blocks;
    if (col_idx < 0 || col_idx >= cols - q8_hc_down_cols) return;
    if (const auto *tail = q8_hc_down_compact_tail_ptr(packed, cols, blocks)) {
        q8_hc_down_compact_group<1>(tail + col_idx * blocks * q8_block_bytes, a, blocks, out_tail + col_idx);
    } else {
        q8_hc_down_tail_range(packed + (q8_hc_down_cols / q8_panel_n) * blocks, a,
                               blocks, col_idx, col_idx + 1, out_tail);
    }
}

inline void q8_hc_down_packed_tail(const Q8PanelV2 *packed, const ActivationBlock *a, int cols, float *out) {
    q8_hc_down_tail_host(packed, a, cols, out);
}



template<class Store, class Prepare = std::nullptr_t>
inline void q8_matmul_impl(const std::uint8_t *canonical, const Q8PanelV2 *packed, std::int64_t stride,
                           const ActivationBlock *a, std::int64_t rows, std::int64_t cols, std::int64_t blocks,
                           float *dense, Store store, Prepare prepare = nullptr) {
    using Index = std::int64_t;
    ActivationReady ready(prepare);
    const Index tiles = (cols + q8_panel_n - 1) / q8_panel_n;
    const auto host = [&](Index tile) {
        const Index col = tile * q8_panel_n, lanes = std::min<Index>(q8_panel_n, cols - col);
        const Q8PanelV2 *b;
        if (packed) {
            b = packed + tile * blocks;
        } else {
            thread_local Scratch<Q8PanelV2> scratch;
            auto panel = scratch.get(blocks);
            for (Index k = 0; k < blocks; ++k) pack_q8(panel[k], canonical + col * stride + k * 34, stride, lanes);
            b = panel.data();
        }
        for (Index r = 0; r < rows; ++r) {
            float result[q8_panel_n];
            if (blocks == 256 && cols > 256 && cols < 288 && col == 256)
                q8_hc_down_tail(b, a + r * blocks, blocks, lanes, result);
            else
                q8_dot(b, a + r * blocks, blocks, result);
            if (dense) std::copy_n(result, lanes, dense + r * cols + col);
            else for (Index n = 0; n < lanes; ++n) store(r, col + n, result[n]);
        }
    };


    ready.run();
    schedule::parallel_combined(0, tiles, host);
}

template<class Store, class Prepare = std::nullptr_t>
inline void q8_matmul(const std::uint8_t *canonical, const Q8PanelV2 *packed, std::int64_t stride,
                      const ActivationBlock *a, std::int64_t rows, std::int64_t cols, std::int64_t blocks,
                      float *dense, Store store, Prepare prepare = nullptr) {
    using Index = std::int64_t;
    if (rows > 1 && rows < 32 && dense) {
        ActivationReady ready(prepare);
        ready.run();
        for (Index row = 0; row < rows; ++row)
            q8_matmul_impl(canonical, packed, stride, a + row * blocks, 1, cols, blocks,
                           dense + row * cols, store);
        return;
    }
    q8_matmul_impl(canonical, packed, stride, a, rows, cols, blocks, dense, store, std::move(prepare));
}

// q8_0_rne_f32 uses an FP32 scale and rounds each scaled value to nearest even.
inline void q8_quantize_f32_block(const float *x, ActivationBlock &out) {
    constexpr int count = 32;
    out.sum = 0;
    float peak = 0;
    for (int j = 0; j < count; ++j) peak = std::max(peak, std::abs(x[j]));
    out.scale = peak / 127;
    const float inv = out.scale ? 1 / out.scale : 0;
    for (int j = 0; j < count; ++j) out.qs[j] = static_cast<std::int8_t>(std::nearbyint(x[j] * inv));
}

inline void q8_matmul_f32_a100_quant(const Q8PanelV2 *packed, const float *x, std::int64_t cols,
                                    std::int64_t blocks, float *dense) {
    if (cols <= 0 || blocks <= 0) return;
    using Index = std::int64_t;
    alignas(64) ActivationBlock local[128];
    thread_local Scratch<ActivationBlock> storage;
    auto *worker = schedule::team();
    auto *a = worker ? worker->shared_scratch<ActivationBlock>(blocks, 1).data()
                     : blocks <= Index(std::size(local)) ? local : storage.get(blocks).data();
    const auto quantize = [&](Index first, Index end) {
        for (Index k = first; k < end; ++k) q8_quantize_f32_block(x + k * 32, a[k]);
    };
    if (worker) worker->run_parallel(blocks, quantize);
    else quantize(0, blocks);
    q8_matmul(nullptr, packed, 0, a, 1, cols, blocks, dense, [](auto, auto, auto) {});
}
} // namespace ftt::kernels::strided
