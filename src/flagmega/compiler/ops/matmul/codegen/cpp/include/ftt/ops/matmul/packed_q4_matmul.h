/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/matmul/packed_q8_matmul.h>
#include <cstring>
#include <vector>

namespace ftt::kernels::strided {
inline constexpr int q4_tile_m = 8;


inline void q4_dot(const Q4PanelV2 *panels, const ActivationBlock *a, std::int64_t blocks, float *out) {
    if (const auto *policy = schedule::active; policy && policy->panel_q4 &&
        policy->panel_q4(panels, a, blocks, out)) return;
    std::fill_n(out, q4_panel_n, 0.f);
    for (std::int64_t k = 0; k < blocks; ++k) {
        const auto &p = panels[k];
        for (int g = 0; g < 8; ++g) {
            const auto &x = a[k * 8 + g];
            for (int n = 0; n < q4_panel_n; ++n) {
                int dot = 0;
                for (int j = 0; j < 16; ++j) {
                    const auto bits = p.qs[g][n][j];
                    dot += x.qs[2 * j] * (bits & 15) + x.qs[2 * j + 1] * (bits >> 4);
                }
                out[n] += x.scale * (dot * (float(p.d[n]) * p.scale[g][n])
                                  - x.sum * (float(p.dmin[n]) * p.min[g][n]));
            }
        }
    }
}


struct Q4Bank {
    const std::uint8_t *canonical;
    const Q4PanelV2 *packed;
    std::int64_t expert_stride, row_stride;
};

namespace routed_q4 {
inline constexpr int routes = 8, inner = 512, columns = 2048;
inline constexpr int down_blocks = inner / 256, down_tiles = columns / q4_panel_n;
inline constexpr int tiles_per_worker = down_tiles / routes;

inline const Q4PanelV2 *panel(const Q4Bank &bank, std::int64_t expert, std::int64_t tile,
                              std::int64_t tiles, std::int64_t blocks, int lanes,
                              Q4PanelV2 *scratch) {
    if (bank.packed) return bank.packed + (expert * tiles + tile) * blocks;
    const auto *raw = bank.canonical + expert * bank.expert_stride + tile * q4_panel_n * bank.row_stride;
    for (std::int64_t b = 0; b < blocks; ++b) pack_q4(scratch[b], raw + b * 144, bank.row_stride, lanes);
    return scratch;
}

inline void add(float *out, const float *source, float weight, int count) {
    for (int i = 0; i < count; ++i) {
        const float product = source[i] * weight;
        out[i] += product;
    }
}

inline void quantize_rne_hp_block(const float *x, ActivationBlock *out) {
    float scales[8], mean = 0.f;
    const auto store_scales = [&] {
        const float average = mean / 8;
        const float inverse_mean = average ? 1 / average : 0;
        const float rounded_mean = static_cast<_Float16>(average);
        for (int g = 0; g < 8; ++g)
            out[g].scale = float(static_cast<_Float16>(scales[g] * inverse_mean)) * rounded_mean;
    };
    for (int g = 0; g < 8; ++g) {
        const auto *source = x + g * 32;
        float peak = 0.f;
        for (int k = 0; k < 32; ++k) peak = std::max(peak, std::abs(source[k]));
        scales[g] = peak / 127;
        mean += scales[g];
    }
    store_scales();
    for (int g = 0; g < 8; ++g) {
        auto &a = out[g];
        const float inverse = scales[g] ? 1 / scales[g] : 0;
        a.sum = 0;
        const auto *source = x + g * 32;
        for (int k = 0; k < 32; ++k) {
            const int q = int(std::nearbyint(source[k] * inverse));
            a.qs[k] = static_cast<std::int8_t>(q);
            a.sum += q;
        }
    }
}
} // namespace routed_q4

// Decode contract: eight routing slots, K=512 and N=2048. Each activation
// row belongs to a slot, including when more than one slot names an expert.
inline void q4_down_colmajor_tcm(const Q4Bank &bank, const ActivationBlock *activation,
                                 ftt::span<const std::int64_t, 8> experts,
                                 ftt::span<const float, 8> route_weight, float *out) {
    using namespace routed_q4;
    struct alignas(64) Workspace {
        Q4PanelV2 weights[tiles_per_worker * down_blocks];
        ActivationBlock a[down_blocks * 8];
        float sum[tiles_per_worker * q4_panel_n];
    };
    static_assert(sizeof(Workspace::weights) == 75776);
    const auto run = [&](int worker, Workspace &scratch) {
        const int first_tile = worker * tiles_per_worker;
        std::fill(std::begin(scratch.sum), std::end(scratch.sum), 0.f);
        for (int slot = 0; slot < routes; ++slot) {
            const auto *a = activation + slot * down_blocks * 8;
            const auto expert = experts[slot];
            for (int t = 0; t < tiles_per_worker; ++t) {
                const auto *w = panel(bank, expert, first_tile + t, down_tiles, down_blocks,
                                      q4_panel_n, scratch.weights);
                float dot[q4_panel_n];
                q4_dot(w, a, down_blocks, dot);
                add(scratch.sum + t * q4_panel_n, dot, route_weight[slot], q4_panel_n);
            }
        }
        std::copy_n(scratch.sum, tiles_per_worker * q4_panel_n, out + first_tile * q4_panel_n);
    };
    const auto host = [&](int worker) {
        thread_local Workspace scratch;
        run(worker, scratch);
    };
    schedule::parallel_combined(0, routes, host);
}

inline void q4_scalar_gate_activation(const float *gate, const float *up, float *out) {
    for (int n = 0; n < q4_panel_n; ++n) out[n] = elementwise_value<elementwise_op::silu_accurate>(gate[n]) * up[n];
}

template<class GateActivation>
inline void q4_activate_gate(GateActivation &activate, const float *g, const float *u, float *out, int count) {
    if constexpr (std::is_invocable_v<GateActivation &, const float *, const float *, float *, int>) {
        activate(g, u, out, count);
    } else {
        for (int i = 0; i < count; i += q4_panel_n)
            activate(g + i, u + i, out + i);
    }
}


using Q4Panel = Q4PanelV2;

namespace routed_q4 {
inline constexpr int gate_batch = 4;
inline constexpr int wide_gate_batch = 8;
struct alignas(64) ExpertWorkspace {
    float hidden[inner];
    ActivationBlock quantized[down_blocks * 8];
    float g[wide_gate_batch * q4_panel_n], u[wide_gate_batch * q4_panel_n];
};

inline void quantize_expert_hidden(ExpertWorkspace &scratch) {
    for (int block = 0; block < down_blocks; ++block)
        quantize_rne_hp_block(scratch.hidden + block * 256, scratch.quantized + block * 8);
}

template<class GateActivation>
inline void expert_host(const Q4Bank &gate, const Q4Bank &up, const Q4Bank &down,
                        const ActivationBlock *activation, std::int64_t gate_blocks,
                        std::int64_t expert, float *result, GateActivation &activate_gate) {
    constexpr int gate_tiles = inner / q4_panel_n;
    thread_local ExpertWorkspace scratch;
    thread_local Scratch<Q4PanelV2> storage;
    auto *weights = gate.packed && up.packed && down.packed
        ? nullptr : storage.get(std::max<std::int64_t>(2 * gate_blocks, down_blocks)).data();
    for (int t = 0; t < gate_tiles; t += gate_batch) {
        for (int i = 0; i < gate_batch; ++i) {
            const auto *g = panel(gate, expert, t + i, gate_tiles, gate_blocks, q4_panel_n, weights);
            const auto *u = panel(up, expert, t + i, gate_tiles, gate_blocks, q4_panel_n,
                                  up.packed ? nullptr : weights + gate_blocks);
            q4_dot(g, activation, gate_blocks, scratch.g + i * q4_panel_n);
            q4_dot(u, activation, gate_blocks, scratch.u + i * q4_panel_n);
        }
        q4_activate_gate(activate_gate, scratch.g, scratch.u, scratch.hidden + t * q4_panel_n,
                         gate_batch * q4_panel_n);
    }
    quantize_expert_hidden(scratch);
    for (int t = 0; t < down_tiles; ++t) {
        const auto *w = panel(down, expert, t, down_tiles, down_blocks, q4_panel_n, weights);
        q4_dot(w, scratch.quantized, down_blocks, result + t * q4_panel_n);
    }
}

} // namespace routed_q4


template<class GateActivation = decltype(&q4_scalar_gate_activation), class Prepare = std::nullptr_t>
inline void q4_routed_moe_decode(const Q4Bank &gate, const Q4Bank &up, const Q4Bank &down,
                                 const ActivationBlock *activation, std::int64_t gate_blocks,
                                 ftt::span<const std::int64_t, 8> experts,
                                 ftt::span<const float, 8> route_weight, float *out,
                                 GateActivation activate_gate = q4_scalar_gate_activation, Prepare prepare = nullptr) {
    using namespace routed_q4;
    ActivationReady ready(prepare);
    if (gate_blocks <= 0) ftt::detail::host_error<std::invalid_argument>("Q4 gate/up requires complete input blocks");
    thread_local Scratch<float> partial_storage;
    auto *worker = schedule::team();
    const auto partial = worker ? worker->shared_scratch<float>(routes * columns, 1)
                                : partial_storage.get(routes * columns);
    const auto host = [&](int slot) {
        expert_host(gate, up, down, activation, gate_blocks, experts[slot],
                    partial.data() + slot * columns, activate_gate);
    };
    const auto reduce = [&](int id) {
        constexpr int count = columns / routes;
        const int col = id * count;
        std::fill_n(out + col, count, 0.f);
        for (int slot = 0; slot < routes; ++slot)
            add(out + col, partial.data() + slot * columns + col, route_weight[slot], count);
    };
    ready.run();
    schedule::parallel_combined(0, routes, host);
    schedule::parallel_combined(0, routes, reduce);
}

template<int Banks, class Count, class Row, class Store>
inline void q4_project_impl(const std::array<Q4Bank, Banks> &banks, const ActivationBlock *a,
                       std::int64_t blocks, std::int64_t cols, std::int64_t tokens,
                       ftt::span<const std::int64_t> experts, Count count, Row row, Store store) {
    using Index = std::int64_t;
    const Index tiles = (cols + q4_panel_n - 1) / q4_panel_n;
    const Index tasks = experts.size() * tiles;
    if (!tasks || !blocks) return;
    const auto panel = [&](int bank, Index expert, Index tile, ftt::span<Q4PanelV2> scratch) {
        const Index lanes = std::min<Index>(q4_panel_n, cols - tile * q4_panel_n);
        return routed_q4::panel(banks[bank], expert, tile, tiles, blocks, lanes, scratch.data());
    };

    const auto gemv = [&](Index task, [[maybe_unused]] bool ime2) {
        const Index expert = experts[task / tiles], tile = task % tiles, col = tile * q4_panel_n;
        const Index lanes = std::min<Index>(q4_panel_n, cols - col);
        const Q4PanelV2 *weights[Banks];
        for (int i = 0; i < Banks; ++i) {
            thread_local Scratch<Q4PanelV2> memory[Banks];
            weights[i] = panel(i, expert, tile, memory[i].get(banks[i].packed ? 0 : blocks));
        }
        for (Index r = 0; r < Index(count(expert)); ++r) {
            const auto *activation = a + row(expert, r) * blocks * 8;
            alignas(64) float result[Banks][q4_panel_n];
            {
                for (int i = 0; i < Banks; ++i) q4_dot(weights[i], activation, blocks, result[i]);
            }
            if constexpr (Banks == 2) store(expert, r, col, lanes, result[0], result[1]);
            else store(expert, r, col, lanes, result[0], nullptr);
        }
    };

    (void)tokens;
    schedule::parallel_combined(0, tasks, [&](Index task) { gemv(task, schedule::on_accelerator()); });
}

template<int Banks, class Count, class Row, class Store>
inline void q4_project(const std::array<Q4Bank, Banks> &banks, const ActivationBlock *a,
                       std::int64_t blocks, std::int64_t cols, std::int64_t tokens,
                       ftt::span<const std::int64_t> experts, Count count, Row row, Store store) {
    using Index = std::int64_t;
    if (tokens <= 1 || tokens >= 32 || experts.empty())
        return q4_project_impl<Banks>(banks, a, blocks, cols, tokens, experts, count, row, store);

    // Gate/up and dense projections index activations by token. Down indexes
    // by route, with a fixed number of consecutive routes per token.
    Index activation_rows = 0;
    for (const Index expert : experts) {
        const Index size = count(expert);
        if (size) activation_rows = std::max(activation_rows, row(expert, size - 1) + 1);
    }
    const Index rows_per_token = activation_rows / tokens;
    std::vector<Index> active;
    active.reserve(experts.size());
    struct Range { Index first = 0, end = 0; };
    const Index max_expert = *std::max_element(experts.begin(), experts.end());
    std::vector<Range> ranges(max_expert + 1);
    for (Index token = 0; token < tokens; ++token) {
        const Index row_end = (token + 1) * rows_per_token;
        active.clear();
        for (const Index expert : experts) {
            auto &range = ranges[expert];
            range.first = range.end;
            while (range.end < Index(count(expert)) && row(expert, range.end) < row_end) ++range.end;
            if (range.first != range.end) active.push_back(expert);
        }
        q4_project_impl<Banks>(banks, a, blocks, cols, 1, {active.data(), active.size()},
            [&](Index expert) { return ranges[expert].end - ranges[expert].first; },
            [&](Index expert, Index r) { return row(expert, ranges[expert].first + r); },
            [&](Index expert, Index r, Index col, Index lanes, const float *g, const float *u) {
                store(expert, ranges[expert].first + r, col, lanes, g, u);
            });
    }
}
} // namespace ftt::kernels::strided
