// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#if defined(__riscv_vector) && defined(__riscv_zvfh)
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
// The transposed basis keeps all dot products for a state row in vector lanes.
template <size_t lanes, size_t tile_rows>
[[gnu::always_inline]] inline void project_delta_tile(
    const DeltaState * state, const _Float16 (*basis)[lanes], float (&projected)[lanes][tile_rows]) {
    constexpr int width = 128;
    const auto zero = [] {
        if constexpr (lanes > 8) { return __riscv_vfmv_v_f_f32m4(0.f, lanes); }
        else { return __riscv_vfmv_v_f_f32m2(0.f, lanes); }
    }();
    auto a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    auto a4 = zero, a5 = zero, a6 = zero, a7 = zero;
    #pragma GCC unroll 2
    for (int k = 0; k < width; ++k) {
        const auto b = [&] {
            if constexpr (lanes > 8) { return __riscv_vle16_v_f16m2(basis[k], lanes); }
            else { return __riscv_vle16_v_f16m1(basis[k], lanes); }
        }();
        a0 = __riscv_vfwmacc(a0, state[k], b, lanes);
        a1 = __riscv_vfwmacc(a1, state[width + k], b, lanes);
        a2 = __riscv_vfwmacc(a2, state[2 * width + k], b, lanes);
        a3 = __riscv_vfwmacc(a3, state[3 * width + k], b, lanes);
        if constexpr (tile_rows == 8) {
            a4 = __riscv_vfwmacc(a4, state[4 * width + k], b, lanes);
            a5 = __riscv_vfwmacc(a5, state[5 * width + k], b, lanes);
            a6 = __riscv_vfwmacc(a6, state[6 * width + k], b, lanes);
            a7 = __riscv_vfwmacc(a7, state[7 * width + k], b, lanes);
        }
    }
    const auto store = [&](size_t r, auto sum) __attribute__((always_inline)) {
        __riscv_vsse32(&projected[0][r], sizeof(projected[0]), sum, lanes);
    };
    store(0, a0); store(1, a1); store(2, a2); store(3, a3);
    if constexpr (tile_rows == 8) {
        store(4, a4); store(5, a5); store(6, a6); store(7, a7);
    }
}

template <size_t lanes>
inline void transpose_delta_basis(_Float16 (*basis)[lanes], size_t t, const float * values) {
    constexpr size_t vl = 16;
    for (size_t k = 0; k < 128; k += vl) {
        const auto v = __riscv_vle32_v_f32m4(values + k, vl);
        __riscv_vsse16_v_f16m2(&basis[k][t], lanes * sizeof(_Float16),
                               __riscv_vfncvt_f_f_w_f16m2(v, vl), vl);
    }
}

inline void prefetch_delta_tile(const DeltaState * state) {
    for (int line = 0; line < 8; ++line) { __builtin_prefetch(state + 32 * line, 0, 1); }
}

template <int N, size_t tile_rows, bool produce_output>
[[gnu::noinline]] inline void project_delta_128(
    const DeltaState * previous, DeltaState * next, const float * keys, const GatedDeltaStep * steps, int rows,
    const float (&prefix)[N], const float (&recall)[N][N], const float (&project)[N][N],
    const float (&relative)[N], float cumulative) {
    constexpr int width = 128;
    constexpr size_t lanes = produce_output ? 2 * N : N;
    alignas(64) _Float16 basis[width][lanes];
    for (int t = 0; t < N; ++t) {
        transpose_delta_basis(basis, t, keys + t * width);
        if constexpr (produce_output) { transpose_delta_basis(basis, N + t, steps[t].query); }
    }
    for (int row = 0; row < rows; row += tile_rows) {
        const auto * state = previous + row * width;
        if (row + int(tile_rows) < rows) { prefetch_delta_tile(state + tile_rows * width); }
        alignas(64) float projected[lanes][tile_rows];
        project_delta_tile(state, basis, projected);
        alignas(64) float delta[N][tile_rows];
        for (size_t r = 0; r < tile_rows; r += 4) {
            for (int t = 0; t < N; ++t) {
                const auto & step = steps[t];
                auto recalled = __riscv_vfmul_vf_f32m1(
                    __riscv_vle32_v_f32m1(projected[t] + r, 4), prefix[t], 4);
                auto out = __riscv_vfmv_v_f_f32m1(0.f, 4);
                if constexpr (produce_output) {
                    out = __riscv_vfmul_vf_f32m1(
                        __riscv_vle32_v_f32m1(projected[N + t] + r, 4), prefix[t], 4);
                }
                for (int j = 0; j < t; ++j) {
                    const auto update = __riscv_vle32_v_f32m1(delta[j] + r, 4);
                    recalled = __riscv_vfmacc_vf_f32m1(recalled, recall[t][j], update, 4);
                    if constexpr (produce_output) {
                        out = __riscv_vfmacc_vf_f32m1(out, project[t][j], update, 4);
                    }
                }
                const auto value = __riscv_vle32_v_f32m1(step.value + row + r, 4);
                const auto update = __riscv_vfmul_vf_f32m1(
                    __riscv_vfsub_vv_f32m1(value, recalled, 4), step.beta, 4);
                __riscv_vse32_v_f32m1(delta[t] + r, update, 4);
                if constexpr (produce_output) {
                    out = __riscv_vfmacc_vf_f32m1(out, step.dot_qk, update, 4);
                    __riscv_vse32_v_f32m1(step.output + row + r,
                                          __riscv_vfmul_vf_f32m1(out, step.query_scale, 4), 4);
                }
            }
        }
        if constexpr (!produce_output) {
            constexpr size_t vl = 16;
            for (size_t r = 0; r < tile_rows; ++r) {
                float updates[N];
                for (int t = 0; t < N; ++t) { updates[t] = delta[t][r] * relative[t]; }
                auto * dest = next + (row + r) * width;
                for (int k = 0; k < width; k += vl) {
                    const auto old = __riscv_vle16_v_f16m2(state + r * width + k, vl);
                    auto value = __riscv_vfmul_vf_f32m4(__riscv_vfwcvt_f_f_v_f32m4(old, vl), cumulative, vl);
                    for (int t = 0; t < N; ++t) {
                        const auto key = __riscv_vle32_v_f32m4(keys + t * width + k, vl);
                        value = __riscv_vfmacc_vf_f32m4(value, updates[t], key, vl);
                    }
                    __riscv_vse16_v_f16m2(dest + k, __riscv_vfncvt_f_f_w_f16m2(value, vl), vl);
                }
            }
        }
    }
}

// Project pairs of FP16 state rows against the keys and queries.
template <int N>
[[gnu::noinline]] inline void project_delta_readonly_128(
    const DeltaState * previous, const float * keys, const GatedDeltaStep * steps, int rows,
    const float (&prefix)[N], const float (&recall)[N][N], const float (&project)[N][N]) {
    constexpr int width = 128;
    constexpr size_t lanes = 2 * N;
    constexpr bool four_basis = N == 3 || N == 6;
    constexpr size_t strip = four_basis ? 8 : 16;
    constexpr size_t basis_step = four_basis ? 4 : 2;
    constexpr size_t tile_rows = 4;
    alignas(64) _Float16 basis[lanes][width];
    for (int t = 0; t < N; ++t) {
        constexpr size_t vl = 16;
        for (int k = 0; k < width; k += vl) {
            const auto key = __riscv_vle32_v_f32m4(keys + t * width + k, vl);
            const auto query = __riscv_vle32_v_f32m4(steps[t].query + k, vl);
            __riscv_vse16_v_f16m2(basis[t] + k, __riscv_vfncvt_f_f_w_f16m2(key, vl), vl);
            __riscv_vse16_v_f16m2(basis[N + t] + k, __riscv_vfncvt_f_f_w_f16m2(query, vl), vl);
        }
    }
    const auto load = [](const _Float16 * data) __attribute__((always_inline)) {
        if constexpr (four_basis) { return __riscv_vle16_v_f16m1(data, strip); }
        else { return __riscv_vle16_v_f16m2(data, strip); }
    };
    const auto zero = []() __attribute__((always_inline)) {
        if constexpr (four_basis) { return __riscv_vfmv_v_f_f32m2(0.0f, strip); }
        else { return __riscv_vfmv_v_f_f32m4(0.0f, strip); }
    };
    const auto sum = [](auto value) __attribute__((always_inline)) {
        if constexpr (four_basis) {
            const auto seed = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(value, seed, strip));
        } else {
            return sum_f32m4<true>(value, strip);
        }
    };
    for (int row = 0; row < rows; row += tile_rows) {
        const auto * state = previous + row * width;
        if (row + int(tile_rows) < rows) { __builtin_prefetch(state + tile_rows * width, 0, 1); }
        alignas(64) float projected[lanes][tile_rows];
        for (unsigned r = 0; r < tile_rows; r += 2) {
            const auto * x = state + r * width;
            const auto * y = x + width;
            for (unsigned t = 0; t < lanes; t += basis_step) {
                auto x0 = zero();
                auto x1 = x0, x2 = x0, x3 = x0, y0 = x0, y1 = x0, y2 = x0, y3 = x0;
                // Shorter strips leave room for four projections per state load.
                const bool full = four_basis && t + 3 < lanes;
                for (int k = 0; k < width; k += strip) {
                    const auto v0 = load(x + k), v1 = load(y + k);
                    const auto a = load(basis[t] + k), b = load(basis[t + 1] + k);
                    x0 = __riscv_vfwmacc(x0, v0, a, strip);
                    y0 = __riscv_vfwmacc(y0, v1, a, strip);
                    x1 = __riscv_vfwmacc(x1, v0, b, strip);
                    y1 = __riscv_vfwmacc(y1, v1, b, strip);
                    if (full) {
                        const auto c = load(basis[t + 2] + k), d = load(basis[t + 3] + k);
                        x2 = __riscv_vfwmacc(x2, v0, c, strip);
                        y2 = __riscv_vfwmacc(y2, v1, c, strip);
                        x3 = __riscv_vfwmacc(x3, v0, d, strip);
                        y3 = __riscv_vfwmacc(y3, v1, d, strip);
                    }
                }
                projected[t][r] = sum(x0);
                projected[t][r + 1] = sum(y0);
                projected[t + 1][r] = sum(x1);
                projected[t + 1][r + 1] = sum(y1);
                if (full) {
                    projected[t + 2][r] = sum(x2);
                    projected[t + 2][r + 1] = sum(y2);
                    projected[t + 3][r] = sum(x3);
                    projected[t + 3][r + 1] = sum(y3);
                }
            }
        }
        alignas(64) float delta[N][tile_rows];
        for (int t = 0; t < N; ++t) {
            const auto & step = steps[t];
            auto recalled = __riscv_vfmul_vf_f32m1(
                __riscv_vle32_v_f32m1(projected[t], tile_rows), prefix[t], tile_rows);
            auto out = __riscv_vfmul_vf_f32m1(
                __riscv_vle32_v_f32m1(projected[N + t], tile_rows), prefix[t], tile_rows);
            for (int j = 0; j < t; ++j) {
                const auto update = __riscv_vle32_v_f32m1(delta[j], tile_rows);
                recalled = __riscv_vfmacc_vf_f32m1(recalled, recall[t][j], update, tile_rows);
                out = __riscv_vfmacc_vf_f32m1(out, project[t][j], update, tile_rows);
            }
            const auto value = __riscv_vle32_v_f32m1(step.value + row, tile_rows);
            const auto update = __riscv_vfmul_vf_f32m1(
                __riscv_vfsub_vv_f32m1(value, recalled, tile_rows), step.beta, tile_rows);
            __riscv_vse32_v_f32m1(delta[t], update, tile_rows);
            out = __riscv_vfmacc_vf_f32m1(out, step.dot_qk, update, tile_rows);
            __riscv_vse32_v_f32m1(step.output + row, __riscv_vfmul_vf_f32m1(out, step.query_scale, tile_rows), tile_rows);
        }
    }
}

// Use named RVV accumulators because vector types cannot be stored in arrays.
template <int N, bool produce_output>
[[gnu::noinline]] inline void update_delta_rows_fast_128(
    const DeltaState * previous, DeltaState * next, const float * keys, const GatedDeltaStep * steps, int rows) {
    static_assert(N >= 1 && N <= 8);
    constexpr int width = 128;
    constexpr size_t update_vl = 16;
    float prefix[N], relative[N], recall[N][N], project[N][N];
    const auto dot = [](const float * x, const float * y) {
        constexpr int dot_width = 128;
        constexpr size_t dot_vl = 16;
        auto sum = __riscv_vfmv_v_f_f32m4(0.f, dot_vl);
        #pragma GCC unroll 2
        for (int k = 0; k < dot_width; k += dot_vl) {
            sum = __riscv_vfmacc_vv_f32m4(sum, __riscv_vle32_v_f32m4(x + k, dot_vl),
                                         __riscv_vle32_v_f32m4(y + k, dot_vl), dot_vl);
        }
        return sum_f32m4<true>(sum, dot_vl);
    };
    float cumulative = 1.f;
    for (int t = 0; t < N; ++t) {
        cumulative *= steps[t].decay;
        prefix[t] = cumulative;
        for (int j = 0; j < t; ++j) {
            relative[j] *= steps[t].decay;
            recall[t][j] = relative[j] * dot(keys + t * width, keys + j * width);
            if constexpr (produce_output) {
                project[t][j] = relative[j] * dot(steps[t].query, keys + j * width);
            }
        }
        relative[t] = 1.f;
    }

    if constexpr (!produce_output) {
        if (!next) { return; }
    }
    if constexpr (N > 1) {
        if constexpr (produce_output) {
            if (!next && rows % 4 == 0) {
                return project_delta_readonly_128<N>(previous, keys, steps, rows, prefix, recall, project);
            }
        } else if (N >= 5 && rows % 4 == 0) {
            constexpr size_t lanes = N;
            if constexpr (lanes <= 8) {
                if (rows % 8 == 0) {
                    return project_delta_128<N, 8, produce_output>(
                        previous, next, keys, steps, rows, prefix, recall, project, relative, cumulative);
                }
            }
            return project_delta_128<N, 4, produce_output>(
                previous, next, keys, steps, rows, prefix, recall, project, relative, cumulative);
        }
    }

    const auto process_rows = [&](auto pair, int row) __attribute__((always_inline)) {
        constexpr bool two_rows = decltype(pair)::value;
        const auto * source = previous + row * width;
        if (row + 2 < rows) {
            __builtin_prefetch(previous + (row + 2) * width, 0, 1);
            __builtin_prefetch(previous + (row + 2) * width + 64, 0, 1);
            if (next && next != previous) { __builtin_prefetch(next + (row + 2) * width, 1, 0); }
        }
        const auto state_strip = [](const DeltaState * values) __attribute__((always_inline)) {
            constexpr size_t strip_vl = 16;
            return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(values, strip_vl), strip_vl);
        };
        // Two consecutive projections share each pair of state strips. Keeping
        // four e32m4 sums live leaves room for the state and basis vectors.
        const auto project_rows = [&](auto panel, const float * first, const float * second,
                                      float * lo, float * hi) __attribute__((always_inline)) {
            constexpr bool two_tokens = decltype(panel)::value;
            auto lo0 = __riscv_vfmv_v_f_f32m4(0.0f, update_vl);
            auto hi0 = lo0, lo1 = lo0, hi1 = lo0;
            for (int k = 0; k < width; k += update_vl) {
                const auto x = state_strip(source + k);
                auto y = __riscv_vundefined_f32m4();
                if constexpr (two_rows) { y = state_strip(source + width + k); }
                const auto w0 = __riscv_vle32_v_f32m4(first + k, update_vl);
                lo0 = __riscv_vfmacc_vv_f32m4(lo0, x, w0, update_vl);
                if constexpr (two_rows) { hi0 = __riscv_vfmacc_vv_f32m4(hi0, y, w0, update_vl); }
                if constexpr (two_tokens) {
                    const auto w1 = __riscv_vle32_v_f32m4(second + k, update_vl);
                    lo1 = __riscv_vfmacc_vv_f32m4(lo1, x, w1, update_vl);
                    if constexpr (two_rows) { hi1 = __riscv_vfmacc_vv_f32m4(hi1, y, w1, update_vl); }
                }
            }
            lo[0] = sum_f32m4<true>(lo0, update_vl);
            if constexpr (two_rows) { hi[0] = sum_f32m4<true>(hi0, update_vl); }
            if constexpr (two_tokens) {
                lo[1] = sum_f32m4<true>(lo1, update_vl);
                if constexpr (two_rows) { hi[1] = sum_f32m4<true>(hi1, update_vl); }
            }
        };
        float lo[N], hi[N], delta[N], second_delta[N];
        for (int t = 0; t + 1 < N; t += 2) {
            project_rows(std::true_type{}, keys + t * width, keys + (t + 1) * width, lo + t, hi + t);
        }
        if constexpr (N % 2) {
            project_rows(std::false_type{}, keys + (N - 1) * width, nullptr, lo + N - 1, hi + N - 1);
        }
        const auto update = [&](int t, int v, float state, float * deltas) __attribute__((always_inline)) {
            float recalled = prefix[t] * state;
            for (int j = 0; j < t; ++j) { recalled = std::fma(deltas[j], recall[t][j], recalled); }
            deltas[t] = (steps[t].value[v] - recalled) * steps[t].beta;
        };
        for (int t = 0; t < N; ++t) {
            update(t, row, lo[t], delta);
            if constexpr (two_rows) { update(t, row + 1, hi[t], second_delta); }
        }
        if constexpr (produce_output) {
            for (int t = 0; t + 1 < N; t += 2) {
                project_rows(std::true_type{}, steps[t].query, steps[t + 1].query, lo + t, hi + t);
            }
            if constexpr (N % 2) {
                project_rows(std::false_type{}, steps[N - 1].query, nullptr, lo + N - 1, hi + N - 1);
            }
            const auto output = [&](int t, int v, float state, const float * deltas) __attribute__((always_inline)) {
                float out = prefix[t] * state;
                for (int j = 0; j < t; ++j) { out = std::fma(deltas[j], project[t][j], out); }
                steps[t].output[v] = std::fma(deltas[t], steps[t].dot_qk, out) * steps[t].query_scale;
            };
            for (int t = 0; t < N; ++t) {
                output(t, row, lo[t], delta);
                if constexpr (two_rows) { output(t, row + 1, hi[t], second_delta); }
            }
        }
        if (next) {
            for (int t = 0; t < N; ++t) {
                delta[t] *= relative[t];
                if constexpr (two_rows) { second_delta[t] *= relative[t]; }
            }
            DeltaState * dest = next + row * width;
            #pragma GCC unroll 2
            for (int k = 0; k < width; k += update_vl) {
                auto x = __riscv_vfmul_vf_f32m4(__riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(source + k, update_vl), update_vl), cumulative, update_vl);
                auto second = __riscv_vundefined_f32m4();
                if constexpr (two_rows) {
                    second = __riscv_vfmul_vf_f32m4(__riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(source + width + k, update_vl), update_vl),
                                                  cumulative, update_vl);
                }
                #pragma GCC unroll 6
                for (int t = 0; t < N; ++t) {
                    const auto key = __riscv_vle32_v_f32m4(keys + t * width + k, update_vl);
                    x = __riscv_vfmacc_vf_f32m4(x, delta[t], key, update_vl);
                    if constexpr (two_rows) { second = __riscv_vfmacc_vf_f32m4(second, second_delta[t], key, update_vl); }
                }
                __riscv_vse16_v_f16m2(dest + k, __riscv_vfncvt_f_f_w_f16m2(x, update_vl), update_vl);
                if constexpr (two_rows) { __riscv_vse16_v_f16m2(dest + width + k, __riscv_vfncvt_f_f_w_f16m2(second, update_vl), update_vl); }
            }
        }
    };
    int row = 0;
    for (; row + 1 < rows; row += 2) { process_rows(std::true_type{}, row); }
    if (row < rows) { process_rows(std::false_type{}, row); }
}

#endif
#endif
