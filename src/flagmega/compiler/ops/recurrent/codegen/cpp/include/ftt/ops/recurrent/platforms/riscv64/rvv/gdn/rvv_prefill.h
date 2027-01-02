// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#if defined(__riscv_vector) && defined(__riscv_zvfh)
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
// Project the incoming FP16 row once per key/query, then apply the triangular
// corrections in token order. Write each state strip once, with all token
// updates accumulated in registers.
template <int max_tokens, bool produce_output>
[[gnu::noinline]] inline void update_delta_rows_fast(
    const DeltaState * previous, DeltaState * next, const float * keys, const GatedDeltaStep * steps,
    int count, int width, int rows) {
    if constexpr (max_tokens == 1 || max_tokens == 8) {
        if (width == 128 && __riscv_vsetvlmax_e32m1() == 4) {
            if constexpr (max_tokens == 1) {
                return update_delta_rows_fast_128<1, produce_output>(previous, next, keys, steps, rows);
            }
            switch (count) {
            case 2: return update_delta_rows_fast_128<2, produce_output>(previous, next, keys, steps, rows);
            case 3: return update_delta_rows_fast_128<3, produce_output>(previous, next, keys, steps, rows);
            case 4: return update_delta_rows_fast_128<4, produce_output>(previous, next, keys, steps, rows);
            case 5: return update_delta_rows_fast_128<5, produce_output>(previous, next, keys, steps, rows);
            case 6: return update_delta_rows_fast_128<6, produce_output>(previous, next, keys, steps, rows);
            case 7: return update_delta_rows_fast_128<7, produce_output>(previous, next, keys, steps, rows);
            case 8: return update_delta_rows_fast_128<8, produce_output>(previous, next, keys, steps, rows);
            }
        }
    }
    float prefix[max_tokens], relative[max_tokens];
    float recall[max_tokens][max_tokens], project[max_tokens][max_tokens];
    const size_t vlmax = __riscv_vsetvl_e32m4(width);
    const auto dot = [&](const float * x, const float * y) {
        auto sum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
        for (int k = 0; k < width;) {
            const size_t vl = __riscv_vsetvl_e32m4(width - k);
            const auto a = __riscv_vle32_v_f32m4(x + k, vl);
            const auto b = __riscv_vle32_v_f32m4(y + k, vl);
            sum = __riscv_vfmacc_vv_f32m4_tu(sum, a, b, vl);
            k += vl;
        }
        return sum_f32m4(sum, vlmax);
    };
    float cumulative = 1.0f;
    for (int t = 0; t < count; ++t) {
        cumulative *= steps[t].decay;
        prefix[t] = cumulative;
        for (int j = 0; j < t; ++j) {
            relative[j] *= steps[t].decay;
            recall[t][j] = relative[j] * dot(keys + t * width, keys + j * width);
            if constexpr (produce_output) {
                project[t][j] = relative[j] * dot(steps[t].query, keys + j * width);
            }
        }
        relative[t] = 1.0f;
    }
    for (int row = 0; row < rows; ++row) {
        const DeltaState * source = previous + row * width;
        float recalled_state[max_tokens], queried_state[max_tokens];
        float delta[max_tokens];
        const auto project_pair = [&](auto pair, int t) __attribute__((always_inline)) {
            constexpr bool both = decltype(pair)::value;
            auto k_sum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
            auto q_sum = k_sum, k_second = k_sum, q_second = k_sum;
            for (int k = 0; k < width;) {
                const size_t vl = __riscv_vsetvl_e32m4(width - k);
                const auto x = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(source + k, vl), vl);
                const auto project_token = [&](int token, vfloat32m4_t & ks, vfloat32m4_t & qs) {
                    const auto key = __riscv_vle32_v_f32m4(keys + token * width + k, vl);
                    ks = __riscv_vfmacc_vv_f32m4_tu(ks, x, key, vl);
                    if constexpr (produce_output) {
                        const auto q = __riscv_vle32_v_f32m4(steps[token].query + k, vl);
                        qs = __riscv_vfmacc_vv_f32m4_tu(qs, x, q, vl);
                    }
                };
                project_token(t, k_sum, q_sum);
                if constexpr (both) { project_token(t + 1, k_second, q_second); }
                k += vl;
            }
            recalled_state[t] = sum_f32m4(k_sum, vlmax);
            if constexpr (produce_output) { queried_state[t] = sum_f32m4(q_sum, vlmax); }
            if constexpr (both) {
                recalled_state[t + 1] = sum_f32m4(k_second, vlmax);
                if constexpr (produce_output) { queried_state[t + 1] = sum_f32m4(q_second, vlmax); }
            }
        };
        const auto project_quad = [&](int t) {
            const size_t lanes = __riscv_vsetvl_e32m2(width);
            auto k0 = __riscv_vfmv_v_f_f32m2(0, lanes);
            auto k1 = k0, k2 = k0, key3 = k0;
            auto q0 = k0, q1 = k0, q2 = k0, q3 = k0;
            for (int k = 0; k < width;) {
                const size_t vl = __riscv_vsetvl_e32m2(width - k);
                const auto x = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(source + k, vl), vl);
                const auto project_token = [&](int token, vfloat32m2_t & ks, vfloat32m2_t & qs) {
                    ks = __riscv_vfmacc_vv_f32m2_tu(ks, x, __riscv_vle32_v_f32m2(keys + token * width + k, vl), vl);
                    if constexpr (produce_output) {
                        qs = __riscv_vfmacc_vv_f32m2_tu(qs, x, __riscv_vle32_v_f32m2(steps[token].query + k, vl), vl);
                    }
                };
                project_token(t, k0, q0);
                project_token(t + 1, k1, q1);
                project_token(t + 2, k2, q2);
                project_token(t + 3, key3, q3);
                k += vl;
            }
            const auto sum = [lanes](vfloat32m2_t value) {
                const auto zero = __riscv_vfmv_v_f_f32m1(0, 1);
                return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(value, zero, lanes));
            };
            recalled_state[t] = sum(k0);
            recalled_state[t + 1] = sum(k1);
            recalled_state[t + 2] = sum(k2);
            recalled_state[t + 3] = sum(key3);
            if constexpr (produce_output) {
                queried_state[t] = sum(q0);
                queried_state[t + 1] = sum(q1);
                queried_state[t + 2] = sum(q2);
                queried_state[t + 3] = sum(q3);
            }
        };
        int t = 0;
        if constexpr (max_tokens >= 4) {
            for (; t + 3 < count; t += 4) { project_quad(t); }
        }
        if constexpr (max_tokens > 1) {
            for (; t + 1 < count; t += 2) { project_pair(std::true_type{}, t); }
        }
        if (t < count) { project_pair(std::false_type{}, t); }
        for (t = 0; t < count; ++t) {
            float recalled = prefix[t] * recalled_state[t];
            for (int j = 0; j < t; ++j) { recalled = std::fma(delta[j], recall[t][j], recalled); }
            delta[t] = (steps[t].value[row] - recalled) * steps[t].beta;
            if constexpr (produce_output) {
                float out = prefix[t] * queried_state[t];
                for (int j = 0; j < t; ++j) { out = std::fma(delta[j], project[t][j], out); }
                steps[t].output[row] = std::fma(delta[t], steps[t].dot_qk, out) * steps[t].query_scale;
            }
        }
        if (next) {
            for (int t = 0; t < count; ++t) { delta[t] *= relative[t]; }
            DeltaState * destination = next + row * width;
            for (int k = 0; k < width;) {
                const size_t vl = __riscv_vsetvl_e32m4(width - k);
                auto x = __riscv_vfmul_vf_f32m4(__riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(source + k, vl), vl), cumulative, vl);
                for (int t = 0; t < count; ++t) {
                    const auto key = __riscv_vle32_v_f32m4(keys + t * width + k, vl);
                    x = __riscv_vfmacc_vf_f32m4(x, delta[t], key, vl);
                }
                __riscv_vse16_v_f16m2(destination + k, __riscv_vfncvt_f_f_w_f16m2(x, vl), vl);
                k += vl;
            }
        }
    }
}
#endif

template <int max_width, bool produce_output, bool normalize_queries, int max_tokens>
[[gnu::noinline]] inline void prefill_delta_head_impl(
    const float * qkv, const float * beta_projection, const float * decay_projection,
    float a, float bias, const DeltaState * previous, DeltaState * next, float * output,
    int tokens, int head, GatedDeltaGeometry cfg,
    const float * shared_keys = nullptr, const float * shared_queries = nullptr,
    const DeltaQueryNorm * shared_norms = nullptr, float * decode_sum = nullptr) {
    const int width = cfg.key_width;
    const int key_head = cfg.tiled ? head % cfg.key_heads : head / (cfg.value_heads / cfg.key_heads);
    alignas(64) float keys[max_tokens * max_width];
    alignas(64) float queries[normalize_queries ? max_tokens * max_width : 1];
    GatedDeltaStep steps[max_tokens];
#if !defined(FLAGMEGA_FAST_MATH) || !FLAGMEGA_FAST_MATH
    alignas(64) float tile[max_width == 128 ? 256 : max_width];
#endif
    for (int start = 0; start < tokens; start += max_tokens) {
        const int count = std::min(max_tokens, tokens - start);
        const int first_row = start * cfg.value_heads + head;
        float beta[max_tokens], decay[max_tokens];
        if constexpr (produce_output) {
            delta_gates_rvv(beta_projection + first_row, decay_projection + first_row, a, bias,
                            beta, decay, count, cfg.value_heads);
        }
        for (int t = 0; t < count; ++t) {
            const int token = start + t;
            const int row = first_row + t * cfg.value_heads;
            const auto * current = delta_qkv_row(qkv, token, cfg);
            const auto * query = current + key_head * width;
            const float * normalized = query;
            DeltaQueryNorm norm;
            if (shared_keys) {
                norm = shared_norms[token];
                if constexpr (normalize_queries) { normalized = shared_queries + token * width; }
            } else {
                auto * normalized_query = normalize_queries ? queries + t * width : nullptr;
                norm = normalize_delta_query_key(query, query + cfg.key_heads * width, keys + t * width,
                                                 normalized_query, produce_output, cfg);
                if constexpr (normalize_queries) { normalized = normalized_query; }
            }
            const auto gates = produce_output ? GatedDeltaGates{beta[t], decay[t]}
                                              : GatedDeltaGates{beta_projection[row], decay_projection[row]};
            steps[t] = delta_step(current, normalized, gates, output, row, head, cfg, norm);
        }
        const float * head_keys = shared_keys ? shared_keys + start * width : keys;
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
        {
            // Use bounded tiles even when the caller has a long exact-row request.
            for (int t = 0; t < count; t += 8) {
                const int block = std::min(8, count - t);
                if (block == 1) {
                    update_delta_rows_fast<1, produce_output>(previous, next, head_keys + t * width, steps + t,
                                                               1, width, cfg.value_width);
                } else {
                    update_delta_rows_fast<8, produce_output>(previous, next, head_keys + t * width, steps + t,
                                                               block, width, cfg.value_width);
                }
                previous = next;
            }
        }
#else
        if constexpr (max_width == 128) {
            if (count == 1) {
                // Match the lane-wise FMA accumulation and tree reduction of finish_delta_output.
                float squares[16]{};
                for (int row = 0; row < cfg.value_width; ++row) {
                    const float * source = previous + row * 128;
                    float * dest = next ? next + row * 128 : nullptr;
                    if (row + 2 < cfg.value_width) {
                        if (dest != source) { __builtin_prefetch(source + 2 * 128, 0, 1); }
                        if (dest) { __builtin_prefetch(dest + 2 * 128, 1, 1); }
                    }
                    const float out = update_delta_row_one<produce_output>(source, dest, head_keys, steps[0], row);
                    if constexpr (produce_output) {
                        if (decode_sum) { squares[row % 16] = std::fma(out, out, squares[row % 16]); }
                    }
                }
                if constexpr (produce_output) {
                    if (decode_sum) {
                        const size_t vl = std::min(cfg.value_width, 16);
                        *decode_sum = sum_f32m4(__riscv_vle32_v_f32m4(squares, vl), vl);
                    }
                }
            } else {
                int row = 0;
                for (; row + 1 < cfg.value_width; row += 2) {
                    const float * source = previous + row * 128;
                    float * dest = next ? next + row * 128 : nullptr;
                    if (row + 2 < cfg.value_width) {
                        __builtin_prefetch(source + 2 * 128, 0, 1);
                        if (dest && dest != source) { __builtin_prefetch(dest + 2 * 128, 1, 1); }
                    }
                    update_delta_row_pair<produce_output>(source, dest, tile, head_keys, steps, count, row);
                }
                if (row < cfg.value_width) {
                    update_delta_rows<false, 128, produce_output>(
                        previous + row * 128, next ? next + row * 128 : nullptr,
                        tile, head_keys, steps, count, row, 128);
                }
            }
        } else if (max_tokens == 8 && count > 1) {
            constexpr int tile_rows = 2048 / max_width;
            for (int row = 0; row < cfg.value_width; row += tile_rows) {
                update_delta_tile<max_width, tile_rows, produce_output>(
                    previous + row * width, next ? next + row * width : nullptr, head_keys,
                    steps, count, row, std::min(tile_rows, cfg.value_width - row), width);
            }
        } else {
            for (int row = 0; row < cfg.value_width; ++row) {
                update_delta_rows<false, 0, produce_output>(
                    previous + row * width, next ? next + row * width : nullptr,
                    tile, head_keys, steps, count, row, width);
            }
        }
        previous = next;
#endif
    }
}

template <int max_width, bool produce_output = true, bool normalize_queries = false>
inline void prefill_delta_head(
    const float * qkv, const float * beta_projection, const float * decay_projection,
    float a, float bias, const DeltaState * previous, DeltaState * next, float * output,
    int tokens, int head, GatedDeltaGeometry cfg,
    const float * shared_keys = nullptr, const float * shared_queries = nullptr,
    const DeltaQueryNorm * shared_norms = nullptr, float * decode_sum = nullptr) {
    if (tokens <= 8) {
        prefill_delta_head_impl<max_width, produce_output, normalize_queries, 8>(
            qkv, beta_projection, decay_projection, a, bias, previous, next, output,
            tokens, head, cfg, shared_keys, shared_queries, shared_norms, decode_sum);
    } else {
        prefill_delta_head_impl<max_width, produce_output, normalize_queries, 8192 / max_width>(
            qkv, beta_projection, decay_projection, a, bias, previous, next, output,
            tokens, head, cfg, shared_keys, shared_queries, shared_norms);
    }
}

#endif
