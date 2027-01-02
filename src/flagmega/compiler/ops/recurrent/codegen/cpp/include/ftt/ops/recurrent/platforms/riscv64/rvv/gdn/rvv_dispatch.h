// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#if defined(__riscv_vector) && defined(__riscv_zvfh)
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
// A full 16-key panel fits in one e16m2 load. Four FP32 accumulators
// avoid the range and cancellation errors of a half-precision reduction.
[[gnu::noinline]] inline void write_delta_chunk_state(
    const _Float16 (*wk_blocks)[delta_chunk_tokens][16], const _Float16 (*u_slice)[16],
    float decay, const DeltaState * state, DeltaState * next_state, int count, bool zero_state) {
    constexpr int width = delta_chunk_width;
    constexpr size_t vl = 16;
    for (int kb = 0; kb < width / vl; ++kb) {
        const auto * wk = wk_blocks[kb];
        for (int v = 0; v < vl; v += 4) {
            const DeltaState * previous = state + v * width + kb * vl;
            const auto initial = [&](int row) {
                return zero_state ? __riscv_vfmv_v_f_f32m4(0.0f, vl)
                    : __riscv_vfmul_vf_f32m4(__riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(previous + row * width, vl), vl), decay, vl);
            };
            auto s0 = initial(0), s1 = initial(1), s2 = initial(2), s3 = initial(3);
            for (int t = 0; t < count; ++t) {
                const auto key = __riscv_vle16_v_f16m2(wk[t], vl);
                const auto * u = u_slice[t] + v;
                s0 = __riscv_vfwmacc_vf_f32m4(s0, u[0], key, vl);
                s1 = __riscv_vfwmacc_vf_f32m4(s1, u[1], key, vl);
                s2 = __riscv_vfwmacc_vf_f32m4(s2, u[2], key, vl);
                s3 = __riscv_vfwmacc_vf_f32m4(s3, u[3], key, vl);
            }
            DeltaState * out = next_state + v * width + kb * vl;
            __riscv_vse16_v_f16m2(out, __riscv_vfncvt_f_f_w_f16m2(s0, vl), vl);
            __riscv_vse16_v_f16m2(out + width, __riscv_vfncvt_f_f_w_f16m2(s1, vl), vl);
            __riscv_vse16_v_f16m2(out + 2 * width, __riscv_vfncvt_f_f_w_f16m2(s2, vl), vl);
            __riscv_vse16_v_f16m2(out + 3 * width, __riscv_vfncvt_f_f_w_f16m2(s3, vl), vl);
        }
    }
}
#else
[[gnu::noinline]] inline void write_delta_chunk_state(
    const DeltaChunkKey (*wk_blocks)[delta_chunk_tokens][16], const DeltaChunkKey (*u_slice)[16],
    float decay, const DeltaState * state, DeltaState * next_state, int count, bool zero_state) {
    constexpr int width = delta_chunk_width;
    constexpr size_t vl = 8;
    for (int kb = 0; kb < width / 16; ++kb) {
        const auto * wk = wk_blocks[kb];
        for (int lane = 0; lane < 16; lane += vl) {
            const int k = kb * 16 + lane;
            for (int v = 0; v < 16; v += 8) {
                const DeltaState * previous = state + v * width + k;
                const auto initial = [&](int dv) {
                    return zero_state ? __riscv_vfmv_v_f_f32m2(0.0f, vl)
                        : __riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(previous + dv * width, vl), decay, vl);
                };
                auto s0 = initial(0), s1 = initial(1), s2 = initial(2), s3 = initial(3);
                auto s4 = initial(4), s5 = initial(5), s6 = initial(6), s7 = initial(7);
                const auto accumulate = [&](int t) {
                    const auto key = __riscv_vle32_v_f32m2(wk[t] + lane, vl);
                    const float * u = u_slice[t] + v;
                    s0 = __riscv_vfmacc_vf_f32m2(s0, u[0], key, vl);
                    s1 = __riscv_vfmacc_vf_f32m2(s1, u[1], key, vl);
                    s2 = __riscv_vfmacc_vf_f32m2(s2, u[2], key, vl);
                    s3 = __riscv_vfmacc_vf_f32m2(s3, u[3], key, vl);
                    s4 = __riscv_vfmacc_vf_f32m2(s4, u[4], key, vl);
                    s5 = __riscv_vfmacc_vf_f32m2(s5, u[5], key, vl);
                    s6 = __riscv_vfmacc_vf_f32m2(s6, u[6], key, vl);
                    s7 = __riscv_vfmacc_vf_f32m2(s7, u[7], key, vl);
                };
                int t = 0;
                for (; t + 1 < count; t += 2) {
                    accumulate(t);
                    accumulate(t + 1);
                }
                if (t < count) { accumulate(t); }
                float * out = next_state + v * width + k;
                __riscv_vse32_v_f32m2(out, s0, vl);
                __riscv_vse32_v_f32m2(out + width, s1, vl);
                __riscv_vse32_v_f32m2(out + 2 * width, s2, vl);
                __riscv_vse32_v_f32m2(out + 3 * width, s3, vl);
                __riscv_vse32_v_f32m2(out + 4 * width, s4, vl);
                __riscv_vse32_v_f32m2(out + 5 * width, s5, vl);
                __riscv_vse32_v_f32m2(out + 6 * width, s6, vl);
                __riscv_vse32_v_f32m2(out + 7 * width, s7, vl);
            }
        }
    }
}
#endif

[[gnu::noinline]] inline void chunk_delta_head_rvv(const DeltaChunkKeys & keys, DeltaChunkScratch & scratch,
                                 const float * qkv, const float * z, const float * beta_projection,
                                 const float * decay_projection, float a, float bias, const float * norm_weight,
                                 const DeltaState * state, DeltaState * next_state, float * output, int start, int count,
                                 int head, GatedDeltaGeometry cfg, bool zero_state) {
    constexpr int width = delta_chunk_width;
    const size_t vl = __riscv_vsetvl_e32m4(width);
    if (!zero_state) { project_delta_state(keys, scratch, state, count); }

    const int key_size = cfg.key_heads * width, value_size = cfg.value_heads * width;
    float decay[delta_chunk_tokens], beta[delta_chunk_tokens], relative[delta_chunk_tokens];
    float correction[delta_chunk_tokens][delta_chunk_tokens], projection[delta_chunk_tokens][delta_chunk_tokens];
    const int first_row = start * cfg.value_heads + head;
    delta_gates_rvv(beta_projection + first_row, decay_projection + first_row, a, bias,
                    beta, decay, count, cfg.value_heads);
    for (int t = 0; t < count; ++t) {
        const float factor = decay[t];
        decay[t] = (t ? decay[t - 1] : 1.0f) * factor;
        // Products remain defined even if some of the decay factors underflow.
        for (int j = 0; j < t; ++j) { relative[j] *= factor; }
        relative[t] = 1.0f;
        for (int j = 0; j <= t; ++j) {
            correction[t][j] = beta[t] * relative[j] * keys.kk[t][j];
            projection[t][j] = relative[j] * keys.qk[t][j];
        }
    }
    const auto value_row = [&](int t) {
        return qkv + (start + t) * (2 * key_size + value_size) + 2 * key_size + head * width;
    };
    const auto output_row = [&](int t) { return output + ((start + t) * cfg.value_heads + head) * width; };
    alignas(64) DeltaChunkKey wk_blocks[width / 16][delta_chunk_tokens][16];
    for (int t = 0; t < count; ++t) {
        for (int k = 0; k < width; k += vl) {
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
            const auto key = __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(keys.key[t] + k, vl), vl);
            const auto scaled = __riscv_vfmul_vf_f32m4(key, relative[t], vl);
            __riscv_vse16_v_f16m2(wk_blocks[k / 16][t], __riscv_vfncvt_f_f_w_f16m2(scaled, vl), vl);
#else
            const auto key = __riscv_vle32_v_f32m4(keys.key[t] + k, vl);
            __riscv_vse32_v_f32m4(wk_blocks[k / 16][t], __riscv_vfmul_vf_f32m4(key, relative[t], vl), vl);
#endif
        }
    }
    for (int v = 0; v < width; v += vl) {
        alignas(64) DeltaChunkKey u_slice[delta_chunk_tokens][16];
        const auto load_update = [&](int t) {
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
            return __riscv_vfwcvt_f_f_v_f32m4(__riscv_vle16_v_f16m2(u_slice[t], vl), vl);
#else
            return __riscv_vle32_v_f32m4(u_slice[t], vl);
#endif
        };
        const auto initial_update = [&](int t) {
            auto u = __riscv_vle32_v_f32m4(value_row(t) + v, vl);
            if (!zero_state) {
                u = __riscv_vfnmsac_vf_f32m4(u, decay[t], __riscv_vle32_v_f32m4(scratch.update[t] + v, vl), vl);
            }
            return __riscv_vfmul_vf_f32m4(u, beta[t], vl);
        };
        const auto store_update = [&](int t, vfloat32m4_t u) {
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
            __riscv_vse16_v_f16m2(u_slice[t], __riscv_vfncvt_f_f_w_f16m2(u, vl), vl);
#else
            __riscv_vse32_v_f32m4(u_slice[t], u, vl);
#endif
        };
        int t = 0;
        for (; t + 3 < count; t += 4) {
            auto u0 = initial_update(t);
            auto u1 = initial_update(t + 1);
            auto u2 = initial_update(t + 2);
            auto u3 = initial_update(t + 3);
            #pragma GCC unroll 2
            for (int j = 0; j < t; ++j) {
                const auto prior = load_update(j);
                u0 = __riscv_vfnmsac_vf_f32m4(u0, correction[t][j], prior, vl);
                u1 = __riscv_vfnmsac_vf_f32m4(u1, correction[t + 1][j], prior, vl);
                u2 = __riscv_vfnmsac_vf_f32m4(u2, correction[t + 2][j], prior, vl);
                u3 = __riscv_vfnmsac_vf_f32m4(u3, correction[t + 3][j], prior, vl);
            }
            u1 = __riscv_vfnmsac_vf_f32m4(u1, correction[t + 1][t], u0, vl);
            u2 = __riscv_vfnmsac_vf_f32m4(u2, correction[t + 2][t], u0, vl);
            u2 = __riscv_vfnmsac_vf_f32m4(u2, correction[t + 2][t + 1], u1, vl);
            u3 = __riscv_vfnmsac_vf_f32m4(u3, correction[t + 3][t], u0, vl);
            u3 = __riscv_vfnmsac_vf_f32m4(u3, correction[t + 3][t + 1], u1, vl);
            u3 = __riscv_vfnmsac_vf_f32m4(u3, correction[t + 3][t + 2], u2, vl);
            store_update(t, u0);
            store_update(t + 1, u1);
            store_update(t + 2, u2);
            store_update(t + 3, u3);
        }
        for (; t < count; ++t) {
            auto u = initial_update(t);
            for (int j = 0; j < t; ++j) {
                const auto prior = load_update(j);
                u = __riscv_vfnmsac_vf_f32m4(u, correction[t][j], prior, vl);
            }
            store_update(t, u);
        }

        const auto initial_output = [&](int t) {
            if (zero_state) { return __riscv_vfmv_v_f_f32m4(0.0f, vl); }
            return __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(scratch.result[t] + v, vl), decay[t], vl);
        };
        const auto store_output = [&](int t, vfloat32m4_t y) {
            __riscv_vse32_v_f32m4(output_row(t) + v, y, vl);
        };
        t = 0;
        for (; t + 3 < count; t += 4) {
            auto y0 = initial_output(t);
            auto y1 = initial_output(t + 1);
            auto y2 = initial_output(t + 2);
            auto y3 = initial_output(t + 3);
            #pragma GCC unroll 2
            for (int j = 0; j <= t; ++j) {
                const auto prior = load_update(j);
                y0 = __riscv_vfmacc_vf_f32m4(y0, projection[t][j], prior, vl);
                y1 = __riscv_vfmacc_vf_f32m4(y1, projection[t + 1][j], prior, vl);
                y2 = __riscv_vfmacc_vf_f32m4(y2, projection[t + 2][j], prior, vl);
                y3 = __riscv_vfmacc_vf_f32m4(y3, projection[t + 3][j], prior, vl);
            }
            store_output(t, y0);
            const auto u1 = load_update(t + 1);
            y1 = __riscv_vfmacc_vf_f32m4(y1, projection[t + 1][t + 1], u1, vl);
            y2 = __riscv_vfmacc_vf_f32m4(y2, projection[t + 2][t + 1], u1, vl);
            y3 = __riscv_vfmacc_vf_f32m4(y3, projection[t + 3][t + 1], u1, vl);
            store_output(t + 1, y1);
            const auto u2 = load_update(t + 2);
            y2 = __riscv_vfmacc_vf_f32m4(y2, projection[t + 2][t + 2], u2, vl);
            y3 = __riscv_vfmacc_vf_f32m4(y3, projection[t + 3][t + 2], u2, vl);
            store_output(t + 2, y2);
            const auto u3 = load_update(t + 3);
            y3 = __riscv_vfmacc_vf_f32m4(y3, projection[t + 3][t + 3], u3, vl);
            store_output(t + 3, y3);
        }
        for (; t < count; ++t) {
            auto y = initial_output(t);
            for (int j = 0; j <= t; ++j) {
                const auto prior = load_update(j);
                y = __riscv_vfmacc_vf_f32m4(y, projection[t][j], prior, vl);
            }
            store_output(t, y);
        }
        write_delta_chunk_state(wk_blocks, u_slice, decay[count - 1], state + v * width,
                                next_state + v * width, count, zero_state);
    }
    if (z) {
        for (int t = 0; t < count; ++t) {
            const int row = (start + t) * cfg.value_heads + head;
            finish_delta_output(output_row(t), z + row * width, norm_weight, width, cfg.epsilon);
        }
    }
}

inline void chunk_delta_rule_rvv(const float * qkv, const float * z, const float * beta_projection,
                                 const float * decay_projection, const float * a_log, const float * dt_bias,
                                 const float * norm_weight, const DeltaState * state, DeltaState * next_state,
                                 float * output, int tokens, GatedDeltaGeometry cfg, bool log_coefficient) {
    constexpr int width = delta_chunk_width;
    const int repeats = cfg.value_heads / cfg.key_heads;
    alignas(64) DeltaChunkKeys keys;
    DeltaChunkScratch scratch;
    bool zero_state = tokens == delta_chunk_tokens;
    for (int head = 0; zero_state && head < cfg.value_heads; ++head) {
        zero_state = delta_state_is_zero(state + head * width * width);
    }
    const int chunk_step = zero_state ? delta_chunk_tokens : 32;
    for (int start = 0; start < tokens; start += chunk_step) {
        const int count = std::min(chunk_step, tokens - start);
        const bool chunk_zero_state = start == 0 && zero_state;
        for (int key_head = 0; key_head < cfg.key_heads; ++key_head) {
            const int first = cfg.tiled ? key_head : key_head * repeats;
            const int stride = cfg.tiled ? cfg.key_heads : 1;
            for (int t = 0; t < count; ++t) {
                const auto * query = delta_qkv_row(qkv, start + t, cfg) + key_head * width;
                normalize_delta_query_key(query, query + cfg.key_heads * width, keys.key[t], keys.query[t], true, cfg);
            }
            transpose_delta_chunk(keys.key, keys.key_t, count);
            delta_chunk_products(keys, count);
            if (!chunk_zero_state) { transpose_delta_chunk(keys.query, keys.query_t, count); }
            for (int head = first, n = 0; n < repeats; ++n, head += stride) {
                const DeltaState * head_state = state + head * width * width;
                const bool head_zero_state = chunk_zero_state || delta_state_is_zero(head_state);
                const float a = log_coefficient ? delta_decay_coefficient(a_log[head]) : a_log[head];
                chunk_delta_head_rvv(keys, scratch, qkv, z, beta_projection, decay_projection, a, dt_bias[head],
                                     norm_weight, head_state, next_state + head * width * width,
                                     output, start, count, head, cfg, head_zero_state);
            }
        }
        state = next_state;
    }
}

inline void gated_delta_rule_rvv(const float * qkv, const float * z, const float * beta_projection,
                                 const float * decay_projection, const float * a_log, const float * dt_bias,
                                 const float * norm_weight, const DeltaState * state, DeltaState * next_state,
                                 float * output, int tokens, GatedDeltaGeometry cfg, bool log_coefficient,
                                 bool exact_rows) {
    const int width = cfg.key_width;
    const int head_size = width * cfg.value_width;
    const bool fixed_width = width == 128 && __riscv_vsetvlmax_e32m4() == 16;
    if (tokens >= 16 && !exact_rows && fixed_width && cfg.value_width == delta_chunk_width && output && next_state) {
        chunk_delta_rule_rvv(qkv, z, beta_projection, decay_projection, a_log, dt_bias,
                             norm_weight, state, next_state, output, tokens, cfg, log_coefficient);
        return;
    }
    constexpr int shared_tokens = 8;
    alignas(64) float shared_keys[shared_tokens * 256], shared_queries[shared_tokens * 256];
    DeltaQueryNorm shared_norms[shared_tokens];
    const int repeats = cfg.value_heads / cfg.key_heads;
    const bool normalize_queries = output && (exact_rows || tokens == 1);
    const bool share = (tokens > 1 || !output) && tokens <= shared_tokens && repeats > 1;
    int cached_head = -1;
    for (int i = 0; i < cfg.value_heads; ++i) {
        const int key_head = i / repeats;
        const int head = cfg.tiled ? key_head + (i % repeats) * cfg.key_heads : i;
        if (share && key_head != cached_head) {
            for (int t = 0; t < tokens; ++t) {
                const auto * query = delta_qkv_row(qkv, t, cfg) + key_head * width;
                shared_norms[t] = normalize_delta_query_key(query, query + cfg.key_heads * width,
                    shared_keys + t * width, normalize_queries ? shared_queries + t * width : nullptr,
                    output != nullptr, cfg);
            }
            cached_head = key_head;
        }
        const float a = output ? (log_coefficient ? delta_decay_coefficient(a_log[head]) : a_log[head]) : 0.0f;
        const DeltaState * previous = state + head * head_size;
        DeltaState * next = next_state ? next_state + head * head_size : nullptr;
        const auto * keys = share ? shared_keys : nullptr;
        float decode_sum = 0.0f;
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
        const bool fused_decode = false;
#else
        const bool fused_decode = output && z && tokens == 1 && fixed_width;
#endif
        if (!output) {
            if (fixed_width) {
                prefill_delta_head<128, false>(qkv, beta_projection, decay_projection, 0.0f, 0.0f,
                                               previous, next, nullptr, tokens, head, cfg, keys, nullptr, shared_norms);
            } else {
                prefill_delta_head<256, false>(qkv, beta_projection, decay_projection, 0.0f, 0.0f,
                                               previous, next, nullptr, tokens, head, cfg, keys, nullptr, shared_norms);
            }
        } else if (normalize_queries) {
            if (fixed_width) {
                prefill_delta_head<128, true, true>(qkv, beta_projection, decay_projection, a, dt_bias[head],
                    previous, next, output, tokens, head, cfg, keys, shared_queries, shared_norms,
                    fused_decode ? &decode_sum : nullptr);
            } else {
                prefill_delta_head<256, true, true>(qkv, beta_projection, decay_projection, a, dt_bias[head],
                                                   previous, next, output, tokens, head, cfg, keys, shared_queries, shared_norms);
            }
        } else if (fixed_width) {
            prefill_delta_head<128>(qkv, beta_projection, decay_projection, a, dt_bias[head],
                                    previous, next, output, tokens, head, cfg, keys, nullptr, shared_norms);
        } else {
            prefill_delta_head<256>(qkv, beta_projection, decay_projection, a, dt_bias[head],
                                    previous, next, output, tokens, head, cfg, keys, nullptr, shared_norms);
        }
        if (fused_decode) {
            const int offset = head * cfg.value_width;
            finish_delta_output_with_sum(output + offset, z + offset, norm_weight, cfg.value_width, cfg.epsilon, decode_sum);
        } else if (z && output) {
            for (int t = 0; t < tokens; ++t) {
                const int offset = (t * cfg.value_heads + head) * cfg.value_width;
                finish_delta_output(output + offset, z + offset, norm_weight, cfg.value_width, cfg.epsilon);
            }
        }
    }
}

#endif
