// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#if defined(__riscv_vector) && defined(__riscv_zvfh)

struct GatedDeltaStep {
    const float * query;
    const float * value;
    float * output;
    float query_scale, dot_qk, beta, decay;
};

// The hardware operation has the required IEEE results, including for NaN.
// Avoid an errno fallback call with live vector accumulators.
inline float delta_sqrt(float value) {
    float result;
    asm ("fsqrt.s %0, %1" : "=f"(result) : "f"(value));
    return result;
}

struct DeltaQueryNorm {
    float scale, dot_qk;
};

template <class Storage = float>
inline DeltaQueryNorm normalize_delta_query_key(
    const float * raw_q, const float * raw_k, Storage * key, Storage * normalized_query,
    bool produce_output, GatedDeltaGeometry cfg) {
    const size_t vlmax = __riscv_vsetvl_e32m4(cfg.key_width);
    auto q2 = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
    auto k2 = q2;
    auto qk = q2;
    for (int i = 0; i < cfg.key_width;) {
        const size_t vl = __riscv_vsetvl_e32m4(cfg.key_width - i);
        const auto k = __riscv_vle32_v_f32m4(raw_k + i, vl);
        k2 = __riscv_vfmacc_vv_f32m4_tu(k2, k, k, vl);
        if (produce_output) {
            const auto q = __riscv_vle32_v_f32m4(raw_q + i, vl);
            q2 = __riscv_vfmacc_vv_f32m4_tu(q2, q, q, vl);
            qk = __riscv_vfmacc_vv_f32m4_tu(qk, q, k, vl);
        }
        i += vl;
    }
    const auto norm = [&](float sum) {
        return cfg.additive_norm ? delta_sqrt(sum + cfg.qk_epsilon) : std::max(delta_sqrt(sum), cfg.qk_epsilon);
    };
    const float inv_k = 1.0f / norm(sum_f32m4(k2, vlmax));
    const float inv_q = produce_output ? 1.0f / (norm(sum_f32m4(q2, vlmax)) * delta_sqrt(float(cfg.key_width))) : 0.0f;
    const float dot_qk = produce_output ? sum_f32m4(qk, vlmax) * inv_k : 0.0f;
    for (int i = 0; i < cfg.key_width;) {
        const size_t vl = __riscv_vsetvl_e32m4(cfg.key_width - i);
        const auto k = __riscv_vle32_v_f32m4(raw_k + i, vl);
        const auto store = [vl](Storage * out, vfloat32m4_t x) {
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
            if constexpr (std::is_same_v<Storage, _Float16>) {
                __riscv_vse16_v_f16m2(out, __riscv_vfncvt_f_f_w_f16m2(x, vl), vl);
            } else
#endif
            {
                __riscv_vse32_v_f32m4(out, x, vl);
            }
        };
        store(key + i, __riscv_vfmul_vf_f32m4(k, inv_k, vl));
        if (produce_output && normalized_query) {
            const auto q = __riscv_vle32_v_f32m4(raw_q + i, vl);
            store(normalized_query + i, __riscv_vfmul_vf_f32m4(q, inv_q, vl));
        }
        i += vl;
    }
    return normalized_query ? DeltaQueryNorm{1.0f, dot_qk * inv_q} : DeltaQueryNorm{inv_q, dot_qk};
}

inline const float * delta_qkv_row(const float * qkv, int token, GatedDeltaGeometry cfg) {
    return qkv + token * (2 * cfg.key_heads * cfg.key_width + cfg.value_heads * cfg.value_width);
}

inline GatedDeltaStep delta_step(const float * current, const float * query, GatedDeltaGates gates,
                                 float * output, int row, int head, GatedDeltaGeometry cfg, DeltaQueryNorm norm) {
    return {query, current + 2 * cfg.key_heads * cfg.key_width + head * cfg.value_width,
            output ? output + row * cfg.value_width : nullptr, norm.scale, norm.dot_qk, gates.beta, gates.decay};
}

template <bool two_rows, bool apply_correction, int fixed_width, bool produce_output>
[[gnu::always_inline]] inline void project_delta_step(
    const float * source, float * decayed, const float * key, const float * prior_key,
    const GatedDeltaStep & step, int row, int width, float & d0, float & d1) {
    if constexpr (fixed_width) { width = fixed_width; }
    const size_t vlmax = fixed_width == 128 ? 16 : __riscv_vsetvl_e32m4(width);
    const auto accumulate = [](vfloat32m4_t sum, vfloat32m4_t x, vfloat32m4_t y, size_t vl) {
        if constexpr (fixed_width == 128) {
            return __riscv_vfmacc_vv_f32m4(sum, x, y, 16);
        } else {
            return __riscv_vfmacc_vv_f32m4_tu(sum, x, y, vl);
        }
    };
    float zero = 0.0f;
    if constexpr (two_rows && produce_output) {
        // Materialize the seed in each row pair so GCC does not keep an
        // extra m4 zero vector live across the inner projection loop.
        asm volatile ("fmv.w.x %0, zero" : "=f"(zero));
    }
    auto k0 = __riscv_vfmv_v_f_f32m4(zero, vlmax);
    auto q0 = k0, k1 = k0, q1 = k0;
    const auto project = [&](int i, size_t vl) {
        const auto project_row = [&](int offset, float d) {
            auto x = __riscv_vle32_v_f32m4((apply_correction ? decayed : source) + offset + i, vl);
            if constexpr (apply_correction) {
                const auto k = __riscv_vle32_v_f32m4(prior_key + i, vl);
                x = __riscv_vfmacc_vf_f32m4(x, d, k, vl);
            }
            return __riscv_vfmul_vf_f32m4(x, step.decay, vl);
        };
        const auto k = __riscv_vle32_v_f32m4(key + i, vl);
        const auto project_value = [&](int offset, float d, vfloat32m4_t & k_sum, vfloat32m4_t & q_sum) {
            const auto x = project_row(offset, d);
            __riscv_vse32_v_f32m4(decayed + offset + i, x, vl);
            k_sum = accumulate(k_sum, x, k, vl);
            if constexpr (produce_output) {
                const auto q = __riscv_vle32_v_f32m4(step.query + i, vl);
                q_sum = accumulate(q_sum, x, q, vl);
            }
        };
        project_value(0, d0, k0, q0);
        if constexpr (two_rows) { project_value(width, d1, k1, q1); }
    };
    if constexpr (fixed_width == 128) {
        constexpr size_t vl = 16;
        #pragma GCC unroll 1
        for (int i = 0; i < 128; i += 16) { project(i, vl); }
    } else {
        for (int i = 0; i < width;) {
            const size_t vl = __riscv_vsetvl_e32m4(width - i);
            project(i, vl);
            i += vl;
        }
    }
    d0 = (step.value[row] - sum_f32m4<fixed_width == 128>(k0, vlmax)) * step.beta;
    if constexpr (produce_output) {
        step.output[row] = (sum_f32m4<fixed_width == 128>(q0, vlmax) + d0 * step.dot_qk) * step.query_scale;
    }
    if constexpr (two_rows) {
        d1 = (step.value[row + 1] - sum_f32m4<fixed_width == 128>(k1, vlmax)) * step.beta;
        if constexpr (produce_output) {
            step.output[row + 1] = (sum_f32m4<fixed_width == 128>(q1, vlmax) + d1 * step.dot_qk) * step.query_scale;
        }
    }
}

template <bool two_rows, int fixed_width>
[[gnu::always_inline]] inline void finish_delta_rows(
    float * destination, const float * decayed, const float * key, int width, float d0, float d1) {
    if constexpr (fixed_width) { width = fixed_width; }
    const size_t vlmax = fixed_width == 128 ? 16 : __riscv_vsetvl_e32m4(width);
    const auto correct = [&](int i, size_t vl) {
        const auto k = __riscv_vle32_v_f32m4(key + i, vl);
        const auto x0 = __riscv_vle32_v_f32m4(decayed + i, vl);
        __riscv_vse32_v_f32m4(destination + i, __riscv_vfmacc_vf_f32m4(x0, d0, k, vl), vl);
        if constexpr (two_rows) {
            const auto x1 = __riscv_vle32_v_f32m4(decayed + width + i, vl);
            __riscv_vse32_v_f32m4(destination + width + i, __riscv_vfmacc_vf_f32m4(x1, d1, k, vl), vl);
        }
    };
    if constexpr (fixed_width == 128) {
        constexpr size_t vl = 16;
        #pragma GCC unroll 4
        for (int i = 0; i < 128; i += 16) { correct(i, vl); }
    } else {
        for (int i = 0; i < width;) {
            const size_t vl = fixed_width ? vlmax : __riscv_vsetvl_e32m4(width - i);
            correct(i, vl);
            i += vl;
        }
    }
}

template <bool two_rows, int fixed_width, bool produce_output>
[[gnu::always_inline]] inline void update_delta_rows(
    const float * previous, float * next, float * decayed, const float * keys,
    const GatedDeltaStep * steps, int count, int row, int width) {
    float d0 = 0.0f, d1 = 0.0f;
    project_delta_step<two_rows, false, fixed_width, produce_output>(
        previous, decayed, keys, nullptr, steps[0], row, width, d0, d1);
    for (int t = 1; t < count; ++t) {
        project_delta_step<two_rows, true, fixed_width, produce_output>(
            previous, decayed, keys + t * width, keys + (t - 1) * width, steps[t], row, width, d0, d1);
    }
    if (next) {
        finish_delta_rows<two_rows, fixed_width>(
            next, decayed, keys + (count - 1) * width, width, d0, d1);
    }
}

template <bool apply_correction, bool produce_output>
[[gnu::always_inline]] inline void project_delta_pair(
    const float * source, float * tile, const float * key, const float * prior_key,
    const GatedDeltaStep & step, int row, float & d0, float & d1) {
    constexpr int width = 128;
    constexpr size_t vl = 8;
    auto k0_lo = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    auto k1_lo = k0_lo, q0_lo = k0_lo, q1_lo = k0_lo;
    auto k0_hi = k0_lo, k1_hi = k0_lo, q0_hi = k0_lo, q1_hi = k0_lo;
    const auto project = [&](int i, vfloat32m2_t & k0, vfloat32m2_t & k1,
                             vfloat32m2_t & q0, vfloat32m2_t & q1) {
        const auto * state = apply_correction ? tile : source;
        auto x0 = __riscv_vle32_v_f32m2(state + i, vl);
        auto x1 = __riscv_vle32_v_f32m2(state + width + i, vl);
        if constexpr (apply_correction) {
            const auto prior = __riscv_vle32_v_f32m2(prior_key + i, vl);
            x0 = __riscv_vfmacc_vf_f32m2(x0, d0, prior, vl);
            x1 = __riscv_vfmacc_vf_f32m2(x1, d1, prior, vl);
        }
        x0 = __riscv_vfmul_vf_f32m2(x0, step.decay, vl);
        x1 = __riscv_vfmul_vf_f32m2(x1, step.decay, vl);
        __riscv_vse32_v_f32m2(tile + i, x0, vl);
        __riscv_vse32_v_f32m2(tile + width + i, x1, vl);
        const auto k = __riscv_vle32_v_f32m2(key + i, vl);
        k0 = __riscv_vfmacc_vv_f32m2(k0, x0, k, vl);
        k1 = __riscv_vfmacc_vv_f32m2(k1, x1, k, vl);
        if constexpr (produce_output) {
            const auto q = __riscv_vle32_v_f32m2(step.query + i, vl);
            q0 = __riscv_vfmacc_vv_f32m2(q0, x0, q, vl);
            q1 = __riscv_vfmacc_vv_f32m2(q1, x1, q, vl);
        }
    };
    #pragma GCC unroll 1
    for (int i = 0; i < width; i += 16) {
        project(i, k0_lo, k1_lo, q0_lo, q1_lo);
        project(i + 8, k0_hi, k1_hi, q0_hi, q1_hi);
    }
    // Keep the same 16 lane accumulators and reduction tree as decode.
    d0 = (step.value[row] - sum_f32m2_pair(k0_lo, k0_hi)) * step.beta;
    d1 = (step.value[row + 1] - sum_f32m2_pair(k1_lo, k1_hi)) * step.beta;
    if constexpr (produce_output) {
        step.output[row] = (sum_f32m2_pair(q0_lo, q0_hi) + d0 * step.dot_qk) * step.query_scale;
        step.output[row + 1] = (sum_f32m2_pair(q1_lo, q1_hi) + d1 * step.dot_qk) * step.query_scale;
    }
}

template <bool produce_output>
[[gnu::noinline]] inline void update_delta_row_pair(
    const float * previous, float * next, float * tile, const float * keys,
    const GatedDeltaStep * steps, int count, int row) {
    constexpr int width = 128;
    constexpr size_t vl = 8;
    float d0 = 0.0f, d1 = 0.0f;
    project_delta_pair<false, produce_output>(previous, tile, keys, nullptr, steps[0], row, d0, d1);
    for (int t = 1; t < count; ++t) {
        project_delta_pair<true, produce_output>(previous, tile, keys + t * width,
                                                keys + (t - 1) * width, steps[t], row, d0, d1);
    }
    if (next) {
        const auto * key = keys + (count - 1) * width;
        #pragma GCC unroll 2
        for (int i = 0; i < width; i += vl) {
            const auto k = __riscv_vle32_v_f32m2(key + i, vl);
            const auto x0 = __riscv_vle32_v_f32m2(tile + i, vl);
            const auto x1 = __riscv_vle32_v_f32m2(tile + width + i, vl);
            __riscv_vse32_v_f32m2(next + i, __riscv_vfmacc_vf_f32m2(x0, d0, k, vl), vl);
            __riscv_vse32_v_f32m2(next + width + i, __riscv_vfmacc_vf_f32m2(x1, d1, k, vl), vl);
        }
    }
}

// Keep the first three decayed vectors live until the correction is known.
template <bool produce_output>
[[gnu::noinline]] inline float update_delta_row_one(
    const float * previous, float * next, const float * key, const GatedDeltaStep & step, int row) {
    constexpr size_t vl = 16;
    alignas(64) float tail[80];
    auto k_sum = __riscv_vfmv_v_f_f32m4(0.0f, vl);
    auto q_sum = k_sum;
    const auto project = [&](int i) {
        const auto x = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(previous + i, vl), step.decay, vl);
        const auto k = __riscv_vle32_v_f32m4(key + i, vl);
        k_sum = __riscv_vfmacc_vv_f32m4(k_sum, x, k, vl);
        if constexpr (produce_output) {
            const auto q = __riscv_vle32_v_f32m4(step.query + i, vl);
            q_sum = __riscv_vfmacc_vv_f32m4(q_sum, x, q, vl);
        }
        return x;
    };
    const auto x0 = project(0);
    const auto x1 = project(16);
    const auto x2 = project(32);
    #pragma GCC unroll 1
    for (int i = 48; i < 128; i += vl) {
        const auto x = project(i);
        if (next) { __riscv_vse32_v_f32m4(tail + i - 48, x, vl); }
    }
    const float d = (step.value[row] - sum_f32m4<true>(k_sum, vl)) * step.beta;
    float out = 0.0f;
    if constexpr (produce_output) {
        out = (sum_f32m4<true>(q_sum, vl) + d * step.dot_qk) * step.query_scale;
        step.output[row] = out;
    }
    if (next) {
        const auto finish = [&](int i, vfloat32m4_t x) {
            const auto k = __riscv_vle32_v_f32m4(key + i, vl);
            __riscv_vse32_v_f32m4(next + i, __riscv_vfmacc_vf_f32m4(x, d, k, vl), vl);
        };
        finish(0, x0);
        finish(16, x1);
        finish(32, x2);
        #pragma GCC unroll 2
        for (int i = 48; i < 128; i += vl) {
            finish(i, __riscv_vle32_v_f32m4(tail + i - 48, vl));
        }
    }
    return out;
}

// State is [value, key]. Each contiguous strip stays in scratch through
// all tokens, with the prior correction fused into the next projection.
template <int max_width, int tile_rows, bool produce_output>
[[gnu::noinline]] inline void update_delta_tile(
    const float * previous, float * next, const float * keys, const GatedDeltaStep * steps,
    int count, int first, int rows, int width) {
    alignas(64) float decayed[tile_rows * max_width];
    float delta[tile_rows]{};
    const auto visit = [&](auto operation) {
        int v = 0;
        if constexpr (max_width == 128) {
            for (; v + 1 < rows; v += 2) { operation(std::true_type{}, v, delta[v + 1]); }
        }
        for (; v < rows; ++v) {
            float unused = 0.0f;
            operation(std::false_type{}, v, unused);
        }
    };
    const auto project = [&](auto correction, int t, const float * prior_key) {
        visit([&](auto pair, int v, float & d1) {
            constexpr bool two_rows = decltype(pair)::value;
            project_delta_step<two_rows, decltype(correction)::value, two_rows ? 128 : 0, produce_output>(
                previous + v * width, decayed + v * width, keys + t * width, prior_key,
                steps[t], first + v, width, delta[v], d1);
        });
    };
    project(std::false_type{}, 0, nullptr);
    for (int t = 1; t < count; ++t) {
        project(std::true_type{}, t, keys + (t - 1) * width);
    }
    if (next) {
        visit([&](auto pair, int v, float & d1) {
            constexpr bool two_rows = decltype(pair)::value;
            finish_delta_rows<two_rows, two_rows ? 128 : 0>(
                next + v * width, decayed + v * width, keys + (count - 1) * width, width, delta[v], d1);
        });
    }
}

#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
[[gnu::always_inline]] inline float fast_delta_rms_inverse(float sum_sq, int width, float epsilon) {
    const auto mean = __riscv_vfmv_v_f_f32m1(sum_sq / width + epsilon, 1);
    const auto estimate = __riscv_vfrsqrt7_v_f32m1(mean, 1);
    const auto product = __riscv_vfmul_vv_f32m1(mean, estimate, 1);
    const auto square = __riscv_vfmul_vv_f32m1(product, estimate, 1);
    const auto correction = __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(square, -0.5f, 1), 1.5f, 1);
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfmul_vv_f32m1(estimate, correction, 1));
}
#endif

inline void finish_delta_output_with_sum(float * output, const float * gate, const float * weight,
                                         int width, float epsilon, float sum_sq, const float * input = nullptr) {
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
    const float inverse = fast_delta_rms_inverse(sum_sq, width, epsilon);
#else
    const float inverse = 1.0f / delta_sqrt(sum_sq / width + epsilon);
#endif
    if (!input) { input = output; }
    for (int i = 0; i < width;) {
        const size_t vl = __riscv_vsetvl_e32m4(width - i);
        const auto silu = ftt::riscv64::sigmoid_or_silu<gdn_math_policy>(
            __riscv_vle32_v_f32m4(gate + i, vl), vl, true);
        auto x = __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(input + i, vl), inverse, vl);
        x = __riscv_vfmul_vv_f32m4(x, __riscv_vle32_v_f32m4(weight + i, vl), vl);
        x = __riscv_vfmul_vv_f32m4(x, silu, vl);
        __riscv_vse32_v_f32m4(output + i, x, vl);
        i += vl;
    }
}

inline void finish_delta_output(float * output, const float * gate, const float * weight,
                                int width, float epsilon, const float * input = nullptr) {
    if (!gate || !output) { return; }
    if (!input) { input = output; }
    const size_t vlmax = __riscv_vsetvl_e32m4(width);
    auto rms = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
    if (width == 128 && vlmax == 16) {
        constexpr size_t vl = 16;
        for (int i = 0; i < 128; i += 16) {
            const auto x = __riscv_vle32_v_f32m4(input + i, vl);
            rms = __riscv_vfmacc_vv_f32m4(rms, x, x, vl);
        }
    } else {
        for (int i = 0; i < width;) {
            const size_t vl = __riscv_vsetvl_e32m4(width - i);
            const auto x = __riscv_vle32_v_f32m4(input + i, vl);
            rms = __riscv_vfmacc_vv_f32m4_tu(rms, x, x, vl);
            i += vl;
        }
    }
    finish_delta_output_with_sum(output, gate, weight, width, epsilon, sum_f32m4(rms, vlmax), input);
}

#endif
