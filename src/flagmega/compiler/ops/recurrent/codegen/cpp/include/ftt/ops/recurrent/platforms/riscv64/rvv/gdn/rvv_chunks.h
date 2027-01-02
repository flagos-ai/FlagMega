// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#if defined(__riscv_vector) && defined(__riscv_zvfh)
inline constexpr int delta_chunk_tokens = 64;
inline constexpr int delta_chunk_width = 128;
inline constexpr int delta_chunk_pitch = delta_chunk_width + 4;

#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
using DeltaChunkKey = _Float16;
#else
using DeltaChunkKey = float;
#endif

struct DeltaChunkKeys {
    DeltaChunkKey key[delta_chunk_tokens][delta_chunk_width];
    DeltaChunkKey query[delta_chunk_tokens][delta_chunk_width];
    alignas(64) DeltaChunkKey key_t[delta_chunk_width][delta_chunk_tokens];
    alignas(64) DeltaChunkKey query_t[delta_chunk_width][delta_chunk_tokens];
    float kk[delta_chunk_tokens][delta_chunk_tokens];
    float qk[delta_chunk_tokens][delta_chunk_tokens];
};

inline void transpose_delta_chunk(const DeltaChunkKey (*rows)[delta_chunk_width],
                                  DeltaChunkKey (*columns)[delta_chunk_tokens], int count) {
    constexpr size_t stride = delta_chunk_tokens * sizeof(DeltaChunkKey);
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
    const size_t vl = __riscv_vsetvl_e16m4(delta_chunk_width);
    for (int t = 0; t < count; ++t) {
        for (int k = 0; k < delta_chunk_width; k += vl) {
            const auto row = __riscv_vle16_v_f16m4(rows[t] + k, vl);
            __riscv_vsse16_v_f16m4(columns[k] + t, stride, row, vl);
        }
    }
#else
    const size_t vl = __riscv_vsetvl_e32m4(delta_chunk_width);
    for (int t = 0; t < count; ++t) {
        for (int k = 0; k < delta_chunk_width; k += vl) {
            const auto row = __riscv_vle32_v_f32m4(rows[t] + k, vl);
            __riscv_vsse32_v_f32m4(columns[k] + t, stride, row, vl);
        }
    }
#endif
}

// Four query/key pairs share a load of the transposed key panel.
template <int rows>
inline void delta_chunk_product_rows(DeltaChunkKeys & keys, int t) {
    for (int j = 0; j < t + rows;) {
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
        const size_t vl = __riscv_vsetvl_e32m4(t + rows - j);
        auto kk0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
#else
        const size_t vl = __riscv_vsetvl_e32m2(t + rows - j);
        auto kk0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
#endif
        auto qk0 = kk0, kk1 = kk0, qk1 = kk0, kk2 = kk0, qk2 = kk0, kk3 = kk0, qk3 = kk0;
        const auto accumulate = [&](int k) {
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
            const auto prior = __riscv_vle16_v_f16m2(keys.key_t[k] + j, vl);
            const auto mac = [&](vfloat32m4_t sum, DeltaChunkKey x) {
                return __riscv_vfwmacc_vf_f32m4(sum, x, prior, vl);
            };
#else
            const auto prior = __riscv_vle32_v_f32m2(keys.key_t[k] + j, vl);
            const auto mac = [&](vfloat32m2_t sum, DeltaChunkKey x) {
                return __riscv_vfmacc_vf_f32m2(sum, x, prior, vl);
            };
#endif
            kk0 = mac(kk0, keys.key[t][k]);
            qk0 = mac(qk0, keys.query[t][k]);
            if constexpr (rows > 1) {
                kk1 = mac(kk1, keys.key[t + 1][k]);
                qk1 = mac(qk1, keys.query[t + 1][k]);
            }
            if constexpr (rows > 2) {
                kk2 = mac(kk2, keys.key[t + 2][k]);
                qk2 = mac(qk2, keys.query[t + 2][k]);
            }
            if constexpr (rows > 3) {
                kk3 = mac(kk3, keys.key[t + 3][k]);
                qk3 = mac(qk3, keys.query[t + 3][k]);
            }
        };
        for (int k = 0; k < delta_chunk_width; k += 2) {
            accumulate(k);
            accumulate(k + 1);
        }
        const auto store = [&](int row, decltype(kk0) kk, decltype(kk0) qk) {
            if (j <= row) {
                const size_t active = std::min<size_t>(vl, row + 1 - j);
                __riscv_vse32(keys.kk[row] + j, kk, active);
                __riscv_vse32(keys.qk[row] + j, qk, active);
            }
        };
        store(t, kk0, qk0);
        if constexpr (rows > 1) { store(t + 1, kk1, qk1); }
        if constexpr (rows > 2) { store(t + 2, kk2, qk2); }
        if constexpr (rows > 3) { store(t + 3, kk3, qk3); }
        j += vl;
    }
}

[[gnu::noinline]] inline void delta_chunk_products(DeltaChunkKeys & keys, int count) {
    int t = 0;
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
    for (; t + 1 < count; t += 2) { delta_chunk_product_rows<2>(keys, t); }
#else
    for (; t + 3 < count; t += 4) { delta_chunk_product_rows<4>(keys, t); }
#endif
    for (; t < count; ++t) { delta_chunk_product_rows<1>(keys, t); }
}

struct DeltaChunkScratch {
    alignas(64) float update[delta_chunk_tokens][delta_chunk_pitch];
    alignas(64) float result[delta_chunk_tokens][delta_chunk_pitch];
};

// Share each state load between the key and query projections. Store
// directly in token-major order for the triangular solve.
template <int rows>
inline void project_delta_rows_fused(const DeltaChunkKeys & keys, const DeltaState * state,
                                     float * update, float * result, int offset, size_t vl) {
    constexpr int width = delta_chunk_width;
    constexpr size_t stride = delta_chunk_pitch * sizeof(float);
    auto k0 = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    auto q0 = k0, k1 = k0, q1 = k0, k2 = k0, q2 = k0, key3 = k0, q3 = k0;
    auto k4 = k0, q4 = k0, k5 = k0, q5 = k0;
    #pragma GCC unroll 2
    for (int k = 0; k < width; ++k) {
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
        const auto key = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(keys.key_t[k] + offset, vl), vl);
        const auto query = __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(keys.query_t[k] + offset, vl), vl);
#else
        const auto key = __riscv_vle32_v_f32m2(keys.key_t[k] + offset, vl);
        const auto query = __riscv_vle32_v_f32m2(keys.query_t[k] + offset, vl);
#endif
        const float x0 = state[k], x1 = state[width + k], x2 = state[2 * width + k], x3 = state[3 * width + k];
        k0 = __riscv_vfmacc_vf_f32m2(k0, x0, key, vl);
        k1 = __riscv_vfmacc_vf_f32m2(k1, x1, key, vl);
        k2 = __riscv_vfmacc_vf_f32m2(k2, x2, key, vl);
        key3 = __riscv_vfmacc_vf_f32m2(key3, x3, key, vl);
        q0 = __riscv_vfmacc_vf_f32m2(q0, x0, query, vl);
        q1 = __riscv_vfmacc_vf_f32m2(q1, x1, query, vl);
        q2 = __riscv_vfmacc_vf_f32m2(q2, x2, query, vl);
        q3 = __riscv_vfmacc_vf_f32m2(q3, x3, query, vl);
        if constexpr (rows == 6) {
            const float x4 = state[4 * width + k], x5 = state[5 * width + k];
            k4 = __riscv_vfmacc_vf_f32m2(k4, x4, key, vl);
            k5 = __riscv_vfmacc_vf_f32m2(k5, x5, key, vl);
            q4 = __riscv_vfmacc_vf_f32m2(q4, x4, query, vl);
            q5 = __riscv_vfmacc_vf_f32m2(q5, x5, query, vl);
        }
    }
    const auto store = [&](int row, vfloat32m2_t k, vfloat32m2_t q) {
        __riscv_vsse32_v_f32m2(update + row, stride, k, vl);
        __riscv_vsse32_v_f32m2(result + row, stride, q, vl);
    };
    store(0, k0, q0);
    store(1, k1, q1);
    store(2, k2, q2);
    store(3, key3, q3);
    if constexpr (rows == 6) {
        store(4, k4, q4);
        store(5, k5, q5);
    }
}

[[gnu::noinline]] inline void project_delta_state(const DeltaChunkKeys & keys, DeltaChunkScratch & scratch,
                                                  const DeltaState * state, int count) {
    constexpr int width = delta_chunk_width, block_values = 16;
    for (int value = 0; value < width; value += block_values) {
        for (int t = 0; t < count;) {
            const size_t vl = __riscv_vsetvl_e32m2(count - t);
            const auto * x = state + value * width;
            auto * u = scratch.update[t] + value;
            auto * y = scratch.result[t] + value;
            project_delta_rows_fused<6>(keys, x, u, y, t, vl);
            project_delta_rows_fused<6>(keys, x + 6 * width, u + 6, y + 6, t, vl);
            project_delta_rows_fused<4>(keys, x + 12 * width, u + 12, y + 12, t, vl);
            t += vl;
        }
    }
}

inline bool delta_state_is_zero(const DeltaState * state) {
    constexpr int elements = delta_chunk_width * delta_chunk_width;
    for (int i = 0; i < elements;) {
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
        const size_t vl = __riscv_vsetvl_e16m8(elements - i);
        const auto row = __riscv_vle16_v_f16m8(state + i, vl);
        if (__riscv_vfirst_m_b2(__riscv_vmfne_vf_f16m8_b2(row, static_cast<_Float16>(0), vl), vl) >= 0) { return false; }
#else
        const size_t vl = __riscv_vsetvl_e32m8(elements - i);
        const auto row = __riscv_vle32_v_f32m8(state + i, vl);
        if (__riscv_vfirst_m_b4(__riscv_vmfne_vf_f32m8_b4(row, 0.0f, vl), vl) >= 0) { return false; }
#endif
        i += vl;
    }
    return true;
}

#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH

inline void delta_gates_rvv(const float * beta_projection, const float * decay_projection,
    float a, float bias, float * beta, float * decay, int count, int stride) {
    for (int t = 0; t < count;) {
        const size_t vl = __riscv_vsetvl_e32m4(count - t);
        const auto b = __riscv_vlse32_v_f32m4(beta_projection + t * stride, stride * sizeof(float), vl);
        __riscv_vse32_v_f32m4(beta + t, ftt::riscv64::fast_sigmoid_or_silu(b, vl, false), vl);
        const auto dt = __riscv_vfadd(__riscv_vlse32_v_f32m4(decay_projection + t * stride,
                                     stride * sizeof(float), vl), bias, vl);
        const auto u = ftt::riscv64::fast_exp(__riscv_vfmax(__riscv_vfneg(__riscv_vfabs(dt, vl), vl), -16.0f, vl), vl);
        // Relative minimax fit of log1p(u)/u on [0, 1].
        auto poly = __riscv_vfadd(__riscv_vfmul(u, 0.0413472935f, vl), -0.157427194f, vl);
        for (float c : {0.306300924f, -0.496977805f, 0.999943278f}) {
            poly = __riscv_vfadd(__riscv_vfmul(poly, u, vl), c, vl);
        }
        const auto softplus = __riscv_vfadd(__riscv_vfmax(dt, 0.0f, vl), __riscv_vfmul(poly, u, vl), vl);
        const auto exponent = __riscv_vfmul(softplus, a, vl);
        const auto bounded = __riscv_vfmin(__riscv_vfmax(exponent, -87.0f, vl), 88.0f, vl);
        const auto underflow = __riscv_vmflt_vf_f32m4_b8(exponent, -87.0f, vl);
        const auto result = __riscv_vfmerge_vfm_f32m4(ftt::riscv64::fast_exp(bounded, vl), 0.0f, underflow, vl);
        __riscv_vse32_v_f32m4(decay + t, result, vl);
        t += vl;
    }
}

#else

[[gnu::noinline]] inline void delta_softplus_correction(const float * projection, float * scratch,
                                                        float bias, size_t vl, int stride) {
    const auto dt = __riscv_vfadd_vf_f32m4(__riscv_vlse32_v_f32m4(projection, stride * sizeof(float), vl), bias, vl);
    // log(1 + u) = 2 atanh(u / (2 + u)), with u in [0, 1].
    const auto u = ftt::riscv64::activation_exp(__riscv_vfneg_v_f32m4(__riscv_vfabs_v_f32m4(dt, vl), vl), vl);
    const auto z = __riscv_vfdiv_vv_f32m4(u, __riscv_vfadd_vf_f32m4(u, 2.0f, vl), vl);
    const auto z2 = __riscv_vfmul_vv_f32m4(z, z, vl);
    auto poly = __riscv_vfmv_v_f_f32m4(1.0f / 17, vl);
    // Scalar coefficients keep only two vector operands live in Horner's rule.
    for (float c : {1.0f / 15, 1.0f / 13, 1.0f / 11, 1.0f / 9, 1.0f / 7, 1.0f / 5, 1.0f / 3, 1.0f}) {
        poly = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(poly, z2, vl), c, vl);
    }
    __riscv_vse32_v_f32m4(scratch, __riscv_vfmul_vv_f32m4(__riscv_vfadd_vv_f32m4(z, z, vl), poly, vl), vl);
}

[[gnu::noinline]] inline bool delta_beta_rows(const float * projection, float * beta, size_t vl, int stride) {
    const auto b = __riscv_vlse32_v_f32m4(projection, stride * sizeof(float), vl);
    const bool normal = __riscv_vcpop_m_b8(__riscv_vmfle_vf_f32m4_b8(__riscv_vfabs_v_f32m4(b, vl), 87.0f, vl), vl) == vl;
    const auto exp_b = ftt::riscv64::activation_exp(__riscv_vfneg_v_f32m4(b, vl), vl);
    __riscv_vse32_v_f32m4(beta, __riscv_vfrdiv_vf_f32m4(__riscv_vfadd_vf_f32m4(exp_b, 1.0f, vl), 1.0f, vl), vl);
    return normal;
}

[[gnu::noinline]] inline bool delta_decay_rows(const float * projection, float * decay, float a, float bias,
                                              size_t vl, int stride) {
    delta_softplus_correction(projection, decay, bias, vl, stride);
    const auto correction = __riscv_vle32_v_f32m4(decay, vl);
    const auto dt = __riscv_vfadd_vf_f32m4(__riscv_vlse32_v_f32m4(projection, stride * sizeof(float), vl), bias, vl);
    const auto softplus = __riscv_vfadd_vv_f32m4(__riscv_vfmax_vf_f32m4(dt, 0.0f, vl), correction, vl);
    const auto exponent = __riscv_vfmul_vf_f32m4(softplus, a, vl);
    const auto in_range = __riscv_vmand_mm_b8(
        __riscv_vmfle_vf_f32m4_b8(__riscv_vfabs_v_f32m4(dt, vl), 87.0f, vl),
        __riscv_vmfle_vf_f32m4_b8(__riscv_vfabs_v_f32m4(exponent, vl), 87.0f, vl), vl);
    const bool normal = __riscv_vcpop_m_b8(in_range, vl) == vl;
    __riscv_vse32_v_f32m4(decay, ftt::riscv64::activation_exp(exponent, vl), vl);
    return normal;
}

inline void delta_gates_rvv(const float * beta_projection, const float * decay_projection,
    float a, float bias, float * beta, float * decay, int count, int stride) {
    for (int t = 0; t < count;) {
        const size_t vl = __riscv_vsetvl_e32m4(count - t);
        const bool beta_normal = delta_beta_rows(beta_projection + t * stride, beta + t, vl, stride);
        const bool decay_normal = delta_decay_rows(decay_projection + t * stride, decay + t, a, bias, vl, stride);
        if (!beta_normal || !decay_normal) {
            for (size_t i = 0; i < vl; ++i) {
                const auto row = (t + i) * stride;
                const bool beta_lane = delta_beta_rows(beta_projection + row, beta + t + i, 1, stride);
                const bool decay_lane = delta_decay_rows(decay_projection + row, decay + t + i, a, bias, 1, stride);
                if (!beta_lane || !decay_lane) {
                    const auto g = delta_gates(beta_projection[row], decay_projection[row], a, bias);
                    beta[t + i] = g.beta;
                    decay[t + i] = g.decay;
                }
            }
        }
        t += vl;
    }
}

#endif

#endif
