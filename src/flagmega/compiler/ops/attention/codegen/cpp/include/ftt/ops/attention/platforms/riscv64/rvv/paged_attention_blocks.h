// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp (flash_attn_ext f16 one_chunk, reduce_partials) and vec.h/vec.cpp (MIT, ggml authors).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__riscv_vector) && defined(__riscv_zvfh)
#include <riscv_vector.h>

namespace ftt::ops::attention::rvv {

inline constexpr int64_t paged_attention_head_dim = 128;
inline constexpr int64_t paged_attention_max_pairs_per_block = 6;
inline constexpr int64_t paged_attention_max_total_pairs = 256;

// Keep a scalar product rounded on its own; the reference does not contract these into fmadd.s.
inline float rounded(float value) {
    __asm__("" : "+f"(value));
    return value;
}

// ggml_vec_dot_f16 tail on VLEN=128 (vfadd lo+hi, vfredusum with 0 seed, + 0.0),
// with a VLEN-safe reduction fallback when vlmax(f32m1) > 4 (VLEN >= 256).
inline __attribute__((always_inline)) float finish_dot(vfloat32m2_t acc, vfloat32m1_t seed, float scale) {
    float dot;
    if (__riscv_vsetvlmax_e32m1() == 4) {
        const vfloat32m1_t lanes = __riscv_vfadd_vv_f32m1(
            __riscv_vget_v_f32m2_f32m1(acc, 0), __riscv_vget_v_f32m2_f32m1(acc, 1), 4);
        dot = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(lanes, seed, 4)) + 0.0f;
    } else {
        dot = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(acc, seed, 8)) + 0.0f;
    }
    return rounded(dot * scale) + 0.0f;
}

#include <ftt/ops/attention/platforms/riscv64/rvv/paged_attention_blocks.inc>

using DotBlock = void (*)(const _Float16 * const *, const _Float16 * const *, float, float *, size_t);

inline void dot_block(int64_t positions, int64_t pairs, const _Float16 * const * k, const _Float16 * const * q,
                      float scale, float * out, size_t stride) {
    static constexpr DotBlock q4[] = {nullptr, dot_p1q4, dot_p2q4, dot_p3q4};
    static constexpr DotBlock q2[] = {nullptr, dot_p1q2, dot_p2q2, dot_p3q2, dot_p4q2, dot_p5q2};
    static constexpr DotBlock q1[] = {nullptr, dot_p1q1, dot_p2q1, dot_p3q1, dot_p4q1, dot_p5q1, dot_p6q1, dot_p7q1, dot_p8q1};
    (pairs == 4 ? q4 : pairs == 2 ? q2 : q1)[positions](k, q, scale, out, stride);
}

inline void accumulate_block(int64_t pairs, const uint16_t * const * rows, size_t offset, int64_t begin, int64_t end,
                             const int64_t * limit, const _Float16 * const * vs, const _Float16 * const * ms,
                             const uint8_t * const * event, _Float16 * const * acc) {
    switch (pairs) {
        case 1: vacc_q1(rows, offset, begin, end, limit, vs, ms, event, acc); break;
        case 2: vacc_q2(rows, offset, begin, end, limit, vs, ms, event, acc); break;
        case 3: vacc_q3(rows, offset, begin, end, limit, vs, ms, event, acc); break;
        case 4: vacc_q4(rows, offset, begin, end, limit, vs, ms, event, acc); break;
        case 5: vacc_q5(rows, offset, begin, end, limit, vs, ms, event, acc); break;
        default: vacc_q6(rows, offset, begin, end, limit, vs, ms, event, acc); break;
    }
}

// Final scaling of one head: one_chunk (padded < 512) or one chunk plus reduce_partials (padded >= 512, 1 thread).
inline void finish_head(const _Float16 * acc, float maximum, float sum, bool split, float * out) {
    constexpr int64_t head_dim = paged_attention_head_dim;
    alignas(64) float wide[head_dim];
    for (int64_t d = 0; d < head_dim;) {
        const size_t vl = __riscv_vsetvl_e16m4(head_dim - d);
        __riscv_vse32_v_f32m8(wide + d, __riscv_vfwcvt_f_f_v_f32m8(__riscv_vle16_v_f16m4(acc + d, vl), vl), vl);
        d += int64_t(vl);
    }
    if (!split) {
        const float inverse = sum == 0.0f ? 0.0f : 1.0f / sum;
        for (int64_t d = 0; d < head_dim;) {
            const size_t vl = __riscv_vsetvl_e32m8(head_dim - d);
            __riscv_vse32_v_f32m8(out + d, __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(wide + d, vl), inverse, vl), vl);
            d += int64_t(vl);
        }
        return;
    }
    float final_sum = 0.0f;
    std::memset(out, 0, head_dim * sizeof(float));
    if (sum != 0.0f) {
        const float initial = -INFINITY;
        const float next = fmaxf(initial, maximum);
        const float scale_old = expf(initial - next);
        const float scale_new = expf(maximum - next);
        for (int64_t d = 0; d < head_dim; ++d) {
            out[d] = __builtin_fmaf(scale_old, out[d], rounded(wide[d] * scale_new));
        }
        final_sum = __builtin_fmaf(scale_old, final_sum, rounded(sum * scale_new));
    }
    if (final_sum != 0.0f) {
        const float inverse = 1.0f / final_sum;
        for (int64_t d = 0; d < head_dim;) {
            const size_t vl = __riscv_vsetvl_e32m8(head_dim - d);
            __riscv_vse32_v_f32m8(out + d, __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(out + d, vl), inverse, vl), vl);
            d += int64_t(vl);
        }
    }
}

} // namespace ftt::ops::attention::rvv

#endif // defined(__riscv_vector) && defined(__riscv_zvfh)
