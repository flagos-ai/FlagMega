// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../ftt.h"
#include "vector_ops.h"

namespace ftt::hexagon {

// Pack (beta, log-decay) for the chunked state update. The vector path
// follows the same BF16 projection and optional beta rounding boundaries.
template <int Tokens, int Heads, bool RoundBeta, bool Accurate, class Log, class Bias>
void pack_gdn_gates(const float *ftt_rows_b, const float *ftt_rows_a, const Log *ftt_gdn_a_log,
                    const Bias *ftt_gdn_dt_bias, float *ftt_chunk_gates) {
    float ftt_negative_a[Heads];
    for (ftt::dim_t value_head = 0; value_head < Heads; ++value_head)
        ftt_negative_a[value_head] = Accurate ? -__builtin_expf(ftt::to_float(ftt_gdn_a_log[value_head]))
                                               : -ftt::exp(ftt::to_float(ftt_gdn_a_log[value_head]));
    if constexpr (Heads % 32 == 0) {
    // One HVX vector per 32 heads per token: softplus = log(1 + exp(x))
    // for x <= 20 (x above), beta = sigmoid(b); the bf16 roundings as
    // the scalar ones, exp / log / sigmoid a few ulp from libm.
    alignas(128) float ftt_dt[Heads];
    for (ftt::dim_t value_head = 0; value_head < Heads; ++value_head)
        ftt_dt[value_head] = ftt::to_float(ftt_gdn_dt_bias[value_head]);
    alignas(128) float ftt_negative_a_lanes[Heads];
    for (ftt::dim_t value_head = 0; value_head < Heads; ++value_head)
        ftt_negative_a_lanes[value_head] = ftt_negative_a[value_head];
    ftt::hexagon::parallel_for(Tokens, [&](ftt::dim_t ftt_begin, ftt::dim_t ftt_end) {
        const HVX_Vector twenty = ftt::hexagon::hvx_f32(20.0f), one = ftt::hexagon::hvx_f32(1.0f);
        for (ftt::dim_t gdn_token = ftt_begin; gdn_token < ftt_end; ++gdn_token)
            for (ftt::dim_t ftt_lane = 0; ftt_lane < Heads; ftt_lane += 32) {
                const ftt::dim_t at = gdn_token * Heads + ftt_lane;
                const HVX_Vector b = ftt::hexagon::hvx_round_bf16(*reinterpret_cast<const HVX_Vector *>(ftt_rows_b + at));
                const HVX_Vector a = ftt::hexagon::hvx_round_bf16(*reinterpret_cast<const HVX_Vector *>(ftt_rows_a + at));
                const HVX_Vector x = Q6_Vsf_vadd_VsfVsf(a, *reinterpret_cast<const HVX_Vector *>(ftt_dt + ftt_lane));
                HVX_Vector v[2] = {Q6_Vsf_vmin_VsfVsf(x, twenty), Q6_V_vxor_VV(b, Q6_V_vsplat_R(static_cast<int>(0x80000000u)))};
                ftt::hexagon::hvx_exp_n(v);  // exp(min(x, 20)), exp(-b)
                HVX_Vector r[1] = {Q6_Vsf_vadd_VsfVsf(one, v[1])};
                ftt::hexagon::hvx_reciprocal_n(r);
                HVX_Vector beta = r[0];
                if constexpr (RoundBeta) beta = ftt::hexagon::hvx_round_bf16(beta);
                const HVX_Vector softplus = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, twenty), x,
                                                          ftt::hexagon::hvx_log_ge1(Q6_Vsf_vadd_VsfVsf(one, v[0])));
                const HVX_Vector log_decay = Q6_Vsf_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(ftt_negative_a_lanes + ftt_lane), softplus);
                const HVX_VectorPair pair = Q6_W_vshuff_VVR(log_decay, beta, -4);  // beta, log decay per head
                float *const dst = ftt_chunk_gates + at * 2;
                *reinterpret_cast<HVX_UVector *>(dst) = Q6_V_lo_W(pair);
                *reinterpret_cast<HVX_UVector *>(dst + 32) = Q6_V_hi_W(pair);
            }
    });
    } else {
    ftt::hexagon::parallel_for(Tokens, [&](ftt::dim_t ftt_begin, ftt::dim_t ftt_end) {
        for (ftt::dim_t gdn_token = ftt_begin; gdn_token < ftt_end; ++gdn_token) {
            const float *const ftt_hvx_b = ftt_rows_b + gdn_token * Heads;
            const float *const ftt_hvx_a = ftt_rows_a + gdn_token * Heads;
            for (ftt::dim_t value_head = 0; value_head < Heads; ++value_head) {
                const float b_projection = ftt::to_float(ftt::to_bfloat16(ftt_hvx_b[value_head]));
                const float a_projection = ftt::to_float(ftt::to_bfloat16(ftt_hvx_a[value_head]));
                float beta = ftt::sigmoid(b_projection);
                if constexpr (RoundBeta) beta = ftt::to_float(ftt::to_bfloat16(beta));
                const float decay_input = a_projection + ftt::to_float(ftt_gdn_dt_bias[value_head]);
                const float softplus = decay_input > 20.0f ? decay_input
                    : (Accurate ? __builtin_log1pf(__builtin_expf(decay_input))
                                : ftt::log(1.0f + ftt::exp(decay_input)));
                ftt_chunk_gates[(gdn_token * Heads + value_head) * 2] = beta;
                ftt_chunk_gates[(gdn_token * Heads + value_head) * 2 + 1] = ftt_negative_a[value_head] * softplus;
            }
        }
    });
    }
}

} // namespace ftt::hexagon
