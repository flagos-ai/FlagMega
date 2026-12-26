// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../ftt.h"
#include "vector_ops.h"

namespace ftt::hexagon {

enum class elementwise_vector_op { add, mul, scale, sigmoid, silu, sigmoid_gate };

template <elementwise_vector_op Op, class L, class R, class Out>
bool try_elementwise_vectors(const L *ftt_lhs, const R *ftt_rhs, Out *ftt_result, dim_t count, float scale) {
    if constexpr (!std::is_same_v<L, float> || !std::is_same_v<R, float> || !std::is_same_v<Out, float>) {
        return false;
    } else {
        constexpr bool Binary = Op == elementwise_vector_op::add || Op == elementwise_vector_op::mul
            || Op == elementwise_vector_op::sigmoid_gate;
        ftt::hexagon::parallel_for(count / 32, [&](ftt::dim_t ftt_begin, ftt::dim_t ftt_end) {
            // Operands into L2 ahead: 32 vectors (4 KB) per fetch, 64 vectors ahead.
            auto ftt_fetch = [&](ftt::dim_t from, ftt::dim_t end) {
                if (from >= end) return;
                const uint64_t bytes = uint64_t((end - from < 32 ? end - from : 32) * 128);
                Q6_l2fetch_AP(const_cast<float *>(ftt_lhs + 32 * from), (bytes << 32) | (bytes << 16) | 1u);
                if constexpr (Binary)
                    Q6_l2fetch_AP(const_cast<float *>(ftt_rhs + 32 * from), (bytes << 32) | (bytes << 16) | 1u);
            };
            ftt_fetch(ftt_begin, ftt_end);
            ftt_fetch(ftt_begin + 32, ftt_end);
            if constexpr (Op == elementwise_vector_op::add) {
            for (ftt::dim_t ftt_vector = ftt_begin; ftt_vector < ftt_end; ++ftt_vector) {
                if (((ftt_vector - ftt_begin) & 31) == 0) ftt_fetch(ftt_vector + 64, ftt_end);
                const HVX_Vector lhs = *reinterpret_cast<const HVX_UVector *>(ftt_lhs + 32 * ftt_vector);
                const HVX_Vector rhs = *reinterpret_cast<const HVX_UVector *>(ftt_rhs + 32 * ftt_vector);
                *reinterpret_cast<HVX_UVector *>(ftt_result + 32 * ftt_vector) = Q6_Vsf_vadd_VsfVsf(lhs, rhs);
            }
            } else if constexpr (Op == elementwise_vector_op::mul) {
            for (ftt::dim_t ftt_vector = ftt_begin; ftt_vector < ftt_end; ++ftt_vector) {
                if (((ftt_vector - ftt_begin) & 31) == 0) ftt_fetch(ftt_vector + 64, ftt_end);
                const HVX_Vector lhs = *reinterpret_cast<const HVX_UVector *>(ftt_lhs + 32 * ftt_vector);
                const HVX_Vector rhs = *reinterpret_cast<const HVX_UVector *>(ftt_rhs + 32 * ftt_vector);
                *reinterpret_cast<HVX_UVector *>(ftt_result + 32 * ftt_vector) = Q6_Vsf_vmpy_VsfVsf(lhs, rhs);
            }
            } else if constexpr (Op == elementwise_vector_op::scale) {
            const HVX_Vector ftt_sc = ftt::hexagon::hvx_f32(scale);
            for (ftt::dim_t ftt_vector = ftt_begin; ftt_vector < ftt_end; ++ftt_vector) {
                if (((ftt_vector - ftt_begin) & 31) == 0) ftt_fetch(ftt_vector + 64, ftt_end);
                const HVX_Vector lhs = *reinterpret_cast<const HVX_UVector *>(ftt_lhs + 32 * ftt_vector);
                *reinterpret_cast<HVX_UVector *>(ftt_result + 32 * ftt_vector) = Q6_Vsf_vmpy_VsfVsf(lhs, ftt_sc);
            }
            } else if constexpr (Op == elementwise_vector_op::sigmoid) {
            for (ftt::dim_t ftt_vector = ftt_begin; ftt_vector < ftt_end; ftt_vector += 4) {
                if (((ftt_vector - ftt_begin) & 31) == 0) ftt_fetch(ftt_vector + 64, ftt_end);
                const int ftt_count = ftt_end - ftt_vector < 4 ? int(ftt_end - ftt_vector) : 4;
                HVX_Vector val[4];
                for (int i = 0; i < 4; ++i)
                    val[i] = *reinterpret_cast<const HVX_UVector *>(ftt_lhs + 32 * (ftt_vector + (i < ftt_count ? i : 0)));
                ftt::hexagon::hvx_sigmoid_n(val);
                for (int i = 0; i < ftt_count; ++i)
                    *reinterpret_cast<HVX_UVector *>(ftt_result + 32 * (ftt_vector + i)) = val[i];
            }
            } else if constexpr (Op == elementwise_vector_op::silu) {
            for (ftt::dim_t ftt_vector = ftt_begin; ftt_vector < ftt_end; ftt_vector += 4) {
                if (((ftt_vector - ftt_begin) & 31) == 0) ftt_fetch(ftt_vector + 64, ftt_end);
                const int ftt_count = ftt_end - ftt_vector < 4 ? int(ftt_end - ftt_vector) : 4;
                HVX_Vector lhs[4], value[4];
                for (int i = 0; i < 4; ++i)
                    lhs[i] = *reinterpret_cast<const HVX_UVector *>(ftt_lhs + 32 * (ftt_vector + (i < ftt_count ? i : 0)));
                ftt::hexagon::hvx_sigmoid_gate_n(value, lhs, lhs);
                for (int i = 0; i < ftt_count; ++i)
                    *reinterpret_cast<HVX_UVector *>(ftt_result + 32 * (ftt_vector + i)) = value[i];
            }
            } else {
            // Four vectors at a time (independent chains; per lane hvx_silu's arithmetic).
            for (ftt::dim_t ftt_vector = ftt_begin; ftt_vector < ftt_end; ftt_vector += 4) {
                if (((ftt_vector - ftt_begin) & 31) == 0) ftt_fetch(ftt_vector + 64, ftt_end);
                const int ftt_count = ftt_end - ftt_vector < 4 ? int(ftt_end - ftt_vector) : 4;
                HVX_Vector lhs[4], rhs[4], value[4];
                for (int i = 0; i < 4; ++i) {
                    const ftt::dim_t at = 32 * (ftt_vector + (i < ftt_count ? i : 0));
                    lhs[i] = *reinterpret_cast<const HVX_UVector *>(ftt_lhs + at);
                    rhs[i] = *reinterpret_cast<const HVX_UVector *>(ftt_rhs + at);
                }
                ftt::hexagon::hvx_sigmoid_gate_n(value, lhs, rhs);
                for (int i = 0; i < ftt_count; ++i)
                    *reinterpret_cast<HVX_UVector *>(ftt_result + 32 * (ftt_vector + i)) = value[i];
            }
            }
        });
        return true;
    }
}

} // namespace ftt::hexagon
