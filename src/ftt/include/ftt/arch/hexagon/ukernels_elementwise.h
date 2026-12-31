// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../ftt.h"
#include "vector.h"
#include "vector_ops.h"

namespace ftt::hexagon {

enum class elementwise_vector_op { add, mul, scale, sigmoid, silu, sigmoid_gate };

template <elementwise_vector_op Op, class L, class R, class Out>
bool try_elementwise_vectors(const L *ftt_lhs, const R *ftt_rhs, Out *ftt_result, dim_t count, float scale) {
    if constexpr (!std::is_same_v<L, float> || !std::is_same_v<R, float> || !std::is_same_v<Out, float>) {
        return false;
    } else {
        using Arch = arch::hexagon_v73;
        using Vec = arch_vector<Arch, float, 32>;
        using Vec4 = arch_vector<Arch, float, 4, 32>;
        constexpr bool Binary = Op == elementwise_vector_op::add || Op == elementwise_vector_op::mul
            || Op == elementwise_vector_op::sigmoid_gate;
        constexpr bool Batched = Op == elementwise_vector_op::sigmoid || Op == elementwise_vector_op::silu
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
            if constexpr (!Batched) {
                for (ftt::dim_t ftt_vector = ftt_begin; ftt_vector < ftt_end; ++ftt_vector) {
                    if (((ftt_vector - ftt_begin) & 31) == 0) ftt_fetch(ftt_vector + 64, ftt_end);
                    const Vec lhs = vload_unaligned<Vec, Arch>(ftt_lhs + 32 * ftt_vector);
                    Vec out{};
                    if constexpr (Op == elementwise_vector_op::add) {
                        out = vadd<Arch>(lhs, vload_unaligned<Vec, Arch>(ftt_rhs + 32 * ftt_vector));
                    } else if constexpr (Op == elementwise_vector_op::mul) {
                        out = vmul<Arch>(lhs, vload_unaligned<Vec, Arch>(ftt_rhs + 32 * ftt_vector));
                    } else {
                        out = vmul<Arch>(lhs, scale);
                    }
                    vstore_unaligned<Arch>(ftt_result + 32 * ftt_vector, out);
                }
            } else {
                // Four vectors at a time (2D vector<float, 4, 32> hides 6-cycle HVX qf32 latency).
                for (ftt::dim_t ftt_vector = ftt_begin; ftt_vector < ftt_end; ftt_vector += 4) {
                    if (((ftt_vector - ftt_begin) & 31) == 0) ftt_fetch(ftt_vector + 64, ftt_end);
                    const int ftt_count = ftt_end - ftt_vector < 4 ? int(ftt_end - ftt_vector) : 4;
                    Vec4 lhs{}, rhs{}, out{};
                    for (int i = 0; i < 4; ++i) {
                        const ftt::dim_t at = 32 * (ftt_vector + (i < ftt_count ? i : 0));
                        lhs.buffer()[i] = vload_unaligned<Vec, Arch>(ftt_lhs + at);
                        if constexpr (Op == elementwise_vector_op::sigmoid_gate) {
                            rhs.buffer()[i] = vload_unaligned<Vec, Arch>(ftt_rhs + at);
                        }
                    }
                    if constexpr (Op == elementwise_vector_op::sigmoid) {
                        out = vsigmoid<Arch, math_policy::fast>(lhs);
                    } else if constexpr (Op == elementwise_vector_op::silu) {
                        out = vsilu<Arch, math_policy::fast>(lhs);
                    } else {
                        out = vmul<Arch>(lhs, vsigmoid<Arch, math_policy::fast>(rhs));
                    }
                    for (int i = 0; i < ftt_count; ++i) {
                        vstore_unaligned<Arch>(ftt_result + 32 * (ftt_vector + i), out.buffer()[i]);
                    }
                }
            }
        });
        return true;
    }
}

}  // namespace ftt::hexagon
