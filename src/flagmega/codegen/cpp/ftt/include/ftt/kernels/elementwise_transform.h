/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../math_ops.h"
#include "../ukernels/u_elementwise.h"

namespace ftt::kernels {
enum class elementwise_op {
    add, mul, div, sigmoid, ple_gate_arm, signed_root_sigmoid, scale, silu, silu_worker, silu_accurate, elu, cast
};

template <elementwise_op Op>
FTT_DEVICE_INLINE float elementwise_value(float lhs, float rhs = 0.0f) {
    if constexpr (Op == elementwise_op::add) return lhs + rhs;
    if constexpr (Op == elementwise_op::mul || Op == elementwise_op::scale) return lhs * rhs;
    if constexpr (Op == elementwise_op::div) return lhs / rhs;
    if constexpr (Op == elementwise_op::sigmoid) return ftt::sigmoid(lhs);
    if constexpr (Op == elementwise_op::ple_gate_arm) {
        const float sign = lhs > 0.0f ? 1.0f : (lhs < 0.0f ? -1.0f : 0.0f);
        return ftt::sigmoid(sign * __builtin_sqrtf(__builtin_fmaxf(__builtin_fabsf(lhs), rhs)));
    }
    if constexpr (Op == elementwise_op::signed_root_sigmoid) {
        const float root = __builtin_sqrtf(__builtin_fmaxf(__builtin_fabsf(lhs), 1e-6f));
        return ftt::sigmoid(lhs > 0.0f ? root : (lhs < 0.0f ? -root : 0.0f));
    }
    if constexpr (Op == elementwise_op::silu) return lhs * ftt::sigmoid(lhs);
    if constexpr (Op == elementwise_op::silu_worker) return lhs / (1.0f + ftt::exp(-lhs));
    if constexpr (Op == elementwise_op::silu_accurate) return lhs / (1.0f + __builtin_expf(-lhs));
    if constexpr (Op == elementwise_op::elu) return lhs < 0.0f ? __builtin_expf(lhs) - 1.0f : lhs;
    return lhs;
}

template <bool Silu, class Arch>
FTT_HOST_DEVICE void sigmoid_span(const float *source, float *target, dim_t count, const float *gate = nullptr) {
    ukernels::u_sigmoid_span<Arch>::template apply<Silu>(source, target, count, gate);
}
} // namespace ftt::kernels
