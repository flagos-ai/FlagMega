/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "tensor.h"
#include "quant/codec.h"

namespace ftt::post_ops {
struct post_op_tag { static constexpr bool IsPostOp = true; };

struct identity : post_op_tag {
    template <class T, class... I>
    FTT_HOST_DEVICE constexpr T operator()(T value, const I &...) const noexcept { return value; }
};
template <class Bias> struct bias_add : post_op_tag {
    Bias bias;
    FTT_HOST_DEVICE constexpr explicit bias_add(Bias value) noexcept : bias(value) {}
    template <class T, class I>
    FTT_HOST_DEVICE constexpr auto operator()(T value, const I &index) const noexcept {
        return value + bias(index.template at<-1>());
    }
};
template <class Residual> struct residual_add : post_op_tag {
    Residual residual;
    FTT_HOST_DEVICE constexpr explicit residual_add(Residual value) noexcept : residual(value) {}
    template <class T, class I>
    FTT_HOST_DEVICE constexpr auto operator()(T value, const I &index) const noexcept {
        return value + residual(index);
    }
};
struct silu : post_op_tag {
    template <class... I>
    FTT_HOST_DEVICE float operator()(float x, const I &...) const noexcept {
        if (x >= 0) {
            return x / (1.0f + __builtin_expf(-x));
        }
        const float e = __builtin_expf(x);
        return e == 0 ? -0.0f : x * e / (1.0f + e);
    }
};
struct gelu : post_op_tag {
    template <class... I>
    FTT_HOST_DEVICE float operator()(float x, const I &...) const noexcept {
        const float factor = 0.5f * __builtin_erfcf(-x * 0.7071067811865475f);
        return factor == 0 ? -0.0f : x * factor;
    }
};
template <class Up> struct swiglu : post_op_tag {
    Up up;
    FTT_HOST_DEVICE constexpr explicit swiglu(Up value) noexcept : up(value) {}
    template <class I>
    FTT_HOST_DEVICE float operator()(float gate, const I &index) const noexcept {
        return silu{}(gate) * float(up(index));
    }
};
struct rms_acc : post_op_tag {
    float *sum_squares;
    FTT_HOST_DEVICE constexpr explicit rms_acc(float &sum) noexcept : sum_squares(&sum) {}
    template <class... I>
    FTT_HOST_DEVICE constexpr float operator()(float x, const I &...) const noexcept {
        *sum_squares += x * x;
        return x;
    }
};

template <class Q8 = quant::q8_1, class Arch = generic_arch>
struct quantize_q8 : post_op_tag {
    // Row epilogue. The output holds the packed bytes of one complete row.
    template <class Row>
    FTT_HOST_DEVICE void operator()(const Row &row, uint8_t *output) const noexcept {
        static_assert(Row::rank() == 1, "Quantize one row at a time");
        detail::require(row.stride(0) == 1 || row.size() == 0);
        quant::quant_codec<Q8, Arch>::quantize_row_q8(row.data(), output, row.size());
    }
};

template <class Op, class T, class I>
FTT_HOST_DEVICE constexpr decltype(auto) invoke(const Op &op, T value, const I &index) {
    if constexpr (std::is_invocable_v<const Op &, T, const I &>) {
        return op(value, index);
    } else {
        return op(value);
    }
}
template <class First, class Second> struct composition : post_op_tag {
    First first;
    Second second;
    template <class T, class I>
    FTT_HOST_DEVICE constexpr auto operator()(T value, const I &index) const {
        return invoke(second, invoke(first, value, index), index);
    }
};
template <class First, class Second>
FTT_HOST_DEVICE constexpr auto compose(First first, Second second) noexcept {
    return composition<First, Second>{{}, first, second};
}
template <class First, class Second, class Third, class... Rest>
FTT_HOST_DEVICE constexpr auto compose(First first, Second second, Third third, Rest... rest) noexcept {
    return compose(compose(first, second), third, rest...);
}
} // namespace ftt::post_ops

namespace ftt {
using identity_post_op = post_ops::identity;
}
