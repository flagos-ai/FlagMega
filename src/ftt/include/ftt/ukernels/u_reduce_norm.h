/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../tensor_ops.h"
#include "../tensor_vector.h"
#include "../vector_ops.h"

namespace ftt::ukernels {
template <class Arch> struct u_affine_norm_row {
    template <dim_t Width, math_policy Policy = math_policy::exact, class Src, class Scale, class Bias, class Res>
    FTT_HOST_DEVICE static void apply(const Src *source, const Scale *scale, const Bias *bias,
                                      Res *result, float mean, float inverse_std) {
        if constexpr (detail::is_same<Src, float>::value && detail::is_same<Scale, float>::value &&
                      detail::is_same<Bias, float>::value && detail::is_same<Res, float>::value &&
                      native_lanes_v<Arch, float> > 1) {
            using Vec = native_vector_t<Arch, float>;
            for_each_vector_chunk<Arch, float>(
                Width,
                [&](dim_t col) {
                    const Vec x = vload_unaligned<Vec, Arch>(source + col);
                    const Vec s = vload_unaligned<Vec, Arch>(scale + col);
                    const Vec b = vload_unaligned<Vec, Arch>(bias + col);
                    const Vec normalized = vmul<Arch>(vsub<Arch>(x, mean), inverse_std);
                    if constexpr (Policy == math_policy::fast) {
                        vstore_unaligned<Arch>(result + col, vfma<Arch>(normalized, s, b));
                    } else {
                        vstore_unaligned<Arch>(result + col, vadd<Arch>(vmul<Arch>(normalized, s), b));
                    }
                },
                [&](dim_t col) {
                    const float normalized = (source[col] - mean) * inverse_std;
                    result[col] = normalized * scale[col] + bias[col];
                });
        } else {
            for (dim_t col = 0; col < Width; ++col) {
                const float normalized = (float(source[col]) - mean) * inverse_std;
                result[col] = static_cast<Res>(normalized * float(scale[col]) + float(bias[col]));
            }
        }
    }
};

template <class In, class T, class Combine>
FTT_HOST_DEVICE constexpr T u_reduce(const In &input, T seed, Combine &&combine) {
    apply(input.shape(), [&](const auto &i) { seed = combine(seed, input(i)); });
    return seed;
}

struct moments {
    float mean = 0;
    float centered_sum = 0;
    float square_sum = 0;
};

// Overflow-safe moments: uses per-lane parallel Welford + Chan merge when Arch
// provides native SIMD vectors, keeping finite mean / zero variance even on
// near-FLT_MAX inputs such as {0x1p127f, ...}.
template <class Arch = generic_arch, class In>
FTT_HOST_DEVICE moments u_moments(const In &input) noexcept {
    if constexpr (In::rank() == 1 && detail::is_same<detail::remove_cvref_t<typename In::value_type>, float>::value &&
                  native_lanes_v<Arch, float> > 1) {
        if (input.stride(0) == 1 && input.extent(0) > 0) {
            using Vec = native_vector_t<Arch, float>;
            constexpr dim_t kLanes = native_lanes_v<Arch, float>;
            const dim_t n = input.extent(0);
            const float *data = input.data();
            Vec mean_v = Vec::from_scalar(0.0f);
            Vec m2_v = Vec::from_scalar(0.0f);
            Vec sq_v = Vec::from_scalar(0.0f);
            size_t vec_count = 0;
            moments tail;
            size_t tail_count = 0;
            for_each_vector_chunk<Arch, float>(
                n,
                [&](dim_t i) {
                    ++vec_count;
                    const float inv_c = 1.0f / float(vec_count);
                    const Vec x = vload_unaligned<Vec, Arch>(data + i);
                    const Vec delta = vsub<Arch>(x, mean_v);
                    mean_v = vadd<Arch>(mean_v, vmul<Arch>(delta, inv_c));
                    const Vec delta2 = vsub<Arch>(x, mean_v);
                    m2_v = vfma<Arch>(delta, delta2, m2_v);
                    sq_v = vfma<Arch>(x, x, sq_v);
                },
                [&](dim_t i) {
                    const float x = data[i];
                    const float delta = x - tail.mean;
                    tail.mean += delta / float(++tail_count);
                    tail.centered_sum += delta * (x - tail.mean);
                    tail.square_sum += x * x;
                });
            moments stats;
            size_t count = 0;
            auto merge_state = [&](size_t nb, float mb, float m2b) {
                if (nb == 0) return;
                if (count == 0) {
                    count = nb;
                    stats.mean = mb;
                    stats.centered_sum = m2b;
                    return;
                }
                const size_t total = count + nb;
                const float delta = mb - stats.mean;
                const float weight = float(nb) / float(total);
                stats.mean += delta * weight;
                stats.centered_sum += m2b + delta * delta * (float(count) * weight);
                count = total;
            };
            if (vec_count > 0) {
                for (dim_t lane = 0; lane < kLanes; ++lane) {
                    merge_state(vec_count, mean_v(lane), m2_v(lane));
                }
            }
            merge_state(tail_count, tail.mean, tail.centered_sum);
            stats.square_sum = vreduce_sum<Arch, float>(sq_v, tail.square_sum);
            return stats;
        }
    }
    moments stats;
    size_t count = 0;
    apply(input.shape(), [&](const auto &i) {
        const float x = float(input(i));
        const float delta = x - stats.mean;
        stats.mean += delta / float(++count);
        stats.centered_sum += delta * (x - stats.mean);
        stats.square_sum += x * x;
    });
    return stats;
}

// Stable row softmax. Fully masked rows (all -infinity) produce zeros; NaN rows
// propagate NaN consistently across scalar and SIMD paths.
template <class Arch = generic_arch, math_policy Policy = math_policy::exact, class In, class Out>
FTT_HOST_DEVICE void u_softmax(const In &input, const Out &output) noexcept {
    detail::require(input.shape() == output.shape());
    if (input.empty()) {
        return;
    }
    constexpr float kPosInf = __builtin_huge_valf();
    constexpr float kNegInf = -__builtin_huge_valf();
    if constexpr (In::rank() == 1 && Out::rank() == 1 &&
                  detail::is_same<detail::remove_cvref_t<typename In::value_type>, float>::value &&
                  detail::is_same<detail::remove_cvref_t<typename Out::value_type>, float>::value &&
                  native_lanes_v<Arch, float> > 1) {
        if (input.stride(0) == 1 && output.stride(0) == 1) {
            using Vec = native_vector_t<Arch, float>;
            const dim_t n = input.extent(0);
            const float *src = input.data();
            float *dst = output.data();
            bool has_nan = false;
            Vec peak_v = Vec::from_scalar(kNegInf);
            float peak_s = kNegInf;
            for_each_vector_chunk<Arch, float>(
                n,
                [&](dim_t i) {
                    const Vec x = vload_unaligned<Vec, Arch>(src + i);
                    for (dim_t lane = 0; lane < native_lanes_v<Arch, float>; ++lane) {
                        if (!(src[i + lane] == src[i + lane])) has_nan = true;
                    }
                    peak_v = vmax<Arch>(peak_v, x);
                },
                [&](dim_t i) {
                    const float x = src[i];
                    if (!(x == x)) has_nan = true;
                    peak_s = x > peak_s ? x : peak_s;
                });
            if (has_nan) {
                tfill(output, __builtin_nanf(""));
                return;
            }
            const float peak = vreduce_max<Arch, float>(peak_v, peak_s);
            if (peak == kNegInf) {
                tfill(output, 0.0f);
                return;
            }
            if (peak != kPosInf) {
                Vec sum_v = Vec::from_scalar(0.0f);
                float sum_s = 0.0f;
                for_each_vector_chunk<Arch, float>(
                    n,
                    [&](dim_t i) {
                        const Vec x = vload_unaligned<Vec, Arch>(src + i);
                        Vec e = vexp<Arch, Policy>(vsub<Arch>(x, peak));
                        // Force -inf masked lanes to exact 0 even under clamped fast exp approximations.
                        for (dim_t lane = 0; lane < native_lanes_v<Arch, float>; ++lane) {
                            if (src[i + lane] == kNegInf) e(lane) = 0.0f;
                        }
                        vstore_unaligned<Arch>(dst + i, e);
                        sum_v = vadd<Arch>(sum_v, e);
                    },
                    [&](dim_t i) {
                        const float e = src[i] == kNegInf ? 0.0f : __builtin_expf(src[i] - peak);
                        dst[i] = e;
                        sum_s += e;
                    });
                const float inv_sum = 1.0f / vreduce_sum<Arch, float>(sum_v, sum_s);
                for_each_vector_chunk<Arch, float>(
                    n,
                    [&](dim_t i) {
                        vstore_unaligned<Arch>(dst + i, vmul<Arch>(vload_unaligned<Vec, Arch>(dst + i), inv_sum));
                    },
                    [&](dim_t i) { dst[i] *= inv_sum; });
                return;
            }
        }
    }
    bool has_nan = false;
    float peak = kNegInf;
    for (dim_t i = 0; i < input.extent(0); ++i) {
        const float value = float(input(i));
        if (!(value == value)) {
            has_nan = true;
        } else if (value > peak) {
            peak = value;
        }
    }
    if (has_nan) {
        tfill(output, __builtin_nanf(""));
        return;
    }
    if (peak == kNegInf) {
        tfill(output, 0);
        return;
    }
    const auto exp_at = [&](dim_t i) {
        const float value = float(input(i));
        if (peak == kPosInf) return float(value == peak);
        return value == kNegInf ? 0.0f : __builtin_expf(value - peak);
    };
    float sum = 0;
    for (dim_t i = 0; i < input.extent(0); ++i) {
        sum += exp_at(i);
    }
    for (dim_t i = 0; i < input.extent(0); ++i) {
        output(i) = static_cast<typename Out::value_type>(exp_at(i) / sum);
    }
}
}  // namespace ftt::ukernels
