/* Copyright 2025- FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "compiler_defs.h"

namespace ftt {
FTT_DEVICE_INLINE float sigmoid(float value) {
#if defined(FTT_DEVICE_PASS)
    return 1.0f / (1.0f + __expf(-value));
#else
    return 1.0f / (1.0f + __builtin_expf(-value));
#endif
}

FTT_DEVICE_INLINE float exp(float value) {
#if defined(FTT_DEVICE_PASS)
    return __expf(value);
#else
    return __builtin_expf(value);
#endif
}

FTT_DEVICE_INLINE float log(float value) {
#if defined(FTT_DEVICE_PASS)
    return __logf(value);
#else
    return __builtin_logf(value);
#endif
}

FTT_DEVICE_INLINE float fast_rotary_inverse_frequency(float theta, float exponent) {
    // The CPU evaluator's scalar-base power is not the exp/log expansion.
#if defined(FTT_ARCH_CPU)
    return __builtin_powf(theta, -exponent);
#else
    return exp(-exponent * log(theta));
#endif
}

FTT_DEVICE_INLINE float sqrt(float value) { return __builtin_sqrtf(value); }

} // namespace ftt
