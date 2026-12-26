/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../quant/codec.h"
#include "../tensor.h"

namespace ftt::ukernels {
template <class Arch, class Encoding, class TIn, class TOut>
struct u_quant_gemm_policy {
    using accumulator_type = float;
    template <class A>
    FTT_HOST_DEVICE static float dot(float acc, const A &input, const uint8_t *weight) noexcept {
        return acc + quant::quant_codec<Encoding, Arch>::dot_block(weight, input.data(), input.stride(0));
    }
    FTT_HOST_DEVICE static float dot_q8(float acc, const uint8_t *input, const uint8_t *weight,
                                        size_t activation_offset = 0) noexcept {
        return acc + quant::quant_codec<Encoding, Arch>::dot_q8_block(weight, input, activation_offset);
    }
};
} // namespace ftt::ukernels
