/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "compiler_defs.h"
#include <stdint.h>

namespace ftt {
namespace detail {
template <class To, class From>
FTT_HOST_DEVICE inline To copy_bits(From from) noexcept {
    static_assert(sizeof(To) == sizeof(From), "Bit casts require equal widths");
    To result;
    __builtin_memcpy(&result, &from, sizeof(result));
    return result;
}

FTT_HOST_DEVICE constexpr uint32_t round_shift_even(uint32_t value, unsigned shift) noexcept {
    const auto halfway = uint32_t{1} << (shift - 1);
    return (value + halfway - 1 + ((value >> shift) & 1u)) >> shift;
}

FTT_HOST_DEVICE inline float small_float(unsigned sign, unsigned exponent, unsigned mantissa,
                                         unsigned mantissa_bits, int bias) noexcept {
    if (exponent == 0 && mantissa == 0) {
        return copy_bits<float>(uint32_t(sign) << 31);
    }
    int power = int(exponent) - bias;
    const unsigned hidden = 1u << mantissa_bits;
    if (exponent == 0) {
        ++power;
        while (mantissa < hidden) {
            mantissa <<= 1;
            --power;
        }
    }
    return copy_bits<float>((uint32_t(sign) << 31) | (uint32_t(power + 127) << 23) |
                            ((mantissa & (hidden - 1)) << (23 - mantissa_bits)));
}
} // namespace detail

FTT_HOST_DEVICE inline uint16_t f32_to_bf16(float value) noexcept {
    const auto bits = detail::copy_bits<uint32_t>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return uint16_t((bits >> 16) | 0x0040u);
    }
    return uint16_t(detail::round_shift_even(bits, 16));
}
FTT_HOST_DEVICE inline float bf16_to_f32(uint16_t value) noexcept {
    return detail::copy_bits<float>(uint32_t(value) << 16);
}
FTT_HOST_DEVICE inline uint16_t f32_to_f16(float value) noexcept {
    const auto bits = detail::copy_bits<uint32_t>(value);
    const uint16_t sign = uint16_t((bits >> 16) & 0x8000u);
    const unsigned exponent = (bits >> 23) & 255u;
    const uint32_t mantissa = bits & 0x7fffffu;
    if (exponent >= 143) {
        const auto nan = exponent == 255 && mantissa != 0;
        return uint16_t(sign | 0x7c00u | (nan ? ((mantissa >> 13) | 0x0200u) : 0));
    }
    if (exponent >= 113) {
        return uint16_t(sign | (((exponent - 112) << 10) + detail::round_shift_even(mantissa, 13)));
    }
    if (exponent < 102) {
        return sign;
    }
    return uint16_t(sign | detail::round_shift_even(mantissa | 0x800000u, 126 - exponent));
}
FTT_HOST_DEVICE inline float f16_to_f32(uint16_t value) noexcept {
    const auto exponent = (value >> 10) & 31u;
    const auto mantissa = value & 1023u;
    if (exponent == 31) {
        return detail::copy_bits<float>((uint32_t(value & 0x8000u) << 16) | 0x7f800000u | (mantissa << 13));
    }
    return detail::small_float(value >> 15, exponent, mantissa, 10, 15);
}
FTT_HOST_DEVICE inline float fp8_e4m3_to_f32(uint8_t value) noexcept {
    // E4M3FN reserves 0x7f and 0xff for NaN and has no infinity.
    if ((value & 127u) == 127u) {
        return detail::copy_bits<float>((uint32_t(value & 128u) << 24) | 0x7fc00000u);
    }
    return detail::small_float(value >> 7, (value >> 3) & 15u, value & 7u, 3, 7);
}
FTT_HOST_DEVICE inline float fp8_e5m2_to_f32(uint8_t value) noexcept {
    return f16_to_f32(uint16_t(value) << 8);
}
FTT_HOST_DEVICE inline float fp4_e2m1_to_f32(uint8_t value) noexcept {
    return detail::small_float((value >> 3) & 1u, (value >> 1) & 3u, value & 1u, 1, 1);
}

struct f16 {
    uint16_t bits{};
    FTT_HOST_DEVICE constexpr f16() noexcept = default;
    FTT_HOST_DEVICE explicit f16(float value) noexcept : bits(f32_to_f16(value)) {}
    FTT_HOST_DEVICE explicit operator float() const noexcept { return f16_to_f32(bits); }
};
struct bf16 {
    uint16_t bits{};
    FTT_HOST_DEVICE constexpr bf16() noexcept = default;
    FTT_HOST_DEVICE explicit bf16(float value) noexcept : bits(f32_to_bf16(value)) {}
    FTT_HOST_DEVICE explicit operator float() const noexcept { return bf16_to_f32(bits); }
};
struct fp8_e4m3 {
    uint8_t bits{};
    FTT_HOST_DEVICE explicit operator float() const noexcept { return fp8_e4m3_to_f32(bits); }
};
struct fp8_e5m2 {
    uint8_t bits{};
    FTT_HOST_DEVICE explicit operator float() const noexcept { return fp8_e5m2_to_f32(bits); }
};
struct fp4_e2m1 {
    uint8_t bits{};
    FTT_HOST_DEVICE explicit operator float() const noexcept { return fp4_e2m1_to_f32(bits); }
};
struct int4x2 { uint8_t bits{}; };
} // namespace ftt
