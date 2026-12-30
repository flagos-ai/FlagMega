/* Copyright 2025- FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../vector_ops.h"
#include "../compiler_defs.h"
#include <type_traits>

#if defined(FTT_ARCH_CPU) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(FTT_ARCH_CPU) && defined(__ARM_FEATURE_SVE) \
    && (defined(__ARM_FEATURE_SVEBF16) || defined(__ARM_FEATURE_SVE_BF16)) \
    && !defined(FTT_CPU_NO_SVE_DOT)
// The two spellings: clang <= 16 writes `__ARM_FEATURE_SVE_BF16`, the ACLE
// form later compilers and GCC use is `__ARM_FEATURE_SVEBF16`.
#include <arm_sve.h>
#define FTT_CPU_SVE_DOT 1
#endif

// Arch-neutral scalar math and dtype conversion.
//
// Arch-specific overrides belong in `arch/<name>/primitive_ops.h`; this header
// holds the forms every arch can share.  Conversions are explicit because the
// Qwen3 decode path stores bf16 and accumulates in fp32, and silent promotion
// is how reduction-order bugs get introduced.

namespace ftt {

FTT_DEVICE_INLINE float to_float(float value) { return value; }

// Integer and narrow-float loads reach generated kernels as indices, masks and
// quantized payloads. A template rather than one overload per type: the
// generated code names the destination type nowhere, it relies on the loaded
// pointer's own element type.
template <class T> FTT_DEVICE_INLINE float to_float(T value) {
    return static_cast<float>(value);
}

FTT_DEVICE_INLINE float to_float(bfloat16_t value) {
#if defined(FTT_ARCH_AMD)
    unsigned short narrow;
    __builtin_memcpy(&narrow, &value, sizeof(narrow));
    const unsigned int bits = static_cast<unsigned int>(narrow) << 16;
    float result;
    __builtin_memcpy(&result, &bits, sizeof(result));
    return result;
#elif defined(FTT_ARCH_NVIDIA)
    return __bfloat162float(value);
#elif defined(FTT_DEVICE_PASS)
    return static_cast<float>(value);
#else
    // Host path: widen the stored bits.  bf16 is the top 16 bits of fp32.
    unsigned int bits = static_cast<unsigned int>(value.bits) << 16;
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

FTT_DEVICE_INLINE bfloat16_t to_bfloat16(float value) {
#if defined(FTT_ARCH_AMD)
    // Round half to even; gfx11 has no conversion instruction with this mode.
    unsigned int bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    const unsigned short narrow = value != value ? 0x7fc0u
        : static_cast<unsigned short>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    bfloat16_t result;
    __builtin_memcpy(&result, &narrow, sizeof(result));
    return result;
#elif defined(FTT_ARCH_NVIDIA)
    return __float2bfloat16_rn(value);
#elif defined(FTT_DEVICE_PASS)
    return static_cast<bfloat16_t>(value);
#else
    unsigned int bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    // Round-to-nearest-even on the discarded low half.
    const unsigned int rounded =
        bits + 0x7fffu + ((bits >> 16) & 1u);
    return bfloat16_t{static_cast<unsigned short>(rounded >> 16)};
#endif
}

FTT_DEVICE_INLINE float round_float16(float value) {
#if defined(FTT_ARCH_AMD)
    return static_cast<float>(static_cast<_Float16>(value));
#elif defined(FTT_ARCH_NVIDIA)
    return __half2float(__float2half_rn(value));
#else
    unsigned int bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    const unsigned int sign = (bits >> 16) & 0x8000u;
    const unsigned int exp = (bits >> 23) & 0xffu;
    const unsigned int frac = bits & 0x7fffffu;
    unsigned int half_bits;
    if (exp == 0xffu) {
        half_bits = sign | 0x7c00u | (frac ? 0x0200u | (frac >> 13) : 0u);
    } else if (exp > 142u) {
        half_bits = sign | 0x7c00u;
    } else if (exp < 113u) {
        if (exp < 102u) {
            half_bits = sign;
        } else {
            const unsigned int mant = 0x800000u | frac;
            const unsigned int shift = 126u - exp;
            const unsigned int round_bit = 1u << (shift - 1u);
            const unsigned int sticky = mant & (round_bit - 1u);
            unsigned int sub = mant >> shift;
            if ((mant & round_bit) && (sticky || (sub & 1u))) sub += 1u;
            half_bits = sign | sub;
        }
    } else {
        unsigned int h = ((exp - 112u) << 10) | (frac >> 13);
        const unsigned int rem = frac & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h += 1u;
        half_bits = sign | h;
    }
    const unsigned int h_sign = (half_bits & 0x8000u) << 16;
    const unsigned int h_exp = (half_bits >> 10) & 0x1fu;
    const unsigned int h_frac = half_bits & 0x3ffu;
    unsigned int out_bits;
    if (h_exp == 0u) {
        if (h_frac == 0u) {
            out_bits = h_sign;
        } else {
            unsigned int f = h_frac;
            unsigned int e = 113u;
            while ((f & 0x400u) == 0u) { f <<= 1; --e; }
            out_bits = h_sign | (e << 23) | ((f & 0x3ffu) << 13);
        }
    } else if (h_exp == 0x1fu) {
        out_bits = h_sign | 0x7f800000u | (h_frac << 13);
    } else {
        out_bits = h_sign | ((h_exp + 112u) << 23) | (h_frac << 13);
    }
    float out;
    __builtin_memcpy(&out, &out_bits, sizeof(out));
    return out;
#endif
}

FTT_DEVICE_INLINE float rsqrt(float value) {
#if defined(FTT_DEVICE_PASS)
    return __frsqrt_rn(value);
#else
    return 1.0f / __builtin_sqrtf(value);
#endif
}

FTT_DEVICE_INLINE float silu(float value) {
#if defined(FTT_DEVICE_PASS)
    return value / (1.0f + __expf(-value));
#else
    return value / (1.0f + __builtin_expf(-value));
#endif
}

// Store-side conversion.  Generated kernels compute in fp32 and store into a
// buffer whose element type the buffer plan fixed; `store_as` lets the
// generated line name the destination through the pointer it already has
// rather than repeating the dtype.
//
//     destination[offset] = ftt::store_as(destination, value);
//
// The bf16 specialization goes through `to_bfloat16` so the rounding stays
// round-to-nearest-even rather than whatever a C++ narrowing cast would do.
template <class T> FTT_DEVICE_INLINE T store_as(const T *, float value) {
    return static_cast<T>(value);
}

FTT_DEVICE_INLINE bfloat16_t store_as(const bfloat16_t *, float value) {
    return to_bfloat16(value);
}

// Element copy that preserves integer/exact payloads when source and
// destination share an element type and converts through float otherwise.
template <class T> FTT_DEVICE_INLINE T copy_as(const T *, T value) {
    return value;
}

template <class TDst, class TSrc>
FTT_DEVICE_INLINE TDst copy_as(const TDst *dst, TSrc value) {
    return store_as(dst, to_float(value));
}

// Integer counterpart of `store_as`: narrow an index/length computed in
// `dim_t` to the destination buffer's own integer type, named through the
// pointer.
//
//     destination[offset] = ftt::store_index(destination, value);
//
// `decltype(destination[0])` would be the obvious spelling, but subscripting
// yields a *reference* type, so a `static_cast` to it binds a reference
// instead of converting. Going through the pointer's element type avoids that.
template <class T, class TValue>
FTT_DEVICE_INLINE T store_index(const T *, TValue value) {
    return static_cast<T>(value);
}

FTT_DEVICE_INLINE float cpu_bf16_flush_denormal(float value) {
    unsigned int bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0u) {
        bits &= 0x80000000u;
        __builtin_memcpy(&value, &bits, sizeof(value));
    }
    return value;
}

FTT_DEVICE_INLINE float cpu_bf16_from_bits(unsigned int bits) {
    float value;
    __builtin_memcpy(&value, &bits, sizeof(value));
    return value;
}

FTT_DEVICE_INLINE float cpu_bf16_round_to_odd(double sum, double error) {
    constexpr double max_float = 0x1.fffffep+127;
    constexpr double overflow = 0x1p+128;
    constexpr double min_normal = 0x1p-126;
    if (sum >= overflow || sum <= -overflow) {
        if (sum == overflow && error < 0.0) {
            return cpu_bf16_from_bits(0x7f7fffffu);
        }
        if (sum == -overflow && error > 0.0) {
            return cpu_bf16_from_bits(0xff7fffffu);
        }
        return cpu_bf16_from_bits(sum < 0.0 ? 0xff800000u : 0x7f800000u);
    }
    if (sum > max_float) {
        return cpu_bf16_from_bits(0x7f7fffffu);
    }
    if (sum < -max_float) {
        return cpu_bf16_from_bits(0xff7fffffu);
    }
    if ((sum > -min_normal && sum < min_normal)
        || (sum == min_normal && error < 0.0)
        || (sum == -min_normal && error > 0.0)) {
        const bool negative = sum != 0.0 ? sum < 0.0 : error < 0.0;
        return cpu_bf16_from_bits(negative ? 0x80000000u : 0u);
    }
    float nearest = static_cast<float>(sum);
    const double delta = (sum - static_cast<double>(nearest)) + error;
    if (delta != 0.0) {
        unsigned int bits;
        __builtin_memcpy(&bits, &nearest, sizeof(bits));
        if ((bits & 1u) == 0u) {
            const bool increment = (delta > 0.0) != ((bits >> 31) != 0u);
            bits += increment ? 1u : -1u;
            __builtin_memcpy(&nearest, &bits, sizeof(nearest));
        }
    }
    return nearest;
}

FTT_DEVICE_INLINE float cpu_bf16_add_rno(float left, float right) {
    left = cpu_bf16_flush_denormal(left);
    right = cpu_bf16_flush_denormal(right);
    unsigned int left_bits;
    unsigned int right_bits;
    __builtin_memcpy(&left_bits, &left, sizeof(left_bits));
    __builtin_memcpy(&right_bits, &right, sizeof(right_bits));
    const bool left_nan = (left_bits & 0x7f800000u) == 0x7f800000u
        && (left_bits & 0x007fffffu) != 0u;
    const bool right_nan = (right_bits & 0x7f800000u) == 0x7f800000u
        && (right_bits & 0x007fffffu) != 0u;
    if (left_nan || right_nan) {
        return cpu_bf16_from_bits(0x7fc00000u);
    }
    const bool left_inf = (left_bits & 0x7fffffffu) == 0x7f800000u;
    const bool right_inf = (right_bits & 0x7fffffffu) == 0x7f800000u;
    if (left_inf || right_inf) {
        if (left_inf && right_inf && ((left_bits ^ right_bits) & 0x80000000u)) {
            return cpu_bf16_from_bits(0x7fc00000u);
        }
        return left_inf ? left : right;
    }
    const bool left_zero = (left_bits & 0x7fffffffu) == 0u;
    const bool right_zero = (right_bits & 0x7fffffffu) == 0u;
    if (left_zero && right_zero) {
        return cpu_bf16_from_bits((left_bits & right_bits) & 0x80000000u);
    }
    const double left_double = static_cast<double>(left);
    const double right_double = static_cast<double>(right);
    const double sum = left_double + right_double;
    const double right_virtual = sum - left_double;
    const double error = (left_double - (sum - right_virtual))
        + (right_double - right_virtual);
    if (sum == 0.0 && error == 0.0) {
        return 0.0f;
    }
    return cpu_bf16_round_to_odd(sum, error);
}

FTT_DEVICE_INLINE float cpu_bf16_mul_rno(float left, float right) {
    left = cpu_bf16_flush_denormal(left);
    right = cpu_bf16_flush_denormal(right);
    unsigned int left_bits;
    unsigned int right_bits;
    __builtin_memcpy(&left_bits, &left, sizeof(left_bits));
    __builtin_memcpy(&right_bits, &right, sizeof(right_bits));
    const bool left_nan = (left_bits & 0x7f800000u) == 0x7f800000u
        && (left_bits & 0x007fffffu) != 0u;
    const bool right_nan = (right_bits & 0x7f800000u) == 0x7f800000u
        && (right_bits & 0x007fffffu) != 0u;
    if (left_nan || right_nan) {
        return cpu_bf16_from_bits(0x7fc00000u);
    }
    const unsigned int sign = (left_bits ^ right_bits) & 0x80000000u;
    const bool left_inf = (left_bits & 0x7fffffffu) == 0x7f800000u;
    const bool right_inf = (right_bits & 0x7fffffffu) == 0x7f800000u;
    const bool left_zero = (left_bits & 0x7fffffffu) == 0u;
    const bool right_zero = (right_bits & 0x7fffffffu) == 0u;
    if ((left_inf && right_zero) || (right_inf && left_zero)) {
        return cpu_bf16_from_bits(0x7fc00000u);
    }
    if (left_inf || right_inf) {
        return cpu_bf16_from_bits(sign | 0x7f800000u);
    }
    if (left_zero || right_zero) {
        return cpu_bf16_from_bits(sign);
    }
    return cpu_bf16_round_to_odd(left * static_cast<double>(right), 0.0);
}

FTT_DEVICE_INLINE float cpu_bf16_dot_pair_rno(float accumulator,
                                               float product0, float product1) {
    // With FPCR.EBF=0, BFDOT rounds the pair sum before the accumulator add.
    const float pair = cpu_bf16_add_rno(product0, product1);
    return cpu_bf16_add_rno(accumulator, pair);
}

// The index/predicate algebra the generated kernels inherit from the shared
// TIR renderers reaches these through `codegen/cpp/expressions.py`.  They are
// templates so an index expression keeps its own integer type rather than
// silently widening or narrowing through a fixed signature.
template <class T, detail::enable_if_t<!is_fixed_dim_v<T> && !is_vector_v<T>, int> = 0> FTT_DEVICE_INLINE T max(T left, T right) {
    return left < right ? right : left;
}

template <class T, detail::enable_if_t<!is_fixed_dim_v<T> && !is_vector_v<T>, int> = 0> FTT_DEVICE_INLINE T min(T left, T right) {
    return right < left ? right : left;
}

template <class T, detail::enable_if_t<!is_vector_v<T>, int> = 0> FTT_DEVICE_INLINE T abs(T value) {
    return value < T(0) ? static_cast<T>(-value) : value;
}

// Ceiling division over non-negative operands, matching `tl.cdiv`.
template <class T> FTT_DEVICE_INLINE T cdiv(T value, T divisor) {
    return (value + divisor - T(1)) / divisor;
}

FTT_DEVICE_INLINE long long llrint(float value) {
    return static_cast<long long>(__builtin_rintf(value));
}

namespace kernels {

// Round both products before folding the adjacent pair, matching BFDOT RNO.
template <class Active, class Weight, class Source>
FTT_DEVICE_INLINE float scalar_bf16_pairs(dim_t begin, dim_t end, float accumulator,
                                          Active active, Weight weight, Source source) {
    for (dim_t base = begin; base < end; base += 2) {
        float products[2];
        int count = 0;
        for (dim_t k = base; k < base + 2 && k < end; ++k) {
            if (active(k)) products[count++] = cpu_bf16_mul_rno(weight(k), source(k));
        }
        if (count == 2) accumulator = cpu_bf16_dot_pair_rno(accumulator, products[0], products[1]);
        else if (count == 1) accumulator = cpu_bf16_add_rno(accumulator, products[0]);
    }
    return accumulator;
}

} // namespace kernels

} // namespace ftt
