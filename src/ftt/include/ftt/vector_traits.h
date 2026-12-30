/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "parallel/context.h"
#include "vector.h"

namespace ftt {

// Numerical contract for transcendental and reduction vector operations.
// `exact` preserves scalar-equivalent rounding and reduction order; `fast`
// permits target polynomial/minimax approximations, FMA contraction, and SIMD
// reduction reassociation.
enum class math_policy { exact, fast };

// Per-architecture preferred fixed-width vector geometry for element type T.
// Specialize under `arch/<vendor>/vector.h` for fixed-width SIMD ISAs
// (NEON, HVX, fixed-VLEN RVV). `generic_arch` stays scalar (lanes=1).
template <class Arch, class T>
struct native_vector_traits {
    static constexpr dim_t lanes = 1;
    static constexpr dim_t unroll = 1;
    static constexpr size_t align_bytes = alignof(T);
    static constexpr bool has_native_vector = false;
};

template <class Arch, class T>
inline constexpr dim_t native_lanes_v = native_vector_traits<Arch, T>::lanes;

template <class Arch, class T>
inline constexpr dim_t native_unroll_v = native_vector_traits<Arch, T>::unroll;

template <class Arch, class T>
inline constexpr size_t native_vector_align_v = native_vector_traits<Arch, T>::align_bytes;

template <class Arch, class T>
inline constexpr bool has_native_vector_v = native_vector_traits<Arch, T>::has_native_vector;

template <class Arch, class T>
using native_vector_t = arch_vector<Arch, T, static_cast<size_t>(native_lanes_v<Arch, T>)>;

template <class Arch, class T>
using native_vector_group_t = arch_vector<
    Arch, T,
    static_cast<size_t>(native_unroll_v<Arch, T>),
    static_cast<size_t>(native_lanes_v<Arch, T>)>;

}  // namespace ftt
