/* Copyright 2025- FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "primitive_scalar.h"

namespace ftt {
// Wide load of a contiguous run of elements.
//
// A packed GEMV weight stores `Count` consecutive K values for one N. Loading
// them one at a time issues `Count` narrow loads; loading them as a single
// 16-byte transaction is measurably faster on BI-V150 (340 vs 248 GB/s on a
// pure streaming probe, 41% vs 30% of the 819 GB/s peak).
//
// `run_t` is deliberately not a vector type with arithmetic: generated kernels
// convert each element to fp32 and accumulate in a scalar, matching the
// Triton path's rounding. This only widens the *load*.
//
// The pointer must be 16-byte aligned, which the buffer plan guarantees for
// these packed weights (their alignment_bytes is 128 or more). An unaligned
// pointer would fault, so callers that cannot prove alignment must use the
// element-at-a-time path.
// Indexing must not go through memory. An `operator[]` that reinterprets the
// raw storage as `const T *` forces the compiler to give the vector an
// address, and inside a large kernel that becomes a real spill-and-reload:
// the wide load is still issued, then immediately re-read two bytes at a
// time, so the SASS ends up with *more* narrow loads than the scalar version
// (measured: 1829 -> 2655 `ml_lsa_load_ushort` on the Qwen3 package).
//
// Extracting from the 32-bit words with shifts keeps everything in registers.
// This is bf16-specific, which is why `at()` is specialized rather than
// generic: bf16 is the top half of an fp32, so widening is a shift, not a
// conversion.
template <int Count> struct bf16_run_t {
    static_assert(Count % 8 == 0,
                  "A wide bf16 run must be a whole number of 16-byte loads.");
    static constexpr int words = Count / 2;
    unsigned int word[words];

    FTT_DEVICE_INLINE float at(int index) const {
        const unsigned int packed = word[index >> 1];
        const unsigned int bits =
            (index & 1) ? (packed & 0xffff0000u) : (packed << 16);
        float value;
        __builtin_memcpy(&value, &bits, sizeof(value));
        return value;
    }
};

// Fused two-element dot step over a packed bf16 pair.
//
// `at()` hands back one element at a time as a scalar float, which forces the
// compiler to emit a bf16->fp32 convert per element and then a separate FMA:
// the Qwen3 megakernel showed 7653 `ml_cvt_f32_bf16` beside 6802
// `ml_fma_f32` and **zero** `ml_dot2_add_f32_bf16`. The device has a packed
// form that does two multiply-accumulates straight from bf16 pairs, which
// halves the instruction count for the same arithmetic -- and that matters
// here because this consumer is bound by issue slots, not flops.
//
// Precision is preserved exactly: the products and the accumulation happen in
// fp32, verified bit-exact against unpack-then-fp32-FMA over 256 assorted
// bf16 patterns including denormals and negatives. That contract is
// load-bearing -- an earlier attempt to form products in bf16 broke a test
// asserting rtol=0, atol=0.
//
// `word` is a packed pair already, so this is a reinterpret, not a shuffle.
template <int Count>
FTT_DEVICE_INLINE float dot2_step(const bf16_run_t<Count> &lhs,
                                  const bf16_run_t<Count> &rhs,
                                  int pair,
                                  float accumulator) {
#if defined(FTT_DEVICE_PASS) && defined(FTT_ARCH_ILUVATAR)
    return ftt::arch::bf16_pair_dot(lhs.word[pair], rhs.word[pair],
                                    accumulator);
#else
    const int index = pair * 2;
    return accumulator + lhs.at(index) * rhs.at(index)
           + lhs.at(index + 1) * rhs.at(index + 1);
#endif
}

// Whole-run dot: `accumulator + sum_i lhs[i] * rhs[i]` over all Count
// elements, products widened to fp32, accumulation in fp32.
//
// On an SVE-BF16 host each hardware vector of the run becomes one BFDOT into
// a zeroed fp32 vector accumulator, folded horizontally once per call.  The
// pair products stay exact (they are the same two bf16 widened multiplies);
// only the addition order moves -- pair sums form first and the lane order is
// a tree rather than the strictly serial chain -- so the result differs from
// the pair walk at fp32-ulp level, orders of magnitude below the bf16
// reference tolerance the end-to-end checks gate on.  Compile with
// -DFTT_CPU_NO_SVE_DOT (build.py: FLAGMEGA_CPU_SVE_DOT=0) for the
// bit-identical serial form.
//
// The fallback is exactly the ascending `dot2_step` walk the call sites used
// to spell inline, so every non-SVE build -- including the device compilers
// -- keeps today's bit-identical codegen.
template <int Count>
FTT_DEVICE_INLINE float dot_run(const bf16_run_t<Count> &lhs,
                                const bf16_run_t<Count> &rhs,
                                float accumulator) {
#if defined(FTT_CPU_SVE_DOT)
    svfloat32_t vector_accumulator = svdup_f32(0.0f);
    const int lanes = static_cast<int>(svcnth());
    for (int base = 0; base < Count; base += lanes) {
        // Load the packed bf16 pairs as u32 words and bit-reinterpret them into
        // bf16 vectors. clang-19 -O2 miscompiles svld1_bf16 from a
        // reinterpret_cast word array once this always-inline run folds into a
        // single-vector loop (lanes past the first word read garbage); the u32
        // load plus svreinterpret_bf16_u32 is bit-identical and stable.
        const svbool_t active_words =
            svwhilelt_b32(static_cast<uint64_t>(base / 2),
                          static_cast<uint64_t>(Count / 2));
        const svuint32_t lhs_words = svld1_u32(active_words, lhs.word + base / 2);
        const svuint32_t rhs_words = svld1_u32(active_words, rhs.word + base / 2);
        vector_accumulator = svbfdot_f32(
            vector_accumulator,
            svreinterpret_bf16_u32(lhs_words),
            svreinterpret_bf16_u32(rhs_words));
    }
    return accumulator
           + svaddv_f32(svptrue_b32(), vector_accumulator);
#else
    float value = accumulator;
    FTT_UNROLL
    for (int pair = 0; pair < Count / 2; ++pair)
        value = dot2_step(lhs, rhs, pair, value);
    return value;
#endif
}

// Load `Count` contiguous bf16 as 16-byte transactions.
//
// This is the second half of the physical-order story. Walking the payload in
// physical order makes adjacent *threads* read adjacent bytes, which fixes
// coalescing; giving each thread a contiguous *chunk* is what lets the
// hardware issue wide loads instead of one 2-byte load per element. Measured
// over an identical 1.07 GB span: 1 element per thread per step reaches
// 95.9 GB/s, 8 elements per thread (one 16-byte load) reaches 376.1 GB/s --
// 3.9x, and the only difference is the load width.
//
// The pointer must be 16-byte aligned. The packed weights are (their run bases
// are multiples of 32 bytes), but a caller that cannot prove it must use the
// element-at-a-time path instead; an unaligned wide load faults.
template <int Count>
FTT_DEVICE_INLINE bf16_run_t<Count> load_run(const bfloat16_t *source) {
    bf16_run_t<Count> value;
    FTT_UNROLL
    for (int i = 0; i < Count / 8; ++i) {
#if defined(FTT_ARCH_ESPRESSIF_ESP32P4) || defined(FTT_ARCH_SPACEMIT_K3)
        __builtin_memcpy(&value.word[i * 4], source + i * 8, 16);
#elif defined(FTT_ARCH_HEXAGON)
        // No CUDA vector types: a 16-byte copy, which the compiler lowers to a wide load.
        __builtin_memcpy(&value.word[i * 4], reinterpret_cast<const unsigned char *>(source) + i * 16, 16);
#else
        float4 wide = reinterpret_cast<const float4 *>(source)[i];
        __builtin_memcpy(&value.word[i * 4], &wide, sizeof(wide));
#endif
    }
    return value;
}

// One adjacent bf16 pair as a single 4-byte transaction.
//
// `dot2_step` reads `bf16_run_t::word`, and a run is a whole number of 16-byte
// loads (`Count % 8 == 0`), so it cannot express a lone pair. A walk that
// gives each thread two adjacent elements rather than eight needs this: the
// pair is already packed in memory, so the load is the whole conversion, and
// the result feeds `arch::bf16_pair_dot` directly for one instruction per two
// multiply-accumulates instead of two converts and two FMAs.
//
// The pointer must be 4-byte aligned, which an even element index gives.
//
// This is a pointer cast rather than a `__builtin_memcpy` of four bytes, which
// is not a stylistic choice: memcpy here compiles to *two* `ml_lsa_load_ushort`
// plus packing moves rather than one `ml_lsa_load_dword` on this target,
// verified on an isolated kernel holding both forms. Emitting the pair as two
// 2-byte loads defeats the entire point, and it is invisible in the generated
// C++ -- only the device assembly shows it.
FTT_DEVICE_INLINE unsigned int load_pair(const bfloat16_t *source) {
    return *reinterpret_cast<const unsigned int *>(source);
}

// Two multiply-accumulates from a pair of packed bf16 pairs.
//
// The same arithmetic and the same rounding as `dot2_step`, for callers
// holding bare packed words rather than a `bf16_run_t`.
FTT_DEVICE_INLINE float pair_dot_step(unsigned int lhs, unsigned int rhs,
                                      float accumulator) {
#if defined(FTT_DEVICE_PASS) && defined(FTT_ARCH_ILUVATAR)
    return ftt::arch::bf16_pair_dot(lhs, rhs, accumulator);
#else
    bf16_run_t<8> l{}, r{};
    l.word[0] = lhs;
    r.word[0] = rhs;
    return accumulator + l.at(0) * r.at(0) + l.at(1) * r.at(1);
#endif
}

// Same run, loaded as 4-byte transactions instead of one 16-byte transaction.
//
// Load *width* and loads *in flight* are separate knobs on this device and
// pull in opposite directions: a 128-bit load is capped near one instruction
// per cycle per MP (~46% of the 819 GB/s per-die peak) while 32-bit loads
// reach ~82%, because four of them issue in the same window. One `load_run`
// is a single in-flight transaction where this is four, at four times the
// issue slots.
//
// Measured on the Qwen3 decode package: **exactly neutral**, 10.380 vs
// 10.378 ms/token. The width advantage is real on a streaming probe but does
// not reach this kernel, whose grid-barrier megakernel is pinned to 16 CTAs
// (1 per MP) -- the regime where the vendor's own analysis has 128-bit loads
// ahead. Kept because it costs nothing and the ordering inverts with
// occupancy, so a higher-occupancy caller may want it; selected by
// `FLAGMEGA_CPP_NARROW_LOADS`, off by default.
//
// Alignment requirement is 4 bytes rather than 16, so this also covers runs
// whose base the buffer plan only aligns to a payload boundary.
template <int Count>
FTT_DEVICE_INLINE bf16_run_t<Count> load_run_narrow(const bfloat16_t *source) {
    bf16_run_t<Count> value;
    const unsigned int *words =
        reinterpret_cast<const unsigned int *>(source);
    FTT_UNROLL
    for (int i = 0; i < Count / 2; ++i) {
        value.word[i] = words[i];
    }
    return value;
}

// Argmax reduction step, matching `torch.argmax` exactly.
//
// Three rules, all of which the generated kernels depend on:
//   * NaN precedes every numeric value.
//   * A tie -- including two NaNs and two equal infinities -- selects the
//     lower *logical* index, not the lower owner id. A distributed argmax
//     merges partials in owner order, so breaking ties by arrival order would
//     make the result depend on the mesh layout.
//   * `best` is updated in place so a caller can fold a sequence of
//     candidates without naming an accumulator type.
// `TCandidate` is separate from `TIndex` so a candidate index of a different
// integer width (an `int` partial read beside a `dim_t` accumulator) converts
// at the call rather than failing to deduce.
template <class TIndex, class TCandidate>
FTT_DEVICE_INLINE void argmax_combine(float &best, TIndex &best_index,
                                      float value, TCandidate candidate) {
    const TIndex index = static_cast<TIndex>(candidate);
    const bool best_nan = best != best;
    const bool value_nan = value != value;
    const bool tied = (best == value) || (best_nan && value_nan);
    const bool keep_best = (best_nan && !value_nan)
                           || (!value_nan && best > value)
                           || (tied && best_index < index);
    if (!keep_best) {
        best = value;
        best_index = index;
    }
}

} // namespace ftt
