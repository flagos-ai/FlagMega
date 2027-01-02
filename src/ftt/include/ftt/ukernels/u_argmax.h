/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../parallel/context.h"

namespace ftt {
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
FTT_HOST_DEVICE inline void argmax_combine(float &best, TIndex &best_index,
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

namespace ukernels {
struct argmax_candidate {
    float value;
    dim_t index;
};

// Ordered comparison retains the first maximum, and retains the first value
// if it is NaN. This preserves the behavior of single-row native sampling.
template <class Arch, class Enable = void> struct u_ordered_argmax {
    FTT_HOST_DEVICE static dim_t scan(const float *values, dim_t count) {
        dim_t best = 0;
        for (dim_t i = 1; i < count; ++i) if (values[i] > values[best]) best = i;
        return best;
    }
};

template <class Arch> struct u_argmax {
    FTT_HOST_DEVICE static argmax_candidate scan(const float *values, dim_t begin, dim_t end) {
        argmax_candidate best{-__builtin_huge_valf(), end};
        for (dim_t i = begin; i < end; ++i) argmax_combine(best.value, best.index, values[i], i);
        return best;
    }
};
} // namespace ukernels
} // namespace ftt
