/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../tensor.h"

namespace ftt::ukernels {
// Apply decay before computing the delta. The emitted value uses the updated
// state. Each value column is independent, including during recurrent updates.
template <class Q, class K, class V, class Decay, class State>
FTT_HOST_DEVICE float u_gdn_step(const Q &query, const K &key, V value, float beta, Decay &&decay,
                                 const State &state, dim_t column) noexcept {
    float prediction = 0;
    for (dim_t i = 0; i < state.extent(0); ++i) {
        const float decayed = float(state(i, column)) * float(decay(i));
        prediction += float(key(i)) * decayed;
    }
    const float delta = beta * (float(value) - prediction);
    float result = 0;
    for (dim_t i = 0; i < state.extent(0); ++i) {
        const float decayed = float(state(i, column)) * float(decay(i));
        const float updated = decayed + float(key(i)) * delta;
        state(i, column) = static_cast<typename State::value_type>(updated);
        result += float(query(i)) * updated;
    }
    return result;
}
} // namespace ftt::ukernels
