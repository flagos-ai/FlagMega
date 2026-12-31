// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ftt/ftt.h>

namespace ftt::kernels {

// Walk each batch in group order. A multi-stream reduction distributes
// consecutive groups over independent accumulators before folding them.
template <int batch, int projections, int streams, int run, dim_t groups, dim_t concurrency, dim_t lanes, bool staged,
          class Load, class Weight, class Issue, class Wait, class Drain>
FTT_DEVICE_INLINE void staged_matmul(const bfloat16_t *activation, float (&result)[projections], Load load,
                                     Weight weight, Issue issue, Wait wait, Drain drain) {
    static_assert(streams == 0 || projections == 1);
    constexpr dim_t batch_groups = batch * concurrency;
    float partial[streams > 0 ? streams : 1] = {};
    const auto consume = [&](dim_t group, int slot) {
        bf16_run_t<run> activations[batch];
        FTT_UNROLL
        for (int i = 0; i < batch; ++i)
            activations[i] = load(activation + i * concurrency * lanes);
        activation += batch_groups * lanes;
        FTT_UNROLL
        for (int i = 0; i < batch; ++i) {
            if constexpr (streams > 0) {
                const float dot = dot_run(weight(group, slot, i, 0), activations[i], 0.0f);
                partial[(group / concurrency + i) % streams] += dot;
            } else {
                FTT_UNROLL
                for (int p = 0; p < projections; ++p)
                    result[p] = dot_run(weight(group, slot, i, p), activations[i], result[p]);
            }
        }
    };
    if constexpr (staged) {
        // Both batches enter the FIFO before consumption. Retire the oldest
        // batch first, and reuse a slot only after every lane finishes reading.
        issue(0, 0);
        issue(batch_groups, batch);
        wait();
        int slot = 0;
        for (dim_t group = 0; group < groups - 2 * batch_groups; group += batch_groups) {
            consume(group, slot);
            drain();
            issue(group + 2 * batch_groups, slot);
            wait();
            slot = batch - slot;
        }
        consume(groups - 2 * batch_groups, slot);
        wait(true);
        consume(groups - batch_groups, batch - slot);
    } else {
        // A direct load on a host reads the same weight run as the staged copy.
        for (dim_t group = 0; group < groups; group += batch_groups)
            consume(group, 0);
    }
    if constexpr (streams > 0) {
        FTT_UNROLL
        for (int i = 0; i < streams; ++i)
            result[0] += partial[i];
    }
}

} // namespace ftt::kernels
