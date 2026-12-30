/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/dtype.h>
#include <ftt/vector_ops.h>

namespace ftt::kernels {

// Computes one row of unnormalized attention. Softmax probability rounding
// takes place relative to the running maximum of each complete key block.
template<class Arch, int Width, int Block, bool RoundProbability, class Query, class Key, class Store>
void online_attention(Query query, Key row, dim_t begin, dim_t end, dim_t value_offset, float scale,
                      float &maximum, float &sum, Store store) {
    float q[Width], result[Width]{};
    for (int i = 0; i < Width; ++i) q[i] = query(i) * scale;
    maximum = -__builtin_huge_valf();
    sum = 0;
    for (dim_t first = begin; first < end; first += Block) {
        float scores[Block];
        const int count = int(ftt::min<dim_t>(Block, end - first));
        float next = maximum;
        for (int j = 0; j < count; ++j) {
            const auto *key = row(first + j);
            scores[j] = Arch::dot_half(q, key, Width);
            next = ftt::max(next, scores[j]);
        }
        const float rescale = sum == 0.f ? 0.f : __builtin_expf(maximum - next);
        maximum = next;
        sum *= rescale;
        for (auto &v : result) v *= rescale;
        for (int j = 0; j < count; ++j) {
            float probability = __builtin_expf(scores[j] - maximum);
            if constexpr (RoundProbability) probability = f16_to_f32(f32_to_f16(probability));
            sum += probability;
            const auto *value = row(first + j) + value_offset;
            for (int i = 0; i < Width; ++i) result[i] += probability * float(value[i]);
        }
    }
    for (int i = 0; i < Width; ++i) store(i, result[i]);
}
} // namespace ftt::kernels
