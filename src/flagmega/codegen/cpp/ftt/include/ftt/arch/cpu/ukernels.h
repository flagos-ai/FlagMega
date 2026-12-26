/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "primitive_ops_neon.h"
#include "quant_codec.h"

namespace ftt {
namespace cpu_detail {

template <class TWeightAt, class TSourceAt, class TSourceActive>
class PackedDot {
  public:
    PackedDot(const bfloat16_t *weight, const bfloat16_t *source, TWeightAt weight_at,
              TSourceAt source_at, TSourceActive source_active, bool source_active_redundant)
        : weight_(weight), source_(source), weight_at_(weight_at), source_at_(source_at),
          source_active_(source_active), source_active_redundant_(source_active_redundant) {}

    // Rows `row` .. `row + count - 1` (count <= 4); bit i of `active` selects
    // the rows whose sum is written to `sums[i]`.
    FTT_DEVICE_INLINE void run(dim_t row, int count, unsigned active, dim_t k_capacity,
                               dim_t lane, float *sums) const {
        for (int index = 0; index < 4; ++index) {
            sums[index] = 0.0f;
        }
        if (active == 0u) {
            return;
        }
        if (count != 4 || !vectorized() || (lane & 1LL) != 0LL) {
            scalar_group(row, active, 0, k_capacity, sums);
            return;
        }
#if defined(FTT_CPU_DOT_RNO)
        for (dim_t base = 0; base < k_capacity; base += lane) {
            const dim_t end = base + lane <= k_capacity ? base + lane : k_capacity;
            if (!regular(row, base, lane, end)) {
                scalar_group(row, active, base, end, sums);
            } else if (lane == 16) {
                vector_group<16>(row, base, lane, sums);
            } else {
                vector_group<0>(row, base, lane, sums);
            }
        }
#else
        lane_rows(row, active, k_capacity, lane, sums);
#endif
        // Only overflowing inputs reach this with an undefined value.
        for (int index = 0; index < 4; ++index) {
            if (((active >> index) & 1u) && !finite(sums[index])) {
                sums[index] = 0.0f;
                scalar_pairs(row + index, 0, k_capacity, sums[index]);
            }
        }
    }

  private:
    static FTT_DEVICE_INLINE bool finite(float value) {
        return value - value == 0.0f;
    }

    FTT_DEVICE_INLINE void scalar_pairs(dim_t row, dim_t begin, dim_t end,
                                        float &accumulator) const {
        for (dim_t k = begin; k < end; k += 2) {
            float products[2];
            int pair_count = 0;
            for (dim_t element = k; element < k + 2 && element < end; ++element) {
                if (!source_active_redundant_ && !source_active_(element)) {
                    continue;
                }
                products[pair_count++] = cpu_bf16_mul_rno(
                    to_float(weight_[weight_at_(row, element)]),
                    to_float(source_[source_at_(element)]));
            }
            if (pair_count == 2) {
                accumulator = cpu_bf16_dot_pair_rno(accumulator, products[0], products[1]);
            } else if (pair_count == 1) {
                accumulator = cpu_bf16_add_rno(accumulator, products[0]);
            }
        }
    }

    FTT_DEVICE_INLINE void scalar_group(dim_t row, unsigned active, dim_t begin, dim_t end,
                                        float *sums) const {
        for (int index = 0; index < 4; ++index) {
            if ((active >> index) & 1u) {
                scalar_pairs(row + index, begin, end, sums[index]);
            }
        }
    }

    FTT_DEVICE_INLINE bool regular(dim_t row, dim_t base, dim_t lane, dim_t end) const {
        if (base + lane != end) {
            return false;
        }
        if (!source_active_redundant_) {
            for (dim_t k = base; k < end; ++k) {
                if (!source_active_(k)) {
                    return false;
                }
            }
        }
        const dim_t source = source_at_(base);
        if (source_at_(base + 1) != source + 1
            || source_at_(base + lane - 1) != source + lane - 1) {
            return false;
        }
        const dim_t weight = weight_at_(row, base);
        for (dim_t index = 1; index < 4; ++index) {
            if (weight_at_(row + index, base) != weight + index * lane) {
                return false;
            }
        }
        return true;
    }

    static FTT_DEVICE_INLINE bool vectorized() {
#if defined(__ARM_NEON) || defined(FTT_CPU_SVE_DOT)
        return true;
#else
        return false;
#endif
    }

#if defined(FTT_CPU_DOT_RNO)

    // `Lane` 0 keeps the runtime loop; 16 unrolls the one k run per group step.
    template <dim_t Lane>
    FTT_DEVICE_INLINE void vector_group(dim_t row, dim_t base, dim_t lane, float *sums) const {
        const bfloat16_t *rows[4];
        for (int index = 0; index < 4; ++index) {
            rows[index] = weight_ + weight_at_(row + index, base);
        }
        const bfloat16_t *source = source_ + source_at_(base);
#if defined(FTT_CPU_SVE_DOT)
        group_sve<Lane>(rows, source, lane, sums);
#elif defined(__ARM_NEON)
        group_neon<Lane>(rows, source, lane, sums);
#else
        (void)rows;
        (void)source;
        (void)lane;
#endif
    }

#if defined(__ARM_NEON) && !defined(FTT_CPU_SVE_DOT)
    template <dim_t Lane>
    FTT_DEVICE_INLINE void group_neon(const bfloat16_t *const (&rows)[4],
                                      const bfloat16_t *source, dim_t lane,
                                      float *sums) const {
        using namespace packed_dot_neon;
        uint32x4_t acc = vld1q_u32(reinterpret_cast<const unsigned int *>(sums));
        const unsigned int *pairs = reinterpret_cast<const unsigned int *>(source);
        const uint32x4_t high_mask = vdupq_n_u32(0xffff0000u);
        for (dim_t offset = 0; offset < lane; offset += 16) {
            uint32x4_t first[4];
            uint32x4_t second[4];
            for (int index = 0; index < 4; ++index) {
                first[index] = load_run(rows[index] + offset);
                second[index] = load_run(rows[index] + offset + 8);
            }
            uint32x4_t low[4];
            uint32x4_t high[4];
            interleave(first, low);
            interleave(second, high);
            const dim_t pair_base = offset >> 1;
            // Ascending k: the first k run holds pairs 0..3, the second 4..7.
            for (int step = 0; step < 8; ++step) {
                const uint32x4_t words = step < 4 ? low[step] : high[step - 4];
                const unsigned int x = flush_pair(pairs[static_cast<size_t>(pair_base + step)]);
                const uint32x4_t product0 = multiply(vshlq_n_u32(words, 16),
                                                      vdupq_n_u32(x << 16));
                const uint32x4_t product1 = multiply(vandq_u32(words, high_mask),
                                                      vdupq_n_u32(x & 0xffff0000u));
                acc = add_rno(acc, add_rno(product0, product1));
            }
        }
        vst1q_u32(reinterpret_cast<unsigned int *>(sums), acc);
    }
#endif

#if defined(FTT_CPU_SVE_DOT)
    template <dim_t Lane>
    FTT_DEVICE_INLINE void group_sve(const bfloat16_t *const (&rows)[4],
                                     const bfloat16_t *source, dim_t lane,
                                     float *sums) const {
        const svbool_t four = svwhilelt_b32_u64(0ull, 4ull);
        const svbool_t eight = svptrue_b16();
        const svuint16_t exponent = svdup_n_u16(0x7f80u);
        const svuint16_t sign = svdup_n_u16(0x8000u);
        svfloat32_t acc = svld1_f32(four, sums);
        const unsigned int *pairs = reinterpret_cast<const unsigned int *>(source);
        const unsigned long long origin = reinterpret_cast<unsigned long long>(rows[0]);
        const unsigned long long row_stride =
            static_cast<unsigned long long>(rows[1] - rows[0]) * 2ull;
        for (dim_t k = 0; k < lane; k += 2) {
            // Lane i gathers the k pair of row i.
            const svint64_t offsets =
                svindex_s64(static_cast<long long>(k) * 2ll, static_cast<long long>(row_stride));
            const svuint32_t words = svld1uw_gather_s64offset_u64base(four, origin, offsets);
            const svuint16_t halves = svreinterpret_u16_u32(words);
            const svbool_t denormal = svcmpne_u16(eight, svand_u16_z(eight, halves, exponent),
                                                  svdup_n_u16(0u));
            const svbfloat16_t weights = svreinterpret_bf16_u32(svreinterpret_u32_u16(
                svsel_u16(denormal, svand_u16_z(eight, halves, sign), halves)));
            unsigned int pair = 0;
            __builtin_memcpy(&pair, pairs + static_cast<size_t>(k >> 1), sizeof(pair));
            if ((pair & 0x00007f80u) == 0u) {
                pair &= 0xffff7fffu;
            }
            if ((pair & 0x7f800000u) == 0u) {
                pair &= 0x7fffffffu;
            }
            const svbfloat16_t activation = svreinterpret_bf16_u32(svdup_n_u32(pair));
            acc = svbfdot_f32_m(four, acc, weights, activation);
        }
        svst1_f32(four, sums, acc);
    }
#endif

#else

    // Four rows over `k_capacity` in blocks of `packed_dot_lanes::block`.  The
    // leading whole k runs that line up with their weight run take the lane
    // dot; what is left of the block takes the scalar model.
    FTT_DEVICE_INLINE void lane_rows(dim_t row, unsigned active, dim_t k_capacity, dim_t lane,
                                    float *sums) const {
        using namespace packed_dot_lanes;
        Accumulator even[4];
        Accumulator odd[4];
        float rest[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        alignas(16) Source scratch[block];
        const bool whole = lane % granule == 0;
        for (int index = 0; index < 4; ++index) {
            even[index] = zero();
            odd[index] = zero();
        }
        for (dim_t base = 0; base < k_capacity; base += block) {
            const dim_t end = base + block <= k_capacity ? base + block : k_capacity;
            const dim_t source_begin = source_at_(base);
            dim_t run = base;
            for (; run < end; run += lane) {
                const dim_t run_end = run + lane <= k_capacity ? run + lane : k_capacity;
                if (!whole || !regular(row, run, lane, run_end)) {
                    break;
                }
            }
            if (run > base) {
                const dim_t count = run - base;
                bool contiguous = source_active_redundant_;
                for (dim_t r = base; contiguous && r < run; r += lane) {
                    contiguous = source_at_(r) == source_begin + (r - base);
                }
                if (contiguous) {
                    load_source(scratch, source_ + source_begin, count);
                } else {
                    // `regular` has already seen every element active.
                    for (dim_t k = 0; k < count; ++k) {
                        store_source(scratch, k, source_[source_at_(base + k)]);
                    }
                }
                // Every run keeps its own weight address; only the activation
                // block is contiguous.
                for (int index = 0; index < 4; ++index) {
                    if (!((active >> index) & 1u)) {
                        continue;
                    }
                    for (dim_t r = base; r < run; r += lane) {
                        accumulate(even[index], odd[index],
                                   weight_ + weight_at_(row + index, r), scratch + (r - base), lane);
                    }
                }
            }
            if (run < end) {
                float tail[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                scalar_group(row, active, run, end, tail);
                for (int index = 0; index < 4; ++index) {
                    if ((active >> index) & 1u) {
                        rest[index] += tail[index];
                    }
                }
            }
        }
        for (int index = 0; index < 4; ++index) {
            if ((active >> index) & 1u) {
                sums[index] = reduce(even[index], odd[index]) + rest[index];
            }
        }
    }

#endif

    const bfloat16_t *weight_;
    const bfloat16_t *source_;
    TWeightAt weight_at_;
    TSourceAt source_at_;
    TSourceActive source_active_;
    bool source_active_redundant_;
};

template <class TWeightAt, class TSourceAt, class TSourceActive>
PackedDot(const bfloat16_t *, const bfloat16_t *, TWeightAt, TSourceAt,
          TSourceActive, bool) -> PackedDot<TWeightAt, TSourceAt, TSourceActive>;

} // namespace cpu_detail
} // namespace ftt
