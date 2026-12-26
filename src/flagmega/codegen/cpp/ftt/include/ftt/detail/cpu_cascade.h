/* Copyright 2025- FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "primitive_scalar.h"

namespace ftt {
// Match ARM PyTorch's FP32 cascade sum, including its vector and scalar tails.
// clang 14 ranks the deduced template above the `const T *` overload for a
// non-const pointer argument, so pointers are excluded here.
template <class TValueAt,
          class = std::enable_if_t<!std::is_pointer_v<TValueAt>>>
FTT_DEVICE_INLINE float cpu_cascade_sum_squares(long long size,
                                                TValueAt value_at) {
    if (size < 4) {
        float sum = 0.0f;
        for (long long index = 0; index < size; ++index) {
            const float value = value_at(index);
            const volatile float product = value * value;
            sum += product;
        }
        return sum;
    }

    constexpr int rows = 8;
    constexpr int lanes = 4;
    constexpr int levels = 4;
    float partials[levels][rows][lanes] = {};
    const long long vector_count = size / lanes;
    const long long group_count = vector_count / rows;
    int ceil_log2 = 0;
    while ((1LL << ceil_log2) < group_count) {
        ++ceil_log2;
    }
    const int level_power = ceil_log2 / levels > 4 ? ceil_log2 / levels : 4;
    const long long level_step = 1LL << level_power;
    const long long level_mask = level_step - 1;
    long long group = 0;
    for (; group + level_step <= group_count;) {
        for (long long step = 0; step < level_step; ++step, ++group) {
            for (int row = 0; row < rows; ++row) {
                for (int lane = 0; lane < lanes; ++lane) {
                    const float value = value_at((group * rows + row) * lanes + lane);
                    const volatile float product = value * value;
                    partials[0][row][lane] += product;
                }
            }
        }
        for (int level = 1; level < levels; ++level) {
            for (int row = 0; row < rows; ++row) {
                for (int lane = 0; lane < lanes; ++lane) {
                    partials[level][row][lane] += partials[level - 1][row][lane];
                    partials[level - 1][row][lane] = 0.0f;
                }
            }
            const long long mask = level_mask << (level * level_power);
            if ((group & mask) != 0) {
                break;
            }
        }
    }
    for (; group < group_count; ++group) {
        for (int row = 0; row < rows; ++row) {
            for (int lane = 0; lane < lanes; ++lane) {
                const float value = value_at((group * rows + row) * lanes + lane);
                const volatile float product = value * value;
                partials[0][row][lane] += product;
            }
        }
    }
    for (int level = 1; level < levels; ++level) {
        for (int row = 0; row < rows; ++row) {
            for (int lane = 0; lane < lanes; ++lane) {
                partials[0][row][lane] += partials[level][row][lane];
            }
        }
    }

    long long vector = group_count * rows;
    for (; vector + 2 <= vector_count; vector += 2) {
        for (int row = 0; row < 2; ++row) {
            for (int lane = 0; lane < lanes; ++lane) {
                const float value = value_at((vector + row) * lanes + lane);
                const volatile float product = value * value;
                partials[0][row][lane] += product;
            }
        }
    }
    for (int row = 2; row < rows; row += 2) {
        for (int lane = 0; lane < lanes; ++lane) {
            partials[0][0][lane] += partials[0][row][lane];
            partials[0][1][lane] += partials[0][row + 1][lane];
        }
    }

    float sum = 0.0f;
    for (long long index = vector * lanes; index < size; ++index) {
        const float value = value_at(index);
        const volatile float product = value * value;
        sum += product;
    }
    for (int row = 0; row < 2; ++row) {
        for (int lane = 0; lane < lanes; ++lane) {
            sum += partials[0][row][lane];
        }
    }
    return sum;
}

// Row-parallel, bit-identical form of the cascade above for team execution.
// The eight cascade rows are independent chains of adds, so each team thread
// accumulates its rows with the same per-lane operations in the same order;
// cpu_cascade_fold_squares then reproduces the serial fold over the 32
// partials. Only one kernel is active per launch, so one shared scratch is
// safe.
inline float cascade_row_scratch[8][4] = {};

template <class TValueAt,
          class = std::enable_if_t<!std::is_pointer_v<TValueAt>>>
FTT_DEVICE_INLINE void cpu_cascade_row_partials(long long size,
                                                TValueAt value_at,
                                                int row) {
    if (size < 4) {
        return;
    }
    constexpr int rows = 8;
    constexpr int lanes = 4;
    constexpr int levels = 4;
    float partials[levels][lanes] = {};
    const long long vector_count = size / lanes;
    const long long group_count = vector_count / rows;
    int ceil_log2 = 0;
    while ((1LL << ceil_log2) < group_count) {
        ++ceil_log2;
    }
    const int level_power = ceil_log2 / levels > 4 ? ceil_log2 / levels : 4;
    const long long level_step = 1LL << level_power;
    const long long level_mask = level_step - 1;
    long long group = 0;
    for (; group + level_step <= group_count;) {
        for (long long step = 0; step < level_step; ++step, ++group) {
            for (int lane = 0; lane < lanes; ++lane) {
                const float value =
                    value_at((group * rows + row) * lanes + lane);
                const volatile float product = value * value;
                partials[0][lane] += product;
            }
        }
        for (int level = 1; level < levels; ++level) {
            for (int lane = 0; lane < lanes; ++lane) {
                partials[level][lane] += partials[level - 1][lane];
                partials[level - 1][lane] = 0.0f;
            }
            const long long mask = level_mask << (level * level_power);
            if ((group & mask) != 0) {
                break;
            }
        }
    }
    for (; group < group_count; ++group) {
        for (int lane = 0; lane < lanes; ++lane) {
            const float value = value_at((group * rows + row) * lanes + lane);
            const volatile float product = value * value;
            partials[0][lane] += product;
        }
    }
    for (int level = 1; level < levels; ++level) {
        for (int lane = 0; lane < lanes; ++lane) {
            partials[0][lane] += partials[level][lane];
        }
    }

    long long vector = group_count * rows;
    if (row < 2) {
        for (; vector + 2 <= vector_count; vector += 2) {
            for (int lane = 0; lane < lanes; ++lane) {
                const float value = value_at((vector + row) * lanes + lane);
                const volatile float product = value * value;
                partials[0][lane] += product;
            }
        }
    }
    for (int lane = 0; lane < lanes; ++lane) {
        cascade_row_scratch[row][lane] = partials[0][lane];
    }
}

// Requires cascade_row_scratch to be filled by cpu_cascade_row_partials for
// every row of the team; every caller computes the same bit-identical sum.
template <class TValueAt,
          class = std::enable_if_t<!std::is_pointer_v<TValueAt>>>
FTT_DEVICE_INLINE float cpu_cascade_fold_squares(long long size,
                                                 TValueAt value_at) {
    if (size < 4) {
        float sum = 0.0f;
        for (long long index = 0; index < size; ++index) {
            const float value = value_at(index);
            const volatile float product = value * value;
            sum += product;
        }
        return sum;
    }
    constexpr int rows = 8;
    constexpr int lanes = 4;
    float partial_zero[lanes];
    float partial_one[lanes];
    for (int lane = 0; lane < lanes; ++lane) {
        partial_zero[lane] = cascade_row_scratch[0][lane];
        partial_one[lane] = cascade_row_scratch[1][lane];
    }
    for (int row = 2; row < rows; row += 2) {
        for (int lane = 0; lane < lanes; ++lane) {
            partial_zero[lane] += cascade_row_scratch[row][lane];
            partial_one[lane] += cascade_row_scratch[row + 1][lane];
        }
    }

    const long long vector_count = size / lanes;
    const long long group_count = vector_count / rows;
    long long vector = group_count * rows;
    for (; vector + 2 <= vector_count; vector += 2) {
    }
    float sum = 0.0f;
    for (long long index = vector * lanes; index < size; ++index) {
        const float value = value_at(index);
        const volatile float product = value * value;
        sum += product;
    }
    for (int lane = 0; lane < lanes; ++lane) {
        sum += partial_zero[lane];
    }
    for (int lane = 0; lane < lanes; ++lane) {
        sum += partial_one[lane];
    }
    return sum;
}

#if defined(FTT_ARCH_CPU)
// The same cascade over one contiguous bf16 row. Under NEON each of the 32
// accumulators is a lane of eight vectors, so every lane still adds the same
// values in the same order and the result is bit-identical to the generic
// form.
#if defined(__ARM_NEON)
FTT_DEVICE_INLINE float cpu_cascade_sum_squares(long long size,
                                                const bfloat16_t *values) {
    if (size < 4) {
        float sum = 0.0f;
        for (long long index = 0; index < size; ++index) {
            const float value = to_float(values[index]);
            const volatile float product = value * value;
            sum += product;
        }
        return sum;
    }

    constexpr int rows = 8;
    constexpr int lanes = 4;
    constexpr int levels = 4;
    const float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t partials[levels][rows];
    for (int level = 0; level < levels; ++level) {
        for (int row = 0; row < rows; ++row) {
            partials[level][row] = zero;
        }
    }
    const long long vector_count = size / lanes;
    const long long group_count = vector_count / rows;
    int ceil_log2 = 0;
    while ((1LL << ceil_log2) < group_count) {
        ++ceil_log2;
    }
    const int level_power = ceil_log2 / levels > 4 ? ceil_log2 / levels : 4;
    const long long level_step = 1LL << level_power;
    const long long level_mask = level_step - 1;
    const auto square_at = [&](long long vector) {
        const uint32x4_t bits = vshll_n_u16(
            vld1_u16(reinterpret_cast<const unsigned short *>(values + vector * lanes)), 16);
        const float32x4_t value = vreinterpretq_f32_u32(bits);
        return vmulq_f32(value, value);
    };
    const auto square_row = [&](int row, long long vector) {
        partials[0][row] = vaddq_f32(partials[0][row], square_at(vector));
    };
    long long group = 0;
    for (; group + level_step <= group_count;) {
        for (long long step = 0; step < level_step; ++step, ++group) {
            for (int row = 0; row < rows; ++row) {
                square_row(row, group * rows + row);
            }
        }
        for (int level = 1; level < levels; ++level) {
            for (int row = 0; row < rows; ++row) {
                partials[level][row] = vaddq_f32(partials[level][row], partials[level - 1][row]);
                partials[level - 1][row] = zero;
            }
            const long long mask = level_mask << (level * level_power);
            if ((group & mask) != 0) {
                break;
            }
        }
    }
    for (; group < group_count; ++group) {
        for (int row = 0; row < rows; ++row) {
            square_row(row, group * rows + row);
        }
    }
    for (int level = 1; level < levels; ++level) {
        for (int row = 0; row < rows; ++row) {
            partials[0][row] = vaddq_f32(partials[0][row], partials[level][row]);
        }
    }

    long long vector = group_count * rows;
    for (; vector + 2 <= vector_count; vector += 2) {
        square_row(0, vector);
        square_row(1, vector + 1);
    }
    for (int row = 2; row < rows; row += 2) {
        partials[0][0] = vaddq_f32(partials[0][0], partials[0][row]);
        partials[0][1] = vaddq_f32(partials[0][1], partials[0][row + 1]);
    }

    float sum = 0.0f;
    for (long long index = vector * lanes; index < size; ++index) {
        const float value = to_float(values[index]);
        const volatile float product = value * value;
        sum += product;
    }
    float first[2][lanes];
    vst1q_f32(first[0], partials[0][0]);
    vst1q_f32(first[1], partials[0][1]);
    for (int row = 0; row < 2; ++row) {
        for (int lane = 0; lane < lanes; ++lane) {
            sum += first[row][lane];
        }
    }
    return sum;
}
// NEON pointer form of the row-parallel cascade; bit-identical to the
// template forms above.
FTT_DEVICE_INLINE void cpu_cascade_row_partials(long long size,
                                                const bfloat16_t *values,
                                                int row) {
    if (size < 4) {
        return;
    }
    constexpr int rows = 8;
    constexpr int lanes = 4;
    constexpr int levels = 4;
    const float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t partials[levels];
    for (int level = 0; level < levels; ++level) {
        partials[level] = zero;
    }
    const long long vector_count = size / lanes;
    const long long group_count = vector_count / rows;
    int ceil_log2 = 0;
    while ((1LL << ceil_log2) < group_count) {
        ++ceil_log2;
    }
    const int level_power = ceil_log2 / levels > 4 ? ceil_log2 / levels : 4;
    const long long level_step = 1LL << level_power;
    const long long level_mask = level_step - 1;
    const auto square_at = [&](long long vector) {
        const uint32x4_t bits = vshll_n_u16(
            vld1_u16(reinterpret_cast<const unsigned short *>(values + vector * lanes)), 16);
        const float32x4_t value = vreinterpretq_f32_u32(bits);
        return vmulq_f32(value, value);
    };
    long long group = 0;
    for (; group + level_step <= group_count;) {
        for (long long step = 0; step < level_step; ++step, ++group) {
            partials[0] = vaddq_f32(partials[0], square_at(group * rows + row));
        }
        for (int level = 1; level < levels; ++level) {
            partials[level] = vaddq_f32(partials[level], partials[level - 1]);
            partials[level - 1] = zero;
            const long long mask = level_mask << (level * level_power);
            if ((group & mask) != 0) {
                break;
            }
        }
    }
    for (; group < group_count; ++group) {
        partials[0] = vaddq_f32(partials[0], square_at(group * rows + row));
    }
    for (int level = 1; level < levels; ++level) {
        partials[0] = vaddq_f32(partials[0], partials[level]);
    }

    long long vector = group_count * rows;
    if (row < 2) {
        for (; vector + 2 <= vector_count; vector += 2) {
            partials[0] = vaddq_f32(
                partials[0], square_at(row == 0 ? vector : vector + 1));
        }
    }
    vst1q_f32(cascade_row_scratch[row], partials[0]);
}

// Requires cascade_row_scratch to be filled by cpu_cascade_row_partials for
// every row of the team; every caller computes the same bit-identical sum.
FTT_DEVICE_INLINE float cpu_cascade_fold_squares(long long size,
                                                 const bfloat16_t *values) {
    if (size < 4) {
        float sum = 0.0f;
        for (long long index = 0; index < size; ++index) {
            const float value = to_float(values[index]);
            const volatile float product = value * value;
            sum += product;
        }
        return sum;
    }
    constexpr int rows = 8;
    constexpr int lanes = 4;
    float32x4_t partial_zero = vld1q_f32(cascade_row_scratch[0]);
    float32x4_t partial_one = vld1q_f32(cascade_row_scratch[1]);
    for (int row = 2; row < rows; row += 2) {
        partial_zero = vaddq_f32(partial_zero, vld1q_f32(cascade_row_scratch[row]));
        partial_one = vaddq_f32(partial_one, vld1q_f32(cascade_row_scratch[row + 1]));
    }

    const long long vector_count = size / lanes;
    const long long group_count = vector_count / rows;
    long long vector = group_count * rows;
    for (; vector + 2 <= vector_count; vector += 2) {
    }
    float sum = 0.0f;
    for (long long index = vector * lanes; index < size; ++index) {
        const float value = to_float(values[index]);
        const volatile float product = value * value;
        sum += product;
    }
    float first[2][lanes];
    vst1q_f32(first[0], partial_zero);
    vst1q_f32(first[1], partial_one);
    for (int row = 0; row < 2; ++row) {
        for (int lane = 0; lane < lanes; ++lane) {
            sum += first[row][lane];
        }
    }
    return sum;
}
#else
FTT_DEVICE_INLINE float cpu_cascade_sum_squares(long long size,
                                                const bfloat16_t *values) {
    return cpu_cascade_sum_squares(size, [&](long long index) {
        return to_float(values[index]);
    });
}
#endif
#endif

} // namespace ftt
