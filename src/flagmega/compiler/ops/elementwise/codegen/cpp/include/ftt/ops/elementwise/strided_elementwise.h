/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/tensor/strided_tensor.h>
#include <ftt/ops/elementwise/elementwise_transform.h>
#include <ftt/ops/elementwise/reduce_softmax.h>
#include <ftt/math_ops.h>
#include <ftt/parallel/host_dispatch.h>
#include <ftt/memory/host_scratch.h>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>

namespace ftt::kernels::strided {
namespace schedule = parallel::host_dispatch;
template<class T> using Scratch = memory::host_scratch<T>;

inline constexpr Index streaming_threshold = 262144;
inline constexpr Index prefill_rows = 32;

template<class Fn>
inline void decode_for(Index work, Fn fn) {
    if (!schedule::parallel_accelerator(0, work, fn)) schedule::parallel_host(0, work, fn);
}

template<class Fn>
inline void row_ranges(Index rows, Index size, Fn fn, Index threshold = 8192, Index tokens = prefill_rows) {
    if (tokens < prefill_rows && size > threshold) {
        decode_for(rows, fn);
    } else if (size >= streaming_threshold) {
        schedule::parallel_all(rows, fn);
    } else if (size <= threshold) {
        schedule::single([&] {
            for (Index row = 0; row < rows; ++row) fn(row);
        });
    } else {
        schedule::parallel_host(0, rows, fn);
    }
}

template <class Fn>
inline void element_ranges(Index n, Fn fn) {
    if (n <= 8192) {
        schedule::single([&] {
            for (Index i = 0; i < n; ++i) fn(i);
        });
    } else {
        schedule::parallel_for((n + 2047) / 2048, [&](Index tile) {
            for (Index i = tile * 2048; i < std::min(n, (tile + 1) * 2048); ++i) fn(i);
        });
    }
}

template<bool Streaming = true, class Fn>
inline void contiguous_ranges(Index size, Fn fn, Index threshold = 8192, Index tokens = prefill_rows) {
    const Index tile = tokens < prefill_rows ? 1024 : 2048;
    if (size <= threshold) {
        schedule::single([&] { fn(0, size); });
        return;
    }
    const Index tiles = (size + tile - 1) / tile;
    const auto run_tile = [&](Index i) { fn(i * tile, std::min(size, (i + 1) * tile)); };
    if constexpr (Streaming) row_ranges(tiles, size, run_tile, threshold, tokens);
    else schedule::parallel_for(tiles, run_tile);
}

template <bool Streaming = true, class Fn>
[[gnu::noinline]] inline void unary(Args inputs, Args outputs, Fn fn) {
    const auto &input = *inputs.begin();
    const auto &out = *outputs.begin();
    if (input.dense_f32() && out.dense_f32()) {
        const auto *x = input.floats();
        auto *y = out.floats();
        contiguous_ranges<Streaming>(out.size(), [&](Index begin, Index end) {
            for (Index i = begin; i < end; ++i) y[i] = fn(x[i]);
        });
        return;
    }
    element_ranges(out.size(), [&](Index i) { out.set(i, fn(input.get(i))); });
}

#ifndef FTT_HOST_DECODE_SMALL_OP_THRESHOLD
#define FTT_HOST_DECODE_SMALL_OP_THRESHOLD 8192
#endif
inline constexpr Index decode_small_op_threshold = FTT_HOST_DECODE_SMALL_OP_THRESHOLD;

template <class Fn>
[[gnu::noinline]] inline void binary(Args inputs, Args outputs, Fn fn) {
    const auto &left = arg(inputs, 0);
    const auto &right = arg(inputs, 1);
    const auto &out = *outputs.begin();
    const bool left_dense = left.dense_f32() && left.size() == out.size() && left.rank <= out.rank;
    const bool right_dense = right.dense_f32() && right.size() == out.size() && right.rank <= out.rank;
    if (left_dense && right_dense && out.dense_f32() &&
        std::equal(left.shape.begin(), left.shape.begin() + left.rank, out.shape.begin() + out.rank - left.rank) &&
        std::equal(right.shape.begin(), right.shape.begin() + right.rank, out.shape.begin() + out.rank - right.rank)) {
        const auto *x = left.floats(), *y = right.floats();
        auto *z = out.floats();
        contiguous_ranges(out.size(), [&](Index begin, Index end) {
            for (Index i = begin; i < end; ++i) z[i] = fn(x[i], y[i]);
        }, out.shape[0] < prefill_rows ? 2048 : decode_small_op_threshold, out.shape[0]);
        return;
    }
    const auto row_operand = [&](const Tensor &input) {
        return input.width() == 1 || (input.rank && input.stride[input.rank - 1] == 1 &&
                                      input.width() == out.width());
    };
    const bool floating_rows = left.dense_f32() && right.dense_f32() && out.dense_f32();
    if (floating_rows && row_operand(left) && row_operand(right)) {
        const Index width = out.width(), size = out.size();
        const bool scalar_left = left.width() == 1, scalar_right = right.width() == 1;
        const Index tile = out.shape[0] < prefill_rows ? 512 : width;
        const Index tiles = (width + tile - 1) / tile;
        row_ranges(size / width * tiles, size, [&](Index item) {
            const Index start = item / tiles * width;
            const Index first = item % tiles * tile, end = std::min(first + tile, width);
            const Index x = left.broadcast_offset(out, start), y = right.broadcast_offset(out, start);
            for (Index col = first; col < end; ++col) {
                out.floats()[start + col] = fn(left.get_at(x + (scalar_left ? 0 : col)),
                                               right.get_at(y + (scalar_right ? 0 : col)));
            }
        }, out.shape[0] < prefill_rows ? 2048 : decode_small_op_threshold, out.shape[0]);
        return;
    }
    element_ranges(out.size(), [&](Index i) {
        out.set(i, fn(left.get_at(left.broadcast_offset(out, i)), right.get_at(right.broadcast_offset(out, i))));
    });
}

[[gnu::noinline]] inline void add(Args inputs, Args outputs) { binary(inputs, outputs, std::plus<float>{}); }
[[gnu::noinline]] inline void mul(Args inputs, Args outputs) { binary(inputs, outputs, std::multiplies<float>{}); }
template<bool Silu>
inline void sigmoid_range(const float *source, float *target, Index count, const float *gate = nullptr) {
    if (const auto *policy = schedule::active; policy && policy->sigmoid) {
        policy->sigmoid(Silu, source, target, count, gate);
        return;
    }
    ftt::kernels::sigmoid_span<Silu, ftt::generic_arch>(source, target, count, gate);
}

template<bool Silu>
inline void sigmoid_tensor(Args inputs, Args outputs) {
    const auto &x = *inputs.begin(), &out = *outputs.begin();
    if (x.dense_f32() && out.dense_f32()) {
        contiguous_ranges(out.size(), [&](Index begin, Index end) {
            sigmoid_range<Silu>(x.floats() + begin, out.floats() + begin, end - begin);
        }, 2048, out.shape[0]);
    } else {
        unary(inputs, outputs, [](float value) { return Silu ? elementwise_value<elementwise_op::silu_accurate>(value) : ftt::sigmoid(value); });
    }
}

[[gnu::noinline]] inline void sigmoid(Args inputs, Args outputs) { sigmoid_tensor<false>(inputs, outputs); }
[[gnu::noinline]] inline void silu(Args inputs, Args outputs) { sigmoid_tensor<true>(inputs, outputs); }
inline float ple_activation(float value) {
    return ftt::sigmoid(value == 0 ? value : std::copysign(std::sqrt(std::max(std::abs(value), 1e-6f)), value));
}
[[gnu::noinline]] inline void ple_gate(Args inputs, Args outputs) {
    unary<false>(inputs, outputs, ple_activation);
}

inline void fill_f32(float *target, Index count, float value) {
    std::fill_n(target, count, value);
}

[[gnu::noinline]] inline void broadcast(Args inputs, Args outputs) {
    const auto &source = *inputs.begin();
    const auto &out = *outputs.begin();
    if (source.dense_f32() && out.dense_f32() && source.shape == out.shape) {
        schedule::single([&] {
            if (source.data != out.data) std::memmove(out.data, source.data, out.size() * sizeof(float));
        });
        return;
    }
    if (source.size() == 1 && out.dense_f32()) {
        const float value = source.get(0);
        contiguous_ranges(out.size(), [&](Index begin, Index end) {
            fill_f32(out.floats() + begin, end - begin, value);
        });
        return;
    }
    if (source.dense_f32() && out.dense_f32() && source.rank <= out.rank) {
        Index span = 1;
        for (int axis = source.rank - 1, dest = out.rank - 1; axis >= 0; --axis, --dest) {
            if (source.shape[axis] != out.shape[dest]) break;
            span *= out.shape[dest];
        }
        if (source.width() == 1 && out.width() > 1) {
            const Index width = out.width(), size = out.size();
            row_ranges(size / width, size, [&](Index row) {
                const Index at = row * width;
                fill_f32(out.floats() + at, width, source.floats()[source.broadcast_offset(out, at)]);
            });
            return;
        }
        if (span > 1) {
            row_ranges(out.size() / span, out.size(), [&](Index row) {
                const Index start = row * span;
                std::memmove(out.floats() + start, source.floats() + source.broadcast_offset(out, start),
                             span * sizeof(float));
            });
            return;
        }
    }
    element_ranges(out.size(), [&](Index i) { out.set(i, source.get_at(source.broadcast_offset(out, i))); });
}

[[gnu::noinline]] inline void concat(Args inputs, Args outputs, int axis) {
    const auto &out = *outputs.begin();
    if (axis < 0) axis += out.rank;
    Index inner = 1;
    for (int i = axis + 1; i < out.rank; ++i) inner *= out.shape[i];
    const Index width = out.shape[axis] * inner;
    Index begin = 0;
    for (const auto &input : inputs) {
        const Index count = input.shape[axis] * inner;
        if (!count) continue;
        if (input.dense_f32() && out.dense_f32()) {
            row_ranges(input.size() / count, input.size(), [&](Index row) {
                std::memmove(out.floats() + row * width + begin, input.floats() + row * count, count * sizeof(float));
            });
        } else {
            element_ranges(input.size(), [&](Index i) { out.set(i / count * width + begin + i % count, input.get(i)); });
        }
        begin += count;
    }
}

[[gnu::noinline]] inline void slice(Args inputs, Args outputs, std::initializer_list<int> axes,
                  std::initializer_list<int> starts, std::initializer_list<int> steps) {
    const auto &input = *inputs.begin();
    const auto &out = *outputs.begin();
    auto strides = input.stride;
    Index begin = 0;
    for (unsigned i = 0; i < axes.size(); ++i) {
        int axis = axes.begin()[i];
        if (axis < 0) axis += input.rank;
        Index start = starts.begin()[i];
        if (start < 0) start += input.shape[axis];
        begin += start * strides[axis];
        strides[axis] *= steps.begin()[i];
    }
    if (input.dense_f32() && out.dense_f32() && out.size()) {
        Index span = 1;
        int axis = out.rank - 1;
        for (; axis >= 0; --axis) {
            if (out.shape[axis] > 1 && strides[axis] != span) break;
            span *= out.shape[axis];
        }
        if (span > 1) {
            row_ranges(out.size() / span, out.size(), [&](Index row) {
                const Index destination = row * span;
                Index position = begin;
                for (int i = axis; i >= 0; --i) {
                    position += row % out.shape[i] * strides[i];
                    row /= out.shape[i];
                }
                std::memmove(out.floats() + destination, input.floats() + position, span * sizeof(float));
            });
            return;
        }
    }
    element_ranges(out.size(), [&](Index i) {
        Index position = begin, flat = i;
        for (int axis = out.rank - 1; axis >= 0; --axis) {
            position += flat % out.shape[axis] * strides[axis];
            flat /= out.shape[axis];
        }
        out.set(i, input.get_at(position));
    });
}

template<bool CrossCluster = false>
inline std::pair<float, float> reduce_f32(const float *source, Index width, bool squares, bool mean) {
    float sum = 0, first = 0;
    for (Index j = 0; j < width; ++j) {
        const float v = source[j];
        sum += squares ? v * v : v;
        if (mean) first += v;
    }
    return {sum, first};
}

inline void read_floats(const Tensor &input, Index at, float *destination, Index count) {
    if (input.type == Type::f32) {
        std::copy_n(input.floats() + at, count, destination);
        return;
    }
    for (Index i = 0; i < count; ++i) destination[i] = input.get_at(at + i);
}

[[gnu::noinline]] inline void reduce(Args inputs, Args outputs, int axis, bool squares, bool mean) {
    const auto &input = *inputs.begin();
    const auto &out = *outputs.begin();
    if (axis < 0) axis += input.rank;
    Index inner = 1;
    for (int i = axis + 1; i < input.rank; ++i) inner *= input.shape[i];
    const Index width = input.shape[axis];
    const Index groups = input.size() / width;
    const bool dense = input.dense_f32() && inner == 1;
    if (inner > 1 && input.dense_f32() && out.dense_f32() && !squares && !mean) {
        constexpr Index tile = 256;
        const Index tiles = (inner + tile - 1) / tile;
        row_ranges(groups / inner * tiles, input.size(), [&](Index task) {
            const Index outer = task / tiles, col = task % tiles * tile;
            const Index count = std::min(tile, inner - col);
            const auto *source = input.floats() + outer * width * inner + col;
            auto *target = out.floats() + outer * inner + col;
            float sum[tile]{};
            for (Index i = 0; i < width; ++i)
                for (Index j = 0; j < count; ++j) sum[j] += source[i * inner + j];
            std::copy_n(sum, count, target);
        }, input.shape[0] < prefill_rows ? 2048 : 16384, input.shape[0]);
        return;
    }
    row_ranges(groups, input.size(), [&](Index i) {
        float sum = 0, first = 0;
        const Index start = i / inner * width * inner + i % inner;
        if (dense) {
            const auto totals = reduce_f32<true>(input.floats() + start, width, squares, mean);
            sum = totals.first;
            first = totals.second;
        } else {
            for (Index j = 0; j < width; ++j) {
                const float value = input.get(start + j * inner);
                sum += squares ? value * value : value;
                if (mean) first += value;
            }
        }
        if (out.dense_f32()) {
            if (mean) out.floats()[i] = first;
            out.floats()[i + (mean ? groups : 0)] = sum;
        } else {
            if (mean) out.set(i, first);
            out.set(i + (mean ? groups : 0), sum);
        }
    }, 8192, input.shape[0]);
}

[[gnu::noinline]] inline void reduce_sum(Args inputs, Args outputs, std::initializer_list<int> axes) {
    if (axes.size() != 1) ftt::detail::host_error<std::invalid_argument>("reduce_sum requires a single axis");
    reduce(inputs, outputs, *axes.begin(), false, false);
}

[[gnu::noinline]] inline void norm_stats(Args inputs, Args outputs, int axis, bool use_mean) {
    reduce(inputs, outputs, axis, true, use_mean);
}

[[gnu::noinline]] inline void norm_apply(Args inputs, Args outputs, int axis, float epsilon, bool use_mean) {
    const auto &x = arg(inputs, 0), &stats = arg(inputs, 1), &scale = arg(inputs, 2);
    const auto &out = *outputs.begin();
    if (axis != -1 && axis != x.rank - 1) ftt::detail::host_error<std::invalid_argument>("norm_apply axis");
    const auto width = x.width();
    const bool has_bias = inputs.size() > 3;
    const auto float_weight = [](const Tensor &t) {
        return t.contiguous && (t.type == Type::f32 || t.type == Type::bf16);
    };
    const bool dense = x.dense_f32() && out.dense_f32() && float_weight(scale) &&
                       (!has_bias || float_weight(arg(inputs, 3)));
    const Index size = x.size(), groups = size / width;
    const auto stat = [&](Index i) { return stats.dense_f32() ? stats.floats()[i] : stats.get(i); };
    row_ranges(groups, size, [&](Index row) {
        const float mean = use_mean ? stat(row) / width : 0;
        const float variance = stat(row + (use_mean ? groups : 0)) / width - mean * mean;
        const float inverse = 1 / std::sqrt(std::max(variance, 0.0f) + epsilon);
        if (dense) {
            const float *source = x.floats() + row * width;
            const Tensor *bias = has_bias ? &arg(inputs, 3) : nullptr;
            float *target = out.floats() + row * width;
            for (Index col = 0; col < width; ++col) {
                target[col] = (source[col] - mean) * inverse * scale.get_at(col) + (bias ? bias->get_at(col) : 0);
            }
            return;
        }
        for (Index col = 0; col < width; ++col) {
            const float bias = inputs.size() > 3 ? arg(inputs, 3).get(col) : 0;
            out.set(row * width + col, (x.get(row * width + col) - mean) * inverse * scale.get(col) + bias);
        }
    }, decode_small_op_threshold);
}
} // namespace ftt::kernels::strided
