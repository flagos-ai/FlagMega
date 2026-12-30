/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/moe/strided_moe.h>
#include <optional>

namespace ftt::kernels::strided {
template<class Task>
inline void fused_rows(Index tokens, Index work, Index elements, Task task) {
    if (schedule::team() || tokens < prefill_rows) decode_for(work, task);
    else if (elements >= streaming_threshold) schedule::parallel_all(work, task);
    else schedule::parallel_host(0, work, task);
}

template<class Task>
inline void fused_hc_ranges(Index rows, Index width, Index elements, Task task, Index tile = 256) {
    if (rows < 8) {
        const Index tiles = (width + tile - 1) / tile;
        decode_for(rows * tiles, [&](Index item) {
            const Index first = item % tiles * tile;
            task(item / tiles, first, std::min(first + tile, width));
        });
    } else {
        fused_rows(rows, rows, elements, [&](Index row) { task(row, 0, width); });
    }
}

inline bool fused_all_bits(const Tensor &weight, Index width, std::uint32_t bits) {
    for (Index i = 0; i < width; ++i)
        if (ftt::detail::copy_bits<std::uint32_t>(weight.get_at(i)) != bits) return false;
    return true;
}

inline std::array<float, 4> hc_injection_weights(const Tensor &injection, const Tensor &s1,
                                                  const Tensor &s2, Index at) {
    float scaled[4];
    std::array<float, 4> beta;
    for (Index s = 0; s < 4; ++s)
        scaled[s] = injection.get(at + s) * s1.get_at(s1.broadcast_offset(injection, at + s));
    sigmoid_range<false>(scaled, beta.data(), 4);
    for (Index s = 0; s < 4; ++s)
        beta[s] *= s2.get_at(s2.broadcast_offset(injection, at + s));
    return beta;
}

// The down slice may be an existing row view or the view of an absorbed slice.
inline void hc_post_inject_add(Args inputs, Args outputs) {
    const auto &streams = arg(inputs, 0), &branch = arg(inputs, 1), &injection = arg(inputs, 2);
    const auto &s1 = arg(inputs, 3), &s2 = arg(inputs, 4), &out = arg(outputs, 0);
    const Index width = branch.width(), rows = branch.shape[0];
    const auto inject = [&](Index row, Index first, Index end) {
        const auto beta = hc_injection_weights(injection, s1, s2, row * 4);
        const auto *values = branch.floats() + row * width;
        const auto *source = streams.floats() + row * 4 * width;
        auto *target = out.floats() + row * 4 * width;
        for (Index j = first; j < end; ++j)
            for (Index s = 0; s < 4; ++s)
                target[s * width + j] = source[s * width + j] + beta[s] * values[j];
    };
    fused_hc_ranges(rows, width, out.size(), inject);
}

struct RmsNormMul {
    const Tensor &multiplier, &scale;
    const Tensor *bias;
    bool unit_scale, zero_bias, scalar_multiplier;

    RmsNormMul(const Tensor &multiplier, const Tensor &scale, const Tensor *bias, Index width,
               bool readonly_unit_scale, bool readonly_zero_bias)
        : multiplier(multiplier), scale(scale), bias(bias),
          unit_scale(readonly_unit_scale || fused_all_bits(scale, width, ftt::detail::copy_bits<std::uint32_t>(1.f))),
          zero_bias(bias && (readonly_zero_bias || fused_all_bits(*bias, width, 0))),
          scalar_multiplier(multiplier.width() == 1) {}


    float scalar(const float *source, Index j, Index offset, float inverse, float alpha) const {
        const float v = (source[j] * inverse) * (unit_scale ? 1.f : scale.get_at(j));
        const float normalized = bias ? v + (zero_bias ? 0.f : bias->get_at(j)) : v;
        return normalized * (scalar_multiplier ? alpha :
            multiplier.get_at(offset + j * multiplier.stride[multiplier.rank - 1]));
    }
};

template<class SquareSum>
inline void rms_norm_mul_rows(const Tensor &x, const Tensor &multiplier, const Tensor &scale, const Tensor *bias,
                             const Tensor &out, float epsilon, bool readonly_unit_scale, bool readonly_zero_bias,
                             SquareSum square_sum, bool decode_streams = false) {
    const Index width = x.width(), size = x.size();
    const RmsNormMul affine(multiplier, scale, bias, width, readonly_unit_scale, readonly_zero_bias);
    const auto normalize = [&](Index row) {
        const Index at = row * width;
        const float *source = x.floats() + at;
        const float square = square_sum(row, source, width);
        const float inverse = 1.f / std::sqrt(std::max(square / width, 0.f) + epsilon);
        auto *target = out.floats() + at;
        const Index offset = multiplier.broadcast_offset(x, at);
        const float alpha = affine.scalar_multiplier ? multiplier.get_at(offset) : 0.f;
        for (Index j = 0; j < width; ++j) target[j] = affine.scalar(source, j, offset, inverse, alpha);
    };
    if (decode_streams) {
        decode_for(size / width, normalize);
    } else if (!schedule::team() && x.shape[0] == 1 && size <= 2048) {
        for (Index row = 0; row < size / width; ++row) normalize(row);
    } else {
        fused_rows(x.shape[0], size / width, size, normalize);
    }
}

inline void rms_norm_mul(Args inputs, Args outputs, float epsilon,
                         bool readonly_unit_scale = false, bool readonly_zero_bias = false) {
    rms_norm_mul_rows(arg(inputs, 0), arg(inputs, 1), arg(inputs, 2),
                      inputs.size() == 4 ? &arg(inputs, 3) : nullptr, arg(outputs, 0), epsilon,
                      readonly_unit_scale, readonly_zero_bias,
                      [](Index, const float *source, Index width) {
                          return reduce_f32<false>(source, width, true, false).first;
                      });
}

inline void rms_affine_quantize_row(const float *source, Index width, const RmsNormMul &affine,
                                    Index offset, float inverse, ActivationBlock *activation, float *normalized,
                                    Index j_start = 0) {
    const float alpha = affine.scalar_multiplier ? affine.multiplier.get_at(offset) : 0.f;
    for (Index j = 0; j < width; j += 32) {
        auto &block = activation[j / 32];
        float values[32];
        float peak = 0.f;
        for (Index i = 0; i < 32; ++i) {
            values[i] = affine.scalar(source, j_start + j + i, offset, inverse, alpha);
            peak = std::max(peak, std::abs(values[i]));
        }
        if (normalized) std::copy_n(values, 32, normalized + j);
        block.scale = peak / 127;
        block.sum = 0;
        const float reciprocal = block.scale ? 1 / block.scale : 0;
        for (Index i = 0; i < 32; ++i)
            block.qs[i] = static_cast<std::int8_t>(std::nearbyint(values[i] * reciprocal));
    }
}

inline void rms_norm_mul_and_quantize(const Tensor &x, const RmsNormMul &affine, float epsilon,
                                      ActivationBlock *activation, float *normalized) {
    const Index width = x.width(), rows = x.size() / width;
    const auto prepare_row = [&](Index row) {
        const Index at = row * width;
        const auto *source = x.floats() + at;
        const float square = reduce_f32<false>(source, width, true, false).first;
        const float inverse = 1.f / std::sqrt(std::max(square / width, 0.f) + epsilon);
        rms_affine_quantize_row(source, width, affine, affine.multiplier.broadcast_offset(x, at),
                                inverse, activation + at / 32, normalized ? normalized + at : nullptr);
    };
    if (schedule::team()) decode_for(rows, prepare_row);
    else schedule::parallel_host(0, rows, prepare_row);
}

inline void rms_norm_mul_q8_hc_down(Args inputs, Args outputs, float epsilon,
                                    bool readonly_unit_scale = false, bool readonly_zero_bias = false) {
    const auto &weight = arg(inputs, 0), &x = arg(inputs, 1), &out = arg(outputs, 0);
    const auto &multiplier = arg(inputs, 2), &scale = arg(inputs, 3);
    const auto *bias = inputs.size() == 5 ? &arg(inputs, 4) : nullptr;
    auto *normalized = outputs.size() == 2 ? arg(outputs, 1).floats() : nullptr;
    constexpr Index blocks = 8192 / 32;
    alignas(64) ActivationBlock local[blocks];
    auto *worker = schedule::team();
    auto *activation = worker ? worker->shared_scratch<ActivationBlock>(blocks, 0).data() : local;
    const auto prepare = [&] {
        const RmsNormMul affine(multiplier, scale, bias, x.width(), readonly_unit_scale, readonly_zero_bias);
        rms_norm_mul_and_quantize(x, affine, epsilon, activation, normalized);
    };
    // The HC-down panel path starts its first weight burst before prepare on X100.
    q8_matmul(weight.data, reinterpret_cast<const Q8PanelV2 *>(weight.panel), weight.stride[0], activation,
              1, out.width(), blocks, out.floats(), [](Index, Index, float) {}, prepare);
}

inline float hc_inject_square(const float *source, const float *values, float *target,
                              Index length, float beta) {
    float square = 0.f;
    for (Index j = 0; j < length; ++j) {
        const float y = source[j] + beta * values[j];
        target[j] = y;
        square += y * y;
    }
    return square;
}

inline void hc_post_inject_rms_norm(Args inputs, Args outputs, float epsilon,
                                    bool readonly_unit_scale = false, bool readonly_zero_bias = false) {
    const auto &streams = arg(inputs, 0), &branch = arg(inputs, 1), &injection = arg(inputs, 2);
    const auto &s1 = arg(inputs, 3), &s2 = arg(inputs, 4), &multiplier = arg(inputs, 5), &scale = arg(inputs, 6);
    const auto *bias = inputs.size() == 8 ? &arg(inputs, 7) : nullptr;
    const auto &injected = arg(outputs, 0), &out = arg(outputs, 1);
    const Index rows = branch.shape[0], width = branch.width();
    const Tensor view(injected.data, Type::f32, {rows, 4, width}, {4 * width, width, 1});
    if (rows != 1 || width != 2048) {
        hc_post_inject_add({streams, branch, injection, s1, s2}, {injected});
        if (bias) rms_norm_mul({view, multiplier, scale, *bias}, {out}, epsilon, readonly_unit_scale, readonly_zero_bias);
        else rms_norm_mul({view, multiplier, scale}, {out}, epsilon, readonly_unit_scale);
        return;
    }

    const auto beta = hc_injection_weights(injection, s1, s2, 0);
    const auto inject = [&](Index row, const float *, Index length) {
        return hc_inject_square(streams.floats() + row * length, branch.floats(),
                                injected.floats() + row * length, length, beta[row]);
    };
    rms_norm_mul_rows(view, multiplier, scale, bias, out, epsilon, readonly_unit_scale, readonly_zero_bias, inject, true);
}

inline bool route_normalized_softmax_top8(const float *logits, const Tensor &weights,
                                          const Tensor &ids, float scaling) {
    // Track one extra expert so a rounded tie at the cutoff can use exact scores.
    RouteScore top[9];
    for (Index i = 0; i < 9; ++i) {
        if (std::isnan(logits[i])) return false;
        top[i] = {logits[i], i};
    }
    std::sort(top, top + 9, route_before);
    for (Index i = 9; i < 256; ++i) {
        const float value = logits[i];
        if (value <= top[8].first) continue;
        if (std::isnan(value)) return false;
        route_insert(top, top + 9, {value, i});
    }
    const float maximum = top[0].first;
    if (!std::isfinite(maximum)) return false;
    float scores[8], sum = 0.f;
    for (Index i = 0; i < 8; ++i) {
        scores[i] = std::exp(top[i].first - maximum);
        if (i && scores[i] == scores[i - 1] && top[i].first != top[i - 1].first) return false;
        sum += scores[i];
    }
    // For normal scores, this gap in the rounded exp arguments puts the
    // runner-up several FP32 ULPs from the eighth score.
    if (scores[7] < std::numeric_limits<float>::min() ||
        (top[7].first - maximum) - (top[8].first - maximum) < 0x1p-20f) return false;
    for (Index i = 0; i < 8; ++i) {
        weights.set(i, scaling * scores[i] / sum);
        ids.set_int(i, top[i].second);
    }
    return true;
}

inline void route_row_top8_256(const Tensor &logits, const Tensor &weights, const Tensor &ids,
                               float scaling, std::string_view scoring, bool normalize) {
    if (scoring == "softmax" && normalize &&
        route_normalized_softmax_top8(logits.floats(), weights, ids, scaling)) return;
    route_row<true>(logits, weights, ids, 0, 8, scaling, scoring, normalize);
}

inline void router_logits_top_k(Args inputs, Args outputs, int k, float scaling,
                                std::string_view scoring, bool normalize) {
    alignas(64) float local[256];
    auto *worker = schedule::team();
    auto *memory = worker ? worker->shared_scratch<float>(256, 6).data() : local;
    const Tensor logits(reinterpret_cast<Byte *>(memory), Type::f32, {1, 256}, {256, 1});
    const auto finish = [&] { route_row(logits, arg(outputs, 0), arg(outputs, 1), 0, k, scaling, scoring, normalize); };
    if (!worker) {
        matmul(inputs, {logits}, false, true);
        if (k == 8) route_row_top8_256(logits, arg(outputs, 0), arg(outputs, 1), scaling, scoring, normalize);
        else finish();
        return;
    }
    const auto &x = arg(inputs, 0), &weight = arg(inputs, 1);
    if (x.dense_f32() && weight.type == Type::f32 && weight.panel &&
        !unwrap_dense_q8_panel(weight.panel) && dense::router_shape(int(x.width()), int(logits.width()))) {
        const dense::F32Panel panel(reinterpret_cast<const float *>(weight.panel), int(x.width()), 256);
        dense::f32_decode_rows_and_finish(panel, x.floats(), logits.floats(), finish);
        return;
    }
    matmul(inputs, {logits}, false, true);
    schedule::single(finish);
}

inline void hc_pre_mix_reduce_to(Args inputs, const Tensor &out) {
    const auto &x = arg(inputs, 0), &gate = arg(inputs, 1);
    const auto *scale = inputs.size() == 3 ? &arg(inputs, 2) : nullptr;
    const auto width = out.width(), rows = out.shape[0];
    const bool scalar = scale && scale->width() == 1;
    const bool uniform = scalar && scale->size() == 1;
    const float uniform_alpha = uniform ? scale->get_at(0) : 0.f;
    const auto mix = [&](Index row, Index first, Index end) {
        const Index offset = scale ? scale->broadcast_offset(out, row * width) : 0;
        const float alpha = uniform ? uniform_alpha : scalar ? scale->get_at(offset) : 0.f;
        const auto *source = x.floats() + row * 4 * width;
        const auto *logit = gate.floats() + row * 4 * width;
        auto *target = out.floats() + row * width;
        for (Index j = first; j < end; ++j) {
            float sum = 0;
            for (Index s = 0; s < 4; ++s) {
                const Index i = s * width + j;
                sum += source[i] * ftt::sigmoid(logit[i]);
            }
            target[j] = scalar ? sum * alpha : scale ? sum * scale->get_at(offset + j * scale->stride[scale->rank - 1]) : sum;
        }
    };
    fused_hc_ranges(rows, width, x.size(), mix);
}

inline void hc_pre_mix_reduce(Args inputs, Args outputs) {
    hc_pre_mix_reduce_to(inputs, arg(outputs, 0));
}

inline void hc_pre_mix_reduce_staged(Args inputs, Args outputs) {
    const auto &out = arg(outputs, 0);
    thread_local Scratch<float> scratch;
    auto *worker = schedule::team();
    auto memory = worker ? worker->shared_scratch<float>(out.size()) : scratch.get(out.size());
    auto staged = out;
    staged.data = reinterpret_cast<Byte *>(memory.data());
    hc_pre_mix_reduce_to(inputs, staged);
    fused_rows(out.shape[0], out.shape[0], out.size(), [&](Index row) {
        const auto offset = row * out.width();
        std::copy_n(memory.data() + offset, out.width(), out.floats() + offset);
    });
}
} // namespace ftt::kernels::strided
