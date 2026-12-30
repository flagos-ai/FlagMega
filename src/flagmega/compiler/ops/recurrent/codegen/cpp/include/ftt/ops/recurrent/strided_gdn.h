/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/matmul/strided_matmul.h>
#include <ftt/ops/conv/conv1d.h>
#include <ftt/ops/recurrent/gated_delta_rule.h>
#include <cstring>

namespace ftt::kernels::strided {
inline constexpr Index recurrent_prefill_tokens = 64;

template<class Fn>
inline void recurrent_rows(Index tokens, Index work, Fn fn, Index size = std::numeric_limits<Index>::max()) {
    if (schedule::team()) schedule::parallel_for(work, fn);
    else if (tokens >= recurrent_prefill_tokens) schedule::parallel_host(0, work, fn);
    else if (size > 8192) schedule::parallel_for(work, fn);
    else for (Index i = 0; i < work; ++i) fn(i);
}

inline bool gdn_conv_a100_enabled() {
    static const bool enabled = [] {
        const char *setting = std::getenv("FLAGMEGA_K3_GDN_CONV_A100");
        return !setting || std::string_view(setting) != "0";
    }();
    return enabled;
}

[[gnu::noinline]] inline void gdn_convolution_impl(Args inputs, Args outputs, int taps,
                                                  std::string_view order, int worker_id) {
    const auto &x = arg(inputs, 0), &history = arg(inputs, 1), &weight = arg(inputs, 3);
    const auto &out = arg(outputs, 0), &next = arg(outputs, 1);
    constexpr Index max_taps = 8;
    if (taps < 1 || taps > max_taps) ftt::detail::host_error<std::invalid_argument>("GDN convolution tap count");
    const Index width = x.width(), lanes = history.width(), rows = x.size() / width;
    constexpr Index tile = 256;
    const auto dispatch = [&](Index tiles, const auto &fn) {
        if (worker_id >= 0) {
            for (Index i = worker_id * tiles / schedule::accelerator_workers;
                 i < (worker_id + 1) * tiles / schedule::accelerator_workers; ++i) fn(i);
        } else if (rows == 1 && lanes == 8 && !gdn_conv_a100_enabled() && !schedule::team())
            schedule::parallel_host(0, tiles, fn);
        else if (rows >= 32) schedule::parallel_all(tiles, fn);
        else if (!schedule::parallel_accelerator(0, tiles, fn)) schedule::parallel_host(0, tiles, fn);
    };
    dispatch((width + tile - 1) / tile, [&](Index item) {
        const Index first = item * tile, count = std::min(tile, width - first);
        float window[max_taps][tile], weights[max_taps][tile], result[tile];
        for (Index j = 0; j < count; ++j) {
            const Index channel = first + j;
            const Index at = channel / lanes * history.stride[1] + channel % lanes;
            for (Index tap = 0; tap < taps - 1; ++tap) {
                window[tap][j] = history.get_at(at + tap * history.stride[2]);
            }
            if (weight.panel && taps == 4 && lanes == 8 && width % lanes == 0) {
                const auto *packed_w = reinterpret_cast<const float *>(weight.panel);
                const Index group = (channel / lanes) * (lanes * 4);
                const Index lane = channel % lanes;
                for (Index tap = 0; tap < 4; ++tap) weights[tap][j] = packed_w[group + tap * lanes + lane];
            } else {
                for (Index tap = 0; tap < taps; ++tap) weights[tap][j] = weight.get(channel * taps + tap);
            }
        }
        Index oldest = 0;
        const bool current_first = order == "current_first";
        for (Index row = 0; row < rows; ++row) {
            const Index current = (oldest + taps - 1) % taps;
            if (x.dense_f32()) {
                std::copy_n(x.floats() + row * width + first, count, window[current]);
            } else {
                for (Index j = 0; j < count; ++j) window[current][j] = x.get(row * width + first + j);
            }
            std::fill_n(result, count, 0.f);
            for (int i = 0; i < taps; ++i) {
                const Index tap = current_first ? (i + taps - 1) % taps : i;
                const float *values = window[(oldest + tap) % taps];
                for (Index j = 0; j < count; ++j) result[j] = std::fma(values[j], weights[tap][j], result[j]);
            }
            if (out.dense_f32()) {
                sigmoid_range<true>(result, out.floats() + row * width + first, count);
            } else {
                for (Index j = 0; j < count; ++j) out.set(row * width + first + j, elementwise_value<elementwise_op::silu_accurate>(result[j]));
            }
            oldest = (oldest + 1) % taps;
        }
        for (Index j = 0; j < count; ++j) {
            const Index channel = first + j;
            const Index at = channel / lanes * history.stride[1] + channel % lanes;
            for (Index tap = 0; tap < taps - 1; ++tap) {
                next.set_at(at + tap * history.stride[2], window[(oldest + tap) % taps][j]);
            }
        }
    });
}

[[gnu::noinline]] inline void gdn_convolution(Args inputs, Args outputs, int taps, std::string_view order) {
    gdn_convolution_impl(inputs, outputs, taps, order, -1);
    std::atomic_signal_fence(std::memory_order_acq_rel);
}

inline void gdn_step(float *state, const float *q, const float *k, const float *v,
                     float beta, float decay, float *y, [[maybe_unused]] float *delta, Index kd, Index vd,
                     [[maybe_unused]] bool decode, [[maybe_unused]] bool staged = false) {
    std::fill_n(delta, vd, 0.f);
    for (Index i = 0; i < kd; ++i) scale_add(delta, state + i * vd, k[i], vd);
    for (Index j = 0; j < vd; ++j) delta[j] = (v[j] - decay * delta[j]) * beta;
    std::fill_n(y, vd, 0.f);
    for (Index i = 0; i < kd; ++i) {
        auto *row = state + i * vd;
        for (Index j = 0; j < vd; ++j) row[j] = decay * row[j] + k[i] * delta[j];
        scale_add(y, row, q[i], vd);
    }
}

// The projection observes the incoming FP16 state. The output projection
// uses the updated FP32 values before narrowing them for the next token.
[[gnu::noinline]] inline void gdn_step_fp16(_Float16 *state_tcm, const float *q, const float *k, const float *v,
                          float beta, float decay, float *y) {
    constexpr Index width = 128;
    for (Index j = 0; j < width; ++j) {
        float projection[4]{}, result = 0.f;
        for (Index i = 0; i < width; ++i)
            projection[i % 4] = std::fma(k[i], float(state_tcm[i * width + j]), projection[i % 4]);
        const float delta = (v[j] - decay * ((projection[0] + projection[2]) + (projection[1] + projection[3]))) * beta;
        for (Index i = 0; i < width; ++i) {
            auto &old = state_tcm[i * width + j];
            const float next = std::fma(k[i], delta, decay * float(old));
            result = std::fma(q[i], next, result);
            old = static_cast<_Float16>(next);
        }
        y[j] = result;
    }
}

inline constexpr Index gdn_chunk_size = 32;

// The key and query projections share loads of the incoming state.
inline void gdn_state_products(const float *state, const float *key, const float *query,
                               float *delta, float *result, Index count, Index kd, Index vd) {
    Index t = 0;
    for (; t < count; ++t) {
        auto *u = delta + t * vd, *y = result + t * vd;
        std::fill_n(u, vd, 0.f);
        std::fill_n(y, vd, 0.f);
        for (Index i = 0; i < kd; ++i) {
            const auto *row = state + i * vd;
            scale_add(u, row, key[t * kd + i], vd);
            scale_add(y, row, query[t * kd + i], vd);
        }
    }
}

inline std::pair<float, float> gdn_key_query_dot(const float *key, const float *query,
                                                  const float *previous, Index width) {
    return {dot(key, previous, width), dot(query, previous, width)};
}

// Solve the causal WY system for delta rows, then apply its rank-C update
// to the incoming state. Decay products are formed without dividing by a
// prefix product, so a decay that underflows to zero remains well-defined.
inline void gdn_chunk(float *state, const float *query, const float *key, const float *value,
                      const float *beta, const float *decay, float *result, float *delta,
                      Index count, Index kd, Index vd) {
    float products[gdn_chunk_size][gdn_chunk_size + 1]{};
    gdn_state_products(state, key, query, delta, result, count, kd, vd);
    for (Index t = 0; t < count; ++t) {
        products[t][t + 1] = 1;
        for (Index j = t; j >= 0; --j) products[t][j] = products[t][j + 1] * decay[j];
        const auto *k = key + t * kd, *q = query + t * kd;
        auto *u = delta + t * vd, *y = result + t * vd;
        const auto *v = value + t * vd;
        float keys[gdn_chunk_size], queries[gdn_chunk_size];
        for (Index j = 0; j < t; ++j) {
            const auto [kk, qk] = gdn_key_query_dot(k, q, key + j * kd, kd);
            const float product = products[t][j + 1];
            keys[j] = -beta[t] * product * kk;
            queries[j] = product * qk;
        }
        queries[t] = dot(q, k, kd);
        for (Index j = 0; j < vd; ++j) {
            u[j] = (v[j] - products[t][0] * u[j]) * beta[t];
            y[j] *= products[t][0];
        }
        for (Index j = 0; j < t; ++j) scale_add(u, delta + j * vd, keys[j], vd);
        for (Index j = 0; j <= t; ++j) scale_add(y, delta + j * vd, queries[j], vd);
    }
    Index i = 0;
    for (; i < kd; ++i) {
        auto *row = state + i * vd;
        float coefficients[gdn_chunk_size];
        for (Index t = 0; t < count; ++t) coefficients[t] = products[count - 1][t + 1] * key[t * kd + i];
        for (Index j = 0; j < vd; ++j) row[j] *= products[count - 1][0];
        for (Index t = 0; t < count; ++t) scale_add(row, delta + t * vd, coefficients[t], vd);
    }
}

inline void gdn_projections(const Tensor &x, const Tensor &a, const Tensor &b,
                            Index head, Index row, Index rows, float *ap, float *bp, [[maybe_unused]] bool ordered) {
    const Index width = x.width(), offset = head * width;
    for (Index r = 0; r < rows; ++r) {
        ap[r] = bp[r] = 0.f;
        for (Index i = 0; i < width; ++i) {
            const float value = x.get((row + r) * width + i);
            ap[r] += value * a.get(offset + i);
            bp[r] += value * b.get(offset + i);
        }
    }
}

// Both prefill and decode pack heads consecutively into the first half
// of the existing F32 allocation. Runtime reset zeros the full allocation.
inline Byte *gdn_half_head(const Tensor &state, Index matrix_offset) {
    return state.data + matrix_offset * sizeof(std::uint16_t);
}

template<bool Store>
inline void gdn_half_state(float *working, Byte *slot, Index count) {
    auto *data = reinterpret_cast<_Float16 *>(slot);
    for (Index i = 0; i < count; ++i) {
        if constexpr (Store) data[i] = static_cast<_Float16>(working[i]);
        else working[i] = float(data[i]);
    }
}

inline bool gdn_use_half_state(const Tensor &state, const Tensor &next, bool wide_state) {
    const auto *policy = schedule::active;
    return policy && policy->use_half_state && policy->use_half_state() &&
           state.dense_f32() && next.dense_f32() && state.data == next.data && wide_state;
}

[[gnu::noinline]] inline void gdn_recurrent(Args inputs, Args outputs, int key_heads, int value_heads, int kd, int vd,
                          float qk_epsilon, float epsilon, std::string_view order, std::string_view gate,
                          std::string_view norm_mode, bool preprojected) {
    const auto &state = arg(inputs, 1), &qkv = arg(inputs, 2), &z = arg(inputs, 3), &x = arg(inputs, 4);
    const auto &b = arg(inputs, 5), &a = arg(inputs, 6), &a_log = arg(inputs, 7);
    const auto &bias = arg(inputs, 8), &weight = arg(inputs, 9);
    const auto &out = arg(outputs, 0), &next = arg(outputs, 2);
    const Index q_width = key_heads * kd, v_width = value_heads * vd;
    const Index rows = qkv.size() / (2 * q_width + v_width);
    if (!rows) return;
    const bool weighted_decode = rows < gdn_chunk_size && value_heads == 32;
    const bool wide_state = value_heads == 32 && kd == 128 && vd == 128;
    // Short prefill and decode both use the single-step recurrence.
    const Index chunk = rows >= gdn_chunk_size ? gdn_chunk_size : 1;
    const float query_scale = 1 / std::sqrt(float(kd));
    const Index matrix_size = kd * vd;
    const Index working_size = chunk * (2 * kd + 3 * vd);
    const bool dense = state.dense_f32() && next.dense_f32();
    const bool half_state = gdn_use_half_state(state, next, wide_state);
    // Other head geometries retain their cross-cluster single-step parity.
    const bool ordered = chunk == 1 && !wide_state;
    const auto squared_sum = [&](const float *values, Index width) {
        return (ordered ? reduce_f32<true>(values, width, true, false)
                        : reduce_f32<false>(values, width, true, false)).first;
    };
    const auto run_head = [&](Index head, ftt::span<float> tcm) {
        const Index qh = order == "tiled" ? head % key_heads : head / (value_heads / key_heads);
        const Index matrix = head * matrix_size;
        const bool use_tcm = tcm.size() >= std::size_t(matrix_size) && rows >= recurrent_prefill_tokens;
        const Index state_scratch = (!dense || half_state) && !use_tcm ? matrix_size : 0;
        thread_local Scratch<float> storage;
        auto memory = use_tcm && tcm.size() >= std::size_t(matrix_size + working_size)
                ? tcm.subspan(matrix_size, working_size) : storage.get(state_scratch + working_size);
        auto *recurrent = use_tcm ? tcm.data() : state_scratch ? memory.data() : next.floats() + matrix;
        float *query = memory.data() + state_scratch, *key = query + chunk * kd;
        float *value = key + chunk * kd, *core = value + chunk * vd, *delta = core + chunk * vd;
        const float rate = -std::exp(a_log.dense_f32() ? a_log.floats()[head] : a_log.get(head));
        const float offset = bias.dense_f32() ? bias.floats()[head] : bias.get(head);
        if (half_state) {
            gdn_half_state<false>(recurrent, gdn_half_head(state, matrix), matrix_size);
        } else if (state.dense_f32()) {
            const auto *source = state.floats() + matrix;
            if (source != recurrent) std::memmove(recurrent, source, matrix_size * sizeof(float));
        } else {
            for (Index i = 0; i < matrix_size; ++i) recurrent[i] = state.get_at(matrix + i);
        }
        const auto read = [&](Index at, float *target, Index width) {
            if (qkv.contiguous) read_floats(qkv, at, target, width);
            else for (Index i = 0; i < width; ++i) target[i] = qkv.get(at + i);
        };
        for (Index first = 0; first < rows; first += chunk) {
            const Index count = std::min(chunk, rows - first);
            float beta[gdn_chunk_size], decay[gdn_chunk_size];
            for (Index t = 0; t < count;) {
                const Index remaining = count - t;
                const Index batch = remaining >= 4 ? 4 : std::min<Index>(2, remaining);
                float ap[4], bp[4];
                if (preprojected) {
                    for (Index j = 0; j < batch; ++j) {
                        const Index i = (first + t + j) * value_heads + head;
                        ap[j] = a.dense_f32() ? a.floats()[i] : a.get(i);
                        bp[j] = b.dense_f32() ? b.floats()[i] : b.get(i);
                    }
                } else {
                    gdn_projections(x, a, b, head, first + t, batch, ap, bp, weighted_decode && !wide_state);
                }
                for (Index j = 0; j < batch; ++j) {
                    beta[t + j] = ftt::sigmoid(bp[j]);
                    const float dt = ap[j] + offset;
                    const float softplus = dt > 20 ? dt : std::log1p(std::exp(dt));
                    decay[t + j] = std::exp(rate * softplus);
                }
                t += batch;
            }
            for (Index t = 0; t < count; ++t) {
                const Index row = first + t, base = row * (2 * q_width + v_width);
                float *q = query + t * kd, *k = key + t * kd;
                read(base + qh * kd, q, kd);
                read(base + q_width + qh * kd, k, kd);
                read(base + 2 * q_width + head * vd, value + t * vd, vd);
                const auto norm = [&](const float *values) {
                    const float sum = squared_sum(values, kd);
                    return norm_mode == "add" ? std::sqrt(sum + qk_epsilon) : std::max(std::sqrt(sum), qk_epsilon);
                };
                const float qi = 1 / norm(q), ki = 1 / norm(k);
                for (Index i = 0; i < kd; ++i) {
                    q[i] = (q[i] * qi) * query_scale;
                    k[i] *= ki;
                }
            }
            if (count == 1 && half_state && rows == 1 && schedule::active->half_recurrent_step) {
                schedule::active->half_recurrent_step(gdn_half_head(next, matrix), query, key, value,
                                                      beta[0], decay[0], core);
            } else if (count == 1) {
                gdn_step(recurrent, query, key, value, beta[0], decay[0], core, delta, kd, vd, chunk == 1);
            } else {
                gdn_chunk(recurrent, query, key, value, beta, decay, core, delta, count, kd, vd);
            }
            for (Index t = 0; t < count; ++t) {
                float *y = core + t * vd;
                const float square = squared_sum(y, vd);
                const float inverse = 1 / std::sqrt(square / vd + epsilon);
                const Index offset = (first + t) * v_width + head * vd;
                for (Index j = 0; j < vd; ++j) {
                    const float g = gate == "sigmoid" ? ftt::sigmoid(z.get(offset + j)) : elementwise_value<elementwise_op::silu_accurate>(z.get(offset + j));
                    out.set(offset + j, y[j] * inverse * weight.get(j) * g);
                }
            }
        }
        if (half_state) {
            if (rows != 1 || !schedule::active->half_recurrent_step)
                gdn_half_state<true>(recurrent, gdn_half_head(next, matrix), matrix_size);
        } else if (next.dense_f32()) {
            auto *destination = next.floats() + matrix;
            if (destination != recurrent) {
                std::memmove(destination, recurrent, matrix_size * sizeof(float));
            }
        } else {
            for (Index i = 0; i < matrix_size; ++i) next.set_at(matrix + i, recurrent[i]);
        }
    };
    if (weighted_decode) {
        const auto run_x100 = [&](Index head) { run_head(head, {}); };
        schedule::parallel_host(0, value_heads, run_x100);
        return;
    }
    schedule::parallel_all(value_heads, [&](Index head, ftt::span<float> tcm) { run_head(head, tcm); });
}

[[gnu::noinline]] inline void gdn_conv_recurrent_out(
    Args inputs, Args outputs, int taps, std::string_view conv_order,
    int key_heads, int value_heads, int kd, int vd,
    float qk_epsilon, float epsilon, std::string_view value_head_order,
    std::string_view output_gate, std::string_view qk_norm_mode, bool preprojected_gates) {
    const auto &conv_x = arg(inputs, 0), &history = arg(inputs, 1), &conv_weight = arg(inputs, 3);
    const auto &state = arg(inputs, 5), &z = arg(inputs, 6), &x = arg(inputs, 7);
    const auto &b = arg(inputs, 8), &a = arg(inputs, 9), &a_log = arg(inputs, 10);
    const auto &bias = arg(inputs, 11), &rec_weight = arg(inputs, 12), &out_weight = arg(inputs, 13);
    const auto &conv_next = arg(outputs, 0), &rec_next = arg(outputs, 1), &attn_out = arg(outputs, 2);
    const Index width = conv_x.width(), rows = conv_x.size() / width, v_width = value_heads * vd;
    const auto none = Tensor::scalar(0);
    thread_local Scratch<float> conv_storage;
    auto *resident = schedule::team();
    const auto conv = resident ? resident->shared_scratch<float>(rows * width, 6)
                               : conv_storage.get(rows * width);
    const Tensor conv_out(reinterpret_cast<Byte *>(conv.data()), Type::f32, {rows, width}, {width, 1});
    thread_local Scratch<float> rec_storage;
    const auto rec = resident ? resident->shared_scratch<float>(rows * v_width, 7)
                              : rec_storage.get(rows * v_width);
    const Tensor rec_out(reinterpret_cast<Byte *>(rec.data()), Type::f32, {rows, v_width}, {v_width, 1});
    gdn_convolution({conv_x, history, arg(inputs, 2), conv_weight}, {conv_out, conv_next}, taps, conv_order);
    gdn_recurrent({arg(inputs, 4), state, conv_out, z, x, b, a, a_log, bias, rec_weight},
                  {rec_out, none, rec_next}, key_heads, value_heads, kd, vd, qk_epsilon, epsilon,
                  value_head_order, output_gate, qk_norm_mode, preprojected_gates);
    quantized_matmul({rec_out, out_weight}, {attn_out}, "Q8_0", "q8_0_rne_f32");
    std::atomic_signal_fence(std::memory_order_acq_rel);
}

[[gnu::noinline]] inline void ple_grouped_gate(Args inputs, Args outputs, float ke, float qe, float scale) {
    const auto &key = arg(inputs, 0), &query = arg(inputs, 1), &ks = arg(inputs, 2), &qs = arg(inputs, 3);
    const auto &out = *outputs.begin();
    const Index width = key.width();
    recurrent_rows(key.shape[0], out.size(), [&](Index row) {
        float kk = 0, qq = 0;
        for (Index i = 0; i < width; ++i) {
            const Index at = row * width + i;
            const float k = key.get(at), q = query.get(at);
            kk += k * k;
            qq += q * q;
        }
        const float ki = 1 / std::sqrt(kk / width + ke);
        const float qi = 1 / std::sqrt(qq / width + qe);
        // Match the FP32 normalization and scaling boundaries of the prefill
        // decomposition before reducing the key-query products.
        float dot_product = 0;
        for (Index i = 0; i < width; ++i) {
            const Index at = row * width + i;
            const float k = (key.get(at) * ki) * ks.get(at % ks.size());
            const float q = (query.get(at) * qi) * qs.get(at % qs.size());
            dot_product += k * q;
        }
        out.set(row, ple_activation(dot_product * scale));
    });
}

[[gnu::noinline]] inline void ple_gated_norm(Args inputs, Args outputs, float epsilon) {
    const auto &gate = arg(inputs, 0), &value = arg(inputs, 1), &scale = arg(inputs, 2);
    const auto &raw = arg(outputs, 0), &norm = arg(outputs, 1);
    const Index width = value.width(), groups = gate.width();
    recurrent_rows(value.shape[0], gate.size(), [&](Index row) {
        const float g = gate.get(row);
        float squares = 0;
        for (Index i = 0; i < width; ++i) {
            const float v = g * value.get(row / groups * width + i);
            squares += v * v;
            raw.set(row * width + i, v);
        }
        const float inverse = 1 / std::sqrt(squares / width + epsilon);
        for (Index i = 0; i < width; ++i) {
            const float v = g * value.get(row / groups * width + i);
            norm.set(row * width + i, v * inverse * scale.get(row % groups * width + i));
        }
    });
}

[[gnu::noinline]] inline void ple_short_conv(Args inputs, Args outputs, int dilation) {
    const auto &x = arg(inputs, 0), &history = arg(inputs, 1), &weight = arg(inputs, 2);
    const auto &out = arg(outputs, 0), &next = arg(outputs, 1);
    const Index width = x.width(), past = history.size() / width, rows = x.size() / width;
    const Index taps = weight.size() / width;
    const auto convolve_channel = [&](Index channel) {
        thread_local Scratch<float> storage;
        auto window = storage.get(past + rows);
        for (Index row = 0; row < past; ++row) window[row] = history.get(row * width + channel);
        for (Index row = 0; row < rows; ++row) window[past + row] = x.get(row * width + channel);
        for (Index row = 0; row < rows; ++row) {
            float sum = 0;
            for (Index tap = 0; tap < taps; ++tap) {
                const Index w = weight.rank == 3 ? channel * taps + tap : tap * width + channel;
                sum = std::fma(window[past + row - (taps - 1 - tap) * dilation], weight.get(w), sum);
            }
            float value = elementwise_value<elementwise_op::silu_accurate>(sum);
            for (unsigned i = 3; i < inputs.size(); ++i) value += arg(inputs, i).get(row * width + channel);
            out.set(row * width + channel, value);
        }
        for (Index row = 0; row < past; ++row) next.set(row * width + channel, window[rows + row]);
    };
    if (rows >= recurrent_prefill_tokens) schedule::parallel_host(0, width, convolve_channel);
    else element_ranges(width, convolve_channel);
}
} // namespace ftt::kernels::strided
