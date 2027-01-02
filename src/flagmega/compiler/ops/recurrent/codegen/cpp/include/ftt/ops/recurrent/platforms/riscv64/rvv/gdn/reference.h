// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#if defined(__riscv_vector) && defined(__riscv_zvfh)
inline void depthwise_conv_silu_rvv(const float * input, const float * weight, const float * history,
                                    float * next_history, float * output, int tokens, int channels,
                                    int kernel, int lanes) {
    const int taps = kernel - 1;
    const size_t fixed_vl = lanes == 8 ? __riscv_vsetvl_e32m2(8) : 0;
    if (input != output && kernel == 4 && fixed_vl == 8 && __riscv_vsetvlmax_e32m2() == 8 && channels % 8 == 0) {
        depthwise_conv_silu_four_taps(input, weight, history, next_history, output, tokens, channels);
        return;
    }
    for (int token = 0; token < tokens; ++token) {
        const float * source = token == 0 ? history : next_history;
        for (int channel = 0; channel < channels; channel += lanes) {
            const int group_size = std::min(lanes, channels - channel);
            for (int offset = 0; offset < group_size;) {
                const size_t vl = fixed_vl == 8 && group_size == 8 ? 8 : __riscv_vsetvl_e32m2(group_size - offset);
                const int lane = channel + offset;
                const float * filter = weight + lane * kernel;
                const float * past = source + channel * taps + offset;
                float * next = next_history + channel * taps + offset;
                const auto current = __riscv_vle32_v_f32m2(input + token * channels + lane, vl);
                auto sum = __riscv_vfmv_v_f_f32m2(0.0f, vl);
                if (kernel == 4) {
                    const auto p0 = __riscv_vle32_v_f32m2(past, vl);
                    const auto p1 = __riscv_vle32_v_f32m2(past + lanes, vl);
                    const auto p2 = __riscv_vle32_v_f32m2(past + 2 * lanes, vl);
                    const auto w0 = __riscv_vlse32_v_f32m2(filter, 16, vl);
                    const auto w1 = __riscv_vlse32_v_f32m2(filter + 1, 16, vl);
                    const auto w2 = __riscv_vlse32_v_f32m2(filter + 2, 16, vl);
                    const auto w3 = __riscv_vlse32_v_f32m2(filter + 3, 16, vl);
                    sum = __riscv_vfmacc_vv_f32m2(sum, p0, w0, vl);
                    sum = __riscv_vfmacc_vv_f32m2(sum, p1, w1, vl);
                    sum = __riscv_vfmacc_vv_f32m2(sum, p2, w2, vl);
                    sum = __riscv_vfmacc_vv_f32m2(sum, current, w3, vl);
                    __riscv_vse32_v_f32m2(next, p1, vl);
                    __riscv_vse32_v_f32m2(next + lanes, p2, vl);
                } else {
                    for (int tap = 0; tap < taps; ++tap) {
                        const auto p = __riscv_vle32_v_f32m2(past + tap * lanes, vl);
                        const auto w = __riscv_vlse32_v_f32m2(filter + tap, kernel * sizeof(float), vl);
                        sum = __riscv_vfmacc_vv_f32m2(sum, p, w, vl);
                        if (tap > 0) {
                            __riscv_vse32_v_f32m2(next + (tap - 1) * lanes, p, vl);
                        }
                    }
                    const auto w = __riscv_vlse32_v_f32m2(filter + taps, kernel * sizeof(float), vl);
                    sum = __riscv_vfmacc_vv_f32m2(sum, current, w, vl);
                }
                if (taps > 0) {
                    __riscv_vse32_v_f32m2(next + (taps - 1) * lanes, current, vl);
                }
                __riscv_vse32_v_f32m2(
                    output + token * channels + lane,
                    ftt::riscv64::sigmoid_or_silu_f32m2<gdn_math_policy>(sum, vl, true), vl);
                offset += vl;
            }
        }
    }
}

#endif

inline void depthwise_conv_silu(const float * input, const float * weight, const float * history,
                                float * next_history, float * output, int tokens, int channels,
                                int kernel, int lanes) {
#if defined(__riscv_vector) && defined(__riscv_zvfh)
    if (!next_history) {
#if defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
        if (tokens > 0 && input != output && kernel == 4 && lanes == 8 && channels % 8 == 0
                && __riscv_vsetvlmax_e32m2() == 8) {
            depthwise_conv_silu_four_taps(input, weight, history, nullptr, output, tokens, channels);
            return;
        }
#endif
    } else if (tokens > 0 && (kernel == 1 || channels % lanes == 0)) {
        depthwise_conv_silu_rvv(input, weight, history, next_history, output, tokens, channels, kernel, lanes);
        return;
    }
#endif
    const int history_size = kernel - 1;
    if (!next_history) {
        // Retain only a channel's rolling history so even aliased input/output works.
        std::vector<float> past(history_size);
        for (int channel = 0; channel < channels; ++channel) {
            const auto * source = history_size ? history + channel / lanes * history_size * lanes + channel % lanes : nullptr;
            for (int i = 0; i < history_size; ++i) { past[i] = source[i * lanes]; }
            const float * filter = weight + channel * kernel;
            for (int token = 0; token < tokens; ++token) {
                const int index = token * channels + channel;
                const float current = input[index];
                float sum = 0.f;
                for (int i = 0; i < history_size; ++i) { sum = std::fma(past[i], filter[i], sum); }
                sum = std::fma(current, filter[history_size], sum);
                output[index] = sum * sigmoid(sum);
                if (history_size) {
                    std::move(past.begin() + 1, past.end(), past.begin());
                    past.back() = current;
                }
            }
        }
        return;
    }
    if (history != next_history) {
        std::copy_n(history, channels * history_size, next_history);
    }
    for (int token = 0; token < tokens; ++token) {
        for (int channel = 0; channel < channels; ++channel) {
            // Physical state is [channel group, history position, lane].
            float * past = next_history + channel / lanes * history_size * lanes + channel % lanes;
            const float * filter = weight + channel * kernel;
            const float current = input[token * channels + channel];
            float sum = 0.0f;
            for (int i = 0; i < history_size; ++i) {
                sum = std::fma(past[i * lanes], filter[i], sum);
            }
            sum = std::fma(current, filter[history_size], sum);
            output[token * channels + channel] = sum * sigmoid(sum);
            for (int i = 1; i < history_size; ++i) {
                past[(i - 1) * lanes] = past[i * lanes];
            }
            if (history_size > 0) { past[(history_size - 1) * lanes] = current; }
        }
    }
}

struct GatedDeltaGeometry {
    int key_heads, value_heads, key_width, value_width;
    float epsilon, qk_epsilon;
    bool tiled, additive_norm;
};

struct GatedDeltaGates {
    float beta, decay;
};

inline GatedDeltaGates delta_gates(float beta, float decay, float coefficient, float bias) {
    const float dt = decay + bias;
    const float softplus = dt > 20.0f ? dt : std::log1p(std::exp(dt));
    return {sigmoid(beta), std::exp(coefficient * softplus)};
}

#if defined(__riscv_vector) && defined(__riscv_zvfh)
inline void delta_gates_rvv(const float * beta_projection, const float * decay_projection,
                            float a, float bias, float * beta, float * decay, int count, int stride);
#endif

inline float delta_decay_coefficient(float log_a) {
#if defined(__riscv_vector) && defined(__riscv_zvfh) && defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
    const float x = std::clamp(log_a, -87.0f, 88.0f);
    const auto result = ftt::riscv64::fast_exp(__riscv_vfmv_v_f_f32m2(x, 1), 1);
    return -__riscv_vfmv_f_s_f32m2_f32(result);
#else
    return -std::exp(log_a);
#endif
}

inline void export_delta_gates(const float * beta_projection, const float * decay_projection,
                               const float * a_log, const float * dt_bias, float * beta, float * decay,
                               int tokens, int heads) {
    for (int head = 0; head < heads; ++head) {
        const float coefficient = delta_decay_coefficient(a_log[head]);
#if defined(__riscv_vector) && defined(__riscv_zvfh)
        constexpr int tile = 16;
        float beta_tile[tile], decay_tile[tile];
        for (int start = 0; start < tokens; start += tile) {
            const int count = std::min(tile, tokens - start);
            const int first = start * heads + head;
            delta_gates_rvv(beta_projection + first, decay_projection + first, coefficient, dt_bias[head],
                            beta_tile, decay_tile, count, heads);
            for (int t = 0; t < count; ++t) {
                beta[first + t * heads] = beta_tile[t];
                decay[first + t * heads] = decay_tile[t];
            }
        }
#else
        for (int row = head; row < tokens * heads; row += heads) {
            const auto gates = delta_gates(beta_projection[row], decay_projection[row], coefficient, dt_bias[head]);
            beta[row] = gates.beta;
            decay[row] = gates.decay;
        }
#endif
    }
}

template <typename Cell = float>
inline void gated_delta_rule_scalar(const float * qkv, const float * z, const float * beta_projection,
                             const float * decay_projection, const float * a_log, const float * dt_bias,
                             const float * norm_weight, const Cell * state, Cell * next_state,
                             float * output, int tokens, GatedDeltaGeometry cfg, bool log_coefficient) {
    const int key_size = cfg.key_heads * cfg.key_width;
    const int value_size = cfg.value_heads * cfg.value_width;
    if (tokens == 0) {
        if (next_state && state != next_state) { std::copy_n(state, value_size * cfg.key_width, next_state); }
        return;
    }
    std::vector<Cell> scratch_state;
    if (!next_state && tokens > 1) {
        scratch_state.resize(value_size * cfg.key_width);
        next_state = scratch_state.data();
    }
    std::vector<float> decayed(cfg.key_width);
    const int repeats = cfg.value_heads / cfg.key_heads;
    const float query_scale = 1.0f / std::sqrt(static_cast<float>(cfg.key_width));
    alignas(64) float stack_query[256], stack_key[256];
    std::vector<float> wide_scratch(cfg.key_width > 256 ? 2 * cfg.key_width : 0);
    float * query = wide_scratch.empty() ? stack_query : wide_scratch.data();
    float * key = wide_scratch.empty() ? stack_key : wide_scratch.data() + cfg.key_width;
    for (int token = 0; token < tokens; ++token) {
        const float * current = qkv + token * (2 * key_size + value_size);
        for (int head = 0; head < cfg.value_heads; ++head) {
            const int key_head = cfg.tiled ? head % cfg.key_heads : head / repeats;
            const float * raw_q = current + key_head * cfg.key_width;
            const float * raw_k = raw_q + key_size;
            float q2 = 0.0f, k2 = 0.0f;
            for (int i = 0; i < cfg.key_width; ++i) {
                q2 += raw_q[i] * raw_q[i];
                k2 += raw_k[i] * raw_k[i];
            }
            const float q_norm = cfg.additive_norm ? std::sqrt(q2 + cfg.qk_epsilon)
                                                   : std::max(std::sqrt(q2), cfg.qk_epsilon);
            const float k_norm = cfg.additive_norm ? std::sqrt(k2 + cfg.qk_epsilon)
                                                   : std::max(std::sqrt(k2), cfg.qk_epsilon);
            for (int i = 0; i < cfg.key_width; ++i) {
                query[i] = raw_q[i] / q_norm * query_scale;
                key[i] = raw_k[i] / k_norm;
            }
            const int row = token * cfg.value_heads + head;
            const auto gates = a_log ? delta_gates(beta_projection[row], decay_projection[row],
                    log_coefficient ? -std::exp(a_log[head]) : a_log[head], dt_bias[head])
                : GatedDeltaGates{beta_projection[row], decay_projection[row]};
            const float * value = current + 2 * key_size + head * cfg.value_width;
            const float * gate = z ? z + row * cfg.value_width : nullptr;
            float * out = output ? output + row * cfg.value_width : nullptr;
            float rms = 0.0f;
            for (int v = 0; v < cfg.value_width; ++v) {
                // Physical state is [value head, value coordinate, key coordinate].
                const int offset = (head * cfg.value_width + v) * cfg.key_width;
                const Cell * previous = (token == 0 ? state : next_state) + offset;
                Cell * cell = next_state ? next_state + offset : nullptr;
                float recalled = 0.0f;
                for (int k = 0; k < cfg.key_width; ++k) {
                    decayed[k] = static_cast<float>(previous[k]) * gates.decay;
                    recalled += decayed[k] * key[k];
                }
                const float delta = (value[v] - recalled) * gates.beta;
                float core = 0.0f;
                for (int k = 0; k < cfg.key_width; ++k) {
                    const float updated = decayed[k] + key[k] * delta;
                    if (cell) { cell[k] = static_cast<Cell>(updated); }
                    if (out) { core += updated * query[k]; }
                }
                if (out) { out[v] = core; }
                rms += core * core;
            }
            if (gate && out) {
                const float inv = 1.0f / std::sqrt(rms / cfg.value_width + cfg.epsilon);
                for (int v = 0; v < cfg.value_width; ++v) {
                    out[v] = out[v] * inv * norm_weight[v] * (gate[v] * sigmoid(gate[v]));
                }
            }
        }
    }
}
