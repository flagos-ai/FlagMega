// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once


// Rows are laid out as [token, value head, value coordinate].
inline void gdn_rmsnorm_silu_gate(const float * y, const float * z, const float * norm_weight,
                                  float eps, size_t tokens, size_t value_heads, size_t value_width,
                                  float * output) {
    for (size_t row = 0; row < tokens * value_heads; ++row) {
        const size_t offset = row * value_width;
        const float * input = y + offset;
        float * out = output + offset;
#if defined(__riscv_vector) && defined(__riscv_zvfh) && defined(FLAGMEGA_FAST_MATH) && FLAGMEGA_FAST_MATH
        if (z) { finish_delta_output(out, z + offset, norm_weight, value_width, eps, input); }
        else if (out != input) { std::copy_n(input, value_width, out); }
#else
        if (out != input) { std::copy_n(input, value_width, out); }
        if (!z) { continue; }
        const float * gate = z + offset;
#if defined(__riscv_vector) && defined(__riscv_zvfh)
        finish_delta_output(out, gate, norm_weight, value_width, eps);
#else
        float rms = 0.0f;
        for (size_t v = 0; v < value_width; ++v) { rms += out[v] * out[v]; }
        const float inv = 1.0f / std::sqrt(rms / value_width + eps);
        for (size_t v = 0; v < value_width; ++v) {
            out[v] = out[v] * inv * norm_weight[v] * (gate[v] * sigmoid(gate[v]));
        }
#endif
#endif
    }
}

inline void gated_delta_rule(const float * qkv, const float * z, const float * beta_projection,
                             const float * decay_projection, const float * a_log, const float * dt_bias,
                             const float * norm_weight, const float * state, float * next_state,
                             float * output, int tokens, GatedDeltaGeometry cfg, bool log_coefficient = true,
                             [[maybe_unused]] bool exact_rows = false) {
#if defined(__riscv_vector) && defined(__riscv_zvfh)
    if (tokens > 0 && (next_state || tokens <= 8) && cfg.key_width <= 256 && cfg.value_width <= 256) {
        gated_delta_rule_rvv(qkv, z, beta_projection, decay_projection, a_log, dt_bias,
                             norm_weight, reinterpret_cast<const DeltaState *>(state),
                             reinterpret_cast<DeltaState *>(next_state), output, tokens, cfg, log_coefficient, exact_rows);
        return;
    }
#endif
    gated_delta_rule_scalar(qkv, z, beta_projection, decay_projection, a_log, dt_bias,
                            norm_weight, reinterpret_cast<const DeltaState *>(state),
                            reinterpret_cast<DeltaState *>(next_state), output, tokens, cfg, log_coefficient);
}

inline void commit_gdn_prefix(const float * raw, const float * convolved, const float * beta, const float * decay,
                              float * history, float * recurrent, int tokens, int taps, int lanes,
                              GatedDeltaGeometry cfg) {
    if (tokens <= 0) { return; }
    const int channels = 2 * cfg.key_heads * cfg.key_width + cfg.value_heads * cfg.value_width;
    const int retained = std::max(0, taps - tokens);
    for (int channel = 0; channel < channels; channel += lanes) {
        const int group_lanes = std::min(lanes, channels - channel);
        float * group = history + channel * taps;
        std::copy_n(group + (taps - retained) * lanes, retained * lanes, group);
        for (int tap = retained; tap < taps; ++tap) {
            std::copy_n(raw + (tokens - taps + tap) * channels + channel, group_lanes, group + tap * lanes);
        }
    }
#if defined(__riscv_vector) && defined(__riscv_zvfh)
    if (cfg.key_width <= 256 && cfg.value_width <= 256) {
        auto * cells = reinterpret_cast<DeltaState *>(recurrent);
        gated_delta_rule_rvv(convolved, nullptr, beta, decay, nullptr, nullptr, nullptr,
                             cells, cells, nullptr, tokens, cfg, false, false);
        return;
    }
#endif
    gated_delta_rule_scalar(convolved, nullptr, beta, decay, nullptr, nullptr, nullptr,
                            reinterpret_cast<DeltaState *>(recurrent), reinterpret_cast<DeltaState *>(recurrent),
                            nullptr, tokens, cfg, false);
}

inline void dense_projection(const float * values, const float * weights, float * output,
                             int tokens, int rows, int columns) {
    for (int token = 0; token < tokens; ++token) {
        for (int row = 0; row < rows; ++row) {
            float sum = 0.0f;
#if defined(__riscv_vector) && defined(__riscv_zvfh)
            const size_t vlmax = __riscv_vsetvl_e32m4(columns);
            auto accum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
            for (int k = 0; k < columns;) {
                const size_t vl = __riscv_vsetvl_e32m4(columns - k);
                const auto x = __riscv_vle32_v_f32m4(values + token * columns + k, vl);
                const auto w = __riscv_vle32_v_f32m4(weights + row * columns + k, vl);
                accum = __riscv_vfmacc_vv_f32m4_tu(accum, x, w, vl);
                k += vl;
            }
            sum = sum_f32m4(accum, vlmax);
#else
            for (int k = 0; k < columns; ++k) {
                sum += values[token * columns + k] * weights[row * columns + k];
            }
#endif
            output[token * rows + row] = sum;
        }
    }
}
