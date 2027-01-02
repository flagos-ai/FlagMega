// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp and vec.h (MIT, ggml authors).
#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace ftt::ops::attention::portable {

inline void rotary_f32_row(int64_t position, int64_t head_dim, float theta,
                           float * cosine, float * sine) {
    const int64_t half = head_dim / 2;
    const float theta_scale = powf(theta, -2.0f / float(head_dim));
    float angle = float(position);
    for (int64_t i = 0; i < half; ++i) {
        cosine[i] = cosine[i + half] = cosf(angle);
        sine[i] = sine[i + half] = sinf(angle);
        angle *= theta_scale;
    }
}

inline void rotary_positions(const int32_t * positions, int tokens, int width, float theta,
                             std::array<int, 4> sections, bool interleaved, bool multi_axis,
                             float * cosine, float * sine, int position_stride = 0) {
    if (!position_stride) { position_stride = tokens; }
    const float scale = std::pow(theta, -2.0f / width);
    const int half = width / 2;
    for (int token = 0; token < tokens; ++token) {
        const float position = positions[token];
        std::array<float, 4> angle{position, position, position, 0.0f};
        if (multi_axis) {
            for (int axis = 1; axis < 4; ++axis) {
                angle[axis] = positions[axis * position_stride + token];
            }
        }
        for (int pair = 0; pair < half; ++pair) {
            int axis = 0;
            if (interleaved) {
                axis = pair % 3;
                if (pair >= 3 * sections[axis]) {
                    axis = 3;
                }
            } else if (sections[0] + sections[1] + sections[2] + sections[3]) {
                axis = (pair >= sections[0]) + (pair >= sections[0] + sections[1]) +
                       (pair >= sections[0] + sections[1] + sections[2]);
            }
            const int offset = token * width + pair;
            cosine[offset] = cosine[offset + half] = std::cos(angle[axis]);
            sine[offset] = sine[offset + half] = std::sin(angle[axis]);
            for (float & value : angle) {
                value *= scale;
            }
        }
    }
}

inline void apply_rotary(const float * input, const float * cosine, const float * sine, int tokens,
                         int heads, int width, int rotary_width, float * result) {
    const int half = rotary_width / 2;
    for (int token = 0; token < tokens; ++token) {
        const float * c = cosine + token * rotary_width;
        const float * s = sine + token * rotary_width;
        for (int head = 0; head < heads; ++head) {
            const int offset = (token * heads + head) * width;
            for (int pair = 0; pair < half; ++pair) {
                const float x = input[offset + pair];
                const float y = input[offset + pair + half];
                result[offset + pair] = x * c[pair] - y * s[pair];
                result[offset + pair + half] = x * s[pair + half] + y * c[pair + half];
            }
            for (int i = rotary_width; i < width; ++i) {
                result[offset + i] = input[offset + i];
            }
        }
    }
}

} // namespace ftt::ops::attention::portable
