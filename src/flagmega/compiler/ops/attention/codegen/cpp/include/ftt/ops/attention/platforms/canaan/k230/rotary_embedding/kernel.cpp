// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp and vec.h (MIT, ggml authors).
#include <ftt/ops/attention/platforms/canaan/k230/rotary_embedding/kernel.h>
#include <ftt/ops/attention/rotary_positions.h>
#include <flagmega/platforms/canaan/k230/validation.h>
#include <ftt/ops/attention/platforms/canaan/k230/cache_detail.h>
#include <cmath>

namespace flagmega_k230_cpu {

void rotary_f32(const CacheView & state, const CacheConfig & config, float theta,
                float * cosine, float * sine) {
    require(state.seq_lens, "K230 CPU missing rotary position");
    validate_state(state, config, state.seq_lens[0]);
    require(state.seq_lens[0] < capacity(config) && cosine && sine && std::isfinite(theta) && theta > 0.0f,
            "K230 CPU invalid rotary inputs");
    ftt::ops::attention::portable::rotary_f32_row(state.seq_lens[0], config.head_dim, theta, cosine, sine);
}

} // namespace flagmega_k230_cpu
