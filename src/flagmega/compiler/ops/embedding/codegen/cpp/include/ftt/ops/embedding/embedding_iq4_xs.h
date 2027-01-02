// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp and vec.h (MIT, ggml authors).
#pragma once

#include <ftt/quant/ggml_encoding.h>
#include <cstddef>
#include <cstdint>

namespace ftt::ops::embedding::portable {

inline void embedding_iq4_xs_f32(const uint8_t * packed, size_t row_bytes, int64_t columns,
                                 const int32_t * ids, int64_t tokens, float * output) {
    using namespace ftt::quantized;
    constexpr auto encoding = GGML::IQ4_XS;
    for (int64_t i = 0; i < tokens; ++i) {
        decode_row<encoding>(packed + size_t(ids[i]) * row_bytes, output + i * columns, int(columns));
    }
}

} // namespace ftt::ops::embedding::portable
