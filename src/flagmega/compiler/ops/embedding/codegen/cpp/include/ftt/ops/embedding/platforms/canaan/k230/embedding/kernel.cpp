// Copyright 2026 FlagOS Contributors
// Portions Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
// Numerical source: ggml CPU ops.cpp and vec.h (MIT, ggml authors).
#include <ftt/ops/embedding/platforms/canaan/k230/embedding/kernel.h>
#include <ftt/ops/embedding/embedding_iq4_xs.h>
#include <flagmega/platforms/canaan/k230/validation.h>
#include <ftt/quant/ggml_encoding.h>

namespace flagmega_k230_cpu {

void embedding_iq4_f32(const void * weights, size_t weight_bytes, int64_t vocabulary, int64_t columns,
                       const int32_t * ids, int64_t tokens, float * output) {
    using namespace ftt::quantized;
    constexpr auto encoding = GGML::IQ4_XS;
    constexpr int elements = block_elements<encoding>;
    matrix_shape(vocabulary, columns);
    require(weights && ids && output && tokens > 0 && tokens <= INT32_MAX && columns % elements == 0,
            "K230 CPU invalid IQ4 embedding inputs");
    const size_t row_bytes = product(size_t(columns / elements), block_bytes<encoding>);
    require(weight_bytes == product(size_t(vocabulary), row_bytes), "K230 CPU IQ4 embedding byte extent mismatch");
    for (int64_t i = 0; i < tokens; ++i) {
        require(ids[i] >= 0 && ids[i] < vocabulary, "K230 CPU embedding token is out of bounds");
    }
    const auto * packed = static_cast<const uint8_t *>(weights);
    ftt::ops::embedding::portable::embedding_iq4_xs_f32(packed, row_bytes, columns, ids, tokens, output);
}

} // namespace flagmega_k230_cpu
