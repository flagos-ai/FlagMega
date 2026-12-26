/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "ggml_projection.h"
#include "../quant/compat_encoding.h"

namespace ftt::kernels {

template<class Arch, quantized::encoding Encoding, dim_t Width, dim_t Rows, activation_format Activation,
         class Source, class Weight, class Active>
bool ggml_rows(Source source, Weight weight, Active active, dim_t columns, float *out,
               dim_t stride = 0, float *const *blocks = nullptr) {
    if (!blocks && !out) return false;
    if (!stride) stride = columns;
    ggml_projection<Arch, quantized::codec_encoding_t<Encoding>, Activation>(
        Rows, columns, Width, [&](dim_t r, dim_t k) { return ftt::to_float(source(r)[k]); }, weight, active,
        [&](dim_t r, dim_t n, float value) {
            if (blocks) blocks[n / 32][r * stride + n % 32] = value;
            else out[r * stride + n] = value;
        });
    return true;
}

template<class Arch, quantized::encoding Encoding, dim_t Width, dim_t Rows, activation_format Activation,
         class Source, class Gate, class Up, class Active>
bool ggml_rows_pair(Source source, Gate gate, Up up, Active active, dim_t columns, float *out_gate, float *out_up) {
    return ggml_rows<Arch, Encoding, Width, Rows, Activation>(source, gate, active, columns, out_gate) &&
           ggml_rows<Arch, Encoding, Width, Rows, Activation>(source, up, active, columns, out_up);
}

} // namespace ftt::kernels
