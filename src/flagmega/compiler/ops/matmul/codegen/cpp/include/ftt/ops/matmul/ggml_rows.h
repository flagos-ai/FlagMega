/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/matmul/ggml_projection.h>
#include <ftt/quant/compat_encoding.h>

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


template <class Arch, quantized::encoding Codec, int K, int Tokens, class Source, class B, class A>
bool gdn_project_gates(Source input, B b, A a, dim_t heads, float *out_b, float *out_a) {
    const auto active = [heads](dim_t head) { return head < heads; };
    if constexpr (Tokens > 1)
        if (ggml_rows_pair<Arch, Codec, K, Tokens, activation_format::fp16>(
                input, b, a, active, heads, out_b, out_a)) return true;
    constexpr int batch = 64;
    for (int first = 0; first + batch <= Tokens; first += batch) {
        if (!ggml_rows_pair<Arch, Codec, K, batch, activation_format::i16_block32>(
                [&](dim_t row) { return input(first + row); }, b, a, active, heads,
                out_b + first * heads, out_a + first * heads)) return false;
    }
    if constexpr (Tokens % batch != 0) {
        constexpr int first = Tokens / batch * batch;
        return ggml_rows_pair<Arch, Codec, K, Tokens % batch, activation_format::i16_block32>(
            [&](dim_t row) { return input(first + row); }, b, a, active, heads,
            out_b + first * heads, out_a + first * heads);
    }
    return true;
}

} // namespace ftt::kernels
