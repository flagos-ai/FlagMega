/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "quant/encoding.h"
#include "quant/codec.h"
#include "quant/block_view.h"
#include <ftt/ops/matmul/quantized_prefill.h>

namespace ftt::quantized {

// Stream prefetch for the weight-row loops the kernels render: the artifact's
// rdata is a file mapping (no huge pages), so the first touch of every 4 KiB
// page pays a TLB walk that a weight stream must overlap with compute. The
// weight templates issue this a few KiB ahead of the row being computed; a
// row call itself is far too short to hide the walk, so the prefetch has to
// be issued from the row-group loop, not from inside dot().
//
// The distance is tunable at run time (FTT_PF_BYTES): the board measurement
// (2026-12-01) recovered the full ~41 GB/s anonymous rate only from ~8 KiB
// ahead, and the 4 KiB the call sites used for leaves DRAM latency and the
// page walk exposed at the measured ~25-41 GB/s file-mapping rates. Larger
// distances cover several row groups of the same expert stream.
FTT_DEVICE_INLINE void prefetch_bytes(const void *address) { FTT_PF(address); }

FTT_DEVICE_INLINE long prefetch_distance() {
#if defined(FTT_CPU_PREFETCH)
    static const long distance = [] {
        const char *value = std::getenv("FTT_PF_BYTES");
        long bytes = value != nullptr ? std::atol(value) : FTT_CPU_PREFETCH_BYTES;
        return bytes > 0 ? bytes : 0;
    }();
    return distance;
#else
    return 0;
#endif
}

// Projection with int16_block32 activation quantization: each 32-feature
// block of the activation is rounded to int16 codes against its own FP32
// scale amax / 32767 (round to nearest even, clamped to +-32767), and the
// rounded activation q * scale multiplies the decoded weight. The reference
// evaluator defines the same rounding (math._block_scaled).
template <encoding Format, class T>
FTT_DEVICE_INLINE float dot_int16_block32(const T *source, const unsigned char *row, dim_t k) {
    float accumulator = 0.0f;
    FTT_NO_UNROLL
    for (dim_t base = 0; base + 32 <= k; base += 32) {
        float amax = 0.0f;
        FTT_NO_UNROLL
        for (int lane = 0; lane < 32; ++lane) {
            const float magnitude = __builtin_fabsf(to_float(source[base + lane]));
            amax = magnitude > amax ? magnitude : amax;
        }
        const float scale = amax / 32767.0f;
        const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
        FTT_NO_UNROLL
        for (int lane = 0; lane < 32; ++lane) {
            float code = __builtin_rintf(to_float(source[base + lane]) * inverse);
            code = code > 32767.0f ? 32767.0f : (code < -32767.0f ? -32767.0f : code);
            accumulator += decode<Format>(row, base + lane) * (code * scale);
        }
    }
    return accumulator;
}

// The int16_block32 activation rounded once per kernel instead of once per
// weight row: values[i] is the rounded activation q * scale that
// dot_int16_block32 forms, so dot<Format>(values, row, K) gives the same
// result. A trailing partial block is dropped, as dot_int16_block32 drops it.
template <dim_t K>
struct int16_block32_activation {
    float values[K];

    // A null source leaves the values unset: the caller does not read them.
    template <class T>
    FTT_DEVICE_INLINE explicit int16_block32_activation(const T *source) {
        if (source == nullptr) return;
        dim_t base = 0;
        FTT_NO_UNROLL
        for (; base + 32 <= K; base += 32) {
            float amax = 0.0f;
            FTT_NO_UNROLL
            for (int lane = 0; lane < 32; ++lane) {
                const float magnitude = __builtin_fabsf(to_float(source[base + lane]));
                amax = magnitude > amax ? magnitude : amax;
            }
            const float scale = amax / 32767.0f;
            const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
            FTT_NO_UNROLL
            for (int lane = 0; lane < 32; ++lane) {
                float code = __builtin_rintf(to_float(source[base + lane]) * inverse);
                code = code > 32767.0f ? 32767.0f : (code < -32767.0f ? -32767.0f : code);
                values[base + lane] = code * scale;
            }
        }
        for (; base < K; ++base) values[base] = 0.0f;
    }
};

// fp16_hmx (math._block_scaled): the activation and each decoded weight
// rounded to FP16, products summed in FP32, the sum rounded to FP16.
template <encoding Format, class T>
FTT_DEVICE_INLINE float dot_fp16_hmx(const T *source, const unsigned char *row, dim_t k) {
    float accumulator = 0.0f;
    FTT_NO_UNROLL
    for (dim_t i = 0; i < k; ++i) {
        const float x = static_cast<float>(static_cast<_Float16>(to_float(source[i])));
        const float w = static_cast<float>(static_cast<_Float16>(decode<Format>(row, i)));
        accumulator += x * w;
    }
    return static_cast<float>(static_cast<_Float16>(accumulator));
}

} // namespace ftt::quantized
