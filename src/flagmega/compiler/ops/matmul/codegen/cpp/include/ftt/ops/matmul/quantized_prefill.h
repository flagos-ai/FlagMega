/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/arch/cpu/ukernels_bf16.h>

namespace ftt::quantized {

#if defined(FTT_QUANTIZED_INT8)
struct detail_relaxed_pairs {
    detail::relaxed_pairs pairs;
    int count = 0;
};
#else
struct detail_relaxed_pairs {
    struct { const signed char *codes = nullptr; int pairs = 0; } pairs;
    int count = 0;
};
#endif

// Quantizes once per kernel so every weight row of the call shares it. The
// ordered formats and a k that is not a multiple of 32 keep the fp32 path.
template <encoding Format, class T>
FTT_DEVICE_INLINE prepared_source<T> prepare(const T *source, dim_t k) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr ((Format == encoding::q4_0 || Format == encoding::q4_1 || Format == encoding::q5_0
                   || Format == encoding::q8_0 || Format == encoding::q6_k)
                  && detail::neon_source<T>::supported) {
        if (k > 0 && k % 32 == 0)
            return detail::quantize_row(source, k);
    }
#endif
    return {source, nullptr, nullptr, nullptr, nullptr};
}

// prepare() for row `slot` of a `rows`-row call: every slot keeps its own quantized copy. Pool selects separate
// storage, so prepared rows of different lengths (or of different uses in one kernel) never share it.
template <encoding Format, int Pool = 0, class T>
FTT_DEVICE_INLINE prepared_source<T> prepare_slot(const T *source, dim_t k, dim_t slot, dim_t rows) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr ((Format == encoding::q4_0 || Format == encoding::q4_1 || Format == encoding::q5_0
                   || Format == encoding::q8_0 || Format == encoding::q6_k)
                  && detail::neon_source<T>::supported) {
        if (k > 0 && k % 32 == 0)
            return detail::quantize_row_slot<Pool>(source, k, slot, rows);
    }
#endif
    (void)slot;
    (void)rows;
    return {source, nullptr, nullptr, nullptr, nullptr};
}

template <encoding Format, class T>
FTT_DEVICE_INLINE float dot(const prepared_source<T> &prepared, const unsigned char *row, dim_t k) {
#if defined(FTT_QUANTIZED_INT8)
    if (prepared.values)
        return detail::dot_int8<Format>(prepared.values, prepared.scales, prepared.block_sums,
                                        prepared.corrections, row, k);
#endif
    return dot<Format>(prepared.source, row, k);
}

// dot() against R consecutive weight rows sharing one stride (a 4-row group of
// the multi-row MoE kernels): every row's result equals
// dot(prepared, rows + r * row_stride, k) bit for bit, the rows merely
// interleave so their chains overlap. Formats outside the fast multi-row path
// and a non-quantized activation fall back to the per-row forms.
template <encoding Format, int R = 4, class T>
FTT_DEVICE_INLINE void dot_rows(const prepared_source<T> &prepared, const unsigned char *rows,
                                dim_t row_stride, dim_t k, float *out) {
#if defined(FTT_QUANTIZED_INT8)
    if (prepared.values) {
        detail::dot_rows_int8<Format, R>(prepared.values, prepared.scales, prepared.block_sums,
                                         prepared.corrections, rows, row_stride, k, out);
        return;
    }
#endif
    for (int r = 0; r < R; ++r)
        out[r] = dot<Format>(prepared.source, rows + r * row_stride, k);
}

// The router phase: R fp32 weight rows against one activation, 16 elements per
// step. The activation load serves all R rows and the rows' vfma chains
// overlap; per row the accumulate order and the final horizontal reduce match
// the single-row router loop this replaces, so a row's logit is unchanged.
template <int R = 4, class T>
FTT_DEVICE_INLINE void dot_rows_f32(const float *rows, dim_t row_stride, dim_t k, const T *source,
                                    float *out) {
#if defined(FTT_QUANTIZED_NEON)
    if constexpr (detail::neon_source<T>::supported) {
        float32x4_t sums[R];
        for (int r = 0; r < R; ++r)
            sums[r] = vdupq_n_f32(0.0f);
        dim_t feature = 0;
        for (; feature + 16 <= k; feature += 16) {
            const float32x4x4_t value = detail::neon_source<T>::load(source + feature);
            for (int r = 0; r < R; ++r) {
                const float *row = rows + r * row_stride + feature;
                sums[r] = vfmaq_f32(sums[r], value.val[0], vld1q_f32(row));
                sums[r] = vfmaq_f32(sums[r], value.val[1], vld1q_f32(row + 4));
                sums[r] = vfmaq_f32(sums[r], value.val[2], vld1q_f32(row + 8));
                sums[r] = vfmaq_f32(sums[r], value.val[3], vld1q_f32(row + 12));
            }
        }
        for (int r = 0; r < R; ++r)
            out[r] = vaddvq_f32(sums[r]);
        for (; feature < k; ++feature)
            for (int r = 0; r < R; ++r)
                out[r] += to_float(source[feature]) * rows[r * row_stride + feature];
        return;
    }
#endif
    for (int r = 0; r < R; ++r)
        out[r] = 0.0f;
    for (dim_t feature = 0; feature < k; ++feature) {
        const float value = to_float(source[feature]);
        for (int r = 0; r < R; ++r)
            out[r] += value * rows[r * row_stride + feature];
    }
}

// out[r * nt + t] = dot(*prepared[t], rows + r * row_stride, k) for nt <= 8 token rows, bit for bit, every weight
// block decoded once for all of them (prefill). Formats without the tile path, or an activation that was not
// quantized, take the per-pair dot().
template <encoding Format, int R, int NT, class T>
FTT_DEVICE_INLINE void dot_tile_fixed(const prepared_source<T> *const *prepared, const unsigned char *rows,
                                      dim_t row_stride, dim_t k, float *out) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (Format == encoding::q4_0 || Format == encoding::q4_1 || Format == encoding::q5_0
                  || Format == encoding::q8_0) {
        bool quantized = k % 32 == 0;
        for (int t = 0; t < NT; ++t)
            quantized = quantized && prepared[t]->values != nullptr;
        static const bool sdot = detail::sdot_available();
        if (quantized && sdot) {
            const signed char *values[NT];
            const float *scales[NT];
            const int32_t *block_sums[NT];
            for (int t = 0; t < NT; ++t) {
                values[t] = prepared[t]->values;
                scales[t] = prepared[t]->scales;
                block_sums[t] = prepared[t]->block_sums;
            }
            detail::dot_tile_sdot<Format, R, NT>(values, scales, block_sums, rows, row_stride, k, out);
            return;
        }
    }
#endif
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < NT; ++t)
            out[r * NT + t] = dot<Format>(*prepared[t], rows + r * row_stride, k);
}

template <encoding Format, int R, class T>
FTT_DEVICE_INLINE void dot_tile(const prepared_source<T> *const *prepared, int nt, const unsigned char *rows,
                                dim_t row_stride, dim_t k, float *out) {
    switch (nt) {
    case 1: dot_tile_fixed<Format, R, 1>(prepared, rows, row_stride, k, out); return;
    case 2: dot_tile_fixed<Format, R, 2>(prepared, rows, row_stride, k, out); return;
    case 3: dot_tile_fixed<Format, R, 3>(prepared, rows, row_stride, k, out); return;
    case 4: dot_tile_fixed<Format, R, 4>(prepared, rows, row_stride, k, out); return;
    case 5: dot_tile_fixed<Format, R, 5>(prepared, rows, row_stride, k, out); return;
    case 6: dot_tile_fixed<Format, R, 6>(prepared, rows, row_stride, k, out); return;
    case 7: dot_tile_fixed<Format, R, 7>(prepared, rows, row_stride, k, out); return;
    default: dot_tile_fixed<Format, R, 8>(prepared, rows, row_stride, k, out); return;
    }
}

// Relaxed prefill products (FTT_PREFILL_RELAXED=1 at run time): out[r * 4 + t] for 4 weight rows (one stride) and
// nt <= 4 token activations; i8mm per-block int32 totals, so results differ from dot() in the last bits. Falls back
// to the exact dot_tile when the format, the activations or the CPU do not allow it.
// FTT_PREFILL_RELAXED: unset/0 exact (bit-identical to decode), 1 i8mm tiles, 2 the dense projections as BF16
// GEMM over weights dequantized per 8-row group (BFMMLA) and the MoE as 1.
FTT_DEVICE_INLINE int prefill_mode() {
    static const int mode = [] {
        const char *value = std::getenv("FTT_PREFILL_RELAXED");
#if defined(FTT_QUANTIZED_INT8)
        if (value == nullptr || !detail::i8mm_available()) return 0;
        if (value[0] == '2' && detail::bf16_available()) return 2;
        return value[0] == '1' || value[0] == '2' ? 1 : 0;
#else
        (void)value;
        return 0;
#endif
    }();
    return mode;
}

FTT_DEVICE_INLINE bool prefill_relaxed() { return prefill_mode() >= 1; }
FTT_DEVICE_INLINE bool prefill_bf16() { return prefill_mode() == 2; }

template <encoding Format, class T>
FTT_DEVICE_INLINE void dot_tile_4rows(const prepared_source<T> *const *prepared, int nt, const unsigned char *rows,
                                      dim_t row_stride, dim_t k, float *out) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (Format == encoding::q4_0 || Format == encoding::q8_0) {
        bool quantized = prefill_relaxed() && k % 32 == 0 && nt >= 1 && nt <= 4;
        for (int t = 0; t < nt && quantized; ++t)
            quantized = prepared[t]->values != nullptr;
        if (quantized) {
            const signed char *values[4];
            const float *scales[4];
            for (int t = 0; t < 4; ++t) {
                const int src = t < nt ? t : nt - 1;  // padding tokens repeat the last one; their results are dropped
                values[t] = prepared[src]->values;
                scales[t] = prepared[src]->scales;
            }
            float tile[16];
            detail::mmla_tile_4x4<Format>(rows, row_stride, values, scales, k, tile);
            for (int r = 0; r < 4; ++r)
                for (int t = 0; t < nt; ++t)
                    out[r * 4 + t] = tile[r * 4 + t];
            return;
        }
    }
#endif
    for (int r = 0; r < 4; ++r) {
        float row_out[8];
        dot_tile<Format, 1>(prepared, nt, rows + r * row_stride, 0, k, row_out);
        for (int t = 0; t < nt; ++t)
            out[r * 4 + t] = row_out[t];
    }
}

// Relaxed v2 front end: the prepared tokens of one call (or of one expert) interleaved per pair, then 4 weight rows
// against all of them. Caller: relaxed_tokens<Format, Pool>(prepared, nt, k) once, relaxed_rows4(...) per row group.
template <encoding Format, int Pool, class T>
FTT_DEVICE_INLINE detail_relaxed_pairs relaxed_tokens(const prepared_source<T> *const *prepared, int nt, dim_t k) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (detail::predecode_supported<Format>()) {
        bool ok = prefill_relaxed() && k % (Format == encoding::q6_k ? 256 : 32) == 0 && nt >= 1 && nt <= 512;
        for (int t = 0; t < nt && ok; ++t)
            ok = prepared[t]->values != nullptr;
        if (ok) {
            thread_local std::vector<const signed char *> values;
            thread_local std::vector<const float *> scales;
            thread_local std::vector<const int32_t *> sums;
            values.resize(static_cast<size_t>(nt));
            scales.resize(static_cast<size_t>(nt));
            sums.resize(static_cast<size_t>(nt));
            for (int t = 0; t < nt; ++t) {
                values[static_cast<size_t>(t)] = prepared[t]->values;
                scales[static_cast<size_t>(t)] = prepared[t]->scales;
                sums[static_cast<size_t>(t)] = prepared[t]->block_sums;
            }
            if constexpr (Format == encoding::q4_1)
                return {detail::build_pairs_with_sums<Pool>(values.data(), scales.data(), sums.data(), nt, k), nt};
            else
                return {detail::build_pairs<Pool>(values.data(), scales.data(), nt, k), nt};
        }
    }
#endif
    (void)prepared;
    (void)k;
    return {{}, nt};
}

// relaxed_tokens into caller storage (codes: ceil(nt / 2) * k bytes x 2, scales: ceil(nt / 2) * k / 8 floats), e.g. one
// shared set per expert that every worker reads. An empty set (exact fallback) when relaxed_tokens would give one.
template <encoding Format, class T>
FTT_DEVICE_INLINE detail_relaxed_pairs relaxed_tokens_into(const prepared_source<T> *const *prepared, int nt, dim_t k,
                                                           signed char *codes, float *scales) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (detail::predecode_supported<Format>() && Format != encoding::q4_1) {
        bool ok = prefill_relaxed() && k % (Format == encoding::q6_k ? 256 : 32) == 0 && nt >= 1;
        for (int t = 0; t < nt && ok; ++t)
            ok = prepared[t]->values != nullptr;
        if (ok) {
            const signed char *values[512];
            const float *row_scales[512];
            if (nt > 512) return {{}, nt};
            for (int t = 0; t < nt; ++t) {
                values[t] = prepared[t]->values;
                row_scales[t] = prepared[t]->scales;
            }
            return {detail::fill_pairs(values, row_scales, nt, k, codes, scales), nt};
        }
    }
#endif
    (void)prepared; (void)k; (void)codes; (void)scales;
    return {{}, nt};
}

// out[r * stride_out + t] for 4 weight rows (one stride) and every token of `tokens` (out row stride = stride_out).
// Without a relaxed pair set (format, CPU or FTT_PREFILL_RELAXED) it takes the exact dot_tile.
template <encoding Format, class T>
FTT_DEVICE_INLINE void relaxed_rows4(const detail_relaxed_pairs &tokens, const prepared_source<T> *const *prepared,
                                     const unsigned char *rows, dim_t row_stride, dim_t k, float *out, int stride_out) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (Format == encoding::q4_0 || Format == encoding::q8_0) {
        if (tokens.pairs.codes != nullptr) {
            float tile[32];
            for (int p0 = 0; p0 < tokens.pairs.pairs; p0 += 4) {
                const int np = tokens.pairs.pairs - p0 < 4 ? tokens.pairs.pairs - p0 : 4;
                switch (np) {
                case 1: detail::mmla_rows4_pairs<Format, 1>(rows, row_stride, tokens.pairs, p0, k, tile); break;
                case 2: detail::mmla_rows4_pairs<Format, 2>(rows, row_stride, tokens.pairs, p0, k, tile); break;
                case 3: detail::mmla_rows4_pairs<Format, 3>(rows, row_stride, tokens.pairs, p0, k, tile); break;
                default: detail::mmla_rows4_pairs<Format, 4>(rows, row_stride, tokens.pairs, p0, k, tile); break;
                }
                const int t_end = 2 * (p0 + np) < tokens.count ? 2 * (p0 + np) : tokens.count;
                for (int r = 0; r < 4; ++r)
                    for (int t = 2 * p0; t < t_end; ++t)
                        out[r * stride_out + t] = tile[r * 8 + (t - 2 * p0)];
            }
            return;
        }
    }
#endif
    for (int r = 0; r < 4; ++r)
        for (int t0 = 0; t0 < tokens.count; t0 += 8) {
            const int nt = tokens.count - t0 < 8 ? tokens.count - t0 : 8;
            float row_out[8];
            dot_tile<Format, 1>(prepared + t0, nt, rows + r * row_stride, 0, k, row_out);
            for (int t = 0; t < nt; ++t)
                out[r * stride_out + t0 + t] = row_out[t];
        }
}

// v3 front end: 8 weight rows (one stride) decoded once, then every token of `tokens`; the same values as two
// relaxed_rows4 calls. Without a relaxed pair set it falls back to relaxed_rows4 (the exact dot_tile).
template <encoding Format, class T>
FTT_DEVICE_INLINE void relaxed_rows8(const detail_relaxed_pairs &tokens, const prepared_source<T> *const *prepared,
                                     const unsigned char *rows, dim_t row_stride, dim_t k, float *out, int stride_out) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (detail::predecode_supported<Format>()) {
        constexpr bool split = Format == encoding::q6_k, with_min = Format == encoding::q4_1;
        if (tokens.pairs.codes != nullptr && (!with_min || tokens.pairs.scaled_sums != nullptr)) {
            const detail::predecoded_rows8 w = detail::predecode_rows8<Format>(rows, row_stride, k);
            float tile[32];
            for (int p0 = 0; p0 < tokens.pairs.pairs; p0 += 2) {
                const bool two = tokens.pairs.pairs - p0 >= 2;
                if (two)
                    detail::mmla_pre8_pairs<2, split, with_min>(w, tokens.pairs, p0, tile);
                else
                    detail::mmla_pre8_pairs<1, split, with_min>(w, tokens.pairs, p0, tile);
                const int np = two ? 2 : 1;
                for (int rp = 0; rp < 4; ++rp)
                    for (int j = 0; j < np; ++j)
                        for (int lane = 0; lane < 4; ++lane) {
                            const int t = 2 * (p0 + j) + (lane & 1);
                            if (t < tokens.count)
                                out[(2 * rp + (lane >> 1)) * stride_out + t] = tile[(rp * 2 + j) * 4 + lane];
                        }
            }
            return;
        }
    }
#endif
    relaxed_rows4<Format>(tokens, prepared, rows, row_stride, k, out, stride_out);
    relaxed_rows4<Format>(tokens, prepared, rows + 4 * row_stride, row_stride, k, out + 4 * stride_out, stride_out);
}

// BF16 prefill GEMM front end (FTT_PREFILL_RELAXED=2): bf16_pack_tokens once per call, then bf16_rows8 per group of 8
// weight rows (one stride): out[r * out_stride + t] for t < m. False when the format has no BF16 path.
template <class T>
FTT_DEVICE_INLINE const uint16_t *bf16_pack_tokens(const T *source, dim_t source_stride, dim_t m, dim_t k) {
#if defined(FTT_QUANTIZED_INT8)
    thread_local std::vector<uint16_t> packed;
    const dim_t pairs = (m + 1) / 2;
    const size_t need = static_cast<size_t>((pairs + 2) * (k / 4) * 8);
    if (packed.size() < need) packed.resize(need);
    detail::pack_tokens_bf16(source, source_stride, m, k, packed.data());
    // zero pairs past the end: the 4-token kernel reads one pair beyond an odd pair count
    std::memset(packed.data() + pairs * (k / 4) * 8, 0, static_cast<size_t>(2 * (k / 4) * 8) * 2);
    return packed.data();
#else
    (void)source; (void)source_stride; (void)m; (void)k;
    return nullptr;
#endif
}

template <encoding Format>
FTT_DEVICE_INLINE bool bf16_rows8(const unsigned char *rows, dim_t row_stride, const uint16_t *packed, dim_t m, dim_t k,
                                  float *out, dim_t out_stride) {
#if defined(FTT_QUANTIZED_INT8)
    if constexpr (Format == encoding::q4_0 || Format == encoding::q8_0) {
        if (packed == nullptr || k % 32) return false;
        thread_local std::vector<uint16_t> tile;
        if (tile.size() < static_cast<size_t>(4 * (k / 4) * 8)) tile.resize(static_cast<size_t>(4 * (k / 4) * 8));
        detail::dequant_rows8<Format>(rows, row_stride, k, tile.data());
        const dim_t pairs = (m + 1) / 2;
        float acc[32];
        for (dim_t mp0 = 0; mp0 < pairs; mp0 += 2) {
            detail::bf16_kernel_8x4(tile.data(), packed, mp0, k, acc);
            for (int rp = 0; rp < 4; ++rp)
                for (int tp = 0; tp < 2; ++tp) {
                    const float *v = acc + (rp * 2 + tp) * 4;
                    const dim_t t0 = 2 * (mp0 + tp);
                    if (t0 < m) {
                        out[(2 * rp) * out_stride + t0] = v[0];
                        out[(2 * rp + 1) * out_stride + t0] = v[2];
                    }
                    if (t0 + 1 < m) {
                        out[(2 * rp) * out_stride + t0 + 1] = v[1];
                        out[(2 * rp + 1) * out_stride + t0 + 1] = v[3];
                    }
                }
        }
        return true;
    }
#endif
    (void)rows; (void)row_stride; (void)packed; (void)m; (void)k; (void)out; (void)out_stride;
    return false;
}

} // namespace ftt::quantized
