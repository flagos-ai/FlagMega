/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#include <ftt/ops/attention/buffered_attention.h>
#include "arch_types.h"
#include "vector_ops.h"

#if defined(FTT_KV_CELL_MAJOR) && !defined(FTT_HEXAGON_KV_TOKEN_MAJOR)
#define FTT_HEXAGON_KV_TOKEN_MAJOR 1
#endif

namespace ftt::hexagon {
template <int HeadDim, int BlockSize, int KvHeads, int Layers, int Blocks, int MaxContext>
struct attention_geometry {
    static_assert(HeadDim % 64 == 0, "head_dim must fill FP16 HVX vectors");
#if defined(FTT_KV_CELL_MAJOR)
    // llama.cpp layout: per layer a K tensor then a V tensor of all cells ([layer][K/V][block][cell][kv][d]).
    static constexpr int64_t value_offset = int64_t(Blocks) * BlockSize * KvHeads * HeadDim;
#else
    static constexpr int64_t value_offset = int64_t(BlockSize) * KvHeads * HeadDim;
#endif

    // The key row of `token` (clamped physical block, as the template clamps it).
    static const _Float16 *key(const _Float16 *cache, const int *block_table, int64_t layer, int64_t kv_head,
                               int64_t token) {
        int64_t physical = block_table[token / BlockSize];
        physical = physical < 0 ? 0 : (physical > Blocks - 1 ? Blocks - 1 : physical);
#if defined(FTT_KV_CELL_MAJOR)
        return cache + ((((layer * 2) * Blocks + physical) * BlockSize + token % BlockSize) * KvHeads + kv_head)
                           * HeadDim;
#elif !defined(FTT_HEXAGON_KV_TOKEN_MAJOR)
        return cache + ((((physical * Layers + layer) * 2) * KvHeads + kv_head) * BlockSize + token % BlockSize)
                           * HeadDim;
#else
        return cache + ((((physical * Layers + layer) * 2) * BlockSize + token % BlockSize) * KvHeads + kv_head)
                           * HeadDim;
#endif
    }

    // L2 prefetch of the key (value: + value_offset) rows of tokens [token, token + count) within token's block:
    // 1D contiguous burst under page-internal Head-Major layout, or 2D box under legacy Token-Major layout.
    static void prefetch(const _Float16 *cache, const int *block_table, int64_t layer, int64_t kv_head, int64_t token,
                         int64_t count, int64_t offset) {
        const int64_t in_block = BlockSize - token % BlockSize;
        const int64_t rows = count < in_block ? count : in_block;
        if (rows <= 0) return;
#if !defined(FTT_HEXAGON_KV_TOKEN_MAJOR)
        const uint64_t width = uint64_t(HeadDim) * 2;
        const uint64_t total_bytes = width * uint64_t(rows);
        if (total_bytes <= 0xffff) {
            Q6_l2fetch_AP(const_cast<_Float16 *>(key(cache, block_table, layer, kv_head, token) + offset),
                          (total_bytes << 32) | (total_bytes << 16) | 1u);
        } else {
            Q6_l2fetch_AP(const_cast<_Float16 *>(key(cache, block_table, layer, kv_head, token) + offset),
                          (width << 32) | (width << 16) | uint64_t(rows));
        }
#else
        const uint64_t stride = uint64_t(KvHeads) * HeadDim * 2, width = uint64_t(HeadDim) * 2;
        Q6_l2fetch_AP(const_cast<_Float16 *>(key(cache, block_table, layer, kv_head, token) + offset),
                      (stride << 32) | (width << 16) | uint64_t(rows));
#endif
    }
};

} // namespace ftt::hexagon

namespace ftt::ukernels {

template <int HeadDim>
struct u_buffered_attention<arch::hexagon_v73, HeadDim> {
    static_assert(HeadDim % 64 == 0, "head_dim must fill FP16 HVX vectors");
    static constexpr int vectors = HeadDim / 64;
    using cache_value = _Float16;

    struct query_tile {
        HVX_Vector even[vectors], odd[vectors];
    };
    using value_tile = query_tile;

    template <class QueryAt>
    static query_tile pack_query(QueryAt query_at, float scale) {
        query_tile query;
        for (int j = 0; j < vectors; ++j) {
            alignas(128) float even[32], odd[32];
            for (int c = 0; c < 32; ++c) {
                even[c] = *query_at(64 * j + 2 * c) * scale;
                odd[c] = *query_at(64 * j + 2 * c + 1) * scale;
            }
            __builtin_memcpy(&query.even[j], even, sizeof(even));
            __builtin_memcpy(&query.odd[j], odd, sizeof(odd));
        }
        return query;
    }

    static float score(const query_tile &query, const cache_value *source) {
        const auto *key = reinterpret_cast<const HVX_UVector *>(source);
        HVX_Vector dot = Q6_V_vzero();
        for (int j = 0; j < vectors; ++j) {
            const HVX_VectorPair k = Q6_Wsf_vcvt_Vhf(key[j]);
            dot = Q6_Vsf_vadd_VsfVsf(dot, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(k), query.even[j]));
            dot = Q6_Vsf_vadd_VsfVsf(dot, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(k), query.odd[j]));
        }
        return hexagon::hvx_sum_sf(dot);
    }

    static float weights(float *scores, dim_t count, float maximum) {
        const HVX_Vector vmax = hexagon::hvx_f32(maximum);
        HVX_Vector vsum = Q6_V_vzero();
        int64_t sidx = 0;
        for (; sidx + 32 <= count; sidx += 32) {
            HVX_Vector s;
            memcpy(&s, scores + sidx, sizeof(s));
            const HVX_Vector p = hexagon::hvx_exp(Q6_Vsf_vsub_VsfVsf(s, vmax));
            memcpy(scores + sidx, &p, sizeof(p));
            vsum = Q6_Vsf_vadd_VsfVsf(vsum, p);
        }
        float sum = hexagon::hvx_sum_sf(vsum);
        if (sidx < count) {
            const int64_t rem = count - sidx;
            float tail[32] __attribute__((aligned(128)));
            for (int64_t r = 0; r < rem; ++r) tail[r] = scores[sidx + r] - maximum;
            for (int64_t r = rem; r < 32; ++r) tail[r] = -87.0f;
            HVX_Vector tv;
            memcpy(&tv, tail, sizeof(tv));
            tv = hexagon::hvx_exp(tv);
            memcpy(tail, &tv, sizeof(tv));
            for (int64_t r = 0; r < rem; ++r) {
                scores[sidx + r] = tail[r];
                sum += tail[r];
            }
        }
        return sum;
    }

    static value_tile zero_values() {
        value_tile result;
        for (int j = 0; j < vectors; ++j) result.even[j] = result.odd[j] = Q6_V_vzero();
        return result;
    }

    static void accumulate(value_tile &result, const cache_value *source, float weight) {
        const auto *value = reinterpret_cast<const HVX_UVector *>(source);
        const HVX_Vector p = hexagon::hvx_f32(weight);
        for (int j = 0; j < vectors; ++j) {
            const HVX_VectorPair v = Q6_Wsf_vcvt_Vhf(value[j]);
            result.even[j] = Q6_Vsf_vadd_VsfVsf(result.even[j], Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(v), p));
            result.odd[j] = Q6_Vsf_vadd_VsfVsf(result.odd[j], Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(v), p));
        }
    }

    template <class AccumulatorAt>
    static void store(const value_tile &result, AccumulatorAt accumulator_at) {
        for (int j = 0; j < vectors; ++j) {
            alignas(128) float even[32], odd[32];
            __builtin_memcpy(even, &result.even[j], sizeof(even));
            __builtin_memcpy(odd, &result.odd[j], sizeof(odd));
            for (int c = 0; c < 32; ++c) {
                *accumulator_at(64 * j + 2 * c) = even[c];
                *accumulator_at(64 * j + 2 * c + 1) = odd[c];
            }
        }
    }
};
} // namespace ftt::ukernels

#if defined(__hexagon__) && defined(__HVX__)
namespace ftt::hexagon {

struct attention_merge {
    template <class Fn>
    static void for_ranges(dim_t count, Fn fn) { parallel_for(count, fn); }

    static void prefetch(const void *source, uint64_t bytes) {
        if (bytes <= 0xffff)
            Q6_l2fetch_AP(const_cast<void *>(source), (bytes << 32) | (bytes << 16) | 1u);
    }

    template <dim_t ftt_dim>
    static void normalize(const float *source, float *result, float sum, bool ftt_aligned_ok, bool ftt_nt_ok) {
        const auto ftt_q_all = hvx_pred_all_true();
        const HVX_Vector inverse = ftt::hexagon::hvx_f32(1.0f / sum);
        if (ftt_nt_ok) {
            const HVX_Vector *__restrict src = reinterpret_cast<const HVX_Vector *>(source);
            float *__restrict dst = result;
            for (int k = 0; k < int(ftt_dim / 32); ++k)
                ftt::hexagon::hvx_store_nt_aligned(dst + k * 32, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(src[k], inverse)), ftt_q_all);
        } else if (ftt_aligned_ok) {
            const HVX_Vector *__restrict src = reinterpret_cast<const HVX_Vector *>(source);
            HVX_Vector *__restrict dst = reinterpret_cast<HVX_Vector *>(result);
            for (int k = 0; k < int(ftt_dim / 32); ++k)
                dst[k] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(src[k], inverse));
        } else {
            const HVX_UVector *__restrict src = reinterpret_cast<const HVX_UVector *>(source);
            float *__restrict dst = result;
            for (int k = 0; k < int(ftt_dim / 32); ++k)
                *reinterpret_cast<HVX_UVector *>(dst + k * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(src[k], inverse));
        }
    }
};

struct rotary_rows {
    template <dim_t ftt_dim, dim_t ftt_rot>
    static void rotate(const float *src, const float *cs_base, const float *sn_base, float *dst,
                       dim_t tokens, dim_t heads, dim_t stride) {
        const ftt::dim_t n_toks = tokens;
        const ftt::dim_t c_stride = stride;
        constexpr ftt::dim_t n_vec = ftt_dim / 32;
        constexpr ftt::dim_t r_vec = ftt_rot / 32;
        constexpr ftt::dim_t half = ftt_rot / 64;
        auto run_tokens = [&](ftt::dim_t t_begin, ftt::dim_t t_end) {
            const HVX_Vector sign_mask = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
            const uint64_t tok_bytes = uint64_t(heads * ftt_dim * 4);
            const bool can_fetch_tok = (tok_bytes <= 0xffffu);
            const uint64_t row_fcfg = (uint64_t(ftt_dim * 4) << 32) | (uint64_t(ftt_dim * 4) << 16) | 1u;
            for (ftt::dim_t t = t_begin; t < t_end; ++t) {
                if (can_fetch_tok && t + 1 < t_end) {
                    Q6_l2fetch_AP(const_cast<float *>(src + (t + 1) * heads * ftt_dim),
                                  (tok_bytes << 32) | (tok_bytes << 16) | 1u);
                }
                const float *const cs = cs_base + t * c_stride;
                const float *const sn = sn_base + t * c_stride;
                HVX_Vector cv[r_vec ? r_vec : 1], sv[r_vec ? r_vec : 1];
                for (ftt::dim_t i = 0; i < r_vec; ++i) {
                    cv[i] = *reinterpret_cast<const HVX_UVector *>(cs + 32 * i);
                    sv[i] = *reinterpret_cast<const HVX_UVector *>(sn + 32 * i);
                }
                const ftt::dim_t r_base = t * heads;
                if (!can_fetch_tok) {
                    for (ftt::dim_t k = 0; k < 4 && k < heads; ++k)
                        Q6_l2fetch_AP(const_cast<float *>(src + (r_base + k) * ftt_dim), row_fcfg);
                }
                for (ftt::dim_t h = 0; h < heads; ++h) {
                    if (!can_fetch_tok && h + 4 < heads)
                        Q6_l2fetch_AP(const_cast<float *>(src + (r_base + h + 4) * ftt_dim), row_fcfg);
                    const float *const x = src + (r_base + h) * ftt_dim;
                    float *const o = dst + (r_base + h) * ftt_dim;
                    HVX_Vector v[n_vec];
                    for (ftt::dim_t i = 0; i < n_vec; ++i)
                        v[i] = *reinterpret_cast<const HVX_UVector *>(x + 32 * i);
                    for (ftt::dim_t i = 0; i < n_vec; ++i) {
                        HVX_Vector out = v[i];
                        if (i < r_vec) {
                            const HVX_Vector rotated = i < half ? Q6_V_vxor_VV(v[i + half], sign_mask) : v[i - half];
                            out = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                                Q6_Vqf32_vmpy_VsfVsf(v[i], cv[i]),
                                Q6_Vqf32_vmpy_VsfVsf(rotated, sv[i])));
                        }
                        *reinterpret_cast<HVX_UVector *>(o + 32 * i) = out;
                    }
                }
            }
        };
        if (n_toks >= 8) {
            ftt::hexagon::parallel_for(n_toks, [&](ftt::dim_t a, ftt::dim_t b) { run_tokens(a, b); });
        } else {
            run_tokens(0, n_toks);
        }
    }
};

} // namespace ftt::hexagon
#endif

#if defined(__hexagon__) && defined(__HVX__)
namespace ftt::hexagon {

template <dim_t Dim, dim_t Rot>
class affine_rotary {
    static constexpr dim_t vectors = Dim / 32;
    HVX_Vector scale_[vectors], bias_[vectors];
    bool bias_active_;

public:
    affine_rotary(const float *scale, const float *bias, bool bias_active) : bias_active_(bias_active) {
        for (dim_t i = 0; i < vectors; ++i) {
            scale_[i] = *reinterpret_cast<const HVX_UVector *>(scale + i * 32);
            if (bias_active_) bias_[i] = *reinterpret_cast<const HVX_UVector *>(bias + i * 32);
        }
    }

    template <bool Mean>
    void apply(const float *input, const float *cs, const float *sn, float mean, float inverse,
               HVX_Vector (&result)[vectors]) const {
        HVX_Vector normalized[vectors];
        const HVX_Vector vmean = hvx_f32(mean), factor = hvx_f32(inverse);
        for (dim_t i = 0; i < vectors; ++i) {
            HVX_Vector value = *reinterpret_cast<const HVX_UVector *>(input + i * 32);
            if constexpr (Mean) value = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(value, vmean));
            const auto unit = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(value, factor));
            const auto scaled = Q6_Vqf32_vmpy_VsfVsf(unit, scale_[i]);
            normalized[i] = Q6_Vsf_equals_Vqf32(bias_active_ ? Q6_Vqf32_vadd_Vqf32Vsf(scaled, bias_[i]) : scaled);
        }
        const HVX_Vector sign = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
        for (dim_t i = 0; i < vectors; ++i) {
            result[i] = normalized[i];
            if (i < Rot / 32) {
                constexpr dim_t half = Rot / 64;
                const auto partner = i < half ? Q6_V_vxor_VV(normalized[i + half], sign) : normalized[i - half];
                result[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(normalized[i], *reinterpret_cast<const HVX_UVector *>(cs + 32 * i)),
                    Q6_Vqf32_vmpy_VsfVsf(partner, *reinterpret_cast<const HVX_UVector *>(sn + 32 * i))));
            }
        }
    }

    static void store(float *output, const HVX_Vector (&value)[vectors], bool non_temporal) {
        const auto all = hvx_pred_all_true();
        for (dim_t i = 0; i < vectors; ++i) {
            if (non_temporal) hvx_store_nt_aligned(output + i * 32, value[i], all);
            else *reinterpret_cast<HVX_UVector *>(output + i * 32) = value[i];
        }
    }

    static void store_half(_Float16 *output, const HVX_Vector (&value)[vectors]) {
        if constexpr (Dim % 64 == 0) {
            for (dim_t i = 0; i < vectors; i += 2) {
                const auto split = Q6_W_vdeal_VVR(value[i + 1], value[i], -4);
                *reinterpret_cast<HVX_UVector *>(output + i * 32) =
                    Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(split), Q6_V_hi_W(split));
            }
        }
    }
};

} // namespace ftt::hexagon
#endif
