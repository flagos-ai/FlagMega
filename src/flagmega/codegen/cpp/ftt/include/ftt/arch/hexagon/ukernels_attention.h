/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#include "../../kernels/buffered_attention.h"
#include "arch_types.h"
#include "gdn_hvx.h" // HVX horizontal sum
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
