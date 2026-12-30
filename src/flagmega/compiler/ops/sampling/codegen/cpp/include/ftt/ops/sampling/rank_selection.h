// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ftt/ftt.h>

namespace ftt::kernels {

// Radix selection followed by a stable scan. Equal keys keep the lower
// group index. The wide histogram uses one bin per thread in a 256-thread CTA.
template <int threads, int warps, class Group>
FTT_DEVICE_INLINE void select_rank_keys(const unsigned int *keys, int *winners, int n_groups, unsigned int winner_count,
                                        unsigned int *scratch) {
    const int thread = Group::thread_id();
    if constexpr (threads == 256) {
        const int lane = thread & 31, warp = thread >> 5;
        unsigned int *const hist = scratch;
        unsigned int *const wsum = hist + 256;
        unsigned int *const out_thr = hist + 272;
        const int chunk = (n_groups + threads - 1) / threads;
        const int begin = thread * chunk, end = ftt::min(begin + chunk, n_groups);
        const int count = end > begin ? end - begin : 0;
        unsigned int reg_k[16];
        const bool cached = (chunk <= 16);
        if (cached) {
            for (int i = 0; i < count; ++i)
                reg_k[i] = keys[begin + i];
        }
        unsigned int threshold = 0, remaining = winner_count;
        Group::sync();
        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[thread] = 0u;
            Group::sync();
            const unsigned int mask = (shift == 24) ? 0u : (~0u << (shift + 8));
            if (cached) {
                for (int i = 0; i < count; ++i) {
                    const unsigned int k = reg_k[i];
                    if (((k ^ threshold) & mask) == 0u) Group::atomic_add(hist + ((k >> shift) & 255u), 1u);
                }
            } else {
                for (int g = begin; g < end; ++g) {
                    const unsigned int k = keys[g];
                    if (((k ^ threshold) & mask) == 0u) Group::atomic_add(hist + ((k >> shift) & 255u), 1u);
                }
            }
            Group::sync();
            unsigned int c = hist[255 - thread];
            unsigned int s = c;
            FTT_UNROLL
            for (int off = 1; off < 32; off <<= 1) {
                unsigned int up = Group::shuffle_up(s, off, 32);
                if (lane >= off) s += up;
            }
            if (lane == 31) wsum[warp] = s;
            Group::sync();
            if (warp == 0) {
                unsigned int ws = (lane < warps) ? wsum[lane] : 0u;
                FTT_UNROLL
                for (int off = 1; off < warps; off <<= 1) {
                    unsigned int up = Group::shuffle_up(ws, off, 32);
                    if (lane >= off) ws += up;
                }
                if (lane < warps) wsum[lane] = ws;
            }
            Group::sync();
            const unsigned int prev_warps = (warp > 0) ? wsum[warp - 1] : 0u;
            const unsigned int incl = prev_warps + s, excl = incl - c;
            if (excl < remaining && (remaining <= incl || thread == 255)) {
                out_thr[0] = threshold | ((unsigned int)(255 - thread) << shift);
                out_thr[1] = remaining - excl;
            }
            Group::sync();
            threshold = out_thr[0];
            remaining = out_thr[1];
        }
        unsigned int above = 0u, equal = 0u;
        if (cached) {
            for (int i = 0; i < count; ++i) {
                above += reg_k[i] > threshold;
                equal += reg_k[i] == threshold;
            }
        } else {
            for (int g = begin; g < end; ++g) {
                const unsigned int k = keys[g];
                above += k > threshold;
                equal += k == threshold;
            }
        }
        unsigned int above_ps = above, equal_ps = equal;
        FTT_UNROLL
        for (int off = 1; off < 32; off <<= 1) {
            unsigned int up_a = Group::shuffle_up(above_ps, off, 32);
            unsigned int up_e = Group::shuffle_up(equal_ps, off, 32);
            if (lane >= off) {
                above_ps += up_a;
                equal_ps += up_e;
            }
        }
        if (lane == 31) {
            wsum[warp] = above_ps;
            hist[warp] = equal_ps;
        }
        Group::sync();
        if (warp == 0) {
            unsigned int ws_a = (lane < warps) ? wsum[lane] : 0u;
            unsigned int ws_e = (lane < warps) ? hist[lane] : 0u;
            FTT_UNROLL
            for (int off = 1; off < warps; off <<= 1) {
                unsigned int up_a = Group::shuffle_up(ws_a, off, 32);
                unsigned int up_e = Group::shuffle_up(ws_e, off, 32);
                if (lane >= off) {
                    ws_a += up_a;
                    ws_e += up_e;
                }
            }
            if (lane < warps) {
                wsum[lane] = ws_a;
                hist[lane] = ws_e;
            }
        }
        Group::sync();
        above = ((warp > 0) ? wsum[warp - 1] : 0u) + above_ps - above;
        equal = ((warp > 0) ? hist[warp - 1] : 0u) + equal_ps - equal;
        if (cached) {
            for (int i = 0; i < count; ++i) {
                const unsigned int k = reg_k[i];
                const bool gt = k > threshold, eq = k == threshold;
                if (gt || (eq && equal < remaining)) winners[above + ftt::min(equal, remaining)] = begin + i;
                above += gt;
                equal += eq;
            }
        } else {
            for (int g = begin; g < end; ++g) {
                const unsigned int k = keys[g];
                const bool gt = k > threshold, eq = k == threshold;
                if (gt || (eq && equal < remaining)) winners[above + ftt::min(equal, remaining)] = g;
                above += gt;
                equal += eq;
            }
        }
        Group::sync();
    } else {
        unsigned int *const histogram = scratch;
        unsigned int threshold = 0, remaining = winner_count;
        for (int shift = 28; shift >= 0; shift -= 4) {
            Group::sync();
            if (thread < 16) histogram[thread] = 0;
            Group::sync();
            for (int group = thread; group < n_groups; group += threads) {
                const unsigned int key = keys[group];
                if (((unsigned long long)(key ^ threshold) >> (shift + 4)) == 0)
                    Group::atomic_add(histogram + ((key >> shift) & 15u), 1u);
            }
            Group::sync();
            unsigned int digit = 15;
            while (digit > 0 && remaining > histogram[digit])
                remaining -= histogram[digit--];
            threshold |= digit << shift;
        }
        Group::sync();
        const int chunk = (n_groups + threads - 1) / threads;
        const int begin = thread * chunk, end = ftt::min(begin + chunk, n_groups);
        unsigned int above = 0, equal = 0;
        for (int group = begin; group < end; ++group) {
            above += keys[group] > threshold;
            equal += keys[group] == threshold;
        }
        histogram[thread * 2] = above;
        histogram[thread * 2 + 1] = equal;
        Group::sync();
        above = equal = 0;
        for (int before = 0; before < thread; ++before) {
            above += histogram[before * 2];
            equal += histogram[before * 2 + 1];
        }
        for (int group = begin; group < end; ++group) {
            const bool tie = keys[group] == threshold;
            if (keys[group] > threshold || (tie && equal < remaining))
                winners[above + ftt::min(equal, remaining)] = group;
            above += keys[group] > threshold;
            equal += tie;
        }
        Group::sync();
    }
}

} // namespace ftt::kernels
