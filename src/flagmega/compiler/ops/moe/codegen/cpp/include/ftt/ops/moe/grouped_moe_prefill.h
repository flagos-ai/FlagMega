// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/balanced_loop.h>
#include <ftt/ftt.h>
#include <ftt/phase_profile.h>
#include <ftt/quantized_ops.h>
#include <ftt/ops/moe/moe_route.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>

namespace ftt::kernels {

// Each worker contributes to the same routed tile. The call site supplies the
// original weight layout and destination index, so slot accumulation order
// and BF16 round trips are shared by all layouts.
template <dim_t Rows, dim_t Experts, dim_t TopK, dim_t Hidden, dim_t Intermediate, dim_t RouterGroups, dim_t DownBytes,
          quantized::encoding GateEncoding, quantized::encoding DownEncoding, dim_t SharedWidth, dim_t SharedGateBytes,
          dim_t SharedDownBytes, quantized::encoding SharedEncoding, quantized::encoding SharedDownEncoding,
          class Input, class Output, class SharedRow, class Gate, class Up, class Down, class Store, class Site,
          class Sync>
void grouped_moe_prefill(dim_t ftt_thread, dim_t ftt_threads, const Input *ftt_gsource, const float *ftt_grouter,
                         Output *ftt_gresult, const SharedRow *ftt_gshared_row, const unsigned char *ftt_gshared_gate,
                         const unsigned char *ftt_gshared_up, const unsigned char *ftt_gshared_down,
                         dim_t ftt_g_gateup_stride, Gate ftt_g_gate_row, Up ftt_g_up_row, Down ftt_g_down_row,
                         Store store, Site site_name, Sync sync) {
    constexpr bool Shared = SharedWidth > 0;
    static float ftt_g_logits[Rows][Experts];
    static float ftt_g_scores[Rows][TopK];
    static ftt::dim_t ftt_g_slots[Rows][TopK];
    static float ftt_g_activated[Rows][TopK][Intermediate];
    static float ftt_g_partial[Rows][TopK][Hidden];
    // expert -> its (token, slot) assignments, tokens ascending; the active experts in ascending order
    static ftt::dim_t ftt_g_count[Experts];
    static ftt::dim_t ftt_g_begin[Experts + 1];
    static ftt::dim_t ftt_g_assign[Rows * TopK];
    static ftt::dim_t ftt_g_active[Experts];
    static ftt::dim_t ftt_g_n_active;
    // relaxed: each active expert's token pair set, built once (by one worker) and read by every worker. An expert
    // with n assignments holds ceil(n / 2) pairs; all of them fit (N * top_k + experts) / 2.
    constexpr ftt::dim_t ftt_g_pair_cap = (Rows * TopK + Experts) / 2 + 1;
    static ftt::dim_t ftt_g_pair_begin[Experts + 1];
    static signed char ftt_g_c_codes[ftt_g_pair_cap * Hidden * 2];
    static float ftt_g_c_scales[ftt_g_pair_cap * (Hidden / 8)];
    static ftt::quantized::detail_relaxed_pairs ftt_g_c_sets[Experts];
    static signed char ftt_g_d_codes[ftt_g_pair_cap * Intermediate * 2];
    static float ftt_g_d_scales[ftt_g_pair_cap * (Intermediate / 8)];
    static ftt::quantized::detail_relaxed_pairs ftt_g_d_sets[Experts];
    static float ftt_g_shared_scale[Shared ? Rows : 1];
    static float ftt_g_shared_activated[Shared ? Rows : 1][SharedWidth];
    static float ftt_g_shared_out[Shared ? Rows : 1][Shared ? Hidden : 1];
    static const ftt::dim_t ftt_g_chunk_c = [] {
        const char *value = std::getenv("FTT_MOE_CHUNK_C");
        const ftt::dim_t rows = value != nullptr ? std::atoll(value) : 32;
        const bool valid =
            rows >= 4 && rows % 4 == 0 && Intermediate % rows == 0 && (!Shared || SharedWidth % rows == 0);
        return valid ? rows : ftt::dim_t(4);
    }();
    static const ftt::dim_t ftt_g_chunk_d = [] {
        const char *value = std::getenv("FTT_MOE_CHUNK_D");
        const ftt::dim_t rows = value != nullptr ? std::atoll(value) : 128;
        return rows >= 4 && rows % 4 == 0 && Hidden % rows == 0 ? rows : ftt::dim_t(4);
    }();
    struct alignas(64) ftt_g_counter_t {
        std::atomic<ftt::dim_t> value{0};
    };
    static ftt_g_counter_t ftt_g_next_c;
    static ftt_g_counter_t ftt_g_next_d;

    // phase wall time on worker 0 (FTT_CPU_SITE_PROFILE), registered like the decode form's series
    // C_/D_busy_max and _avg: the slowest and the mean worker's time inside the unit loop (its sets, its units)
    static const char *const ftt_gphase_names[] = {"A_router", "B_topk",     "lists",      "C_gate_up",  "D_down",
                                                   "merge",    "C_busy_max", "C_busy_avg", "D_busy_max", "D_busy_avg"};
    static double ftt_gphase_seconds[10] = {};
    static double ftt_gbusy[64][2];
    static const bool ftt_gphase_registered = [&] {
        static ftt::phase_profile::Series ftt_gphase_series;
        ftt_gphase_series.symbol = site_name();
        ftt_gphase_series.phase_names = ftt_gphase_names;
        ftt_gphase_series.seconds = ftt_gphase_seconds;
        ftt_gphase_series.phase_count = 10;
        ftt::phase_profile::register_series(&ftt_gphase_series);
        return true;
    }();
    (void)ftt_gphase_registered;
    const bool ftt_gphase_on = ftt_thread == 0 && ftt::phase_profile::enabled();
    auto ftt_gphase_last = std::chrono::steady_clock::now();
    auto ftt_gphase = [&](int index) {
        if (!ftt_gphase_on) return;
        const auto now = std::chrono::steady_clock::now();
        ftt_gphase_seconds[index] += std::chrono::duration<double>(now - ftt_gphase_last).count();
        ftt_gphase_last = now;
        if (index == 3 || index == 4) { // after the phase barrier every worker's busy time is published
            const int slot = index - 3;
            double worst = 0.0, total = 0.0;
            for (ftt::dim_t ftt_w = 0; ftt_w < ftt_threads; ++ftt_w) {
                worst = ftt_gbusy[ftt_w][slot] > worst ? ftt_gbusy[ftt_w][slot] : worst;
                total += ftt_gbusy[ftt_w][slot];
            }
            ftt_gphase_seconds[6 + 2 * slot] += worst;
            ftt_gphase_seconds[7 + 2 * slot] += total / static_cast<double>(ftt_threads);
        }
    };
    const bool ftt_gbusy_on = ftt::phase_profile::enabled();
    auto ftt_gbusy_start = std::chrono::steady_clock::now();
    auto ftt_gbusy_mark = [&](int slot, bool start) {
        if (!ftt_gbusy_on) return;
        const auto now = std::chrono::steady_clock::now();
        if (start)
            ftt_gbusy_start = now;
        else
            ftt_gbusy[ftt_thread][slot] = std::chrono::duration<double>(now - ftt_gbusy_start).count();
    };
    // A: router logits, every token against each 4-row group of the router (as the decode form, row by row)
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
    for (dim_t local_router_group = 0; local_router_group < RouterGroups; ++local_router_group) {
#else
    for (dim_t local_router_group = ftt_thread; local_router_group < RouterGroups; local_router_group += ftt_threads) {
#endif
        for (ftt::dim_t ftt_t = 0; ftt_t < Rows; ++ftt_t) {
            float ftt_group_logits[4];
            ftt::quantized::dot_rows_f32(ftt_grouter + local_router_group * 4 * Hidden, Hidden, Hidden,
                                         ftt_gsource + ftt_t * Hidden, ftt_group_logits);
            for (int ftt_i = 0; ftt_i < 4; ++ftt_i)
                ftt_g_logits[ftt_t][local_router_group * 4 + ftt_i] = ftt_group_logits[ftt_i];
        }
    }
    if constexpr (Shared) {
        // shared gate scalar per token, the decode form's arithmetic
        for (ftt::dim_t ftt_t = ftt_thread; ftt_t < Rows; ftt_t += ftt_threads) {
            const auto *const ftt_src = ftt_gsource + ftt_t * Hidden;
            float ftt_shared_sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            FTT_NO_UNROLL
            for (ftt::dim_t ftt_shared_k = 0; ftt_shared_k < Hidden; ftt_shared_k += 4)
                for (int ftt_shared_i = 0; ftt_shared_i < 4; ++ftt_shared_i)
                    ftt_shared_sums[ftt_shared_i] += ftt::to_float(ftt_src[ftt_shared_k + ftt_shared_i]) *
                                                     ftt::to_float(ftt_gshared_row[ftt_shared_k + ftt_shared_i]);
            const float ftt_shared_signal = ftt::to_float(ftt::to_bfloat16((ftt_shared_sums[0] + ftt_shared_sums[1]) +
                                                                           (ftt_shared_sums[2] + ftt_shared_sums[3])));
            ftt_g_shared_scale[ftt_t] = ftt::to_float(ftt::to_bfloat16(ftt::sigmoid(ftt_shared_signal)));
        }
    }
    sync();
    ftt_gphase(0);

    // B: softmax, top-k and the norm-top-k rescale per token (the decode form's code), tokens spread over workers
    for (ftt::dim_t ftt_t = ftt_thread; ftt_t < Rows; ftt_t += ftt_threads) {
        moe_route_top_k(ftt_g_logits[ftt_t], ftt_g_scores[ftt_t], ftt_g_slots[ftt_t]);
    }
    sync();
    ftt_gphase(1);
    // the assignment lists, on one worker (N * top_k entries); the counters reset for C and D
    if (ftt_thread == 0) {
        for (ftt::dim_t ftt_e = 0; ftt_e < Experts; ++ftt_e)
            ftt_g_count[ftt_e] = 0;
        for (ftt::dim_t ftt_t = 0; ftt_t < Rows; ++ftt_t)
            for (ftt::dim_t ftt_s = 0; ftt_s < TopK; ++ftt_s)
                ++ftt_g_count[ftt_g_slots[ftt_t][ftt_s]];
        ftt_g_n_active = 0;
        ftt_g_begin[0] = 0;
        for (ftt::dim_t ftt_e = 0; ftt_e < Experts; ++ftt_e) {
            ftt_g_begin[ftt_e + 1] = ftt_g_begin[ftt_e] + ftt_g_count[ftt_e];
            if (ftt_g_count[ftt_e] != 0) ftt_g_active[ftt_g_n_active++] = ftt_e;
            ftt_g_count[ftt_e] = 0;
        }
        for (ftt::dim_t ftt_t = 0; ftt_t < Rows; ++ftt_t)
            for (ftt::dim_t ftt_s = 0; ftt_s < TopK; ++ftt_s) {
                const ftt::dim_t ftt_e = ftt_g_slots[ftt_t][ftt_s];
                ftt_g_assign[ftt_g_begin[ftt_e] + ftt_g_count[ftt_e]++] = ftt_t * TopK + ftt_s;
            }
        ftt_g_pair_begin[0] = 0;
        for (ftt::dim_t ftt_e = 0; ftt_e < Experts; ++ftt_e)
            ftt_g_pair_begin[ftt_e + 1] =
                ftt_g_pair_begin[ftt_e] + (ftt_g_begin[ftt_e + 1] - ftt_g_begin[ftt_e] + 1) / 2;
        ftt_g_next_c.value.store(0, std::memory_order_relaxed);
        ftt_g_next_d.value.store(0, std::memory_order_relaxed);
    }
    sync();
    ftt_gphase(2);

    // C: gate/up. Units: (active expert, chunk_c rows), then the shared expert's chunks. Each token's activation is
    // quantized once per call (pool 0 routed, pool 1 shared): a worker prepares the token rows of its tile into the
    // shared arrays (its pool slots are tile-local, the arithmetic unchanged), and after the barrier the set builders
    // and the unit fallbacks read any worker's rows through the shared pointers.
    {
        using ftt_prep_t = decltype(ftt::quantized::prepare_slot<GateEncoding>(ftt_gsource, Hidden, 0, 1));
        static ftt_prep_t ftt_prep[Rows];
        const ftt::dim_t ftt_tile = (Rows + ftt_threads - 1) / ftt_threads;
        const ftt::dim_t ftt_t_end = std::min<ftt::dim_t>((ftt_thread + 1) * ftt_tile, Rows);
        for (ftt::dim_t ftt_t = ftt_thread * ftt_tile; ftt_t < ftt_t_end; ++ftt_t)
            ftt_prep[ftt_t] = ftt::quantized::prepare_slot<GateEncoding, 0>(ftt_gsource + ftt_t * Hidden, Hidden,
                                                                            ftt_t - ftt_thread * ftt_tile, ftt_tile);
        using ftt_sprep_t = decltype(ftt::quantized::prepare_slot<SharedEncoding>(ftt_gsource, Hidden, 0, 1));
        static ftt_sprep_t ftt_sprep[Shared ? Rows : 1];
        if constexpr (Shared) {
            for (ftt::dim_t ftt_t = ftt_thread * ftt_tile; ftt_t < ftt_t_end; ++ftt_t)
                ftt_sprep[ftt_t] = ftt::quantized::prepare_slot<SharedEncoding, 1>(
                    ftt_gsource + ftt_t * Hidden, Hidden, ftt_t - ftt_thread * ftt_tile, ftt_tile);
        }
        sync();
        // relaxed: the active experts' pair sets, experts strided over the workers (each reads the shared prepared
        // rows)
        ftt_gbusy_mark(0, true);
        const bool ftt_relaxed_unit = ftt::quantized::prefill_relaxed();
        if (ftt_relaxed_unit) {
            for (ftt::dim_t ftt_i = ftt_thread; ftt_i < ftt_g_n_active; ftt_i += ftt_threads) {
                const ftt::dim_t ftt_e = ftt_g_active[ftt_i];
                const int ftt_nt = static_cast<int>(ftt_g_begin[ftt_e + 1] - ftt_g_begin[ftt_e]);
                const ftt_prep_t *ftt_tok[Rows];
                for (int ftt_j = 0; ftt_j < ftt_nt; ++ftt_j)
                    ftt_tok[ftt_j] = &ftt_prep[ftt_g_assign[ftt_g_begin[ftt_e] + ftt_j] / TopK];
                ftt_g_c_sets[ftt_e] = ftt::quantized::relaxed_tokens_into<GateEncoding>(
                    ftt_tok, ftt_nt, Hidden, ftt_g_c_codes + ftt_g_pair_begin[ftt_e] * Hidden * 2,
                    ftt_g_c_scales + ftt_g_pair_begin[ftt_e] * (Hidden / 8));
            }
        }
        sync();
        const ftt::dim_t ftt_per_expert = Intermediate / ftt_g_chunk_c;
        const ftt::dim_t ftt_routed_units = ftt_g_n_active * ftt_per_expert;
        const ftt::dim_t ftt_units = ftt_routed_units + (Shared ? SharedWidth / ftt_g_chunk_c : 0);
        for (ftt::dim_t ftt_unit = ftt_g_next_c.value.fetch_add(1, std::memory_order_relaxed); ftt_unit < ftt_units;
             ftt_unit = ftt_g_next_c.value.fetch_add(1, std::memory_order_relaxed)) {
            if (ftt_unit < ftt_routed_units) {
                const ftt::dim_t ftt_e = ftt_g_active[ftt_unit / ftt_per_expert];
                const ftt::dim_t ftt_first = (ftt_unit % ftt_per_expert) * ftt_g_chunk_c;
                // relaxed: the expert's tokens interleaved per pair once per unit
                const int ftt_unit_nt = static_cast<int>(ftt_g_begin[ftt_e + 1] - ftt_g_begin[ftt_e]);
                const ftt_prep_t *ftt_unit_tok[Rows];
                for (int ftt_j = 0; ftt_j < ftt_unit_nt; ++ftt_j)
                    ftt_unit_tok[ftt_j] = &ftt_prep[ftt_g_assign[ftt_g_begin[ftt_e] + ftt_j] / TopK];
                const auto ftt_unit_pairs =
                    ftt_relaxed_unit ? ftt_g_c_sets[ftt_e] : ftt::quantized::detail_relaxed_pairs{{}, ftt_unit_nt};
                // relaxed: 8-row groups (weights decoded once per group) when the chunk allows it
                const ftt::dim_t ftt_c_step = ftt_relaxed_unit && ftt_g_chunk_c % 8 == 0 ? 8 : 4;
                FTT_NO_UNROLL
                for (ftt::dim_t ftt_r = ftt_first; ftt_r < ftt_first + ftt_g_chunk_c; ftt_r += ftt_c_step) {
                    ftt::quantized::prefetch_bytes(ftt_g_gate_row(ftt_e, ftt_r) + ftt::quantized::prefetch_distance());
                    ftt::quantized::prefetch_bytes(ftt_g_up_row(ftt_e, ftt_r) + ftt::quantized::prefetch_distance());
                    if (ftt_relaxed_unit) {
                        float ftt_gates[8 * Rows];
                        float ftt_ups[8 * Rows];
                        if (ftt_c_step == 8) {
                            ftt::quantized::relaxed_rows8<GateEncoding>(
                                ftt_unit_pairs, ftt_unit_tok, ftt_g_gate_row(ftt_e, ftt_r), ftt_g_gateup_stride, Hidden,
                                ftt_gates, ftt_unit_nt);
                            ftt::quantized::relaxed_rows8<GateEncoding>(ftt_unit_pairs, ftt_unit_tok,
                                                                        ftt_g_up_row(ftt_e, ftt_r), ftt_g_gateup_stride,
                                                                        Hidden, ftt_ups, ftt_unit_nt);
                        } else {
                            ftt::quantized::relaxed_rows4<GateEncoding>(
                                ftt_unit_pairs, ftt_unit_tok, ftt_g_gate_row(ftt_e, ftt_r), ftt_g_gateup_stride, Hidden,
                                ftt_gates, ftt_unit_nt);
                            ftt::quantized::relaxed_rows4<GateEncoding>(ftt_unit_pairs, ftt_unit_tok,
                                                                        ftt_g_up_row(ftt_e, ftt_r), ftt_g_gateup_stride,
                                                                        Hidden, ftt_ups, ftt_unit_nt);
                        }
                        for (int ftt_i = 0; ftt_i < ftt_c_step; ++ftt_i)
                            for (int ftt_j = 0; ftt_j < ftt_unit_nt; ++ftt_j) {
                                const ftt::dim_t ftt_ts = ftt_g_assign[ftt_g_begin[ftt_e] + ftt_j];
                                ftt_g_activated[ftt_ts / TopK][ftt_ts % TopK][ftt_r + ftt_i] =
                                    ftt::silu(ftt_gates[ftt_i * ftt_unit_nt + ftt_j]) *
                                    ftt_ups[ftt_i * ftt_unit_nt + ftt_j];
                            }
                        continue;
                    }
                    // the expert's tokens in groups of up to 8: each weight row is decoded once per group
                    for (ftt::dim_t ftt_a0 = ftt_g_begin[ftt_e]; ftt_a0 < ftt_g_begin[ftt_e + 1]; ftt_a0 += 8) {
                        const int ftt_nt = static_cast<int>(std::min<ftt::dim_t>(8, ftt_g_begin[ftt_e + 1] - ftt_a0));
                        const ftt_prep_t *ftt_tile[8];
                        for (int ftt_j = 0; ftt_j < ftt_nt; ++ftt_j)
                            ftt_tile[ftt_j] = &ftt_prep[ftt_g_assign[ftt_a0 + ftt_j] / TopK];
                        for (int ftt_i = 0; ftt_i < 4; ++ftt_i) {
                            float ftt_gates[8];
                            float ftt_ups[8];
                            ftt::quantized::dot_tile<GateEncoding, 1>(
                                ftt_tile, ftt_nt, ftt_g_gate_row(ftt_e, ftt_r + ftt_i), 0, Hidden, ftt_gates);
                            ftt::quantized::dot_tile<GateEncoding, 1>(
                                ftt_tile, ftt_nt, ftt_g_up_row(ftt_e, ftt_r + ftt_i), 0, Hidden, ftt_ups);
                            for (int ftt_j = 0; ftt_j < ftt_nt; ++ftt_j) {
                                const ftt::dim_t ftt_ts = ftt_g_assign[ftt_a0 + ftt_j];
                                ftt_g_activated[ftt_ts / TopK][ftt_ts % TopK][ftt_r + ftt_i] =
                                    ftt::silu(ftt_gates[ftt_j]) * ftt_ups[ftt_j];
                            }
                        }
                    }
                }
            } else if constexpr (Shared) {
                const ftt::dim_t ftt_first = (ftt_unit - ftt_routed_units) * ftt_g_chunk_c;
                const ftt::dim_t ftt_s_step = ftt::quantized::prefill_relaxed() && ftt_g_chunk_c % 8 == 0 ? 8 : 4;
                FTT_NO_UNROLL
                for (ftt::dim_t ftt_base = ftt_first; ftt_base < ftt_first + ftt_g_chunk_c; ftt_base += ftt_s_step) {
                    if (ftt::quantized::prefill_relaxed()) {
                        static thread_local const ftt_sprep_t *ftt_s_tok[Rows];
                        static thread_local ftt::quantized::detail_relaxed_pairs ftt_s_pairs;
                        static thread_local const void *ftt_s_built_for = nullptr;
                        if (ftt_s_built_for != static_cast<const void *>(&ftt_sprep[0]) || ftt_base == ftt_first) {
                            for (int ftt_j = 0; ftt_j < Rows; ++ftt_j)
                                ftt_s_tok[ftt_j] = &ftt_sprep[ftt_j];
                            ftt_s_pairs = ftt::quantized::relaxed_tokens<SharedEncoding, 6>(ftt_s_tok, Rows, Hidden);
                            ftt_s_built_for = static_cast<const void *>(&ftt_sprep[0]);
                        }
                        static thread_local float ftt_shared_gates[8 * Rows];
                        static thread_local float ftt_shared_ups[8 * Rows];
                        if (ftt_s_step == 8) {
                            ftt::quantized::relaxed_rows8<SharedEncoding>(
                                ftt_s_pairs, ftt_s_tok, ftt_gshared_gate + ftt_base * SharedGateBytes, SharedGateBytes,
                                Hidden, ftt_shared_gates, Rows);
                            ftt::quantized::relaxed_rows8<SharedEncoding>(
                                ftt_s_pairs, ftt_s_tok, ftt_gshared_up + ftt_base * SharedGateBytes, SharedGateBytes,
                                Hidden, ftt_shared_ups, Rows);
                        } else {
                            ftt::quantized::relaxed_rows4<SharedEncoding>(
                                ftt_s_pairs, ftt_s_tok, ftt_gshared_gate + ftt_base * SharedGateBytes, SharedGateBytes,
                                Hidden, ftt_shared_gates, Rows);
                            ftt::quantized::relaxed_rows4<SharedEncoding>(
                                ftt_s_pairs, ftt_s_tok, ftt_gshared_up + ftt_base * SharedGateBytes, SharedGateBytes,
                                Hidden, ftt_shared_ups, Rows);
                        }
                        for (int ftt_i = 0; ftt_i < ftt_s_step; ++ftt_i)
                            for (int ftt_j = 0; ftt_j < Rows; ++ftt_j) {
                                const float ftt_shared_glu =
                                    ftt::to_float(ftt::to_bfloat16(ftt::silu(ftt_shared_gates[ftt_i * Rows + ftt_j]) *
                                                                   ftt_shared_ups[ftt_i * Rows + ftt_j]));
                                ftt_g_shared_activated[ftt_j][ftt_base + ftt_i] =
                                    ftt::to_float(ftt::to_bfloat16(ftt_shared_glu * ftt_g_shared_scale[ftt_j]));
                            }
                        continue;
                    }
                    for (ftt::dim_t ftt_t0 = 0; ftt_t0 < Rows; ftt_t0 += 8) {
                        const int ftt_nt = static_cast<int>(std::min<ftt::dim_t>(8, Rows - ftt_t0));
                        const ftt_sprep_t *ftt_tile[8];
                        for (int ftt_j = 0; ftt_j < ftt_nt; ++ftt_j)
                            ftt_tile[ftt_j] = &ftt_sprep[ftt_t0 + ftt_j];
                        for (int ftt_i = 0; ftt_i < 4; ++ftt_i) {
                            float ftt_shared_gates[8];
                            float ftt_shared_ups[8];
                            ftt::quantized::dot_tile<SharedEncoding, 1>(
                                ftt_tile, ftt_nt, ftt_gshared_gate + (ftt_base + ftt_i) * SharedGateBytes, 0, Hidden,
                                ftt_shared_gates);
                            ftt::quantized::dot_tile<SharedEncoding, 1>(
                                ftt_tile, ftt_nt, ftt_gshared_up + (ftt_base + ftt_i) * SharedGateBytes, 0, Hidden,
                                ftt_shared_ups);
                            for (int ftt_j = 0; ftt_j < ftt_nt; ++ftt_j) {
                                const float ftt_shared_glu = ftt::to_float(
                                    ftt::to_bfloat16(ftt::silu(ftt_shared_gates[ftt_j]) * ftt_shared_ups[ftt_j]));
                                ftt_g_shared_activated[ftt_t0 + ftt_j][ftt_base + ftt_i] = ftt::to_float(
                                    ftt::to_bfloat16(ftt_shared_glu * ftt_g_shared_scale[ftt_t0 + ftt_j]));
                            }
                        }
                    }
                }
            }
        }
        ftt_gbusy_mark(0, false);
    }
    sync();
    ftt_gphase(3);

    // D: down. Units: (active expert, chunk_d hidden rows), then the shared expert's. Every activated row is
    // quantized once per call (pool 2 routed (token, slot) rows, pool 3 shared): a worker prepares the (token, slot)
    // rows of its token tile into the shared arrays (pool slots tile-local, arithmetic unchanged), and after the
    // barrier the set builders and the unit paths read any worker's rows through the shared pointers.
    {
        using ftt_dprep_t =
            decltype(ftt::quantized::prepare_slot<DownEncoding>(&ftt_g_activated[0][0][0], Intermediate, 0, 1));
        static ftt_dprep_t ftt_dprep[Rows * TopK];
        const ftt::dim_t ftt_tile = (Rows + ftt_threads - 1) / ftt_threads;
        const ftt::dim_t ftt_t_end = std::min<ftt::dim_t>((ftt_thread + 1) * ftt_tile, Rows);
        for (ftt::dim_t ftt_t = ftt_thread * ftt_tile; ftt_t < ftt_t_end; ++ftt_t)
            for (ftt::dim_t ftt_s = 0; ftt_s < TopK; ++ftt_s) {
                const ftt::dim_t ftt_ts = ftt_t * TopK + ftt_s;
                ftt_dprep[ftt_ts] = ftt::quantized::prepare_slot<DownEncoding, 2>(
                    ftt_g_activated[ftt_t][ftt_s], Intermediate, ftt_ts - ftt_thread * ftt_tile * TopK,
                    ftt_tile * TopK);
            }
        using ftt_sdprep_t = decltype(ftt::quantized::prepare_slot<SharedDownEncoding>(&ftt_g_shared_activated[0][0],
                                                                                       SharedWidth, 0, 1));
        static ftt_sdprep_t ftt_sdprep[Shared ? Rows : 1];
        [[maybe_unused]] bool ftt_sd_pairs_ready = false;
        if constexpr (Shared) {
            for (ftt::dim_t ftt_t = ftt_thread * ftt_tile; ftt_t < ftt_t_end; ++ftt_t)
                ftt_sdprep[ftt_t] = ftt::quantized::prepare_slot<SharedDownEncoding, 3>(
                    ftt_g_shared_activated[ftt_t], SharedWidth, ftt_t - ftt_thread * ftt_tile, ftt_tile);
        }
        ftt_gbusy_mark(1, true);
        const bool ftt_relaxed_dunit = ftt::quantized::prefill_relaxed();
        sync();
        if (ftt_relaxed_dunit) {
            for (ftt::dim_t ftt_i = ftt_thread; ftt_i < ftt_g_n_active; ftt_i += ftt_threads) {
                const ftt::dim_t ftt_e = ftt_g_active[ftt_i];
                const int ftt_nt = static_cast<int>(ftt_g_begin[ftt_e + 1] - ftt_g_begin[ftt_e]);
                const ftt_dprep_t *ftt_tok[Rows];
                for (int ftt_j = 0; ftt_j < ftt_nt; ++ftt_j) {
                    const ftt::dim_t ftt_ts = ftt_g_assign[ftt_g_begin[ftt_e] + ftt_j];
                    ftt_tok[ftt_j] = &ftt_dprep[ftt_ts];
                }
                ftt_g_d_sets[ftt_e] = ftt::quantized::relaxed_tokens_into<DownEncoding>(
                    ftt_tok, ftt_nt, Intermediate, ftt_g_d_codes + ftt_g_pair_begin[ftt_e] * Intermediate * 2,
                    ftt_g_d_scales + ftt_g_pair_begin[ftt_e] * (Intermediate / 8));
            }
        }
        sync();
        const ftt::dim_t ftt_per_expert = Hidden / ftt_g_chunk_d;
        const ftt::dim_t ftt_routed_units = ftt_g_n_active * ftt_per_expert;
        const ftt::dim_t ftt_units = ftt_routed_units + (Shared ? ftt_per_expert : 0);
        for (ftt::dim_t ftt_unit = ftt_g_next_d.value.fetch_add(1, std::memory_order_relaxed); ftt_unit < ftt_units;
             ftt_unit = ftt_g_next_d.value.fetch_add(1, std::memory_order_relaxed)) {
            const ftt::dim_t ftt_first = (ftt_unit % ftt_per_expert) * ftt_g_chunk_d;
            if (ftt_unit < ftt_routed_units) {
                const ftt::dim_t ftt_e = ftt_g_active[ftt_unit / ftt_per_expert];
                const bool ftt_dset = ftt_relaxed_dunit && ftt_g_d_sets[ftt_e].pairs.codes != nullptr;
                const int ftt_dunit_nt = static_cast<int>(ftt_g_begin[ftt_e + 1] - ftt_g_begin[ftt_e]);
                const ftt_dprep_t *ftt_dunit_tok[Rows * TopK];
                for (int ftt_j = 0; ftt_j < ftt_dunit_nt; ++ftt_j)
                    ftt_dunit_tok[ftt_j] = &ftt_dprep[ftt_g_assign[ftt_g_begin[ftt_e] + ftt_j]];
                const auto ftt_dunit_pairs =
                    ftt_dset
                        ? ftt_g_d_sets[ftt_e]
                        : ftt::quantized::relaxed_tokens<DownEncoding, 7>(ftt_dunit_tok, ftt_dunit_nt, Intermediate);
                const ftt::dim_t ftt_d_step = ftt_relaxed_dunit && ftt_g_chunk_d % 8 == 0 ? 8 : 4;
                FTT_NO_UNROLL
                for (ftt::dim_t ftt_h = ftt_first; ftt_h < ftt_first + ftt_g_chunk_d; ftt_h += ftt_d_step) {
                    ftt::quantized::prefetch_bytes(ftt_g_down_row(ftt_e, ftt_h) + ftt::quantized::prefetch_distance());
                    if (ftt_relaxed_dunit) {
                        // the expert's (token, slot) rows; at most N of them can route to one expert
                        static thread_local float ftt_downs[8 * Rows];
                        if (ftt_d_step == 8)
                            ftt::quantized::relaxed_rows8<DownEncoding>(ftt_dunit_pairs, ftt_dunit_tok,
                                                                        ftt_g_down_row(ftt_e, ftt_h), DownBytes,
                                                                        Intermediate, ftt_downs, ftt_dunit_nt);
                        else
                            ftt::quantized::relaxed_rows4<DownEncoding>(ftt_dunit_pairs, ftt_dunit_tok,
                                                                        ftt_g_down_row(ftt_e, ftt_h), DownBytes,
                                                                        Intermediate, ftt_downs, ftt_dunit_nt);
                        for (int ftt_i = 0; ftt_i < ftt_d_step; ++ftt_i)
                            for (int ftt_j = 0; ftt_j < ftt_dunit_nt; ++ftt_j) {
                                const ftt::dim_t ftt_ts = ftt_g_assign[ftt_g_begin[ftt_e] + ftt_j];
                                const ftt::dim_t ftt_t = ftt_ts / TopK;
                                const ftt::dim_t ftt_s = ftt_ts % TopK;
                                ftt_g_partial[ftt_t][ftt_s][ftt_h + ftt_i] =
                                    ftt_g_scores[ftt_t][ftt_s] * ftt_downs[ftt_i * ftt_dunit_nt + ftt_j];
                            }
                        continue;
                    }
                    for (ftt::dim_t ftt_a0 = ftt_g_begin[ftt_e]; ftt_a0 < ftt_g_begin[ftt_e + 1]; ftt_a0 += 8) {
                        const int ftt_nt = static_cast<int>(std::min<ftt::dim_t>(8, ftt_g_begin[ftt_e + 1] - ftt_a0));
                        const ftt_dprep_t *ftt_tile[8];
                        for (int ftt_j = 0; ftt_j < ftt_nt; ++ftt_j)
                            ftt_tile[ftt_j] = &ftt_dprep[ftt_g_assign[ftt_a0 + ftt_j]];
                        for (int ftt_i = 0; ftt_i < 4; ++ftt_i) {
                            float ftt_downs[8];
                            ftt::quantized::dot_tile<DownEncoding, 1>(
                                ftt_tile, ftt_nt, ftt_g_down_row(ftt_e, ftt_h + ftt_i), 0, Intermediate, ftt_downs);
                            for (int ftt_j = 0; ftt_j < ftt_nt; ++ftt_j) {
                                const ftt::dim_t ftt_ts = ftt_g_assign[ftt_a0 + ftt_j];
                                const ftt::dim_t ftt_t = ftt_ts / TopK;
                                const ftt::dim_t ftt_s = ftt_ts % TopK;
                                ftt_g_partial[ftt_t][ftt_s][ftt_h + ftt_i] =
                                    ftt_g_scores[ftt_t][ftt_s] * ftt_downs[ftt_j];
                            }
                        }
                    }
                }
            } else if constexpr (Shared) {
                const ftt::dim_t ftt_sd_step = ftt::quantized::prefill_relaxed() && ftt_g_chunk_d % 8 == 0 ? 8 : 4;
                FTT_NO_UNROLL
                for (ftt::dim_t ftt_h = ftt_first; ftt_h < ftt_first + ftt_g_chunk_d; ftt_h += ftt_sd_step) {
                    ftt::quantized::prefetch_bytes(ftt_gshared_down + ftt_h * SharedDownBytes +
                                                   ftt::quantized::prefetch_distance());
                    if (ftt::quantized::prefill_relaxed()) {
                        static thread_local const ftt_sdprep_t *ftt_sd_tok[Rows];
                        static thread_local ftt::quantized::detail_relaxed_pairs ftt_sd_pairs;
                        if (!ftt_sd_pairs_ready) {
                            for (int ftt_j = 0; ftt_j < Rows; ++ftt_j)
                                ftt_sd_tok[ftt_j] = &ftt_sdprep[ftt_j];
                            ftt_sd_pairs =
                                ftt::quantized::relaxed_tokens<SharedDownEncoding, 8>(ftt_sd_tok, Rows, SharedWidth);
                            ftt_sd_pairs_ready = true;
                        }
                        static thread_local float ftt_shared_downs[8 * Rows];
                        if (ftt_sd_step == 8)
                            ftt::quantized::relaxed_rows8<SharedDownEncoding>(
                                ftt_sd_pairs, ftt_sd_tok, ftt_gshared_down + ftt_h * SharedDownBytes, SharedDownBytes,
                                SharedWidth, ftt_shared_downs, Rows);
                        else
                            ftt::quantized::relaxed_rows4<SharedDownEncoding>(
                                ftt_sd_pairs, ftt_sd_tok, ftt_gshared_down + ftt_h * SharedDownBytes, SharedDownBytes,
                                SharedWidth, ftt_shared_downs, Rows);
                        for (int ftt_i = 0; ftt_i < ftt_sd_step; ++ftt_i)
                            for (int ftt_j = 0; ftt_j < Rows; ++ftt_j)
                                ftt_g_shared_out[ftt_j][ftt_h + ftt_i] =
                                    ftt::to_float(ftt::to_bfloat16(ftt_shared_downs[ftt_i * Rows + ftt_j]));
                        continue;
                    }
                    for (ftt::dim_t ftt_t0 = 0; ftt_t0 < Rows; ftt_t0 += 8) {
                        const int ftt_nt = static_cast<int>(std::min<ftt::dim_t>(8, Rows - ftt_t0));
                        const ftt_sdprep_t *ftt_tile[8];
                        for (int ftt_j = 0; ftt_j < ftt_nt; ++ftt_j)
                            ftt_tile[ftt_j] = &ftt_sdprep[ftt_t0 + ftt_j];
                        for (int ftt_i = 0; ftt_i < 4; ++ftt_i) {
                            float ftt_shared_downs[8];
                            ftt::quantized::dot_tile<SharedDownEncoding, 1>(
                                ftt_tile, ftt_nt, ftt_gshared_down + (ftt_h + ftt_i) * SharedDownBytes, 0, SharedWidth,
                                ftt_shared_downs);
                            for (int ftt_j = 0; ftt_j < ftt_nt; ++ftt_j)
                                ftt_g_shared_out[ftt_t0 + ftt_j][ftt_h + ftt_i] =
                                    ftt::to_float(ftt::to_bfloat16(ftt_shared_downs[ftt_j]));
                        }
                    }
                }
            }
        }
        ftt_gbusy_mark(1, false);
    }
    sync();
    ftt_gphase(4);
    // merge: per token, the slots in order, then the shared expert (the decode form's order and roundings)
    for (ftt::dim_t ftt_t = 0; ftt_t < Rows; ++ftt_t) {
        auto *const ftt_result = ftt_gresult + ftt_t * Hidden;
        for (dim_t local_hidden = ftt_thread; local_hidden < Hidden; local_hidden += ftt_threads) {
            float ftt_moe_output = 0.0f;
            for (ftt::dim_t ftt_s = 0; ftt_s < TopK; ++ftt_s)
                ftt_moe_output += ftt_g_partial[ftt_t][ftt_s][local_hidden];
            if constexpr (Shared) {
                ftt_moe_output =
                    ftt::to_float(ftt::to_bfloat16(ftt_moe_output)) + ftt_g_shared_out[ftt_t][local_hidden];
            }
            store(ftt_result, local_hidden, ftt_moe_output);
        }
    }
    ftt_gphase(5);
}
} // namespace ftt::kernels
