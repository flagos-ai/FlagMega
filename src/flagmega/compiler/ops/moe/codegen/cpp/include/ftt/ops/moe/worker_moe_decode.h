// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/balanced_loop.h>
#include <ftt/quantized_ops.h>
#include <ftt/ops/moe/moe_decode_profile.h>
#include <ftt/ops/moe/moe_route.h>

#include <atomic>
#include <cstdlib>
#include <string_view>

namespace ftt::kernels {

template <dim_t Rows, dim_t Experts, dim_t TopK, dim_t Hidden, dim_t Intermediate, dim_t RouterGroups,
          dim_t GateUpGroups, dim_t HiddenGroups, dim_t DownBytes, quantized::encoding GateEncoding,
          quantized::encoding DownEncoding, dim_t SharedWidth, dim_t SharedGateBytes, dim_t SharedDownBytes,
          dim_t SharedGateUpGroups, quantized::encoding SharedEncoding, quantized::encoding SharedDownEncoding,
          class Input, class Output, class SharedRow, class Gate, class Up, class Down, class Store, class Site,
          class Sync>
void worker_moe_decode(dim_t ftt_thread, dim_t ftt_threads, const Input *source, const float *ftt_router,
                       Output *result, const SharedRow *ftt_shared_row, const unsigned char *ftt_shared_gate,
                       const unsigned char *ftt_shared_up, const unsigned char *ftt_shared_down,
                       dim_t ftt_moe_gateup_stride, Gate ftt_moe_gate_row, Up ftt_moe_up_row, Down ftt_moe_down_row,
                       Store store, Site site_name, Sync sync) {
    constexpr bool Shared = SharedWidth > 0;
    for (dim_t ftt_moe_row = 0; ftt_moe_row < Rows; ++ftt_moe_row) {
        const auto *const ftt_source = source + ftt_moe_row * Hidden;
        auto *const ftt_result = result + ftt_moe_row * Hidden;
        static float ftt_moe_logits[Experts];
        static float ftt_moe_scores[TopK];
        static ftt::dim_t ftt_moe_slots[TopK];
        static float ftt_moe_activated[TopK][Intermediate];
        static float ftt_moe_partial[TopK][Hidden];
        // Shared expert: always active, gated by bf16(sigmoid(bf16(x . s))).  It
        // runs as one extra slot of phases A/C/D, so it adds no kernel events.
        static float ftt_moe_shared_scale;
        static float ftt_moe_shared_activated[Shared ? SharedWidth : 1];
        static float ftt_moe_shared_out[Shared ? Hidden : 1];
        const auto gate_up = [&](const auto &prepared, dim_t slot, dim_t expert, dim_t row) {
            const auto *gate = ftt_moe_gate_row(expert, row);
            const auto *up = ftt_moe_up_row(expert, row);
            quantized::prefetch_bytes(gate + quantized::prefetch_distance());
            quantized::prefetch_bytes(up + quantized::prefetch_distance());
            float gates[4], ups[4];
            quantized::dot_rows<GateEncoding>(prepared, gate, ftt_moe_gateup_stride, Hidden, gates);
            quantized::dot_rows<GateEncoding>(prepared, up, ftt_moe_gateup_stride, Hidden, ups);
            for (int i = 0; i < 4; ++i)
                ftt_moe_activated[slot][row + i] = ftt::silu(gates[i]) * ups[i];
        };
        const auto down = [&](const auto &prepared, dim_t slot, dim_t expert, dim_t row, float score) {
            const auto *weight = ftt_moe_down_row(expert, row);
            quantized::prefetch_bytes(weight + quantized::prefetch_distance());
            float values[4];
            quantized::dot_rows<DownEncoding>(prepared, weight, DownBytes, Intermediate, values);
            for (int i = 0; i < 4; ++i)
                ftt_moe_partial[slot][row + i] = score * values[i];
        };

        // Work schedule, read once per process (FTT_MOE_SCHEDULE):
        //   dynamic  (default) workers claim row chunks from shared atomic
        //            counters, so fast cores take more chunks and the barrier
        //            waits only for the last chunk, not for the slowest worker's
        //            whole share (§5.11: per-call worker spread ~23%);
        //   slot     slot-local C->D when top_k % workers == 0, else costream;
        //   costream static partitions with the team co-streaming each slot.
        // FTT_MOE_TAIL (percent, slot form only) moves the last percent of every
        //            expert's gate/up and down rows out of the owner's contiguous
        //            head stream into one cross-slot pool claimed by whichever
        //            workers finish their heads first, so the fast cores drain the
        //            slow core's tail instead of waiting at the section barrier.
        //            The routed down rows move behind the shared expert's section
        //            barrier: a down row needs its slot's whole activated vector,
        //            which a stolen tail row may still be computing. Same bitwise
        //            guarantee: only who computes a row changes.
        // Chunk rows (FTT_MOE_CHUNK_C for gate/up rows, FTT_MOE_CHUNK_D for down
        // rows) must be multiples of 4 dividing the row count; others fall back
        // to 4.  Every schedule changes only which worker computes a row, never a
        // row's arithmetic or the slot-major merge order: results are bitwise equal.
        static const int ftt_moe_schedule = [] {
            const char *value = std::getenv("FTT_MOE_SCHEDULE");
            if (value != nullptr && std::string_view(value) == "slot") return 1;
            if (value != nullptr && std::string_view(value) == "costream") return 2;
            return 0;
        }();
        static const ftt::dim_t ftt_moe_chunk_c = [] {
            const char *value = std::getenv("FTT_MOE_CHUNK_C");
            const ftt::dim_t rows = value != nullptr ? std::atoll(value) : 32;
            const bool valid =
                rows >= 4 && rows % 4 == 0 && Intermediate % rows == 0 && (!Shared || SharedWidth % rows == 0);
            return valid ? rows : ftt::dim_t(4);
        }();
        static const ftt::dim_t ftt_moe_chunk_d = [] {
            const char *value = std::getenv("FTT_MOE_CHUNK_D");
            const ftt::dim_t rows = value != nullptr ? std::atoll(value) : 128;
            return rows >= 4 && rows % 4 == 0 && Hidden % rows == 0 ? rows : ftt::dim_t(4);
        }();
        // One cache line per counter: every claim is a contended fetch_add.
        struct alignas(64) ftt_moe_counter_t {
            std::atomic<ftt::dim_t> value{0};
        };
        static ftt_moe_counter_t ftt_moe_next_c;
        static ftt_moe_counter_t ftt_moe_next_d;
        const bool ftt_moe_dynamic = ftt_moe_schedule == 0;

        static ftt::kernels::moe_decode_profile ftt_moe_profile(site_name());
        auto ftt_moe_phase = ftt_moe_profile.start(ftt_thread);

        // Phase A: router logits, 4 expert rows per iteration.  One 64-byte fp32
        // row segment serves all 4 rows, and the rows' vfma chains overlap where
        // the single-row loop exposed one serial chain per row.  Rows are
        // uniform-cost, so `schedule(static)` gives every worker one contiguous
        // 32-row block of the router matrix (one stream, no dispatch queue; the
        // dynamic queue serialises every worker's first visit on one lock).
#if defined(_OPENMP)
        static std::atomic<unsigned long long> local_router_group_tail_word{0};
        static thread_local unsigned local_router_group_tail_epoch = 0;
        balanced::cursor local_router_group_cursor(RouterGroups, ftt_thread, ftt_threads, local_router_group_tail_word,
                                                   local_router_group_tail_epoch, -1);
        for (dim_t local_router_group = local_router_group_cursor.first(); local_router_group < RouterGroups;
             local_router_group = local_router_group_cursor.next(local_router_group)) {
#else
        for (dim_t local_router_group = ftt_thread; local_router_group < RouterGroups;
             local_router_group += ftt_threads) {
#endif
            ftt::quantized::prefetch_bytes(ftt_router + (local_router_group * 4 + 4) * Hidden * 4LL);
            float ftt_moe_group_logits[4];
            ftt::quantized::dot_rows_f32(ftt_router + local_router_group * 4 * Hidden, Hidden, Hidden, ftt_source,
                                         ftt_moe_group_logits);
            for (int ftt_moe_i = 0; ftt_moe_i < 4; ++ftt_moe_i)
                ftt_moe_logits[local_router_group * 4 + ftt_moe_i] = ftt_moe_group_logits[ftt_moe_i];
        }
        if constexpr (Shared) {
            // The shared gate scalar on the last worker; the barrier below publishes
            // it.  FP32 accumulation of the BF16 operands, then the BF16 boundaries of
            // the unfused matmul and sigmoid.
            if (ftt_thread == ftt_threads - 1) {
                float ftt_shared_sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                FTT_NO_UNROLL
                for (ftt::dim_t ftt_shared_k = 0; ftt_shared_k < Hidden; ftt_shared_k += 4)
                    for (int ftt_shared_i = 0; ftt_shared_i < 4; ++ftt_shared_i)
                        ftt_shared_sums[ftt_shared_i] += ftt::to_float(ftt_source[ftt_shared_k + ftt_shared_i]) *
                                                         ftt::to_float(ftt_shared_row[ftt_shared_k + ftt_shared_i]);
                const float ftt_shared_signal = ftt::to_float(ftt::to_bfloat16(
                    (ftt_shared_sums[0] + ftt_shared_sums[1]) + (ftt_shared_sums[2] + ftt_shared_sums[3])));
                ftt_moe_shared_scale = ftt::to_float(ftt::to_bfloat16(ftt::sigmoid(ftt_shared_signal)));
            }
        }
        ftt_moe_phase.busy(0);
        sync();
        ftt_moe_phase.mark(0);

        // Phase B: softmax, top-k and the norm-top-k rescale on one worker.
        if (ftt_thread == 0) {
            ftt::kernels::moe_route_top_k(ftt_moe_logits, ftt_moe_scores, ftt_moe_slots);
            // The previous call's claims all finished before its D barrier, and
            // the barrier below (acquire/release) publishes these resets.
            ftt_moe_next_c.value.store(0, std::memory_order_relaxed);
            ftt_moe_next_d.value.store(0, std::memory_order_relaxed);
        }
        ftt_moe_phase.busy(1);
        sync();
        ftt_moe_phase.mark(1);

        // Phase C (+ routed D when slot-local): the selected experts' fused
        // gate/up GEMV, 4 rows per iteration, the activation row quantized once.
        //
        // Slot-local form (top_k % workers == 0, e.g. 8 workers x top-8): every
        // worker owns whole slots, so the worker that computes slot s's activated
        // row is the only reader its down projection needs.  It streams slot s's
        // gate/up rows and then, with no barrier, the same expert's down rows, so
        // a worker that drew a fast expert never waits for a slow one between C
        // and D; only the shared expert's down below still needs the team.  Each
        // row's arithmetic and the slot-major partials are unchanged, so results
        // are bitwise those of the co-streamed form.  The worker count is a
        // runtime value (`flagmega_set_worker_count`), hence a runtime branch,
        // uniform across the team, which keeps the worksharing loops legal.
        //
        // Dynamic form: the C work is top_k x (I / chunk_c) routed units plus
        // Is / chunk_c shared units, claimed in slot-major order with one relaxed
        // fetch_add each; a unit is chunk_c consecutive gate/up row pairs of one
        // expert, i.e. one contiguous stream in the packed bank.  The barrier
        // below publishes every activated row before Phase D.
        const bool ftt_moe_slot_local = ftt_moe_schedule == 1 && (TopK % ftt_threads) == 0;
        static const long ftt_moe_tail_pct = [] {
            const char *value = std::getenv("FTT_MOE_TAIL");
            return value != nullptr ? std::atol(value) : 0L;
        }();
        const ftt::dim_t ftt_moe_tail_c =
            ftt_moe_slot_local && ftt_moe_tail_pct > 0 && ftt_moe_tail_pct < 100
                ? ftt::dim_t((Intermediate * ftt_moe_tail_pct) / 100) / ftt_moe_chunk_c * ftt_moe_chunk_c
                : ftt::dim_t(0);
        const ftt::dim_t ftt_moe_tail_d =
            ftt_moe_slot_local && ftt_moe_tail_pct > 0 && ftt_moe_tail_pct < 100
                ? ftt::dim_t((Hidden * ftt_moe_tail_pct) / 100) / ftt_moe_chunk_d * ftt_moe_chunk_d
                : ftt::dim_t(0);
        const bool ftt_moe_tailed = ftt_moe_slot_local && (ftt_moe_tail_c > 0 || ftt_moe_tail_d > 0);
        if (ftt_moe_dynamic) {
            const auto ftt_moe_prepared = ftt::quantized::prepare<GateEncoding>(ftt_source, Hidden);
            const auto ftt_shared_prepared = [&] {
                if constexpr (Shared)
                    return ftt::quantized::prepare<SharedEncoding>(ftt_source, Hidden);
                else
                    return decltype(ftt::quantized::prepare<SharedEncoding>(ftt_source, Hidden)){};
            }();
            const ftt::dim_t ftt_moe_per_slot = Intermediate / ftt_moe_chunk_c;
            const ftt::dim_t ftt_moe_routed_units = TopK * ftt_moe_per_slot;
            const ftt::dim_t ftt_moe_units = ftt_moe_routed_units + (Shared ? SharedWidth / ftt_moe_chunk_c : 0);
            for (ftt::dim_t ftt_moe_unit = ftt_moe_next_c.value.fetch_add(1, std::memory_order_relaxed);
                 ftt_moe_unit < ftt_moe_units;
                 ftt_moe_unit = ftt_moe_next_c.value.fetch_add(1, std::memory_order_relaxed)) {
                if (ftt_moe_unit < ftt_moe_routed_units) {
                    const ftt::dim_t ftt_moe_slot = ftt_moe_unit / ftt_moe_per_slot;
                    const ftt::dim_t ftt_moe_first = (ftt_moe_unit % ftt_moe_per_slot) * ftt_moe_chunk_c;
                    const ftt::dim_t ftt_moe_expert = ftt_moe_slots[ftt_moe_slot];
                    FTT_NO_UNROLL
                    for (ftt::dim_t ftt_moe_row = ftt_moe_first; ftt_moe_row < ftt_moe_first + ftt_moe_chunk_c;
                         ftt_moe_row += 4) {
                        gate_up(ftt_moe_prepared, ftt_moe_slot, ftt_moe_expert, ftt_moe_row);
                    }
                } else if constexpr (Shared) {
                    const ftt::dim_t ftt_shared_first = (ftt_moe_unit - ftt_moe_routed_units) * ftt_moe_chunk_c;
                    FTT_NO_UNROLL
                    for (ftt::dim_t ftt_shared_base = ftt_shared_first;
                         ftt_shared_base < ftt_shared_first + ftt_moe_chunk_c; ftt_shared_base += 4) {
                        float ftt_shared_gates[4];
                        float ftt_shared_ups[4];
                        ftt::quantized::dot_rows<SharedEncoding>(ftt_shared_prepared,
                                                                 ftt_shared_gate + ftt_shared_base * SharedGateBytes,
                                                                 SharedGateBytes, Hidden, ftt_shared_gates);
                        ftt::quantized::dot_rows<SharedEncoding>(ftt_shared_prepared,
                                                                 ftt_shared_up + ftt_shared_base * SharedGateBytes,
                                                                 SharedGateBytes, Hidden, ftt_shared_ups);
                        for (int ftt_shared_i = 0; ftt_shared_i < 4; ++ftt_shared_i) {
                            const float ftt_shared_glu = ftt::to_float(ftt::to_bfloat16(
                                ftt::silu(ftt_shared_gates[ftt_shared_i]) * ftt_shared_ups[ftt_shared_i]));
                            ftt_moe_shared_activated[ftt_shared_base + ftt_shared_i] =
                                ftt::to_float(ftt::to_bfloat16(ftt_shared_glu * ftt_moe_shared_scale));
                        }
                    }
                }
            }
        } else if (ftt_moe_slot_local && !ftt_moe_tailed) {
            for (ftt::dim_t ftt_moe_slot = ftt_thread; ftt_moe_slot < TopK; ftt_moe_slot += ftt_threads) {
                const ftt::dim_t ftt_moe_expert = ftt_moe_slots[ftt_moe_slot];
                const float ftt_moe_score = ftt_moe_scores[ftt_moe_slot];
                // Re-prepared per slot: the down prepare below reuses the same
                // thread-local quantization buffers.
                const auto ftt_moe_prepared = ftt::quantized::prepare<GateEncoding>(ftt_source, Hidden);
                FTT_NO_UNROLL
                for (ftt::dim_t ftt_moe_row = 0; ftt_moe_row < Intermediate; ftt_moe_row += 4) {
                    gate_up(ftt_moe_prepared, ftt_moe_slot, ftt_moe_expert, ftt_moe_row);
                }
                const auto ftt_moe_slot_prepared =
                    ftt::quantized::prepare<DownEncoding>(ftt_moe_activated[ftt_moe_slot], Intermediate);
                FTT_NO_UNROLL
                for (ftt::dim_t ftt_moe_h = 0; ftt_moe_h < Hidden; ftt_moe_h += 4) {
                    down(ftt_moe_slot_prepared, ftt_moe_slot, ftt_moe_expert, ftt_moe_h, ftt_moe_score);
                }
            }
        } else if (ftt_moe_tailed) {
            // Tailed slot-local Phase C: every worker streams its own expert's head
            // rows (the slot form's contiguous bandwidth), then the tail rows of all
            // slots form one pool claimed by whoever gets there first. prepare() of
            // the source is a pure function of the input and no down prepare runs
            // before the section barrier, so one preparation serves this worker's
            // heads and every tail unit it claims.
            const auto ftt_moe_prepared = ftt::quantized::prepare<GateEncoding>(ftt_source, Hidden);
            for (ftt::dim_t ftt_moe_slot = ftt_thread; ftt_moe_slot < TopK; ftt_moe_slot += ftt_threads) {
                const ftt::dim_t ftt_moe_expert = ftt_moe_slots[ftt_moe_slot];
                FTT_NO_UNROLL
                for (ftt::dim_t ftt_moe_row = 0; ftt_moe_row < Intermediate - ftt_moe_tail_c; ftt_moe_row += 4) {
                    gate_up(ftt_moe_prepared, ftt_moe_slot, ftt_moe_expert, ftt_moe_row);
                }
            }
            const ftt::dim_t ftt_moe_tail_units = TopK * (ftt_moe_tail_c / ftt_moe_chunk_c);
            for (ftt::dim_t ftt_moe_unit = ftt_moe_next_c.value.fetch_add(1, std::memory_order_relaxed);
                 ftt_moe_unit < ftt_moe_tail_units;
                 ftt_moe_unit = ftt_moe_next_c.value.fetch_add(1, std::memory_order_relaxed)) {
                const ftt::dim_t ftt_moe_tail_per_slot = ftt_moe_tail_c / ftt_moe_chunk_c;
                const ftt::dim_t ftt_moe_slot = ftt_moe_unit / ftt_moe_tail_per_slot;
                const ftt::dim_t ftt_moe_first =
                    (Intermediate - ftt_moe_tail_c) + (ftt_moe_unit % ftt_moe_tail_per_slot) * ftt_moe_chunk_c;
                const ftt::dim_t ftt_moe_expert = ftt_moe_slots[ftt_moe_slot];
                FTT_NO_UNROLL
                for (ftt::dim_t ftt_moe_row = ftt_moe_first; ftt_moe_row < ftt_moe_first + ftt_moe_chunk_c;
                     ftt_moe_row += 4) {
                    gate_up(ftt_moe_prepared, ftt_moe_slot, ftt_moe_expert, ftt_moe_row);
                }
            }
        } else {
            // Co-streamed form: `schedule(static)` over all slots' 4-row groups, then
            // Phase D below after the barrier.  Each 4-row group stays inside one
            // slot (intermediate % 4 == 0).
            const auto ftt_moe_prepared = ftt::quantized::prepare<GateEncoding>(ftt_source, Hidden);
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
            for (dim_t local_gateup_group = 0; local_gateup_group < GateUpGroups; ++local_gateup_group) {
#else
            for (dim_t local_gateup_group = ftt_thread; local_gateup_group < GateUpGroups;
                 local_gateup_group += ftt_threads) {
#endif
                const ftt::dim_t ftt_moe_base = local_gateup_group * 4;
                const ftt::dim_t ftt_moe_slot = ftt_moe_base / Intermediate;
                const ftt::dim_t ftt_moe_row = ftt_moe_base % Intermediate;
                const ftt::dim_t ftt_moe_expert = ftt_moe_slots[ftt_moe_slot];
                gate_up(ftt_moe_prepared, ftt_moe_slot, ftt_moe_expert, ftt_moe_row);
            }
        }
        if constexpr (Shared) {
            // The shared expert's gate/up rows: a second static partition, so each
            // worker still streams one routed expert plus one contiguous shared slice.
            // prepare() quantizes a source identically for every int8 format, and the
            // routed loop above is done with its prepared copy, so nothing is clobbered.
            // (The dynamic form claimed the shared units with the routed ones.)
            if (!ftt_moe_dynamic) {
                const auto ftt_shared_prepared = ftt::quantized::prepare<SharedEncoding>(ftt_source, Hidden);
#if defined(_OPENMP)
                static std::atomic<unsigned long long> local_shared_group_tail_word{0};
                static thread_local unsigned local_shared_group_tail_epoch = 0;
                balanced::cursor local_shared_group_cursor(SharedGateUpGroups, ftt_thread, ftt_threads,
                                                           local_shared_group_tail_word, local_shared_group_tail_epoch,
                                                           100);
                for (dim_t local_shared_group = local_shared_group_cursor.first();
                     local_shared_group < SharedGateUpGroups;
                     local_shared_group = local_shared_group_cursor.next(local_shared_group)) {
#else
                for (dim_t local_shared_group = ftt_thread; local_shared_group < SharedGateUpGroups;
                     local_shared_group += ftt_threads) {
#endif
                    const ftt::dim_t ftt_shared_base = local_shared_group * 4;
                    float ftt_shared_gates[4];
                    float ftt_shared_ups[4];
                    ftt::quantized::dot_rows<SharedEncoding>(ftt_shared_prepared,
                                                             ftt_shared_gate + ftt_shared_base * SharedGateBytes,
                                                             SharedGateBytes, Hidden, ftt_shared_gates);
                    ftt::quantized::dot_rows<SharedEncoding>(ftt_shared_prepared,
                                                             ftt_shared_up + ftt_shared_base * SharedGateBytes,
                                                             SharedGateBytes, Hidden, ftt_shared_ups);
                    // BF16 boundaries of the unfused graph: the GLU result, then its
                    // product with the BF16 sigmoid gate.
                    for (int ftt_shared_i = 0; ftt_shared_i < 4; ++ftt_shared_i) {
                        const float ftt_shared_glu = ftt::to_float(
                            ftt::to_bfloat16(ftt::silu(ftt_shared_gates[ftt_shared_i]) * ftt_shared_ups[ftt_shared_i]));
                        ftt_moe_shared_activated[ftt_shared_base + ftt_shared_i] =
                            ftt::to_float(ftt::to_bfloat16(ftt_shared_glu * ftt_moe_shared_scale));
                    }
                }
            }
        }
        ftt_moe_phase.busy(2);
        sync();
        ftt_moe_phase.mark(2);

        // Phase D: each selected expert's down GEMV, 4 rows per iteration.  The
        // slot's activated row (512 floats, 2 KB) is quantized once per slot --
        // every worker repeats that microsecond-scale prepare on its own
        // thread_local copy -- so the down dots ride the same int8 SDOT path as
        // Phase C instead of the raw fp32 unpack path that measured ~1.6x its
        // per-element cost, and the 4-row interleave then overlaps 4 independent
        // dot chains where the single-row loop exposed one serial chain per row.
        // The team still co-streams each slot's expert in turn: every worker
        // takes one adjacent slice of the same expert's hidden rows, one
        // contiguous stream per slot.  Partials stay slot-major, so the merge
        // below is unchanged; each worker's group slice is disjoint per slot, so
        // the per-slot worksharing loops are `nowait` and the single barrier
        // before the merge covers all slots.  Every worker reads each slot's
        // 2 KB activation row once per slot; Phase C's barrier already published
        // it.
        //
        // Dynamic form: top_k x (H / chunk_d) routed units plus H / chunk_d
        // shared units, slot-major, one fetch_add each.  A worker re-prepares the
        // activated row only when its claimed unit changes slot (units of one
        // slot are consecutive, so a worker sees each slot about once per call).
        if (ftt_moe_dynamic) {
            const ftt::dim_t ftt_moe_per_slot = Hidden / ftt_moe_chunk_d;
            const ftt::dim_t ftt_moe_routed_units = TopK * ftt_moe_per_slot;
            const ftt::dim_t ftt_moe_units = ftt_moe_routed_units + (Shared ? ftt_moe_per_slot : 0);
            ftt::dim_t ftt_moe_prepared_slot = -1;
            ftt::quantized::prepared_source<float> ftt_moe_down_prepared{};
            for (ftt::dim_t ftt_moe_unit = ftt_moe_next_d.value.fetch_add(1, std::memory_order_relaxed);
                 ftt_moe_unit < ftt_moe_units;
                 ftt_moe_unit = ftt_moe_next_d.value.fetch_add(1, std::memory_order_relaxed)) {
                const ftt::dim_t ftt_moe_slot = ftt_moe_unit / ftt_moe_per_slot;
                const ftt::dim_t ftt_moe_first = (ftt_moe_unit % ftt_moe_per_slot) * ftt_moe_chunk_d;
                if (ftt_moe_slot < TopK) {
                    if (ftt_moe_slot != ftt_moe_prepared_slot) {
                        ftt_moe_down_prepared =
                            ftt::quantized::prepare<DownEncoding>(ftt_moe_activated[ftt_moe_slot], Intermediate);
                        ftt_moe_prepared_slot = ftt_moe_slot;
                    }
                    const ftt::dim_t ftt_moe_expert = ftt_moe_slots[ftt_moe_slot];
                    const float ftt_moe_score = ftt_moe_scores[ftt_moe_slot];
                    FTT_NO_UNROLL
                    for (ftt::dim_t ftt_moe_h = ftt_moe_first; ftt_moe_h < ftt_moe_first + ftt_moe_chunk_d;
                         ftt_moe_h += 4) {
                        down(ftt_moe_down_prepared, ftt_moe_slot, ftt_moe_expert, ftt_moe_h, ftt_moe_score);
                    }
                } else if constexpr (Shared) {
                    if (ftt_moe_slot != ftt_moe_prepared_slot) {
                        ftt_moe_down_prepared =
                            ftt::quantized::prepare<SharedDownEncoding>(ftt_moe_shared_activated, SharedWidth);
                        ftt_moe_prepared_slot = ftt_moe_slot;
                    }
                    FTT_NO_UNROLL
                    for (ftt::dim_t ftt_shared_h = ftt_moe_first; ftt_shared_h < ftt_moe_first + ftt_moe_chunk_d;
                         ftt_shared_h += 4) {
                        ftt::quantized::prefetch_bytes(ftt_shared_down + ftt_shared_h * SharedDownBytes +
                                                       ftt::quantized::prefetch_distance());
                        float ftt_shared_downs[4];
                        ftt::quantized::dot_rows<SharedDownEncoding>(ftt_moe_down_prepared,
                                                                     ftt_shared_down + ftt_shared_h * SharedDownBytes,
                                                                     SharedDownBytes, SharedWidth, ftt_shared_downs);
                        for (int ftt_shared_i = 0; ftt_shared_i < 4; ++ftt_shared_i)
                            ftt_moe_shared_out[ftt_shared_h + ftt_shared_i] =
                                ftt::to_float(ftt::to_bfloat16(ftt_shared_downs[ftt_shared_i]));
                    }
                }
            }
        }
        if (ftt_moe_tailed) {
            // Tailed slot-local Phase D: the section barrier above published every
            // activated row (a tail row's writer may be another worker), so any
            // worker can prepare any slot. Units of one slot are consecutive, so a
            // worker re-quantizes the slot's 2 KB activated row only when its claim
            // moves to another slot, exactly as the dynamic form does.
            for (ftt::dim_t ftt_moe_slot = ftt_thread; ftt_moe_slot < TopK; ftt_moe_slot += ftt_threads) {
                const ftt::dim_t ftt_moe_expert = ftt_moe_slots[ftt_moe_slot];
                const float ftt_moe_score = ftt_moe_scores[ftt_moe_slot];
                const auto ftt_moe_slot_prepared =
                    ftt::quantized::prepare<DownEncoding>(ftt_moe_activated[ftt_moe_slot], Intermediate);
                FTT_NO_UNROLL
                for (ftt::dim_t ftt_moe_h = 0; ftt_moe_h < Hidden - ftt_moe_tail_d; ftt_moe_h += 4) {
                    down(ftt_moe_slot_prepared, ftt_moe_slot, ftt_moe_expert, ftt_moe_h, ftt_moe_score);
                }
            }
            ftt::dim_t ftt_moe_prepared_slot = -1;
            ftt::quantized::prepared_source<float> ftt_moe_down_prepared{};
            const ftt::dim_t ftt_moe_tail_d_units = TopK * (ftt_moe_tail_d / ftt_moe_chunk_d);
            for (ftt::dim_t ftt_moe_unit = ftt_moe_next_d.value.fetch_add(1, std::memory_order_relaxed);
                 ftt_moe_unit < ftt_moe_tail_d_units;
                 ftt_moe_unit = ftt_moe_next_d.value.fetch_add(1, std::memory_order_relaxed)) {
                const ftt::dim_t ftt_moe_tail_per_slot = ftt_moe_tail_d / ftt_moe_chunk_d;
                const ftt::dim_t ftt_moe_slot = ftt_moe_unit / ftt_moe_tail_per_slot;
                const ftt::dim_t ftt_moe_first =
                    (Hidden - ftt_moe_tail_d) + (ftt_moe_unit % ftt_moe_tail_per_slot) * ftt_moe_chunk_d;
                if (ftt_moe_slot != ftt_moe_prepared_slot) {
                    ftt_moe_down_prepared =
                        ftt::quantized::prepare<DownEncoding>(ftt_moe_activated[ftt_moe_slot], Intermediate);
                    ftt_moe_prepared_slot = ftt_moe_slot;
                }
                const ftt::dim_t ftt_moe_expert = ftt_moe_slots[ftt_moe_slot];
                const float ftt_moe_score = ftt_moe_scores[ftt_moe_slot];
                FTT_NO_UNROLL
                for (ftt::dim_t ftt_moe_h = ftt_moe_first; ftt_moe_h < ftt_moe_first + ftt_moe_chunk_d;
                     ftt_moe_h += 4) {
                    down(ftt_moe_down_prepared, ftt_moe_slot, ftt_moe_expert, ftt_moe_h, ftt_moe_score);
                }
            }
        }
        // (Untailed slot-local workers already produced their slots' partials in
        // Phase C; the tailed form computed them just above, behind the section
        // barrier that publishes the stolen C-tail rows.)
        for (ftt::dim_t ftt_moe_slot = 0; !ftt_moe_dynamic && !ftt_moe_slot_local && ftt_moe_slot < TopK;
             ++ftt_moe_slot) {
            const ftt::dim_t ftt_moe_expert = ftt_moe_slots[ftt_moe_slot];
            const float ftt_moe_score = ftt_moe_scores[ftt_moe_slot];
            const auto ftt_moe_slot_prepared =
                ftt::quantized::prepare<DownEncoding>(ftt_moe_activated[ftt_moe_slot], Intermediate);
#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
            for (dim_t local_hidden_group = 0; local_hidden_group < HiddenGroups; ++local_hidden_group) {
#else
            for (dim_t local_hidden_group = ftt_thread; local_hidden_group < HiddenGroups;
                 local_hidden_group += ftt_threads) {
#endif
                down(ftt_moe_slot_prepared, ftt_moe_slot, ftt_moe_expert, local_hidden_group * 4, ftt_moe_score);
            }
        }
        if constexpr (Shared) {
            // The shared expert's down projection as the last slot, rounded to BF16
            // as the unfused down projection published it (dynamic form: above).
            if (!ftt_moe_dynamic) {
                const auto ftt_shared_down_prepared =
                    ftt::quantized::prepare<SharedDownEncoding>(ftt_moe_shared_activated, SharedWidth);
#if defined(_OPENMP)
                static std::atomic<unsigned long long> local_shared_hidden_group_tail_word{0};
                static thread_local unsigned local_shared_hidden_group_tail_epoch = 0;
                balanced::cursor local_shared_hidden_group_cursor(HiddenGroups, ftt_thread, ftt_threads,
                                                                  local_shared_hidden_group_tail_word,
                                                                  local_shared_hidden_group_tail_epoch, -1);
                for (dim_t local_shared_hidden_group = local_shared_hidden_group_cursor.first();
                     local_shared_hidden_group < HiddenGroups;
                     local_shared_hidden_group = local_shared_hidden_group_cursor.next(local_shared_hidden_group)) {
#else
                for (dim_t local_shared_hidden_group = ftt_thread; local_shared_hidden_group < HiddenGroups;
                     local_shared_hidden_group += ftt_threads) {
#endif
                    ftt::quantized::prefetch_bytes(ftt_shared_down + local_shared_hidden_group * 4 * SharedDownBytes +
                                                   ftt::quantized::prefetch_distance());
                    float ftt_shared_downs[4];
                    ftt::quantized::dot_rows<SharedDownEncoding>(
                        ftt_shared_down_prepared, ftt_shared_down + local_shared_hidden_group * 4 * SharedDownBytes,
                        SharedDownBytes, SharedWidth, ftt_shared_downs);
                    for (int ftt_shared_i = 0; ftt_shared_i < 4; ++ftt_shared_i)
                        ftt_moe_shared_out[local_shared_hidden_group * 4 + ftt_shared_i] =
                            ftt::to_float(ftt::to_bfloat16(ftt_shared_downs[ftt_shared_i]));
                }
            }
        }
        ftt_moe_phase.busy(3);
        sync();
        ftt_moe_phase.mark(3);
        for (dim_t local_hidden = ftt_thread; local_hidden < Hidden; local_hidden += ftt_threads) {
            float ftt_moe_output = 0.0f;
            for (ftt::dim_t ftt_moe_slot = 0; ftt_moe_slot < TopK; ++ftt_moe_slot) {
                ftt_moe_output += ftt_moe_partial[ftt_moe_slot][local_hidden];
            }
            if constexpr (Shared) {
                // routed (BF16) + shared (BF16), rounded once more: the unfused add.
                ftt_moe_output = ftt::to_float(ftt::to_bfloat16(ftt_moe_output)) + ftt_moe_shared_out[local_hidden];
            }
            store(ftt_result, local_hidden, ftt_moe_output);
        }
        ftt_moe_phase.busy(4);
        ftt_moe_phase.mark(4);
        ftt_moe_phase.finish();
    } // token rows
}
} // namespace ftt::kernels
