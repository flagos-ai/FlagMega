// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/gdn_ops.h>
#include <ftt/phase_profile.h>

#include <chrono>
#include <cstdlib>
#include <type_traits>

namespace ftt::kernels {

enum class recurrent_gate { sigmoid, accurate_silu, silu };

template <dim_t Tokens, dim_t ValueHeads, dim_t KeyHeads, dim_t ValueDim, dim_t KeyDim, dim_t Repeats, bool TiledHeads,
          bool HeadOwned, bool RoundQK, bool RoundCore, bool RoundBeta, bool NormAdd, bool AccurateGate,
          recurrent_gate OutputGate, class State, class Scratch, class ALog, class Bias, class Norm, class Query,
          class Projection, class WeightB, class WeightA, class Global, class Active, class Gate, class Store,
          class Site, class Sync>
void worker_gdn(dim_t ftt_thread, dim_t ftt_threads, dim_t local_capacity, State *ftt_gdn_state,
                Scratch *ftt_gdn_scratch, const ALog *ftt_gdn_a_log, const Bias *ftt_gdn_dt_bias,
                const Norm *ftt_gdn_norm_weight, float qk_epsilon, float query_scale, float epsilon, Query qkv_at,
                Projection projection_at, WeightB b_weight, WeightA a_weight, Global global_at, Active active,
                Gate gate_at, Store store, Site site_name, Sync sync) {
    const auto beta_from = [](float projection) {
        const float beta = ftt::sigmoid(projection);
        if constexpr (RoundBeta) return ftt::to_float(ftt::to_bfloat16(beta));
        return beta;
    };
    const auto decay_from = [&](dim_t head, float projection) {
        const float input = projection + ftt::to_float(ftt_gdn_dt_bias[head]);
        const float log = ftt::to_float(ftt_gdn_a_log[head]);
        if constexpr (AccurateGate) {
            const float softplus = input > 20.0f ? input : ::log1pf(::expf(input));
            return ::expf(-::expf(log) * softplus);
        } else {
            const float softplus = input > 20.0f ? input : ftt::log(1.0f + ftt::exp(input));
            return ftt::exp(-ftt::exp(log) * softplus);
        }
    };
    const auto qk_norm = [qk_epsilon](float square_sum) {
        if constexpr (NormAdd) return ::sqrtf(square_sum + qk_epsilon);
        return ftt::max(::sqrtf(square_sum), qk_epsilon);
    };
    const auto activate = [](float gate) {
        if constexpr (OutputGate == recurrent_gate::sigmoid) return ftt::sigmoid(gate);
        if constexpr (OutputGate == recurrent_gate::accurate_silu) return gate / (1.0f + ::expf(-gate));
        return ftt::silu(gate);
    };
    ftt::dim_t cached_head = -1;
    float beta = 0.0f;
    float decay = 0.0f;
    float query_norm_inv = 0.0f;
    float key_norm_inv = 0.0f;
    ftt::dim_t cached_norm_head = -1;
    float cached_inverse_rms = 0.0f;
    static constexpr const char *phase_names[] = {"gdn_core", "gdn_norm"};
    static double phase_seconds[2]{};
    static phase_profile::Series series{site_name(), phase_names, phase_seconds, 2, nullptr};
    static const bool registered = (phase_profile::register_series(&series), true);
    (void)registered;
    const bool profile_on = ftt_thread == 0 && phase_profile::enabled();
    auto last = profile_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto mark = [&](int phase) {
        if (!profile_on) return;
        const auto now = std::chrono::steady_clock::now();
        phase_seconds[phase] += std::chrono::duration<double>(now - last).count();
        last = now;
    };
    if constexpr (HeadOwned) {
        // Multi-token, head-owned: a value head's state rows, its core values and its norm belong to one worker, so
        // that worker walks the tokens in order with no team barrier. Every value's arithmetic is the per-token form
        // below; only which worker computes it changes. FTT_GDN_HEAD_OWNED=0 keeps the barrier form (comparison runs).
        static const bool ftt_gdn_head_owned = [] {
            const char *value = std::getenv("FTT_GDN_HEAD_OWNED");
            return value == nullptr || value[0] != '0';
        }();
        if (ftt_gdn_head_owned) {
            // Row-block streaming: a head's per-token gates first, then 8 state rows at a time carried through every
            // token (the rows stay in L1 instead of the whole 128 x 128 state passing through the cache once per
            // token), then the per-token norm. Each value's operations and order are the token-major form's: results
            // are bit-identical.
            using ftt_core_t = std::remove_cv_t<std::remove_reference_t<decltype(ftt_gdn_scratch[0])>>;
            static thread_local float ftt_t_beta[Tokens], ftt_t_decay[Tokens];
            static thread_local float ftt_t_qinv[Tokens], ftt_t_kinv[Tokens];
            static thread_local ftt_core_t ftt_t_core[Tokens][ValueDim];
            static thread_local float ftt_t_kk[Tokens][KeyDim];
            static thread_local float ftt_t_qq[Tokens][KeyDim];
            using ftt_state_t = std::remove_cv_t<std::remove_reference_t<decltype(ftt_gdn_state[0])>>;
            constexpr bool ftt_fast_rows = std::is_same_v<ftt_state_t, float>;
            constexpr ftt::dim_t ftt_row_block = 8;
            for (ftt::dim_t ftt_head = ftt_thread; ftt_head < ValueHeads; ftt_head += ftt_threads) {
                ftt::dim_t ftt_value_head = -1, ftt_key_head = -1;
                {
                    const ftt::dim_t local_values = ftt_head * ValueDim;
                    const ftt::dim_t global_value = global_at(local_values);
                    ftt_value_head = global_value / ValueDim;
                    ftt_key_head = (TiledHeads ? ftt_value_head % KeyHeads : ftt_value_head / Repeats);
                }
                for (ftt::dim_t gdn_token = 0; gdn_token < Tokens; ++gdn_token) {
                    auto *const ftt_gdn_qkv = qkv_at(gdn_token);
                    auto *const ftt_gdn_projection_input = projection_at(gdn_token);
                    const ftt::dim_t value_head = ftt_value_head;
                    const ftt::dim_t key_head = ftt_key_head;
                    const float b_projection = b_weight(value_head, ftt_gdn_projection_input);
                    const float a_projection = a_weight(value_head, ftt_gdn_projection_input);
                    const float ftt_beta = beta_from(b_projection);
                    const float ftt_decay = decay_from(value_head, a_projection);
                    const ftt::dim_t norm_base = key_head * KeyDim;
                    const float query_square_sum = ftt::gdn::sum_squares(ftt_gdn_qkv + norm_base, KeyDim);
                    const float key_square_sum =
                        ftt::gdn::sum_squares(ftt_gdn_qkv + KeyHeads * KeyDim + norm_base, KeyDim);
                    const float query_norm = qk_norm(query_square_sum);
                    const float key_norm = qk_norm(key_square_sum);
                    ftt_t_beta[gdn_token] = ftt_beta;
                    ftt_t_decay[gdn_token] = ftt_decay;
                    ftt_t_qinv[gdn_token] = 1.0f / query_norm;
                    ftt_t_kinv[gdn_token] = 1.0f / key_norm;
                    // the token's scaled key and query (the lane values the recall and update passes form)
                    ftt::gdn::scaled_key<RoundQK>(ftt_gdn_qkv + KeyHeads * KeyDim + norm_base, KeyDim,
                                                  ftt_t_kinv[gdn_token], ftt_t_kk[gdn_token]);
                    ftt::gdn::scaled_query<RoundQK>(ftt_gdn_qkv + norm_base, KeyDim, ftt_t_qinv[gdn_token], query_scale,
                                                    ftt_t_qq[gdn_token]);
                }
                const ftt::dim_t query_base = ftt_key_head * KeyDim;
                const ftt::dim_t key_base = KeyHeads * KeyDim + query_base;
                for (ftt::dim_t ftt_r0 = 0; ftt_r0 < ValueDim; ftt_r0 += ftt_row_block) {
                    for (ftt::dim_t gdn_token = 0; gdn_token < Tokens; ++gdn_token) {
                        auto *const ftt_gdn_qkv = qkv_at(gdn_token);
                        const float decay = ftt_t_decay[gdn_token];
                        const float key_norm_inv = ftt_t_kinv[gdn_token];
                        const float query_norm_inv = ftt_t_qinv[gdn_token];
                        const float beta = ftt_t_beta[gdn_token];
                        if constexpr (ftt_fast_rows) {
                            // 4 rows at a time over the token's scaled key / query (same operations as the per-row
                            // passes)
                            bool ftt_all = true;
                            for (ftt::dim_t ftt_j = ftt_r0; ftt_j < ftt_r0 + ftt_row_block; ++ftt_j) {
                                const ftt::dim_t local_values = ftt_head * ValueDim + ftt_j;
                                ftt_all = ftt_all && active(local_values);
                            }
                            if (ftt_all) {
                                for (ftt::dim_t ftt_j0 = ftt_r0; ftt_j0 < ftt_r0 + ftt_row_block; ftt_j0 += 4) {
                                    float *ftt_rows[4];
                                    float ftt_target[4];
                                    for (int ftt_i = 0; ftt_i < 4; ++ftt_i) {
                                        const ftt::dim_t local_values = ftt_head * ValueDim + ftt_j0 + ftt_i;
                                        const ftt::dim_t global_value = global_at(local_values);
                                        ftt_rows[ftt_i] =
                                            reinterpret_cast<float *>(ftt_gdn_state) + global_value * KeyDim;
                                        ftt_target[ftt_i] =
                                            ftt::to_float(ftt_gdn_qkv[2 * KeyHeads * KeyDim + global_value]);
                                    }
                                    float ftt_recalled[4], ftt_delta[4], ftt_cores[4];
                                    ftt::gdn::recalled_rows<4>(ftt_rows, ftt_t_kk[gdn_token], KeyDim, decay,
                                                               ftt_recalled);
                                    for (int ftt_i = 0; ftt_i < 4; ++ftt_i)
                                        ftt_delta[ftt_i] = (ftt_target[ftt_i] - ftt_recalled[ftt_i]) * beta;
                                    ftt::gdn::update_rows<4>(ftt_rows, ftt_t_kk[gdn_token], ftt_t_qq[gdn_token], KeyDim,
                                                             decay, ftt_delta, ftt_cores);
                                    for (int ftt_i = 0; ftt_i < 4; ++ftt_i) {
                                        float core = ftt_cores[ftt_i];
                                        if constexpr (RoundCore) core = ftt::to_float(ftt::to_bfloat16(core));
                                        ftt_t_core[gdn_token][(ftt_head * ValueDim + ftt_j0 + ftt_i) % ValueDim] =
                                            ftt::store_as(ftt_gdn_scratch, core);
                                    }
                                }
                                continue;
                            }
                        }
                        for (ftt::dim_t ftt_j = ftt_r0; ftt_j < ftt_r0 + ftt_row_block; ++ftt_j) {
                            const ftt::dim_t local_values = ftt_head * ValueDim + ftt_j;
                            if (!active(local_values)) continue;
                            const ftt::dim_t global_value = global_at(local_values);
                            const ftt::dim_t state_base = global_value * KeyDim;
                            const float recalled = ftt::gdn::recalled_dot<RoundQK>(
                                ftt_gdn_state + state_base, ftt_gdn_qkv + key_base, KeyDim, decay, key_norm_inv);
                            const float target = ftt::to_float(ftt_gdn_qkv[2 * KeyHeads * KeyDim + global_value]);
                            const float delta = (target - recalled) * beta;
                            float core = ftt::gdn::update_core<RoundQK, RoundQK>(
                                ftt_gdn_state + state_base, ftt_gdn_qkv + key_base, ftt_gdn_qkv + query_base, KeyDim,
                                decay, key_norm_inv, delta, query_norm_inv, query_scale);
                            if constexpr (RoundCore) core = ftt::to_float(ftt::to_bfloat16(core));
                            ftt_t_core[gdn_token][global_value % ValueDim] = ftt::store_as(ftt_gdn_scratch, core);
                        }
                    }
                }
                for (ftt::dim_t gdn_token = 0; gdn_token < Tokens; ++gdn_token) {
                    const float square_sum = ftt::gdn::sum_squares(&ftt_t_core[gdn_token][0], ValueDim);
                    const float inverse_rms = ftt::rsqrt(square_sum / float(ValueDim) + epsilon);
                    for (ftt::dim_t ftt_j = 0; ftt_j < ValueDim; ++ftt_j) {
                        const ftt::dim_t local_values = ftt_head * ValueDim + ftt_j;
                        if (!active(local_values)) continue;
                        const ftt::dim_t global_value = global_at(local_values);
                        const float gate = ftt::to_float(gate_at(gdn_token, local_values, global_value));
                        const float activation = activate(gate);
                        const float output = ((ftt::to_float(ftt_t_core[gdn_token][ftt_j]) * inverse_rms) *
                                              ftt::to_float(ftt_gdn_norm_weight[global_value % ValueDim])) *
                                             activation;
                        store(gdn_token, local_values, global_value, output);
                    }
                }
            }
            sync();
            mark(0);
            mark(1);
            return;
        }
    }
    // Token rows in order: the state carries from one token to the next (a prefill chunk computes what its tokens'
    // decode steps compute). The scratch row is reused per token, so a barrier closes each token's norm phase.
    for (ftt::dim_t gdn_token = 0; gdn_token < Tokens; ++gdn_token) {
        auto *const ftt_gdn_qkv = qkv_at(gdn_token);
        auto *const ftt_gdn_projection_input = projection_at(gdn_token);
        cached_head = -1;
        cached_norm_head = -1;
        for (dim_t local_values = ftt_thread; local_values < local_capacity; local_values += ftt_threads) {
            if (!active(local_values)) continue;
            const ftt::dim_t global_value = global_at(local_values);
            const ftt::dim_t value_head = global_value / ValueDim;
            const ftt::dim_t key_head = (TiledHeads ? value_head % KeyHeads : value_head / Repeats);
            if (value_head != cached_head) {
                const float b_projection = b_weight(value_head, ftt_gdn_projection_input);
                const float a_projection = a_weight(value_head, ftt_gdn_projection_input);
                beta = beta_from(b_projection);
                decay = decay_from(value_head, a_projection);
                // Both qk norms belong to the key head, so the head-gate block is
                // the hoist point: the old form recomputed them per value element
                // (256x redundant). The reciprocal form feeds the lane helpers.
                const ftt::dim_t norm_base = key_head * KeyDim;
                const float query_square_sum = ftt::gdn::sum_squares(ftt_gdn_qkv + norm_base, KeyDim);
                const float key_square_sum = ftt::gdn::sum_squares(ftt_gdn_qkv + KeyHeads * KeyDim + norm_base, KeyDim);
                const float query_norm = qk_norm(query_square_sum);
                const float key_norm = qk_norm(key_square_sum);
                query_norm_inv = 1.0f / query_norm;
                key_norm_inv = 1.0f / key_norm;
                cached_head = value_head;
            }
            const ftt::dim_t query_base = key_head * KeyDim;
            const ftt::dim_t key_base = KeyHeads * KeyDim + query_base;
            // Canonical packed state [head,value,key/4,4] is a contiguous key
            // row. The input pointer already selects the state layer.
            const ftt::dim_t state_base = global_value * KeyDim;
            const float recalled = ftt::gdn::recalled_dot<RoundQK>(ftt_gdn_state + state_base, ftt_gdn_qkv + key_base,
                                                                   KeyDim, decay, key_norm_inv);
            const float target = ftt::to_float(ftt_gdn_qkv[2 * KeyHeads * KeyDim + global_value]);
            const float delta = (target - recalled) * beta;
            float core = ftt::gdn::update_core<RoundQK, RoundQK>(ftt_gdn_state + state_base, ftt_gdn_qkv + key_base,
                                                                 ftt_gdn_qkv + query_base, KeyDim, decay, key_norm_inv,
                                                                 delta, query_norm_inv, query_scale);
            if constexpr (RoundCore) core = ftt::to_float(ftt::to_bfloat16(core));
            ftt_gdn_scratch[global_value] = ftt::store_as(ftt_gdn_scratch, core);
        }
        sync();
        mark(0);

        for (dim_t local_values = ftt_thread; local_values < local_capacity; local_values += ftt_threads) {
            if (!active(local_values)) continue;
            const ftt::dim_t global_value = global_at(local_values);
            const ftt::dim_t head = global_value / ValueDim;
            if (head != cached_norm_head) {
                // Every value element of one head shares the inverse RMS; the old
                // form recomputed the 128-wide square sum per element.
                const float square_sum = ftt::gdn::sum_squares(ftt_gdn_scratch + head * ValueDim, ValueDim);
                cached_inverse_rms = ftt::rsqrt(square_sum / float(ValueDim) + epsilon);
                cached_norm_head = head;
            }
            const float gate = ftt::to_float(gate_at(gdn_token, local_values, global_value));
            const float activation = activate(gate);
            const float output = ((ftt::to_float(ftt_gdn_scratch[global_value]) * cached_inverse_rms) *
                                  ftt::to_float(ftt_gdn_norm_weight[global_value % ValueDim])) *
                                 activation;
            store(gdn_token, local_values, global_value, output);
        }
        if (gdn_token + 1 < Tokens) {
            sync();
        }
    } // token rows
    mark(1);
}
} // namespace ftt::kernels
