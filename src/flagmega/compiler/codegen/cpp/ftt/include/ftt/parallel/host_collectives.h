/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "host_workgroup.h"

namespace ftt::arch {
namespace cpu_detail {
// Ticket + wake-or-wait half of a lane-group rendezvous, shared by the
// scalar and vector exchange forms.  The caller has written its scratch
// slots and fenced them before calling.
template <int Width>
inline void group_exchange_rendezvous() {
    if (launch_failed()) {
        return;
    }
    const int linear = cpu_linear;
    std::atomic<unsigned> &arrivals =
        group_exchange_pool<Width>::arrivals[linear / Width];
    const bool gating = gate_wakes();
    const unsigned ticket = arrivals.fetch_add(
        1, gating ? std::memory_order_seq_cst : std::memory_order_acq_rel);
    if (ticket % static_cast<unsigned>(Width)
        == static_cast<unsigned>(Width) - 1u) {
        // Only the round-completing ticket wakes; the waiters park on the
        // counter word itself, so one wake releases the whole group.  With
        // gating on, the wake is skipped when no waiter has published
        // itself yet.
        if (!gating
            || group_exchange_pool<Width>::waiters[linear / Width].load(
                   std::memory_order_seq_cst)
                != 0u) {
            wake_word(&arrivals);
        }
        if (barrier_stats_enabled()) {
            barrier_stat_w_rounds[__builtin_ctz(
                static_cast<unsigned>(Width))]
                .fetch_add(1, std::memory_order_relaxed);
        }
    } else {
        if (barrier_stats_enabled()) {
            barrier_stat_w_waits[__builtin_ctz(
                static_cast<unsigned>(Width))]
                .fetch_add(1, std::memory_order_relaxed);
        }
        const unsigned round =
            ticket / static_cast<unsigned>(Width);
        const unsigned target = (round + 1u) * static_cast<unsigned>(Width);
        std::atomic<unsigned> &waiters =
            group_exchange_pool<Width>::waiters[linear / Width];
        const std::memory_order check =
            gating ? std::memory_order_seq_cst : std::memory_order_acquire;
        auto ftt_wait_start = clock_now();
        // Publish before the first predicate check: paired with the
        // completer's post-flip check this guarantees one side sees the
        // other, so a parked waiter is never left for the futex timeout.
        if (gating) {
            waiters.fetch_add(1, std::memory_order_seq_cst);
        }
        bool spun = false;
        while (arrivals.load(check) < target && !launch_failed()) {
            if (!spun) {
                spun = true;
                if (park_spin_us() > 0) {
                    const auto deadline =
                        ftt_wait_start
                        + std::chrono::microseconds(park_spin_us());
                    while (arrivals.load(std::memory_order_acquire) < target) {
                        if (clock_now() >= deadline) {
                            break;
                        }
                        cpu_pause();
                    }
                    continue;
                }
            }
            park_word(&arrivals, arrivals.load(check), 0);
            if (clock_seconds(ftt_wait_start) > CPU_BARRIER_STUCK_SECONDS) {
                if (!cpu_stuck_reported) {
                    cpu_stuck_reported = true;
                    std::fprintf(stderr,
                                 "[ftt-cpu] STUCK group thread=%d width=%d "
                                 "seq=%u arrivals=%u round=%u\n",
                                 linear, Width, cpu_prim_seq,
                                 arrivals.load(std::memory_order_acquire),
                                 round);
                }
                abort_launch(-3);
                wake_word(&arrivals);
                break;
            }
        }
        if (gating) {
            waiters.fetch_sub(1, std::memory_order_seq_cst);
        }
        barrier_stat_wait(0, ftt_wait_start);
        if (barrier_stats_enabled()) {
            barrier_stat_w_ns[__builtin_ctz(
                static_cast<unsigned>(Width))]
                .fetch_add(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        clock_now() - ftt_wait_start)
                        .count(),
                    std::memory_order_relaxed);
        }
    }
    spin_reset();
}

// Round this lane is entering, derived from the monotonic counter before the
// arrival.  A round can only complete with this lane's own arrival, so the
// loaded round can never run ahead of the lane's true round: every earlier
// round required this lane, and the lane arrives exactly once per round.
template <int Width>
inline unsigned group_arrive(float value) {
    const int linear = cpu_linear;
    std::atomic<unsigned> &arrivals =
        group_exchange_pool<Width>::arrivals[linear / Width];
    ++cpu_prim_seq;
    const unsigned round =
        arrivals.load(std::memory_order_acquire) / static_cast<unsigned>(Width);
    group_scratch_pool<Width>::slots[round & 1u][linear] = value;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    group_exchange_rendezvous<Width>();
    return round;
}

// Vector exchange: one rendezvous carries V values per lane, laid out as
// [linear * V + i].  Each of the V lanes-wide sums is elementwise over the
// same fixed member order as the scalar form, so a V-batched caller gets
// bitwise-identical sums to V scalar rounds while paying one rendezvous.
template <int Width, int V>
inline unsigned group_arrive_v(const float *values) {
    const int linear = cpu_linear;
    std::atomic<unsigned> &arrivals =
        group_exchange_pool<Width>::arrivals[linear / Width];
    ++cpu_prim_seq;
    const unsigned round =
        arrivals.load(std::memory_order_acquire) / static_cast<unsigned>(Width);
    float *const slots =
        group_scratch_pool<Width>::slots[round & 1u] + linear * V;
    FTT_UNROLL
    for (int i = 0; i < V; ++i) {
        slots[i] = values[i];
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    group_exchange_rendezvous<Width>();
    return round;
}

inline unsigned warp_arrive(float value) {
    return group_arrive<cpu_aarch64::warp_size>(value);
}

} // namespace cpu_detail

// Whole-block rendezvous with a full memory fence.  A host process is
// cache-coherent, so the fence half is free.  Requires every thread of the
// emulated block to arrive, exactly as `__syncthreads` does.  Same
// monotonic-ticket protocol as `warp_arrive`: the counter never resets, the
// round-completing ticket wakes the waiters parked on the counter word.
FTT_DEVICE_INLINE void cta_sync() {
    if (cpu_block_threads <= 1 || cpu_detail::launch_failed()) {
        return;
    }
    cpu_detail::exchange_state &state =
        cpu_detail::block_state[cpu_block_id];
    const unsigned participants = static_cast<unsigned>(cpu_block_threads);
    ++cpu_detail::cpu_prim_seq;
    const unsigned round =
        state.arrivals.load(std::memory_order_acquire) / participants;
    const bool gating = cpu_detail::gate_wakes();
    const unsigned ticket = state.arrivals.fetch_add(
        1, gating ? std::memory_order_seq_cst : std::memory_order_acq_rel);
    if (ticket % participants == participants - 1u) {
        if (!gating
            || state.waiters.load(std::memory_order_seq_cst) != 0u) {
            cpu_detail::wake_word(&state.arrivals, 1);
        }
    } else {
        const unsigned target = (round + 1u) * participants;
        const std::memory_order check =
            gating ? std::memory_order_seq_cst : std::memory_order_acquire;
        auto ftt_wait_start = cpu_detail::clock_now();
        // Same publish/check pairing as the group rendezvous above.
        if (gating) {
            state.waiters.fetch_add(1, std::memory_order_seq_cst);
        }
        bool spun = false;
        while (state.arrivals.load(check) < target && !cpu_detail::launch_failed()) {
            if (!spun) {
                spun = true;
                if (cpu_detail::park_spin_us() > 0) {
                    const auto deadline =
                        ftt_wait_start
                        + std::chrono::microseconds(
                            cpu_detail::park_spin_us());
                    while (state.arrivals.load(std::memory_order_acquire)
                           < target) {
                        if (cpu_detail::clock_now() >= deadline) {
                            break;
                        }
                        cpu_detail::cpu_pause();
                    }
                    continue;
                }
            }
            cpu_detail::park_word(
                &state.arrivals, state.arrivals.load(check), 1);
            if (cpu_detail::clock_seconds(ftt_wait_start)
                > CPU_BARRIER_STUCK_SECONDS) {
                if (!cpu_detail::cpu_stuck_reported) {
                    cpu_detail::cpu_stuck_reported = true;
                    std::fprintf(stderr,
                                 "[ftt-cpu] STUCK cta thread=%d seq=%u "
                                 "arrivals=%u expected=%u round=%u\n",
                                 cpu_thread_id, cpu_detail::cpu_prim_seq,
                                 state.arrivals.load(std::memory_order_acquire),
                                 participants, round);
                }
                cpu_detail::abort_launch(-3);
                cpu_detail::wake_word(&state.arrivals, 1);
                break;
            }
        }
        if (gating) {
            state.waiters.fetch_sub(1, std::memory_order_seq_cst);
        }
        cpu_detail::barrier_stat_wait(1, ftt_wait_start);
    }
    cpu_detail::spin_reset();
}

// The ALU-form CTA rendezvous: same emulation, the fence distinction does
// not exist on a coherent host.
FTT_DEVICE_INLINE void cta_sync_alu() { cta_sync(); }

// Warp-scope convergence.  Emulated as the per-warp rendezvous below; a
// single warp clears it without the rest of the block.
FTT_DEVICE_INLINE void warp_sync();

FTT_DEVICE_INLINE void release_fence() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

FTT_DEVICE_INLINE void warp_sync() {
    (void)cpu_detail::warp_arrive(0.0f);
}

// Read one lane's exchanged value.  `src_lane` is the absolute lane index
// within this thread's warp, matching `__shfl_sync`'s source-lane operand.
// The warp occupies a contiguous linear range of the team, so the source
// slot is the warp's linear base plus the lane.
FTT_DEVICE_INLINE float shuffle(float value, int src_lane) {
    const int linear = cpu_linear;
    const unsigned phase = cpu_detail::warp_arrive(value);
    const int warp_base = linear - linear % cpu_aarch64::warp_size;
    const float *slots =
        cpu_detail::group_scratch_pool<cpu_aarch64::warp_size>::slots[phase & 1u];
    return slots[warp_base + src_lane];
}

// Sum across a contiguous group of `Width` lanes within one warp; every lane
// in the group receives the group's total.  `Width` must be a power of two
// no larger than the warp, so an aligned group never spans two warps.  The
// rendezvous is scoped to exactly the `Width` group lanes, matching the
// masked-shuffle contract of the hardware original: lanes outside the group
// are not required to reach this site.
template <int Width>
FTT_DEVICE_INLINE float lane_group_reduce_sum(float value) {
    static_assert(Width > 0 && (Width & (Width - 1)) == 0,
                  "Lane-group width must be a power of two.");
    static_assert(Width <= cpu_aarch64::warp_size,
                  "A lane group cannot span more than one warp.");
    if constexpr (Width == 1) {
        return value;
    } else {
        const int linear = cpu_linear;
        const unsigned round = cpu_detail::group_arrive<Width>(value);
        // block_threads is a whole number of warps, so a lane group aligned
        // in the block's warp is aligned in the team too.
        const int group_base = linear - linear % Width;
        const float *slots = cpu_detail::group_scratch_pool<Width>::slots[round & 1u];
        float sum = 0.0f;
        for (int index = 0; index < Width; ++index)
            sum += slots[group_base + index];
        return sum;
    }
}

FTT_DEVICE_INLINE float warp_reduce_sum(float value) {
    return lane_group_reduce_sum<cpu_aarch64::warp_size>(value);
}

// Vector form of `lane_group_reduce_sum`: one rendezvous carries `V` values
// per lane and every lane receives all `V` group totals in place.  The i-th
// sum folds the same `Width` member slots in the same order as `V` scalar
// rounds would, so batching outputs through this primitive is
// bitwise-identical to the scalar walk.  `V` must not exceed the scratch
// pool's per-lane slot count (8).
template <int Width, int V>
FTT_DEVICE_INLINE void lane_group_reduce_sum_v(float (&values)[V]) {
    static_assert(Width > 0 && (Width & (Width - 1)) == 0,
                  "Lane-group width must be a power of two.");
    static_assert(Width <= cpu_aarch64::warp_size,
                  "A lane group cannot span more than one warp.");
    static_assert(V > 0 && V <= 8,
                  "Vector exchange carries at most 8 values per lane.");
    if constexpr (Width == 1) {
        return;
    } else {
        const int linear = cpu_linear;
        const unsigned round = cpu_detail::group_arrive_v<Width, V>(values);
        const int group_base = linear - linear % Width;
        const float *slots =
            cpu_detail::group_scratch_pool<Width>::slots[round & 1u];
        FTT_UNROLL
        for (int i = 0; i < V; ++i) {
            float sum = 0.0f;
            FTT_UNROLL
            for (int member = 0; member < Width; ++member)
                sum += slots[(group_base + member) * V + i];
            values[i] = sum;
        }
    }
}

// Host-only replacement for the metadata tail stores in
// qkv_rope_with_cache / update_paged_attention_kv_cache: the store is parked
// and published at the next grid barrier's completion (see cpu_detail above).
template <class T>
FTT_DEVICE_INLINE void cpu_deferred_store_index(T *target, int index,
                                                long long value) {
    cpu_detail::push_deferred_index_store(target + index, value);
}

FTT_DEVICE_INLINE float warp_reduce_max(float value) {
    const int linear = cpu_linear;
    const unsigned phase = cpu_detail::warp_arrive(value);
    const int group_base = linear - linear % cpu_aarch64::warp_size;
    const float *slots =
        cpu_detail::group_scratch_pool<cpu_aarch64::warp_size>::slots[phase & 1u];
    float result = slots[group_base];
    for (int index = 1; index < cpu_aarch64::warp_size; ++index) {
        const float other = slots[group_base + index];
        result = result > other ? result : other;
    }
    return result;
}

// Position of this CTA along one axis of the launch's logical block mesh.
// Same row-major decomposition of the block index as the device arches.
template <int Axis, class... Extents>
FTT_DEVICE_INLINE dim_t mesh_shard_id(Extents... extents) {
    constexpr int rank = sizeof...(Extents);
    static_assert(Axis >= 0 && Axis < rank, "Mesh axis is outside the mesh rank.");
    const dim_t sizes[rank] = {static_cast<dim_t>(extents)...};
    dim_t stride = 1;
    for (int axis = Axis + 1; axis < rank; ++axis)
        stride *= sizes[axis];
    return (static_cast<dim_t>(block_id()) / stride) % sizes[Axis];
}

// Completion is published only after deferred writes are visible to every participant.
FTT_DEVICE_INLINE void grid_barrier(unsigned int *counter, int blocks,
                                    unsigned int completion_slot = 0) {
    static_assert(std::atomic_ref<unsigned int>::is_always_lock_free);
    if (blocks <= 0 || completion_slot >= CPU_MAX_TEAM_THREADS
        || cpu_detail::launch_failed()) {
        if (blocks <= 0 || completion_slot >= CPU_MAX_TEAM_THREADS) {
            cpu_detail::abort_launch(-2);
        }
        return;
    }
    cta_sync();
    if (cpu_detail::launch_failed()) {
        return;
    }
    if (thread_id() == 0) {
        std::atomic_ref<unsigned int> arrivals(*counter);
        std::atomic<unsigned int> &completion =
            cpu_detail::grid_completions[completion_slot];
        release_fence();
        const unsigned int ticket = arrivals.fetch_add(1, std::memory_order_acq_rel);
        const unsigned int generation = ticket / static_cast<unsigned int>(blocks);
        if (ticket % static_cast<unsigned int>(blocks)
            == static_cast<unsigned int>(blocks) - 1u) {
            cpu_detail::flush_deferred_stores();
            cpu_detail::snapshot_workspace(blocks);
            release_fence();
            completion.store(generation + 1u, std::memory_order_release);
            cpu_detail::wake_word(counter, 2);
        }
        const auto ftt_grid_wait_start = cpu_detail::clock_now();
        while (completion.load(std::memory_order_acquire) <= generation
               && !cpu_detail::launch_failed()) {
            cpu_detail::park_word(counter, arrivals.load(std::memory_order_relaxed), 2);
            if (cpu_detail::clock_seconds(ftt_grid_wait_start)
                > CPU_BARRIER_STUCK_SECONDS) {
                std::fprintf(stderr,
                             "[ftt-cpu] STUCK grid_barrier block=%d "
                             "arrivals=%u blocks=%d generation=%u\\n",
                             cpu_block_id, arrivals.load(std::memory_order_relaxed),
                             blocks, generation);
                cpu_detail::abort_launch(-3);
                cpu_detail::wake_word(counter, 2);
                break;
            }
        }
        cpu_detail::barrier_stat_wait(2, ftt_grid_wait_start);
        cpu_detail::spin_reset();
    }
    cta_sync();
}

} // namespace ftt::arch
