/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "dma.h"

namespace ftt::memory {
template <size_t Stages, class Tile> class double_buffer_pipeline {
    static_assert(Stages > 0, "A pipeline needs at least one stage");

  public:
    FTT_HOST_DEVICE constexpr double_buffer_pipeline() noexcept = default;
    FTT_HOST_DEVICE constexpr explicit double_buffer_pipeline(array<Tile, Stages> buffers) noexcept : tiles_(buffers) {}

    // Prefetch enqueues into the supplied channel. Consume runs only after its
    // ticket completes and must finish reading before the stage can be reused.
    template <class Channel, class Prefetch, class Consume>
    FTT_HOST_DEVICE void run(size_t count, Channel &channel, Prefetch &&prefetch, Consume &&consume) {
        array<typename Channel::ticket_type, Stages> tickets{};
        const size_t initially_ready = count < Stages ? count : Stages;
        for (size_t i = 0; i < initially_ready; ++i) {
            prefetch(channel, tiles_[i], i);
            tickets[i] = channel.commit();
        }
        for (size_t i = 0; i < count; ++i) {
            const size_t stage = i % Stages;
            channel.wait(tickets[stage]);
            consume(tiles_[stage], i);
            if (count - i > Stages) {
                prefetch(channel, tiles_[stage], i + Stages);
                tickets[stage] = channel.commit();
            }
        }
    }

  private:
    array<Tile, Stages> tiles_{};
};
} // namespace ftt::memory
