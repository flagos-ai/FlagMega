/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../std_containers.h"

namespace ftt::quant {
struct row_major_layout {
    FTT_HOST_DEVICE static constexpr size_t block_index(size_t row, size_t block, size_t blocks) noexcept {
        return row * blocks + block;
    }
    FTT_HOST_DEVICE static constexpr size_t block_count(size_t rows, size_t blocks) noexcept {
        return rows * blocks;
    }
};

// Panels are padded to M0*N0 rows and K0 encoded blocks. Interleave
// consecutive rows within each panel, keeping each encoded block intact.
template <size_t M0, size_t N0, size_t K0, size_t Interleave> struct packed_panel_layout {
    static_assert(M0 && N0 && K0 && Interleave && (M0 * N0) % Interleave == 0,
                  "Panel interleave must divide its row count");
    static constexpr size_t rows_per_panel = M0 * N0;

    FTT_HOST_DEVICE static constexpr size_t block_index(size_t row, size_t block, size_t blocks) noexcept {
        const auto k_panels = (blocks + K0 - 1) / K0;
        const auto panel = row / rows_per_panel * k_panels + block / K0;
        const auto inside = row % rows_per_panel;
        return panel * rows_per_panel * K0 + (inside / Interleave * K0 + block % K0) * Interleave +
               inside % Interleave;
    }
    FTT_HOST_DEVICE static constexpr size_t block_count(size_t rows, size_t blocks) noexcept {
        return ((rows + rows_per_panel - 1) / rows_per_panel) * ((blocks + K0 - 1) / K0) * rows_per_panel * K0;
    }
};
} // namespace ftt::quant
