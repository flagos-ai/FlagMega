/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../tensor.h"
#include "encoding.h"
#include "panel.h"

namespace ftt::quant {
template <class Encoding, class TShape, class Layout = row_major_layout>
class quant_tensor_view : public ftt::detail::shape_storage<TShape> {
    using dimensions = ftt::detail::shape_storage<TShape>;

  public:
    static_assert(TShape::rank() >= 1, "Quantized tensors require a K axis");
    static constexpr bool IsQuantTensor = true;
    using encoding_type = Encoding;
    using element_type = float;
    using shape_type = TShape;
    using layout_type = Layout;
    using dimensions::extent;
    using dimensions::rank;
    using dimensions::shape;

    FTT_HOST_DEVICE constexpr explicit quant_tensor_view(const uint8_t *bytes, TShape shape = {},
                                                         Layout layout = {}) noexcept
        : dimensions(shape), bytes_(bytes), layout_(layout) {
        ftt::detail::require(extent(-1) >= 0 && extent(-1) % Encoding::block_elements == 0);
    }
    FTT_HOST_DEVICE constexpr const uint8_t *data() const noexcept { return bytes_; }
    FTT_HOST_DEVICE constexpr size_t blocks_per_row() const noexcept {
        return extent(-1) / Encoding::block_elements;
    }
    FTT_HOST_DEVICE constexpr size_t rows() const noexcept {
        return shape().template slice<0, rank() - 1>().length();
    }
    FTT_HOST_DEVICE constexpr size_t size_bytes() const noexcept {
        return layout_.block_count(rows(), blocks_per_row()) * Encoding::block_bytes;
    }
    FTT_HOST_DEVICE constexpr const uint8_t *block(size_t row, size_t index) const noexcept {
        ftt::detail::require(row < rows() && index < blocks_per_row());
        return bytes_ + Encoding::block_bytes * layout_.block_index(row, index, blocks_per_row());
    }
    template <class I, ftt::detail::enable_if_t<is_dimensions_v<I>, int> = 0>
    FTT_HOST_DEVICE constexpr const uint8_t *block(const I &index, size_t k_block) const noexcept {
        const auto row_shape = shape().template slice<0, rank() - 1>();
        const auto origin = positive_index(index, row_shape);
        ftt::detail::require(in_bound(origin, row_shape));
        return block(size_t(linear_offset(origin, row_shape)), k_block);
    }

  private:
    const uint8_t *bytes_;
    Layout layout_;
};
} // namespace ftt::quant

namespace ftt {
using quant::quant_tensor_view;
using quant::packed_panel_layout;
}
