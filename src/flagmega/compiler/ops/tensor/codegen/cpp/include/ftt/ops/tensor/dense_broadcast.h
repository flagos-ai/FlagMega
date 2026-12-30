// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ftt/compiler_defs.h>
#include <type_traits>

namespace ftt::kernels {

struct dense_broadcast_layout {
    enum class kind { unchecked, fallback, splat, repeat };
    kind mode = kind::unchecked;
    dim_t source = 0, destination = 0, width = 0, repeats = 0, stride = 0;
};

template <dim_t Lanes, class Active, class Source, class Destination>
void classify_broadcast(dense_broadcast_layout &layout, dim_t count, Active active, Source src_off,
                        Destination dst_off) {
    using kind = dense_broadcast_layout::kind;
    layout.mode = kind::fallback;
    layout.source = src_off(0);
    layout.destination = dst_off(0);
    for (dim_t i = 0; i < count; ++i)
        if (!active(i) || dst_off(i) != layout.destination + i) return;

    dim_t width = 1;
    while (width < count && src_off(width) == layout.source)
        ++width;
    if (width % Lanes == 0 && count % width == 0) {
        bool splat = true;
        for (dim_t i = 0; splat && i < count; ++i)
            splat = src_off(i) == layout.source + i / width;
        if (splat) {
            layout.mode = kind::splat;
            layout.width = width;
            return;
        }
    }
    width = 1;
    while (width < count && src_off(width) == layout.source + width)
        ++width;
    if (width % Lanes != 0 || count % width != 0) return;
    const dim_t blocks = count / width;
    dim_t repeats = 1;
    while (repeats < blocks && src_off(repeats * width) == layout.source)
        ++repeats;
    if (blocks % repeats != 0) return;
    const dim_t stride = blocks > repeats ? src_off(repeats * width) - layout.source : 0;
    for (dim_t block = 0; block < blocks; ++block)
        for (dim_t i = 0; i < width; ++i)
            if (src_off(block * width + i) != layout.source + block / repeats * stride + i) return;
    layout = {kind::repeat, layout.source, layout.destination, width, repeats, stride};
}

template <class Vector, class In, class Out, class Active, class Source, class Destination>
bool try_dense_broadcast(dim_t count, const In *source, Out *destination, Active active, Source src_off,
                         Destination dst_off) {
    if constexpr (!std::is_same_v<In, float> || !std::is_same_v<Out, float>) {
        return false;
    } else {
        using kind = dense_broadcast_layout::kind;
        static dense_broadcast_layout layout;
        if (layout.mode == kind::unchecked) classify_broadcast<Vector::lanes>(layout, count, active, src_off, dst_off);
        if (layout.mode == kind::fallback) return false;
        const float *src = source + layout.source;
        float *dst = destination + layout.destination;
        const dim_t width = layout.width;
        if (layout.mode == kind::splat) {
            Vector::for_ranges(count / width, [&](dim_t first, dim_t last) {
                for (dim_t block = first; block < last; ++block)
                    Vector::fill(dst + block * width, src[block], width);
            });
        } else {
            Vector::for_ranges(count / width, [&](dim_t first, dim_t last) {
                for (dim_t block = first; block < last; ++block) {
                    if (block + 1 < last) Vector::prefetch(src + ((block + 1) / layout.repeats) * layout.stride, width);
                    Vector::copy(dst + block * width, src + (block / layout.repeats) * layout.stride, width);
                }
            });
        }
        return true;
    }
}
} // namespace ftt::kernels
