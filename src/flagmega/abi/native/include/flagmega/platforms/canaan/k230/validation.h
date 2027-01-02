// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace flagmega_k230_cpu {

namespace {

void require(bool value, const char * message) {
    if (!value) { throw std::runtime_error(message); }
}

size_t product(size_t a, size_t b) {
    require(b == 0 || a <= std::numeric_limits<size_t>::max() / b, "K230 CPU size overflow");
    return a * b;
}

size_t aligned(size_t size) {
    require(size <= std::numeric_limits<size_t>::max() - 63, "K230 CPU alignment overflow");
    return (size + 63) & ~size_t(63);
}

void matrix_shape(int64_t rows, int64_t columns) {
    require(rows > 0 && columns > 0 && rows <= INT32_MAX && columns <= INT32_MAX,
            "K230 CPU requires positive bounded matrix dimensions");
    product(product(size_t(rows), size_t(columns)), sizeof(float));
}

} // namespace

} // namespace flagmega_k230_cpu
