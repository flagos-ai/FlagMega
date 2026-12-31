/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/quant/codec.h>
#include <ftt/dtype.h>
#include <ftt/detail/host_error.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <numeric>

namespace ftt::kernels::strided {
using Byte = std::uint8_t;
using Index = std::int64_t;
enum class Type { f32, bf16, f16, i32, i64, u8, boolean };
static_assert(static_cast<int>(Type::f32) == 0 && static_cast<int>(Type::bf16) == 1);

struct Tensor {
    Byte *data = nullptr;
    Type type = Type::i64;
    Index immediate = 0;
    int rank = 0;
    bool contiguous = true;
    const Byte *panel = nullptr;
    std::array<Index, 8> shape{};
    std::array<Index, 8> stride{};

    Tensor() = default;

    Tensor(Byte *data_, Type type_, std::initializer_list<Index> shape_,
           std::initializer_list<Index> stride_, const Byte *panel_ = nullptr)
        : data(data_), type(type_), rank(shape_.size()), panel(panel_) {
        if (shape_.size() > shape.size() || shape_.size() != stride_.size()) {
            ftt::detail::host_error<std::invalid_argument>("invalid tensor rank");
        }
        std::copy(shape_.begin(), shape_.end(), shape.begin());
        std::copy(stride_.begin(), stride_.end(), stride.begin());
        Index expected = 1;
        for (int axis = rank - 1; axis >= 0; --axis) {
            contiguous &= shape[axis] == 1 || stride[axis] == expected;
            expected *= shape[axis];
        }
    }

    static Tensor scalar(Index value) {
        Tensor result;
        result.immediate = value;
        return result;
    }

    Index size() const {
        return std::accumulate(shape.begin(), shape.begin() + rank, Index{1}, std::multiplies<>());
    }

    bool dense_f32() const { return data && contiguous && type == Type::f32; }
    float *floats() const { return reinterpret_cast<float *>(data); }

    Index width() const { return rank ? shape[rank - 1] : 1; }

    Index offset(Index flat) const {
        if (contiguous) return flat;
        Index result = 0;
        for (int axis = rank - 1; axis >= 0; --axis) {
            result += flat % shape[axis] * stride[axis];
            flat /= shape[axis];
        }
        return result;
    }

    Index broadcast_offset(const Tensor &out, Index flat) const {
        Index result = 0;
        for (int axis = rank - 1; axis >= 0; --axis) {
            const auto extent = out.rank - rank + axis >= 0 ? out.shape[out.rank - rank + axis] : 1;
            if (shape[axis] != 1) result += flat % extent * stride[axis];
            flat /= extent;
        }
        return result;
    }

    Index integer_at(Index offset_) const {
        if (!data) return immediate;
        if (type == Type::i64) return reinterpret_cast<const Index *>(data)[offset_];
        if (type == Type::i32) return reinterpret_cast<const std::int32_t *>(data)[offset_];
        return static_cast<Index>(get_at(offset_));
    }

    float get_at(Index offset_) const {
        if (!data) return float(immediate);
        switch (type) {
        case Type::f32: return reinterpret_cast<const float *>(data)[offset_];
        case Type::bf16: return ftt::bf16_to_f32(reinterpret_cast<const std::uint16_t *>(data)[offset_]);
        case Type::f16: return quant::detail::read_f16(data + 2 * offset_);
        case Type::i32: return float(reinterpret_cast<const std::int32_t *>(data)[offset_]);
        case Type::i64: return float(reinterpret_cast<const Index *>(data)[offset_]);
        default: return float(data[offset_]);
        }
    }

    void set_int_at(Index at, Index value) const {
        if (type == Type::i64) reinterpret_cast<Index *>(data)[at] = value;
        else if (type == Type::i32) reinterpret_cast<std::int32_t *>(data)[at] = value;
        else data[at] = value;
    }

    void set_at(Index at, float value) const {
        if (type == Type::f32) reinterpret_cast<float *>(data)[at] = value;
        else if (type == Type::bf16) reinterpret_cast<std::uint16_t *>(data)[at] = ftt::f32_to_bf16(value);
        else if (type == Type::f16) reinterpret_cast<_Float16 *>(data)[at] = static_cast<_Float16>(value);
        else set_int_at(at, static_cast<Index>(value));
    }

    float get(Index i) const { return get_at(offset(i)); }
    void set(Index i, float value) const { set_at(offset(i), value); }
    Index integer(Index i) const { return integer_at(offset(i)); }
    void set_int(Index i, Index value) const { set_int_at(offset(i), value); }
};

using Args = std::initializer_list<Tensor>;

inline const Tensor &arg(Args values, unsigned index) { return values.begin()[index]; }
} // namespace ftt::kernels::strided
