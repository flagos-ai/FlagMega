/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/quant/codec.h>
#include <ftt/math_ops.h>
#include <ftt/vector_ops.h>

namespace ftt::kernels {

enum class activation_format { fp32, i16_block32, fp16, i8_block32 };

template<class Arch, class Encoding, activation_format Activation, class Read>
float ggml_dot(Read read, const uint8_t *weight, dim_t width) {
    float sum = 0;
    for (dim_t base = 0; base < width; base += 32) {
        const int count = int(ftt::min<dim_t>(32, width - base));
        float x[32]{}, w[32]{};
        float peak = 0;
        for (int i = 0; i < count; ++i) {
            x[i] = read(base + i);
            peak = ftt::max(peak, __builtin_fabsf(x[i]));
            const auto feature = base + i;
            w[i] = quant::quant_codec<Encoding>::decode_element(
                weight + feature / Encoding::block_elements * Encoding::block_bytes,
                feature % Encoding::block_elements);
        }
        if constexpr (Activation == activation_format::i8_block32 && std::is_same_v<Encoding, quant::q8_0>) {
            const auto *block = weight + base / 32 * quant::q8_0::block_bytes;
            const float scale = peak / 127.f;
            const float inverse = scale == 0 ? 0 : 1.f / scale;
            int8_t a[32]{}, b[32]{};
            for (int i = 0; i < count; ++i) {
                const float code = __builtin_rintf(x[i] * inverse);
                a[i] = static_cast<int8_t>(ftt::max(-127.f, ftt::min(127.f, code)));
                b[i] = static_cast<int8_t>(block[2 + i]);
            }
            sum += float(Arch::dot_i8(a, b, count)) * (scale * quant::detail::read_f16(block));
            continue;
        } else if constexpr (Activation == activation_format::i16_block32 || Activation == activation_format::i8_block32) {
            constexpr float limit = Activation == activation_format::i16_block32 ? 32767.0f : 127.0f;
            const float scale = peak / limit;
            const float inverse = scale == 0 ? 0 : 1.f / scale;
            for (int i = 0; i < count; ++i) {
                const float code = __builtin_rintf(x[i] * inverse);
                x[i] = ftt::max(-limit, ftt::min(limit, code)) * scale;
            }
        } else if constexpr (Activation == activation_format::fp16) {
            for (int i = 0; i < count; ++i) {
                x[i] = f16_to_f32(f32_to_f16(x[i]));
                w[i] = f16_to_f32(f32_to_f16(w[i]));
            }
        }
        sum += Arch::dot_f32(x, w, count);
    }
    if constexpr (Activation == activation_format::fp16) return f16_to_f32(f32_to_f16(sum));
    return sum;
}

// A fixed-point tile is 64x64 with two 32-column weight panels. The
// conversion shift keeps the signed sum inside the two output bytes.
template<class Tile, class Input, class Decode, class Active, class Store>
void ggml_i8_tiles(Tile &tile, dim_t rows, dim_t columns, dim_t width, Input input, Decode decode,
                   Active active, Store store) {
    constexpr int extent = Tile::extent, depth = Tile::depth;
    for (dim_t r = 0; r < rows; r += extent)
        for (dim_t c = 0; c < columns; c += extent) {
            float result[extent][extent]{};
            for (dim_t first = 0; first < width; first += depth) {
                float a_scale[extent], b_scale[extent];
                for (int i = 0; i < extent; ++i) {
                    float row[depth]{}, peak = 0;
                    if (r + i < rows) for (int k = 0; k < depth; ++k) {
                        row[k] = input(r + i, first + k);
                        peak = ftt::max(peak, __builtin_fabsf(row[k]));
                    }
                    a_scale[i] = peak / 127.f;
                    const float inverse = a_scale[i] ? 1.f / a_scale[i] : 0.f;
                    for (int k = 0; k < depth; ++k) {
                        const auto code = __builtin_rintf(row[k] * inverse);
                        tile.set_activation(i, k, int8_t(ftt::max(-127.f, ftt::min(127.f, code))));
                    }
                }
                for (int j = 0; j < extent; ++j) {
                    float col[depth]{}, peak = 0;
                    if (c + j < columns && active(c + j)) for (int k = 0; k < depth; ++k) {
                        col[k] = decode(c + j, first + k);
                        peak = ftt::max(peak, __builtin_fabsf(col[k]));
                    }
                    const float scale = peak / 127.f;
                    const float inverse = scale ? 1.f / scale : 0.f;
                    int sum = 0, magnitude = 0;
                    for (int k = 0; k < depth; ++k) {
                        const auto q = __builtin_rintf(col[k] * inverse);
                        const int code = int(ftt::max(-127.f, ftt::min(127.f, q)));
                        tile.set_weight(k, j, int8_t(code));
                        sum += code;
                        magnitude += code < 0 ? -code : code;
                    }
                    b_scale[j] = scale * float(tile.configure_column(j, sum, magnitude));
                }
                tile.multiply();
                for (int i = 0; i < extent && r + i < rows; ++i)
                    for (int j = 0; j < extent && c + j < columns; ++j)
                        if (active(c + j)) result[i][j] += float(tile.result(i, j)) * (a_scale[i] * b_scale[j]);
            }
            for (int i = 0; i < extent && r + i < rows; ++i)
                for (int j = 0; j < extent && c + j < columns; ++j)
                    if (active(c + j)) store(r + i, c + j, result[i][j]);
        }
}

template<class Arch, class Encoding, activation_format Activation, class Input, class Weight, class Active, class Store>
void ggml_projection(dim_t rows, dim_t columns, dim_t width, Input input, Weight weight, Active active, Store store) {
    constexpr int tile = 32;
    if constexpr (Activation == activation_format::fp16 && Arch::has_f16_tiles) {
        if (width > 0 && width % tile == 0) {
            const auto decode = [&](dim_t c, dim_t k) {
                return quant::quant_codec<Encoding>::decode_element(
                    weight(c) + k / Encoding::block_elements * Encoding::block_bytes, k % Encoding::block_elements);
            };
            if constexpr (Arch::has_i8_tiles) {
                if (rows > 1) {
                    typename Arch::i8_tile session;
                    if (session) {
                        ggml_i8_tiles(session, rows, columns, width, input, decode, active, store);
                        return;
                    }
                }
            }
            typename Arch::f16_tile session;
            if (session) {
                for (dim_t r = 0; r < rows; r += tile) {
                    for (dim_t c = 0; c < columns; c += tile) {
                        session.clear();
                        for (dim_t first = 0; first < width; first += tile) {
                            for (int i = 0; i < tile; ++i)
                                for (int j = 0; j < tile; ++j) {
                                    session.set_activation(i, j, f32_to_f16(r + i < rows ? input(r + i, first + j) : 0.f));
                                    session.set_weight(i, j, f32_to_f16(c + j < columns && active(c + j)
                                                                       ? decode(c + j, first + i) : 0.f));
                                }
                            session.accumulate();
                        }
                        session.read();
                        for (int i = 0; i < tile && r + i < rows; ++i)
                            for (int j = 0; j < tile && c + j < columns; ++j)
                                if (active(c + j))
                                    store(r + i, c + j, f16_to_f32(session.result(i, j)));
                    }
                }
                return;
            }
        }
    }
    Arch::for_ranges(columns, [&](dim_t first, dim_t last) {
        for (dim_t r = 0; r < rows; ++r)
            for (dim_t c = first; c < last; ++c)
                if (active(c)) store(r, c, ggml_dot<Arch, Encoding, Activation>(
                    [&](dim_t k) { return input(r, k); }, weight(c), width));
    });
}

template<class Arch, class Encoding, activation_format Activation, class Input, class Gate, class Up, class Active,
         class Store>
void ggml_glu(dim_t rows, dim_t columns, dim_t width, Input input, Gate gate, Up up, Active active, Store store,
              float *gate_cache = nullptr) {
    if constexpr (Activation == activation_format::fp16 && Arch::has_f16_tiles) {
        if (gate_cache) {
            ggml_projection<Arch, Encoding, Activation>(rows, columns, width, input, gate, active,
                [&](dim_t r, dim_t c, float value) { gate_cache[r*columns+c] = value * ftt::sigmoid(value); });
            ggml_projection<Arch, Encoding, Activation>(rows, columns, width, input, up, active,
                [&](dim_t r, dim_t c, float value) { store(r, c, gate_cache[r*columns+c] * value); });
            return;
        }
    }
    Arch::for_ranges(columns, [&](dim_t first, dim_t last) {
        for (dim_t r = 0; r < rows; ++r) {
            const auto read = [&](dim_t k) { return input(r, k); };
            for (dim_t c = first; c < last; ++c) {
                if (!active(c)) continue;
                const auto g = ggml_dot<Arch, Encoding, Activation>(read, gate(c), width);
                const auto u = ggml_dot<Arch, Encoding, Activation>(read, up(c), width);
                store(r, c, g * ftt::sigmoid(g) * u);
            }
        }
    });
}
} // namespace ftt::kernels
