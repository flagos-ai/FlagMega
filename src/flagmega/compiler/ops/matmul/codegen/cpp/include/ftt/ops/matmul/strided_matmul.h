/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/matmul/packed_q4_matmul.h>
#include <ftt/quant/ggml_encoding.h>
#include <cstring>
#include <string_view>

namespace ftt::kernels::strided {
template<bool BF16>
inline void dense_matmul(const Tensor &a, const Tensor &b, const Tensor &out, bool transposed) {
    const Index width = a.width(), cols = out.width(), rows = out.shape[0];
    using Weight = std::conditional_t<BF16, std::uint16_t, float>;
    const auto *weights = reinterpret_cast<const Weight *>(b.data);
    if constexpr (BF16) {
        if (transposed && rows < 32 && dense::hc_shape(width, cols) &&
            !(b.panel && (reinterpret_cast<std::uintptr_t>(b.panel) & 1))) {
            for (Index r = 0; r < rows; ++r)
                dense::bf16_decode_rows<false>(weights, a.floats() + r * width, out.floats() + r * cols,
                                               int(width), int(cols));
            return;
        }
    }
    if (transposed && b.panel)
        return dense::linear(dense::DensePanel<Weight>{reinterpret_cast<const Weight *>(b.panel),
                                                     int(width), int(cols)}, a.floats(), out.floats(), int(rows));
    if constexpr (!BF16) {
        if (transposed && cols == 1)
            return dense::f32_gate(a.floats(), weights, out.floats(), int(rows), int(width));
        if (transposed && rows <= 4 && width >= 64) {
            schedule::parallel_for((cols + 3) / 4, [&](Index tile) {
                const Index col = tile * 4, lanes = std::min<Index>(4, cols - col);
                for (Index row = 0; row < rows; ++row) {
                    const float *x = a.floats() + row * width;
                    float *y = out.floats() + row * cols + col;
                    for (Index n = 0; n < lanes; ++n) {
                        const float *wn = weights + (col + n) * width;
                        float sum = 0.f;
                        for (Index k = 0; k < width; ++k) sum += x[k] * wn[k];
                        y[n] = sum;
                    }
                }
            });
            return;
        }
    }
    schedule::parallel_for((cols + panel_n - 1) / panel_n, [&](Index tile) {
        const Index col = tile * panel_n, lanes = std::min<Index>(panel_n, cols - col);
        for (Index row = 0; row < rows; row += tile_m) {
            const Index count = std::min<Index>(tile_m, rows - row);
            float result[tile_m][panel_n]{};
            for (Index k = 0; k < width; ++k) {
                const Index start = transposed ? col * width + k : k * cols + col;
                const Index step = transposed ? width : 1;
                for (Index n = 0; n < lanes; ++n) {
                    float w;
                    if constexpr (BF16) {
                        const auto bits = weights[start + n * step];
                        w = ftt::detail::copy_bits<float>(std::uint32_t(bits) << 16);
                    } else {
                        w = weights[start + n * step];
                    }
                    for (Index m = 0; m < count; ++m) {
                        result[m][n] += a.floats()[(row + m) * width + k] * w;
                    }
                }
            }
            for (Index m = 0; m < count; ++m) {
                std::copy_n(result[m], lanes, out.floats() + (row + m) * cols + col);
            }
        }
    });
}

inline ftt::span<ActivationBlock> quantize(const Tensor &x, bool q4, std::string_view mode,
                                           std::size_t team_slot);

[[gnu::noinline]] inline void matmul(Args inputs, Args outputs, bool transpose_a, bool transpose_b) {
    const auto &a = arg(inputs, 0), &b = arg(inputs, 1), &out = *outputs.begin();
    if (a.rank != 2 || b.rank != 2) ftt::detail::host_error<std::invalid_argument>("matmul expects matrices");
    const Index width = a.shape[transpose_a ? 0 : 1], cols = out.width();
    const auto *q8 = (b.type == Type::bf16 || b.type == Type::f32) ? unwrap_dense_q8_panel(b.panel) : nullptr;
    const bool bf16_prefill = out.shape[0] > 1 && b.type == Type::bf16 &&
                              (reinterpret_cast<std::uintptr_t>(b.panel) & 3) == 3;
    if (q8 && !bf16_prefill && transpose_b && !transpose_a && width > 0 && width % 32 == 0) {
        const auto act = quantize(a, false, "q8_0_rne_f32", 0);
        q8_matmul(nullptr, q8, 0, act.data(), out.shape[0], cols, width / 32,
                  out.dense_f32() ? out.floats() : nullptr,
                  [&](Index row, Index col, float value) { out.set(row * cols + col, value); });
        return;
    }
    if ((!q8 || bf16_prefill) && !transpose_a && a.dense_f32() && b.contiguous && out.dense_f32()) {
        if (b.type == Type::f32) return dense_matmul<false>(a, b, out, transpose_b);
        if (b.type == Type::bf16) return dense_matmul<true>(a, b, out, transpose_b);
    }
    schedule::parallel_for(cols, [&](Index col) {
        for (Index row = 0; row < out.shape[0]; ++row) {
            float sum = 0;
            for (Index k = 0; k < width; ++k) {
                const Index ai = transpose_a ? k * a.stride[0] + row * a.stride[1]
                                             : row * a.stride[0] + k * a.stride[1];
                const Index bi = transpose_b ? col * b.stride[0] + k * b.stride[1]
                                             : k * b.stride[0] + col * b.stride[1];
                sum += a.get_at(ai) * b.get_at(bi);
            }
            out.set(row * cols + col, sum);
        }
    });
}

[[gnu::noinline]] inline void hc_projection(Args inputs, Args outputs) {
    auto x = arg(inputs, 0), w = arg(inputs, 1), out = *outputs.begin();
    const Index width = x.width(), cols = out.width(), rows = x.size() / width;
    if (!x.contiguous || !w.contiguous || !out.contiguous ||
        w.size() != cols * width || w.width() != width || out.size() != rows * cols) {
        ftt::detail::host_error<std::invalid_argument>("unsupported fused HC projection layout");
    }
    x = Tensor(x.data, x.type, {rows, width}, {width, 1});
    w = Tensor(w.data, w.type, {cols, width}, {width, 1}, w.panel);
    out = Tensor(out.data, out.type, {rows, cols}, {cols, 1});
    matmul({x, w}, {out}, false, true);
}

inline ftt::span<float> activations(const Tensor &a, Index rows, Index width, std::string_view mode) {
    thread_local Scratch<float> storage;
    auto values = storage.get(rows * width);
    for (Index row = 0; row < rows; ++row) {
        for (Index col = 0; col < width; ++col) values[row * width + col] = a.get(row * width + col);
    }
    if (mode.empty()) return values;
    if (mode == "q8_1_rne_hp") {
        if (width % 256) ftt::detail::host_error<std::invalid_argument>("Q4_K activations require complete super-blocks");
        for (Index i = 0; i < rows * width; i += 256) {
            std::array<float, 8> scales{};
            float mean = 0;
            for (Index group = 0; group < 8; ++group) {
                float peak = 0;
                for (Index j = 0; j < 32; ++j) peak = std::max(peak, std::abs(values[i + group * 32 + j]));
                scales[group] = peak / 127;
                mean += scales[group];
            }
            mean /= 8;
            const float inverse_mean = mean > 0 ? 1 / mean : 0;
            for (Index group = 0; group < 8; ++group) {
                const float scale = scales[group] > 0 ? 1 / scales[group] : 0;
                const float relative = float(static_cast<_Float16>(scales[group] * inverse_mean));
                const float reconstructed = relative * float(static_cast<_Float16>(mean));
                for (Index j = 0; j < 32; ++j) {
                    auto &value = values[i + group * 32 + j];
                    value = std::nearbyint(value * scale) * reconstructed;
                }
            }
        }
        return values;
    }
    if (mode != "ggml_q8_1" && mode != "ggml_q8_1_fp32") ftt::detail::host_error<std::invalid_argument>("unsupported activation encoding");
    for (Index i = 0; i < rows * width; i += 32) {
        float max_abs = 0;
        for (int j = 0; j < 32; ++j) max_abs = std::max(max_abs, std::abs(values[i + j]));
        const float d = max_abs / 127;
        const float inverse = d ? 1 / d : 0;
        const float scale = mode == "ggml_q8_1_fp32" ? d : float(static_cast<_Float16>(d));
        for (int j = 0; j < 32; ++j) values[i + j] = std::round(values[i + j] * inverse) * scale;
    }
    return values;
}

using quantized::GGML;

template <class Fn>
inline void with_encoding(std::string_view encoding, Fn fn) {
    if (encoding == "Q4_K") fn(std::integral_constant<GGML, GGML::Q4_K>{});
    else if (encoding == "Q8_0") fn(std::integral_constant<GGML, GGML::Q8_0>{});
    else if (encoding == "Q6_K") fn(std::integral_constant<GGML, GGML::Q6_K>{});
    else if (encoding == "Q5_K") fn(std::integral_constant<GGML, GGML::Q5_K>{});
    else if (encoding == "IQ4_NL") fn(std::integral_constant<GGML, GGML::IQ4_NL>{});
    else if (encoding == "Q4_0") fn(std::integral_constant<GGML, GGML::Q4_0>{});
    else ftt::detail::host_error<std::invalid_argument>("unsupported GGML weight encoding");
}

inline float dot(const float *a, const float *b, Index count) {
    float sum = 0;
    for (Index i = 0; i < count; ++i) sum += a[i] * b[i];
    return sum;
}

inline void scale_add(float *y, const float *x, float scale, Index width) {
    for (Index j = 0; j < width; ++j) y[j] += x[j] * scale;
}


inline void quantize_into(const Tensor &x, bool q4, std::string_view mode,
                          ftt::span<ActivationBlock> blocks) {
    const bool relative_half = mode == "q8_1_rne_hp";
    const bool block_half = mode == "ggml_q8_1";
    const bool round_away = block_half || mode == "ggml_q8_1_fp32";
    const Index width = x.width(), group = relative_half ? 8 : 1;
    if (width % (group * 32)) ftt::detail::host_error<std::invalid_argument>("incomplete activation block");
    auto *worker = schedule::team();
    const bool fast = x.dense_f32();
    const auto quantize_tile = [&](Index tile) {
        float scales[8];
        float mean = 0;
        for (Index g = 0; g < group; ++g) {
            float peak = 0;
            const Index start = (tile * group + g) * 32;
            {
                for (int k = 0; k < 32; ++k) {
                    const float value = fast ? x.floats()[start + k] : x.get(start + k);
                    peak = std::max(peak, std::abs(value));
                }
            }
            scales[g] = peak / 127;
            if (relative_half) mean += scales[g];
        }
        mean /= group;
        const float inverse_mean = mean ? 1 / mean : 0;
        for (Index g = 0; g < group; ++g) {
            auto &out = blocks[tile * group + g];
            const float inv = scales[g] ? 1 / scales[g] : 0;
            out.scale = scales[g];
            if (relative_half) {
                out.scale = float(static_cast<_Float16>(scales[g] * inverse_mean)) *
                            float(static_cast<_Float16>(mean));
            } else if (block_half) {
                out.scale = float(static_cast<_Float16>(scales[g]));
            }
            out.sum = 0;
            const Index start = (tile * group + g) * 32;
            for (int k = 0; k < 32; ++k) {
                const float value = fast ? x.floats()[start + k] : x.get(start + k);
                const float scaled = value * inv;
                const int q = int(round_away ? std::round(scaled) : std::nearbyint(scaled));
                out.qs[k] = static_cast<std::int8_t>(q);
                if (q4) out.sum += q;
            }
        }
    };
    const Index tiles = blocks.size() / group;
    if (worker && width < 1024) {
        worker->run_single([&] {
            for (Index tile = 0; tile < tiles; ++tile) quantize_tile(tile);
        });
    } else if (worker) {
        schedule::parallel_for(tiles, quantize_tile);
    } else if (tiles >= 512) {
        schedule::parallel_all(tiles, quantize_tile);
    } else if (x.size() / width < 4 || (q4 && tiles <= 16)) {
        for (Index tile = 0; tile < tiles; ++tile) quantize_tile(tile);
    } else {
        schedule::parallel_for(tiles, quantize_tile);
    }
}

inline ftt::span<ActivationBlock> quantize(const Tensor &x, bool q4, std::string_view mode,
                                           std::size_t team_slot = 0) {
    thread_local Scratch<ActivationBlock> storage;
    auto *worker = schedule::team();
    const auto blocks = worker ? worker->shared_scratch<ActivationBlock>(x.size() / 32, team_slot)
                               : storage.get(x.size() / 32);
    quantize_into(x, q4, mode, blocks);
    return blocks;
}

inline Q4Bank q4_bank(const Tensor &w) {
    return {w.data, reinterpret_cast<const Q4PanelV2 *>(w.panel),
            w.rank == 3 ? w.stride[0] : 0, w.stride[w.rank - 2]};
}

inline bool q4_projection_mode(std::string_view encoding, std::string_view mode, Index width) {
    return encoding == "Q4_K" && width % 256 == 0 &&
           (mode.empty() || mode == "ggml_q8_1" || mode == "ggml_q8_1_fp32" || mode == "q8_1_rne_hp");
}

inline void q4_matmul(const Tensor &a, const Tensor &w, const Tensor &out, std::string_view mode) {
    const Index cols = w.shape[0], width = a.width(), rows = a.size() / width;
    const auto activation = quantize(a, true, mode);
    const Index expert = 0;
    const auto group = [&](Index) { return rows; };
    const auto row = [](Index, Index index) { return index; };
    q4_project<1>({q4_bank(w)}, activation.data(), width / 256, cols, rows,
                  ftt::span<const Index>(&expert, 1), group, row,
                  [&](Index, Index r, Index col, Index lanes, const float *value, const float *) {
        const Index start = r * cols + col;
        if (out.dense_f32()) std::copy_n(value, lanes, out.floats() + start);
        else for (Index n = 0; n < lanes; ++n) out.set(start + n, value[n]);
    });
}

[[gnu::noinline]] inline void quantized_matmul(Args inputs, Args outputs, std::string_view encoding, std::string_view mode) {
    const auto &a = arg(inputs, 0), &w = arg(inputs, 1), &out = *outputs.begin();
    const Index cols = w.shape[0], width = a.width(), rows = a.size() / width;
    if (encoding == "Q8_0" && width % 32 == 0 &&
        (mode.empty() || mode == "q8_0_rne_f32" || mode == "ggml_q8_1" || mode == "ggml_q8_1_fp32")) {
        if (rows == 1 && w.panel && out.dense_f32() && !schedule::team()) {
            if (width >= 4096 && mode == "q8_0_rne_f32" && a.dense_f32()) {
                q8_matmul_f32_a100_quant(reinterpret_cast<const Q8PanelV2 *>(w.panel),
                                         a.floats(), cols, width / 32, out.floats());
                return;
            }
            thread_local Scratch<ActivationBlock> storage;
            const auto activation = storage.get(a.size() / 32);
            q8_matmul(w.data, reinterpret_cast<const Q8PanelV2 *>(w.panel), w.stride[0], activation.data(),
                      rows, cols, width / 32, out.floats(),
                      [&](Index row, Index col, float value) { out.set(row * cols + col, value); },
                      [&] { quantize_into(a, false, mode, activation); });
            return;
        }
        const auto activation = quantize(a, false, mode);
        q8_matmul(w.data, reinterpret_cast<const Q8PanelV2 *>(w.panel), w.stride[0], activation.data(),
                  rows, cols, width / 32, out.dense_f32() ? out.floats() : nullptr,
                  [&](Index row, Index col, float value) { out.set(row * cols + col, value); });
        return;
    }
    if (q4_projection_mode(encoding, mode, width)) {
        q4_matmul(a, w, out, mode);
        return;
    }
    const auto activation = activations(a, rows, width, mode);
    with_encoding(encoding, [&](auto encoding_tag) {
        constexpr auto Encoding = decltype(encoding_tag)::value;
        schedule::parallel_for(cols, [&](Index col) {
            thread_local Scratch<float> storage;
            auto weight = storage.get(width);
            quantized::decode_row<Encoding>(w.data + col * w.stride[0], weight.data(), width);
            for (Index row = 0; row < rows; ++row) {
                out.set(row * cols + col, dot(activation.data() + row * width, weight.data(), width));
            }
        });
    });
}

template<class Store>
inline bool project_q8_pair(Args inputs, std::string_view encoding, std::string_view mode, Store store) {
    const auto &x = arg(inputs, 0), &first = arg(inputs, 1), &second = arg(inputs, 3);
    const Index width = x.width(), rows = x.size() / width, cols = first.shape[0];
    if (rows >= prefill_rows || encoding != "Q8_0" || mode != "q8_0_rne_f32" ||
        !first.panel || !second.panel || width % 32 || cols % q8_panel_n || cols != second.shape[0]) return false;
    const Index blocks = width / 32;
    const auto a = quantize(x, false, mode);
    const auto *w0 = reinterpret_cast<const Q8PanelV2 *>(first.panel);
    const auto *w1 = reinterpret_cast<const Q8PanelV2 *>(second.panel);
    for (Index row = 0; row < rows; ++row) {
        if (!q8_project_pair_row(w0, w1, a.data() + row * blocks, blocks, cols / q8_panel_n,
                [&](Index col, const float *y0, const float *y1) { store(row * cols + col, y0, y1); })) return false;
    }
    return true;
}

[[gnu::noinline]] inline void quantized_matmul_pair(Args inputs, Args outputs, std::string_view encoding,
                                                   std::string_view mode) {
    const auto &x = arg(inputs, 0), &first = arg(outputs, 0), &second = arg(outputs, 1);
    if (first.dense_f32() && second.dense_f32() && project_q8_pair(inputs, encoding, mode,
            [&](Index at, const float *y0, const float *y1) {
                std::copy_n(y0, q8_panel_n, first.floats() + at);
                std::copy_n(y1, q8_panel_n, second.floats() + at);
            })) return;
    quantized_matmul({x, arg(inputs, 1), arg(inputs, 2)}, {first}, encoding, mode);
    quantized_matmul({x, arg(inputs, 3), arg(inputs, 4)}, {second}, encoding, mode);
}

[[gnu::noinline]] inline void embedding(Args inputs, Args outputs, std::string_view encoding) {
    const auto &ids = arg(inputs, 0), &weight = arg(inputs, 1), &out = *outputs.begin();
    const Index width = out.size() / ids.size();
    schedule::parallel_for(ids.size(), [&](Index row) {
        const auto id = ids.integer(row);
        if (encoding.empty()) {
            if (weight.contiguous && out.dense_f32()) {
                read_floats(weight, id * width, out.floats() + row * width, width);
            } else {
                for (Index col = 0; col < width; ++col) out.set(row * width + col, weight.get(id * width + col));
            }
        } else {
            with_encoding(encoding, [&](auto encoding_tag) {
        constexpr auto Encoding = decltype(encoding_tag)::value;
                thread_local Scratch<float> storage;
                auto decoded = storage.get(width);
                quantized::decode_row<Encoding>(weight.data + id * weight.stride[0], decoded.data(), width);
                if (out.dense_f32()) std::copy_n(decoded.data(), width, out.floats() + row * width);
                else for (Index col = 0; col < width; ++col) out.set(row * width + col, decoded[col]);
            });
        }
    });
}
} // namespace ftt::kernels::strided
