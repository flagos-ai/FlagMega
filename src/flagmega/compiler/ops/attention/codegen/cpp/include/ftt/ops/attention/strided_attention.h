/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <ftt/ops/attention/grouped_attention_tile.h>
#include <ftt/memory/host_scratch.h>
#include <memory>
#include <new>

namespace ftt::kernels::strided {
template<class Fn>
inline void parallel_sequence(Index work, Fn fn) {
    // Use the same RVV width for the reductions and BF16 rounding in both
    // token scans and prefill. Keep sequence work on the X100 cluster.
    schedule::parallel_host(0, work, fn);
}

template<class Fn>
inline void parallel_sequence_streaming(Index tokens, Index work, Fn fn) {
    if (tokens >= 32) schedule::parallel_all(work, fn);
    else decode_for(work, fn);
}

class RopeTable {
public:
    void prepare(Index rows, int dim, double theta, Index step) {
        const Index half = dim / 2;
        if (dim != dim_ || theta != theta_ || step != step_) {
            rows_ = 0;
            capacity_ = 0;
            dim_ = dim;
            theta_ = theta;
            step_ = step;
        }
        if (rows <= rows_) return;
        if (rows > capacity_) {
            capacity_ = std::max(rows, 2 * capacity_);
            values_ = std::unique_ptr<float[]>(new float[2 * capacity_ * half]);
            rows_ = 0;
        }
        for (Index lane = 0; lane < half; ++lane) {
            const float frequency = std::pow(theta, -2.0 * lane / dim);
            for (Index pos = rows_; pos < rows; ++pos) {
                const float phase = float(pos * step) * frequency;
                const Index at = 2 * (pos * half + lane);
                values_[at] = std::cos(phase);
                values_[at + 1] = std::sin(phase);
            }
        }
        rows_ = rows;
    }

    const float *at(Index pos, Index lane) const {
        return values_.get() + 2 * (pos * (dim_ / 2) + lane);
    }

private:
    Index rows_ = 0, capacity_ = 0, step_ = 0;
    int dim_ = 0;
    double theta_ = 0;
    std::unique_ptr<float[]> values_;
};

[[gnu::noinline]] inline void rotary(Args inputs, Args outputs, int dim, double theta, float scale) {
    const auto &length = arg(inputs, 2);
    const auto &cosine = arg(outputs, 0), &sine = arg(outputs, 1);
    const Index width = cosine.size() / cosine.shape[0];
    const Index position = length.integer(0);
    const auto write_row = [&](const RopeTable &table, Index row) {
        for (Index i = row * width; i < (row + 1) * width; ++i) {
            const auto *phase = table.at(position + row, i % width % (dim / 2));
            cosine.set(i, phase[0] * scale);
            sine.set(i, phase[1] * scale);
        }
    };
    if (auto *worker = schedule::team()) {
        worker->run_single([&] {
            thread_local RopeTable storage;
            storage.prepare(position + cosine.shape[0], dim, theta, 1);
            for (Index row = 0; row < cosine.shape[0]; ++row) write_row(storage, row);
        });
    } else {
        thread_local RopeTable storage;
        storage.prepare(position + cosine.shape[0], dim, theta, 1);
        // Every row uses the caller's prepared phases, including rows on worker threads.
        parallel_sequence(cosine.shape[0], [&, table = &storage](Index row) { write_row(*table, row); });
    }
}

[[gnu::noinline]] inline void norm_rope(Args inputs, Args outputs, float epsilon, int rot, float bias) {
    const auto &x = arg(inputs, 0), &weight = arg(inputs, 1), &cosine = arg(inputs, 2), &sine = arg(inputs, 3);
    const auto &out = *outputs.begin();
    const Index width = weight.size(), vectors = x.size() / width;
    const Index heads = vectors / x.shape[0], rot_width = cosine.size() / cosine.shape[0];
    const auto dispatch = [&](const auto &fn) {
        if (!schedule::team() && x.shape[0] == 1 && out.size() <= 4096) {
            for (Index i = 0; i < vectors; ++i) fn(i);
        } else if (x.shape[0] >= 32 || !schedule::parallel_accelerator(0, vectors, fn))
            parallel_sequence_streaming(x.shape[0], vectors, fn);
    };
    dispatch([&](Index row) {
        const Index first = row * width;
        thread_local Scratch<float> storage;
        auto normalized = storage.get(width);
        if (x.contiguous) read_floats(x, first, normalized.data(), width);
        else for (Index col = 0; col < width; ++col) normalized[col] = x.get(first + col);
        const float square = reduce_f32<true>(normalized.data(), width, true, false).first;
        const float inverse = 1 / std::sqrt(square / width + epsilon);
        for (Index col = 0; col < width; ++col) normalized[col] = (normalized[col] * inverse) * (weight.get(col) + bias);
        for (Index col = 0; col < width; ++col) {
            float v = normalized[col];
            if (col < rot) {
                const Index paired = (col + rot / 2) % rot;
                const Index phase = row / heads * rot_width + col % rot_width;
                const float sign = col < rot / 2 ? -1 : 1;
                v = v * cosine.get(phase) + sign * normalized[paired] * sine.get(phase);
            }
            out.set(first + col, v);
        }
    });
}

inline Index cache_position(const Tensor &cache, const Tensor &blocks, Index layer, Index kind, Index position) {
    const auto block_size = cache.shape[3];
    return blocks.integer(position / block_size) * cache.stride[0] + layer * cache.stride[1]
           + kind * cache.stride[2] + position % block_size * cache.stride[3];
}

[[gnu::noinline]] inline void cache_update(Args inputs, Args outputs, std::string_view kind) {
    const auto &slots = arg(inputs, 0), &cache = arg(outputs, 0), &starts = arg(outputs, 1);
    const auto &length = arg(outputs, 2), &mapping = arg(outputs, 3), &blocks = arg(inputs, 5);
    const Index layer = arg(inputs, 6).integer(0), base = arg(inputs, 3).integer(0);
    const Index rows = slots.shape[0], width = slots.size() / rows;
    if (base < 0 || base + rows > cache.shape[0] * cache.shape[3]) {
        ftt::detail::host_error<std::out_of_range>("paged cache capacity");
    }
    parallel_sequence_streaming(rows, rows, [&](Index row) {
        const Index at = cache_position(cache, blocks, layer, kind == "value", base + row);
        for (Index col = 0; col < width; ++col) cache.set_at(at + col, slots.get(row * width + col));
    });
    schedule::single([&] {
        mapping.set_int(0, base);
        starts.set_int(0, 0);
        starts.set_int(1, rows);
        if (arg(inputs, 7).integer(0)) length.set_int(0, base + rows);
    });
}

template<class T>
inline void write_prefix(T *target, Index length, Index width) {
    std::iota(target, target + length, T{0});
    std::fill(target + length, target + width, T{-1});
}

[[gnu::noinline]] inline void qsa(Args inputs, Args outputs, int ratio, int budget, int rotary_dim, double theta, float epsilon) {
    const auto &query = arg(inputs, 0), &cache = arg(inputs, 1), &mapping = arg(inputs, 4);
    const auto &blocks = arg(inputs, 5), &norm = arg(inputs, 7), &out = *outputs.begin();
    const Index layer = arg(inputs, 6).integer(0), base = mapping.integer(0);
    const Index rows = query.shape[0], width = query.width(), heads = query.size() / (rows * width);
    const bool decode = rows < prefill_rows;
    const auto dispatch = [&](Index work, auto fn) {
        if (decode) decode_for(work, fn);
        else parallel_sequence(work, fn);
    };
    thread_local RopeTable rope_storage;
    thread_local Scratch<float> group_storage;
    const Index groups = (base + rows) / ratio;
    const bool compress = groups * ratio > budget;
    auto *worker = schedule::team();
    const RopeTable *rope = &rope_storage;
    auto compressed = worker && compress ? worker->shared_scratch<float>(groups * width)
                                         : group_storage.get(compress ? groups * width : 0);
    if (compress && rotary_dim) {
        if (worker) {
            auto shared = worker->shared_scratch<const RopeTable *>(1, 1);
            worker->run_single([&] {
                rope_storage.prepare(groups, rotary_dim, theta, ratio);
                shared[0] = &rope_storage;
            });
            rope = shared[0];
        } else {
            rope_storage.prepare(groups, rotary_dim, theta, ratio);
        }
    }
    if (compress) {
        // A complete group has identical normalized keys for every query in
        // the batch. Only scoring and the causal limit vary per token.
        dispatch(groups, [&](Index group) {
            auto pooled = compressed.subspan(group * width, width);
            thread_local Scratch<float> storage;
            auto memory = storage.get(2 * width);
            auto unrotated = memory.first(width);
            auto buffer = memory.subspan(width);
            std::fill(pooled.begin(), pooled.end(), 0);
            for (Index i = 0; i < ratio; ++i) {
                const Index pos = cache_position(cache, blocks, layer, 0, group * ratio + i);
                read_floats(cache, pos, buffer.data(), width);
                scale_add(pooled.data(), buffer.data(), 1.f, width);
            }
            for (auto &value : pooled) value = bf16_to_f32(f32_to_bf16(value / ratio));
            const float square = decode ? reduce_f32<true>(pooled.data(), width, true, false).first
                                        : dot(pooled.data(), pooled.data(), width);
            const float inv = 1 / std::sqrt(square / width + epsilon);
            for (Index col = 0; col < width; ++col) {
                unrotated[col] = bf16_to_f32(f32_to_bf16(pooled[col] * inv * (1 + norm.get(col))));
            }
            for (Index col = 0; col < width; ++col) {
                float value = unrotated[col];
                if (col < rotary_dim) {
                    const Index half = rotary_dim / 2, paired = (col + half) % rotary_dim;
                    const auto *phase = rope->at(group, col % half);
                    value = value * phase[0] + (col < half ? -1 : 1) * unrotated[paired] * phase[1];
                }
                pooled[col] = bf16_to_f32(f32_to_bf16(value));
            }
        });
    }
    const auto rank_row = [&](Index row) {
        const Index length = base + row + 1, complete = length / ratio;
        const Index at = row * out.width();
        Index written = 0;
        if (complete * ratio <= budget) {
            const auto write = [&] {
                if (out.contiguous && length <= out.width() && out.type == Type::i32) {
                    write_prefix(reinterpret_cast<std::int32_t *>(out.data) + at, length, out.width());
                } else if (out.contiguous && length <= out.width() && out.type == Type::i64) {
                    write_prefix(reinterpret_cast<Index *>(out.data) + at, length, out.width());
                } else {
                    for (; written < length; ++written) out.set_int(at + written, written);
                    for (; written < out.width(); ++written) out.set_int(at + written, -1);
                }
            };
            if (compress) schedule::single(write);
            else write();
        } else {
            struct Score { float value; Index group; };
            thread_local Scratch<Score> score_storage;
            thread_local Scratch<float> query_storage;
            auto scores = worker ? worker->shared_scratch<Score>(complete, 1)
                                 : score_storage.get(complete);
            auto projected = worker ? worker->shared_scratch<float>(heads * width, 4)
                                    : query_storage.get(heads * width);
            schedule::single([&] {
                if (query.contiguous) read_floats(query, row * heads * width, projected.data(), heads * width);
                else for (Index i = 0; i < heads * width; ++i) projected[i] = query.get(row * heads * width + i);
            });
            const auto rank_group = [&](Index group) {
                const auto *pooled = compressed.data() + group * width;
                float score = 0;
                for (Index head = 0; head < heads; ++head) {
                    const float partial = dot(projected.data() + head * width, pooled, width);
                    score += std::max(partial, 0.0f);
                }
                scores[group] = {score, group};
            };
            if (worker || rows == 1) dispatch(complete, rank_group);
            else for (Index group = 0; group < complete; ++group) rank_group(group);
            schedule::single([&] {
                const Index count = budget / ratio;
                std::partial_sort(scores.begin(), scores.begin() + count, scores.end(), [](auto l, auto r) {
                    return l.value == r.value ? l.group < r.group : l.value > r.value;
                });
                for (Index group = 0; group < count; ++group) {
                    for (Index i = 0; i < ratio; ++i) out.set_int(at + written++, scores[group].group * ratio + i);
                }
                for (Index tail = complete * ratio; tail < length; ++tail) out.set_int(at + written++, tail);
                for (; written < out.width(); ++written) out.set_int(at + written, -1);
            });
            return;
        }
    };
    if (worker && compress) {
        for (Index row = 0; row < rows; ++row) rank_row(row);
    } else if (rows == 1 && !worker) {
        rank_row(0);
    } else {
        dispatch(rows, rank_row);
    }
}

inline void attention_group8_decode(const Tensor &query, const Tensor &cache, const Tensor &gate, const Tensor &out,
                                    const Index *positions, const Index *counts, Index index_stride,
                                    Index rows, Index heads, float scale) {
    using namespace group8_attention;
    const Index jobs = heads / group * chunks;
    const bool tree = attention_tree_reduction();
    thread_local Scratch<Partial> storage;
    auto *worker = schedule::team();
    const auto partials = worker ? worker->shared_scratch<Partial>(jobs * rows, 1)
                                 : storage.get(jobs * rows);
    const auto run = [&](Index worker, Workspace &w) {
        const Index kv_head = worker / chunks, chunk = worker % chunks;
        for (Index row = 0; row < rows; ++row) {
            const Index count = counts[row], first = chunk * count / chunks, end = (chunk + 1) * count / chunks;
            auto &p = w.partial;
            std::fill_n(p.maximum, group, -std::numeric_limits<float>::infinity());
            std::fill_n(p.sum, group, 0.f);
            if (first < end) {
                for (Index h = 0; h < group; ++h) {
                    const Index at = (row * heads + kv_head * group + h) * width;
                    read_floats(query, at, w.query + h * width, width);
                }
                if (cache.type == Type::f16 && cache.stride[5] == 1 && schedule::on_accelerator()) {
                    const auto *data = reinterpret_cast<const _Float16 *>(cache.data) + kv_head * cache.stride[4];
                    accumulate_tile_f16(w, data, cache.stride[2], positions + row * index_stride + first,
                                        end - first, scale);
                } else {
                    for (auto &value : p.value) std::fill_n(value, width, 0.f);
                    for (Index t = first; t < end; ++t) {
                        const Index at = positions[row * index_stride + t] + kv_head * cache.stride[4];
                        read_floats(cache, at, w.key, width);
                        float scores[group];
                        scores_four(w.query, w.key, tree, scores);
                        scores_four(w.query + 4 * width, w.key, tree, scores + 4);
                        read_floats(cache, at + cache.stride[2], w.value, width);
                        accumulate(p, w.value, scores, scale);
                    }
                }
                partials[row * jobs + worker] = p;
            } else {
                std::copy_n(p.sum, group, partials[row * jobs + worker].sum);
            }
        }
    };
    const auto host = [&](Index worker) {
        Workspace workspace;
        run(worker, workspace);
    };
    const bool gate_rows = gate.rank >= 3 && gate.shape[2] == width && gate.stride[2] == 1;
    const auto merge = [&](Index item) {
        const Index row = item / heads, head = item % heads;
        const Index at = (row * heads + head) * width, h = head % group;
        const Index gate_at = row * gate.stride[0] + head * gate.stride[1];
        const auto *p = partials.data() + row * jobs + head / group * chunks;
        float maximum = -std::numeric_limits<float>::infinity(), norm = 0.f, weight[chunks]{};
        for (Index c = 0; c < chunks; ++c)
            if (p[c].sum[h]) maximum = std::max(maximum, p[c].maximum[h]);
        for (Index c = 0; c < chunks; ++c)
            if (p[c].sum[h]) weight[c] = std::exp(p[c].maximum[h] - maximum);
        for (Index c = 0; c < chunks; ++c) {
            if (p[c].sum[h]) norm += weight[c] * p[c].sum[h];
            else weight[c] = 0.f;
        }
        const float inverse = norm ? 1.f / norm : 0.f;
        for (Index j = 0; j < width; ++j) {
            float y = 0.f;
            for (Index c = 0; c < chunks; ++c)
                if (weight[c] != 0.f) y = std::fma(weight[c], p[c].value[h][j], y);
            const float g = gate_rows ? gate.get_at(gate_at + j) : gate.get(at + j);
            out.set(at + j, y * inverse * ftt::sigmoid(g));
        }
    };
    if (!schedule::parallel_accelerator(0, jobs, host)) schedule::parallel_host(0, jobs, host);
    for (Index item = 0; item < rows * heads; ++item) merge(item);
}

inline void attention_unaliased(Args inputs, const Tensor &out, float scale) {
    const auto &query = arg(inputs, 0), &indices = arg(inputs, 1), &cache = arg(inputs, 2);
    const auto &mapping = arg(inputs, 5), &blocks = arg(inputs, 6), &gate = arg(inputs, 8);
    const Index layer = arg(inputs, 7).integer(0), base = mapping.integer(0);
    const Index rows = indices.shape[0], heads = gate.shape[1], width = gate.size() / (rows * heads);
    const Index group = heads / cache.shape[4];
    const auto *indices32 = indices.contiguous && indices.type == Type::i32
        ? reinterpret_cast<const std::int32_t *>(indices.data) : nullptr;
    const auto *indices64 = indices.contiguous && indices.type == Type::i64
        ? reinterpret_cast<const Index *>(indices.data) : nullptr;
    const auto token_at = [&](Index i) -> Index {
        if (indices32) return indices32[i];
        if (indices64) return indices64[i];
        return indices.integer(i);
    };
    const Index length = base + rows;
    thread_local Scratch<Index> offset_storage;
    auto *worker = schedule::team();
    auto offsets = worker ? worker->shared_scratch<Index>(length) : offset_storage.get(length);
    const auto locate = [&](Index i) { offsets[i] = cache_position(cache, blocks, layer, 0, i); };
    if (worker) schedule::parallel_for(length, locate);
    else for (Index i = 0; i < length; ++i) locate(i);
    const auto collect_active = [&](ftt::span<Index> active, Index *counts) {
        for (Index row = 0; row < rows; ++row) {
            const Index limit = base + row + 1, begin = row * indices.width();
            for (Index i = 0; i < indices.width(); ++i) {
                const Index token = token_at(begin + i);
                if (token >= 0 && token < limit) active[begin + counts[row]++] = offsets[token];
            }
        }
    };
    if (rows < prefill_rows && group == 8 && width == 256 && query.contiguous && out.contiguous) {
        thread_local Scratch<Index> active_storage;
        const Index count = rows * indices.width();
        auto memory = worker ? worker->shared_scratch<Index>(count + rows, 5)
                             : active_storage.get(count + rows);
        auto active = memory.first(count);
        auto *counts = memory.data() + count;
        schedule::single([&] {
            std::fill_n(counts, rows, 0);
            collect_active(active, counts);
        });
        attention_group8_decode(query, cache, gate, out, active.data(), counts, indices.width(), rows, heads, scale);
        return;
    }
    const auto online_attention = [&](Index item) {
        const Index row = item / heads, head = item % heads, kv_head = head / group;
        const Index length = base + row + 1, begin = item * width;
        thread_local Scratch<float> storage;
        auto memory = storage.get(3 * width);
        auto *q = memory.data(), *buffer = q + width, *values = buffer + width;
        if (query.contiguous) read_floats(query, begin, q, width);
        else for (Index col = 0; col < width; ++col) q[col] = query.get(begin + col);
        std::fill_n(buffer, width, 0.f);
        float maximum = -std::numeric_limits<float>::infinity(), sum = 0;
        for (Index i = 0; i < indices.width(); ++i) {
            const Index token = token_at(row * indices.width() + i);
            if (token < 0 || token >= length) continue;
            const Index at = offsets[token] + kv_head * cache.stride[4];
            float score;
            {
                read_floats(cache, at, values, width);
                score = dot(q, values, width) * scale;
            }
            const float next = std::max(maximum, score);
            const float carry = sum ? std::exp(maximum - next) : 0;
            const float weight = std::exp(score - next);
            sum = sum * carry + weight;
            maximum = next;
            for (Index col = 0; col < width; ++col) buffer[col] *= carry;
            read_floats(cache, at + cache.stride[2], values, width);
            scale_add(buffer, values, weight, width);
        }
        const float inv = sum ? 1 / sum : 0;
        for (Index col = 0; col < width; ++col) {
            out.set(begin + col, buffer[col] * inv * ftt::sigmoid(gate.get(begin + col)));
        }
    };
    if (rows < prefill_rows) decode_for(rows * heads, online_attention);
    else parallel_sequence(rows * heads, online_attention);
}

[[gnu::noinline]] inline void attention(Args inputs, Args outputs, float scale, bool stage_output = false) {
    const auto &out = *outputs.begin();
    if (!stage_output) return attention_unaliased(inputs, out, scale);

    // The decode planner can reuse the first half of the QG slab. Keep all
    // gate reads ahead of publication to that slab, including in the RVV path.
    thread_local Scratch<float> storage;
    auto *worker = schedule::team();
    auto memory = worker ? worker->shared_scratch<float>(out.size(), 6) : storage.get(out.size());
    auto staged = out;
    staged.data = reinterpret_cast<Byte *>(memory.data());
    attention_unaliased(inputs, staged, scale);
    if (worker) {
        worker->run_parallel(out.size(), [&](Index first, Index end) {
            std::copy_n(memory.data() + first, end - first, out.floats() + first);
        });
    } else {
        std::copy_n(memory.data(), out.size(), out.floats());
    }
}
} // namespace ftt::kernels::strided
