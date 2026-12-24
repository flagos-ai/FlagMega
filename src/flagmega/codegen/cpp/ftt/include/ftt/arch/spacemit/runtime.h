#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <bit>
#include <cerrno>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <unordered_map>
#include <unordered_set>

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "kernels.h"

// Use json-c's stable C ABI. Bianbu provides the runtime library on the
// board without its development header package.
extern "C" {
struct json_object;
json_object *json_object_from_file(const char *);
int json_object_put(json_object *);
int json_object_object_get_ex(const json_object *, const char *, json_object **);
std::size_t json_object_array_length(const json_object *);
json_object *json_object_array_get_idx(const json_object *, std::size_t);
const char *json_object_get_string(json_object *);
std::int64_t json_object_get_int64(const json_object *);
}

namespace ftt::k3 {
namespace fs = std::filesystem;

inline void require(bool condition, std::string message) {
    if (!condition) throw std::runtime_error(std::move(message));
}

class Json {
public:
    explicit Json(json_object *value) : value_(value) {}
    Json operator[](const char *key) const {
        json_object *value = nullptr;
        require(json_object_object_get_ex(value_, key, &value), std::string("missing JSON key: ") + key);
        return Json(value);
    }
    Json operator[](std::size_t index) const {
        auto *value = json_object_array_get_idx(value_, index);
        require(value != nullptr, "JSON index out of range");
        return Json(value);
    }
    bool has(const char *key) const {
        json_object *value = nullptr;
        return json_object_object_get_ex(value_, key, &value);
    }
    std::size_t size() const { return json_object_array_length(value_); }
    std::string text() const {
        const char *string = json_object_get_string(value_);
        require(string != nullptr, "invalid JSON string");
        return string;
    }
    Index integer() const { return json_object_get_int64(value_); }
    Index integer(const char *key) const { return (*this)[key].integer(); }

private:
    json_object *value_;
};

class Document {
public:
    explicit Document(const fs::path &path) : value_(json_object_from_file(path.c_str()), json_object_put) {
        require(value_ != nullptr, "cannot read JSON: " + path.string());
    }
    Json root() const { return Json(value_.get()); }

private:
    std::unique_ptr<json_object, decltype(&json_object_put)> value_;
};

inline constexpr std::size_t huge_page_bytes = 2 * 1024 * 1024;

class Region {
public:
    Region(std::size_t bytes, int fd = -1) : bytes_(bytes), mapped_bytes_(bytes) {
        const int protection = fd < 0 ? PROT_READ | PROT_WRITE : PROT_READ;
        const int flags = fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED;
#if defined(MADV_HUGEPAGE)
        const bool aligned = fd < 0 && bytes >= huge_page_bytes;
        if (aligned) mapped_bytes_ = (bytes + huge_page_bytes - 1) & ~(huge_page_bytes - 1);
        const auto reserve = mapped_bytes_ + (aligned ? huge_page_bytes : 0);
#else
        const auto reserve = mapped_bytes_;
#endif
        data_ = static_cast<Byte *>(mmap(nullptr, reserve, protection, flags, fd, 0));
        if (data_ == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "mmap");
#if defined(MADV_HUGEPAGE)
        if (aligned) {
            const auto prefix = (huge_page_bytes - reinterpret_cast<std::uintptr_t>(data_) % huge_page_bytes)
                                % huge_page_bytes;
            if (prefix) munmap(data_, prefix);
            data_ += prefix;
            munmap(data_ + mapped_bytes_, huge_page_bytes - prefix);
        }
#endif
    }
    Region(std::shared_ptr<Region> backing, std::size_t offset, std::size_t bytes)
        : bytes_(bytes), data_(backing->data() + offset), backing_(std::move(backing)) {}
    void advise_huge_pages() const {
#if defined(MADV_HUGEPAGE)
        if (mapped_bytes_ >= huge_page_bytes) madvise(data_, mapped_bytes_, MADV_HUGEPAGE);
#endif
    }
    Region(const Region &) = delete;
    Region &operator=(const Region &) = delete;
    ~Region() {
        q8_tail_.reset();
        if (!backing_) munmap(data_, mapped_bytes_);
    }
    void register_q8_tail(int cols, int blocks) { q8_tail_.attach(data_, bytes_, cols, blocks); }
    void bind_bf16_ime2(const Byte *canonical, float scale) {
        bf16_ime2_ = {reinterpret_cast<const _Float16 *>(data_),
                     reinterpret_cast<const std::uint16_t *>(canonical), 1.f / scale};
    }
    void bind_bf16_ime2_dual(std::unique_ptr<Region> prefill) {
        if (!prefill->bf16_ime2_.weights) return;
        bf16_ime2_ = prefill->bf16_ime2_;
        bf16_ime2_.q8_decode = reinterpret_cast<const Q8PanelV2 *>(data_);
        bf16_ime2_region_ = std::move(prefill);
    }
    const std::uint16_t *bf16_ime2_panel() const {
        return bf16_ime2_.weights ? dense::tag_bf16_ime2(&bf16_ime2_) : nullptr;
    }
    Byte *data() const { return data_; }
    std::size_t size() const { return bytes_; }

    void bind_dense_q8() { dense_q8_ = true; }
    Byte *panel_pointer() const {
        if (const auto *descriptor = bf16_ime2_panel())
            return reinterpret_cast<Byte *>(const_cast<std::uint16_t *>(descriptor));
        if (dense_q8_) {
            const auto *tagged = tag_dense_q8_panel(reinterpret_cast<const Q8PanelV2 *>(data_));
            return const_cast<Byte *>(static_cast<const Byte *>(tagged));
        }
        return data_;
    }

private:
    std::size_t bytes_, mapped_bytes_ = 0;
    Byte *data_;
    Q8CompactTailRegistration q8_tail_;
    bool dense_q8_ = false;
    dense::BF16Ime2Panel bf16_ime2_;
    std::unique_ptr<Region> bf16_ime2_region_;
    std::shared_ptr<Region> backing_;
};

class WeightArena {
public:
    std::unique_ptr<Region> allocate(std::size_t bytes) {
        constexpr std::size_t chunk = 128 * 1024 * 1024;
        constexpr std::size_t alignment = 64;
        if (!backing_ || bytes > backing_->size() - used_) {
            try {
                const auto rounded = (bytes + huge_page_bytes - 1) & ~(huge_page_bytes - 1);
                backing_ = std::make_shared<Region>(std::max(chunk, rounded));
            } catch (const std::system_error &) {
                return {};
            }
            backing_->advise_huge_pages();
            used_ = 0;
        }
        auto region = std::make_unique<Region>(backing_, used_, bytes);
        used_ += (bytes + alignment - 1) & ~(alignment - 1);
        return region;
    }

private:
    std::shared_ptr<Region> backing_;
    std::size_t used_ = 0;
};

inline bool read_at(int fd, std::uint64_t offset, std::size_t count, Byte *destination) {
    constexpr std::size_t chunk = 8 * 1024 * 1024;
    while (count) {
        const auto n = pread(fd, destination, std::min(count, chunk), offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        destination += n;
        offset += n;
        count -= n;
    }
    return true;
}

class Shard {
public:
    Shard(const fs::path &path, std::uint64_t bytes) : bytes_(bytes) {
        fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd_ >= 0, "cannot open GGUF shard: " + path.string());
        struct stat st{};
        if (fstat(fd_, &st) != 0 || std::uint64_t(st.st_size) != bytes_) {
            close(fd_);
            throw std::runtime_error("unexpected GGUF shard size: " + path.string());
        }
    }
    Shard(const Shard &) = delete;
    Shard &operator=(const Shard &) = delete;
    ~Shard() { close(fd_); }

    Byte *at(std::uint64_t offset, std::uint64_t count) {
        bounds(offset, count);
        if (!mapped_) {
            mapped_ = std::make_unique<Region>(bytes_, fd_);
            madvise(mapped_->data(), mapped_->size(), MADV_RANDOM);
            mapped_->advise_huge_pages();
        }
        return mapped_->data() + offset;
    }

    void read(std::uint64_t offset, std::size_t count, Byte *destination) const {
        bounds(offset, count);
        require(read_at(fd_, offset, count, destination), "could not read GGUF row");
    }

    void discard(std::uint64_t offset, std::size_t count) const {
        bounds(offset, count);
        const auto page = std::uint64_t(sysconf(_SC_PAGESIZE));
        const auto begin = (offset + page - 1) / page * page;
        const auto end = (offset + count) / page * page;
        if (begin >= end) return;
        // Keep boundary pages shared with other tensors intact.
        if (mapped_) madvise(mapped_->data() + begin, end - begin, MADV_DONTNEED);
#if defined(__linux__)
        posix_fadvise(fd_, begin, end - begin, POSIX_FADV_DONTNEED);
#endif
    }

private:
    void bounds(std::uint64_t offset, std::uint64_t count) const {
        require(offset <= bytes_ && count <= bytes_ - offset, "GGUF range exceeds shard");
    }
    int fd_;
    std::uint64_t bytes_;
    std::unique_ptr<Region> mapped_;
};

class Bucket {
public:
    using Launch = int (*)(void **, LaunchContext *, int);
    using Materialize = int (*)(const char *, Byte *, std::uint64_t, Byte *const *);

    Bucket(const fs::path &root, Json codegen)
        : handle_(dlopen((root / codegen["library"].text()).c_str(), RTLD_NOW | RTLD_LOCAL), close_handle),
          layout(codegen["native_runner"]), launch(symbol<Launch>("flagmega_k3_launch")),
          materialize(symbol<Materialize>("flagmega_k3_materialize")) {
        const auto schema = layout["schema"].text();
        require(schema == "flagmega.spacemit-k3-runner/v1" || schema == "flagmega.spacemit-k3-runner/v2",
                "unsupported K3 runner schema");
        const auto abi = symbol<int (*)()>("flagmega_abi_version");
        const auto count = symbol<int (*)()>("flagmega_argument_count");
        require(abi() == 1 && count() == int(layout["arguments"].size()), "native ABI mismatch");
        using BindTails = decltype(&flagmega_k3_bind_q8_compact_tails);
        if (auto bind = reinterpret_cast<BindTails>(dlsym(handle_.get(), "flagmega_k3_bind_q8_compact_tails")))
            bind(&q8_compact_tails);
    }

private:
    static void close_handle(void *handle) { if (handle) dlclose(handle); }

    template <class Function>
    Function symbol(const char *name) {
        if (!handle_) {
            const char *message = dlerror();
            throw std::runtime_error(message ? message : "failed to load native library");
        }
        auto *address = dlsym(handle_.get(), name);
        require(address != nullptr, std::string("missing native symbol: ") + name);
        return reinterpret_cast<Function>(address);
    }

    std::unique_ptr<void, decltype(&close_handle)> handle_;

public:
    Json layout;
    Launch launch;
    Materialize materialize;
};

inline bool dense_q8_panel_enabled(std::string_view encoding, Index rows, Index width) {
    if (encoding == "BF16" && dense::bf16_ime2_tile_width(width, rows)) {
        const auto *setting = std::getenv("FLAGMEGA_K3_Q8_BF16_PANELS");
        return setting && std::string_view(setting) == "1";
    }
    if (encoding == "F32" && dense::router_shape(width, rows)) {
        const auto *setting = std::getenv("FLAGMEGA_K3_Q8_ROUTER_PANEL");
        return setting && std::string_view(setting) == "1";
    }
    return false;
}

template<class Weight>
inline bool quantize_dense_q8_weight(const Weight *source, _Float16 &scale16, std::int8_t *qs) {
    float values[32], peak = 0.f;
    for (int i = 0; i < 32; ++i) {
        if constexpr (std::is_same_v<Weight, float>) values[i] = source[i];
        else values[i] = dense::expand(source[i]);
        if (!std::isfinite(values[i])) return false;
        peak = std::max(peak, std::abs(values[i]));
    }
    const float scale = peak / 127.f;
    if (scale > 65504.f) return false;
    scale16 = static_cast<_Float16>(scale);
    const float rounded_scale = static_cast<float>(scale16);
    for (int i = 0; i < 32; ++i) {
        const float magnitude = rounded_scale ? std::min(127.f, std::abs(values[i]) / rounded_scale) : 0.f;
        const int whole = static_cast<int>(magnitude);
        const float fraction = magnitude - whole;
        const int rounded = whole + (fraction > .5f || (fraction == .5f && (whole & 1)));
        qs[i] = static_cast<std::int8_t>(values[i] < 0.f ? -rounded : rounded);
    }
    return true;
}

template<class Weight>
inline bool pack_dense_q8_tile(Q8PanelV2 *panels, const Weight *source, Index width, int lanes) {
    for (Index block = 0; block < width / 32; ++block) {
        auto &panel = panels[block];
        panel = {};
        for (int lane = 0; lane < lanes; ++lane) {
            std::int8_t qs[32];
            if (!quantize_dense_q8_weight(source + lane * width + block * 32, panel.scale[lane], qs))
                return false;
            std::memcpy(panel.qs[lane / 8][0][lane % 8], qs, 16);
            std::memcpy(panel.qs[lane / 8][1][lane % 8], qs + 16, 16);
        }
    }
    return true;
}

inline void pack_dense_q8_tail(Byte *out, const Q8PanelV2 *last, Index lanes, Index blocks) {
    for (Index lane = 0; lane < lanes; ++lane) {
        for (Index block = 0; block < blocks; ++block, out += q8_block_bytes) {
            const auto &panel = last[block];
            std::memcpy(out, panel.scale + lane, 2);
            std::memcpy(out + 2, panel.qs[lane / 8][0][lane % 8], 16);
            std::memcpy(out + 18, panel.qs[lane / 8][1][lane % 8], 16);
        }
    }
}

class RepackCache {
public:
    RepackCache(Json manifest, bool enabled, bool prepare_only = false) : prepare_only_(prepare_only) {
        if (!enabled) return;
        const auto sections = manifest["sections"];
        for (std::size_t i = 0; i < sections.size(); ++i) {
            const auto section = sections[i];
            if (section["name"].text() != "rdata.index") continue;
            const auto digest = section["sha256"].text();
            if (digest.size() != 64 || digest.find_first_not_of("0123456789abcdef") != std::string::npos) return;
            const char *configured = std::getenv("FLAGMEGA_K3_REPACK_CACHE");
            if (configured && !*configured) return;
            fs::path cache_root;
            if (configured) {
                cache_root = fs::path(configured);
            } else if (const char *xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
                cache_root = fs::path(xdg) / "flagmega" / "k3";
            } else if (const char *home = std::getenv("HOME"); home && *home) {
                cache_root = fs::path(home) / ".cache" / "flagmega" / "k3";
            } else {
                return;
            }
            directory_ = cache_root / digest;
            std::error_code error;
            fs::create_directories(directory_ / "panels-v2", error);
            enabled_ = !error;
            return;
        }
    }

    bool enabled() const { return enabled_; }
    std::unique_ptr<Region> allocate_weight(std::size_t bytes) { return arena_.allocate(bytes); }

    std::unique_ptr<Region> pack(Json entry, const Byte *source, std::string_view encoding) {
        if (!enabled_) return {};
        const auto shape = entry["shape"];
        if (shape.size() < 2 || shape.size() > 3) return {};
        const Index experts = shape.size() == 3 ? shape[std::size_t{0}].integer() : 1;
        const Index rows = shape[shape.size() - 2].integer(), width = shape[shape.size() - 1].integer();
        const bool bf16 = encoding == "BF16", f32 = encoding == "F32";
        const bool dense_panel = bf16 || f32;
        if (dense_panel ? (shape.size() != 2 || (f32 && !dense::router_shape(width, rows)))
                        : (encoding != "Q4_K" && encoding != "Q8_0")) return {};
        const Index block = encoding == "Q4_K" ? 144 : encoding == "Q8_0" ? 34 : 1;
        if (experts <= 0 || rows <= 0 || width <= 0 || width % block) return {};
        const bool dense_q8 = dense_panel && dense_q8_panel_enabled(encoding, rows, width);
        const auto bf16_scale = bf16 && source
            ? dense::bf16_ime2_weight_scale(reinterpret_cast<const std::uint16_t *>(source), width, rows) : 0.f;
        auto panel = pack_panel(entry, source, encoding, experts, rows, width, block,
                                dense_q8, dense_q8 ? 0.f : bf16_scale);
        if (panel && dense_q8 && bf16_scale) {
            auto prefill = pack_panel(entry, source, encoding, experts, rows, width, block, false, bf16_scale);
            if (!prefill) return {};
            panel->bind_bf16_ime2_dual(std::move(prefill));
        }
        return panel;
    }

private:
    std::unique_ptr<Region> pack_panel(Json entry, const Byte *source, std::string_view encoding,
                                       Index experts, Index rows, Index width, Index block,
                                       bool dense_q8, float bf16_scale) {
        const bool bf16 = encoding == "BF16", f32 = encoding == "F32";
        const bool dense_panel = bf16 || f32, q8_panel = dense_q8 || encoding == "Q8_0";
        const bool outer_bf16 = bf16 && dense::bf16_outer_width(width, rows);
        const Index lanes_per_tile = encoding == "Q4_K" ? q4_panel_n : q8_panel ? q8_panel_n
                                   : f32 ? dense::F32Panel::width : bf16_scale ? dense::bf16_ime2_tile_width(width, rows)
                                   : dense::bf16_tile_width(width, rows);
        const Index tile_count = (rows + lanes_per_tile - 1) / lanes_per_tile;
        const Index blocks = width / (dense_q8 ? 32 : block);
        const Index item = bf16 ? 2 : f32 ? 4 : 1;
        const Index panel_bytes = encoding == "Q4_K" ? sizeof(Q4PanelV2)
            : q8_panel ? sizeof(Q8PanelV2) : lanes_per_tile * item;
        const Index tile_bytes = blocks * panel_bytes;
        const auto tail_bytes = q8_panel && entry["shape"].size() == 2 ? q8_hc_down_tail_bytes(rows, blocks) : 0;
        const Index bytes = dense_panel && !dense_q8
            ? (bf16_scale ? dense::bf16_ime2_panel_bytes(width, rows)
                          : bf16 ? dense::bf16_panel_bytes(width, rows) : dense::f32_panel_bytes(width, rows))
            : experts * tile_count * tile_bytes + tail_bytes;
        const auto directory = directory_ / (dense_q8 ? "panels-v9"
            : tail_bytes || outer_bf16 || bf16_scale ? "panels-v8"
            : q8_panel ? "panels-v2" : dense_panel ? "panels-v5" : "panels-v3");
        if (encoding != "Q8_0" || tail_bytes) {
            std::error_code error;
            fs::create_directories(directory, error);
            if (error) return {};
        }
        const auto path = directory / (std::to_string(entry.integer("offset")) + ".bin");
        const auto load_panel = [&] {
            auto panel = open_panel(path, bytes);
            if (panel && tail_bytes && !prepare_only_) panel->register_q8_tail(rows, blocks);
            if (panel && dense_q8) panel->bind_dense_q8();
            if (panel && bf16_scale) panel->bind_bf16_ime2(source, bf16_scale);
            return panel;
        };
        if (auto existing = load_panel()) return existing;
        if (!source) return {};
        CacheWriteLock lock(directory);
        if (!lock.acquired()) return {};
        if (auto existing = load_panel()) return existing;

        const auto temporary = path.string() + ".tmp";
        // Only a current lock holder can have a live staging file. Reclaim an
        // interrupted write before checking free space for this panel.
        if (unlink(temporary.c_str()) != 0 && errno != ENOENT) return {};
        std::error_code error;
        const auto space = fs::space(directory, error);
        if (!error && space.available < std::uintmax_t(bytes)) return {};
        const int fd = open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd < 0) return {};
        bool ok = true;
        try {
            Scratch<Q4PanelV2> q4;
            Scratch<Q8PanelV2> q8;
            Scratch<std::uint16_t> bf16_tile;
            Scratch<_Float16> fp16_tile;
            Scratch<float> f32_tile;
            for (Index expert = 0; ok && expert < experts; ++expert) {
                for (Index tile = 0; ok && tile < tile_count; ++tile) {
                    const Index first = tile * lanes_per_tile;
                    const Index lanes = std::min<Index>(lanes_per_tile, rows - first);
                    const Byte *data = source + (expert * rows + first) * width * item;
                    if (encoding == "Q4_K") {
                        auto panel = q4.get(blocks);
                        for (Index b = 0; b < blocks; ++b) pack_q4(panel[b], data + b * block, width, lanes);
                        ok = write_all(fd, panel.data(), tile_bytes);
                    } else if (dense_q8) {
                        auto panel = q8.get(blocks);
                        ok = bf16
                            ? pack_dense_q8_tile(panel.data(), reinterpret_cast<const std::uint16_t *>(data), width, lanes)
                            : pack_dense_q8_tile(panel.data(), reinterpret_cast<const float *>(data), width, lanes);
                        if (ok) ok = write_all(fd, panel.data(), tile_bytes);
                    } else if (encoding == "Q8_0") {
                        auto panel = q8.get(blocks);
                        for (Index b = 0; b < blocks; ++b) pack_q8(panel[b], data + b * block, width, lanes);
                        ok = write_all(fd, panel.data(), tile_bytes);
                    } else if (bf16_scale) {
                        auto panel = fp16_tile.get(width * lanes);
                        dense::pack_bf16_ime2_tile(panel.data(), reinterpret_cast<const std::uint16_t *>(data),
                                                   width, lanes_per_tile, lanes, bf16_scale);
                        ok = write_all(fd, panel.data(), panel.size_bytes());
                    } else if (bf16) {
                        auto panel = bf16_tile.get(width * lanes);
                        dense::pack_bf16_tile(panel.data(), reinterpret_cast<const std::uint16_t *>(data), width, rows, first, lanes);
                        ok = write_all(fd, panel.data(), panel.size_bytes());
                    } else {
                        auto panel = f32_tile.get(width * lanes);
                        dense::pack_dense(panel.data(), reinterpret_cast<const float *>(data), width, lanes);
                        ok = write_all(fd, panel.data(), panel.size_bytes());
                    }
                }
            }
            if (ok && tail_bytes) {
                if (dense_q8) {
                    Scratch<Byte> tail;
                    auto compact = tail.get(tail_bytes);
                    pack_dense_q8_tail(compact.data(), q8.get(blocks).data(), rows - q8_hc_down_cols, blocks);
                    ok = write_all(fd, compact.data(), tail_bytes);
                } else {
                    ok = write_all(fd, source + q8_hc_down_cols * width, tail_bytes);
                }
            }
            if (ok && bf16 && !dense_q8 && !bf16_scale && dense::ime2_bf16_shape(width, rows)) {
                const auto *raw = reinterpret_cast<const std::uint16_t *>(source);
                const auto scale = dense::ime2_weight_scale(raw, width * rows);
                const float output_scale = scale ? 1.f / scale : 0.f;
                if (!scale) {
                    ok = lseek(fd, bytes - sizeof(float), SEEK_SET) >= 0;
                } else {
                    Scratch<_Float16> scratch;
                    for (Index col = 0; ok && col < rows; col += dense::ime_cols) {
                        const int lanes = std::min<Index>(dense::ime_cols, rows - col);
                        auto tile = scratch.get(width * lanes);
                        dense::pack_ime2(tile.data(), raw + col * width, width, lanes, scale);
                        ok = write_all(fd, tile.data(), tile.size_bytes());
                    }
                }
                if (ok) ok = write_all(fd, &output_scale, sizeof(output_scale));
            }
            if (ok && f32 && !dense_q8) {
                const auto *raw = reinterpret_cast<const float *>(source);
                const float scale = dense::ime2_weight_scale(raw, width * rows);
                const float output_scale = scale ? 1.f / scale : 0.f;
                if (!scale) {
                    ok = lseek(fd, bytes - sizeof(float), SEEK_SET) >= 0;
                } else {
                    Scratch<_Float16> scratch;
                    auto tile = scratch.get(width * dense::ime_cols);
                    const auto write_component = [&]<bool Low>() {
                        for (Index col = 0; ok && col < rows; col += dense::ime_cols) {
                            dense::pack_ime2<Low>(tile.data(), raw + col * width, width, dense::ime_cols, scale);
                            ok = write_all(fd, tile.data(), tile.size_bytes());
                        }
                    };
                    write_component.template operator()<false>();
                    write_component.template operator()<true>();
                }
                if (ok) ok = write_all(fd, &output_scale, sizeof(output_scale));
            }
            if (ok) ok = fsync(fd) == 0;
        } catch (...) {
            close(fd);
            unlink(temporary.c_str());
            throw;
        }
        if (close(fd) != 0) ok = false;
        if (ok) ok = rename(temporary.c_str(), path.c_str()) == 0;
        if (!ok) {
            unlink(temporary.c_str());
            return {};
        }
        return load_panel();
    }

    class CacheWriteLock {
    public:
        explicit CacheWriteLock(const fs::path &directory) : fd_(open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)) {
            if (fd_ < 0) return;
            int result;
            do { result = flock(fd_, LOCK_EX); } while (result != 0 && errno == EINTR);
            locked_ = result == 0;
        }
        CacheWriteLock(const CacheWriteLock &) = delete;
        CacheWriteLock &operator=(const CacheWriteLock &) = delete;
        ~CacheWriteLock() { if (fd_ >= 0) close(fd_); }
        bool acquired() const { return locked_; }

    private:
        int fd_;
        bool locked_ = false;
    };

    static bool write_all(int fd, const void *data, std::size_t size) {
        const auto *source = static_cast<const Byte *>(data);
        while (size) {
            const auto written = write(fd, source, size);
            if (written < 0 && errno == EINTR) continue;
            if (written <= 0) return false;
            source += written;
            size -= written;
        }
        return true;
    }

    std::unique_ptr<Region> open_panel(const fs::path &path, Index bytes) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return {};
        struct stat st{};
        std::unique_ptr<Region> result;
        try {
            if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size == bytes) {
                if (!prepare_only_) {
                    result = allocate_weight(bytes);
                    if (result && !read_at(fd, 0, bytes, result->data())) result.reset();
#if defined(__linux__)
                    if (result) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                }
                if (!result) result = std::make_unique<Region>(bytes, fd);
            }
        } catch (...) {
            close(fd);
            throw;
        }
        close(fd);
        return result;
    }

    fs::path directory_;
    WeightArena arena_;
    bool prepare_only_;
    bool enabled_ = false;
};

class Readonly {
public:
    Readonly(Json index, const fs::path &model, const Bucket &decode, const Bucket &prefill,
             Json manifest, bool prepare_only) {
        const bool has_panels = decode.layout["schema"].text() == "flagmega.spacemit-k3-runner/v2";
        RepackCache cache(manifest, has_panels, prepare_only);
        if (prepare_only) require(cache.enabled(), "repack cache is unavailable for this artifact or directory");
        const auto in_layout = [](Json layout, const char *field, const std::string &key) {
            if (!layout.has(field)) return false;
            const auto entries = layout[field];
            for (std::size_t i = 0; i < entries.size(); ++i) {
                if (entries[i].text() == key) return true;
            }
            return false;
        };
        require(index["digest_kind"].text() == "sha256-external-gguf/v1", "expected external GGUF readonly index");
        const auto sources = index["external_sources"];
        for (std::size_t i = 0; i < sources.size(); ++i) {
            const auto source = sources[i];
            const auto file = source["file"].text();
            require(fs::path(file).filename() == file, "invalid GGUF shard filename");
            by_name_[file] = shards_.size();
            shards_.push_back(std::make_unique<Shard>(model / file, source.integer("nbytes")));
        }
        const auto entries = index["entries"];
        const auto span = index.integer("segment_nbytes");
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const auto entry = entries[i];
            const auto size = entry.integer("nbytes"), offset = entry.integer("offset");
            require(offset >= 0 && size > 0 && offset <= span && size <= span - offset, "invalid readonly span");
            const auto key = entry["key"].text();
            // Both launchers share this readonly arena.
            if (in_layout(decode.layout, "unused_readonly", key) && in_layout(prefill.layout, "unused_readonly", key)) {
                // Older launchers still resolve the unused operand at its exact base.
                require(entries_.emplace(offset, Entry{nullptr, 0, false, nullptr}).second,
                        "duplicate readonly offset");
                continue;
            }
            Byte *data;
            bool compact = false;
            std::string encoding;
            if (entry.has("recipe")) {
                const auto sources = entry["inputs"];
                if (in_layout(decode.layout, "compact_readonly", key) && sources.size() == 1) {
                    const auto source = sources[std::size_t{0}];
                    compact = source["ggml_type"].text() == "BF16" && source["transform"].text() == "identity"
                              && source.integer("tensor_nbytes") * 2 == size;
                }
                if (compact) {
                    const auto source = sources[std::size_t{0}];
                    if (auto region = prepare_only ? nullptr : cache.allocate_weight(size / 2)) {
                        auto &shard = *shards_.at(source.integer("shard_index"));
                        shard.read(source.integer("tensor_offset"), region->size(), region->data());
                        data = region->data();
                        materialized_.push_back(std::move(region));
                    } else {
                        data = tensor(source);
                    }
                    encoding = "BF16";
                } else {
                    auto allocated = std::make_unique<Region>(size);
                    std::vector<Byte *> inputs;
                    for (std::size_t j = 0; j < sources.size(); ++j) inputs.push_back(tensor(sources[j]));
                    const auto dtype = entry["dtype"].text();
                    const int item = dtype == "float32" ? 4 : 2;
                    require(decode.materialize(key.c_str(), allocated->data(), size / item, inputs.data()) == 0,
                            "unsupported constant recipe: " + key);
                    data = allocated->data();
                    if (dtype == "float32") encoding = "F32";
                    materialized_.push_back(std::move(allocated));
                }
            } else {
                data = tensor(entry);
                if (entry["transform"].text() == "identity" && key.find("token_embd") == std::string::npos) {
                    encoding = entry["ggml_type"].text();
                }
            }
            auto panel = cache.pack(entry, data, encoding);
            if (prepare_only && entry["shape"].size() >= 2 &&
                (encoding == "Q4_K" || encoding == "Q8_0" ||
                 (encoding == "BF16" && entry["shape"].size() == 2))) {
                require(bool(panel), "could not prepare repack cache entry: " + key);
            }
            const auto shape = entry["shape"];
            if (!panel && !prepare_only && has_panels && encoding == "F32" &&
                shape.size() == 3 && shape[std::size_t{0}].integer() % 8 == 0 &&
                shape[1].integer() == 1 && shape[2].integer() == 4) {
                // GDN convolution weights grouped by eight channels, then by tap.
                panel = std::make_unique<Region>(size);
                const auto *original = reinterpret_cast<const float *>(data);
                auto *packed = reinterpret_cast<float *>(panel->data());
                for (Index channel = 0; channel < shape[std::size_t{0}].integer(); channel += 8)
                    for (Index tap = 0; tap < 4; ++tap)
                        for (Index lane = 0; lane < 8; ++lane)
                            packed[channel * 4 + tap * 8 + lane] = original[(channel + lane) * 4 + tap];
            }
            if (!panel && !prepare_only && has_panels && shape.size() == 2) {
                if (encoding == "Q8_0") {
                    const auto cols = shape[std::size_t{0}].integer(), stride = shape[1].integer();
                    const auto blocks = stride / q8_block_bytes;
                    const auto tail_bytes = q8_hc_down_tail_bytes(cols, blocks);
                    if (stride % q8_block_bytes == 0 && tail_bytes) {
                        panel = cache.allocate_weight(q8_hc_down_panel_bytes + tail_bytes);
                        if (panel) {
                            auto *packed = reinterpret_cast<Q8PanelV2 *>(panel->data());
                            for (Index col = 0; col < cols; col += q8_panel_n)
                                for (Index b = 0; b < blocks; ++b)
                                    pack_q8(packed[col / q8_panel_n * blocks + b],
                                            data + col * stride + b * q8_block_bytes, stride,
                                            std::min<Index>(cols - col, q8_panel_n));
                            std::memcpy(panel->data() + q8_hc_down_panel_bytes, data + q8_hc_down_cols * stride, tail_bytes);
                            panel->register_q8_tail(cols, blocks);
                        }
                    }
                } else {
                    panel = dense_panel_in_memory(shape, data, encoding);
                }
            }
            if (!prepare_only && (panel || compact) && (compact || !entry.has("recipe"))) {
                const auto source = compact ? entry["inputs"][std::size_t{0}] : entry;
                shards_.at(source.integer("shard_index"))->discard(source.integer("tensor_offset"),
                                                                  source.integer("tensor_nbytes"));
            }
            Byte *panel_address = panel ? panel->panel_pointer() : nullptr;
            if (panel && panel_address == panel->data() && encoding == "BF16" && shape.size() == 2 &&
                dense::bf16_outer_width(shape[1].integer(), shape[std::size_t{0}].integer())) {
                const auto *tagged = dense::tag_bf16_outer(reinterpret_cast<const std::uint16_t *>(panel_address));
                panel_address = reinterpret_cast<Byte *>(const_cast<std::uint16_t *>(tagged));
            }
            if (panel) panel_by_pointer_[data] = panel_address;
            if (compact) compact_by_pointer_.insert(data);
            require(entries_.emplace(offset, Entry{data, std::uint64_t(size), compact, std::move(panel), panel_address}).second,
                    "duplicate readonly offset");
        }
    }

    Shard &shard(const std::string &name) { return *shards_.at(by_name_.at(name)); }

    Byte *at(std::uint64_t offset) const {
        if (offset == shared_pool_request) return reinterpret_cast<Byte *>(&arch::thread_pool());
        const auto tag = offset & (compact_readonly_tag | panel_readonly_tag);
        offset &= ~(compact_readonly_tag | panel_readonly_tag);
        if (offset & pointer_readonly_tag) {
            auto *data = reinterpret_cast<Byte *>(std::uintptr_t(offset & ~pointer_readonly_tag));
            if (tag == compact_readonly_tag) return compact_by_pointer_.contains(data) ? data : nullptr;
            const auto panel = panel_by_pointer_.find(data);
            return panel == panel_by_pointer_.end() ? nullptr : panel->second;
        }
        if (tag) {
            const auto entry = entries_.find(offset);
            if (entry == entries_.end()) return nullptr;
            if (tag == compact_readonly_tag) return entry->second.compact ? entry->second.data : nullptr;
            return entry->second.panel_address;
        }
        auto entry = entries_.upper_bound(offset);
        require(entry != entries_.begin(), "unmapped readonly offset");
        --entry;
        const auto relative = offset - entry->first;
        if (relative == 0 && entry->second.data == nullptr) return nullptr;
        require(relative < entry->second.size, "readonly offset lies in padding");
        return entry->second.data + (entry->second.compact ? relative / 2 : relative);
    }

private:
    Byte *tensor(Json entry) {
        const auto bytes = entry.integer("tensor_nbytes");
        auto *source = shards_.at(entry.integer("shard_index"))->at(entry.integer("tensor_offset"), bytes);
        const auto transform = entry["transform"].text();
        if (transform == "identity") return source;
        require(transform == "subtract_one" || transform == "log_neg", "unknown GGUF transform");
        const auto encoding = entry["ggml_type"].text();
        require(encoding == "F32" || encoding == "BF16", "unsupported transformed GGUF dtype");
        auto region = std::make_unique<Region>(bytes);
        const Type type = encoding == "F32" ? Type::f32 : Type::bf16;
        Tensor in(source, type, {}, {}), out(region->data(), type, {}, {});
        const Index count = bytes / (type == Type::f32 ? 4 : 2);
        for (Index i = 0; i < count; ++i) {
            const float x = in.get_at(i);
            if (transform == "log_neg") require(x < 0, "invalid GGUF decay coefficient");
            out.set_at(i, transform == "log_neg" ? std::log(-x) : x - 1);
        }
        auto *result = region->data();
        materialized_.push_back(std::move(region));
        return result;
    }

    static std::unique_ptr<Region> dense_panel_in_memory(Json shape, const Byte *source,
                                                         std::string_view encoding) {
        const Index n = shape[std::size_t{0}].integer(), k = shape[std::size_t{1}].integer();
        if (n <= 0 || k <= 0) return {};
        if (dense_q8_panel_enabled(encoding, n, k)) {
            const Index blocks = k / 32, tiles = (n + q8_panel_n - 1) / q8_panel_n;
            const auto bytes = tiles * blocks * sizeof(Q8PanelV2);
            const auto tail_bytes = q8_hc_down_tail_bytes(n, blocks);
            auto region = std::make_unique<Region>(bytes + tail_bytes);
            auto *packed = reinterpret_cast<Q8PanelV2 *>(region->data());
            bool ok = true;
            for (Index tile = 0; ok && tile < tiles; ++tile) {
                const Index first = tile * q8_panel_n;
                const auto lanes = std::min<Index>(q8_panel_n, n - first);
                auto *dest = packed + tile * blocks;
                ok = encoding == "BF16"
                    ? pack_dense_q8_tile(dest, reinterpret_cast<const std::uint16_t *>(source) + first * k, k, lanes)
                    : pack_dense_q8_tile(dest, reinterpret_cast<const float *>(source) + first * k, k, lanes);
            }
            if (ok) {
                if (tail_bytes) {
                    pack_dense_q8_tail(region->data() + bytes, packed + (tiles - 1) * blocks,
                                       n - q8_hc_down_cols, blocks);
                    region->register_q8_tail(n, blocks);
                }
                region->bind_dense_q8();
                if (encoding == "BF16")
                    region->bind_bf16_ime2_dual(pack_dense_memory<std::uint16_t>(source, k, n));
                return region;
            }
        }
        if (encoding == "F32" && dense::router_shape(k, n)) return pack_dense_memory<float>(source, k, n);
        if (encoding == "BF16") return pack_dense_memory<std::uint16_t>(source, k, n);
        return {};
    }

    template<class Weight>
    static std::unique_ptr<Region> pack_dense_memory(const Byte *source, int k, int n) {
        constexpr bool bf16 = std::is_same_v<Weight, std::uint16_t>;
        const auto count = std::size_t(k) * n;
        const auto *raw = reinterpret_cast<const Weight *>(source);
        if constexpr (bf16) {
            if (const float scale = dense::bf16_ime2_weight_scale(raw, k, n)) {
                auto region = std::make_unique<Region>(dense::bf16_ime2_panel_bytes(k, n));
                const int width = dense::bf16_ime2_tile_width(k, n);
                auto *dst = reinterpret_cast<_Float16 *>(region->data());
                arch::parallel_for((n + width - 1) / width, [&](Index i) {
                    const int col = i * width;
                    const auto at = std::size_t(col) * k;
                    dense::pack_bf16_ime2_tile(dst + at, raw + at, k, width, std::min(width, n - col), scale);
                });
                region->bind_bf16_ime2(source, scale);
                return region;
            }
        }
        auto region = std::make_unique<Region>(bf16 ? dense::bf16_panel_bytes(k, n) : dense::f32_panel_bytes(k, n));
        auto *dst = reinterpret_cast<Weight *>(region->data());
        const int tile_width = bf16 ? dense::bf16_tile_width(k, n) : dense::DensePanel<Weight>::width;
        arch::parallel_for((n + tile_width - 1) / tile_width, [&](Index i) {
            const int col = i * tile_width;
            const auto at = std::size_t(col) * k;
            const int lanes = std::min(tile_width, n - col);
            if constexpr (bf16) dense::pack_bf16_tile(dst + at, raw + at, k, n, col, lanes);
            else dense::pack_dense(dst + at, raw + at, k, lanes);
        });
        if constexpr (bf16) {
            if (dense::ime2_bf16_shape(k, n)) {
                const float scale = dense::ime2_weight_scale(raw, count);
                const float output_scale = scale ? 1.f / scale : 0.f;
                std::memcpy(dst + 2 * count, &output_scale, sizeof(output_scale));
                if (scale) {
                    auto *extra = reinterpret_cast<_Float16 *>(dst + count);
                    arch::parallel_for((n + dense::ime_cols - 1) / dense::ime_cols, [&](Index i) {
                        const int col = i * dense::ime_cols;
                        dense::pack_ime2(extra + std::size_t(col) * k, raw + std::size_t(col) * k, k,
                                         std::min(dense::ime_cols, n - col), scale);
                    });
                }
            }
        } else if (dense::router_shape(k, n)) {
            const float scale = dense::ime2_weight_scale(raw, count);
            const float output_scale = scale ? 1.f / scale : 0.f;
            auto *extra = reinterpret_cast<_Float16 *>(dst + count);
            std::memcpy(extra + 2 * count, &output_scale, sizeof(output_scale));
            if (scale) {
                arch::parallel_for(n / dense::ime_cols, [&](Index i) {
                    const int col = i * dense::ime_cols;
                    const auto at = std::size_t(col) * k;
                    dense::pack_ime2<false>(extra + at, raw + at, k, dense::ime_cols, scale);
                    dense::pack_ime2<true>(extra + count + at, raw + at, k, dense::ime_cols, scale);
                });
            }
        }
        return region;
    }

    struct Entry {
        Byte *data;
        std::uint64_t size;
        bool compact;
        std::unique_ptr<Region> panel;
        Byte *panel_address = nullptr;
    };
    std::map<std::string, std::size_t> by_name_;
    std::vector<std::unique_ptr<Shard>> shards_;
    std::vector<std::unique_ptr<Region>> materialized_;
    std::map<std::uint64_t, Entry> entries_;
    std::unordered_map<Byte *, Byte *> panel_by_pointer_;
    std::unordered_set<Byte *> compact_by_pointer_;
};

class Runtime {
public:
    Runtime(const fs::path &artifact, const fs::path &model, bool prepare_only = false)
        : manifest_(artifact / "artifact.json"), index_(artifact / "assets/rdata.index.json"),
          staging_(manifest_.root()["host_staging"]), eos_(staging_.integer("eos_token_id")) {
        const auto buckets = manifest_.root()["buckets"];
        for (std::size_t i = 0; i < buckets.size(); ++i) {
            const auto bucket = buckets[i];
            auto executable = std::make_unique<Bucket>(artifact, bucket["codegen"]);
            if (!prepare_only) allocate(*executable);
            if (bucket["id"].text() == "decode") decode_ = std::move(executable);
            else if (bucket["id"].text() == "prefill") {
                if (bucket.has("ranges")) {
                    const auto ranges = bucket["ranges"];
                    if (ranges.has("tokens") && ranges["tokens"].size() >= 2)
                        max_batch_ = std::max<Index>(1, ranges["tokens"][std::size_t{1}].integer());
                }
                prefill_ = std::move(executable);
            }
        }
        require(decode_ && prefill_, "K3 runner requires decode and prefill buckets");
        require(decode_->layout["schema"].text() == prefill_->layout["schema"].text(),
                "K3 buckets use different readonly layouts");
        readonly_ = std::make_unique<Readonly>(index_.root(), model, *decode_, *prefill_, manifest_.root(), prepare_only);
        const auto token = staging_["token_embedding"];
        require(token["ggml_type"].text() == "Q8_0", "expected Q8_0 token embeddings");
        const auto tables = staging_["tables"];
        require(tables.size() == 1 && tables[std::size_t{0}]["ggml_type"].text() == "IQ4_NL",
                "expected one IQ4_NL PLE table");
        if (!prepare_only) reset();
    }

    void reset() {
        for (auto &[name, region] : buffers_) {
            if (name.starts_with("gdn_state.") || name.starts_with("paged_state.") ||
                name.starts_with("qsa_index_state.") || name.starts_with("ple_history_")) {
                std::memset(region->data(), 0, region->size());
            }
            if (name.ends_with(".block_table")) {
                auto *pages = reinterpret_cast<std::int32_t *>(region->data());
                for (unsigned i = 0; i < region->size() / 4; ++i) pages[i] = i;
            }
        }
        history_.assign(staging_.integer("ngram_size") - 1, eos_);
    }

    Index max_batch() const { return max_batch_; }

    int step(const std::vector<int> &tokens, std::vector<std::uint64_t> *timing = nullptr) {
        require(tokens.size() >= 1 && Index(tokens.size()) <= max_batch_, "invalid token batch");
        Bucket &bucket = tokens.size() == 1 ? *decode_ : *prefill_;
        const auto args = bucket.layout["arguments"];
        std::vector<void *> pointers(args.size());
        for (std::size_t i = 0; i < args.size(); ++i) {
            const auto arg = args[i];
            if (arg["role"].text() == "pool" && arg["storage"].text() == "rdata") continue;
            pointers[i] = buffers_.at(buffer_name(arg))->data();
        }
        const auto input = bucket_argument(args, "input_ids");
        std::copy(tokens.begin(), tokens.end(), static_cast<std::int32_t *>(pointers[input]));
        stage(tokens, args, pointers);
        if (timing) timing->assign(2 * bucket.layout["operators"].size(), 0);
        LaunchContext context{readonly_.get(), resolve, timing ? timing->data() : nullptr};
        require(bucket.launch(pointers.data(), &context, tokens.size()) == 0, "native launch failed");
        require(context.ordinal == bucket.layout["operators"].size(), "native operator count mismatch");
        const auto table = staging_["tables"][std::size_t{0}];
        const auto history_param = positional_argument(args, "parameter", table.integer("history_parameter_index"));
        const auto history_result = positional_argument(args, "result", table.integer("next_history_output_index"));
        std::memcpy(pointers[history_param], pointers[history_result], args[history_result].integer("nbytes"));
        const auto logits_index = positional_argument(args, "result", 0);
        const auto next_index = positional_argument(args, "result", 1);
        const auto logits = args[logits_index];
        vocab_ = logits["shape"][logits["shape"].size() - 1].integer();
        const auto total_rows = logits.integer("nbytes") / (vocab_ * sizeof(float));
        const auto last = total_rows == 1 ? 0 : tokens.size() - 1;
        logits_ = static_cast<const float *>(pointers[logits_index]) + last * vocab_;
        return static_cast<const std::int32_t *>(pointers[next_index])[last];
    }

    const float *logits() const { return logits_; }
    Index vocab() const { return vocab_; }

private:
    static Byte *resolve(void *context, std::uint64_t offset) {
        return static_cast<Readonly *>(context)->at(offset);
    }

    static std::string buffer_name(Json arg) {
        if (arg["role"].text() == "pool") return "pool:" + arg["storage"].text();
        return arg["buffer"].text();
    }

    static std::size_t bucket_argument(Json args, const std::string &name) {
        for (std::size_t i = 0; i < args.size(); ++i) if (args[i]["name"].text() == name) return i;
        throw std::runtime_error("missing native argument: " + name);
    }

    static std::size_t positional_argument(Json args, std::string_view role, Index index) {
        for (std::size_t i = 0; i < args.size(); ++i) {
            const auto arg = args[i];
            if (arg["role"].text() == role && arg.integer("value_index") == index) return i;
        }
        throw std::runtime_error("missing positional native argument");
    }

    void allocate(const Bucket &bucket) {
        const auto args = bucket.layout["arguments"];
        for (std::size_t i = 0; i < args.size(); ++i) {
            const auto arg = args[i];
            if (arg["role"].text() == "pool" && arg["storage"].text() == "rdata") continue;
            const auto name = buffer_name(arg);
            const auto size = std::size_t(arg.integer("nbytes"));
            auto &region = buffers_[name];
            if (!region || region->size() < size) {
                region = std::make_unique<Region>(size);
                region->advise_huge_pages();
            }
        }
    }

    Shard &staging_shard(Index index) {
        return readonly_->shard(staging_["sources"][std::size_t(index)]["file"].text());
    }

    void stage(const std::vector<int> &tokens, Json args, const std::vector<void *> &pointers) {
        const auto embedding = staging_["token_embedding"];
        const auto table = staging_["tables"][std::size_t{0}];
        const Index token_bytes = embedding.integer("row_bytes"), ple_bytes = table.integer("row_bytes");
        const auto head_count = staging_.integer("ngram_heads");
        const auto heads_per_ngram = staging_.integer("heads_per_ngram");
        const auto multipliers = table["multipliers"], sizes = table["sizes"], offsets = table["offsets"];
        auto *ple_out = static_cast<float *>(pointers[positional_argument(args, "parameter", table.integer("rows_parameter_index"))]);
        auto *token_out = static_cast<float *>(pointers[positional_argument(args, "parameter", embedding.integer("rows_parameter_index"))]);
        auto &embedding_shard = staging_shard(embedding.integer("source"));
        const auto embedding_offset = embedding.integer("offset");
        const Index token_width = token_bytes / 34 * 32, ple_width = ple_bytes / 18 * 32;
        require(head_count == Index(history_.size()) * heads_per_ngram, "inconsistent PLE staging dimensions");
        thread_local Scratch<Index> staging_rows;
        thread_local Scratch<int> staging_history;
        auto batch = staging_rows.get(tokens.size() * head_count);
        auto history = staging_history.get(history_.size());
        std::copy(history_.begin(), history_.end(), history.begin());
        const Index vocabulary = embedding.integer("nbytes") / token_bytes;
        for (Index i = 0; i < Index(tokens.size()); ++i) {
            const auto token = tokens[i];
            require(token >= 0 && token < vocabulary, "token outside embedding");
            std::uint64_t mixed = std::uint64_t(token) * multipliers[std::size_t{0}].integer();
            bool boundary = false;
            for (std::size_t distance = 1; distance <= history.size(); ++distance) {
                const Index prior = history[history.size() - distance];
                boundary |= prior == eos_;
                mixed ^= std::uint64_t(boundary ? eos_ : prior) * multipliers[distance].integer();
                for (Index local = 0; local < heads_per_ngram; ++local) {
                    const std::size_t head = (distance - 1) * heads_per_ngram + local;
                    const auto size = sizes[head].integer();
                    const Index rem = std::bit_cast<Index>(mixed) % size;
                    const Index row = (rem < 0 ? rem + size : rem) + offsets[head].integer();
                    batch[i * head_count + head] = row;
                }
            }
            if (!history.empty()) {
                std::rotate(history.begin(), history.begin() + 1, history.end());
                history.back() = token;
            }
        }
        const auto ple_shards = table["shards"];
        if (tokens.size() == 1) {
            arch::parallel_for_dynamic(head_count + 1, [&](Index head) {
                thread_local Scratch<Byte> storage;
                if (head == head_count) {
                    auto row = storage.get(token_bytes);
                    embedding_shard.read(embedding_offset + tokens[0] * token_bytes, token_bytes, row.data());
                    quantized::decode_row<GGML::Q8_0>(row.data(), token_out, token_width);
                } else {
                    auto row = storage.get(ple_bytes);
                    const auto [source, offset] = ple_location(ple_shards, batch[head], ple_bytes);
                    staging_shard(source).read(offset, ple_bytes, row.data());
                    quantized::decode_row<GGML::IQ4_NL>(row.data(), ple_out + head * ple_width, ple_width);
                }
            });
        } else {
            struct Read {
                Index source, offset, slot;
                bool token;
                auto key() const { return std::tie(source, offset, token); }
            };
            std::vector<Read> reads;
            reads.reserve(tokens.size() + batch.size());
            const auto token_source = embedding.integer("source");
            for (Index i = 0; i < Index(tokens.size()); ++i)
                reads.push_back({token_source, embedding_offset + tokens[i] * token_bytes, i, true});
            for (Index i = 0; i < Index(batch.size()); ++i) {
                const auto [source, offset] = ple_location(ple_shards, batch[i], ple_bytes);
                reads.push_back({source, offset, i, false});
            }
            std::sort(reads.begin(), reads.end(), [](const Read &a, const Read &b) { return a.key() < b.key(); });
            std::vector<std::size_t> groups{0};
            groups.reserve(reads.size() + 1);
            for (std::size_t i = 1; i < reads.size(); ++i) {
                if (reads[i - 1].key() != reads[i].key()) groups.push_back(i);
            }
            groups.push_back(reads.size());
            arch::parallel_for(groups.size() - 1, [&](Index group) {
                const auto first = groups[group];
                const auto &read = reads[first];
                const auto bytes = read.token ? token_bytes : ple_bytes;
                const auto width = read.token ? token_width : ple_width;
                auto *output = read.token ? token_out : ple_out;
                auto *decoded = output + read.slot * width;
                thread_local Scratch<Byte> storage;
                auto row = storage.get(bytes);
                staging_shard(read.source).read(read.offset, bytes, row.data());
                if (read.token) quantized::decode_row<GGML::Q8_0>(row.data(), decoded, width);
                else quantized::decode_row<GGML::IQ4_NL>(row.data(), decoded, width);
                for (auto i = first + 1; i < groups[group + 1]; ++i)
                    std::copy_n(decoded, width, output + reads[i].slot * width);
            });
        }
        std::copy(history.begin(), history.end(), history_.begin());
    }

    static std::pair<Index, Index> ple_location(Json shards, Index row, Index row_bytes) {
        Index begin = 0;
        for (std::size_t i = 0; i < shards.size(); ++i) {
            const auto shard = shards[i];
            const auto end = shard.integer("row_end");
            if (row >= begin && row < end)
                return {shard.integer("source"), shard.integer("offset") + (row - begin) * row_bytes};
            begin = end;
        }
        throw std::runtime_error("PLE row outside source table");
    }

    Document manifest_, index_;
    Json staging_;
    int eos_;
    std::unique_ptr<Bucket> decode_, prefill_;
    std::unique_ptr<Readonly> readonly_;
    std::map<std::string, std::unique_ptr<Region>> buffers_;
    std::vector<int> history_;
    const float *logits_ = nullptr;
    Index vocab_ = 0;
    Index max_batch_ = 512;
};
}
