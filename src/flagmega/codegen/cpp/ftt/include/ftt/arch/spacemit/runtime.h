#pragma once
/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <bit>
#include <cerrno>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <system_error>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <dlfcn.h>
#include <fcntl.h>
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
std::int64_t json_object_get_int64(json_object *);
double json_object_get_double(const json_object *);
int json_object_get_boolean(const json_object *);
}

namespace ftt::k3 {
namespace fs = std::filesystem;

inline void require(bool condition, std::string message) {
    if (!condition) throw std::runtime_error(std::move(message));
}

class Json {
public:
    explicit Json(json_object *value) : value_(value) {}
    bool is_null() const { return value_ == nullptr; }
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
        return json_object_object_get_ex(value_, key, &value) && value != nullptr;
    }
    std::size_t size() const { return json_object_array_length(value_); }
    std::string text() const {
        const char *string = json_object_get_string(value_);
        require(string != nullptr, "invalid JSON string");
        return string;
    }
    Index integer() const { return json_object_get_int64(value_); }
    Index integer(const char *key) const { return (*this)[key].integer(); }
    double number() const { return json_object_get_double(value_); }
    bool boolean() const { return json_object_get_boolean(value_) != 0; }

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
        if (!bytes) {
            data_ = nullptr;
            return;
        }
        const int protection = fd < 0 ? PROT_READ | PROT_WRITE : PROT_READ;
        const int flags = fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED;
        data_ = static_cast<Byte *>(mmap(nullptr, mapped_bytes_, protection, flags, fd, 0));
        if (data_ == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "mmap");
    }
    Region(const Region &) = delete;
    Region &operator=(const Region &) = delete;
    ~Region() {
        if (data_ && mapped_bytes_) munmap(data_, mapped_bytes_);
    }

    Byte *data() const { return data_; }
    std::size_t size() const { return bytes_; }

    void advise_huge_pages() const {
#if defined(MADV_HUGEPAGE)
        if (data_ && bytes_ >= huge_page_bytes) madvise(data_, mapped_bytes_, MADV_HUGEPAGE);
#endif
    }

private:
    std::size_t bytes_, mapped_bytes_ = 0;
    Byte *data_ = nullptr;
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

class HostTableFile {
public:
    HostTableFile(const fs::path &path, std::uint64_t bytes) : bytes_(bytes) {
        fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd_ >= 0, "cannot open host staging table: " + path.string());
        struct stat st{};
        if (fstat(fd_, &st) != 0 || std::uint64_t(st.st_size) != bytes_) {
            close(fd_);
            throw std::runtime_error("unexpected host staging table size: " + path.string());
        }
    }
    HostTableFile(const HostTableFile &) = delete;
    HostTableFile &operator=(const HostTableFile &) = delete;
    ~HostTableFile() { close(fd_); }

    void read(std::uint64_t offset, std::size_t count, Byte *destination) const {
        require(offset <= bytes_ && count <= bytes_ - offset, "host staging read exceeds table");
        require(read_at(fd_, offset, count, destination), "could not read host staging row");
    }

private:
    int fd_;
    std::uint64_t bytes_;
};

class Bucket {
public:
    using Launch = int (*)(void **, LaunchContext *, int);

    Bucket(const fs::path &root, Json codegen)
        : handle_(dlopen((root / codegen["library"].text()).c_str(), RTLD_NOW | RTLD_LOCAL), close_handle),
          layout(codegen["native_runner"]), launch(symbol<Launch>("flagmega_k3_launch")) {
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
};

class Readonly {
public:
    Readonly(const fs::path &assets_dir, Json index) {
        require(index["schema"].text() == "flagmega.rdata-packed-index/v1",
                "expected compile-time packed SpacemiT K3 rdata index");
        require(index["target"].text() == "spacemit-k3", "unexpected packed rdata target");
        const auto image_path = assets_dir / index["image"].text();
        const auto image_bytes = std::uint64_t(index.integer("nbytes"));
        if (image_bytes > 0) {
            const int fd = open(image_path.c_str(), O_RDONLY | O_CLOEXEC);
            require(fd >= 0, "cannot open rdata image: " + image_path.string());
            struct stat st{};
            const bool ok = fstat(fd, &st) == 0 && std::uint64_t(st.st_size) == image_bytes;
            if (!ok) {
                close(fd);
                throw std::runtime_error("unexpected rdata image size: " + image_path.string());
            }
            image_ = std::make_unique<Region>(image_bytes, fd);
            close(fd);
            image_->advise_huge_pages();
        }
        Byte *const base = image_ ? image_->data() : nullptr;
        const auto span = std::uint64_t(index.integer("segment_nbytes"));
        const auto entries = index["entries"];
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const auto entry = entries[i];
            const auto logical_offset = std::uint64_t(entry.integer("logical_offset"));
            const auto logical_nbytes = std::uint64_t(entry.integer("logical_nbytes"));
            require(logical_offset <= span && logical_nbytes <= span - logical_offset, "invalid readonly span");
            if (entry.has("unused") && entry["unused"].boolean()) {
                require(entries_.emplace(logical_offset, Entry{nullptr, 0, false, nullptr}).second,
                        "duplicate readonly offset");
                continue;
            }
            const bool compact = entry.has("compact_bf16") && entry["compact_bf16"].boolean();
            const auto data_offset = entry.has("data_offset") ? entry.integer("data_offset") : -1;
            const auto data_nbytes = entry.has("data_nbytes") ? std::uint64_t(entry.integer("data_nbytes")) : 0;
            require(data_offset >= 0 && std::uint64_t(data_offset) + data_nbytes <= image_bytes,
                    "readonly data span outside rdata.bin");
            Byte *const data = base + data_offset;
            Byte *panel_address = nullptr;
            const auto panel_kind = entry["panel_kind"].text();
            if (panel_kind != "none") {
                const auto panel_offset = entry.integer("panel_offset");
                const auto panel_nbytes = std::uint64_t(entry.integer("panel_nbytes"));
                require(panel_offset >= 0 && std::uint64_t(panel_offset) + panel_nbytes <= image_bytes,
                        "readonly panel span outside rdata.bin");
                Byte *const panel = base + panel_offset;
                const auto shape = entry["shape"];
                if (panel_kind == "q8_panel_v2_tail") {
                    const auto cols = int(shape[std::size_t{0}].integer());
                    const auto blocks = int(shape[1].integer() / q8_block_bytes);
                    register_q8_tail(panel, panel_nbytes, cols, blocks);
                    panel_address = panel;
                } else if (panel_kind == "dense_q8" || panel_kind == "dense_q8_tail") {
                    if (panel_kind == "dense_q8_tail") {
                        const auto cols = int(shape[std::size_t{0}].integer());
                        const auto blocks = int(shape[1].integer() / 32);
                        register_q8_tail(panel, panel_nbytes, cols, blocks);
                    }
                    panel_address = const_cast<Byte *>(static_cast<const Byte *>(
                        tag_dense_q8_panel(reinterpret_cast<const Q8PanelV2 *>(panel))));
                } else if (panel_kind == "bf16_outer") {
                    panel_address = reinterpret_cast<Byte *>(const_cast<std::uint16_t *>(
                        dense::tag_bf16_outer(reinterpret_cast<const std::uint16_t *>(panel))));
                } else if (panel_kind == "bf16_ime2" || panel_kind == "bf16_ime2_dual_q8") {
                    const Q8PanelV2 *q8_ptr = nullptr;
                    if (panel_kind == "bf16_ime2_dual_q8") {
                        const auto q8_off = entry.integer("q8_panel_offset");
                        const auto q8_nbytes = std::uint64_t(entry.integer("q8_panel_nbytes"));
                        require(q8_off >= 0 && std::uint64_t(q8_off) + q8_nbytes <= image_bytes,
                                "dual Q8 panel span outside rdata.bin");
                        Byte *const q8_bytes = base + q8_off;
                        if (entry.has("q8_compact_tail") && entry["q8_compact_tail"].boolean()) {
                            const auto cols = int(shape[std::size_t{0}].integer());
                            const auto blocks = int(shape[1].integer() / 32);
                            register_q8_tail(q8_bytes, q8_nbytes, cols, blocks);
                        }
                        q8_ptr = reinterpret_cast<const Q8PanelV2 *>(q8_bytes);
                    }
                    bf16_ime2_panels_.push_back(dense::BF16Ime2Panel{
                        reinterpret_cast<const _Float16 *>(panel),
                        reinterpret_cast<const std::uint16_t *>(data),
                        static_cast<float>(entry["panel_scale"].number()),
                        q8_ptr,
                    });
                    panel_address = reinterpret_cast<Byte *>(const_cast<std::uint16_t *>(
                        dense::tag_bf16_ime2(&bf16_ime2_panels_.back())));
                } else {
                    panel_address = panel;
                }
            }
            if (panel_address) panel_by_pointer_[data] = panel_address;
            if (compact) compact_by_pointer_.insert(data);
            require(entries_.emplace(logical_offset, Entry{data, logical_nbytes, compact, panel_address}).second,
                    "duplicate readonly offset");
        }
    }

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
    void register_q8_tail(Byte *panel, std::size_t nbytes, int cols, int blocks) {
        q8_tails_.emplace_back();
        q8_tails_.back().attach(panel, nbytes, cols, blocks);
    }

    struct Entry {
        Byte *data;
        std::uint64_t size;
        bool compact;
        Byte *panel_address = nullptr;
    };
    std::unique_ptr<Region> image_;
    std::deque<dense::BF16Ime2Panel> bf16_ime2_panels_;
    std::deque<Q8CompactTailRegistration> q8_tails_;
    std::map<std::uint64_t, Entry> entries_;
    std::unordered_map<Byte *, Byte *> panel_by_pointer_;
    std::unordered_set<Byte *> compact_by_pointer_;
};

class Runtime {
public:
    explicit Runtime(const fs::path &artifact)
        : manifest_(artifact / "artifact.json"), index_(artifact / "assets/rdata.index.json"),
          staging_(manifest_.root()["host_staging"]), eos_(staging_.integer("eos_token_id")) {
        const auto buckets = manifest_.root()["buckets"];
        for (std::size_t i = 0; i < buckets.size(); ++i) {
            const auto bucket = buckets[i];
            auto executable = std::make_unique<Bucket>(artifact, bucket["codegen"]);
            allocate(*executable);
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
        readonly_ = std::make_unique<Readonly>(artifact / "assets", index_.root());
        const auto sources = staging_["sources"];
        for (std::size_t i = 0; i < sources.size(); ++i) {
            const auto source = sources[i];
            host_tables_.push_back(std::make_unique<HostTableFile>(
                artifact / source["path"].text(), std::uint64_t(source.integer("nbytes"))));
        }
        const auto token = staging_["token_embedding"];
        require(token["ggml_type"].text() == "Q8_0", "expected Q8_0 token embeddings");
        const auto tables = staging_["tables"];
        require(tables.size() == 1 && tables[std::size_t{0}]["ggml_type"].text() == "IQ4_NL",
                "expected one IQ4_NL PLE table");
        reset();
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

    HostTableFile &host_table(Index index) { return *host_tables_.at(std::size_t(index)); }

    void stage(const std::vector<int> &tokens, Json args, const std::vector<void *> &pointers) {
        const auto embedding = staging_["token_embedding"];
        const auto table = staging_["tables"][std::size_t{0}];
        const auto vocab = staging_.integer("vocab_size"), ngram = staging_.integer("ngram_size");
        const auto per_ngram = staging_.integer("heads_per_ngram");
        const auto token_width = embedding["host_shape"][1].integer(), token_bytes = embedding.integer("row_bytes");
        const auto embedding_offset = embedding.integer("offset");
        const auto ple_bytes = table.integer("row_bytes");
        const auto ple_width = ple_bytes / quantized::block_bytes<GGML::IQ4_NL> * quantized::block_elements<GGML::IQ4_NL>;
        auto *token_out = static_cast<float *>(
            pointers[positional_argument(args, "parameter", embedding.integer("rows_parameter_index"))]);
        auto *ple_out = static_cast<float *>(
            pointers[positional_argument(args, "parameter", table.integer("rows_parameter_index"))]);
        const auto multipliers = table["multipliers"], sizes = table["sizes"], offsets = table["offsets"];
        const auto ple_shards = table["shards"];
        const auto heads = Index(sizes.size());
        std::vector<Index> batch(tokens.size() * heads);
        std::vector<std::int64_t> history(history_.begin(), history_.end());
        for (Index i = 0; i < Index(tokens.size()); ++i) {
            const auto token = tokens[i];
            require(token >= 0 && token < vocab, "token id outside vocabulary");
            std::int64_t hash = std::int64_t(token) * multipliers[std::size_t{0}].integer();
            for (Index n = 0; n < ngram - 1; ++n) {
                hash ^= history[history.size() - 1 - n] * multipliers[std::size_t(n + 1)].integer();
                for (Index h = 0; h < per_ngram; ++h) {
                    const Index head = n * per_ngram + h;
                    const std::int64_t mod = sizes[std::size_t(head)].integer();
                    const std::int64_t slot = ((hash % mod) + mod) % mod;
                    batch[i * heads + head] = offsets[std::size_t(head)].integer() + slot;
                }
            }
            for (Index n = 0; n + 1 < Index(history.size()); ++n) history[n] = history[n + 1];
            history.back() = token;
        }
        if (tokens.size() == 1) {
            arch::parallel_for(heads + 1, [&](Index task) {
                thread_local Scratch<Byte> storage;
                if (task == 0) {
                    auto row = storage.get(token_bytes);
                    host_table(embedding.integer("source")).read(
                        embedding_offset + tokens[0] * token_bytes, token_bytes, row.data());
                    quantized::decode_row<GGML::Q8_0>(row.data(), token_out, token_width);
                } else {
                    const Index head = task - 1;
                    auto row = storage.get(ple_bytes);
                    const auto [source, offset] = ple_location(ple_shards, batch[head], ple_bytes);
                    host_table(source).read(offset, ple_bytes, row.data());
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
                host_table(read.source).read(read.offset, bytes, row.data());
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
    std::vector<std::unique_ptr<HostTableFile>> host_tables_;
    std::map<std::string, std::unique_ptr<Region>> buffers_;
    std::vector<int> history_;
    const float *logits_ = nullptr;
    Index vocab_ = 0;
    Index max_batch_ = 512;
};
}
