/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#include <ftt/arch/spacemit/runtime.h>

#include <atomic>
#include <fstream>
#include <iostream>
#include <sys/resource.h>
#include <map>
#include <thread>

using namespace ftt::k3;

// Minimal json-c fixture for host-only readonly and repack tests.
struct json_object {
    std::map<std::string, json_object *> object;
    std::vector<json_object *> array;
    const char *text = nullptr;
    std::int64_t number = 0;
};

extern "C" {
int json_object_object_get_ex(const json_object *j, const char *key, json_object **child) {
    const auto it = j->object.find(key);
    if (it == j->object.end()) return 0;
    *child = it->second;
    return 1;
}
std::size_t json_object_array_length(const json_object *j) { return j->array.size(); }
json_object *json_object_array_get_idx(const json_object *j, std::size_t i) { return j->array.at(i); }
const char *json_object_get_string(json_object *j) { return j->text; }
std::int64_t json_object_get_int64(const json_object *j) { return j->number; }
}

void check_unused_readonly(const fs::path &library) {
    constexpr std::uint64_t unused = 128;
    json_object lib{.text = library.c_str()}, schema{.text = "flagmega.spacemit-k3-runner/v2"};
    json_object arguments{}, key{.text = "unused_scale"}, mapped_key{.text = "weights"};
    json_object decode_unused{.array = {&key, &mapped_key}}, prefill_unused{.array = {&key}};
    json_object layout{.object = {{"schema", &schema}, {"arguments", &arguments}, {"unused_readonly", &decode_unused}}};
    json_object codegen{.object = {{"library", &lib}, {"native_runner", &layout}}};
    json_object prefill_layout = layout;
    prefill_layout.object["unused_readonly"] = &prefill_unused;
    json_object prefill_codegen{.object = {{"library", &lib}, {"native_runner", &prefill_layout}}};
    Bucket decode(library.parent_path(), Json(&codegen)), prefill(library.parent_path(), Json(&prefill_codegen));

    const auto shard_path = library.parent_path() / "weights.gguf";
    const int fd = open(shard_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    require(fd >= 0 && write(fd, "test", 4) == 4 && close(fd) == 0, "could not create shard fixture");
    json_object file{.text = "weights.gguf"}, four{.number = 4}, zero{.number = 0};
    json_object source{.object = {{"file", &file}, {"nbytes", &four}}}, sources{.array = {&source}};
    json_object mapped_offset{.number = unused - 64}, identity{.text = "identity"};
    json_object encoding{.text = "F32"}, shape{.array = {&four}};
    json_object mapped{.object = {{"key", &mapped_key}, {"offset", &mapped_offset}, {"nbytes", &four},
                                 {"shard_index", &zero}, {"tensor_offset", &zero}, {"tensor_nbytes", &four},
                                 {"transform", &identity}, {"ggml_type", &encoding}, {"shape", &shape}}};
    json_object unused_offset{.number = unused}, size{.number = 16};
    json_object skipped{.object = {{"key", &key}, {"offset", &unused_offset}, {"nbytes", &size}}};
    json_object entries{.array = {&mapped, &skipped}}, span{.number = unused + 16};
    json_object digest{.text = "sha256-external-gguf/v1"};
    json_object index{.object = {{"entries", &entries}, {"segment_nbytes", &span},
                                {"external_sources", &sources}, {"digest_kind", &digest}}};
    json_object sections{}, manifest{.object = {{"sections", &sections}}};
    Readonly readonly(Json(&index), library.parent_path(), decode, prefill, Json(&manifest), false);
    LaunchContext context{&readonly, [](void *state, std::uint64_t offset) {
        return static_cast<Readonly *>(state)->at(offset);
    }};
    const auto scales = readonly_tensor(context, unused, Type::f32, {2, 2}, {2, 1});
    require(scales.data == nullptr && scales.panel == nullptr, "unused scales should have no backing memory");
    require(*readonly.at(mapped_offset.number + 3) == 't', "prefill-only data should remain mapped");

    for (const auto offset : {unused - 1, unused + 1, std::uint64_t(span.number)}) {
        try {
            readonly.at(offset);
        } catch (const std::runtime_error &error) {
            require(std::string_view(error.what()) == "readonly offset lies in padding", "wrong padding error");
            continue;
        }
        throw std::runtime_error("padding offset unexpectedly resolved");
    }

    // Exercise compact BF16 pointer resolution and the in-memory indexer packer.
    constexpr Index k = 2048, n = 128, bytes = k * n * sizeof(std::uint16_t);
    std::vector<std::uint16_t> weights(k * n, 0x3c00);
    weights.back() = 0x3f80;
    const auto bf16_path = library.parent_path() / "indexer.gguf";
    const int bf16_fd = open(bf16_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    require(bf16_fd >= 0 && write(bf16_fd, weights.data(), bytes) == bytes && close(bf16_fd) == 0,
            "could not create BF16 shard fixture");
    require(setenv("FLAGMEGA_K3_REPACK_CACHE", "", 1) == 0, "could not disable repack cache");
    json_object bf16_file{.text = "indexer.gguf"}, bf16_bytes{.number = bytes};
    json_object bf16_source{.object = {{"file", &bf16_file}, {"nbytes", &bf16_bytes}}};
    json_object rows{.number = n}, cols{.number = k}, bf16_shape{.array = {&rows, &cols}};
    json_object bf16_key{.text = "indexer"}, bf16_encoding{.text = "BF16"};
    json_object bf16_entry{.object = {
        {"key", &bf16_key}, {"offset", &zero}, {"nbytes", &bf16_bytes},
        {"shard_index", &zero}, {"tensor_offset", &zero}, {"tensor_nbytes", &bf16_bytes},
        {"transform", &identity}, {"ggml_type", &bf16_encoding}, {"shape", &bf16_shape},
    }};
    json_object compact_keys{.array = {&bf16_key}}, inputs{.array = {&bf16_entry}};
    json_object logical_bytes{.number = bytes * 2}, recipe{.text = "compact"};
    json_object compact{.object = {
        {"key", &bf16_key}, {"offset", &zero}, {"nbytes", &logical_bytes},
        {"shape", &bf16_shape}, {"recipe", &recipe}, {"inputs", &inputs},
    }};
    layout.object["compact_readonly"] = &compact_keys;
    entries.array = {&compact};
    sources.array = {&bf16_source};
    span.number = logical_bytes.number;
    Readonly indexer(Json(&index), library.parent_path(), decode, prefill, Json(&manifest), false);
    auto *raw = indexer.at(compact_readonly_tag);
    require(raw && raw == indexer.at(0), "compact pointer should resolve to the canonical copy");
    const auto tagged = std::uintptr_t(raw) | pointer_readonly_tag;
    require(indexer.at(tagged | compact_readonly_tag) == raw &&
            indexer.at(tagged | panel_readonly_tag) == indexer.at(panel_readonly_tag),
            "compact and panel pointer aliases should resolve");
    require(indexer.at(logical_bytes.number - 4) == raw + bytes - 2 &&
            std::memcmp(raw, weights.data(), bytes) == 0, "compact BF16 cache copy mismatch");
    const auto *panel = reinterpret_cast<const std::uint16_t *>(indexer.at(panel_readonly_tag));
    require(panel && panel[0] == 0x3c00 && panel[k * n - 1] == 0x3f80,
            "cache-disabled BF16 indexer panel mismatch");
    const auto ime2 = dense::ime2_weights(dense::BF16PanelV2{panel, k, n});
    require(ime2.output_scale != 0 && float(ime2.data[k * n - 1]) * ime2.output_scale == 1.f,
            "cache-disabled BF16 indexer IME2 suffix mismatch");
}

#if defined(__linux__)
std::size_t anonymous_huge_kib() {
    std::ifstream smaps("/proc/self/smaps_rollup");
    for (std::string line; std::getline(smaps, line);) {
        if (line.starts_with("AnonHugePages:")) return std::stoull(line.substr(14));
    }
    throw std::runtime_error("AnonHugePages missing from smaps_rollup");
}

void check_thp(Json manifest, Json entry, const fs::path &file, Index bytes) {
    constexpr std::array<Index, 3> offsets{0, 8 * 1024 * 1024, 16 * 1024 * 1024};
    const int fd = open(file.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    require(fd >= 0 && ftruncate(fd, bytes) == 0, "could not create THP cache fixture");
    for (const auto offset : offsets) {
        require(pwrite(fd, "K3", 2, offset) == 2, "could not write THP cache fixture");
    }
    require(fsync(fd) == 0 && close(fd) == 0, "could not sync THP cache fixture");
    const auto before = anonymous_huge_kib();
    const auto prepared = RepackCache(manifest, true, true).pack(entry, nullptr, "Q8_0");
    const auto prepare_kib = anonymous_huge_kib() - before;
    require(prepared && prepared->size() == bytes && prepare_kib == 0, "prepare-only populated anonymous THP");
    const auto loaded = RepackCache(manifest, true).pack(entry, nullptr, "Q8_0");
    require(loaded && loaded->size() == bytes &&
            std::uintptr_t(loaded->data()) % huge_page_bytes == 0, "cache load was not 2 MiB aligned");
    for (const auto offset : offsets)
        require(std::memcmp(loaded->data() + offset, "K3", 2) == 0, "cached panel data mismatch");
    const auto huge_kib = anonymous_huge_kib() - before;
    rusage usage{};
    require(getrusage(RUSAGE_SELF, &usage) == 0, "could not get peak RSS");
    std::cout << "{\"panel_bytes\":" << bytes << ",\"anon_huge_kib\":" << huge_kib
              << ",\"prepare_anon_huge_kib\":" << prepare_kib
              << ",\"max_rss_kib\":" << usage.ru_maxrss << "}\n";
    require(huge_kib * 1024 >= bytes * 0.95, "less than 95% of cached panel size in anonymous THP");
}
#endif

int main(int argc, char **argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--unused-readonly") {
        check_unused_readonly(argv[2]);
        return 0;
    }
    static_assert(sizeof(Q8PanelV2) == 32 * 34);
    const bool thp = argc == 3 && std::string_view(argv[1]) == "--thp";
    if ((!thp && argc != 2) || setenv("FLAGMEGA_K3_REPACK_CACHE", argv[thp ? 2 : 1], 1)) return 2;
    constexpr char digest[] = "0000000000000000000000000000000000000000000000000000000000000000";
    json_object name{.text = "rdata.index"}, hash{.text = digest};
    json_object section{.object = {{"name", &name}, {"sha256", &hash}}}, sections{.array = {&section}};
    json_object manifest{.object = {{"sections", &sections}}};
    json_object rows{.number = 2}, width{.number = 34}, shape{.array = {&rows, &width}}, offset{.number = 64};
    json_object entry{.object = {{"shape", &shape}, {"offset", &offset}}};
    const auto file = fs::path(argv[thp ? 2 : 1]) / digest / "panels-v2" / "64.bin";
    fs::create_directories(file.parent_path());
    if (thp) {
#if defined(__linux__)
        rows.number = 12288;
        width.number = 64 * 34;
        check_thp(Json(&manifest), Json(&entry), file, rows.number * width.number);
        return 0;
#else
        return 2;
#endif
    }
    // Simulate a writer killed before publication.
    const auto partial = file.string() + ".tmp";
    const int interrupted = open(partial.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (interrupted < 0 || write(interrupted, "partial", 7) != 7 || close(interrupted)) return 1;
    Byte native[68]{};
    const _Float16 scale = .5f;
    std::memcpy(native, &scale, 2);
    native[2] = 24;
    std::atomic<int> checked{0};
    const auto load = [&] {
        RepackCache cache(Json(&manifest), true);
        auto region = cache.pack(Json(&entry), native, "Q8_0");
        if (!region || region->size() != sizeof(Q8PanelV2)) return;
        const auto *panel = reinterpret_cast<const Q8PanelV2 *>(region->data());
        if (panel->scale[0] == .5f && panel->qs[0][0][0][0] == 24 && panel->qs[0][0][2][0] == 0) ++checked;
    };
    std::thread first(load), second(load);
    first.join();
    second.join();
    if (checked != 2 || fs::file_size(file) != sizeof(Q8PanelV2)) return 1;
    native[2] = 0;
    load();
    if (checked != 3) return 1;
    if (std::distance(fs::directory_iterator(file.parent_path()), fs::directory_iterator{}) != 1) return 1;

    json_object experts{.number = 2}, q4_rows{.number = 37}, q4_width{.number = 288}, q4_offset{.number = 128};
    json_object q4_shape{.array = {&experts, &q4_rows, &q4_width}};
    json_object q4_entry{.object = {{"shape", &q4_shape}, {"offset", &q4_offset}}};
    constexpr std::size_t q4_bytes = 2 * 2 * 2 * sizeof(Q4PanelV2);
    const auto stale = file.parent_path() / "128.bin";
    const int old = open(stale.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (old < 0 || ftruncate(old, q4_bytes) != 0 || close(old) != 0) return 1;
    std::vector<Byte> raw(2 * 37 * 288);
    auto *last = raw.data() + (2 * 37 - 1) * 288 + 144;
    std::memcpy(last, &scale, 2);
    last[4] = 63;
    last[16] = 0xab;
    last[17] = 0x32;
    RepackCache cache(Json(&manifest), true);
    auto region = cache.pack(Json(&q4_entry), raw.data(), "Q4_K");
    if (!region || region->size() != q4_bytes) return 1;
    const auto &tile = reinterpret_cast<const Q4PanelV2 *>(region->data())[7];
    if (tile.d[4] != .5f || tile.scale[0][4] != 63 || tile.d[5] != 0.f ||
        tile.qs[0][4][0] != 0x2b || tile.qs[1][4][0] != 0x3a) return 1;
    const auto v3 = file.parent_path().parent_path() / "panels-v3";
    if (fs::file_size(v3 / "128.bin") != q4_bytes) return 1;

    const auto v4 = v3.parent_path() / "panels-v5";

    // A BF16 panel preserves every source value, including compact N/K tails.
    rows.number = 19;
    width.number = 259;
    offset.number = 192;
    std::vector<std::uint16_t> weights(rows.number * width.number);
    for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = 0x3b00 + i % 257;
    auto *source = reinterpret_cast<Byte *>(weights.data());
    const auto bf16 = cache.pack(Json(&entry), source, "BF16");
    if (!bf16 || !fs::exists(v4 / "192.bin")) return 1;
    std::vector<float> x(2 * width.number, .25f), y(2 * rows.number);
    const Tensor a(reinterpret_cast<Byte *>(x.data()), Type::f32, {2, width.number}, {width.number, 1});
    const Tensor w(source, Type::bf16, {rows.number, width.number}, {width.number, 1}, bf16->data());
    const Tensor out(reinterpret_cast<Byte *>(y.data()), Type::f32, {2, rows.number}, {rows.number, 1});
    matmul({a, w}, {out}, false, true);
    for (Index col = 0; col < rows.number; ++col) {
        float ref = 0;
        for (Index k = 0; k < width.number; ++k)
            ref += .25f * std::bit_cast<float>(std::uint32_t(weights[col * width.number + k]) << 16);
        if (std::abs(y[col] - ref) > 1e-6f || std::abs(y[rows.number + col] - ref) > 1e-6f) return 1;
    }
    // One HC cache entry contains both the RVV weights and an exact,
    // scaled IME2 image, including the final four columns.
    rows.number = 260;
    width.number = 8192;
    offset.number = 256;
    weights.assign(rows.number * width.number, 0x3c00);
    weights.back() = 0xbc80;
    auto hc = cache.pack(Json(&entry), reinterpret_cast<Byte *>(weights.data()), "BF16");
    const auto bytes = dense::bf16_panel_bytes(width.number, rows.number);
    if (!hc || hc->size() != bytes) return 1;
    const dense::BF16PanelV2 hc_panel{reinterpret_cast<const std::uint16_t *>(hc->data()), 8192, 260};
    const auto ime2 = dense::ime2_weights(hc_panel);
    if (hc_panel.tile(256)[8191 * 4 + 3] != weights.back() ||
        float(ime2.data[weights.size() - 1]) * ime2.output_scale != dense::expand(weights.back())) return 1;
    weights.back() = 0;
    hc = cache.pack(Json(&entry), reinterpret_cast<Byte *>(weights.data()), "BF16");
    if (!hc || hc->size() != bytes || fs::file_size(v4 / "256.bin") != bytes) return 1;
    const dense::BF16PanelV2 reopened{reinterpret_cast<const std::uint16_t *>(hc->data()), 8192, 260};
    if (reopened.tile(256)[8191 * 4 + 3] != 0xbc80) return 1;
    rows.number = 128;
    width.number = 2048;
    offset.number = 288;
    const auto stale_indexer = v4 / "288.bin";
    const int indexer_fd = open(stale_indexer.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (indexer_fd < 0 || ftruncate(indexer_fd, rows.number * width.number * sizeof(std::uint16_t)) ||
        close(indexer_fd)) return 1;
    weights.assign(rows.number * width.number, 0x3f80);
    const auto indexer = cache.pack(Json(&entry), reinterpret_cast<Byte *>(weights.data()), "BF16");
    const auto indexer_bytes = dense::bf16_panel_bytes(width.number, rows.number);
    if (!indexer || indexer->size() != indexer_bytes || fs::file_size(stale_indexer) != indexer_bytes) return 1;
    const dense::BF16PanelV2 indexer_panel{reinterpret_cast<const std::uint16_t *>(indexer->data()), 2048, 128};
    const auto indexer_ime2 = dense::ime2_weights(indexer_panel);
    if (indexer_ime2.output_scale == 0 || float(indexer_ime2.data[0]) * indexer_ime2.output_scale != 1.f) return 1;

    // A pre-v4 router panel has the same original F32 bytes but lacks
    // the two packed components and must never be selected.
    rows.number = 256;
    width.number = 2048;
    offset.number = 320;
    const auto stale_router = v3 / "320.bin";
    const int router_fd = open(stale_router.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (router_fd < 0 || ftruncate(router_fd, rows.number * width.number * sizeof(float)) != 0 ||
        close(router_fd) != 0) return 1;
    std::vector<float> router(rows.number * width.number, 0.1f);
    router[0] = 0x1p-33f;
    router[2 * width.number + 19] = -0.07234567f;
    const auto router_panel = cache.pack(Json(&entry), reinterpret_cast<Byte *>(router.data()), "F32");
    const auto router_bytes = dense::f32_panel_bytes(width.number, rows.number);
    if (!router_panel || router_panel->size() != router_bytes || fs::file_size(v4 / "320.bin") != router_bytes) return 1;
    const dense::F32Panel f32{reinterpret_cast<const float *>(router_panel->data()), 2048, 256};
    if (f32.tile(0)[19 * f32.width + 2] != router[2 * width.number + 19]) return 1;
    const auto router_ime2 = dense::ime2_weights(f32);
    const auto at = 2 * dense::ime_cols * 8 + 2 * 8 + 3;
    const float reconstructed = (float(router_ime2.data[at]) +
        float(router_ime2.low[at]) / dense::Ime2Weights::low_scale) * router_ime2.output_scale;
    if (!router_ime2.output_scale || std::abs(reconstructed - router[2 * width.number + 19]) > 1e-8f) return 1;
    const float small = float(router_ime2.low[0]) * router_ime2.output_scale / dense::Ime2Weights::low_scale;
    if (router_ime2.data[0] != 0 || small != router[0]) return 1;
    return 0;
}
