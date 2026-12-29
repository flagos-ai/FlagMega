# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest



@pytest.mark.full_model
def test_k3_loop1_kernel_suite(tmp_path, monkeypatch):
    import json
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")
    from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR

    repo = Path(__file__).resolve().parents[3]
    benchmark = repo / "examples/04-qwen4-35b-a3b/spacemit-k3-q4_k_m/benchmark/kernels"
    script = benchmark / "bench_k3_kernels.py"
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    command = [sys.executable, str(script), "--cxx", compiler, "--include", str(FTT_INCLUDE_DIR),
               "--revision", revision]
    monkeypatch.setenv("FLAGMEGA_K3_THREADS", "4")
    # Run M=1/16/512 on the four fast kernel suites and M=1/16 (covering decode,
    # multi-token prefill, and all 15 scan_parity checks) on k3_gdn_qsa_seq to
    # avoid a ~5-minute scalar host reference loop at M=512 in CPU CI.
    main_out = tmp_path / "main"
    seq_out = tmp_path / "seq"
    subprocess.run([
        *command, "--output", str(main_out),
        "--unit", "k3_q4k_moe", "--unit", "k3_q8_0_linear",
        "--unit", "k3_bf16_f32_linear", "--unit", "k3_norms_hc_fusion",
    ], check=True, capture_output=True, text=True)
    subprocess.run([
        *command, "--output", str(seq_out),
        "--unit", "k3_gdn_qsa_seq", "--tokens", "1", "--tokens", "16",
    ], check=True, capture_output=True, text=True)
    cases = json.loads((main_out / "suite.json").read_text()) + json.loads((seq_out / "suite.json").read_text())
    assert len(cases) == 11
    assert {(row["kernel"], row["tokens"]) for row in cases} == {
        ("k3_q4k_moe", 1), ("k3_q4k_moe", 512),
        ("k3_q8_0_linear", 1), ("k3_q8_0_linear", 16), ("k3_q8_0_linear", 512),
        ("k3_bf16_f32_linear", 1), ("k3_bf16_f32_linear", 512),
        ("k3_gdn_qsa_seq", 1), ("k3_gdn_qsa_seq", 16),
        ("k3_norms_hc_fusion", 1), ("k3_norms_hc_fusion", 512),
    }
    for case in cases:
        assert case["max_abs"] <= 1e-4
        assert case["cosine"] >= 0.99999
        assert case["numerics"] == "pass"
        assert len(case["runs"]) >= 3
        assert "anon_hugepages_kib" in case
        if case["kernel"] in {"k3_gdn_qsa_seq", "k3_norms_hc_fusion"}:
            assert case["cosine"] >= 0.999999
        if case["kernel"] == "k3_gdn_qsa_seq":
            assert set(case["components_ms"]) == {"gdn_recurrent", "gdn_convolution", "paged_qsa"}
        if case["tokens"] == 16 and case["kernel"] == "k3_q8_0_linear":
            assert case["scan_parity"] == {"q8_0_linear": {"max_abs": 0, "cosine": 1}}
        if case["tokens"] == 16 and case["kernel"] == "k3_gdn_qsa_seq":
            parity = case["scan_parity"]
            assert set(parity) == {
                "gdn_convolution", "gdn_history", "gdn_recurrent", "gdn_recurrent_state",
                "ple_short_conv", "ple_history", "norm_rope", "paged_qsa_dense", "paged_qsa_sparse",
                "quantize", "mul", "add", "broadcast", "slice", "reduce_sum",
            }
            for name, comparison in parity.items():
                assert comparison == {"max_abs": 0, "cosine": 1}, name
        if case["kernel"] == "k3_norms_hc_fusion":
            components = {
                "small_ops", "norms_hc", "broadcast_scalar", "broadcast_rows", "mul", "add", "slice", "sigmoid",
                "norm_apply", "routed_down_reduction", "quantize", "staged_routing", "streaming_small_ops",
            }
            assert case["top8_mismatches"] == 0
            if case["tokens"] == 1:
                components |= {"sigmoid_8192", "mul_broadcast_8192", "reduce_sum_256x8192",
                               "reduce_sum_8192x256", "ple_key_q8", "ple_value_q8"}
            assert set(case["components_ms"]) == components
        assert all(len(runs) == len(case["runs"]) for runs in case.get("components_ms", {}).values())
        if case["kernel"] == "k3_q4k_moe":
            assert len(case["gate_up"]["runs"]) == len(case["down"]["runs"]) == len(case["runs"])


_JSON_C_TEST_SHIM = r"""
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

struct json_object {
    enum Kind { kNull, kBool, kInt, kDouble, kString, kArray, kObject } kind = kNull;
    bool boolean = false;
    std::int64_t integer = 0;
    double number = 0.0;
    std::string text;
    std::vector<std::unique_ptr<json_object>> array;
    std::map<std::string, std::unique_ptr<json_object>> object;
};

namespace {
struct MiniJsonParser {
    const std::string &src;
    std::size_t pos = 0;
    void ws() { while (pos < src.size() && std::isspace(static_cast<unsigned char>(src[pos]))) ++pos; }
    std::string parse_string() {
        assert(src[pos++] == '"');
        std::string out;
        while (src[pos] != '"') {
            if (src[pos] == '\\') { ++pos; out.push_back(src[pos++]); }
            else out.push_back(src[pos++]);
        }
        ++pos;
        return out;
    }
    std::unique_ptr<json_object> parse_value() {
        ws();
        auto node = std::make_unique<json_object>();
        char c = src[pos];
        if (c == 'n') { pos += 4; node->kind = json_object::kNull; return node; }
        if (c == 't') { pos += 4; node->kind = json_object::kBool; node->boolean = true; return node; }
        if (c == 'f') { pos += 5; node->kind = json_object::kBool; node->boolean = false; return node; }
        if (c == '"') { node->kind = json_object::kString; node->text = parse_string(); return node; }
        if (c == '[') {
            node->kind = json_object::kArray;
            ++pos; ws();
            if (src[pos] == ']') { ++pos; return node; }
            while (true) {
                node->array.push_back(parse_value());
                ws();
                if (src[pos] == ']') { ++pos; break; }
                assert(src[pos++] == ',');
            }
            return node;
        }
        if (c == '{') {
            node->kind = json_object::kObject;
            ++pos; ws();
            if (src[pos] == '}') { ++pos; return node; }
            while (true) {
                ws();
                auto key = parse_string();
                ws(); assert(src[pos++] == ':');
                node->object[key] = parse_value();
                ws();
                if (src[pos] == '}') { ++pos; break; }
                assert(src[pos++] == ',');
            }
            return node;
        }
        std::size_t start = pos;
        while (pos < src.size() && (std::isdigit(static_cast<unsigned char>(src[pos])) ||
               src[pos] == '-' || src[pos] == '+' || src[pos] == '.' || src[pos] == 'e' || src[pos] == 'E'))
            ++pos;
        std::string tok = src.substr(start, pos - start);
        if (tok.find('.') != std::string::npos || tok.find('e') != std::string::npos || tok.find('E') != std::string::npos) {
            node->kind = json_object::kDouble;
            node->number = std::stod(tok);
            node->integer = static_cast<std::int64_t>(node->number);
        } else {
            node->kind = json_object::kInt;
            node->integer = std::stoll(tok);
            node->number = static_cast<double>(node->integer);
        }
        return node;
    }
};
}

extern "C" json_object *json_object_from_file(const char *path) {
    std::ifstream in(path);
    if (!in) return nullptr;
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    MiniJsonParser parser{content};
    return parser.parse_value().release();
}
extern "C" int json_object_put(json_object *j) { delete j; return 1; }
extern "C" int json_object_object_get_ex(const json_object *j, const char *key, json_object **out) {
    auto it = j->object.find(key);
    if (it == j->object.end()) { *out = nullptr; return 0; }
    *out = it->second->kind == json_object::kNull ? nullptr : it->second.get();
    return 1;
}
extern "C" std::size_t json_object_array_length(const json_object *j) { return j->array.size(); }
extern "C" json_object *json_object_array_get_idx(const json_object *j, std::size_t i) { return j->array.at(i).get(); }
extern "C" const char *json_object_get_string(json_object *j) { return j->text.c_str(); }
extern "C" std::int64_t json_object_get_int64(json_object *j) { return j->integer; }
extern "C" double json_object_get_double(const json_object *j) { return j->number; }
extern "C" int json_object_get_boolean(const json_object *j) { return j->boolean ? 1 : 0; }
"""


def test_k3_standard_rdata_v4_mmap(tmp_path):
    """Standard flagmega.rdata-index/v4 assets/rdata.bin maps directly via ftt::k3::Readonly mmap."""
    import shutil
    import subprocess

    import numpy as np

    from flagmega import ir
    from flagmega.artifacts.readonly import RDATA_INDEX_SCHEMA, RDATA_INDEX_SCHEMA_V3, pack_rdata, verify_rdata
    from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.io.checkpoint_storage import DictStorage, RawTensorMeta

    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++20 compiler unavailable")

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (1, 2048)))
    w_bf16 = builder.weight("w_bf16", ir.tensor_type("bfloat16", (128, 2048)), key="w_bf16", source="memory")
    w_f32 = builder.call("tensors.cast", (w_bf16,), ir.tensor_type("float32", (128, 2048)), attrs={"dtype": "float32"})
    y = builder.call("math.matmul", (x, w_f32), ir.tensor_type("float32", (1, 128)),
                     attrs={"transpose_a": False, "transpose_b": True})
    builder.function("main", (x,), (y,))
    mod = builder.build(entry="main")
    from flagmega.compiler import Compiler
    from flagmega.compiler.core.codegen.cpp.renderer import CPP_RENDERER_VERSION, describe_cpp_package, render_cpp_package
    from flagmega.compiler.core.options import CompileOptions
    compiled = Compiler(CompileOptions(target="spacemit-k3", codegen_backend="cpp")).compile(mod).module

    rng = np.random.default_rng(7)
    raw_u16 = (rng.uniform(-1.0, 1.0, size=(128, 2048)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    import torch
    ckpt = DictStorage(
        {},
        {"w_bf16": RawTensorMeta(key="w_bf16", dtype_name="bfloat16", shape=(128, 2048), source="memory")},
        {"w_bf16": torch.from_numpy(raw_u16.view(np.int16)).view(torch.bfloat16)},
    )
    plan = ir.verify_buffer_plan(compiled)
    panel_buf = next(b for b in plan.buffers if b.storage == "rdata")
    assets = tmp_path / "assets"
    index = pack_rdata(compiled, ckpt, assets, source_layout=False)
    assert index["schema"] in {RDATA_INDEX_SCHEMA, RDATA_INDEX_SCHEMA_V3}
    assert index["image"] == "rdata.bin"
    verify_rdata(assets, module=compiled)

    pkg = describe_cpp_package(compiled)
    generated_cpp = render_cpp_package(pkg, CPP_RENDERER_VERSION)
    arg_roles = [arg["role"] for arg in pkg["native_runner"]["arguments"]]
    x_vec = rng.uniform(-1.0, 1.0, size=(2048,)).astype(np.float32)
    w_f32_ref = (raw_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    y_ref = x_vec @ w_f32_ref.T
    (tmp_path / "x.bin").write_bytes(x_vec.tobytes())
    (tmp_path / "y_ref.bin").write_bytes(y_ref.astype(np.float32).tobytes())

    source = tmp_path / "readonly_test.cc"
    binary = tmp_path / "readonly_test"
    source.write_text(_JSON_C_TEST_SHIM + "\n#include <ftt/arch/spacemit/runtime.h>\n" + generated_cpp + f"""
int main() {{
    Document doc({json.dumps(str(assets / "rdata.index.json"))});
    Readonly ro({json.dumps(str(assets))}, doc.root());
    const std::uint64_t off = {int(panel_buf.offset)};
    auto *ptr = ro.at(off);
    assert(ptr != nullptr);
    assert(off + {panel_buf.nbytes} <= ro.nbytes());
    bool threw = false;
    try {{ (void)ro.at(ro.nbytes()); }} catch (const std::runtime_error &) {{ threw = true; }}
    assert(threw);

    // Execute generated flagmega_launch end-to-end against standard rdata.bin mmap.
    std::vector<float> x(2048), y(128, 0.f), y_ref(128);
    std::vector<Byte> ws(4096, 0);
    std::ifstream({json.dumps(str(tmp_path / "x.bin"))}, std::ios::binary).read(
        reinterpret_cast<char *>(x.data()), 2048 * sizeof(float));
    std::ifstream({json.dumps(str(tmp_path / "y_ref.bin"))}, std::ios::binary).read(
        reinterpret_cast<char *>(y_ref.data()), 128 * sizeof(float));
    std::vector<void *> args;
    for (const char *role : {{{", ".join(json.dumps(r) for r in arg_roles)}}}) {{
        if (std::string_view(role) == "parameter") args.push_back(x.data());
        else if (std::string_view(role) == "result") args.push_back(y.data());
        else args.push_back(ws.data());
    }}
    LaunchContext ctx{{&ro, [](void *u, std::uint64_t o) -> Byte * {{
        return static_cast<Readonly *>(u)->at(o);
    }}, nullptr}};
    const FlagmegaLaunchContext launch_ctx{{sizeof(FlagmegaLaunchContext), 0u, nullptr, nullptr, &ctx}};
    assert(flagmega_launch(args.data(), nullptr, 0u, &launch_ctx) == 0);
    for (int i = 0; i < 128; ++i)
        assert(std::isfinite(y[i]) && std::abs(y[i] - y_ref[i]) < 1e-4f);
    return 0;
}}
""")
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-DFTT_ARCH_SPACEMIT_K3",
                    "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary), "-ldl"], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)


def test_k3_projection_modes_use_packed_panels(tmp_path):
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    source = tmp_path / "packed_dispatch.cc"
    binary = tmp_path / "packed_dispatch"
    source.write_text("""
#include <cassert>
#include <cstdio>
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

template <std::size_t N>
void check(const char *name, const std::array<float, N> &actual, const std::array<float, N> &expected) {
    double aa = 0, bb = 0, ab = 0;
    float max_abs = 0;
    for (std::size_t i = 0; i < N; ++i) {
        assert(std::isfinite(actual[i]));
        aa += double(actual[i]) * actual[i];
        bb += double(expected[i]) * expected[i];
        ab += double(actual[i]) * expected[i];
        max_abs = std::max(max_abs, std::abs(actual[i] - expected[i]));
    }
    const double cosine = ab / std::sqrt(aa * bb);
    std::fprintf(stderr, "%s max_abs=%.9g cosine=%.9g\\n", name, max_abs, cosine);
    assert(cosine >= 0.9999 && max_abs <= 1.e-5f);
}

void q8() {
    constexpr Index cols = 3, width = 64, stride = 68;
    std::array<Byte, cols * stride> canonical{}, zero{};
    Q8PanelV2 panels[2];
    for (Index col = 0; col < cols; ++col) {
        for (Index block = 0; block < 2; ++block) {
            auto *raw = canonical.data() + col * stride + block * 34;
            const _Float16 scale = 0.00390625f * (1 + col + block);
            std::memcpy(raw, &scale, 2);
            for (Index i = 0; i < 32; ++i) raw[2 + i] = (i * 13 % 21) - 10 + col;
        }
    }
    for (Index block = 0; block < 2; ++block) pack_q8(panels[block], canonical.data() + block * 34, stride, cols);
    std::array<float, width> input{};
    std::array<float, cols> actual{}, expected{};
    const Tensor x(reinterpret_cast<Byte *>(input.data()), Type::f32, {1, width}, {width, 1});
    const Tensor w(zero.data(), Type::u8, {cols, stride}, {stride, 1}, reinterpret_cast<const Byte *>(panels));
    const Tensor out(reinterpret_cast<Byte *>(actual.data()), Type::f32, {1, cols}, {cols, 1});
    for (std::string_view mode : {"", "q8_0_rne_f32", "ggml_q8_1", "ggml_q8_1_fp32"}) {
        // Aligned inputs isolate dispatch for the default mode. GGML inputs
        // include exact ties and a block whose scale changes on FP16 rounding.
        for (Index i = 0; i < width; ++i) input[i] = (i * 3 % 17 - 8) * 0.125f;
        input[0] = input[32] = 127 * 0.125f;
        if (mode.starts_with("ggml")) {
            input[1] = 0.0625f;
            input[2] = -0.3125f;
            input[32] = 7.37f;
        }
        const auto reference = activations(x, 1, width, mode == "q8_0_rne_f32" ? "" : mode);
        for (Index col = 0; col < cols; ++col) {
            float decoded[width];
            ftt::quantized::decode_row<GGML::Q8_0>(canonical.data() + col * stride, decoded, width);
            expected[col] = dot(reference.data(), decoded, width);
        }
        quantized_matmul({x, w}, {out}, "Q8_0", mode);
        check(mode.empty() ? "Q8_0 default" : mode.data(), actual, expected);
    }
}

void q8_hc_tail() {
    constexpr int blocks = 256, cols = 260, lanes = 4;
    constexpr int tail = cols / q8_panel_n;
    std::vector<Q8PanelV2> weights((tail + 1) * blocks);
    std::array<ActivationBlock, blocks> activation{};
    std::array<float, cols> actual{};
    std::array<float, lanes> expected{};
    for (int k = 0; k < blocks; ++k) {
        activation[k].scale = 0.003731f * (1 + k % 13);
        auto &panel = weights[tail * blocks + k];
        std::fill_n(activation[k].qs, 32, k % 2 ? 127 : -128);
        for (int n = 0; n < lanes; ++n) {
            panel.scale[n] = _Float16(0.0234f + 0.00113f * ((n + k) % 11));
            std::fill_n(panel.qs[0][0][n], 16, -128 + n);
            std::fill_n(panel.qs[0][1][n], 16, -128 + (n + k) % 7);
            const int dot = 16 * activation[k].qs[0] * (-256 + n + (n + k) % 7);
            expected[n] = std::fma(float(dot), activation[k].scale * float(panel.scale[n]), expected[n]);
        }
    }
    q8_matmul(nullptr, weights.data(), 0, activation.data(), 1, cols, blocks, actual.data(),
              [](auto, auto, auto) { std::abort(); });
    assert(std::equal(expected.begin(), expected.end(), actual.end() - lanes));
}

void q4() {
    constexpr Index width = 256, stride = 144, experts = 2, cols = 3, tokens = 2, k = 2;
    constexpr Index bank_stride = cols * stride;
    std::array<std::array<Byte, experts * bank_stride>, 2> canonical{};
    std::array<Byte, experts * bank_stride> zero{};
    Q4PanelV2 panels[2][experts];
    for (Index bank = 0; bank < 2; ++bank) {
        for (Index expert = 0; expert < experts; ++expert) {
            auto *base = canonical[bank].data() + expert * bank_stride;
            for (Index col = 0; col < cols; ++col) {
                auto *raw = base + col * stride;
                const _Float16 d = 0.001953125f * (1 + expert + bank), dmin = 0.00390625f;
                std::memcpy(raw, &d, 2);
                std::memcpy(raw + 2, &dmin, 2);
                std::fill_n(raw + 4, 12, 1 + col);
                for (Index i = 16; i < stride; ++i) raw[i] = (i * (7 + bank) + expert + col) % 256;
            }
            pack_q4(panels[bank][expert], base, stride, cols);
        }
    }
    std::array<float, tokens * k * width> input{};
    for (Index i = 0; i < Index(input.size()); ++i) input[i] = (i * 7 % 23 - 11) * 0.0078125f;
    for (Index i = 0; i < Index(input.size()); i += 64) {
        input[i] = 127 * 0.001953125f;
        input[i + 1] = 0.0009765625f;
        input[i + 32] = 0.213f;
    }
    std::int32_t selected[tokens * k] = {1, 0, 1, 1};
    float route_weights[tokens * k] = {0.625f, 0.375f, 0.25f, 0.75f};
    const Tensor x(reinterpret_cast<Byte *>(input.data()), Type::f32, {tokens, width}, {width, 1});
    const Tensor routed(reinterpret_cast<Byte *>(input.data()), Type::f32, {tokens, k, width}, {k * width, width, 1});
    const Tensor ids(reinterpret_cast<Byte *>(selected), Type::i32, {tokens, k}, {k, 1});
    const Tensor routes(reinterpret_cast<Byte *>(route_weights), Type::f32, {tokens, k}, {k, 1});
    const auto weight = [&](Index bank) {
        return Tensor(zero.data(), Type::u8, {experts, cols, stride}, {bank_stride, stride, 1},
                      reinterpret_cast<const Byte *>(panels[bank]));
    };
    constexpr std::string_view mode = "ggml_q8_1";
    std::array<float, tokens * k * cols> actual_gate{}, expected_gate{};
    std::array<float, tokens * cols> actual_down{}, expected_down{};
    const auto reference = activations(routed, tokens * k, width, mode);
    for (Index route = 0; route < tokens * k; ++route) {
        for (Index col = 0; col < cols; ++col) {
            float gate[width], up[width];
            const Index offset = selected[route] * bank_stride + col * stride;
            ftt::quantized::decode_row<GGML::Q4_K>(canonical[0].data() + offset, gate, width);
            ftt::quantized::decode_row<GGML::Q4_K>(canonical[1].data() + offset, up, width);
            const float *a = reference.data() + route / k * width;
            expected_gate[route * cols + col] = ftt::silu(dot(a, gate, width)) * dot(a, up, width);
            expected_down[route / k * cols + col] += route_weights[route] * dot(reference.data() + route * width, gate, width);
        }
    }
    const Tensor gate_out(reinterpret_cast<Byte *>(actual_gate.data()), Type::f32, {tokens, k, cols}, {k * cols, cols, 1});
    const Tensor down_out(reinterpret_cast<Byte *>(actual_down.data()), Type::f32, {tokens, cols}, {cols, 1});
    routed_gate_up({x, ids, weight(0), weight(1)}, {gate_out}, "Q4_K", mode);
    routed_down({routed, ids, weight(0), routes}, {down_out}, "Q4_K", mode);
    check("Q4_K gate/up", actual_gate, expected_gate);
    check("Q4_K down", actual_down, expected_down);
}

int main(int argc, char **argv) {
    if (argc == 1) q8();
    else if (std::string_view(argv[1]) == "q8-hc-tail") q8_hc_tail();
    else q4();
}
""")
    subprocess.run([
        compiler, "-std=c++20", "-DFTT_ARCH_SPACEMIT_K3", "-ffp-contract=off", "-O2", "-pthread",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)
    for args in ([], ["q4"], ["q8-hc-tail"]):
        result = subprocess.run([str(binary), *args], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
