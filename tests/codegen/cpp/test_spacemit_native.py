# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from hashlib import sha256
from types import SimpleNamespace

import pytest

from flagmega.compiler.core.codegen.cpp.backend import CppCodegenBackend
from flagmega.errors import ArtifactError, CodegenError


@pytest.mark.parametrize("prefix", ["", "buckets/decode/"])
def test_k3_library_requires_riscv_elf(tmp_path, prefix):
    relative = prefix + "libflagmega_generated.so"
    library = tmp_path / relative
    library.parent.mkdir(parents=True, exist_ok=True)
    payload = bytes.fromhex("7f454c4602010100000000000000000003003e00") + bytes(44)
    library.write_bytes(payload)
    digest = sha256(payload).hexdigest()
    manifest = {"target": "spacemit-k3", "codegen": {"library": relative, "library_sha256": digest}}
    sections = {"codegen.library": SimpleNamespace(path=relative, sha256=digest, kind="codegen.cpp-library/v1")}
    with pytest.raises(ArtifactError, match="RISC-V"):
        CppCodegenBackend().verify_manifest_codegen(tmp_path, manifest, sections)


@pytest.mark.parametrize("target", ["spacemit-k3", "espressif-esp32p4"])
def test_native_executable_requires_a_library(tmp_path, target):
    backend = CppCodegenBackend()
    manifest = {"target": target, "codegen": {"library": None}}

    with pytest.raises(ArtifactError, match="requires a built library"):
        backend.verify_manifest_codegen(tmp_path, manifest, {})
    assert "codegen.library" in backend.required_sections(manifest)
    with pytest.raises(CodegenError, match="requires a built library"):
        backend.validate_options({"cpp_build_library": False}, target=target, emit_executable=True)


def test_k3_verifier_rejects_non_object_runner_layout(tmp_path, monkeypatch):
    from dataclasses import asdict

    from flagmega.abi.native.config import CppCodegenConfig
    from flagmega.compiler.core.codegen.cpp import renderer
    from flagmega.compiler.core.codegen.cpp.platforms.spacemit.k3.package import RUNNER_SCHEMA

    monkeypatch.setattr(renderer, "describe_cpp_package", lambda *args, **kwargs: {
        "native_runner": {"schema": RUNNER_SCHEMA, "arguments": []},
    })
    manifest = {"target": "spacemit-k3", "codegen": {
        "cpp_codegen_config": asdict(CppCodegenConfig()), "native_runner": ["invalid"],
    }}
    with pytest.raises(ArtifactError, match="Native runner layout"):
        CppCodegenBackend().verify_artifact_module(tmp_path, manifest, SimpleNamespace(metadata={}))


def test_k3_native_quantized_blocks_match_reference(tmp_path):
    import shutil
    import struct
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.ir.formats.quantized import decode_native_rows

    torch = pytest.importorskip("torch")
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    cases = {"Q4_K": 144, "Q8_0": 34, "Q6_K": 210, "Q5_K": 176, "IQ4_NL": 18, "Q4_0": 18}
    source = tmp_path / "blocks.cc"
    target = tmp_path / "blocks"
    calls = "\n".join(f"    decode<GGML::{encoding}>();" for encoding in cases)
    source.write_text(
        """
#include <cstdio>
#include <cstdlib>
#include <ftt/arch/spacemit/quant_codec_panels.h>
static_assert(sizeof(ftt::k3::Q4PanelV2) * 100 <= 105 * 144 * ftt::k3::q4_panel_n);
using namespace ftt::quantized;
template <GGML E> void decode() {
    std::uint8_t input[block_bytes<E>];
    float output[block_elements<E>];
    if (fread(input, 1, sizeof(input), stdin) != sizeof(input)) std::abort();
    decode_block<E>(input, output);
    if (fwrite(output, 1, sizeof(output), stdout) != sizeof(output)) std::abort();
}
int main() {
""" + calls + "\n}\n"
    )
    subprocess.run([compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-I", str(FTT_INCLUDE_DIR),
                    str(source), "-o", str(target)], check=True)
    blocks = []
    expected = []
    for encoding, size in cases.items():
        block = bytearray((i * 83 + 91) % 256 for i in range(size))
        if encoding == "Q6_K":
            block[208:210] = struct.pack("<e", 0.082)
        else:
            block[:2] = struct.pack("<e", 0.113)
            if encoding in {"Q4_K", "Q5_K"}:
                block[2:4] = struct.pack("<e", 0.038)
        expected.extend(decode_native_rows(torch.tensor([list(block)], dtype=torch.uint8), encoding).flatten().tolist())
        blocks.append(block)
    result = subprocess.run([str(target)], input=b"".join(blocks), capture_output=True, check=True)
    assert list(struct.unpack(f"<{len(expected)}f", result.stdout)) == expected


def test_k3_native_binary_runs_fp32_add(tmp_path):
    import ctypes
    import shutil
    import subprocess

    from flagmega import ir
    from flagmega.cli import main
    from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.compiler.core.codegen.cpp.renderer import render_cpp_source_package

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    value_type = ir.tensor_type("float32", (1, 4))
    a = builder.var("lhs", value_type, id="lhs")
    b = builder.var("rhs", value_type, id="rhs")
    y = builder.call("math.add", (a, b), value_type, id="sum")
    builder.function("main", (a, b), (y,))
    ir_path = ir.emit_module(builder.build(entry="main"), tmp_path / "input.py")
    stage_dir = tmp_path / "compiled"
    assert main(["compile", "--input", str(ir_path), "--target", "spacemit-k3",
                 "--codegen-backend", "cpp", "--output", str(stage_dir), "--json"]) == 0
    selected = ir.load_module(stage_dir / "ir" / "final.py")
    package = render_cpp_source_package(selected, stage_dir)
    source = stage_dir / package["source"]
    binary = tmp_path / "kernels.so"
    subprocess.run([
        compiler, "-std=c++20", "-DFTT_ARCH_SPACEMIT_K3", "-shared", "-fPIC", "-pthread", "-O2",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)

    class LaunchContext(ctypes.Structure):
        _fields_ = [
            ("user", ctypes.c_void_p), ("resolve", ctypes.c_void_p),
            ("spans", ctypes.POINTER(ctypes.c_uint64)), ("ordinal", ctypes.c_size_t),
        ]

    class FlagmegaLaunchContext(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_uint32), ("flags", ctypes.c_uint32),
            ("stream", ctypes.c_void_p), ("scratch", ctypes.c_void_p), ("platform_ctx", ctypes.c_void_p),
        ]

    lib = ctypes.CDLL(str(binary))
    kernel = lib.flagmega_launch
    kernel.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_uint32, ctypes.POINTER(FlagmegaLaunchContext),
    ]
    kernel.restype = ctypes.c_int
    assert lib.flagmega_abi_version() == 3
    assert lib.flagmega_dim_count() == 0
    array = ctypes.c_float * 4
    lhs, rhs, out = array(1, -2, 3, 4), array(3, 2, -3, 1), array()
    args = (ctypes.c_void_p * 3)(*(ctypes.addressof(x) for x in (lhs, rhs, out)))
    spans = (ctypes.c_uint64 * 2)()
    context = LaunchContext(None, None, spans, 0)
    launch_ctx = FlagmegaLaunchContext(ctypes.sizeof(FlagmegaLaunchContext), 0, None, None, ctypes.addressof(context))
    assert kernel(args, None, 0, ctypes.byref(launch_ctx)) == 0
    assert list(out) == [4, 0, 0, 5]
    assert context.ordinal == 1
    assert 0 < spans[0] <= spans[1]


def test_k3_nested_workspace_uses_the_active_token_count():
    from flagmega.compiler.core.codegen.cpp.platforms.spacemit.k3.package import _nested

    parent = {"pools": [{"name": "scratch", "storage": "workspace"}]}
    child = {"arguments": [], "pools": [{"storage": "workspace"}]}
    call = {
        "callee": "layer",
        "arguments": [],
        "results": [],
        "memory_pools": [{
            "memory_space": "workspace", "offset": 64,
            "offset_linear": {"symbol": "tokens", "stride_bytes": 128},
        }],
    }
    assert _nested(call, child, parent)["values"] == ["scratch + (64 + std::int64_t(dim_tokens) * 128)"]


def test_k3_ple_grouped_gate_matches_prefill_rounding(tmp_path):
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    source = tmp_path / "ple.cc"
    binary = tmp_path / "ple"
    source.write_text("""
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    constexpr int width = 2048, groups = 4, count = width * groups;
    std::array<float, count> ks, qs, key, query, a, b, products;
    std::array<float, width> ones, zero{};
    std::array<float, groups> a_stats, b_stats, prefill, decode, factor;
    for (int i = 0; i < count; ++i) {
        key[i] = ((i * 19 % 97) - 48) * 0.071f;
        query[i] = ((i * 11 % 113) - 56) * 0.317f;
        ks[i] = 1.f + (i % 7) * 0.024f;
        qs[i] = 1.f - (i % 11) * 0.018f;
    }
    constexpr float epsilon = 1.e-6f, scale = 0.0220970869f;
    factor.fill(scale);
    ones.fill(1);
    const auto grouped = [](auto &items) {
        return Tensor(reinterpret_cast<Byte *>(items.data()), Type::f32,
                      {1, groups, width}, {count, width, 1});
    };
    const auto flat = [](auto &items) {
        return Tensor(reinterpret_cast<Byte *>(items.data()), Type::f32,
                      {static_cast<Index>(items.size())}, {1});
    };
    norm_stats({grouped(key)}, {flat(a_stats)}, -1, false);
    norm_stats({grouped(query)}, {flat(b_stats)}, -1, false);
    norm_apply({grouped(key), flat(a_stats), flat(ones), flat(zero)}, {grouped(a)}, -1, epsilon, false);
    norm_apply({grouped(query), flat(b_stats), flat(ones), flat(zero)}, {grouped(b)}, -1, epsilon, false);
    mul({grouped(a), grouped(ks)}, {grouped(a)});
    mul({grouped(b), grouped(qs)}, {grouped(b)});
    mul({grouped(a), grouped(b)}, {grouped(products)});
    reduce_sum({grouped(products)}, {flat(prefill)}, {-1});
    mul({flat(prefill), flat(factor)}, {flat(prefill)});
    ple_gate({flat(prefill)}, {flat(prefill)});
    ple_grouped_gate({grouped(key), grouped(query), grouped(ks), grouped(qs)}, {flat(decode)},
                     epsilon, epsilon, scale);
    return prefill != decode;
}
""")
    subprocess.run([
        compiler, "-std=c++20", "-DFTT_ARCH_SPACEMIT_K3", "-ffp-contract=off", "-O2", "-pthread",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)


def test_k3_q8_projection_uses_fp32_scale_and_round_to_even(tmp_path):
    import shutil
    import struct
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.ir.formats.block_scaled import Q8_0_RNE_F32, block_scaled_linear

    torch = pytest.importorskip("torch")
    weight = torch.tensor([list(struct.pack("<e", 0.5)) + [1] * 32], dtype=torch.uint8)
    values = torch.zeros(1, 32)
    values[0, :4] = torch.tensor([127, 0.5, 1.5, -2.5])
    expected = block_scaled_linear(values, weight, torch.ones(1, 1), block_n=1, block_k=32,
                                   activation_quantization=Q8_0_RNE_F32, weight_encoding="Q8_0")
    assert expected.item() == 63.5
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    source = tmp_path / "q8.cc"
    binary = tmp_path / "q8"
    source.write_text("""
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    alignas(64) float input[32] = {127, 0.5, 1.5, -2.5};
    alignas(64) Byte weight[34];
    weight[0] = 0;
    weight[1] = 56;
    std::fill(weight + 2, weight + 34, 1);
    float result = 0;
    const Tensor activation(reinterpret_cast<Byte *>(input), Type::f32, {1, 32}, {32, 1});
    const Tensor packed(weight, Type::u8, {1, 34}, {34, 1});
    const Tensor out(reinterpret_cast<Byte *>(&result), Type::f32, {1, 1}, {1, 1});
    quantized_matmul({activation, packed}, {out}, "Q8_0", "q8_0_rne_f32");
    return result != 63.5f;
}
""")
    subprocess.run([
        compiler, "-std=c++20", "-DFTT_ARCH_SPACEMIT_K3", "-ffp-contract=off", "-O2", "-pthread",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)


def test_k3_q4_activations_keep_per_group_half_scales(tmp_path):
    import shutil
    import subprocess

    from flagmega.compiler.core.codegen.cpp.build import FTT_INCLUDE_DIR
    from flagmega.ir.formats.block_scaled import ggml_q8_1_hp_dequantize

    torch = pytest.importorskip("torch")
    values = torch.zeros(2, 256)
    values[0, ::32] = 127 * torch.arange(1, 9)
    values[0, 1:4] = torch.tensor([0.5, 1.5, -2.5])
    expected = ggml_q8_1_hp_dequantize(values)[0, 0].item()
    assert expected == 126.968994140625
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    source = tmp_path / "q4.cc"
    binary = tmp_path / "q4"
    source.write_text("""
#include <ftt/ftt_v2.h>
#include <ftt/arch/spacemit/host_api.h>
using namespace ftt::kernels::strided;

int main() {
    alignas(64) float input[512] = {};
    for (int group = 0; group < 8; ++group) input[group * 32] = 127 * (group + 1);
    input[1] = 0.5f;
    input[2] = 1.5f;
    input[3] = -2.5f;
    const Tensor tensor(reinterpret_cast<Byte *>(input), Type::f32, {2, 256}, {256, 1});
    const auto values = activations(tensor, 2, 256, "q8_1_rne_hp");
    return values[0] != 126.968994140625f || values[1] != 0 || values[2] != -values[3] ||
           std::any_of(values.begin() + 256, values.end(), [](float value) { return value != 0; });
}
""")
    subprocess.run([
        compiler, "-std=c++20", "-DFTT_ARCH_SPACEMIT_K3", "-ffp-contract=off", "-O2", "-pthread",
        "-I", str(FTT_INCLUDE_DIR), str(source), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)
