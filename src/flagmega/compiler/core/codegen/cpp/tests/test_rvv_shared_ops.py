# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SDK-independence, purity, and numerical tests for shared RVV and portable C++ op headers."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import flagmega
from flagmega.compiler.core.codegen.cpp.build_support.toolchain import cpp_include_flags

OPS_ROOT = Path(flagmega.__file__).resolve().parent / "compiler/ops"
FTT_RVV_ARCH = Path(flagmega.__file__).resolve().parents[1] / "ftt/include/ftt/arch/riscv64/arch_types.h"

PROMOTED_SHARED_HEADERS = (
    "attention/codegen/cpp/include/ftt/ops/attention/platforms/riscv64/rvv/qkv_rope.h",
    "attention/codegen/cpp/include/ftt/ops/attention/platforms/riscv64/rvv/paged_attention_blocks.h",
    "attention/codegen/cpp/include/ftt/ops/attention/platforms/riscv64/rvv/paged_attention_blocks.inc",
    "attention/codegen/cpp/include/ftt/ops/attention/rotary_positions.h",
    "conv/codegen/cpp/include/ftt/ops/conv/platforms/riscv64/rvv/speech.h",
    "conv/codegen/cpp/include/ftt/ops/conv/platforms/riscv64/rvv/speech/convolution.h",
    "conv/codegen/cpp/include/ftt/ops/conv/platforms/riscv64/rvv/speech/convolution_f16.h",
    "conv/codegen/cpp/include/ftt/ops/conv/platforms/riscv64/rvv/speech/delay.h",
    "conv/codegen/cpp/include/ftt/ops/conv/platforms/riscv64/rvv/speech/elementwise.h",
    "conv/codegen/cpp/include/ftt/ops/conv/platforms/riscv64/rvv/speech/im2col_norm.h",
    "conv/codegen/cpp/include/ftt/ops/conv/platforms/riscv64/rvv/speech/lstm_quantized.h",
    "conv/codegen/cpp/include/ftt/ops/conv/platforms/riscv64/rvv/speech/normalization.h",
    "conv/codegen/cpp/include/ftt/ops/conv/platforms/riscv64/rvv/speech/projection.h",
    "conv/codegen/cpp/include/ftt/ops/conv/platforms/riscv64/rvv/speech/snake_lstm.h",
    "conv/codegen/cpp/include/ftt/ops/conv/platforms/riscv64/rvv/speech/stft_fft.h",
    "elementwise/codegen/cpp/include/ftt/ops/elementwise/platforms/riscv64/rvv/add.h",
    "embedding/codegen/cpp/include/ftt/ops/embedding/embedding_iq4_xs.h",
    "matmul/codegen/cpp/include/ftt/ops/matmul/platforms/riscv64/rvv/silu_product.h",
    "norm/codegen/cpp/include/ftt/ops/norm/platforms/riscv64/rvv/rms_norm.h",
    "recurrent/codegen/cpp/include/ftt/ops/recurrent/platforms/riscv64/rvv/gdn.h",
    "recurrent/codegen/cpp/include/ftt/ops/recurrent/platforms/riscv64/rvv/gdn/four_tap.h",
    "recurrent/codegen/cpp/include/ftt/ops/recurrent/platforms/riscv64/rvv/gdn/nonlinearity.h",
    "recurrent/codegen/cpp/include/ftt/ops/recurrent/platforms/riscv64/rvv/gdn/output.h",
    "recurrent/codegen/cpp/include/ftt/ops/recurrent/platforms/riscv64/rvv/gdn/reference.h",
    "recurrent/codegen/cpp/include/ftt/ops/recurrent/platforms/riscv64/rvv/gdn/rvv_chunks.h",
    "recurrent/codegen/cpp/include/ftt/ops/recurrent/platforms/riscv64/rvv/gdn/rvv_dispatch.h",
    "recurrent/codegen/cpp/include/ftt/ops/recurrent/platforms/riscv64/rvv/gdn/rvv_prefill.h",
    "recurrent/codegen/cpp/include/ftt/ops/recurrent/platforms/riscv64/rvv/gdn/rvv_step.h",
    "recurrent/codegen/cpp/include/ftt/ops/recurrent/platforms/riscv64/rvv/gdn/rvv_transpose.h",
    "sampling/codegen/cpp/include/ftt/ops/sampling/platforms/riscv64/rvv/greedy_sample.h",
)


def test_shared_rvv_and_portable_headers_have_no_vendor_or_ggml_dependencies():
    forbidden_include = re.compile(
        r'^\s*#\s*include\s*[<"](?:ggml[^>"]*\.h|vec\.h|flagmega/platforms/canaan|ftt/arch/canaan|ftt/ops/[^>"]*canaan)',
        re.MULTILINE,
    )
    forbidden_token = re.compile(r"\b(?:k230|canaan|spacemit)\b", re.IGNORECASE)
    files = [OPS_ROOT / rel for rel in PROMOTED_SHARED_HEADERS]
    if FTT_RVV_ARCH.exists():
        files.append(FTT_RVV_ARCH)
    for path in files:
        assert path.exists(), f"Missing promoted shared header: {path}"
        text = path.read_text(encoding="utf-8")
        assert not forbidden_include.search(text), f"Forbidden include in {path}"
        assert not forbidden_token.search(text), f"Forbidden vendor/hw token in {path}"


@pytest.mark.parametrize("fast_math", [0, 1])
def test_shared_rvv_and_portable_ops_compile_and_run_sdk_independent_on_host(tmp_path, fast_math):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ is required for SDK-independent host C++ tests")

    probe = tmp_path / f"probe_fm{fast_math}.cpp"
    probe.write_text(
        """
#include <ftt/arch/riscv64/arch_types.h>
#include <ftt/ops/attention/rotary_positions.h>
#include <ftt/ops/attention/platforms/riscv64/rvv/paged_attention_blocks.h>
#include <ftt/ops/conv/platforms/riscv64/rvv/speech.h>
#include <ftt/ops/embedding/embedding_iq4_xs.h>
#include <ftt/ops/recurrent/platforms/riscv64/rvv/gdn.h>

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

int main() {
    // 1. Portable rotary embedding
    float cos_row[8] = {}, sin_row[8] = {};
    ftt::ops::attention::portable::rotary_f32_row(3, 8, 10000.0f, cos_row, sin_row);
    assert(std::fabs(cos_row[0] - std::cos(3.0f)) < 1e-6f);
    assert(std::fabs(cos_row[4] - cos_row[0]) < 1e-6f);
    assert(std::fabs(sin_row[0] - std::sin(3.0f)) < 1e-6f);

    const int32_t pos[2] = {0, 2};
    float cos_m[16] = {}, sin_m[16] = {};
    ftt::ops::attention::portable::rotary_positions(pos, 2, 8, 10000.0f, {0, 0, 0, 0}, false, false, cos_m, sin_m);
    const float inp[16] = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8};
    float rot[16] = {};
    ftt::ops::attention::portable::apply_rotary(inp, cos_m, sin_m, 2, 1, 8, 8, rot);
    for (int i = 0; i < 8; ++i) {
        assert(std::fabs(rot[i] - inp[i]) < 1e-6f);
    }

    // 2. Portable IQ4_XS embedding (all-zero block decodes to all-zero row)
    constexpr size_t iq4_block_bytes = ftt::quantized::block_bytes<ftt::quantized::GGML::IQ4_XS>;
    constexpr int iq4_elems = ftt::quantized::block_elements<ftt::quantized::GGML::IQ4_XS>;
    std::vector<uint8_t> weights(2 * iq4_block_bytes, 0);
    const int32_t ids[2] = {0, 1};
    std::vector<float> emb_out(2 * iq4_elems, 1.0f);
    ftt::ops::embedding::portable::embedding_iq4_xs_f32(
        weights.data(), iq4_block_bytes, iq4_elems, ids, 2, emb_out.data());
    for (float v : emb_out) {
        assert(v == 0.0f);
    }

    // 3. Shared GDN depthwise_conv_silu + full gated_delta_rule state/output parity
    const float conv_in[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const float conv_w[32] = {
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
    };
    const float hist[24] = {};
    float next_hist[24] = {};
    float conv_out[8] = {};
    ftt::ops::recurrent::rvv::depthwise_conv_silu(conv_in, conv_w, hist, next_hist, conv_out, 1, 8, 4, 8);
    for (int i = 0; i < 8; ++i) {
        const float expected = conv_in[i] / (1.0f + std::exp(-conv_in[i]));
        assert(std::fabs(conv_out[i] - expected) < 1e-5f);
    }

    // Full gated_delta_rule check (2 tokens, 2 heads, key_width=8, value_width=8)
    ftt::ops::recurrent::rvv::GatedDeltaGeometry gcfg{2, 2, 8, 8, 1e-6f, 1e-6f, false, false};
    const int tokens = 2;
    const int qkv_stride = 2 * gcfg.key_heads * gcfg.key_width + gcfg.value_heads * gcfg.value_width;
    std::vector<float> qkv(tokens * qkv_stride);
    std::vector<float> z_gate(tokens * gcfg.value_heads * gcfg.value_width);
    std::vector<float> beta_p(tokens * gcfg.value_heads);
    std::vector<float> decay_p(tokens * gcfg.value_heads);
    std::vector<float> a_log(gcfg.value_heads, -0.5f);
    std::vector<float> dt_bias(gcfg.value_heads, 0.25f);
    std::vector<float> norm_w(gcfg.value_width, 1.0f);
    const size_t state_elems = size_t(gcfg.value_heads) * gcfg.value_width * gcfg.key_width;
    std::vector<float> init_state(state_elems);
    for (size_t i = 0; i < qkv.size(); ++i) { qkv[i] = 0.1f * float(int(i % 13) - 6); }
    for (size_t i = 0; i < z_gate.size(); ++i) { z_gate[i] = 0.15f * float(int(i % 7) - 3); }
    for (size_t i = 0; i < beta_p.size(); ++i) { beta_p[i] = 0.2f * float(int(i) + 1); }
    for (size_t i = 0; i < decay_p.size(); ++i) { decay_p[i] = -0.3f * float(int(i) + 1); }
    for (size_t i = 0; i < init_state.size(); ++i) { init_state[i] = 0.05f * float(int(i % 11) - 5); }
    std::vector<float> out_gdn(tokens * gcfg.value_heads * gcfg.value_width, 0.0f);
    std::vector<float> out_ref(tokens * gcfg.value_heads * gcfg.value_width, 0.0f);
    std::vector<float> next_gdn(state_elems, 0.0f);
    std::vector<float> next_ref(state_elems, 0.0f);
    ftt::ops::recurrent::rvv::gated_delta_rule(
        qkv.data(), z_gate.data(), beta_p.data(), decay_p.data(), a_log.data(), dt_bias.data(),
        norm_w.data(), init_state.data(), next_gdn.data(), out_gdn.data(), tokens, gcfg, true, false);
    ftt::ops::recurrent::rvv::gated_delta_rule_scalar(
        qkv.data(), z_gate.data(), beta_p.data(), decay_p.data(), a_log.data(), dt_bias.data(),
        norm_w.data(), reinterpret_cast<const ftt::ops::recurrent::rvv::DeltaState *>(init_state.data()),
        reinterpret_cast<ftt::ops::recurrent::rvv::DeltaState *>(next_ref.data()),
        out_ref.data(), tokens, gcfg, true);
    for (size_t i = 0; i < out_gdn.size(); ++i) {
        assert(std::isfinite(out_gdn[i]) && std::fabs(out_gdn[i] - out_ref[i]) < 1e-5f);
    }
    for (size_t i = 0; i < next_gdn.size(); ++i) {
        assert(std::isfinite(next_gdn[i]) && std::fabs(next_gdn[i] - next_ref[i]) < 1e-5f);
    }

    // 4. Shared RVV/scalar speech DSP kernels
    const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float y[4] = {0.5f, 1.0f, 1.5f, 2.0f};
    float z[4] = {};
    ftt::ops::conv::rvv::speech::binary<ftt::ops::conv::rvv::speech::Binary::add>(
        x, y, z, 1, 4, 4, 1, 4, 1);
    for (int i = 0; i < 4; ++i) {
        assert(std::fabs(z[i] - (x[i] + y[i])) < 1e-6f);
    }
    const float w_ln[4] = {1, 1, 1, 1};
    const float b_ln[4] = {0, 0, 0, 0};
    const float zero4[4] = {0, 0, 0, 0};
    float ln_out[4] = {};
    ftt::ops::conv::rvv::speech::add_layer_norm(x, zero4, w_ln, b_ln, ln_out, nullptr, 1, 4, 1e-5f);
    float ln_mean = 0.0f;
    for (float v : ln_out) { ln_mean += v; }
    assert(std::fabs(ln_mean) < 1e-5f);

    float snake_in[4] = {0.0f, 1.0f, -1.0f, 2.0f};
    float snake_a[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float snake_b[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float snake_out[4] = {};
    ftt::ops::conv::rvv::speech::snake_beta(snake_in, nullptr, snake_a, snake_b, snake_out, 1, 4);
    assert(std::fabs(snake_out[0] - 0.0f) < 1e-6f);
    assert(std::isfinite(snake_out[1]) && std::isfinite(snake_out[2]) && std::isfinite(snake_out[3]));

    float q_in[32];
    for (int i = 0; i < 32; ++i) { q_in[i] = float(i - 16) * 0.25f; }
    int8_t q_out[32] = {};
    float q_scale[1] = {};
    ftt::ops::conv::rvv::speech::lstm_quantize_q8(q_in, 1, q_out, q_scale);
    assert(q_scale[0] > 0.0f);
    return 0;
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / f"probe_fm{fast_math}"
    build = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            f"-DFLAGMEGA_FAST_MATH={fast_math}",
            *cpp_include_flags(),
            str(probe),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


def _find_riscv_rvv_toolchain():
    cxx = os.environ.get("K230_RISCV_CXX") or shutil.which("riscv64-unknown-linux-gnu-g++")
    qemu = os.environ.get("QEMU_RISCV64") or shutil.which("qemu-riscv64") or shutil.which("qemu-riscv64-static")
    if cxx and qemu:
        return cxx, qemu
    return None, None


_ALL_SHARED_RVV_PROBE_CPP = """
#include <ftt/arch/riscv64/arch_types.h>
#include <ftt/arch/riscv64/primitive_ops.h>
#include <ftt/arch/riscv64/primitive_ops_math.h>
#include <ftt/arch/riscv64/ukernels.h>
#include <ftt/arch/riscv64/vector.h>
#include <ftt/ops/attention/rotary_positions.h>
#include <ftt/ops/attention/platforms/riscv64/rvv/paged_attention_blocks.h>
#include <ftt/ops/attention/platforms/riscv64/rvv/qkv_rope.h>
#include <ftt/ops/conv/platforms/riscv64/rvv/speech.h>
#include <ftt/ops/elementwise/platforms/riscv64/rvv/add.h>
#include <ftt/ops/embedding/embedding_iq4_xs.h>
#include <ftt/ops/matmul/platforms/riscv64/rvv/silu_product.h>
#include <ftt/ops/norm/platforms/riscv64/rvv/rms_norm.h>
#include <ftt/ops/recurrent/platforms/riscv64/rvv/gdn.h>
#include <ftt/ops/sampling/platforms/riscv64/rvv/greedy_sample.h>

void instantiate_all(const float * qkv, const float * z, const float * beta, const float * decay,
                     const float * a_log, const float * dt_bias, const float * norm_w,
                     const float * state, float * next_state, float * out) {
    ftt::ops::recurrent::rvv::GatedDeltaGeometry cfg{4, 4, 128, 128, 1e-6f, 1e-6f, false, false};
    ftt::ops::recurrent::rvv::gated_delta_rule(
        qkv, z, beta, decay, a_log, dt_bias, norm_w, state, next_state, out, 4, cfg, true, false);
}
"""


@pytest.mark.parametrize("isa", ["rv64gcv_zvfh", "rv64gcv_zvfh_zba_zbb"])
@pytest.mark.parametrize("fast_math", [0, 1])
def test_shared_rvv_ops_cross_compile_gcc(tmp_path, isa, fast_math):
    cxx = os.environ.get("K230_RISCV_CXX") or shutil.which("riscv64-unknown-linux-gnu-g++")
    if not cxx:
        pytest.skip("riscv64 RVV GCC cross-compiler required")

    probe = tmp_path / f"rvv_gcc_{isa}_fm{fast_math}.cpp"
    probe.write_text(_ALL_SHARED_RVV_PROBE_CPP, encoding="utf-8")
    obj = tmp_path / f"rvv_gcc_{isa}_fm{fast_math}.o"
    build = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            f"-march={isa}",
            "-mabi=lp64d",
            f"-DFLAGMEGA_FAST_MATH={fast_math}",
            *cpp_include_flags(),
            "-c",
            str(probe),
            "-o",
            str(obj),
        ],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stdout + build.stderr


@pytest.mark.parametrize("isa", ["rv64gcv_zvfh", "rv64gcv_zvfh_zba_zbb"])
@pytest.mark.parametrize("fast_math", [0, 1])
def test_shared_rvv_ops_cross_compile_clang(tmp_path, isa, fast_math):
    cxx = os.environ.get("K230_RISCV_CXX") or shutil.which("riscv64-unknown-linux-gnu-g++")
    clang = shutil.which("clang++")
    if not cxx or not clang:
        pytest.skip("clang++ and riscv64 sysroot required")
    toolchain_root = Path(cxx).resolve().parent.parent
    sysroot = toolchain_root / "sysroot"
    if not sysroot.is_dir():
        pytest.skip("riscv64 sysroot required for clang++ cross-compile test")

    probe = tmp_path / f"rvv_clang_{isa}_fm{fast_math}.cpp"
    probe.write_text(_ALL_SHARED_RVV_PROBE_CPP, encoding="utf-8")
    clang_obj = tmp_path / f"rvv_clang_{isa}_fm{fast_math}.o"
    clang_build = subprocess.run(
        [
            clang,
            "--target=riscv64-unknown-linux-gnu",
            f"--gcc-toolchain={toolchain_root}",
            f"--sysroot={sysroot}",
            "-std=c++17",
            "-O2",
            f"-march={isa}",
            "-mabi=lp64d",
            "-Werror=undefined-inline",
            f"-DFLAGMEGA_FAST_MATH={fast_math}",
            *cpp_include_flags(),
            "-c",
            str(probe),
            "-o",
            str(clang_obj),
        ],
        capture_output=True,
        text=True,
    )
    assert clang_build.returncode == 0, clang_build.stdout + clang_build.stderr


@pytest.mark.parametrize("vlen", [128, 256, 512])
def test_shared_rvv_ops_run_on_qemu_across_vlens(tmp_path, vlen):
    cxx, qemu = _find_riscv_rvv_toolchain()
    if not cxx or not qemu:
        pytest.skip("riscv64 RVV cross-compiler and qemu-riscv64 required")

    probe = tmp_path / f"rvv_vlen{vlen}.cpp"
    probe.write_text(
        """
#include <ftt/ops/attention/platforms/riscv64/rvv/paged_attention_blocks.h>
#include <ftt/ops/conv/platforms/riscv64/rvv/speech.h>
#include <ftt/ops/recurrent/platforms/riscv64/rvv/gdn.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

int main() {
    // 1. PagedAttention RVV block microkernel across VLEN=128 and VLEN=256+
    constexpr int64_t D = ftt::ops::attention::rvv::paged_attention_head_dim;
    alignas(64) _Float16 k0[D], q0[D], acc[D];
    for (int64_t i = 0; i < D; ++i) {
        k0[i] = _Float16(0.25f);
        q0[i] = _Float16(0.5f);
        acc[i] = _Float16(0.0f);
    }
    const _Float16 * kptrs[1] = {k0};
    const _Float16 * qptrs[1] = {q0};
    float score[1] = {};
    ftt::ops::attention::rvv::dot_block(1, 1, kptrs, qptrs, 0.5f, score, 1);
    // sum_{i=0..127} (0.25 * 0.5) * 0.5 = 128 * 0.125 * 0.5 = 8.0
    assert(std::fabs(score[0] - 8.0f) < 1e-3f);

    // Cancellation-sensitive dot_block test: verifies pairwise-half reduction matches VLEN=128 order.
    alignas(64) _Float16 ck[D], cq[D];
    for (int64_t i = 0; i < D; ++i) {
        const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
        ck[i] = _Float16(sign * (16.0f + 0.125f * float(i % 16)));
        cq[i] = _Float16(1.0f + 0.0625f * float((i * 3) % 8));
    }
    const _Float16 * ck_ptrs[1] = {ck};
    const _Float16 * cq_ptrs[1] = {cq};
    float cscore[1] = {};
    ftt::ops::attention::rvv::dot_block(1, 1, ck_ptrs, cq_ptrs, 0.125f, cscore, 1);
    float lane_acc[16] = {};
    for (int64_t i = 0; i < D; ++i) {
        lane_acc[i % 16] += float(ck[i]) * float(cq[i]);
    }
    for (int j = 0; j < 8; ++j) { lane_acc[j] += lane_acc[j + 8]; }
    for (int j = 0; j < 4; ++j) { lane_acc[j] += lane_acc[j + 4]; }
    for (int j = 0; j < 2; ++j) { lane_acc[j] += lane_acc[j + 2]; }
    const float expected_cscore = (lane_acc[0] + lane_acc[1]) * 0.125f;
    if (__riscv_vsetvlmax_e32m4() == 16) {
        uint32_t got_bits = 0, exp_bits = 0;
        std::memcpy(&got_bits, &cscore[0], sizeof(uint32_t));
        std::memcpy(&exp_bits, &expected_cscore, sizeof(uint32_t));
        assert(got_bits == exp_bits);
    } else {
        assert(std::fabs(cscore[0] - expected_cscore) < 1e-3f);
    }

    alignas(64) uint16_t vrow[D];
    for (int64_t i = 0; i < D; ++i) {
        _Float16 h = _Float16(2.0f);
        std::memcpy(&vrow[i], &h, sizeof(uint16_t));
    }
    const uint16_t * vptrs[1] = {vrow};
    const int64_t limit[1] = {1};
    const _Float16 vs_arr[1] = {_Float16(1.0f)};
    const _Float16 ms_arr[1] = {_Float16(1.0f)};
    const uint8_t ev_arr[1] = {0};
    const _Float16 * vsp[1] = {vs_arr};
    const _Float16 * msp[1] = {ms_arr};
    const uint8_t * evp[1] = {ev_arr};
    for (int64_t chunk = 0; chunk < D; chunk += 32) {
        _Float16 * acc_ptrs[1] = {acc + chunk};
        ftt::ops::attention::rvv::accumulate_block(1, vptrs, size_t(chunk), 0, 1, limit, vsp, msp, evp, acc_ptrs);
    }
    float out[D] = {};
    ftt::ops::attention::rvv::finish_head(acc, 0.0f, 1.0f, false, out);
    for (int64_t i = 0; i < D; ++i) {
        assert(std::fabs(out[i] - 2.0f) < 1e-3f);
    }

    // 2. GDN depthwise_conv_silu + gated_delta_rule RVV path
    const float conv_in[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const float conv_w[32] = {
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
        0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
    };
    const float hist[24] = {};
    float next_hist[24] = {};
    float conv_out[8] = {};
    ftt::ops::recurrent::rvv::depthwise_conv_silu(conv_in, conv_w, hist, next_hist, conv_out, 1, 8, 4, 8);
    for (int i = 0; i < 8; ++i) {
        const float expected = conv_in[i] / (1.0f + std::exp(-conv_in[i]));
        assert(std::fabs(conv_out[i] - expected) < 1e-4f);
    }

    ftt::ops::recurrent::rvv::GatedDeltaGeometry gcfg{2, 2, 8, 8, 1e-6f, 1e-6f, false, false};
    const int tokens = 2;
    const int qkv_stride = 2 * gcfg.key_heads * gcfg.key_width + gcfg.value_heads * gcfg.value_width;
    std::vector<float> qkv(tokens * qkv_stride);
    std::vector<float> z_gate(tokens * gcfg.value_heads * gcfg.value_width);
    std::vector<float> beta_p(tokens * gcfg.value_heads, 0.25f);
    std::vector<float> decay_p(tokens * gcfg.value_heads, -0.35f);
    std::vector<float> a_log(gcfg.value_heads, -0.5f);
    std::vector<float> dt_bias(gcfg.value_heads, 0.2f);
    std::vector<float> norm_w(gcfg.value_width, 1.0f);
    const size_t state_elems = size_t(gcfg.value_heads) * gcfg.value_width * gcfg.key_width;
    std::vector<float> init_state(state_elems, 0.1f);
    for (size_t i = 0; i < qkv.size(); ++i) { qkv[i] = 0.1f * float(int(i % 13) - 6); }
    for (size_t i = 0; i < z_gate.size(); ++i) { z_gate[i] = 0.15f * float(int(i % 7) - 3); }
    std::vector<float> out_rvv(tokens * gcfg.value_heads * gcfg.value_width, 0.0f);
    std::vector<float> out_ref(tokens * gcfg.value_heads * gcfg.value_width, 0.0f);
    std::vector<float> next_rvv(state_elems, 0.0f);
    std::vector<float> next_ref(state_elems, 0.0f);
    ftt::ops::recurrent::rvv::gated_delta_rule(
        qkv.data(), z_gate.data(), beta_p.data(), decay_p.data(), a_log.data(), dt_bias.data(),
        norm_w.data(), init_state.data(), next_rvv.data(), out_rvv.data(), tokens, gcfg, true, false);
    ftt::ops::recurrent::rvv::gated_delta_rule_scalar(
        qkv.data(), z_gate.data(), beta_p.data(), decay_p.data(), a_log.data(), dt_bias.data(),
        norm_w.data(), reinterpret_cast<const ftt::ops::recurrent::rvv::DeltaState *>(init_state.data()),
        reinterpret_cast<ftt::ops::recurrent::rvv::DeltaState *>(next_ref.data()),
        out_ref.data(), tokens, gcfg, true);
    for (size_t i = 0; i < out_rvv.size(); ++i) {
        assert(std::fabs(out_rvv[i] - out_ref[i]) < 1e-4f);
    }
    for (size_t i = 0; i < next_rvv.size(); ++i) {
        assert(std::fabs(next_rvv[i] - next_ref[i]) < 1e-4f);
    }

    // 3. Shared speech RVV add_layer_norm + snake_beta + lstm_quantize_q8
    const float x[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const float ones[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    const float zeros[8] = {};
    float ln[8] = {};
    ftt::ops::conv::rvv::speech::add_layer_norm(x, zeros, ones, zeros, ln, nullptr, 1, 8, 1e-5f);
    float sum = 0.0f;
    for (float v : ln) { sum += v; }
    assert(std::fabs(sum) < 1e-4f);
    float snake_out[8] = {};
    ftt::ops::conv::rvv::speech::snake_beta(x, nullptr, ones, ones, snake_out, 1, 8);
    assert(std::isfinite(snake_out[0]) && std::isfinite(snake_out[7]));
    return 0;
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / f"rvv_vlen{vlen}"
    build = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-static",
            "-march=rv64gcv_zvfh",
            "-mabi=lp64d",
            *cpp_include_flags(),
            str(probe),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    run = subprocess.run(
        [qemu, "-cpu", f"rv64,v=true,vlen={vlen},zvfh=true", str(binary)],
        capture_output=True,
        text=True,
    )
    if run.returncode != 0 and "Property" in run.stderr and "not found" in run.stderr:
        run = subprocess.run(
            [qemu, "-cpu", f"rv64,v=true,vlen={vlen},vext_spec=v1.0", str(binary)],
            capture_output=True,
            text=True,
        )
    if run.returncode in (-4, 132) or "Illegal instruction" in (run.stdout + run.stderr):
        pytest.skip(f"{qemu} does not emulate Zvfh instructions")
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.parametrize("vlen", [128, 256, 512])
def test_shared_rvv_speech_ops_execute_on_qemu_across_vlens(tmp_path, vlen):
    cxx, qemu = _find_riscv_rvv_toolchain()
    if not cxx or not qemu:
        pytest.skip("riscv64 RVV cross-compiler and qemu-riscv64 required")

    probe = tmp_path / f"rvv_speech_vlen{vlen}.cpp"
    probe.write_text(
        """
#include <ftt/ops/conv/platforms/riscv64/rvv/speech.h>
#include <cassert>
#include <cmath>
#include <cstdint>

int main() {
    const float x[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const float y[16] = {0.5f, 1, 1.5f, 2, 2.5f, 3, 3.5f, 4, 4.5f, 5, 5.5f, 6, 6.5f, 7, 7.5f, 8};
    float z[16] = {};
    ftt::ops::conv::rvv::speech::binary<ftt::ops::conv::rvv::speech::Binary::add>(
        x, y, z, 1, 16, 16, 1, 16, 1);
    for (int i = 0; i < 16; ++i) {
        assert(std::fabs(z[i] - (x[i] + y[i])) < 1e-5f);
    }
    const float ones[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    const float zeros[16] = {};
    float ln[16] = {};
    ftt::ops::conv::rvv::speech::add_layer_norm(x, zeros, ones, zeros, ln, nullptr, 1, 16, 1e-5f);
    float sum = 0.0f;
    for (float v : ln) { sum += v; }
    assert(std::fabs(sum) < 1e-4f);

    float snake_out[16] = {};
    ftt::ops::conv::rvv::speech::snake_beta(x, nullptr, ones, ones, snake_out, 1, 16);
    for (int i = 0; i < 16; ++i) {
        const float expected = x[i] + std::sin(x[i]) * std::sin(x[i]);
        assert(std::fabs(snake_out[i] - expected) < 1e-3f);
    }

    float q_in[32];
    for (int i = 0; i < 32; ++i) { q_in[i] = float(i - 16) * 0.25f; }
    int8_t q_out[32] = {};
    float q_scale[1] = {};
    ftt::ops::conv::rvv::speech::lstm_quantize_q8(q_in, 1, q_out, q_scale);
    assert(q_scale[0] > 0.0f && q_out[0] == -127);
    return 0;
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / f"rvv_speech_vlen{vlen}"
    build = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-static",
            "-march=rv64gcv",
            "-mabi=lp64d",
            *cpp_include_flags(),
            str(probe),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    run = subprocess.run(
        [qemu, "-cpu", f"rv64,v=true,vlen={vlen},vext_spec=v1.0", str(binary)],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
