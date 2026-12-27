# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for unified TOML allowed_variants dispatch and SM120 OOTB lowering."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
import torch

from flagmega.compiler import Compiler
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.contracts.schedule_tuning import TUNING_FILE_ENV, lookup_schedule_rule
from flagmega.evaluator.backends.torch_backend import TorchEvaluator
from flagmega.ir import DType, F, Module, Placement, tensor_type, verify_module
from flagmega.options import CompileOptions
from flagmega.targets.nvidia.sm120.target import NvidiaSm120Machine, NvidiaSm120Target


def _compile_artifact(module, target_name: str, out_dir):
    from flagmega.artifacts import write_artifact

    compiled = Compiler(CompileOptions(target=target_name, codegen_backend="triton")).compile(module).module
    write_artifact(compiled, out_dir, target=target_name, emit_executable=True, codegen_backend="triton")
    return compiled, (out_dir / "generated_kernels.py").read_text()


def test_allowed_variants_selects_variant_and_tile_from_sm120_toml():
    hw = NvidiaSm120Target().hardware
    legal_nvfp4 = ("sm120_nvfp4_mma", "sm120_nvfp4_gemv", "local")

    r_decode = lookup_schedule_rule(
        hw, ScheduleProblem("matmul", m=1, n=4096, k=4096, dtype=DType.BFLOAT16, weight_encoding="nvfp4"),
        allowed_variants=legal_nvfp4,
    )
    assert r_decode is not None and r_decode.variant == "sm120_nvfp4_gemv"

    r_prefill = lookup_schedule_rule(
        hw, ScheduleProblem("matmul", m=64, n=4096, k=4096, dtype=DType.BFLOAT16, weight_encoding="nvfp4"),
        allowed_variants=legal_nvfp4,
    )
    assert r_prefill is not None and r_prefill.variant == "sm120_nvfp4_mma"
    assert (r_prefill.candidate.tile_m, r_prefill.candidate.tile_n, r_prefill.candidate.tile_k) == (64, 128, 128)

    r_w4a4 = lookup_schedule_rule(
        hw,
        ScheduleProblem(
            "matmul", m=4096, n=4096, k=4096, dtype=DType.BFLOAT16,
            weight_encoding="nvfp4", activation_encoding="nvfp4",
        ),
        allowed_variants=("sm120_nvfp4_mma_w4a4", "sm120_nvfp4_mma"),
    )
    assert r_w4a4 is not None and r_w4a4.variant == "sm120_nvfp4_mma_w4a4"
    assert (r_w4a4.candidate.tile_m, r_w4a4.candidate.tile_n, r_w4a4.candidate.num_stages) == (128, 128, 3)

    r_iq4_short = lookup_schedule_rule(
        hw, ScheduleProblem("matmul", m=1, n=5120, k=5120, dtype=DType.BFLOAT16, weight_encoding="iq4_xs"),
        allowed_variants=("nvidia_dp4a", "local"),
    )
    assert r_iq4_short is not None and r_iq4_short.extra_param("dp4a_schedule") == "pipelined_cs"

    r_iq4_long = lookup_schedule_rule(
        hw, ScheduleProblem("matmul", m=1, n=5120, k=17408, dtype=DType.BFLOAT16, weight_encoding="iq4_xs"),
        allowed_variants=("nvidia_dp4a", "local"),
    )
    assert r_iq4_long is not None and r_iq4_long.extra_param("dp4a_schedule") == "chunked_cs"

    r_attn_short = lookup_schedule_rule(
        hw, ScheduleProblem("attention", m=104, n=128, k=128, dtype=DType.BFLOAT16),
        allowed_variants=("sm120_flash", "local"),
    )
    assert r_attn_short is not None and r_attn_short.variant == "sm120_flash"
    assert (r_attn_short.candidate.tile_m, r_attn_short.candidate.tile_n) == (32, 64)

    r_attn_long = lookup_schedule_rule(
        hw, ScheduleProblem("attention", m=4096, n=128, k=128, dtype=DType.BFLOAT16),
        allowed_variants=("sm120_flash", "local"),
    )
    assert r_attn_long is not None and r_attn_long.variant == "sm120_flash"
    assert (r_attn_long.candidate.tile_m, r_attn_long.candidate.tile_n) == (64, 32)


def test_external_schedule_override_switches_variant_without_python_edits(tmp_path, monkeypatch):
    override = tmp_path / "override.toml"
    override.write_text(
        'schema = "flagmega.schedule-tuning/v1"\n\n'
        '[[rules]]\n'
        'target = "nvidia-sm120"\n'
        'op_kind = "matmul"\n'
        'variant = "sm120_nvfp4_gemv"\n'
        'dtype = "bfloat16"\n'
        'weight_encoding = "nvfp4"\n'
        'm_range = [16, 128]\n'
        'tile_m = 1\n'
        'tile_n = 4\n'
        'tile_k = 256\n'
        'num_warps = 4\n'
        'rationale = "Override M=64 to GEMV for testing"\n'
    )
    monkeypatch.setenv(TUNING_FILE_ENV, str(override))

    class Nvfp4M64(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (64, 256)))
            codes = self.input("codes", tensor_type("uint8", (256, 128)))
            scales = self.input("scales", tensor_type("uint8", (256, 16)))
            tscale = self.input("tscale", tensor_type("float32", (1, 1)))
            q = F.tensors.quantize(
                codes, scales, tscale,
                encoding="nvfp4", logical_dtype="bfloat16", logical_width=256, scale_block=(1, 16),
            )
            out = F.math.matmul(x, q, transpose_b=True)
            self.function("main", (x, codes, scales, tscale), (out,))

    mod = verify_module(
        Nvfp4M64(
            dialect="high_level", stage="imported", entry="main",
            metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"},
        ).build()
    )
    _, src = _compile_artifact(mod, "nvidia-sm120", tmp_path / "art_override")
    assert "# flagmega-kernel: quantized_matmul/sm120_nvfp4_gemv" in src


def test_query_schedule_cli_resolves_allowed_variants():
    run = subprocess.run(
        [
            sys.executable, "-m", "flagmega", "query", "schedule",
            "--target", "nvidia-sm120", "--op-kind", "matmul", "--weight-encoding", "nvfp4",
            "--dtype", "bfloat16", "--m", "64", "--n", "4096", "--k", "4096",
            "--allowed-variants", "sm120_nvfp4_mma,sm120_nvfp4_gemv,local", "--json",
        ],
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(run.stdout)
    assert payload["ok"] is True
    resolved = payload["result"]["resolved"]
    assert resolved["variant"] == "sm120_nvfp4_mma"


def test_sm120_default_placement_and_scalar_elementwise_vectorization():
    from flagmega.contracts.target import ModuleProfile

    opts = NvidiaSm120Machine().default_ftt_options()
    assert opts.placements == (Placement((4, 8), "yx", "bb"),)
    target = NvidiaSm120Target()
    assert target.codegen_architecture == "sm120"

    class DecodeGraph(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (1, 512)))
            y = F.math.add(x, x, name="small_add")
            big = self.input("big", tensor_type("bfloat16", (128, 512)))
            z = F.math.add(big, big, name="big_add")
            self.function("main", (x, big), (y, z))

    mod = DecodeGraph(
        dialect="high_level", stage="imported", entry="main",
        metadata={"scope": "text-decoder", "hidden_size": 512},
    ).build()
    profiled = target.for_profile(ModuleProfile.from_module(mod))
    assert profiled.options.placements == (Placement((1,), "x", "b"),)
    assert profiled.ordinary_decode is True
    assert profiled.prefer_scalar_vectorization(mod.node_map["small_add"], mod) is False
    assert profiled.prefer_scalar_vectorization(mod.node_map["big_add"], mod) is True


def test_w4a4_nvfp4_hoists_shared_dynamic_quantization_across_qkv(tmp_path):
    class SharedQkv(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (512, 256)))
            c1 = self.input("c1", tensor_type("uint8", (256, 128)))
            s1 = self.input("s1", tensor_type("uint8", (256, 16)))
            t1 = self.input("t1", tensor_type("float32", (1, 1)))
            c2 = self.input("c2", tensor_type("uint8", (256, 128)))
            s2 = self.input("s2", tensor_type("uint8", (256, 16)))
            t2 = self.input("t2", tensor_type("float32", (1, 1)))
            w1 = F.tensors.quantize(c1, s1, t1, encoding="nvfp4", logical_dtype="bfloat16", logical_width=256, scale_block=(1, 16))
            w2 = F.tensors.quantize(c2, s2, t2, encoding="nvfp4", logical_dtype="bfloat16", logical_width=256, scale_block=(1, 16))
            y1 = F.math.matmul(x, w1, transpose_b=True)
            y2 = F.math.matmul(x, w2, transpose_b=True)
            out = F.math.add(y1, y2)
            self.function("main", (x, c1, s1, t1, c2, s2, t2), (out,))

    mod = verify_module(
        SharedQkv(
            dialect="high_level", stage="imported", entry="main",
            metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"},
        ).build()
    )
    compiled, src = _compile_artifact(mod, "nvidia-sm120", tmp_path / "shared_qkv")
    sels = [s.candidate_id for s in compiled.selections if s.point_id.startswith("tir.")]
    assert sels.count("tir.quantize_nvfp4.sm120_dynamic") == 1
    assert sels.count("tir.quantized_matmul.sm120_nvfp4_mma_w4a4") == 2
    assert "sm120_nvfp4_mma_w4a4" in src


@pytest.mark.parametrize(("interleaved", "round_products"), [(False, False), (True, False), (False, True)])
def test_rope_evaluator_parity_and_sm120_compilation(tmp_path, interleaved, round_products):
    class RopeMod(Module):
        def forward(self):
            v = self.input("v", tensor_type("bfloat16", (32, 8, 64)))
            t = self.input("t", tensor_type("float32", (32, 2, 32)))
            out = F.nn.rope(v, t, interleaved=interleaved, round_products=round_products)
            self.function("main", (v, t), (out,))

    mod = verify_module(
        RopeMod(
            dialect="high_level", stage="imported", entry="main",
            metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"},
        ).build()
    )
    gen = torch.Generator().manual_seed(11)
    v = torch.randn((32, 8, 64), generator=gen).bfloat16()
    t = torch.randn((32, 2, 32), generator=gen).float()
    (actual,) = TorchEvaluator({}).run(mod, {"v": v, "t": t})
    work = v.dtype if round_products else t.dtype
    if interleaved:
        a, b = v.reshape(32, 8, 32, 2)[..., 0].to(work), v.reshape(32, 8, 32, 2)[..., 1].to(work)
        real = a * t[:, 0:1, :].to(work) - b * t[:, 1:2, :].to(work)
        imag = b * t[:, 0:1, :].to(work) + a * t[:, 1:2, :].to(work)
        expected = torch.stack((real, imag), dim=-1).reshape(32, 8, 64).to(v.dtype)
    else:
        a, b = v[..., :32].to(work), v[..., 32:].to(work)
        real = a * t[:, 0:1, :].to(work) - b * t[:, 1:2, :].to(work)
        imag = b * t[:, 0:1, :].to(work) + a * t[:, 1:2, :].to(work)
        expected = torch.cat((real, imag), dim=-1).to(v.dtype)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    compiled, _ = _compile_artifact(mod, "nvidia-sm120", tmp_path / f"rope_{interleaved}_{round_products}")
    progs = compiled.metadata["kernel_program_partition"]
    assert any(p["grid"][0] == 32 for p in progs)


def test_layer_norm_multi_cta_tiling_on_sm120(tmp_path):
    class LnMod(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (64, 512)))
            s = self.input("s", tensor_type("bfloat16", (512,)))
            b = self.input("b", tensor_type("bfloat16", (512,)))
            out = F.nn.layer_norm(x, s, b, axis=-1, epsilon=1e-6, round_before_scale=True)
            self.function("main", (x, s, b), (out,))

    mod = verify_module(
        LnMod(
            dialect="high_level", stage="imported", entry="main",
            metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"},
        ).build()
    )
    compiled, _ = _compile_artifact(mod, "nvidia-sm120", tmp_path / "ln_sm120")
    progs = compiled.metadata["kernel_program_partition"]
    assert any(p["grid"][0] == 64 for p in progs)
