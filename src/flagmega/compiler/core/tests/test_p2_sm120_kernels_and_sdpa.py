# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for P2 SM120 TOML-scheduled kernels and nn.scaled_dot_product_attention."""

from __future__ import annotations
from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources

import pytest
import torch

from flagmega import ir
from flagmega.compiler import Compiler
from flagmega.compiler.core.evaluator.backends.torch_backend import TorchEvaluator
from flagmega.ir import F, Module, tensor_type, verify_module
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.compiler.core.options import CompileOptions
from flagmega.compiler.targets.nvidia.sm120.target import NvidiaSm120Target
from flagmega.compiler.targets.nvidia.sm90.target import NvidiaSm90Target


def _compile_source(module, target_name: str, tmp_path) -> str:
    from flagmega.artifacts import write_artifact

    compiled = Compiler(CompileOptions(target=target_name, codegen_backend="triton")).compile(module).module
    out = tmp_path / f"art_{target_name}"
    write_artifact(compiled, out, target=target_name, emit_executable=True, codegen_backend="triton")
    return read_program_sources(out)


def _sdpa_module(m: int, n: int, hq: int, hkv: int, dim: int, *, causal: bool):
    class SdpaModel(Module):
        def forward(self):
            q = self.input("q", tensor_type("bfloat16", (m, hq, dim)))
            k = self.input("k", tensor_type("bfloat16", (n, hkv, dim)))
            v = self.input("v", tensor_type("bfloat16", (n, hkv, dim)))
            out = F.nn.scaled_dot_product_attention(q, k, v, causal=causal)
            self.function("main", (q, k, v), (out,))

    return verify_module(
        SdpaModel(
            dialect="high_level", stage="imported", entry="main",
            metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"},
        ).build()
    )


@pytest.mark.parametrize(("m", "n", "hq", "hkv", "dim", "causal"), [
    (8, 8, 4, 2, 16, True),
    (6, 10, 4, 4, 16, False),
    (4, 12, 8, 2, 32, True),
])
def test_sdpa_evaluator_parity(m, n, hq, hkv, dim, causal):
    module = _sdpa_module(m, n, hq, hkv, dim, causal=causal)
    gen = torch.Generator().manual_seed(7)
    q = torch.randn((m, hq, dim), generator=gen).bfloat16()
    k = torch.randn((n, hkv, dim), generator=gen).bfloat16()
    v = torch.randn((n, hkv, dim), generator=gen).bfloat16()
    (actual,) = TorchEvaluator({}).run(module, {"q": q, "k": k, "v": v})

    k_exp = k.repeat_interleave(hq // hkv, dim=1)
    v_exp = v.repeat_interleave(hq // hkv, dim=1)
    qf = q.transpose(0, 1).float()
    kf = k_exp.transpose(0, 1).float()
    vf = v_exp.transpose(0, 1).float()
    scores = (qf @ kf.transpose(-1, -2)) * (dim ** -0.5)
    if causal:
        q_pos = torch.arange(m)[:, None]
        k_pos = torch.arange(n)[None, :]
        scores = scores.masked_fill(k_pos > (n - m) + q_pos, float("-inf"))
    expected = (scores.softmax(-1) @ vf).transpose(0, 1).bfloat16()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_sdpa_dispatches_sm120_flash_for_prefill_and_local_for_small_or_sm90(tmp_path):
    prefill_mod = _sdpa_module(64, 64, 8, 2, 128, causal=True)
    sm120_src = _compile_source(prefill_mod, "nvidia-sm120", tmp_path / "sm120_prefill")
    assert "# flagmega-kernel: sdpa/sm120_flash" in sm120_src

    small_mod = _sdpa_module(4, 4, 8, 2, 128, causal=True)
    sm120_small_src = _compile_source(small_mod, "nvidia-sm120", tmp_path / "sm120_small")
    assert "# flagmega-kernel: sdpa/portable" in sm120_small_src

    sm90_src = _compile_source(prefill_mod, "nvidia-sm90", tmp_path / "sm90_prefill")
    assert "# flagmega-kernel: sdpa/portable" in sm90_src


def _nvfp4_matmul_module(m: int, n: int = 256, k: int = 256):
    class Nvfp4Model(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (m, k)))
            codes = self.input("codes", tensor_type("uint8", (n, k // 2)))
            scales = self.input("scales", tensor_type("uint8", (n, k // 16)))
            tscale = self.input("tscale", tensor_type("float32", (1, 1)))
            q = F.tensors.quantize(
                codes, scales, tscale,
                encoding="nvfp4", logical_dtype="bfloat16", logical_width=k, scale_block=(1, 16),
            )
            out = F.math.matmul(x, q, transpose_b=True)
            self.function("main", (x, codes, scales, tscale), (out,))

    return verify_module(
        Nvfp4Model(
            dialect="high_level", stage="imported", entry="main",
            metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"},
        ).build()
    )


def test_nvfp4_dispatches_sm120_mma_and_gemv_and_sm90_local(tmp_path):
    decode_mod = _nvfp4_matmul_module(1, n=128)
    assert "# flagmega-kernel: quantized_matmul/sm120_nvfp4_gemv" in _compile_source(
        decode_mod, "nvidia-sm120", tmp_path / "sm120_gemv"
    )
    assert "# flagmega-kernel: quantized_matmul/portable" in _compile_source(
        decode_mod, "nvidia-sm90", tmp_path / "sm90_gemv"
    )
    scaled_mma = _compile_source(_nvfp4_matmul_module(1), "nvidia-sm120", tmp_path / "sm120_scaled_mma")
    assert "_nvfp4_dot_scaled_matmul(" in scaled_mma
    assert "SINGLE_M=True" in scaled_mma

    prefill_mod = _nvfp4_matmul_module(64)
    assert "# flagmega-kernel: quantized_matmul/sm120_nvfp4_mma" in _compile_source(
        prefill_mod, "nvidia-sm120", tmp_path / "sm120_mma"
    )
    assert "# flagmega-kernel: quantized_matmul/portable" in _compile_source(
        prefill_mod, "nvidia-sm90", tmp_path / "sm90_mma"
    )


def test_iq4_xs_dispatches_dp4a_on_sm120_and_native_projection_on_sm90(tmp_path):
    n, k = 256, 256
    # IQ4_XS stores 136 bytes per 256-element superblock.
    class Iq4Model(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (1, k)))
            codes = self.input("codes", tensor_type("uint8", (n, 136)))
            q = F.tensors.quantize(
                codes, encoding="iq4_xs", native_encoding="IQ4_XS",
                logical_dtype="bfloat16", logical_width=k,
            )
            out = F.math.matmul(x, q, transpose_b=True)
            self.function("main", (x, codes), (out,))

    mod = verify_module(
        Iq4Model(
            dialect="high_level", stage="imported", entry="main",
            metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"},
        ).build()
    )
    assert "# flagmega-kernel: quantized_matmul/nvidia_dp4a" in _compile_source(
        mod, "nvidia-sm120", tmp_path / "sm120_dp4a"
    )
    assert "# flagmega-kernel: quantized_matmul/sm90_native_projection" in _compile_source(
        mod, "nvidia-sm90", tmp_path / "sm90_native"
    )


@pytest.mark.parametrize("mode", ("ggml_q8_1", "none"))
def test_sm90_q6_k_projection_prepares_only_explicit_q8_1(tmp_path, mode):
    class Q6Projection(Module):
        def forward(self):
            x = self.input("x", tensor_type("float32", (1, 512)))
            codes = self.input("codes", tensor_type("uint8", (1025, 420)))
            weight = F.tensors.quantize(
                codes, encoding="q6_k", native_encoding="Q6_K", logical_dtype="float32", logical_width=512,
            )
            result = F.math.matmul(x, weight, transpose_b=True, activation_quantization=mode)
            self.function("main", (x, codes), (result,))

    module = Q6Projection(dialect="high_level", stage="imported", entry="main").build()
    source = _compile_source(module, "nvidia-sm90", tmp_path)
    if mode == "ggml_q8_1":
        assert "# flagmega-kernel: quantized_matmul/sm90_q6_k_projection" in source
        assert "PHASE='prepare'" in source and "PHASE='gemv'" in source
    else:
        assert "# flagmega-kernel: quantized_matmul/portable" in source


@pytest.mark.parametrize(("k", "n", "mode", "tile"), [
    (2048, 32, "ggml_q8_1_fp32", "dp4a"),
    (8192, 260, "ggml_q8_1_fp32", "dp4a"),
    (4096, 2048, "ggml_q8_1_fp32", "dp4a"),
    (2048, 512, "ggml_q8_1_fp32", 2),
    (2048, 8192, "ggml_q8_1_fp32", "dp4a"),
    (2048, 8192, "none", None),
    (8192, 260, "none", None),
    (2048, 32, "none", None),
    (2048, 31, "ggml_q8_1_fp32", None),
    (2048, 512, "none", None),
    (8192, 1024, "ggml_q8_1_fp32", None),
    (2048, 260, "ggml_q8_1_fp32", None),
    (2048, 513, "ggml_q8_1_fp32", None),
])
def test_sm90_iq4_xs_prepares_activations_for_scheduled_projections(tmp_path, k, n, mode, tile):
    class Projection(Module):
        def forward(self):
            x = self.input("x", tensor_type("float32", (1, k)))
            codes = self.input("codes", tensor_type("uint8", (n, k // 256 * 136)))
            weights = F.tensors.quantize(
                codes, encoding="iq4_xs", native_encoding="IQ4_XS", logical_dtype="float32", logical_width=k,
            )
            result = F.math.matmul(x, weights, transpose_b=True, activation_quantization=mode)
            self.function("main", (x, codes), (result,))

    module = Projection(dialect="high_level", stage="imported", entry="main").build()
    source = _compile_source(module, "nvidia-sm90", tmp_path)
    if tile == "dp4a":
        assert "# flagmega-kernel: quantized_matmul/nvidia_dp4a" in source
        assert '"pipelined_cs"' in source
        assert "PHASE='prepare'" not in source
    elif tile is not None:
        assert "# flagmega-kernel: quantized_matmul/sm90_iq4_xs_prepared" in source
        assert "PHASE='prepare'" in source and "PHASE='gemv'" in source
        assert f"TILE_N={tile}, WEIGHT_ROW_STRIDE=" in source
    else:
        assert "# flagmega-kernel: quantized_matmul/sm90_native_projection" in source


@pytest.mark.parametrize(("n", "k", "mode", "tile"), (
    (8193, 2048, "ggml_q8_1_ds4", 16),
    (8193, 2048, "ggml_q8_1_fp32", None),
    (4096, 2048, "ggml_q8_1_ds4", None),
    (260, 8192, "ggml_q8_1_ds4", "dp4a"),
    (12288, 2048, "ggml_q8_1_ds4", "dp4a"),
    (261, 8192, "ggml_q8_1_ds4", None),
    (260, 8192, "ggml_q8_1_fp32", None),
))
def test_sm90_q5_k_shares_ds4_preparation_for_scheduled_projections(tmp_path, n, k, mode, tile):
    class Projection(Module):
        def forward(self):
            source = self.input("source", tensor_type("float32", (1, k)))
            codes = self.input("codes", tensor_type("uint8", (n, k // 256 * 176)))
            weight = F.tensors.quantize(
                codes, encoding="q5_k", native_encoding="Q5_K", logical_dtype="float32", logical_width=k,
            )
            result = F.math.matmul(source, weight, transpose_b=True, activation_quantization=mode)
            self.function("main", (source, codes), (result,))

    module = Projection(dialect="high_level", stage="imported", entry="main").build()
    source = _compile_source(module, "nvidia-sm90", tmp_path)
    if tile == "dp4a":
        assert "# flagmega-kernel: quantized_matmul/sm90_q5_k_ds4_dp4a" in source
        assert "PHASE='prepare'" not in source
    elif tile is not None:
        assert "# flagmega-kernel: quantized_matmul/sm90_q5_k_ds4_prepared" in source
        assert "PHASE='prepare'" in source and "PHASE='gemv'" in source
        assert f"TILE_N={tile}, WEIGHT_ROW_STRIDE=" in source
    else:
        assert "# flagmega-kernel: quantized_matmul/sm90_native_projection" in source


def test_ragged_paged_attention_dispatches_sm120_flash_for_prefill_and_local_for_decode(tmp_path):
    def build_rpa(tokens: int):
        cfg = PagedAttentionStateConfig(
            num_layers=1, num_kv_heads=2, head_dim=128,
            block_size=256, num_blocks=4, cache_dtype=ir.DType.BFLOAT16,
            max_batched_tokens=tokens, max_num_seqs=1, tokens=ir.DimConst(tokens),
        )

        class RpaModel(Module):
            def forward(self):
                q = self.input("q", tensor_type("bfloat16", (tokens, 8, 128)))
                state = self.input("state", cfg.ref_type)
                layer_id = F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
                out = F.nn.paged_attention(
                    q, state, layer_id, scale=128 ** -0.5,
                    layout=("seq", "head", "dim"), hidden_size=1024,
                )
                self.function("main", (q, state), (out,))

        return verify_module(
            RpaModel(
                dialect="high_level", stage="imported", entry="main",
                metadata={"execution_mesh": 1, "kernel_program_kind": "ordinary"},
            ).build()
        )

    assert "# flagmega-kernel: ragged_paged_attention/sm120_flash" in _compile_source(
        build_rpa(64), "nvidia-sm120", tmp_path / "rpa_prefill"
    )
    decode_src = _compile_source(build_rpa(1), "nvidia-sm120", tmp_path / "rpa_decode")
    assert "# flagmega-kernel: ragged_paged_attention/sm120_flash" in decode_src
    assert "_gqa_decode_split_k(" in decode_src
    assert isinstance(NvidiaSm120Target(), NvidiaSm120Target)
    assert isinstance(NvidiaSm90Target(), NvidiaSm90Target)
