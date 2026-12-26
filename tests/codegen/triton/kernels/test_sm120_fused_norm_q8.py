# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 residual RMSNorm and Q8 preparation at the compiler and GPU boundaries."""

import json
from pathlib import Path
import runpy

import pytest

from flagmega import cli, ir
from flagmega.codegen.triton.candidates.core import TritonCandidateContext
from flagmega.ir.types.distributed_inference import broadcast_type
from flagmega.passes.core.constants import freeze_constant_islands
from flagmega.targets.nvidia.sm120.target import NvidiaSm120Machine

D = 5120
OPTIONS = ("--target", "nvidia-sm120", "--placement", "x=1/b", "--bufferize-opt-level", "fast")
METADATA = dict(scope="text-decoder", model_type="qwen3_5", mode="decode-1",
                tokens_per_call=1, hidden_size=D)
BENCHMARK = (Path(__file__).resolve().parents[4] / "examples/03-qwen3.8-27b/nvidia-rtx5060ti-iq4"
             / "benchmark/kernels/bench_fused_norm_q8_prepare.py")


def _cli(capsys, *argv):
    code = cli.main([*map(str, argv), "--json"])
    output = capsys.readouterr()
    assert code == 0, (argv, output.out, output.err)
    return json.loads(output.out)


class EmbeddingNorm(ir.Module):
    def forward(self):
        from flagmega.ir import F

        placement = ir.Placement((1,), "x", "b")
        indices = self.input("indices", broadcast_type(ir.tensor_type("int32", (6,)), placement))
        weight = self.input("weight", broadcast_type(ir.tensor_type("uint8", (16, D // 256 * 136)), placement))
        embedding = F.nn.embedding(indices, weight, weight_encoding="IQ4_XS", padding_idx=5,
                                   output_lanes=(8,), name="embedding")
        stats = F.nn.norm_stats(embedding, axis=-1, use_mean=False, name="embedding_stats")
        self.function("main", (indices, weight), (embedding, stats))


def test_embedding_norm_stats_fuses_into_producer(tmp_path, capsys, monkeypatch):
    source = tmp_path / "frozen.py"
    artifact = tmp_path / "artifact"
    module = EmbeddingNorm(dialect="high_level", stage="distribute", entry="main",
                           metadata={**METADATA, "tokens_per_call": 6}).build()
    ir.emit_module(module, source)
    monkeypatch.delenv("FLAGMEGA_JOB_DIR", raising=False)
    _cli(capsys, "verify", source, "--expect-stage", "distribute", "--expect-dialect", "high_level")
    _cli(capsys, "compile", "--input", source, "--output", artifact, "--emit-executable", *OPTIONS)
    _cli(capsys, "artifact", "verify", artifact)
    analysis = _cli(capsys, "analyze", "--artifact", artifact)["analysis"]
    assert analysis["findings"] == []
    programs = {row["entry_symbol"]: row for row in analysis["facts"]["kernels"]}
    assert [(call["name"], call["semantic_candidate"])
            for call in programs["flagmega_main_program_0"]["calls"]] == [
        ("embedding", "tir.embedding.decode"),
        ("embedding_stats", "tir.norm_stats.local"),
    ]


@pytest.fixture(scope="module")
def gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires an SM120 GPU")
    return torch


@pytest.mark.gpu
def test_sm120_iq4_embedding_all_codes_and_padding(tmp_path, capsys, gpu):
    from flagmega.runtime import load

    source = tmp_path / "embedding.py"
    artifact = tmp_path / "artifact"
    ir.emit_module(EmbeddingNorm(dialect="high_level", stage="distribute", entry="main",
                                 metadata={**METADATA, "tokens_per_call": 6}).build(), source)
    _cli(capsys, "verify", source, "--expect-stage", "distribute", "--expect-dialect", "high_level")
    _cli(capsys, "compile", "--input", source, "--output", artifact, "--emit-executable", *OPTIONS)
    _cli(capsys, "artifact", "verify", artifact)
    runtime = load(artifact, device="cuda:0")
    torch = gpu
    try:
        codes = torch.arange(16, dtype=torch.uint8, device="cuda")
        weight = torch.zeros((16, D // 256, 136), dtype=torch.uint8, device="cuda")
        weight[..., 1] = 60  # FP16 delta = 1
        weight[..., 2:4] = 0xAA
        weight[..., 4:8] = 0x11  # combined scales = 33, signed scale = 1
        weight[..., 8:] = (codes | ((15 - codes) << 4)).repeat(8)
        ids = torch.arange(6, dtype=torch.int32, device="cuda")
        out = torch.empty((6, D // 8, 8), dtype=torch.bfloat16, device="cuda")
        stats = torch.empty((1, 6, 1), dtype=torch.float32, device="cuda")
        runtime.prepare(ids, weight.view(16, -1), out, stats)
        runtime.run_into(ids, weight.view(16, -1), out, stats)
        entries = runtime._prepared
        assert len(entries) == 1
        kernel = entries[0].compiled_kernel
        assert kernel.n_spills == kernel.metadata.ptxas_spill_load_bytes == kernel.metadata.ptxas_spill_store_bytes == 0
        assert "ttg.convert_layout" not in kernel.asm["ttgir"]
        lut = torch.tensor([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
                           dtype=torch.bfloat16, device="cuda")
        row = torch.cat((lut, lut.flip(0))).repeat(D // 32)
        expected = row.expand(6, -1).clone()
        expected[-1].zero_()
        assert torch.equal(out.view(6, D).view(torch.int16), expected.view(torch.int16))
        assert torch.equal(stats.view(6), expected.float().square().sum(dim=1))
    finally:
        runtime.close()


@pytest.mark.gpu
def test_kernel_rounding_and_resource_gates(gpu):
    benchmark = runpy.run_path(str(BENCHMARK))
    a, b, c, _ = benchmark["numerical_gates"](a_geometries=((16, True),), c_geometries=((16, 8),), layers=2)
    assert all(resources["n_spills"] == resources["convert_layout"] == 0
               for family in (a, b, c) for resources in family.values())
