# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-constructible tests for the AMD RDNA3.5 (amd-gfx1151) target and Q4_K/Q6_K/Q5_0/Q4_0X8 lowering."""

from __future__ import annotations

import pytest
import torch

from flagmega import ir as fm
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.hosting.runtime_host import default_runtime_host
from flagmega.ir.formats.block_formats import require_block_format_trait
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements, decode_native_rows
from flagmega.targets import get_target, target_names
from flagmega.targets.amd.capability import gfx1151_capability
from flagmega.targets.amd.gfx1151 import AmdGfx1151Target
from flagmega.targets.amd.machine import AmdGfx1151Machine


def test_amd_gfx1151_target_registration_and_machine_profile():
    assert "amd-gfx1151" in target_names()
    target = get_target("amd-gfx1151")
    assert isinstance(target, AmdGfx1151Target)
    assert target.codegen_platform == "amd"
    assert target.codegen_architecture == "gfx1151"
    host = default_runtime_host()
    assert host.packages.resolve("tir_call_graph/v1", "amd-gfx1151") is not None
    assert host.packages.resolve("tir_call_graph_cpp/v1", "amd-gfx1151") is not None

    cap = gfx1151_capability()
    machine = AmdGfx1151Machine(cap)
    topo = machine.roofline_topology
    assert topo.sm_count == 20
    assert topo.l2_cache_bytes == (32 << 20)
    opts = machine.default_ftt_options()
    assert len(opts.placements) == 1
    assert opts.placements[0].hierarchy == (8, 8)

    custom = target.with_placement(fm.Placement((4, 8), "yx", "bb"))
    assert isinstance(custom, AmdGfx1151Target)
    assert custom.options.placements[0].hierarchy == (4, 8)
    with pytest.raises(TypeError, match="Placement"):
        target.with_placement("invalid")  # type: ignore[arg-type]


def test_amd_gfx1151_implementation_model_registers_q4_0x8_and_caps_warps():
    target = get_target("amd-gfx1151")
    model = target.triton_implementation_model
    ids = {impl.id for impl in model.implementations}
    expected = {
        "tir.block_fp8.amd_q4_0x8_wmma_128x128",
        "tir.block_fp8.amd_q4_0x8_dp4a_t64",
        "tir.routed_bank_gate_up.amd_q4_0x8_wmma",
        "tir.routed_bank_down.amd_q4_0x8_wmma",
        "tir.hc_pre_norm.amd_chip_local",
        "tir.hc_pre_down_gate.amd_chip_local",
        "tir.hc_pre_collapse.amd_chip_local",
        "tir.greedy_sample.local_argmax",
    }
    assert expected <= ids
    for impl in model.implementations:
        warps = impl.parameters.get("compute_num_warps")
        if warps is not None:
            cpp_only = "_wmma" in impl.id or impl.facts.get("portable_triton") is False
            assert warps <= (8 if cpp_only else 4), impl.id


def test_q5_0_and_q4_0x8_block_traits_and_decode():
    assert BLOCK_BYTES["Q5_0"] == 22
    assert block_elements("Q5_0") == 32
    assert BLOCK_BYTES["Q4_0X8"] == 144
    assert block_elements("Q4_0X8") == 256
    assert require_block_format_trait("Q4_0X8").block_bytes == 144

    block = bytearray(22)
    block[0:2] = torch.tensor([0.5], dtype=torch.float16).view(torch.uint8).numpy().tobytes()
    qh_val = 0xAAAA5555
    block[2:6] = int(qh_val).to_bytes(4, "little")
    for j in range(16):
        block[6 + j] = (j & 0xF) | (((15 - j) & 0xF) << 4)
    weight = torch.tensor([list(block)], dtype=torch.uint8)
    decoded = decode_native_rows(weight, "Q5_0")
    assert decoded.shape == (1, 32)
    for j in range(16):
        lo_code = (j | (((qh_val >> j) & 1) << 4)) - 16
        hi_code = ((15 - j) | (((qh_val >> (j + 16)) & 1) << 4)) - 16
        assert decoded[0, j].item() == pytest.approx(0.5 * lo_code, abs=1e-6)
        assert decoded[0, j + 16].item() == pytest.approx(0.5 * hi_code, abs=1e-6)


@pytest.mark.parametrize("down_encoding", ["Q4_K", "Q6_K"])
def test_routed_bank_q4_k_q6_k_schema_and_evaluation(down_encoding):
    routes, experts, k, intermediate, rows = 2, 4, 256, 256, 16
    q4_row_bytes = BLOCK_BYTES["Q4_K"]
    down_row_bytes = BLOCK_BYTES[down_encoding]

    class MoEGraph(fm.Module):
        def forward(self):
            x = self.input("x", fm.tensor_type("float32", (1, k)))
            ids = self.input("ids", fm.tensor_type("int32", (1, routes)))
            scores = self.input("scores", fm.tensor_type("float32", (1, routes)))
            gate = self.input("gate", fm.tensor_type("uint8", (experts, intermediate, q4_row_bytes)))
            up = self.input("up", fm.tensor_type("uint8", (experts, intermediate, q4_row_bytes)))
            down = self.input("down", fm.tensor_type("uint8", (experts, rows, down_row_bytes)))
            mid = fm.F.nn.routed_bank_gate_up(
                x, ids, gate, up,
                weight_encoding="Q4_K",
                activation_quantization="ggml_q8_1",
                name="gate_up",
            )
            out = fm.F.nn.routed_bank_down(
                mid, ids, down, scores,
                weight_encoding=down_encoding,
                activation_quantization="ggml_q8_1",
                name="down",
            )
            self.function("main", (x, ids, scores, gate, up, down), (out,))

    graph = MoEGraph(dialect="high_level", stage="imported", entry="main").build()
    gen = torch.Generator().manual_seed(0)
    values = {
        "x": torch.randn((1, k), generator=gen, dtype=torch.float32) * 0.1,
        "ids": torch.tensor([[1, 3]], dtype=torch.int32),
        "scores": torch.tensor([[0.6, 0.4]], dtype=torch.float32),
        "gate": torch.zeros((experts, intermediate, q4_row_bytes), dtype=torch.uint8),
        "up": torch.zeros((experts, intermediate, q4_row_bytes), dtype=torch.uint8),
        "down": torch.zeros((experts, rows, down_row_bytes), dtype=torch.uint8),
    }
    (out,) = TorchEvaluator(DictWeightResolver({})).run(graph, values)
    assert out.shape == (1, rows)
    assert torch.all(out == 0.0)


def test_amd_wmma_task_mapping_counts_vector_lanes():
    from flagmega.codegen.triton.candidates.quantized.block_scaled import _wmma_task_mapping

    target = get_target("amd-gfx1151")
    impl = next(
        item for item in target.triton_implementation_model.implementations
        if item.id == "tir.block_fp8.amd_q4_0x8_wmma_128x128"
    )
    vec_node = fm.Node(
        id="packed_proj",
        op="math.block_scaled_matmul",
        inputs=(),
        type=fm.TensorType(fm.VectorType(fm.DType.FLOAT32, (4,)), (fm.dim(4096), fm.dim(128))),
    )
    mapping = _wmma_task_mapping(vec_node, impl)["task_mapping"]
    # 4096 / 128 = 32 M-tiles, (128 * 4) / 128 = 4 N-tiles -> 128 CTA tasks.
    assert mapping["work_size"] == 128
