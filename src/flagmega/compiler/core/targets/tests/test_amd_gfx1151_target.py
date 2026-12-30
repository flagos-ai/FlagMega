# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-constructible tests for the AMD RDNA3.5 (amd-gfx1151) target and Q4_K/Q6_K/Q5_0/Q4_0X8 lowering."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from flagmega import ir as fm
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.hosting.runtime_host import default_runtime_host
from flagmega.ir.formats.block_formats import require_block_format_trait
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements, decode_native_rows
from flagmega.compiler.targets import get_target, target_names
from flagmega.compiler.targets.amd.capability import gfx1151_capability
from flagmega.compiler.targets.amd.gfx1151 import AmdGfx1151Target
from flagmega.compiler.targets.amd.machine import AmdGfx1151Machine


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


def test_amd_gfx1151_catalog_preserves_portable_fallback_and_caps_warps():
    target = get_target("amd-gfx1151")
    model = target.triton_implementation_model
    ids = {impl.id for impl in model.implementations}
    assert {"tir.quantized_matmul.portable", "tir.greedy_sample.local_argmax"} <= ids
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

    # Q4_0 -> tensors.transform_weight_storage -> decode_native_rows("Q4_0X8") round-trip.
    q4_0_blocks = bytearray()
    for g in range(8):
        scale = 0.25 * (g + 1)
        q4_0_blocks.extend(torch.tensor([scale], dtype=torch.float16).view(torch.uint8).numpy().tobytes())
        for j in range(16):
            q4_0_blocks.append(((j + g) & 0xF) | (((15 - j) & 0xF) << 4))
    q4_0_t = torch.tensor([list(q4_0_blocks)], dtype=torch.uint8)

    class PackGraph(fm.Module):
        def forward(self):
            w = self.weight("w", fm.tensor_type("uint8", (1, 8 * 18)), source="test", key="w")
            packed = fm.F.tensors.repack(w, transform="q4_0x8", name="packed")
            self.function("main", (), (packed,))

    pack_mod = PackGraph(dialect="high_level", stage="imported", entry="main").build()
    (packed_q4_0x8,) = TorchEvaluator(DictWeightResolver({"w": q4_0_t})).run(pack_mod, {})
    assert packed_q4_0x8.shape == (1, 144)
    torch.testing.assert_close(
        decode_native_rows(packed_q4_0x8, "Q4_0X8"),
        decode_native_rows(q4_0_t, "Q4_0"),
        atol=0.0,
        rtol=0.0,
    )


def test_amd_gfx1151_cpu_compile_and_gfx1100_isolation():
    from flagmega.compiler import Compiler, CompileOptions

    class SimpleAdd(fm.Module):
        def forward(self):
            x = self.input("x", fm.tensor_type("float32", (1, 256)))
            y = self.input("y", fm.tensor_type("float32", (1, 256)))
            out = fm.F.math.add(x, y, name="out")
            self.function("main", (x, y), (out,))

    mod = SimpleAdd(dialect="high_level", stage="imported", entry="main").build()
    compiled = Compiler(CompileOptions(target="amd-gfx1151", codegen_backend="cpp")).compile(mod)
    assert compiled.module.metadata["target_machine"] == "amd-gfx1151"
    assert compiled.module.metadata["target_backend"] == "pyftt"

    # gfx1100 / gfx1201 must remain isolated from gfx1151-specific machine overrides.
    for other in ("amd-gfx1100", "amd-gfx1201"):
        t = get_target(other)
        assert "rms_norm_rope" not in t.hardware.disabled_graph_rewrites
        assert t.machine.bufferization_options().rdata_leading_bytes == 0
        assert not getattr(t.machine, "distributed_split_candidate_provider", None)
    t1151 = get_target("amd-gfx1151")
    assert "rms_norm_rope" in t1151.hardware.disabled_graph_rewrites
    assert t1151.machine.bufferization_options().rdata_leading_bytes == 64 << 20
