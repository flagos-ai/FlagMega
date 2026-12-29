# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for independent format, launch, and transport dimensions."""

from pathlib import Path

import pytest


@pytest.mark.parametrize("encoding,k,size,alignment", [
    ("IQ4_XS", 256, 136, 8), ("Q4_K", 256, 144, 16),
    ("Q5_K", 256, 176, 16), ("Q6_K", 256, 210, 2),
    ("Q8_0", 32, 34, 2), ("FP8", 128, 128, 16), ("BF16", 1, 2, 2),
])
def test_block_format_traits(encoding, k, size, alignment):
    from flagmega.compiler.core.codegen.triton.formats import require_block_format_trait

    trait = require_block_format_trait(encoding)
    assert (trait.superblock_k, trait.block_bytes, trait.min_word_alignment_bytes) == (k, size, alignment)
    assert trait.row_bytes(k * 3) == size * 3
    assert trait.stage_bytes(7, k * 3) == size * 21
    assert trait.supports_shape(7, k * 3)
    assert not trait.supports_shape(0, k)


def test_routed_bank_geometry():
    from flagmega.compiler.core.codegen.triton.families.routed_expert_bank import routed_expert_bank_family

    bank = routed_expert_bank_family(num_layers=12, num_experts=64, top_k=4,
                                    hidden_dim=1024, intermediate_dim=768,
                                    gate_weight_encoding="IQ4_XS", up_weight_encoding="IQ4_XS",
                                    down_weight_encoding="Q6_K")
    assert bank.expert_bytes == 2 * 768 * 4 * 136 + 1024 * 3 * 210
    assert bank.stage_bytes >= 4 * bank.expert_bytes


def test_channel_driven_template():
    from flagmega.compiler.core.codegen.triton.programs.pipeline_geometry import phase_alignment

    assert phase_alignment(2720) == dict(phase_step_bytes=32, phase_count=4, arena_phase_pad_bytes=96)
    assert phase_alignment(2640) == dict(phase_step_bytes=16, phase_count=8, arena_phase_pad_bytes=112)
    root = Path(__file__).resolve().parents[3]
    source = (root / "src/flagmega/compiler/core/codegen/triton/entrypoints/call_graph.py.jinja").read_text()
    assert "('gate','up')" not in source
    assert '/gate_up"' not in source
    assert "arrive_count=160" not in source
    assert "phase_step_bytes" in source
