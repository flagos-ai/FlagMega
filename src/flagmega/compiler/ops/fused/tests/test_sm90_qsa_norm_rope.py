# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep QSA's partial rotary normalization on the fused SM90 lowering."""

import pytest

from flagmega import CompileOptions, Compiler, ir
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.compiler.core.importer.blocks.attention import apply_rotary, vectorize_storage
from flagmega.compiler.models.qwen3_5.decoder import rms_norm
from flagmega.compiler.ops.attention.fuse_rope import fuse_rotary_blocks


@pytest.mark.parametrize(("heads", "head_dim", "rotary_dim", "output_dtype", "vectorized"), [
    (4, 128, 64, ir.DType.FLOAT16, True),
    (2, 256, 64, ir.DType.BFLOAT16, False),
    (16, 256, 64, ir.DType.FLOAT32, True),
    (3, 192, 96, ir.DType.FLOAT32, False),
    (8, 160, 32, ir.DType.BFLOAT16, False),
])
def test_sm90_qsa_partial_norm_rope_selects_fused_kernel(heads, head_dim, rotary_dim, output_dtype, vectorized):
    def build(rotate):
        class QsaNormRope(ir.Module):
            def forward(self):
                query = self.input("query", ir.tensor_type(ir.DType.FLOAT32, (1, heads, head_dim)))
                weight = self.input("weight", ir.tensor_type(ir.DType.FLOAT32, (head_dim,)))
                cosine = self.input("cosine", ir.tensor_type(ir.DType.FLOAT32, (1, rotary_dim)))
                sine = self.input("sine", ir.tensor_type(ir.DType.FLOAT32, (1, rotary_dim)))
                normalized = rms_norm(query, weight, 1e-6, name="qsa_norm", output_dtype=ir.DType.FLOAT32)
                rotated = rotate(normalized, cosine, sine)
                if output_dtype != ir.DType.FLOAT32:
                    rotated = ir.F.tensors.cast(rotated, output_dtype)
                if vectorized:
                    rotated = vectorize_storage(rotated, 8, axis=-1)
                self.function("main", (query, weight, cosine, sine), (rotated,))

        return QsaNormRope(
            dialect="high_level", stage="imported", entry="main",
            metadata={"scope": "text-decoder", "tokens_per_call": 1},
        ).build()
    source = build(lambda q, cos, sin: apply_rotary(
        q, cos, sin, rotary_dim=rotary_dim, metadata={"rotary_repeated_tables": True},
    ))
    primitive = build(lambda q, cos, sin: apply_rotary(q, cos, sin, rotary_dim=rotary_dim))
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(493)
    angles = torch.randn(1, rotary_dim // 2, generator=rng).repeat(1, 2)
    feeds = {
        "query": torch.randn(1, heads, head_dim, generator=rng),
        "weight": torch.randn(head_dim, generator=rng),
        "cosine": angles.cos(),
        "sine": angles.sin(),
    }
    evaluator = TorchEvaluator(DictWeightResolver({}))
    (expected,) = evaluator.run(primitive, feeds)
    (actual,) = evaluator.run(fuse_rotary_blocks(source, fuse_repeated_fp32=True), feeds)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    result = Compiler(CompileOptions(target="nvidia-sm90")).compile(source).module
    candidates = {selection.candidate_id for selection in result.selections}
    assert "tir.norm_rope.portable" in candidates
    assert "tir.rms_norm.portable" not in candidates
    assert "tir.rope.portable" not in candidates
