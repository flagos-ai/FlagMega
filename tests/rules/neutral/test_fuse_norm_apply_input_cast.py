# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Input conversion belongs to NormApply without changing external stats."""

from dataclasses import replace

import pytest
import torch
from flagmega import ir as fm
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.passes.core.target_independent import decompose_complex_ops


def graph(source_dtype, converted_dtype, *, use_mean=False, round_before_scale=False, output_dtype=None,
          exported_cast=False):

    class Graph(fm.Module):

        def forward(self):
            x = self.input("x", fm.tensor_type(source_dtype, (2, 32)), id="x")
            scale = self.input("scale", fm.tensor_type("bfloat16", (32, )), id="scale")
            bias = self.input("bias", fm.tensor_type("bfloat16", (32, )), id="bias")
            # Stats intentionally see the unconverted value, as in the mHC
            # collapsed numerator path. Do not recompute them from BF16 x.
            stats = fm.F.nn.norm_stats(x, axis=-1, use_mean=use_mean, name="stats")
            converted = fm.F.tensors.cast(x, converted_dtype, name="converted")
            norm = fm.F.nn.norm_apply(converted, stats, scale, bias, axis=-1, epsilon=1e-6, use_mean=use_mean,
                                      round_before_scale=round_before_scale, output_dtype=output_dtype, name="norm")
            self.function("main", (x, scale, bias), (norm, converted) if exported_cast else (norm, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.parametrize("source,converted", [("float32", "bfloat16"), ("bfloat16", "float32")])
@pytest.mark.parametrize("use_mean", [False, True])
@pytest.mark.parametrize("round_before_scale", [False, True])
@pytest.mark.parametrize("output_dtype", [None, "float32"])
def test_input_cast_fuses_with_independent_stats_and_all_rounding_boundaries(tmp_path, source, converted, use_mean,
                                                                             round_before_scale, output_dtype):
    original = graph(source, converted, use_mean=use_mean, round_before_scale=round_before_scale,
                     output_dtype=output_dtype)
    original = replace(original, metadata={**original.metadata, "floating_point_contract": "strict"})
    fused = decompose_complex_ops(original)
    norm = fused.node_map["norm"]
    assert norm.op == "nn.norm_apply"
    assert norm.attrs["input_dtype"] == converted
    assert norm.inputs[0] == "x"
    assert not any(node.op == "tensors.cast" for node in fused.nodes)
    assert fused.node_map["stats"].inputs == ("x", )
    assert norm.type == original.node_map["norm"].type
    rng = torch.Generator().manual_seed(1729)
    values = {
        "x": (torch.randn((2, 32), generator=rng) * 3).to(getattr(torch, source)), "scale": torch.randn(
            (32, ), generator=rng).bfloat16(), "bias": torch.randn((32, ), generator=rng).bfloat16()
    }
    evaluator = TorchEvaluator(DictWeightResolver({}))
    old, = evaluator.run(original, values)
    new, = evaluator.run(fused, values)
    assert torch.equal(old.view(torch.uint8), new.view(torch.uint8))
    assert fm.load_module(fm.emit_module(fused, tmp_path / "norm.py")).semantic_hash == fused.semantic_hash


def test_exported_input_conversion_remains_observable():
    original = graph("float32", "bfloat16", exported_cast=True)
    fused = decompose_complex_ops(original)
    assert fused.node_map["converted"].op == "tensors.cast"
    assert sum(node.op == "nn.norm_apply" for node in fused.nodes) == 1
    assert fused.function_map["main"].outputs == ("norm", "converted")


@pytest.mark.parametrize("shared_converted_stats", [False, True])
def test_private_matmul_widening_wins_before_consumer_input_fusion(shared_converted_stats):

    class Graph(fm.Module):

        def forward(self):
            x = self.input("x", fm.tensor_type("bfloat16", (2, 32)), id="x")
            weight = self.input("weight", fm.tensor_type("bfloat16", (32, 32)), id="weight")
            scale = self.input("scale", fm.tensor_type("bfloat16", (32, )), id="scale")
            bias = self.input("bias", fm.tensor_type("bfloat16", (32, )), id="bias")
            projection = fm.F.math.matmul(x, weight, transpose_b=True, name="projection")
            converted = fm.F.tensors.cast(projection, "float32", name="converted")
            stats = (fm.F.nn.norm_stats(converted, axis=-1, use_mean=False, name="stats") if shared_converted_stats else
                     self.input("stats", fm.tensor_type("float32", (1, 2, 1)), id="stats"))
            norm = fm.F.nn.norm_apply(converted, stats, scale, bias, axis=-1, epsilon=1e-6, use_mean=False, name="norm")
            parameters = (x, weight, scale, bias) if shared_converted_stats else (x, weight, scale, bias, stats)
            self.function("main", parameters, (norm, ))

    original = Graph(dialect="high_level", stage="imported", entry="main").build()
    fused = decompose_complex_ops(original)
    # Under the inferred-precision policy, the producer can directly return
    # FP32. Preserve that opportunity before recording a consumer conversion.
    assert fused.node_map["norm"].attrs.get("input_dtype") is None
    assert fused.node_map["converted"].op == "math.matmul"
    assert fused.node_map["converted"].type.dtype == fm.DType.FLOAT32
    assert not any(node.op == "tensors.cast" for node in fused.nodes)
