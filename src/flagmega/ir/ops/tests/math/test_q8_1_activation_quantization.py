# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""q8_1_rne activation quantization is a typed, hashed choice of native IQ4_XS projections."""

import pytest

from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.formats.quantized import BLOCK_BYTES
from tests.data.iq4 import packed_rows

torch = pytest.importorskip("torch")

N, K = 64, 512


def _module(encoding="IQ4_XS", quantization="q8_1_rne", build="projection", value_dtype="bfloat16"):
    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", fm.tensor_type(value_dtype, (1, K)), id="value")
            weights = fm.tensor_type("uint8", (N, K // 256 * BLOCK_BYTES[encoding]))

            def project(codes):
                weight = fm.F.tensors.quantize(codes, encoding=encoding.lower(), logical_dtype="bfloat16",
                                               logical_width=K, native_encoding=encoding)
                return fm.F.math.matmul(value, weight, transpose_b=True, activation_quantization=quantization,
                                        output_data_type="float32", name=f"{codes.id}_projection")

            gate = self.input("gate", weights, id="gate")
            output = project(gate)
            if build == "glu":
                up = self.input("up", weights, id="up")
                output = fm.F.math.mul(fm.F.math.silu(output), project(up))
                inputs = (value, gate, up)
            else:
                inputs = (value, gate)
            self.function("main", inputs, (output, ))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.parametrize("build", ["projection", "glu"])
def test_q8_1_rne_is_a_typed_attribute_of_native_iq4_xs_projections(build):
    module = _module(build=build)
    node = next(node for node in module.nodes if node.op == "math.matmul")
    assert node.attrs["activation_quantization"] == "q8_1_rne"
    # The choice is part of the semantic identity a checkpoint and artifact carry.
    assert module.semantic_hash != _module(build=build, quantization="dynamic_fp8").semantic_hash


@pytest.mark.parametrize("build", ["projection", "glu"])
@pytest.mark.parametrize("encoding", ["Q4_K"])
def test_q8_1_rne_requires_native_iq4_xs_weights(build, encoding):
    with pytest.raises(IRSchemaError, match="q8_1_rne activation quantization requires native IQ4_XS"):
        _module(encoding=encoding, build=build)


def test_q8_1_rne_requires_bf16_activations():
    with pytest.raises(IRSchemaError, match="q8_1_rne activation quantization requires scalar BF16"):
        _module(value_dtype="float32")


def test_fp8_weights_reject_q8_1_rne():
    from flagmega.ir.formats.block_scaled import normalize_block_scaled_precision

    with pytest.raises(IRSchemaError, match="requires native IQ4_XS"):
        normalize_block_scaled_precision({"activation_quantization": "q8_1_rne"}, "BlockScaledMatMul")


def _q8_1_reference(value):
    """Independent q8_1: per-32 amax / 127 as FP16, int8 round half to even."""
    x = value.double().reshape(-1, 32)
    maximum = x.abs().amax(1)
    q = torch.round(x * torch.where(maximum > 0, 127.0 / maximum, torch.zeros_like(maximum))[:, None])
    return (q * (maximum / 127.0).half().double()[:, None]).reshape(value.shape)


def test_q8_1_rne_reference_semantics_dot_the_round_tripped_activations():
    packed, dequantized = packed_rows("IQ4_XS", rows=N, blocks=K // 256)
    value = torch.randn(1, K, generator=torch.Generator().manual_seed(7)).bfloat16()
    evaluator = TorchEvaluator(DictWeightResolver({}))
    inputs = {"value": value, "gate": torch.from_numpy(packed)}
    result, = evaluator.run(_module(), inputs)
    expected = _q8_1_reference(value).float() @ torch.from_numpy(dequantized).T
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)
    plain, = evaluator.run(_module(quantization="none"), inputs)
    assert not torch.equal(result, plain)


def _q8_bytes(value):
    """The INT8 values the evaluator's round trip encodes, per element."""
    from flagmega.ir.formats.block_scaled import q8_1_rne_quant_dequant

    grouped = value.float().reshape(-1, 32)
    scale = (grouped.abs().amax(1, keepdim=True) / torch.full((grouped.shape[0], 1), 127.0)).half().float()
    return (q8_1_rne_quant_dequant(value).reshape(-1, 32) / scale).round()


def test_q8_1_rne_divides_correctly_rounded_at_a_half_integer_tie():
    # amax 1.0546875 and x 0.52734375: x * 127 / amax is exactly 63.5. A reciprocal-based
    # 127 / amax is one ulp low and gives 63; the correctly rounded quotient gives the tie,
    # which rounds half to even to 64.
    value = torch.zeros(32)
    value[0], value[1] = 1.0546875, 0.52734375
    assert _q8_bytes(value.bfloat16())[0, 1].item() == 64


def test_q8_1_rne_evaluator_matches_the_independent_reference_at_half_the_maximum():
    # x = amax / 2 puts every such product within an ulp of 63.5 (the RDNA GPU test's fixture).
    groups = torch.randn(544, 32, generator=torch.Generator().manual_seed(17)).bfloat16().float()
    groups[:, 1] = groups.abs().amax(1) / 2
    value = groups.flatten().bfloat16()
    x = value.float().reshape(-1, 32)
    maximum = x.abs().amax(1)
    inverse = torch.full_like(maximum, 127.0) / maximum
    expected = torch.round(x * inverse[:, None])
    assert torch.equal(_q8_bytes(value), expected)
