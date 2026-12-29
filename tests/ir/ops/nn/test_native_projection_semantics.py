# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Small native byte fixtures exercise numerical owners, not runtime dequantization."""
import numpy as np
import pytest
import torch
from flagmega import ir as fm
from flagmega.compiler.core.evaluator import TorchEvaluator, DictWeightResolver
from flagmega.errors import IRSchemaError
from flagmega.ir.ops.nn.embedding.token_embedding import embedding
from tests.data.iq4 import packed_rows


def projection_graph(encoding, *, k=256, lanes=(), output_dtype=None, glu=False):
    blockbytes = 136 if encoding == 'IQ4_XS' else 144

    class Graph(fm.Module):

        def forward(self):
            x = self.input('x', fm.tensor_type('bfloat16', (1, k)), id='x')
            w = self.input('w', fm.tensor_type('uint8', (4, k // 256 * blockbytes)), id='w')

            def project(rows, dtype):
                weight = fm.F.tensors.quantize(rows, encoding=encoding.lower(), native_encoding=encoding,
                                               logical_width=k, logical_dtype='bfloat16')
                return fm.F.math.matmul(x, weight, transpose_b=True, output_data_type=dtype)

            if glu:
                u = self.input('u', w.type, id='u')
                gate = fm.F.math.silu(project(w, 'float32'))
                product = fm.F.math.mul(gate, project(u, 'float32'))
                y = fm.F.tensors.cast(product, 'bfloat16')
                self.function('main', (x, w, u), (y, ))
            else:
                y = project(w, output_dtype)
                if lanes:
                    y = fm.F.tensors.repack(y, lanes=lanes, axis=-1)
                self.function('main', (x, w), (y, ))

    return Graph(dialect='high_level', stage='imported', entry='main').build()


@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K'])
@pytest.mark.parametrize('k', [256, 512])
@pytest.mark.parametrize('output_dtype', [None, 'float32'])
@pytest.mark.parametrize('lanes', [(), (2, 2)])
def test_native_linear_logical_k_decoding_final_dtype_and_lanes(encoding, k, output_dtype, lanes):
    raw, expected_weight = packed_rows(encoding, blocks=k // 256)
    x = (torch.randn((1, k), generator=torch.Generator().manual_seed(717)) * 0.03).bfloat16()
    module = projection_graph(encoding, k=k, lanes=lanes, output_dtype=output_dtype)
    actual, = TorchEvaluator(DictWeightResolver({})).run(
        module, {'x': x, 'w': torch.from_numpy(raw)})
    expected = (x.float() @ torch.from_numpy(expected_weight).T).to(torch.float32 if output_dtype else torch.bfloat16)
    assert torch.equal(actual.reshape(1, 4), expected)


@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K'])
@pytest.mark.parametrize('lanes', [(), (8, ), (2, 4)])
def test_native_embedding_decodes_requested_nonidentity_rows_and_padding(encoding, lanes):
    raw, decoded = packed_rows(encoding, rows=5)
    ids = torch.tensor([4, 0, 2], dtype=torch.int32)
    actual = embedding(ids, torch.from_numpy(raw), padding_idx=-5, weight_encoding=encoding, output_lanes=lanes)
    expected = torch.from_numpy(decoded[[4, 0, 2]]).bfloat16()
    expected[1] = 0
    assert torch.equal(actual.reshape(3, 512), expected)


@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K'])
def test_native_glu_keeps_fp32_projections_until_final_store(encoding):
    raw, decoded = packed_rows(encoding)
    up = np.roll(raw, 1, axis=0).copy()
    up_decoded = np.roll(decoded, 1, axis=0).copy()
    x = (torch.randn((1, 512), generator=torch.Generator().manual_seed(392)) * 0.1).bfloat16()
    actual, = TorchEvaluator(DictWeightResolver(
        {})).run(projection_graph(encoding, k=512, glu=True),
                 {'x': x, 'w': torch.from_numpy(raw), 'u': torch.from_numpy(up)})
    gate = x.float() @ torch.from_numpy(decoded).T
    up = x.float() @ torch.from_numpy(up_decoded).T
    expected = (torch.nn.functional.silu(gate) * up).bfloat16()
    early = torch.nn.functional.silu(gate.bfloat16()) * up.bfloat16()
    assert torch.equal(actual, expected)
    assert not torch.equal(expected, early)


def test_native_glu_rounding_witness():
    # Eight constant IQ4 groups: code8=1, signed scale1, d=2^-12.
    raw = np.zeros((4, 136), np.uint8)
    raw[:, :2] = np.frombuffer(np.float16(2**-12).tobytes(), np.uint8)
    raw[:, 2:4] = np.frombuffer(np.uint16(0xaaaa).tobytes(), np.uint8)
    raw[:, 4:8] = 0x11
    raw[:, 8:] = 0x88
    up = raw.copy()
    up[:, :2] = np.frombuffer(np.float16(2**-10).tobytes(), np.uint8)
    x = torch.full((1, 256), 1.5, dtype=torch.bfloat16)
    x[0, 0] = -7.5
    result, = TorchEvaluator(DictWeightResolver({})).run(projection_graph(
        'IQ4_XS', glu=True), {'x': x, 'w': torch.from_numpy(raw), 'u': torch.from_numpy(up)})
    gate = torch.tensor(0.091552734375)
    up = torch.tensor(0.3662109375)
    expected = (torch.nn.functional.silu(gate) * up).bfloat16()
    assert torch.equal(result, expected.expand_as(result))
    assert expected != torch.nn.functional.silu(gate.bfloat16()) * up.bfloat16()


@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K'])
def test_native_recurrent_projections_round_before_gates_with_nonzero_state(encoding):
    from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
    from flagmega.runtime.states import create_gdn_state
    from flagmega.compiler.ops.recurrent.gated_delta_core import gated_delta_net_recurrent_core
    config = GatedDeltaNetStateConfig(1, 2, 4, 8, 8, 4, 256)
    left, right = create_gdn_state(config), create_gdn_state(config)
    rng = torch.Generator().manual_seed(825)
    initial = torch.randn(left.recurrent.shape, generator=rng) * 0.1
    left.recurrent.copy_(initial)
    right.recurrent.copy_(initial)
    raw, decoded = packed_rows(encoding, rows=4, blocks=1)
    up = np.roll(raw, 1, axis=0).copy()
    ud = np.roll(decoded, 1, axis=0).copy()
    source = (torch.randn((2, 256), generator=rng) * 0.03).bfloat16()
    b = (source.float() @ torch.from_numpy(decoded).T).bfloat16()
    a = (source.float() @ torch.from_numpy(ud).T).bfloat16()
    # Non-native reference gets an exact basis representation of the same
    # independently computed, already BF16-rounded projection sums.
    basis = torch.zeros_like(source)
    basis[0, 0] = 1
    basis[1, 1] = 1
    bw = torch.zeros(4, 256, dtype=torch.bfloat16)
    bw[:, :2] = b.T
    aw = torch.zeros_like(bw)
    aw[:, :2] = a.T
    qkv = torch.randn((2, 64), generator=rng).bfloat16()
    z = torch.randn((2, 32), generator=rng).bfloat16()
    attrs = dict(num_key_heads=2, num_value_heads=4, key_head_dim=8, value_head_dim=8, epsilon=1e-6, round_beta=True,
                 value_head_order='tiled')
    common = dict(qkv=qkv, z=z, a_log=torch.zeros(4), dt_bias=torch.tensor([.1, -.2, .3, -.4]).bfloat16(),
                  norm_weight=torch.ones(8), torch=torch)
    native, _ = gated_delta_net_recurrent_core(
        state=left, projection_input=source, b_weight=torch.from_numpy(raw), a_weight=torch.from_numpy(up),
        attrs={**attrs, 'b_weight_encoding': encoding, 'a_weight_encoding': encoding}, **common)
    expected, _ = gated_delta_net_recurrent_core(state=right, projection_input=basis, b_weight=bw, a_weight=aw,
                                                 attrs=attrs, **common)
    assert torch.equal(native, expected)
    assert torch.equal(left.recurrent, right.recurrent)
    assert torch.equal(left.convolution, right.convolution)


def test_fp8_glu_keeps_dynamic_quantization_and_bf16_intermediate_rounding():
    from flagmega.ir.formats.block_scaled import dynamic_block_quant_dequant

    class Graph(fm.Module):

        def forward(self):
            x = self.input("x", fm.tensor_type("bfloat16", (1, 128)), id="x")
            w = self.input("w", fm.tensor_type("float8_e4m3fn", (4, 128)), id="w")
            u = self.input("u", w.type, id="u")
            scales = self.input("scales", fm.tensor_type("float32", (1, 1)), id="scales")

            def project(codes):
                weights = fm.F.tensors.quantize(codes, scales, encoding="block_fp8", logical_dtype="bfloat16",
                                                logical_width=128, scale_block=(128, 128))
                return fm.F.math.matmul(x, weights, transpose_b=True, activation_quantization="dynamic_fp8")

            gate = fm.F.math.silu(fm.F.math.clamp(project(w), maximum=.25))
            up = fm.F.math.clamp(project(u), minimum=-.5, maximum=.5)
            self.function("main", (x, w, u, scales), (fm.F.math.mul(gate, up), ))

    rng = torch.Generator().manual_seed(513)
    x = (torch.randn((1, 128), generator=rng) * 0.2).bfloat16()
    w = torch.randn((4, 128), generator=rng).to(torch.float8_e4m3fn)
    u = torch.randn((4, 128), generator=rng).to(torch.float8_e4m3fn)
    scales = torch.tensor([[.03]])
    module = Graph(dialect="high_level", stage="imported", entry="main").build()
    actual, = TorchEvaluator(DictWeightResolver({})).run(module, {"x": x, "w": w, "u": u, "scales": scales})
    activation = dynamic_block_quant_dequant(x, block_k=128)
    gate = (activation @ (w.float() * .03).T).bfloat16().clamp(max=.25)
    up = (activation @ (u.float() * .03).T).bfloat16().clamp(min=-.5, max=.5)
    assert torch.equal(actual, torch.nn.functional.silu(gate) * up)


def test_fp8_storage_cannot_claim_native_byte_encoding():
    from flagmega.ir.ops.tensors.quantize import Quantize

    with pytest.raises(IRSchemaError, match="Native weight blocks must match the logical quantization encoding"):
        Quantize.normalize_attrs(dict(encoding="block_fp8", native_encoding="IQ4_XS",
                                     logical_dtype="bfloat16", logical_width=256))
