# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Differential GPU tests with known packed GGML blocks, including masked rows."""

import importlib.util

import numpy as np
import pytest

from flagmega.compiler.core.codegen.triton.templates import TritonTemplateRegistry
from flagmega.compiler.core.codegen.triton.traits.quant_dequant import quant_dequant_trait

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


def _packed_fixture(encoding, rows=5, k=512):
    """Construct codes and expected values together; never convert a checkpoint."""
    rng = np.random.default_rng(42)
    blocks = rows * k // 256
    codes = rng.integers(0, 16, (blocks, 8, 32), dtype=np.uint8)
    scales = rng.integers(0, 64, (blocks, 8), dtype=np.uint8)
    d = rng.uniform(0.0001, 0.001, (blocks, 1)).astype(np.float16)
    if encoding == "IQ4_XS":
        high = sum((scales[:, i].astype(np.uint16) >> 4) << (2 * i) for i in range(8))
        low = (scales[:, ::2] & 15) | ((scales[:, 1::2] & 15) << 4)
        qs = codes[:, :, :16] | (codes[:, :, 16:] << 4)
        packed = np.concatenate((d.view(np.uint8), high[:, None].view(np.uint8), low, qs.reshape(blocks, -1)), axis=1)
        values = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
        expected = d.astype(np.float32)[:, :, None] * (scales.astype(np.float32) - 32)[:, :, None] * values[codes]
    else:
        mins = rng.integers(0, 64, (blocks, 8), dtype=np.uint8)
        dmin = rng.uniform(0.0001, 0.001, (blocks, 1)).astype(np.float16)
        metadata = np.concatenate((
            scales[:, :4] | ((scales[:, 4:] >> 4) << 6),
            mins[:, :4] | ((mins[:, 4:] >> 4) << 6),
            (scales[:, 4:] & 15) | ((mins[:, 4:] & 15) << 4),
        ), axis=1)
        qs = codes[:, ::2, :] | (codes[:, 1::2, :] << 4)
        packed = np.concatenate((d.view(np.uint8), dmin.view(np.uint8), metadata, qs.reshape(blocks, -1)), axis=1)
        expected = (d.astype(np.float32)[:, :, None] * scales[:, :, None] * codes -
                    dmin.astype(np.float32)[:, :, None] * mins[:, :, None])
    return packed.reshape(rows, -1), expected.reshape(rows, k)


@pytest.fixture
def kernels(tmp_path):
    registry = TritonTemplateRegistry()
    source = """import triton
import triton.language as tl
from flagmega.compiler.ops.embedding.codegen.triton.kernels.portable.dequant import iq4_xs_embedding, q4_k_embedding

@triton.jit
def test_embedding(weight, output, K: tl.constexpr, ENCODING: tl.constexpr):
    feature = tl.arange(0, 1024)
    mask = feature < K
    if ENCODING == "IQ4_XS":
        value = iq4_xs_embedding(weight, 3, feature, mask, K)
    else:
        value = q4_k_embedding(weight, 3, feature, mask, K)
    tl.store(output + feature, value, mask=mask)
"""
    for encoding in ("iq4_xs", "q4_k"):
        trait = quant_dequant_trait(encoding)
        imports = "\n".join((*trait.imports, trait.definition()))
        for uniform in (False, True):
            rows = "(_fm_col[:, None] * 0 + 3)" if uniform else "_fm_col[:, None]"
            projection = {
                "family": "quantized_matmul", "variant": "portable", "symbol": f"project_{encoding}_{int(uniform)}",
                "signature": "X, W, Y", "tokens": 1, "width": 5, "k": 512, "tiles": 1,
                "tile": 8, "tile_k": 128, "step_k": 128, "source": "X + _fm_k", "output": "Y + _fm_col",
                "quant_helper": imports if not uniform else "", "mode": "none", "uses_fp16_operands": False,
                "weight_load": trait.load("W", rows, "_fm_k[None, :]", "_fm_live", 512),
            }
            source += registry.render("kernels/matmul/quantized_matmul/portable.py.jinja", {
                "render_calls": [projection],
            })
    for tiled in (False, True):
        recurrence = {
            "family": "gated_delta_net", "variant": "portable", "symbol": f"recurrent_{int(tiled)}",
            "signature": "QKV, Z, B, A, Log, Bias, Gain, State, Out", "tiled": tiled, "ragged": False,
            "qkv": "QKV", "z": "Z", "b_weight": "B", "a_weight": "A", "a_log": "Log", "dt_bias": "Bias",
            "norm_weight": "Gain", "state": "State", "state_out": "State", "output": "Out",
            "tokens": 1, "heads": 6, "key_heads": 2, "dk": 4, "dv": 4, "tile_k": 4, "tile_v": 4,
            "v_chunks": 1, "qkv_stride": 40, "qkv_dtype": "tl.bfloat16", "gate_dtype": "tl.float32",
            "output_dtype": "tl.float32", "kda": False, "deferred": False, "in_place_state": True,
            "round_qk": False, "round_beta": False, "round_core": False, "add_epsilon": False,
            "qk_epsilon": 1e-12, "epsilon": 1e-6, "sigmoid_gate": True,
        }
        source += registry.render("kernels/recurrent/gated_delta_net/portable.py.jinja", {
            "render_calls": [recurrence], "distributed_entry": False,
        })
    path = tmp_path / "native_quant_kernels.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("native_quant_kernels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q4_K"])
def test_native_quantized_embedding(kernels, encoding):
    packed, expected = _packed_fixture(encoding)
    weight = torch.from_numpy(packed).cuda()
    output = torch.full((544, ), 123, dtype=torch.bfloat16, device="cuda")
    kernels.test_embedding[(1, )](weight, output, 512, encoding)
    torch.testing.assert_close(output[:512], torch.from_numpy(expected[3]).cuda().bfloat16(), rtol=0, atol=0)
    assert torch.all(output[512:] == 123)


@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q4_K"])
@pytest.mark.parametrize("uniform", [False, True])
def test_native_quantized_projection(kernels, encoding, uniform):
    packed, expected = _packed_fixture(encoding)
    torch.manual_seed(42)
    value = torch.randn(512, dtype=torch.bfloat16, device="cuda")
    output = torch.full((8, ), 123, dtype=torch.bfloat16, device="cuda")
    project = getattr(kernels, f"project_{encoding.lower()}_{int(uniform)}")
    project[(1, )](value, torch.from_numpy(packed).cuda(), output)
    reference = torch.from_numpy(expected).cuda() @ value.float()
    if uniform:
        reference = reference[3].expand(5)
    torch.testing.assert_close(output[:5], reference[:5].bfloat16(), rtol=0.01, atol=0.005)
    assert torch.all(output[5:] == 123)


@pytest.mark.parametrize("tiled", [False, True])
def test_recurrent_preserves_gguf_value_head_order(kernels, tiled):
    torch.manual_seed(123)
    qkv = torch.randn(40, dtype=torch.bfloat16, device="cuda")
    state = torch.randn((6, 4, 4), dtype=torch.float32, device="cuda")
    old_state = state.clone()
    core = torch.full((32, ), 123, dtype=torch.float32, device="cuda")
    device = qkv.device
    z = torch.zeros(24, device=device)
    beta = torch.zeros(6, device=device)
    a = torch.zeros_like(beta)
    decay = torch.full_like(beta, np.log(-np.log(0.9) / np.log(2)))
    bias = torch.zeros_like(beta)
    gain = torch.ones(4, device=device)
    recurrent = getattr(kernels, f"recurrent_{int(tiled)}")
    recurrent[(6, )](qkv, z, beta, a, decay, bias, gain, state, core)
    mapping = torch.arange(6, device="cuda")
    mapping = mapping % 2 if tiled else mapping // 3
    query = torch.nn.functional.normalize(qkv[:8].float().reshape(2, 4), dim=-1)[mapping] / 2
    key = torch.nn.functional.normalize(qkv[8:16].float().reshape(2, 4), dim=-1)[mapping]
    value = qkv[16:].float().reshape(6, 4)
    recalled = torch.sum(old_state * 0.9 * key[:, None, :], dim=-1)
    updated = old_state * 0.9 + ((value - recalled) * 0.5)[:, :, None] * key[:, None, :]
    readout = torch.sum(updated * query[:, None, :], dim=-1)
    expected = readout * (readout.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * 0.5
    torch.testing.assert_close(state, updated, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(core[:24], expected.flatten(), rtol=1e-5, atol=1e-5)
    assert torch.all(core[24:] == 123)


@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K'])
def test_native_quantized_output_head_preserves_float32(kernels, encoding):
    packed, expected = _packed_fixture(encoding)
    torch.manual_seed(42)
    value = torch.randn(512, dtype=torch.bfloat16, device='cuda')
    output = torch.full((8, ), 123, dtype=torch.float32, device='cuda')
    project = getattr(kernels, f"project_{encoding.lower()}_0")
    project[(1, )](value, torch.from_numpy(packed).cuda(), output)
    reference = torch.from_numpy(expected).cuda() @ value.float()
    torch.testing.assert_close(output[:5], reference[:5], rtol=1e-5, atol=1e-5)
    assert torch.all(output[5:] == 123)
    assert torch.any(output[:5] != output[:5].bfloat16().float())
