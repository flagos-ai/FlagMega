# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check structural shape contracts and the derived kernel geometry."""

import re
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from flagmega import ir as fm
from flagmega.codegen.triton import render_triton_package
from flagmega.compiler import Compiler
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir.formats.block_formats import require_block_format_trait
from flagmega.runtime.states.gdn import GatedDeltaNetState
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig, GatedDeltaNetStateKind
from flagmega.runtime.states.paged_attention import PagedAttentionState
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.ir.ops.nn.moe.fp32_router_logits import Fp32RouterLogits
from flagmega.ir.ops.nn.attention.gqa_decode_attn import GqaDecodeAttention, operands_for_rows
from flagmega.options import CompileOptions
from flagmega.codegen.triton.catalogs.recurrent.gdn import SM90_DIRECT32, SM90_PHASED_V5, matches_sm90_direct_kernel, sm90_direct_views_for


def nodes(*types):
    return tuple(SimpleNamespace(id=f"arg{i}", type=value) for i, value in enumerate(types))


def inferred(definition, *types, **attrs):
    return definition.infer_type(nodes(*types), definition.normalize_attrs(attrs))


def graph(build, *, rows=1, **metadata):
    class Graph(fm.Module):
        def forward(self):
            build(self)
    return Graph(dialect="high_level", stage="imported", entry="main",
                 metadata={"tokens_per_call": rows, **metadata}).build()


def render(module, tmp_path, target="nvidia-sm120"):
    compiler = Compiler(CompileOptions(target=target, codegen_backend="triton",
                                       placement=fm.Placement((1,), "x" if target == "nvidia-sm120" else "b", "b")))
    final = compiler.compile(module).module
    result = render_triton_package(final, tmp_path)
    source = (tmp_path / result["source"]).read_text()
    compile(source, result["source"], "exec")
    return result, source


def compile_sm120_artifact(module, tmp_path):
    from contextlib import redirect_stderr, redirect_stdout
    import io

    from flagmega import cli as flagmega_cli

    def cli(*args):
        argv = [*map(str, args), "--json"]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = flagmega_cli.main(argv)
        assert rc == 0, (argv, out.getvalue(), err.getvalue())

    checkpoint = fm.emit_module(module, tmp_path / "imported.py")
    artifact = tmp_path / "artifact"
    cli("verify", checkpoint, "--expect-stage", "imported", "--expect-dialect", "high_level")
    cli("compile", "--input", checkpoint, "--target", "nvidia-sm120", "--placement", "x=1/b",
        "--emit-executable", "--output", artifact)
    cli("artifact", "verify", artifact)
    return (artifact / "generated_kernels.py").read_text()


@pytest.mark.parametrize(("hidden", "experts", "tile"), [
    (1024, 64, 256), (4096, 128, 256), (3072, 16, 256), (160, 7, 32), (32768, 65537, 256),
])
def test_router_geometry(tmp_path, hidden, experts, tile):
    def build(module):
        x = module.input("x", fm.tensor_type("float32", (1, hidden)))
        w = module.input("w", fm.tensor_type("float32", (experts, hidden)))
        y = fm.F.nn.fp32_router_logits(x, w, name="router", metadata={"execution_mesh": (1,)})
        assert y.type == fm.tensor_type("float32", (1, experts))
        module.function("main", (x, w), (fm.F.math.add(y, y),))

    result, source = render(graph(build), tmp_path)
    assert result["kernels"][0]["grid"] == [experts, 1, 1]
    assert f", {hidden}, {tile})" in source


def test_bf16_router_uses_four_rows_per_cta(tmp_path):
    def build(module):
        x = module.input("x", fm.tensor_type("float32", (1, 2048)))
        w = module.input("w", fm.tensor_type("bfloat16", (256, 2048)))
        y = fm.F.nn.fp32_router_logits(x, w, name="router", metadata={"execution_mesh": (1,)})
        module.function("main", (x, w), (fm.F.math.add(y, y),))

    result, source = render(graph(build), tmp_path)
    assert result["kernels"][0]["grid"] == [64, 1, 1]
    assert "router_four_rows_k256(" in source


@pytest.mark.gpu
def test_bf16_router_preserves_fp32_reduction_and_expert_ids():
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    from flagmega.runtime.backends.triton.kernels.nvidia.common.fp32_router_logits import (
        router_four_rows_k256, router_row_k256,
    )

    generator = torch.Generator(device="cuda").manual_seed(170)
    weights = torch.randn((256, 2048), device="cuda", dtype=torch.bfloat16, generator=generator)
    legacy_weights = weights.float()
    reference = torch.empty(256, device="cuda")
    actual = torch.empty_like(reference)
    for _ in range(4):
        x = torch.randn(2048, device="cuda", generator=generator)
        router_row_k256[(256,)](x, legacy_weights, reference, 2048, 256, num_warps=4, enable_fp_fusion=False)
        kernel = router_four_rows_k256[(64,)](x, weights, actual, 2048, num_warps=4, enable_fp_fusion=False)
        assert kernel.n_spills == 0
        assert torch.equal(reference.view(torch.int32), actual.view(torch.int32))
        assert torch.equal(reference.topk(8).indices, actual.topk(8).indices)


@pytest.mark.gpu
@pytest.mark.parametrize("hidden", [2048, 2049])
def test_scalar_router_converts_bf16_weights_before_fp32_multiply(hidden):
    from flagmega.runtime.backends.triton.kernels.nvidia.common.fp32_router_logits import router_row_k256

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")

    activation = torch.ones(hidden, device="cuda", dtype=torch.float32)
    weights = torch.ones((1, hidden), device="cuda", dtype=torch.bfloat16)
    actual = torch.empty(1, device="cuda", dtype=torch.float32)

    router_row_k256[(1,)](
        activation, weights, actual, hidden, 256, MASKED_K=hidden % 256 != 0, num_warps=4,
    )

    torch.testing.assert_close(actual, torch.full_like(actual, hidden), rtol=0, atol=0)


@pytest.mark.nvidia
def test_sm120_router_large_weight_rows_use_64_bit_offsets():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from flagmega.runtime.backends.triton.kernels.nvidia.common.fp32_router_logits import router_row_k256

    # At 65,537 experts the last row is 2**31 FP32 elements into the weights.
    source = ASTSource(
        router_row_k256,
        signature={"activation": "*fp32", "weights": "*fp32", "result": "*fp32",
                   "K": "constexpr", "BLOCK_K": "constexpr", "MASKED_K": "constexpr"},
        constexprs={"K": 32768, "BLOCK_K": 256, "MASKED_K": False},
    )
    binary = triton.compile(source, target=GPUTarget("cuda", 120, 32), options={"num_warps": 4})
    assert re.search(r"arith\.muli .* : i64", binary.asm["ttir"])
    assert re.search(r"tt\.addptr .* : !tt\.ptr<f32>, i64", binary.asm["ttir"])


def test_sm120_router_offline_compile_requires_nvidia_backend(request):
    item = pytest.Function.from_parent(
        request.node.parent, name=test_sm120_router_large_weight_rows_use_64_bit_offsets.__name__,
    )
    assert item.get_closest_marker("nvidia") is not None


@pytest.mark.parametrize("hidden", [2, 48, 50])
def test_router_emits_masked_k(tmp_path, hidden):
    def build(module):
        x = module.input("x", fm.tensor_type("float32", (1, hidden)))
        w = module.input("w", fm.tensor_type("float32", (7, hidden)))
        y = fm.F.nn.fp32_router_logits(x, w, name="router", metadata={"execution_mesh": (1,)})
        module.function("main", (x, w), (fm.F.math.add(y, y),))

    source = compile_sm120_artifact(graph(build), tmp_path)
    assert f", {hidden}, 32, MASKED_K=True)" in source


@pytest.mark.parametrize(("activation", "weights"), [
    ((2, 1024), (64, 1024)), ((1, 1023), (64, 1023)),
    ((1, 1024), (64, 512)), ((1, 1024), (0, 1024)),
])
def test_router_rejects_invalid_geometry(activation, weights):
    with pytest.raises(IRSchemaError):
        inferred(Fp32RouterLogits, fm.tensor_type("float32", activation), fm.tensor_type("float32", weights))


def q8_attrs(width):
    return dict(logical_k=width, padded_k=width, group_count=width // 32,
                source_dtype="bfloat16", source_version_key="ready", epsilon=1e-6)


def gqa_types(rows, q, kv, d, rope, block, *, state_heads=None):
    config = PagedAttentionStateConfig(1, state_heads or kv, d, block_size=block, num_blocks=2)
    types = [fm.tensor_type(dtype, shape) for dtype, shape in operands_for_rows(
        rows, num_q_heads=q, num_kv_heads=kv, head_dim=d, rotary_dim=rope,
    ).values()]
    return config, (*types, config.ref_type, fm.tensor_type("int32", ()), fm.tensor_type("bool", ()))


@pytest.mark.parametrize(("rows", "q", "kv", "d", "rope", "block"), [(1, 32, 8, 128, 64, 128), (8, 16, 2, 64, 32, 64)])
def test_gqa_evaluation_and_render(tmp_path, rows, q, kv, d, rope, block):
    config, types = gqa_types(rows, q, kv, d, rope, block)
    assert inferred(GqaDecodeAttention, *types).fields[0] == types[0]

    def build(module):
        args = tuple(module.input(f"x{i}", kind) for i, kind in enumerate(types))
        result = fm.F.nn.gqa_decode_attn(*args, name="attention")
        module.function("main", args, (result,))

    result, _ = render(graph(build, rows=rows), tmp_path)
    grid = [q, 1, 1] if rows == 1 else [q // 2, rows, 1]
    assert result["kernels"][0]["grid"] == grid

    rng = torch.Generator().manual_seed(4)
    query = torch.randn((rows, q, d), generator=rng).bfloat16()
    key = torch.randn((rows, kv, d), generator=rng).bfloat16()
    value = torch.randn((rows, kv, d), generator=rng).bfloat16()
    gate = torch.zeros_like(query)
    gamma = torch.ones(d)
    cosine, sine = torch.ones(rows, 1, rope), torch.zeros(rows, 1, rope)
    prefix_k = torch.randn((3, kv, d), generator=rng).bfloat16()
    prefix_v = torch.randn((3, kv, d), generator=rng).bfloat16()
    state = PagedAttentionState(
        torch.zeros(config.storage_shape, dtype=torch.bfloat16), torch.zeros(2, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int64),
        torch.tensor([[0, 1]], dtype=torch.int32), config,
    )
    state.append(prefix_k, prefix_v, layer_id=0, advance_sequence=True)
    output, updated = GqaDecodeAttention.evaluate(
        SimpleNamespace(attrs={}), (query, gate, key, value, gamma, gamma, cosine, sine, state, 0, True),
        SimpleNamespace(torch=torch),
    )

    def norm(x):
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).bfloat16().float()
    keys = torch.cat((prefix_k.float(), norm(key))).repeat_interleave(q // kv, dim=1)
    values = torch.cat((prefix_v, value)).repeat_interleave(q // kv, dim=1).float()
    scores = torch.einsum("rhd,khd->rhk", norm(query), keys) * d ** -0.5
    scores.masked_fill_(torch.arange(rows + 3)[None, None, :] > torch.arange(rows)[:, None, None] + 3, -torch.inf)
    prob = scores.softmax(-1)
    if rows == 1:
        prob = prob.bfloat16().float()
    expected = torch.einsum("rhk,khd->rhd", prob, values).bfloat16() * 0.5
    torch.testing.assert_close(output, expected, atol=0.004, rtol=0.008)
    assert updated.seq_lens.item() == rows + 3


@pytest.mark.parametrize("q,kv,d,rope,state_heads", [(15, 4, 64, 32, 4), (16, 4, 192, 32, 4),
                                                     (16, 4, 64, 128, 4), (16, 4, 64, 32, 2)])
def test_gqa_rejects_invalid_geometry(q, kv, d, rope, state_heads):
    _, types = gqa_types(1, q, kv, d, rope, 64, state_heads=state_heads)
    with pytest.raises(IRSchemaError):
        inferred(GqaDecodeAttention, *types)


@pytest.mark.parametrize(("key_heads", "k", "implementation", "valid"), [
    (8, 4096, None, True), (8, 300, None, False), (7, 4096, None, False),
    (8, 768, replace(SM90_DIRECT32), True), (8, 768, replace(SM90_PHASED_V5), False),
    (8, 1024, replace(SM90_PHASED_V5), True),
])
def test_sm90_views_and_kernel_applicability(key_heads, k, implementation, valid):
    from tests.codegen.triton.kernels.gdn_recurrent.test_whole_head_sm90 import ATTRS

    dimensions = dict(key_heads=key_heads, value_heads=16, key_dim=64, value_dim=64)
    if k == 300:
        with pytest.raises(ValueError, match="complete blocks"):
            sm90_direct_views_for(**dimensions, k=k)
    views = sm90_direct_views_for(**dimensions, k=k if k % 256 == 0 else 4096)
    assert views["core_scratch"][1] == (16, 64)
    state = fm.RefType("gdn", (("recurrent", fm.tensor_type(*views["recurrent"])),))
    input_types = [state, *(fm.tensor_type(*views[name]) for name in (
        "qkv", "z", "projection_input", "b_weight", "a_weight", "a_log", "dt_bias", "norm_weight",
    ))]
    input_types[3] = fm.tensor_type("float32", (1, k))
    operands = nodes(*input_types)
    attrs = {**ATTRS, "num_key_heads": key_heads, "num_value_heads": 16, "key_head_dim": 64, "value_head_dim": 64}
    node = SimpleNamespace(op="nn.gdn_recurrent_core", type=fm.TupleType((fm.tensor_type(*views["result"]), state)),
                           inputs=tuple(item.id for item in operands), attrs=attrs)
    module = SimpleNamespace(node_map={item.id: item for item in operands})
    assert matches_sm90_direct_kernel(node, module, implementation) is valid


@pytest.mark.parametrize("rows", [1, 4])
def test_shared_preparation_accepts_unseen_projections(tmp_path, rows):
    from dataclasses import replace

    n, k = 4096, 4096

    def build(module):
        x = module.input("x", fm.tensor_type("bfloat16", (rows, k)))
        weight = module.input("weight", fm.tensor_type("uint8", (n, require_block_format_trait("IQ4_XS").row_bytes(k))))
        scale = module.input("scale", fm.tensor_type("float32", (n, k // 256)))
        a = fm.F.math.block_scaled_matmul(x, weight, scale, weight_encoding="IQ4_XS",
                                          weight_block_n=1, weight_block_k=256, name="a")
        weight_b = module.input("weight_b", weight.type)
        b = fm.F.math.block_scaled_matmul(x, weight_b, scale, weight_encoding="IQ4_XS",
                                          weight_block_n=1, weight_block_k=256, name="b")
        module.function("main", (x, weight, weight_b, scale), (a, b))

    module = graph(build, rows=rows)
    module = replace(module, metadata={**module.metadata, "iq4_q8_share_same_source": True})
    package, source = render(module, tmp_path)
    assert "from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.warp_row import " in source
    assert len(package["kernels"]) == 3
