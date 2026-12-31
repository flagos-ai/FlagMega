# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import os
import subprocess
import sys

import pytest

from flagmega import CompileOptions, Compiler
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources
from flagmega.compiler.core.codegen.triton.tests.test_generic_elementwise_package import _module

_FORBIDDEN = ("libdevice", "tle.gpu", "inline_asm_elementwise", "tl.div_rn",
              "uint8 >>", "tl.uint16", "tl.uint32", "tl.uint64", "tl.float64")


def test_flagmega_import_does_not_require_cuda_intrinsics():
    subprocess.run([sys.executable, "-c", """
import builtins

original_import = builtins.__import__

def without_cuda_intrinsics(name, *args, **kwargs):
    if name == "triton.language.extra.cuda":
        raise ImportError(name)
    return original_import(name, *args, **kwargs)

builtins.__import__ = without_cuda_intrinsics
import flagmega
"""], check=True)


def test_ascend_kernel_modules_import_without_cann():
    subprocess.run([sys.executable, "-c", """
import builtins
import triton

# Ascend Triton initializes its own backend as part of import.
original_import = builtins.__import__

def without_cann(name, *args, **kwargs):
    if name.startswith("triton.language.extra.cann"):
        raise ModuleNotFoundError(name, name="triton.language.extra.cann")
    return original_import(name, *args, **kwargs)

builtins.__import__ = without_cann
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220 import (
    shared_expert_planar,
    small_block_proj,
    vocab_gemv,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220 import q4_0_routed
"""], check=True)


@pytest.mark.parametrize("op", ["math.add", "math.silu"])
def test_ascend_generated_package_excludes_gpu_intrinsics(tmp_path, op):
    module = Compiler(CompileOptions(target="ascend-910")).compile(_module(op)).module
    render_triton_package(module, tmp_path)
    source = read_program_sources(tmp_path)
    ast.parse(source)
    for forbidden in _FORBIDDEN:
        assert forbidden not in source


@pytest.mark.full_model
@pytest.mark.parametrize("mixed_k32", [False, True])
def test_ascend_generated_hybrid_gguf_package(tmp_path, capsys, mixed_k32):
    from flagmega.cli import main
    from flagmega.compiler.core.importer.tests.test_qwen4_gguf import build_split_checkpoint

    shards, _, _ = build_split_checkpoint(tmp_path, finite_weights=True, mixed_k32=mixed_k32)
    path = tmp_path / "artifact"
    assert main(["compile", "--model", str(shards[0]), "--full-model",
                 "--target", "ascend-910", "--emit-executable", "--no-rdata-cache",
                 "--output", str(path), "--json"]) == 0, capsys.readouterr()
    assert main(["artifact", "verify", str(path), "--json"]) == 0, capsys.readouterr()
    source = read_program_sources(path)
    ast.parse(source)
    for forbidden in _FORBIDDEN:
        assert forbidden not in source
    if mixed_k32:
        assert "_flagmega_fp8_roundtrip(_fm_units)" in source
        assert ".to(tl.float8e4nv)" not in source


def _run_ascend_package(tmp_path, graph, inputs, expected, *, placement=None):
    import torch

    from flagmega.artifacts import load_artifact, write_artifact
    from flagmega.runtime import load
    from flagmega.runtime.programs.execution.call_graph_dispatch import CallGraphDispatch

    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        pytest.skip("Ascend device visibility must be set for live tests")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    module = Compiler(CompileOptions(target="ascend-910", placement=placement)).compile(graph).module
    path = write_artifact(module, tmp_path / "artifact", target="ascend-910", emit_executable=True)
    manifest, _ = load_artifact(path)
    package = manifest["codegen"]
    assert package["platform"] == "ascend"
    assert all(not kernel["requires_grid_wide_sync"] for kernel in package["kernels"])
    output = [torch.empty_like(value, device="npu:0") for value in expected]
    device_inputs = [value.to("npu:0") for value in inputs]
    with load(path, device="npu:0") as runtime:
        CallGraphDispatch.prepare(runtime, *device_inputs, *output)
        CallGraphDispatch.run_into(runtime, *device_inputs, *output)
        torch.npu.synchronize()
    for actual, reference in zip(output, expected, strict=True):
        torch.testing.assert_close(actual.cpu(), reference, rtol=2e-5, atol=2e-4)
    return device_inputs


def _native_projection(n, k, encoding, precision=None):
    from flagmega import ir
    from flagmega.compiler.core.importer.blocks.ffn import scaled_projection
    from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements

    block_k = block_elements(encoding)

    class Projection(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (1, k)))
            weights = self.input("weight", ir.tensor_type("uint8", (n, k // block_k * BLOCK_BYTES[encoding])))
            result = scaled_projection(value, weights, None, weight_block_n=1, weight_block_k=block_k,
                                       weight_encoding=encoding, activation_quantization=precision)
            self.function("main", (value, weights), (result,))

    return Projection(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.gpu
@pytest.mark.ascend
@pytest.mark.parametrize(("encoding", "precision"), [
    ("IQ4_XS", "ggml_q8_1_fp32"),
    ("Q5_K", "ggml_q8_1_ds4"),
])
def test_ascend_native_quantized_projection(tmp_path, encoding, precision):
    import numpy as np
    import torch

    from tests.data.iq4 import packed_rows

    if encoding == "Q5_K":
        # Zero weight codes isolate the affine minimum correction. Use a different
        # minimum in every group, including the ones split across header bytes.
        minima = np.array([1, 3, 5, 7, 23, 41, 53, 63], dtype=np.uint8)
        packed = np.zeros((32, 176), dtype=np.uint8)
        packed[:, 2:4] = np.frombuffer(np.float16(0.125).tobytes(), dtype=np.uint8)
        packed[:, 8:12] = minima[:4] | ((minima[4:] >> 4) << 6)
        packed[:, 12:16] = (minima[4:] & 15) << 4
        decoded = np.broadcast_to(np.repeat(-0.125 * minima, 32), (32, 256)).astype(np.float32)
    else:
        packed, decoded = packed_rows(encoding, rows=32, blocks=1)
    activation = np.arange(256, dtype=np.float32).reshape(1, -1) / 37.0 - 2.0
    activation[:, :32] = 0.0
    activation[:, 32:35] = [1.0, 0.5 / 127, -0.5 / 127]
    groups = activation.reshape(-1, 32)
    maximum = np.max(np.abs(groups), axis=1, keepdims=True)
    fp32 = precision == "ggml_q8_1_fp32"
    if fp32 or precision == "ggml_q8_1_ds4":
        inverse = np.float32(127) / np.where(maximum > 0, maximum, np.float32(1))
        scales = np.where(maximum > 0, np.float32(1) / inverse, np.float32(0))
        divided = groups * inverse
    else:
        scales = maximum / np.float32(127)
        divided = groups / np.where(scales > 0, scales, np.float32(1))
    magnitude = np.abs(divided)
    integer = np.floor(magnitude)
    codes = np.copysign(integer + (magnitude - integer >= 0.5), divided)
    narrow_scales = scales.astype(np.float16).astype(np.float32)
    if encoding == "Q5_K":
        sums = codes.sum(axis=1, keepdims=True) * scales
        narrow_sums = sums.astype(np.float16).astype(np.float32)
        wide = sums.T @ (-0.125 * minima)
        narrow = narrow_sums.T @ (-0.125 * minima)
        implicit = (codes * narrow_scales).sum(axis=1) @ (-0.125 * minima)
        assert np.max(np.abs(wide - narrow)) > 0.01
        assert np.max(np.abs(narrow - implicit)) > 0.01
        expected = np.broadcast_to(wide if fp32 else narrow, (1, 32)).copy().astype(np.float32)
    else:
        operand = (codes * (scales if fp32 else narrow_scales)).reshape(1, -1)
        expected = operand @ decoded.reshape(32, 256).T
        if fp32:
            narrow = (codes * narrow_scales).reshape(1, -1) @ decoded.reshape(32, 256).T
            assert np.max(np.abs(expected - narrow)) > 0.01
    assert np.max(np.abs(expected - activation @ decoded.reshape(32, 256).T)) > 0.01
    graph = _native_projection(32, 256, encoding, precision)
    operands = torch.from_numpy(activation), torch.from_numpy(packed)
    _run_ascend_package(tmp_path, graph, operands, (torch.from_numpy(expected),))


@pytest.mark.gpu
@pytest.mark.ascend
def test_ascend_native_q6_k_projection(tmp_path):
    import torch

    from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
    graph = _native_projection(32, 512, "Q6_K", "ggml_q8_1")
    generator = torch.Generator().manual_seed(621)
    value = torch.randn((1, 512), generator=generator)
    value[:, :32] = 0
    weight = torch.randint(0, 256, (32, 2, 210), dtype=torch.uint8, generator=generator)
    weight[:, 0, 208:210] = torch.tensor([0, 36], dtype=torch.uint8)
    weight[:, 1, 208:210] = torch.tensor([0, 160], dtype=torch.uint8)
    operands = {"value": value, "weight": weight.reshape(32, 420)}
    reference = TorchEvaluator(DictWeightResolver({})).run(graph, operands)
    _run_ascend_package(tmp_path, graph, tuple(operands.values()), reference)


@pytest.mark.gpu
@pytest.mark.ascend
@pytest.mark.parametrize("operator", ["embedding", "projection"])
def test_ascend_iq4_nl(tmp_path, operator):
    import numpy as np
    import torch

    from flagmega import ir
    from tests.data.iq4 import LUT
    from flagmega.ir.ops.tests.primitive_helpers import primitive_module

    codes = np.arange(16, dtype=np.uint8)
    weights = np.empty((2, 18), dtype=np.uint8)
    weights[:, :2] = np.frombuffer(np.float16(0.125).tobytes(), dtype=np.uint8)
    weights[0, 2:] = codes | (codes[::-1] << 4)
    weights[1, 2:] = codes[::-1] | (codes << 4)
    decoded = torch.from_numpy(np.stack((np.concatenate((LUT, LUT[::-1])),
                                        np.concatenate((LUT[::-1], LUT))))) * 0.125
    weight_type = ir.tensor_type("uint8", weights.shape)
    if operator == "embedding":
        graph = primitive_module(
            ir.get_definition("nn.embedding"), (ir.tensor_type("int32", (1,)), weight_type),
            weight_encoding="IQ4_NL", output_data_type="float32",
        )
        inputs = torch.tensor([1], dtype=torch.int32), torch.from_numpy(weights)
        reference = decoded[1:2]
    else:
        graph = _native_projection(2, 32, "IQ4_NL")
        value = torch.arange(32, dtype=torch.float32)[None, :] / 32
        inputs = value, torch.from_numpy(weights)
        reference = value @ decoded.T
    _run_ascend_package(tmp_path, graph, inputs, (reference,))


@pytest.mark.gpu
@pytest.mark.ascend
def test_ascend_routing_matches_reference(tmp_path):
    import torch

    from flagmega import ir
    from flagmega.ir.ops.tests.primitive_helpers import primitive_module

    graph = primitive_module(ir.get_definition("nn.moe_route"), (ir.tensor_type("float32", (1, 256)),),
                             topk=8, score_fn="softmax", normalize=True)
    logits = torch.linspace(-1, 1, 256)[None, :]
    probabilities, indices = logits.softmax(dim=-1).topk(8)
    _run_ascend_package(tmp_path, graph, (logits,), (indices.int(), probabilities / probabilities.sum(-1, keepdim=True)))


@pytest.mark.gpu
@pytest.mark.ascend
@pytest.mark.parametrize(("head_dim", "width", "rounding"), [(32, 7, "normalized"), (48, 7, "normalized"), (256, 7, "normalized"),
                                                               (256, 2051, "normalized"), (32, 131, "online_bf16")])
def test_ascend_dsa_attention_matches_reference(tmp_path, head_dim, width, rounding):
    import torch

    from flagmega import ir
    from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator, create_paged_attention_state
    from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig

    query_dtype = "bfloat16" if rounding == "online_bf16" else "float32"
    config = PagedAttentionStateConfig(1, 1, head_dim, block_size=32, num_blocks=2,
                                       cache_dtype=ir.DType.FLOAT16)

    class Attention(ir.Module):
        def forward(self):
            query = self.input("query", ir.tensor_type(query_dtype, (1, 2, head_dim)), id="query")
            topk = self.input("topk", ir.tensor_type("int32", (1, width)), id="topk")
            state = self.input("state", config.ref_type, id="state")
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            result = ir.F.nn.paged_attention(
                query, state, layer, topk, scale=0.25, layout=("seq", "head", "dim"), hidden_size=2 * head_dim,
                probability_rounding=rounding,
            )
            self.function("main", (query, topk, state), (result,))

    graph = Attention(dialect="high_level", stage="imported", entry="main").build()
    generator = torch.Generator().manual_seed(81)
    state = create_paged_attention_state(config)
    state.kv_caches.normal_(generator=generator)
    state.slot_mapping.fill_(5)
    query = torch.randn((1, 2, head_dim), generator=generator).to(getattr(torch, query_dtype))
    topk = torch.full((1, width), -1, dtype=torch.int32)
    topk[:, :7] = torch.tensor([0, 3, 5, -1, 2, -1, 1], dtype=torch.int32)
    if rounding == "online_bf16":
        topk[:, 64:68] = torch.tensor([4, 2, 0, 1], dtype=torch.int32)
    reference = TorchEvaluator(DictWeightResolver({})).run(graph, {"query": query, "topk": topk, "state": state})
    fields = tuple(getattr(state, name) for name, _ in config.ref_type.fields)
    _run_ascend_package(tmp_path, graph, (query, topk, *fields), reference)


def _qsa_indexer(config, heads, topk):
    from flagmega import ir

    class Indexer(ir.Module):
        def forward(self):
            query = self.input("query", ir.tensor_type("bfloat16", (1, heads, config.head_dim)), id="query")
            state = self.input("state", config.ref_type, id="state")
            norm = self.input("norm", ir.tensor_type("bfloat16", (config.head_dim,)), id="norm")
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            result = ir.F.nn.sparse_index_select(query, state, layer, norm, pool_size=4, topk=topk, tail=True,
                                                 rotary_dim=config.head_dim // 2, theta=1e7, epsilon=1e-6)
            self.function("main", (query, state, norm), (result,))

    return Indexer(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.parametrize(("topk", "output_tiles"), [(252, 1), (256, 2), (2048, 9)])
def test_ascend_qsa_large_ranking_uses_bounded_tiles(tmp_path, topk, output_tiles):
    from flagmega import ir
    from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig

    config = PagedAttentionStateConfig(1, 1, 128, block_size=16, num_blocks=132, cache_dtype=ir.DType.BFLOAT16)
    graph = _qsa_indexer(config, 4, topk)
    module = Compiler(CompileOptions(target="ascend-910")).compile(graph).module
    package = render_triton_package(module, tmp_path)
    if output_tiles == 1:
        assert len(package["kernels"]) == 1
        assert "tl.arange(0, 256)" in read_program_sources(tmp_path)
        return

    score, rank, emit = package["kernels"]
    assert [kernel["entry_symbol"].rsplit("_", 1)[1] for kernel in (score, rank, emit)] == ["score", "rank", "emit"]
    assert score["grid"][0] > 1 and score["grid"][1:] == [1, 1]
    assert rank["grid"] == [1, 1, 1]
    assert emit["grid"] == [output_tiles, 1, 1]
    for kernel in (score, rank, emit):
        assert not kernel["requires_grid_wide_sync"]
    sources = {
        record["symbol"]: (tmp_path / record["source"]).read_text() for record in package["program_sources"]
    }
    assert "p_idx = tl.arange(0, 4)" in sources[score["entry_symbol"]]
    assert f"tl.arange(0, {topk // 4})" in sources[rank["entry_symbol"]]
    assert "tl.arange(0, 256)" in sources[emit["entry_symbol"]]
    assert "tl.arange(0, 4096)" not in read_program_sources(tmp_path)


@pytest.mark.gpu
@pytest.mark.ascend
@pytest.mark.parametrize(("width", "heads", "topk", "position"), [(32, 2, 8, 14), (128, 4, 2048, 2066)])
def test_ascend_qsa_ranking_matches_reference(tmp_path, width, heads, topk, position):
    import torch

    from flagmega import ir
    from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator, create_paged_attention_state
    from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig

    block_size = 32 if width == 32 else 16
    config = PagedAttentionStateConfig(1, 1, width, block_size=block_size, num_blocks=position // block_size + 2,
                                       cache_dtype=ir.DType.BFLOAT16)
    graph = _qsa_indexer(config, heads, topk)
    generator = torch.Generator().manual_seed(701)
    state = create_paged_attention_state(config)
    state.kv_caches.normal_(generator=generator)
    state.slot_mapping.fill_(position)
    query = torch.randn((1, heads, width), generator=generator).bfloat16()
    norm = torch.randn(width, generator=generator).bfloat16() / 4
    if topk == 2048:
        # Exercise a merge across two score chunks with exact ties and an incomplete group.
        query.zero_()
    reference = TorchEvaluator(DictWeightResolver({})).run(graph, {"query": query, "state": state, "norm": norm})
    fields = tuple(getattr(state, name) for name, _ in config.ref_type.fields)
    _run_ascend_package(tmp_path, graph, (query, *fields, norm), reference)




@pytest.mark.gpu
@pytest.mark.ascend
@pytest.mark.parametrize("has_nan", [False, True])
def test_ascend_greedy_sample_matches_reference(tmp_path, has_nan):
    import torch

    from flagmega import ir
    from flagmega.ir.ops.tests.primitive_helpers import primitive_module

    shape = (1, 248320)
    graph = primitive_module(ir.get_definition("nn.greedy_sample"), (ir.tensor_type("float32", shape),))
    logits = torch.randn(shape, generator=torch.Generator().manual_seed(73))
    logits[0, 1097] = 10.0
    logits[0, -1] = 10.0
    if has_nan:
        logits[0, 2000] = float("inf")
        logits[0, 3000] = float("nan")
        logits[0, 4000] = float("nan")
    _run_ascend_package(tmp_path, graph, (logits,), (logits.argmax(-1).int(),))


@pytest.mark.gpu
@pytest.mark.ascend
@pytest.mark.parametrize(("encoding", "precision", "n", "k"), [
    ("Q4_0", None, 65, 96),
    ("Q8_0", None, 65, 96),
    ("Q4_0", "dynamic_fp8", 65, 96),
    ("Q4_0", "dynamic_fp8", 4097, 352),
    ("Q4_0", "dynamic_fp8", 65553, 352),
])
def test_ascend_small_block_projection_masks_row_and_block_tails(tmp_path, encoding, precision, n, k):
    import torch

    from flagmega.ir.formats.quantized import BLOCK_BYTES, decode_native_rows

    generator = torch.Generator().manual_seed(42)
    activation = torch.randn((1, k), generator=generator)
    packed = torch.randint(0, 256, (n, k // 32, BLOCK_BYTES[encoding]), dtype=torch.uint8, generator=generator)
    scales = torch.randn((n, k // 32), generator=generator).half() / 32
    packed[..., :2] = scales[..., None].view(torch.uint8)
    packed = packed.flatten(1)
    operand = activation
    if precision == "dynamic_fp8":
        groups = activation.reshape(-1, 32)
        maximum = groups.abs().amax(dim=-1, keepdim=True)
        scale = torch.where(maximum > 0, maximum / 448.0, 1.0)
        rounded = (groups / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        operand = (rounded * scale).reshape_as(activation)
    reference = operand @ decode_native_rows(packed, encoding, logical_k=k).T
    graph = _native_projection(n, k, encoding, precision)
    _run_ascend_package(tmp_path, graph, (activation, packed), (reference,))


@pytest.mark.parametrize("width", [12288, 65552])
def test_ascend_wide_q4_projection_prepares_fp8_values_once(tmp_path, width):
    graph = _native_projection(width, 2048, "Q4_0", "dynamic_fp8")
    module = Compiler(CompileOptions(target="ascend-910")).compile(graph).module
    package = render_triton_package(module, tmp_path)
    prepare, project = package["kernels"]
    assert prepare["entry_symbol"].endswith("_prepare")
    assert project["entry_symbol"].endswith("_gemv")
    assert prepare["grid"] == [64, 1, 1]
    assert project["grid"] == [48, 1, 1]
    sources = {record["symbol"]: (tmp_path / record["source"]).read_text()
               for record in package["program_sources"]}
    assert "_flagmega_prepare_q4_fp8" in sources[prepare["entry_symbol"]]
    assert "_flagmega_prepare_q4_fp8" not in sources[project["entry_symbol"]]
    assert "_flagmega_ascend_vocab_gemv" in sources[project["entry_symbol"]]


@pytest.mark.parametrize(("width", "k", "precision", "grid"), [
    (260, 8192, "dynamic_fp8", 33),
    (512, 2048, "dynamic_fp8", 32),
    (2048, 4096, "dynamic_fp8", 48),
    (261, 8192, "dynamic_fp8", None),
    (512, 2048, None, None),
])
def test_ascend_q4_decode_projection_preserves_lane_accumulation(tmp_path, width, k, precision, grid):
    graph = _native_projection(width, k, "Q4_0", precision)
    module = Compiler(CompileOptions(target="ascend-910")).compile(graph).module
    package = render_triton_package(module, tmp_path)
    if grid is None:
        assert len(package["kernels"]) == 1
        assert "# flagmega-kernel: quantized_matmul/portable" in read_program_sources(tmp_path)
        return

    assert len(package["kernels"]) == 2
    prepare, project = package["kernels"]
    assert prepare["grid"] == [k // 32, 1, 1]
    assert project["grid"] == [grid, 1, 1]
    assert all("launch_recipe" not in launch for launch in (prepare, project))
    sources = {record["symbol"]: (tmp_path / record["source"]).read_text()
               for record in package["program_sources"]}
    assert "_flagmega_prepare_q4_fp8" in sources[prepare["entry_symbol"]]
    assert "_flagmega_q4_prepared_projection" in sources[project["entry_symbol"]]


def test_ascend_packed_embedding_partitions_wide_byte_rows(tmp_path):
    import json

    from flagmega import ir
    from flagmega.artifacts import write_artifact

    class Embedding(ir.Module):
        def forward(self):
            ids = self.input("ids", ir.tensor_type("int32", (1,)))
            table = self.input("table", ir.tensor_type("uint8", (3, 32771)))
            output = ir.F.nn.embedding(ids, table)
            self.function("main", (ids, table), (output,))

    graph = Embedding(dialect="high_level", stage="imported", entry="main").build()
    module = Compiler(CompileOptions(target="ascend-910")).compile(graph).module
    artifact = write_artifact(module, tmp_path / "artifact", target="ascend-910", emit_executable=True)
    kernels = json.loads((artifact / "artifact.json").read_text())["codegen"]["kernels"]
    assert len(kernels) == 1
    assert kernels[0]["grid"] == [5, 1, 1]
