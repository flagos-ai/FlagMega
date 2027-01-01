# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Ascend c220 native block-vectorized Q4_0 grouped matmul."""

from __future__ import annotations

import ast
import json
import math

import pytest

from flagmega import ir
from flagmega.artifacts.package.triton_source import _verify_runtime_imports
from flagmega.compiler import CompileOptions, Compiler
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.codegen.triton.programs.kernel_bundler import bundle_triton_kernel_imports
from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources
from flagmega.compiler.core.evaluator import TorchEvaluator
from flagmega.ir.ops.core import construction_scope

_ASCEND_FORBIDDEN = (
    "libdevice",
    "tle.gpu",
    "inline_asm_elementwise",
    "tl.div_rn",
    "uint8 >>",
    "tl.uint16",
    "tl.uint32",
    "tl.uint64",
    "tl.float64",
)
_GROUPED_Q4_0_FORBIDDEN = (*_ASCEND_FORBIDDEN, "pointer_type(tl.float16)")


def _grouped_q4_0_module(
    experts: int,
    width: int,
    k: int,
    routes: int,
    tokens: int | ir.DimExpr,
    *,
    source_is_3d: bool = False,
    dtype: str = "float32",
    out_dtype: str | None = None,
    idx_dtype: str = "int32",
    encoding: str = "q4_0",
    native_encoding: str | None = None,
    weight_layout: ir.TensorLayout | None = None,
):
    native = native_encoding or encoding.upper()
    enc = ir.quant_encoding("q4_0" if native == "Q4_0X8" else encoding)
    block_elems = 256 if native == "Q4_0X8" else enc.block_elements
    block_bytes = 144 if native == "Q4_0X8" else enc.block_bytes
    k_blocks = math.ceil(k / block_elems)
    row_bytes = k_blocks * block_bytes
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x_shape = (tokens, routes, k) if source_is_3d else (tokens, k)
    x = builder.var("x", ir.tensor_type(dtype, x_shape), id="x")
    w_type = ir.tensor_type("uint8", (experts, width, row_bytes), layout=weight_layout or ir.TensorLayout())
    w_raw = builder.var("w_raw", w_type, id="w_raw")
    ids = builder.var("ids", ir.tensor_type(idx_dtype, (tokens, routes)), id="ids")
    with construction_scope(builder):
        w_q = ir.F.tensors.quantize(
            w_raw, encoding=enc, logical_dtype=dtype, logical_width=k, native_encoding=native,
        )
        out = ir.F.nn.grouped_matmul(x, w_q, ids, transpose_weight=True, dtype=out_dtype)
    builder.function("main", (x, w_raw, ids), (out,))
    return builder.build(entry="main")


def _compile_and_render(tmp_path, module, *, target="ascend-910", topology="ascend-910c-24aic"):
    opts = CompileOptions(target=target, topology=topology) if target == "ascend-910" else CompileOptions(target=target)
    compiled = Compiler(opts).compile(module).module
    render_triton_package(compiled, tmp_path)
    source = read_program_sources(tmp_path)
    ast.parse(source)
    return compiled, source


def _simulate_grouped_q4_0_kernel(
    x, w_raw, ids, *, width: int, k: int, tile_n: int, blocks: int, out_dtype,
):
    """Exact Torch simulation of grouped_q4_0_kernel's sequential-half block math."""
    import torch

    experts = w_raw.shape[0]
    tokens, routes = ids.shape
    k_blocks = k // 32
    row_bytes = k_blocks * 18
    n_tiles = math.ceil(width / tile_n)
    out = torch.empty((tokens, routes, width), dtype=out_dtype)

    w_flat = w_raw.reshape(-1).contiguous()
    source_is_3d = x.ndim == 3

    for tok in range(tokens):
        for route in range(routes):
            expert = int(ids[tok, route].item())
            valid_expert = 0 <= expert < experts
            safe_expert = expert if valid_expert else 0
            expert_byte_base = safe_expert * width * row_bytes
            x_row = x[tok, route] if source_is_3d else x[tok]

            for tile in range(n_tiles):
                tile_start = tile * tile_n
                row_start = tile_start if (width % tile_n == 0) else min(tile_start, width - tile_n)
                rows = torch.arange(row_start, row_start + tile_n, dtype=torch.int64)
                acc = torch.zeros((tile_n, blocks), dtype=torch.float32)

                for start in range(0, k_blocks, blocks):
                    blk = torch.arange(start, start + blocks, dtype=torch.int64)
                    lanes = torch.arange(0, 16, dtype=torch.int64)

                    x_off = blk[:, None] * 32 + lanes[None, :]
                    x_lo = x_row[x_off].float()
                    x_hi = x_row[x_off + 16].float()

                    byte_off = expert_byte_base + rows[:, None] * row_bytes + blk[None, :] * 18
                    payload_idx = byte_off[:, :, None] + 2 + lanes[None, None, :]
                    packed = w_flat[payload_idx]
                    s_lo = w_flat[byte_off].to(torch.int16)
                    s_hi = w_flat[byte_off + 1].to(torch.int16)
                    scale = (s_lo | (s_hi << 8)).view(torch.float16).float()

                    p16 = packed.to(torch.int16)
                    lo = ((p16 & 15) - 8).float()
                    lo_dots = (lo * x_lo[None, :, :]).sum(dim=2)
                    hi = ((p16 >> 4) - 8).float()
                    hi_dots = (hi * x_hi[None, :, :]).sum(dim=2)
                    acc = acc + (lo_dots + hi_dots) * scale

                result = torch.where(
                    (rows < width) & valid_expert,
                    acc.sum(dim=1),
                    torch.zeros((), dtype=torch.float32),
                ).to(out_dtype)
                store_mask = rows >= tile_start
                out[tok, route, rows[store_mask]] = result[store_mask]
    return out


@pytest.mark.parametrize(
    ("experts", "width", "k", "routes", "tokens", "is_3d", "topology", "exp_tile_n", "exp_blocks", "exp_grid"),
    [
        (256, 512, 2048, 8, 1, False, "ascend-910c-24aic", 16, 8, (48, 1, 1)),
        (256, 2048, 512, 8, 1, True, "ascend-910c-24aic", 32, 4, (48, 1, 1)),
        (256, 512, 2048, 8, 1, False, "ascend-910b-20aic", 16, 8, (40, 1, 1)),
        (4, 256, 256, 2, 1, False, "ascend-910c-24aic", 16, 4, (32, 1, 1)),
        (4, 37, 192, 2, 3, True, "ascend-910c-24aic", 16, 2, (18, 1, 1)),
        (12, 137, 256, 4, 2, False, "ascend-910b-20aic", 16, 4, (40, 1, 1)),
        (12, 137, 384, 4, 2, False, "ascend-910c-24aic", 16, 4, (48, 1, 1)),
    ],
)
def test_ascend_grouped_q4_0_selection_schedule_and_source(
    tmp_path, experts, width, k, routes, tokens, is_3d, topology, exp_tile_n, exp_blocks, exp_grid,
):
    module = _grouped_q4_0_module(experts, width, k, routes, tokens, source_is_3d=is_3d)
    compiled, source = _compile_and_render(tmp_path, module, topology=topology)
    assert [sel.candidate_id for sel in compiled.selections] == ["tir.grouped_matmul.ascend_q4_0"]
    program, = compiled.metadata["kernel_program_partition"]
    assert tuple(program["grid"]) == exp_grid
    assert program["num_warps"] == 1
    assert "grouped_matmul/q4_0 platform=ascend architecture=c220" in source
    assert f"TILE_N={exp_tile_n}, BLOCKS={exp_blocks}" in source
    assert f"SOURCE_IS_3D={is_3d}" in source
    assert "ALIGNED=" not in source
    for token in _GROUPED_Q4_0_FORBIDDEN:
        assert token not in source
    _verify_runtime_imports(ast.parse(source))


def test_ascend_grouped_q4_0_symbolic_tokens_int64_indices_and_mixed_out_dtype(tmp_path):
    sym_t = ir.DimVar("tokens", lower_bound=1, upper_bound=64)
    module = _grouped_q4_0_module(
        16, 512, 2048, 8, sym_t, dtype="bfloat16", out_dtype="float32", idx_dtype="int64",
    )
    compiled, source = _compile_and_render(tmp_path, module, topology="ascend-910c-24aic")
    assert [sel.candidate_id for sel in compiled.selections] == ["tir.grouped_matmul.ascend_q4_0"]
    program, = compiled.metadata["kernel_program_partition"]
    assert tuple(program["grid"]) == (48, 1, 1)
    assert "OUT_DTYPE=tl.float32" in source
    for token in _GROUPED_Q4_0_FORBIDDEN:
        assert token not in source


def test_ascend_grouped_q4_0_does_not_leak_to_non_ascend_targets(tmp_path):
    module = _grouped_q4_0_module(8, 512, 2048, 4, 1, dtype="bfloat16")
    compiled, source = _compile_and_render(tmp_path, module, target="nvidia-sm120")
    assert [sel.candidate_id for sel in compiled.selections] == ["tir.grouped_matmul.portable"]
    assert "grouped_q4_0_kernel" not in source


@pytest.mark.parametrize(
    ("encoding", "native_encoding", "width", "k"),
    [
        ("q8_0", "Q8_0", 64, 256),
        ("iq4_xs", "IQ4_XS", 64, 256),
        ("q4_0", "Q4_0X8", 64, 256),
        ("q4_k", "Q4_K", 64, 256),
        ("q4_0", "Q4_0", 3, 64),
        ("q4_0", "Q4_0", 16, 32),
        ("q4_0", "Q4_0", 137, 96),
        ("q4_0", "Q4_0", 137, 160),
    ],
)
def test_ascend_grouped_q4_0_falls_back_cleanly_for_unsupported_variants(
    tmp_path, encoding, native_encoding, width, k,
):
    module = _grouped_q4_0_module(
        4, width, k, 2, 1, encoding=encoding, native_encoding=native_encoding,
    )
    compiled, _ = _compile_and_render(tmp_path, module)
    assert [sel.candidate_id for sel in compiled.selections] == ["tir.grouped_matmul.portable"]


def test_ascend_grouped_q4_0_falls_back_on_zero_or_unbounded_tokens_and_strided_weights():
    from flagmega.errors import IRSchemaError

    strided_mod = _grouped_q4_0_module(4, 64, 128, 2, 1, weight_layout=ir.TensorLayout(order=(0, 2, 1)))
    proposed = Compiler(CompileOptions(target="ascend-910")).compile(strided_mod, stop_after="fuse-regions").module
    assert [pt.default_candidate for pt in proposed.selection_points] == ["tir.grouped_matmul.portable"]

    for mod in (
        _grouped_q4_0_module(4, 64, 128, 2, 0),
        _grouped_q4_0_module(4, 64, 128, 2, ir.DimVar("tokens", lower_bound=1)),
    ):
        # Selector rejects without ScheduleProblem ValueError; TaskLaunchRecipe rejects non-positive/unbounded work.
        with pytest.raises(IRSchemaError):
            Compiler(CompileOptions(target="ascend-910")).compile(mod, stop_after="fuse-regions")


def test_ascend_grouped_q4_0_native_call_recipe_bundler_and_co_render_with_moe_jinja():
    registry = TritonTemplateRegistry()
    q4_call = {
        "family": "grouped_matmul",
        "variant": "q4_0",
        "symbol": "k_grouped_q4_0",
        "signature": "x, w, ids, out",
        "source_ptr": "x",
        "weight_ptr": "w",
        "indices_ptr": "ids",
        "output_ptr": "out",
        "tokens": "1",
        "experts": 8,
        "routes": 2,
        "width": 64,
        "k": 128,
        "tile_n": 16,
        "blocks": 4,
        "num_stages": 1,
        "source_is_3d": False,
        "source_tok_stride": 128,
        "source_route_stride": 0,
        "idx_tok_stride": 2,
        "idx_route_stride": 1,
        "out_tok_stride": 128,
        "out_route_stride": 64,
        "output_dtype": "tl.float32",
    }
    combine_call = {
        "family": "moe_combine",
        "variant": "portable",
        "symbol": "k_moe_combine",
        "signature": "v, w, o",
        "routes": 2,
        "width": 64,
        "tile": 32,
        "tiles": 2,
        "value_ptr": "v + _fm_col",
        "weights": "w + _fm_route",
        "output": "o + _fm_col",
    }
    ctx = {
        "render_calls": (q4_call, combine_call),
        "mesh_axes": (1,),
        "mesh_size": 1,
        "tasks_per_owner": 1,
        "launch_pdl": False,
    }
    rendered_q4 = registry.render_kernel(KernelTemplateSpec("grouped_matmul", "q4_0", "ascend", "c220"), ctx)
    # Co-rendering moe.py.jinja with grouped_matmul/q4_0 present must not collide or raise UndefinedError.
    rendered_combine = registry.render_kernel(KernelTemplateSpec("moe_combine", "portable", "ascend", "c220"), ctx)
    assert "k_grouped_q4_0" not in rendered_combine.source
    assert "def k_moe_combine" in rendered_combine.source
    bundled = bundle_triton_kernel_imports("import triton\nimport triton.language as tl\n" + rendered_q4.source)
    _verify_runtime_imports(ast.parse(bundled))
    for token in _GROUPED_Q4_0_FORBIDDEN:
        assert token not in bundled
    assert "tl.pointer_type(" not in bundled
    step_src = bundled.split("def _q4_0_block_step", 1)[1].split("def grouped_q4_0_kernel", 1)[0]
    assert "mask=" not in step_src


@pytest.mark.parametrize(
    ("width", "k", "tokens", "is_3d", "dtype_name", "out_dtype_name", "idx_dtype", "tile_n", "blocks"),
    [
        (64, 128, 1, False, "float32", "float32", "int32", 16, 4),
        (64, 128, 4, True, "float32", "float32", "int64", 16, 4),
        (37, 192, 3, False, "bfloat16", "float32", "int32", 16, 2),
        (19, 384, 2, True, "float16", "float16", "int32", 16, 4),
        (137, 256, 2, False, "float32", "float32", "int32", 16, 4),
        (137, 192, 2, False, "float32", "float32", "int32", 16, 2),
        (512, 2048, 1, False, "float32", "float32", "int32", 16, 8),
        (2048, 512, 1, True, "float32", "float32", "int32", 32, 4),
    ],
)
def test_ascend_grouped_q4_0_math_matches_torch_evaluator(
    width, k, tokens, is_3d, dtype_name, out_dtype_name, idx_dtype, tile_n, blocks,
):
    torch = pytest.importorskip("torch")
    experts, routes = 6, 3
    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    idx_map = {"int32": torch.int32, "int64": torch.int64}
    torch_dtype = dtype_map[dtype_name]
    out_torch_dtype = dtype_map[out_dtype_name]
    rng = torch.Generator().manual_seed(2026 + width + k + int(is_3d))

    k_blocks = k // 32
    raw = torch.randint(0, 256, (experts, width, k_blocks, 18), dtype=torch.uint8, generator=rng)
    scales = ((torch.rand((experts, width, k_blocks), generator=rng) - 0.5) / math.sqrt(k)).to(torch.float16)
    raw[..., :2] = scales.unsqueeze(-1).view(torch.uint8)
    w_raw = raw.flatten(-2).contiguous()

    x_shape = (tokens, routes, k) if is_3d else (tokens, k)
    x = (torch.randn(x_shape, generator=rng) * 0.5).to(torch_dtype)
    ids = torch.randint(0, experts, (tokens, routes), dtype=idx_map[idx_dtype], generator=rng)

    module = _grouped_q4_0_module(
        experts, width, k, routes, tokens,
        source_is_3d=is_3d, dtype=dtype_name, out_dtype=out_dtype_name, idx_dtype=idx_dtype,
    )
    ref, = TorchEvaluator({}).run(module, {"x": x, "w_raw": w_raw, "ids": ids})
    sim = _simulate_grouped_q4_0_kernel(
        x, w_raw, ids, width=width, k=k, tile_n=tile_n, blocks=blocks, out_dtype=out_torch_dtype,
    )
    tol = 1e-4 if out_dtype_name == "float32" else (2e-2 if out_dtype_name == "bfloat16" else 5e-3)
    torch.testing.assert_close(sim, ref, atol=tol, rtol=tol)


def test_ascend_grouped_q4_0_oob_expert_index_clamps_and_zeros_output():
    torch = pytest.importorskip("torch")
    experts, width, k, tokens = 4, 19, 64, 1
    raw = torch.randint(0, 256, (experts, width, k // 32, 18), dtype=torch.uint8)
    raw[..., :2] = torch.ones((experts, width, k // 32, 1), dtype=torch.float16).view(torch.uint8)
    w_raw = raw.flatten(-2).contiguous()
    x = torch.ones((tokens, k), dtype=torch.float32)
    ids = torch.tensor([[-1, experts + 5]], dtype=torch.int32)
    out = _simulate_grouped_q4_0_kernel(
        x, w_raw, ids, width=width, k=k, tile_n=16, blocks=2, out_dtype=torch.float32,
    )
    assert torch.count_nonzero(out) == 0


@pytest.mark.full_model
def test_ascend_qwen4_mixed_k32_selects_grouped_q4_0(tmp_path):
    from flagmega.cli import main
    from flagmega.compiler.core.importer.tests.test_qwen4_gguf import build_split_checkpoint

    shards, _, _ = build_split_checkpoint(tmp_path, mixed_k32=True, finite_weights=True)
    artifact = tmp_path / "artifact"
    assert main([
        "compile", "--model", str(shards[0]), "--full-model", "--target", "ascend-910",
        "--emit-executable", "--no-rdata-cache", "--output", str(artifact), "--json",
    ]) == 0
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0
    source = read_program_sources(artifact)
    ast.parse(source)
    for token in _ASCEND_FORBIDDEN:
        assert token not in source
    manifest = json.loads((artifact / "artifact.json").read_text())
    matched = []
    for kernel in manifest["codegen"]["kernels"]:
        text = (artifact / "program_sources" / f"{kernel['entry_symbol']}.py").read_text()
        if "grouped_q4_0_kernel" in text:
            assert "ALIGNED=" not in text
            for token in _GROUPED_Q4_0_FORBIDDEN:
                assert token not in text
            matched.append(kernel["symbol"])
    assert len(matched) == 4
