# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend c220 BF16/FP16 multi-core split-N GEMV and ordinary dense decode."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from flagmega import ir
from flagmega.artifacts import write_artifact
from flagmega.compiler import CompileOptions, Compiler
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.compiler.core.importer import MemoryCheckpoint, TensorInfo
from flagmega.compiler.core.importer.blocks.attention import apply_rotary
from flagmega.compiler.core.selection import apply_plan, override_plan
from flagmega.compiler.models.qwen3 import import_qwen3_model
from flagmega.compiler.targets import Ascend910Target, get_target
from flagmega.ir.ops.tests.primitive_helpers import primitive_module
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from tests.compiler_host import compiler_for_target
from tests.integration.qwen3.helpers import config as qwen3_base_config

_FORBIDDEN_ASCEND_TOKENS = (
    "tl.uint16",
    "tl.uint32",
    "tl.uint64",
    "tl.float64",
    "tl.div_rn",
    "libdevice",
    "tle.gpu",
    "inline_asm_elementwise",
    "tl.extra",
)
_ASCEND_BF16_FP16_TILE_CONFIGS = (
    (4, 256),
    (4, 512),
    (8, 256),
    (8, 512),
    (16, 256),
)


def _matmul(
    n: int,
    k: int,
    *,
    dtype: str = "bfloat16",
    output_dtype: str | None = None,
    transpose_b: bool = True,
    m: int = 1,
    round_product: bool = False,
):
    weight_shape = (n, k) if transpose_b else (k, n)
    attrs = {"transpose_b": transpose_b}
    if round_product:
        attrs["round_product"] = True
    else:
        attrs["output_data_type"] = output_dtype or dtype
    graph = primitive_module(
        ir.get_definition("math.matmul"),
        (ir.tensor_type(dtype, (m, k)), ir.tensor_type(dtype, weight_shape)),
        **attrs,
    )
    return replace(graph, stage="rewrite-graph")


def _simulate_split_n_gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    tile_n: int,
    block_k: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Reference simulation of split_n_gemv.py.jinja accumulation & tail masking."""
    n, k = w.shape
    out = torch.empty((1, n), dtype=out_dtype)
    for base_n in range(0, n, tile_n):
        end_n = min(base_n + tile_n, n)
        rows = end_n - base_n
        acc = torch.zeros((rows, block_k), dtype=torch.float32)
        for base_k in range(0, k, block_k):
            end_k = min(base_k + block_k, k)
            cols = end_k - base_k
            xv = x[0, base_k:end_k].to(torch.float32)
            wv = w[base_n:end_n, base_k:end_k].to(torch.float32)
            acc[:, :cols] = acc[:, :cols] + wv * xv[None, :]
        out[0, base_n:end_n] = acc.sum(dim=1).to(out_dtype)
    return out


def _dense_decode_graph(dtype: ir.DType, width: int = 2048):
    dim, vocab = 64, 4096
    heads = width // dim
    state_config = PagedAttentionStateConfig(1, 2, dim, block_size=64, num_blocks=8, cache_dtype=dtype)
    layout = ("seq", "head", "dim")

    class Decode(ir.Module):
        def forward(self):
            params = []

            def tensor(name, shape):
                val = self.input(name, ir.tensor_type(dtype, shape), id=name)
                params.append(val)
                return val

            value = tensor("value", (1, width))
            state = self.input("state", state_config.ref_type, id="state")
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            norm = ir.F.nn.rms_norm(value, tensor("norm_weight", (width,)), epsilon=1e-5, weight_bias=0.0)
            weights = tuple(tensor(f"{role}_weight", (count * dim, width))
                            for role, count in zip("qkv", (heads, 2, 2), strict=True))
            q, k, v = (ir.F.math.matmul(norm, w, transpose_b=True, name=f"{r}_proj")
                       for r, w in zip("qkv", weights, strict=True))
            q, k, v = tuple(ir.F.tensors.reshape(t, (1, c, dim))
                            for t, c in zip((q, k, v), (heads, 2, 2), strict=True))
            cos, sin = tensor("cos", (1, 1, dim)), tensor("sin", (1, 1, dim))
            q, k = (apply_rotary(t, cos, sin) for t in (q, k))
            s1 = ir.F.nn.update_paged_attention_kv_cache(
                k, state, layer, ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), False),
                layout=layout, cache_kind="key",
            )
            s2 = ir.F.nn.update_paged_attention_kv_cache(
                v, s1, layer, ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), True),
                layout=layout, cache_kind="value",
            )
            attn = ir.F.nn.paged_attention(q, s2, layer, layout=layout, scale=dim**-0.5, hidden_size=width)
            out = ir.F.math.matmul(
                ir.F.tensors.reshape(attn, (1, width)), tensor("o_weight", (width, width)),
                transpose_b=True, name="o_proj",
            )
            res = ir.F.math.add(out, value)
            norm2 = ir.F.nn.rms_norm(res, tensor("post_norm", (width,)), epsilon=1e-5, weight_bias=0.0)
            gate = ir.F.math.matmul(norm2, tensor("gate_w", (width * 2, width)), transpose_b=True, name="gate_proj")
            up = ir.F.math.matmul(norm2, tensor("up_w", (width * 2, width)), transpose_b=True, name="up_proj")
            down = ir.F.math.matmul(
                ir.F.math.mul(ir.F.math.silu(gate), up), tensor("down_w", (width, width * 2)),
                transpose_b=True, name="down_proj",
            )
            logits = ir.F.math.matmul(
                down, tensor("lm_w", (vocab, width)),
                transpose_b=True, output_data_type=ir.DType.FLOAT32, name="logits",
            )
            tok = ir.F.nn.greedy_sample(logits, name="token")
            self.function("main", (state, *params), (logits, tok, s2))

    return Decode(
        dialect="high_level", stage="imported", entry="main",
        metadata={"scope": "text-decoder", "hidden_size": width, "tokens_per_call": 1},
    ).build()


def _qwen3_1_7b_meta_checkpoint(num_layers: int = 2) -> MemoryCheckpoint:
    hidden, inter, nh, nkv, hd, vocab = 2048, 6144, 16, 8, 128, 151936
    q_sz, kv_sz = nh * hd, nkv * hd
    cfg = {
        **qwen3_base_config(),
        "vocab_size": vocab, "num_hidden_layers": num_layers,
        "hidden_size": hidden, "intermediate_size": inter,
        "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": hd,
    }
    specs = {"model.embed_tokens.weight": (vocab, hidden), "model.norm.weight": (hidden,)}
    for layer in range(num_layers):
        prefix = f"model.layers.{layer}."
        specs.update({
            prefix + "input_layernorm.weight": (hidden,),
            prefix + "self_attn.q_proj.weight": (q_sz, hidden),
            prefix + "self_attn.k_proj.weight": (kv_sz, hidden),
            prefix + "self_attn.v_proj.weight": (kv_sz, hidden),
            prefix + "self_attn.q_norm.weight": (hd,),
            prefix + "self_attn.k_norm.weight": (hd,),
            prefix + "self_attn.o_proj.weight": (hidden, q_sz),
            prefix + "post_attention_layernorm.weight": (hidden,),
            prefix + "mlp.gate_proj.weight": (inter, hidden),
            prefix + "mlp.up_proj.weight": (inter, hidden),
            prefix + "mlp.down_proj.weight": (hidden, inter),
        })
    infos = {k: TensorInfo(k, ir.DType.BFLOAT16, s, "qwen3-1.7b.safetensors") for k, s in specs.items()}
    return MemoryCheckpoint(cfg, infos, {})


@pytest.mark.parametrize("dtype", ("bfloat16", "float16"))
@pytest.mark.parametrize("out_fp32", (False, True))
def test_ascend_bf16_fp16_split_n_candidates_and_ub_safe_tiles(tmp_path, dtype, out_fp32):
    compiler = Compiler(CompileOptions(target="ascend-910"))
    out_dtype = "float32" if out_fp32 else dtype
    proposed = compiler.compile(
        _matmul(256, 2048, dtype=dtype, output_dtype=out_dtype),
        stop_after="fuse-regions",
    ).module
    point, = proposed.selection_points
    expected_ids = {
        f"tir.dense_matmul.split_n_gemv_{dtype}_tn{tile}_bk{block}_w4"
        for tile, block in _ASCEND_BF16_FP16_TILE_CONFIGS
    }
    assert {candidate.id for candidate in point.candidates} == expected_ids
    # (16, 512) exceeds 192 KiB UB under 2x buffering and must not be exposed.
    assert f"tir.dense_matmul.split_n_gemv_{dtype}_tn16_bk512_w4" not in expected_ids
    assert {candidate.parameters["compute_num_warps"] for candidate in point.candidates} == {4}
    assert point.default_candidate == f"tir.dense_matmul.split_n_gemv_{dtype}_tn8_bk512_w4"

    module = compiler.compile(proposed).module
    program, = module.metadata["kernel_program_partition"]
    assert program["program_kind"] == "ordinary"
    assert program["execution_mesh"]["kind"] == "dynamic"
    assert program["grid"] == (32, 1, 1)
    assert program["launch_recipe"]["work_size"] == 256
    pkg = render_triton_package(module, tmp_path / "pkg")
    assert all(not kernel["requires_grid_wide_sync"] for kernel in pkg["kernels"])


@pytest.mark.parametrize("dtype", ("bfloat16", "float16"))
@pytest.mark.parametrize("out_fp32", (False, True))
@pytest.mark.parametrize(("tile", "block"), _ASCEND_BF16_FP16_TILE_CONFIGS)
def test_ascend_bf16_fp16_split_n_renders_casts_and_tails(tmp_path, dtype, out_fp32, tile, block):
    n, k = 23, 263
    out_dtype = "float32" if out_fp32 else dtype
    compiler = Compiler(CompileOptions(target="ascend-910"))
    proposed = compiler.compile(
        _matmul(n, k, dtype=dtype, output_dtype=out_dtype),
        stop_after="fuse-regions",
    ).module
    point, = proposed.selection_points
    candidate = f"tir.dense_matmul.split_n_gemv_{dtype}_tn{tile}_bk{block}_w4"
    module = compiler.compile(apply_plan(proposed, override_plan(proposed, [(point.id, candidate)]))).module
    program, = module.metadata["kernel_program_partition"]
    assert program["grid"] == ((n + tile - 1) // tile, 1, 1)

    artifact = write_artifact(module, tmp_path / "artifact", target="ascend-910", emit_executable=True)
    source = read_program_sources(artifact)
    compile(source, "generated_kernels.py", "exec")
    assert "dense_matmul/split_n_gemv platform=ascend architecture=c220" in source
    assert source.count("other=0.0).to(tl.float32)") == 2
    assert f"_fm_acc = tl.full(({tile}, {block}), 0.0, tl.float32)" in source
    assert "tl.fma(_fm_w, _fm_x[None, :], _fm_acc)" in source
    assert ".to(tl.int64)" not in source
    assert "((_fm_n[:, None])) * 263 + ((_fm_k[None, :])) * 1" in source
    if out_fp32:
        assert f"_fm_result.to(tl.{dtype})" not in source
    else:
        assert f"_fm_result.to(tl.{dtype})" in source
    if block == 256:
        assert "for _fm_block in tl.range(0, 2):" in source
    else:
        assert "for _fm_block" not in source
    for token in _FORBIDDEN_ASCEND_TOKENS:
        assert token not in source


@pytest.mark.parametrize(
    ("dtype", "out_dtype", "n", "k", "tile_n", "block_k"),
    (
        ("bfloat16", "bfloat16", 23, 263, 8, 256),
        ("bfloat16", "bfloat16", 23, 263, 4, 512),
        ("bfloat16", "float32", 257, 523, 8, 512),
        ("float16", "float16", 23, 263, 16, 256),
        ("float16", "float32", 257, 523, 8, 512),
    ),
)
def test_ascend_bf16_fp16_split_n_matches_torch_evaluator(dtype, out_dtype, n, k, tile_n, block_k):
    torch_in = getattr(torch, dtype)
    torch_out = getattr(torch, out_dtype)
    gen = torch.Generator().manual_seed(42)
    x = (torch.randn((1, k), generator=gen) * 0.25).to(torch_in)
    w = (torch.randn((n, k), generator=gen) * 0.25).to(torch_in)

    graph = _matmul(n, k, dtype=dtype, output_dtype=out_dtype)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    expected, = evaluator.run(graph, {"lhs": x, "rhs": w})
    actual = _simulate_split_n_gemv(x, w, tile_n=tile_n, block_k=block_k, out_dtype=torch_out)

    assert actual.dtype == expected.dtype == torch_out
    tol = 1e-4 if out_dtype == "float32" else (2e-2 if out_dtype == "bfloat16" else 1e-2)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=tol, atol=tol)


def test_ascend_split_n_scalar_int64_rebase_for_large_weights(tmp_path):
    compiler = Compiler(CompileOptions(target="ascend-910"))

    # 151936 * 16384 = 2,489,319,424 >= 2^31 -> scalar CTA int64 base rebase, 32-bit vector offsets.
    module = compiler.compile(
        _matmul(151936, 16384, dtype="bfloat16", output_dtype="float32"),
    ).module
    program, = module.metadata["kernel_program_partition"]
    assert program["grid"] == (18992, 1, 1)
    artifact = write_artifact(module, tmp_path / "large", target="ascend-910", emit_executable=True)
    source = read_program_sources(artifact)
    compile(source, "generated_kernels.py", "exec")
    assert "_fm_w_ptr = n1 + _fm_base_n.to(tl.int64) * (16384)" in source
    assert "(_fm_tile_n[:, None]) * 16384 + ((_fm_k[None, :])) * 1" in source
    assert "_fm_n = (_fm_base_n + tl.arange(" not in source

    # Worst-case max grid + wide offset: N = 1048560 (65535 * 16), K = 2049 -> tile_n=16, block_k=256 + scalar rebase.
    worst = compiler.compile(_matmul(1048560, 2049, dtype="bfloat16", output_dtype="float32")).module
    assert worst.metadata["kernel_program_partition"][0]["grid"] == (65535, 1, 1)
    worst_art = write_artifact(worst, tmp_path / "worst", target="ascend-910", emit_executable=True)
    worst_src = read_program_sources(worst_art)
    compile(worst_src, "generated_kernels.py", "exec")
    assert "_fm_w_ptr = n1 + _fm_base_n.to(tl.int64) * (2049)" in worst_src
    assert "_fm_acc = tl.full((16, 256), 0.0, tl.float32)" in worst_src


@pytest.mark.parametrize(
    ("n", "k", "expected_tiles", "expected_grid"),
    (
        (4, 64, {4}, (1, 1, 1)),
        (5, 256, {4}, (2, 1, 1)),
        (262140, 256, {4, 8, 16}, (32768, 1, 1)),
        (262141, 256, {8, 16}, (32768, 1, 1)),
        (524280, 256, {8, 16}, (65535, 1, 1)),
        (524281, 256, {16}, (32768, 1, 1)),
        (1048560, 256, {16}, (65535, 1, 1)),
    ),
)
def test_ascend_split_n_exact_boundaries(n, k, expected_tiles, expected_grid):
    compiler = Compiler(CompileOptions(target="ascend-910"))
    proposed = compiler.compile(_matmul(n, k, dtype="bfloat16"), stop_after="fuse-regions").module
    point, = proposed.selection_points
    assert {c.parameters["tile_n"] for c in point.candidates} == expected_tiles
    done = compiler.compile(proposed).module
    assert done.metadata["kernel_program_partition"][0]["grid"] == expected_grid


def test_ascend_split_n_over_max_grid_falls_back_cleanly():
    compiler = Compiler(CompileOptions(target="ascend-910"))
    over = compiler.compile(_matmul(1048561, 256, dtype="bfloat16")).module
    assert over.metadata["kernel_program_partition"][0]["grid"] == (1, 1, 1)
    assert any(s.candidate_id == "tir.dense_matmul.scalar_gemv" for s in over.selections)


@pytest.mark.parametrize(
    "kwargs",
    (
        {"n": 3, "k": 256},
        {"n": 256, "k": 63},
        {"n": 256, "k": 256, "m": 4},
        {"n": 256, "k": 256, "transpose_b": False},
        {"n": 256, "k": 256, "round_product": True},
    ),
)
def test_ascend_bf16_split_n_skips_ineligible_shapes(kwargs):
    compiler = Compiler(CompileOptions(target="ascend-910"))
    module = compiler.compile(_matmul(dtype="bfloat16", **kwargs)).module
    assert all("split_n_gemv" not in s.candidate_id for s in module.selections)


def test_ascend_symbolic_row_does_not_crash_on_split_n():
    tok = ir.DimVar("tokens", lower_bound=1, upper_bound=1)
    builder = ir.IRBuilder(dialect="high_level", stage="imported", metadata={"tokens_per_call": 1})
    lhs = builder.var("lhs", ir.tensor_type("bfloat16", (tok, 256)), id="lhs")
    rhs = builder.var("rhs", ir.tensor_type("bfloat16", (256, 256)), id="rhs")
    out = builder.call("math.matmul", (lhs, rhs), ir.tensor_type("bfloat16", (tok, 256)),
                       id="output", attrs={"transpose_a": False, "transpose_b": True})
    builder.function("main", (lhs, rhs), (out,))
    module = Compiler(CompileOptions(target="ascend-910")).compile(builder.build(entry="main")).module
    assert all("split_n_gemv" not in s.candidate_id for s in module.selections)


@pytest.mark.parametrize("topology", ("ascend-910c-24aic", "ascend-910b-20aic"))
def test_ascend_qwen3_1_7b_bf16_decode_unlocks_ordinary_multicore_split_n(tmp_path, topology):
    ckpt = _qwen3_1_7b_meta_checkpoint(num_layers=2)
    source = import_qwen3_model(ckpt, num_tokens=1)
    target = Ascend910Target(topology=topology)
    module = compiler_for_target(target).compile(source).module
    ir.verify_module(module)

    assert module.metadata.get("single_gpu_ordinary_decode") is True
    matmul_selections = {
        s.point_id: s.candidate_id
        for s in module.selections
        if "dense_matmul" in s.candidate_id
    }
    assert len(matmul_selections) == 8
    assert set(matmul_selections.values()) == {"tir.dense_matmul.split_n_gemv_bfloat16_tn8_bk512_w4"}

    pkg = render_triton_package(module, tmp_path / topology)
    kernels = pkg["kernels"]
    assert all(not k["requires_grid_wide_sync"] and k["program_kind"] == "ordinary" for k in kernels)
    grids_by_call = {call: tuple(k["grid"]) for k in kernels for call in k["calls"]}
    assert grids_by_call["decode_layer_query_flat"] == (256, 1, 1)
    assert grids_by_call["decode_layer_key_flat"] == (128, 1, 1)
    assert grids_by_call["decode_layer_value_flat"] == (128, 1, 1)
    assert grids_by_call["decode_layer_attention_output"] == (256, 1, 1)
    assert grids_by_call["decode_layer_mlp_down"] == (256, 1, 1)
    assert grids_by_call["lm_head"] == (18992, 1, 1)
    # Gate and up projections (6144 / 8 = 768) in every layer.
    assert sorted(tuple(k["grid"]) for k in kernels if tuple(k["grid"]) == (768, 1, 1)) == [(768, 1, 1)] * 4
    assert all(k["grid"][0] <= 65535 for k in kernels)
    compile(read_program_sources(tmp_path / topology), "generated_kernels.py", "exec")


@pytest.mark.parametrize("dtype", (ir.DType.BFLOAT16, ir.DType.FLOAT16))
def test_ascend_dense_decode_bf16_and_fp16_is_ordinary(tmp_path, dtype):
    source = _dense_decode_graph(dtype, 2048)
    module = compiler_for_target(Ascend910Target()).compile(source).module
    ir.verify_module(module)
    assert module.metadata.get("single_gpu_ordinary_decode") is True
    pkg = render_triton_package(module, tmp_path / dtype.value)
    kernels = pkg["kernels"]
    assert all(not k["requires_grid_wide_sync"] and k["program_kind"] == "ordinary" for k in kernels)
    grids_by_call = {call: tuple(k["grid"]) for k in kernels for call in k["calls"]}
    assert grids_by_call["q_proj"] == (256, 1, 1)
    assert grids_by_call["k_proj"] == (16, 1, 1)
    assert grids_by_call["v_proj"] == (16, 1, 1)
    assert grids_by_call["o_proj"] == (256, 1, 1)
    assert grids_by_call["gate_proj"] == (512, 1, 1)
    assert grids_by_call["up_proj"] == (512, 1, 1)
    assert grids_by_call["down_proj"] == (256, 1, 1)
    assert grids_by_call["logits"] == (512, 1, 1)
    compile(read_program_sources(tmp_path / dtype.value), "generated_kernels.py", "exec")


def test_tsingmicro_and_fp32_ascend_non_interference():
    # TsingMicro keeps ordinary_decode=False and is shielded from single_owner_no_coop.
    tx81 = get_target("tsingmicro-tx81")
    assert not getattr(tx81, "ordinary_decode", False)
    # Ascend FP32 keeps its exact pre-existing ascend_split_n_gemv candidate IDs and default.
    fp32 = Compiler(CompileOptions(target="ascend-910")).compile(
        _matmul(256, 2048, dtype="float32"), stop_after="fuse-regions",
    ).module
    point, = fp32.selection_points
    assert point.default_candidate == "tir.dense_matmul.ascend_split_n_gemv_tn8_bk512"
