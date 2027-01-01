# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression and GPU differential tests for ragged attention, bank_stage_async, tiled_gemm, q6_k_mma, sm120_q8_mma."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from jinja2 import Environment

from flagmega.compiler.core.codegen.triton.templates import TritonTemplateRegistry


def _load_triton_module(tmp_path: Path, name: str, body: str):
    path = tmp_path / f"{name}.py"
    path.write_text("import triton\nimport triton.language as tl\n\n" + body)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _render(template_rel: str, call: dict[str, object], **context) -> str:
    reg = TritonTemplateRegistry()
    env = Environment(
        loader=reg.environment.loader,
        extensions=("jinja2.ext.do",),
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
        autoescape=False,
    )
    env.globals.update(reg.environment.globals)
    env.filters.update(reg.environment.filters)
    return env.get_template(template_rel).render(render_calls=[call], **context)


def test_ragged_paged_attention_non_ragged_uses_base_position_from_slots():
    call = {
        "family": "ragged_paged_attention",
        "variant": "portable",
        "symbol": "_test_rpa",
        "signature": "q_ptr, kv_ptr, offsets_ptr, lengths_ptr, slots_ptr, pages_ptr, out_ptr",
        "query": "q_ptr",
        "query_offset": "token * 256 + head * 64 + dim",
        "cache": "kv_ptr",
        "offsets": "offsets_ptr",
        "lengths": "lengths_ptr",
        "slots": "slots_ptr",
        "pages": "pages_ptr",
        "output": "out_ptr",
        "output_offset": "token * 256 + head * 64 + dim",
        "is_ragged_state": False,
        "sequences": 1,
        "query_heads": 4,
        "heads": 2,
        "width": 64,
        "tile_d": 64,
        "tile_kv": 16,
        "softmax_block": 16,
        "online": False,
        "reverse": False,
        "layer": 0,
        "layers": 1,
        "block": 16,
        "storage_rows": 16,
        "page_width": 4,
        "quantized_cache": False,
        "scale": 0.125,
        "indices": None,
        "index_offset": "",
        "index_width": 0,
    }
    src = _render("kernels/attention/ragged_paged_attention/portable.py.jinja", call)
    assert "base_position = tl.load(slots_ptr).to(tl.int32)" in src
    assert "prefix = base_position + token + 1" in src
    assert "lengths_ptr" not in src.split("def _test_rpa")[1].split("):")[1]
    sparse_call = {**call, "indices": "idx_ptr", "index_offset": "token * 2051 + lane", "index_width": 2051}
    sparse_src = _render("kernels/attention/ragged_paged_attention/portable.py.jinja", sparse_call)
    assert "kv_limit = 2051" in sparse_src
    assert "(position < prefix)" in sparse_src
    assert "for begin in tl.range(0, kv_limit, 16):" in sparse_src

    # The Hopper kernel can fold normalization into the sum for FP32 queries.
    # Lower-precision queries must still round normalized probabilities.
    template = "kernels/attention/ragged_paged_attention/platforms/nvidia/sm90/indexed.py.jinja"
    for query_dtype, loops in (("tl.float32", 1), ("tl.float16", 2)):
        indexed = _render(template, {
            **sparse_call,
            "variant": "indexed",
            "query_dtype": query_dtype,
            "index_offset": "begin + row",
        }, num_warps=4)
        compile(indexed, "<rendered indexed attention>", "exec")
        assert indexed.count("for start in tl.range(0, 2051, 16):") == loops


def test_bank_stage_async_renders_multi_cta_uint32_copy():
    import inspect

    from flagmega.compiler.ops.moe.codegen.triton.kernels.portable.bank_clock_cache import (
        stage_bank_slot,
    )

    call = {
        "family": "bank_stage_async",
        "variant": "portable",
        "symbol": "_test_stage",
        "signature": "cold_ptr, plan_ptr, staging_ptr",
        "cold_base": "cold_ptr",
        "miss_entry": "plan_ptr + _fm_route",
        "stage_base": "staging_ptr",
        "routes": 8,
        "slot_bytes": 1769856,
        "stage_chunks": 32,
        "stage_vec_bytes": 4096,
    }
    src = _render("families/templates/moe.py.jinja", call)
    assert "_stage_bank_slot(" in src
    assert "tl.pointer_type(tl.uint32)" in inspect.getsource(stage_bank_slot.fn)
    assert "_fm_route = _fm_task // 32" in src
    assert "_fm_chunk = _fm_task % 32" in src


def test_sm120_candidate_selection_for_tiled_gemm_q6k_and_q8_mma():
    from flagmega.compiler.ops.matmul.codegen.triton.select import DenseMatmulCandidateProvider
    from flagmega.compiler.ops.matmul.codegen.triton.quantized.select import propose_quantized_matmul
    from flagmega.compiler.core.codegen.triton.families.selection.core import TritonCandidateContext
    from flagmega.ir import (
        Dimension,
        DType,
        Function,
        IRModule,
        Node,
        QuantizedTensorType,
        StorageLayout,
        TensorType,
        quant_encoding,
    )
    from flagmega.compiler.targets import get_target

    target = get_target("nvidia-sm120")
    tokens = Dimension.from_data({"kind": "symbolic", "name": "tokens", "minimum": 17, "maximum": 16384})
    f = lambda v: Dimension.from_data({"kind": "fixed", "value": v})
    rm = StorageLayout("row_major")
    meta = {}

    a = Node(id="a", op="tensors.parameter", inputs=(), type=TensorType(DType.FLOAT32, (tokens, f(2048))), attrs={})
    b = Node(id="b", op="tensors.parameter", inputs=(), type=TensorType(DType.FLOAT32, (f(8192), f(2048))), attrs={})
    mm = Node(
        id="mm", op="math.matmul", inputs=("a", "b"),
        type=TensorType(DType.FLOAT32, (tokens, f(8192))),
        attrs={"transpose_a": False, "transpose_b": True},
    )

    a_hc = Node(id="a_hc", op="tensors.parameter", inputs=(), type=TensorType(DType.FLOAT32, (tokens, f(256))), attrs={})
    codes_hc = Node(id="codes_hc", op="tensors.parameter", inputs=(), type=TensorType(DType.UINT8, (f(8192), f(256))), attrs={})
    scales_hc = Node(id="scales_hc", op="tensors.parameter", inputs=(), type=TensorType(DType.FLOAT16, (f(8192), f(8))), attrs={})
    qw_hc = Node(
        id="qw_hc", op="tensors.quantize", inputs=("codes_hc", "scales_hc"),
        type=QuantizedTensorType(DType.FLOAT32, (f(8192), f(256)), quant_encoding("block_fp8"), rm),
        attrs={"logical_width": 8192, "native_encoding": "block_fp8", "scale_block": (1, 32)},
    )
    mm_hc = Node(
        id="mm_hc", op="math.matmul", inputs=("a_hc", "qw_hc"),
        type=TensorType(DType.FLOAT32, (tokens, f(8192))),
        attrs={"transpose_a": False, "transpose_b": True},
    )

    codes_q6 = Node(id="codes_q6", op="tensors.parameter", inputs=(), type=TensorType(DType.UINT8, (f(9216), f(1680))), attrs={})
    qw_q6 = Node(
        id="qw_q6", op="tensors.quantize", inputs=("codes_q6",),
        type=QuantizedTensorType(DType.FLOAT32, (f(9216), f(2048)), quant_encoding("q6_k"), rm),
        attrs={"logical_width": 9216, "native_encoding": "q6_k"},
    )
    mm_q6 = Node(
        id="mm_q6", op="math.matmul", inputs=("a", "qw_q6"),
        type=TensorType(DType.FLOAT32, (tokens, f(9216))),
        attrs={"transpose_a": False, "transpose_b": True, "activation_quantization": "ggml_q8_1"},
    )

    fn = Function(
        "main",
        ("a", "b", "a_hc", "codes_hc", "scales_hc", "codes_q6"),
        ("mm", "mm_hc", "mm_q6"),
    )
    mod = IRModule(
        dialect="high_level", stage="distributed", entry="main",
        functions=(fn,),
        nodes=(a, b, mm, a_hc, codes_hc, scales_hc, qw_hc, mm_hc, codes_q6, qw_q6, mm_q6),
        metadata=meta,
    )
    ctx = TritonCandidateContext(
        module=mod, target=target, projection_norm_matches={}, projection_logits_matches={},
        norm_consumer_matches={}, reusable_node_ids=frozenset(), cooperative_grid=False,
        implementation_model=target.triton_implementation_model,
    )
    assert DenseMatmulCandidateProvider().propose(mm, ctx).default_candidate == "tir.dense_matmul.sm120_mma"
    assert propose_quantized_matmul(mm_hc, ctx).default_candidate == "tir.quantized_matmul.sm120_q8_mma"
    assert propose_quantized_matmul(mm_q6, ctx).default_candidate == "tir.quantized_matmul.sm120_q6_k_int8_mma"


def _pack_q6_k(rows: int, k: int, seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_blocks = rows * (k // 256)
    codes = rng.integers(0, 64, size=(n_blocks, 256), dtype=np.int32)
    scales = rng.integers(-64, 64, size=(n_blocks, 16), dtype=np.int8)
    d = rng.uniform(0.001, 0.01, size=(n_blocks, 1)).astype(np.float16)

    ql = np.zeros((n_blocks, 128), dtype=np.uint8)
    qh = np.zeros((n_blocks, 64), dtype=np.uint8)
    for lane in range(256):
        half = lane // 128
        quarter = (lane % 128) // 32
        low_off = half * 64 + (quarter % 2) * 32 + (lane % 32)
        high_off = half * 32 + (lane % 32)
        c = codes[:, lane]
        ql[:, low_off] |= ((c & 15) << (4 * (quarter // 2))).astype(np.uint8)
        qh[:, high_off] |= (((c >> 4) & 3) << (2 * quarter)).astype(np.uint8)

    packed = np.concatenate(
        [ql, qh, scales.view(np.uint8), d.view(np.uint8)],
        axis=1,
    ).reshape(rows, -1)
    expected = (
        d.astype(np.float32)
        * np.repeat(scales.astype(np.float32), 16, axis=1)
        * (codes - 32).astype(np.float32)
    ).reshape(rows, k)
    return packed, expected


@pytest.mark.gpu
def test_gpu_tiled_gemm_fp32_and_bf16(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    for dtype, use_ieee, atol in ((torch.float32, True, 1e-3), (torch.bfloat16, False, 5e-2)):
        for n in (1, 64, 260):
            m, k = 38, 256
            call = {
                "family": "dense_matmul",
                "variant": "tiled_gemm",
                "symbol": f"_test_tg_{n}_{'f32' if use_ieee else 'bf16'}",
                "signature": "a_ptr, b_ptr, out_ptr, dim_tokens",
                "width": n,
                "k": k,
                "tile_m": 32,
                "tile_n": 64,
                "tile_k": 32,
                "tiles_n": -(-n // 64),
                "num_stages": 2,
                "tokens": "dim_tokens",
                "transpose_b": True,
                "use_ieee_fp32": use_ieee,
                "compute_dtype": "tl.float32" if use_ieee else "tl.bfloat16",
                "output_dtype": "tl.float32" if use_ieee else "tl.bfloat16",
                "source_ptr": "a_ptr",
                "source_row_stride": k,
                "source_col_stride": 1,
                "weight_ptr": "b_ptr",
                "weight_row_stride": k,
                "weight_col_stride": 1,
                "output_ptr": "out_ptr",
                "output_row_stride": n,
                "output_col_stride": 1,
            }
            src = _render("kernels/matmul/dense_matmul/tiled_gemm.py.jinja", call)
            mod = _load_triton_module(tmp_path, f"tg_{n}_{use_ieee}", src)
            torch.manual_seed(7)
            a = torch.randn((m, k), dtype=dtype, device="cuda") * 0.2
            b = torch.randn((n, k), dtype=dtype, device="cuda") * 0.2
            out = torch.empty((m, n), dtype=dtype, device="cuda")
            grid = ((-(-m // 32)) * (-(-n // 64)),)
            getattr(mod, call["symbol"])[grid](a, b, out, m, num_warps=4)
            ref = torch.matmul(a.float(), b.float().T).to(dtype)
            torch.testing.assert_close(out, ref, rtol=1e-2, atol=atol)


@pytest.mark.gpu
def test_gpu_q6_k_mma_matches_dequant_reference(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    m, n, k = 38, 130, 512
    packed, expected_w = _pack_q6_k(n, k)
    call = {
        "family": "quantized_matmul",
        "variant": "q6_k_mma",
        "symbol": "_test_q6k_mma",
        "signature": "a_ptr, w_ptr, out_ptr, dim_tokens",
        "width": n,
        "k": k,
        "tile_m": 32,
        "tile_n": 64,
        "tile_k": 256,
        "tiles_n": -(-n // 64),
        "num_stages": 1,
        "tokens": "dim_tokens",
        "source_ptr": "a_ptr",
        "source_row_stride": k,
        "weight_ptr": "w_ptr",
        "output_ptr": "out_ptr",
        "output_row_stride": n,
        "output_dtype": "tl.float32",
    }
    src = _render("kernels/matmul/quantized_matmul/q6_k_mma.py.jinja", call)
    mod = _load_triton_module(tmp_path, "q6k_mma_test", src)
    torch.manual_seed(11)
    a = torch.randn((m, k), dtype=torch.float32, device="cuda") * 0.2
    w_packed = torch.from_numpy(packed).cuda()
    out = torch.empty((m, n), dtype=torch.float32, device="cuda")
    grid = ((-(-m // 32)) * (-(-n // 64)),)
    mod._test_q6k_mma[grid](a, w_packed, out, m, num_warps=4)
    w_ref = torch.from_numpy(expected_w).cuda()
    ref = torch.matmul(a.bfloat16().float(), w_ref.bfloat16().float().T)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=5e-2)


@pytest.mark.gpu
def test_gpu_sm120_q8_mma_matches_block_fp8_int8_reference(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    for m, n, k, tm in ((38, 260, 256, 32), (1, 260, 256, 16)):
        call = {
            "family": "quantized_matmul",
            "variant": "sm120_q8_mma",
            "symbol": f"_test_q8_mma_{m}",
            "signature": "a_ptr, w_ptr, s_ptr, out_ptr, dim_tokens",
            "width": n,
            "k": k,
            "tile_m": tm,
            "tile_n": 64,
            "tile_k": 64,
            "tiles_n": -(-n // 64),
            "num_stages": 2,
            "tokens": "dim_tokens",
            "source_ptr": "a_ptr",
            "source_row_stride": k,
            "weight_ptr": "w_ptr",
            "scale_ptr": "s_ptr",
            "output_ptr": "out_ptr",
            "output_row_stride": n,
            "output_dtype": "tl.float32",
        }
        src = _render("kernels/matmul/quantized_matmul/platforms/nvidia/sm120/nvfp4_gemv.py.jinja", call)
        mod = _load_triton_module(tmp_path, f"q8_mma_test_{m}", src)
        torch.manual_seed(17)
        a = torch.randn((m, k), dtype=torch.float32, device="cuda") * 0.2
        q_i8 = torch.randint(-127, 127, (n, k), dtype=torch.int8, device="cuda")
        q_u8 = q_i8.view(torch.uint8)
        scales = (torch.rand((n, k // 32), dtype=torch.float16, device="cuda") * 0.02 + 0.001)
        out = torch.empty((m, n), dtype=torch.float32, device="cuda")
        grid = ((-(-m // tm)) * (-(-n // 64)),)
        getattr(mod, call["symbol"])[grid](a, q_u8, scales, out, m, num_warps=4)
        w_ref = q_i8.float() * scales.float().repeat_interleave(32, dim=1)
        ref = torch.matmul(a.bfloat16().float(), w_ref.bfloat16().float().T)
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=5e-2)


@pytest.mark.gpu
def test_gpu_bank_stage_async_exact_bytes(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    routes = 8
    slot_bytes = 65536 + 128  # multiple of 4, not a multiple of 4096
    call = {
        "family": "bank_stage_async",
        "variant": "portable",
        "quant_helper": (
            "from flagmega.compiler.ops.moe.codegen.triton.kernels.portable.bank_clock_cache "
            "import stage_bank_slot as _stage_bank_slot"
        ),
        "symbol": "_test_stage_gpu",
        "signature": "cold_ptr, plan_ptr, staging_ptr",
        "cold_base": "cold_ptr",
        "miss_entry": "plan_ptr + _fm_route",
        "stage_base": "staging_ptr",
        "routes": routes,
        "slot_bytes": slot_bytes,
        "stage_chunks": 32,
        "stage_vec_bytes": 4096,
    }
    src = _render("families/templates/moe.py.jinja", call)
    mod = _load_triton_module(tmp_path, "stage_gpu_test", src)
    torch.manual_seed(23)
    cold = torch.randint(0, 256, (10 * slot_bytes,), dtype=torch.uint8, device="cuda")
    # Negative = hit (skip), non-negative = cold byte offset
    plan = torch.tensor(
        [-1, 2 * slot_bytes, -1, 5 * slot_bytes, 0, -1, 8 * slot_bytes, 3 * slot_bytes],
        dtype=torch.int64,
        device="cuda",
    )
    staging = torch.full((routes * slot_bytes,), 0xA5, dtype=torch.uint8, device="cuda")
    mod._test_stage_gpu[(routes * 32,)](cold, plan, staging, num_warps=4)
    for r in range(routes):
        off = int(plan[r].item())
        dst_slice = staging[r * slot_bytes : (r + 1) * slot_bytes]
        if off >= 0:
            assert torch.equal(dst_slice, cold[off : off + slot_bytes])
        else:
            assert torch.all(dst_slice == 0xA5)


@pytest.mark.gpu
def test_gpu_ragged_paged_attention_non_ragged_prefix_matches_torch(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    tokens, q_heads, kv_heads, head_dim, block = 6, 4, 2, 64, 16
    scale = head_dim ** -0.5
    call = {
        "family": "ragged_paged_attention",
        "variant": "portable",
        "symbol": "_test_rpa_gpu",
        "signature": "q_ptr, kv_ptr, offsets_ptr, lengths_ptr, slots_ptr, pages_ptr, out_ptr",
        "query": "q_ptr",
        "query_offset": f"token * {q_heads * head_dim} + head * {head_dim} + dim",
        "cache": "kv_ptr",
        "offsets": "offsets_ptr",
        "lengths": "lengths_ptr",
        "slots": "slots_ptr",
        "pages": "pages_ptr",
        "output": "out_ptr",
        "output_offset": f"token * {q_heads * head_dim} + head * {head_dim} + dim",
        "is_ragged_state": False,
        "sequences": 1,
        "query_heads": q_heads,
        "heads": kv_heads,
        "width": head_dim,
        "tile_d": head_dim,
        "tile_kv": 16,
        "softmax_block": 16,
        "online": False,
        "reverse": False,
        "layer": 0,
        "layers": 1,
        "block": block,
        "storage_rows": block,
        "page_width": 4,
        "quantized_cache": False,
        "query_dtype": "tl.float32",
        "scale": scale,
        "indices": None,
        "index_offset": "",
        "index_width": 0,
    }
    src = _render("kernels/attention/ragged_paged_attention/portable.py.jinja", call)
    mod = _load_triton_module(tmp_path, "rpa_non_ragged_gpu", src)
    torch.manual_seed(31)
    q = torch.randn((tokens, q_heads, head_dim), dtype=torch.float32, device="cuda") * 0.25
    # [pages=2, layers=1, kv=2, block=16, kv_heads=2, head_dim=64]
    kv = torch.randn((2, 1, 2, block, kv_heads, head_dim), dtype=torch.float32, device="cuda") * 0.25
    offsets = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
    # Simulate non-advancing layer where seq_lens is STILL 0 while slot_mapping[0] = 0!
    lengths = torch.tensor([0], dtype=torch.int32, device="cuda")
    slots = torch.tensor([0], dtype=torch.int64, device="cuda")
    pages = torch.tensor([[0, 1, 0, 0]], dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)
    mod._test_rpa_gpu[(tokens * q_heads,)](q, kv, offsets, lengths, slots, pages, out, num_warps=4)

    # Exact PyTorch causal attention over positions [0..token]
    k_all = kv[0, 0, 0, :tokens]  # [tokens, kv_heads, head_dim]
    v_all = kv[0, 0, 1, :tokens]
    ref = torch.zeros_like(q)
    for t in range(tokens):
        for h in range(q_heads):
            kvh = h // (q_heads // kv_heads)
            scores = (q[t, h] @ k_all[: t + 1, kvh].T) * scale
            probs = torch.softmax(scores, dim=-1)
            ref[t, h] = probs @ v_all[: t + 1, kvh]
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def _pack_nvfp4_experts(num_experts: int, width: int, k: int, seed: int = 41):
    """Build synthetic planar NVFP4 expert buffers (codes + fp8 scales + f32 gscale) + exact reference."""
    rng = np.random.default_rng(seed)
    e2m1_lut = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    code_bytes = width * (k // 2)
    scale_bytes = width * (k // 16)
    slot_bytes = code_bytes + scale_bytes + 4
    nibbles = rng.integers(0, 16, size=(num_experts, width, k), dtype=np.uint8)
    packed = (nibbles[:, :, 0::2] | (nibbles[:, :, 1::2] << 4)).reshape(num_experts, code_bytes)
    # Use clean positive FP8 E4M3FN byte values (exp 5..9 -> 0.125..4.0)
    scale_u8 = rng.integers(0x28, 0x48, size=(num_experts, width, k // 16), dtype=np.uint8)
    import torch

    scales_f32 = torch.from_numpy(scale_u8).view(torch.float8_e4m3fn).float().numpy()
    gscales = rng.uniform(0.05, 0.2, size=(num_experts,)).astype(np.float32)

    raw = np.zeros((num_experts, slot_bytes), dtype=np.uint8)
    raw[:, :code_bytes] = packed
    raw[:, code_bytes : code_bytes + scale_bytes] = scale_u8.reshape(num_experts, scale_bytes)
    raw[:, code_bytes + scale_bytes :] = gscales.view(np.uint8).reshape(num_experts, 4)

    decoded = e2m1_lut[nibbles] * np.repeat(scales_f32, 16, axis=2) * gscales[:, None, None]
    return raw, decoded, slot_bytes


@pytest.mark.gpu
@pytest.mark.parametrize("variant", ["nvfp4_mma", "nvfp4_gemv"])
@pytest.mark.parametrize("source_is_3d", [False, True])
@pytest.mark.nvidia
def test_gpu_grouped_matmul_nvfp4_variants(tmp_path, variant, source_is_3d):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    num_experts, routes, width, k = 16, 4, 128, 256
    # Use 80 tokens for nvfp4_mma so hot expert > 64 pairs exercises multi-batch flush!
    tokens = 80 if variant == "nvfp4_mma" else 4
    raw_np, decoded_np, slot_bytes = _pack_nvfp4_experts(num_experts, width, k)

    # Split experts: even -> resident, odd -> cold (and token 0's cold routes -> staging)
    resident = torch.from_numpy(raw_np.reshape(-1)).cuda()
    cold = resident.clone()
    staging = torch.zeros((routes * slot_bytes,), dtype=torch.uint8, device="cuda")

    rng = np.random.default_rng(99)
    indices_np = rng.integers(0, num_experts, size=(tokens, routes), dtype=np.int32)
    # Force expert 0 to appear > 64 times so multi-batch flush is guaranteed!
    if variant == "nvfp4_mma":
        indices_np[:70, 0] = 0
        indices_np[0, 1] = 3  # cold expert staged for token 0 AND reused by other tokens
        indices_np[1:15, 1] = 3
    else:
        indices_np[0, 1] = 3

    slots_np = np.zeros((tokens, routes), dtype=np.int64)
    for t in range(tokens):
        for r in range(routes):
            e = int(indices_np[t, r])
            off = e * slot_bytes
            slots_np[t, r] = off if (e % 2 == 0) else ~off
    for r in range(routes):
        e = int(indices_np[0, r])
        if e % 2 == 1:
            staging[r * slot_bytes : (r + 1) * slot_bytes] = cold[e * slot_bytes : (e + 1) * slot_bytes]

    torch.manual_seed(55)
    if source_is_3d:
        x = torch.randn((tokens, routes, k), dtype=torch.float32, device="cuda") * 0.2
        src_tok_stride, src_route_stride = routes * k, k
    else:
        x = torch.randn((tokens, k), dtype=torch.float32, device="cuda") * 0.2
        src_tok_stride, src_route_stride = k, 0

    indices = torch.from_numpy(indices_np).cuda()
    slots = torch.from_numpy(slots_np).cuda()
    out = torch.empty((tokens, routes, width), dtype=torch.float32, device="cuda")

    tile_n = 64 if variant == "nvfp4_mma" else 8
    tile_k = 64 if variant == "nvfp4_mma" else 256
    call = {
        "family": "grouped_matmul",
        "variant": variant,
        "symbol": f"_test_gm_{variant}_{int(source_is_3d)}",
        "signature": "x_ptr, stage_ptr, slots_ptr, res_ptr, cold_ptr, idx_ptr, out_ptr, dim_tokens",
        "quant_helper": (
            "from flagmega.compiler.ops.moe.codegen.triton.kernels.portable.grouped_nvfp4 "
            "import nvfp4_grouped_mma_tile as _nvfp4_grouped_mma_tile"
            if variant == "nvfp4_mma"
            else "from flagmega.compiler.ops.moe.codegen.triton.kernels.portable.grouped_nvfp4 "
            "import nvfp4_grouped_gemv_tile as _nvfp4_grouped_gemv_tile"
        ),
        "indirect_bank": True,
        "encoding": "nvfp4",
        "output_dtype": "tl.float32",
        "component_offset": 0,
        "slot_bytes": slot_bytes,
        "experts": num_experts,
        "width": width,
        "k": k,
        "routes": routes,
        "route_tile": routes,
        "tokens": "dim_tokens",
        "tile": tile_n,
        "tile_m": 64,
        "tile_n": tile_n,
        "tile_k": tile_k,
        "tiles": -(-width // tile_n),
        "n_groups": -(-width // tile_n),
        "n_tiles_per_cta": 1,
        "num_stages": 2,
        "indices_ptr": "idx_ptr",
        "slots_ptr": "slots_ptr",
        "expert_index": f"idx_ptr + _fm_token * {routes} + _fm_route",
        "resolved_slot": f"slots_ptr + _fm_token * {routes} + _fm_route",
        "resident_base": "res_ptr",
        "stage_base": "stage_ptr",
        "cold_base": "cold_ptr",
        "source_ptr": "x_ptr",
        "output_ptr": "out_ptr",
        "source_is_3d": source_is_3d,
        "source_tok_stride": src_tok_stride,
        "source_route_stride": src_route_stride,
        "output_tok_stride": routes * width,
        "output_route_stride": width,
    }
    tpl = "kernels/moe/grouped_matmul/nvfp4_mma.py.jinja" if variant == "nvfp4_mma" else "families/templates/moe.py.jinja"
    src = _render(tpl, call)
    mod = _load_triton_module(tmp_path, f"gm_{variant}_{int(source_is_3d)}", src)
    grid = (
        (num_experts * (-(-width // tile_n)),)
        if variant == "nvfp4_mma"
        else (tokens * routes * (-(-width // tile_n)),)
    )
    getattr(mod, call["symbol"])[grid](x, staging, slots, resident, cold, indices, out, tokens, num_warps=4)

    w_ref = torch.from_numpy(decoded_np).cuda()
    ref = torch.empty_like(out)
    for t in range(tokens):
        for r in range(routes):
            e = int(indices_np[t, r])
            xv = x[t, r] if source_is_3d else x[t]
            ref[t, r] = xv @ w_ref[e].T
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=5e-2)


@pytest.mark.gpu
def test_gpu_gdn_chunked_wy_matches_sequential_reference(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    tokens, heads, key_heads, dk, dv = 75, 4, 2, 128, 128
    qkv_stride = 2 * key_heads * dk + heads * dv
    call = {
        "family": "gated_delta_net",
        "variant": "chunked_wy",
        "symbol": "_test_gdn_wy",
        "signature": (
            "qkv_ptr, z_ptr, b_ptr, a_ptr, alog_ptr, bias_ptr, nw_ptr, s_in_ptr, s_out_ptr, out_ptr, dim_tokens"
        ),
        "qkv": "qkv_ptr",
        "z": "z_ptr",
        "b_weight": "b_ptr",
        "a_weight": "a_ptr",
        "a_log": "alog_ptr",
        "dt_bias": "bias_ptr",
        "norm_weight": "nw_ptr",
        "state": "s_in_ptr",
        "state_out": "s_out_ptr",
        "output": "out_ptr",
        "ragged": False,
        "kda": False,
        "deferred": False,
        "tokens": "dim_tokens",
        "heads": heads,
        "key_heads": key_heads,
        "dk": dk,
        "dv": dv,
        "tile_k": dk,
        "tile_v": 32,
        "full_tile_v": dv,
        "v_chunks": 4,
        "chunk_size": 32,
        "qkv_stride": qkv_stride,
        "qkv_dtype": "tl.float32",
        "gate_dtype": "tl.float32",
        "output_dtype": "tl.float32",
        "tiled": False,
        "add_epsilon": True,
        "round_qk": False,
        "round_beta": False,
        "round_core": False,
        "sigmoid_gate": False,
        "epsilon": "1e-6",
        "qk_epsilon": "1e-6",
    }
    src = _render("kernels/recurrent/gated_delta_net/portable.py.jinja", call)
    mod = _load_triton_module(tmp_path, "gdn_chunked_wy_test", src)

    torch.manual_seed(77)
    qkv = torch.randn((tokens, qkv_stride), dtype=torch.float32, device="cuda") * 0.3
    z = torch.randn((tokens, heads, dv), dtype=torch.float32, device="cuda") * 0.5
    b_w = torch.randn((tokens, heads), dtype=torch.float32, device="cuda") * 0.5
    a_w = torch.randn((tokens, heads), dtype=torch.float32, device="cuda") * 0.5 - 1.0
    a_log = torch.randn((heads,), dtype=torch.float32, device="cuda") * 0.2 - 1.5
    dt_bias = torch.randn((heads,), dtype=torch.float32, device="cuda") * 0.2 - 0.5
    norm_w = torch.randn((dv,), dtype=torch.float32, device="cuda") * 0.2 + 1.0
    s_in = torch.randn((1, heads, dv, dk), dtype=torch.float32, device="cuda") * 0.1
    s_out = torch.empty_like(s_in)
    out = torch.empty((tokens, heads, dv), dtype=torch.float32, device="cuda")

    mod._test_gdn_wy[(heads,)](qkv, z, b_w, a_w, a_log, dt_bias, norm_w, s_in, s_out, out, tokens, num_warps=8)

    # Exact sequential reference
    ref_s = s_in[0].clone()
    ref_out = torch.empty_like(out)
    scale = dk ** -0.5
    for h in range(heads):
        kh = h // (heads // key_heads)
        rate = -torch.exp(a_log[h])
        bias = dt_bias[h]
        st = ref_s[h]
        for t in range(tokens):
            qv = qkv[t, kh * dk : (kh + 1) * dk]
            kv = qkv[t, (key_heads + kh) * dk : (key_heads + kh + 1) * dk]
            vv = qkv[t, 2 * key_heads * dk + h * dv : 2 * key_heads * dk + (h + 1) * dv]
            qv = qv * torch.rsqrt((qv * qv).sum() + 1e-6)
            kv = kv * torch.rsqrt((kv * kv).sum() + 1e-6)
            beta = torch.sigmoid(b_w[t, h])
            dec = a_w[t, h] + bias
            sp = torch.clamp(dec, min=0.0) + torch.log1p(torch.exp(-torch.abs(dec)))
            mult = torch.exp(rate * sp)
            st = st * mult
            upd = (vv - (st @ kv)) * beta
            st = st + upd[:, None] * kv[None, :]
            ro = st @ (qv * scale)
            ms = (ro * ro).mean()
            zv = z[t, h]
            ref_out[t, h] = ro * torch.rsqrt(ms + 1e-6) * norm_w * (torch.sigmoid(zv) * zv)
        ref_s[h] = st
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(s_out[0], ref_s, rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
def test_gpu_sm120_flash_quantized_int8_sparse_non_ragged(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    tokens, q_heads, kv_heads, head_dim = 40, 4, 2, 128
    block, storage_rows, index_width = 32, 33, 64
    scale = head_dim ** -0.5
    call = {
        "family": "ragged_paged_attention",
        "variant": "sm120_flash",
        "symbol": "_test_flash_qsa_gpu",
        "signature": "q_ptr, kv_ptr, offsets_ptr, lengths_ptr, slots_ptr, pages_ptr, idx_ptr, out_ptr, dim_tokens",
        "query": "q_ptr",
        "cache": "kv_ptr",
        "offsets": "offsets_ptr",
        "lengths": "lengths_ptr",
        "slots": "slots_ptr",
        "pages": "pages_ptr",
        "indices": "idx_ptr",
        "index_width": str(index_width),
        "index_row_stride": index_width,
        "output": "out_ptr",
        "flash_query_offset": f"q_rows[:, None] * {q_heads * head_dim} + head * {head_dim} + dim[None, :]",
        "flash_output_offset": f"q_rows[:, None] * {q_heads * head_dim} + head * {head_dim} + dim[None, :]",
        "is_ragged_state": False,
        "quantized_cache": True,
        "sequences": 1,
        "query_heads": q_heads,
        "heads": kv_heads,
        "width": head_dim,
        "tile_d": head_dim,
        "tile_m": 32,
        "tile_n": 32,
        "num_stages": 2,
        "layer": 0,
        "layers": 1,
        "block": block,
        "storage_rows": storage_rows,
        "page_width": 4,
        "tokens": "dim_tokens",
        "scale": repr(scale),
        "query_dtype": "tl.float32",
    }
    src = _render("kernels/attention/ragged_paged_attention/platforms/nvidia/sm120/flash.py.jinja", call)
    mod = _load_triton_module(tmp_path, "flash_qsa_gpu", src)

    torch.manual_seed(83)
    q = torch.randn((tokens, q_heads, head_dim), dtype=torch.float32, device="cuda") * 0.25
    # Build int8_g64 paged cache: [pages=2, layers=1, kv=2, storage_rows=33, kv_heads=2, head_dim=128] uint8
    kv_u8 = torch.zeros((2, 1, 2, storage_rows, kv_heads, head_dim), dtype=torch.uint8, device="cuda")
    k_f = torch.randn((tokens, kv_heads, head_dim), dtype=torch.float32, device="cuda") * 0.25
    v_f = torch.randn((tokens, kv_heads, head_dim), dtype=torch.float32, device="cuda") * 0.25
    k_deq = torch.zeros_like(k_f)
    v_deq = torch.zeros_like(v_f)
    for plane_idx, (src_t, deq_t) in enumerate(((k_f, k_deq), (v_f, v_deq))):
        for pos in range(tokens):
            pg, row = pos // block, pos % block
            for h in range(kv_heads):
                x = src_t[pos, h].view(head_dim // 64, 64)
                sc = (x.abs().amax(dim=1).clamp(min=1e-12) / 127.0).to(torch.float16)
                qi8 = (x / sc.float()[:, None]).round().clamp(-128, 127).to(torch.int8)
                kv_u8[pg, 0, plane_idx, row, h] = qi8.view(torch.uint8).reshape(head_dim)
                sc_bytes = sc.view(torch.uint8).reshape(-1)
                # Store float16 scales starting at row=block in uint8 view
                flat_plane = kv_u8[pg, 0, plane_idx].view(-1)
                sc_start = block * kv_heads * head_dim + (row * kv_heads + h) * (head_dim // 64) * 2
                flat_plane[sc_start : sc_start + sc_bytes.numel()] = sc_bytes
                deq_t[pos, h] = (qi8.float() * sc.float()[:, None]).reshape(head_dim)

    offsets = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([0], dtype=torch.int32, device="cuda")
    slots = torch.tensor([0], dtype=torch.int64, device="cuda")
    pages = torch.tensor([[0, 1, 0, 0]], dtype=torch.int32, device="cuda")
    indices = torch.full((tokens, index_width), -1, dtype=torch.int32, device="cuda")
    for t in range(tokens):
        indices[t, : t + 1] = torch.arange(t + 1, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)
    grid = ((-(-tokens // 32)) * q_heads,)
    mod._test_flash_qsa_gpu[grid](q, kv_u8, offsets, lengths, slots, pages, indices, out, tokens, num_warps=4)

    ref = torch.zeros_like(q)
    for t in range(tokens):
        for h in range(q_heads):
            kvh = h // (q_heads // kv_heads)
            scores = (q[t, h] @ k_deq[: t + 1, kvh].T) * scale
            probs = torch.softmax(scores, dim=-1)
            ref[t, h] = probs @ v_deq[: t + 1, kvh]
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
@pytest.mark.nvidia
def test_gpu_gdn_transactional_verify_matches_reference(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    tokens, heads, key_heads, dk, dv = 16, 32, 16, 128, 128
    qkv_stride = 2 * key_heads * dk + heads * dv
    call = {
        "family": "gated_delta_net",
        "variant": "portable",
        "transactional_verify": True,
        "symbol": "_test_gdn_tv_gpu",
        "signature": (
            "qkv_p, z_p, b_p, a_p, alog_p, dtb_p, nw_p, st_p, tk_p, td_p, tdec_p, out_p, dim_tokens"
        ),
        "qkv": "qkv_p",
        "z": "z_p",
        "b_weight": "b_p",
        "a_weight": "a_p",
        "a_log": "alog_p",
        "dt_bias": "dtb_p",
        "norm_weight": "nw_p",
        "state": "st_p",
        "state_out": "st_p",
        "trace_k": "tk_p",
        "trace_delta": "td_p",
        "trace_decay": "tdec_p",
        "output": "out_p",
        "tokens": "dim_tokens",
        "heads": heads,
        "key_heads": key_heads,
        "dk": dk,
        "dv": dv,
        "tile_k": 128,
        "tile_v": 32,
        "full_tile_v": 128,
        "v_chunks": 4,
        "chunk_size": 16,
        "qkv_stride": qkv_stride,
        "qkv_dtype": "tl.float32",
        "gate_dtype": "tl.float32",
        "output_dtype": "tl.float32",
        "ragged": False,
        "kda": False,
        "deferred": False,
        "in_place_state": True,
        "tiled": False,
        "add_epsilon": True,
        "round_qk": False,
        "round_beta": True,
        "round_core": False,
        "sigmoid_gate": True,
        "epsilon": "1e-6",
        "qk_epsilon": "1e-6",
    }
    src = _render("kernels/recurrent/gated_delta_net/portable.py.jinja", call)
    mod = _load_triton_module(tmp_path, "gdn_tv_gpu", src)

    torch.manual_seed(7)
    qkv = torch.randn((tokens, qkv_stride), device="cuda", dtype=torch.float32) * 0.2
    z = torch.randn((tokens, heads, dv), device="cuda", dtype=torch.float32) * 0.2
    b = torch.randn((tokens, heads), device="cuda", dtype=torch.float32) * 0.2
    a = torch.randn((tokens, heads), device="cuda", dtype=torch.float32) * 0.2
    a_log = torch.randn((heads,), device="cuda", dtype=torch.float32) * 0.2
    dt_bias = torch.randn((heads,), device="cuda", dtype=torch.float32) * 0.2
    norm_w = torch.randn((dv,), device="cuda", dtype=torch.float32) * 0.2 + 1.0
    state_in = torch.randn((heads, dv, dk), device="cuda", dtype=torch.float32) * 0.1
    state_orig = state_in.clone()
    tk = torch.zeros((tokens, heads, dk), device="cuda", dtype=torch.float32)
    td = torch.zeros((tokens, heads, dv), device="cuda", dtype=torch.float32)
    tdec = torch.zeros((tokens, heads), device="cuda", dtype=torch.float32)
    out = torch.empty((tokens, heads, dv), device="cuda", dtype=torch.float32)

    compiled = mod._test_gdn_tv_gpu[(heads,)](
        qkv, z, b, a, a_log, dt_bias, norm_w, state_in, tk, td, tdec, out, tokens, num_warps=4,
    )
    assert compiled.n_spills == 0
    assert torch.equal(state_in, state_orig)

    s_ref = state_orig.clone()
    out_ref = torch.empty_like(out)
    snapshots = {}
    for t in range(tokens):
        for h in range(heads):
            kh = h // 2
            q = qkv[t, kh * dk : (kh + 1) * dk]
            k = qkv[t, (key_heads + kh) * dk : (key_heads + kh + 1) * dk]
            v = qkv[t, 2 * key_heads * dk + h * dv : 2 * key_heads * dk + (h + 1) * dv]
            q = q * torch.rsqrt((q * q).sum() + 1e-6)
            k = k * torch.rsqrt((k * k).sum() + 1e-6)
            beta = torch.sigmoid(b[t, h])
            decay = torch.exp(-torch.exp(a_log[h]) * torch.nn.functional.softplus(a[t, h] + dt_bias[h]))
            s_ref[h] = s_ref[h] * decay
            delta = (v - (s_ref[h] @ k)) * beta
            s_ref[h] = s_ref[h] + torch.outer(delta, k)
            ro = s_ref[h] @ (q * (dk ** -0.5))
            inv_rms = torch.rsqrt((ro * ro).mean() + 1e-6)
            out_ref[t, h] = ro * inv_rms * norm_w * torch.sigmoid(z[t, h])
        if (t + 1) in (1, 7, tokens):
            snapshots[t + 1] = s_ref.clone()
    torch.testing.assert_close(out, out_ref, rtol=1e-4, atol=1e-4)
    for keep, s_expected in snapshots.items():
        s_rep = state_orig.clone()
        for t in range(keep):
            s_rep = s_rep * tdec[t, :, None, None] + td[t, :, :, None] * tk[t, :, None, :]
        torch.testing.assert_close(s_rep, s_expected, rtol=1e-4, atol=1e-4)

    # Verify bit-exact parity between multi-token gdn_transactional_verify_head and SM120 _commit_scan replay!
    replay_mod = _load_triton_module(
        tmp_path,
        "gdn_commit_replay",
        "from flagmega.compiler.ops.attention.codegen.triton.kernels.platforms.nvidia.sm120.verify_state import _commit_scan\n"
        "@triton.jit\n"
        "def _replay_kernel(st_p, tk_p, td_p, tdec_p, keep, TRACE_TOKENS: tl.constexpr):\n"
        "    _commit_scan(st_p, tk_p, td_p, tdec_p, tl.program_id(0), keep, TRACE_TOKENS)\n",
    )
    s_commit = state_orig.clone()
    replay_mod._replay_kernel[(heads,)](s_commit, tk, td, tdec, 1, tokens, num_warps=8)
    out_step2 = torch.empty((1, heads, dv), device="cuda", dtype=torch.float32)
    tk1 = torch.zeros((1, heads, dk), device="cuda", dtype=torch.float32)
    td1 = torch.zeros((1, heads, dv), device="cuda", dtype=torch.float32)
    tdec1 = torch.zeros((1, heads), device="cuda", dtype=torch.float32)
    mod._test_gdn_tv_gpu[(heads,)](
        qkv[1:2], z[1:2], b[1:2], a[1:2], a_log, dt_bias, norm_w, s_commit, tk1, td1, tdec1, out_step2, 1, num_warps=4,
    )
    assert torch.equal(out_step2[0], out[1])


def test_update_paged_attention_kv_cache_microkernel_transactional_verify():
    from flagmega.compiler.ops.attention.codegen.triton.select import AttentionPrimitiveSemanticTIRCandidateProvider
    from flagmega.compiler.core.codegen.triton.families.selection.core import TritonCandidateContext
    from flagmega.compiler.core.codegen.triton.implementation import TritonImplementationModel
    from flagmega.ir import Dimension, DType, Function, IRModule, Node, RefType, TensorType
    from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE

    f = lambda v: Dimension.from_data({"kind": "fixed", "value": v})
    tokens = Dimension.from_data({"kind": "symbolic", "name": "tokens", "minimum": 1, "maximum": 16})
    state_type = RefType(
        "paged_attention_kv_cache",
        (
            ("kv_caches", TensorType(DType.BFLOAT16, (f(33), f(10), f(1), f(68), f(1), f(128)))),
            ("query_start_loc", TensorType(DType.INT32, (f(2),))),
            ("seq_lens", TensorType(DType.INT32, (f(1),))),
            ("slot_mapping", TensorType(DType.INT64, (f(1),))),
            ("block_table", TensorType(DType.INT32, (f(1), f(33)))),
        ),
    )
    slots = Node(id="s", op="tensors.parameter", inputs=(), type=TensorType(DType.FLOAT32, (tokens, f(1), f(128))), attrs={})
    st = Node(id="st", op="tensors.parameter", inputs=(), type=state_type, attrs={})
    lid = Node(id="lid", op="tensors.parameter", inputs=(), type=TensorType(DType.INT32, ()), attrs={})
    adv = Node(id="adv", op="tensors.parameter", inputs=(), type=TensorType(DType.BOOL, ()), attrs={})
    upd = Node(
        id="upd", op="nn.update_paged_attention_kv_cache", inputs=("s", "st", "lid", "adv"),
        type=state_type, attrs={"cache_kind": "key", "layout": ("seq", "head", "dim")},
    )
    model = TritonImplementationModel(name="test", implementations=())

    mod_tv = IRModule(
        dialect="high_level", stage="distributed", entry="main",
        functions=(Function("main", ("s", "st", "lid", "adv"), ("upd",)),),
        nodes=(slots, st, lid, adv, upd),
        metadata={"speculative_state_abi": 1, BINDING_KEY: {"role": SPECULATIVE_VERIFY_ROLE}},
    )
    ctx_tv = TritonCandidateContext(
        module=mod_tv, target=None, projection_norm_matches={}, projection_logits_matches={},
        norm_consumer_matches={}, reusable_node_ids=frozenset(), cooperative_grid=False,
        implementation_model=model,
    )
    prop_tv = AttentionPrimitiveSemanticTIRCandidateProvider().propose(upd, ctx_tv)
    assert prop_tv is not None
    assert prop_tv.candidates[0].parameters.get("transactional_verify") is True

    mod_plain = IRModule(
        dialect="high_level", stage="distributed", entry="main",
        functions=(Function("main", ("s", "st", "lid", "adv"), ("upd",)),),
        nodes=(slots, st, lid, adv, upd),
        metadata={},
    )
    ctx_plain = TritonCandidateContext(
        module=mod_plain, target=None, projection_norm_matches={}, projection_logits_matches={},
        norm_consumer_matches={}, reusable_node_ids=frozenset(), cooperative_grid=False,
        implementation_model=model,
    )
    prop_plain = AttentionPrimitiveSemanticTIRCandidateProvider().propose(upd, ctx_plain)
    assert prop_plain is not None
    assert "transactional_verify" not in prop_plain.candidates[0].parameters

    call = {
        "family": "update_paged_attention_kv_cache",
        "variant": "decode",
        "symbol": "_test_kv_tv",
        "signature": "slots_p, kv_p, qsl_p, seq_p, slotm_p, bt_p, vtail_p, vraw_p, vbase_p, lid, adv",
        "slots": "slots_p",
        "kv_cache": "kv_p",
        "query_start_loc": "qsl_p",
        "sequence_lengths": "seq_p",
        "slot_mapping": "slotm_p",
        "block_table": "bt_p",
        "verify_index_tail": "vtail_p",
        "verify_index_raw": "vraw_p",
        "verify_index_base": "vbase_p",
        "trace_tokens": 16,
        "layer_id": "lid",
        "advance_sequence": "adv",
        "shared_kv": False,
        "kv_quant": None,
        "pooled_ratio": 4,
        "cache_strides": (10880, 1088, 1088, 128, 128, 1),
        "head_dim": 128,
        "block_size": 256,
        "num_tokens": "dim_tokens",
        "metadata_writer_active": "True",
        "transactional_verify": True,
    }
    src = _render("kernels/attention/update_paged_attention_kv_cache/decode.py.jinja", call)
    assert "tl.store(vbase_p + lid, cache_position.to(tl.int32))" in src
    assert "tl.store(vraw_p +" in src
    assert "acc = val.to(tl.bfloat16).to(tl.float32)" in src
    wrapper = src.split("def _test_kv_tv(")[1]
    assert "_test_kv_tv__advance(" not in wrapper


def test_last_axis_vector_repack_lowers_to_zero_copy_buffer_view():
    from flagmega.compiler.core.codegen.triton.layout.lowering_views import _is_zero_copy_vector_repack
    from flagmega.ir import Dimension, DType, Function, IRModule, Node, TensorLayout, TensorType, VectorType

    f = lambda v: Dimension.from_data({"kind": "fixed", "value": v})
    tokens = Dimension.from_data({"kind": "symbolic", "name": "tokens", "minimum": 1, "maximum": 16})

    src_scalar = Node(id="x", op="tensors.parameter", inputs=(), type=TensorType(DType.FLOAT32, (tokens, f(4), f(512))), attrs={})
    pack_last = Node(
        id="p_last", op="tensors.repack", inputs=("x",),
        type=TensorType(VectorType(DType.FLOAT32, (4,)), (tokens, f(4), f(128))),
        attrs={"lanes": (4,), "axes": (2,)},
    )
    unpack_last = Node(
        id="u_last", op="tensors.repack", inputs=("p_last",),
        type=TensorType(DType.FLOAT32, (tokens, f(4), f(512))),
        attrs={"axes": (2,)},
    )
    pack_nonlast = Node(
        id="p_mid", op="tensors.repack", inputs=("x",),
        type=TensorType(VectorType(DType.FLOAT32, (4,)), (tokens, f(1), f(512))),
        attrs={"lanes": (4,), "axes": (1,)},
    )
    src_col = Node(
        id="x_col", op="tensors.parameter", inputs=(),
        type=TensorType(DType.FLOAT32, (tokens, f(4), f(512)), layout=TensorLayout(order=(2, 1, 0))),
        attrs={},
    )
    pack_col = Node(
        id="p_col", op="tensors.repack", inputs=("x_col",),
        type=TensorType(VectorType(DType.FLOAT32, (4,)), (tokens, f(4), f(128)), layout=TensorLayout(order=(2, 1, 0))),
        attrs={"lanes": (4,), "axes": (2,)},
    )
    mod = IRModule(
        dialect="high_level", stage="distributed", entry="main",
        functions=(Function("main", ("x", "x_col"), ("u_last", "p_mid", "p_col")),),
        nodes=(src_scalar, pack_last, unpack_last, pack_nonlast, src_col, pack_col),
    )
    assert _is_zero_copy_vector_repack(pack_last, mod) is True
    assert _is_zero_copy_vector_repack(unpack_last, mod) is True
    assert _is_zero_copy_vector_repack(pack_nonlast, mod) is False
    assert _is_zero_copy_vector_repack(pack_col, mod) is False


def test_gdn_convolution_persistent_uses_active_token_extent():
    from flagmega.compiler.ops.recurrent.codegen.triton.bindings.gdn import _gdn_convolution_call

    tokens_dim = {"kind": "symbolic", "name": "tokens", "minimum": 1, "maximum": 16}
    abi_2d = {
        "local_capacity_shape": (16, 8192),
        "logical_shape": (tokens_dim, {"kind": "fixed", "value": 8192}),
        "active_shape_expressions": ("dim_tokens", "8192"),
        "logical_coordinate_expressions": ("local_coord_0", "local_coord_1"),
        "scalar_storage_strides": (8192, 1),
        "scalar_lane_count": 1,
        "scalar_dtype": "float32",
        "coordinate_space": "canonical_global",
        "owner_active": "True",
        "owner_strides": (),
        "axis_policies": ({"kind": "broadcast"}, {"kind": "broadcast"}),
        "placement": {"hierarchy": (1,), "hierarchy_levels": "b", "name": "x"},
    }
    abi_state = {
        **abi_2d,
        "local_capacity_shape": (1, 1024, 3),
        "logical_shape": ({"kind": "fixed", "value": 1}, {"kind": "fixed", "value": 1024}, {"kind": "fixed", "value": 3}),
        "active_extent_expressions": ("1", "1024", "3"),
        "logical_coordinate_expressions": ("local_coord_0", "local_coord_1", "local_coord_2"),
        "scalar_storage_strides": (24576, 24, 8),
        "scalar_lane_count": 8,
    }
    abi_weight = {
        **abi_2d,
        "local_capacity_shape": (8192, 1, 4),
        "logical_shape": ({"kind": "fixed", "value": 8192}, {"kind": "fixed", "value": 1}, {"kind": "fixed", "value": 4}),
        "active_extent_expressions": ("8192", "1", "4"),
        "logical_coordinate_expressions": ("local_coord_0", "local_coord_1", "local_coord_2"),
        "scalar_storage_strides": (4, 4, 1),
    }
    raw = {
        "family": "gdn_convolution",
        "variant": "persistent",
        "parameters": {"tile_channels": 128},
        "semantic_attrs": {"conv_kernel_size": 4},
        "inputs": [
            {"formal": "qkv", "buffers": [{"name": "qkv", "runtime_argument": "qkv", "abi": abi_2d}]},
            {"formal": "state", "buffers": [{"name": "state_conv", "runtime_argument": "state_conv", "abi": abi_state}]},
            {"formal": "conv_weight", "buffers": [{"name": "weight", "runtime_argument": "weight", "abi": abi_weight}]},
        ],
        "outputs": [
            {"formal": "result_0", "buffers": [{"name": "out", "runtime_argument": "out", "abi": abi_2d}]},
        ],
    }
    call = _gdn_convolution_call(raw)
    assert call["tokens"] == "dim_tokens"


def test_paged_sparse_index_select_uses_single_pass_bitonic_topk():
    call = {
        "family": "paged_sparse_index_select",
        "variant": "portable",
        "symbol": "_test_psi",
        "signature": "q_p, c_p, n_p, pg_p, sl_p, out_p",
        "query": "q_p",
        "cache": "c_p",
        "norm": "n_p",
        "pages": "pg_p",
        "slots": "sl_p",
        "result": "out_p",
        "layer": "0",
        "heads": 4,
        "width": 128,
        "tile_d": 128,
        "tile_p": 8,
        "k_groups": 512,
        "k_pad": 512,
        "tile_out": 4096,
        "tokens": "1",
        "cache_strides": (2048, 2048, 2048, 128, 1),
        "query_strides": (512, 128, 1),
        "block": 64,
        "pool": 4,
        "pooled": True,
        "budget": 2048,
        "query_block": 4,
        "rotary": 64,
        "theta": 1000000.0,
        "epsilon": 1e-6,
        "dtype": "tl.bfloat16",
    }
    src = _render("kernels/attention/paged_sparse_index_select/portable.py.jinja", call)
    assert "tl.sort(" in src
    assert "for rank in tl.range(" not in src
    assert "for chunk_start in tl.range(0, groups, 512):" in src


def test_symbolic_hyper_inject_grouped_norm_and_scale_chains_fuse_cleanly():
    from types import SimpleNamespace

    from flagmega.compiler import CompileOptions, Compiler
    from flagmega.compiler.core.importer.blocks.residual import hyper_inject
    from flagmega.compiler.models.qwen4_moe.decoder import _grouped_norm, scaled
    from flagmega.ir import F, Module, tensor_type
    from flagmega.ir.core.verify import verify_module
    from flagmega.ir.types.dim_expr import dim

    tokens = dim("tokens", minimum=1, maximum=16)

    class FusedSymbolic(Module):
        def forward(self):
            streams = self.input("streams", tensor_type("float32", (tokens, 8192)))
            out_br = self.input("out_br", tensor_type("float32", (tokens, 2048)))
            inj_raw = self.input("inj_raw", tensor_type("float32", (tokens, 4)))
            w = self.input("w", tensor_type("bfloat16", (8192,)))
            down = self.input("down", tensor_type("float32", (tokens, 256)))
            up = self.input("up", tensor_type("float32", (tokens, 4, 2048)))

            gn = _grouped_norm(streams, w, 4, 2048, 1e-6, name="gn")
            inj = scaled(F.math.sigmoid(scaled(inj_raw, 0.25)), 2.0)
            res = hyper_inject(streams, out_br, inj, SimpleNamespace(hc_count=4, hidden_size=2048))
            act = F.math.silu(scaled(down, 0.25))
            mixed = F.math.reduce_sum(F.math.mul(gn, F.math.sigmoid(up)), axes=(1,), keep_dims=False)
            collapsed = F.tensors.cast(scaled(mixed, 0.25), "bfloat16")
            self.function("main", (streams, out_br, inj_raw, w, down, up), (res, act, collapsed))

    mod = verify_module(FusedSymbolic(dialect="high_level", stage="imported", entry="main").build())
    compiled = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(mod)
    sels = [s.candidate_id for s in compiled.module.selections if s.point_id.startswith("tir.")]
    assert "tir.gated_residual_add.portable" in sels
    assert "tir.rms_norm.portable" in sels
    assert "tir.reduce_sum.portable" in sels
    assert "tir.repack.portable" not in sels
    assert len(sels) == 7


@pytest.mark.parametrize(("width", "candidate", "grid"), [
    (1024, "tir.reduce_sum.tiled_rows_short_middle_axis", [1, 1, 1]),
    (2048, "tir.reduce_sum.portable", [2048, 1, 1]),
])
def test_sm90_short_middle_axis_reduction_tiles_output_rows(tmp_path, width, candidate, grid):
    from flagmega.compiler import CompileOptions, Compiler
    from flagmega.compiler.core.codegen.triton import render_triton_package
    from flagmega.ir import F, Module, tensor_type
    from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh

    class ReduceStreams(Module):
        def forward(self):
            value = self.input("value", tensor_type("float32", (1, 4, width)))
            output = F.math.reduce_sum(value, axes=(1,), keep_dims=False)
            self.function("main", (value,), (output,))

    module = ReduceStreams(dialect="high_level", stage="imported", entry="main").build()
    module = with_execution_mesh(module, ExecutionMesh.fixed(1))
    compiled = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="triton")).compile(module)
    assert any(selection.candidate_id == candidate for selection in compiled.module.selections)
    kernel, = render_triton_package(compiled.module, tmp_path)["kernels"]
    assert kernel["grid"] == grid


@pytest.mark.gpu
@pytest.mark.nvidia
def test_symbolic_fused_hyper_inject_and_reduce_scale_cast_gpu_parity(tmp_path):
    from types import SimpleNamespace

    import torch

    from flagmega.artifacts import verify_artifact, write_artifact
    from flagmega.compiler import CompileOptions, Compiler
    from flagmega.compiler.core.evaluator import TorchEvaluator
    from flagmega.compiler.core.importer.blocks.residual import hyper_inject
    from flagmega.compiler.models.qwen4_moe.decoder import _grouped_norm, scaled
    from flagmega.ir import F, Module, tensor_type
    from flagmega.ir.core.verify import verify_module
    from flagmega.ir.types.dim_expr import dim
    from flagmega.runtime import load

    from tests.devices import nvidia_capability

    if nvidia_capability() != (12, 0):
        pytest.skip("requires NVIDIA SM120")
    tokens = dim("tokens", minimum=1, maximum=16)

    class FusedGpu(Module):
        def forward(self):
            streams = self.input("streams", tensor_type("float32", (tokens, 8192)))
            out_br = self.input("out_br", tensor_type("float32", (tokens, 2048)))
            inj_raw = self.input("inj_raw", tensor_type("float32", (tokens, 4)))
            w = self.input("w", tensor_type("bfloat16", (8192,)))
            down = self.input("down", tensor_type("float32", (tokens, 256)))
            up = self.input("up", tensor_type("float32", (tokens, 4, 2048)))

            gn = _grouped_norm(streams, w, 4, 2048, 1e-6, name="gn")
            inj = scaled(F.math.sigmoid(scaled(inj_raw, 0.25)), 2.0)
            res = hyper_inject(streams, out_br, inj, SimpleNamespace(hc_count=4, hidden_size=2048))
            act = F.math.silu(scaled(down, 0.25))
            mixed = F.math.reduce_sum(F.math.mul(gn, F.math.sigmoid(up)), axes=(1,), keep_dims=False)
            collapsed = F.tensors.cast(scaled(mixed, 0.25), "bfloat16")
            self.function("main", (streams, out_br, inj_raw, w, down, up), (res, act, collapsed))

    mod = verify_module(FusedGpu(dialect="high_level", stage="imported", entry="main").build())
    compiled = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(mod)
    out_dir = tmp_path / "fused_gpu"
    write_artifact(compiled.module, out_dir, target="nvidia-sm120", emit_executable=True)
    verify_artifact(out_dir)

    rt = load(out_dir, device="cuda:0", trust_verified=True)
    ev = TorchEvaluator({})
    gen = torch.Generator().manual_seed(7)
    for t in (1, 5, 16):
        inputs = {
            "streams": torch.randn((t, 8192), generator=gen, dtype=torch.float32),
            "out_br": torch.randn((t, 2048), generator=gen, dtype=torch.float32),
            "inj_raw": torch.randn((t, 4), generator=gen, dtype=torch.float32),
            "w": torch.randn((8192,), generator=gen, dtype=torch.bfloat16),
            "down": torch.randn((t, 256), generator=gen, dtype=torch.float32),
            "up": torch.randn((t, 4, 2048), generator=gen, dtype=torch.float32),
        }
        ref = ev.run(mod, inputs)
        got = rt.run(*(v.cuda() for v in inputs.values()))
        for r, g in zip(ref, got, strict=True):
            torch.testing.assert_close(g.cpu().float(), r.float(), atol=1e-2, rtol=1e-2)


@pytest.mark.gpu
def test_gpu_clock_bank_resolve_and_stage_promotion(tmp_path):
    """Verify dynamic CLOCK tiered-bank cache eviction, promotion, slot-63 bits, and same-batch dedup."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    num_layers, num_experts, routes, slot_count, slot_bytes = 1, 256, 4, 64, 4096
    res_experts = list(range(128))  # 64 pinned static [0..63] + 64 dynamic cache [64..127]
    cold_experts = list(range(128, 256))
    cache_stride = 10 + 256 + routes
    offsets = torch.full((2 * num_layers * num_experts + 1 + num_layers * cache_stride,), -1, dtype=torch.int64)
    for i, e in enumerate(res_experts):
        offsets[e * 2] = i * slot_bytes
    for i, e in enumerate(cold_experts):
        offsets[e * 2 + 1] = i * slot_bytes
    base = 2 * num_layers * num_experts + 1
    offsets[base + 0] = slot_count
    offsets[base + 2] = 62  # start hand near bit 63 to exercise slot-63 bitmask!
    offsets[base + 3] = 0
    offsets[base + 4] = 0
    offsets[base + 6 : base + 10] = 0
    for s in range(slot_count):
        offsets[base + 10 + s] = 64 + s
    layer_desc = torch.zeros((18,), dtype=torch.int64)

    res_call = {
        "family": "bank_resolve",
        "variant": "portable",
        "use_clock_cache": True,
        "quant_helper": (
            "from flagmega.compiler.ops.moe.codegen.triton.kernels.portable.bank_clock_cache "
            "import clock_bank_resolve as _clock_bank_resolve"
        ),
        "symbol": "_test_clock_resolve",
        "signature": "offsets_ptr, indices_ptr, desc_ptr, resolved_ptr, miss_ptr, dim_tokens",
        "offsets_base": "offsets_ptr",
        "indices_ptr": "indices_ptr",
        "layer_desc_base": "desc_ptr",
        "resolved_ptr": "resolved_ptr",
        "miss_ptr": "miss_ptr",
        "tokens": "dim_tokens",
        "layer_id": 0,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "routes": routes,
        "idx_tok_stride": routes,
        "idx_route_stride": 1,
        "res_tok_stride": routes,
        "res_route_stride": 1,
        "miss_tok_stride": routes,
        "miss_route_stride": 1,
    }
    stg_call = {
        "family": "bank_stage_async",
        "variant": "portable",
        "quant_helper": (
            "from flagmega.compiler.ops.moe.codegen.triton.kernels.portable.bank_clock_cache "
            "import stage_bank_flat as _stage_bank_flat"
        ),
        "has_resident_target": True,
        "stage_all_tokens": True,
        "symbol": "_test_clock_stage",
        "signature": "cold_ptr, miss_ptr, slots_ptr, res_ptr, stage_ptr, dim_tokens",
        "cold_base": "cold_ptr",
        "resident_base": "res_ptr",
        "stage_base": "stage_ptr",
        "tokens": "dim_tokens",
        "miss_ptr": "miss_ptr",
        "slots_ptr": "slots_ptr",
        "miss_tok_stride": routes,
        "miss_route_stride": 1,
        "slot_tok_stride": routes,
        "slot_route_stride": 1,
        "routes": routes,
        "slot_bytes": slot_bytes,
        "stage_chunks": 8,
        "stage_vec_bytes": 1024,
    }
    mod_res = _load_triton_module(tmp_path, "clock_res_gpu", _render("families/templates/moe.py.jinja", res_call))
    mod_stg = _load_triton_module(tmp_path, "clock_stg_gpu", _render("families/templates/moe.py.jinja", stg_call))

    offsets_d = offsets.cuda()
    desc_d = layer_desc.cuda()
    cold_d = torch.randint(0, 256, (len(cold_experts) * slot_bytes,), dtype=torch.uint8, device="cuda")
    res_d = torch.zeros((len(res_experts) * slot_bytes,), dtype=torch.uint8, device="cuda")
    stage_d = torch.zeros((routes * slot_bytes,), dtype=torch.uint8, device="cuda")

    # Step 1: 2 tokens, cold expert 130 appears in BOTH tokens (must promote once, hit on tok 1!),
    # plus cold expert 131 (evicts slot 63 -> sets bit 63!).
    indices1 = torch.tensor([[5, 130, 131, 64], [130, 131, 132, 5]], dtype=torch.int32, device="cuda")
    resolved1 = torch.empty((2, routes), dtype=torch.int64, device="cuda")
    miss1 = torch.empty((2, routes), dtype=torch.int64, device="cuda")
    mod_res._test_clock_resolve[(1,)](offsets_d, indices1, desc_d, resolved1, miss1, 2, num_warps=4)
    mod_stg._test_clock_stage[(routes * 8,)](cold_d, miss1, resolved1, res_d, stage_d, 2, num_warps=4)

    # A promoted resident offset has bit 62 set until staging completes.
    assert (resolved1 >= 0).all()
    assert int(resolved1[0, 1].item()) == int(resolved1[1, 0].item())  # deduped same-batch hit
    assert int(miss1[1, 0].item()) == -1  # tok 1 saw promoted expert 130 as hit
    assert int(miss1[1, 1].item()) == -1  # tok 1 saw promoted expert 131 as hit
    for tok, rt, exp in ((0, 1, 130), (0, 2, 131), (1, 2, 132)):
        slot = int(resolved1[tok, rt].item())
        assert slot & (1 << 62)
        slot_off = slot & ((1 << 62) - 1)
        cold_off = (exp - 128) * slot_bytes
        assert torch.equal(res_d[slot_off : slot_off + slot_bytes], cold_d[cold_off : cold_off + slot_bytes])

    # Step 2: same cold experts 130, 131, 132 must be 100% cache hits (0 misses)!
    indices2 = torch.tensor([[130, 131, 132, 5]], dtype=torch.int32, device="cuda")
    resolved2 = torch.empty((1, routes), dtype=torch.int64, device="cuda")
    miss2 = torch.empty((1, routes), dtype=torch.int64, device="cuda")
    mod_res._test_clock_resolve[(1,)](offsets_d, indices2, desc_d, resolved2, miss2, 1, num_warps=4)
    assert (miss2 == -1).all()
    assert int(offsets_d[base + 4].item()) == 3  # exactly 3 misses total across steps 1+2
    assert int(offsets_d[base + 3].item()) == 9  # 5 hits in step 1 + 4 hits in step 2

    # With no resident slot, only the first token can use the staging buffer.
    misses = torch.full((2, routes), -1, dtype=torch.int64, device="cuda")
    misses[0, 2] = 9 * slot_bytes
    misses[1, 0] = 11 * slot_bytes
    slots = torch.full_like(misses, -1)
    stage_d.zero_()
    mod_stg._test_clock_stage[(routes * 8,)](cold_d, misses, slots, res_d, stage_d, 2, num_warps=4)
    expected_stage = torch.zeros_like(stage_d)
    expected_stage[2 * slot_bytes : 3 * slot_bytes] = cold_d[9 * slot_bytes : 10 * slot_bytes]
    torch.testing.assert_close(stage_d, expected_stage, rtol=0, atol=0)


def test_vocab_shortlist_from_file_handles_comments_and_whitespace(tmp_path):
    from flagmega.serving.speculative.vocab_map import VocabShortlist

    f = tmp_path / "draft-vocab.txt"
    f.write_text("# MTP draft vocabulary\n0 5, 12\n# inline comment\n42 # trailing comment\n99\n")
    sl = VocabShortlist.from_file(f, vocab_size=128)
    assert sl.base_ids == (0, 5, 12, 42, 99)


def test_v12_schedule_rules_select_batch_invariant_gemv_mma_and_grouped_nvfp4():
    from flagmega.compiler.targets import get_target
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.contracts.schedule_tuning import lookup_schedule_rule
    from flagmega.ir import DType

    hw = get_target("nvidia-sm120").hardware
    # Dense small-M narrow/medium GEMV, wide batch-invariant MMA, and 0-spill prefill
    r_narrow = lookup_schedule_rule(hw, ScheduleProblem("matmul", m=16, n=64, k=2048, dtype=DType.FLOAT32), variant="tiled_gemm")
    assert r_narrow is not None and (r_narrow.candidate.tile_m, r_narrow.candidate.tile_n, r_narrow.candidate.tile_k) == (1, 2, 256)
    r_med = lookup_schedule_rule(hw, ScheduleProblem("matmul", m=16, n=256, k=2048, dtype=DType.FLOAT32), variant="tiled_gemm")
    assert r_med is not None and (r_med.candidate.tile_m, r_med.candidate.tile_n, r_med.candidate.tile_k) == (1, 4, 256)
    r_wide = lookup_schedule_rule(hw, ScheduleProblem("matmul", m=16, n=2048, k=2048, dtype=DType.FLOAT32), variant="tiled_gemm")
    assert r_wide is not None and (r_wide.candidate.tile_m, r_wide.candidate.tile_n, r_wide.candidate.tile_k) == (16, 64, 32)
    r_pf = lookup_schedule_rule(hw, ScheduleProblem("matmul", m=1024, n=64, k=2048, dtype=DType.FLOAT32), variant="tiled_gemm")
    assert r_pf is not None and (r_pf.candidate.tile_m, r_pf.candidate.tile_n, r_pf.candidate.tile_k, r_pf.candidate.num_stages) == (64, 64, 32, 2)
    # Q6_K small-M pure 16x32x256 MMA and Q8 small-N long-K 1x1x1024 GEMV
    r_q6 = lookup_schedule_rule(hw, ScheduleProblem("matmul", m=16, n=2048, k=4096, dtype=DType.BFLOAT16, weight_encoding="q6_k"), variant="q6_k_mma")
    assert r_q6 is not None and (r_q6.candidate.tile_m, r_q6.candidate.tile_n, r_q6.candidate.tile_k) == (16, 32, 256)
    r_q8 = lookup_schedule_rule(hw, ScheduleProblem("matmul", m=16, n=260, k=8192, dtype=DType.FLOAT32, weight_encoding="q8_0"), variant="sm120_q8_mma")
    assert r_q8 is not None and (r_q8.candidate.tile_m, r_q8.candidate.tile_n, r_q8.candidate.tile_k) == (16, 64, 64)
    # Grouped NVFP4 small-M TILE_K=512 (and K<512 fallback 256) + prefill straggler-free N-tile partitioning
    r_g_sm = lookup_schedule_rule(hw, ScheduleProblem("grouped_matmul", m=16, n=512, k=2048, dtype=DType.BFLOAT16, weight_encoding="nvfp4"), variant="nvfp4_gemv")
    assert r_g_sm is not None and (r_g_sm.candidate.tile_m, r_g_sm.candidate.tile_n, r_g_sm.candidate.tile_k) == (1, 8, 512)
    r_g_sm_short = lookup_schedule_rule(hw, ScheduleProblem("grouped_matmul", m=16, n=512, k=256, dtype=DType.BFLOAT16, weight_encoding="nvfp4"), variant="nvfp4_gemv")
    assert r_g_sm_short is not None and (r_g_sm_short.candidate.tile_m, r_g_sm_short.candidate.tile_n, r_g_sm_short.candidate.tile_k) == (1, 8, 256)
    r_g_gu = lookup_schedule_rule(hw, ScheduleProblem("grouped_matmul", m=2048, n=512, k=2048, dtype=DType.BFLOAT16, weight_encoding="nvfp4"), variant="nvfp4_mma")
    assert r_g_gu is not None and r_g_gu.extra_param("n_tiles_per_cta") == 1
    r_g_dn = lookup_schedule_rule(hw, ScheduleProblem("grouped_matmul", m=2048, n=2048, k=512, dtype=DType.BFLOAT16, weight_encoding="nvfp4"), variant="nvfp4_mma")
    assert r_g_dn is not None and r_g_dn.extra_param("n_tiles_per_cta") == 2


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_sm120_q6k_narrow_prefill_uses_bounded_accumulator(dtype):
    from flagmega.compiler.targets import get_target
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.contracts.schedule_tuning import lookup_schedule_rule

    hardware = get_target("nvidia-sm120").hardware
    problem = ScheduleProblem("matmul", m=2048, n=32, k=2048, dtype=dtype, weight_encoding="q6_k")
    rule = lookup_schedule_rule(hardware, problem, variant="sm120_q6_k_int8_mma")
    assert rule is not None
    assert (rule.candidate.tile_m, rule.candidate.tile_n) == (64, 32)


@pytest.mark.gpu
@pytest.mark.nvidia
def test_gpu_v12_batch_invariant_dense_q6k_q8_and_grouped_nvfp4_zero_spill_parity(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    # 1. Dense tiled_gemm: narrow GEMV (1x2x256), wide MMA (16x64x32), and FP32 prefill (64x64x32, s=2)
    for tag, tm, tn, tk, ns, N, K in (
        ("narrow", 1, 2, 256, 1, 64, 512),
        ("wide", 16, 64, 32, 2, 128, 256),
    ):
        call = {
            "family": "dense_matmul", "variant": "tiled_gemm", "symbol": f"_t_{tag}",
            "signature": "a_ptr, b_ptr, out_ptr, dim_tokens",
            "width": N, "k": K, "tile_m": tm, "tile_n": tn, "tile_k": tk,
            "tiles_n": -(-N // tn), "num_stages": ns, "tokens": "dim_tokens",
            "transpose_b": True, "use_ieee_fp32": True, "compute_dtype": "tl.float32", "output_dtype": "tl.float32",
            "source_ptr": "a_ptr", "source_row_stride": K, "source_col_stride": 1,
            "weight_ptr": "b_ptr", "weight_row_stride": K, "weight_col_stride": 1,
            "output_ptr": "out_ptr", "output_row_stride": N, "output_col_stride": 1,
        }
        mod = _load_triton_module(tmp_path, tag, _render("kernels/matmul/dense_matmul/tiled_gemm.py.jinja", call))
        a8 = torch.randn((8, K), device="cuda", dtype=torch.float32) * 0.1
        b = torch.randn((N, K), device="cuda", dtype=torch.float32) * 0.1
        o1 = torch.empty((1, N), device="cuda", dtype=torch.float32)
        o8 = torch.empty((8, N), device="cuda", dtype=torch.float32)
        ck1 = getattr(mod, call["symbol"])[((-(-1 // tm)) * (-(-N // tn)),)](a8[:1], b, o1, 1, num_warps=4)
        getattr(mod, call["symbol"])[((-(-8 // tm)) * (-(-N // tn)),)](a8, b, o8, 8, num_warps=4)
        assert getattr(ck1, "n_spills", 0) == 0
        torch.testing.assert_close(o8, a8 @ b.T, rtol=1e-4, atol=1e-4)
        assert torch.equal(o1[0], o8[0])

    # Prefill FP32 64x64x32 s=2 zero spills
    pf_call = {
        "family": "dense_matmul", "variant": "tiled_gemm", "symbol": "_t_pf_fp32",
        "signature": "a_ptr, b_ptr, out_ptr, dim_tokens",
        "width": 64, "k": 256, "tile_m": 64, "tile_n": 64, "tile_k": 32,
        "tiles_n": 1, "num_stages": 2, "tokens": "dim_tokens",
        "transpose_b": True, "use_ieee_fp32": True, "compute_dtype": "tl.float32", "output_dtype": "tl.float32",
        "source_ptr": "a_ptr", "source_row_stride": 256, "source_col_stride": 1,
        "weight_ptr": "b_ptr", "weight_row_stride": 256, "weight_col_stride": 1,
        "output_ptr": "out_ptr", "output_row_stride": 64, "output_col_stride": 1,
    }
    mod_pf = _load_triton_module(tmp_path, "pf_fp32", _render("kernels/matmul/dense_matmul/tiled_gemm.py.jinja", pf_call))
    a_pf = torch.randn((128, 256), device="cuda", dtype=torch.float32) * 0.1
    b_pf = torch.randn((64, 256), device="cuda", dtype=torch.float32) * 0.1
    o_pf = torch.empty((128, 64), device="cuda", dtype=torch.float32)
    ck_pf = mod_pf._t_pf_fp32[(2,)](a_pf, b_pf, o_pf, 128, num_warps=4)
    assert getattr(ck_pf, "n_spills", 0) == 0
    torch.testing.assert_close(o_pf, a_pf @ b_pf.T, rtol=1e-4, atol=1e-4)

    # 2. Q6_K pure 16x32x256 MMA: 0 spill + bit-exact M=1 == M=8 batch invariance
    N, K = 64, 512
    packed, ref_w = _pack_q6_k(N, K, seed=19)
    w_p = torch.from_numpy(packed).cuda()
    w_t = torch.from_numpy(ref_w).cuda()
    q6_call = {
        "family": "quantized_matmul", "variant": "q6_k_mma", "symbol": "_t_q6k_bi",
        "signature": "a_ptr, w_ptr, out_ptr, dim_tokens",
        "width": N, "k": K, "tile_m": 16, "tile_n": 32, "tile_k": 256,
        "tiles_n": 2, "num_stages": 1, "tokens": "dim_tokens",
        "source_ptr": "a_ptr", "source_row_stride": K,
        "weight_ptr": "w_ptr", "output_ptr": "out_ptr", "output_row_stride": N, "output_dtype": "tl.float32",
    }
    mod_q6 = _load_triton_module(tmp_path, "q6k_bi", _render("kernels/matmul/quantized_matmul/q6_k_mma.py.jinja", q6_call))
    a8_q6 = torch.randn((8, K), device="cuda", dtype=torch.float32) * 0.2
    o1_q6 = torch.empty((1, N), device="cuda", dtype=torch.float32)
    o8_q6 = torch.empty((8, N), device="cuda", dtype=torch.float32)
    ck_q6 = mod_q6._t_q6k_bi[(2,)](a8_q6[:1], w_p, o1_q6, 1, num_warps=4)
    mod_q6._t_q6k_bi[(2,)](a8_q6, w_p, o8_q6, 8, num_warps=4)
    assert getattr(ck_q6, "n_spills", 0) == 0
    torch.testing.assert_close(o8_q6, a8_q6.bfloat16().float() @ w_t.bfloat16().float().T, rtol=1e-2, atol=5e-2)
    assert torch.equal(o1_q6[0], o8_q6[0])

    # 3. SM120 Q8 small-N GEMV (1x1x1024): M=1 & M=8 batch-invariant exact parity
    q = torch.randint(-127, 127, (16, 2048), device="cuda", dtype=torch.int8)
    s = torch.rand((16, 64), device="cuda", dtype=torch.float16) * 0.02 + 0.001
    w_ref = q.float() * s.float().repeat_interleave(32, dim=1)
    call = {
        "family": "quantized_matmul", "variant": "sm120_q8_mma", "symbol": "_t_q8_gemv",
        "signature": "a_ptr, w_ptr, s_ptr, out_ptr, dim_tokens",
        "width": 16, "k": 2048, "tile_m": 1, "tile_n": 1, "tile_k": 1024,
        "tiles_n": 16, "num_stages": 1, "tokens": "dim_tokens",
        "source_ptr": "a_ptr", "source_row_stride": 2048,
        "weight_ptr": "w_ptr", "scale_ptr": "s_ptr",
        "output_ptr": "out_ptr", "output_row_stride": 16, "output_dtype": "tl.float32",
    }
    mod = _load_triton_module(tmp_path, "q8_gemv", _render("kernels/matmul/quantized_matmul/platforms/nvidia/sm120/nvfp4_gemv.py.jinja", call))
    a8 = torch.randn((8, 2048), device="cuda", dtype=torch.float32) * 0.05
    o1 = torch.empty((1, 16), device="cuda", dtype=torch.float32)
    o8 = torch.empty((8, 16), device="cuda", dtype=torch.float32)
    ck1 = mod._t_q8_gemv[(16,)](a8[:1], q.view(torch.uint8), s, o1, 1, num_warps=4)
    mod._t_q8_gemv[(8 * 16,)](a8, q.view(torch.uint8), s, o8, 8, num_warps=4)
    assert getattr(ck1, "n_spills", 0) == 0
    torch.testing.assert_close(o8, a8 @ w_ref.T, rtol=1e-3, atol=1e-3)
    assert torch.equal(o1[0], o8[0])

    # 4. Grouped NVFP4 GEMV (TILE_K=512, single scale load/16 elems): 0 spill + bit-exact M=1 == M=8
    num_exp, routes, gw, gk = 8, 4, 64, 512
    raw_np, dec_np, sb = _pack_nvfp4_experts(num_exp, gw, gk, seed=71)
    res_d = torch.from_numpy(raw_np.reshape(-1)).cuda()
    stg_d = torch.zeros((routes * sb,), dtype=torch.uint8, device="cuda")
    idx8 = torch.randint(0, num_exp, (8, routes), dtype=torch.int32, device="cuda")
    sl8 = idx8.to(torch.int64) * sb
    x8 = torch.randn((8, gk), dtype=torch.float32, device="cuda") * 0.2
    gm_call = {
        "family": "grouped_matmul", "variant": "nvfp4_gemv", "symbol": "_t_gm512",
        "signature": "x_ptr, stage_ptr, slots_ptr, res_ptr, cold_ptr, idx_ptr, out_ptr, dim_tokens",
        "quant_helper": (
            "from flagmega.compiler.ops.moe.codegen.triton.kernels.portable.grouped_nvfp4 "
            "import nvfp4_grouped_gemv_tile as _nvfp4_grouped_gemv_tile"
        ),
        "indirect_bank": True, "encoding": "nvfp4", "output_dtype": "tl.float32",
        "component_offset": 0, "slot_bytes": sb, "experts": num_exp,
        "width": gw, "k": gk, "routes": routes, "route_tile": routes, "tokens": "dim_tokens",
        "tile": 8, "tile_n": 8, "tile_k": 512, "tiles": gw // 8,
        "indices_ptr": "idx_ptr", "slots_ptr": "slots_ptr",
        "expert_index": f"idx_ptr + _fm_token * {routes} + _fm_route",
        "resolved_slot": f"slots_ptr + _fm_token * {routes} + _fm_route",
        "resident_base": "res_ptr", "stage_base": "stage_ptr", "cold_base": "cold_ptr",
        "source_ptr": "x_ptr", "output_ptr": "out_ptr",
        "source_is_3d": False, "source_tok_stride": gk, "source_route_stride": 0,
        "output_tok_stride": routes * gw, "output_route_stride": gw,
    }
    mod_gm = _load_triton_module(tmp_path, "gm512", _render("families/templates/moe.py.jinja", gm_call))
    go1 = torch.empty((1, routes, gw), dtype=torch.float32, device="cuda")
    go8 = torch.empty((8, routes, gw), dtype=torch.float32, device="cuda")
    ck_gm = mod_gm._t_gm512[(1 * routes * (gw // 8),)](x8[:1], stg_d, sl8[:1], res_d, res_d, idx8[:1], go1, 1, num_warps=4)
    mod_gm._t_gm512[(8 * routes * (gw // 8),)](x8, stg_d, sl8, res_d, res_d, idx8, go8, 8, num_warps=4)
    assert getattr(ck_gm, "n_spills", 0) == 0
    assert torch.equal(go1[0], go8[0])
    w_dec = torch.from_numpy(dec_np).cuda()
    for r in range(routes):
        torch.testing.assert_close(go8[0, r], x8[0] @ w_dec[int(idx8[0, r])].T, rtol=1e-2, atol=2e-2)


def test_transactional_verify_sparse_attention_uses_per_token_index_selection():
    from flagmega.compiler.ops.attention.codegen.triton.select import AttentionPrimitiveSemanticTIRCandidateProvider
    from flagmega.compiler.core.codegen.triton.families.selection.core import TritonCandidateContext
    from flagmega.compiler.ops.attention.codegen.triton.sparse_attention import (
        SparseIndexCandidateProvider,
        paged_sparse_index_select_call,
    )
    from flagmega.compiler.targets import get_target
    from flagmega.ir import Dimension, DType, Function, IRModule, Node, RefType, TensorType, VectorType
    from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE

    target = get_target("nvidia-sm120")
    f = lambda v: Dimension.from_data({"kind": "fixed", "value": v})
    tokens_v = Dimension.from_data({"kind": "symbolic", "name": "tokens", "minimum": 1, "maximum": 16})
    tokens_p = Dimension.from_data({"kind": "symbolic", "name": "tokens", "minimum": 17, "maximum": 8192})

    def _build(tok_dim, meta):
        kv_state = RefType(
            "paged_attention_kv_cache",
            (
                ("kv_caches", TensorType(VectorType(DType.UINT8, (8,)), (f(33), f(10), f(2), f(264), f(2), f(32)))),
                ("query_start_loc", TensorType(DType.INT32, (f(2),))),
                ("seq_lens", TensorType(DType.INT32, (f(1),))),
                ("slot_mapping", TensorType(DType.INT64, (f(1),))),
                ("block_table", TensorType(DType.INT32, (f(1), f(33)))),
            ),
            parameters=(("kv_quant", (1,)),),
        )
        idx_state = RefType(
            "paged_attention_kv_cache",
            (
                ("kv_caches", TensorType(VectorType(DType.BFLOAT16, (8,)), (f(33), f(10), f(1), f(68), f(1), f(16)))),
                ("query_start_loc", TensorType(DType.INT32, (f(2),))),
                ("seq_lens", TensorType(DType.INT32, (f(1),))),
                ("slot_mapping", TensorType(DType.INT64, (f(1),))),
                ("block_table", TensorType(DType.INT32, (f(1), f(33)))),
            ),
            parameters=(("pooled_ratio", (4,)),),
        )
        q_idx = Node(id="qi", op="tensors.parameter", inputs=(), type=TensorType(DType.FLOAT32, (tok_dim, f(4), f(128))), attrs={})
        st_idx = Node(id="si", op="tensors.parameter", inputs=(), type=idx_state, attrs={})
        lid = Node(id="lid", op="tensors.parameter", inputs=(), type=TensorType(DType.INT32, ()), attrs={})
        nw = Node(id="nw", op="tensors.parameter", inputs=(), type=TensorType(DType.BFLOAT16, (f(128),)), attrs={})
        sel = Node(
            id="sel", op="nn.sparse_index_select", inputs=("qi", "si", "lid", "nw"),
            type=TensorType(DType.INT32, (tok_dim, f(2051))),
            attrs={"topk": 2048, "pool_size": 4, "query_block": 4, "rotary_dim": 64, "theta": 1e6, "epsilon": 1e-6, "tail": True},
        )
        q_att = Node(id="qa", op="tensors.parameter", inputs=(), type=TensorType(DType.FLOAT32, (tok_dim, f(16), f(256))), attrs={})
        st_kv = Node(id="skv", op="tensors.parameter", inputs=(), type=kv_state, attrs={})
        att = Node(
            id="att", op="nn.paged_attention", inputs=("qa", "skv", "lid", "sel"),
            type=TensorType(DType.FLOAT32, (tok_dim, f(16), f(256))),
            attrs={"layout": ("seq", "head", "dim"), "scale": 256 ** -0.5, "kv_quant": "int8_g64"},
        )
        mod = IRModule(
            dialect="high_level", stage="distributed", entry="main",
            functions=(Function("main", ("qi", "si", "lid", "nw", "qa", "skv"), ("att",)),),
            nodes=(q_idx, st_idx, lid, nw, sel, q_att, st_kv, att),
            metadata=meta,
        )
        ctx = TritonCandidateContext(
            module=mod, target=target, projection_norm_matches={}, projection_logits_matches={},
            norm_consumer_matches={}, reusable_node_ids=frozenset(), cooperative_grid=False,
            implementation_model=target.triton_implementation_model,
        )
        return sel, att, ctx

    sel_v, att_v, ctx_v = _build(tokens_v, {"speculative_state_abi": 1, BINDING_KEY: {"role": SPECULATIVE_VERIFY_ROLE}})
    sel_p, att_p, ctx_p = _build(tokens_p, {})

    prop_sel_v = SparseIndexCandidateProvider().propose(sel_v, ctx_v)
    prop_sel_p = SparseIndexCandidateProvider().propose(sel_p, ctx_p)
    assert prop_sel_v is not None and prop_sel_v.candidates[0].parameters.get("transactional_verify") is True
    assert prop_sel_p is not None and not prop_sel_p.candidates[0].parameters.get("transactional_verify")

    prop_att_v = AttentionPrimitiveSemanticTIRCandidateProvider().propose(att_v, ctx_v)
    prop_att_p = AttentionPrimitiveSemanticTIRCandidateProvider().propose(att_p, ctx_p)
    assert prop_att_v is not None and prop_att_v.default_candidate == "tir.ragged_paged_attention.sm120_gqa_decode"
    assert prop_att_p is not None and prop_att_p.default_candidate == "tir.ragged_paged_attention.sm120_flash"
    assert callable(paged_sparse_index_select_call)
