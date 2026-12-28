# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression and GPU differential tests for ragged attention, bank_stage_async, tiled_gemm, q6_k_mma, sm120_q8_mma."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from jinja2 import Environment, FileSystemLoader

from flagmega.compiler.codegen import triton as triton_codegen

TEMPLATE_ROOT = Path(triton_codegen.__file__).resolve().parent


def _load_triton_module(tmp_path: Path, name: str, body: str):
    path = tmp_path / f"{name}.py"
    path.write_text("import triton\nimport triton.language as tl\n\n" + body)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _render(template_rel: str, call: dict[str, object]) -> str:
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_ROOT)))
    return env.get_template(template_rel).render(render_calls=[call])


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


def test_bank_stage_async_renders_multi_cta_uint32_copy():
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
    assert "tl.pointer_type(tl.uint32)" in src
    assert "_fm_route = _fm_task // 32" in src
    assert "_fm_chunk = _fm_task % 32" in src


def test_sm120_candidate_selection_for_tiled_gemm_q6k_and_q8_mma():
    from flagmega.compiler.codegen.triton.families.matmul import DenseMatmulCandidateProvider
    from flagmega.compiler.codegen.triton.families.quantized_matmul import propose_quantized_matmul
    from flagmega.compiler.codegen.triton.families.selection.core import TritonCandidateContext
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
    assert DenseMatmulCandidateProvider().propose(mm, ctx).default_candidate == "tir.dense_matmul.tiled_gemm"
    assert propose_quantized_matmul(mm_hc, ctx).default_candidate == "tir.quantized_matmul.sm120_q8_mma"
    assert propose_quantized_matmul(mm_q6, ctx).default_candidate == "tir.quantized_matmul.q6_k_mma"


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
            src = _render("kernels/matmul/dense_matmul/mma.py.jinja", call)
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
    src = _render("kernels/matmul/quantized_matmul/portable.py.jinja", call)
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
            "from flagmega.compiler.codegen.triton.kernels._shared.jit.portable.grouped_nvfp4 "
            "import nvfp4_grouped_mma_tile as _nvfp4_grouped_mma_tile"
            if variant == "nvfp4_mma"
            else "from flagmega.compiler.codegen.triton.kernels._shared.jit.portable.grouped_nvfp4 "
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
    src = _render("families/templates/moe.py.jinja", call)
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
