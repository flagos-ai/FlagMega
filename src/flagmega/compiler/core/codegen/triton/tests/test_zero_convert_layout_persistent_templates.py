# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM90 layout and numerical regressions for persistent decode callees."""

import importlib.util

import pytest

from flagmega.compiler.core.codegen.triton.templates import TritonTemplateRegistry
from flagmega.ir.formats.block_scaled import block_scaled_linear
from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.compiler.core.codegen.triton.tests.ttgir_checks import assert_no_layout_changes
from tests.data.iq4 import packed_rows
from tests.devices import requires_nvidia_sm90

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.gpu, pytest.mark.nvidia, requires_nvidia_sm90]


def launch(tmp_path, template, call, arguments, *, warps=4, tasks=1):
    """Compile the production template inside a one-program caller."""
    body = TritonTemplateRegistry().render(f"kernels/{template}.py.jinja", {
        "render_calls": [{"symbol": "decode", **call}],
        "platform": "nvidia", "target_architecture": "sm90", "use_tle": True,
        "tn": 16 if tasks == 1 else call["local_n_capacity"] // tasks,
        "num_warps": warps, "tasks_per_owner": tasks, "single_owner_cta_tasks": tasks > 1,
        "distributed_entry": False, "mesh_hierarchy": (1,),
    })
    signature = call["signature"]
    path = tmp_path / "decode.py"
    path.write_text(
        "import triton\nimport triton.language as tl\n"
        "import triton.experimental.tle.language as tle\nfrom triton.language.extra import libdevice\n"
        + body + f"\n@triton.jit\ndef entry({signature}):\n    decode({signature})\n"
    )
    spec = importlib.util.spec_from_file_location("layout_regression_decode", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    compiled = module.entry[(tasks,)](*arguments, num_warps=warps, enable_fp_fusion=False)
    ttgir = compiled.asm["ttgir"]
    (tmp_path / "decode.ttgir").write_text(ttgir)
    return ttgir


@pytest.mark.parametrize(("encoding", "quantization", "gated", "tasks"), [
    ("IQ4_XS", "ggml_q8_1_fp32", False, 1),
    ("IQ4_XS", "ggml_q8_1_fp32", False, 2),
    ("IQ4_XS", "ggml_q8_1_fp32", True, 1),
    ("Q4_K", "ggml_q8_1_ds4", False, 1),
    ("Q5_K", "ggml_q8_1_ds4", False, 2),
    ("Q4_K", "none", False, 1),
    ("Q5_K", "none", False, 2),
    ("Q5_K", "ggml_q8_1_fp32", False, 2),
    ("Q4_K", "ggml_q8_1", False, 1),
])
def test_native_projection(tmp_path, encoding, quantization, gated, tasks):
    rows, k = 5, 512
    generator = torch.Generator().manual_seed(431)
    source = torch.randn((1, k), generator=generator).cuda()
    source[:, :32] = 0
    packed, _ = packed_rows(encoding, rows, k // 256)
    weight = torch.from_numpy(packed).cuda()
    if encoding == "Q5_K":
        # Add the fifth bit independently to each lane in the eight groups.
        q4 = weight.reshape(rows, k // 256, 144)
        high = torch.randint(0, 256, (rows, k // 256, 32), dtype=torch.uint8, generator=generator).cuda()
        weight = torch.cat((q4[..., :16], high, q4[..., 16:]), dim=-1).reshape(rows, -1)
    scales = torch.ones((rows, k // 256), device="cuda")
    expected = block_scaled_linear(
        source, weight, scales, block_n=1, block_k=256,
        activation_quantization=quantization, weight_encoding=encoding,
    ).flatten()
    row_bytes = weight.shape[-1]
    if gated:
        gate = torch.tensor([0.25, 2.0, -0.5, 0.0], device="cuda")
        result = torch.full((4, rows), float("nan"), device="cuda")
        signature = "source, weight, result, gate"
        gate_operand = dict(gate="gate", gates=4)
        arguments = (source, weight, result, gate)
        expected = gate[:, None] * expected[None, :]
    else:
        result = torch.full((rows + 3,), float("nan"), device="cuda")
        signature = "source, weight, result"
        gate_operand = {}
        arguments = (source, weight, result)
    call = dict(
        family="quantized_matmul", variant="sm90_native_projection", signature=signature,
        encoding=encoding.lower(), mode=quantization, tokens=1, width=rows, k=k,
        tile=16 if tasks == 1 else 4, local_n_capacity=rows if tasks == 1 else 8,
        source_ptr="source", weight_ptr="weight", output_ptr="result",
        source_row_stride=k, weight_row_stride=row_bytes, output_row_stride=result.numel(),
        **gate_operand,
    )
    ttgir = launch(
        tmp_path, "matmul/quantized_matmul/platforms/nvidia/sm90/native_projection", call, arguments, tasks=tasks,
    )
    if not gated:
        assert result[rows:].isnan().all()
        result = result[:rows]
    torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-5)
    assert_no_layout_changes(ttgir)


@pytest.mark.parametrize("aligned", [False, True])
def test_q5_k_dp4a_matches_ds4_rounding(tmp_path, aligned):
    rows, k = 8, 512
    generator = torch.Generator().manual_seed(530)
    source = torch.randn((1, k), generator=generator).cuda()
    source[:, :32] = 0
    source[:, 32:64] = torch.tensor([0.5, -0.5, 2.5, -2.5, 127, -127, 63, -63], device="cuda").repeat(4)
    blocks, _ = packed_rows("Q5_K", rows, k // 256)
    q4 = torch.from_numpy(blocks).cuda().reshape(rows, k // 256, 144)
    high = torch.randint(0, 256, (rows, k // 256, 32), dtype=torch.uint8, generator=generator).cuda()
    packed = torch.cat((q4[..., :16], high, q4[..., 16:]), dim=-1).reshape(rows, -1)
    row_stride = packed.shape[-1] + (16 if aligned else 3)
    weight = torch.empty((rows, row_stride), dtype=torch.uint8, device="cuda")
    weight[:, :packed.shape[-1]] = packed
    result = torch.full((rows + 3,), float("nan"), device="cuda")
    call = dict(
        family="quantized_matmul", variant="sm90_q5_k_ds4_dp4a", signature="source, weight, result",
        tokens=1, width=rows, k=k, tile=4, local_n_capacity=rows, num_warps=4,
        source_ptr="source", weight_ptr="weight", output_ptr="result",
        source_row_stride=k, weight_row_stride=row_stride, output_row_stride=rows,
        aligned_packed_rows=aligned, wide_source=aligned, schedule="pipelined_cs",
    )
    launch(tmp_path, "matmul/quantized_matmul/platforms/nvidia/sm90/q5_k_ds4_dp4a",
           call, (source, weight, result), tasks=2)
    expected = block_scaled_linear(
        source, packed, torch.ones((rows, k // 256), device="cuda"), block_n=1, block_k=256,
        activation_quantization="ggml_q8_1_ds4", weight_encoding="Q5_K",
    ).flatten()
    torch.testing.assert_close(result[:rows], expected, rtol=2e-5, atol=2e-5)
    assert result[rows:].isnan().all()


@pytest.mark.parametrize("aligned_words", [False, True])
def test_q6_k_projection_preserves_q8_rounding_and_output_tail(tmp_path, aligned_words):
    rows, k = 33, 2048
    generator = torch.Generator().manual_seed(406)
    packed = torch.randint(0, 256, (rows, k // 256, 210), dtype=torch.uint8, generator=generator)
    scale = torch.rand((rows, k // 256, 1), generator=generator).mul(0.01).half()
    packed[..., 208:] = scale.view(torch.uint8)
    weight = packed.reshape(rows, -1).cuda()
    source = torch.randn(k, generator=generator).cuda()
    source[:32] = 0
    source[32:64] = torch.tensor([1, -1, 2.5, -2.5, 127, -127, 63, -63], device="cuda").repeat(4)
    prepared = torch.full_like(source, float("nan"))
    result = torch.full((rows + 3,), float("nan"), device="cuda")
    call = dict(
        family="quantized_matmul", variant="sm90_q6_k_projection", signature="source, weight, result, prepared",
        width=rows, k=k, tile=16, source_ptr="source", weight_ptr="weight", prepared_ptr="prepared",
        output_ptr="result", weight_row_stride=weight.shape[-1], aligned_words=aligned_words,
    )
    layout_checks = []
    for phase, tasks in (("prepare", k // 128), ("gemv", -(-rows // 16))):
        phase_dir = tmp_path / phase
        phase_dir.mkdir()
        layout_checks.append(launch(
            phase_dir, "matmul/quantized_matmul/platforms/nvidia/sm90/q6_k_projection",
            {**call, "native_phase": phase, "local_n_capacity": tasks}, (source, weight, result, prepared), tasks=tasks,
        ))
    groups = source.reshape(-1, 32)
    scale = groups.abs().amax(dim=1, keepdim=True) / 127
    units = groups / torch.where(scale > 0, scale, 1.0)
    magnitude = units.abs()
    codes = units.sign() * (magnitude.floor() + (magnitude - magnitude.floor() >= 0.5))
    expected_activation = codes.clamp(-127, 127) * scale.half().float()
    if aligned_words:
        packed_codes = prepared.view(torch.int8)[:k]
        scales = prepared[k // 4:k // 4 + k // 32]
        torch.testing.assert_close(packed_codes, codes.clamp(-127, 127).flatten().to(torch.int8), rtol=0, atol=0)
        torch.testing.assert_close(scales, scale.half().float().flatten(), rtol=0, atol=0)
    else:
        torch.testing.assert_close(prepared, expected_activation.flatten(), rtol=0, atol=0)
    values = decode_native_rows(weight, "Q6_K").reshape(rows, -1, 32)
    lanes = torch.zeros_like(values[:, 0])
    for group, activation in enumerate(expected_activation):
        lanes += values[:, group] * activation
    torch.testing.assert_close(result[:rows], lanes.sum(dim=1), rtol=5e-6, atol=2e-4)
    assert result[rows:].isnan().all()
    for ttgir in layout_checks:
        assert_no_layout_changes(ttgir)


@pytest.mark.parametrize("rounding", ["online_bf16", "two_pass"])
def test_simt_paged_attention(tmp_path, rounding):
    dim, page_size, tile, width = 256, 16, 16, 43
    generator = torch.Generator().manual_seed(169)
    query = torch.randn((2, dim), generator=generator).bfloat16().cuda()
    cache = torch.randn((3, 2, page_size, dim), generator=generator).bfloat16().cuda()
    table = torch.tensor([2, 0, 1], dtype=torch.int32, device="cuda")
    topk = torch.cat((torch.full((16,), -1), torch.arange(24), torch.tensor([25, 28, -1]))).int().cuda()
    position = torch.tensor([25], dtype=torch.int32, device="cuda")
    result = torch.full_like(query, float("nan"))
    scale = dim**-0.5
    call = dict(
        family="ragged_paged_attention", variant="indexed",
        signature="query, cache, table, topk, position, result",
        query="query", cache="cache", pages="table", indices="topk", slots="position", output="result",
        width=dim, tile_d=dim, tile_kv=tile, index_width=width, block=page_size, layer=0,
        query_heads=2, heads=1, layers=1, query_offset=f"head * {dim} + dim",
        output_offset=f"head * {dim} + dim", index_offset="begin + row", is_ragged_state=False,
        online=rounding == "online_bf16", softmax_block=tile, query_dtype="tl.bfloat16", scale=scale,
    )
    ttgir = launch(tmp_path, "attention/ragged_paged_attention/platforms/nvidia/sm90/indexed",
                   call, (query, cache, table, topk, position, result))
    tokens = topk[(topk >= 0) & (topk <= position)]
    pages = table[tokens // page_size]
    keys, values = (cache[pages, i, tokens % page_size].float() for i in range(2))
    scores = (query.float() @ keys.T) * scale
    if rounding == "online_bf16":
        # The first tile is empty. The next 16 keys set the first finite origin.
        first, last = scores[:, :16], scores[:, 16:]
        first_max = first.amax(dim=1, keepdim=True)
        new_max = scores.amax(dim=1, keepdim=True)
        decay = (first_max - new_max).exp()
        p0, p1 = (first - first_max).exp(), (last - new_max).exp()
        weighted = (p0.bfloat16().float() @ values[:16]) * decay + p1.bfloat16().float() @ values[16:]
        expected = weighted / (p0.sum(1, keepdim=True) * decay + p1.sum(1, keepdim=True))
    else:
        expected = scores.softmax(dim=1).bfloat16().float() @ values
    torch.testing.assert_close(result, expected.bfloat16(), rtol=0.008, atol=0.002)
    assert_no_layout_changes(ttgir)


@pytest.mark.parametrize("warps", [4, 8])
@pytest.mark.parametrize(("budget", "length", "pages"), [(12, 29, 2), (2048, 2061, 256)])
def test_qsa_ranking(tmp_path, warps, budget, length, pages):
    ratio, heads, dim, page_size = 4, 4, 128, 16
    generator = torch.Generator().manual_seed(731)
    query = torch.randn((heads, dim), generator=generator).bfloat16().cuda()
    cache = torch.randn((pages, page_size, dim), generator=generator).bfloat16().cuda()
    norm = (0.1 * torch.randn((dim,), generator=generator)).bfloat16().cuda()
    if budget == 2048:
        # All groups tie. The large emit tile must keep the lowest group IDs.
        query.zero_()
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device="cuda")
    group_tile = pages * page_size // ratio
    rank_keys = torch.empty((group_tile,), dtype=torch.int64, device="cuda")
    position = torch.tensor([length - 1], dtype=torch.int32, device="cuda")
    result = torch.full((budget + ratio - 1,), -99, dtype=torch.int32, device="cuda")
    call = dict(
        family="paged_sparse_index_select", variant="ranked",
        signature="query, cache, table, norm, rank_keys, position, result",
        query="query", cache="cache", pages="table", layer=0, norm="norm", rank_keys="rank_keys",
        slots="position", result="result", block=page_size,
        cache_strides=(page_size * dim, 0, 0, dim), query_strides=(heads * dim, dim, 1),
        heads=heads, heads_pad=heads, width=dim, pool=ratio, budget=budget, pooled=False,
        tile_p=2, k_pad=1 << (budget // ratio - 1).bit_length(), k_groups=budget // ratio,
        group_tile=group_tile, tile_out=1 << (budget + ratio - 2).bit_length(),
        tile_d=dim, rotary=64, log2_theta=13.287712379549449,
        epsilon=1e-6, score_scale=dim**-0.5, dtype="tl.bfloat16", selection_order="score",
    )
    ttgir = launch(tmp_path, "attention/paged_sparse_index_select/platforms/nvidia/sm90/ranked", call,
                   (query, cache, table, norm, rank_keys, position, result), warps=warps)
    complete = length // ratio
    keys = cache[table].reshape(-1, dim)[:complete * ratio]
    pooled = keys.reshape(complete, ratio, dim).float().mean(1).bfloat16().float()
    pooled = (pooled * (pooled.square().mean(1, keepdim=True) + 1e-6).rsqrt()
              * (1 + norm.float())).bfloat16().float()
    inv_freq = 10000.0 ** (-torch.arange(32, device="cuda").float() / 32)
    angle = (torch.arange(complete, device="cuda")[:, None] * ratio * inv_freq).repeat(1, 2)
    paired = torch.cat((-pooled[:, 32:64], pooled[:, :32]), dim=1)
    pooled[:, :64] = pooled[:, :64] * angle.cos() + paired * angle.sin()
    scores = (query.float() @ pooled.bfloat16().float().T).relu().sum(0)
    winners = scores.argsort(descending=True, stable=True)[:budget // ratio]
    selected = (winners[:, None] * ratio + torch.arange(ratio, device="cuda")).flatten()
    expected = torch.cat((selected, torch.tensor([length - 1, -1, -1], device="cuda"))).int()
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    assert_no_layout_changes(ttgir)
