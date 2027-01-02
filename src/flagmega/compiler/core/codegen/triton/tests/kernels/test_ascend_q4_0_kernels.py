# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Live Ascend C220 Q4_0 regression tests (raw SwiGLU fallback & saved-grid routed MoE)."""

import os

import pytest

pytestmark = [pytest.mark.gpu]


@pytest.fixture(autouse=True)
def _require_ascend_device():
    if not os.environ.get("ASCEND_RT_VISIBLE_DEVICES"):
        pytest.skip("requires a visible Ascend device")


def _encode_q4_0_raw(torch, q_lo, q_hi, scales):
    """Pack int8 nibbles in [-8, 7] and fp16 scales into standard raw Q4_0 bytes."""
    n, groups, _ = q_lo.shape
    packed = ((q_lo.to(torch.int16) + 8) | ((q_hi.to(torch.int16) + 8) << 4)).to(torch.uint8)
    scale_bytes = scales.to(torch.float16).contiguous().view(torch.uint8).reshape(n, groups, 2)
    return torch.cat((scale_bytes, packed), dim=2).reshape(n, groups * 18).contiguous()


def _dequant_q4_0(torch, q_lo, q_hi, scales):
    full = torch.cat((q_lo, q_hi), dim=-1).to(torch.float32)
    return (full * scales.to(torch.float16).to(torch.float32).unsqueeze(-1)).reshape(*q_lo.shape[:-2], -1)


def _pack_kmajor_bank(torch, q_lo, q_hi, scales, tile_n):
    """Pack [experts, width, groups, 16] Q4_0 banks into tiled K-major planar layout."""
    experts, width, groups, _ = q_lo.shape
    tiles = width // tile_n
    packed = ((q_lo.to(torch.int16) + 8) | ((q_hi.to(torch.int16) + 8) << 4)).to(torch.uint8)
    codes = packed.reshape(experts, tiles, tile_n, groups, 16).permute(0, 1, 3, 4, 2).contiguous()
    sc = scales.to(torch.float16).reshape(experts, tiles, tile_n, groups).permute(0, 1, 3, 2).contiguous()
    return torch.cat(
        (codes.reshape(experts, -1), sc.view(torch.uint8).reshape(experts, -1)),
        dim=1,
    ).contiguous()


@pytest.mark.parametrize(("n", "k"), [(53, 512), (64, 96)])
def test_ascend_q4_0_swiglu_planar_raw_fallback(n, k):
    import torch
    import torch_npu  # noqa: F401

    from flagmega.compiler.ops.fused.codegen.triton.kernels.platforms.ascend.c220.q4_0_swiglu import (
        q4_0_swiglu_planar,
    )

    device = "npu:0"
    gen = torch.Generator().manual_seed(17)
    groups = k // 32
    x = torch.randn((k,), generator=gen, dtype=torch.float32)
    x_dev = x.to(device)

    # Zero Q4_0 weights (0x88 bytes) with nonzero scales must produce exact zero.
    zero_nibs = torch.zeros((n, groups, 16), dtype=torch.int8)
    scales_z = torch.ones((n, groups), dtype=torch.float16) * 0.5
    raw_zero = _encode_q4_0_raw(torch, zero_nibs, zero_nibs, scales_z).to(device)
    out = torch.full((n,), float("nan"), device=device, dtype=torch.float32)
    q4_0_swiglu_planar[(4,)](x_dev, raw_zero, raw_zero, out, k, n, 16, 128, False, False)
    torch.npu.synchronize()
    assert torch.equal(out.cpu(), torch.zeros((n,), dtype=torch.float32))

    # Non-repacked random Q4_0 weights must match signed FP32 SwiGLU reference.
    g_lo = torch.randint(-8, 8, (n, groups, 16), generator=gen, dtype=torch.int8)
    g_hi = torch.randint(-8, 8, (n, groups, 16), generator=gen, dtype=torch.int8)
    g_sc = (torch.randn((n, groups), generator=gen) * 0.05).to(torch.float16)
    u_lo = torch.randint(-8, 8, (n, groups, 16), generator=gen, dtype=torch.int8)
    u_hi = torch.randint(-8, 8, (n, groups, 16), generator=gen, dtype=torch.int8)
    u_sc = (torch.randn((n, groups), generator=gen) * 0.05).to(torch.float16)
    raw_g = _encode_q4_0_raw(torch, g_lo, g_hi, g_sc).to(device)
    raw_u = _encode_q4_0_raw(torch, u_lo, u_hi, u_sc).to(device)
    q4_0_swiglu_planar[(4,)](x_dev, raw_g, raw_u, out, k, n, 16, 128, False, False)
    torch.npu.synchronize()

    w_g = _dequant_q4_0(torch, g_lo, g_hi, g_sc)
    w_u = _dequant_q4_0(torch, u_lo, u_hi, u_sc)
    gate = w_g @ x
    up = w_u @ x
    expected = (gate * torch.sigmoid(gate)) * up
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-4, atol=1e-4)


def test_ascend_routed_q4_0_saved_grid_compatibility():
    import torch
    import torch_npu  # noqa: F401

    from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_routed_fused import (
        routed_q4_0_down_reduce,
        routed_q4_0_down_route_partials,
        routed_q4_0_gate_up_reduce_silu,
        routed_q4_0_gate_up_split_k,
    )

    device = "npu:0"
    gen = torch.Generator().manual_seed(29)
    experts, routes = 9, 8
    ids = torch.tensor([0, 2, 4, 6, 8, 1, 3, 5], dtype=torch.int32)
    ids_dev = ids.to(device)

    # Gate/up split-K: 96 logical tasks (2 banks * 8 routes * 2 tiles * 3 splits), tested with legacy grid=48 & new 96.
    width_gu, k_gu, tile_gu, k_splits = 512, 2048, 256, 3
    groups_gu = k_gu // 32
    x_gu = torch.randn((k_gu,), generator=gen, dtype=torch.float32)
    g_lo = torch.randint(-8, 8, (experts, width_gu, groups_gu, 16), generator=gen, dtype=torch.int8)
    g_hi = torch.randint(-8, 8, (experts, width_gu, groups_gu, 16), generator=gen, dtype=torch.int8)
    g_sc = (torch.randn((experts, width_gu, groups_gu), generator=gen) * 0.02).to(torch.float16)
    u_lo = torch.randint(-8, 8, (experts, width_gu, groups_gu, 16), generator=gen, dtype=torch.int8)
    u_hi = torch.randint(-8, 8, (experts, width_gu, groups_gu, 16), generator=gen, dtype=torch.int8)
    u_sc = (torch.randn((experts, width_gu, groups_gu), generator=gen) * 0.02).to(torch.float16)
    gate_bank = _pack_kmajor_bank(torch, g_lo, g_hi, g_sc, tile_gu).to(device)
    up_bank = _pack_kmajor_bank(torch, u_lo, u_hi, u_sc, tile_gu).to(device)
    x_gu_dev = x_gu.to(device)
    w_g_ref = _dequant_q4_0(torch, g_lo, g_hi, g_sc)[ids.long()]
    w_u_ref = _dequant_q4_0(torch, u_lo, u_hi, u_sc)[ids.long()]
    gate_ref = torch.einsum("rwk,k->rw", w_g_ref, x_gu)
    up_ref = torch.einsum("rwk,k->rw", w_u_ref, x_gu)
    gu_expected = (gate_ref * torch.sigmoid(gate_ref)) * up_ref

    gu_outputs = {}
    for grid in (48, 96):
        partials = torch.full((2, k_splits, routes, width_gu), float("nan"), device=device, dtype=torch.float32)
        out = torch.empty((routes, width_gu), device=device, dtype=torch.float32)
        routed_q4_0_gate_up_split_k[(grid,)](
            x_gu_dev, gate_bank, up_bank, ids_dev, partials,
            experts, width_gu, k_gu, tile_gu, k_splits,
            1, gate_bank.stride(0), up_bank.stride(0), 1,
        )
        routed_q4_0_gate_up_reduce_silu[(16,)](partials, out, routes * width_gu, k_splits, 256)
        torch.npu.synchronize()
        gu_outputs[grid] = out.cpu()
        torch.testing.assert_close(gu_outputs[grid], gu_expected, rtol=1e-4, atol=1e-4)
    assert torch.equal(gu_outputs[48], gu_outputs[96])

    # Down route partials: 128 logical tasks (8 routes * 16 tiles), tested with legacy grid=48 & new 128.
    width_dn, k_dn, tile_dn = 2048, 512, 128
    groups_dn = k_dn // 32
    x_dn = torch.randn((routes, k_dn), generator=gen, dtype=torch.float32)
    scores = torch.softmax(torch.randn((routes,), generator=gen, dtype=torch.float32), dim=0)
    d_lo = torch.randint(-8, 8, (experts, width_dn, groups_dn, 16), generator=gen, dtype=torch.int8)
    d_hi = torch.randint(-8, 8, (experts, width_dn, groups_dn, 16), generator=gen, dtype=torch.int8)
    d_sc = (torch.randn((experts, width_dn, groups_dn), generator=gen) * 0.02).to(torch.float16)
    down_bank = _pack_kmajor_bank(torch, d_lo, d_hi, d_sc, tile_dn).to(device)
    x_dn_dev, scores_dev = x_dn.to(device), scores.to(device)
    w_d_ref = _dequant_q4_0(torch, d_lo, d_hi, d_sc)[ids.long()]
    dn_expected = torch.einsum("r,rwk,rk->w", scores, w_d_ref, x_dn)

    dn_outputs = {}
    for grid in (48, 128):
        partials = torch.full((width_dn // tile_dn, routes, tile_dn), float("nan"), device=device, dtype=torch.float32)
        out = torch.empty((width_dn,), device=device, dtype=torch.float32)
        routed_q4_0_down_route_partials[(grid,)](
            x_dn_dev, down_bank, ids_dev, scores_dev, partials,
            experts, width_dn, k_dn, tile_dn, 48,
            x_dn_dev.stride(0), 1, down_bank.stride(0), 1, 1,
        )
        routed_q4_0_down_reduce[(width_dn // tile_dn,)](partials, out, tile_dn, routes, 1)
        torch.npu.synchronize()
        dn_outputs[grid] = out.cpu()
        torch.testing.assert_close(dn_outputs[grid], dn_expected, rtol=1e-4, atol=1e-4)
    assert torch.equal(dn_outputs[48], dn_outputs[128])


def test_ascend_prepare_q4_fp8_preserves_nan():
    import torch
    import torch_npu  # noqa: F401

    from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.q4_planar_gemv import (
        prepare_q4_fp8_strided,
    )

    device = "npu:0"
    x = torch.arange(64, dtype=torch.float32) * 0.1
    x[3] = float("nan")
    out = torch.zeros((64,), device=device, dtype=torch.float32)
    prepare_q4_fp8_strided[(1,)](x.to(device), out, 64, 2, True)
    torch.npu.synchronize()
    result = out.cpu()
    assert torch.isnan(result[3]).item()
    assert torch.isfinite(result[32:]).all().item()


@pytest.mark.parametrize("current_first", [False, True])
@pytest.mark.parametrize("in_place", [False, True])
def test_ascend_depthwise_conv_step1_successive_and_inplace(current_first, in_place):
    import torch
    import torch_npu  # noqa: F401
    import triton.language as tl

    from flagmega.compiler.ops.recurrent.codegen.triton.kernels.portable.depthwise_conv import (
        depthwise_state_convolution_kernel,
    )

    device = "npu:0"
    gen = torch.Generator().manual_seed(41)
    channels, kernel, dilation = 130, 4, 1
    history_size = (kernel - 1) * dilation
    weight = torch.randn((channels, kernel), generator=gen, dtype=torch.float32)
    history = torch.randn((channels, history_size), generator=gen, dtype=torch.float32)
    w_dev = weight.to(device)
    hist_dev = history.clone().to(device)
    ref_hist = history.clone()

    for _ in range(2):
        src = torch.randn((1, channels), generator=gen, dtype=torch.float32)
        src_dev = src.to(device)
        out_dev = torch.empty((1, channels), device=device, dtype=torch.float32)
        upd_dev = hist_dev if in_place else torch.empty_like(hist_dev)
        grid = ((channels + 63) // 64,)
        depthwise_state_convolution_kernel[grid](
            src_dev, w_dev, hist_dev, out_dev, upd_dev, 1,
            channels, history_size, kernel, dilation,
            history_size, 1, history_size, 1, channels, 1, kernel, 1, channels, 1,
            tl.float32, False, False, current_first,
        )
        torch.npu.synchronize()

        window = torch.cat((ref_hist, src.T), dim=1)
        taps = [window[:, (t + kernel - 1) % kernel if current_first else t] for t in range(kernel)]
        expected_out = sum(
            taps[t] * weight[:, (t + kernel - 1) % kernel if current_first else t] for t in range(kernel)
        ).unsqueeze(0)
        expected_out = expected_out * torch.sigmoid(expected_out)
        expected_hist = window[:, 1:].clone()
        torch.testing.assert_close(out_dev.cpu(), expected_out, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(upd_dev.cpu(), expected_hist, rtol=0.0, atol=0.0)
        hist_dev = upd_dev
        ref_hist = expected_hist
