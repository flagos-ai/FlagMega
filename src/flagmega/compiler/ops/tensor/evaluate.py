# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for quantized operators."""

from __future__ import annotations

from functools import lru_cache
from math import prod

from flagmega.compiler.core.evaluator.providers.registry import (
    register_evaluator_helper,
    register_weight_transform,
)
from flagmega.errors import EvaluationError
from flagmega.ir.formats.nvfp4 import quantize_activation
from flagmega.ir.formats.quantized import BLOCK_BYTES
from flagmega.ir.formats.weight_storage import (
    NVFP4_BLOCK_K,
    NVFP4_GLOBAL_SCALE,
    Q6_K_BYTES,
    Q6_K_ELEMENTS,
)


@register_evaluator_helper
def quantize_int8_blocks(values, scale_dtype, rounding):
    """Quantize FP32 blocks and return signed codes with their stored scales."""
    import torch

    amax = values.abs().amax(dim=-1, keepdim=True)
    if rounding == "default":
        scale = amax / 127.0
        scale = torch.where(scale > 0, scale, 1.0)
        codes = (values / scale).round().clamp(-127, 127)
        return codes.to(torch.int8), scale.to(scale_dtype)

    # Use FP32 division as in the converter, including at rounding ties.
    scale = amax / values.new_full((), 127.0)
    stored = scale.to(scale_dtype)
    if rounding == "hc8":
        scale = stored.float()
    safe_scale = torch.where(scale > 0, scale, 1.0)
    if rounding == "ggml_q8_0":
        normalized = values * torch.reciprocal(safe_scale)
        codes = normalized.sign() * (normalized.abs() + 0.5).floor()
    else:
        codes = (values / safe_scale).round().clamp(-127, 127)
    codes = torch.where(scale > 0, codes, 0.0)
    return codes.to(torch.int8), stored


@register_weight_transform("int8")
def evaluate_pack_int8_weight(cls, node, arguments, context):
    torch = context.torch
    options = node.attrs.get("options", node.attrs)
    weight = arguments[0]
    n, k = weight.shape
    block = options["block_k"]
    groups = -(-k // block)
    codes = torch.empty((n, k), dtype=torch.uint8, device=weight.device)
    scales = torch.empty((n, groups), dtype=getattr(torch, options.get("scale_dtype", "float32")),
                         device=weight.device)
    rows = max(1, (1 << 20) // (groups * block))
    for first in range(0, n, rows):
        last = min(n, first + rows)
        source = weight[first:last].float()
        if k % block:
            source = torch.nn.functional.pad(source, (0, groups * block - k))
        values = source.reshape(last - first, groups, block)
        quantized, scale = quantize_int8_blocks(values, scales.dtype, options.get("rounding", "default"))
        codes[first:last].copy_(quantized.view(torch.uint8).reshape(last - first, -1)[:, :k])
        scales[first:last].copy_(scale.squeeze(-1))
    bit_planes = options.get("bit_planes")
    if bit_planes == "dp4a_3_3_2":
        nb = k // 32
        u = codes.to(torch.int32).reshape(n, nb, 8, 4)
        g2_shifts = torch.arange(4, dtype=torch.int32, device=weight.device).reshape(1, 1, 1, 4, 1) * 2
        g1_shifts = torch.arange(8, dtype=torch.int32, device=weight.device).reshape(1, 1, 8, 1)
        b_shifts = torch.arange(4, dtype=torch.int32, device=weight.device).reshape(1, 1, 1, 4) * 8

        def _pack2(shift):
            vals = ((u >> shift) & 3).reshape(n, nb, 2, 4, 4)
            byte_vals = (vals << g2_shifts).sum(dim=3, dtype=torch.int32)
            return (byte_vals << b_shifts).sum(dim=3, dtype=torch.int32).view(torch.uint8).reshape(-1)

        def _pack1(shift):
            byte_vals = (((u >> shift) & 1) << g1_shifts).sum(dim=2, dtype=torch.int32)
            return (byte_vals << b_shifts.reshape(1, 1, 4)).sum(dim=2, dtype=torch.int32).view(torch.uint8).reshape(-1)

        codes = torch.cat((_pack2(6), _pack1(5), _pack1(4), _pack2(2), _pack2(0))).reshape(n, k)
    elif bit_planes:
        planes = []
        for bits, shift in ((4, 4), (2, 2), (2, 0)):
            group = 8 // bits
            shifts = torch.arange(group, dtype=torch.uint8, device=weight.device) * bits
            fields = (codes.reshape(n, k // group, group) >> shift) & ((1 << bits) - 1)
            planes.append((fields << shifts).sum(-1, dtype=torch.int32).to(torch.uint8).flatten())
        codes = torch.cat(planes).reshape(n, k)
    return codes, scales


@lru_cache(maxsize=1)
def _error_table():
    import numpy as np

    bf16 = (np.arange(0x7F80, dtype=np.uint32) << 16).view(np.float32)
    fp8_codes = np.arange(127, dtype=np.int32)
    exponent = fp8_codes >> 3
    fraction = (fp8_codes & 7).astype(np.float32) / 8
    scales = np.where(exponent, np.ldexp(1 + fraction, exponent - 7), fraction * 2**-6)
    scales *= NVFP4_GLOBAL_SCALE
    magnitudes = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=np.float32)
    midpoints = ((magnitudes[:-1] + magnitudes[1:]) / 2)[None, :] * scales[:, None]
    codes = np.zeros((len(scales), len(bf16)), dtype=np.uint8)
    for index, boundary in enumerate(midpoints.T):
        comparison = np.greater_equal if index % 2 else np.greater
        codes += comparison(bf16[None, :], boundary[:, None])
    codes[0] = 0
    with np.errstate(over="ignore"):
        errors = np.square(bf16[None, :] - magnitudes[codes] * scales[:, None])
    return scales, codes, errors


def _pack_min_error(weight, torch):
    import numpy as np

    n, k = weight.shape
    packed = np.empty((n, k // 2), dtype=np.uint8)
    scale_codes = np.empty((n, k // NVFP4_BLOCK_K), dtype=np.uint8)
    scales, codes, errors = _error_table()
    rows = max(1, (1 << 18) // k)
    for first in range(0, n, rows):
        last = min(n, first + rows)
        raw = weight[first:last].contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
        raw = raw.reshape(last - first, -1, NVFP4_BLOCK_K)
        magnitude = raw & 0x7FFF
        max_bits = magnitude.max(axis=-1)
        if max_bits.max() >= 0x7F80:
            raise EvaluationError("PackNvfp4Weight requires finite weights for MSE scale fitting.")
        maximum = (max_bits.astype(np.uint32) << 16).view(np.float32)
        nominal = np.searchsorted(scales, maximum / 6).clip(0, 126)
        best = nominal.copy()
        loss = errors[best[..., None], magnitude].sum(axis=-1)
        # A nearby smaller scale may clip the largest value while improving the
        # whole block. Keep the best representable scale and round codes to even.
        for offset in (-7, -5, -3, -2, -1, 1, 2):
            trial = (nominal + offset).clip(0, 126)
            trial_loss = errors[trial[..., None], magnitude].sum(axis=-1)
            better = trial_loss < loss
            best = np.where(better, trial, best)
            loss = np.where(better, trial_loss, loss)
        selected = codes[best[..., None], magnitude] | (raw >> 15).astype(np.uint8) << 3
        packed[first:last] = (selected[..., ::2] | selected[..., 1::2] << 4).reshape(last - first, -1)
        scale_codes[first:last] = best
    return torch.from_numpy(packed).to(weight.device), torch.from_numpy(scale_codes).to(weight.device)


@register_weight_transform("nvfp4")
def evaluate_pack_nvfp4_weight(cls, node, arguments, context):
    torch = context.torch
    options = node.attrs.get("options", node.attrs)
    weight = arguments[0]
    if options.get("scale_policy") == "mse":
        return _pack_min_error(weight, torch)
    n, k = weight.shape
    codes = torch.empty((n, k // 2), dtype=torch.uint8, device=weight.device)
    scales = torch.empty((n, k // NVFP4_BLOCK_K), dtype=torch.uint8, device=weight.device)
    amax = torch.full((), 2688.0 * NVFP4_GLOBAL_SCALE, dtype=torch.float32, device=weight.device)
    rows = max(1, (1 << 20) // k)
    for first in range(0, n, rows):
        last = min(n, first + rows)
        packed, block_scales, _ = quantize_activation(weight[first:last], amax)
        codes[first:last].copy_(packed)
        scales[first:last].copy_(block_scales)
    return codes, scales


def _least_squares_group_scales(values, torch):
    """Fit a signed scale to the six-bit grid for each group of 16 weights."""
    peaks = values.abs().argmax(dim=-1, keepdim=True)
    extreme = values.gather(-1, peaks)
    inverse = torch.where(extreme != 0, -32 / extreme, 0)
    codes = (values * inverse).round().clamp_(-32, 31)
    products = (values * codes).sum(dim=-1, dtype=torch.float64)
    squares = codes.square().sum(dim=-1).clamp_min_(1)
    return products / squares


@register_weight_transform("q4_0x8")
def evaluate_pack_q4_0x8_weight(cls, node, arguments, context):
    torch = context.torch
    weight = arguments[0]
    packed = torch.empty_like(weight)
    rows, output = weight.reshape(-1, weight.shape[-1]), packed.reshape(-1, weight.shape[-1])
    step = max(1, (1 << 26) // weight.shape[-1])
    for first in range(0, rows.shape[0], step):
        blocks = rows[first:first + step].reshape(-1, 8, BLOCK_BYTES["Q4_0"])
        # Q4_0 bytes pair value j with j + 16; regroup them as 32 codes per group.
        codes = torch.cat((blocks[..., 2:] & 15, blocks[..., 2:] >> 4), dim=-1)
        merged = codes[:, 0::2] | (codes[:, 1::2] << 4)
        output[first:first + step] = torch.cat(
            (blocks[..., :2].reshape(-1, 16), merged.reshape(-1, 128)), dim=-1).reshape(-1, weight.shape[-1])
    return packed


@register_weight_transform("planar_q4_0")
def evaluate_pack_planar_q4_0_weight(cls, node, arguments, context):
    torch = context.torch
    options = node.attrs.get("options", node.attrs)
    layout = options["layout"]
    raw = arguments[0].contiguous()
    rows, row_bytes = raw.shape
    groups = row_bytes // BLOCK_BYTES["Q4_0"]
    blocks = raw.reshape(rows, groups, BLOCK_BYTES["Q4_0"])
    scales = blocks[..., :2]
    codes = blocks[..., 2:]
    if layout == "matrix":
        flat = torch.cat((codes.reshape(-1), scales.reshape(-1)))
        return flat.reshape(rows, groups * BLOCK_BYTES["Q4_0"]).contiguous()
    tile_n = int(options["tile_n"])
    tiles = rows // tile_n
    tiled_codes = codes.reshape(tiles, tile_n, groups, 16).permute(0, 2, 3, 1).contiguous()
    tiled_scales = scales.reshape(tiles, tile_n, groups, 2).permute(0, 2, 1, 3).contiguous()
    if layout == "tiled_transposed_f16_codes":
        encoded = tiled_codes.to(torch.float16).add_(256.0).contiguous().view(torch.uint8)
        out_bytes = 2 * (BLOCK_BYTES["Q4_0"] - 2) + 2
        flat = torch.cat((encoded.reshape(-1), tiled_scales.reshape(-1)))
        return flat.reshape(rows, groups * out_bytes).contiguous()
    flat = torch.cat((tiled_codes.reshape(-1), tiled_scales.reshape(-1)))
    return flat.reshape(rows, groups * BLOCK_BYTES["Q4_0"]).contiguous()


@register_weight_transform("q6_k")
def evaluate_pack_q6_k_weight(cls, node, arguments, context):
    torch = context.torch
    weight = arguments[0]
    n, k = weight.shape
    groups = k // Q6_K_ELEMENTS
    packed = torch.empty((n, groups, Q6_K_BYTES), dtype=torch.uint8, device=weight.device)
    rows = max(1, (1 << 20) // k)
    for first in range(0, n, rows):
        last = min(first + rows, n)
        values = weight[first:last].float().reshape(last - first, groups, 16, 16)
        steps = _least_squares_group_scales(values, torch)
        extreme = steps.gather(-1, steps.abs().argmax(dim=-1, keepdim=True))
        block_scale = extreme / 127
        factor = block_scale.to(torch.float16)
        if not torch.isfinite(factor).all():
            raise EvaluationError("PackQ6KWeight requires finite FP16 block scales.")
        multiplier = (steps / torch.where(block_scale != 0, block_scale, 1)).round().clamp(-128, 127)
        effective_scale = (factor.float() * multiplier)[..., None]
        divisor = torch.where(effective_scale != 0, effective_scale, 1)
        codes = (torch.where(effective_scale != 0, values / divisor, 0).round()
                 .clamp(-32, 31).add(32).to(torch.uint8))
        # Each half-block stores four 32-code lanes. Two lanes share a
        # low-nibble byte and all four share a high-bit byte.
        a, b, c, d = codes.reshape(last - first, groups, 2, 4, 32).unbind(-2)
        low = torch.stack(((a & 15) | ((c & 15) << 4), (b & 15) | ((d & 15) << 4)), dim=-2)
        high = (a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((d >> 4) << 6)
        packed[first:last, :, :128] = low.reshape(last - first, groups, 128)
        packed[first:last, :, 128:192] = high.reshape(last - first, groups, 64)
        packed[first:last, :, 192:208] = multiplier.to(torch.int8).view(torch.uint8)
        packed[first:last, :, 208:] = factor.contiguous().view(torch.uint8)
    return packed.reshape(n, groups * Q6_K_BYTES)


@register_weight_transform("fp8_pow2")
def evaluate_requantize_block_scaled_fp8(cls, node, arguments, context):
    torch = context.torch
    options = node.attrs.get("options", node.attrs)
    weight, old_scale = arguments
    bn, bk = int(options["block_n"]), int(options["block_k"])
    n, k = weight.shape[-2:]
    ng, kg = (n + bn - 1) // bn, (k + bk - 1) // bk
    new_weight = torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
    new_scale = torch.empty(old_scale.shape, dtype=old_scale.dtype, device=old_scale.device)
    if weight.numel() == 0:
        return new_weight, new_scale
    batches = prod(weight.shape[:-2])
    source = weight.reshape(batches, n, k)
    scales = old_scale.reshape(batches, ng, kg)
    codes_out = new_weight.reshape(batches, n, k)
    scales_out = new_scale.reshape(batches, ng, kg)
    # Bound wide intermediates to approximately one million scalars even
    # for an expert bank. Output codes/scales are the only full-size data.
    block_rows = max(1, (1 << 20) // (bn * kg * bk))
    for batch in range(batches):
        for first in range(0, ng, block_rows):
            last = min(first + block_rows, ng)
            begin, end = first * bn, min(last * bn, n)
            expanded = scales[batch, first:last].repeat_interleave(bn, 0).repeat_interleave(bk, 1)
            wide = source[batch, begin:end].float() * expanded[:end - begin, :k]
            wide = torch.nn.functional.pad(wide, (0, kg * bk - k, 0, (last - first) * bn - (end - begin)))
            blocks = wide.reshape(last - first, bn, kg, bk)
            amax = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(options["minimum_amax"])
            if options.get("scale_division", "rn") == "reciprocal_multiply":
                linear_scale = amax * amax.new_tensor(1. / 448.)
            else:
                # A device tensor divisor preserves true FP32 division.
                linear_scale = amax / amax.new_tensor(448.)
            target_scale = torch.pow(2., torch.ceil(torch.log2(linear_scale)))
            quantized = (blocks / target_scale).to(torch.float8_e4m3fn)
            codes_out[batch, begin:end].copy_(quantized.reshape((last - first) * bn, kg * bk)[:end - begin, :k])
            scales_out[batch, first:last].copy_(target_scale.reshape(last - first, kg))
    return new_weight, new_scale
