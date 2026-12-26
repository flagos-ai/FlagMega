# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hc pre values."""

from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.ir.ops.nn.residual.hc_pre_types import _TILED_F16


def _numpy_f32(value, np):
    if value.dtype == np.uint16:
        return (value.astype(np.uint32) << 16).view(np.float32)
    return value.astype(np.float32, copy=False)


def _numpy_bf16(value, np):
    bits = value.view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def _numpy_sigmoid(value, np):
    # Use a bounded exponential for both signs.
    magnitude = np.exp(-np.abs(value))
    inverse = 1 / (1 + magnitude)
    return np.where(value >= 0, inverse, magnitude * inverse)


def _decode_planar(weight, context, k, tile=None, layout="legacy"):
    rows = weight.shape[0]
    groups = k // 32
    code_count = rows * groups * 16
    code_bytes = code_count * (2 if layout == _TILED_F16 else 1)
    codes, scales = weight.flatten().split((code_bytes, rows * groups * 2))
    if layout == _TILED_F16:
        codes = (codes.view(context.torch.float16) - 256).to(context.torch.uint8)
    if tile is not None:
        codes = codes.reshape(rows // tile, groups, 16, tile).permute(0, 3, 1, 2)
        scales = scales.reshape(rows // tile, groups, tile, 2).permute(0, 2, 1, 3)
    blocks = context.torch.cat((scales.reshape(rows, groups, 2), codes.reshape(rows, groups, 16)), dim=2)
    return decode_native_rows(blocks.flatten(1), "Q4_0")
