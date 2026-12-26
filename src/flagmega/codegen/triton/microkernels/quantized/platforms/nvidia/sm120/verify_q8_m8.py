# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton verify q8 m8."""

import triton as tr
import triton.language as tl
from triton.language.extra import libdevice


@tr.jit
def _word_codes(codes, GROUPS: tl.constexpr):
    bytes4 = tl.reshape(codes.to(tl.int32) & 255, (GROUPS, 8, 4)).to(tl.uint32)
    shift = tl.arange(0, 4)[None, None, :] * 8
    return tl.sum(bytes4 << shift, 2).to(tl.int32)


@tr.jit
def _load4_i32(ptr, PURE: tl.constexpr = True):
    return tl.inline_asm_elementwise(
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l", [ptr], dtype=(tl.int32, tl.int32, tl.int32, tl.int32), is_pure=PURE, pack=1,
    )


@tr.jit
def _load4_f32(ptr, PURE: tl.constexpr = True):
    return tl.inline_asm_elementwise(
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l", [ptr], dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=PURE, pack=1,
    )


@tr.jit
def _load_quad_codes(codes, chunk, lane, quad=None):
    ptr = codes + chunk * 256 + lane * 4
    if quad is None:
        return _load4_i32(ptr) + _load4_i32(ptr + 128)
    else:
        return _load4_i32(ptr + quad * 128)


@tr.jit
def _scale_half(word, HALF: tl.constexpr):
    return (word.to(tl.uint32) >> (16 * HALF)).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@tr.jit
def _load_quad_scales(scales, group, quad=None):
    ptr = scales.to(tl.pointer_type(tl.int32)) + group * 4
    if quad is None:
        words = _load4_i32(ptr)
    else:
        ptr += quad * 2
        words = tl.load(ptr), tl.load(ptr + 1)
    result = ()
    for t in tl.static_range(2 * len(words)):
        result += (_scale_half(words[t // 2], t % 2),)
    return result


@tr.jit
def q6_k_q8_1_prepare_m8(x, codes, scales, K: tl.constexpr, tokens=8, GROUPS: tl.constexpr = 1):
    """Round GGML activations and interleave their words by token quad."""
    chunk = tl.program_id(0)
    token = tl.arange(0, 8)
    col = tl.arange(0, 128)
    base = tl.program_id(1) * 8 if GROUPS > 1 else 0
    if GROUPS > 1 and base >= tokens:
        return
    values = tl.load(x + (base + token[:, None]) * K + chunk * 128 + col[None, :],
                     base + token[:, None] < tokens, 0).to(tl.float32)
    codes += base * (K // 4)
    scales += base * (K // 32)
    groups = values.reshape(32, 32)
    d = tl.max(tl.abs(groups), 1) * (1.0 / 127.0)
    q8 = libdevice.round(groups / tl.where(d > 0.0, d, 1.0)[:, None])
    words = _word_codes(q8, 32).reshape(8, 32)
    index = chunk * 256 + (token[:, None] // 4) * 128 + tl.arange(0, 32)[None, :] * 4 + token[:, None] % 4
    tl.store(codes + index, words)
    group = chunk * 4 + tl.arange(0, 4)
    tl.store(scales + group[None, :] * 8 + token[:, None], d.reshape(8, 4).to(tl.float16))


@tr.jit
def _store_q8_1_m8(c0, c1, c2, c3, codes, scales, token, chunk, WORDS: tl.constexpr):
    # Each group owns eight words. Match the standalone prepare's FP32
    # division and round-away-from-zero before storing the FP16 scale.
    peak = tl.maximum(tl.maximum(tl.abs(c0), tl.abs(c1)), tl.maximum(tl.abs(c2), tl.abs(c3)))
    d = tl.max(peak.reshape(WORDS // 8, 8), 1) * (1.0 / 127.0)
    divisor = tl.broadcast_to(tl.where(d > 0.0, d, 1.0)[:, None], (WORDS // 8, 8)).reshape(WORDS)
    q0 = libdevice.round(c0 / divisor).to(tl.int32) & 255
    q1 = libdevice.round(c1 / divisor).to(tl.int32) & 255
    q2 = libdevice.round(c2 / divisor).to(tl.int32) & 255
    q3 = libdevice.round(c3 / divisor).to(tl.int32) & 255
    word = chunk * WORDS + tl.arange(0, WORDS)
    index = (word // 32) * 256 + (token // 4) * 128 + (word % 32) * 4 + token % 4
    tl.store(codes + index, q0 | (q1 << 8) | (q2 << 16) | (q3 << 24))
    tl.store(scales + (chunk * (WORDS // 8) + tl.arange(0, WORDS // 8)) * 8 + token, d.to(tl.float16))


@tr.jit
def _store_q8_1_rows_m8(values, words, scales, tokens, columns, live, ROWS: tl.constexpr,
                        WIDTH: tl.constexpr, PACKED_WIDTH: tl.constexpr = 0):
    """Publish complete 32-column groups from contiguous FP32 tiles."""
    groups = values.reshape(ROWS * (WIDTH // 32), 32)
    d = tl.max(tl.abs(groups), 1) * (1.0 / 127.0)
    q = libdevice.round(groups / tl.where(d > 0.0, d, 1.0)[:, None])
    packed = _word_codes(q, ROWS * (WIDTH // 32)).reshape(ROWS, WIDTH // 4)
    word = columns // 4 + tl.arange(0, WIDTH // 4)
    if len(word.shape) == 1:
        word = word[None, :]
    if PACKED_WIDTH:
        words += tokens[:, None] // 8 * (2 * PACKED_WIDTH)
        scales += tokens[:, None] // 8 * (PACKED_WIDTH // 4)
        tokens = tokens % 8
    index = (word // 32) * 256 + (tokens[:, None] // 4) * 128 + (word % 32) * 4 + tokens[:, None] % 4
    tl.store(words + index, packed, live[:, None])
    group = columns // 32 + tl.arange(0, WIDTH // 32)
    if len(group.shape) == 1:
        group = group[None, :]
    tl.store(scales + group * 8 + tokens[:, None], d.reshape(ROWS, WIDTH // 32).to(tl.float16), live[:, None])


def require_spill_free(*kernels):
    """Check the resources of the loaded CUDA functions."""
    for kernel in kernels:
        if kernel is not None and kernel.n_spills != 0:
            raise RuntimeError(f"{kernel.name} reports {kernel.n_spills} register spills")
