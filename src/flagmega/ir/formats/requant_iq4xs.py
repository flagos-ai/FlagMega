# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline IQ4_XS encoding of packed GGML rows."""


def requantize_iq4xs(weight, encoding, *, chunk_rows=256):
    """Convert complete GGML Q5_K/Q6_K rows to GGML IQ4_XS storage."""
    import numpy as np
    from gguf.quants import IQ4_NL, Q5_K, Q6_K

    decoder, block_bytes = {"Q5_K": (Q5_K, 176), "Q6_K": (Q6_K, 210)}[encoding]
    if weight.ndim != 2 or weight.dtype != np.uint8 or weight.shape[1] % block_bytes or chunk_rows < 1:
        raise ValueError("IQ4_XS requantization requires complete UINT8 GGML rows and a positive chunk size.")

    levels = np.asarray(IQ4_NL.kvalues, dtype=np.float32)
    # The cutoffs are half-integers. A clipped, doubled floor is enough
    # to index the nearest-code table without a broadcast over all 16 levels.
    thresholds = (levels[:-1] + levels[1:]) / 2
    lookup = np.searchsorted(thresholds, np.arange(-256, 257) / 2, side="right").astype(np.uint8)

    def nearest(values, scale):
        inverse = np.divide(2, scale, out=np.zeros_like(scale), where=scale != 0)
        index = np.floor(np.clip(values * inverse[..., None], -256, 256)).astype(np.int16)
        return lookup[index + 256]

    def least_squares(values, basis, axis, fallback):
        norm = np.sum(basis * basis, axis=axis)
        return np.divide(np.sum(values * basis, axis=axis), norm, out=fallback.copy(), where=norm != 0)

    width = weight.shape[1] // block_bytes
    output = np.empty((weight.shape[0], width * 136), dtype=np.uint8)
    for start in range(0, len(weight), chunk_rows):
        source = np.ascontiguousarray(weight[start : start + chunk_rows]).reshape(-1, block_bytes)
        values = decoder.dequantize_blocks(source).reshape(-1, 8, 32)
        if not np.isfinite(values).all():
            raise ValueError("Cannot requantize non-finite GGML weights.")
        peak = np.max(np.abs(values), axis=-1) / np.float32(120)
        best_scale = np.zeros_like(peak)
        best_error = np.full_like(peak, np.inf)
        for factor in (1.0, -1.0, 0.85, -0.85, 1.15, -1.15):
            scale = peak * np.float32(factor)
            scale = least_squares(values, levels[nearest(values, scale)], -1, scale)
            error = np.sum((values - scale[..., None] * levels[nearest(values, scale)]) ** 2, axis=-1)
            best_scale = np.where(error < best_error, scale, best_scale)
            best_error = np.minimum(error, best_error)

        def half_scale(d):
            return np.where(d == 0, 0, np.clip(d, 2**-24, 65504)).astype("<f2")

        def choose_codes(d, best_scale, peak, values):
            step = d.astype(np.float32)[:, None]
            ratio = np.divide(np.abs(best_scale), step, out=np.zeros_like(best_scale), where=step != 0)
            minimum = np.floor(ratio).astype(np.int32)
            best = np.full_like(peak, np.inf)
            selected = np.zeros(peak.shape, dtype=np.int8)
            for sign in (1, -1):
                for offset in (0, 1):
                    scales = np.clip(sign * (minimum + offset), -32, 31).astype(np.int8)
                    scale = scales * step
                    error = np.sum((values - scale[..., None] * levels[nearest(values, scale)]) ** 2, axis=-1)
                    selected = np.where(error < best, scales, selected)
                    best = np.minimum(error, best)
            return selected, np.sum(best, axis=-1)

        d = half_scale(np.max(np.maximum(best_scale / 31, -best_scale / 32), axis=-1))
        scales, error = choose_codes(d, best_scale, peak, values)
        codes = nearest(values, scales * d.astype(np.float32)[:, None])
        basis = scales[..., None] * levels[codes]
        refined_d = half_scale(least_squares(values, basis, (1, 2), d.astype(np.float32)))
        refined_scales, refined_error = choose_codes(refined_d, best_scale, peak, values)
        scales = np.where((refined_error < error)[:, None], refined_scales, scales)
        d = np.where(refined_error < error, refined_d, d).astype("<f2")
        codes = nearest(values, scales * d.astype(np.float32)[:, None])

        packed = output[start : start + chunk_rows].reshape(-1, 136)
        packed[:, :2] = d.view(np.uint8).reshape(-1, 2)
        biased = (scales + 32).astype(np.uint8)
        high = np.bitwise_or.reduce((biased.astype(np.uint16) >> 4) << np.arange(0, 16, 2, dtype=np.uint16), axis=1)
        packed[:, 2] = high & 255
        packed[:, 3] = high >> 8
        packed[:, 4:8] = (biased[:, ::2] & 15) | ((biased[:, 1::2] & 15) << 4)
        packed[:, 8:] = (codes[..., :16] | (codes[..., 16:] << 4)).reshape(-1, 128)
    return output
