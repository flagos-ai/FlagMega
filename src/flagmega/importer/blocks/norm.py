# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Normalization blocks with explicit affine and rounding conventions."""

from flagmega.ir import F


def rms_norm(builder, value, weight, output_type, *, epsilon, name, weight_bias=0.0):
    return builder.call(
        "nn.rms_norm", [value, weight], output_type, id=name,
        attrs={"epsilon": epsilon, "weight_bias": weight_bias},
    )


def wide_rms_norm(value, weight, epsilon, *, name, output_dtype="bfloat16", add_one=True, zero_bias=None):
    """Apply a direct or zero-centered gamma using float32 statistics."""
    wide = F.tensors.cast(value, "float32")
    scale = F.tensors.cast(weight, "float32")
    if add_one:
        scale = F.math.add(scale, F.builtin.splat_const(scale.type, 1.0))
    stats = F.nn.norm_stats(wide, axis=-1, use_mean=False)
    bias = F.builtin.splat_const(scale.type, 0.0) if zero_bias is None else zero_bias
    return F.nn.norm_apply(
        value, stats, scale, bias, axis=-1, epsilon=epsilon, use_mean=False,
        round_before_scale=False, output_dtype=output_dtype, name=name,
    )
