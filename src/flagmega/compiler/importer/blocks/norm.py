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
    result = F.nn.rms_norm(wide, scale, epsilon=epsilon, weight_bias=0)
    if zero_bias is not None:
        bias = F.tensors.broadcast_to(F.tensors.cast(zero_bias, "float32"), shape=result.type.shape)
        result = F.math.add(result, bias)
    return F.tensors.cast(result, output_dtype, name=name)
