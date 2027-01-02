# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for norm operators."""

from __future__ import annotations

import math

from flagmega.compiler.core.evaluator.providers.registry import register_evaluator
from flagmega.compiler.core.evaluator.providers.tensor_helpers import norm_stats_value
from flagmega.ir.ops.compute_profile import require_host_reference
from flagmega.ir.ops.nn.norm.norm_common import (
    norm_apply_value,
)
from flagmega.ir.ops.nn.norm.rms_norm import rms_norm
from flagmega.ir.types.axis import normalize_axis


@register_evaluator("nn.layer_norm")
def evaluate_layer_norm(cls, node, arguments, context):
    del context
    value = cls.value.read(arguments)
    if node.attrs.get("variance_mode") == "centered":
        axis = normalize_axis(int(node.attrs["axis"]), value.ndim)
        dims = tuple(range(axis, value.ndim))
        centered = value - value.mean(dim=dims, keepdim=True)
        rstd = (centered.square().mean(dim=dims, keepdim=True) + float(node.attrs["epsilon"])).rsqrt()
        return centered * rstd * cls.scale.read(arguments) + cls.bias.read(arguments)
    stats = norm_stats_value(
        value,
        axis=int(node.attrs["axis"]),
        use_mean=bool(node.attrs["use_mean"]),
    )
    return norm_apply_value(
        value,
        stats,
        cls.scale.read(arguments),
        cls.bias.read(arguments),
        axis=int(node.attrs["axis"]),
        epsilon=float(node.attrs["epsilon"]),
        use_mean=bool(node.attrs["use_mean"]),
        round_before_scale=bool(node.attrs.get("round_before_scale", False)),
    )


@register_evaluator("nn.rms_norm")
def evaluate_rms_norm(cls, node, arguments, context):
    require_host_reference(node)
    return rms_norm(
        cls.value.read(arguments),
        cls.weight.read(arguments),
        epsilon=float(cls.epsilon.read(arguments, node.attrs)),
        weight_bias=float(cls.weight_bias.read(arguments, node.attrs)),
    )


@register_evaluator("nn.l2_normalization")
def evaluate_l2_normalization(cls, node, arguments, context):
    torch = context.torch
    value = cls.value.read(arguments)
    wide = value.float()
    group = node.attrs.get("reduction_group_size", 1)
    if group == 1:
        square_sum = wide.square().sum(dim=node.attrs["axes"], keepdim=True)
    else:
        axes = tuple(normalize_axis(axis, value.ndim) for axis in node.attrs["axes"])
        outer = tuple(axis for axis in range(value.ndim) if axis not in axes)
        order = (*outer, *axes)
        outer_shape = tuple(value.shape[axis] for axis in outer)
        capacity = math.prod(value.shape[axis] for axis in axes)
        grouped = wide.permute(order).reshape(*outer_shape, capacity // group, group)
        total = torch.zeros_like(grouped[..., 0])
        for column in range(group):
            total = total + grouped[..., column].square()
        count = total.shape[-1]
        tile = 1 << (count - 1).bit_length()
        total = torch.nn.functional.pad(total, (0, tile - count))
        lanes = torch.arange(tile, device=total.device)
        mask = tile // 2
        while mask:
            total = total + total.index_select(-1, lanes ^ mask)
            mask //= 2
        square_sum = total[..., :1].reshape(*outer_shape, *((1,) * len(axes)))
        square_sum = square_sum.permute(tuple(order.index(axis) for axis in range(value.ndim)))
    epsilon = node.attrs["epsilon"]
    stabilized = square_sum + epsilon if node.attrs["epsilon_mode"] == "add" else square_sum.clamp_min(epsilon)
    if value.is_cuda and node.attrs.get("math_mode", "fast") == "fast":
        from flagmega.compiler.core.evaluator.math_ref.fp_emulation.l2 import normalize
        return normalize(wide, stabilized,
                         reciprocal=node.attrs["division_mode"] == "reciprocal_multiply").to(value.dtype)
    denominator = torch.sqrt(stabilized)
    result = (wide * (1. / denominator) if node.attrs["division_mode"] == "reciprocal_multiply"
              else wide / denominator)
    return result.to(value.dtype)
