# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for convolution operators."""

from __future__ import annotations

from flagmega.compiler.core.evaluator.providers.registry import register_evaluator


@register_evaluator("nn.conv2d")
def evaluate_conv2d(cls, node, arguments, context):
    from flagmega.compiler.core.evaluator.providers.tensor_helpers import reference_torch

    torch = reference_torch()
    value = cls.value.read(arguments)
    weight = cls.weight.read(arguments)
    bias = cls.bias.read(arguments)
    x = value.float().permute(2, 0, 1).unsqueeze(0)
    w = weight.float().permute(3, 2, 0, 1).contiguous()
    y = torch.nn.functional.conv2d(
        x, w, bias.float(), stride=tuple(node.attrs["stride"]), padding=tuple(node.attrs["padding"]),
    )[0].permute(1, 2, 0).contiguous()
    return y.to(value.dtype)
