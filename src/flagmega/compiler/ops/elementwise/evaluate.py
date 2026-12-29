# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for elementwise operators."""

from __future__ import annotations

from flagmega.compiler.core.evaluator.providers.registry import register_evaluator


@register_evaluator("nn.softmax")
def evaluate_softmax(cls, node, arguments, context):
    value = cls.value.read(arguments)
    wide = value.float()
    if node.attrs.get("causal"):
        mask = context.torch.ones_like(wide, dtype=context.torch.bool).triu(1)
        wide = wide.masked_fill(mask, -float("inf"))
    return wide.softmax(dim=node.attrs["axis"]).to(value.dtype)


@register_evaluator("nn.elu")
def evaluate_elu(cls, node, arguments, context):
    from flagmega.compiler.core.evaluator.providers.tensor_helpers import reference_torch

    value = cls.value.read(arguments)
    return reference_torch().nn.functional.elu(value.float()).to(value.dtype)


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
