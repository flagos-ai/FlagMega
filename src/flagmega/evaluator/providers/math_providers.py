# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference handlers for math operations."""

from __future__ import annotations


def evaluate_silu(cls, node, arguments, context):
    value = cls.value.read(arguments)
    if value.is_cuda and context.torch.version.hip is None and node.attrs.get("math_mode") == "accurate":
        from flagmega.evaluator.cuda_activation_math import accurate_silu
        return accurate_silu(value)
    return context.torch.nn.functional.silu(value)


def evaluate_iq4_q8_common(cls,node,arguments,context):
    from flagmega.evaluator.math_ref.quantized.iq4_xs_q8_1 import evaluate_consumer
    return evaluate_consumer(node,arguments,context)


def evaluate_q8_1_prepare(cls,node,arguments,context):
    from flagmega.evaluator.math_ref.quantized.iq4_xs_q8_1 import evaluate_prepare
    return evaluate_prepare(node,arguments[0],context)


def evaluate_q6_k_q8_1_prepare(cls, node, arguments, context):
    """Pack signed Q8 codes followed by the half-rounded FP32 scales."""
    torch = context.torch
    value = cls.value.read(arguments)
    groups = value.reshape(value.shape[0], -1, 32)
    scale = groups.abs().amax(dim=-1, keepdim=True) * (1.0 / 127.0)
    normalized = groups / torch.where(scale > 0, scale, 1.0)
    magnitude = normalized.abs()
    integer = magnitude.floor()
    rounded = torch.copysign(integer + (magnitude - integer >= 0.5), normalized)
    codes = rounded.to(torch.int8).reshape_as(value).view(torch.uint8)
    scales = scale.squeeze(-1).half().float().contiguous().view(torch.uint8)
    return torch.cat((codes, scales), dim=-1)


HANDLERS = {
    "math.iq4_xs_q8_1_matmul": evaluate_iq4_q8_common,
    "math.q6_k_q8_1_prepare": evaluate_q6_k_q8_1_prepare,
    "math.q8_1_prepare": evaluate_q8_1_prepare,
    "math.silu": evaluate_silu,
    "nn.iq4_xs_q8_1_glu": evaluate_iq4_q8_common,
    "nn.iq4_xs_q8_1_interleaved_projection": evaluate_iq4_q8_common,
}
