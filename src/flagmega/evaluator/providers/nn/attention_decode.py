# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for attention operators."""

from __future__ import annotations

from flagmega.abi.states.paged_attention import _scalar_bool, _scalar_int
from flagmega.evaluator.providers.nn.attention import paged_attention_scalar_value
from flagmega.ir.core.model import DType, tensor_type
from flagmega.ir.ops.nn.attention.rope import RoPE


def evaluate_gqa_decode_attn(cls, node, arguments, context):
    query, gate, key, value, q_weight, k_weight, cosine, sine, state, layer, advance = arguments

    epsilon = node.attrs.get("epsilon", 1e-6)
    scale = node.attrs.get("scale") or query.shape[-1] ** -0.5
    rotary_dim = cosine.shape[-1]

    def norm_rope(x, weight):
        wide = x.float()
        norm = (wide * context.torch.rsqrt(wide.square().mean(-1, keepdim=True) + epsilon)
                * weight).to(x.dtype)
        return RoPE.apply_rotary(norm, cosine, sine, rotary_dim, context.torch)

    query = norm_rope(query, q_weight)
    state.append(norm_rope(key, k_weight), value, layer_id=_scalar_int(layer), advance_sequence=_scalar_bool(advance))
    # Decode-1 keeps its legacy evaluator rounding. Multi-row decode uses FP32 online softmax and PV.
    attended = paged_attention_scalar_value(
        query, tensor_type(DType.BFLOAT16, tuple(query.shape)), state, layer,
        scale=scale, layout=("seq", "head", "dim"), context=context,
        probability_rounding="normalized" if query.shape[0] == 1 else "none",
    )
    return (attended.to(gate.dtype) * gate.float().sigmoid().to(gate.dtype)), state
