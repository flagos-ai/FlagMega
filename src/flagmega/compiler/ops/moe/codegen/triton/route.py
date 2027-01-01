# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Admission for specialized expert routing implementations."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import register_builtin_family_encoder
from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import (
    _buffer,
    _next_power_of_two,
    _pointer,
    _static_shape,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.ir import DType


def propose_moe_route(node, context, logits):
    family = "moe_route"
    tokens, experts = logits.shape
    native, fallback = [], []
    for implementation in context.implementations(family, node=node):
        contract = implementation.contract
        if contract.get("selection") != "stable_softmax_topk":
            fallback.append(implementation)
        elif (
            len(node.inputs) == 1 and node.attrs["group_count"] == 1 and node.attrs["score_fn"] == "softmax"
            and logits.dtype == DType(contract["required_input_dtype"])
            and experts.is_fixed and experts.fixed_value <= contract["max_experts"]
            and node.attrs["topk"] <= contract["max_topk"]
        ):
            native.append(implementation)
    return propose_ragged(node, context, family, tokens, implementations=(*native, *fallback))


def _shape(buffer):
    return _static_shape(buffer["abi"], "local_capacity_shape")


def _access(buffer, *coordinates):
    return f"{_pointer(buffer)} + ({emit_local_scalar_offset(buffer['abi'], coordinates)})"


@register_builtin_family_encoder('moe_route')
def moe_route_call(raw):
    logits = _buffer(raw, "inputs", "logits")
    indices = _buffer(raw, "outputs", "result_0")
    weights = _buffer(raw, "outputs", "result_1")
    attrs = raw["semantic_attrs"]
    groups = attrs["group_count"]
    per_group = _shape(logits)[1] // groups
    bias = _buffer(raw, "inputs", "correction_bias") if len(raw["inputs"]) > 1 else None
    bias_axes = ("_fm_expert",) if bias is None or len(_shape(bias)) == 1 else ("_fm_token", "_fm_expert")
    return {
        **attrs,
        "per_group": per_group,
        "group_tile": _next_power_of_two(groups),
        "expert_tile": _next_power_of_two(per_group),
        "route_tile": _next_power_of_two(attrs["topk"]),
        "logits": _access(logits, "_fm_token", "_fm_expert"),
        "bias": _access(bias, *bias_axes) if bias is not None else None,
        "indices": _access(indices, "_fm_token", "_fm_route"),
        "weights": _access(weights, "_fm_token", "_fm_route"),
    }
