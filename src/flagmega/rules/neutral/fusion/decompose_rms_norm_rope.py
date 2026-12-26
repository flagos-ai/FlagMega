# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Expose a fused RMSNorm + RoPE as NormStats/NormApply and RoPE dataflow."""

from __future__ import annotations

from flagmega.ir import DType, IRModule, Node, tensor_type
from flagmega.ir.ops.nn.attention.rms_norm_rope import scalar_tensor
from flagmega.rules import RewriteResult, RewriteRule
from flagmega.rules.neutral.helpers.utility import decomposition_metadata, make_node


def _matches_rms_norm_rope(node: Node, module: IRModule) -> bool:
    if (
        node.op != "nn.rms_norm_rope"
        or node.attrs.get("value_window") is not None
        or getattr(scalar_tensor(module.node_map[node.inputs[0]].type).dtype, "lanes", ())
    ):
        return False
    attrs = node.attrs
    value_type = scalar_tensor(module.node_map[node.inputs[0]].type)
    cos_type = scalar_tensor(module.node_map[node.inputs[2]].type)
    rotary_dim = attrs.get("rotary_dim")
    expected_cos_dim = int(rotary_dim) if rotary_dim is not None else (
        value_type.shape[-1].fixed_value if value_type.shape[-1].is_fixed else None
    )
    if expected_cos_dim is not None:
        if not cos_type.shape[-1].is_fixed or cos_type.shape[-1].fixed_value != expected_cos_dim:
            return False
    elif cos_type.shape[-1] != value_type.shape[-1]:
        return False
    effective_input_dtype = (
        DType(attrs["input_round_dtype"]) if "input_round_dtype" in attrs else value_type.dtype
    )
    result_dtype = DType(attrs.get("output_dtype") or value_type.dtype)
    rope_dtype = DType(attrs.get("norm_dtype") or attrs.get("rope_input_dtype") or result_dtype)
    if rope_dtype not in {DType.BFLOAT16, DType.FLOAT32}:
        return False
    if attrs.get("compute_profile") == "ggml_f32_v1" and (
        effective_input_dtype != DType.FLOAT32
        or rope_dtype != DType.FLOAT32
        or attrs.get("math_mode", "fast") != "fast"
    ):
        return False
    return not (
        effective_input_dtype != rope_dtype
        and (
            rope_dtype != DType.FLOAT32
            or effective_input_dtype not in {DType.BFLOAT16, DType.FLOAT16}
            or bool(attrs.get("round_before_scale", False))
            or attrs.get("compute_profile", "default") != "default"
        )
    )


def decompose_rms_norm_rope_rule() -> RewriteRule:
    """For targets without a whole-head ``nn.rms_norm_rope`` kernel."""

    def rewrite(source: Node, module: IRModule) -> RewriteResult:
        value, weight, cos, sin, *bias = (module.node_map[item] for item in source.inputs)
        attrs = source.attrs
        metadata = decomposition_metadata(source, "DecomposeRMSNormRoPE")
        prefix: list[Node] = []

        def emit(op, suffix, inputs, node_attrs):
            node = make_node(op, f"{source.id}.decomposed.{suffix}", inputs, node_attrs, metadata)
            prefix.append(node)
            return node

        def cast(node, dtype, suffix):
            if node.type.dtype == dtype:
                return node
            return emit("tensors.cast", suffix, (node,), {"dtype": dtype.value})

        result_dtype = DType(attrs.get("output_dtype") or value.type.dtype)
        rope_dtype = DType(attrs.get("norm_dtype") or attrs.get("rope_input_dtype") or result_dtype)
        if "input_round_dtype" in attrs:
            value = cast(value, DType(attrs["input_round_dtype"]), "input")
        scale = cast(weight, DType.FLOAT32, "weight")
        affine_type = tensor_type("float32", scale.type.shape)
        unit = emit("builtin.splat_const", "unit", (), {"result_type": affine_type, "value": 1.0})
        wide = cast(value, DType.FLOAT32, "wide")
        profile = attrs.get("compute_profile", "default")
        norm = emit("nn.rms_norm", "norm", (wide, unit),
                    {"epsilon": attrs["epsilon"], "weight_bias": 0.0, "compute_profile": profile})
        if attrs.get("round_before_scale"):
            norm = cast(cast(norm, value.type.dtype, "round_norm"), DType.FLOAT32, "wide_norm")
        if attrs.get("weight_bias", 0.0):
            offset = emit("builtin.splat_const", "scale_offset", (),
                          {"result_type": affine_type, "value": attrs["weight_bias"]})
            scale = emit("math.add", "scale", (scale, offset), {})
        scale = emit("tensors.broadcast_to", "broadcast_scale", (scale,), {"shape": norm.type.shape})
        norm = emit("math.mul", "scaled", (norm, scale), {})
        if bias:
            affine = cast(bias[0], DType.FLOAT32, "bias")
            affine = emit("tensors.broadcast_to", "broadcast_bias", (affine,), {"shape": norm.type.shape})
            norm = emit("math.add", "biased", (norm, affine), {})
        norm = cast(norm, rope_dtype, "rope_input")
        stages = [("nn.rope", "rope", (cos, sin), {"rotary_dim": attrs.get("rotary_dim")})]
        if rope_dtype != result_dtype:
            stages.append(("tensors.cast", "cast", (), {"dtype": result_dtype.value}))
        if attrs.get("output_lanes"):
            stages.append(("tensors.pack", "pack", (), {"lanes": tuple(attrs["output_lanes"]), "axis": -1}))
        current = norm
        for op, suffix, extra, node_attrs in stages[:-1]:
            current = emit(op, suffix, (current, *extra), node_attrs)
        op, _, extra, node_attrs = stages[-1]
        replacement = make_node(op, source.id, (current, *extra), node_attrs, metadata)
        if replacement.type != source.type:
            raise TypeError(f"DecomposeRMSNormRoPE changed the type of {source.id!r}.")
        return RewriteResult(replacement, tuple(prefix))

    return RewriteRule("DecomposeRMSNormRoPE", _matches_rms_norm_rope, rewrite)


__all__ = ["decompose_rms_norm_rope_rule"]
