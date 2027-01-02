# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hopper lowering for owner-local FP32 normalization and split-half RoPE."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _next_power_of_two,
    _pointer,
    _static_shape,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.core import TritonCandidateProposal
from flagmega.compiler.core.codegen.triton.layout.distributed.boxing_writers import _tensor_output_writer_active
from flagmega.compiler.core.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.errors import CodegenError


@register_fused_region_provider("cooperative_split_half_norm_rope")
def propose_cooperative_split_half_norm_rope(node, context, _hint):
    if not context.cooperative_grid:
        return None
    for impl in context.implementations("cooperative_norm_rope", node=node):
        if impl.variant == "split_half":
            selected = context.configure_implementation(impl)
            return TritonCandidateProposal((selected,), selected.id)
    return None


@register_builtin_family_encoder("cooperative_norm_rope")
def cooperative_split_half_call(raw):
    value, weight, cos, sin = (operand["buffers"][0] for operand in raw["inputs"])
    result = raw["outputs"][0]["buffers"][0]
    src_abi, dst_abi = (operand["abi"] for operand in (value, result))
    _, heads, width = _static_shape(src_abi, "local_capacity_shape")
    _, dst_heads, local_width = _static_shape(dst_abi, "local_capacity_shape")
    if heads != dst_heads or width <= 0 or width & (width - 1):
        raise CodegenError("Cooperative split-half RoPE requires complete local source heads.")
    coeffs = ("0", "rope_head", "rope_local_dim")
    coords = ("0", "rope_head", "rope_column")
    return {
        **{name: _pointer(buffer) for name, buffer in (
            ("value", value), ("weight", weight), ("cos", cos), ("sin", sin), ("result", result),
        )},
        "heads": emit_active_extent(dst_abi, 1),
        "width": width,
        "local_width": emit_active_extent(dst_abi, 2),
        "tile": _next_power_of_two(local_width),
        "epsilon": repr(float(raw["semantic_attrs"]["epsilon"])),
        "weight_bias": repr(float(raw["semantic_attrs"]["weight_bias"])),
        "logical_dim": emit_logical_coordinate(dst_abi, 2, coeffs),
        "reduce_offset": emit_local_scalar_offset(src_abi, coords),
        "left_offset": emit_local_scalar_offset(src_abi, ("0", "rope_head", "rope_dim")),
        "right_offset": emit_local_scalar_offset(src_abi, ("0", "rope_head", "rope_rotated_dim")),
        "left_scale": emit_local_scalar_offset(weight["abi"], ("rope_dim",)),
        "right_scale": emit_local_scalar_offset(weight["abi"], ("rope_rotated_dim",)),
        "cos_offset": emit_local_scalar_offset(cos["abi"], coeffs),
        "sin_offset": emit_local_scalar_offset(sin["abi"], coeffs),
        "result_offset": emit_local_scalar_offset(dst_abi, coeffs),
        "writer_active": _tensor_output_writer_active(dst_abi),
    }
