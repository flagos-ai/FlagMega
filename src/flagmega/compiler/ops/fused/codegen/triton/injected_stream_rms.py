# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lower typed gated residual injection and per-stream RMSNorm on SM90."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _next_power_of_two,
    _pointer,
    _static_shape,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.ir import logical_type


@register_fused_region_provider("injected_stream_rms")
def propose_injected_stream_rms(node, context, _hint):
    implementation = context.implementations("injected_stream_rms", node=node)
    if not implementation:
        return None
    rows, streams, _ = logical_type(node.type.fields[1]).shape
    return propose_ragged(node, context, "injected_stream_rms", rows * streams, implementations=implementation)


@register_builtin_family_encoder("injected_stream_rms")
def injected_stream_rms_call(raw):
    residual, branch, gate, weight = (formal["buffers"][0] for formal in raw["inputs"])
    updated = _buffer(raw, "outputs", "result_0")
    normalized = _buffer(raw, "outputs", "result_1")
    _, streams, width = _static_shape(normalized["abi"], "local_capacity_shape")
    attrs = raw["semantic_attrs"]
    return {
        "residual": _pointer(residual), "branch": _pointer(branch), "gate": _pointer(gate),
        "weight": _pointer(weight), "updated": _pointer(updated), "normalized": _pointer(normalized),
        "rows": emit_active_extent(normalized["abi"], 0), "streams": streams, "width": width,
        "tile": _next_power_of_two(width), "epsilon": repr(float(attrs["epsilon"])),
        "weight_bias": repr(float(attrs["weight_bias"])),
        "gate_stride": int(gate["abi"]["scalar_storage_strides"][0]),
        "gate_col_offset": attrs.get("gate_col_offset", 0),
        "has_gate_scale": "gate_out_scale" in attrs,
        "gate_in_scale": repr(float(attrs.get("gate_in_scale", 1.0))),
        "gate_out_scale": repr(float(attrs.get("gate_out_scale", 1.0))),
    }
