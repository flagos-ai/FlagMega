# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select and bind the native IQ4_XS down projection with two activation epilogues."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _pointer,
    _static_shape,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.ir import logical_type


@register_fused_region_provider("packed_hc_down_gate")
def propose_packed_hc_down_gate(node, context, _hint):
    implementations = context.implementations("packed_hc_down_gate", node=node)
    if not implementations:
        return None
    rows, head = logical_type(node.type.fields[0]).shape
    _, gate = logical_type(node.type.fields[1]).shape
    return propose_ragged(
        node, context, "packed_hc_down_gate", rows * (head + gate), implementations=implementations,
    )


@register_builtin_family_encoder("packed_hc_down_gate")
def packed_hc_down_gate_call(raw):
    source, weights = (arg["buffers"][0] for arg in raw["inputs"])
    head = _buffer(raw, "outputs", "result_0")
    gate = _buffer(raw, "outputs", "result_1")
    _, k = _static_shape(source["abi"], "local_capacity_shape")
    _, rank = _static_shape(head["abi"], "local_capacity_shape")
    _, streams = _static_shape(gate["abi"], "local_capacity_shape")
    attrs = raw["semantic_attrs"]
    return {
        "source": _pointer(source), "weights": _pointer(weights), "head": _pointer(head), "gate": _pointer(gate),
        "rows": emit_active_extent(head["abi"], 0), "k": k,
        "rank": rank, "streams": streams, "warps": int(raw["parameters"]["compute_num_warps"]),
        "weight_alignment": 8 if weights["abi"].get("alignment_bytes", 1) % 8 == 0 else 1,
        "wide_source": source["abi"].get("alignment_bytes", 1) % 16 == 0,
        "head_scale": repr(float(attrs["head_scale"])), "gate_in_scale": repr(float(attrs["gate_in_scale"])),
        "gate_out_scale": repr(float(attrs["gate_out_scale"])),
    }
