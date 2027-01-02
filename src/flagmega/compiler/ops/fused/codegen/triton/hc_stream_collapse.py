# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton code generation for a tiled residual stream collapse."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _next_power_of_two,
    _pointer,
    _static_shape,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.compiler.ops.fused.codegen.triton.select import propose_tiled_region, register_fused_region_provider


@register_fused_region_provider("hc_stream_collapse", "packed_hc_stream_collapse")
def propose_hc_stream_collapse(node, context, hint):
    family = hint["fusion_kind"]
    implementations = context.implementations(family, node=node)
    if not implementations:
        return None
    return propose_tiled_region(node, context, family, int(implementations[0].parameters["tile_n"]))


@register_builtin_family_encoder("hc_stream_collapse")
def hc_stream_collapse_call(raw):
    source = raw["inputs"][0]["buffers"][0]
    gate = raw["inputs"][1]["buffers"][0]
    result = raw["outputs"][0]["buffers"][0]
    _, streams, width = _static_shape(source["abi"], "local_capacity_shape")
    tile = raw["parameters"]["tile_n"]
    return {
        "source": _pointer(source),
        "gate": _pointer(gate),
        "result": _pointer(result),
        "rows": emit_active_extent(result["abi"], 0),
        "streams": streams,
        "stream_tile": _next_power_of_two(streams),
        "width": width,
        "tile": tile,
        "tiles_per_row": -(-width // tile),
        "stream_scale": repr(float(raw["semantic_attrs"]["stream_scale"])),
    }


@register_builtin_family_encoder("packed_hc_stream_collapse")
def packed_hc_stream_collapse_call(raw):
    norm, head, weights = (arg["buffers"][0] for arg in raw["inputs"])
    result = raw["outputs"][0]["buffers"][0]
    _, streams, width = _static_shape(norm["abi"], "local_capacity_shape")
    tile = int(raw["parameters"]["tile_n"])
    return {
        "head": _pointer(head),
        "weights": _pointer(weights),
        "norm": _pointer(norm),
        "result": _pointer(result),
        "rows": emit_active_extent(result["abi"], 0),
        "streams": streams, "width": width, "tile": tile,
        "warps": int(raw["parameters"]["compute_num_warps"]),
        "stream_scale": repr(float(raw["semantic_attrs"]["stream_scale"])),
        "weight_alignment": 8 if weights["abi"].get("alignment_bytes", 1) % 8 == 0 else 1,
        "wide_head": head["abi"].get("alignment_bytes", 1) % 16 == 0,
    }
