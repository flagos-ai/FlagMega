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


@register_fused_region_provider("hc_stream_collapse")
def propose_hc_stream_collapse(node, context, _hint):
    implementations = context.implementations("hc_stream_collapse", node=node)
    if not implementations:
        return None
    return propose_tiled_region(node, context, "hc_stream_collapse", int(implementations[0].parameters["tile_n"]))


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
