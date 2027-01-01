# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the ordinary tiled launch for a mixed-stream residual epilogue."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _pointer,
    _static_shape,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.compiler.ops.fused.codegen.triton.select import propose_tiled_region, register_fused_region_provider
from flagmega.contracts.hardware_model import PolicyThresholds


@register_fused_region_provider("mixed_stream_residual")
def propose_mixed_stream_residual(node, context, _hint):
    thresholds = getattr(getattr(context.target, "hardware", None), "policy_thresholds", None) or PolicyThresholds()
    return propose_tiled_region(node, context, "mixed_stream_residual", thresholds.gated_residual_max_tile)


@register_builtin_family_encoder("mixed_stream_residual")
def mixed_stream_residual_call(raw):
    residual, first, second, gate, injection = (field["buffers"][0] for field in raw["inputs"])
    result = raw["outputs"][0]["buffers"][0]
    _, full = _static_shape(result["abi"], "local_capacity_shape")
    attrs = raw["semantic_attrs"]
    tile = int(raw["parameters"]["tile_n"])
    return {
        "residual": _pointer(residual), "first": _pointer(first), "second": _pointer(second),
        "gate": _pointer(gate), "injection": _pointer(injection), "result": _pointer(result),
        "rows": emit_active_extent(result["abi"], 0), "full": full, "hidden": attrs["hidden"],
        "streams": attrs["streams"], "tile": tile, "tiles_per_row": -(-full // tile),
        "gate_sigmoid": attrs["gate_sigmoid"],
    }
