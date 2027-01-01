# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Self-contained Triton candidate selection and call encoding for fused SwiGLU."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _next_power_of_two,
    _pointer,
    _static_shape,
    _triton_dtype,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.compiler.ops.fused.codegen.triton.select import (
    propose_tiled_region,
    register_fused_region_provider,
)
from flagmega.contracts.hardware_model import PolicyThresholds
from flagmega.ir import Node


@register_fused_region_provider("swiglu", "scaled_swiglu")
def propose_swiglu_region(node: Node, context, hint: Mapping[str, object]):
    thresholds = getattr(getattr(context.target, "hardware", None), "policy_thresholds", None) or PolicyThresholds()
    return propose_tiled_region(node, context, str(hint["fusion_kind"]), thresholds.swiglu_max_tile)


@register_builtin_family_encoder("swiglu", "scaled_swiglu")
def swiglu_call(raw) -> dict[str, object]:
    src = raw["inputs"][0]["buffers"][0]
    dst = raw["outputs"][0]["buffers"][0]
    _, full_w = _static_shape(src["abi"], "local_capacity_shape")
    half = full_w // 2
    tile_n = int(raw.get("parameters", {}).get("tile_n", min(2048, _next_power_of_two(half))))
    attrs = raw.get("semantic_attrs", {})
    gate_first = bool(attrs.get("gate_first", True))
    scales = _pointer(raw["inputs"][1]["buffers"][0]) if len(raw["inputs"]) == 2 else None
    return {
        "source": _pointer(src),
        "result": _pointer(dst),
        "rows": emit_active_extent(src["abi"], 0),
        "half": half,
        "full_w": full_w,
        "tile_n": tile_n,
        "tiles_per_row": -(-half // tile_n),
        "gate_offset": 0 if gate_first else half,
        "up_offset": half if gate_first else 0,
        "out_dtype": _triton_dtype(dst["abi"]["scalar_dtype"]),
        "scales": scales,
    }


__all__ = ["propose_swiglu_region", "swiglu_call"]
