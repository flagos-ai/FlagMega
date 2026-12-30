# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Self-contained Triton selection and call encoding for gated residual add/norm."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _next_power_of_two,
    _pointer,
    _static_shape,
    _triton_dtype,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.compiler.ops.fused.codegen.triton.select import (
    propose_row_region,
    propose_tiled_region,
    register_fused_region_provider,
)
from flagmega.contracts.hardware_model import PolicyThresholds
from flagmega.ir import Node


@register_fused_region_provider("gated_residual_add")
def propose_gated_residual_add_region(node: Node, context, _hint: Mapping[str, object]):
    thresholds = getattr(getattr(context.target, "hardware", None), "policy_thresholds", None) or PolicyThresholds()
    return propose_tiled_region(node, context, "gated_residual_add", thresholds.gated_residual_max_tile)


@register_fused_region_provider("gated_residual_norm")
def propose_gated_residual_norm_region(node: Node, context, _hint: Mapping[str, object]):
    return propose_row_region(node, context, "gated_residual_norm", tuple_out=True)


@register_builtin_family_encoder("gated_residual_add")
def gated_residual_add_call(raw) -> dict[str, object]:
    res = raw["inputs"][0]["buffers"][0]
    branch = raw["inputs"][1]["buffers"][0]
    gate = raw["inputs"][2]["buffers"][0]
    dst = raw["outputs"][0]["buffers"][0]
    _, width = _static_shape(dst["abi"], "local_capacity_shape")
    tile_n = int(raw.get("parameters", {}).get("tile_n", min(1024, _next_power_of_two(width))))
    attrs = raw.get("semantic_attrs", {})
    outer_mode = bool(attrs.get("outer_mode", False))
    streams = int(attrs.get("streams", 1))
    has_gate_scale = outer_mode and "gate_out_scale" in attrs
    gate_extra: dict[str, object] = {
        "gate_stride": int(gate["abi"]["scalar_storage_strides"][0]) if outer_mode else streams,
        "gate_col_offset": int(attrs.get("gate_col_offset", 0)) if outer_mode else 0,
        "has_gate_scale": has_gate_scale,
        "gate_in_scale": repr(float(attrs["gate_in_scale"])) if has_gate_scale else "1.0",
        "gate_out_scale": repr(float(attrs["gate_out_scale"])) if has_gate_scale else "1.0",
    }
    return {
        "res": _pointer(res),
        "branch": _pointer(branch),
        "gate": _pointer(gate),
        "result": _pointer(dst),
        "rows": emit_active_extent(dst["abi"], 0),
        "width": width,
        "tile_n": tile_n,
        "tiles_per_row": -(-width // tile_n),
        "outer_mode": outer_mode,
        "streams": streams,
        "hidden": int(attrs.get("hidden", width)),
        "out_dtype": _triton_dtype(dst["abi"]["scalar_dtype"]),
        **gate_extra,
    }


@register_builtin_family_encoder("gated_residual_norm")
def gated_residual_norm_call(raw) -> dict[str, object]:
    res = raw["inputs"][0]["buffers"][0]
    branch = raw["inputs"][1]["buffers"][0]
    gate = raw["inputs"][2]["buffers"][0]
    scale = raw["inputs"][3]["buffers"][0]
    bias = raw["inputs"][4]["buffers"][0]
    out_res = _buffer(raw, "outputs", "result_0")
    out_norm = _buffer(raw, "outputs", "result_1")
    _, width = _static_shape(out_res["abi"], "local_capacity_shape")
    attrs = raw.get("semantic_attrs", {})
    return {
        "res": _pointer(res),
        "branch": _pointer(branch),
        "gate": _pointer(gate),
        "scale": _pointer(scale),
        "bias": _pointer(bias),
        "out_res": _pointer(out_res),
        "out_norm": _pointer(out_norm),
        "rows": emit_active_extent(out_res["abi"], 0),
        "width": width,
        "tile": _next_power_of_two(width),
        "epsilon": repr(float(attrs.get("epsilon", 1e-6))),
        "use_mean": bool(attrs.get("use_mean", True)),
        "round_before_scale": bool(attrs.get("round_before_scale", False)),
        "res_dtype": _triton_dtype(out_res["abi"]["scalar_dtype"]),
        "norm_dtype": _triton_dtype(out_norm["abi"]["scalar_dtype"]),
    }


__all__ = [
    "gated_residual_add_call",
    "gated_residual_norm_call",
    "propose_gated_residual_add_region",
    "propose_gated_residual_norm_region",
]
