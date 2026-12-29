# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Self-contained Triton candidate selection and call encoding for fused norm+RoPE."""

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
    propose_row_region,
    register_fused_region_provider,
)
from flagmega.ir import Node


@register_fused_region_provider("norm_rope")
def propose_norm_rope_region(node: Node, context, _hint: Mapping[str, object]):
    return propose_row_region(node, context, "norm_rope")


@register_builtin_family_encoder("norm_rope")
def norm_rope_call(raw) -> dict[str, object]:
    value = raw["inputs"][0]["buffers"][0]
    weight = raw["inputs"][1]["buffers"][0]
    table = raw["inputs"][2]["buffers"][0]
    result = raw["outputs"][0]["buffers"][0]
    _, heads, head_dim = _static_shape(value["abi"], "local_capacity_shape")
    _, _, half = _static_shape(table["abi"], "local_capacity_shape")
    rotary_dim = half * 2
    tail_dim = head_dim - rotary_dim
    attrs = raw.get("semantic_attrs", {})
    out_dtype = _triton_dtype(result["abi"]["scalar_dtype"])
    norm_dtype = _triton_dtype(attrs["norm_dtype"]) if "norm_dtype" in attrs else out_dtype
    rope_in_dtype = _triton_dtype(attrs["rope_in_dtype"]) if "rope_in_dtype" in attrs else norm_dtype
    rope_out_dtype = _triton_dtype(attrs["rope_out_dtype"]) if "rope_out_dtype" in attrs else out_dtype
    table_dtype = _triton_dtype(table["abi"]["scalar_dtype"])
    work_dtype = rope_out_dtype if attrs.get("round_products", False) else table_dtype
    row_stride = value["abi"]["scalar_storage_strides"][0]
    head_stride = value["abi"]["scalar_storage_strides"][1]
    out_row_stride = result["abi"]["scalar_storage_strides"][0]
    interleaved = bool(attrs.get("interleaved", False))
    packed_bf16 = (
        interleaved
        and tail_dim == 0
        and out_dtype == "tl.bfloat16"
        and norm_dtype == "tl.bfloat16"
        and rope_in_dtype == "tl.bfloat16"
        and rope_out_dtype == "tl.bfloat16"
        and _triton_dtype(value["abi"]["scalar_dtype"]) == "tl.bfloat16"
        and row_stride % 2 == 0
        and head_stride % 2 == 0
        and out_row_stride % 2 == 0
    )
    return {
        "value": _pointer(value),
        "weight": _pointer(weight),
        "table": _pointer(table),
        "result": _pointer(result),
        "rows": emit_active_extent(value["abi"], 0),
        "heads": heads,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "half": half,
        "tail_dim": tail_dim,
        "tile_tail": _next_power_of_two(tail_dim) if tail_dim else 1,
        "tile_h": min(8 if tail_dim else 32, _next_power_of_two(heads)),
        "tile_half": _next_power_of_two(half),
        "row_stride": row_stride,
        "head_stride": head_stride,
        "out_row_stride": out_row_stride,
        "table_row_stride": table["abi"]["scalar_storage_strides"][0],
        "epsilon": repr(float(attrs.get("epsilon", 0.0))),
        "weight_bias": repr(float(attrs.get("weight_bias", 0.0))),
        "interleaved": interleaved,
        "packed_bf16_interleaved": packed_bf16,
        "work_dtype": work_dtype,
        "norm_dtype": norm_dtype,
        "rope_in_dtype": rope_in_dtype,
        "rope_out_dtype": rope_out_dtype,
        "out_dtype": out_dtype,
    }


__all__ = ["norm_rope_call", "propose_norm_rope_region"]
