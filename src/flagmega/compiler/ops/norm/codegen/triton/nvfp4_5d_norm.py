# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 NVFP4-5D row normalization and static activation quantization providers & encoders."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _pointer,
    _static_shape,
    register_builtin_family_encoder,
)
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.ir import DistributedType, Node, QuantizedTensorType
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


@register_fused_region_provider("norm_quantize_nvfp4")
def propose_norm_quantize_nvfp4(node: Node, context, hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or context.codegen_backend not in (None, "triton"):
        return None
    lt = node.type.tensor if isinstance(node.type, DistributedType) else node.type
    if not isinstance(lt, QuantizedTensorType):
        return None
    candidates = context.implementations("norm_quantize_nvfp4", node=node)
    if not candidates:
        return None
    m, k = lt.shape[0].fixed_value, lt.shape[1].fixed_value
    mode = str(hint.get("mode", "rms"))
    if k % 128 != 0 or mode not in ("layer", "rms"):
        return None
    s_rows = int(hint.get("nvfp4_scale_rows", 128 if m % 128 == 0 else 64))
    padded = -(-m // s_rows) * s_rows
    rows_per_task = 2 if padded >= 512 else 1
    work = -(-padded // rows_per_task)
    warps = 4
    params = {
        "m": m,
        "k": k,
        "mode": str(hint.get("mode", "rms")),
        "nvfp4_scale_rows": s_rows,
        "global_scale": float(hint.get("global_scale", 1.0)),
        "epsilon": float(hint.get("epsilon", 1e-6)),
        "weight_offset": float(hint.get("weight_offset", 0.0)),
        "round_before_weight": bool(hint.get("round_before_weight", False)),
        "round_before_bias": bool(hint.get("round_before_bias", False)),
        "rows_per_task": rows_per_task,
        "pack_scales": k % 64 == 0,
        "compute_num_warps": warps,
        "supports_static_pdl": True,
        "task_mapping": TaskLaunchRecipe(work, 1, "ordinary").to_data(),
    }
    return _proposal((context.configure_implementation(candidates[0], semantic_parameters=params),))


@register_fused_region_provider("quantize_nvfp4_5d")
def propose_quantize_nvfp4_5d(node: Node, context, hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or context.codegen_backend not in (None, "triton"):
        return None
    lt = node.type.tensor if isinstance(node.type, DistributedType) else node.type
    if not isinstance(lt, QuantizedTensorType):
        return None
    candidates = context.implementations("quantize_nvfp4_5d", node=node)
    if not candidates:
        return None
    m, k = lt.shape[0].fixed_value, lt.shape[1].fixed_value
    if k % 128 != 0:
        return None
    s_rows = int(hint.get("nvfp4_scale_rows", 128 if m % 128 == 0 else 64))
    padded = -(-m // s_rows) * s_rows
    rows_per_task = 2 if padded >= 512 else 1
    work = -(-padded // rows_per_task)
    params = {
        "m": m,
        "k": k,
        "nvfp4_scale_rows": s_rows,
        "global_scale": float(hint.get("global_scale", 1.0)),
        "rows_per_task": rows_per_task,
        "pack_scales": k % 64 == 0,
        "compute_num_warps": 4,
        "supports_static_pdl": True,
        "task_mapping": TaskLaunchRecipe(work, 1, "ordinary").to_data(),
    }
    return _proposal((context.configure_implementation(candidates[0], semantic_parameters=params),))


@register_builtin_family_encoder("norm_quantize_nvfp4", category="norm")
def norm_quantize_nvfp4_call(raw) -> dict[str, object]:
    p = raw["parameters"]
    in_bufs = [item["buffers"][0] for item in raw["inputs"]]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    x_ptr = _pointer(in_bufs[0])
    w_ptr = _pointer(in_bufs[1]) if len(in_bufs) >= 2 else "None"
    b_ptr = _pointer(in_bufs[2]) if len(in_bufs) >= 3 else "None"
    return {
        "x_ptr": x_ptr,
        "w_ptr": w_ptr,
        "b_ptr": b_ptr,
        "q_ptr": _pointer(out_bufs[0]),
        "s_ptr": _pointer(out_bufs[1]),
        "m": int(p["m"]),
        "k": int(p["k"]),
        "s_rows": int(p["nvfp4_scale_rows"]),
        "global_scale": float(p["global_scale"]),
        "mode": str(p["mode"]),
        "epsilon": float(p["epsilon"]),
        "weight_offset": float(p["weight_offset"]),
        "round_before_weight": bool(p["round_before_weight"]),
        "round_before_bias": bool(p["round_before_bias"]),
        "warps": int(p["compute_num_warps"]),
        "rows_per_task": int(p["rows_per_task"]),
        "pack_scales": bool(p["pack_scales"]),
        "handles_pdl": True,
    }


@register_builtin_family_encoder("quantize_nvfp4_5d", category="norm")
def quantize_nvfp4_5d_call(raw) -> dict[str, object]:
    p = raw["parameters"]
    src = raw["inputs"][0]["buffers"][0]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    m, k = _static_shape(src["abi"], "local_capacity_shape")
    return {
        "x_ptr": _pointer(src),
        "q_ptr": _pointer(out_bufs[0]),
        "s_ptr": _pointer(out_bufs[1]),
        "m": m,
        "k": k,
        "s_rows": int(p["nvfp4_scale_rows"]),
        "global_scale": float(p["global_scale"]),
        "warps": int(p["compute_num_warps"]),
        "rows_per_task": int(p["rows_per_task"]),
        "pack_scales": bool(p["pack_scales"]),
        "handles_pdl": True,
    }


__all__ = [
    "norm_quantize_nvfp4_call",
    "propose_norm_quantize_nvfp4",
    "propose_quantize_nvfp4_5d",
    "quantize_nvfp4_5d_call",
]
