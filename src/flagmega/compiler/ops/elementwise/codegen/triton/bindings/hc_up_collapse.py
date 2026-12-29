# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Candidate provider and call encoder for fused Hyper-Connections stream-collapse regions."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _pointer,
    _static_shape,
    _triton_dtype,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
    is_portable_variant,
    select_scheduled_implementation,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.ir import Node, TupleType, logical_type


@register_fused_region_provider("hc_up_collapse")
def propose_hc_up_collapse(node: Node, context, hint: Mapping[str, object]):
    """Select an SM120 INT8-TC fused HC8 up-collapse kernel for decode or prefill."""
    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or context.codegen_backend not in (None, "triton"):
        return None
    out_t = logical_type(node.type.fields[0] if isinstance(node.type, TupleType) else node.type)
    tokens_dim = out_t.shape[0]
    m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
    hidden = int(hint["hidden_size"])
    rank = int(hint["rank"])
    candidates = context.implementations("hc_up_collapse", node=node)
    if not candidates:
        return None
    problem = ScheduleProblem(
        "residual_stream_mix", m=m_max, n=hidden, k=rank, dtype=out_t.dtype, weight_encoding="q8_0",
    )
    impl, rule = select_scheduled_implementation(
        hardware, candidates, problem, allow_portable=False,
    )
    if impl is None or rule is None or is_portable_variant(impl.variant):
        return None
    scheme = impl.contract.get("kernel_scheme")
    tile_m = int(rule.candidate.tile_m)
    tile_n = int(rule.candidate.tile_n)
    params = {
        "hc_count": int(hint["hc_count"]),
        "hidden_size": hidden,
        "rank": rank,
        "stream_scale": float(hint["stream_scale"]),
        "head_scale": float(hint.get("head_scale", 1.0)),
        "head_silu": bool(hint.get("head_silu", False)),
        "has_injection": bool(hint.get("has_injection", False)),
        "inj_in_scale": float(hint.get("inj_in_scale", 0.25)),
        "inj_out_scale": float(hint.get("inj_out_scale", 2.0)),
        "has_tap": bool(hint.get("has_tap", False)),
        "tile_m": tile_m,
        "tile_n": tile_n,
        "tile_k": int(rule.candidate.tile_k),
        "num_stages": int(rule.candidate.num_stages),
        "compute_num_warps": int(rule.candidate.num_warps),
        "kernel_scheme": scheme,
    }
    work = hidden // tile_n if scheme == "hc8_up_tc_m8" else 144
    return propose_ragged(node, context, "hc_up_collapse", work, implementations=(impl,), semantic_parameters=params)


@register_builtin_family_encoder("hc_up_collapse")
def hc_up_collapse_call(raw) -> dict[str, object]:
    params = raw["parameters"]
    head_buf = raw["inputs"][0]["buffers"][0]
    norm_buf = raw["inputs"][1]["buffers"][0]
    weight_buf = raw["inputs"][2]["buffers"][0]
    scale_buf = raw["inputs"][2]["buffers"][1]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    out_buf = out_bufs[0]
    has_inj = bool(params.get("has_injection", False))
    has_tap = bool(params.get("has_tap", False))
    inj_buf = out_bufs[1] if has_inj else None
    tap_buf = out_bufs[2 if has_inj else 1] if has_tap else None
    m_cap = _static_shape(out_buf["abi"], "local_capacity_shape")[0]
    return {
        "head_ptr": _pointer(head_buf),
        "head_stride": head_buf["abi"]["scalar_storage_strides"][0],
        "norm_ptr": _pointer(norm_buf),
        "norm_stride": norm_buf["abi"]["scalar_storage_strides"][0],
        "weight_ptr": _pointer(weight_buf),
        "scale_ptr": _pointer(scale_buf),
        "out_ptr": _pointer(out_buf),
        "out_stride": out_buf["abi"]["scalar_storage_strides"][0],
        "inj_ptr": _pointer(inj_buf) if inj_buf is not None else "None",
        "inj_stride": inj_buf["abi"]["scalar_storage_strides"][0] if inj_buf is not None else 4,
        "inj_dtype": _triton_dtype(str(inj_buf["abi"]["scalar_dtype"])) if inj_buf is not None else "tl.float32",
        "has_injection": has_inj,
        "inj_in_scale": repr(float(params.get("inj_in_scale", 0.25))),
        "inj_out_scale": repr(float(params.get("inj_out_scale", 2.0))),
        "tap_ptr": _pointer(tap_buf) if tap_buf is not None else "None",
        "tap_stride": tap_buf["abi"]["scalar_storage_strides"][0] if tap_buf is not None else 2048,
        "has_tap": has_tap,
        "tokens": emit_active_extent(out_buf["abi"], 0),
        "out_dtype": _triton_dtype(str(out_buf["abi"]["scalar_dtype"])),
        "hidden": int(params["hidden_size"]),
        "rank": int(params["rank"]),
        "stream_scale": repr(float(params["stream_scale"])),
        "head_scale": repr(float(params.get("head_scale", 1.0))),
        "head_silu": bool(params.get("head_silu", False)),
        "tile_m": int(params["tile_m"]),
        "tile_n": int(params["tile_n"]),
        "tile_k": int(params.get("tile_k", 64)),
        "num_stages": int(params.get("num_stages", 2)),
        "groups": max(1, -(-m_cap // 8)),
    }
