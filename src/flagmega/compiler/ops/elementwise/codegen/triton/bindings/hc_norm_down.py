# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Candidate provider and multi-phase encoder for fused HC8 [inject+]norm+down regions."""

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
from flagmega.compiler.core.codegen.triton.families.selection.workspaces import register_workspace_calculator
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _buffer
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.ir import DType, Node, TupleType, logical_type
from flagmega.ir.types.distributed_inference import tensor_of


@register_fused_region_provider("hc_norm_down")
def propose_hc_norm_down(node: Node, context, hint: Mapping[str, object]):
    """Select an SM120 fused HC8 [inject+]norm+down implementation for decode or prefill."""
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or context.codegen_backend not in (None, "triton"):
        return None
    out0_t = logical_type(node.type.fields[0] if isinstance(node.type, TupleType) else node.type)
    tokens_dim = out0_t.shape[0]
    m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
    width = int(hint["out_width"])
    k = int(hint["width"])
    candidates = context.implementations("hc_norm_down", node=node)
    if not candidates:
        return None
    problem = ScheduleProblem(
        "matmul", m=m_max, n=width, k=k, dtype=DType.FLOAT32,
        weight_encoding="q8_0", fusion_role="hc_norm_down",
    )
    impl, rule = select_scheduled_implementation(
        hardware, candidates, problem,
        predicate=lambda c: c.contract.get("weight_encoding") == "q8_0",
        allow_portable=False,
    )
    if impl is None or rule is None or is_portable_variant(impl.variant):
        return None
    params = {
        "kernel_scheme": impl.contract.get("kernel_scheme"),
        "width": k,
        "out_width": width,
        "has_residual": bool(hint.get("has_residual", False)),
        "has_up_collapse": bool(hint.get("has_up_collapse", False)),
        "epsilon": float(hint.get("epsilon", 1e-6)),
        "weight_bias": float(hint.get("weight_bias", 0.0)),
        "gate_col_offset": int(hint.get("gate_col_offset", 0)),
        "gate_in_scale": float(hint.get("gate_in_scale", 0.0)),
        "gate_out_scale": float(hint.get("gate_out_scale", 0.0)),
        "stream_scale": float(hint.get("stream_scale", 0.5)),
        "head_scale": float(hint.get("head_scale", 0.25)),
        "head_silu": bool(hint.get("head_silu", True)),
        "has_injection": bool(hint.get("has_injection", False)),
        "inj_in_scale": float(hint.get("inj_in_scale", 0.25)),
        "inj_out_scale": float(hint.get("inj_out_scale", 2.0)),
        "has_tap": bool(hint.get("has_tap", False)),
        "tile_m": int(rule.candidate.tile_m),
        "tile_n": int(rule.candidate.tile_n),
        "tile_k": int(rule.candidate.tile_k),
        "num_stages": int(rule.candidate.num_stages),
        "compute_num_warps": int(rule.candidate.num_warps),
        "sm_count": max(1, int(hardware.compute.count)),
    }
    return _proposal((context.configure_implementation(impl, semantic_parameters=params),))


@register_builtin_family_encoder("hc_norm_down")
def hc_norm_down_call(raw) -> dict[str, object]:
    params = raw["parameters"]
    has_res = bool(params.get("has_residual", False))
    has_up = bool(params.get("has_up_collapse", False))
    has_inj = bool(params.get("has_injection", False))
    has_tap = bool(params.get("has_tap", False))
    streams_buf = raw["inputs"][0]["buffers"][0]
    if has_res:
        branch_buf = raw["inputs"][1]["buffers"][0]
        gate_buf = raw["inputs"][2]["buffers"][0]
        affine_buf = raw["inputs"][3]["buffers"][0]
        w_codes_buf, w_scales_buf = raw["inputs"][4]["buffers"][:2]
        up_in_idx = 5
    else:
        branch_buf = gate_buf = None
        affine_buf = raw["inputs"][1]["buffers"][0]
        w_codes_buf, w_scales_buf = raw["inputs"][2]["buffers"][:2]
        up_in_idx = 3

    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    if has_up:
        up_codes_buf, up_scales_buf = raw["inputs"][up_in_idx]["buffers"][:2]
        mixed_buf = out_bufs[0]
        inj_buf = out_bufs[1] if has_inj else None
        tap_buf = out_bufs[2 if has_inj else 1] if has_tap else None
        updated_buf = out_bufs[-1] if has_res else None
        norm_buf = None
        down_buf = _buffer(raw, "workspaces", "hc_down")
        inv_rms_buf = _buffer(raw, "workspaces", "hc_inv_rms")
    else:
        up_codes_buf = up_scales_buf = mixed_buf = inj_buf = tap_buf = inv_rms_buf = None
        if has_res:
            updated_buf, norm_buf, down_buf = out_bufs[0], out_bufs[1], out_bufs[2]
        else:
            updated_buf, norm_buf, down_buf = None, out_bufs[0], out_bufs[1]

    ref_buf = mixed_buf if has_up else down_buf
    m_cap = _static_shape(ref_buf["abi"], "local_capacity_shape")[0]
    width = int(params["out_width"])
    k = int(params["width"])
    tokens = emit_active_extent(ref_buf["abi"], 0)
    out_dtype = _triton_dtype(str(down_buf["abi"]["scalar_dtype"]))
    mixed_dtype = _triton_dtype(str(mixed_buf["abi"]["scalar_dtype"])) if mixed_buf is not None else "tl.float32"
    warps = int(params.get("compute_num_warps", 4))
    common = {
        "streams_ptr": _pointer(streams_buf),
        "streams_stride": streams_buf["abi"]["scalar_storage_strides"][0],
        "branch_ptr": _pointer(branch_buf) if branch_buf is not None else "None",
        "branch_stride": branch_buf["abi"]["scalar_storage_strides"][0] if branch_buf is not None else 0,
        "gate_ptr": _pointer(gate_buf) if gate_buf is not None else "None",
        "gate_stride": gate_buf["abi"]["scalar_storage_strides"][0] if gate_buf is not None else 0,
        "affine_ptr": _pointer(affine_buf),
        "weight_ptr": _pointer(w_codes_buf),
        "scale_ptr": _pointer(w_scales_buf),
        "updated_ptr": _pointer(updated_buf) if updated_buf is not None else "None",
        "norm_ptr": _pointer(norm_buf) if norm_buf is not None else "None",
        "norm_stride": norm_buf["abi"]["scalar_storage_strides"][0] if norm_buf is not None else 8192,
        "down_ptr": _pointer(down_buf),
        "down_stride": down_buf["abi"]["scalar_storage_strides"][0],
        "has_up_collapse": has_up,
        "inv_rms_ptr": _pointer(inv_rms_buf) if inv_rms_buf is not None else "None",
        "up_weight_ptr": _pointer(up_codes_buf) if up_codes_buf is not None else "None",
        "up_scale_ptr": _pointer(up_scales_buf) if up_scales_buf is not None else "None",
        "mixed_ptr": _pointer(mixed_buf) if mixed_buf is not None else "None",
        "mixed_stride": mixed_buf["abi"]["scalar_storage_strides"][0] if mixed_buf is not None else 2048,
        "mixed_dtype": mixed_dtype,
        "stream_scale": repr(float(params.get("stream_scale", 0.5))),
        "head_scale": repr(float(params.get("head_scale", 0.25))),
        "head_silu": bool(params.get("head_silu", True)),
        "inj_ptr": _pointer(inj_buf) if inj_buf is not None else "None",
        "inj_stride": inj_buf["abi"]["scalar_storage_strides"][0] if inj_buf is not None else 4,
        "inj_dtype": _triton_dtype(str(inj_buf["abi"]["scalar_dtype"])) if inj_buf is not None else "tl.float32",
        "has_injection": has_inj,
        "inj_in_scale": repr(float(params.get("inj_in_scale", 0.25))),
        "inj_out_scale": repr(float(params.get("inj_out_scale", 2.0))),
        "tap_ptr": _pointer(tap_buf) if tap_buf is not None else "None",
        "tap_stride": tap_buf["abi"]["scalar_storage_strides"][0] if tap_buf is not None else 2048,
        "has_tap": has_tap,
        "tokens": tokens,
        "width": width,
        "k": k,
        "out_dtype": out_dtype,
        "has_residual": has_res,
        "gate_col_offset": int(params.get("gate_col_offset", 0)),
        "gate_in_scale": repr(float(params.get("gate_in_scale", 0.0))),
        "gate_out_scale": repr(float(params.get("gate_out_scale", 0.0))),
        "epsilon": repr(float(params.get("epsilon", 1e-6))),
        "weight_bias": repr(float(params.get("weight_bias", 0.0))),
        "warps": warps,
    }
    if params.get("kernel_scheme") == "hc8_norm_dp4a_m8":
        groups = max(1, -(-m_cap // 8))
        tiles_n = -(-width // 4)
        phases = [
            ("inject_norm_q8", (4, m_cap, 1), 4, None),
            ("dp4a", (tiles_n, 1, 1), warps, None),
        ]
        if has_up:
            phases.append(("up_collapse", (64, 1, 1), 4, None))
        return {
            **common,
            "groups": groups,
            "q8_codes_ptr": _pointer(_buffer(raw, "workspaces", "q8_codes")),
            "q8_scales_ptr": _pointer(_buffer(raw, "workspaces", "q8_scales")),
            "native_phases": tuple(phases),
        }
    sm_count = max(1, int(params.get("sm_count", 36)))
    phases = [
        ("inject_norm_pack", (8 * sm_count, 1, 1), 8, None),
        ("pack_w", (4 * sm_count, 1, 1), 4, None),
        ("mma", (6 * sm_count, 1, 1), warps, None),
    ]
    extra_ws = {"hc_hi_ptr": "None", "hc_hs_ptr": "None"}
    if has_up:
        extra_ws = {
            "hc_hi_ptr": _pointer(_buffer(raw, "workspaces", "hc_hi")),
            "hc_hs_ptr": _pointer(_buffer(raw, "workspaces", "hc_hs")),
        }
        phases.extend((
            ("preq_head", (4 * sm_count, 1, 1), 4, None),
            ("up_collapse", (4 * sm_count, 1, 1), 4, None),
        ))
    return {
        **common,
        **extra_ws,
        "tile_m": int(params["tile_m"]),
        "tile_n": int(params["tile_n"]),
        "tile_k": int(params["tile_k"]),
        "num_stages": int(params["num_stages"]),
        "hc_x_i8_ptr": _pointer(_buffer(raw, "workspaces", "hc_x_i8")),
        "hc_x_sc_ptr": _pointer(_buffer(raw, "workspaces", "hc_x_sc")),
        "hc_w_i8_ptr": _pointer(_buffer(raw, "workspaces", "hc_w_i8")),
        "hc_w_sc_ptr": _pointer(_buffer(raw, "workspaces", "hc_w_sc")),
        "native_phases": tuple(phases),
    }


@register_workspace_calculator("hc_norm_down")
def _reserve_hc_norm_down_workspaces(*, variant, module, node, candidate, workspace, **_):
    x_t = tensor_of(module.node_map[node.inputs[0]].type)
    tok_dim = x_t.shape[0]
    m_max = tok_dim.fixed_value if tok_dim.is_fixed else (tok_dim.maximum or 1)
    k = int(candidate.parameters["width"])
    n = int(candidate.parameters["out_width"])
    has_up = bool(candidate.parameters.get("has_up_collapse", False))
    if has_up:
        workspace("hc_inv_rms", DType.FLOAT32, (tok_dim, 4), 128)
        workspace("hc_down", DType.FLOAT32, (tok_dim, n), 128)
    if variant == "sm120_hc8_norm_dp4a_m8":
        groups = -(-m_max // 8)
        workspace("q8_codes", DType.INT32, (groups * 2 * k,), 128)
        workspace("q8_scales", DType.FLOAT32, (groups * (k // 4),), 128)
    else:
        segs = k // 2048
        workspace("hc_x_i8", DType.UINT8, (tok_dim, k), 128)
        workspace("hc_x_sc", DType.FLOAT32, (tok_dim, segs), 128)
        workspace("hc_w_i8", DType.UINT8, (n, k), 128)
        workspace("hc_w_sc", DType.FLOAT32, (n, segs), 128)
        if has_up:
            workspace("hc_hi", DType.UINT8, (tok_dim, 256), 128)
            workspace("hc_hs", DType.FLOAT32, (tok_dim, 8), 128)
