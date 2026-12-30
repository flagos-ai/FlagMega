# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 Skinny-M (1 <= M <= 15) Row-M deferred-RMS NVFP4 candidate providers and call encoders."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _pointer,
    register_builtin_family_encoder,
)
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.ir import Node
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


def _propose_skinny(node: Node, context, family: str, work: int, warps: int, params: dict[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or context.codegen_backend not in (None, "triton"):
        return None
    candidates = context.implementations(family, node=node)
    if not candidates:
        return None
    full = {
        **params,
        "compute_num_warps": warps,
        "supports_static_pdl": True,
        "task_mapping": TaskLaunchRecipe(work, 1, "ordinary").to_data(),
    }
    return _proposal((context.configure_implementation(candidates[0], semantic_parameters=full),))


@register_fused_region_provider("skinny_dense_deferred_nvfp4")
def propose_skinny_dense_deferred(node: Node, context, hint: Mapping[str, object]):
    m, n, k, bn = int(hint["m"]), int(hint["n"]), int(hint["k"]), int(hint["bn"])
    if k not in (16, 32, 64, 128) or n % bn != 0:
        return None
    return _propose_skinny(
        node, context, "skinny_dense_deferred_nvfp4", n // bn, 4,
        {
            "m": m, "n": n, "k": k, "bn": bn,
            "scale_offset": float(hint.get("scale_offset", 1.0)),
        },
    )


@register_fused_region_provider("skinny_qkv_deferred_rope")
def propose_skinny_qkv_deferred(node: Node, context, hint: Mapping[str, object]):
    m, k = int(hint["m"]), int(hint["k"])
    hd, hq, hk = int(hint["head_dim"]), int(hint["num_q_heads"]), int(hint["num_kv_heads"])
    bn, scale_rows = int(hint["bn"]), int(hint["scale_rows"])
    work = (hq + 2 * hk) * ((hd // 2) // bn)
    bk = 256 if k % 256 == 0 else 128
    return _propose_skinny(
        node, context, "skinny_qkv_deferred_rope", work, 2,
        {
            "m": m, "k": k, "head_dim": hd, "num_q_heads": hq, "num_kv_heads": hk,
            "bn": bn, "bk": bk, "num_stages": 4, "scale_rows": scale_rows,
            "psq_groups": int(hint.get("psq_groups", k // 32)),
            "epsilon": float(hint.get("epsilon", 1e-6)),
            "fp8_out": bool(hint.get("fp8_out", False)),
            "enable_fp_fusion": False,
        },
    )


@register_fused_region_provider("skinny_geglu_deferred_nvfp4")
def propose_skinny_geglu_deferred(node: Node, context, hint: Mapping[str, object]):
    m, n, k = int(hint["m"]), int(hint["n"]), int(hint["k"])
    bn, scale_rows = int(hint["bn"]), int(hint["scale_rows"])
    bk = 256 if k % 256 == 0 else 128
    return _propose_skinny(
        node, context, "skinny_geglu_deferred_nvfp4", n // bn, 4,
        {
            "m": m, "n": n, "k": k, "bn": bn, "bk": bk, "num_stages": 3,
            "scale_rows": scale_rows,
            "psq_groups": int(hint.get("psq_groups", k // 32)),
            "epsilon": float(hint.get("epsilon", 1e-6)),
            "out_multiplier": float(hint.get("out_multiplier", 8.0)),
            "enable_fp_fusion": False,
        },
    )


@register_fused_region_provider("skinny_linear_gated_residual_deferred")
def propose_skinny_linear_gated(node: Node, context, hint: Mapping[str, object]):
    m, n, k = int(hint["m"]), int(hint["n"]), int(hint["k"])
    bn, scale_rows = int(hint["bn"]), int(hint["scale_rows"])
    long_k = k >= 4096 and k % 1024 == 0
    bk = 1024 if long_k else (256 if k % 256 == 0 else 128)
    warps = 4 if long_k else 2
    num_stages = 3 if long_k else 4
    return _propose_skinny(
        node, context, "skinny_linear_gated_residual_deferred", n // bn, warps,
        {
            "m": m, "n": n, "k": k, "bn": bn, "bk": bk, "num_stages": num_stages,
            "scale_rows": scale_rows,
            "static_multiplier": float(hint.get("static_multiplier", 8.0)),
            "scale_offset": float(hint.get("scale_offset", 1.0)),
            "has_q_handoff": bool(hint.get("has_q_handoff", False)),
            "has_psq_only": bool(hint.get("has_psq_only", False)),
            "prefetch_steps": 3 if long_k else 2,
            "prefetch_stride": 128 if long_k else 64,
            "pdl_release": "step:1" if long_k else "prefetch",
            "enable_fp_fusion": False,
        },
    )


@register_fused_region_provider("skinny_adarms_dense_euler")
def propose_skinny_adarms_euler(node: Node, context, hint: Mapping[str, object]):
    m, n, k = int(hint["m"]), int(hint["n"]), int(hint["k"])
    if n not in (16, 32, 64, 128) or k < 64 or (k & (k - 1)) != 0:
        return None
    bn = 8 if n % 8 == 0 else n
    return _propose_skinny(
        node, context, "skinny_adarms_dense_euler", m * (n // bn), 4,
        {
            "m": m, "n": n, "k": k, "bn": bn,
            "dt": float(hint["dt"]),
            "epsilon": float(hint.get("epsilon", 1e-6)),
            "scale_offset": float(hint.get("scale_offset", 1.0)),
            "psq_groups": int(hint.get("psq_groups", 0)),
            "enable_fp_fusion": False,
        },
    )


@register_builtin_family_encoder("skinny_dense_deferred_nvfp4", category="matmul")
def skinny_dense_deferred_call(raw) -> dict[str, object]:
    p = raw["parameters"]
    in_bufs = [item["buffers"][0] for item in raw["inputs"]]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    return {
        "action_ptr": _pointer(in_bufs[0]),
        "w_ptr": _pointer(in_bufs[1]),
        "bias_ptr": _pointer(in_bufs[2]),
        "scale_ptr": _pointer(in_bufs[3]),
        "shift_ptr": _pointer(in_bufs[4]),
        "out_ptr": _pointer(out_bufs[0]),
        "q_ptr": _pointer(out_bufs[1]),
        "s_ptr": _pointer(out_bufs[2]),
        "psq_ptr": _pointer(out_bufs[3]),
        "m": int(p["m"]), "n": int(p["n"]), "k": int(p["k"]), "bn": int(p["bn"]),
        "warps": int(p["compute_num_warps"]),
        "scale_offset": float(p["scale_offset"]),
        "handles_pdl": True,
    }


@register_builtin_family_encoder("skinny_qkv_deferred_rope", category="matmul")
def skinny_qkv_deferred_call(raw) -> dict[str, object]:
    p = raw["parameters"]
    q_in_bufs = raw["inputs"][0]["buffers"]
    psq_buf = raw["inputs"][1]["buffers"][0]
    w_buf = raw["inputs"][2]["buffers"][0]
    ws_buf = raw["inputs"][3]["buffers"][0]
    wg_buf = raw["inputs"][4]["buffers"][0]
    rope_buf = raw["inputs"][5]["buffers"][0]
    out_bufs = [item["buffers"][0] for item in raw["outputs"]]
    return {
        "q_in_ptr": _pointer(q_in_bufs[0]),
        "s_in_ptr": _pointer(q_in_bufs[1]),
        "psq_ptr": _pointer(psq_buf),
        "w_ptr": _pointer(w_buf),
        "ws_ptr": _pointer(ws_buf),
        "wg_ptr": _pointer(wg_buf),
        "rope_ptr": _pointer(rope_buf),
        "q_out_ptr": _pointer(out_bufs[0]),
        "k_out_ptr": _pointer(out_bufs[1]),
        "v_out_ptr": _pointer(out_bufs[2]),
        "m": int(p["m"]), "k": int(p["k"]), "head_dim": int(p["head_dim"]),
        "num_q_heads": int(p["num_q_heads"]), "num_kv_heads": int(p["num_kv_heads"]),
        "bn": int(p["bn"]), "bk": int(p["bk"]), "num_stages": int(p["num_stages"]),
        "warps": int(p["compute_num_warps"]), "scale_rows": int(p["scale_rows"]),
        "psq_groups": int(p["psq_groups"]), "epsilon": float(p["epsilon"]),
        "fp8_out": bool(p["fp8_out"]),
        "handles_pdl": True,
    }


@register_builtin_family_encoder("skinny_geglu_deferred_nvfp4", category="matmul")
def skinny_geglu_deferred_call(raw) -> dict[str, object]:
    p = raw["parameters"]
    q_in_bufs = raw["inputs"][0]["buffers"]
    psq_buf = raw["inputs"][1]["buffers"][0]
    w_buf = raw["inputs"][2]["buffers"][0]
    ws_buf = raw["inputs"][3]["buffers"][0]
    wg_buf = raw["inputs"][4]["buffers"][0]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    return {
        "q_in_ptr": _pointer(q_in_bufs[0]),
        "s_in_ptr": _pointer(q_in_bufs[1]),
        "psq_ptr": _pointer(psq_buf),
        "w_ptr": _pointer(w_buf),
        "ws_ptr": _pointer(ws_buf),
        "wg_ptr": _pointer(wg_buf),
        "q_out_ptr": _pointer(out_bufs[0]),
        "s_out_ptr": _pointer(out_bufs[1]),
        "m": int(p["m"]), "n": int(p["n"]), "k": int(p["k"]),
        "bn": int(p["bn"]), "bk": int(p["bk"]), "num_stages": int(p["num_stages"]),
        "warps": int(p["compute_num_warps"]), "scale_rows": int(p["scale_rows"]),
        "psq_groups": int(p["psq_groups"]), "epsilon": float(p["epsilon"]),
        "out_multiplier": float(p["out_multiplier"]),
        "handles_pdl": True,
    }


@register_builtin_family_encoder("skinny_linear_gated_residual_deferred", category="matmul")
def skinny_linear_gated_call(raw) -> dict[str, object]:
    p = raw["parameters"]
    act_bufs = raw["inputs"][0]["buffers"]
    hidden_buf = raw["inputs"][1]["buffers"][0]
    gate_buf = raw["inputs"][2]["buffers"][0]
    w_buf = raw["inputs"][3]["buffers"][0]
    ws_buf = raw["inputs"][4]["buffers"][0]
    wg_buf = raw["inputs"][5]["buffers"][0]
    has_q = bool(p.get("has_q_handoff", False))
    has_psq_only = bool(p.get("has_psq_only", False))
    scale_ptr = _pointer(raw["inputs"][6]["buffers"][0]) if has_q else "None"
    shift_ptr = _pointer(raw["inputs"][7]["buffers"][0]) if has_q else "None"
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    out_ptr = _pointer(out_bufs[0])
    if has_q:
        q_ptr, s_ptr, psq_ptr = _pointer(out_bufs[1]), _pointer(out_bufs[2]), _pointer(out_bufs[3])
    elif has_psq_only:
        q_ptr, s_ptr, psq_ptr = "None", "None", _pointer(out_bufs[1])
    else:
        q_ptr, s_ptr, psq_ptr = "None", "None", "None"
    return {
        "a_ptr": _pointer(act_bufs[0]),
        "as_ptr": _pointer(act_bufs[1]),
        "x_ptr": _pointer(hidden_buf),
        "gate_ptr": _pointer(gate_buf),
        "w_ptr": _pointer(w_buf),
        "ws_ptr": _pointer(ws_buf),
        "wg_ptr": _pointer(wg_buf),
        "scale_ptr": scale_ptr,
        "shift_ptr": shift_ptr,
        "out_ptr": out_ptr,
        "q_ptr": q_ptr,
        "s_ptr": s_ptr,
        "psq_ptr": psq_ptr,
        "m": int(p["m"]), "n": int(p["n"]), "k": int(p["k"]),
        "bn": int(p["bn"]), "bk": int(p["bk"]), "num_stages": int(p["num_stages"]),
        "warps": int(p["compute_num_warps"]), "scale_rows": int(p["scale_rows"]),
        "static_multiplier": float(p["static_multiplier"]),
        "scale_offset": float(p["scale_offset"]),
        "prefetch_steps": int(p.get("prefetch_steps", 2)),
        "prefetch_stride": int(p.get("prefetch_stride", 64)),
        "pdl_release": str(p.get("pdl_release", "prefetch")),
        "handles_pdl": True,
    }


@register_builtin_family_encoder("skinny_adarms_dense_euler", category="matmul")
def skinny_adarms_euler_call(raw) -> dict[str, object]:
    p = raw["parameters"]
    in_bufs = [item["buffers"][0] for item in raw["inputs"]]
    out_buf = raw["outputs"][0]["buffers"][0]
    psq_groups = int(p.get("psq_groups", 0))
    psq_ptr = _pointer(in_bufs[6]) if psq_groups and len(in_bufs) > 6 else "None"
    return {
        "x_ptr": _pointer(in_bufs[0]),
        "scale_ptr": _pointer(in_bufs[1]),
        "shift_ptr": _pointer(in_bufs[2]),
        "w_ptr": _pointer(in_bufs[3]),
        "bias_ptr": _pointer(in_bufs[4]),
        "action_ptr": _pointer(in_bufs[5]),
        "psq_ptr": psq_ptr,
        "out_ptr": _pointer(out_buf),
        "m": int(p["m"]), "n": int(p["n"]), "k": int(p["k"]), "bn": int(p["bn"]),
        "warps": int(p["compute_num_warps"]), "dt": float(p["dt"]),
        "epsilon": float(p["epsilon"]), "scale_offset": float(p["scale_offset"]),
        "psq_groups": psq_groups,
        "handles_pdl": True,
    }


__all__ = [
    "propose_skinny_adarms_euler",
    "propose_skinny_dense_deferred",
    "propose_skinny_geglu_deferred",
    "propose_skinny_linear_gated",
    "propose_skinny_qkv_deferred",
]
