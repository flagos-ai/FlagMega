# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 Split-KV direct-FP8 GQA candidate provider, workspace sizing, and call encoder."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _buffer,
    _pointer,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.workspaces import (
    register_workspace_calculator,
)
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.ir import DType, Node


def _split_kv_geometry(m: int, hq: int, lp: int, d: int, fp8_qkv: bool) -> dict[str, int | bool]:
    m_q = m * hq
    bm = 32 if fp8_qkv else 16
    bn = 64 if fp8_qkv else 128
    wm, wn = (2, 4) if fp8_qkv else (1, 4)
    prefix_splits = -(-lp // bn)
    splits = prefix_splits + 1
    q_tiles = -(-m_q // bm)
    return {
        "m_q": m_q,
        "bm": bm,
        "bn": bn,
        "wm": wm,
        "wn": wn,
        "splits": splits,
        "partials_grid": q_tiles * splits,
        "combine_warps": 1 if fp8_qkv else 4,
        "split_parallel": not fp8_qkv,
        "combine_grid": m_q,
        "col_v": False,
        "half_acc": bool(fp8_qkv),
    }


@register_fused_region_provider("split_kv_fp8_gqa")
def propose_split_kv_fp8_gqa(node: Node, context, hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or context.codegen_backend not in (None, "triton"):
        return None
    candidates = context.implementations("split_kv_fp8_gqa", node=node)
    if not candidates:
        return None
    m, hq, d, lp = int(hint["m"]), int(hint["hq"]), int(hint["d"]), int(hint["lp"])
    if d < 64 or (d & (d - 1)) != 0:
        return None
    fp8_qkv = bool(hint.get("fp8_qkv", False))
    geom = _split_kv_geometry(m, hq, lp, d, fp8_qkv)
    params = {
        "m": m,
        "hq": hq,
        "d": d,
        "lp": lp,
        "scale": float(hint.get("scale", d ** -0.5)),
        "fp8_qkv": fp8_qkv,
        "emit_nvfp4": bool(hint.get("emit_nvfp4", False)),
        "out_multiplier": float(hint.get("out_multiplier", 0.0)),
        "supports_static_pdl": True,
        **geom,
    }
    return _proposal((context.configure_implementation(candidates[0], semantic_parameters=params),))


@register_workspace_calculator("split_kv_fp8_gqa")
def _reserve_split_kv_workspaces(*, candidate, workspace, **_):
    p = candidate.parameters
    splits, m_q, d = int(p["splits"]), int(p["m_q"]), int(p["d"])
    pa_dtype = DType.FLOAT16 if p.get("half_acc") else DType.FLOAT32
    workspace("pa", pa_dtype, (splits, m_q, d), 128)
    workspace("pm", DType.FLOAT32, (splits, m_q), 128)
    workspace("pl", DType.FLOAT32, (splits, m_q), 128)


@register_builtin_family_encoder("split_kv_fp8_gqa", category="attention")
def split_kv_fp8_gqa_call(raw) -> dict[str, object]:
    p = raw["parameters"]
    q_buf = raw["inputs"][0]["buffers"][0]
    k_buf = raw["inputs"][1]["buffers"][0]
    v_buf = raw["inputs"][2]["buffers"][0]
    pk_buf = raw["inputs"][3]["buffers"][0]
    pv_buf = raw["inputs"][4]["buffers"][0]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    emit_nvfp4 = bool(p.get("emit_nvfp4", False))
    out_ptr = _pointer(out_bufs[0])
    scales_ptr = _pointer(out_bufs[1]) if emit_nvfp4 else "None"
    partials_grid = int(p["partials_grid"])
    combine_grid = int(p["combine_grid"])
    partials_warps = int(p["wm"]) * int(p["wn"])
    combine_warps = int(p["combine_warps"])
    return {
        "q_ptr": _pointer(q_buf),
        "k_ptr": _pointer(k_buf),
        "v_ptr": _pointer(v_buf),
        "pk_ptr": _pointer(pk_buf),
        "pv_ptr": _pointer(pv_buf),
        "pa_ptr": _pointer(_buffer(raw, "workspaces", "pa")),
        "pm_ptr": _pointer(_buffer(raw, "workspaces", "pm")),
        "pl_ptr": _pointer(_buffer(raw, "workspaces", "pl")),
        "out_ptr": out_ptr,
        "scales_ptr": scales_ptr,
        "m_q": int(p["m_q"]),
        "d": int(p["d"]),
        "scale": float(p.get("scale", int(p["d"]) ** -0.5)),
        "lc": int(p["lp"]),
        "li": int(p["m"]),
        "bm": int(p["bm"]),
        "bn": int(p["bn"]),
        "wm": int(p["wm"]),
        "wn": int(p["wn"]),
        "splits": int(p["splits"]),
        "combine_warps": combine_warps,
        "split_parallel": bool(p["split_parallel"]),
        "fp8_qkv": bool(p["fp8_qkv"]),
        "col_v": bool(p["col_v"]),
        "half_acc": bool(p["half_acc"]),
        "out_multiplier": float(p["out_multiplier"]),
        "handles_pdl": True,
        "native_phases": (
            ("partials", (partials_grid, 1, 1), partials_warps, None),
            ("combine", (combine_grid, 1, 1), combine_warps, None),
        ),
    }


__all__ = ["propose_split_kv_fp8_gqa", "split_kv_fp8_gqa_call"]
