# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 NVFP4-5D (128 < M <= 640) QKV, GeGLU, linear epilogue, and Split-K residual-norm providers."""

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
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


def _propose_5d(node: Node, context, family: str, work: int, warps: int, params: dict[str, object]):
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


@register_fused_region_provider("nvfp4_qkv")
def propose_nvfp4_qkv(node: Node, context, hint: Mapping[str, object]):
    m, k = int(hint["m"]), int(hint["k"])
    widths = [int(w) for w in hint["widths"]]
    total_n = sum(widths)
    has_rope = bool(hint.get("has_rope", False))
    head_dim = int(hint.get("head_dim", 256))
    bm = 64 if has_rope else (128 if (m % 128 == 0 or total_n >= 2048) else 64)
    bn, bk = 128, 128
    if (has_rope and (head_dim <= 0 or head_dim % bn != 0)) or k % bk != 0 or total_n % bn != 0:
        return None
    wm, wn = 2, 2
    work = -(-m // bm) * (total_n // bn)
    tail16 = (not has_rope) and m % bm != 0 and m % bm <= 16
    return _propose_5d(
        node, context, "nvfp4_qkv", work, wm * wn,
        {
            "m": m, "k": k,
            "n0": widths[0], "n1": widths[1], "n2": widths[2] if len(widths) == 3 else 0,
            "bm": bm, "bn": bn, "bk": bk, "wm": wm, "wn": wn, "num_stages": 3, "group_m": 0,
            "s_rows_a": int(hint["s_rows_a"]), "s_rows_b": int(hint.get("s_rows_b", 128)),
            "has_bias": bool(hint.get("has_bias", False)),
            "has_rope": bool(hint.get("has_rope", False)),
            "head_dim": int(hint.get("head_dim", 256)),
            "rot_flags": list(hint.get("rot_flags", [False, False, False])),
            "modes": list(hint.get("modes", [0, 0, 0])),
            "out_slots": list(hint.get("out_slots", [])),
            "tail16": tail16, "evict": "",
        },
    )


@register_fused_region_provider("nvfp4_geglu")
def propose_nvfp4_geglu(node: Node, context, hint: Mapping[str, object]):
    m, n, k = int(hint["m"]), int(hint["n"]), int(hint["k"])
    bm, bn, bk = 128, 128, 128
    wm, wn = 2, 2
    tail16 = m % bm != 0 and m % bm <= 16
    s_out_rows = int(hint.get("s_out_rows", 0))
    tail_bn = 128 * wm * wn
    register_tail = tail16 and m >= bm and tail_bn % bn == 0 and (2 * n) % tail_bn == 0
    work = (
        ((2 * n) // tail_bn) * ((m // bm) * (tail_bn // bn) + 1)
        if register_tail
        else -(-m // bm) * -(-(2 * n) // bn)
    )
    return _propose_5d(
        node, context, "nvfp4_geglu", work, wm * wn,
        {
            "m": m, "n": n, "k": k, "bm": bm, "bn": bn, "bk": bk,
            "wm": wm, "wn": wn, "num_stages": 3, "group_m": 0,
            "s_rows_a": int(hint["s_rows_a"]), "s_rows_b": int(hint.get("s_rows_b", 128)),
            "nvfp4_scale_rows": s_out_rows,
            "s_out_rows": s_out_rows,
            "global_scale": float(hint.get("global_scale", 8.0 if s_out_rows else 1.0)),
            "tail16": tail16,
            "register_tail": register_tail,
            "fast_gelu": True,
            "evict": "evict_first",
            "enable_fp_fusion": False,
        },
    )


@register_fused_region_provider("nvfp4_linear_epilogue")
def propose_nvfp4_linear_epilogue(node: Node, context, hint: Mapping[str, object]):
    m, n, k = int(hint["m"]), int(hint["n"]), int(hint["k"])
    apply_gelu = bool(hint.get("apply_gelu", False))
    has_residual = bool(hint.get("has_residual", False))
    s_out_rows = int(hint.get("s_out_rows", 0))
    if apply_gelu and s_out_rows:
        bm, bn, bk, wm, wn, num_stages = 128, 128, 128, 2, 2, 3
    elif k >= 4096 and k % 256 == 0 and m % 128 == 0:
        bm, bn, bk, wm, wn, num_stages = 128, 128, 256, 4, 2, 3
    else:
        bm, bn, bk, wm, wn, num_stages = 64, 128, 128, 2, 2, 3
    tail16 = m % bm != 0 and m % bm <= 16
    work = -(-m // bm) * -(-n // bn)
    coalesced_residual = has_residual and not s_out_rows and bm == 64
    return _propose_5d(
        node, context, "nvfp4_linear_epilogue", work, wm * wn,
        {
            "m": m, "n": n, "k": k, "bm": bm, "bn": bn, "bk": bk,
            "wm": wm, "wn": wn, "num_stages": num_stages, "group_m": 0,
            "s_rows_a": int(hint["s_rows_a"]), "s_rows_b": int(hint.get("s_rows_b", 128)),
            "nvfp4_scale_rows": s_out_rows,
            "s_out_rows": s_out_rows,
            "global_scale": float(hint.get("global_scale", 1.0)),
            "has_bias": bool(hint.get("has_bias", False)),
            "has_residual": has_residual,
            "apply_gelu": apply_gelu,
            "coalesced_residual": coalesced_residual,
            "tail16": tail16,
            "evict": "evict_first" if k >= 8192 else "",
            "enable_fp_fusion": False if (apply_gelu and s_out_rows) else None,
        },
    )


@register_fused_region_provider("nvfp4_splitk_residual_norm")
def propose_nvfp4_splitk_residual_norm(node: Node, context, hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or context.codegen_backend not in (None, "triton"):
        return None
    candidates = context.implementations("nvfp4_splitk_residual_norm", node=node)
    if not candidates:
        return None
    m, n, k = int(hint["m"]), int(hint["n"]), int(hint["k"])
    bm, bn, bk = 128, 128, 128
    wm, wn = 2, 2
    split_k = 3
    s_out_rows = int(hint["s_out_rows"])
    padded_m = -(-m // s_out_rows) * s_out_rows
    tail16 = m % bm != 0 and m % bm <= 16
    tail_bn = 128 * wm * wn
    reg_tail = 1 if (tail16 and m >= bm and tail_bn % bn == 0 and n % tail_bn == 0) else 0
    per_part = (
        (n // tail_bn) * ((m // bm) * (tail_bn // bn) + 1)
        if reg_tail
        else (-(-m // bm)) * (-(-n // bn))
    )
    splitk_grid = split_k * per_part
    reduce_rows_per_task = 1
    reduce_grid = padded_m
    params = {
        "m": m, "n": n, "k": k, "bm": bm, "bn": bn, "bk": bk,
        "wm": wm, "wn": wn, "num_stages": 3, "split_k": split_k,
        "s_rows_a": int(hint["s_rows_a"]), "s_rows_b": int(hint.get("s_rows_b", 128)),
        "nvfp4_scale_rows": s_out_rows, "s_out_rows": s_out_rows,
        "emit_res": bool(hint.get("emit_res", False)),
        "epsilon": float(hint.get("epsilon", 1e-6)),
        "weight_offset": float(hint.get("weight_offset", 1.0)),
        "tail16": tail16, "register_tail_tiles": reg_tail,
        "coalesced_store": True, "evict": "",
        "splitk_grid": splitk_grid, "reduce_grid": reduce_grid,
        "reduce_rows_per_task": reduce_rows_per_task,
        "compute_num_warps": wm * wn,
        "supports_static_pdl": True,
    }
    return _proposal((context.configure_implementation(candidates[0], semantic_parameters=params),))


@register_workspace_calculator("nvfp4_splitk_residual_norm")
def _reserve_splitk_workspaces(*, candidate, workspace, **_):
    p = candidate.parameters
    workspace("partial", DType.BFLOAT16, (int(p["split_k"]), int(p["m"]), int(p["n"])), 128)


@register_builtin_family_encoder("nvfp4_qkv", category="matmul")
def nvfp4_qkv_call(raw) -> dict[str, object]:
    p = raw["parameters"]
    a_bufs = raw["inputs"][0]["buffers"]
    ag_buf = raw["inputs"][1]["buffers"][0]
    w_buf = raw["inputs"][2]["buffers"][0]
    ws_buf = raw["inputs"][3]["buffers"][0]
    wg_buf = raw["inputs"][4]["buffers"][0]
    idx = 5
    bias_ptr = "None"
    if p.get("has_bias"):
        bias_ptr = _pointer(raw["inputs"][idx]["buffers"][0])
        idx += 1
    rope_ptr = "None"
    if p.get("has_rope"):
        rope_ptr = _pointer(raw["inputs"][idx]["buffers"][0])
    outs = [item["buffers"][0] for item in raw["outputs"]]
    slot_map = {slot: _pointer(buf) for slot, buf in zip(p["out_slots"], outs, strict=True)}
    rot = list(p["rot_flags"]) + [False, False, False]
    modes = list(p["modes"]) + [0, 0, 0]
    return {
        "a_ptr": _pointer(a_bufs[0]), "as_ptr": _pointer(a_bufs[1]), "ag_ptr": _pointer(ag_buf),
        "b_ptr": _pointer(w_buf), "bs_ptr": _pointer(ws_buf), "bg_ptr": _pointer(wg_buf),
        "bias_ptr": bias_ptr, "rope_ptr": rope_ptr,
        "out0": slot_map.get("bf16_0", "None"), "out1": slot_map.get("bf16_1", "None"),
        "out2": slot_map.get("bf16_2", "None"),
        "fp8_0": slot_map.get("fp8_0", "None"), "fp8_1": slot_map.get("fp8_1", "None"),
        "fp8_2": slot_map.get("fp8_2", "None"),
        "m": int(p["m"]), "n0": int(p["n0"]), "n1": int(p["n1"]), "n2": int(p["n2"]), "k": int(p["k"]),
        "bm": int(p["bm"]), "bn": int(p["bn"]), "bk": int(p["bk"]),
        "wm": int(p["wm"]), "wn": int(p["wn"]), "num_stages": int(p["num_stages"]), "group_m": int(p["group_m"]),
        "head_dim": int(p["head_dim"]),
        "r0": bool(rot[0]), "r1": bool(rot[1]), "r2": bool(rot[2]),
        "m0": int(modes[0]), "m1": int(modes[1]), "m2": int(modes[2]),
        "s_rows_a": int(p["s_rows_a"]), "s_rows_b": int(p["s_rows_b"]),
        "tail16": bool(p["tail16"]), "evict": str(p.get("evict", "")),
        "handles_pdl": True,
    }


@register_builtin_family_encoder("nvfp4_geglu", category="matmul")
def nvfp4_geglu_call(raw) -> dict[str, object]:
    p = raw["parameters"]
    a_bufs = raw["inputs"][0]["buffers"]
    ag_buf = raw["inputs"][1]["buffers"][0]
    w_buf = raw["inputs"][2]["buffers"][0]
    ws_buf = raw["inputs"][3]["buffers"][0]
    wg_buf = raw["inputs"][4]["buffers"][0]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    s_out_rows = int(p["s_out_rows"])
    return {
        "a_ptr": _pointer(a_bufs[0]), "as_ptr": _pointer(a_bufs[1]), "ag_ptr": _pointer(ag_buf),
        "b_ptr": _pointer(w_buf), "bs_ptr": _pointer(ws_buf),
        "gg_ptr": _pointer(wg_buf), "ug_ptr": f"({_pointer(wg_buf)} + 1)",
        "out_ptr": _pointer(out_bufs[0]),
        "s_out_ptr": _pointer(out_bufs[1]) if s_out_rows else "None",
        "m": int(p["m"]), "n": int(p["n"]), "k": int(p["k"]),
        "bm": int(p["bm"]), "bn": int(p["bn"]), "bk": int(p["bk"]),
        "wm": int(p["wm"]), "wn": int(p["wn"]), "num_stages": int(p["num_stages"]), "group_m": int(p["group_m"]),
        "s_rows_a": int(p["s_rows_a"]), "s_rows_b": int(p["s_rows_b"]),
        "s_out_rows": s_out_rows, "global_scale": float(p["global_scale"]),
        "tail16": bool(p["tail16"]), "register_tail": bool(p.get("register_tail", False)),
        "fast_gelu": bool(p.get("fast_gelu", True)), "evict": str(p.get("evict", "evict_first")),
        "handles_pdl": True,
    }


@register_builtin_family_encoder("nvfp4_linear_epilogue", category="matmul")
def nvfp4_linear_epilogue_call(raw) -> dict[str, object]:
    p = raw["parameters"]
    a_bufs = raw["inputs"][0]["buffers"]
    ag_buf = raw["inputs"][1]["buffers"][0]
    w_buf = raw["inputs"][2]["buffers"][0]
    ws_buf = raw["inputs"][3]["buffers"][0]
    wg_buf = raw["inputs"][4]["buffers"][0]
    idx = 5
    bias_ptr = "None"
    if p.get("has_bias"):
        bias_ptr = _pointer(raw["inputs"][idx]["buffers"][0])
        idx += 1
    res_ptr = "None"
    if p.get("has_residual"):
        res_ptr = _pointer(raw["inputs"][idx]["buffers"][0])
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    s_out_rows = int(p["s_out_rows"])
    return {
        "a_ptr": _pointer(a_bufs[0]), "as_ptr": _pointer(a_bufs[1]), "ag_ptr": _pointer(ag_buf),
        "b_ptr": _pointer(w_buf), "bs_ptr": _pointer(ws_buf), "bg_ptr": _pointer(wg_buf),
        "bias_ptr": bias_ptr, "res_ptr": res_ptr,
        "out_ptr": _pointer(out_bufs[0]),
        "s_out_ptr": _pointer(out_bufs[1]) if s_out_rows else "None",
        "m": int(p["m"]), "n": int(p["n"]), "k": int(p["k"]),
        "bm": int(p["bm"]), "bn": int(p["bn"]), "bk": int(p["bk"]),
        "wm": int(p["wm"]), "wn": int(p["wn"]), "num_stages": int(p["num_stages"]), "group_m": int(p["group_m"]),
        "s_rows_a": int(p["s_rows_a"]), "s_rows_b": int(p["s_rows_b"]),
        "s_out_rows": s_out_rows, "global_scale": float(p["global_scale"]),
        "apply_gelu": bool(p["apply_gelu"]),
        "coalesced_residual": bool(p.get("coalesced_residual", False)),
        "register_epilogue": bool(s_out_rows and p.get("apply_gelu")),
        "packed_gelu": bool(p.get("apply_gelu")),
        "tail16": bool(p["tail16"]), "evict": str(p.get("evict", "")),
        "handles_pdl": True,
    }


@register_builtin_family_encoder("nvfp4_splitk_residual_norm", category="matmul")
def nvfp4_splitk_residual_norm_call(raw) -> dict[str, object]:
    p = raw["parameters"]
    a_bufs = raw["inputs"][0]["buffers"]
    ag_buf = raw["inputs"][1]["buffers"][0]
    w_buf = raw["inputs"][2]["buffers"][0]
    ws_buf = raw["inputs"][3]["buffers"][0]
    wg_buf = raw["inputs"][4]["buffers"][0]
    res_buf = raw["inputs"][5]["buffers"][0]
    nw_buf = raw["inputs"][6]["buffers"][0]
    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    emit_res = bool(p.get("emit_res", False))
    if emit_res:
        res_out_ptr, q_ptr, s_ptr = _pointer(out_bufs[0]), _pointer(out_bufs[1]), _pointer(out_bufs[2])
    else:
        res_out_ptr, q_ptr, s_ptr = "None", _pointer(out_bufs[0]), _pointer(out_bufs[1])
    warps = int(p["compute_num_warps"])
    return {
        "a_ptr": _pointer(a_bufs[0]), "as_ptr": _pointer(a_bufs[1]), "ag_ptr": _pointer(ag_buf),
        "b_ptr": _pointer(w_buf), "bs_ptr": _pointer(ws_buf), "bg_ptr": _pointer(wg_buf),
        "res_ptr": _pointer(res_buf), "nw_ptr": _pointer(nw_buf),
        "partial_ptr": _pointer(_buffer(raw, "workspaces", "partial")),
        "res_out_ptr": res_out_ptr, "q_ptr": q_ptr, "s_ptr": s_ptr,
        "m": int(p["m"]), "n": int(p["n"]), "k": int(p["k"]),
        "bm": int(p["bm"]), "bn": int(p["bn"]), "bk": int(p["bk"]),
        "wm": int(p["wm"]), "wn": int(p["wn"]), "num_stages": int(p["num_stages"]),
        "split_k": int(p["split_k"]),
        "s_rows_a": int(p["s_rows_a"]), "s_rows_b": int(p["s_rows_b"]),
        "s_out_rows": int(p["s_out_rows"]),
        "epsilon": float(p["epsilon"]), "weight_offset": float(p["weight_offset"]),
        "tail16": bool(p["tail16"]), "register_tail_tiles": int(p.get("register_tail_tiles", 0)),
        "coalesced_store": bool(p.get("coalesced_store", True)), "evict": str(p.get("evict", "")),
        "reduce_rows_per_task": int(p["reduce_rows_per_task"]),
        "warps": warps,
        "handles_pdl": True,
        "native_phases": (
            ("splitk", (int(p["splitk_grid"]), 1, 1), warps, None),
            ("reduce", (int(p["reduce_grid"]), 1, 1), warps, None),
        ),
    }


__all__ = [
    "propose_nvfp4_geglu",
    "propose_nvfp4_linear_epilogue",
    "propose_nvfp4_qkv",
    "propose_nvfp4_splitk_residual_norm",
]
