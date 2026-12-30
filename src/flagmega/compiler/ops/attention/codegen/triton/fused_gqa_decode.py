# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton candidate provider and call encoder for fused decode GQA regions."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _pointer,
    _scalar_expression,
    _static_shape,
    register_builtin_family_encoder,
)
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.ir import DType, Node, TupleType


@register_fused_region_provider("gqa_decode_fused", "gqa_decode_fused_q8")
def propose_gqa_decode_fused_region(node: Node, context, hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
        is_portable_variant,
        select_scheduled_implementation,
    )

    hardware = getattr(context.target, "hardware", None)
    if hardware is None or not isinstance(node.type, TupleType):
        return None
    rows = int(hint.get("rows", 1))
    head_dim = int(hint.get("head_dim", 0))
    block_size = int(hint.get("block_size", 0))
    kind = str(hint.get("fusion_kind", "gqa_decode_fused"))
    if not (1 <= rows <= 16) or head_dim <= 0 or head_dim % 32 != 0 or block_size % 16 != 0:
        return None
    candidates = context.implementations("gqa_decode_fused", node=node)
    problem = ScheduleProblem("attention", m=rows, n=head_dim, k=head_dim, dtype=DType.BFLOAT16)
    impl, rule = select_scheduled_implementation(
        hardware,
        candidates,
        problem,
        predicate=lambda c: kind in c.contract.get("fusion_kinds", ()),
        allow_portable=False,
    )
    if impl is None or rule is None or is_portable_variant(impl.variant):
        return None
    block_n = int(rule.candidate.tile_n)
    if block_size % block_n != 0:
        return None
    params: dict[str, object] = {
        "block_n": block_n,
        "compute_num_warps": int(rule.candidate.num_warps),
        "num_stages": int(rule.candidate.num_stages),
        "maxnreg": rule.candidate.maxnreg,
    }
    return _proposal((context.configure_implementation(impl, semantic_parameters=params),))


@register_builtin_family_encoder("gqa_decode_fused")
def gqa_decode_fused_call(raw) -> dict[str, object]:
    attrs = raw["semantic_attrs"]
    params = raw["parameters"]
    interleaved = bool(attrs.get("interleaved_q_gate", False))
    emit_q8 = str(attrs.get("fusion_kind")) == "gqa_decode_fused_q8"

    idx = 0
    q_src = raw["inputs"][idx]["buffers"][0]
    idx += 1
    if interleaved:
        gate_src = None
    else:
        gate_src = raw["inputs"][idx]["buffers"][0]
        idx += 1
    k_src = raw["inputs"][idx]["buffers"][0]
    idx += 1
    v_src = raw["inputs"][idx]["buffers"][0]
    idx += 1
    q_weight = raw["inputs"][idx]["buffers"][0]
    idx += 1
    k_weight = raw["inputs"][idx]["buffers"][0]
    idx += 1
    rope_table = raw["inputs"][idx]["buffers"][0]
    idx += 1
    state_bufs = raw["inputs"][idx]["buffers"]
    idx += 1
    layer_id_buf = raw["inputs"][idx]["buffers"][0]
    idx += 1
    advance_const = attrs.get("advance_const")
    advance_expr = None
    if idx < len(raw["inputs"]):
        advance_expr = _scalar_expression(raw["inputs"][idx]["buffers"][0])

    cache, query_start_loc, seq_lens, slot_mapping, block_table = state_bufs[:5]
    num_pages, num_layers, _, block_size, num_kv_heads, _ = _static_shape(cache["abi"], "local_capacity_shape")

    out_bufs = [b for item in raw["outputs"] for b in item["buffers"]]
    if emit_q8:
        out_or_packed = out_bufs[0]
        scales_out = out_bufs[1]
        out_ptr = f"({_pointer(out_or_packed)}).to(tl.pointer_type(tl.uint32))"
        out_row_stride = out_or_packed["abi"]["scalar_storage_strides"][0] // 4
        scales_ptr = _pointer(scales_out)
        scales_row_stride = scales_out["abi"]["scalar_storage_strides"][0]
    else:
        out_or_packed = out_bufs[0]
        out_ptr = _pointer(out_or_packed)
        out_row_stride = out_or_packed["abi"]["scalar_storage_strides"][0]
        scales_ptr = "None"
        scales_row_stride = 0

    rows = int(attrs["rows"])
    num_q_heads = int(attrs["num_q_heads"])
    num_warps = int(params.get("compute_num_warps", 4))
    maxnreg = params.get("maxnreg")
    group_size = num_q_heads // num_kv_heads
    heads_per_cta = 1
    block_n = int(params.get("block_n", 16))
    if rows >= 2:
        for cand in (3, 2):
            if group_size % cand == 0:
                heads_per_cta = cand
                break
        if heads_per_cta > 1 and block_size % num_warps == 0:
            block_n = num_warps
    phases: list[tuple[object, ...]] = [
        (
            "fused_single" if rows == 1 else "fused_multi",
            (num_q_heads if rows == 1 else num_q_heads // heads_per_cta, rows, 1),
            num_warps,
            maxnreg,
        ),
    ]
    if advance_const is True or (advance_const is None and advance_expr is not None):
        phases.append(("advance", (1, 1, 1), 1, None))

    q_ptr = _pointer(q_src)
    gate_ptr = _pointer(gate_src) if gate_src is not None else "None"
    k_ptr = _pointer(k_src)
    v_ptr = _pointer(v_src)
    q_w_ptr = _pointer(q_weight)
    k_w_ptr = _pointer(k_weight)
    rope_ptr = _pointer(rope_table)
    cache_ptr = _pointer(cache)
    qsl_ptr = _pointer(query_start_loc)
    seq_lens_ptr = _pointer(seq_lens)
    slot_ptr = _pointer(slot_mapping)
    bt_ptr = _pointer(block_table)
    layer_id_expr = _scalar_expression(layer_id_buf)
    adv_expr = advance_expr if advance_expr is not None else "True"
    is_ragged = bool(attrs.get("is_ragged", False))
    exact_div = bool(attrs.get("exact_div", False))
    num_stages = int(params.get("num_stages", 1))
    head_dim = int(attrs["head_dim"])
    rotary_dim = int(attrs["rotary_dim"])
    scale_expr = repr(float(attrs["scale"]))
    q_eps_expr = repr(float(attrs.get("q_epsilon", 1e-6)))
    k_eps_expr = repr(float(attrs.get("k_epsilon", 1e-6)))
    q_wb_expr = repr(float(attrs.get("q_weight_bias", 0.0)))
    k_wb_expr = repr(float(attrs.get("k_weight_bias", 0.0)))
    round_products = bool(attrs.get("round_products", False))
    q_row_stride = q_src["abi"]["scalar_storage_strides"][0]
    gate_row_stride = gate_src["abi"]["scalar_storage_strides"][0] if gate_src is not None else 0
    kv_row_stride = k_src["abi"]["scalar_storage_strides"][0]
    rope_row_stride = rope_table["abi"]["scalar_storage_strides"][0]

    common_ptrs = (
        q_ptr, gate_ptr, k_ptr, v_ptr, q_w_ptr, k_w_ptr, rope_ptr, cache_ptr,
        qsl_ptr, seq_lens_ptr, slot_ptr, bt_ptr, out_ptr, scales_ptr, layer_id_expr,
    )
    common_tail = (
        str(interleaved), str(is_ragged), str(emit_q8), str(exact_div),
        str(num_pages), str(num_layers), str(block_n), str(num_warps), str(num_stages),
        str(num_q_heads), str(num_kv_heads), str(head_dim), str(rotary_dim), str(block_size),
        scale_expr, q_eps_expr, k_eps_expr, q_wb_expr, k_wb_expr, str(round_products),
    )

    return {
        "q_src": q_ptr,
        "gate_src": gate_ptr,
        "k_src": k_ptr,
        "v_src": v_ptr,
        "q_weight": q_w_ptr,
        "k_weight": k_w_ptr,
        "rope_table": rope_ptr,
        "cache": cache_ptr,
        "query_start_loc": qsl_ptr,
        "seq_lens": seq_lens_ptr,
        "slot_mapping": slot_ptr,
        "block_table": bt_ptr,
        "out_or_packed": out_ptr,
        "scales_out": scales_ptr,
        "layer_id": layer_id_expr,
        "advance_expr": adv_expr,
        "interleaved_q_gate": interleaved,
        "is_ragged": is_ragged,
        "emit_q8_1": emit_q8,
        "exact_div": exact_div,
        "rows": rows,
        "num_pages": num_pages,
        "num_layers": num_layers,
        "block_n": block_n,
        "heads_per_cta": heads_per_cta,
        "num_stages": num_stages,
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "block_size": block_size,
        "scale": scale_expr,
        "q_eps": q_eps_expr,
        "k_eps": k_eps_expr,
        "q_wb": q_wb_expr,
        "k_wb": k_wb_expr,
        "round_products": round_products,
        "q_row_stride": q_row_stride,
        "gate_row_stride": gate_row_stride,
        "kv_row_stride": kv_row_stride,
        "rope_row_stride": rope_row_stride,
        "out_row_stride": out_row_stride,
        "scales_row_stride": scales_row_stride,
        "native_phases": tuple(phases),
        "phase_arguments": {
            "fused_single": (*common_ptrs, *common_tail),
            "fused_multi": (
                *common_ptrs, str(rows), *common_tail,
                str(q_row_stride), str(gate_row_stride), str(kv_row_stride),
                str(rope_row_stride), str(out_row_stride), str(scales_row_stride),
                str(heads_per_cta),
            ),
            "advance": (seq_lens_ptr, str(rows)),
        },
        "phase_guards": {"advance": adv_expr},
    }


__all__ = ["gqa_decode_fused_call", "propose_gqa_decode_fused_region"]
